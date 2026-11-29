//! Persisted `MTLBinaryArchive` pipeline cache and Tier-2 eager background pipeline slots.
//!
//! Metal's `MTLBinaryArchive` stores compiled GPU machine code (ISA) for render pipeline states on
//! disk so subsequent launches skip GPU backend codegen for both GPUI's built-in pipelines and
//! runtime `ShaderPass` pipelines (`dot_matrix`, `tile_field`, user shaders).
//!
//! Every disk failure (missing, truncated, corrupt, wrong GPU, or macOS upgrade) degrades
//! gracefully to a fresh in-memory archive and normal compilation, then atomically rewrites the
//! archive on a background thread without blocking rendering.

use std::collections::HashSet;
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use foreign_types::ForeignType as _;
use objc::{class, msg_send, rc::autoreleasepool, runtime::Object, sel, sel_impl};
use parking_lot::{Condvar, Mutex, RwLock};

/// Environment variable overriding the archive path (or `"0"` / `"off"` to disable disk caching).
pub(crate) const ARCHIVE_PATH_ENV: &str = "KCODE_METAL_ARCHIVE_PATH";

/// A lock-free-once-ready slot populated eagerly on a background Tier-2 thread, with a bounded
/// synchronous wait fallback if a frame needs the value before warm-up completes.
pub(crate) struct ReadySlot<T> {
    value: OnceLock<T>,
    ready: (Mutex<bool>, Condvar),
}

impl<T> ReadySlot<T> {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            value: OnceLock::new(),
            ready: (Mutex::new(false), Condvar::new()),
        })
    }

    /// Publish `val` into the slot and wake any waiter.
    pub(crate) fn set(&self, val: T) {
        let _ = self.value.set(val);
        let (lock, cvar) = &self.ready;
        let mut done = lock.lock();
        *done = true;
        cvar.notify_all();
    }

    /// Return the populated value without locking once ready, or block until the background thread
    /// publishes it.
    #[inline]
    pub(crate) fn get(&self) -> &T {
        if let Some(v) = self.value.get() {
            return v;
        }
        let (lock, cvar) = &self.ready;
        let mut done = lock.lock();
        while !*done {
            cvar.wait(&mut done);
        }
        self.value
            .get()
            .expect("ReadySlot signaled ready without publishing a value")
    }
}

/// Deterministic 64-bit FNV-1a hash used to key archives by shader source / metallib fingerprint.
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Process-safe wrapper around a disk-backed `MTLBinaryArchive` plus a tiny sibling `.keys` index
/// tracking which pipeline cache keys have already been serialized to disk.
pub(crate) struct PipelineArchive {
    archive: RwLock<metal::BinaryArchive>,
    path: PathBuf,
    keys_path: PathBuf,
    known_keys: Mutex<HashSet<String>>,
    dirty: AtomicBool,
    save_in_flight: AtomicBool,
}

impl PipelineArchive {
    /// Open (or create empty) a persisted `MTLBinaryArchive` for `device` and `shader_fingerprint`.
    /// Returns `None` when the device refuses binary archive creation or when disk caching is
    /// disabled via `KCODE_METAL_ARCHIVE_PATH=off`.
    pub(crate) fn open_for_device(
        device: &metal::DeviceRef,
        shader_fingerprint: u64,
    ) -> Option<Arc<Self>> {
        let path = resolve_archive_path(device.name(), shader_fingerprint)?;
        Self::open_at_path(device, path)
    }

    pub(crate) fn open_at_path(device: &metal::DeviceRef, path: PathBuf) -> Option<Arc<Self>> {
        let keys_path = sibling_keys_path(&path);
        let mut loaded_from_disk = false;
        let archive = autoreleasepool(|| {
            if path.is_file() {
                let desc = metal::BinaryArchiveDescriptor::new();
                if let Some(url) = file_url(&path) {
                    desc.set_url(&url);
                    match device.new_binary_archive_with_descriptor(&desc) {
                        Ok(existing) => {
                            loaded_from_disk = true;
                            return Some(existing);
                        }
                        Err(err) => {
                            log::warn!(
                                "Metal binary archive at {} invalid/incompatible ({err}); rebuilding",
                                path.display()
                            );
                            let _ = std::fs::remove_file(&path);
                            let _ = std::fs::remove_file(&keys_path);
                        }
                    }
                }
            }
            let fresh = metal::BinaryArchiveDescriptor::new();
            device.new_binary_archive_with_descriptor(&fresh).ok()
        })?;

        let known_keys = if loaded_from_disk {
            read_keys_manifest(&keys_path)
        } else {
            HashSet::new()
        };

        Some(Arc::new(Self {
            archive: RwLock::new(archive),
            path,
            keys_path,
            known_keys: Mutex::new(known_keys),
            dirty: AtomicBool::new(false),
            save_in_flight: AtomicBool::new(false),
        }))
    }

    /// Create a render pipeline state, consulting the archive first. If `cache_key` is not yet
    /// recorded in the archive, records the descriptor for persistence (caller schedules flush or
    /// sets `flush_immediately = true`).
    pub(crate) fn create_render_pipeline(
        self: &Arc<Self>,
        device: &metal::DeviceRef,
        descriptor: &metal::RenderPipelineDescriptorRef,
        cache_key: &str,
        flush_if_added: bool,
    ) -> Result<metal::RenderPipelineState, String> {
        autoreleasepool(|| {
            let pipeline = {
                let guard = self.archive.read();
                descriptor.set_binary_archives(&[guard.as_ref()]);
                device.new_render_pipeline_state(descriptor)?
            };

            let already_known = self.known_keys.lock().contains(cache_key);
            if !already_known {
                let added = {
                    let guard = self.archive.write();
                    guard.add_render_pipeline_functions_with_descriptor(descriptor)
                };
                match added {
                    Ok(_) => {
                        self.known_keys.lock().insert(cache_key.to_owned());
                        self.dirty.store(true, Ordering::Release);
                        if flush_if_added {
                            self.schedule_background_flush();
                        }
                    }
                    Err(err) => {
                        log::debug!(
                            "Metal archive skipped recording pipeline `{cache_key}`: {err}"
                        );
                    }
                }
            }
            Ok(pipeline)
        })
    }

    /// Serialize the archive + sibling `.keys` manifest atomically to disk on a detached
    /// background thread whenever new pipelines have been added since the last save.
    pub(crate) fn schedule_background_flush(self: &Arc<Self>) {
        if !self.dirty.load(Ordering::Acquire) {
            return;
        }
        if self.save_in_flight.swap(true, Ordering::AcqRel) {
            return;
        }
        let this = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("gpui-metal-archive-save".to_string())
            .spawn(move || {
                this.flush_loop();
            });
        if spawned.is_err() {
            self.save_in_flight.store(false, Ordering::Release);
        }
    }

    /// Synchronously flush pending archive updates to disk. Called on the background writer thread
    /// and in unit tests.
    pub(crate) fn flush_now(&self) -> Result<(), String> {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create cache dir: {e}"))?;
        }
        let pid = std::process::id();
        let tmp_archive = self.path.with_extension(format!("metallib.tmp.{pid}"));
        let tmp_keys = self.keys_path.with_extension(format!("keys.tmp.{pid}"));

        let keys_snapshot: Vec<String> = autoreleasepool(|| {
            let guard = self.archive.write();
            let url = file_url(&tmp_archive)
                .ok_or_else(|| format!("invalid file URL for {}", tmp_archive.display()))?;
            if let Err(err) = guard.serialize_to_url(&url) {
                let _ = std::fs::remove_file(&tmp_archive);
                return Err(err);
            }
            let mut keys: Vec<String> = self.known_keys.lock().iter().cloned().collect();
            keys.sort();
            Ok(keys)
        })?;

        std::fs::rename(&tmp_archive, &self.path)
            .map_err(|e| format!("atomic rename archive: {e}"))?;
        let keys_body = keys_snapshot.join("\n");
        if std::fs::write(&tmp_keys, keys_body.as_bytes()).is_ok() {
            let _ = std::fs::rename(&tmp_keys, &self.keys_path);
        }
        Ok(())
    }

    fn flush_loop(&self) {
        loop {
            if let Err(err) = self.flush_now() {
                log::warn!(
                    "failed to persist Metal binary archive to {}: {err}",
                    self.path.display()
                );
            }
            self.save_in_flight.store(false, Ordering::Release);
            if !self.dirty.load(Ordering::Acquire) {
                break;
            }
            if self.save_in_flight.swap(true, Ordering::AcqRel) {
                break;
            }
        }
    }
}

fn resolve_archive_path(device_name: &str, shader_fingerprint: u64) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var(ARCHIVE_PATH_ENV) {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    let home = std::env::var_os("HOME")?;
    let dev_tag = sanitize_tag(device_name);
    let os_tag = sanitize_tag(&macos_build_version());
    let file_name =
        format!("metal-pipelines-v1-{dev_tag}-{os_tag}-{shader_fingerprint:016x}.metallib");
    Some(
        PathBuf::from(home)
            .join("Library")
            .join("Caches")
            .join("sh.kcode.app")
            .join(file_name),
    )
}

fn sibling_keys_path(archive_path: &Path) -> PathBuf {
    let mut os = archive_path.as_os_str().to_os_string();
    os.push(".keys");
    PathBuf::from(os)
}

fn read_keys_manifest(path: &Path) -> HashSet<String> {
    std::fs::read_to_string(path)
        .map(|s| {
            s.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn sanitize_tag(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

fn macos_build_version() -> String {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut buf = [0u8; 64];
    let mut len = buf.len();
    let name = c"kern.osversion";
    // SAFETY: `name` is NUL-terminated and `buf` has valid length `len`.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && len > 0 {
        let slice = &buf[..len.min(buf.len())];
        if let Ok(cstr) = CStr::from_bytes_until_nul(slice)
            && let Ok(s) = cstr.to_str()
        {
            return s.to_owned();
        }
    }
    "unknown".to_string()
}

/// Convert a local filesystem path into an owned (+1 retained) file `metal::URL`.
///
/// NOTE: `metal::URL::new_with_string` in `metal 0.33.0` wraps `+[NSURL URLWithString:]` (which
/// returns an autoreleased `+0` pointer) inside an owned `ForeignType` whose `Drop` sends
/// `release`, causing a double-free. Constructing via `[[NSURL alloc] initFileURLWithPath:isDirectory:]`
/// yields a properly owned `+1` `NSURL` and handles spaces/Unicode paths natively.
fn file_url(path: &Path) -> Option<metal::URL> {
    const NS_UTF8_STRING_ENCODING: usize = 4;
    let raw = path.to_str()?;
    let bytes = raw.as_bytes();
    // SAFETY: Balanced Objective-C alloc/init/release; `metal::URL::from_ptr` takes ownership of
    // the +1 `NSURL` returned by `initFileURLWithPath:isDirectory:`.
    unsafe {
        let ns_str_alloc: *mut Object = msg_send![class!(NSString), alloc];
        if ns_str_alloc.is_null() {
            return None;
        }
        let ns_str: *mut Object = msg_send![
            ns_str_alloc,
            initWithBytes: bytes.as_ptr()
            length: bytes.len()
            encoding: NS_UTF8_STRING_ENCODING
        ];
        if ns_str.is_null() {
            return None;
        }
        let url_alloc: *mut Object = msg_send![class!(NSURL), alloc];
        let url_ptr: *mut metal::NSURL = if url_alloc.is_null() {
            std::ptr::null_mut()
        } else {
            msg_send![url_alloc, initFileURLWithPath: ns_str isDirectory: cocoa::base::NO]
        };
        let _: () = msg_send![ns_str, release];
        if url_ptr.is_null() {
            None
        } else {
            Some(metal::URL::from_ptr(url_ptr))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_slot_waits_for_background_publisher_and_returns_lock_free() {
        let slot = ReadySlot::<u64>::new();
        let writer = Arc::clone(&slot);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            writer.set(42);
        });
        assert_eq!(*slot.get(), 42);
        assert_eq!(*slot.get(), 42);
        handle.join().unwrap();
    }

    #[test]
    fn archive_round_trips_pipeline_and_recovers_from_corrupt_file() {
        let Some(device) = metal::Device::system_default() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "gpui-metal-archive-test-{}-{}",
            std::process::id(),
            fnv1a64(b"test")
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let archive_path = dir.join("pipelines.metallib");

        let msl = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 v_main(uint vid [[vertex_id]]) { return float4(0.0, 0.0, 0.0, 1.0); }
            fragment float4 f_main() { return float4(1.0, 0.0, 0.0, 1.0); }
        "#;
        let lib = device
            .new_library_with_source(msl, &metal::CompileOptions::new())
            .expect("compile test shader");
        let make_desc = || {
            let desc = metal::RenderPipelineDescriptor::new();
            desc.set_label("test_archive_pipeline");
            desc.set_vertex_function(Some(&lib.get_function("v_main", None).unwrap()));
            desc.set_fragment_function(Some(&lib.get_function("f_main", None).unwrap()));
            desc.color_attachments()
                .object_at(0)
                .unwrap()
                .set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
            desc
        };

        // 1. Cold build + synchronous flush writes archive and keys manifest.
        let cold = PipelineArchive::open_at_path(&device, archive_path.clone())
            .expect("open cold archive");
        cold.create_render_pipeline(&device, &make_desc(), "test_pipe", false)
            .expect("create pipeline cold");
        cold.flush_now().expect("flush cold archive");
        assert!(archive_path.is_file(), "archive written to disk");
        assert!(sibling_keys_path(&archive_path).is_file(), "keys written");

        // 2. Warm reload opens persisted archive with key already known (no dirty bit).
        let warm = PipelineArchive::open_at_path(&device, archive_path.clone())
            .expect("open warm archive");
        warm.create_render_pipeline(&device, &make_desc(), "test_pipe", false)
            .expect("create pipeline warm");
        assert!(
            !warm.dirty.load(Ordering::Acquire),
            "warm archive hit must not mark archive dirty"
        );

        // 3. Corrupt file on disk degrades gracefully and rebuilds cleanly.
        std::fs::write(&archive_path, b"corrupt-not-a-metallib").unwrap();
        let recovered = PipelineArchive::open_at_path(&device, archive_path.clone())
            .expect("corrupt archive must fall back to fresh archive");
        recovered
            .create_render_pipeline(&device, &make_desc(), "test_pipe", false)
            .expect("create pipeline after corrupt recovery");
        recovered.flush_now().expect("rewrite clean archive");
        assert!(archive_path.is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
