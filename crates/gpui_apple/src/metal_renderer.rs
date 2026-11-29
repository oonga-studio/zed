use crate::metal_atlas::MetalAtlas;
use crate::pipeline_cache::{PipelineArchive, ReadySlot, fnv1a64};
use anyhow::{Context as _, Result};
use block::ConcreteBlock;
use cocoa::{
    base::{NO, YES},
    foundation::{NSSize, NSUInteger},
    quartzcore::AutoresizingMask,
};
use gpui::{
    AtlasTextureId, Background, Bounds, ContentMask, Corners, DevicePixels, PaintSurface, Path,
    Point, PrimitiveBatch, ScaledPixels, Scene, ShaderPass, Size, point, size,
};
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
use image::RgbaImage;

use core_foundation::{
    base::{CFType, TCFType},
    boolean::CFBoolean,
    dictionary::CFDictionary,
    number::CFNumber,
    string::CFString,
};
use core_video::{
    metal_texture::{CVMetalTexture, CVMetalTextureGetTexture, kCVMetalTextureUsage},
    metal_texture_cache::{CVMetalTextureCache, CVMetalTextureCacheKeys},
    pixel_buffer::{
        CVPixelBuffer, kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
        kCVPixelFormatType_32BGRA, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    },
};
use foreign_types::{ForeignType, ForeignTypeRef};
use metal::{
    CAMetalLayer, CommandQueue, MTLGPUFamily, MTLPixelFormat, MTLResourceOptions, MTLTextureUsage,
    NSRange,
};
use objc::{self, msg_send, sel, sel_impl};
use parking_lot::Mutex;

use std::{
    cell::Cell, cell::RefCell, collections::HashMap, ffi::c_void, mem, mem::MaybeUninit,
    ops::Range, ptr, slice, sync::Arc, sync::OnceLock,
};

// Exported to metal
pub(crate) type PointF = gpui::Point<f32>;

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
// Use 4x MSAA, all devices support it.
// https://developer.apple.com/documentation/metal/mtldevice/1433355-supportstexturesamplecount
const PATH_SAMPLE_COUNT: u32 = 4;
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub unsafe fn new_renderer(
    context: self::Context,
    _native_window: *mut c_void,
    _native_view: *mut c_void,
    _bounds: gpui::Size<f32>,
    transparent: bool,
) -> Renderer {
    MetalRenderer::new(context, transparent)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<metal::Buffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 2 * 1024 * 1024,
            buffers: Vec::new(),
        }
    }
}

pub(crate) struct InstanceBuffer {
    metal_buffer: metal::Buffer,
    size: usize,
}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    pub(crate) fn acquire(
        &mut self,
        device: &metal::Device,
        unified_memory: bool,
    ) -> InstanceBuffer {
        let buffer = self.buffers.pop().unwrap_or_else(|| {
            let options = if unified_memory {
                MTLResourceOptions::StorageModeShared
                    // Buffers are write only which can benefit from the combined cache
                    // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            };

            device.new_buffer(self.buffer_size as u64, options)
        });
        InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        }
    }

    pub(crate) fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer.metal_buffer)
        }
    }
}

pub struct MetalRenderer {
    device: metal::Device,
    layer: Option<metal::MetalLayer>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    command_queue: CommandQueue,
    paths_rasterization_pipeline_state: metal::RenderPipelineState,
    path_sprites_pipeline_state: metal::RenderPipelineState,
    shadows_pipeline_state: metal::RenderPipelineState,
    quads_pipeline_state: metal::RenderPipelineState,
    underlines_pipeline_state: metal::RenderPipelineState,
    monochrome_sprites_pipeline_state: metal::RenderPipelineState,
    polychrome_sprites_pipeline_state: metal::RenderPipelineState,
    surfaces_pipeline_state: Arc<ReadySlot<metal::RenderPipelineState>>,
    /// Pipeline for sampling a single-plane BGRA8 surface (the zero-copy
    /// live-thumbnail path), as opposed to the YUV biplanar `surfaces` pipeline.
    surfaces_pipeline_state_bgra: Arc<ReadySlot<metal::RenderPipelineState>>,
    /// Composites the captured-and-blurred backdrop back within a rounded rect (frosted-glass
    /// overlays). Samples the scratch backdrop texture; same premultiplied blend as path sprites.
    backdrop_blur_pipeline_state: Arc<ReadySlot<metal::RenderPipelineState>>,
    /// Captures the drawable into the scene texture vertically flipped, before a scene-sampling shader
    /// pass reads it as `iChannel0` (the shader lib's Shadertoy y-flip expects a bottom-left origin, and
    /// a Metal blit can't invert). No blending — it overwrites the whole capture target.
    scene_flip_pipeline_state: Arc<ReadySlot<metal::RenderPipelineState>>,
    /// Persisted disk-backed `MTLBinaryArchive` shared by built-in and `ShaderPass` pipelines.
    pipeline_archive: Option<Arc<PipelineArchive>>,
    /// The static fullscreen-quad vertex function paired with every runtime-compiled shader-pass
    /// fragment (each shader-pass pipeline mixes this vertex with the shader's own fragment). Located
    /// once at startup — Metal allows a pipeline's vertex + fragment to come from different libraries.
    shader_pass_vertex_function: metal::Function,
    /// Linear / clamp-to-edge sampler bound as `iChannelN` for scene-sampling shader passes.
    shader_pass_sampler: metal::SamplerState,
    /// Compiled-pipeline cache for shader passes, keyed by [`gpui::ShaderPass::shader_id`]. Each distinct
    /// shader is compiled from MSL (`new_library_with_source`) into a pipeline exactly once and reused.
    shader_pass_pipelines: RefCell<HashMap<u64, metal::RenderPipelineState>>,
    unit_vertices: metal::Buffer,
    #[allow(clippy::arc_with_non_send_sync)]
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Arc<MetalAtlas>,
    core_video_texture_cache: core_video::metal_texture_cache::CVMetalTextureCache,
    window_scratch: ScratchTextures,
    capture_scratch: ScratchTextures,
    /// Each view capture's buffer, by the id its caller gives.
    surface_captures: HashMap<u64, SurfaceCapture>,
    /// Captures replaced or released since the last frame, held by the next frame, since frames
    /// already committed may still sample them.
    retired_captures: Vec<SurfaceCapture>,
    /// What each committed frame samples, until its GPU work completes.
    frame_holds: Vec<FrameHold>,
    path_sample_count: u32,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    headless_render_target: Option<metal::Texture>,
}

/// A view capture's own pixel buffer, which each capture of the same id renders into again
/// while its size holds.
struct SurfaceCapture {
    buffer: CVPixelBuffer,
    /// The buffer as one Metal texture. Captures write through it and frames sample through it, so
    /// Metal orders a frame's read after the capture's write, and the next capture's write after that
    /// read, with no CPU wait.
    texture: CVMetalTexture,
}

impl SurfaceCapture {
    fn new(cache: &CVMetalTextureCache, size: Size<DevicePixels>) -> Result<Self> {
        let (width, height) = (size.width.0 as usize, size.height.0 as usize);
        let buffer = create_metal_surface_pixel_buffer(kCVPixelFormatType_32BGRA, width, height)?;
        // `kCVMetalTextureUsage` grants RenderTarget usage; without it the cache returns a
        // sample-only texture that cannot be attached as a color attachment.
        let texture = cache
            .create_texture_from_image(
                buffer.as_concrete_TypeRef(),
                Some(&bgra_render_target_attributes()),
                MTLPixelFormat::BGRA8Unorm,
                width,
                height,
                0,
            )
            .map_err(|cv_return| {
                anyhow::anyhow!("CVMetalTextureCache create failed: CVReturn({cv_return})")
            })?;
        anyhow::ensure!(
            !unsafe { CVMetalTextureGetTexture(texture.as_concrete_TypeRef()) }.is_null(),
            "CVMetalTextureGetTexture returned null"
        );
        Ok(Self { buffer, texture })
    }

    fn size(&self) -> Size<DevicePixels> {
        size(
            DevicePixels::from(self.buffer.get_width() as i32),
            DevicePixels::from(self.buffer.get_height() as i32),
        )
    }

    fn texture(&self) -> &metal::TextureRef {
        // SAFETY: `new` checked the pointer, and `self.texture` owns the texture it points at.
        unsafe {
            let texture = CVMetalTextureGetTexture(self.texture.as_concrete_TypeRef());
            metal::TextureRef::from_ptr(texture as *mut _)
        }
    }
}

/// What one committed frame samples, held until its GPU work completes.
struct FrameHold {
    command_buffer: metal::CommandBuffer,
    /// The textures the frame made on surfaces it paints. Each marks its surface in use, which
    /// tells a buffer pool (a video decoder's) not to reuse it while the GPU reads it.
    _surface_textures: Vec<CVMetalTexture>,
    _retired_captures: Vec<SurfaceCapture>,
}

impl FrameHold {
    fn completed(&self) -> bool {
        matches!(
            self.command_buffer.status(),
            metal::MTLCommandBufferStatus::Completed | metal::MTLCommandBufferStatus::Error
        )
    }
}

#[repr(C)]
pub struct PathRasterizationVertex {
    pub xy_position: Point<ScaledPixels>,
    pub st_position: Point<f32>,
    pub color: Background,
    pub bounds: Bounds<ScaledPixels>,
}

/// Which scratch textures a frame draws through. A capture keeps its own, so capturing a view at
/// another size never leaves the window drawing through textures of the capture's size.
#[derive(Clone, Copy)]
enum ScratchSet {
    Window,
    Capture,
}

/// The off-screen textures a frame draws through: the path target (with its MSAA companion) and
/// the copy of the frame a backdrop blur or a scene-sampling shader pass reads. Each is made the
/// first time a frame needs it and kept while the size holds.
#[derive(Default)]
struct ScratchTextures {
    size: Size<DevicePixels>,
    path_intermediate: Option<metal::Texture>,
    path_msaa: Option<metal::Texture>,
    backdrop: Option<metal::Texture>,
}

impl ScratchTextures {
    fn prepare(
        &mut self,
        device: &metal::DeviceRef,
        scene: &Scene,
        size: Size<DevicePixels>,
        path_sample_count: u32,
        is_apple_gpu: bool,
    ) {
        if self.size != size {
            *self = Self {
                size,
                ..Self::default()
            };
        }
        // Size can be 0 before the first layout pass, and a zero-sized texture aborts.
        // https://github.com/zed-industries/zed/issues/36229
        if size.width.0 <= 0 || size.height.0 <= 0 {
            return;
        }

        let descriptor = || {
            let descriptor = metal::TextureDescriptor::new();
            descriptor.set_width(size.width.0 as u64);
            descriptor.set_height(size.height.0 as u64);
            descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            descriptor
        };

        if !scene.paths.is_empty() && self.path_intermediate.is_none() {
            self.path_intermediate = Some(device.new_texture(&descriptor()));
            if path_sample_count > 1 {
                let msaa_descriptor = descriptor();
                msaa_descriptor.set_texture_type(metal::MTLTextureType::D2Multisample);
                // An MSAA path pass resolves within one pass, so Apple GPUs keep it in tile memory.
                // https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus
                msaa_descriptor.set_storage_mode(if is_apple_gpu {
                    metal::MTLStorageMode::Memoryless
                } else {
                    metal::MTLStorageMode::Private
                });
                msaa_descriptor.set_sample_count(path_sample_count as _);
                self.path_msaa = Some(device.new_texture(&msaa_descriptor));
            }
        }

        let samples_frame = !scene.backdrop_blurs.is_empty()
            || scene.shader_passes.iter().any(|pass| pass.samples_scene);
        if samples_frame && self.backdrop.is_none() {
            self.backdrop = Some(device.new_texture(&descriptor()));
        }
    }
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>, transparent: bool) -> Self {
        let device = Self::create_device();

        let layer = metal::MetalLayer::new();
        layer.set_device(&device);
        layer.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.set_opaque(!transparent);
        layer.set_maximum_drawable_count(3);
        // Allow the drawable to be sampled / blit-copied: visual tests read pixels back without
        // ScreenCaptureKit, and backdrop-blur captures the rendered backdrop into an off-screen
        // texture before compositing. (A framebuffer-only drawable can be neither sampled nor copied.)
        layer.set_framebuffer_only(false);
        unsafe {
            let _: () = msg_send![&*layer, setAllowsNextDrawableTimeout: NO];
            let _: () = msg_send![&*layer, setNeedsDisplayOnBoundsChange: YES];
            let _: () = msg_send![
                &*layer,
                setAutoresizingMask: AutoresizingMask::WIDTH_SIZABLE
                    | AutoresizingMask::HEIGHT_SIZABLE
            ];
        }

        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Self {
        let device = Self::create_device();
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    fn create_device() -> metal::Device {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(d) = metal::Device::all()
            .into_iter()
            .min_by_key(|d| (d.is_removable(), !d.is_low_power()))
        {
            d
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            metal::Device::system_default().unwrap_or_else(|| {
                log::error!("unable to access a compatible graphics device");
                std::process::exit(1);
            })
        }
    }

    fn new_internal(
        device: metal::Device,
        layer: Option<metal::MetalLayer>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Self {
        let library = load_builtin_shader_library(&device);
        let pipeline_archive =
            PipelineArchive::open_for_device(&device, builtin_shader_fingerprint());

        fn to_float2_bits(point: PointF) -> u64 {
            let mut output = point.y.to_bits() as u64;
            output <<= 32;
            output |= point.x.to_bits() as u64;
            output
        }

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        let is_unified_memory = device.has_unified_memory();
        // Apple GPU families support memoryless textures, which can significantly reduce
        // memory usage by keeping render targets in on-chip tile memory instead of
        // allocating backing store in system memory.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supports_family(MTLGPUFamily::Apple1);

        let unit_vertices = [
            to_float2_bits(point(0., 0.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(1., 1.)),
        ];
        let unit_vertices = device.new_buffer_with_data(
            unit_vertices.as_ptr() as *const c_void,
            mem::size_of_val(&unit_vertices) as u64,
            if is_unified_memory {
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            },
        );

        // Compile the 7 Tier-1 frame-1 pipelines in parallel while initializing the command queue,
        // sprite atlas, CoreVideo cache, and shader-pass sampler on the main thread.
        let archive_ref = pipeline_archive.as_ref();
        let (
            paths_rasterization_pipeline_state,
            path_sprites_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            shader_pass_vertex_function,
            shader_pass_sampler,
            command_queue,
            sprite_atlas,
            core_video_texture_cache,
        ) = std::thread::scope(|scope| {
            let dev = &device;
            let lib = &library;
            let paths_handle = scope.spawn(move || {
                let rast = build_path_rasterization_pipeline_state(
                    dev,
                    lib,
                    archive_ref,
                    "paths_rasterization",
                    "path_rasterization_vertex",
                    "path_rasterization_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                    PATH_SAMPLE_COUNT,
                );
                let sprites = build_path_sprite_pipeline_state(
                    dev,
                    lib,
                    archive_ref,
                    "path_sprites",
                    "path_sprite_vertex",
                    "path_sprite_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                );
                (rast, sprites)
            });
            let quads_handle = scope.spawn(move || {
                let shadows = build_pipeline_state(
                    dev,
                    lib,
                    archive_ref,
                    "shadows",
                    "shadow_vertex",
                    "shadow_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                );
                let quads = build_pipeline_state(
                    dev,
                    lib,
                    archive_ref,
                    "quads",
                    "quad_vertex",
                    "quad_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                );
                (shadows, quads)
            });
            let sprites_handle = scope.spawn(move || {
                let underlines = build_pipeline_state(
                    dev,
                    lib,
                    archive_ref,
                    "underlines",
                    "underline_vertex",
                    "underline_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                );
                let mono = build_pipeline_state(
                    dev,
                    lib,
                    archive_ref,
                    "monochrome_sprites",
                    "monochrome_sprite_vertex",
                    "monochrome_sprite_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                );
                (underlines, mono)
            });

            let polychrome = build_pipeline_state(
                dev,
                lib,
                archive_ref,
                "polychrome_sprites",
                "polychrome_sprite_vertex",
                "polychrome_sprite_fragment",
                MTLPixelFormat::BGRA8Unorm,
            );
            // The static fullscreen-quad vertex shader-pass pipelines pair with each runtime-compiled
            // MSL fragment. Located once; per-shader fragment compiled + cached in `shader_pass_pipeline`.
            let shader_pass_vertex_function = lib
                .get_function("shader_pass_vertex", None)
                .expect("error locating shader_pass_vertex");
            let shader_pass_sampler = {
                let descriptor = metal::SamplerDescriptor::new();
                descriptor.set_min_filter(metal::MTLSamplerMinMagFilter::Linear);
                descriptor.set_mag_filter(metal::MTLSamplerMinMagFilter::Linear);
                descriptor.set_address_mode_s(metal::MTLSamplerAddressMode::ClampToEdge);
                descriptor.set_address_mode_t(metal::MTLSamplerAddressMode::ClampToEdge);
                dev.new_sampler(&descriptor)
            };
            let command_queue = dev.new_command_queue();
            let sprite_atlas = Arc::new(MetalAtlas::new(dev.clone(), is_apple_gpu));
            let core_video_texture_cache =
                CVMetalTextureCache::new(Some(&texture_cache_attributes()), dev.clone(), None)
                    .unwrap();

            let (paths_rast, path_sprites) = paths_handle.join().expect("paths pipeline worker");
            let (shadows, quads) = quads_handle.join().expect("quads pipeline worker");
            let (underlines, mono) = sprites_handle.join().expect("sprites pipeline worker");
            (
                paths_rast,
                path_sprites,
                shadows,
                quads,
                underlines,
                mono,
                polychrome,
                shader_pass_vertex_function,
                shader_pass_sampler,
                command_queue,
                sprite_atlas,
                core_video_texture_cache,
            )
        });

        // Tier-2 eager background warm-up for non-frame-1 pipelines (`surfaces_bgra`,
        // `backdrop_blur`, `surfaces`, `scene_flip`): compiled immediately off the main thread
        // (with a synchronous wait fallback if drawn early), then flushes any newly cached
        // binaries to disk atomically.
        let surfaces_pipeline_state = ReadySlot::new();
        let surfaces_pipeline_state_bgra = ReadySlot::new();
        let backdrop_blur_pipeline_state = ReadySlot::new();
        let scene_flip_pipeline_state = ReadySlot::new();
        {
            let bg_device = device.clone();
            let bg_library = library.clone();
            let bg_archive = pipeline_archive.clone();
            let bg_surfaces_bgra = Arc::clone(&surfaces_pipeline_state_bgra);
            let bg_backdrop_blur = Arc::clone(&backdrop_blur_pipeline_state);
            let bg_surfaces = Arc::clone(&surfaces_pipeline_state);
            let bg_scene_flip = Arc::clone(&scene_flip_pipeline_state);
            let spawn_tier2 = move || {
                let archive = bg_archive.as_ref();
                bg_surfaces_bgra.set(build_pipeline_state(
                    &bg_device,
                    &bg_library,
                    archive,
                    "surfaces_bgra",
                    "surface_vertex",
                    "surface_fragment_bgra",
                    MTLPixelFormat::BGRA8Unorm,
                ));
                // Premultiplied-alpha blend (source One, dest OneMinusSourceAlpha) — the same as
                // path sprites, since the composite returns premultiplied `backdrop * mask`.
                bg_backdrop_blur.set(build_path_sprite_pipeline_state(
                    &bg_device,
                    &bg_library,
                    archive,
                    "backdrop_blur",
                    "backdrop_blur_vertex",
                    "backdrop_blur_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                ));
                bg_surfaces.set(build_pipeline_state(
                    &bg_device,
                    &bg_library,
                    archive,
                    "surfaces",
                    "surface_vertex",
                    "surface_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                ));
                // No blending: the flip pass overwrites the whole scene-capture texture.
                bg_scene_flip.set(build_copy_pipeline_state(
                    &bg_device,
                    &bg_library,
                    archive,
                    "scene_flip",
                    "scene_flip_vertex",
                    "scene_flip_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                ));
                if let Some(archive) = bg_archive.as_ref() {
                    if let Err(err) = archive.flush_now() {
                        log::warn!("failed to flush Metal pipeline binary archive: {err}");
                    }
                }
            };
            if std::thread::Builder::new()
                .name("gpui-metal-tier2-pipelines".to_string())
                .spawn(spawn_tier2)
                .is_err()
            {
                // Graceful fallback if OS refuses thread creation: populate synchronously.
                let archive = pipeline_archive.as_ref();
                surfaces_pipeline_state_bgra.set(build_pipeline_state(
                    &device,
                    &library,
                    archive,
                    "surfaces_bgra",
                    "surface_vertex",
                    "surface_fragment_bgra",
                    MTLPixelFormat::BGRA8Unorm,
                ));
                backdrop_blur_pipeline_state.set(build_path_sprite_pipeline_state(
                    &device,
                    &library,
                    archive,
                    "backdrop_blur",
                    "backdrop_blur_vertex",
                    "backdrop_blur_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                ));
                surfaces_pipeline_state.set(build_pipeline_state(
                    &device,
                    &library,
                    archive,
                    "surfaces",
                    "surface_vertex",
                    "surface_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                ));
                scene_flip_pipeline_state.set(build_copy_pipeline_state(
                    &device,
                    &library,
                    archive,
                    "scene_flip",
                    "scene_flip_vertex",
                    "scene_flip_fragment",
                    MTLPixelFormat::BGRA8Unorm,
                ));
            }
        }

        Self {
            device,
            layer,
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            command_queue,
            paths_rasterization_pipeline_state,
            path_sprites_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            surfaces_pipeline_state_bgra,
            backdrop_blur_pipeline_state,
            scene_flip_pipeline_state,
            pipeline_archive,
            shader_pass_vertex_function,
            shader_pass_sampler,
            shader_pass_pipelines: RefCell::new(HashMap::new()),
            unit_vertices,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            window_scratch: ScratchTextures::default(),
            capture_scratch: ScratchTextures::default(),
            surface_captures: HashMap::default(),
            retired_captures: Vec::new(),
            frame_holds: Vec::new(),
            path_sample_count: PATH_SAMPLE_COUNT,
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            headless_render_target: None,
        }
    }

    pub fn layer(&self) -> Option<&metal::MetalLayerRef> {
        self.layer.as_ref().map(|l| l.as_ref())
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|l| l.as_ptr())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Arc<MetalAtlas> {
        &self.sprite_atlas
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.set_presents_with_transaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            let ns_size = NSSize {
                width: size.width.0 as f64,
                height: size.height.0 as f64,
            };
            unsafe {
                let _: () = msg_send![
                    layer.as_ref(),
                    setDrawableSize: ns_size
                ];
            }
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.set_opaque(!transparent);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let drawable = if let Some(drawable) = layer.next_drawable() {
            drawable
        } else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                viewport_size
            );
            return;
        };

        let command_buffer =
            match self.render_frame(scene, drawable.texture(), viewport_size, ScratchSet::Window) {
                Ok(command_buffer) => command_buffer,
                Err(error) => {
                    log::error!("failed to render: {error:#}");
                    return;
                }
            };

        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.wait_until_scheduled();
            drawable.present();
        } else {
            command_buffer.present_drawable(drawable);
            command_buffer.commit();
        }
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
        set: ScratchSet,
    ) -> Result<metal::CommandBuffer> {
        // Release what completed frames painted, then let the cache drop the textures whose
        // buffers are gone.
        self.frame_holds.retain(|hold| !hold.completed());
        self.core_video_texture_cache.flush(0);

        let scratch = match set {
            ScratchSet::Window => &mut self.window_scratch,
            ScratchSet::Capture => &mut self.capture_scratch,
        };
        scratch.prepare(
            &self.device,
            scene,
            viewport_size,
            self.path_sample_count,
            self.is_apple_gpu,
        );
        let scratch = match set {
            ScratchSet::Window => &self.window_scratch,
            ScratchSet::Capture => &self.capture_scratch,
        };

        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        );
        let instance_bindings = write_instances(scene, &mut writer).with_context(|| {
            format!(
                "scene too large: {} paths, {} shadows, {} backdrop blurs, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.backdrop_blurs.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
        let mut surface_textures = Vec::new();
        let command_buffer = self.draw_primitives_to_texture(
            scene,
            scratch,
            &instance_bindings,
            &mut writer,
            &mut surface_textures,
            texture,
            viewport_size,
        )?;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let instance_buffer = Cell::new(Some(writer.finish()));
        let block = ConcreteBlock::new(move |_| {
            if let Some(instance_buffer) = instance_buffer.take() {
                instance_buffer_pool.lock().release(instance_buffer);
            }
        });
        let block = block.copy();
        command_buffer.add_completed_handler(&block);

        self.frame_holds.push(FrameHold {
            command_buffer: command_buffer.clone(),
            _surface_textures: surface_textures,
            _retired_captures: mem::take(&mut self.retired_captures),
        });
        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let drawable = layer
            .next_drawable()
            .ok_or_else(|| anyhow::anyhow!("Failed to get drawable for render_to_image"))?;

        let command_buffer =
            self.render_frame(scene, drawable.texture(), viewport_size, ScratchSet::Window)?;

        // Commit and wait for completion without presenting
        command_buffer.commit();
        command_buffer.wait_until_completed();

        read_texture_to_image(drawable.texture())
    }

    /// Renders a scene into capture `capture`'s IOSurface-backed BGRA8 [`CVPixelBuffer`] and
    /// returns it without reading the pixels back to the CPU.
    ///
    /// The rendered frame stays in GPU/IOSurface memory, so it can be sampled
    /// directly by a later [`PaintSurface`] primitive through the BGRA surface
    /// pipeline — the zero-copy path that draws a live, uniformly scaled-down
    /// thumbnail of a session's full-size view. Unlike [`render_scene_to_image`],
    /// this is a production capability (not test-gated): the live GPU client
    /// produces a session thumbnail this way each frame the panel changes.
    ///
    /// Each capture id keeps one buffer, rendered into again while `size` holds, and the
    /// call returns once the work is committed: a frame that paints the buffer samples it
    /// after the write, but the GPU may still be writing it when this returns, so a CPU
    /// read of its pixels must wait for the GPU first.
    ///
    /// [`render_scene_to_image`]: Self::render_scene_to_image
    pub fn render_scene_to_surface(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        capture: u64,
    ) -> Result<CVPixelBuffer> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_surface: {:?}", size);
        }
        if self
            .surface_captures
            .get(&capture)
            .is_none_or(|kept| kept.size() != size)
        {
            let new = SurfaceCapture::new(&self.core_video_texture_cache, size)?;
            if let Some(old) = self.surface_captures.insert(capture, new) {
                self.retired_captures.push(old);
            }
        }
        let kept = &self.surface_captures[&capture];
        let (buffer, target) = (kept.buffer.clone(), kept.texture().to_owned());

        let command_buffer = self.render_frame(scene, &target, size, ScratchSet::Capture)?;
        command_buffer.commit();
        Ok(buffer)
    }

    /// Lets capture `capture`'s buffer go once the frames that sample it are done.
    pub fn release_surface_capture(&mut self, capture: u64) {
        if let Some(kept) = self.surface_captures.remove(&capture) {
            self.retired_captures.push(kept);
        }
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as an RGBA image.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_image: {:?}", size);
        }

        // Create an offscreen texture as render target
        let texture_descriptor = metal::TextureDescriptor::new();
        texture_descriptor.set_width(size.width.0 as u64);
        texture_descriptor.set_height(size.height.0 as u64);
        texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        texture_descriptor.set_storage_mode(metal::MTLStorageMode::Managed);
        let target_texture = self.device.new_texture(&texture_descriptor);

        let command_buffer = self.render_frame(scene, &target_texture, size, ScratchSet::Window)?;

        // On discrete GPUs (non-unified memory), Managed textures require an
        // explicit blit synchronize before the CPU can read back the rendered
        // data. Without this, get_bytes returns stale zeros.
        if !self.is_unified_memory {
            let blit = command_buffer.new_blit_command_encoder();
            blit.synchronize_resource(&target_texture);
            blit.end_encoding();
        }

        // Commit and wait for completion
        command_buffer.commit();
        command_buffer.wait_until_completed();

        read_texture_to_image(&target_texture)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene: {:?}", size);
        }

        let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
            texture.width() != size.width.0 as u64 || texture.height() != size.height.0 as u64
        });
        if needs_new_target {
            let texture_descriptor = metal::TextureDescriptor::new();
            texture_descriptor.set_width(size.width.0 as u64);
            texture_descriptor.set_height(size.height.0 as u64);
            texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            texture_descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            texture_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            self.headless_render_target = Some(self.device.new_texture(&texture_descriptor));
        }
        let target_texture = self
            .headless_render_target
            .clone()
            .expect("just ensured the render target exists");

        let command_buffer = self.render_frame(scene, &target_texture, size, ScratchSet::Window)?;

        // Commit without waiting, mirroring presentation to a real window where
        // the CPU doesn't block on the GPU.
        command_buffer.commit();
        Ok(())
    }

    fn draw_primitives_to_texture(
        &self,
        scene: &Scene,
        scratch: &ScratchTextures,
        instance_bindings: &InstanceBindings,
        writer: &mut InstanceBufferWriter,
        surface_textures: &mut Vec<CVMetalTexture>,
        texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
    ) -> Result<metal::CommandBuffer> {
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue.new_command_buffer();
        let alpha = if self.opaque { 1. } else { 0. };

        let mut command_encoder = new_command_encoder_for_texture(
            command_buffer,
            texture,
            viewport_size,
            Some(metal::MTLClearColor::new(0., 0., 0., alpha)),
        );

        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, viewport_size, command_encoder)
                }
                PrimitiveBatch::BackdropBlurs(range) => {
                    // The drawable now holds everything below the overlay. End the pass and copy it
                    // into an off-screen texture we can sample — the drawable is this pass's render
                    // target, so it cannot also be a shader input.
                    command_encoder.end_encoding();

                    let captured = if let Some(ref backdrop_texture) = scratch.backdrop {
                        let blit = command_buffer.new_blit_command_encoder();
                        blit.copy_from_texture(
                            texture,
                            0,
                            0,
                            metal::MTLOrigin { x: 0, y: 0, z: 0 },
                            metal::MTLSize {
                                width: viewport_size.width.0 as u64,
                                height: viewport_size.height.0 as u64,
                                depth: 1,
                            },
                            backdrop_texture,
                            0,
                            0,
                            metal::MTLOrigin { x: 0, y: 0, z: 0 },
                        );
                        blit.end_encoding();
                        true
                    } else {
                        false
                    };

                    command_encoder = new_command_encoder_for_texture(
                        command_buffer,
                        texture,
                        viewport_size,
                        None,
                    );

                    if captured {
                        self.draw_backdrop_blurs(
                            scratch,
                            range,
                            instance_bindings,
                            viewport_size,
                            command_encoder,
                        );
                    }
                }
                PrimitiveBatch::Quads(range) => {
                    self.draw_quads(range, instance_bindings, viewport_size, command_encoder)
                }
                PrimitiveBatch::Paths(range) => {
                    let paths = &scene.paths[range];
                    command_encoder.end_encoding();

                    let did_draw = self.draw_paths_to_intermediate(
                        scratch,
                        paths,
                        writer,
                        viewport_size,
                        command_buffer,
                    )?;

                    command_encoder = new_command_encoder_for_texture(
                        command_buffer,
                        texture,
                        viewport_size,
                        None,
                    );

                    if did_draw {
                        if let Err(error) = self.draw_paths_from_intermediate(
                            scratch,
                            paths,
                            writer,
                            viewport_size,
                            command_encoder,
                        ) {
                            command_encoder.end_encoding();
                            return Err(error);
                        }
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, viewport_size, command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        viewport_size,
                        command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        viewport_size,
                        command_encoder,
                    ),
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(
                    &scene.surfaces[range.clone()],
                    range.start,
                    instance_bindings,
                    surface_textures,
                    viewport_size,
                    command_encoder,
                ),
                PrimitiveBatch::ShaderPasses(range) => {
                    let passes = &scene.shader_passes[range];
                    if passes.iter().any(|pass| pass.samples_scene) {
                        // A scene-sampling pass reads the drawable-so-far as iChannel0; the drawable is
                        // this pass's own render target and cannot also be a shader input, so capture it
                        // into an off-screen texture first (the same dance as backdrop-blur). Unlike
                        // backdrop-blur, capture it VERTICALLY FLIPPED: the shader lib y-flips fragCoord
                        // to Shadertoy's bottom-left origin, so a straight top-left copy would sample the
                        // scene upside down. A Metal blit can't invert, so render a full-screen flip.
                        command_encoder.end_encoding();
                        if let Some(ref scene_texture) = scratch.backdrop {
                            // A `Load` pass (no clear colour): the flip draw covers every pixel of the
                            // capture target, so whatever it loads is overwritten.
                            let flip_encoder = new_command_encoder_for_texture(
                                command_buffer,
                                scene_texture,
                                viewport_size,
                                None,
                            );
                            flip_encoder
                                .set_render_pipeline_state(self.scene_flip_pipeline_state.get());
                            flip_encoder.set_vertex_buffer(0, Some(&self.unit_vertices), 0);
                            flip_encoder.set_fragment_texture(0, Some(texture));
                            flip_encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 6);
                            flip_encoder.end_encoding();
                        }
                        command_encoder = new_command_encoder_for_texture(
                            command_buffer,
                            texture,
                            viewport_size,
                            None,
                        );
                    }
                    self.draw_shader_passes(scratch, passes, viewport_size, command_encoder);
                }
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        command_encoder.end_encoding();

        Ok(command_buffer.to_owned())
    }

    fn draw_paths_to_intermediate(
        &self,
        scratch: &ScratchTextures,
        paths: &[Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        command_buffer: &metal::CommandBufferRef,
    ) -> Result<bool> {
        if paths.is_empty() {
            return Ok(false);
        }
        let intermediate_texture = scratch
            .path_intermediate
            .as_ref()
            .context("missing path intermediate texture")?;

        let mut vertices = Vec::new();
        for path in paths {
            vertices.extend(path.vertices.iter().map(|v| PathRasterizationVertex {
                xy_position: v.xy_position,
                st_position: v.st_position,
                color: path.color,
                bounds: path.bounds.intersect(&path.content_mask.bounds),
            }));
        }
        let vertex_instance_bindings = writer.write(&vertices)?;

        let render_pass_descriptor = metal::RenderPassDescriptor::new();
        let color_attachment = render_pass_descriptor
            .color_attachments()
            .object_at(0)
            .unwrap();
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(metal::MTLClearColor::new(0., 0., 0., 0.));

        if let Some(msaa_texture) = &scratch.path_msaa {
            color_attachment.set_texture(Some(msaa_texture));
            color_attachment.set_resolve_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::MultisampleResolve);
        } else {
            color_attachment.set_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::Store);
        }

        let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
        command_encoder.set_render_pipeline_state(&self.paths_rasterization_pipeline_state);
        command_encoder.set_vertex_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            PathRasterizationInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.draw_primitives(
            metal::MTLPrimitiveType::Triangle,
            0,
            vertices.len() as u64,
        );

        command_encoder.end_encoding();
        Ok(true)
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.shadows_pipeline_state);
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            ShadowInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            shadows.len() as u64,
            shadows.start as u64,
        );
    }

    /// Composite the captured (and, in later passes, blurred) backdrop back within each blur's
    /// rounded rect. Samples the scratch backdrop texture at screen-uv (passed through from the vertex
    /// stage) and masks to the rounded bounds via the shared `quad_sdf`. Run inside a `Load` pass
    /// on the drawable, after the backdrop has been captured.
    fn draw_backdrop_blurs(
        &self,
        scratch: &ScratchTextures,
        blurs: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if blurs.is_empty() {
            return;
        }
        let Some(ref backdrop_texture) = scratch.backdrop else {
            return;
        };

        command_encoder.set_render_pipeline_state(self.backdrop_blur_pipeline_state.get());
        command_encoder.set_vertex_buffer(
            BackdropBlurInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            BackdropBlurInputIndex::BackdropBlurs as u64,
            Some(&instance_bindings.backdrop_blurs.buffer),
            instance_bindings.backdrop_blurs.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            BackdropBlurInputIndex::BackdropBlurs as u64,
            Some(&instance_bindings.backdrop_blurs.buffer),
            instance_bindings.backdrop_blurs.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            BackdropBlurInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_texture(
            BackdropBlurInputIndex::BackdropTexture as u64,
            Some(backdrop_texture),
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            blurs.len() as u64,
            blurs.start as u64,
        );
    }

    /// Get, or lazily compile + cache, the render pipeline for a shader pass. On first sight of a
    /// `shader_id` the MSL is compiled (`new_library_with_source`) and its fragment entry is paired with
    /// the static `shader_pass_vertex` into a pipeline. A shader that fails to compile is logged and
    /// skipped (returns `None`) — a bad shader never crashes the renderer.
    fn shader_pass_pipeline(&self, pass: &ShaderPass) -> Option<metal::RenderPipelineState> {
        if let Some(pipeline) = self.shader_pass_pipelines.borrow().get(&pass.shader_id) {
            return Some(pipeline.clone());
        }
        let library = match self
            .device
            .new_library_with_source(&pass.msl, &metal::CompileOptions::new())
        {
            Ok(library) => library,
            Err(err) => {
                log::error!("shader pass {} failed to compile: {err}", pass.shader_id);
                return None;
            }
        };
        let fragment_function = match library.get_function(&pass.fragment_entry, None) {
            Ok(function) => function,
            Err(err) => {
                log::error!(
                    "shader pass {} missing fragment entry `{}`: {err}",
                    pass.shader_id,
                    pass.fragment_entry
                );
                return None;
            }
        };

        let descriptor = metal::RenderPipelineDescriptor::new();
        descriptor.set_label("shader_pass");
        descriptor.set_vertex_function(Some(self.shader_pass_vertex_function.as_ref()));
        descriptor.set_fragment_function(Some(fragment_function.as_ref()));
        let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
        color_attachment.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        // Premultiplied-alpha blend (source One, dest OneMinusSourceAlpha) — the same as path sprites.
        // A Shadertoy-convention pass that outputs an opaque colour (alpha 1.0) still fully replaces the
        // target under this blend (`src.rgb + dst.rgb*(1-1) = src.rgb`), so every background/post-process
        // pass is unchanged; a pass that wants to composite *over* the scene — a per-tile glow that must
        // dissolve into the ambient rather than overwrite it as an opaque rectangle — outputs a
        // premultiplied colour with a fading alpha and blends correctly.
        color_attachment.set_blending_enabled(true);
        color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
        color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
        color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
        color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
        color_attachment
            .set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
        color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::One);

        let pipeline = match self.pipeline_archive.as_ref() {
            Some(archive) => {
                let cache_key = format!(
                    "shader_pass:{:016x}:{}",
                    fnv1a64(pass.msl.as_bytes()),
                    pass.fragment_entry
                );
                archive.create_render_pipeline(&self.device, &descriptor, &cache_key, true)
            }
            None => self.device.new_render_pipeline_state(&descriptor),
        };
        let pipeline = match pipeline {
            Ok(pipeline) => pipeline,
            Err(err) => {
                log::error!(
                    "shader pass {} pipeline creation failed: {err}",
                    pass.shader_id
                );
                return None;
            }
        };
        self.shader_pass_pipelines
            .borrow_mut()
            .insert(pass.shader_id, pipeline.clone());
        Some(pipeline)
    }

    /// Draw each shader pass as its own fullscreen/bounded quad: bind its cached pipeline, the unit quad
    /// + the pass bounds/viewport (vertex), the packed uniform bytes (fragment `buffer(0)`), and — for a
    /// scene-sampling pass — the captured scene as `iChannel0` (`texture(0)`/`sampler(0)`). Distinct
    /// shaders have distinct pipelines, so passes are drawn individually, not instanced.
    fn draw_shader_passes(
        &self,
        scratch: &ScratchTextures,
        passes: &[ShaderPass],
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        for pass in passes {
            let Some(pipeline) = self.shader_pass_pipeline(pass) else {
                continue;
            };
            command_encoder.set_render_pipeline_state(&pipeline);
            command_encoder.set_vertex_buffer(
                ShaderPassInputIndex::Vertices as u64,
                Some(&self.unit_vertices),
                0,
            );
            command_encoder.set_vertex_bytes(
                ShaderPassInputIndex::Bounds as u64,
                mem::size_of::<Bounds<ScaledPixels>>() as u64,
                &pass.bounds as *const Bounds<ScaledPixels> as *const _,
            );
            command_encoder.set_vertex_bytes(
                ShaderPassInputIndex::ViewportSize as u64,
                mem::size_of_val(&viewport_size) as u64,
                &viewport_size as *const Size<DevicePixels> as *const _,
            );
            // The naga-emitted MSL binds its uniform block at fragment `buffer(0)` (the Wingman shader
            // lib's METAL_UNIFORM_BUFFER_SLOT); the fork mirrors that fixed slot.
            command_encoder.set_fragment_bytes(
                SHADER_PASS_UNIFORM_BUFFER_INDEX,
                pass.uniforms.len() as u64,
                pass.uniforms.as_ptr() as *const _,
            );
            if pass.samples_scene {
                if let Some(ref scene_texture) = scratch.backdrop {
                    command_encoder.set_fragment_texture(0, Some(scene_texture));
                    command_encoder.set_fragment_sampler_state(0, Some(&self.shader_pass_sampler));
                }
            }
            command_encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 6);
        }
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.quads_pipeline_state);
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            QuadInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            quads.len() as u64,
            quads.start as u64,
        );
    }

    fn draw_paths_from_intermediate(
        &self,
        scratch: &ScratchTextures,
        paths: &[Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) -> Result<()> {
        let Some(first_path) = paths.first() else {
            return Ok(());
        };
        let intermediate_texture = scratch
            .path_intermediate
            .as_ref()
            .context("missing path intermediate texture")?;

        command_encoder.set_render_pipeline_state(&self.path_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.set_fragment_texture(
            SpriteInputIndex::AtlasTexture as u64,
            Some(intermediate_texture),
        );

        // When copying paths from the intermediate texture to the drawable,
        // each pixel must only be copied once, in case of transparent paths.
        //
        // If all paths have the same draw order, then their bounds are all
        // disjoint, so we can copy each path's bounds individually. If this
        // batch combines different draw orders, we perform a single copy
        // for a minimal spanning rect.
        let sprites;
        if paths.last().unwrap().order == first_path.order {
            sprites = paths
                .iter()
                .map(|path| PathSprite {
                    bounds: path.clipped_bounds(),
                })
                .collect();
        } else {
            let mut bounds = first_path.clipped_bounds();
            for path in paths.iter().skip(1) {
                bounds = bounds.union(&path.clipped_bounds());
            }
            sprites = vec![PathSprite { bounds }];
        }

        let sprite_instance_bindings = writer.write(&sprites)?;
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&sprite_instance_bindings.buffer),
            sprite_instance_bindings.offset as u64,
        );

        command_encoder.draw_primitives_instanced(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
        );
        Ok(())
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.underlines_pipeline_state);
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            UnderlineInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            underlines.len() as u64,
            underlines.start as u64,
        );
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(&self.monochrome_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(&self.polychrome_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    fn draw_surfaces(
        &self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        surface_textures: &mut Vec<CVMetalTexture>,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if surfaces.is_empty() {
            return;
        }

        // Both surface pipelines share `surface_vertex`, so the vertex-stage
        // bindings are set once here; the per-surface pixel format then selects
        // the fragment pipeline (single-plane BGRA vs. YUV biplanar) in the loop.
        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Surfaces as u64,
            Some(&instance_bindings.surfaces.buffer),
            instance_bindings.surfaces.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SurfaceInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SurfaceInputIndex::Surfaces as u64,
            Some(&instance_bindings.surfaces.buffer),
            instance_bindings.surfaces.offset as u64,
        );

        for (index, surface) in surfaces.iter().enumerate() {
            let texture_size = size(
                DevicePixels::from(surface.image_buffer.get_width() as i32),
                DevicePixels::from(surface.image_buffer.get_height() as i32),
            );
            let pixel_format = surface.image_buffer.get_pixel_format();

            command_encoder.set_vertex_bytes(
                SurfaceInputIndex::TextureSize as u64,
                mem::size_of_val(&texture_size) as u64,
                &texture_size as *const Size<DevicePixels> as *const _,
            );

            let kept = self.surface_captures.values().find(|kept| {
                kept.buffer.as_concrete_TypeRef() == surface.image_buffer.as_concrete_TypeRef()
            });
            if let Some(kept) = kept {
                // A capture's buffer, sampled through the texture the capture wrote through.
                command_encoder.set_render_pipeline_state(self.surfaces_pipeline_state_bgra.get());
                command_encoder
                    .set_fragment_texture(SurfaceInputIndex::YTexture as u64, Some(kept.texture()));
            } else if pixel_format == kCVPixelFormatType_32BGRA {
                // Any other single-plane BGRA8 surface: sample it directly.
                command_encoder.set_render_pipeline_state(self.surfaces_pipeline_state_bgra.get());
                let bgra_texture = self
                    .core_video_texture_cache
                    .create_texture_from_image(
                        surface.image_buffer.as_concrete_TypeRef(),
                        None,
                        MTLPixelFormat::BGRA8Unorm,
                        surface.image_buffer.get_width(),
                        surface.image_buffer.get_height(),
                        0,
                    )
                    .unwrap();
                command_encoder.set_fragment_texture(SurfaceInputIndex::YTexture as u64, unsafe {
                    let texture = CVMetalTextureGetTexture(bgra_texture.as_concrete_TypeRef());
                    Some(metal::TextureRef::from_ptr(texture as *mut _))
                });
                surface_textures.push(bgra_texture);
            } else {
                // YUV 4:2:0 biplanar surface (e.g. a decoded video frame):
                // convert to RGB in the fragment shader from its two planes.
                assert_eq!(pixel_format, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
                command_encoder.set_render_pipeline_state(self.surfaces_pipeline_state.get());
                let y_texture = self
                    .core_video_texture_cache
                    .create_texture_from_image(
                        surface.image_buffer.as_concrete_TypeRef(),
                        None,
                        MTLPixelFormat::R8Unorm,
                        surface.image_buffer.get_width_of_plane(0),
                        surface.image_buffer.get_height_of_plane(0),
                        0,
                    )
                    .unwrap();
                let cb_cr_texture = self
                    .core_video_texture_cache
                    .create_texture_from_image(
                        surface.image_buffer.as_concrete_TypeRef(),
                        None,
                        MTLPixelFormat::RG8Unorm,
                        surface.image_buffer.get_width_of_plane(1),
                        surface.image_buffer.get_height_of_plane(1),
                        1,
                    )
                    .unwrap();
                command_encoder.set_fragment_texture(SurfaceInputIndex::YTexture as u64, unsafe {
                    let texture = CVMetalTextureGetTexture(y_texture.as_concrete_TypeRef());
                    Some(metal::TextureRef::from_ptr(texture as *mut _))
                });
                command_encoder.set_fragment_texture(
                    SurfaceInputIndex::CbCrTexture as u64,
                    unsafe {
                        let texture = CVMetalTextureGetTexture(cb_cr_texture.as_concrete_TypeRef());
                        Some(metal::TextureRef::from_ptr(texture as *mut _))
                    },
                );
                surface_textures.extend([y_texture, cb_cr_texture]);
            }

            command_encoder.draw_primitives_instanced_base_instance(
                metal::MTLPrimitiveType::Triangle,
                0,
                6,
                1,
                (first_surface + index) as u64,
            );
        }
    }
}

fn new_command_encoder_for_texture<'a>(
    command_buffer: &'a metal::CommandBufferRef,
    texture: &'a metal::TextureRef,
    viewport_size: Size<DevicePixels>,
    clear_color: Option<metal::MTLClearColor>,
) -> &'a metal::RenderCommandEncoderRef {
    let render_pass_descriptor = metal::RenderPassDescriptor::new();
    let color_attachment = render_pass_descriptor
        .color_attachments()
        .object_at(0)
        .unwrap();
    color_attachment.set_texture(Some(texture));
    color_attachment.set_store_action(metal::MTLStoreAction::Store);
    if let Some(clear_color) = clear_color {
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(clear_color);
    } else {
        color_attachment.set_load_action(metal::MTLLoadAction::Load);
    }

    let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
    command_encoder.set_viewport(metal::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    command_encoder
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
fn read_texture_to_image(texture: &metal::TextureRef) -> Result<RgbaImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = metal::MTLRegion {
        origin: metal::MTLOrigin { x: 0, y: 0, z: 0 },
        size: metal::MTLSize {
            width: width as u64,
            height: height as u64,
            depth: 1,
        },
    };
    texture.get_bytes(
        pixels.as_mut_ptr() as *mut std::ffi::c_void,
        bytes_per_row as u64,
        region,
        0,
    );

    // Convert BGRA to RGBA (swap B and R channels)
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
    }

    RgbaImage::from_raw(width, height, pixels).context("failed to create RgbaImage from pixel data")
}

/// Builds an IOSurface-backed, Metal-compatible `CVPixelBuffer` of the given
/// pixel format — for a BGRA8 offscreen render target a `PaintSurface` can later
/// sample (the live-thumbnail path), and reused by tests for other formats.
fn create_metal_surface_pixel_buffer(
    pixel_format: u32,
    width: usize,
    height: usize,
) -> Result<CVPixelBuffer> {
    let metal_key: CFString =
        unsafe { CFString::wrap_under_get_rule(kCVPixelBufferMetalCompatibilityKey) };
    let iosurface_key: CFString =
        unsafe { CFString::wrap_under_get_rule(kCVPixelBufferIOSurfacePropertiesKey) };
    // An empty IOSurface-properties dictionary requests default IOSurface backing.
    let iosurface_properties: CFDictionary<CFString, CFType> =
        CFDictionary::from_CFType_pairs(&[] as &[(CFString, CFType)]);
    let options = CFDictionary::from_CFType_pairs(&[
        (metal_key, CFBoolean::true_value().into_CFType()),
        (iosurface_key, iosurface_properties.into_CFType()),
    ]);
    CVPixelBuffer::new(pixel_format, width, height, Some(&options))
        .map_err(|cv_return| anyhow::anyhow!("CVPixelBufferCreate failed: CVReturn({cv_return})"))
}

/// Texture attributes that ask the CoreVideo texture cache for a
/// render-target-capable Metal texture. The `kCVMetalTextureUsage` value carries
/// the `MTLTextureUsage` bits; without `RenderTarget` the cache returns a
/// sample-only texture that cannot be attached as a color attachment.
/// A texture cache that lets a texture go at the first flush after it and its buffer are
/// released. With the default age of a second, every video frame and replaced surface painted
/// in the last second stays in memory.
fn texture_cache_attributes() -> CFDictionary<CFString, CFType> {
    let age_key = CFString::from(CVMetalTextureCacheKeys::MaximumTextureAge);
    CFDictionary::from_CFType_pairs(&[(age_key, CFNumber::from(0.0).into_CFType())])
}

fn bgra_render_target_attributes() -> CFDictionary<CFString, CFType> {
    let usage_key: CFString = unsafe { CFString::wrap_under_get_rule(kCVMetalTextureUsage) };
    let usage_bits = (MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead).bits() as i64;
    let usage_value = CFNumber::from(usage_bits);
    CFDictionary::from_CFType_pairs(&[(usage_key, usage_value.into_CFType())])
}

fn builtin_shader_fingerprint() -> u64 {
    #[cfg(feature = "runtime_shaders")]
    {
        fnv1a64(SHADERS_SOURCE_FILE.as_bytes())
    }
    #[cfg(not(feature = "runtime_shaders"))]
    {
        fnv1a64(SHADERS_METALLIB)
    }
}

/// Compile or load GPUI's built-in Metal shader library once per device registry ID so additional
/// windows or offscreen capture renderers reuse the compiled `MTLLibrary` immediately.
fn load_builtin_shader_library(device: &metal::DeviceRef) -> metal::Library {
    static CACHE: OnceLock<Mutex<HashMap<u64, metal::Library>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let id = device.registry_id();
    if let Some(lib) = cache.lock().get(&id) {
        return lib.clone();
    }
    #[cfg(feature = "runtime_shaders")]
    let library = device
        .new_library_with_source(&SHADERS_SOURCE_FILE, &metal::CompileOptions::new())
        .expect("error building metal library");
    #[cfg(not(feature = "runtime_shaders"))]
    let library = device
        .new_library_with_data(SHADERS_METALLIB)
        .expect("error building metal library");
    cache.lock().insert(id, library.clone());
    library
}

fn create_builtin_pipeline(
    device: &metal::DeviceRef,
    archive: Option<&Arc<PipelineArchive>>,
    descriptor: &metal::RenderPipelineDescriptorRef,
    label: &str,
) -> metal::RenderPipelineState {
    match archive {
        Some(archive) => archive
            .create_render_pipeline(device, descriptor, label, false)
            .expect("could not create render pipeline state"),
        None => device
            .new_render_pipeline_state(descriptor)
            .expect("could not create render pipeline state"),
    }
}

fn build_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    archive: Option<&Arc<PipelineArchive>>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::SourceAlpha);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::One);

    create_builtin_pipeline(device, archive, &descriptor, label)
}

/// A render pipeline with blending DISABLED — the fragment's returned colour is written straight to
/// the target. For full-screen copies (e.g. the scene-flip capture) that overwrite every pixel, so
/// the drawable's own alpha never blends the copy against the target's prior contents.
fn build_copy_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    archive: Option<&Arc<PipelineArchive>>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(false);

    create_builtin_pipeline(device, archive, &descriptor, label)
}

fn build_path_sprite_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    archive: Option<&Arc<PipelineArchive>>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::One);

    create_builtin_pipeline(device, archive, &descriptor, label)
}

fn build_path_rasterization_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    archive: Option<&Arc<PipelineArchive>>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
    path_sample_count: u32,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    if path_sample_count > 1 {
        descriptor.set_raster_sample_count(path_sample_count as _);
        descriptor.set_alpha_to_coverage_enabled(false);
    }
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    create_builtin_pipeline(device, archive, &descriptor, label)
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: metal::Buffer,
    offset: usize,
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    backdrop_blurs: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
}

fn write_instances(scene: &Scene, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    Ok(InstanceBindings {
        quads: writer.write(&scene.quads)?,
        shadows: writer.write(&scene.shadows)?,
        backdrop_blurs: writer.write(&scene.backdrop_blurs)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
            corner_radii: surface.corner_radii,
            opacity: surface.opacity,
        }))?,
    })
}

struct InstanceBufferWriter {
    device: metal::Device,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &metal::Device,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Self {
        let current = pool.lock().acquire(device, unified_memory);
        Self {
            device: device.clone(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        }
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // Safety: the reservation lies within a buffer this frame owns
        // exclusively, and never overlaps one handed out earlier.
        let values = unsafe {
            let start = (self.current.metal_buffer.contents() as *mut u8).add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory);
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: *written as NSUInteger,
                });
            }
            if offset > 0 {
                current.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: offset as NSUInteger,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

#[repr(C)]
enum ShadowInputIndex {
    Vertices = 0,
    Shadows = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum BackdropBlurInputIndex {
    Vertices = 0,
    BackdropBlurs = 1,
    ViewportSize = 2,
    BackdropTexture = 3,
}

/// The **vertex-stage** buffer slots for `shader_pass_vertex` (see shaders.metal). The fragment stage's
/// own slots (uniform block, iChannelN texture/sampler) are baked into the runtime-compiled MSL by naga
/// and are independent of these — see [`SHADER_PASS_UNIFORM_BUFFER_INDEX`].
#[repr(C)]
enum ShaderPassInputIndex {
    Vertices = 0,
    Bounds = 1,
    ViewportSize = 2,
}

/// The **fragment-stage** buffer slot the shader-pass uniform block binds to. Fixed at 0 to match the
/// Wingman `shader` lib's `METAL_UNIFORM_BUFFER_SLOT` (the naga MSL bakes `[[buffer(0)]]` into the block).
const SHADER_PASS_UNIFORM_BUFFER_INDEX: u64 = 0;

#[repr(C)]
enum QuadInputIndex {
    Vertices = 0,
    Quads = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum UnderlineInputIndex {
    Vertices = 0,
    Underlines = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Vertices = 0,
    Sprites = 1,
    ViewportSize = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Vertices = 0,
    Surfaces = 1,
    ViewportSize = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum PathRasterizationInputIndex {
    Vertices = 0,
    ViewportSize = 1,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct PathSprite {
    pub bounds: Bounds<ScaledPixels>,
}

#[derive(Clone, Debug, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub opacity: f32,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Self {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool);
        Self { renderer }
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.renderer.render_scene(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }
}

#[cfg(test)]
impl MetalRenderer {
    /// The path texture a window frame draws through.
    fn window_path_texture(&self) -> Option<&metal::TextureRef> {
        self.window_scratch.path_intermediate.as_deref()
    }

    /// The path texture a capture draws through.
    fn capture_path_texture(&self) -> Option<&metal::TextureRef> {
        self.capture_scratch.path_intermediate.as_deref()
    }

    /// The frame copy a window frame's backdrop blur samples.
    fn window_backdrop_texture(&self) -> Option<&metal::TextureRef> {
        self.window_scratch.backdrop.as_deref()
    }
}

#[cfg(test)]
mod surface_roundtrip_tests {
    use super::*;
    use gpui::{
        BackdropBlur, BorderStyle, Corners, Edges, Hsla, Quad, bounds, px, solid_background,
    };

    fn px_bounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
        bounds(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(w), ScaledPixels(h)),
        )
    }

    fn solid_quad(b: Bounds<ScaledPixels>, color: Hsla) -> Quad {
        Quad {
            order: 0,
            border_style: BorderStyle::default(),
            bounds: b,
            content_mask: ContentMask { bounds: b },
            background: solid_background(color),
            border_color: Hsla::default(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    /// Milestone 1 proof for the live-thumbnail path: render a scene into a BGRA
    /// IOSurface, then paint that surface — scaled down — through the new BGRA
    /// surface pipeline, and read the composite back.
    ///
    /// The source frame is left-red / right-blue. If the box shows red on its
    /// left and blue on its right with black around it, the whole frame was
    /// sampled as a *uniformly scaled-down miniature* (Exposé-style), positioned
    /// correctly — not re-laid-out at tile size. That is the property the tiles
    /// need, proven end to end with zero CPU pixel copies between the two passes.
    #[test]
    fn renders_scene_to_bgra_surface_then_paints_it_scaled_down() {
        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);

        let frame = size(DevicePixels::from(256), DevicePixels::from(256));
        let red = Hsla {
            h: 0.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        };
        let blue = Hsla {
            h: 240.0 / 360.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        };

        // Scene 1: a full 256x256 frame — left half red, right half blue.
        let mut source = Scene::default();
        source.insert_primitive(solid_quad(px_bounds(0.0, 0.0, 128.0, 256.0), red));
        source.insert_primitive(solid_quad(px_bounds(128.0, 0.0, 128.0, 256.0), blue));
        source.finish();

        let surface = renderer
            .render_scene_to_surface(&source, frame, 1)
            .expect("render_scene_to_surface should produce a BGRA surface");
        assert_eq!(surface.get_pixel_format(), kCVPixelFormatType_32BGRA);
        assert_eq!(surface.get_width(), 256);
        assert_eq!(surface.get_height(), 256);

        // Scene 2: paint that surface, scaled by 0.5, into a 128x128 box at (64,64).
        let box_bounds = px_bounds(64.0, 64.0, 128.0, 128.0);
        let mut composed = Scene::default();
        composed.insert_primitive(PaintSurface {
            order: 0,
            bounds: box_bounds,
            content_mask: ContentMask { bounds: box_bounds },
            corner_radii: Corners::default(),
            opacity: 1.0,
            image_buffer: surface,
        });
        composed.finish();

        let rendered = renderer
            .render_scene_to_image(&composed, frame)
            .expect("render_scene_to_image should composite the painted surface");

        let is_red = |p: &image::Rgba<u8>| p.0[0] > 180 && p.0[1] < 80 && p.0[2] < 80;
        let is_blue = |p: &image::Rgba<u8>| p.0[2] > 180 && p.0[0] < 80 && p.0[1] < 80;
        let is_black = |p: &image::Rgba<u8>| p.0[0] < 40 && p.0[1] < 40 && p.0[2] < 40;

        // Box spans x∈[64,192]; its left half samples the frame's red half, its
        // right half the blue half — the miniature preserves left/right layout.
        let box_left = rendered.get_pixel(80, 128);
        let box_right = rendered.get_pixel(176, 128);
        assert!(
            is_red(box_left),
            "box-left should sample the frame's red half, got {box_left:?}"
        );
        assert!(
            is_blue(box_right),
            "box-right should sample the frame's blue half, got {box_right:?}"
        );

        // Outside the box stays black: the thumbnail is placed, not full-bleed.
        let outside_tl = rendered.get_pixel(20, 20);
        let outside_br = rendered.get_pixel(236, 236);
        assert!(
            is_black(outside_tl),
            "top-left outside the box should be black, got {outside_tl:?}"
        );
        assert!(
            is_black(outside_br),
            "bottom-right outside the box should be black, got {outside_br:?}"
        );
    }

    /// Regression test for the scene-sampling shader-pass vertical flip. A `samples_scene` pass reads
    /// the drawable as `iChannel0`; the Wingman shader lib y-flips fragCoord to Shadertoy's bottom-left
    /// origin, so the renderer must capture the drawable vertically flipped or the sampled scene renders
    /// upside down. The pass here inverts the scene it samples: a red (top) / blue (bottom) frame must
    /// come back cyan (top) / yellow (bottom). A straight (un-flipped) capture would swap them; a pass
    /// that failed to compile and was skipped would leave the raw red/blue through — the colours catch both.
    #[test]
    fn scene_sampling_shader_pass_is_not_vertically_flipped() {
        // A contract-compliant scene-sampling fragment (mirrors the shader lib's emitted `main_` for
        // `fragColor = 1.0 - texture(iChannel0, uv)`): reads gl_FragCoord, applies the Shadertoy
        // bottom-left y-flip, samples iChannel0 at slot 0, inverts. Hand-written so the fork test needs
        // no naga dependency; the y-flip + binding slots are exactly what the capture path relies on.
        const INVERT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Globals { packed_float3 iResolution; };
struct Out { float4 color [[color(0)]]; };
fragment Out main_(float4 gl_FragCoord [[position]],
                   constant Globals& g [[buffer(0)]],
                   texture2d<float> iChannel0_tex [[texture(0)]],
                   sampler iChannel0_smp [[sampler(0)]]) {
    float2 fragCoord = float2(gl_FragCoord.x, g.iResolution.y - gl_FragCoord.y);
    float2 uv = fragCoord / float2(g.iResolution.x, g.iResolution.y);
    float4 scene = iChannel0_tex.sample(iChannel0_smp, uv);
    return Out{ float4(1.0 - scene.rgb, 1.0) };
}
"#;

        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);
        let frame = size(DevicePixels::from(256), DevicePixels::from(256));

        let red = Hsla {
            h: 0.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        };
        let blue = Hsla {
            h: 240.0 / 360.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        };

        let mut scene = Scene::default();
        // Full frame: top half red, bottom half blue.
        scene.insert_primitive(solid_quad(px_bounds(0.0, 0.0, 256.0, 128.0), red));
        scene.insert_primitive(solid_quad(px_bounds(0.0, 128.0, 256.0, 128.0), blue));
        // A full-frame pass, inserted LAST so it draws on top and captures the red/blue beneath it.
        let full = px_bounds(0.0, 0.0, 256.0, 256.0);
        // iResolution packed at offset 0 (packed_float3): the frame size in pixels.
        let mut uniforms = Vec::new();
        uniforms.extend_from_slice(&256.0f32.to_le_bytes());
        uniforms.extend_from_slice(&256.0f32.to_le_bytes());
        uniforms.extend_from_slice(&1.0f32.to_le_bytes());
        scene.insert_primitive(ShaderPass {
            order: 0,
            bounds: full,
            content_mask: ContentMask { bounds: full },
            corner_radii: Corners::default(),
            shader_id: 0xF11A,
            msl: INVERT_MSL.into(),
            fragment_entry: "main_".into(),
            uniforms: Arc::from(uniforms),
            samples_scene: true,
        });
        scene.finish();

        let rendered = renderer
            .render_scene_to_image(&scene, frame)
            .expect("render_scene_to_image should composite the scene-sampling pass");

        let is_cyan = |p: &image::Rgba<u8>| p.0[0] < 80 && p.0[1] > 180 && p.0[2] > 180;
        let is_yellow = |p: &image::Rgba<u8>| p.0[0] > 180 && p.0[1] > 180 && p.0[2] < 80;

        // Top quarter samples the frame's RED top and inverts it -> cyan. Yellow would mean the capture
        // was vertically flipped (sampled the blue bottom); red would mean the pass was skipped.
        let top = rendered.get_pixel(128, 64);
        let bottom = rendered.get_pixel(128, 192);
        assert!(
            is_cyan(top),
            "top should be inverted red (cyan) with an upright scene capture, got {top:?}"
        );
        assert!(
            is_yellow(bottom),
            "bottom should be inverted blue (yellow) with an upright scene capture, got {bottom:?}"
        );
    }

    fn quad(scene: &mut Scene, x: f32, y: f32, w: f32, h: f32, color: Hsla) {
        scene.insert_primitive(solid_quad(px_bounds(x, y, w, h), color));
    }

    fn red() -> Hsla {
        Hsla {
            h: 0.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        }
    }

    fn headless_renderer() -> MetalRenderer {
        MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
    }

    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        size(DevicePixels::from(width), DevicePixels::from(height))
    }

    /// A scene holding one red right triangle with its square corner at the origin.
    fn triangle_scene(extent: f32) -> Scene {
        let mut path = Path::new(point(px(0.0), px(0.0)));
        path.line_to(point(px(extent), px(0.0)));
        path.line_to(point(px(0.0), px(extent)));
        path.content_mask = ContentMask {
            bounds: bounds(point(px(0.0), px(0.0)), size(px(extent), px(extent))),
        };
        path.color = solid_background(red());
        let mut scene = Scene::default();
        scene.insert_primitive(path.scale(1.0));
        scene.finish();
        scene
    }

    #[test]
    fn should_draw_a_path_through_its_scratch_texture() {
        let mut renderer = headless_renderer();

        let rendered = renderer
            .render_scene_to_image(&triangle_scene(200.0), device_size(256, 256))
            .expect("render a path");

        let inside = rendered.get_pixel(20, 20);
        let outside = rendered.get_pixel(180, 180);
        assert!(
            inside.0[0] > 180 && inside.0[1] < 80 && outside.0[0] < 40,
            "the triangle should be red and the rest black, got {inside:?} and {outside:?}"
        );
    }

    #[test]
    fn should_keep_the_window_scratch_at_the_window_size_after_a_capture() {
        let mut renderer = headless_renderer();
        renderer
            .render_scene_to_image(&triangle_scene(200.0), device_size(256, 256))
            .expect("render a window frame");

        renderer
            .render_scene_to_surface(&triangle_scene(50.0), device_size(64, 64), 1)
            .expect("capture a smaller scene");

        let texture = renderer
            .window_path_texture()
            .expect("a window frame with paths has a path texture");
        assert_eq!((texture.width(), texture.height()), (256, 256));
    }

    #[test]
    fn should_reuse_the_capture_scratch_while_the_capture_size_holds() {
        let mut renderer = headless_renderer();
        renderer
            .render_scene_to_surface(&triangle_scene(50.0), device_size(64, 64), 1)
            .expect("capture once");
        let first = renderer
            .capture_path_texture()
            .map(|texture| texture.as_ptr());

        renderer
            .render_scene_to_surface(&triangle_scene(50.0), device_size(64, 64), 1)
            .expect("capture again");

        let second = renderer
            .capture_path_texture()
            .map(|texture| texture.as_ptr());
        assert!(
            first.is_some() && first == second,
            "{first:?} then {second:?}"
        );
    }

    #[test]
    fn should_make_no_path_texture_for_a_capture_without_paths() {
        let mut renderer = headless_renderer();
        let mut scene = Scene::default();
        quad(&mut scene, 0.0, 0.0, 64.0, 64.0, red());
        scene.finish();

        renderer
            .render_scene_to_surface(&scene, device_size(64, 64), 1)
            .expect("capture a scene of quads");

        assert!(renderer.capture_path_texture().is_none());
    }

    #[test]
    fn should_make_a_backdrop_copy_for_a_frame_with_a_backdrop_blur() {
        let mut renderer = headless_renderer();
        let mut scene = Scene::default();
        quad(&mut scene, 0.0, 0.0, 64.0, 64.0, red());
        let overlay = px_bounds(8.0, 8.0, 48.0, 48.0);
        scene.insert_primitive(BackdropBlur {
            order: 0,
            blur_radius: ScaledPixels(8.0),
            bounds: overlay,
            corner_radii: Corners::default(),
            content_mask: ContentMask { bounds: overlay },
        });
        scene.finish();

        renderer
            .render_scene_to_image(&scene, device_size(64, 64))
            .expect("render a frame with a backdrop blur");

        assert!(renderer.window_backdrop_texture().is_some());
    }

    fn blue() -> Hsla {
        Hsla {
            h: 240.0 / 360.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        }
    }

    /// A 64x64 scene filled with `color`.
    fn filled_scene(color: Hsla) -> Scene {
        let mut scene = Scene::default();
        quad(&mut scene, 0.0, 0.0, 64.0, 64.0, color);
        scene.finish();
        scene
    }

    /// The colour at the middle of `buffer` as a 64x64 frame paints it.
    fn painted_middle(renderer: &mut MetalRenderer, buffer: CVPixelBuffer) -> image::Rgba<u8> {
        let frame = px_bounds(0.0, 0.0, 64.0, 64.0);
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: frame,
            content_mask: ContentMask { bounds: frame },
            corner_radii: Corners::default(),
            opacity: 1.0,
            image_buffer: buffer,
        });
        scene.finish();
        let rendered = renderer
            .render_scene_to_image(&scene, device_size(64, 64))
            .expect("paint a captured surface");
        *rendered.get_pixel(32, 32)
    }

    #[test]
    fn should_capture_into_the_same_buffer_while_the_capture_size_holds() {
        let mut renderer = headless_renderer();
        let first = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 1)
            .expect("capture");

        let second = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 1)
            .expect("capture again");

        assert_eq!(first.as_concrete_TypeRef(), second.as_concrete_TypeRef());
    }

    #[test]
    fn should_capture_into_a_new_buffer_when_the_capture_size_changes() {
        let mut renderer = headless_renderer();
        let first = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 1)
            .expect("capture");

        let second = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(32, 32), 1)
            .expect("capture at another size");

        assert_ne!(first.as_concrete_TypeRef(), second.as_concrete_TypeRef());
    }

    #[test]
    fn should_keep_each_capture_in_its_own_buffer() {
        let mut renderer = headless_renderer();
        let first = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 1)
            .expect("capture one");

        let second = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 2)
            .expect("capture two");

        assert_ne!(first.as_concrete_TypeRef(), second.as_concrete_TypeRef());
    }

    #[test]
    fn should_capture_into_a_new_buffer_after_the_capture_is_released() {
        let mut renderer = headless_renderer();
        let first = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 1)
            .expect("capture");
        renderer.release_surface_capture(1);

        let second = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 1)
            .expect("capture after the release");

        assert_ne!(first.as_concrete_TypeRef(), second.as_concrete_TypeRef());
    }

    #[test]
    fn should_paint_the_latest_scene_captured_into_a_kept_buffer() {
        let mut renderer = headless_renderer();
        let first = renderer
            .render_scene_to_surface(&filled_scene(red()), device_size(64, 64), 1)
            .expect("capture red");
        painted_middle(&mut renderer, first);

        let second = renderer
            .render_scene_to_surface(&filled_scene(blue()), device_size(64, 64), 1)
            .expect("capture blue");
        let middle = painted_middle(&mut renderer, second);

        assert!(
            middle.0[2] > 180 && middle.0[0] < 80,
            "the kept buffer should show the blue capture, got {middle:?}"
        );
    }

    /// The references left on a painted buffer's IOSurface once the buffer is dropped and a
    /// later frame is drawn, besides the one this takes to watch it. Each frame runs in its own
    /// autorelease pool, as the app's run loop gives it one, since Metal autoreleases the
    /// command buffer that holds a frame's textures.
    fn references_left_after_painting(pixel_format: u32) -> isize {
        use core_foundation::base::{CFGetRetainCount, CFRelease, CFRetain, CFTypeRef};

        let mut renderer = headless_renderer();
        let buffer =
            create_metal_surface_pixel_buffer(pixel_format, 64, 64).expect("make a surface buffer");
        // SAFETY: the IOSurface lives as long as `buffer`, and the retain keeps it past that.
        let surface = unsafe {
            let surface = core_video::pixel_buffer_io_surface::CVPixelBufferGetIOSurface(
                buffer.as_concrete_TypeRef(),
            ) as CFTypeRef;
            CFRetain(surface);
            surface
        };

        objc::rc::autoreleasepool(|| {
            painted_middle(&mut renderer, buffer);
        });
        objc::rc::autoreleasepool(|| {
            renderer
                .render_scene_to_image(&filled_scene(blue()), device_size(64, 64))
                .expect("draw a later frame");
        });

        // SAFETY: `surface` holds the reference taken above.
        unsafe {
            let left = CFGetRetainCount(surface) - 1;
            CFRelease(surface);
            left
        }
    }

    #[test]
    fn should_keep_a_painted_surface_in_use_until_its_frame_completes() {
        #[link(name = "IOSurface", kind = "framework")]
        unsafe extern "C" {
            fn IOSurfaceGetUseCount(surface: core_foundation::base::CFTypeRef) -> i32;
        }
        let mut renderer = headless_renderer();
        let buffer =
            create_metal_surface_pixel_buffer(kCVPixelFormatType_32BGRA, 64, 64).expect("buffer");
        // SAFETY: the IOSurface lives as long as `buffer`, which outlives every use below.
        let use_count = || unsafe {
            IOSurfaceGetUseCount(
                core_video::pixel_buffer_io_surface::CVPixelBufferGetIOSurface(
                    buffer.as_concrete_TypeRef(),
                ) as _,
            )
        };
        let idle = use_count();
        let frame = px_bounds(0.0, 0.0, 64.0, 64.0);
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: frame,
            content_mask: ContentMask { bounds: frame },
            corner_radii: Corners::default(),
            opacity: 1.0,
            image_buffer: buffer.clone(),
        });
        scene.finish();
        let descriptor = metal::TextureDescriptor::new();
        descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        descriptor.set_width(64);
        descriptor.set_height(64);
        descriptor.set_usage(MTLTextureUsage::RenderTarget);
        let target = renderer.device.new_texture(&descriptor);

        let _pending = renderer
            .render_frame(&scene, &target, device_size(64, 64), ScratchSet::Window)
            .expect("encode a frame");

        assert!(use_count() > idle, "{} should exceed {idle}", use_count());
    }

    #[test]
    fn should_let_a_painted_bgra_surface_go_once_a_later_frame_is_drawn() {
        assert_eq!(references_left_after_painting(kCVPixelFormatType_32BGRA), 0);
    }

    #[test]
    fn should_let_a_painted_video_surface_go_once_a_later_frame_is_drawn() {
        assert_eq!(
            references_left_after_painting(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
            0
        );
    }

    /// Builds a mock coding-session view out of plain quads (no text system): a
    /// title bar with a "working" status dot, transcript lines, a syntax-tinted
    /// code block, and a prompt bar — enough silhouette that the shrunk-down
    /// miniature is recognizably the same view.
    fn build_mock_session_view(scene: &mut Scene) {
        let bg = Hsla {
            h: 0.62,
            s: 0.22,
            l: 0.12,
            a: 1.0,
        };
        let title = Hsla {
            h: 0.62,
            s: 0.40,
            l: 0.26,
            a: 1.0,
        };
        let working = Hsla {
            h: 0.58,
            s: 0.85,
            l: 0.55,
            a: 1.0,
        };
        let text = Hsla {
            h: 0.0,
            s: 0.0,
            l: 0.72,
            a: 1.0,
        };
        let dim = Hsla {
            h: 0.0,
            s: 0.0,
            l: 0.45,
            a: 1.0,
        };
        let user = Hsla {
            h: 0.62,
            s: 0.5,
            l: 0.30,
            a: 1.0,
        };
        let code_bg = Hsla {
            h: 0.62,
            s: 0.30,
            l: 0.07,
            a: 1.0,
        };
        let green = Hsla {
            h: 0.33,
            s: 0.55,
            l: 0.55,
            a: 1.0,
        };
        let orange = Hsla {
            h: 0.07,
            s: 0.70,
            l: 0.58,
            a: 1.0,
        };
        let purple = Hsla {
            h: 0.78,
            s: 0.45,
            l: 0.62,
            a: 1.0,
        };
        let prompt = Hsla {
            h: 0.62,
            s: 0.28,
            l: 0.17,
            a: 1.0,
        };

        quad(scene, 0.0, 0.0, 960.0, 720.0, bg);
        quad(scene, 0.0, 0.0, 960.0, 56.0, title);
        quad(scene, 24.0, 18.0, 20.0, 20.0, working);
        quad(scene, 60.0, 22.0, 220.0, 12.0, text);
        quad(scene, 32.0, 92.0, 540.0, 14.0, text);
        quad(scene, 32.0, 120.0, 620.0, 14.0, dim);
        quad(scene, 32.0, 148.0, 460.0, 14.0, dim);
        quad(scene, 32.0, 192.0, 720.0, 26.0, user);
        quad(scene, 44.0, 199.0, 360.0, 12.0, text);
        quad(scene, 32.0, 246.0, 896.0, 250.0, code_bg);
        quad(scene, 52.0, 268.0, 120.0, 12.0, purple);
        quad(scene, 184.0, 268.0, 240.0, 12.0, text);
        quad(scene, 72.0, 298.0, 180.0, 12.0, green);
        quad(scene, 268.0, 298.0, 320.0, 12.0, dim);
        quad(scene, 72.0, 328.0, 300.0, 12.0, orange);
        quad(scene, 72.0, 358.0, 220.0, 12.0, green);
        quad(scene, 304.0, 358.0, 180.0, 12.0, dim);
        quad(scene, 52.0, 388.0, 140.0, 12.0, purple);
        quad(scene, 72.0, 418.0, 380.0, 12.0, text);
        quad(scene, 72.0, 448.0, 260.0, 12.0, orange);
        quad(scene, 32.0, 520.0, 580.0, 14.0, text);
        quad(scene, 32.0, 548.0, 500.0, 14.0, dim);
        quad(scene, 32.0, 632.0, 896.0, 52.0, prompt);
        quad(scene, 48.0, 651.0, 16.0, 16.0, working);
        quad(scene, 76.0, 653.0, 300.0, 12.0, dim);
    }

    /// Opt-in visual artifact (set `KCODE_PROOF_DUMP=1`): renders the mock view
    /// once into a BGRA surface, then paints that *same* surface as a maximized
    /// panel plus a 2x2 grid of shrunk tiles, and writes the composite PNG. Every
    /// tile is the whole view uniformly scaled down — the Exposé/Mission-Control
    /// effect — proving it visually, not just by pixel assertions.
    #[test]
    fn dump_thumbnail_proof_png() {
        if std::env::var("KCODE_PROOF_DUMP").is_err() {
            return;
        }

        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);

        let view_size = size(DevicePixels::from(960), DevicePixels::from(720));
        let mut view = Scene::default();
        build_mock_session_view(&mut view);
        view.finish();
        let surface = renderer
            .render_scene_to_surface(&view, view_size, 1)
            .expect("render mock session view to surface");

        let canvas = size(DevicePixels::from(1280), DevicePixels::from(640));
        let mut composed = Scene::default();
        composed.insert_primitive(solid_quad(
            px_bounds(0.0, 0.0, 1280.0, 640.0),
            Hsla {
                h: 0.62,
                s: 0.15,
                l: 0.05,
                a: 1.0,
            },
        ));
        let mut paint = |x: f32, y: f32, w: f32, h: f32| {
            let b = px_bounds(x, y, w, h);
            composed.insert_primitive(PaintSurface {
                order: 0,
                bounds: b,
                content_mask: ContentMask { bounds: b },
                corner_radii: Corners::default(),
                opacity: 1.0,
                image_buffer: surface.clone(),
            });
        };
        // Maximized panel (left) + a 2x2 grid of live miniatures (right), all 4:3.
        paint(40.0, 56.0, 700.0, 525.0);
        paint(780.0, 56.0, 230.0, 172.0);
        paint(1030.0, 56.0, 230.0, 172.0);
        paint(780.0, 250.0, 230.0, 172.0);
        paint(1030.0, 250.0, 230.0, 172.0);
        drop(paint);
        composed.finish();

        let image = renderer
            .render_scene_to_image(&composed, canvas)
            .expect("compose maximized panel + tiles");
        let out = "/tmp/kcode_m1_thumbnail_proof.png";
        image.save(out).expect("save proof png");
        println!("WROTE {out} ({}x{})", image.width(), image.height());
    }

    /// A 64x64 NV12 surface: Y=180 everywhere, Cb=Cr=128 (neutral) → a light gray.
    fn light_gray_nv12_surface() -> CVPixelBuffer {
        let (w, h) = (64usize, 64usize);
        let yuv =
            create_metal_surface_pixel_buffer(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, w, h)
                .expect("create nv12 buffer");
        unsafe {
            assert_eq!(yuv.lock_base_address(0), 0, "lock nv12 base address");
            // Plane 0: luma, full resolution, one byte per pixel.
            let y_ptr = yuv.get_base_address_of_plane(0) as *mut u8;
            let y_stride = yuv.get_bytes_per_row_of_plane(0);
            for row in 0..yuv.get_height_of_plane(0) {
                let line = y_ptr.add(row * y_stride);
                for col in 0..yuv.get_width_of_plane(0) {
                    *line.add(col) = 180;
                }
            }
            // Plane 1: chroma, half resolution, interleaved Cb,Cr (two bytes each).
            let c_ptr = yuv.get_base_address_of_plane(1) as *mut u8;
            let c_stride = yuv.get_bytes_per_row_of_plane(1);
            for row in 0..yuv.get_height_of_plane(1) {
                let line = c_ptr.add(row * c_stride);
                for col in 0..yuv.get_width_of_plane(1) {
                    *line.add(col * 2) = 128;
                    *line.add(col * 2 + 1) = 128;
                }
            }
            assert_eq!(yuv.unlock_base_address(0), 0, "unlock nv12 base address");
        }
        yuv
    }

    /// A blue frame with `surface` painted over it in a 64x64 box at (32,32), with corners of
    /// `corner` in size and at `opacity`.
    fn paint_over_blue(
        renderer: &mut MetalRenderer,
        surface: CVPixelBuffer,
        corner: f32,
        opacity: f32,
    ) -> image::RgbaImage {
        let frame = size(DevicePixels::from(128), DevicePixels::from(128));
        let box_bounds = px_bounds(32.0, 32.0, 64.0, 64.0);
        let blue = Hsla {
            h: 240.0 / 360.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(px_bounds(0.0, 0.0, 128.0, 128.0), blue));
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: box_bounds,
            content_mask: ContentMask { bounds: box_bounds },
            corner_radii: Corners::all(ScaledPixels(corner)),
            opacity,
            image_buffer: surface,
        });
        scene.finish();
        renderer
            .render_scene_to_image(&scene, frame)
            .expect("render the surface over blue")
    }

    fn is_blue(pixel: &image::Rgba<u8>) -> bool {
        pixel.0[2] > 180 && pixel.0[0] < 80 && pixel.0[1] < 80
    }

    fn is_red(pixel: &image::Rgba<u8>) -> bool {
        pixel.0[0] > 180 && pixel.0[1] < 80 && pixel.0[2] < 80
    }

    /// A 64x64 single-plane BGRA surface of solid red, as `render_scene_to_surface` makes one.
    fn red_bgra_surface(renderer: &mut MetalRenderer) -> CVPixelBuffer {
        let red = Hsla {
            h: 0.0,
            s: 1.0,
            l: 0.5,
            a: 1.0,
        };
        let mut source = Scene::default();
        source.insert_primitive(solid_quad(px_bounds(0.0, 0.0, 64.0, 64.0), red));
        source.finish();
        let frame = size(DevicePixels::from(64), DevicePixels::from(64));
        renderer
            .render_scene_to_surface(&source, frame, 1)
            .expect("render the red surface")
    }

    #[test]
    fn should_leave_the_corners_of_a_rounded_bgra_surface_to_what_lies_under_it() {
        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);
        let surface = red_bgra_surface(&mut renderer);

        let rendered = paint_over_blue(&mut renderer, surface, 16.0, 1.0);

        for (x, y) in [(33, 33), (94, 33), (33, 94), (94, 94)] {
            let corner = rendered.get_pixel(x, y);
            assert!(is_blue(corner), "the corner at {x},{y} shows {corner:?}");
        }
        for (x, y) in [(64, 64), (64, 32), (32, 64), (95, 64), (64, 95)] {
            let inside = rendered.get_pixel(x, y);
            assert!(is_red(inside), "the surface at {x},{y} shows {inside:?}");
        }
    }

    #[test]
    fn should_leave_the_corners_of_a_rounded_yuv_surface_to_what_lies_under_it() {
        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);

        let rendered = paint_over_blue(&mut renderer, light_gray_nv12_surface(), 16.0, 1.0);

        let is_gray = |pixel: &image::Rgba<u8>| {
            let [r, g, b, _] = pixel.0;
            r.min(g).min(b) > 100 && r.max(g).max(b) - r.min(g).min(b) < 50
        };
        for (x, y) in [(33, 33), (94, 33), (33, 94), (94, 94)] {
            let corner = rendered.get_pixel(x, y);
            assert!(is_blue(corner), "the corner at {x},{y} shows {corner:?}");
        }
        for (x, y) in [(64, 64), (64, 32), (32, 64), (95, 64), (64, 95)] {
            let inside = rendered.get_pixel(x, y);
            assert!(is_gray(inside), "the surface at {x},{y} shows {inside:?}");
        }
    }

    #[test]
    fn should_let_what_lies_under_a_bgra_surface_show_through_by_its_opacity() {
        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);
        let surface = red_bgra_surface(&mut renderer);

        let rendered = paint_over_blue(&mut renderer, surface, 0.0, 0.5);

        // Half red over blue: both show, near half strength each.
        let [r, _, b, _] = rendered.get_pixel(64, 64).0;
        assert!(
            (100..=160).contains(&r) && (100..=160).contains(&b),
            "the half-opaque red surface over blue shows {r}, _, {b}"
        );
    }

    #[test]
    fn should_let_what_lies_under_a_yuv_surface_show_through_by_its_opacity() {
        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);

        let rendered = paint_over_blue(&mut renderer, light_gray_nv12_surface(), 0.0, 0.5);

        // Half light gray over blue: blue leads, and the gray lifts red off blue's zero.
        let [r, _, b, _] = rendered.get_pixel(64, 64).0;
        assert!(
            (60..=130).contains(&r) && b > r + 60,
            "the half-opaque gray surface over blue shows {r}, _, {b}"
        );
    }

    /// Regression smoke test for the YUV branch of `draw_surfaces` (the path the
    /// BGRA work refactored): build an NV12 (4:2:0 biplanar) surface with a known
    /// luma + neutral chroma, paint it scaled into a box, and assert the box
    /// renders a light gray while the surround stays black — proving the YUV
    /// branch still routes, samples both planes, and converts to RGB.
    #[test]
    fn paints_a_yuv_biplanar_surface_through_the_yuv_branch() {
        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool);
        let yuv = light_gray_nv12_surface();

        let frame = size(DevicePixels::from(128), DevicePixels::from(128));
        let box_bounds = px_bounds(32.0, 32.0, 64.0, 64.0);
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: box_bounds,
            content_mask: ContentMask { bounds: box_bounds },
            corner_radii: Corners::default(),
            opacity: 1.0,
            image_buffer: yuv,
        });
        scene.finish();

        let rendered = renderer
            .render_scene_to_image(&scene, frame)
            .expect("render the painted nv12 surface");

        // Inside the box: a light, roughly-neutral gray.
        let inside = rendered.get_pixel(64, 64);
        let [r, g, b, _] = inside.0;
        let lo = r.min(g).min(b);
        let hi = r.max(g).max(b);
        assert!(lo > 100, "box should be a light gray, got {inside:?}");
        assert!(
            hi - lo < 50,
            "box should be roughly neutral, got {inside:?}"
        );
        // Outside the box stays black.
        let outside = rendered.get_pixel(8, 8);
        assert!(
            outside.0[0] < 40 && outside.0[1] < 40 && outside.0[2] < 40,
            "outside the box should be black, got {outside:?}"
        );
    }
}
