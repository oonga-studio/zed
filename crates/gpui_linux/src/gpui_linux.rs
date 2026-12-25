#![cfg(any(target_os = "linux", target_os = "freebsd"))]
mod linux;

pub use linux::current_platform;

#[cfg(all(
    feature = "gpui_wgpu",
    any(test, feature = "test-support", feature = "bench-support")
))]
pub fn current_headless_renderer() -> Option<Box<dyn gpui::PlatformHeadlessRenderer>> {
    match gpui_wgpu::WgpuHeadlessRenderer::new() {
        Ok(renderer) => Some(Box::new(renderer)),
        Err(err) => {
            log::warn!("failed to create WgpuHeadlessRenderer: {err:#}");
            None
        }
    }
}
