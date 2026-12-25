use crate::{
    App, Bounds, Element, ElementId, GlobalElementId, InspectorElementId, IntoElement, LayoutId,
    ObjectFit, Pixels, Style, StyleRefinement, Styled, Window,
};
#[cfg(target_os = "macos")]
use core_video::pixel_buffer::CVPixelBuffer;
use refineable::Refineable;

/// An opaque GPU-backed off-tree render target handle produced by
/// [`Window::render_view_to_surface`] on non-macOS platforms (e.g. `gpui_wgpu` / `gpui_windows`).
#[cfg(not(target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedSurface {
    /// Renderer-owned capture identifier (typically the captured view's `EntityId::as_u64`).
    pub id: u64,
    /// Surface width in device pixels.
    pub width: u32,
    /// Surface height in device pixels.
    pub height: u32,
}

/// A source of a surface's content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfaceSource {
    /// A macOS image buffer from CoreVideo
    #[cfg(target_os = "macos")]
    Surface(CVPixelBuffer),
    /// A renderer-owned GPU surface texture on non-macOS backends.
    #[cfg(not(target_os = "macos"))]
    Captured(CapturedSurface),
}

#[cfg(target_os = "macos")]
impl From<CVPixelBuffer> for SurfaceSource {
    fn from(value: CVPixelBuffer) -> Self {
        SurfaceSource::Surface(value)
    }
}

#[cfg(not(target_os = "macos"))]
impl From<CapturedSurface> for SurfaceSource {
    fn from(value: CapturedSurface) -> Self {
        SurfaceSource::Captured(value)
    }
}

/// A surface element.
pub struct Surface {
    source: SurfaceSource,
    object_fit: ObjectFit,
    style: StyleRefinement,
}

/// Create a new surface element.
pub fn surface(source: impl Into<SurfaceSource>) -> Surface {
    Surface {
        source: source.into(),
        object_fit: ObjectFit::Contain,
        style: Default::default(),
    }
}

impl Surface {
    /// Set the object fit for the image.
    pub fn object_fit(mut self, object_fit: ObjectFit) -> Self {
        self.object_fit = object_fit;
        self
    }
}

impl Element for Surface {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.refine(&self.style);
        let layout_id = window.request_layout(style, [], cx);
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Self::PrepaintState {
    }

    fn paint(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        _: &mut Self::PrepaintState,
        window: &mut Window,
        _: &mut App,
    ) {
        match &self.source {
            #[cfg(target_os = "macos")]
            SurfaceSource::Surface(surface) => {
                let size = crate::size(surface.get_width().into(), surface.get_height().into());
                let new_bounds = self.object_fit.get_bounds(bounds, size);
                let mut style = Style::default();
                style.refine(&self.style);
                let corner_radii = style.corner_radii.to_pixels(window.rem_size());
                window.with_element_opacity(style.opacity, |window| {
                    window.paint_surface(new_bounds, corner_radii, surface.clone())
                });
            }
            #[cfg(not(target_os = "macos"))]
            SurfaceSource::Captured(captured) => {
                let size = crate::size(
                    crate::DevicePixels(captured.width as i32),
                    crate::DevicePixels(captured.height as i32),
                );
                let new_bounds = self.object_fit.get_bounds(bounds, size);
                let mut style = Style::default();
                style.refine(&self.style);
                let corner_radii = style.corner_radii.to_pixels(window.rem_size());
                window.with_element_opacity(style.opacity, |window| {
                    window.paint_surface(new_bounds, corner_radii, *captured)
                });
            }
        }
    }
}

impl IntoElement for Surface {
    type Element = Self;

    fn into_element(self) -> Self::Element {
        self
    }
}

impl Styled for Surface {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::{
        AnyElement, PaintSurface, ParentElement, Pixels, ScaledPixels, TestAppContext, div, point,
        px, size,
    };
    use core_video::pixel_buffer::kCVPixelFormatType_32BGRA;

    /// What a 100x100 surface is painted as where `place` puts it, and the window's scale, which
    /// its sizes are in.
    fn painted_surface(
        place: impl Fn(Surface) -> AnyElement + 'static,
        cx: &mut TestAppContext,
    ) -> (PaintSurface, f32) {
        let buffer = CVPixelBuffer::new(kCVPixelFormatType_32BGRA, 100, 100, None)
            .expect("a pixel buffer for the test");
        let window = cx.add_empty_window();
        window.draw(
            point(px(0.), px(0.)),
            size(px(100.), px(100.)),
            move |_, _| place(surface(buffer.clone()).size_full()),
        );
        window.update(|window, _| {
            let painted = window
                .rendered_frame
                .scene
                .surfaces
                .last()
                .expect("the surface was painted");
            (painted.clone(), window.scale_factor())
        })
    }

    /// The top-left corner size a 100x100 surface is painted with under `style`, and the window's
    /// scale, which that size is in.
    fn painted_corner(
        style: impl Fn(Surface) -> Surface + 'static,
        cx: &mut TestAppContext,
    ) -> (ScaledPixels, f32) {
        let (painted, scale) =
            painted_surface(move |surface| style(surface).into_any_element(), cx);
        (painted.corner_radii.top_left, scale)
    }

    #[crate::test]
    fn should_paint_a_surface_at_the_opacity_of_the_element_it_is_in(cx: &mut TestAppContext) {
        let (painted, _) = painted_surface(
            |surface| {
                div()
                    .size_full()
                    .opacity(0.4)
                    .child(surface)
                    .into_any_element()
            },
            cx,
        );
        assert_eq!(painted.opacity, 0.4);
    }

    #[crate::test]
    fn should_paint_a_surface_at_the_opacity_of_its_style(cx: &mut TestAppContext) {
        let (painted, _) = painted_surface(|surface| surface.opacity(0.4).into_any_element(), cx);
        assert_eq!(painted.opacity, 0.4);
    }

    #[crate::test]
    fn should_paint_a_surface_opaque_when_nothing_fades_it(cx: &mut TestAppContext) {
        let (painted, _) = painted_surface(|surface| surface.into_any_element(), cx);
        assert_eq!(painted.opacity, 1.0);
    }

    fn scaled(size: f32, scale: f32) -> ScaledPixels {
        Pixels::from(size).scale(scale)
    }

    #[crate::test]
    fn should_paint_a_surface_with_the_corner_size_of_its_style(cx: &mut TestAppContext) {
        let (corner, scale) = painted_corner(|surface| surface.rounded(px(10.)), cx);
        assert_eq!(corner, scaled(10., scale));
    }

    #[crate::test]
    fn should_paint_a_surface_square_when_its_style_names_no_corner_size(cx: &mut TestAppContext) {
        let (corner, scale) = painted_corner(|surface| surface, cx);
        assert_eq!(corner, scaled(0., scale));
    }

    #[crate::test]
    fn should_keep_a_surfaces_corners_within_half_its_size(cx: &mut TestAppContext) {
        let (corner, scale) = painted_corner(|surface| surface.rounded(px(500.)), cx);
        assert_eq!(corner, scaled(50., scale));
    }
}
