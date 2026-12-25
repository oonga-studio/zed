// GPUI wgpu visual-parity effect shaders:
// - Backdrop blur (48-tap Vogel-disk Gaussian with rounded-rect SDF mask)
// - Fullscreen scene vertical-flip capture (for Shadertoy iChannel0) and straight blit
// - Off-tree captured surface compositing (rounded-rect SDF mask + opacity)
// - Generic bounded/fullscreen vertex stage for naga-translated ShaderPass fragment shaders

struct EffectParams {
    bounds_origin: vec2<f32>,
    bounds_size: vec2<f32>,
    mask_origin: vec2<f32>,
    mask_size: vec2<f32>,
    corner_radii: vec4<f32>, // top_left, top_right, bottom_right, bottom_left
    viewport_size: vec2<f32>,
    param0: f32, // blur_radius for backdrop blur, opacity for captured surface
    param1: f32, // unused / padding
}

@group(0) @binding(0) var<uniform> effect: EffectParams;
@group(0) @binding(1) var t_effect: texture_2d<f32>;
@group(0) @binding(2) var s_effect: sampler;

fn effect_to_ndc(pos: vec2<f32>, viewport_size: vec2<f32>) -> vec4<f32> {
    let ndc = pos / viewport_size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    return vec4<f32>(ndc, 0.0, 1.0);
}

fn effect_clip_distances(pos: vec2<f32>, mask_origin: vec2<f32>, mask_size: vec2<f32>) -> vec4<f32> {
    let tl = pos - mask_origin;
    let br = mask_origin + mask_size - pos;
    return vec4<f32>(tl.x, br.x, tl.y, br.y);
}

fn effect_pick_corner_radius(center_to_point: vec2<f32>, radii: vec4<f32>) -> f32 {
    if (center_to_point.x < 0.0) {
        if (center_to_point.y < 0.0) {
            return radii.x;
        } else {
            return radii.w;
        }
    } else {
        if (center_to_point.y < 0.0) {
            return radii.y;
        } else {
            return radii.z;
        }
    }
}

fn effect_quad_sdf(
    point: vec2<f32>,
    origin: vec2<f32>,
    size: vec2<f32>,
    radii: vec4<f32>,
) -> f32 {
    let half_size = size * 0.5;
    let center_to_point = point - (origin + half_size);
    let corner_radius = effect_pick_corner_radius(center_to_point, radii);
    let corner_to_point = abs(center_to_point) - half_size + vec2<f32>(corner_radius, corner_radius);
    let clamped = max(corner_to_point, vec2<f32>(0.0, 0.0));
    return length(clamped) + min(max(corner_to_point.x, corner_to_point.y), 0.0) - corner_radius;
}

// --- Backdrop blur (48-tap Vogel-disk Gaussian matching gpui_apple) ---

struct BackdropBlurVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) clip_distances: vec4<f32>,
}

@vertex
fn vs_backdrop_blur(@builtin(vertex_index) vertex_id: u32) -> BackdropBlurVarying {
    let unit = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let screen_pos = effect.bounds_origin + unit * effect.bounds_size;
    var out: BackdropBlurVarying;
    out.position = effect_to_ndc(screen_pos, effect.viewport_size);
    out.uv = screen_pos / effect.viewport_size;
    out.clip_distances = effect_clip_distances(screen_pos, effect.mask_origin, effect.mask_size);
    return out;
}

@fragment
fn fs_backdrop_blur(input: BackdropBlurVarying) -> @location(0) vec4<f32> {
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let dims = vec2<f32>(textureDimensions(t_effect, 0));
    let texel = vec2<f32>(1.0, 1.0) / max(dims, vec2<f32>(1.0, 1.0));
    let radius = max(effect.param0, 1.0);
    let sigma = radius * 0.5;
    let two_sigma2 = 2.0 * sigma * sigma;
    let golden_angle: f32 = 2.39996323;
    let taps: i32 = 48;

    var accum = textureSampleLevel(t_effect, s_effect, input.uv, 0.0).rgb;
    var weight_sum: f32 = 1.0;

    for (var i: i32 = 0; i < taps; i = i + 1) {
        let fi = f32(i);
        let t = (fi + 0.5) / f32(taps);
        let r = radius * sqrt(t);
        let theta = fi * golden_angle;
        let offset = vec2<f32>(cos(theta), sin(theta)) * r * texel;
        let w = exp(-(r * r) / two_sigma2);
        accum += textureSampleLevel(t_effect, s_effect, input.uv + offset, 0.0).rgb * w;
        weight_sum += w;
    }

    let blurred = accum / weight_sum;
    let distance = effect_quad_sdf(
        input.position.xy,
        effect.bounds_origin,
        effect.bounds_size,
        effect.corner_radii,
    );
    let mask = clamp(0.5 - distance, 0.0, 1.0);
    return vec4<f32>(blurred, 1.0) * mask;
}

// --- Fullscreen scene vertical flip (for Shadertoy iChannel0) & straight blit ---

struct FullscreenVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_scene_flip(@builtin(vertex_index) vertex_id: u32) -> FullscreenVarying {
    let unit = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    var out: FullscreenVarying;
    out.position = vec4<f32>(unit.x * 2.0 - 1.0, 1.0 - unit.y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(unit.x, 1.0 - unit.y);
    return out;
}

@vertex
fn vs_scene_blit(@builtin(vertex_index) vertex_id: u32) -> FullscreenVarying {
    let unit = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    var out: FullscreenVarying;
    out.position = vec4<f32>(unit.x * 2.0 - 1.0, 1.0 - unit.y * 2.0, 0.0, 1.0);
    out.uv = unit;
    return out;
}

@fragment
fn fs_scene_copy(input: FullscreenVarying) -> @location(0) vec4<f32> {
    return textureSampleLevel(t_effect, s_effect, input.uv, 0.0);
}

// --- Off-tree captured surface compositing ---

struct CapturedSurfaceVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) clip_distances: vec4<f32>,
}

@vertex
fn vs_captured_surface(@builtin(vertex_index) vertex_id: u32) -> CapturedSurfaceVarying {
    let unit = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let screen_pos = effect.bounds_origin + unit * effect.bounds_size;
    var out: CapturedSurfaceVarying;
    out.position = effect_to_ndc(screen_pos, effect.viewport_size);
    out.uv = unit;
    out.clip_distances = effect_clip_distances(screen_pos, effect.mask_origin, effect.mask_size);
    return out;
}

@fragment
fn fs_captured_surface(input: CapturedSurfaceVarying) -> @location(0) vec4<f32> {
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let sample = textureSampleLevel(t_effect, s_effect, input.uv, 0.0);
    let distance = effect_quad_sdf(
        input.position.xy,
        effect.bounds_origin,
        effect.bounds_size,
        effect.corner_radii,
    );
    let coverage = clamp(0.5 - distance, 0.0, 1.0) * effect.param0;
    return sample * coverage;
}

// --- Generic vertex stage for naga-translated ShaderPass fragment shaders ---
// Bound at @group(1) @binding(0) so @group(0) stays reserved for Shadertoy fragment bindings.

struct ShaderPassBounds {
    bounds_origin: vec2<f32>,
    bounds_size: vec2<f32>,
    viewport_size: vec2<f32>,
    pad: vec2<f32>,
}

@group(1) @binding(0) var<uniform> shader_pass_bounds: ShaderPassBounds;

@vertex
fn vs_shader_pass(@builtin(vertex_index) vertex_id: u32) -> @builtin(position) vec4<f32> {
    let unit = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let screen_pos = shader_pass_bounds.bounds_origin + unit * shader_pass_bounds.bounds_size;
    return effect_to_ndc(screen_pos, shader_pass_bounds.viewport_size);
}
