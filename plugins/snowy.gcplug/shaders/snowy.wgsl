// Snowy — falling snow filter (`plugins/snowy.gcplug`).
//
// Three snow populations, all recomputed from `time_sec` each frame; Tier-1 is
// stateless, so nothing is stored between frames:
//   far    — gated by (1 - person), disappears behind the matted silhouette
//   near   — ungated, drawn over the viewer, larger and softer
//   landed — clumped rim on upward-facing silhouette boundary pixels
//
// Flakes are procedural discs placed by hashing a pixel-space cell grid, so the
// shader is zero-loop and O(1) per pixel. Wind is a coordinate *warp* applied
// before the cell lookup and scaled per depth layer, which is what produces
// parallax: the same gust sweeps near flakes further than far flakes.
//
// Uniform layout mirrors `Tier1UniformHeader` (32 B, uniform.rs) followed by the
// manifest params in index order under WGSL std140 rules:
//   0..32:  Tier1UniformHeader (asset_slice at 28..32)
//   32..36: density (f32)
//   36..40: wind (f32)
//   40..44: gust (f32)
//   44..48: flake_size (f32)
//   48..52: fall_speed (f32)
//   52..56: landed (f32)
// Total struct size rounds up to 64 B.
//
// Bindings — the frozen Tier-1 filter contract (lint.rs Stage C). No `@group(1)`:
// this plugin declares no `[[assets]]`, so the asset binding is not present.
//   0: `uniforms`        uniform, 64 B
//   1: `src_tex`         texture_2d<f32> (ping-pong source, sRGB)
//   2: `cam_tex`         texture_2d<f32> (read-only camera_base; declared for
//                        the binding contract, not sampled by this filter)
//   3: `mask_tex`        texture_2d<f32> (256x256 matting mask, output-aligned)
//   4: `linear_sampler`  sampler (filtering; non-comparison)

struct SnowyUniforms {
    // Tier1UniformHeader (32 B) — see greencam-plugin::uniform.
    dt_sec: f32,
    time_sec: f32,
    width: f32,
    height: f32,
    opacity: f32,
    scope: u32,
    matte_threshold: f32,
    asset_slice: u32,
    // Manifest params, index order, std140 (rounds to 64 B total).
    density: f32,
    wind: f32,
    gust: f32,
    flake_size: f32,
    fall_speed: f32,
    landed: f32,
}

@group(0) @binding(0) var<uniform> uniforms: SnowyUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var cam_tex: texture_2d<f32>;
@group(0) @binding(3) var mask_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

// Exact IEC 61966-2-1 sRGB EOTF (piecewise, linear-segment threshold 0.04045).
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Exact IEC 61966-2-1 inverse sRGB EOTF (piecewise, threshold 0.0031308).
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let hi = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) * 1.055 - 0.055;
    let lo = c * 12.92;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// Fullscreen triangle covering the whole target at whatever scale the pass
// runs (full / 0.5x / 0.25x scratch) — same convention as `filter_builtin.wgsl`.
const TRIANGLE_XY: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
);

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let xy = TRIANGLE_XY[index];
    var out: VertexOut;
    out.position = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = xy;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Same `1.0 - uv.y` v-flip convention as every built-in pass.
    let uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    let src = textureSample(src_tex, linear_sampler, uv);
    let src_lin = srgb_to_linear(src.rgb);

    // Passthrough skeleton: no snow yet. Params are declared so the 64 B
    // uniform layout is locked by the load-time lint.
    return vec4<f32>(linear_to_srgb(src_lin), src.a);
}