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

// Per-cell pseudo-random pair. Pure arithmetic, no lookup table, no storage.
fn hash21(p: vec2<f32>) -> f32 {
    let s = sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453;
    return fract(s);
}

fn hash2(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(hash21(p), hash21(p + vec2<f32>(37.71, 61.13)));
}

// Coverage 0.0..=1.0 for the single flake in the cell containing `px`.
// `softness` is the inner edge of the smoothstep, so a LOWER value widens the
// transition band: far flakes pass 0.55 (crisp), near flakes 0.35 (soft, read
// as out-of-focus). Radius is clamped to 0.45 of the cell so a large
// `flake_size` at low `density` cannot merge neighbouring discs into a wash.
fn flake_disc(
    px: vec2<f32>,
    cell: f32,
    radius: f32,
    drift: vec2<f32>,
    t: f32,
    seed: f32,
    wiggle_amp: f32,
    softness: f32,
) -> f32 {
    let safe_cell = max(cell, 1.0);
    // Subtract, not add: `px.y` grows downward, and a feature at constant `p`
    // sits at `px = p * cell + drift`, so a positive drift.y moves snow down.
    let p = (px - drift) / safe_cell;
    let c = floor(p);
    let f = fract(p);
    let h = hash2(c + vec2<f32>(seed, seed * 7.31));

    var center = h;
    // Per-flake sway; the phase comes from the same hash so flakes disagree.
    center.x = center.x + (sin(t * 2.3 + h.y * 6.2831853) * wiggle_amp) / safe_cell;

    let d = length(f - center);
    let r = clamp(radius / safe_cell, 0.001, 0.45);
    // WGSL leaves smoothstep undefined when edge0 >= edge1, so invert instead.
    return 1.0 - smoothstep(r * softness, r, d);
}

// Ambient wind, in pixels. Returned as vec2 so callers add it straight onto a
// fall-drift vector; .y is always 0 (wind is horizontal).
//
// Both scales are tuned against the 120 px/s fall rate rather than against each
// other, so wind reads as wind: sway peaks near 0.3x fall speed at the default
// slider and a full gust near 1.7x. Anything much smaller and the flakes just
// lean — the horizontal travel is lost under the vertical fall.
fn wind_envelope(t: f32, wind: f32, gust: f32) -> vec2<f32> {
    // Two detuned sines, so the beat never quite repeats.
    let sway = wind * (0.6 * sin(0.37 * t) + 0.4 * sin(0.91 * t + 1.7));
    // Gust: one carrier, so a burst is never cancelled by an out-of-phase gate.
    // pow(_, 2) gives a ~4 s blow every ~14 s. The surge only modulates depth —
    // its 0.55 floor means a gust is always present, never fully absent.
    let carrier = max(sin(0.45 * t), 0.0);
    let surge = 0.55 + 0.45 * max(sin(0.09 * t + 0.7), 0.0);
    let gust_px = gust * carrier * carrier * surge;
    return vec2<f32>(sway * 180.0 + gust_px * 500.0, 0.0);
}

// Clumped weight on upward-facing silhouette boundary pixels. `person` is passed
// in so the matte is not sampled twice per pixel. The rim is modulated by a
// low-frequency wave because a crisp traced line shimmers as the 256x256 matte
// jitters frame to frame.
fn landed_coverage(uv: vec2<f32>, person: f32) -> f32 {
    let denom = max(1.0 - uniforms.matte_threshold, 1e-3);
    // uv.y = 0 is the top row, so "above" means a smaller uv.y. Offsets are in
    // mask texels (the mask is 256x256) so the band is resolution-stable.
    let uv_band = clamp(uv - vec2<f32>(0.0, 3.0 / 256.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let m_band = textureSample(mask_tex, linear_sampler, uv_band).r;
    let band_person = clamp((m_band - uniforms.matte_threshold) / denom, 0.0, 1.0);

    let thin = person * (1.0 - band_person);
    if (thin <= 0.0) {
        return 0.0;
    }

    // Up-facing gate. A vertical side of the head also satisfies `thin`, but
    // ten texels further up it is still inside the silhouette. Only a genuinely
    // top-facing boundary — crown, shoulder, nose bridge — has open background
    // that far above, so this is what keeps snow off vertical walls.
    let uv_up = clamp(uv - vec2<f32>(0.0, 10.0 / 256.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let m_up = textureSample(mask_tex, linear_sampler, uv_up).r;
    let up_person = clamp((m_up - uniforms.matte_threshold) / denom, 0.0, 1.0);

    let top = thin * (1.0 - up_person);
    if (top <= 0.0) {
        return 0.0;
    }

    let px = uv * vec2<f32>(uniforms.width, uniforms.height);
    let clump = 0.55 + 0.45 * sin(px.x * 0.06 + hash21(floor(px / 18.0)) * 6.2831853);
    return top * clump;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Same `1.0 - uv.y` v-flip convention as every built-in pass.
    let uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    let src = textureSample(src_tex, linear_sampler, uv);
    var out_lin = srgb_to_linear(src.rgb);

    let t = uniforms.time_sec;
    let px = uv * vec2<f32>(uniforms.width, uniforms.height);

    // Output-aligned matting silhouette with threshold remap.
    let m = textureSample(mask_tex, linear_sampler, uv).r;
    let denom = max(1.0 - uniforms.matte_threshold, 1e-3);
    let person = clamp((m - uniforms.matte_threshold) / denom, 0.0, 1.0);

    let windv = wind_envelope(t, uniforms.wind, uniforms.gust);
    let fall = t * uniforms.fall_speed * 120.0;
    let density = clamp(uniforms.density, 0.0, 1.0);

    // Far: small, sharp, slow, and eaten by the silhouette.
    let far_cell = mix(88.0, 48.0, density);
    let far_r = min(uniforms.flake_size * 3.5, far_cell * 0.45);
    let cov_far =
        flake_disc(px, far_cell, far_r, vec2<f32>(windv.x * 0.45, fall * 0.45), t, 11.0,
                   8.0 + 15.0 * uniforms.wind, 0.55)
        * (1.0 - person);

    // Near: large, soft, fast, and drawn over the viewer.
    let near_cell = mix(160.0, 88.0, density);
    let near_r = min(uniforms.flake_size * 9.0, near_cell * 0.45);
    let cov_near =
        flake_disc(px, near_cell, near_r, vec2<f32>(windv.x * 1.0, fall * 1.0), t, 53.0,
                   6.0 + 14.0 * uniforms.wind, 0.35);

    // Landed: clumped rim, between far and near so near flakes pass in front.
    let cov_land = landed_coverage(uv, person) * uniforms.landed;

    let op = clamp(uniforms.opacity, 0.0, 1.0);
    out_lin = mix(out_lin, vec3<f32>(1.0), clamp(cov_far * op, 0.0, 1.0));
    out_lin = mix(out_lin, vec3<f32>(1.0), clamp(cov_land * op, 0.0, 1.0));
    out_lin = mix(out_lin, vec3<f32>(1.0), clamp(cov_near * op, 0.0, 1.0));

    return vec4<f32>(linear_to_srgb(out_lin), src.a);
}