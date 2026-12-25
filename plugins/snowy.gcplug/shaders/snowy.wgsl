// Snowy v2 — Tier-2 interactive falling snow shader (`plugins/snowy.gcplug`).
//
// In-place premultiplied `SrcOver` pass targeting `Rgba8UnormSrgb`
// (`LoadOp::Load`, 0 swaps, no `src_tex`).
//
// Snow state is simulated inside `plugin.wasm` (`plugins/wasm-src/snowy/`):
//   - smoothly integrated `fall_far`, `fall_near`, and `wind_x` (no slider jumps)
//   - stateful wind gusts (`gust_strength`, `snow_wind_dir`)
//   - real 64x36 2D snow accumulation grid (`accum`) with gravity leveling,
//     buried push-up when raising your head/hands, shedding/falling, shake-off,
//     and melting.
//
// `SnowUniforms` std140 layout (exact 3,152 B written by `snowy/src/lib.rs`):
//   0..16:    width, height, opacity, matte_threshold
//   16..32:   time_sec, fall_far, fall_near, wind_x
//   32..48:   density, wind_amp, flake_size, landed
//   48..64:   gust_strength, max_snow, snow_wind_dir, drop_volume
//   64..80:   drop_count (u32), _dpad0..2 (f32)
//   80..848:  drops: array<DropGpu, 24> (exact continuous coords for anime teardrop SDF)
//   848..3152: accum (64x36 packed u8 settled snow cells, 0..=255)

struct DropGpu {
    pos_r_a: vec4<f32>,
    vel_s_pad: vec4<f32>,
}

struct SnowUniforms {
    width: f32,
    height: f32,
    opacity: f32,
    matte_threshold: f32,
    time_sec: f32,
    fall_far: f32,
    fall_near: f32,
    wind_x: f32,
    density: f32,
    wind_amp: f32,
    flake_size: f32,
    landed: f32,
    gust_strength: f32,
    max_snow: f32,
    snow_wind_dir: f32,
    drop_volume: f32,
    drop_count: u32,
    _dpad0: f32,
    _dpad1: f32,
    _dpad2: f32,
    drops: array<DropGpu, 24>,
    accum: array<vec4<u32>, 144>,
}

@group(0) @binding(0) var<uniform> uniforms: SnowUniforms;
@group(0) @binding(2) var mask_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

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

fn hash21(p: vec2<f32>) -> f32 {
    let s = sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453;
    return fract(s);
}

fn hash2(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(hash21(p), hash21(p + vec2<f32>(37.71, 61.13)));
}

fn remap_mask(uv: vec2<f32>) -> f32 {
    let m = textureSampleLevel(
        mask_tex,
        linear_sampler,
        clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    ).r;
    let denom = max(1.0 - uniforms.matte_threshold, 1e-3);
    return clamp((m - uniforms.matte_threshold) / denom, 0.0, 1.0);
}

// 5-tap horizontal box-smooth on `mask_tex`: flattens pointy peaks under gravity,
// fills sharp concave V-angles (neck/shoulder), and bridges furry matte edges.
fn mask_smooth_h(uv: vec2<f32>, hx: f32) -> f32 {
    let m0 = remap_mask(uv);
    let m1 = remap_mask(uv + vec2<f32>(-hx, 0.0));
    let m2 = remap_mask(uv + vec2<f32>(hx, 0.0));
    let m3 = remap_mask(uv + vec2<f32>(-hx * 2.0, 0.0));
    let m4 = remap_mask(uv + vec2<f32>(hx * 2.0, 0.0));
    return (m0 + m1 + m2 + m3 + m4) * 0.2;
}

// Reads one raw packed u8 cell (0..255) from `uniforms.accum` (row-major 64x36).
fn accum_byte(gx_in: i32, gy_in: i32) -> u32 {
    let gx = u32(clamp(gx_in, 0, 63));
    let gy = u32(clamp(gy_in, 0, 35));
    let idx = gy * 64u + gx;
    let word_idx = idx >> 2u;
    let vec_idx = word_idx >> 2u;
    let comp = word_idx & 3u;
    let v = uniforms.accum[vec_idx];
    var word = v.x;
    if (comp == 1u) {
        word = v.y;
    } else if (comp == 2u) {
        word = v.z;
    } else if (comp == 3u) {
        word = v.w;
    }
    let shift = (idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

// Settled surface snow value [0..1] (full 0..=255 precision).
fn settled_cell(gx: i32, gy: i32) -> f32 {
    return f32(accum_byte(gx, gy)) * (1.0 / 255.0);
}

// Polynomial smooth min for organic anime metaball drop merging.
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Smooth random anime-slime snow-clump SDF in pixel space: gently squished
// along velocity with unique per-drop jiggling lobes (no pointy teardrop tip).
fn slime_drop_sdf(px: vec2<f32>, d: DropGpu, t_sec: f32) -> f32 {
    let center = d.pos_r_a.xy * vec2<f32>(uniforms.width, uniforms.height);
    let r = max(d.pos_r_a.z, 1.0);
    let dir = d.vel_s_pad.xy;
    let phase = d.vel_s_pad.w;

    let rel = px - center;
    let side_axis = vec2<f32>(-dir.y, dir.x);
    let local = vec2<f32>(dot(rel, side_axis) * 1.12, dot(rel, dir) * 0.90);
    let dist = length(local);
    let ang = atan2(local.y, local.x);

    let w = t_sec * 4.2 + phase;
    let lobes = 0.20 * sin(ang * 2.0 + phase * 1.7 + w * 0.7)
        + 0.16 * sin(ang * 3.0 - phase * 2.3 + w)
        + 0.08 * sin(ang * 5.0 + phase * 3.1 - w * 0.5);
    return dist - r * (0.95 + lobes);
}

// Bilinearly samples settled surface snow at y-down UV.
fn sample_settled_bilinear(uv: vec2<f32>) -> f32 {
    let c = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let fx = c.x * 64.0 - 0.5;
    let fy = c.y * 36.0 - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fract(fx);
    let ty = fract(fy);
    let a = settled_cell(x0, y0);
    let b = settled_cell(x0 + 1, y0);
    let d = settled_cell(x0, y0 + 1);
    let e = settled_cell(x0 + 1, y0 + 1);
    return mix(mix(a, b, tx), mix(d, e, tx), ty);
}

// Wider 5-tap horizontal smooth on settled snow to suppress AI matting shimmer.
fn sample_accum_smooth_h(uv: vec2<f32>) -> f32 {
    let dx = 1.25 / 64.0;
    return sample_settled_bilinear(uv) * 0.36
        + sample_settled_bilinear(uv + vec2<f32>(-dx, 0.0)) * 0.20
        + sample_settled_bilinear(uv + vec2<f32>(dx, 0.0)) * 0.20
        + sample_settled_bilinear(uv + vec2<f32>(-dx * 2.0, 0.0)) * 0.12
        + sample_settled_bilinear(uv + vec2<f32>(dx * 2.0, 0.0)) * 0.12;
}

// Coverage 0.0..=1.0 for the single flake in the 3x3 cell neighbourhood around `px`.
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
    let p = (px - drift) / safe_cell;
    let c = floor(p);
    let f = fract(p);
    let r = clamp(radius / safe_cell, 0.001, 0.45);
    let wig = wiggle_amp / safe_cell;

    var nearest = 1e30;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let off = vec2<f32>(f32(ox), f32(oy));
            let h = hash2(c + off + vec2<f32>(seed, seed * 7.31));
            var center = h;
            center.x = center.x + sin(t * 2.3 + h.y * 6.2831853) * wig;
            nearest = min(nearest, length(f - center - off));
        }
    }

    return 1.0 - smoothstep(r * softness, r, nearest);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Flip to y-down output UV matching SilhouetteFrame::grid and mask_tex.
    let uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    let px = uv * vec2<f32>(uniforms.width, uniforms.height);
    let t = uniforms.time_sec;
    let density = clamp(uniforms.density, 0.0, 1.0);
    let person = remap_mask(uv);

    // Subtle wind shear stretch during gusts keeps fast motion readable.
    let gust_shear = uniforms.gust_strength * uniforms.snow_wind_dir * 0.22;

    // Far falling layer (behind silhouette).
    var cov_far = 0.0;
    if (density > 0.001) {
        let far_cell = mix(88.0, 48.0, density);
        let far_r = min(uniforms.flake_size * 3.5, far_cell * 0.45);
        let far_px = vec2<f32>(px.x - px.y * gust_shear * 0.5, px.y);
        cov_far =
            flake_disc(
                far_px,
                far_cell,
                far_r,
                vec2<f32>(uniforms.wind_x * 0.45, uniforms.fall_far),
                t,
                11.0,
                8.0 + 15.0 * uniforms.wind_amp,
                0.55,
            ) * (1.0 - person);
    }

    // Thick, gravity-flattened accumulated snow cap + anime teardrop falling drops.
    var land_rgb = vec3<f32>(1.0);
    var cov_land = 0.0;
    var cov_shadow = 0.0;
    var cov_shed = 0.0;
    var shed_rgb = vec3<f32>(1.0);
    if (uniforms.max_snow > 0.002 && uniforms.landed > 0.001) {
        let acc_here = sample_accum_smooth_h(uv);
        let acc_b1 = sample_accum_smooth_h(uv + vec2<f32>(0.0, 1.0 / 36.0));
        let acc_b2 = sample_accum_smooth_h(uv + vec2<f32>(0.0, 2.0 / 36.0));
        let acc_ledge = max(acc_here, max(acc_b1 * 0.96, acc_b2 * 0.78));

        let depth = clamp(acc_ledge * uniforms.landed, 0.0, 1.0);
        if (depth > 0.004) {
            let build_in = smoothstep(0.0, 0.025, depth);
            // Smooth multi-wave mound profile so the snow surface is softly curvy
            // and bumpy (rounded drifts, not a flat ruler line or sharp spikes).
            let phase_y = uv.y * 5.2;
            let w1 = 0.5 + 0.5 * sin(px.x * 0.042 + phase_y);
            let w2 = 0.5 + 0.5 * sin(px.x * 0.088 + 1.9 - phase_y * 0.7);
            let w3 = 0.5 + 0.5 * sin(px.x * 0.145 + 4.1 + phase_y * 0.4);
            let top_bump = w1 * 0.48 + w2 * 0.34 + w3 * 0.18;
            // Gentle, slightly offset wave on the underside keeps furry edges covered.
            let bot_bump = 0.5 + 0.5 * sin(px.x * 0.060 + 2.4 + phase_y * 0.8);

            // Wide horizontal smoothing flattens peaks and fills neck/shoulder V-angles.
            let hx = (3.0 + depth * 5.0) / 256.0;

            // Thick drift height: curvy mounds above the contour + steady overlap
            // underneath to keep the furry matting fringe completely covered.
            let up_h = (2.0 + depth * 12.5) * (0.72 + 0.48 * top_bump);
            let dn_h = (3.5 + depth * 7.5) * (0.90 + 0.16 * bot_bump);

            let m_below = mask_smooth_h(uv + vec2<f32>(0.0, up_h / 256.0), hx);
            let m_mid = mask_smooth_h(uv + vec2<f32>(0.0, up_h * 0.45 / 256.0), hx * 0.8);
            let m_body_under = max(m_below, m_mid);

            // Sample open air strictly ABOVE the full overlap band so thick drifts
            // are never clipped down to a thin ribbon, and vertical sides stay clean.
            let m_above = mask_smooth_h(uv - vec2<f32>(0.0, dn_h / 256.0), hx * 0.85);
            let m_up_far = mask_smooth_h(uv - vec2<f32>(0.0, (dn_h + 7.0) / 256.0), hx * 0.5);

            // Combine into ONE scalar snow field (CSG intersection of body_under and
            // NOT above) and cut a crisp, solid iso-contour so the ends of every snow
            // cluster stay 100% opaque white with a clean border against open air.
            let snow_field = min(m_body_under, min(1.0 - m_above, 1.0 - m_up_far));
            cov_land = smoothstep(0.45, 0.55, snow_field) * build_in;

            // Soft contact shadow resting just underneath the solid snow drift edge.
            let sh_band = smoothstep(0.48, 0.62, m_above)
                * (1.0 - smoothstep(0.62, 0.82, m_above))
                * person;
            cov_shadow = clamp(sh_band * build_in * (0.12 + 0.10 * depth), 0.0, 0.22);

            // Solid bright white snow with subtle cool shadow near the underside only.
            let crest = clamp((1.0 - m_mid) * 0.55 + (1.0 - m_above) * 0.45, 0.0, 1.0);
            let sp = hash21(floor(px * 0.5) + vec2<f32>(floor(t * 3.0), 7.0));
            let sp2 = sp * sp;
            let sp4 = sp2 * sp2;
            let sp8 = sp4 * sp4;
            let sparkle = sp8 * sp8 * 0.06 * depth;
            land_rgb = min(
                mix(vec3<f32>(0.88, 0.92, 0.98), vec3<f32>(1.0), smoothstep(0.05, 0.55, crest))
                    + vec3<f32>(sparkle),
                vec3<f32>(1.0),
            );
        }

        // Pixel-sharp anime slime snow clumps with metaball merging (`smin`) and
        // subtle cel-shaded cool underside rim (zero grid artifacts).
        if (uniforms.drop_count > 0u && uniforms.drop_volume > 0.01) {
            var drop_d = 1.0e5;
            for (var i = 0u; i < 24u; i = i + 1u) {
                if (i < uniforms.drop_count) {
                    let sd = slime_drop_sdf(px, uniforms.drops[i], t);
                    drop_d = smin(drop_d, sd, 12.0);
                }
            }
            if (drop_d < 2.0) {
                cov_shed = 1.0 - smoothstep(-0.8, 1.1, drop_d);
                // Soft cool cel shadow band right inside the outer rim for anime volume.
                let rim_shade = smoothstep(-5.5, -0.4, drop_d);
                shed_rgb = mix(vec3<f32>(1.0), vec3<f32>(0.84, 0.90, 0.98), rim_shade * 0.65);
            }
        }
    }

    // Near falling layer (in front of silhouette and settled snow).
    var cov_near = 0.0;
    if (density > 0.001) {
        let near_cell = mix(160.0, 88.0, density);
        let near_r = min(uniforms.flake_size * 6.3, near_cell * 0.45);
        let near_px = vec2<f32>(px.x - px.y * gust_shear, px.y);
        cov_near = flake_disc(
            near_px,
            near_cell,
            near_r,
            vec2<f32>(uniforms.wind_x, uniforms.fall_near),
            t,
            53.0,
            6.0 + 14.0 * uniforms.wind_amp,
            0.35,
        );
    }

    // Premultiplied linear SrcOver composite:
    //   far -> contact shadow -> landed drift -> shed clumps -> near.
    var out_rgb = vec3<f32>(0.0);
    var out_a = 0.0;

    out_rgb = vec3<f32>(cov_far);
    out_a = cov_far;

    out_rgb = out_rgb * (1.0 - cov_shadow);
    out_a = cov_shadow + out_a * (1.0 - cov_shadow);

    out_rgb = land_rgb * cov_land + out_rgb * (1.0 - cov_land);
    out_a = cov_land + out_a * (1.0 - cov_land);

    out_rgb = shed_rgb * cov_shed + out_rgb * (1.0 - cov_shed);
    out_a = cov_shed + out_a * (1.0 - cov_shed);

    out_rgb = vec3<f32>(cov_near) + out_rgb * (1.0 - cov_near);
    out_a = cov_near + out_a * (1.0 - cov_near);

    let op = clamp(uniforms.opacity, 0.0, 1.0);
    return vec4<f32>(out_rgb * op, out_a * op);
}
