# Snowy — GreenCam filter plugin

Date: 2026-12-24
Status: approved pending review

## Intent

A weather filter for GreenCam: snow falls across the whole camera frame, sways in light wind, and
gets swept sideways hard during gusts. Three snow populations create fake depth — one behind the
viewer, one in front, and one that has landed on the viewer's silhouette.

Flakes are procedural white circles drawn in the fragment shader. No image assets.

## Goals

- Snow reads as having depth: far flakes vanish behind the person, near flakes cross in front of them.
- Wind is ambient and self-varying — calm sway most of the time, intermittent hard gusts.
- Landed snow sits on upward-facing parts of the silhouette (shoulders, head).
- Stays inside GreenCam's 1.5–2.5 ms per-layer composite budget at 1080p.

## Non-goals

- No accumulation over time. Tier-1 is stateless; `time_sec` is absolute pipeline time, not
  time-since-layer-enable. The landed layer appears immediately, at a depth the user sets.
- No snow accumulation on the floor or anywhere that isn't the person.
- No color control — snow is white.
- No reactive wind. Gusts are choreographed from `time_sec`, not driven by anything external.

## Constraints (verified against source)

- `mask_tex` is **256×256**, not output resolution — `crates/greencam-gpu/src/matte.rs:33`
  (`MASK_SIZE = 256`) and `output_mask_view()` at `matte.rs:573` return the raw or feathered 256²
  view. At 1080p one mask texel spans ~4–8 output pixels; `linear_sampler` gives a soft ramp.
- Matting is a shared channel. Pattern from `plugins/green-backdrop.gcplug`: `requires = ["matting"]`,
  `scope = "All"`, mask sampled in-shader with the `matte_threshold` remap. No Tier-2, no WASM.
- `person = clamp((mask - matte_threshold) / (1 - matte_threshold), 0, 1)`.
- Tier-1 filter allows exactly one shader pass, no storage buffers or textures, no `while`, and only
  constant-bounded loops. Every first-party plugin in the greencam repo is zero-loop.
- `uv.y = 0.0` is the top row for `src_tex` and `mask_tex` alike
  (`virtual_background.wgsl:95-97`).
- Manifest schema is `deny_unknown_fields`; `api_version = 1`; `trusted` must never be written;
  `wasm` is rejected with `Tier2Unavailable`.

## Approaches

**A. Domain-warped cell grid** — chosen. Screen divided into pixel-space cells, one flake per cell,
position/size/speed/layer derived from hashing the cell index. Wind is a coordinate *warp* applied
before the cell lookup, scaled by depth, so parallax falls out for free. Recomputed every frame from
`time_sec`; nothing stored.

**B. Explicit flake list** — rejected. Loop over N flakes per pixel. At N=64 and 1080p that is ~123M
evaluations per frame, far outside budget. N small enough to fit looks sparse.

**C. Snow GIF asset** — rejected. Near-zero shader cost, but the loop is fixed, wind cannot respond,
and it is one flat layer with no depth split.

## Decisions

Made by me, correctable:

1. **Pixel-space grid, not normalized UV.** Working in `vec2(width, height)` keeps flakes round
   without an aspect correction and makes flake size and wind strength resolution-independent.
2. **Two falling layers unrolled inline, not looped.** The lint permits constant-bounded loops, but
   unrolling avoids the question and matches the zero-loop convention of every first-party plugin.
3. **Landed layer detected with one extra mask sample.** `person(uv)` with background a few texels
   above = upward-facing boundary. Thickness is expressed in mask texels so it is resolution-stable.
4. **Landed rim softened and clumped.** A crisp traced line would shimmer as the 256² matte jitters
   frame to frame. Modulate it with low-frequency noise so it reads as clumps rather than an outline.
5. **`scale = 1.0`.** Flakes are small; half resolution would alias them. Drop to `0.5` only if the
   pass misses budget.
6. **No `[[assets]]`, so no `@group(1)`** and no `file` param.

## Shape

```toml
id = "snowy"            # install prefix nhtua-greencam-plugins- is 23 chars
version = "1.0.0"
api_version = 1
name = "Snowy"
kind = "filter"
requires = ["matting"]
# shader: scale 1.0, scope "All", blend "Replace"
```

Params, contiguous indices, all sliders:

| index | name | range | default | controls |
|---|---|---|---|---|
| 0 | `density` | 0.0–1.0 | 0.5 | cell size, so flake count |
| 1 | `wind` | 0.0–1.0 | 0.35 | base sway and per-flake wiggle |
| 2 | `gust` | 0.0–1.0 | 0.5 | strength of intermittent hard blows |
| 3 | `flake_size` | 0.25–2.0 | 1.0 | flake radius in pixels |
| 4 | `fall_speed` | 0.0–2.0 | 1.0 | vertical drift |
| 5 | `landed` | 0.0–0.6 | 0.30 | thickness of the rim on the silhouette |

The `landed` range is deliberately capped well below 1.0. It is the only stand-in for accumulation,
so it should read as a light dusting rather than something that can bury the silhouette.

Uniform struct: 32 B header + six `f32` = 56 B, rounded up to **64 B**.

## Layers

| layer | depth factor | size | gated by |
|---|---|---|---|
| far | ~0.45 | small, sharp | `1 - person` (hidden behind the viewer) |
| near | ~1.0 | large, soft | none (crosses in front) |
| landed | — | clumpy band | `person × upward-facing boundary × landed` |

Wind envelope, both terms off `time_sec`:

- sway: `wind × (0.6·sin(0.37t) + 0.4·sin(0.91t + 1.7))` — gentle wander
- gust: `gust × max(sin(0.13t), 0)⁶` — occasional bursts, near-zero most of the time

Each is multiplied by the layer's depth factor before warping `x`, which is what produces parallax.
Per-flake wiggle adds `sin(t·2.3 + phase·6.28)` scaled by the `wind` amount.

Composite in linear space: decode `src_tex`, `mix` toward white by coverage, re-encode, pass `src.a`
through. White is invariant under the sRGB round-trip, but the mix must still happen in linear space.

## Files

```text
plugins/snowy.gcplug/
├── manifest.toml
├── shaders/snowy.wgsl
└── assets/icon.png          # 128×128, <= 64 KiB
```

ImageMagick and Pillow are both available locally for generating the icon.

## Verification

`greencam --mock --plugins-dir plugins`, then Diagnostics → Plugins for `Enabled` with zero
`Rejected` reasons and per-layer pass time. Note the mock camera may not produce a real person, so
the landed layer needs a real webcam or green screen to judge.

## Left to the builder

Exact cell sizes, depth factors, noise frequencies, gust exponent, and the landed-rim texel offset —
all tunable by eye against the mock camera.