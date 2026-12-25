//! Tier-2 interactive Wasm plugin: `snowy`.
//!
//! Stateful, `no_std`, zero-allocation snow simulation driven by the host's
//! compact `64x36` matting silhouette (`SilhouetteFrame`).
//!
//! Surface-line tracking architecture:
//! - Every frame, extracts all connected exposed top-surface lines from the
//!   silhouette (no hardcoded head/shoulder model — works for heads, shoulders,
//!   raised hands, hats, mugs, or multiple people).
//! - Tracks up to `MAX_TRACKED` surfaces across frames by predicted position
//!   and width, storing each surface's snow in a local strip (`BIN_COUNT` bins
//!   from left end `0%` to right end `100%`).
//! - Moving smoothly (constant velocity) carries the entire snow strip along
//!   with the surface: zero backward drift and zero resampling blur.
//! - Uses unified effective gravity `g_eff = g - a` (tilt + acceleration) with
//!   Coulomb static/kinetic friction hysteresis (`MU_STATIC = 0.70` ~ 35 deg,
//!   `MU_KINETIC = 0.45` ~ 24 deg). Snow holds tight until the surface tilts
//!   past ~35 deg or jerks sharply, then slides downhill along the surface and
//!   spills off the edge into falling clumps that can land on lower surfaces.

#![cfg_attr(target_arch = "wasm32", no_std)]

use core::cell::UnsafeCell;

use greencam_wasm_abi::{
    read_f32_le, read_u32_le, read_u64_le, write_f32_le, write_output_header, PARAMS_OFFSET,
    SILHOUETTE_GRID_H, SILHOUETTE_GRID_LEN, SILHOUETTE_GRID_W, TIER1_HEADER_OFFSET,
    WASM_INPUT_HEADER_BYTES, WASM_OUTPUT_HEADER_BYTES,
};

/// Fixed header bytes of `SnowUniforms` before the drop list and `64x36` accum grid.
pub const SNOW_HEADER_BYTES: usize = 64;
/// Maximum falling anime-style teardrop snow drops exported directly to WGSL SDF.
pub const MAX_GPU_DROPS: usize = 24;
/// Byte offset of `drop_count` header (16 B: `u32` count + 3x `f32` pad).
pub const DROPS_HEADER_OFFSET: usize = SNOW_HEADER_BYTES; // 64..80
/// Byte offset of `drops: array<DropGpu, 24>` (32 B each = 768 B).
pub const DROPS_OFFSET: usize = DROPS_HEADER_OFFSET + 16; // 80..848
/// Byte offset of packed `64x36` settled snow grid (`2,304 B`).
pub const ACCUM_OFFSET: usize = DROPS_OFFSET + MAX_GPU_DROPS * 32; // 848..3152
/// Exact byte size of `std140` `SnowUniforms` sent to `snowy.wgsl`.
pub const SNOW_UNIFORMS_BYTES: usize = ACCUM_OFFSET + SILHOUETTE_GRID_LEN; // 3,152 B

/// Input buffer capacity (header + up to 256 B of manifest params).
pub const INPUT_CAP: usize = WASM_INPUT_HEADER_BYTES + 256;
/// Output buffer capacity (`UpdateResult` header + `SnowUniforms`).
pub const OUTPUT_CAP: usize = WASM_OUTPUT_HEADER_BYTES + SNOW_UNIFORMS_BYTES; // 2,384 B

/// Minimum `params_len` expected from host (`Tier1UniformHeader` + 9 f32 params, std140 16B aligned).
const MIN_PARAMS_LEN: u32 = 80; // 32 B header + 36 B params -> 80 B

// Input buffer byte offsets (`WasmUpdateInputHeader`, see `greencam-wasm-abi`).
const OFF_DT_SEC: usize = 0;
const OFF_TIME_SEC: usize = 4;
const OFF_PTS_NS: usize = 8;
const OFF_WIDTH: usize = 16;
const OFF_HEIGHT: usize = 20;
const OFF_INSTANCE_SEED: usize = 24;
const OFF_SIL_VALID: usize = 32;
const OFF_SIL_GRID: usize = 88;
const OFF_OPACITY: usize = TIER1_HEADER_OFFSET + 16; // 2944
const OFF_MATTE_THRESHOLD: usize = TIER1_HEADER_OFFSET + 24; // 2952

// Manifest `[[params]]` byte offsets (index 0..=7, tightly packed f32).
const OFF_DENSITY: usize = PARAMS_OFFSET; // 2960
const OFF_WIND: usize = PARAMS_OFFSET + 4; // 2964
const OFF_GUST: usize = PARAMS_OFFSET + 8; // 2968
const OFF_FLAKE_SIZE: usize = PARAMS_OFFSET + 12; // 2972
const OFF_FALL_SPEED: usize = PARAMS_OFFSET + 16; // 2976
const OFF_LANDED: usize = PARAMS_OFFSET + 20; // 2980
const OFF_ACCUM_SPEED: usize = PARAMS_OFFSET + 24; // 2984
const OFF_MELT_SPEED: usize = PARAMS_OFFSET + 28; // 2988
const OFF_DROP_VOLUME: usize = PARAMS_OFFSET + 32; // 2992

const GRID_W: usize = SILHOUETTE_GRID_W; // 64
const GRID_H: usize = SILHOUETTE_GRID_H; // 36
const GRID_LEN: usize = SILHOUETTE_GRID_LEN; // 2,304

const MAX_SURFACES: usize = 12;
const MAX_SURF_PTS: usize = 64;
const BIN_COUNT: usize = 32;

const MAX_DT_SEC: f32 = 0.05;
const FULL_ACCUM_PER_SEC: f32 = 0.14; // ~7s to full thick snow drift at default sliders
const MAX_MELT_PER_SEC: f32 = 0.22; // ~4.5s full melt at melt_speed=1.0
const MU_STATIC: f32 = 0.70; // tan(35 deg): static friction holds snow below ~35 deg
const MU_KINETIC: f32 = 0.45; // tan(24 deg): hysteresis once sliding starts
const SLIDE_TRANSFER_RATE: f32 = 9.0; // bin fraction/sec sliding downhill
const INERTIA_ACCEL_SCALE: f32 = 0.0025; // resists normal moves; triggers on sharp shakes/stops
const LEAN_SHIFT_FACTOR: f32 = 0.65; // arc fraction shifting snow along upper surface on lean
const LEVEL_RATE: f32 = 1.6; // gentle leveling between neighboring settled bins
const CLUMP_GRAVITY: f32 = 28.0; // softer gravity so thick snow drips read clearly
const CLUMP_MAX_VY: f32 = 18.0; // terminal velocity (cells/s) for fluid drops
const MAX_CLUMPS: usize = 64;
const GRACE_FRAMES: u8 = 7;
const PRNG_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
const TAU: f32 = core::f32::consts::TAU;

/// One exposed top-surface line detected on the current frame.
#[derive(Clone, Copy)]
struct DetectedSurface {
    pts_x: [u8; MAX_SURF_PTS],
    pts_y: [u8; MAX_SURF_PTS],
    pts_len: usize,
    cx: f32,
    cy: f32,
    width: f32,
}

impl DetectedSurface {
    const fn empty() -> Self {
        Self {
            pts_x: [0u8; MAX_SURF_PTS],
            pts_y: [0u8; MAX_SURF_PTS],
            pts_len: 0,
            cx: 0.0,
            cy: 0.0,
            width: 0.0,
        }
    }
}

/// Persistent surface tracked across frames, owning its snow strip in local coordinates.
#[derive(Clone, Copy)]
struct TrackedSurface {
    active: bool,
    grace: u8,
    cx: f32,
    cy: f32,
    vx: f32,
    vy: f32,
    ax: f32,
    ay: f32,
    width: f32,
    bins: [f32; BIN_COUNT],
    sliding: [bool; BIN_COUNT],
    /// Sub-bin accumulator for fractional lean shifts (prevents rounding drift/blur).
    bin_shift_accum: f32,
    pts_x: [u8; MAX_SURF_PTS],
    pts_y: [u8; MAX_SURF_PTS],
    pts_len: usize,
}

impl TrackedSurface {
    const fn empty() -> Self {
        Self {
            active: false,
            grace: 0,
            cx: 0.0,
            cy: 0.0,
            vx: 0.0,
            vy: 0.0,
            ax: 0.0,
            ay: 0.0,
            width: 0.0,
            bins: [0.0; BIN_COUNT],
            sliding: [false; BIN_COUNT],
            bin_shift_accum: 0.0,
            pts_x: [0u8; MAX_SURF_PTS],
            pts_y: [0u8; MAX_SURF_PTS],
            pts_len: 0,
        }
    }
}

/// World-space falling clump detached from a surface (edge spill, shake, or lost surface).
#[derive(Clone, Copy)]
struct SnowClump {
    active: bool,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    amount: f32,
}

impl SnowClump {
    const fn empty() -> Self {
        Self {
            active: false,
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            amount: 0.0,
        }
    }
}

/// Persistent per-instance simulation state across frames.
struct SnowState {
    surfaces: [TrackedSurface; MAX_SURFACES],
    clumps: [SnowClump; MAX_CLUMPS],
    /// Stamped `64x36` output byte buffer (`0`=empty, `1..=127`=settled, `128..=255`=clump).
    packed: [u8; GRID_LEN],
    /// Temporally smoothed settled-snow field (`0.0..=1.0`) to eliminate matte flashing.
    smooth_settled: [f32; GRID_LEN],
    /// Row bitmasks of cells where `smooth_settled > 0` (skips empty sky/body in O(surface)).
    smooth_rows: [u64; GRID_H],
    /// Monotonically integrated flake offsets (px) — immune to slider jumps.
    fall_far: f32,
    fall_near: f32,
    wind_x: f32,
    sway_phase: f32,
    /// Stateful wind gust envelope.
    gust_timer: f32,
    gust_elapsed: f32,
    gust_dur: f32,
    gust_release: f32,
    gust_peak: f32,
    gust_sign: f32,
    gust_strength: f32,
    gust_active: bool,
    /// Maximum packed snow byte across the grid (fast-path skip in shader).
    max_snow_u8: u8,
    /// Smoothed sine of the whole silhouette's vertical lean angle (`+` = leaning right).
    lean_sin: f32,
    lean_valid: bool,
    /// Deterministic PRNG state.
    rng: u64,
    seeded: bool,
}

impl SnowState {
    const fn new() -> Self {
        Self {
            surfaces: [TrackedSurface::empty(); MAX_SURFACES],
            clumps: [SnowClump::empty(); MAX_CLUMPS],
            packed: [0u8; GRID_LEN],
            smooth_settled: [0.0f32; GRID_LEN],
            smooth_rows: [0u64; GRID_H],
            fall_far: 0.0,
            fall_near: 0.0,
            wind_x: 0.0,
            sway_phase: 0.0,
            gust_timer: 6.0,
            gust_elapsed: 0.0,
            gust_dur: 3.0,
            gust_release: 10.0,
            gust_peak: 0.0,
            gust_sign: 1.0,
            gust_strength: 0.0,
            gust_active: false,
            max_snow_u8: 0,
            lean_sin: 0.0,
            lean_valid: false,
            rng: PRNG_SALT,
            seeded: false,
        }
    }

    fn clear_snow(&mut self) {
        let mut i = 0;
        while i < MAX_SURFACES {
            self.surfaces[i] = TrackedSurface::empty();
            i += 1;
        }
        let mut c = 0;
        while c < MAX_CLUMPS {
            self.clumps[c] = SnowClump::empty();
            c += 1;
        }
        if self.max_snow_u8 != 0 {
            self.packed.fill(0);
            self.smooth_settled.fill(0.0);
            self.smooth_rows.fill(0);
            self.max_snow_u8 = 0;
        }
        self.lean_sin = 0.0;
        self.lean_valid = false;
    }

    fn spawn_clump(&mut self, x: f32, y: f32, vx: f32, vy: f32, amount: f32) {
        if amount < 0.025 {
            return;
        }
        let mut i = 0;
        while i < MAX_CLUMPS {
            if !self.clumps[i].active {
                self.clumps[i] = SnowClump {
                    active: true,
                    x,
                    y,
                    vx: clamp_f32(vx, -22.0, 22.0),
                    vy: clamp_f32(vy, -10.0, CLUMP_MAX_VY),
                    amount: clamp_f32(amount, 0.25, 1.0),
                };
                return;
            }
            i += 1;
        }
    }
}

#[repr(transparent)]
struct SyncCell<T>(UnsafeCell<T>);

// SAFETY: Tier-2 Wasm guests execute strictly single-threaded inside an isolated
// `wasmi::Store` per layer instance; no concurrent access to guest statics occurs.
unsafe impl<T> Sync for SyncCell<T> {}

static INPUT_BUF: SyncCell<[u8; INPUT_CAP]> = SyncCell(UnsafeCell::new([0u8; INPUT_CAP]));
static OUTPUT_BUF: SyncCell<[u8; OUTPUT_CAP]> = SyncCell(UnsafeCell::new([0u8; OUTPUT_CAP]));
static STATE: SyncCell<SnowState> = SyncCell(UnsafeCell::new(SnowState::new()));

#[inline]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline]
fn floor_f32(x: f32) -> f32 {
    let i = x as i32;
    let f = i as f32;
    f - ((f > x) as i32 as f32)
}

#[inline]
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
fn sanitize_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        clamp_f32(v, lo, hi)
    } else {
        fallback
    }
}

/// Branchless parabolic sine approximation (avoids `libm` under `wasmi`).
#[inline]
fn approx_sin(x: f32) -> f32 {
    const INV_TAU: f32 = 0.159_154_94;
    let cycles = x * INV_TAU;
    let t = cycles - floor_f32(cycles + 0.5);
    let y = 16.0 * t * (0.5 - abs_f32(t));
    0.225 * (y * abs_f32(y) - y) + y
}

/// Portable reciprocal square root via bit estimate + 2 Newton steps.
#[inline]
fn inv_sqrt(x: f32) -> f32 {
    if x <= 1.0e-12 {
        return 0.0;
    }
    let half = 0.5 * x;
    let y = f32::from_bits(0x5F37_59DF - (x.to_bits() >> 1));
    let y = y * (1.5 - half * y * y);
    y * (1.5 - half * y * y)
}

#[inline]
fn xorshift64star(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = PRNG_SALT;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn next_f32_01(state: &mut u64) -> f32 {
    (xorshift64star(state) >> 40) as f32 * (1.0 / 16_777_216.0)
}

/// Converts a 64-byte silhouette row (`alpha >= 128`) to a `u64` bitmask using
/// branchless SWAR high-bit packing (8 bytes per step, exact MSB match).
#[inline]
fn build_row_mask(row: &[u8]) -> u64 {
    const MSB_BYTES: u64 = 0x8080_8080_8080_8080;
    const PACK_MUL: u64 = 0x0102_0408_1020_4080;
    let mut mask = 0u64;
    let mut c = 0usize;
    while c < 8 {
        let off = c * 8;
        let w = u64::from_le_bytes([
            row[off],
            row[off + 1],
            row[off + 2],
            row[off + 3],
            row[off + 4],
            row[off + 5],
            row[off + 6],
            row[off + 7],
        ]);
        let hi = (w & MSB_BYTES) >> 7;
        let byte_mask = hi.wrapping_mul(PACK_MUL) >> 56;
        mask |= byte_mask << off;
        c += 1;
    }
    mask
}

/// Advances the stateful wind sway & gust envelope. Returns `(wind_vx, wind_dir)`.
fn step_wind(state: &mut SnowState, dt: f32, wind: f32, gust: f32, fall_rate: f32) -> (f32, f32) {
    state.sway_phase += dt;
    if state.sway_phase > 10_000.0 * TAU {
        state.sway_phase -= 10_000.0 * TAU;
    }
    let t = state.sway_phase;
    let sway_v = wind * 75.0 * (0.6 * approx_sin(0.37 * t) + 0.4 * approx_sin(0.91 * t + 1.7));

    if gust <= 0.001 {
        state.gust_active = false;
        state.gust_strength *= clamp_f32(1.0 - dt * 3.0, 0.0, 1.0);
    } else if state.gust_active {
        state.gust_elapsed += dt;
        let total = state.gust_dur + state.gust_release;
        if state.gust_elapsed >= total {
            state.gust_active = false;
            state.gust_strength = 0.0;
            state.gust_timer = 14.0 + next_f32_01(&mut state.rng) * 28.0;
        } else if state.gust_elapsed < state.gust_dur {
            state.gust_strength = state.gust_elapsed / state.gust_dur;
        } else {
            let p = (state.gust_elapsed - state.gust_dur) / state.gust_release;
            state.gust_strength = clamp_f32(1.0 - p, 0.0, 1.0);
        }
    } else {
        state.gust_strength = 0.0;
        state.gust_timer -= dt;
        if state.gust_timer <= 0.0 {
            state.gust_active = true;
            state.gust_elapsed = 0.0;
            state.gust_dur = 1.8 + next_f32_01(&mut state.rng) * 3.4;
            state.gust_release = 6.0 + next_f32_01(&mut state.rng) * 8.0;
            state.gust_peak = 0.45 + next_f32_01(&mut state.rng) * 0.55;
            state.gust_sign = if next_f32_01(&mut state.rng) < 0.5 {
                -1.0
            } else {
                1.0
            };
        }
    }

    let gust_base = fall_rate.max(40.0);
    let gust_v = state.gust_sign * gust * state.gust_peak * state.gust_strength * gust_base * 2.8;
    let total_v = sway_v + gust_v;
    let dir = clamp_f32(total_v / 140.0, -1.0, 1.0);
    (total_v, dir)
}

#[inline]
fn take_neighbor_y(unvisited: &mut [u64; GRID_H], x: usize, y_hint: usize) -> Option<usize> {
    let bit = 1u64 << x;
    if (unvisited[y_hint] & bit) != 0 {
        unvisited[y_hint] &= !bit;
        return Some(y_hint);
    }
    if y_hint > 0 && (unvisited[y_hint - 1] & bit) != 0 {
        unvisited[y_hint - 1] &= !bit;
        return Some(y_hint - 1);
    }
    if y_hint + 1 < GRID_H && (unvisited[y_hint + 1] & bit) != 0 {
        unvisited[y_hint + 1] &= !bit;
        return Some(y_hint + 1);
    }
    None
}

/// Extracts up to `MAX_SURFACES` connected top-surface chains ordered left-to-right.
/// Neighbor rule `|dy| <= 1` at `x +/- 1` smoothly traces curved tops (head,
/// shoulders, raised hands) while naturally splitting across vertical drops.
fn extract_surfaces(
    surface_rows: &[u64; GRID_H],
    out: &mut [DetectedSurface; MAX_SURFACES],
) -> usize {
    let mut unvisited = *surface_rows;
    let mut count = 0usize;

    let mut y0 = 0usize;
    while y0 < GRID_H {
        while unvisited[y0] != 0 {
            let x0 = unvisited[y0].trailing_zeros() as usize;
            unvisited[y0] &= !(1u64 << x0);

            // Walk left first into a temp stack (reversed later), then right.
            let mut left_x = [0u8; MAX_SURF_PTS];
            let mut left_y = [0u8; MAX_SURF_PTS];
            let mut left_len = 0usize;
            let mut lx = x0;
            let mut ly = y0;
            while lx > 0 && left_len < MAX_SURF_PTS {
                let nx = lx - 1;
                if let Some(ny) = take_neighbor_y(&mut unvisited, nx, ly) {
                    left_x[left_len] = nx as u8;
                    left_y[left_len] = ny as u8;
                    left_len += 1;
                    lx = nx;
                    ly = ny;
                } else {
                    break;
                }
            }

            let mut pts_x = [0u8; MAX_SURF_PTS];
            let mut pts_y = [0u8; MAX_SURF_PTS];
            let mut len = 0usize;

            // Append reversed left side so chain is ordered strictly left-to-right.
            let mut i = left_len;
            while i > 0 && len < MAX_SURF_PTS {
                i -= 1;
                pts_x[len] = left_x[i];
                pts_y[len] = left_y[i];
                len += 1;
            }
            if len < MAX_SURF_PTS {
                pts_x[len] = x0 as u8;
                pts_y[len] = y0 as u8;
                len += 1;
            }

            let mut rx = x0;
            let mut ry = y0;
            while rx + 1 < GRID_W && len < MAX_SURF_PTS {
                let nx = rx + 1;
                if let Some(ny) = take_neighbor_y(&mut unvisited, nx, ry) {
                    pts_x[len] = nx as u8;
                    pts_y[len] = ny as u8;
                    len += 1;
                    rx = nx;
                    ry = ny;
                } else {
                    break;
                }
            }

            if len < 2 {
                continue;
            }

            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut k = 0usize;
            while k < len {
                sum_x += pts_x[k] as f32;
                sum_y += pts_y[k] as f32;
                k += 1;
            }
            let inv_len = 1.0 / len as f32;
            let cand = DetectedSurface {
                pts_x,
                pts_y,
                pts_len: len,
                cx: sum_x * inv_len,
                cy: sum_y * inv_len,
                width: (pts_x[len - 1] - pts_x[0] + 1) as f32,
            };

            if count < MAX_SURFACES {
                out[count] = cand;
                count += 1;
            } else {
                // Keep the widest surfaces if more than `MAX_SURFACES` exist.
                let mut min_i = 0usize;
                let mut j = 1usize;
                while j < MAX_SURFACES {
                    if out[j].width < out[min_i].width {
                        min_i = j;
                    }
                    j += 1;
                }
                if cand.width > out[min_i].width {
                    out[min_i] = cand;
                }
            }
        }
        y0 += 1;
    }

    count
}

#[inline]
fn point_index_for_bin(pts_len: usize, bin: usize) -> usize {
    if pts_len <= 1 {
        return 0;
    }
    ((bin * (pts_len - 1)) + (BIN_COUNT - 1) / 2) / (BIN_COUNT - 1)
}

#[inline]
fn bin_for_point_index(pts_len: usize, idx: usize) -> usize {
    if pts_len <= 1 {
        return BIN_COUNT / 2;
    }
    (idx * (BIN_COUNT - 1)) / (pts_len - 1)
}

/// Computes `sin(lean_angle)` for the whole silhouette by comparing the horizontal
/// center of its upper half against its lower half (0 = upright, `+` = leaning right).
/// Returns `(lean_sin, mid_y)` where `mid_y` splits upper leaning surfaces from base.
fn compute_shape_lean(sil_rows: &[u64; GRID_H], cell_w: f32, cell_h: f32) -> Option<(f32, f32)> {
    let mut y_min = GRID_H;
    let mut y_max = 0usize;
    let mut y = 0usize;
    while y < GRID_H {
        if sil_rows[y] != 0 {
            if y < y_min {
                y_min = y;
            }
            y_max = y;
        }
        y += 1;
    }
    if y_min >= y_max || (y_max - y_min) < 6 {
        return None;
    }
    let split_y = y_min + ((y_max - y_min) / 2);

    let mut top_w = 0.0f32;
    let mut top_x = 0.0f32;
    let mut top_y = 0.0f32;
    let mut bot_w = 0.0f32;
    let mut bot_x = 0.0f32;
    let mut bot_y = 0.0f32;

    y = y_min;
    while y <= y_max {
        let mut m = sil_rows[y];
        let mut row_cnt = 0.0f32;
        let mut row_sum_x = 0.0f32;
        while m != 0 {
            let x = m.trailing_zeros() as usize;
            m &= m - 1;
            row_cnt += 1.0;
            row_sum_x += x as f32;
        }
        if row_cnt > 0.0 {
            if y < split_y {
                top_w += row_cnt;
                top_x += row_sum_x;
                top_y += (y as f32) * row_cnt;
            } else {
                bot_w += row_cnt;
                bot_x += row_sum_x;
                bot_y += (y as f32) * row_cnt;
            }
        }
        y += 1;
    }
    if top_w < 1.0 || bot_w < 1.0 {
        return None;
    }
    let dx = (top_x / top_w - bot_x / bot_w) * cell_w;
    let dy = (bot_y / bot_w - top_y / top_w) * cell_h;
    if dy <= 1.0 {
        return None;
    }
    let inv_len = inv_sqrt(dx * dx + dy * dy);
    Some((clamp_f32(dx * inv_len, -0.95, 0.95), split_y as f32))
}

/// Shifts a surface's snow strip by `step` integer bins (`+` = right, `-` = left),
/// returning `(spill_left, spill_right)` for any snow pushed off the ends.
fn shift_surface_bins(s: &mut TrackedSurface, step: i32) -> (f32, f32) {
    if step == 0 {
        return (0.0, 0.0);
    }
    let mut new_bins = [0.0f32; BIN_COUNT];
    let mut new_slide = [false; BIN_COUNT];
    let mut spill_l = 0.0f32;
    let mut spill_r = 0.0f32;
    let mut b = 0usize;
    while b < BIN_COUNT {
        let nb = (b as i32) + step;
        if nb < 0 {
            spill_l += s.bins[b];
        } else if nb >= BIN_COUNT as i32 {
            spill_r += s.bins[b];
        } else {
            new_bins[nb as usize] = s.bins[b];
            new_slide[nb as usize] = s.sliding[b];
        }
        b += 1;
    }
    s.bins = new_bins;
    s.sliding = new_slide;
    (spill_l, spill_r)
}

/// Drops a tracked surface's snow into world-space falling clumps when it disappears.
fn release_surface_clumps(state: &mut SnowState, surf_idx: usize) {
    let s = state.surfaces[surf_idx];
    if s.pts_len == 0 {
        return;
    }
    let mut b = 0usize;
    while b < BIN_COUNT {
        let amt = s.bins[b];
        if amt > 0.08 {
            let pi = point_index_for_bin(s.pts_len, b);
            let px = s.pts_x[pi] as f32;
            let py = s.pts_y[pi] as f32;
            state.spawn_clump(px, py, s.vx * 0.4, s.vy * 0.3 + 2.0, amt);
        }
        b += 2; // stride 2 keeps clump list clean
    }
}

/// Core per-frame simulation step, separated from static globals for unit tests.
fn step_snow(
    state: &mut SnowState,
    input: &[u8],
    params_len: u32,
    output: &mut [u8; OUTPUT_CAP],
) -> i32 {
    if params_len < MIN_PARAMS_LEN || input.len() < PARAMS_OFFSET + 36 {
        return -1;
    }

    let dt = sanitize_clamp(read_f32_le(input, OFF_DT_SEC), 0.0, MAX_DT_SEC, 0.0);
    let time_sec = sanitize_clamp(read_f32_le(input, OFF_TIME_SEC), 0.0, 1.0e9, 0.0);
    let pts_ns = read_u64_le(input, OFF_PTS_NS);
    let width = read_u32_le(input, OFF_WIDTH).max(1) as f32;
    let height = read_u32_le(input, OFF_HEIGHT).max(1) as f32;
    let instance_seed = read_u64_le(input, OFF_INSTANCE_SEED);

    let sil_valid = read_u32_le(input, OFF_SIL_VALID) != 0;
    let grid = &input[OFF_SIL_GRID..OFF_SIL_GRID + GRID_LEN];

    let opacity = sanitize_clamp(read_f32_le(input, OFF_OPACITY), 0.0, 1.0, 0.0);
    let matte_threshold = sanitize_clamp(read_f32_le(input, OFF_MATTE_THRESHOLD), 0.0, 0.99, 0.5);

    let density = sanitize_clamp(read_f32_le(input, OFF_DENSITY), 0.0, 1.0, 0.5);
    let wind = sanitize_clamp(read_f32_le(input, OFF_WIND), 0.0, 1.0, 0.35);
    let gust = sanitize_clamp(read_f32_le(input, OFF_GUST), 0.0, 1.0, 0.5);
    let flake_size = sanitize_clamp(read_f32_le(input, OFF_FLAKE_SIZE), 0.25, 2.0, 1.0);
    let fall_speed = sanitize_clamp(read_f32_le(input, OFF_FALL_SPEED), 0.0, 2.0, 1.0);
    let landed = sanitize_clamp(read_f32_le(input, OFF_LANDED), 0.0, 1.0, 0.7);
    let accum_speed = sanitize_clamp(read_f32_le(input, OFF_ACCUM_SPEED), 0.0, 2.0, 1.0);
    let melt_speed = sanitize_clamp(read_f32_le(input, OFF_MELT_SPEED), 0.0, 1.0, 0.08);
    let drop_volume = sanitize_clamp(read_f32_le(input, OFF_DROP_VOLUME), 0.0, 1.0, 0.45);

    if !state.seeded {
        let seed = instance_seed ^ pts_ns ^ PRNG_SALT;
        state.rng = if seed == 0 { PRNG_SALT } else { seed };
        state.gust_timer = 5.0 + next_f32_01(&mut state.rng) * 14.0;
        state.seeded = true;
    }

    // Idle skip: if opacity is zero, or both falling snow and settled snow are off.
    if opacity <= 0.001 || (density <= 0.001 && (landed <= 0.001 || state.max_snow_u8 == 0)) {
        if landed <= 0.001 {
            state.clear_snow();
        }
        write_output_header(output, false, 0);
        return 0;
    }

    // Integrate falling snow motion smoothly across slider changes.
    let fall_rate = fall_speed * 120.0;
    let (wind_vx, wind_dir) = step_wind(state, dt, wind, gust, fall_rate);
    state.fall_near += dt * fall_rate;
    state.fall_far += dt * fall_rate * 0.45;
    state.wind_x += dt * wind_vx;

    const WRAP: f32 = 1_000_000.0;
    if state.fall_near > WRAP {
        state.fall_near -= WRAP;
    }
    if state.fall_far > WRAP {
        state.fall_far -= WRAP;
    }
    if abs_f32(state.wind_x) > WRAP {
        state.wind_x = if state.wind_x > 0.0 {
            state.wind_x - WRAP
        } else {
            state.wind_x + WRAP
        };
    }

    if landed <= 0.001 {
        state.clear_snow();
    } else {
        // Aspect scaling so grid slopes reflect true screen angles (16:9 cells are square).
        let cell_w = width / GRID_W as f32;
        let cell_h = height / GRID_H as f32;

        // 1) Build silhouette & exposed top-surface row masks via SWAR packing.
        // Fill 1-cell horizontal holes caused by noisy AI matting before extracting edges.
        let mut sil_rows = [0u64; GRID_H];
        let mut surface_rows = [0u64; GRID_H];
        if sil_valid {
            let mut y = 0usize;
            while y < GRID_H {
                let row_start = y * GRID_W;
                let r = build_row_mask(&grid[row_start..row_start + GRID_W]);
                sil_rows[y] = r | ((r << 1) & (r >> 1));
                y += 1;
            }
            y = 0;
            while y < GRID_H {
                let above = if y > 0 { sil_rows[y - 1] } else { 0u64 };
                surface_rows[y] = sil_rows[y] & !above;
                y += 1;
            }
        }

        // 1b) Compute the whole matting shape's vertical lean angle (`+` = leaning right).
        // Pure horizontal translation shifts upper & lower halves equally -> d_lean == 0.
        let mut d_lean_sin = 0.0f32;
        let mut lean_split_y = GRID_H as f32 * 0.5;
        if sil_valid {
            if let Some((raw_sin, split_y)) = compute_shape_lean(&sil_rows, cell_w, cell_h) {
                lean_split_y = split_y;
                if state.lean_valid {
                    let alpha = clamp_f32(dt * 8.0, 0.0, 0.45);
                    let next_sin = state.lean_sin + (raw_sin - state.lean_sin) * alpha;
                    d_lean_sin = next_sin - state.lean_sin;
                    state.lean_sin = next_sin;
                } else {
                    state.lean_sin = raw_sin;
                    state.lean_valid = true;
                }
            }
        } else {
            state.lean_valid = false;
            state.lean_sin = 0.0;
        }

        // 2) Extract connected surface lines (left-to-right curves).
        let mut detected = [DetectedSurface::empty(); MAX_SURFACES];
        let det_count = if sil_valid {
            extract_surfaces(&surface_rows, &mut detected)
        } else {
            0
        };

        // 3) Greedy best-cost matching from old tracked surfaces to detected surfaces.
        let mut det_used = [false; MAX_SURFACES];
        let mut surf_matched = [false; MAX_SURFACES];

        let mut pair_count = 0usize;
        let mut pair_s = [0u8; MAX_SURFACES * MAX_SURFACES];
        let mut pair_d = [0u8; MAX_SURFACES * MAX_SURFACES];
        let mut pair_cost = [0.0f32; MAX_SURFACES * MAX_SURFACES];

        let mut si = 0usize;
        while si < MAX_SURFACES {
            let s = &state.surfaces[si];
            if s.active {
                let pred_x = s.cx + s.vx * dt;
                let pred_y = s.cy + s.vy * dt;
                let max_dx = (8.0f32).max(s.width * 0.85);
                let mut di = 0usize;
                while di < det_count {
                    let d = &detected[di];
                    let dx = abs_f32(d.cx - pred_x);
                    let dy = abs_f32(d.cy - pred_y);
                    let ratio = if s.width > 0.5 { d.width / s.width } else { 1.0 };
                    if dx <= max_dx && dy <= 7.0 && ratio >= 0.30 && ratio <= 3.2 {
                        let cost = dx + dy * 1.5 + abs_f32(d.width - s.width) * 0.55;
                        pair_s[pair_count] = si as u8;
                        pair_d[pair_count] = di as u8;
                        pair_cost[pair_count] = cost;
                        pair_count += 1;
                    }
                    di += 1;
                }
            }
            si += 1;
        }

        // Select lowest-cost unmatched pairs.
        loop {
            let mut best = usize::MAX;
            let mut best_c = 1.0e30f32;
            let mut p = 0usize;
            while p < pair_count {
                let s_i = pair_s[p] as usize;
                let d_i = pair_d[p] as usize;
                if !surf_matched[s_i] && !det_used[d_i] && pair_cost[p] < best_c {
                    best_c = pair_cost[p];
                    best = p;
                }
                p += 1;
            }
            if best == usize::MAX {
                break;
            }
            let s_i = pair_s[best] as usize;
            let d_i = pair_d[best] as usize;
            surf_matched[s_i] = true;
            det_used[d_i] = true;

            let d = &detected[d_i];
            let s = &mut state.surfaces[s_i];
            if dt > 1.0e-4 {
                let vel_alpha = clamp_f32(dt * 8.0, 0.0, 0.45);
                let acc_alpha = clamp_f32(dt * 5.0, 0.0, 0.25);
                let inst_vx = clamp_f32((d.cx - s.cx) / dt, -80.0, 80.0);
                let inst_vy = clamp_f32((d.cy - s.cy) / dt, -80.0, 80.0);
                let nvx = s.vx + (inst_vx - s.vx) * vel_alpha;
                let nvy = s.vy + (inst_vy - s.vy) * vel_alpha;
                // Acceleration (near zero during steady constant-velocity translation).
                let inst_ax = clamp_f32((nvx - s.vx) / dt, -400.0, 400.0);
                let inst_ay = clamp_f32((nvy - s.vy) / dt, -400.0, 400.0);
                s.ax = s.ax + (inst_ax - s.ax) * acc_alpha;
                s.ay = s.ay + (inst_ay - s.ay) * acc_alpha;
                s.vx = nvx;
                s.vy = nvy;
            } else {
                s.ax = 0.0;
                s.ay = 0.0;
            }
            s.cx = d.cx;
            s.cy = d.cy;
            s.width = d.width;
            s.pts_x = d.pts_x;
            s.pts_y = d.pts_y;
            s.pts_len = d.pts_len;
            s.grace = 0;
        }

        // Age unmatched surfaces; drop snow as falling clumps when grace expires.
        si = 0;
        while si < MAX_SURFACES {
            if state.surfaces[si].active && !surf_matched[si] {
                state.surfaces[si].grace += 1;
                if state.surfaces[si].grace > GRACE_FRAMES {
                    release_surface_clumps(state, si);
                    state.surfaces[si] = TrackedSurface::empty();
                } else {
                    // Gently coast during brief flicker.
                    state.surfaces[si].ax *= 0.5;
                    state.surfaces[si].ay *= 0.5;
                }
            }
            si += 1;
        }

        // Allocate newly detected unmatched surfaces with clean bare snow strips.
        let mut di = 0usize;
        while di < det_count {
            if !det_used[di] {
                let d = &detected[di];
                let mut slot = 0usize;
                while slot < MAX_SURFACES {
                    if !state.surfaces[slot].active {
                        let mut ns = TrackedSurface::empty();
                        ns.active = true;
                        ns.cx = d.cx;
                        ns.cy = d.cy;
                        ns.width = d.width;
                        ns.pts_x = d.pts_x;
                        ns.pts_y = d.pts_y;
                        ns.pts_len = d.pts_len;
                        state.surfaces[slot] = ns;
                        break;
                    }
                    slot += 1;
                }
            }
            di += 1;
        }

        // 4) Per-surface accumulation, Coulomb static/kinetic friction, sliding & melting.
        let accum_rate = dt * FULL_ACCUM_PER_SEC * density * (0.3 + 0.7 * fall_speed) * accum_speed;
        let gust_erode = if state.gust_strength > 0.35 {
            (state.gust_strength - 0.35) * gust * 0.25 * dt
        } else {
            0.0
        };
        let melt_rate = dt * MAX_MELT_PER_SEC * melt_speed + gust_erode;
        let slide_frac = clamp_f32(dt * SLIDE_TRANSFER_RATE, 0.0, 0.75);
        let level_frac = clamp_f32(dt * LEVEL_RATE, 0.0, 0.35);

        si = 0;
        while si < MAX_SURFACES {
            if !state.surfaces[si].active || state.surfaces[si].grace > 0 {
                si += 1;
                continue;
            }

            let pts_len = state.surfaces[si].pts_len;
            if pts_len < 2 {
                si += 1;
                continue;
            }

            // Unified effective gravity: g_eff = g - a (y-down: g = (0, 1)).
            let s_ax = state.surfaces[si].ax;
            let s_ay = state.surfaces[si].ay;
            let s_vx = state.surfaces[si].vx;
            let s_vy = state.surfaces[si].vy;
            let gx = clamp_f32(-s_ax * INERTIA_ACCEL_SCALE, -1.5, 1.5);
            let gy = clamp_f32(1.0 - s_ay * INERTIA_ACCEL_SCALE, 0.25, 2.0);

            // Shift snow along upper surfaces when the whole matting shape leans
            // sideways so the cap stays glued to the tilted surface line.
            let mut lean_spill_l = 0.0f32;
            let mut lean_spill_r = 0.0f32;
            if abs_f32(d_lean_sin) > 1.0e-5 && state.surfaces[si].cy < lean_split_y {
                state.surfaces[si].bin_shift_accum +=
                    d_lean_sin * LEAN_SHIFT_FACTOR * (BIN_COUNT - 1) as f32;
                let step = state.surfaces[si].bin_shift_accum as i32;
                if step != 0 {
                    state.surfaces[si].bin_shift_accum -= step as f32;
                    let (sl, sr) = shift_surface_bins(&mut state.surfaces[si], step);
                    lean_spill_l = sl;
                    lean_spill_r = sr;
                }
            }

            let prev_bins = state.surfaces[si].bins;
            let mut next_bins = prev_bins;
            let mut spill_left_amt = lean_spill_l;
            let mut spill_right_amt = lean_spill_r;

            let mut b = 0usize;
            while b < BIN_COUNT {
                // Compute smoothed local tangent over a wide window so grid staircasing
                // on gentle slopes does not falsely trigger sliding.
                let pi = point_index_for_bin(pts_len, b);
                let span = 3usize.min(pts_len - 1);
                let i0 = pi.saturating_sub(span);
                let i1 = (pi + span).min(pts_len - 1);
                let tx_raw = (state.surfaces[si].pts_x[i1] as f32
                    - state.surfaces[si].pts_x[i0] as f32)
                    * cell_w;
                let ty_raw = (state.surfaces[si].pts_y[i1] as f32
                    - state.surfaces[si].pts_y[i0] as f32)
                    * cell_h;
                let len_sq = tx_raw * tx_raw + ty_raw * ty_raw;
                let inv_l = inv_sqrt(len_sq);
                let tx = if inv_l > 0.0 { tx_raw * inv_l } else { 1.0 };
                let ty = if inv_l > 0.0 { ty_raw * inv_l } else { 0.0 };
                // Outward normal pointing upward (-y when flat left-to-right).
                let nx = ty;
                let ny = -tx;

                // Normal load (positive when gravity presses snow onto surface) & shear.
                let gn = -(gx * nx + gy * ny);
                let gt = gx * tx + gy * ty;

                let cur = prev_bins[b];
                let was_sliding = state.surfaces[si].sliding[b];
                let thresh = if was_sliding { MU_KINETIC } else { MU_STATIC };
                let should_slide = cur > 0.02 && (gn <= 0.0 || abs_f32(gt) > thresh * gn);
                state.surfaces[si].sliding[b] = should_slide;

                let mut delta_out = -cur.min(melt_rate);

                // Accumulate on upward-facing bins (reduced when steep/sliding).
                if accum_rate > 0.0 {
                    let cos_up = (-ny).max(0.0);
                    let stick = if should_slide { 0.25 } else { 1.0 };
                    delta_out += accum_rate * cos_up.max(0.15) * stick;
                }

                let avail = (cur + delta_out).max(0.0);
                // Slide downhill symmetrically using `prev_bins` snapshot (no left/right cascade bias).
                if should_slide && avail > 0.005 {
                    let move_amt = avail * slide_frac;
                    next_bins[b] = clamp_f32(next_bins[b] + delta_out - move_amt, 0.0, 1.0);
                    if gt >= 0.0 {
                        if b + 1 < BIN_COUNT {
                            next_bins[b + 1] = (next_bins[b + 1] + move_amt).min(1.0);
                        } else {
                            spill_right_amt += move_amt;
                        }
                    } else if b > 0 {
                        next_bins[b - 1] = (next_bins[b - 1] + move_amt).min(1.0);
                    } else {
                        spill_left_amt += move_amt;
                    }
                } else {
                    next_bins[b] = clamp_f32(next_bins[b] + delta_out, 0.0, 1.0);
                }

                b += 1;
            }

            // Gentle leveling between adjacent settled bins (keeps mounds smooth).
            b = 0;
            while b + 1 < BIN_COUNT {
                let a = next_bins[b];
                let c = next_bins[b + 1];
                let diff = a - c;
                if abs_f32(diff) > 0.04 {
                    let flow = diff * level_frac;
                    next_bins[b] = clamp_f32(a - flow, 0.0, 1.0);
                    next_bins[b + 1] = clamp_f32(c + flow, 0.0, 1.0);
                }
                b += 1;
            }

            state.surfaces[si].bins = next_bins;

            if spill_left_amt > 0.025 && drop_volume > 0.01 {
                let lx = state.surfaces[si].pts_x[0] as f32;
                let ly = state.surfaces[si].pts_y[0] as f32;
                state.spawn_clump(lx - 1.2, ly, s_vx * 0.45 - 3.0, s_vy * 0.3 + 2.0, spill_left_amt.max(0.45) * (0.4 + 0.6 * drop_volume));
            }
            if spill_right_amt > 0.025 && drop_volume > 0.01 {
                let rx = state.surfaces[si].pts_x[pts_len - 1] as f32;
                let ry = state.surfaces[si].pts_y[pts_len - 1] as f32;
                state.spawn_clump(rx + 1.2, ry, s_vx * 0.45 + 3.0, s_vy * 0.3 + 2.0, spill_right_amt.max(0.45) * (0.4 + 0.6 * drop_volume));
            }

            si += 1;
        }

        // 5) Advance world-space falling clumps; land on any silhouette surface below.
        let wind_accel = wind_dir * 6.0;
        let mut ci = 0usize;
        while ci < MAX_CLUMPS {
            if state.clumps[ci].active {
                let mut c = state.clumps[ci];
                c.vx += wind_accel * dt;
                c.vy = (c.vy + CLUMP_GRAVITY * dt).min(CLUMP_MAX_VY);
                c.x += c.vx * dt;
                c.y += c.vy * dt;
                c.amount = (c.amount - melt_rate * 0.35).max(0.0);

                if c.amount <= 0.02 || c.y >= GRID_H as f32 || c.x < -1.0 || c.x > GRID_W as f32 {
                    state.clumps[ci].active = false;
                } else {
                    // Round to nearest cell center (matches `(c.x + 0.5) / GRID_W` export)
                    // so left and right edge spills collide symmetrically.
                    let ix = clamp_f32(c.x + 0.5, 0.0, (GRID_W - 1) as f32) as usize;
                    let iy = clamp_f32(c.y + 0.5, 0.0, (GRID_H - 1) as f32) as usize;
                    if sil_valid && (sil_rows[iy] & (1u64 << ix)) != 0 {
                        // Deposit onto the matching surface below if present.
                        let mut landed_on_surface = false;
                        let mut s_idx = 0usize;
                        while s_idx < MAX_SURFACES && !landed_on_surface {
                            let s = &mut state.surfaces[s_idx];
                            if s.active && s.grace == 0 && s.pts_len >= 2 {
                                let x0 = s.pts_x[0] as usize;
                                let x1 = s.pts_x[s.pts_len - 1] as usize;
                                if ix >= x0 && ix <= x1 {
                                    let pi = (ix - x0).min(s.pts_len - 1);
                                    let sy = s.pts_y[pi] as usize;
                                    if iy <= sy + 2 && iy + 2 >= sy {
                                        let bin = bin_for_point_index(s.pts_len, pi);
                                        s.bins[bin] = (s.bins[bin] + c.amount * 0.85).min(1.0);
                                        landed_on_surface = true;
                                    }
                                }
                            }
                            s_idx += 1;
                        }
                        state.clumps[ci].active = false;
                    } else {
                        state.clumps[ci] = c;
                    }
                }
            }
            ci += 1;
        }

        // 6) Temporally smooth settled surfaces and stamp into `state.packed`:
        //      0         = empty
        //      1..=127   = settled snow (smoothed across frames to eliminate AI flicker)
        //      128..=255 = falling/dripping snow clump (thick fluid teardrop)
        let mut target_rows = [0u64; GRID_H];
        let mut target_settled = [0.0f32; GRID_LEN];
        si = 0;
        while si < MAX_SURFACES {
            let s = &state.surfaces[si];
            if s.active && s.pts_len >= 2 {
                let mut i = 0usize;
                while i < s.pts_len {
                    let bin = bin_for_point_index(s.pts_len, i);
                    let val = clamp_f32(s.bins[bin], 0.0, 1.0);
                    if val > 0.0 {
                        let px = s.pts_x[i] as usize;
                        // 3-tap vertical average smooth on surface row stops 1-row shimmer.
                        let y_mid = s.pts_y[i] as usize;
                        let y_l = if i > 0 { s.pts_y[i - 1] as usize } else { y_mid };
                        let y_r = if i + 1 < s.pts_len { s.pts_y[i + 1] as usize } else { y_mid };
                        let py = ((y_l + y_mid * 2 + y_r + 2) >> 2).min(GRID_H - 1);
                        let idx = py * GRID_W + px;
                        if val > target_settled[idx] {
                            target_settled[idx] = val;
                            target_rows[py] |= 1u64 << px;
                        }
                        // Slight bridge for diagonal steps so sloped edges never flash sparse.
                        if i > 0 && s.pts_y[i] != s.pts_y[i - 1] {
                            let bridge_idx = y_mid * GRID_W + px;
                            if val * 0.92 > target_settled[bridge_idx] {
                                target_settled[bridge_idx] = val * 0.92;
                                target_rows[y_mid] |= 1u64 << px;
                            }
                        }
                    }
                    i += 1;
                }
            }
            si += 1;
        }

        // Temporal EMA on ONLY active/previously-active cells (low wasmi fuel!).
        state.packed.fill(0);
        let rise_a = clamp_f32(dt * 14.0, 0.0, 0.65);
        let fall_a = clamp_f32(dt * 16.0, 0.0, 0.72);
        let mut max_u8: u8 = 0;
        let mut row = 0usize;
        while row < GRID_H {
            let mut active_mask = state.smooth_rows[row] | target_rows[row];
            let mut next_mask = 0u64;
            while active_mask != 0 {
                let x = active_mask.trailing_zeros() as usize;
                active_mask &= active_mask - 1;
                let idx = row * GRID_W + x;
                let t = target_settled[idx];
                let cur = state.smooth_settled[idx];
                let next = if t >= cur {
                    cur + (t - cur) * rise_a
                } else {
                    cur + (t - cur) * fall_a
                };
                if next < 0.008 {
                    state.smooth_settled[idx] = 0.0;
                } else {
                    state.smooth_settled[idx] = next;
                    next_mask |= 1u64 << x;
                    let b = ((next * 254.0) as u8).saturating_add(1);
                    state.packed[idx] = b;
                    if b > max_u8 {
                        max_u8 = b;
                    }
                }
            }
            state.smooth_rows[row] = next_mask;
            row += 1;
        }

        // Track if any clumps are active so shader runs even if settled snow is zero.
        let mut has_active_clump = false;
        if drop_volume > 0.01 {
            ci = 0;
            while ci < MAX_CLUMPS {
                if state.clumps[ci].active {
                    has_active_clump = true;
                    break;
                }
                ci += 1;
            }
        }
        if has_active_clump && max_u8 == 0 {
            max_u8 = 1;
        }

        state.max_snow_u8 = max_u8;
    }

    // Write output header + SnowUniforms (3,152 B).
    write_output_header(output, true, SNOW_UNIFORMS_BYTES as u32);
    let u = &mut output[WASM_OUTPUT_HEADER_BYTES..WASM_OUTPUT_HEADER_BYTES + SNOW_UNIFORMS_BYTES];

    // 0..16
    write_f32_le(u, 0, width);
    write_f32_le(u, 4, height);
    write_f32_le(u, 8, opacity);
    write_f32_le(u, 12, matte_threshold);
    // 16..32
    write_f32_le(u, 16, time_sec);
    write_f32_le(u, 20, state.fall_far);
    write_f32_le(u, 24, state.fall_near);
    write_f32_le(u, 28, state.wind_x);
    // 32..48
    write_f32_le(u, 32, density);
    write_f32_le(u, 36, wind);
    write_f32_le(u, 40, flake_size);
    write_f32_le(u, 44, landed);
    // 48..64
    write_f32_le(u, 48, state.gust_strength * gust);
    write_f32_le(u, 52, state.max_snow_u8 as f32 / 255.0);
    write_f32_le(u, 56, wind_dir);
    write_f32_le(u, 60, drop_volume);

    // 64..848: export up to `MAX_GPU_DROPS` exact continuous-space drops for pixel-sharp anime SDF.
    let mut out_drops = 0usize;
    if drop_volume > 0.01 && landed > 0.001 {
        let cell_px_x = width / GRID_W as f32;
        let cell_px_y = height / GRID_H as f32;
        let res_scale = height / 1080.0;
        let mut ci = 0usize;
        while ci < MAX_CLUMPS && out_drops < MAX_GPU_DROPS {
            let c = &state.clumps[ci];
            if c.active {
                let base = DROPS_OFFSET + out_drops * 32;
                let uv_x = (c.x + 0.5) / GRID_W as f32;
                let uv_y = (c.y + 0.5) / GRID_H as f32;
                let r_px = (6.0 + 13.0 * drop_volume) * (0.65 + 0.55 * c.amount) * res_scale;
                let vpx_x = c.vx * cell_px_x;
                let vpx_y = c.vy * cell_px_y;
                let inv_v = inv_sqrt(vpx_x * vpx_x + vpx_y * vpx_y);
                let dx = if inv_v > 0.0 { vpx_x * inv_v } else { 0.0 };
                let dy = if inv_v > 0.0 { vpx_y * inv_v } else { 1.0 };
                let speed_px = if inv_v > 0.0 { 1.0 / inv_v } else { 0.0 };
                let stretch_px = clamp_f32(
                    r_px * (1.2 + speed_px * 0.0022),
                    r_px * 1.1,
                    r_px * 3.2,
                );
                let alpha = clamp_f32(c.amount * 1.6, 0.0, 1.0);
                // DropGpu { pos_r_a: vec4<f32>, vel_s_pad: vec4<f32> }
                write_f32_le(u, base, uv_x);
                write_f32_le(u, base + 4, uv_y);
                write_f32_le(u, base + 8, r_px);
                write_f32_le(u, base + 12, alpha);
                write_f32_le(u, base + 16, dx);
                write_f32_le(u, base + 20, dy);
                write_f32_le(u, base + 24, stretch_px);
                write_f32_le(u, base + 28, ci as f32 * 1.73);
                out_drops += 1;
            }
            ci += 1;
        }
    }
    u[DROPS_HEADER_OFFSET..DROPS_HEADER_OFFSET + 4]
        .copy_from_slice(&(out_drops as u32).to_le_bytes());
    u[DROPS_HEADER_OFFSET + 4..DROPS_HEADER_OFFSET + 16].fill(0);
    // Zero remaining unused drop slots for determinism.
    if out_drops < MAX_GPU_DROPS {
        let zero_start = DROPS_OFFSET + out_drops * 32;
        u[zero_start..ACCUM_OFFSET].fill(0);
    }

    // 848..3152: single bulk memory.copy of the packed 64x36 settled snow grid.
    u[ACCUM_OFFSET..SNOW_UNIFORMS_BYTES].copy_from_slice(&state.packed);

    0
}

#[no_mangle]
pub extern "C" fn gc_input_ptr() -> u32 {
    INPUT_BUF.0.get() as usize as u32
}

#[no_mangle]
pub extern "C" fn gc_input_cap() -> u32 {
    INPUT_CAP as u32
}

#[no_mangle]
pub extern "C" fn gc_output_ptr() -> u32 {
    OUTPUT_BUF.0.get() as usize as u32
}

#[no_mangle]
pub extern "C" fn gc_output_cap() -> u32 {
    OUTPUT_CAP as u32
}

#[no_mangle]
pub extern "C" fn gc_init() -> i32 {
    // SAFETY: Single-threaded, non-reentrant Wasm guest execution inside an
    // isolated `wasmi::Store` per LayerInstance.
    unsafe {
        *STATE.0.get() = SnowState::new();
        let output = &mut *OUTPUT_BUF.0.get();
        write_output_header(output, false, 0);
    }
    0
}

#[no_mangle]
pub extern "C" fn gc_update(params_len: u32) -> i32 {
    // SAFETY: Single-threaded, non-reentrant Wasm guest execution; disjoint
    // static buffers are borrowed exclusively for the duration of this call.
    unsafe {
        let state = &mut *STATE.0.get();
        let input = &*INPUT_BUF.0.get();
        let output = &mut *OUTPUT_BUF.0.get();
        step_snow(state, input, params_len, output)
    }
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

#[cfg(test)]
mod tests {
    use super::*;
    use greencam_wasm_abi::{write_u32_le, HOST_API_VERSION, UPDATE_RESULT_MAGIC};

    fn make_input(
        dt: f32,
        time_sec: f32,
        valid: u32,
        opacity: f32,
        density: f32,
        landed: f32,
        accum_speed: f32,
        melt_speed: f32,
    ) -> [u8; INPUT_CAP] {
        let mut buf = [0u8; INPUT_CAP];
        write_f32_le(&mut buf, OFF_DT_SEC, dt);
        write_f32_le(&mut buf, OFF_TIME_SEC, time_sec);
        write_u32_le(&mut buf, OFF_WIDTH, 1280);
        write_u32_le(&mut buf, OFF_HEIGHT, 720);
        buf[OFF_INSTANCE_SEED..OFF_INSTANCE_SEED + 8].copy_from_slice(&42u64.to_le_bytes());

        write_u32_le(&mut buf, OFF_SIL_VALID, valid);

        write_f32_le(&mut buf, OFF_OPACITY, opacity);
        write_f32_le(&mut buf, OFF_MATTE_THRESHOLD, 0.5);

        write_f32_le(&mut buf, OFF_DENSITY, density);
        write_f32_le(&mut buf, OFF_WIND, 0.0);
        write_f32_le(&mut buf, OFF_GUST, 0.0);
        write_f32_le(&mut buf, OFF_FLAKE_SIZE, 1.0);
        write_f32_le(&mut buf, OFF_FALL_SPEED, 1.0);
        write_f32_le(&mut buf, OFF_LANDED, landed);
        write_f32_le(&mut buf, OFF_ACCUM_SPEED, accum_speed);
        write_f32_le(&mut buf, OFF_MELT_SPEED, melt_speed);
        write_f32_le(&mut buf, OFF_DROP_VOLUME, 0.45);
        buf
    }

    fn fill_rect(input: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize) {
        for y in y0..y1 {
            for x in x0..x1 {
                input[OFF_SIL_GRID + y * GRID_W + x] = 255;
            }
        }
    }

    fn read_header(output: &[u8; OUTPUT_CAP]) -> (u32, u16, u16, u32) {
        (
            read_u32_le(output, 0),
            u16::from_le_bytes([output[4], output[5]]),
            u16::from_le_bytes([output[6], output[7]]),
            read_u32_le(output, 8),
        )
    }

    fn grid_byte(output: &[u8; OUTPUT_CAP], x: usize, y: usize) -> u8 {
        output[WASM_OUTPUT_HEADER_BYTES + ACCUM_OFFSET + y * GRID_W + x]
    }

    #[test]
    fn swar_build_row_mask_matches_naive() {
        let mut row = [0u8; GRID_W];
        for i in 0..GRID_W {
            row[i] = if i % 3 == 0 || i == 63 || i == 7 || i == 8 {
                128
            } else {
                127
            };
        }
        let mut expected = 0u64;
        for (i, &b) in row.iter().enumerate() {
            if b >= 128 {
                expected |= 1u64 << i;
            }
        }
        assert_eq!(build_row_mask(&row), expected);
        assert_eq!(build_row_mask(&[255u8; GRID_W]), u64::MAX);
        assert_eq!(build_row_mask(&[0u8; GRID_W]), 0);
    }

    #[test]
    fn snow_carries_horizontally_with_moving_surface_no_backward_slide() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let mut input = make_input(0.05, 0.0, 1, 1.0, 1.0, 1.0, 2.0, 0.0);
        // Start flat surface centered around x=40..52 at y=12.
        fill_rect(&mut input, 40, 12, 52, 24);
        for i in 0..30 {
            write_f32_le(&mut input, OFF_TIME_SEC, i as f32 * 0.05);
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        let initial_val = grid_byte(&output, 46, 12);
        assert!(initial_val > 50 && initial_val <= 127, "expected solid settled snow, got {initial_val}");

        // Stop new accumulation and translate the entire shape left smoothly to x=20..32.
        write_f32_le(&mut input, OFF_ACCUM_SPEED, 0.0);
        let mut x0 = 40isize;
        while x0 > 20 {
            x0 -= 1;
            input[OFF_SIL_GRID..OFF_SIL_GRID + GRID_LEN].fill(0);
            fill_rect(&mut input, x0 as usize, 12, (x0 + 12) as usize, 24);
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        // Let temporal display smoothing settle onto the new position.
        for _ in 0..8 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }

        // Snow must have traveled LEFT with the surface, NOT stayed at x=46!
        let moved_val = grid_byte(&output, 26, 12);
        let old_pos_val = grid_byte(&output, 46, 12);
        assert!(
            moved_val >= initial_val.saturating_sub(15),
            "expected snow to move left with surface: moved={moved_val}, initial={initial_val}"
        );
        assert_eq!(old_pos_val, 0, "old screen position must be empty");
    }

    #[test]
    fn snow_accumulates_on_multiple_separate_surfaces() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let mut input = make_input(0.05, 0.0, 1, 1.0, 1.0, 1.0, 2.0, 0.0);
        // Three separate surfaces (e.g., head + two shoulders / hands).
        fill_rect(&mut input, 26, 10, 38, 28);
        fill_rect(&mut input, 10, 22, 24, 34);
        fill_rect(&mut input, 40, 22, 54, 34);

        for _ in 0..30 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }

        assert!(grid_byte(&output, 32, 10) > 45);
        assert!(grid_byte(&output, 16, 22) > 45);
        assert!(grid_byte(&output, 46, 22) > 45);
        assert_eq!(grid_byte(&output, 32, 20), 0);
    }

    #[test]
    fn steep_slope_slides_snow_downhill_and_spills_clump() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let mut input = make_input(0.05, 0.0, 1, 1.0, 1.0, 1.0, 0.0, 0.0);
        // Steep ~45-degree line sloping downward to the right (y = 8 + (x - 20)).
        for x in 20..36 {
            let top = 8 + (x - 20);
            fill_rect(&mut input, x, top, x + 1, 35);
        }

        // First register surface with one step, then preload full snow strip.
        assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        let s_idx = state
            .surfaces
            .iter()
            .position(|s| s.active)
            .expect("expected active surface");
        state.surfaces[s_idx].bins = [0.9; BIN_COUNT];

        // Step simulation with no new accumulation; snow should slide downhill & spill.
        for _ in 0..16 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }

        let top_end = state.surfaces[s_idx].bins[2];
        let low_end = state.surfaces[s_idx].bins[BIN_COUNT - 3];
        assert!(
            top_end < 0.7,
            "expected snow to slide off uphill end, got {top_end}"
        );
        assert!(
            low_end > top_end || state.clumps.iter().any(|c| c.active),
            "expected snow to slide downhill or spill clumps"
        );
    }

    #[test]
    fn vanishing_surface_releases_falling_clumps() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let mut input = make_input(0.05, 0.0, 1, 1.0, 1.0, 1.0, 2.0, 0.0);
        fill_rect(&mut input, 26, 10, 38, 20);
        for _ in 0..25 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        assert!(state.max_snow_u8 > 25);

        // Remove silhouette; after grace frames, snow should detach into falling clumps.
        input[OFF_SIL_GRID..OFF_SIL_GRID + GRID_LEN].fill(0);
        write_f32_le(&mut input, OFF_ACCUM_SPEED, 0.0);
        for _ in 0..(GRACE_FRAMES as usize + 2) {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        assert!(state.surfaces.iter().all(|s| !s.active));
        assert!(
            state.clumps.iter().any(|c| c.active),
            "expected released falling clumps"
        );
        let drop_count = read_u32_le(&output, WASM_OUTPUT_HEADER_BYTES + DROPS_HEADER_OFFSET);
        assert!(drop_count > 0, "expected exported GPU drops, got {drop_count}");
    }

    #[test]
    fn melts_away_when_accumulation_stops() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let mut input = make_input(0.05, 0.0, 1, 1.0, 1.0, 1.0, 2.0, 0.0);
        fill_rect(&mut input, 24, 12, 40, 30);
        for _ in 0..25 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        assert!(state.max_snow_u8 > 25);

        write_f32_le(&mut input, OFF_ACCUM_SPEED, 0.0);
        write_f32_le(&mut input, OFF_MELT_SPEED, 1.0);
        for _ in 0..160 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        assert_eq!(state.max_snow_u8, 0);
    }

    #[test]
    fn head_lean_shifts_snow_along_upper_surface() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let mut input = make_input(0.05, 0.0, 1, 1.0, 1.0, 1.0, 0.0, 0.0);
        // Upright silhouette: head centered at x=26..38, shoulders x=14..50.
        fill_rect(&mut input, 26, 8, 38, 18);
        fill_rect(&mut input, 14, 18, 50, 36);
        assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        assert!(state.lean_sin.abs() < 0.01, "upright lean should be ~0");

        // Preload snow centered on the top surface (bins 12..20).
        let top_idx = state
            .surfaces
            .iter()
            .position(|s| s.active && s.cy < 12.0)
            .expect("expected upper head surface");
        for b in 12..20 {
            state.surfaces[top_idx].bins[b] = 0.9;
        }
        let center_before = weighted_bin_center(&state.surfaces[top_idx].bins);

        // Lean upper part steadily RIGHT while lower torso stays put.
        for dx in 1..=6 {
            input[OFF_SIL_GRID..OFF_SIL_GRID + GRID_LEN].fill(0);
            fill_rect(&mut input, 26 + dx, 8, 38 + dx, 18);
            fill_rect(&mut input, 14, 18, 50, 36);
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        for _ in 0..8 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }

        assert!(
            state.lean_sin > 0.15,
            "expected positive right lean, got {}",
            state.lean_sin
        );
        let center_after = weighted_bin_center(&state.surfaces[top_idx].bins);
        assert!(
            center_after > center_before + 1.5,
            "expected snow to shift right along leaning surface: {center_before} -> {center_after}"
        );
    }

    fn weighted_bin_center(bins: &[f32; BIN_COUNT]) -> f32 {
        let mut wsum = 0.0f32;
        let mut xsum = 0.0f32;
        for (i, &v) in bins.iter().enumerate() {
            wsum += v;
            xsum += v * i as f32;
        }
        if wsum > 0.0 {
            xsum / wsum
        } else {
            0.0
        }
    }

    #[test]
    fn one_frame_matte_hole_does_not_flash_to_zero() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let mut input = make_input(0.016, 0.0, 1, 1.0, 1.0, 1.0, 2.0, 0.0);
        fill_rect(&mut input, 24, 12, 40, 24);
        for _ in 0..60 {
            assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        }
        let steady = grid_byte(&output, 32, 12);
        assert!(steady > 15, "expected steady settled snow, got {steady}");

        // 1-frame AI matting hole at x=32, y=12 should NOT flash to zero.
        input[OFF_SIL_GRID + 12 * GRID_W + 32] = 0;
        assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        let after_hole = grid_byte(&output, 32, 12);
        assert!(after_hole >= steady / 2, "expected flicker resistance: {steady} -> {after_hole}");
    }

    #[test]
    fn lean_left_and_right_spawn_symmetric_drops() {
        let count_side_drops = |lean_dx: i32| -> (usize, usize) {
            let mut state = SnowState::new();
            let mut output = [0u8; OUTPUT_CAP];
            let mut input = make_input(1.0 / 60.0, 0.0, 1, 1.0, 0.5, 0.7, 1.0, 0.08);
            let fill_head = |buf: &mut [u8], dx: i32| {
                buf[OFF_SIL_GRID..OFF_SIL_GRID + GRID_LEN].fill(0);
                for y in 7usize..22 {
                    let cy = y as f32 - 14.0;
                    let hw = ((49.0 - cy * cy).max(0.0)).sqrt() * 1.1;
                    let hw = (hw + 0.5) as i32;
                    let x0 = (32 + dx - hw).max(0) as usize;
                    let x1 = (32 + dx + hw + 1).min(GRID_W as i32) as usize;
                    fill_rect(buf, x0, y, x1, y + 1);
                }
                for y in 22usize..36 {
                    let hw = (6 + (y - 22) * 3).min(24);
                    fill_rect(buf, 32 - hw, y, 32 + hw + 1, y + 1);
                }
            };
            fill_head(&mut input, 0);
            for i in 0..300 {
                write_f32_le(&mut input, OFF_TIME_SEC, i as f32 / 60.0);
                assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
            }
            let mut left = 0usize;
            let mut right = 0usize;
            for i in 0..120 {
                let dx = ((lean_dx as f32) * (i as f32 / 20.0).min(1.0)) as i32;
                fill_head(&mut input, dx);
                write_f32_le(&mut input, OFF_TIME_SEC, 5.0 + i as f32 / 60.0);
                assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
                let cnt = read_u32_le(&output, WASM_OUTPUT_HEADER_BYTES + DROPS_HEADER_OFFSET) as usize;
                for d in 0..cnt {
                    let ux = read_f32_le(&output, WASM_OUTPUT_HEADER_BYTES + DROPS_OFFSET + d * 32);
                    if ux < 0.5 {
                        left += 1;
                    } else {
                        right += 1;
                    }
                }
            }
            (left, right)
        };

        let (ll, lr) = count_side_drops(-6);
        let (rl, rr) = count_side_drops(6);
        assert!(ll > 0 && lr == 0, "left lean should drop left only: ({ll}, {lr})");
        assert!(rr > 0 && rl == 0, "right lean should drop right only: ({rl}, {rr})");
    }

    #[test]
    fn idle_returns_inactive_and_uniform_size_is_16b_aligned() {
        let mut state = SnowState::new();
        let mut output = [0u8; OUTPUT_CAP];
        let input = make_input(0.016, 0.0, 0, 0.0, 0.5, 0.7, 1.0, 0.08);
        assert_eq!(step_snow(&mut state, &input, 80, &mut output), 0);
        assert_eq!(read_header(&output).2, 0);
        assert_eq!(read_header(&output).0, UPDATE_RESULT_MAGIC);
        assert_eq!(read_header(&output).1, HOST_API_VERSION as u16);
        assert_eq!(SNOW_UNIFORMS_BYTES % 16, 0);
        assert_eq!(SNOW_UNIFORMS_BYTES, 3_152);
        assert_eq!(gc_input_cap() as usize, INPUT_CAP);
        assert_eq!(gc_output_cap() as usize, OUTPUT_CAP);
        assert_eq!(gc_init(), 0);
        assert_eq!(gc_update(80), 0);
        assert_eq!(step_snow(&mut state, &input, 32, &mut output), -1);
    }
}
