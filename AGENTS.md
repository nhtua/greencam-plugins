# AGENTS.md

`nhtua/greencam-plugins` — every GreenCam plugin lives here, published as one multi-plugin repo.
GreenCam is a virtual green-backdrop webcam; plugins are declarative WGSL filters, asset-backed
filters, AI-matted backdrops, and PNG/JPEG/GIF overlays.

## Current state

- Repo contains only `LICENSE` (single commit on `main`). No plugins, manifests, build files, or CI exist yet.
- **There is no build, lint, test, or typecheck toolchain and none is planned.** Tier-1 plugins are
  zero-build: `manifest.toml` + plain `.wgsl` + standard image files. Do not add npm/cargo/bundler
  scaffolding, package manifests, or CI workflows.

## Authoritative spec

`https://github.com/nhtua/greencam/blob/feat/plugin-manager-m5b/docs/plugin-developer-guide.md`
(raw: `https://raw.githubusercontent.com/nhtua/greencam/feat/plugin-manager-m5b/docs/plugin-developer-guide.md`)

This is the normative source for manifest schema, WGSL contract, and publish rules. It lives on a
**feature branch**, not `main` — re-fetch before relying on details it may have changed. Read it before
touching any manifest or shader; the constraints below are a summary, not a replacement.

## Repository layout

Layout B (multi-plugin pack), matching GreenCam's own repo:

```text
plugins/<id>.gcplug/
├── manifest.toml
├── shaders/*.wgsl
└── assets/*.{png,jpg,jpeg,gif}
```

- Folder name must be `<id>` or `<id>.gcplug` matching `manifest.id` **verbatim**.
- `1..=32` plugins per repo. Never mix a root `manifest.toml` with nested manifests — discovery
  allows only root, depth-1 `<id>.gcplug/`, or depth-2 `plugins/<id>.gcplug/`.

## Verification (the only command that exists)

```sh
greencam --mock --plugins-dir plugins          # synthetic camera, no webcam
# from a greencam source checkout:
cargo run -p greencam-ui --bin greencam -- --mock --plugins-dir plugins
```

The guide shows absolute paths; a relative `plugins` path assumes cwd is the repo root.
The `cargo run` form requires a greencam source checkout — this repo has no Cargo workspace.
Open **Diagnostics → Plugins** to confirm `Enabled` with zero `Rejected` reasons; per-layer GPU pass
time should stay inside the 1.5–2.5 ms composite budget. Both the installer and `--plugins-dir` run the same validation,
so this reproduces what a user hits on install.

## Manifest rules agents get wrong

- Strict schema with `deny_unknown_fields` — a typo or unknown key rejects the plugin outright.
- `api_version = 1` is required and must equal `HOST_API_VERSION`.
- **Never write `trusted`** — it is `#[serde(skip)]` host-derived; writing it fails parsing.
- **`wasm` is reserved and rejected today.** Tier-2 `wasmi` plugins land in M7 (v2.1); setting
  `wasm = "plugin.wasm"` fails with `Tier2Unavailable`. Despite the "WGSL and WASM" framing,
  author WGSL only.
- `kind = "filter"` allows exactly 1 shader (host untrusted ceiling is `<= 2`); `kind = "overlay"`
  requires `>= 1` asset and 0 shaders.
- `id` is `[a-z0-9_.-]{1,128}`, no leading/trailing `.`. Install rewrites it to
  `<owner>-<repo>-<id>` — here `nhtua-greencam-plugins-…`, a 23-char prefix — capped at 128 chars
  total, so **keep internal ids short**.
  Must not collide with bundled ids: `tint-color`, `image-sticker`, `green-backdrop`, `virtual-background`.
- `[[params]]`: unique lowercase names `[a-z0-9_-]{1,64}`, **contiguous `index` values `0..n-1`**
  (no gaps/dupes), `<= 64` params. Index order defines the uniform layout.
- `[[assets]]` `kind` accepts only `png` / `jpeg` / `gif` (`lut` not enabled). `<= 16` assets, each `<= 32 MiB`.
- `icon` is `<= 64 KiB` PNG/JPEG.

## WGSL contract

- Bindings are frozen. `@group(0)`: `0` uniform, `1` `src_tex`, `2` `cam_tex`, `3` `mask_tex`,
  `4` `linear_sampler`. `@group(1)` (`0` `asset_tex` texture_2d_array, `1` `asset_sampler`) is
  allowed **only when `[[assets]]` is non-empty**.
- Uniform struct starts with the frozen 32-byte header in this exact order: `dt_sec, time_sec,
  width, height, opacity, scope(u32), matte_threshold, asset_slice(u32)`. Non-`file` params follow
  in `index` order under `std140` (struct size rounded to 16 B, ceiling 64 KiB).
- `mask_tex` is `R8Unorm` and only valid when `requires = ["matting"]` or `scope != 0`.
- naga lint rejects: `while` loops, loops with non-constant counters/bounds or non-literal step
  (bound `<= 1024`), runtime-sized arrays, `> 1024`-element constant arrays, storage buffers/textures,
  comparison samplers. Prefer zero-loop shaders.
- Color space: decode `src_tex`/`cam_tex` sRGB→linear, blend in linear, re-encode before returning.
  Sample with `let uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);`.

## Publish constraints

- Public repo on `main` or `master` (`main` tried first). No release tags needed in M5b; branch
  archives are downloaded directly, so pushing to `main` is what ships an update.
- Archive: `<= 32 MiB` compressed, `<= 64 MiB` uncompressed, `<= 512` entries. Keep raw design files
  (`.psd`, `.xcf`, `.blend`, video) out of the repo.
- No symlinks, `..`, backslashes, absolute paths, Windows reserved names, or case-colliding
  filenames (`Icon.png` + `icon.png`).
- Ship `README.md` and `LICENSE` — users audit them before accepting the unverified-plugin warning.