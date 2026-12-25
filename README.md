# GreenCam Plugins

Free effects for [GreenCam](https://github.com/nhtua/greencam) — a virtual
green-backdrop webcam for OBS, Discord, Twitch, YouTube, Facebook live streaming, 
or Zoom, Microsoft Team — plus a worked example of how to write one.

Every effect here is a small folder: a manifest, a WGSL shader, and maybe some
images. No build step, no compiler toolchain, no dependencies. Copy a folder into
your plugin directory and the effect appears in GreenCam.

## Effects

| Effect | Tier | What it does | Needs matting? |
|---|---|---|---|
| **Snowy** (`v2.0.0`) | Tier-2 (`interactive`) | Snow falls in depth layers, sways in gusts, and accumulates over time on your head and shoulders — sliding and falling off whenever you move. | yes |

Each effect is independent. Install only the ones you want.

## Install

Drop an effect folder into the directory GreenCam reads plugins from:

```sh
git clone https://github.com/nhtua/greencam-plugins
cp -r greencam-plugins/plugins/snowy.gcplug ~/.local/share/greencam/plugins/
```

Or point GreenCam at a checkout directly:

```sh
greencam --plugins-dir /path/to/greencam-plugins/plugins
```

Then open **Diagnostics → Plugins** in GreenCam. An effect should show
`Enabled` with an empty `Rejected` list. If it was rejected, the reason is
printed there — it is usually a manifest typo (see [Writing an
effect](#writing-an-effect)).

## Writing an effect

The shortest complete effect is a manifest and one shader.

### 1. Make the folder

```text
plugins/<id>.gcplug/
├── manifest.toml          # required
├── shaders/<name>.wgsl    # required for kind = "filter"
└── assets/                # optional; required for kind = "overlay"
```

The folder name must match `id` in the manifest, verbatim. Keep `id` short: the
installer rewrites it to `<owner>-<repo>-<id>`, which costs 23 characters of the
128-character limit.

### 2. Write the manifest

```toml
id = "my-effect"
version = "1.0.0"
api_version = 1
name = "My Effect"
publisher = "Your Name"
description = "One line about what it does."
released_at = "2026-12-24"
icon = "assets/icon.png"       # <= 64 KiB PNG/JPEG
kind = "filter"
requires = ["matting"]         # only if you sample mask_tex

[[shaders]]
name = "my-effect"
path = "shaders/my-effect.wgsl"
entry = "fs_main"
vertex_entry = "vs_main"
scale = 1.0
scope = "All"
blend = "Replace"

[[params]]
name = "strength"
kind = "slider"
index = 0
default = 0.5
min = 0.0
max = 1.0
```

Rules that reject an effect outright:

- The schema is strict — an unknown field rejects the whole effect. Do not write
  `trusted`; it is derived by the host, not by you.
- `api_version` must be `1` and must match the host's version.
- `kind = "filter"` allows exactly one shader. `kind = "overlay"` requires at
  least one asset and zero shaders. `kind = "interactive"` (Tier-2) requires
  `wasm = "plugin.wasm"`, exactly one shader, and no `[[assets]]`.
- `[[params]]` names are lowercase `[a-z0-9_-]`, and `index` values must be
  contiguous from `0`. Index order defines the uniform layout.
- Rebuild Tier-2 Wasm plugins from `plugins/wasm-src/` with
  `./scripts/build-wasm-plugins.sh` (requires the `wasm32-unknown-unknown` target).

### 3. Write the shader

Bindings are fixed. In group 0: `0` uniforms, `1` `src_tex`, `2` `cam_tex`,
`3` `mask_tex`, `4` `linear_sampler`. Group 1 (`asset_tex`, `asset_sampler`)
exists only when the manifest declares assets.

The uniform struct begins with a frozen 32-byte header, then your parameters in
`index` order:

```wgsl
struct MyUniforms {
    dt_sec: f32,
    time_sec: f32,
    width: f32,
    height: f32,
    opacity: f32,
    scope: u32,
    matte_threshold: f32,
    asset_slice: u32,
    strength: f32,        // first [[params]] entry
}
```

Three conventions that are easy to get wrong:

- **Sample with a flipped v.** `let uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);`
- **Blend in linear light.** Decode `src_tex`/`cam_tex` from sRGB, mix, then
  re-encode before returning.
- **`mask_tex` is `R8Unorm`.** It is only valid when `requires = ["matting"]` or
  `scope != 0`.

The shader linter rejects `while` loops, non-constant loop bounds, runtime-sized
arrays, and storage buffers. Prefer zero-loop shaders — see `snowy.wgsl`, which
is entirely loop-free apart from a fixed 3×3 neighbourhood test.

### 4. Verify

```sh
greencam --mock --plugins-dir plugins     # synthetic camera, no webcam
```

`--mock` and the installer run the same validation, so this reproduces what a
user hits on install. Check **Diagnostics → Plugins** for `Enabled` and zero
`Rejected` reasons. Per-layer GPU pass time should stay inside the 1.5–2.5 ms
composite budget.

## Contributing

Yes, really. An effect is one folder and no build step, so a contribution is a
pull request adding `plugins/<your-id>.gcplug/`. Keep it self-contained: no
symlinks, no paths outside the folder, no raw design files (`.psd`, `.xcf`,
`.blend`). The repo archive must stay under 32 MiB compressed.

Ship a `README.md` and rely on the repo `LICENSE`. GreenCam shows an
unverified-plugin warning before installing anything from a third party, and
users audit those two files first — a plain README explaining what the effect
does is most of what they are looking for.

## License

MIT — see [LICENSE](LICENSE).
