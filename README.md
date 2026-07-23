# jax-metal-fork

**Apple's abandoned [jax-metal](https://developer.apple.com/metal/jax/) plugin, resurrected for current JAX.**

Apple shipped `jax-metal` (a closed-source PJRT plugin mapping StableHLO onto
MPSGraph) in 2023, last updated it in late 2024 pinned to jaxlib ≈0.4.3x, and
then went quiet. On any recent JAX it fails to compile a single program — or
hard-crashes the Python process with a `SIGABRT`.

This repo makes the unmodified Apple binary work with **JAX 0.11** (July 2026)
via a small C shim that sits between jaxlib and Apple's dylib at the PJRT C
API boundary. No patched jaxlib, no forked XLA — the shim is ~250 lines of C.

```
jaxlib (current)  ──PJRT C API──►  pjrt_plugin_metal_shim.dylib  ──►  pjrt_plugin_metal_14.dylib (Apple, unmodified)
```

## Status: experimental, but genuinely useful

On an M4 Pro, JAX 0.11.0, Python 3.12, macOS 26/27:

- **41 of 51** compatibility-matrix tests pass with results matching the CPU
  backend: elementwise ops, matmul (f32/f16/bf16), reductions, conv2d,
  gather/scatter, sort, `jax.random`, `scan`/`while_loop`/`fori_loop`,
  `grad`/`jvp`/`vjp`/`vmap`, and a small MLP training step.
- The 10 failures are **pre-existing gaps in Apple's plugin**, not new
  breakage — complex numbers, FFT, most of `linalg`, `lax.cond`, `top_k`,
  `cumsum`, `erf`. All fail with clean Python exceptions now (no more
  process aborts). See [ISSUES.md](ISSUES.md) for the full accounting.

Do not expect this to train real models reliably. Do expect it to be a fun
way to run JAX on your Mac's GPU, and a case study in PJRT archaeology.

## Install

Requires macOS on Apple Silicon (Sonoma 14.4+), Python ≥3.10, and Xcode
command line tools (`clang`) for the shim build.

```bash
pip install git+https://github.com/baileywickham/jax-metal-fork
python -c 'import jax; print(jax.devices())'   # [METAL(id=0)]
```

On first use the loader downloads Apple's official `jax_metal-0.1.1` wheel
from PyPI (~50 MB) and caches the plugin dylib in `~/.cache/jax-metal-fork/`.
The Apple binary is used as-is; its MIT-style license permits this.

If you have the original `jax-metal` pip package installed, **uninstall it**
(`pip uninstall jax-metal`) — its own loader registers the METAL backend in a
way that breaks on current JAX.

## How it works

Three separate compatibility walls stand between current jaxlib and the
2024-era plugin. The shim knocks down all three:

1. **StableHLO bytecode drift.** jaxlib serializes programs at its own
   StableHLO version; the plugin's bundled deserializer (~v1.5-era) rejects
   them (`unknown attribute code: 22`, `unknown vhlo type code: 33`). jaxlib
   picks the serialization target from the `stablehlo_current_version` plugin
   attribute — which predates the plugin. The shim intercepts
   `PJRT_Plugin_Attributes` and appends the attribute, advertising **1.0.0**
   (empirically the most compatible: the plugin's internal version-upgrade
   pass is broken for some ops, e.g. gather, at intermediate versions).

2. **PJRT memory spaces.** The plugin predates memory spaces: its devices
   expose no memories and its buffers report no memory kind, while modern
   jaxlib requires buffer memory kinds to match sharding memory kinds
   (default `"device"`) and **CHECK-crashes the process** on mismatch inside
   `xla::ifrt::PjRtLoadedExecutable::Execute`. The shim synthesizes one fake
   `"device"` memory space per device, answers all `PJRT_Memory_*` queries
   itself, and translates fake memory handles back into device handles
   before any call reaches Apple's code.

3. **Shardy.** Current JAX embeds `sdy` dialect attributes in lowered
   modules by default; the old parser rejects the unknown dialect. The
   loader disables `jax_use_shardy_partitioner` at plugin registration.

The loader also sets `ENABLE_PJRT_COMPATIBILITY=1` to bypass jaxlib's PJRT
C API version check (plugin reports API v0.47).

## Configuration

| env var | default | meaning |
|---|---|---|
| `JAX_METAL_FORK_PLUGIN_PATH` | (auto) | explicit path to Apple's `pjrt_plugin_metal_14.dylib` |
| `JAX_METAL_SHIM_STABLEHLO` | `1.0.0` | StableHLO version advertised to jaxlib |
| `JAX_METAL_SHIM_DEBUG` | off | shim debug logging to stderr |

## Repo layout

- `shim/pjrt_metal_shim.c` — the PJRT shim (all the interesting parts)
- `src/jax_plugins/metal_shim/` — Python loader (auto-registers via JAX's
  `jax_plugins` namespace-package discovery)
- `tests/test_matrix.py` — compatibility matrix runner (each case in a
  subprocess, results compared against the CPU backend)
- `results/matrix_results.md` — latest matrix run
- `ISSUES.md` — everything that is still broken, with root causes

## License

Shim and loader: MIT. `shim/pjrt_c_api.h` is from
[openxla/xla](https://github.com/openxla/xla) (Apache 2.0). Apple's plugin
binary is downloaded from PyPI at first use and remains under Apple's own
MIT-style license (© 2023 Apple Inc.).

## Disclaimer

Not affiliated with Apple or Google. The underlying plugin is closed-source,
experimental, and unmaintained; this shim extends its life but cannot fix
what is broken inside it.
