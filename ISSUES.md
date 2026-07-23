# Known issues and findings

Environment for all findings: Apple M4 Pro, macOS 26A5388g, Python 3.12.13,
JAX/jaxlib **0.11.0**, `jax-metal` **0.1.1** (Apple binary, unmodified),
shim defaults (`stablehlo_current_version` advertised as 1.0.0, Shardy off).

## What was broken out of the box (fixed by the shim)

### 1. StableHLO bytecode rejection — every program failed to compile

`jax.numpy.arange(10)` raised:

```
jax.errors.JaxRuntimeError: UNKNOWN: -:0:0: error: unknown attribute code: 22
-:0:0: note: in bytecode version 6 produced by: StableHLO_v1.14.0
```

jaxlib serializes lowered modules to StableHLO portable-artifact bytecode at
a version chosen from the plugin's `stablehlo_current_version` attribute
(`xla/pjrt/c_api_client/pjrt_c_api_client.cc`). The attribute postdates the
plugin, so jaxlib fell back to a version far newer than the plugin's
deserializer. Note that handing pre-serialized bytecode to
`client.compile_and_load()` does **not** bypass this — jaxlib deserializes
and re-serializes at its chosen version, so the fix must change what version
jaxlib chooses. Hence the shim's `PJRT_Plugin_Attributes` override.

Empirical notes on the plugin's real StableHLO vintage:

- Artifacts targeted at **1.5.0** deserialize for simple ops and
  `dot_general`; **1.6.0** breaks `dot_general` (`unknown vhlo type code:
  33` — the DotAlgorithm/none-type encoding).
- The plugin's *internal* version-upgrade pass is broken for some ops at
  intermediate versions: gather/scatter artifacts at 1.4.0–1.5.0 fail with
  `INVALID_ARGUMENT: Failed to upgrade versioned StableHLO`, but work when
  targeted at **1.0.0**. That is why the shim advertises 1.0.0 by default.

### 2. Hard process crash (SIGABRT) on every execution

With compilation fixed, executing anything killed the interpreter:

```
[statusor.cc:89] RAW: Attempting to fetch value instead of handling error
INVALID_ARGUMENT: PjRtBuffer's memory kind does not match sharding's memory
kind. Got PjRtBuffer's memory kind: (default) vs shardings's memory kind: device
Abort trap: 6
```

Crash site: `xla::ifrt::PjRtLoadedExecutable::Execute` → unchecked
`StatusOr` fetch → `abort()`. Root cause: the plugin predates PJRT memory
spaces (`device.default_memory()` returns UNIMPLEMENTED, buffers have no
memory kind), while its executables report output memory kind `device`, and
modern jaxlib validates buffer kind == sharding kind at array creation.
This is not catchable from Python. Fixed by the shim's synthesized memory
spaces (see README "How it works" #2).

Dead ends worth recording: masking `PJRT_Executable_OutputMemoryKinds` with
UNIMPLEMENTED does *not* help — XLA converts that error into "all default
memory kinds", and the default kind is also `device`.

### 3. `sdy` dialect rejection — `jax.random.*` failed

```
UNKNOWN: -:0:0: error: dialect 'sdy' is unknown
```

Current JAX lowers with the Shardy partitioner by default and embeds `sdy`
attributes; the plugin's 2024 MLIR parser rejects the unknown dialect. The
loader sets `jax_use_shardy_partitioner=False`, which fixes all
`jax.random` cases.

## Still broken (limitations of Apple's closed binary)

From `tests/test_matrix.py` (41 PASS / 10 FAIL), with root causes:

| case | error | root cause |
|---|---|---|
| `complex64` arithmetic | `failed to legalize operation 'func.func'` | no complex support in the MPSGraph lowering |
| `fft` | same | FFT requires complex support |
| `top_k` | `failed to legalize operation 'mhlo.composite'` | current JAX emits `stablehlo.composite` wrappers (e.g. `chlo.top_k`); plugin predates composites |
| `erf` | same (`mhlo.composite`) | same |
| `cumsum` | `failed to legalize operation 'mhlo.reduce_window'` | plugin never supported `reduce_window` (this also breaks pooling) |
| `lax.cond` | `INTERNAL: Unable to serialize MPS module` | known MPSGraph control-flow limitation (predates this fork) |
| `cholesky` | `failed to legalize operation 'mhlo.cholesky'` | not implemented in plugin |
| `qr` | legalization failure | not implemented in plugin |
| `triangular_solve` | legalization failure | not implemented in plugin |
| `svd` | `MLIR translation rule for primitive 'eigh' not found for platform METAL` | JAX-side: linalg primitives lower via per-platform rules that only exist for cpu/gpu/tpu |

Other known limitations inherited from jax-metal 0.1.1:

- `float64` is unsupported by the plugin; with JAX's default `x64` disabled
  everything silently runs in f32 (matrix "float64" case passes only for
  that reason). Enabling `jax_enable_x64` will break.
- No multi-device / sharding support.
- `jax.debug.print`, host callbacks, and donation semantics are untested.
- Anything not in the matrix should be assumed untested.

## Notes on the binary itself

- `pjrt_plugin_metal_14.dylib`, 95 MB, reports PJRT C API v0.47
  (`struct_size=808` vs current 1144).
- Statically links its own StableHLO/MLIR (absl LTS 20230802) — the version
  drift documented above is against that vendored copy.
- License in the wheel is MIT-style (© 2023 Apple Inc.), explicitly
  permitting copying, modification, and redistribution — which makes this
  fork's approach (and even vendoring the binary) legally clean.
