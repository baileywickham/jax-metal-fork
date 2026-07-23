| test | status | detail |
|---|---|---|
| `dtype_float32` | PASS |  |
| `dtype_float16` | PASS |  |
| `dtype_bfloat16` | PASS |  |
| `dtype_int32` | PASS |  |
| `dtype_int16` | PASS |  |
| `dtype_int8` | PASS |  |
| `dtype_uint8` | PASS |  |
| `dtype_uint32` | PASS |  |
| `dtype_int64` | PASS |  |
| `dtype_float64` | PASS |  |
| `dtype_complex64` | FAIL | <unknown>:0: error: failed to legalize operation 'func.func' |
| `dtype_bool` | PASS |  |
| `matmul_f32` | PASS |  |
| `matmul_f16` | PASS |  |
| `matmul_bf16` | PASS |  |
| `reduce_sum` | PASS |  |
| `reduce_max` | PASS |  |
| `argmax` | PASS |  |
| `transpose_reshape` | PASS |  |
| `slice_concat` | PASS |  |
| `pad` | PASS |  |
| `gather_take` | PASS |  |
| `scatter_at_set` | PASS |  |
| `sort` | PASS |  |
| `top_k` | FAIL | jax.errors.JaxRuntimeError: UNKNOWN: /private/tmp/claude-501/-Users-baileywickham-workspace-jobsearch/c6918010-116f-42db-bee3-c174947cf4e2/scratchpad/test_matri |
| `cumsum` | FAIL | jax.errors.JaxRuntimeError: UNKNOWN: /private/tmp/claude-501/-Users-baileywickham-workspace-jobsearch/c6918010-116f-42db-bee3-c174947cf4e2/scratchpad/test_matri |
| `where_select` | PASS |  |
| `exp_log_tanh` | PASS |  |
| `erf` | FAIL | jax.errors.JaxRuntimeError: UNKNOWN: /private/tmp/claude-501/-Users-baileywickham-workspace-jobsearch/c6918010-116f-42db-bee3-c174947cf4e2/scratchpad/test_matri |
| `rsqrt_pow` | PASS |  |
| `einsum` | PASS |  |
| `conv2d` | PASS |  |
| `random_normal` | PASS |  |
| `random_uniform` | PASS |  |
| `random_split` | PASS |  |
| `scan` | PASS |  |
| `while_loop` | PASS |  |
| `cond` | FAIL | jax.errors.JaxRuntimeError: INTERNAL: Unable to serialize MPS module |
| `fori_loop` | PASS |  |
| `grad_simple` | PASS |  |
| `grad_mlp` | PASS |  |
| `jvp` | PASS |  |
| `vjp` | PASS |  |
| `vmap` | PASS |  |
| `jit_donate` | PASS |  |
| `cholesky` | FAIL | jax.errors.JaxRuntimeError: UNKNOWN: /private/tmp/claude-501/-Users-baileywickham-workspace-jobsearch/c6918010-116f-42db-bee3-c174947cf4e2/scratchpad/test_matri |
| `qr` | FAIL | jax.errors.JaxRuntimeError: UNKNOWN: /private/tmp/claude-501/-Users-baileywickham-workspace-jobsearch/c6918010-116f-42db-bee3-c174947cf4e2/scratchpad/test_matri |
| `svd` | FAIL | NotImplementedError: MLIR translation rule for primitive 'eigh' not found for platform METAL |
| `triangular_solve` | FAIL | jax.errors.JaxRuntimeError: UNKNOWN: /private/tmp/claude-501/-Users-baileywickham-workspace-jobsearch/c6918010-116f-42db-bee3-c174947cf4e2/scratchpad/test_matri |
| `fft` | FAIL | <unknown>:0: error: failed to legalize operation 'func.func' |
| `mlp_training_step` | PASS |  |
