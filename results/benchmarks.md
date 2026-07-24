# Benchmarks (M4 Pro, jax 0.11.0, METAL via shim vs jax CPU backend)

| workload | metal | cpu | metal/cpu |
|---|---|---|---|
| matmul 1024x1024 | 1.10 ms | 1.15 ms | 0.95x |
| matmul 2048x2048 | 3.41 ms | 11.04 ms | 0.31x |
| elementwise chain, 1M elems | 0.09 ms | 0.56 ms | 0.17x |
| tiny op (add, 10 elems) | 0.069 ms | 0.002 ms | ~35x |
| MLP fwd+bwd (128x256, 256x256) | 0.09 ms | 0.14 ms | 0.66x |

MPSGraph fuses elementwise chains and dispatches asynchronously, so it beats
CPU on every non-trivial workload. Extended correctness battery: 100-step MLP
training matches the CPU backend to <1e-3 (loss 0.2844, identical to CPU and
to the jax-mlx backend on the same seed); attention, layernorm, 512-matmul,
bf16/f16 matmul/reduction all match within dtype tolerances. Memory stable
over 150 distinct compilations (~171 MB maxRSS growth, no unbounded trend).
