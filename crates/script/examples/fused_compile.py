# Demonstrates @tensa.compile fusing a multi-op elementwise + reduction chain into
# a single Metal MSL / CUDA NVRTC / CPU SIMD kernel via tensa-graph::JitCompiler.

import tensa as t

t.manual_seed(7)
print("Backend device:", t.device())

@t.compile
def fused_swiglu_sum(gate, up):
    return (gate.silu() * up).sum(dim=-1)

gate = t.randn([512, 1024])
up = t.randn([512, 1024])

# Warmup + trace/compile on first call
out_jit = fused_swiglu_sum(gate, up)
out_eager = (gate.silu() * up).sum(dim=-1)
max_diff = (out_jit - out_eager).abs().max().item() if False else (out_jit - out_eager).abs().mean().item()
print(f"Parity mean abs diff: {max_diff:.6f}")
print("JIT fusion stats:", fused_swiglu_sum.stats())

# Benchmark 30 iterations eager vs @tensa.compile
iters = 30
t0 = t.time_ms()
for _ in range(iters):
    with t.scope():
        _ = (gate.silu() * up).sum(dim=-1)
t.sync()
eager_ms = t.time_ms() - t0

t1 = t.time_ms()
for _ in range(iters):
    with t.scope():
        _ = fused_swiglu_sum(gate, up)
t.sync()
jit_ms = t.time_ms() - t1

print(f"Eager ({iters} iters): {eager_ms:.2f} ms")
print(f"JIT   ({iters} iters): {jit_ms:.2f} ms  (speedup={eager_ms / max(jit_ms, 0.01):.2f}x)")
