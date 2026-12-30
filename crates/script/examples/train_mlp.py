# Zero-compile Python training demo on Tensa's embedded PocketPy v2.2.1 runtime.
# Fits y = sin(x) with a 2-layer MLP using real Metal/CUDA/CPU autograd + AdamW.

import tensa as t

t.manual_seed(42)
print("Backend device:", t.device())

# Trainable parameters (persist across tensa.scope())
w1 = t.param(t.randn([1, 64]) * 0.5)
b1 = t.param(t.zeros([1, 64]))
w2 = t.param(t.randn([64, 64]) * 0.25)
b2 = t.param(t.zeros([1, 64]))
w3 = t.param(t.randn([64, 1]) * 0.2)
b3 = t.param(t.zeros([1, 1]))

params = [w1, b1, w2, b2, w3, b3]
opt = t.AdamW(params, lr=0.02, weight_decay=1e-4)

# Dataset: 128 samples on [-pi, pi]
x = t.linspace(-3.1415926, 3.1415926, 128).reshape([128, 1])
y_true = x.sin()

steps = 200
t0 = t.time_ms()
for step in range(steps):
    # Cosine LR decay in pure Python
    if step == 120:
        opt.set_lr(0.005)

    with t.scope():
        h1 = (x @ w1 + b1).tanh()
        h2 = (h1 @ w2 + b2).silu()
        pred = h2 @ w3 + b3
        loss = pred.mse_loss(y_true)
        loss.backward()
        opt.step()
        opt.zero_grad()

        if step % 40 == 0 or step == steps - 1:
            stats = t.allocator_stats()
            print(
                f"step={step:3d}  loss={loss.item():.6f}  lr={opt.lr:.4f}  live={stats['live_bytes']}B  peak={stats['peak_live_bytes']}B"
            )

elapsed = t.time_ms() - t0
print(f"Done {steps} steps in {elapsed:.1f} ms ({elapsed / steps:.2f} ms/step)")

with t.no_grad():
    sample_x = t.tensor([[-1.5708], [0.0], [1.5708]])
    sample_y = ((sample_x @ w1 + b1).tanh() @ w2 + b2).silu() @ w3 + b3
    print("Eval sin([-pi/2, 0, pi/2]) ~=", [round(r[0], 4) for r in sample_y.tolist()])
