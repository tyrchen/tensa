# Demonstrates custom differentiable loss, slicing, and classification training without NumPy.

import tensa as t

t.manual_seed(123)
print("Backend device:", t.device())

# 4-class linear+MLP classifier on synthetic clustered data
n = 64
d_in = 8
d_hid = 32
n_cls = 4

# Build 4 class centroids and noisy samples
centroids = t.randn([n_cls, d_in]) * 2.0
xs = []
ys = []
for c in range(n_cls):
    base = centroids[c, :].tolist()
    for _ in range(n // n_cls):
        ys.append(c)
        xs.append(base)

x = t.tensor(xs) + t.randn([n, d_in]) * 0.4

w1 = t.param(t.randn([d_in, d_hid]) * 0.3)
b1 = t.param(t.zeros([1, d_hid]))
w2 = t.param(t.randn([d_hid, n_cls]) * 0.2)
b2 = t.param(t.zeros([1, n_cls]))

opt = t.AdamW([w1, b1, w2, b2], lr=0.05, weight_decay=1e-3)

for step in range(60):
    with t.scope():
        logits = (x @ w1 + b1).gelu() @ w2 + b2
        ce = t.cross_entropy(logits, ys)
        # Custom L2 penalty on weights written directly with Python math operators!
        reg = 1e-3 * ((w1 * w1).mean() + (w2 * w2).mean())
        loss = ce + reg
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 15 == 0 or step == 59:
            print(f"step={step:2d}  ce={ce.item():.4f}  total={loss.item():.4f}")

# Check accuracy on a sliced subset
with t.no_grad():
    probs = ((x[0:16, :] @ w1 + b1).gelu() @ w2 + b2).softmax(dim=-1).tolist()
    correct = 0
    for row, target in zip(probs, ys[0:16]):
        pred = 0
        best = row[0]
        for j in range(1, n_cls):
            if row[j] > best:
                best = row[j]
                pred = j
        if pred == target:
            correct += 1
    print(f"Slice[0:16] accuracy: {correct}/16 ({100.0 * correct / 16:.1f}%)")
