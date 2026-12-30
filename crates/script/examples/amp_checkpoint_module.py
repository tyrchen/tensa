"""P0 Hardware-Performance & Ergonomics Showcase (`tensa.Module`, `autocast`, `checkpoint`, `StepRunner`, `audit_sync`).

Run directly with zero Rust compilation:
    tensa run --device auto --stats crates/script/examples/amp_checkpoint_module.py
"""
import tensa as t

t.manual_seed(42)
print("Backend device:", t.device())


class ResidualBlock(t.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = t.RmsNorm(dim)
        self.fc1 = t.Linear(dim, dim * 2)
        self.fc2 = t.Linear(dim * 2, dim)

    def forward(self, x):
        h = self.fc1(self.norm(x)).silu()
        return x + self.fc2(h)


class MiniNet(t.Module):
    def __init__(self, in_dim, hidden, out_dim, depth=2):
        super().__init__()
        self.in_proj = t.Linear(in_dim, hidden)
        self.blocks = [ResidualBlock(hidden) for _ in range(depth)]
        self.out_proj = t.Linear(hidden, out_dim)

    def forward(self, x):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = t.checkpoint(blk, h)
        return self.out_proj(h)


model = MiniNet(4, 32, 2, depth=2)
print(f"Model parameters: {model.num_parameters()} across {len(model.parameters())} tensors")

x = t.randn([32, 4])
y = t.randn([32, 2])
opt = t.AdamW(model.parameters(), lr=0.02, weight_decay=1e-4)
runner = t.StepRunner(amp="bf16", max_grad_norm=1.0, cuda_graph="auto", warmup_steps=1)

t0 = t.time_ms()
for step in range(40):
    with t.scope():
        read_metrics = (step == 0) or (step == 39)
        if not read_metrics:
            with t.audit_sync("error"):
                info = runner.run_step_zero_sync(
                    model.parameters(),
                    lambda: model(x).mse_loss(y),
                    opt,
                    micro_batch=32,
                    seq_tokens=4,
                    read_host_metrics=False,
                )
        else:
            info = runner.run_step_zero_sync(
                model.parameters(),
                lambda: model(x).mse_loss(y),
                opt,
                micro_batch=32,
                seq_tokens=4,
                read_host_metrics=True,
            )
            print(
                f"step={step:2d}  loss={info['loss']:.5f}  grad_norm={info['grad_norm']:.4f}  graph_replayed={info['graph_replayed']}"
            )

elapsed = t.time_ms() - t0
print(f"Done 40 zero-sync BF16+checkpoint steps in {elapsed:.1f} ms")
print("StepRunner graph stats:", runner.graph_stats())
