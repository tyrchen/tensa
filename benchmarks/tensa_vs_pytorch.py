#!/usr/bin/env python3
"""Apples-to-apples PyTorch 2.x single-device benchmark suite paired with
`crates/vision-train/examples/tensa_vs_pytorch_bench.rs` (CPU & Apple MPS / CUDA).

Run with:
    uv run --with torch --with numpy python3 benchmarks/tensa_vs_pytorch.py \
        --tensa-json benchmarks/results/tensa_raw.json \
        --tensa-bin /Users/tchen/.target/release/examples/tensa_vs_pytorch_bench \
        --out benchmarks/results/m5_pro_tensa_vs_pytorch.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class CausalTransformerBlock(nn.Module):
    def __init__(self, d: int, h: int, mlp: int) -> None:
        super().__init__()
        self.h = h
        self.hd = d // h
        self.attn_norm = RmsNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.mlp_norm = RmsNorm(d)
        self.gate_proj = nn.Linear(d, mlp, bias=False)
        self.up_proj = nn.Linear(d, mlp, bias=False)
        self.down_proj = nn.Linear(mlp, d, bias=False)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        b, s, d = x.shape
        n = self.attn_norm(x)
        q = self.q_proj(n).view(b, s, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(n).view(b, s, self.h, self.hd).transpose(1, 2)
        v = self.v_proj(n).view(b, s, self.h, self.hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        ctx = ctx.transpose(1, 2).contiguous().view(b, s, d)
        h = x + self.o_proj(ctx)
        m = self.mlp_norm(h)
        mlp_out = self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
        return h + mlp_out


class DiTBlock(nn.Module):
    def __init__(self, d: int, h: int, mlp: int) -> None:
        super().__init__()
        self.h = h
        self.hd = d // h
        self.d = d
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=True)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.o_proj = nn.Linear(d, d, bias=True)
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.fc1 = nn.Linear(d, mlp, bias=True)
        self.fc2 = nn.Linear(mlp, d, bias=True)
        self.adaln = nn.Linear(d, 6 * d, bias=True)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
        )
        n1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        q = self.q_proj(n1).view(b, s, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(n1).view(b, s, self.h, self.hd).transpose(1, 2)
        v = self.v_proj(n1).view(b, s, self.h, self.hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = self.o_proj(attn.transpose(1, 2).contiguous().view(b, s, d))
        h = x + gate_msa * attn
        n2 = self.norm2(h) * (1.0 + scale_mlp) + shift_mlp
        mlp = self.fc2(F.gelu(self.fc1(n2), approximate="tanh"))
        return h + gate_mlp * mlp


class DiTModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 256, kernel_size=4, stride=4)
        self.pos = nn.Parameter(torch.randn(1, 64, 256) * 0.02)
        self.t1 = nn.Linear(256, 256)
        self.t2 = nn.Linear(256, 256)
        self.blocks = nn.ModuleList([DiTBlock(256, 4, 512) for _ in range(4)])
        self.final_norm = nn.LayerNorm(256, eps=1e-6)
        self.head = nn.Linear(256, 3 * 16)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        tok = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        cond = self.t2(F.silu(self.t1(t_emb)))
        for blk in self.blocks:
            tok = blk(tok, cond)
        out = self.head(self.final_norm(tok))
        return out.view(b, 8, 8, 3, 4, 4).permute(0, 3, 1, 4, 2, 5).contiguous().view(b, 3, 32, 32)


class CtcAsrModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(80, 256, kernel_size=3, stride=2, padding=1)
        self.enc = CausalTransformerBlock(256, 4, 512)
        self.head = nn.Linear(256, 64)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv(mel), approximate="tanh").transpose(1, 2)
        return self.head(self.enc(h, is_causal=False))


class PinnMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def bench_pytorch_device(device_tag: str, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(42)
    entries: list[dict[str, Any]] = []
    print(f"\n==================== PyTorch {torch.__version__} ({device_tag}) ====================")

    # 1. FP32 GEMM 1024^3 & 2048^3
    for n, iters in [(1024, 15), (2048, 6)]:
        a = torch.randn(n, n, device=device)
        b = torch.randn(n, n, device=device)
        for _ in range(3):
            _ = a @ b
            sync_device(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
            sync_device(device)
        mean_ms = (time.perf_counter() - t0) * 1000.0 / iters
        tflops = (2.0 * (n**3) / (mean_ms / 1000.0)) / 1e12
        print(f"gemm_{n}: {mean_ms:.2f} ms | {tflops:.3} TFLOP/s")
        entries.append(
            {
                "id": f"gemm_{n}",
                "label": f"FP32 GEMM ({n}x{n}x{n})",
                "device": device_tag,
                "meanMs": mean_ms,
                "throughput": tflops,
                "throughputUnit": "TFLOP/s",
            }
        )

    # 2. 8-op Elementwise Chain (1M floats) — PyTorch Eager
    n = 1_048_576
    x = torch.randn(n, device=device)
    y = torch.randn(n, device=device)
    for _ in range(3):
        _ = F.silu(x * 1.1 + y) * torch.sigmoid(x - y * 0.5) + torch.exp(-torch.abs(x))
        sync_device(device)
    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = F.silu(x * 1.1 + y) * torch.sigmoid(x - y * 0.5) + torch.exp(-torch.abs(x))
        sync_device(device)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / iters
    gbps = (n * 12.0 / (mean_ms / 1000.0)) / 1e9
    print(f"fused_8op_1m: {mean_ms:.3f} ms | {gbps:.1f} GB/s")
    entries.append(
        {
            "id": "fused_8op_1m",
            "label": "Fused 8-Op Elementwise Chain (1M FP32)",
            "device": device_tag,
            "meanMs": mean_ms,
            "throughput": gbps,
            "throughputUnit": "GB/s",
        }
    )

    # 3 & 4. Causal Transformer 4L (S=128 D=256 & S=256 D=512) + AdamW
    for bench_id, label, b, s, d, h, mlp, steps in [
        (
            "transformer_4l_s128",
            "Causal Transformer 4L (B=4, S=128, D=256, AdamW)",
            4,
            128,
            256,
            8,
            1024,
            10,
        ),
        (
            "transformer_4l_s256_d512",
            "Causal Transformer 4L (B=4, S=256, D=512, AdamW)",
            4,
            256,
            512,
            8,
            1536,
            5,
        ),
        (
            "transformer_4l_s1024_d512",
            "Long-Seq Causal Transformer 4L (B=2, S=1024, D=512, AdamW)",
            2,
            1024,
            512,
            8,
            1536,
            5,
        ),
    ]:
        blocks = nn.ModuleList([CausalTransformerBlock(d, h, mlp) for _ in range(4)]).to(device)
        opt = torch.optim.AdamW(blocks.parameters(), lr=1e-3, weight_decay=0.01)
        x_in = torch.randn(b, s, d, device=device)
        target = torch.randn(b, s, d, device=device)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            hv = x_in
            for blk in blocks:
                hv = blk(hv, is_causal=True)
            loss = F.mse_loss(hv, target)
            loss.backward()
            opt.step()
            sync_device(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            hv = x_in
            for blk in blocks:
                hv = blk(hv, is_causal=True)
            loss = F.mse_loss(hv, target)
            loss.backward()
            opt.step()
            sync_device(device)
        mean_ms = (time.perf_counter() - t0) * 1000.0 / steps
        tok_s = (b * s) / (mean_ms / 1000.0)
        print(f"{bench_id}: {mean_ms:.2f} ms/step | {tok_s:.0f} tokens/s")
        entries.append(
            {
                "id": bench_id,
                "label": label,
                "device": device_tag,
                "meanMs": mean_ms,
                "throughput": tok_s,
                "throughputUnit": "tokens/s",
            }
        )

    # 5. 2D Diffusion DiT Flow Matching 4L (B=8, 3x32x32, D=256) + AdamW
    dit = DiTModel().to(device)
    opt = torch.optim.AdamW(dit.parameters(), lr=1e-3, weight_decay=0.01)
    x_clean = torch.randn(8, 3, 32, 32, device=device)
    noise = torch.randn(8, 3, 32, 32, device=device)
    t_b = torch.linspace(0.0625, 0.9375, 8, device=device).view(8, 1, 1, 1)
    t_emb = torch.randn(8, 256, device=device)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        xt = (1.0 - t_b) * x_clean + t_b * noise
        pred = dit(xt, t_emb)
        loss = F.mse_loss(pred, noise - x_clean)
        loss.backward()
        opt.step()
        sync_device(device)
    steps = 10
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        xt = (1.0 - t_b) * x_clean + t_b * noise
        pred = dit(xt, t_emb)
        loss = F.mse_loss(pred, noise - x_clean)
        loss.backward()
        opt.step()
        sync_device(device)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / steps
    img_s = 8.0 / (mean_ms / 1000.0)
    print(f"dit_flow_matching_4l: {mean_ms:.2f} ms/step | {img_s:.1f} images/s")
    entries.append(
        {
            "id": "dit_flow_matching_4l",
            "label": "2D DiT Flow Matching 4L (B=8, 3x32x32, D=256, AdamW)",
            "device": device_tag,
            "meanMs": mean_ms,
            "throughput": img_s,
            "throughputUnit": "images/s",
        }
    )

    # 6. Audio CTC ASR (B=8, mel=80, T=128, D=256, vocab=64) + AdamW
    # Note: PyTorch MPS does not natively implement ctc_loss on MPS, so CTC loss falls back to CPU
    # when running on MPS (standard PyTorch behavior).
    asr = CtcAsrModel().to(device)
    opt = torch.optim.AdamW(asr.parameters(), lr=1e-3, weight_decay=0.0)
    mel = torch.randn(8, 80, 128, device=device)
    targets = torch.arange(1, 13, dtype=torch.long).repeat(8)
    in_lens = torch.full((8,), 64, dtype=torch.long)
    tgt_lens = torch.full((8,), 12, dtype=torch.long)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        lp = F.log_softmax(asr(mel), dim=-1).transpose(0, 1)
        if device.type == "mps":
            loss = F.ctc_loss(lp.cpu(), targets, in_lens, tgt_lens, blank=0).to(device)
        else:
            loss = F.ctc_loss(lp, targets, in_lens, tgt_lens, blank=0)
        loss.backward()
        opt.step()
        sync_device(device)
    steps = 10
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        lp = F.log_softmax(asr(mel), dim=-1).transpose(0, 1)
        if device.type == "mps":
            loss = F.ctc_loss(lp.cpu(), targets, in_lens, tgt_lens, blank=0).to(device)
        else:
            loss = F.ctc_loss(lp, targets, in_lens, tgt_lens, blank=0)
        loss.backward()
        opt.step()
        sync_device(device)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / steps
    frames_s = (8 * 128) / (mean_ms / 1000.0)
    print(f"audio_ctc_asr: {mean_ms:.2f} ms/step | {frames_s:.0f} frames/s")
    entries.append(
        {
            "id": "audio_ctc_asr",
            "label": "Audio CTC ASR (B=8, mel=80, T=128, D=256, AdamW)",
            "device": device_tag,
            "meanMs": mean_ms,
            "throughput": frames_s,
            "throughputUnit": "frames/s",
        }
    )

    # 7. 2nd-Order Helmholtz PINN (N=64, 1->32->32->1 tanh MLP, nested autograd) + AdamW
    pinn = PinnMlp().to(device)
    opt = torch.optim.AdamW(pinn.parameters(), lr=1e-2, weight_decay=0.0)
    x_col_base = torch.linspace(1 / 65, 64 / 65, 64, device=device).view(64, 1)
    x_bc = torch.tensor([[0.0], [0.5], [1.0]], device=device)
    y_bc = torch.tensor([[0.0], [1.0], [0.0]], device=device)
    pi_sq = math.pi * math.pi
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        x_c = x_col_base.clone().detach().requires_grad_(True)
        u = pinn(x_c)
        du = torch.autograd.grad(u.sum(), x_c, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x_c, create_graph=True)[0]
        loss = (d2u + pi_sq * u).pow(2).mean() + 25.0 * F.mse_loss(pinn(x_bc), y_bc)
        loss.backward()
        opt.step()
        sync_device(device)
    steps = 30
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        x_c = x_col_base.clone().detach().requires_grad_(True)
        u = pinn(x_c)
        du = torch.autograd.grad(u.sum(), x_c, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x_c, create_graph=True)[0]
        loss = (d2u + pi_sq * u).pow(2).mean() + 25.0 * F.mse_loss(pinn(x_bc), y_bc)
        loss.backward()
        opt.step()
        sync_device(device)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / steps
    steps_s = 1000.0 / mean_ms
    print(f"pinn_2nd_order: {mean_ms:.3f} ms/step | {steps_s:.1f} steps/s")
    entries.append(
        {
            "id": "pinn_2nd_order",
            "label": "2nd-Order PDE PINN (N=64, 2x32 tanh MLP, AdamW)",
            "device": device_tag,
            "meanMs": mean_ms,
            "throughput": steps_s,
            "throughputUnit": "steps/s",
        }
    )

    return {"device": device_tag, "entries": entries}


def measure_cold_start(cmd: list[str], runs: int = 3) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        times.append((time.perf_counter() - t0) * 1000.0)
    return min(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensa-json", type=Path, required=True)
    parser.add_argument("--tensa-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-only", action="store_true")
    args = parser.parse_args()

    tensa_data = json.loads(args.tensa_json.read_text(encoding="utf-8"))

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Measure cold-start time-to-first-gradient-step (process spawn -> first backward finished)
    tensa_cold_ms = measure_cold_start([str(args.tensa_bin), "--cold-start-probe"])
    py_probe = (
        "import torch; dev=torch.device('cuda' if torch.cuda.is_available() else "
        "('mps' if torch.backends.mps.is_available() else 'cpu'));"
        "x=torch.randn(32,64,device=dev,requires_grad=True);"
        "w=torch.randn(64,64,device=dev,requires_grad=True);"
        "(x@w).pow(2).mean().backward();"
        "(torch.cuda.synchronize() if dev.type=='cuda' else "
        "(torch.mps.synchronize() if dev.type=='mps' else None))"
    )
    pytorch_cold_ms = measure_cold_start([sys.executable, "-c", py_probe])

    pt_devices = []
    if not args.gpu_only:
        pt_devices.append(bench_pytorch_device("cpu", torch.device("cpu")))
    if torch.cuda.is_available():
        pt_devices.append(bench_pytorch_device("cuda", torch.device("cuda")))
    elif torch.backends.mps.is_available():
        pt_devices.append(bench_pytorch_device("metal", torch.device("mps")))

    hw_desc = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "Apple M5 Pro (64 GB Unified Memory)"
    )

    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu": hw_desc,
            "pytorchVersion": torch.__version__,
            "tensaVersion": tensa_data["version"],
        },
        "coldStartMs": {
            "tensa": round(tensa_cold_ms, 2),
            "pytorch": round(pytorch_cold_ms, 2),
            "speedup": round(pytorch_cold_ms / max(tensa_cold_ms, 1e-6), 2),
        },
        "tensa": tensa_data,
        "pytorch": {"framework": "pytorch", "version": torch.__version__, "devices": pt_devices},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nCold start (process -> 1st backward): tensa={tensa_cold_ms:.1f} ms vs PyTorch={pytorch_cold_ms:.1f} ms ({pytorch_cold_ms / tensa_cold_ms:.1f}x faster)")
    print(f"Saved combined benchmark report -> {args.out}")


if __name__ == "__main__":
    main()
