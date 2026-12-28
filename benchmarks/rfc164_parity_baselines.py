#!/usr/bin/env python3
"""RFC-164 / DES-545 Phase 0 PyTorch 2.x golden parity baseline harness.

Establishes reproducible single-device PyTorch baselines (throughput, step latency p50/p95,
peak VRAM, and first-5-step deterministic loss trajectories) across the 4 cross-modal benchmark
tracks defined in `clade:RFC-164` and `clade:PLAN-125` Phase 0:

1. `dense_qat`  — Dense Causal LM Full-FT + Group-64 MLX-Affine STE QAT
2. `online_kd`  — Online Teacher-Student Top-K KL Distillation (materialized vs Tensa 1 MiB CCE)
3. `asr_lora`   — AuT Conv2d×3 + Windowed AudioTower + Qwen3 Decoder Dual-Site LoRA
4. `dit_cfm`    — Vision DiT / Audio CFM Flow-Matching training step

Usage:
    # Fast smoke / Apple Silicon MPS or CPU local baseline
    uv run --with torch python3 benchmarks/rfc164_parity_baselines.py \\
        --task all --device auto --quick --out benchmarks/results/rfc164_phase0_quick.json

    # Full-scale NVIDIA CUDA (G4 Blackwell / A100 / H100) baseline with optional torch.compile
    uv run --with torch python3 benchmarks/rfc164_parity_baselines.py \\
        --task all --device cuda --compile --out benchmarks/results/rfc164_phase0_cuda.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def read_peak_memory_mib(device: torch.device) -> float | None:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return round(torch.mps.current_allocated_memory() / (1024.0 * 1024.0), 2)
    return None


@dataclass
class TaskResult:
    task: str
    device: str
    dtype: str
    compiled: bool
    quick: bool
    warmup_steps: int
    measure_steps: int
    unit_name: str
    units_per_step: int
    throughput_units_per_sec: float
    step_ms_p50: float
    step_ms_p95: float
    peak_vram_mib: float | None
    first_5_losses: list[float]


def round_half_away_from_zero(x: torch.Tensor) -> torch.Tensor:
    """Matches Rust `f32::round` (ties away from zero) used in `crates/core/src/quant.rs`."""
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def fake_quantize_mlx_affine_ste(
    w: torch.Tensor, bits: int = 4, group_size: int = 64
) -> torch.Tensor:
    """Bit-exact PyTorch reference for Tensa MLX-affine Group-G STE QAT (`clade:DES-545` D2)."""
    orig_shape = w.shape
    last_dim = orig_shape[-1]
    assert last_dim % group_size == 0, f"last_dim={last_dim} not divisible by {group_size}"
    wf = w.float().view(-1, last_dim // group_size, group_size)
    n_bins = float((1 << bits) - 1)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    min_is_edge = w_min.abs() > w_max.abs()
    mag = ((w_max - w_min) / n_bins).clamp(min=1e-7)
    raw_scale = torch.where(min_is_edge, mag, -mag)
    edge = torch.where(min_is_edge, w_min, w_max)
    q0 = round_half_away_from_zero(edge / raw_scale)
    q0_safe = torch.where(q0 == 0.0, torch.ones_like(q0), q0)
    scale = torch.where(q0 == 0.0, raw_scale, edge / q0_safe)
    bias = torch.where(q0 == 0.0, torch.zeros_like(edge), edge)
    # Match Tensa `quant.rs:550` BF16-rounded scale & bias storage contract.
    scale_bf = scale.to(torch.bfloat16).float()
    bias_bf = bias.to(torch.bfloat16).float()
    inv_step = torch.where(scale_bf.abs() > 0.0, 1.0 / scale_bf, torch.zeros_like(scale_bf))
    q = round_half_away_from_zero((wf - bias_bf) * inv_step).clamp(0.0, n_bins)
    w_dq = (q * scale_bf + bias_bf).view(orig_shape).to(w.dtype)
    return w + (w_dq - w).detach()


class QatLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.bits = bits
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = fake_quantize_mlx_affine_ste(self.weight, self.bits, self.group_size)
        return F.linear(x, wq)


class RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class CausalBlock(nn.Module):
    def __init__(
        self, d: int, heads: int, mlp: int, qat_bits: int | None = None
    ) -> None:
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        mk = (lambda i, o: QatLinear(i, o, bits=qat_bits)) if qat_bits else (
            lambda i, o: nn.Linear(i, o, bias=False)
        )
        self.n1 = RmsNorm(d)
        self.q = mk(d, d)
        self.k = mk(d, d)
        self.v = mk(d, d)
        self.o = mk(d, d)
        self.n2 = RmsNorm(d)
        self.gate = mk(d, mlp)
        self.up = mk(d, mlp)
        self.down = mk(mlp, d)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        b, s, d = x.shape
        h = self.n1(x)
        q = self.q(h).view(b, s, self.heads, self.hd).transpose(1, 2)
        k = self.k(h).view(b, s, self.heads, self.hd).transpose(1, 2)
        v = self.v(h).view(b, s, self.heads, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        x = x + self.o(a.transpose(1, 2).contiguous().view(b, s, d))
        m = self.n2(x)
        return x + self.down(F.silu(self.gate(m)) * self.up(m))


class CausalLm(nn.Module):
    def __init__(
        self, vocab: int, d: int, layers: int, heads: int, mlp: int, qat_bits: int | None
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            [CausalBlock(d, heads, mlp, qat_bits=qat_bits) for _ in range(layers)]
        )
        self.norm = RmsNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        return self.lm_head(self.norm(h))


class LoraLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, rank: int = 16) -> None:
        super().__init__()
        self.base = nn.Linear(in_f, out_f, bias=True)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.randn(rank, in_f) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank))
        self.scale = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


class Qwen3AsrProxy(nn.Module):
    """AuT 3× stride-2 Conv2d + Windowed AudioTower + Qwen3 Decoder dual-site LoRA proxy."""

    def __init__(self, d_audio: int, d_text: int, enc_layers: int, dec_layers: int, vocab: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 128, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)
        self.conv_out = nn.Linear(128 * 16, d_audio, bias=False)
        self.enc_norms = nn.ModuleList([nn.LayerNorm(d_audio) for _ in range(enc_layers)])
        self.enc_q = nn.ModuleList([LoraLinear(d_audio, d_audio) for _ in range(enc_layers)])
        self.enc_k = nn.ModuleList([LoraLinear(d_audio, d_audio) for _ in range(enc_layers)])
        self.enc_v = nn.ModuleList([LoraLinear(d_audio, d_audio) for _ in range(enc_layers)])
        self.enc_o = nn.ModuleList([LoraLinear(d_audio, d_audio) for _ in range(enc_layers)])
        self.proj = nn.Linear(d_audio, d_text)
        self.dec_norms = nn.ModuleList([RmsNorm(d_text) for _ in range(dec_layers)])
        self.dec_q = nn.ModuleList([LoraLinear(d_text, d_text) for _ in range(dec_layers)])
        self.dec_o = nn.ModuleList([LoraLinear(d_text, d_text) for _ in range(dec_layers)])
        self.head = nn.Linear(d_text, vocab, bias=False)
        for p in self.head.parameters():
            p.requires_grad_(False)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, 1, 128, T_mel]
        h = F.gelu(self.conv1(mel))
        h = F.gelu(self.conv2(h))
        h = F.gelu(self.conv3(h))
        b, c, f_bins, t_out = h.shape
        x = self.conv_out(h.permute(0, 3, 1, 2).contiguous().view(b, t_out, c * f_bins))
        heads = 8
        hd = x.shape[-1] // heads
        for n, fq, fk, fv, fo in zip(
            self.enc_norms, self.enc_q, self.enc_k, self.enc_v, self.enc_o
        ):
            y = n(x)
            q = fq(y).view(b, t_out, heads, hd).transpose(1, 2)
            k = fk(y).view(b, t_out, heads, hd).transpose(1, 2)
            v = fv(y).view(b, t_out, heads, hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + fo(a.transpose(1, 2).contiguous().view(b, t_out, -1))
        h_dec = self.proj(x)
        for n, fq, fo in zip(self.dec_norms, self.dec_q, self.dec_o):
            h_dec = h_dec + fo(F.silu(fq(n(h_dec))))
        return self.head(h_dec)


class DitCfmProxy(nn.Module):
    def __init__(self, d: int, layers: int, heads: int) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, d, kernel_size=4, stride=4)
        self.blocks = nn.ModuleList([CausalBlock(d, heads, d * 2) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3 * 16)

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        h = self.patch(x_t).flatten(2).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, is_causal=False)
        return self.out(self.norm(h))


def benchmark_loop(
    task: str,
    device: torch.device,
    dtype: torch.dtype,
    compiled: bool,
    quick: bool,
    warmup: int,
    measure: int,
    unit_name: str,
    units_per_step: int,
    step_fn: Any,
) -> TaskResult:
    losses: list[float] = []
    timings_ms: list[float] = []
    reset_peak_memory(device)
    total = warmup + measure
    for i in range(total):
        sync_device(device)
        t0 = time.perf_counter()
        loss_val = float(step_fn())
        sync_device(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if len(losses) < 5:
            losses.append(round(loss_val, 6))
        if i >= warmup:
            timings_ms.append(dt_ms)
    timings_ms.sort()
    p50 = statistics.median(timings_ms)
    p95_idx = min(len(timings_ms) - 1, math.ceil(0.95 * len(timings_ms)) - 1)
    p95 = timings_ms[p95_idx]
    mean_sec = (sum(timings_ms) / len(timings_ms)) / 1000.0
    return TaskResult(
        task=task,
        device=str(device),
        dtype=str(dtype).replace("torch.", ""),
        compiled=compiled,
        quick=quick,
        warmup_steps=warmup,
        measure_steps=measure,
        unit_name=unit_name,
        units_per_step=units_per_step,
        throughput_units_per_sec=round(units_per_step / max(mean_sec, 1e-9), 2),
        step_ms_p50=round(p50, 3),
        step_ms_p95=round(p95, 3),
        peak_vram_mib=read_peak_memory_mib(device),
        first_5_losses=losses,
    )


def run_dense_qat(
    device: torch.device, dtype: torch.dtype, compile_flag: bool, quick: bool, warmup: int, measure: int
) -> TaskResult:
    torch.manual_seed(42)
    if quick:
        vocab, d, layers, heads, mlp, bsz, seq = 4096, 256, 4, 4, 512, 2, 128
    else:
        vocab, d, layers, heads, mlp, bsz, seq = 32768, 2048, 24, 16, 6144, 2, 1024
    model = CausalLm(vocab, d, layers, heads, mlp, qat_bits=4).to(device=device, dtype=dtype)
    if compile_flag and device.type == "cuda":
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, vocab, (bsz, seq), device=device)
    targets = torch.randint(0, vocab, (bsz, seq), device=device)

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        logits = model(ids)
        loss = F.cross_entropy(logits.view(-1, vocab).float(), targets.view(-1))
        loss.backward()
        opt.step()
        return loss.item()

    return benchmark_loop(
        "dense_qat", device, dtype, compile_flag, quick, warmup, measure, "tokens", bsz * seq, step
    )


def run_online_kd(
    device: torch.device, dtype: torch.dtype, compile_flag: bool, quick: bool, warmup: int, measure: int
) -> TaskResult:
    torch.manual_seed(42)
    if quick:
        vocab, d_s, l_s, d_t, l_t, bsz, seq, top_k = 4096, 256, 4, 384, 6, 2, 128, 32
    else:
        vocab, d_s, l_s, d_t, l_t, bsz, seq, top_k = 151936, 1536, 16, 4096, 24, 1, 512, 64
    student = CausalLm(vocab, d_s, l_s, 8, d_s * 2, qat_bits=None).to(device=device, dtype=dtype)
    teacher = CausalLm(vocab, d_t, l_t, 8, d_t * 2, qat_bits=None).to(device=device, dtype=dtype)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if compile_flag and device.type == "cuda":
        student = torch.compile(student)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-4)
    ids = torch.randint(0, vocab, (bsz, seq), device=device)
    temp = 2.0

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            t_logits = teacher(ids).float() / temp
            t_top_vals, t_top_idx = torch.topk(t_logits, k=top_k, dim=-1)
            t_probs = F.softmax(t_top_vals, dim=-1)
        s_logits = student(ids).float() / temp
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        s_gathered = torch.gather(s_log_probs, dim=-1, index=t_top_idx)
        loss = (t_probs * (torch.log(t_probs.clamp(min=1e-9)) - s_gathered)).sum(dim=-1).mean() * (
            temp * temp
        )
        loss.backward()
        opt.step()
        return loss.item()

    return benchmark_loop(
        "online_kd", device, dtype, compile_flag, quick, warmup, measure, "tokens", bsz * seq, step
    )


def run_asr_lora(
    device: torch.device, dtype: torch.dtype, compile_flag: bool, quick: bool, warmup: int, measure: int
) -> TaskResult:
    torch.manual_seed(42)
    if quick:
        d_a, d_t, l_e, l_d, vocab, bsz, mel_t = 256, 256, 3, 4, 2048, 2, 128
    else:
        d_a, d_t, l_e, l_d, vocab, bsz, mel_t = 896, 1024, 18, 28, 51648, 2, 400
    model = Qwen3AsrProxy(d_a, d_t, l_e, l_d, vocab).to(device=device, dtype=dtype)
    if compile_flag and device.type == "cuda":
        model = torch.compile(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2e-4)
    mel = torch.randn(bsz, 1, 128, mel_t, device=device, dtype=dtype)

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        logits = model(mel)
        targets = torch.zeros(logits.shape[0] * logits.shape[1], dtype=torch.long, device=device)
        loss = F.cross_entropy(logits.reshape(-1, vocab).float(), targets)
        loss.backward()
        opt.step()
        return loss.item()

    return benchmark_loop(
        "asr_lora", device, dtype, compile_flag, quick, warmup, measure, "mel_frames", bsz * mel_t, step
    )


def run_dit_cfm(
    device: torch.device, dtype: torch.dtype, compile_flag: bool, quick: bool, warmup: int, measure: int
) -> TaskResult:
    torch.manual_seed(42)
    if quick:
        d, layers, heads, bsz, img = 256, 4, 4, 4, 32
    else:
        d, layers, heads, bsz, img = 768, 12, 12, 16, 64
    model = DitCfmProxy(d, layers, heads).to(device=device, dtype=dtype)
    if compile_flag and device.type == "cuda":
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x0 = torch.randn(bsz, 3, img, img, device=device, dtype=dtype)
    x1 = torch.randn_like(x0)

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        t = torch.rand(bsz, 1, 1, 1, device=device, dtype=dtype)
        xt = (1.0 - t) * x0 + t * x1
        v_pred = model(xt)
        v_target = (x1 - x0).unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(
            bsz, -1, 48
        )
        loss = F.mse_loss(v_pred.float(), v_target.float())
        loss.backward()
        opt.step()
        return loss.item()

    return benchmark_loop(
        "dit_cfm", device, dtype, compile_flag, quick, warmup, measure, "images", bsz, step
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RFC-164 Phase 0 PyTorch 2.x golden baselines")
    parser.add_argument(
        "--task",
        choices=["dense_qat", "online_kd", "asr_lora", "dit_cfm", "all"],
        default="all",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    parser.add_argument("--quick", action="store_true", help="Use scaled-down proxy shapes")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--measure", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.measure < 1:
        parser.error("--measure must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")

    # Sanity-check MLX-affine Group-64 STE reference spans full 4-bit range on mixed-sign weights.
    _probe = torch.linspace(-1.0, 1.0, 64)
    _probe_dq = fake_quantize_mlx_affine_ste(_probe, bits=4, group_size=64)
    assert _probe_dq.unique().numel() >= 14, (
        f"MLX-affine Q4 reference collapsed to {_probe_dq.unique().numel()} levels"
    )

    device = select_device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if device.type == "mps" and dtype == torch.bfloat16:
        # PyTorch MPS bfloat16 conv2d/adamw fallback safety on older macOS builds
        dtype = torch.float32

    runners = {
        "dense_qat": run_dense_qat,
        "online_kd": run_online_kd,
        "asr_lora": run_asr_lora,
        "dit_cfm": run_dit_cfm,
    }
    selected = list(runners.keys()) if args.task == "all" else [args.task]
    results = [
        asdict(runners[name](device, dtype, args.compile, args.quick, args.warmup, args.measure))
        for name in selected
    ]
    report = {
        "schema": "tensa.rfc164_baseline/1",
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "results": results,
    }
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
