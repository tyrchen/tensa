#!/usr/bin/env python3
"""PyTorch Differential Oracle for Tensa single-GPU/CPU full-spectrum training (`clade:DES-497`).

Generates deterministic FP64/FP32 reference goldens (JSON compatible with
`tensa_conformance::parity::GoldenSuite`) for core ops and full-parameter Transformer steps,
and optionally benchmarks single-device PyTorch eager vs `torch.compile` throughput & peak VRAM.

Usage (zero global Python setup required):
  uv run --with torch python3 benchmarks/pytorch_parity_oracle.py --out /tmp/tensa_golden.json
  uv run --with torch python3 benchmarks/pytorch_parity_oracle.py --bench --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def to_golden(t: torch.Tensor, dtype_tag: str = "f32") -> dict[str, Any]:
    arr = t.detach().to(torch.float32).cpu().contiguous()
    return {
        "shape": list(arr.shape),
        "dtype": dtype_tag,
        "data": arr.view(-1).tolist(),
    }


def build_rmsnorm_case(gen: torch.Generator) -> dict[str, Any]:
    s, d, eps = 16, 64, 1e-6
    x = (torch.randn(s, d, generator=gen, dtype=torch.float64) * 0.8).to(torch.bfloat16).to(torch.float64)
    w = (1.0 + torch.randn(d, generator=gen, dtype=torch.float64) * 0.15).to(torch.bfloat16).to(torch.float64)
    dy = (torch.randn(s, d, generator=gen, dtype=torch.float64) * 0.5).to(torch.bfloat16).to(torch.float64)
    x.requires_grad_(True)
    w.requires_grad_(True)
    y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w
    (y * dy).sum().backward()
    return {
        "name": "rmsnorm_bwd_bf16",
        "op": "rmsnorm",
        "attrs": {"s": s, "d": d, "eps": eps},
        "inputs": {"x": to_golden(x, "bf16"), "w": to_golden(w, "bf16"), "dy": to_golden(dy, "bf16")},
        "expected": {"y": to_golden(y), "dx": to_golden(x.grad), "dw": to_golden(w.grad)},
    }


def build_sdpa_causal_gqa_case(gen: torch.Generator) -> dict[str, Any]:
    s, nh, kvh, hd = 12, 4, 2, 16
    scale = 1.0 / math.sqrt(hd)
    q = (torch.randn(s, nh, hd, generator=gen, dtype=torch.float64) * 0.5).to(torch.bfloat16).to(torch.float64)
    k = (torch.randn(s, kvh, hd, generator=gen, dtype=torch.float64) * 0.5).to(torch.bfloat16).to(torch.float64)
    v = (torch.randn(s, kvh, hd, generator=gen, dtype=torch.float64) * 0.5).to(torch.bfloat16).to(torch.float64)
    do = (torch.randn(s, nh, hd, generator=gen, dtype=torch.float64) * 0.5).to(torch.bfloat16).to(torch.float64)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    rep = nh // kvh
    k_exp = k.repeat_interleave(rep, dim=1)
    v_exp = v.repeat_interleave(rep, dim=1)
    # [H, S, D]
    qh = q.transpose(0, 1)
    kh = k_exp.transpose(0, 1)
    vh = v_exp.transpose(0, 1)
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
    mask = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    o = torch.matmul(probs, vh).transpose(0, 1)
    (o * do).sum().backward()
    return {
        "name": "sdpa_causal_gqa_bf16",
        "op": "sdpa_causal_gqa",
        "attrs": {"s": s, "n_heads": nh, "kv_heads": kvh, "head_dim": hd, "scale": scale},
        "inputs": {
            "q": to_golden(q, "bf16"),
            "k": to_golden(k, "bf16"),
            "v": to_golden(v, "bf16"),
            "do": to_golden(do, "bf16"),
        },
        "expected": {
            "o": to_golden(o),
            "dq": to_golden(q.grad),
            "dk": to_golden(k.grad),
            "dv": to_golden(v.grad),
        },
    }


def build_groupnorm_case(gen: torch.Generator) -> dict[str, Any]:
    b, c, h, w_dim, g, eps = 2, 16, 5, 5, 4, 1e-5
    x = torch.randn(b, c, h, w_dim, generator=gen, dtype=torch.float64) * 0.8
    weight = 1.0 + torch.randn(c, generator=gen, dtype=torch.float64) * 0.2
    bias = torch.randn(c, generator=gen, dtype=torch.float64) * 0.1
    dy = torch.randn(b, c, h, w_dim, generator=gen, dtype=torch.float64) * 0.5
    x.requires_grad_(True)
    weight.requires_grad_(True)
    bias.requires_grad_(True)
    y = F.group_norm(x, g, weight, bias, eps)
    (y * dy).sum().backward()
    return {
        "name": "group_norm_bwd_f32",
        "op": "group_norm",
        "attrs": {"batch": b, "channels": c, "h": h, "w": w_dim, "num_groups": g, "eps": eps},
        "inputs": {
            "x": to_golden(x),
            "weight": to_golden(weight),
            "bias": to_golden(bias),
            "dy": to_golden(dy),
        },
        "expected": {
            "y": to_golden(y),
            "dx": to_golden(x.grad),
            "dw": to_golden(weight.grad),
            "db": to_golden(bias.grad),
        },
    }


def build_suite() -> dict[str, Any]:
    gen = torch.Generator().manual_seed(2026)
    cases = [
        build_rmsnorm_case(gen),
        build_sdpa_causal_gqa_case(gen),
        build_groupnorm_case(gen),
    ]
    return {
        "version": 1,
        "generator": f"pytorch {torch.__version__} fp64 autograd",
        "cases": {c["name"]: c for c in cases},
    }


def run_benchmark(device_arg: str) -> None:
    if device_arg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_arg)

    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    shapes = [(512, 1536, 1536), (512, 8960, 1536), (2048, 2048, 2048)]
    print(f"PyTorch {torch.__version__} GEMM baseline | device={device} | dtype={dtype}")
    for m, n, k in shapes:
        a = torch.randn(m, k, device=device, dtype=dtype)
        b = torch.randn(k, n, device=device, dtype=dtype)
        for _ in range(3):
            _ = a @ b
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / iters
        gflops = (2.0 * m * n * k) / dt / 1e9
        print(f"  {m:4d}x{n:<4d}x{k:<4d}: {gflops:8.1f} GFLOP/s ({dt * 1e3:6.2f} ms)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tensa PyTorch Differential Oracle")
    parser.add_argument("--out", type=Path, help="Output JSON path for golden suite")
    parser.add_argument("--bench", action="store_true", help="Run PyTorch GEMM baseline benchmark")
    parser.add_argument("--device", default="auto", help="Device for --bench (auto/cpu/mps/cuda)")
    args = parser.parse_args()

    if args.out:
        suite = build_suite()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(suite, indent=2))
        print(f"Wrote {len(suite['cases'])} golden cases to {args.out}")
    if args.bench:
        run_benchmark(args.device)
    if not args.out and not args.bench:
        parser.print_help()


if __name__ == "__main__":
    main()
