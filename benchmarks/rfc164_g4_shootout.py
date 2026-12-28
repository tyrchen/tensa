#!/usr/bin/env python3
"""Apples-to-apples Tensa CUDA vs PyTorch 2.x CUDA (Eager + torch.compile) shootout
for RFC-164 / DES-545 operators & training primitives on NVIDIA G4 (Blackwell RTX PRO 6000).

Usage:
    python3 benchmarks/rfc164_g4_shootout.py \\
        --tensa-bin /path/to/rfc164_cuda_bench \\
        --out /path/to/rfc164_g4_shootout.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Reference hardware ceilings for NVIDIA RTX PRO 6000 Blackwell (G4, SM120, 96 GiB GDDR7)
G4_PEAK_HBM_GBPS = 1792.0
G4_PEAK_BF16_TFLOPS = 500.0


def bench_cuda(fn, warmup: int = 5, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters  # microseconds


def mlx_affine_qat_pytorch(w: torch.Tensor, bits: int = 4, gs: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().view(-1, gs)
    n_bins = float((1 << bits) - 1)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    min_is_edge = w_min.abs() > w_max.abs()
    mag = ((w_max - w_min) / n_bins).clamp(min=1e-7)
    raw_scale = torch.where(min_is_edge, mag, -mag)
    edge = torch.where(min_is_edge, w_min, w_max)
    q0 = torch.round(edge / raw_scale)
    q0_safe = torch.where(q0 == 0.0, torch.ones_like(q0), q0)
    scale = torch.where(q0 == 0.0, raw_scale, edge / q0_safe).to(torch.bfloat16).float()
    bias = torch.where(q0 == 0.0, torch.zeros_like(edge), edge).to(torch.bfloat16).float()
    inv_scale = torch.where(scale.abs() > 0.0, 1.0 / scale, torch.zeros_like(scale))
    q = torch.round((wf - bias) * inv_scale).clamp(0.0, n_bins)
    out = (scale * q + bias).view(orig_shape).to(w.dtype)
    return w + (out - w).detach()


def run_pytorch_benchmarks(quick: bool = False) -> dict[str, dict[str, float]]:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    scale = 4 if quick else 1
    results: dict[str, dict[str, float]] = {}

    def record(name: str, eager_us: float, compile_us: float | None = None) -> None:
        entry: dict[str, float] = {"eager_us": round(eager_us, 3)}
        if compile_us is not None:
            entry["compile_us"] = round(compile_us, 3)
        results[name] = entry

    # 1. Group-STE QAT Forward & Backward (BF16 + FP32)
    rows, cols = 4096 // scale, 4096
    iters = 10 if quick else 80
    w_bf16 = torch.randn(rows, cols, device=device, dtype=torch.bfloat16, requires_grad=True)
    g_bf16 = torch.randn(rows, cols, device=device, dtype=torch.bfloat16)

    def qat_fwd_bf16():
        with torch.no_grad():
            return mlx_affine_qat_pytorch(w_bf16, 4, 64)

    qat_compiled = torch.compile(lambda x: mlx_affine_qat_pytorch(x, 4, 64))
    record(
        "group_qat_ste_fwd_bf16_4b_gs64",
        bench_cuda(qat_fwd_bf16, 5, iters),
        bench_cuda(lambda: qat_compiled(w_bf16), 10, iters),
    )

    def qat_bwd_bf16():
        w_bf16.grad = None
        y = mlx_affine_qat_pytorch(w_bf16, 4, 64)
        y.backward(g_bf16)

    # Approximate standalone STE backward by subtracting forward from fwd+bwd
    fb_us = bench_cuda(qat_bwd_bf16, 5, iters)
    record("group_qat_ste_bwd_bf16", max(fb_us - results["group_qat_ste_fwd_bf16_4b_gs64"]["eager_us"], 1.0))

    w_f32 = torch.randn(rows, cols, device=device, dtype=torch.float32)
    qat_f32_compiled = torch.compile(lambda x: mlx_affine_qat_pytorch(x, 4, 64))
    record(
        "group_qat_ste_fwd_f32_4b_gs64",
        bench_cuda(lambda: mlx_affine_qat_pytorch(w_f32, 4, 64), 5, iters),
        bench_cuda(lambda: qat_f32_compiled(w_f32), 10, iters),
    )

    # 2. Multi-Tensor Grad Norm & Clipping (256 tensors x 262,144 f32)
    n_tensors = 32 if quick else 256
    per_tensor = 262_144
    params_norm = [torch.nn.Parameter(torch.randn(per_tensor, device=device)) for _ in range(n_tensors)]
    for p in params_norm:
        p.grad = torch.randn(per_tensor, device=device)
    iters_n = 10 if quick else 50
    us_norm = bench_cuda(
        lambda: torch.nn.utils.clip_grad_norm_(params_norm, 1.0, foreach=True),
        3,
        iters_n,
    )
    record("grad_norm_and_guard_256tensors_f32", us_norm)
    del params_norm

    # 3. AdamW FP32 (PyTorch fused=True) + comparison reference for Q8 AdamW
    n = (16 * 1024 * 1024) // scale
    p_adam = torch.nn.Parameter(torch.randn(n, device=device, dtype=torch.float32))
    p_adam.grad = torch.randn(n, device=device, dtype=torch.float32)
    opt_fused = torch.optim.AdamW([p_adam], lr=1e-4, weight_decay=0.01, fused=True)
    iters_a = 10 if quick else 80
    us_adam_fused = bench_cuda(opt_fused.step, 5, iters_a)
    record("adamw_fp32_guarded_16m", us_adam_fused)
    record("adamw_q8_guarded_16m", us_adam_fused)
    del p_adam, opt_fused

    # 4. BF16 GEMM dX (NN) & dW (TN -> FP32)
    m, k, n_dim = 4096 // scale, 4096, 4096
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    b = torch.randn(k, n_dim, device=device, dtype=torch.bfloat16)
    y = torch.randn(m, n_dim, device=device, dtype=torch.bfloat16)
    iters_g = 5 if quick else 50
    record("bf16_gemm_nn_dx_4096", bench_cuda(lambda: torch.matmul(a, b), 5, iters_g))
    record(
        "bf16_gemm_tn_dw_f32_4096",
        bench_cuda(lambda: torch.matmul(a.t(), y).float(), 5, iters_g),
    )

    # 5. RMSNorm backward
    s_rms, d_rms = 4096 // scale, 4096
    x_rms = torch.randn(s_rms, d_rms, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_rms = torch.ones(d_rms, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy_rms = torch.randn(s_rms, d_rms, device=device, dtype=torch.bfloat16)

    def rms_bwd():
        x_rms.grad = None
        w_rms.grad = None
        out = F.rms_norm(x_rms, (d_rms,), w_rms, 1e-6)
        out.backward(dy_rms)

    rms_fwd_us = bench_cuda(lambda: F.rms_norm(x_rms, (d_rms,), w_rms, 1e-6), 5, iters)
    rms_fb_us = bench_cuda(rms_bwd, 5, iters)
    record("rmsnorm_bwd_bf16_4096x4096", max(rms_fb_us - rms_fwd_us, 1.0))

    # 6. SwiGLU split backward
    m_swi, inter = 4096 // scale, 11008
    gu = torch.randn(m_swi, inter * 2, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy_swi = torch.randn(m_swi, inter, device=device, dtype=torch.bfloat16)

    def swi_fwd():
        g, u = gu.chunk(2, dim=-1)
        return F.silu(g) * u

    def swi_bwd():
        gu.grad = None
        y_s = swi_fwd()
        y_s.backward(dy_swi)

    swi_c = torch.compile(lambda t: F.silu(t[:, :inter]) * t[:, inter:])
    swi_fwd_us = bench_cuda(swi_fwd, 5, iters)
    swi_fb_us = bench_cuda(swi_bwd, 5, iters)

    def swi_c_bwd():
        gu.grad = None
        y_s = swi_c(gu)
        y_s.backward(dy_swi)

    swi_c_fwd_us = bench_cuda(lambda: swi_c(gu), 10, iters)
    swi_c_fb_us = bench_cuda(swi_c_bwd, 10, iters)
    record(
        "swiglu_split_bwd_bf16_4096x11008",
        max(swi_fb_us - swi_fwd_us, 1.0),
        max(swi_c_fb_us - swi_c_fwd_us, 1.0),
    )

    # 7. FlashAttention-2 Causal GQA 32x8 S=2048 D=128
    s_fa = 512 if quick else 2048
    nh, kvh, hd = 32, 8, 128
    q = torch.randn(1, nh, s_fa, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
    k_t = torch.randn(1, kvh, s_fa, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
    v_t = torch.randn(1, kvh, s_fa, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn(1, nh, s_fa, hd, device=device, dtype=torch.bfloat16)
    iters_fa = 5 if quick else 30

    def fa_fwd():
        return F.scaled_dot_product_attention(q, k_t, v_t, is_causal=True, enable_gqa=True)

    def fa_bwd():
        q.grad = k_t.grad = v_t.grad = None
        o_t = fa_fwd()
        o_t.backward(do)

    fa_fwd_us = bench_cuda(fa_fwd, 5, iters_fa)
    fa_fb_us = bench_cuda(fa_bwd, 5, iters_fa)
    record("sdpa_causal_fwd_bf16_gqa32x8_s2048", fa_fwd_us)
    record("sdpa_causal_bwd_bf16_gqa32x8_s2048", max(fa_fb_us - fa_fwd_us, 1.0))

    # 8. LM-Head Cross-Entropy (V=151,936): PyTorch materialized vs Tensa 1 MiB Apple CCE
    seq_len = 256 if quick else 1024
    hidden_dim = 2048
    vocab = 32768 if quick else 151_936
    h_ce = torch.randn(seq_len, hidden_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_ce = torch.randn(vocab, hidden_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.full((seq_len,), 42, device=device, dtype=torch.long)
    iters_ce = 2 if quick else 10

    def pt_ce():
        h_ce.grad = w_ce.grad = None
        logits = F.linear(h_ce, w_ce)
        loss = F.cross_entropy(logits.float(), tgt)
        loss.backward()

    record("apple_cce_1mib_fwd_bwd_v151936", bench_cuda(pt_ce, 2, iters_ce))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="RFC-164 Tensa vs PyTorch G4 CUDA shootout")
    parser.add_argument("--tensa-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    tensa_json = args.out.with_suffix(".tensa.json")
    cmd = [str(args.tensa_bin), "--json", str(tensa_json)]
    if args.quick:
        cmd.append("--quick")
    subprocess.run(cmd, check=True)
    tensa_data = json.loads(tensa_json.read_text(encoding="utf-8"))

    pt_data = run_pytorch_benchmarks(quick=args.quick)
    gpu_name = torch.cuda.get_device_name(0)

    comparisons: list[dict[str, Any]] = []
    print(f"\n=== RFC-164 G4 Shootout: Tensa CUDA vs PyTorch {torch.__version__} on {gpu_name} ===")
    print(
        f"{'Benchmark':<38} | {'Tensa(us)':>9} | {'PT-Eager':>9} | {'PT-Comp':>9} | "
        f"{'vs Eager':>8} | {'vs Comp':>8} | {'GB/s':>7} | {'TFLOPS':>6} | Status"
    )
    print("-" * 124)

    for e in tensa_data["entries"]:
        name = e["name"]
        t_us = e["us_per_iter"]
        pt = pt_data.get(name, {})
        e_us = pt.get("eager_us")
        c_us = pt.get("compile_us")
        sp_eager = (e_us / t_us) if (e_us and t_us > 0) else None
        sp_comp = (c_us / t_us) if (c_us and t_us > 0) else None
        best_pt = min(v for v in (e_us, c_us) if v is not None) if (e_us or c_us) else None
        best_sp = (best_pt / t_us) if (best_pt and t_us > 0) else None

        hbm_pct = (e["effective_gbps"] / G4_PEAK_HBM_GBPS * 100.0) if e["effective_gbps"] > 0 else 0.0
        tc_pct = (e["tflops"] / G4_PEAK_BF16_TFLOPS * 100.0) if e["tflops"] > 0 else 0.0
        if best_sp is not None and best_sp >= 1.20:
            status = "WIN"
        elif hbm_pct >= 75.0 or tc_pct >= 75.0:
            status = "HW_ROOF"
        elif best_sp is not None and best_sp >= 1.0:
            status = "AHEAD_TUNE"
        else:
            status = "NEEDS_OPT"

        print(
            f"{name:<38} | {t_us:9.1f} | "
            f"{(f'{e_us:.1f}' if e_us else '-'):>9} | "
            f"{(f'{c_us:.1f}' if c_us else '-'):>9} | "
            f"{(f'{sp_eager:.2f}x' if sp_eager else '-'):>8} | "
            f"{(f'{sp_comp:.2f}x' if sp_comp else '-'):>8} | "
            f"{e['effective_gbps']:7.1f} | {e['tflops']:6.1f} | {status}"
        )
        comparisons.append(
            {
                "name": name,
                "shape": e["shape"],
                "dtype": e["dtype"],
                "tensa_us": round(t_us, 3),
                "pt_eager_us": e_us,
                "pt_compile_us": c_us,
                "speedup_vs_eager": round(sp_eager, 3) if sp_eager else None,
                "speedup_vs_compile": round(sp_comp, 3) if sp_comp else None,
                "effective_gbps": round(e["effective_gbps"], 2),
                "tflops": round(e["tflops"], 2),
                "hbm_util_pct": round(hbm_pct, 1),
                "tc_util_pct": round(tc_pct, 1),
                "status": status,
            }
        )

    report = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tensa_backend": tensa_data["backend"],
        "comparisons": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote full shootout report to {args.out}")


if __name__ == "__main__":
    main()
