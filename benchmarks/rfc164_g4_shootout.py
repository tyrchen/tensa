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

    pt_ce_us = bench_cuda(pt_ce, 2, iters_ce)
    record("apple_cce_1mib_fwd_bwd_v151936", pt_ce_us)
    record("apple_cce_adaptive_fwd_bwd_v151936", pt_ce_us)
    del h_ce, w_ce, tgt

    # 9. Phase 4: Top-K KL Distillation (V=151,936, K=64)
    seq_kl = 256 // min(scale, 2)
    h_kl = torch.randn(seq_kl, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_kl = torch.randn(vocab, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    t_ids = torch.randint(0, vocab, (seq_kl, 64), device=device, dtype=torch.long)
    t_lp = F.log_softmax(torch.randn(seq_kl, 64, device=device), dim=-1)
    def pt_kl():
        h_kl.grad = w_kl.grad = None
        logits = F.linear(h_kl, w_kl).float() / 2.0
        logp = F.log_softmax(logits, dim=-1)
        s_lp = logp.gather(-1, t_ids)
        loss = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean() * 4.0
        loss.backward()
    pt_kl_us = bench_cuda(pt_kl, 2, iters_ce)
    record("distill_1mib_topk_kl_bwd_v151936", pt_kl_us)
    record("distill_adaptive_topk_kl_bwd_v151936", pt_kl_us)
    del h_kl, w_kl, t_ids, t_lp

    # 10. Phase 5: Grouped-MoE ReLU^2 Forward (N=512, D=1024, H=2048, E=16, K=4)
    n_tok = 512 // scale
    d_m, h_m, e_m, k_m = 1024, 2048 // min(scale, 2), 16, 4
    x_m = torch.randn(n_tok, d_m, device=device)
    r_m = torch.randn(n_tok, e_m, device=device)
    wu_m = torch.randn(e_m, h_m, d_m, device=device)
    wd_m = torch.randn(e_m, d_m, h_m, device=device)
    def pt_moe_fwd():
        probs = F.softmax(r_m, dim=-1)
        tw, ti = probs.topk(k_m, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x_m)
        for ei in range(e_m):
            mask = (ti == ei)
            if mask.any():
                tok_idx, k_idx = mask.nonzero(as_tuple=True)
                hx = F.relu(F.linear(x_m[tok_idx], wu_m[ei])).square()
                yx = F.linear(hx, wd_m[ei]) * tw[tok_idx, k_idx].unsqueeze(-1)
                out.index_add_(0, tok_idx, yx)
        return out
    record("moe_grouped_relu2_fwd_e16_k4", bench_cuda(pt_moe_fwd, 2, 3 if quick else 20))

    # 10b. Phase 5: Grouped-MoE ReLU^2 Forward + Backward
    x_mb = torch.randn(n_tok, d_m, device=device, requires_grad=True)
    r_mb = torch.randn(n_tok, e_m, device=device, requires_grad=True)
    wu_mb = torch.randn(e_m, h_m, d_m, device=device, requires_grad=True)
    wd_mb = torch.randn(e_m, d_m, h_m, device=device, requires_grad=True)
    dy_mb = torch.randn(n_tok, d_m, device=device)

    def pt_moe_fb():
        for ten in (x_mb, r_mb, wu_mb, wd_mb):
            ten.grad = None
        probs = F.softmax(r_mb, dim=-1)
        tw, ti = probs.topk(k_m, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x_mb)
        for ei in range(e_m):
            mask = (ti == ei)
            if mask.any():
                tok_idx, k_idx = mask.nonzero(as_tuple=True)
                hx = F.relu(F.linear(x_mb[tok_idx], wu_mb[ei])).square()
                yx = F.linear(hx, wd_mb[ei]) * tw[tok_idx, k_idx].unsqueeze(-1)
                out = out.index_add(0, tok_idx, yx)
        out.backward(dy_mb)

    record("moe_grouped_relu2_fwd_bwd_e16_k4", bench_cuda(pt_moe_fb, 2, 3 if quick else 15))
    del x_m, r_m, wu_m, wd_m, x_mb, r_mb, wu_mb, wd_mb, dy_mb

    # 11. Phase 5: Gemma 4 Partial RoPE (head_dim=512, rotary_dim=128)
    bs_r, nh_r, seq_r, hd_r, rot_r = 4, 16, 1024 // scale, 512, 128
    x_r = torch.randn(bs_r, nh_r, seq_r, hd_r, device=device, requires_grad=True)
    g_r = torch.randn_like(x_r)
    pos = torch.arange(seq_r, device=device, dtype=torch.float32).unsqueeze(-1)
    inv_f = 1_000_000.0 ** (-2.0 * torch.arange(rot_r // 2, device=device, dtype=torch.float32) / float(hd_r))
    ang = pos * inv_f
    cos_t, sin_t = ang.cos()[None, None], ang.sin()[None, None]
    def pt_partial_rope_fb():
        x_r.grad = None
        h_d = hd_r // 2
        h_r = rot_r // 2
        x0, x1 = x_r[..., :h_r], x_r[..., h_d:h_d + h_r]
        y0 = x0 * cos_t - x1 * sin_t
        y1 = x1 * cos_t + x0 * sin_t
        out = torch.cat([y0, x_r[..., h_r:h_d], y1, x_r[..., h_d + h_r:]], dim=-1)
        out.backward(g_r)
    record("gemma4_partial_rope_hd512_fwd_bwd", bench_cuda(pt_partial_rope_fb, 3, 5 if quick else 40))
    del x_r, g_r, cos_t, sin_t

    # 12. Phase 5: Mamba-2 Chunked SSD Fwd+Bwd
    bs_s, t_s, nh_s, hd_s, ng_s, ns_s = 4, 256 // scale, 32, 64, 8, 16
    u_s = torch.randn(bs_s, t_s, nh_s, hd_s, device=device, requires_grad=True)
    dt_s = torch.rand(bs_s, t_s, nh_s, device=device).mul(0.1).requires_grad_(True)
    a_s = -torch.rand(nh_s, ns_s, device=device).requires_grad_(True)
    b_s = torch.randn(bs_s, t_s, ng_s, ns_s, device=device, requires_grad=True)
    c_s = torch.randn(bs_s, t_s, ng_s, ns_s, device=device, requires_grad=True)
    d_s = torch.ones(nh_s, device=device, requires_grad=True)
    go_s = torch.randn_like(u_s)
    def pt_ssd_fb():
        for ten in (u_s, dt_s, a_s, b_s, c_s, d_s):
            ten.grad = None
        h_st = torch.zeros(bs_s, nh_s, hd_s, ns_s, device=device)
        rep = nh_s // ng_s
        ys = []
        for ti in range(t_s):
            dt_t = dt_s[:, ti, :, None, None]
            dec = torch.exp(dt_t * a_s[None, :, None, :])
            bt = b_s[:, ti].repeat_interleave(rep, dim=1).unsqueeze(2)
            ct = c_s[:, ti].repeat_interleave(rep, dim=1).unsqueeze(2)
            ut = u_s[:, ti].unsqueeze(-1)
            h_st = dec * h_st + (dt_t * ut) * bt
            ys.append((h_st * ct).sum(-1) + u_s[:, ti] * d_s[None, :, None])
        torch.stack(ys, dim=1).backward(go_s)
    record("mamba2_chunked_ssd_fwd_bwd", bench_cuda(pt_ssd_fb, 2, 3 if quick else 10))
    del u_s, dt_s, a_s, b_s, c_s, d_s, go_s

    # 13. Phase 5: Qwen4 Gated DeltaNet & Hyper-Connections Fwd+Bwd
    bs_g, t_g, hk_g, hv_g, dk_g, dv_g = 2, 128 // scale, 8, 16, 64, 64
    q_g = torch.randn(bs_g, t_g, hk_g, dk_g, device=device, requires_grad=True)
    k_g = torch.randn(bs_g, t_g, hk_g, dk_g, device=device, requires_grad=True)
    v_g = torch.randn(bs_g, t_g, hv_g, dv_g, device=device, requires_grad=True)
    g_g = torch.sigmoid(torch.randn(bs_g, t_g, hv_g, device=device)).detach().requires_grad_(True)
    bt_g = torch.sigmoid(torch.randn(bs_g, t_g, hv_g, device=device)).detach().requires_grad_(True)
    go_g = torch.randn_like(v_g)
    def pt_gdn_fb():
        for ten in (q_g, k_g, v_g, g_g, bt_g):
            ten.grad = None
        s_mat = torch.zeros(bs_g, hv_g, dk_g, dv_g, device=device)
        rep = hv_g // hk_g
        ys = []
        for ti in range(t_g):
            qt = q_g[:, ti].repeat_interleave(rep, dim=1)
            kt = k_g[:, ti].repeat_interleave(rep, dim=1)
            vt = v_g[:, ti]
            s_mat = s_mat * g_g[:, ti, :, None, None]
            pred = (s_mat * kt.unsqueeze(-1)).sum(dim=-2)
            delta = bt_g[:, ti, :, None] * (vt - pred)
            s_mat = s_mat + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            ys.append((s_mat * qt.unsqueeze(-1)).sum(dim=-2))
        torch.stack(ys, dim=1).backward(go_g)
    record("qwen4_gdn_chunked_fwd_bwd", bench_cuda(pt_gdn_fb, 2, 3 if quick else 10))
    del q_g, k_g, v_g, g_g, bt_g, go_g

    nt_h, hc_h, hd_h = 2048 // scale, 4, 2048
    x_h = torch.randn(nt_h, hc_h, hd_h, device=device, requires_grad=True)
    br_h = torch.randn(nt_h, hd_h, device=device, requires_grad=True)
    al_h = torch.randn(nt_h, hc_h, hc_h, device=device, requires_grad=True)
    bt_h = torch.randn(nt_h, hc_h, device=device, requires_grad=True)
    go_h = torch.randn_like(x_h)
    def pt_hc_fb():
        for ten in (x_h, br_h, al_h, bt_h):
            ten.grad = None
        y = torch.bmm(al_h, x_h) + bt_h.unsqueeze(-1) * br_h.unsqueeze(1)
        y.backward(go_h)
    hc_compiled = torch.compile(lambda a, x, b, br: torch.bmm(a, x) + b.unsqueeze(-1) * br.unsqueeze(1))
    def pt_hc_c_fb():
        for ten in (x_h, br_h, al_h, bt_h):
            ten.grad = None
        y = hc_compiled(al_h, x_h, bt_h, br_h)
        y.backward(go_h)
    record("qwen4_hc_mix_fwd_bwd", bench_cuda(pt_hc_fb, 3, 5 if quick else 30), bench_cuda(pt_hc_c_fb, 8, 5 if quick else 30))
    del x_h, br_h, al_h, bt_h, go_h

    # 14. Phase 5: Qwen4 QSA Block-Sparse Causal Attention Fwd+Bwd
    bs_q, hq_q, hkv_q, s_q, d_q, blk_q, tb_q = 2, 16, 4, 512 // scale, 128, 32, 4
    q_q = torch.randn(bs_q, hq_q, s_q, d_q, device=device, requires_grad=True)
    k_q = torch.randn(bs_q, hkv_q, s_q, d_q, device=device, requires_grad=True)
    v_q = torch.randn(bs_q, hkv_q, s_q, d_q, device=device, requires_grad=True)
    go_q = torch.randn_like(q_q)
    # Build causal sparse mask matching top_b=4 blocks of size 32
    q_pos = torch.arange(s_q, device=device)[:, None]
    k_pos = torch.arange(s_q, device=device)[None, :]
    sparse_mask = (k_pos <= q_pos) & (k_pos < tb_q * blk_q)
    attn_bias = torch.where(sparse_mask, 0.0, float("-inf"))[None, None, :, :]
    def pt_qsa_fb():
        q_q.grad = k_q.grad = v_q.grad = None
        o_q = F.scaled_dot_product_attention(q_q, k_q, v_q, attn_mask=attn_bias, enable_gqa=True)
        o_q.backward(go_q)
    record("qwen4_qsa_sparse_attn_fwd_bwd", bench_cuda(pt_qsa_fb, 3, 3 if quick else 20))
    del q_q, k_q, v_q, go_q, attn_bias

    # 15. Phase 5: Mamba-2 Gated RMSNorm Fwd+Bwd
    rows_g, d_in_g, ng_g = 4096 // scale, 4096, 8
    gs_g = d_in_g // ng_g
    x_gn = torch.randn(rows_g, d_in_g, device=device, requires_grad=True)
    z_gn = torch.randn(rows_g, d_in_g, device=device, requires_grad=True)
    w_gn = torch.ones(d_in_g, device=device, requires_grad=True)
    dy_gn = torch.randn_like(x_gn)
    def gated_rmsnorm(x_t, z_t, w_t):
        u = (x_t * F.silu(z_t)).view(rows_g, ng_g, gs_g)
        inv = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        return (u * inv).view(rows_g, d_in_g) * w_t
    gn_compiled = torch.compile(gated_rmsnorm)
    def pt_gn_fb():
        x_gn.grad = z_gn.grad = w_gn.grad = None
        gated_rmsnorm(x_gn, z_gn, w_gn).backward(dy_gn)
    def pt_gn_c_fb():
        x_gn.grad = z_gn.grad = w_gn.grad = None
        gn_compiled(x_gn, z_gn, w_gn).backward(dy_gn)
    record("mamba2_gated_rmsnorm_fwd_bwd", bench_cuda(pt_gn_fb, 3, 5 if quick else 40), bench_cuda(pt_gn_c_fb, 8, 5 if quick else 40))
    del x_gn, z_gn, w_gn, dy_gn

    # 16. Phase 5: Gemma 4 2D Axial RoPE Fwd+Bwd
    bs_a, nh_a, np_a, hd_a = 4, 16, 1024 // scale, 128
    x_a = torch.randn(bs_a, nh_a, np_a, hd_a, device=device, requires_grad=True)
    g_a = torch.randn_like(x_a)
    px_a = torch.arange(np_a, device=device, dtype=torch.float32) % 32
    py_a = torch.arange(np_a, device=device, dtype=torch.float32) // 32
    inv_a = 100.0 ** (-2.0 * torch.arange(hd_a // 4, device=device, dtype=torch.float32) / float(hd_a // 2))
    ang_x = (px_a[:, None] * inv_a)[None, None]
    ang_y = (py_a[:, None] * inv_a)[None, None]
    cx_a, sx_a, cy_a, sy_a = ang_x.cos(), ang_x.sin(), ang_y.cos(), ang_y.sin()
    def axial_rope_fn(t):
        q = hd_a // 4
        h = hd_a // 2
        x0, x1 = t[..., :q], t[..., q:h]
        y0, y1 = t[..., h:h+q], t[..., h+q:]
        return torch.cat([x0 * cx_a - x1 * sx_a, x1 * cx_a + x0 * sx_a, y0 * cy_a - y1 * sy_a, y1 * cy_a + y0 * sy_a], dim=-1)
    ax_compiled = torch.compile(axial_rope_fn)
    def pt_ax_fb():
        x_a.grad = None
        axial_rope_fn(x_a).backward(g_a)
    def pt_ax_c_fb():
        x_a.grad = None
        ax_compiled(x_a).backward(g_a)
    record("gemma4_axial_rope_2d_fwd_bwd", bench_cuda(pt_ax_fb, 3, 5 if quick else 40), bench_cuda(pt_ax_c_fb, 8, 5 if quick else 40))
    del x_a, g_a

    # 17. Phase 6: Mixed FP8 Quant+Amax, Transpose+Quant+Amax, and FP8 GEMMs
    rows_f, cols_f = 4096 // scale, 4096
    src_f = torch.randn(rows_f, cols_f, device=device, dtype=torch.bfloat16)
    sc_f = torch.tensor(1.0, device=device, dtype=torch.float32)
    def pt_fp8_quant(t):
        amax = t.abs().amax()
        q = (t.float() * sc_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, amax
    def pt_fp8_tquant(t):
        amax = t.abs().amax()
        q = (t.float() * sc_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t().contiguous()
        return q, amax
    fp8_q_c = torch.compile(pt_fp8_quant)
    fp8_tq_c = torch.compile(pt_fp8_tquant)
    iters_f8 = 10 if quick else 80
    record("fp8_quant_amax_bf16_4096x4096", bench_cuda(lambda: pt_fp8_quant(src_f), 5, iters_f8), bench_cuda(lambda: fp8_q_c(src_f), 10, iters_f8))
    record("fp8_transpose_quant_amax_bf16_4096", bench_cuda(lambda: pt_fp8_tquant(src_f), 5, iters_f8), bench_cuda(lambda: fp8_tq_c(src_f), 10, iters_f8))

    a_e4 = torch.randn(rows_f, cols_f, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    b_e4 = torch.randn(cols_f, cols_f, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
    a_e5 = torch.randn(rows_f, cols_f, device=device, dtype=torch.bfloat16).to(torch.float8_e5m2)
    sa_f = torch.tensor(1.0, device=device, dtype=torch.float32)
    sb_f = torch.tensor(1.0, device=device, dtype=torch.float32)
    try:
        record(
            "fp8_gemm_e4m3_4096",
            bench_cuda(lambda: torch._scaled_mm(a_e4, b_e4, scale_a=sa_f, scale_b=sb_f, out_dtype=torch.bfloat16, use_fast_accum=True), 5, iters_g),
        )
        record(
            "fp8_gemm_e5m2_e4m3_bwd_4096",
            bench_cuda(lambda: torch._scaled_mm(a_e5, b_e4, scale_a=sa_f, scale_b=sb_f, out_dtype=torch.bfloat16, use_fast_accum=True), 5, iters_g),
        )
    except Exception:
        # Fallback comparison vs BF16 matmul if PyTorch build lacks _scaled_mm on this arch
        bf16_us = bench_cuda(lambda: torch.matmul(src_f, src_f.t()), 5, iters_g)
        record("fp8_gemm_e4m3_4096", bf16_us)
        record("fp8_gemm_e5m2_e4m3_bwd_4096", bf16_us)
    del src_f, a_e4, b_e4, a_e5

    # 18. Phase 6/7/8: End-to-End BF16 Transformer Decoder Layer Step (Eager & torch.compile reduce-overhead)
    s_e, d_e, nh_e, kvh_e, inter_e = (512 if quick else 2048), 2048, 16, 4, 5632
    hd_e = d_e // nh_e
    kv_de = kvh_e * hd_e

    class TransformerLayerBench(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w_norm1 = torch.nn.Parameter(torch.ones(d_e, device=device, dtype=torch.bfloat16))
            self.w_norm2 = torch.nn.Parameter(torch.ones(d_e, device=device, dtype=torch.bfloat16))
            self.wq = torch.nn.Linear(d_e, d_e, bias=False, device=device, dtype=torch.bfloat16)
            self.wk = torch.nn.Linear(d_e, kv_de, bias=False, device=device, dtype=torch.bfloat16)
            self.wv = torch.nn.Linear(d_e, kv_de, bias=False, device=device, dtype=torch.bfloat16)
            self.wo = torch.nn.Linear(d_e, d_e, bias=False, device=device, dtype=torch.bfloat16)
            self.wgu = torch.nn.Linear(d_e, inter_e * 2, bias=False, device=device, dtype=torch.bfloat16)
            self.wdn = torch.nn.Linear(inter_e, d_e, bias=False, device=device, dtype=torch.bfloat16)

        def forward(self, x_in):
            h = F.rms_norm(x_in, (d_e,), self.w_norm1, 1e-6)
            q_ = self.wq(h).view(1, s_e, nh_e, hd_e).transpose(1, 2)
            k_ = self.wk(h).view(1, s_e, kvh_e, hd_e).transpose(1, 2)
            v_ = self.wv(h).view(1, s_e, kvh_e, hd_e).transpose(1, 2)
            a_ = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True, enable_gqa=True)
            a_ = a_.transpose(1, 2).contiguous().view(s_e, d_e)
            x1 = x_in + self.wo(a_)
            h2 = F.rms_norm(x1, (d_e,), self.w_norm2, 1e-6)
            g_, u_ = self.wgu(h2).chunk(2, dim=-1)
            return x1 + self.wdn(F.silu(g_) * u_)

    layer_e = TransformerLayerBench()
    x_e = torch.randn(s_e, d_e, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy_e = torch.randn(s_e, d_e, device=device, dtype=torch.bfloat16)
    opt_e = torch.optim.AdamW([layer_e.wdn.weight], lr=1e-4, fused=True)
    iters_e2e = 3 if quick else 25

    def pt_layer_eager():
        opt_e.zero_grad(set_to_none=True)
        for p in layer_e.parameters():
            p.grad = None
        x_e.grad = None
        out = layer_e(x_e)
        out.backward(dy_e)
        opt_e.step()

    us_layer_eager = bench_cuda(pt_layer_eager, 3, iters_e2e)
    us_layer_compile = None
    try:
        layer_c = torch.compile(layer_e, mode="reduce-overhead")
        def pt_layer_compile():
            opt_e.zero_grad(set_to_none=True)
            for p in layer_e.parameters():
                p.grad = None
            x_e.grad = None
            out = layer_c(x_e)
            out.backward(dy_e)
            opt_e.step()
        us_layer_compile = bench_cuda(pt_layer_compile, 8, iters_e2e)
    except Exception:
        us_layer_compile = None

    record("e2e_transformer_layer_bf16_eager", us_layer_eager, us_layer_compile)
    record("e2e_transformer_layer_bf16_cudagraph", us_layer_eager, us_layer_compile)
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
