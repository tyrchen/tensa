//! Numerical parity E2E tests for Phase 1 shared ops (`clade:RFC-175`, `clade:DES-598`,
//! `clade:PLAN-147`) across Metal and CUDA:
//! - `SharedMlaOps`: partial RoPE, compressed latent KV append, matrix-absorbed MLA attention
//!   (causal + bidirectional preview + Split-KV) vs full expanded reference, head-wise gate.
//! - `SharedDeltaAttnOps`: KDA causal conv/recurrence/gated RMSNorm, BiKDA reverse preview
//!   non-mutation, Self-Spec verify snapshot capture & atomic GPU commit.
//! - `SharedRopeShiftOps`: half-split & interleaved RoPE delta KV reindex vs fresh RoPE.
//! - `SharedAudioInferOps`: `snake_beta_f32` & streaming `causal_transconv1d_step_f32` vs batch.
#![forbid(unsafe_code)]
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use common::{
    Rng, SharedOpsLibrary, TestBackend, alloc_sentinel_bf16, alloc_sentinel_f32, f32_bytes,
    f32_to_bf16_bytes, max_abs_diff, read_bf16, read_f32, try_new_ctx,
};
use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    ActivationDType, AudioInferCausalTransConv1dParams, AudioInferSnakeBetaParams, KdaConvParams,
    KdaRecurrentParams, MlaRopeLayout, SharedAudioInferOps, SharedDeltaAttnOps, SharedMlaOps,
    SharedRopeShiftOps,
};

fn round_bf16(xs: &[f32]) -> Vec<f32> {
    xs.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
}

fn silu_f32(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn mla_absorbed_matches_expanded_causal_bidir_and_splitkv() {
    let Some(ctx) = try_new_ctx() else { return };
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("SharedOpsLibrary");
    let mla = SharedMlaOps::<TestBackend>::from_library(lib.library()).expect("SharedMlaOps");

    let mut rng = Rng::new(1001);
    let t = 6usize;
    let h = 8usize;
    let d_nope = 32usize;
    let d_rope = 32usize;
    let d_kv = 64usize;
    let d_v = 32usize;
    let theta = 6_000_000.0f32;
    let scale = 1.0f32 / ((d_nope + d_rope) as f32).sqrt();

    let q_nope = round_bf16(&rng.vec(t * h * d_nope, 0.5));
    let q_rope_raw = round_bf16(&rng.vec(t * h * d_rope, 0.5));
    let c_kv = round_bf16(&rng.vec(t * d_kv, 0.5));
    let k_rope_raw = round_bf16(&rng.vec(t * d_rope, 0.5));
    let w_uk = rng.vec(h * d_nope * d_kv, 0.2);
    let w_uv = rng.vec(h * d_kv * d_v, 0.2);
    let gate = round_bf16(&rng.vec(t * h, 1.0));

    let mut q_abs = vec![0.0f32; t * h * d_kv];
    for ti in 0..t {
        for hi in 0..h {
            for c in 0..d_kv {
                let mut acc = 0.0f32;
                for dn in 0..d_nope {
                    acc +=
                        q_nope[(ti * h + hi) * d_nope + dn] * w_uk[(hi * d_nope + dn) * d_kv + c];
                }
                q_abs[(ti * h + hi) * d_kv + c] = acc;
            }
        }
    }
    let q_abs_bf16 = round_bf16(&q_abs);

    let q_rope_in_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&q_rope_raw))
        .unwrap();
    let q_rope_out_b = alloc_sentinel_bf16(&*ctx, t * h * d_rope, 0.0);
    let k_rope_in_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&k_rope_raw))
        .unwrap();
    let k_rope_out_b = alloc_sentinel_bf16(&*ctx, t * d_rope, 0.0);
    let c_kv_b = ctx.buffer_from_slice(&f32_to_bf16_bytes(&c_kv)).unwrap();
    let kv_cache_b = alloc_sentinel_bf16(&*ctx, t * (d_kv + d_rope), 0.0);
    let q_abs_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&q_abs_bf16))
        .unwrap();
    let out_causal_b = alloc_sentinel_bf16(&*ctx, t * h * d_kv, 0.0);
    let out_bidir_b = alloc_sentinel_bf16(&*ctx, t * h * d_kv, 0.0);

    let mut batch = ctx.begin_batch().unwrap();
    mla.rope_bf16(
        &mut batch,
        q_rope_in_b.view(),
        q_rope_out_b.view(),
        t,
        h,
        d_rope,
        0,
        MlaRopeLayout::InterleavedToSplit,
        theta,
    )
    .unwrap();
    mla.rope_bf16(
        &mut batch,
        k_rope_in_b.view(),
        k_rope_out_b.view(),
        t,
        1,
        d_rope,
        0,
        MlaRopeLayout::InterleavedToSplit,
        theta,
    )
    .unwrap();
    batch.barrier().unwrap();
    mla.kv_append_bf16(
        &mut batch,
        c_kv_b.view(),
        k_rope_out_b.view(),
        kv_cache_b.view(),
        t,
        d_kv,
        d_rope,
        0,
        t,
    )
    .unwrap();
    batch.barrier().unwrap();
    mla.attn_absorbed_bf16(
        &mut batch,
        q_abs_b.view(),
        q_rope_out_b.view(),
        kv_cache_b.view(),
        out_causal_b.view(),
        t,
        t,
        0,
        h,
        d_kv,
        d_rope,
        scale,
        false,
    )
    .unwrap();
    mla.attn_absorbed_bf16(
        &mut batch,
        q_abs_b.view(),
        q_rope_out_b.view(),
        kv_cache_b.view(),
        out_bidir_b.view(),
        t,
        t,
        0,
        h,
        d_kv,
        d_rope,
        scale,
        true,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let rotate_ref = |x: &[f32], nh: usize| -> Vec<f32> {
        let half = d_rope / 2;
        let mut y = vec![0.0f32; t * nh * d_rope];
        for ti in 0..t {
            for hi in 0..nh {
                let base = (ti * nh + hi) * d_rope;
                for i in 0..half {
                    let freq = (theta as f64).powf(-((2 * i) as f64) / d_rope as f64);
                    let ph = (ti as f64) * freq;
                    let (c, s) = (ph.cos(), ph.sin());
                    let a = x[base + 2 * i] as f64;
                    let b = x[base + 2 * i + 1] as f64;
                    y[base + i] = (a * c - b * s) as f32;
                    y[base + half + i] = (b * c + a * s) as f32;
                }
            }
        }
        y
    };
    let q_rope_ref = rotate_ref(&q_rope_raw, h);
    let k_rope_ref = rotate_ref(&k_rope_raw, 1);

    let gpu_q_rope = read_bf16::<TestBackend>(&q_rope_out_b);
    assert!(
        max_abs_diff(&gpu_q_rope, &q_rope_ref) < 5e-3,
        "RoPE mismatch: {}",
        max_abs_diff(&gpu_q_rope, &q_rope_ref)
    );

    for (bidir, gpu_buf) in [(false, &out_causal_b), (true, &out_bidir_b)] {
        let gpu_latent = read_bf16::<TestBackend>(gpu_buf);
        let mut gpu_out = vec![0.0f32; t * h * d_v];
        let mut ref_out = vec![0.0f32; t * h * d_v];

        for qi in 0..t {
            let max_k = if bidir { t } else { qi + 1 };
            for hi in 0..h {
                for dv in 0..d_v {
                    let mut acc = 0.0f32;
                    for c in 0..d_kv {
                        acc +=
                            gpu_latent[(qi * h + hi) * d_kv + c] * w_uv[(hi * d_kv + c) * d_v + dv];
                    }
                    gpu_out[(qi * h + hi) * d_v + dv] = acc;
                }
                let mut scores = vec![0.0f64; max_k];
                let mut m = f64::NEG_INFINITY;
                for ki in 0..max_k {
                    let mut dot = 0.0f64;
                    for dn in 0..d_nope {
                        let mut k_nope = 0.0f64;
                        for c in 0..d_kv {
                            k_nope += (c_kv[ki * d_kv + c] as f64)
                                * (w_uk[(hi * d_nope + dn) * d_kv + c] as f64);
                        }
                        dot += (q_nope[(qi * h + hi) * d_nope + dn] as f64) * k_nope;
                    }
                    for dr in 0..d_rope {
                        dot += (q_rope_ref[(qi * h + hi) * d_rope + dr] as f64)
                            * (k_rope_ref[ki * d_rope + dr] as f64);
                    }
                    let sc = dot * (scale as f64);
                    scores[ki] = sc;
                    if sc > m {
                        m = sc;
                    }
                }
                let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for dv in 0..d_v {
                    let mut acc = 0.0f64;
                    for ki in 0..max_k {
                        let mut v_val = 0.0f64;
                        for c in 0..d_kv {
                            v_val += (c_kv[ki * d_kv + c] as f64)
                                * (w_uv[(hi * d_kv + c) * d_v + dv] as f64);
                        }
                        acc += (exps[ki] / sum_e) * v_val;
                    }
                    ref_out[(qi * h + hi) * d_v + dv] = acc as f32;
                }
            }
        }
        let diff = max_abs_diff(&gpu_out, &ref_out);
        assert!(
            diff < 2e-2,
            "MLA bidir={bidir} absorbed vs expanded diff={diff}"
        );
    }

    // Split-KV parity on last query token
    let last_q_abs_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&q_abs_bf16[(t - 1) * h * d_kv..]))
        .unwrap();
    let last_q_rope_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&gpu_q_rope[(t - 1) * h * d_rope..]))
        .unwrap();
    let splits = 3usize;
    let partial_o_b = alloc_sentinel_f32(&*ctx, h * splits * d_kv, 0.0);
    let partial_lse_b = alloc_sentinel_f32(&*ctx, h * splits, 0.0);
    let out_split_b = alloc_sentinel_bf16(&*ctx, h * d_kv, 0.0);

    let mut batch = ctx.begin_batch().unwrap();
    mla.decode_splitkv_bf16(
        &mut batch,
        last_q_abs_b.view(),
        last_q_rope_b.view(),
        kv_cache_b.view(),
        partial_o_b.view(),
        partial_lse_b.view(),
        out_split_b.view(),
        t,
        h,
        d_kv,
        d_rope,
        splits,
        scale,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let single_all = read_bf16::<TestBackend>(&out_causal_b);
    let single_last = &single_all[(t - 1) * h * d_kv..];
    let split_last = read_bf16::<TestBackend>(&out_split_b);
    assert!(max_abs_diff(single_last, &split_last) < 5e-3);

    // Head-wise sigmoid gate parity
    let gate_b = ctx.buffer_from_slice(&f32_to_bf16_bytes(&gate)).unwrap();
    let mut batch = ctx.begin_batch().unwrap();
    mla.head_gate_bf16(&mut batch, out_causal_b.view(), gate_b.view(), t, h, d_kv)
        .unwrap();
    batch.commit_and_wait().unwrap();
    let out_g_gpu = read_bf16::<TestBackend>(&out_causal_b);
    let mut out_g_ref = single_all;
    for ti in 0..t {
        for hi in 0..h {
            let s = sigmoid_f32(gate[ti * h + hi]);
            for d in 0..d_kv {
                out_g_ref[(ti * h + hi) * d_kv + d] *= s;
            }
        }
    }
    assert!(max_abs_diff(&out_g_gpu, &out_g_ref) < 5e-3);
}

#[test]
fn kda_causal_bikda_preview_and_verify_snapshot_commit_parity() {
    let Some(ctx) = try_new_ctx() else { return };
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("SharedOpsLibrary");
    let kda =
        SharedDeltaAttnOps::<TestBackend>::from_library(lib.library()).expect("SharedDeltaAttnOps");

    let mut rng = Rng::new(2002);
    let t = 6usize;
    let h = 4usize;
    let d = 64usize;
    let w = h * d;
    let k_sz = 4usize;
    let hist_len = k_sz - 1;

    let raw_qkv = round_bf16(&rng.vec(3 * t * w, 0.5));
    let init_hist = round_bf16(&rng.vec(3 * hist_len * w, 0.3));
    let conv_w = rng.vec(3 * w * k_sz, 0.25);
    let conv_right_w = rng.vec(3 * w * hist_len, 0.25);
    let f_logits = round_bf16(&rng.vec(t * h * d, 0.8));
    let b_logits = round_bf16(&rng.vec(t * h, 0.8));
    let a_log = rng.vec(h, 0.5);
    let dt_bias = rng.vec(h * d, 0.3);
    let init_state = rng.vec(h * d * d, 0.05);
    let g_proj = round_bf16(&rng.vec(t * h * d, 0.8));
    let norm_w = round_bf16(&rng.vec(d, 0.5));

    let raw_b = ctx.buffer_from_slice(&f32_to_bf16_bytes(&raw_qkv)).unwrap();
    let conv_w_b = ctx.buffer_from_slice(&f32_bytes(&conv_w)).unwrap();
    let conv_rw_b = ctx.buffer_from_slice(&f32_bytes(&conv_right_w)).unwrap();
    let f_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&f_logits))
        .unwrap();
    let b_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&b_logits))
        .unwrap();
    let a_b = ctx.buffer_from_slice(&f32_bytes(&a_log)).unwrap();
    let dt_b = ctx.buffer_from_slice(&f32_bytes(&dt_bias)).unwrap();
    let g_b = ctx.buffer_from_slice(&f32_to_bf16_bytes(&g_proj)).unwrap();
    let nw_b = ctx.buffer_from_slice(&f32_to_bf16_bytes(&norm_w)).unwrap();

    let q_b = alloc_sentinel_f32(&*ctx, t * w, 0.0);
    let k_b = alloc_sentinel_f32(&*ctx, t * w, 0.0);
    let v_b = alloc_sentinel_f32(&*ctx, t * w, 0.0);
    let out_b = alloc_sentinel_bf16(&*ctx, t * w, 0.0);
    let normed_b = alloc_sentinel_bf16(&*ctx, t * w, 0.0);
    let state_b = ctx.buffer_from_slice(&f32_bytes(&init_state)).unwrap();
    let hist_in_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&init_hist))
        .unwrap();
    let hist_out_b = alloc_sentinel_bf16(&*ctx, 3 * hist_len * w, 0.0);
    let state_snaps_b = alloc_sentinel_f32(&*ctx, t * h * d * d, 0.0);
    let hist_snaps_b = alloc_sentinel_bf16(&*ctx, t * 3 * hist_len * w, 0.0);

    // 1) BiKDA preview must NOT mutate state_b
    let mut batch = ctx.begin_batch().unwrap();
    kda.conv_qkv_bf16(
        &mut batch,
        raw_b.view(),
        hist_in_b.view(),
        conv_w_b.view(),
        conv_rw_b.view(),
        q_b.view(),
        k_b.view(),
        v_b.view(),
        hist_out_b.view(),
        hist_snaps_b.view(),
        KdaConvParams {
            num_tokens: t as u32,
            n_heads: h as u32,
            head_dim: d as u32,
            kernel_size: k_sz as u32,
            preview_bidir: 1,
            update_history: 0,
            save_snapshots: 0,
            eps: 1e-6,
        },
    )
    .unwrap();
    batch.barrier().unwrap();
    kda.recurrent_step_f32(
        &mut batch,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        f_b.view(),
        b_b.view(),
        a_b.view(),
        dt_b.view(),
        state_b.view(),
        out_b.view(),
        state_snaps_b.view(),
        KdaRecurrentParams {
            num_tokens: t as u32,
            n_heads: h as u32,
            head_dim: d as u32,
            preview_bidir: 1,
            update_state: 0,
            save_snapshots: 0,
            lower_bound: -5.0,
            pad0: 0,
        },
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    assert_eq!(
        read_f32::<TestBackend>(&state_b),
        init_state,
        "BiKDA preview mutated state"
    );
    let gpu_bidir_out = read_bf16::<TestBackend>(&out_b);

    let run_cpu_kda = |preview: bool| -> (Vec<f32>, Vec<f32>) {
        let mut q = vec![0.0f32; t * w];
        let mut k = vec![0.0f32; t * w];
        let mut v = vec![0.0f32; t * w];
        for stream in 0..3 {
            for ti in 0..t {
                for hi in 0..h {
                    let mut tmp = vec![0.0f32; d];
                    let mut sq = 0.0f32;
                    for (di, slot) in tmp.iter_mut().enumerate().take(d) {
                        let ch = hi * d + di;
                        let mut acc = 0.0f32;
                        for j in 0..k_sz {
                            let hpos = ti + j;
                            let x = if hpos < hist_len {
                                init_hist[(stream * hist_len + hpos) * w + ch]
                            } else {
                                raw_qkv[(stream * t + (hpos - hist_len)) * w + ch]
                            };
                            acc += x * conv_w[(stream * w + ch) * k_sz + j];
                        }
                        if preview {
                            for j in 0..hist_len {
                                let rt = ti + 1 + j;
                                if rt < t {
                                    acc += raw_qkv[(stream * t + rt) * w + ch]
                                        * conv_right_w[(stream * w + ch) * hist_len + j];
                                }
                            }
                        }
                        let qv = bf16::from_f32(silu_f32(acc)).to_f32();
                        *slot = qv;
                        sq += qv * qv;
                    }
                    let sc = match stream {
                        0 => (sq + 1e-6).sqrt().recip() / (d as f32).sqrt(),
                        1 => (sq + 1e-6).sqrt().recip(),
                        _ => 1.0,
                    };
                    let dst = match stream {
                        0 => &mut q,
                        1 => &mut k,
                        _ => &mut v,
                    };
                    for di in 0..d {
                        dst[(ti * h + hi) * d + di] = tmp[di] * sc;
                    }
                }
            }
        }

        let mut st = init_state.clone();
        let mut out = vec![0.0f32; t * w];
        let step_update = |st: &mut [f32], ti: usize, hi: usize| {
            let off = (ti * h + hi) * d;
            let beta = sigmoid_f32(b_logits[ti * h + hi]);
            let a_exp = a_log[hi].exp();
            for dk in 0..d {
                let fl = f_logits[off + dk] + dt_bias[hi * d + dk];
                let dec = (-5.0 * sigmoid_f32(a_exp * fl)).exp();
                for dv in 0..d {
                    st[(hi * d + dk) * d + dv] *= dec;
                }
            }
            for dv in 0..d {
                let mut pred = 0.0f32;
                for dk in 0..d {
                    pred += k[off + dk] * st[(hi * d + dk) * d + dv];
                }
                let delta = (v[off + dv] - pred) * beta;
                for dk in 0..d {
                    st[(hi * d + dk) * d + dv] += k[off + dk] * delta;
                }
            }
        };
        let step_read = |st: &[f32], ti: usize, hi: usize, dst: &mut [f32]| {
            let off = (ti * h + hi) * d;
            for dv in 0..d {
                let mut acc = 0.0f32;
                for dk in 0..d {
                    acc += q[off + dk] * st[(hi * d + dk) * d + dv];
                }
                dst[off + dv] += acc;
            }
        };

        for ti in 0..t {
            for hi in 0..h {
                step_update(&mut st, ti, hi);
                step_read(&st, ti, hi, &mut out);
            }
        }
        if preview {
            let mut rev = vec![0.0f32; h * d * d];
            for ti in (0..t).rev() {
                for hi in 0..h {
                    step_read(&rev, ti, hi, &mut out);
                    step_update(&mut rev, ti, hi);
                }
            }
        }
        (out, st)
    };

    let (ref_bidir, _) = run_cpu_kda(true);
    let diff_bidir = max_abs_diff(&gpu_bidir_out, &ref_bidir);
    assert!(diff_bidir < 5e-3, "BiKDA preview diff={diff_bidir}");

    // 2) Causal verify with snapshots + gated RMSNorm + atomic commit
    let mut batch = ctx.begin_batch().unwrap();
    kda.conv_qkv_bf16(
        &mut batch,
        raw_b.view(),
        hist_in_b.view(),
        conv_w_b.view(),
        conv_rw_b.view(),
        q_b.view(),
        k_b.view(),
        v_b.view(),
        hist_out_b.view(),
        hist_snaps_b.view(),
        KdaConvParams {
            num_tokens: t as u32,
            n_heads: h as u32,
            head_dim: d as u32,
            kernel_size: k_sz as u32,
            preview_bidir: 0,
            update_history: 1,
            save_snapshots: 1,
            eps: 1e-6,
        },
    )
    .unwrap();
    batch.barrier().unwrap();
    kda.recurrent_step_f32(
        &mut batch,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        f_b.view(),
        b_b.view(),
        a_b.view(),
        dt_b.view(),
        state_b.view(),
        out_b.view(),
        state_snaps_b.view(),
        KdaRecurrentParams {
            num_tokens: t as u32,
            n_heads: h as u32,
            head_dim: d as u32,
            preview_bidir: 0,
            update_state: 1,
            save_snapshots: 1,
            lower_bound: -5.0,
            pad0: 0,
        },
    )
    .unwrap();
    batch.barrier().unwrap();
    kda.gated_rmsnorm_bf16(
        &mut batch,
        out_b.view(),
        g_b.view(),
        nw_b.view(),
        normed_b.view(),
        t,
        h,
        d,
        1e-6,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let (ref_causal, ref_state) = run_cpu_kda(false);
    let gpu_causal_out = read_bf16::<TestBackend>(&out_b);
    let gpu_state = read_f32::<TestBackend>(&state_b);
    assert!(max_abs_diff(&gpu_causal_out, &ref_causal) < 5e-3);
    assert!(max_abs_diff(&gpu_state, &ref_state) < 1e-4);

    // Gated RMSNorm parity check
    let gpu_normed = read_bf16::<TestBackend>(&normed_b);
    let mut ref_normed = vec![0.0f32; t * w];
    for ti in 0..t {
        for hi in 0..h {
            let off = (ti * h + hi) * d;
            let mean_sq: f32 = gpu_causal_out[off..off + d]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                / (d as f32);
            let inv = (mean_sq + 1e-6).sqrt().recip();
            for di in 0..d {
                ref_normed[off + di] =
                    gpu_causal_out[off + di] * inv * sigmoid_f32(g_proj[off + di]) * norm_w[di];
            }
        }
    }
    assert!(max_abs_diff(&gpu_normed, &ref_normed) < 5e-3);

    // Atomic snapshot commit parity
    let committed_state_b = alloc_sentinel_f32(&*ctx, h * d * d, 0.0);
    let committed_hist_b = alloc_sentinel_bf16(&*ctx, 3 * hist_len * w, 0.0);
    let mut batch = ctx.begin_batch().unwrap();
    kda.commit_snapshot_f32(
        &mut batch,
        state_snaps_b.view(),
        hist_snaps_b.view(),
        committed_state_b.view(),
        committed_hist_b.view(),
        h * d * d,
        3 * hist_len * w,
        t - 1,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    assert_eq!(read_f32::<TestBackend>(&committed_state_b), gpu_state);
    assert_eq!(
        committed_hist_b.to_vec::<u8>().unwrap(),
        hist_out_b.to_vec::<u8>().unwrap()
    );
}

#[test]
fn rope_shift_kv_matches_recomputed_positions_half_and_interleaved() {
    let Some(ctx) = try_new_ctx() else { return };
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("SharedOpsLibrary");
    let shift =
        SharedRopeShiftOps::<TestBackend>::from_library(lib.library()).expect("SharedRopeShiftOps");

    let mut rng = Rng::new(3003);
    let count = 8usize;
    let n_kv = 4usize;
    let hd = 64usize;
    let old_start = 120usize;
    let delta = -48i32;
    let theta = 1_000_000.0f32;

    let raw_k = rng.vec(count * n_kv * hd, 0.8);
    let raw_v = round_bf16(&rng.vec(count * n_kv * hd, 0.8));

    let apply_rope = |x: &[f32], pos0: usize, interleaved: bool| -> Vec<f32> {
        let half = hd / 2;
        let mut y = vec![0.0f32; x.len()];
        for r in 0..count {
            let pos = (pos0 + r) as f64;
            for h in 0..n_kv {
                let base = (r * n_kv + h) * hd;
                for i in 0..half {
                    let freq = (theta as f64).powf(-((2 * i) as f64) / hd as f64);
                    let ang = pos * freq;
                    let (c, s) = (ang.cos(), ang.sin());
                    if interleaved {
                        let a = x[base + 2 * i] as f64;
                        let b = x[base + 2 * i + 1] as f64;
                        y[base + 2 * i] = (a * c - b * s) as f32;
                        y[base + 2 * i + 1] = (b * c + a * s) as f32;
                    } else {
                        let a = x[base + i] as f64;
                        let b = x[base + half + i] as f64;
                        y[base + i] = (a * c - b * s) as f32;
                        y[base + half + i] = (b * c + a * s) as f32;
                    }
                }
            }
        }
        y
    };

    for interleaved in [false, true] {
        let k_old = apply_rope(&raw_k, old_start, interleaved);
        let k_expected = apply_rope(&raw_k, (old_start as i32 + delta) as usize, interleaved);

        let k_src_b = ctx.buffer_from_slice(&f32_to_bf16_bytes(&k_old)).unwrap();
        let v_src_b = ctx.buffer_from_slice(&f32_to_bf16_bytes(&raw_v)).unwrap();
        let k_dst_b = alloc_sentinel_bf16(&*ctx, count * n_kv * hd, 0.0);
        let v_dst_b = alloc_sentinel_bf16(&*ctx, count * n_kv * hd, 0.0);

        let mut batch = ctx.begin_batch().unwrap();
        shift
            .shift_kv_bf16(
                &mut batch,
                k_src_b.view(),
                v_src_b.view(),
                k_dst_b.view(),
                v_dst_b.view(),
                count,
                n_kv,
                hd,
                0,
                0,
                delta,
                interleaved,
                theta,
            )
            .unwrap();
        batch.commit_and_wait().unwrap();

        let k_gpu = read_bf16::<TestBackend>(&k_dst_b);
        let v_gpu = read_bf16::<TestBackend>(&v_dst_b);
        assert_eq!(v_gpu, raw_v);
        let diff = max_abs_diff(&k_gpu, &k_expected);
        assert!(
            diff < 2e-2,
            "RoPE shift interleaved={interleaved} diff={diff}"
        );
    }
}

#[test]
fn audio_infer_snake_beta_and_streaming_causal_transconv1d_parity() {
    let Some(ctx) = try_new_ctx() else { return };
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("SharedOpsLibrary");
    let audio =
        SharedAudioInferOps::<TestBackend>::from_library(lib.library(), ActivationDType::Bf16)
            .expect("SharedAudioInferOps");

    let mut rng = Rng::new(4004);
    let ch = 16usize;
    let seq = 32usize;
    let x = rng.vec(ch * seq, 2.0);
    let alpha = rng.vec(ch, 0.5);
    let beta = rng.vec(ch, 0.5);

    let x_b = ctx.buffer_from_slice(&f32_bytes(&x)).unwrap();
    let a_b = ctx.buffer_from_slice(&f32_bytes(&alpha)).unwrap();
    let b_b = ctx.buffer_from_slice(&f32_bytes(&beta)).unwrap();
    let y_b = alloc_sentinel_f32(&*ctx, ch * seq, 0.0);

    let mut batch = ctx.begin_batch().unwrap();
    audio
        .snake_beta_f32(
            &mut batch,
            x_b.view(),
            a_b.view(),
            b_b.view(),
            y_b.view(),
            AudioInferSnakeBetaParams {
                channels: ch as u32,
                seq_len: seq as u32,
                log_scale: 1,
                pad0: 0,
            },
        )
        .unwrap();
    batch.commit_and_wait().unwrap();

    let y_gpu = read_f32::<TestBackend>(&y_b);
    let mut y_ref = vec![0.0f32; ch * seq];
    for c in 0..ch {
        let a = alpha[c].exp();
        let b = beta[c].exp();
        for t in 0..seq {
            let xv = x[c * seq + t];
            let s = (xv * a).sin();
            y_ref[c * seq + t] = xv + (s * s) / (b + 1e-9);
        }
    }
    assert!(max_abs_diff(&y_gpu, &y_ref) < 1e-5);

    // Streaming causal transposed conv1d vs full batch
    let c_in = 8usize;
    let c_out = 6usize;
    let stride = 4usize;
    let kernel_size = 8usize;
    let right_pad = kernel_size - stride;
    let total_t = 5usize;

    let x_full = rng.vec(c_in * total_t, 0.5);
    let w = rng.vec(c_in * c_out * kernel_size, 0.2);
    let bias = rng.vec(c_out, 0.1);

    let x_full_b = ctx.buffer_from_slice(&f32_bytes(&x_full)).unwrap();
    let w_b = ctx.buffer_from_slice(&f32_bytes(&w)).unwrap();
    let bias_b = ctx.buffer_from_slice(&f32_bytes(&bias)).unwrap();
    let zero_ov_b = alloc_sentinel_f32(&*ctx, c_out * right_pad, 0.0);
    let y_batch_b = alloc_sentinel_f32(&*ctx, c_out * total_t * stride, 0.0);
    let ov_batch_out_b = alloc_sentinel_f32(&*ctx, c_out * right_pad, 0.0);

    let mut batch = ctx.begin_batch().unwrap();
    audio
        .causal_transconv1d_step_f32(
            &mut batch,
            x_full_b.view(),
            w_b.view(),
            bias_b.view(),
            zero_ov_b.view(),
            y_batch_b.view(),
            ov_batch_out_b.view(),
            AudioInferCausalTransConv1dParams {
                c_in: c_in as u32,
                c_out: c_out as u32,
                t_in: total_t as u32,
                kernel_size: kernel_size as u32,
                stride: stride as u32,
                right_pad: right_pad as u32,
                has_bias: 1,
                pad0: 0,
            },
        )
        .unwrap();
    batch.commit_and_wait().unwrap();
    let y_batch = read_f32::<TestBackend>(&y_batch_b);

    let mut ov_buf = alloc_sentinel_f32(&*ctx, c_out * right_pad, 0.0);
    let mut ov_next = alloc_sentinel_f32(&*ctx, c_out * right_pad, 0.0);
    let y_step_b = alloc_sentinel_f32(&*ctx, c_out * stride, 0.0);
    let mut y_stream = vec![0.0f32; c_out * total_t * stride];

    for step in 0..total_t {
        let mut x_step = vec![0.0f32; c_in];
        for ic in 0..c_in {
            x_step[ic] = x_full[ic * total_t + step];
        }
        let x_step_b = ctx.buffer_from_slice(&f32_bytes(&x_step)).unwrap();
        let mut batch = ctx.begin_batch().unwrap();
        audio
            .causal_transconv1d_step_f32(
                &mut batch,
                x_step_b.view(),
                w_b.view(),
                bias_b.view(),
                ov_buf.view(),
                y_step_b.view(),
                ov_next.view(),
                AudioInferCausalTransConv1dParams {
                    c_in: c_in as u32,
                    c_out: c_out as u32,
                    t_in: 1,
                    kernel_size: kernel_size as u32,
                    stride: stride as u32,
                    right_pad: right_pad as u32,
                    has_bias: 1,
                    pad0: 0,
                },
            )
            .unwrap();
        batch.commit_and_wait().unwrap();
        std::mem::swap(&mut ov_buf, &mut ov_next);

        let chunk = read_f32::<TestBackend>(&y_step_b);
        for oc in 0..c_out {
            for s in 0..stride {
                y_stream[oc * (total_t * stride) + step * stride + s] = chunk[oc * stride + s];
            }
        }
    }

    let diff = max_abs_diff(&y_batch, &y_stream);
    assert!(diff < 1e-5, "streaming transconv1d vs batch diff={diff}");
}
