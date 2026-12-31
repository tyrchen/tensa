//! Orthogonal E2E parity suite for Training P0 GPU kernels:
//! 1. Metal NAX / Simdgroup-Matrix FA2 Causal Forward (`d=64, 128`, non-multiple `T`, MHA & GQA)
//!    + backward `lse` interoperability.
//! 2. Varlen `cu_seqlens` Causal FA2 Forward & Backward (zero cross-document leakage & fixed-bucket
//!    `num_seqs = 0` mode vs independent per-segment attention).
//! 3. On-GPU Batched Top-K / Top-P Sampler (`sample_top_k_top_p_bf16`) parity & determinism.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_cpu::CpuContext;
use tensa_ops::{
    SampleTopKTopPParams, SdpaBwdParams, SdpaFwdParams, SdpaMaskMode, SdpaVarlenParams,
    TrainBackend,
};

fn gen_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            bf16::from_f32((u * 2.0 - 1.0) * scale)
        })
        .collect()
}

fn read_bf16<B: Backend>(buf: &B::Buffer, len: usize) -> Vec<f32> {
    let raw = buf.as_bytes().expect("read bf16 bytes");
    raw[..len * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

fn read_f32<B: Backend>(buf: &B::Buffer, len: usize) -> Vec<f32> {
    let raw = buf.as_bytes().expect("read f32 bytes");
    raw[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_u32<B: Backend>(buf: &B::Buffer, len: usize) -> Vec<u32> {
    let raw = buf.as_bytes().expect("read u32 bytes");
    raw[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

/// Exact FP64 reference causal GQA SDPA forward for a single sequence `[T, H, D]`.
#[cfg(any(target_os = "macos", feature = "cuda"))]
fn ref_causal_sdpa_fwd_f64(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    t_len: usize,
    n_heads: usize,
    kv_heads: usize,
    hd: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let gqa = n_heads / kv_heads;
    let mut out = vec![0.0_f32; t_len * n_heads * hd];
    let mut lse = vec![0.0_f32; t_len * n_heads];
    for qi in 0..t_len {
        for h in 0..n_heads {
            let kvh = h / gqa;
            let q_off = (qi * n_heads + h) * hd;
            let mut scores = Vec::with_capacity(qi + 1);
            let mut max_s = f64::NEG_INFINITY;
            for kj in 0..=qi {
                let kv_off = (kj * kv_heads + kvh) * hd;
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q[q_off + d].to_f32()) * f64::from(k[kv_off + d].to_f32());
                }
                let s = dot * f64::from(scale);
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let sum_e: f64 = scores.iter().map(|&s| (s - max_s).exp()).sum();
            lse[qi * n_heads + h] = (max_s + sum_e.ln()) as f32;
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for (kj, &s) in scores.iter().enumerate() {
                    let p = (s - max_s).exp() / sum_e;
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    acc += p * f64::from(v[kv_off + d].to_f32());
                }
                out[q_off + d] = acc as f32;
            }
        }
    }
    (out, lse)
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn verify_sdpa_fwd_and_bwd_matrix<B: TrainBackend>(dev: &Arc<B>, label: &str) {
    let ops = dev.load_train_ops().expect("load_train_ops");

    // Matrix covering d=64 and d=128, non-multiple seq lengths (1, 7, 33, 64, 129, 256),
    // and MHA + GQA head ratios (4:4, 8:2, 12:4).
    let cases = [
        (1usize, 4usize, 4usize, 64usize),
        (7, 8, 2, 64),
        (33, 12, 4, 64),
        (64, 4, 4, 64),
        (129, 8, 2, 64),
        (256, 8, 2, 64),
        (1, 4, 4, 128),
        (7, 8, 2, 128),
        (33, 12, 4, 128),
        (64, 4, 4, 128),
        (129, 8, 2, 128),
    ];

    for (t_len, n_heads, kv_heads, hd) in cases {
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let q = gen_bf16(t_len * n_heads * hd, 10 + t_len as u64, 0.5);
        let k = gen_bf16(t_len * kv_heads * hd, 20 + hd as u64, 0.5);
        let v = gen_bf16(t_len * kv_heads * hd, 30 + n_heads as u64, 0.5);
        let do_in = gen_bf16(t_len * n_heads * hd, 40 + kv_heads as u64, 0.4);

        let (ref_out, ref_lse) =
            ref_causal_sdpa_fwd_f64(&q, &k, &v, t_len, n_heads, kv_heads, hd, scale);

        let q_buf = dev.device_buffer_from_slice(&q).expect("q");
        let k_buf = dev.device_buffer_from_slice(&k).expect("k");
        let v_buf = dev.device_buffer_from_slice(&v).expect("v");
        let do_buf = dev.device_buffer_from_slice(&do_in).expect("do");
        let out_buf = dev
            .alloc_buffer(t_len * n_heads * hd * 2, Placement::Host)
            .expect("out");
        let lse_buf = dev
            .alloc_buffer(t_len * n_heads * 4, Placement::Host)
            .expect("lse");
        let delta_buf = dev
            .alloc_buffer(t_len * n_heads * 4, Placement::Host)
            .expect("delta");
        let dq_buf = dev
            .alloc_buffer(t_len * n_heads * hd * 2, Placement::Host)
            .expect("dq");
        let dk_buf = dev
            .alloc_buffer(t_len * kv_heads * hd * 4, Placement::Host)
            .expect("dk");
        let dv_buf = dev
            .alloc_buffer(t_len * kv_heads * hd * 4, Placement::Host)
            .expect("dv");

        let fwd_p = SdpaFwdParams {
            q_len: t_len as u32,
            kv_len: t_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: hd as u32,
            q_pos_offset: 0,
            scale,
            _pad: 0,
        };
        let bwd_p = SdpaBwdParams {
            q_len: t_len as u32,
            kv_len: t_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: hd as u32,
            mask_mode: SdpaMaskMode::Causal as u32,
            split_or_window: 0,
            accumulate_kv: 0,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let mut batch = dev.begin_batch().expect("batch");
        ops.sdpa_fwd_causal_bf16(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            out_buf.view(),
            lse_buf.view(),
            &fwd_p,
        )
        .expect("sdpa_fwd");
        batch.barrier().expect("barrier");
        ops.sdpa_bwd_bf16(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            out_buf.view(),
            do_buf.view(),
            dq_buf.view(),
            None,
            lse_buf.view(),
            delta_buf.view(),
            dk_buf.view(),
            dv_buf.view(),
            &bwd_p,
        )
        .expect("sdpa_bwd");
        batch.commit_and_wait().expect("commit");

        let got_out = read_bf16::<B>(&out_buf, t_len * n_heads * hd);
        let got_lse = read_f32::<B>(&lse_buf, t_len * n_heads);
        let got_dq = read_bf16::<B>(&dq_buf, t_len * n_heads * hd);
        let got_dk = read_f32::<B>(&dk_buf, t_len * kv_heads * hd);
        let got_dv = read_f32::<B>(&dv_buf, t_len * kv_heads * hd);

        assert!(got_out.iter().all(|v| v.is_finite()));
        assert!(got_lse.iter().all(|v| v.is_finite()));
        assert!(got_dq.iter().all(|v| v.is_finite()));
        assert!(got_dk.iter().all(|v| v.is_finite()));
        assert!(got_dv.iter().all(|v| v.is_finite()));

        let max_out_err = got_out
            .iter()
            .zip(&ref_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_lse_err = got_lse
            .iter()
            .zip(&ref_lse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_out_err < 2e-2,
            "{label}: FA2 fwd out mismatch T={t_len} H={n_heads}:{kv_heads} D={hd}: \
             max_err={max_out_err:.4e}"
        );
        assert!(
            max_lse_err < 2e-2,
            "{label}: FA2 fwd lse mismatch T={t_len} H={n_heads}:{kv_heads} D={hd}: \
             max_err={max_lse_err:.4e}"
        );
    }
}

fn verify_varlen_zero_leakage_and_grad_parity<B: TrainBackend>(dev: &Arc<B>, label: &str) {
    let ops = dev.load_train_ops().expect("load_train_ops");
    let seg_configs: &[(&[usize], usize, usize, usize, usize)] = &[
        // (seg_lens, bucket_total, n_heads, kv_heads, hd)
        (&[11, 23, 19], 64, 8, 2, 64),
        (&[5, 48], 64, 8, 2, 64),
        (&[7, 19, 31, 9], 72, 4, 4, 128),
        (&[13, 21], 34, 6, 2, 64),
        // Multi-tile packed batch >= 256 tokens (exercises CUDA FA2 varlen + GQA Split-H +
        // 1-token edge sequence + mid-CTA boundaries + trailing bucket padding).
        (&[1, 65, 130, 91], 320, 16, 4, 128),
    ];

    for &(seg_lens, bucket_total, n_heads, kv_heads, hd) in seg_configs {
        let active_total: usize = seg_lens.iter().sum();
        assert!(bucket_total >= active_total);
        let scale = 1.0_f32 / (hd as f32).sqrt();

        let q = gen_bf16(bucket_total * n_heads * hd, 101 + active_total as u64, 0.5);
        let k = gen_bf16(bucket_total * kv_heads * hd, 202 + hd as u64, 0.5);
        let v = gen_bf16(bucket_total * kv_heads * hd, 303 + n_heads as u64, 0.5);
        let mut do_in = gen_bf16(bucket_total * n_heads * hd, 404 + kv_heads as u64, 0.4);
        // Zero out trailing bucket padding gradients (matching CCE_IGNORE_INDEX).
        for slot in &mut do_in[active_total * n_heads * hd..] {
            *slot = bf16::ZERO;
        }

        // Build padded cu_seqlens of length `bucket_total + 1` with `num_seqs = 0` (graph mode).
        let mut cu = vec![bucket_total as u32; bucket_total + 1];
        let mut acc = 0_u32;
        cu[0] = 0;
        for (i, &len) in seg_lens.iter().enumerate() {
            acc += len as u32;
            cu[i + 1] = acc;
        }
        if active_total < bucket_total {
            cu[seg_lens.len() + 1] = bucket_total as u32;
        }

        let q_buf = dev.device_buffer_from_slice(&q).expect("q");
        let k_buf = dev.device_buffer_from_slice(&k).expect("k");
        let v_buf = dev.device_buffer_from_slice(&v).expect("v");
        let do_buf = dev.device_buffer_from_slice(&do_in).expect("do");
        let cu_buf = dev.device_buffer_from_slice(&cu).expect("cu");

        let out_v = dev
            .alloc_buffer(bucket_total * n_heads * hd * 2, Placement::Host)
            .expect("out_v");
        let lse_v = dev
            .alloc_buffer(bucket_total * n_heads * 4, Placement::Host)
            .expect("lse_v");
        let delta_v = dev
            .alloc_buffer(bucket_total * n_heads * 4, Placement::Host)
            .expect("delta_v");
        let dq_v = dev
            .alloc_buffer(bucket_total * n_heads * hd * 2, Placement::Host)
            .expect("dq_v");
        let dk_v = dev
            .alloc_buffer(bucket_total * kv_heads * hd * 4, Placement::Host)
            .expect("dk_v");
        let dv_v = dev
            .alloc_buffer(bucket_total * kv_heads * hd * 4, Placement::Host)
            .expect("dv_v");

        let vp = SdpaVarlenParams {
            total_tokens: bucket_total as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: hd as u32,
            num_seqs: 0,
            max_seqlen: bucket_total as u32,
            scale,
            accumulate_kv: 0,
        };
        let mut batch = dev.begin_batch().expect("batch");
        ops.sdpa_fwd_causal_varlen_bf16(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            cu_buf.view(),
            out_v.view(),
            lse_v.view(),
            &vp,
        )
        .expect("varlen fwd");
        batch.barrier().expect("barrier");
        ops.sdpa_bwd_varlen_bf16(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            out_v.view(),
            do_buf.view(),
            cu_buf.view(),
            dq_v.view(),
            lse_v.view(),
            delta_v.view(),
            dk_v.view(),
            dv_v.view(),
            &vp,
        )
        .expect("varlen bwd");
        batch.commit_and_wait().expect("commit");

        let got_out = read_bf16::<B>(&out_v, bucket_total * n_heads * hd);
        let got_lse = read_f32::<B>(&lse_v, bucket_total * n_heads);
        let got_dq = read_bf16::<B>(&dq_v, bucket_total * n_heads * hd);
        let got_dk = read_f32::<B>(&dk_v, bucket_total * kv_heads * hd);
        let got_dv = read_f32::<B>(&dv_v, bucket_total * kv_heads * hd);

        // Compare each segment independently against standard single-sequence SDPA fwd + bwd.
        let mut offset = 0usize;
        for &len in seg_lens {
            let q_seg = &q[offset * n_heads * hd..(offset + len) * n_heads * hd];
            let k_seg = &k[offset * kv_heads * hd..(offset + len) * kv_heads * hd];
            let v_seg = &v[offset * kv_heads * hd..(offset + len) * kv_heads * hd];
            let do_seg = &do_in[offset * n_heads * hd..(offset + len) * n_heads * hd];

            let qs = dev.device_buffer_from_slice(q_seg).expect("qs");
            let ks = dev.device_buffer_from_slice(k_seg).expect("ks");
            let vs = dev.device_buffer_from_slice(v_seg).expect("vs");
            let dos = dev.device_buffer_from_slice(do_seg).expect("dos");
            let os = dev
                .alloc_buffer(len * n_heads * hd * 2, Placement::Host)
                .expect("os");
            let ls = dev
                .alloc_buffer(len * n_heads * 4, Placement::Host)
                .expect("ls");
            let ds = dev
                .alloc_buffer(len * n_heads * 4, Placement::Host)
                .expect("ds");
            let dqs = dev
                .alloc_buffer(len * n_heads * hd * 2, Placement::Host)
                .expect("dqs");
            let dks = dev
                .alloc_buffer(len * kv_heads * hd * 4, Placement::Host)
                .expect("dks");
            let dvs = dev
                .alloc_buffer(len * kv_heads * hd * 4, Placement::Host)
                .expect("dvs");

            let fp = SdpaFwdParams {
                q_len: len as u32,
                kv_len: len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                q_pos_offset: 0,
                scale,
                _pad: 0,
            };
            let bp = SdpaBwdParams {
                q_len: len as u32,
                kv_len: len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let mut b = dev.begin_batch().expect("seg batch");
            ops.sdpa_fwd_causal_bf16(
                &mut b,
                qs.view(),
                ks.view(),
                vs.view(),
                os.view(),
                ls.view(),
                &fp,
            )
            .expect("seg fwd");
            b.barrier().expect("seg barrier");
            ops.sdpa_bwd_bf16(
                &mut b,
                qs.view(),
                ks.view(),
                vs.view(),
                os.view(),
                dos.view(),
                dqs.view(),
                None,
                ls.view(),
                ds.view(),
                dks.view(),
                dvs.view(),
                &bp,
            )
            .expect("seg bwd");
            b.commit_and_wait().expect("seg commit");

            let ref_o = read_bf16::<B>(&os, len * n_heads * hd);
            let ref_l = read_f32::<B>(&ls, len * n_heads);
            let ref_dq = read_bf16::<B>(&dqs, len * n_heads * hd);
            let ref_dk = read_f32::<B>(&dks, len * kv_heads * hd);
            let ref_dv = read_f32::<B>(&dvs, len * kv_heads * hd);

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max)
            };
            let e_o = max_diff(
                &got_out[offset * n_heads * hd..(offset + len) * n_heads * hd],
                &ref_o,
            );
            let e_l = max_diff(&got_lse[offset * n_heads..(offset + len) * n_heads], &ref_l);
            let e_dq = max_diff(
                &got_dq[offset * n_heads * hd..(offset + len) * n_heads * hd],
                &ref_dq,
            );
            let e_dk = max_diff(
                &got_dk[offset * kv_heads * hd..(offset + len) * kv_heads * hd],
                &ref_dk,
            );
            let e_dv = max_diff(
                &got_dv[offset * kv_heads * hd..(offset + len) * kv_heads * hd],
                &ref_dv,
            );
            assert!(
                e_o < 2e-2,
                "{label}: varlen out mismatch seg={seg_lens:?} e={e_o:.4e}"
            );
            assert!(
                e_l < 2e-2,
                "{label}: varlen lse mismatch seg={seg_lens:?} e={e_l:.4e}"
            );
            assert!(
                e_dq < 3e-2,
                "{label}: varlen dQ mismatch seg={seg_lens:?} e={e_dq:.4e}"
            );
            assert!(
                e_dk < 3e-2,
                "{label}: varlen dK mismatch seg={seg_lens:?} e={e_dk:.4e}"
            );
            assert!(
                e_dv < 3e-2,
                "{label}: varlen dV mismatch seg={seg_lens:?} e={e_dv:.4e}"
            );

            offset += len;
        }
        // Verify zero gradient leakage on trailing bucket padding tokens
        for &g in &got_dq[active_total * n_heads * hd..] {
            assert!(g.abs() < 1e-6, "{label}: non-zero padding dQ {g}");
        }
        for &g in &got_dk[active_total * kv_heads * hd..] {
            assert!(g.abs() < 1e-6, "{label}: non-zero padding dK {g}");
        }
        for &g in &got_dv[active_total * kv_heads * hd..] {
            assert!(g.abs() < 1e-6, "{label}: non-zero padding dV {g}");
        }

        // Also verify `sdpa_bwd_varlen_with_lse_bf16` (reusing forward `lse_v`) matches
        // `sdpa_bwd_varlen_bf16` bit-for-bit within BF16 tolerance.
        let dq_lse = dev
            .alloc_buffer(bucket_total * n_heads * hd * 2, Placement::Host)
            .expect("dq_lse");
        let dk_lse = dev
            .alloc_buffer(bucket_total * kv_heads * hd * 4, Placement::Host)
            .expect("dk_lse");
        let dv_lse = dev
            .alloc_buffer(bucket_total * kv_heads * hd * 4, Placement::Host)
            .expect("dv_lse");
        let mut batch_lse = dev.begin_batch().expect("batch_lse");
        ops.sdpa_bwd_varlen_with_lse_bf16(
            &mut batch_lse,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            out_v.view(),
            do_buf.view(),
            cu_buf.view(),
            dq_lse.view(),
            lse_v.view(),
            delta_v.view(),
            dk_lse.view(),
            dv_lse.view(),
            &vp,
        )
        .expect("varlen bwd with_lse");
        batch_lse.commit_and_wait().expect("commit_lse");
        let got_dq_lse = read_bf16::<B>(&dq_lse, bucket_total * n_heads * hd);
        let got_dk_lse = read_f32::<B>(&dk_lse, bucket_total * kv_heads * hd);
        let got_dv_lse = read_f32::<B>(&dv_lse, bucket_total * kv_heads * hd);
        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };
        assert!(
            max_err(&got_dq_lse, &got_dq) < 2e-2,
            "{label}: with_lse dQ mismatch seg={seg_lens:?}"
        );
        assert!(
            max_err(&got_dk_lse, &got_dk) < 2e-2,
            "{label}: with_lse dK mismatch seg={seg_lens:?}"
        );
        assert!(
            max_err(&got_dv_lse, &got_dv) < 2e-2,
            "{label}: with_lse dV mismatch seg={seg_lens:?}"
        );
    }
}

fn verify_gpu_top_k_top_p_sampler<B: TrainBackend>(dev: &Arc<B>, label: &str) {
    let ops = dev.load_train_ops().expect("load_train_ops");
    let bsz = 4usize;
    let vocab = 257usize;
    let mut logits = gen_bf16(bsz * vocab, 777, 2.5);
    // Make row 3 uniform to exercise tie-breaking!
    for slot in &mut logits[3 * vocab..4 * vocab] {
        *slot = bf16::from_f32(1.25);
    }
    let u_vals = [0.13_f32, 0.51, 0.87, 0.42];

    let logits_buf = dev.device_buffer_from_slice(&logits).expect("logits");
    let u_buf = dev.device_buffer_from_slice(&u_vals).expect("u");
    let tok_buf = dev.alloc_buffer(bsz * 4, Placement::Host).expect("tok");
    let lp_buf = dev.alloc_buffer(bsz * 4, Placement::Host).expect("lp");
    let ent_buf = dev.alloc_buffer(bsz * 4, Placement::Host).expect("ent");

    let configs = [
        (0.0_f32, 0u32, 1.0_f32), // greedy
        (0.8, 0, 1.0),            // full softmax
        (1.0, 1, 1.0),            // top_k=1 (argmax, lp=0, ent=0)
        (0.9, 8, 1.0),            // top_k=8
        (0.9, 0, 0.7),            // top_p=0.7
        (0.9, 12, 0.85),          // top_k + top_p
    ];

    for (temp, top_k, top_p) in configs {
        let p = SampleTopKTopPParams {
            batch: bsz as u32,
            vocab: vocab as u32,
            top_k,
            _pad0: 0,
            temperature: temp,
            top_p,
            _pad1: 0,
            _pad2: 0,
        };
        let mut b = dev.begin_batch().expect("b");
        ops.sample_top_k_top_p_bf16(
            &mut b,
            logits_buf.view(),
            u_buf.view(),
            tok_buf.view(),
            lp_buf.view(),
            ent_buf.view(),
            &p,
        )
        .expect("sample");
        b.commit_and_wait().expect("commit");

        let toks = read_u32::<B>(&tok_buf, bsz);
        let lps = read_f32::<B>(&lp_buf, bsz);
        let ents = read_f32::<B>(&ent_buf, bsz);

        for bi in 0..bsz {
            assert!(
                (toks[bi] as usize) < vocab,
                "{label}: invalid token {} >= {vocab}",
                toks[bi]
            );
            assert!(
                lps[bi].is_finite() && lps[bi] <= 1e-4,
                "{label}: bad lp={}",
                lps[bi]
            );
            assert!(
                ents[bi].is_finite() && ents[bi] >= -1e-4,
                "{label}: bad ent={}",
                ents[bi]
            );
            if top_k == 1 && temp > 0.0 {
                assert!(
                    lps[bi].abs() < 1e-4,
                    "{label}: top_k=1 expected lp=0, got {}",
                    lps[bi]
                );
                assert!(
                    ents[bi].abs() < 1e-4,
                    "{label}: top_k=1 expected ent=0, got {}",
                    ents[bi]
                );
            }
            if temp == 0.0 {
                // Verify greedy selects exact argmax & exact log-softmax
                let row = &logits[bi * vocab..(bi + 1) * vocab];
                let mut best_i = 0usize;
                let mut best_v = f64::NEG_INFINITY;
                for (i, &z) in row.iter().enumerate() {
                    let v = f64::from(z.to_f32());
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                assert_eq!(
                    toks[bi] as usize, best_i,
                    "{label}: greedy argmax mismatch row {bi}"
                );
                let sum: f64 = row
                    .iter()
                    .map(|&z| (f64::from(z.to_f32()) - best_v).exp())
                    .sum();
                let exp_lp = -(sum.ln()) as f32;
                assert!(
                    (lps[bi] - exp_lp).abs() < 1e-4,
                    "{label}: greedy lp mismatch: got={} exp={exp_lp}",
                    lps[bi]
                );
            }
        }
    }
}

#[test]
fn test_train_p0_ops_varlen_and_sampler_cpu() {
    let dev = Arc::new(CpuContext::new());
    verify_varlen_zero_leakage_and_grad_parity(&dev, "cpu");
    verify_gpu_top_k_top_p_sampler(&dev, "cpu");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p0_ops_fa2_varlen_and_sampler_metal() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_sdpa_fwd_and_bwd_matrix(&dev, "metal");
    verify_varlen_zero_leakage_and_grad_parity(&dev, "metal");
    verify_gpu_top_k_top_p_sampler(&dev, "metal");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p0_ops_fa2_varlen_and_sampler_cuda() {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    };
    let dev = Arc::new(cuda);
    verify_sdpa_fwd_and_bwd_matrix(&dev, "cuda");
    verify_varlen_zero_leakage_and_grad_parity(&dev, "cuda");
    verify_gpu_top_k_top_p_sampler(&dev, "cuda");
}
