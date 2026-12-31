//! CPU dense and varlen (`cu_seqlens`) FlashAttention SDPA forward & backward kernels.
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_cpu::{
    CpuLibraryBuilder,
    simd::{axpy_f32, bf16_to_f32_slice, dot_f32, f32_to_bf16_slice},
};

use crate::train::{SdpaBwdParams, SdpaFwdParams};

fn sdpa_k_range(qi: usize, p: &SdpaBwdParams) -> (usize, usize) {
    let kv_len = p.kv_len as usize;
    match p.mask_mode {
        1 => (0, (qi + 1).min(kv_len)),
        2 => {
            let w = (p.split_or_window as usize).max(1);
            let start = (qi + 1).saturating_sub(w);
            (start, (qi + 1).min(kv_len))
        }
        3 => {
            let split = p.split_or_window as usize;
            let end = if split > 0 && qi < split {
                split.min(kv_len)
            } else {
                kv_len
            };
            (0, end)
        }
        _ => (0, kv_len),
    }
}

#[inline]
fn sdpa_q_range(kj: usize, p: &SdpaBwdParams) -> (usize, usize) {
    let q_len = p.q_len as usize;
    match p.mask_mode {
        1 => (kj.min(q_len), q_len),
        2 => {
            let w = (p.split_or_window as usize).max(1);
            (kj.min(q_len), (kj + w).min(q_len))
        }
        3 => {
            let split = p.split_or_window as usize;
            let start = if split > 0 && kj >= split {
                split.min(q_len)
            } else {
                0
            };
            (start, q_len)
        }
        _ => (0, q_len),
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn register_attention_kernels(b: &mut CpuLibraryBuilder) {
    // 7. SDPA causal forward & two-pass GQA backward
    b.register("sdpa_fwd_causal_bf16", |args| {
        let p: SdpaFwdParams = args.bytes_as(5)?;
        let (q_len, kv_len) = (p.q_len as usize, p.kv_len as usize);
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let q = args.buffer_slice::<bf16>(0, q_len * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, kv_len * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, kv_len * kv_heads * hd)?;
        let out = args.buffer_mut_slice::<bf16>(3, q_len * n_heads * hd)?;
        let lse = args.buffer_mut_slice::<f32>(4, q_len * n_heads)?;

        let mut k_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        out.par_chunks_mut(hd)
            .zip(lse.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (o_head, lse_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let k_limit = kv_len.min((p.q_pos_offset as usize) + qi + 1);
                let mut q_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[idx * hd..(idx + 1) * hd], &mut q_vec);
                let mut acc = vec![0.0_f32; hd];
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0_f32;
                for kj in 0..k_limit {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let score = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    let m_new = m_val.max(score);
                    let alpha = if l_val > 0.0 {
                        (m_val - m_new).exp()
                    } else {
                        0.0
                    };
                    let w = (score - m_new).exp();
                    l_val = l_val * alpha + w;
                    m_val = m_new;
                    if alpha != 1.0 {
                        for a in &mut acc {
                            *a *= alpha;
                        }
                    }
                    axpy_f32(w, &v_f32[kv_off..kv_off + hd], &mut acc);
                }
                let inv_l = if l_val > 0.0 { 1.0 / l_val } else { 0.0 };
                for d in 0..hd {
                    o_head[d] = bf16::from_f32(acc[d] * inv_l);
                }
                *lse_slot = if l_val > 0.0 {
                    m_val + l_val.max(1e-30).ln()
                } else {
                    0.0
                };
            });
        Ok(())
    });

    b.register("sdpa_bwd_dq_lse_bf16", |args| {
        let p: SdpaBwdParams = args.bytes_as(8)?;
        let (q_len, kv_len) = (p.q_len as usize, p.kv_len as usize);
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let q = args.buffer_slice::<bf16>(0, q_len * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, kv_len * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, kv_len * kv_heads * hd)?;
        let o = args.buffer_slice::<bf16>(3, q_len * n_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(4, q_len * n_heads * hd)?;
        let dq = args.buffer_mut_slice::<bf16>(5, q_len * n_heads * hd)?;
        let lse_out = args.buffer_mut_slice::<f32>(6, q_len * n_heads)?;
        let delta_out = args.buffer_mut_slice::<f32>(7, q_len * n_heads)?;

        let mut k_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        dq.par_chunks_mut(hd)
            .zip(lse_out.par_iter_mut())
            .zip(delta_out.par_iter_mut())
            .enumerate()
            .for_each(|(idx, ((dq_head, lse_slot), delta_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let base = idx * hd;
                let mut q_vec = vec![0.0_f32; hd];
                let mut o_vec = vec![0.0_f32; hd];
                let mut do_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[base..base + hd], &mut q_vec);
                bf16_to_f32_slice(&o[base..base + hd], &mut o_vec);
                bf16_to_f32_slice(&do_in[base..base + hd], &mut do_vec);

                let delta = dot_f32(&do_vec, &o_vec);
                let (k_start, k_end) = sdpa_k_range(qi, &p);
                let mut scores = Vec::with_capacity(k_end.saturating_sub(k_start));
                let mut m_max = f32::NEG_INFINITY;
                for kj in k_start..k_end {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let s = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    if s > m_max {
                        m_max = s;
                    }
                    scores.push(s);
                }
                let l_sum: f32 = scores.iter().map(|&s| (s - m_max).exp()).sum();
                let lse = if k_end > k_start {
                    m_max + l_sum.ln()
                } else {
                    0.0
                };
                *lse_slot = lse;
                *delta_slot = delta;

                let mut dq_acc = vec![0.0_f32; hd];
                for (offset, kj) in (k_start..k_end).enumerate() {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let prob = (scores[offset] - lse).exp();
                    let dp = dot_f32(&do_vec, &v_f32[kv_off..kv_off + hd]);
                    let ds = prob * (dp - delta) * p.scale;
                    axpy_f32(ds, &k_f32[kv_off..kv_off + hd], &mut dq_acc);
                }
                f32_to_bf16_slice(&dq_acc, dq_head);
            });
        Ok(())
    });

    b.register("sdpa_bwd_dkv_bf16", |args| {
        let p: SdpaBwdParams = args.bytes_as(8)?;
        let (q_len, kv_len) = (p.q_len as usize, p.kv_len as usize);
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let accumulate = p.accumulate_kv != 0;

        let q = args.buffer_slice::<bf16>(0, q_len * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, kv_len * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, kv_len * kv_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(3, q_len * n_heads * hd)?;
        let lse_in = args.buffer_slice::<f32>(4, q_len * n_heads)?;
        let delta_in = args.buffer_slice::<f32>(5, q_len * n_heads)?;
        let dk_f32 = args.buffer_mut_slice::<f32>(6, kv_len * kv_heads * hd)?;
        let dv_f32 = args.buffer_mut_slice::<f32>(7, kv_len * kv_heads * hd)?;

        let mut q_f32 = vec![0.0_f32; q_len * n_heads * hd];
        let mut do_f32 = vec![0.0_f32; q_len * n_heads * hd];
        bf16_to_f32_slice(q, &mut q_f32);
        bf16_to_f32_slice(do_in, &mut do_f32);

        dk_f32
            .par_chunks_mut(hd)
            .zip(dv_f32.par_chunks_mut(hd))
            .enumerate()
            .for_each(|(idx, (dk_slot, dv_slot))| {
                let kj = idx / kv_heads;
                let kvh = idx % kv_heads;
                let kv_off = idx * hd;
                let mut k_vec = vec![0.0_f32; hd];
                let mut v_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&k[kv_off..kv_off + hd], &mut k_vec);
                bf16_to_f32_slice(&v[kv_off..kv_off + hd], &mut v_vec);

                if !accumulate {
                    dk_slot.fill(0.0);
                    dv_slot.fill(0.0);
                }

                let (q_start, q_end) = sdpa_q_range(kj, &p);
                let h_start = kvh * gqa;
                let h_end = h_start + gqa;
                for qi in q_start..q_end {
                    for h in h_start..h_end {
                        let q_idx = qi * n_heads + h;
                        let q_off = q_idx * hd;
                        let q_slice = &q_f32[q_off..q_off + hd];
                        let do_slice = &do_f32[q_off..q_off + hd];
                        let score = dot_f32(q_slice, &k_vec) * p.scale;
                        let prob = (score - lse_in[q_idx]).exp();
                        let dp = dot_f32(do_slice, &v_vec);
                        let ds = prob * (dp - delta_in[q_idx]) * p.scale;
                        axpy_f32(prob, do_slice, dv_slot);
                        axpy_f32(ds, q_slice, dk_slot);
                    }
                }
            });
        Ok(())
    });

    // 7b. Varlen `cu_seqlens` causal SDPA forward & backward
    let find_bounds_cpu = |cu: &[u32], tok: usize, hi_bound: usize| -> (usize, usize) {
        let mut lo = 0_usize;
        let mut hi = hi_bound;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if (cu[mid] as usize) <= tok {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (cu[lo] as usize, cu[lo + 1] as usize)
    };

    b.register("sdpa_fwd_causal_varlen_bf16", move |args| {
        let p: crate::SdpaVarlenParams = args.bytes_as(6)?;
        let total = p.total_tokens as usize;
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let hi_bound = if p.num_seqs > 0 {
            p.num_seqs as usize
        } else {
            total
        };
        let q = args.buffer_slice::<bf16>(0, total * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, total * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, total * kv_heads * hd)?;
        let cu = args.buffer_slice::<u32>(3, hi_bound + 1)?;
        let out = args.buffer_mut_slice::<bf16>(4, total * n_heads * hd)?;
        let lse = args.buffer_mut_slice::<f32>(5, total * n_heads)?;

        let mut k_f32 = vec![0.0_f32; total * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; total * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        out.par_chunks_mut(hd)
            .zip(lse.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (o_head, lse_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let (k_start, _seg_end) = find_bounds_cpu(cu, qi, hi_bound);
                let k_end = qi + 1;
                let mut q_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[idx * hd..(idx + 1) * hd], &mut q_vec);
                let mut acc = vec![0.0_f32; hd];
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0_f32;
                for kj in k_start..k_end {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let score = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    let m_new = m_val.max(score);
                    let alpha = if l_val > 0.0 {
                        (m_val - m_new).exp()
                    } else {
                        0.0
                    };
                    let w = (score - m_new).exp();
                    l_val = l_val * alpha + w;
                    m_val = m_new;
                    if alpha != 1.0 {
                        for a in &mut acc {
                            *a *= alpha;
                        }
                    }
                    axpy_f32(w, &v_f32[kv_off..kv_off + hd], &mut acc);
                }
                let inv_l = if l_val > 0.0 { 1.0 / l_val } else { 0.0 };
                for d in 0..hd {
                    o_head[d] = bf16::from_f32(acc[d] * inv_l);
                }
                *lse_slot = if l_val > 0.0 {
                    m_val + l_val.max(1e-30).ln()
                } else {
                    0.0
                };
            });
        Ok(())
    });

    b.register("sdpa_bwd_dq_varlen_bf16", move |args| {
        let p: crate::SdpaVarlenParams = args.bytes_as(9)?;
        let total = p.total_tokens as usize;
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let hi_bound = if p.num_seqs > 0 {
            p.num_seqs as usize
        } else {
            total
        };
        let q = args.buffer_slice::<bf16>(0, total * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, total * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, total * kv_heads * hd)?;
        let o = args.buffer_slice::<bf16>(3, total * n_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(4, total * n_heads * hd)?;
        let cu = args.buffer_slice::<u32>(5, hi_bound + 1)?;
        let dq = args.buffer_mut_slice::<bf16>(6, total * n_heads * hd)?;
        let lse_out = args.buffer_mut_slice::<f32>(7, total * n_heads)?;
        let delta_out = args.buffer_mut_slice::<f32>(8, total * n_heads)?;

        let mut k_f32 = vec![0.0_f32; total * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; total * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        dq.par_chunks_mut(hd)
            .zip(lse_out.par_iter_mut())
            .zip(delta_out.par_iter_mut())
            .enumerate()
            .for_each(|(idx, ((dq_head, lse_slot), delta_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let (k_start, _seg_end) = find_bounds_cpu(cu, qi, hi_bound);
                let k_end = qi + 1;
                let base = idx * hd;
                let mut q_vec = vec![0.0_f32; hd];
                let mut o_vec = vec![0.0_f32; hd];
                let mut do_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[base..base + hd], &mut q_vec);
                bf16_to_f32_slice(&o[base..base + hd], &mut o_vec);
                bf16_to_f32_slice(&do_in[base..base + hd], &mut do_vec);

                let delta = dot_f32(&do_vec, &o_vec);
                let mut scores = Vec::with_capacity(k_end.saturating_sub(k_start));
                let mut m_max = f32::NEG_INFINITY;
                for kj in k_start..k_end {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let s = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    if s > m_max {
                        m_max = s;
                    }
                    scores.push(s);
                }
                let l_sum: f32 = scores.iter().map(|&s| (s - m_max).exp()).sum();
                let lse = if k_end > k_start {
                    m_max + l_sum.max(1e-30).ln()
                } else {
                    0.0
                };
                *lse_slot = lse;
                *delta_slot = delta;

                let mut dq_acc = vec![0.0_f32; hd];
                for (off, kj) in (k_start..k_end).enumerate() {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let prob = (scores[off] - lse).exp();
                    let dp = dot_f32(&do_vec, &v_f32[kv_off..kv_off + hd]);
                    let ds = prob * (dp - delta) * p.scale;
                    axpy_f32(ds, &k_f32[kv_off..kv_off + hd], &mut dq_acc);
                }
                for d in 0..hd {
                    dq_head[d] = bf16::from_f32(dq_acc[d]);
                }
            });
        Ok(())
    });

    b.register("sdpa_bwd_dkv_varlen_bf16", move |args| {
        let p: crate::SdpaVarlenParams = args.bytes_as(9)?;
        let total = p.total_tokens as usize;
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let hi_bound = if p.num_seqs > 0 {
            p.num_seqs as usize
        } else {
            total
        };
        let q = args.buffer_slice::<bf16>(0, total * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, total * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, total * kv_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(3, total * n_heads * hd)?;
        let lse_in = args.buffer_slice::<f32>(4, total * n_heads)?;
        let delta_in = args.buffer_slice::<f32>(5, total * n_heads)?;
        let cu = args.buffer_slice::<u32>(6, hi_bound + 1)?;
        let dk = args.buffer_mut_slice::<f32>(7, total * kv_heads * hd)?;
        let dv = args.buffer_mut_slice::<f32>(8, total * kv_heads * hd)?;

        let mut q_f32 = vec![0.0_f32; total * n_heads * hd];
        let mut do_f32 = vec![0.0_f32; total * n_heads * hd];
        bf16_to_f32_slice(q, &mut q_f32);
        bf16_to_f32_slice(do_in, &mut do_f32);

        dk.par_chunks_mut(hd)
            .zip(dv.par_chunks_mut(hd))
            .enumerate()
            .for_each(|(idx, (dk_head, dv_head))| {
                let kj = idx / kv_heads;
                let kvh = idx % kv_heads;
                let (_seg_start, q_end) = find_bounds_cpu(cu, kj, hi_bound);
                let q_start = kj;
                let mut k_vec = vec![0.0_f32; hd];
                let mut v_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&k[idx * hd..(idx + 1) * hd], &mut k_vec);
                bf16_to_f32_slice(&v[idx * hd..(idx + 1) * hd], &mut v_vec);
                let mut dk_acc = vec![0.0_f32; hd];
                let mut dv_acc = vec![0.0_f32; hd];
                for g in 0..gqa {
                    let h = kvh * gqa + g;
                    for qi in q_start..q_end {
                        let q_off = (qi * n_heads + h) * hd;
                        let stat_idx = qi * n_heads + h;
                        let score = dot_f32(&q_f32[q_off..q_off + hd], &k_vec) * p.scale;
                        let prob = (score - lse_in[stat_idx]).exp();
                        let dp = dot_f32(&do_f32[q_off..q_off + hd], &v_vec);
                        let ds = prob * (dp - delta_in[stat_idx]) * p.scale;
                        axpy_f32(ds, &q_f32[q_off..q_off + hd], &mut dk_acc);
                        axpy_f32(prob, &do_f32[q_off..q_off + hd], &mut dv_acc);
                    }
                }
                if p.accumulate_kv != 0 {
                    for d in 0..hd {
                        dk_head[d] += dk_acc[d];
                        dv_head[d] += dv_acc[d];
                    }
                } else {
                    dk_head.copy_from_slice(&dk_acc);
                    dv_head.copy_from_slice(&dv_acc);
                }
            });
        Ok(())
    });
}
