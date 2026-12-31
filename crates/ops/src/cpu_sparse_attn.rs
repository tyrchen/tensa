//! Pure-Rust zero-`unsafe` CPU reference kernels for [`crate::SharedSparseAttnOps`]
//! (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_core::{BackendError, Result};
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder};

use crate::sparse_attn::{SparseBlockGqaParams, SparsePoolBlockKeysParams, SparseScoreTopkParams};

#[inline(always)]
fn bf16_f32(v: bf16) -> f32 {
    f32::from_bits(u32::from(v.to_bits()) << 16)
}

#[inline(always)]
fn score_better(s_a: f32, i_a: i32, s_b: f32, i_b: i32) -> bool {
    if i_a < 0 {
        return false;
    }
    if i_b < 0 {
        return true;
    }
    s_a > s_b || (s_a == s_b && i_a < i_b)
}

fn checked_elems(kernel: &'static str, dims: &[usize]) -> Result<usize> {
    let mut acc = 1usize;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "element count overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

fn run_pool_block_keys_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    const K: &str = "cpu::pool_block_keys_bf16";
    let p: SparsePoolBlockKeysParams = args.bytes_as(2)?;
    let seq_len = p.seq_len as usize;
    let n_kv = p.n_kv_heads as usize;
    let hd = p.head_dim as usize;
    let bs = p.block_size as usize;
    let nb = p.num_blocks as usize;
    if seq_len == 0 || n_kv == 0 || hd == 0 || bs == 0 || nb == 0 {
        return Ok(());
    }
    let row_dim = checked_elems(K, &[n_kv, hd])?;
    let k_in = args.buffer_slice::<bf16>(0, checked_elems(K, &[seq_len, row_dim])?)?;
    let block_k_out = args.buffer_mut_slice::<bf16>(1, checked_elems(K, &[nb, row_dim])?)?;

    block_k_out
        .par_chunks_mut(row_dim)
        .enumerate()
        .for_each(|(b, out_row)| {
            let t_start = b.saturating_mul(bs);
            if t_start >= seq_len {
                return;
            }
            let t_end = t_start.saturating_add(bs).min(seq_len);
            let inv_count = 1.0_f32 / ((t_end - t_start) as f32);
            for (idx, dst) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for t in t_start..t_end {
                    acc += bf16_f32(k_in[t * row_dim + idx]);
                }
                *dst = bf16::from_f32(acc * inv_count);
            }
        });
    Ok(())
}

fn run_score_select_topk_blocks_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    const K: &str = "cpu::score_select_topk_blocks_bf16";
    let p: SparseScoreTopkParams = args.bytes_as(3)?;
    let q_len = p.q_len as usize;
    let n_q = p.n_q_heads as usize;
    let n_kv = p.n_kv_heads as usize;
    let hd = p.head_dim as usize;
    let bs = p.block_size as usize;
    let nb = p.num_blocks as usize;
    let top_k = p.top_k_blocks as usize;
    let start_pos = p.start_pos as usize;
    if q_len == 0 || n_q == 0 || n_kv == 0 || hd == 0 || bs == 0 || nb == 0 || top_k == 0 {
        return Ok(());
    }
    let gqa = n_q / n_kv;
    let q = args.buffer_slice::<bf16>(0, checked_elems(K, &[q_len, n_q, hd])?)?;
    let block_k = args.buffer_slice::<bf16>(1, checked_elems(K, &[nb, n_kv, hd])?)?;
    let out_indices = args.buffer_mut_slice::<i32>(2, checked_elems(K, &[q_len, top_k])?)?;

    out_indices
        .par_chunks_mut(top_k)
        .enumerate()
        .for_each(|(qi, out_row)| {
            let max_pos = start_pos.saturating_add(qi);
            let max_causal_blocks = (max_pos / bs).saturating_add(1);
            let num_valid = nb.min(max_causal_blocks);

            let mut top_s = vec![f32::NEG_INFINITY; top_k];
            let mut top_i = vec![-1_i32; top_k];

            for b in 0..num_valid {
                let mut score = 0.0_f32;
                for h in 0..n_q {
                    let hk = h / gqa;
                    let q_off = (qi * n_q + h) * hd;
                    let bk_off = (b * n_kv + hk) * hd;
                    let mut dot = 0.0_f32;
                    for d in 0..hd {
                        dot = bf16_f32(q[q_off + d]).mul_add(bf16_f32(block_k[bk_off + d]), dot);
                    }
                    if dot > 0.0 {
                        score += dot;
                    }
                }
                if score.is_nan() {
                    score = f32::NEG_INFINITY;
                }
                let cand_i = i32::try_from(b).unwrap_or(i32::MAX);
                if score_better(score, cand_i, top_s[top_k - 1], top_i[top_k - 1]) {
                    let mut pos = top_k - 1;
                    while pos > 0 && score_better(score, cand_i, top_s[pos - 1], top_i[pos - 1]) {
                        top_s[pos] = top_s[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        pos -= 1;
                    }
                    top_s[pos] = score;
                    top_i[pos] = cand_i;
                }
            }
            out_row.copy_from_slice(&top_i);
        });
    Ok(())
}

fn run_sparse_block_gqa_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    const K: &str = "cpu::sparse_block_gqa_bf16";
    let p: SparseBlockGqaParams = args.bytes_as(5)?;
    let q_len = p.q_len as usize;
    let kv_len = p.kv_len as usize;
    let start_pos = p.start_pos as usize;
    let n_q = p.n_q_heads as usize;
    let n_kv = p.n_kv_heads as usize;
    let hd = p.head_dim as usize;
    let bs = p.block_size as usize;
    let top_k = p.top_k_blocks as usize;
    let scale = p.scale;
    if q_len == 0 || kv_len == 0 || n_q == 0 || n_kv == 0 || hd == 0 || bs == 0 || top_k == 0 {
        return Ok(());
    }
    let gqa = n_q / n_kv;
    let q = args.buffer_slice::<bf16>(0, checked_elems(K, &[q_len, n_q, hd])?)?;
    let k = args.buffer_slice::<bf16>(1, checked_elems(K, &[kv_len, n_kv, hd])?)?;
    let v = args.buffer_slice::<bf16>(2, checked_elems(K, &[kv_len, n_kv, hd])?)?;
    let block_indices = args.buffer_slice::<i32>(3, checked_elems(K, &[q_len, top_k])?)?;
    let out = args.buffer_mut_slice::<bf16>(4, checked_elems(K, &[q_len, n_q, hd])?)?;

    out.par_chunks_mut(n_q * hd)
        .enumerate()
        .for_each(|(qi, out_q)| {
            let max_pos = start_pos.saturating_add(qi);
            let causal_limit = max_pos.saturating_add(1).min(kv_len);
            let idx_row = &block_indices[qi * top_k..(qi + 1) * top_k];
            let mut acc = vec![0.0_f32; hd];

            for h in 0..n_q {
                let kv_h = h / gqa;
                let q_off = (qi * n_q + h) * hd;
                let mut m_run = f32::NEG_INFINITY;
                let mut l_run = 0.0_f32;
                acc.fill(0.0);

                for &blk in idx_row {
                    if blk < 0 {
                        continue;
                    }
                    let t_start = (blk as usize).saturating_mul(bs);
                    if t_start >= causal_limit {
                        continue;
                    }
                    let t_end = t_start.saturating_add(bs).min(causal_limit);
                    for ki in t_start..t_end {
                        let kv_off = (ki * n_kv + kv_h) * hd;
                        let mut dot = 0.0_f32;
                        for d in 0..hd {
                            dot = bf16_f32(q[q_off + d]).mul_add(bf16_f32(k[kv_off + d]), dot);
                        }
                        let s = dot * scale;
                        let m_new = m_run.max(s);
                        let alpha = if m_run == f32::NEG_INFINITY {
                            0.0
                        } else {
                            (m_run - m_new).exp()
                        };
                        let w = (s - m_new).exp();
                        l_run = l_run * alpha + w;
                        for d in 0..hd {
                            acc[d] = w.mul_add(bf16_f32(v[kv_off + d]), acc[d] * alpha);
                        }
                        m_run = m_new;
                    }
                }

                let inv_l = if l_run > 0.0 { 1.0 / l_run } else { 0.0 };
                let dst = &mut out_q[h * hd..(h + 1) * hd];
                for d in 0..hd {
                    dst[d] = bf16::from_f32(acc[d] * inv_l);
                }
            }
        });
    Ok(())
}

/// Registers all CPU reference block-sparse attention kernels into `b`.
pub(crate) fn register_cpu_sparse_attn_kernels(b: &mut CpuLibraryBuilder) {
    b.register("pool_block_keys_bf16", run_pool_block_keys_bf16);
    b.register(
        "score_select_topk_blocks_bf16",
        run_score_select_topk_blocks_bf16,
    );
    b.register("sparse_block_gqa_bf16", run_sparse_block_gqa_bf16);
}
