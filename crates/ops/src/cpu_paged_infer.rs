//! Pure-Rust zero-`unsafe` CPU reference kernels for [`crate::SharedPagedInferOps`]
//! (`clade:RFC-172`, `clade:DES-581`).
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_core::{Result, f8e4m3_to_f32, f32_to_f8e4m3};
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder};

use crate::paged_infer::{
    ArgmaxRowsParams, GatherRowsParams, GumbelMaxRowsParams, PAGED_SCATTER_SKIP_SLOT,
    PagedGqaDecodeParams, PagedKvScatterParams,
};

#[inline(always)]
fn bf16_f32(v: bf16) -> f32 {
    f32::from_bits(u32::from(v.to_bits()) << 16)
}

#[inline(always)]
fn apply_softcap(x: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        softcap * (x / softcap).tanh()
    } else {
        x
    }
}

#[inline(always)]
fn philox_u32(c0: u32, c1: u32, k0: u32, k1: u32) -> u32 {
    let (mut x0, mut x1, mut x2, mut x3) = (c0, c1, 0_u32, 0_u32);
    let (mut key0, mut key1) = (k0, k1);
    for _ in 0..10 {
        let p0 = u64::from(0xD251_1F53_u32) * u64::from(x0);
        let p1 = u64::from(0xCD9E_8D57_u32) * u64::from(x2);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        x0 = hi1 ^ x1 ^ key0;
        x1 = lo1;
        x2 = hi0 ^ x3 ^ key1;
        x3 = lo0;
        key0 = key0.wrapping_add(0x9E37_79B9_u32);
        key1 = key1.wrapping_add(0xBB67_AE85_u32);
    }
    x0
}

fn run_paged_kv_scatter_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: PagedKvScatterParams = args.bytes_as(5)?;
    let n_tok = p.num_tokens as usize;
    let n_kv = p.n_kv_heads as usize;
    let hd = p.head_dim as usize;
    let bs = p.block_size as usize;
    if n_tok == 0 || n_kv == 0 || hd == 0 || bs == 0 {
        return Ok(());
    }
    let k_src = args.buffer_slice::<bf16>(0, n_tok * n_kv * hd)?;
    let v_src = args.buffer_slice::<bf16>(1, n_tok * n_kv * hd)?;
    let slot_mapping = args.buffer_slice::<u32>(2, n_tok)?;
    let pool_elems = args.buffer_bytes(3)?.len() / 2;
    let k_pool = args.buffer_mut_slice::<bf16>(3, pool_elems)?;
    let v_pool = args.buffer_mut_slice::<bf16>(4, pool_elems)?;

    for (tok, &slot) in slot_mapping.iter().enumerate() {
        if slot == PAGED_SCATTER_SKIP_SLOT {
            continue;
        }
        let s = slot as usize;
        let blk = s / bs;
        let off = s % bs;
        for kvh in 0..n_kv {
            let src_base = (tok * n_kv + kvh) * hd;
            let dst_base = ((blk * n_kv + kvh) * bs + off) * hd;
            k_pool[dst_base..dst_base + hd].copy_from_slice(&k_src[src_base..src_base + hd]);
            v_pool[dst_base..dst_base + hd].copy_from_slice(&v_src[src_base..src_base + hd]);
        }
    }
    Ok(())
}

fn run_paged_kv_scatter_fp8(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: PagedKvScatterParams = args.bytes_as(7)?;
    let n_tok = p.num_tokens as usize;
    let n_kv = p.n_kv_heads as usize;
    let hd = p.head_dim as usize;
    let bs = p.block_size as usize;
    if n_tok == 0 || n_kv == 0 || hd == 0 || bs == 0 {
        return Ok(());
    }
    let k_src = args.buffer_slice::<bf16>(0, n_tok * n_kv * hd)?;
    let v_src = args.buffer_slice::<bf16>(1, n_tok * n_kv * hd)?;
    let slot_mapping = args.buffer_slice::<u32>(2, n_tok)?;
    let pool_bytes = args.buffer_bytes(3)?.len();
    let scale_elems = args.buffer_bytes(5)?.len() / 4;
    let k_pool = args.buffer_mut_slice::<u8>(3, pool_bytes)?;
    let v_pool = args.buffer_mut_slice::<u8>(4, pool_bytes)?;
    let k_scales = args.buffer_mut_slice::<f32>(5, scale_elems)?;
    let v_scales = args.buffer_mut_slice::<f32>(6, scale_elems)?;

    for (tok, &slot) in slot_mapping.iter().enumerate() {
        if slot == PAGED_SCATTER_SKIP_SLOT {
            continue;
        }
        let s = slot as usize;
        let blk = s / bs;
        let off = s % bs;
        for kvh in 0..n_kv {
            let src_base = (tok * n_kv + kvh) * hd;
            let scale_idx = (blk * n_kv + kvh) * bs + off;
            let dst_base = scale_idx * hd;

            let mut k_max = 0.0_f32;
            let mut v_max = 0.0_f32;
            for d in 0..hd {
                k_max = k_max.max(bf16_f32(k_src[src_base + d]).abs());
                v_max = v_max.max(bf16_f32(v_src[src_base + d]).abs());
            }
            let k_sc = (k_max / 448.0).max(1e-12);
            let v_sc = (v_max / 448.0).max(1e-12);
            let k_inv = 1.0 / k_sc;
            let v_inv = 1.0 / v_sc;
            k_scales[scale_idx] = k_sc;
            v_scales[scale_idx] = v_sc;
            for d in 0..hd {
                k_pool[dst_base + d] = f32_to_f8e4m3(bf16_f32(k_src[src_base + d]) * k_inv);
                v_pool[dst_base + d] = f32_to_f8e4m3(bf16_f32(v_src[src_base + d]) * v_inv);
            }
        }
    }
    Ok(())
}

fn run_paged_gqa_decode_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: PagedGqaDecodeParams = args.bytes_as(7)?;
    let nq = p.num_queries as usize;
    let nh = p.n_heads as usize;
    let nkv = p.n_kv_heads as usize;
    let hd = p.head_dim as usize;
    let max_blk = p.max_blocks_per_seq as usize;
    let bs = p.block_size as usize;
    if nq == 0 || nh == 0 {
        return Ok(());
    }
    let gqa = nh / nkv;
    let q = args.buffer_slice::<bf16>(0, nq * nh * hd)?;
    let pool_elems = args.buffer_bytes(1)?.len() / 2;
    let k_pool = args.buffer_slice::<bf16>(1, pool_elems)?;
    let v_pool = args.buffer_slice::<bf16>(2, pool_elems)?;
    let btab_elems = args.buffer_bytes(3)?.len() / 4;
    let block_tables = args.buffer_slice::<u32>(3, btab_elems)?;
    let query_seq_idx = args.buffer_slice::<u32>(4, nq)?;
    let query_kv_len = args.buffer_slice::<u32>(5, nq)?;
    let out = args.buffer_mut_slice::<bf16>(6, nq * nh * hd)?;

    out.par_chunks_mut(nh * hd)
        .enumerate()
        .for_each(|(qi, out_row)| {
            let kv_len = query_kv_len[qi] as usize;
            if kv_len == 0 {
                out_row.fill(bf16::ZERO);
                return;
            }
            let seq_idx = query_seq_idx[qi] as usize;
            let btab = &block_tables[seq_idx * max_blk..(seq_idx + 1) * max_blk];
            let mut acc = vec![0.0_f32; hd];
            for qh in 0..nh {
                let kvh = qh / gqa;
                let q_slice = &q[(qi * nh + qh) * hd..(qi * nh + qh + 1) * hd];
                acc.fill(0.0);
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0_f32;
                for t in 0..kv_len {
                    let phys_blk = btab[t / bs] as usize;
                    let off = t % bs;
                    let kv_base = ((phys_blk * nkv + kvh) * bs + off) * hd;
                    let mut dot = 0.0_f32;
                    for d in 0..hd {
                        dot = bf16_f32(q_slice[d]).mul_add(bf16_f32(k_pool[kv_base + d]), dot);
                    }
                    let score = dot * p.scale;
                    let m_new = m_val.max(score);
                    let alpha = if m_val.is_finite() {
                        (m_val - m_new).exp()
                    } else {
                        0.0
                    };
                    let beta = (score - m_new).exp();
                    l_val = l_val * alpha + beta;
                    m_val = m_new;
                    for d in 0..hd {
                        acc[d] = acc[d].mul_add(alpha, beta * bf16_f32(v_pool[kv_base + d]));
                    }
                }
                let inv_l = if l_val > 0.0 { 1.0 / l_val } else { 0.0 };
                let dst = &mut out_row[qh * hd..(qh + 1) * hd];
                for d in 0..hd {
                    dst[d] = bf16::from_f32(acc[d] * inv_l);
                }
            }
        });
    Ok(())
}

fn run_paged_gqa_decode_fp8(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: PagedGqaDecodeParams = args.bytes_as(9)?;
    let nq = p.num_queries as usize;
    let nh = p.n_heads as usize;
    let nkv = p.n_kv_heads as usize;
    let hd = p.head_dim as usize;
    let max_blk = p.max_blocks_per_seq as usize;
    let bs = p.block_size as usize;
    if nq == 0 || nh == 0 {
        return Ok(());
    }
    let gqa = nh / nkv;
    let q = args.buffer_slice::<bf16>(0, nq * nh * hd)?;
    let pool_bytes = args.buffer_bytes(1)?.len();
    let k_pool = args.buffer_slice::<u8>(1, pool_bytes)?;
    let v_pool = args.buffer_slice::<u8>(2, pool_bytes)?;
    let scale_elems = args.buffer_bytes(3)?.len() / 4;
    let k_scales = args.buffer_slice::<f32>(3, scale_elems)?;
    let v_scales = args.buffer_slice::<f32>(4, scale_elems)?;
    let btab_elems = args.buffer_bytes(5)?.len() / 4;
    let block_tables = args.buffer_slice::<u32>(5, btab_elems)?;
    let query_seq_idx = args.buffer_slice::<u32>(6, nq)?;
    let query_kv_len = args.buffer_slice::<u32>(7, nq)?;
    let out = args.buffer_mut_slice::<bf16>(8, nq * nh * hd)?;

    out.par_chunks_mut(nh * hd)
        .enumerate()
        .for_each(|(qi, out_row)| {
            let kv_len = query_kv_len[qi] as usize;
            if kv_len == 0 {
                out_row.fill(bf16::ZERO);
                return;
            }
            let seq_idx = query_seq_idx[qi] as usize;
            let btab = &block_tables[seq_idx * max_blk..(seq_idx + 1) * max_blk];
            let mut acc = vec![0.0_f32; hd];
            for qh in 0..nh {
                let kvh = qh / gqa;
                let q_slice = &q[(qi * nh + qh) * hd..(qi * nh + qh + 1) * hd];
                acc.fill(0.0);
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0_f32;
                for t in 0..kv_len {
                    let phys_blk = btab[t / bs] as usize;
                    let off = t % bs;
                    let scale_idx = (phys_blk * nkv + kvh) * bs + off;
                    let kv_base = scale_idx * hd;
                    let k_sc = k_scales[scale_idx];
                    let v_sc = v_scales[scale_idx];
                    let mut dot = 0.0_f32;
                    for d in 0..hd {
                        let kv = f8e4m3_to_f32(k_pool[kv_base + d]) * k_sc;
                        dot = bf16_f32(q_slice[d]).mul_add(kv, dot);
                    }
                    let score = dot * p.scale;
                    let m_new = m_val.max(score);
                    let alpha = if m_val.is_finite() {
                        (m_val - m_new).exp()
                    } else {
                        0.0
                    };
                    let beta = (score - m_new).exp();
                    l_val = l_val * alpha + beta;
                    m_val = m_new;
                    for d in 0..hd {
                        let vv = f8e4m3_to_f32(v_pool[kv_base + d]) * v_sc;
                        acc[d] = acc[d].mul_add(alpha, beta * vv);
                    }
                }
                let inv_l = if l_val > 0.0 { 1.0 / l_val } else { 0.0 };
                let dst = &mut out_row[qh * hd..(qh + 1) * hd];
                for d in 0..hd {
                    dst[d] = bf16::from_f32(acc[d] * inv_l);
                }
            }
        });
    Ok(())
}

fn run_gather_rows_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: GatherRowsParams = args.bytes_as(3)?;
    let out_rows = p.out_rows as usize;
    let cols = p.cols as usize;
    let total_rows = p.total_rows as usize;
    if out_rows == 0 || cols == 0 {
        return Ok(());
    }
    let src = args.buffer_slice::<bf16>(0, total_rows * cols)?;
    let row_indices = args.buffer_slice::<u32>(1, out_rows)?;
    let dst = args.buffer_mut_slice::<bf16>(2, out_rows * cols)?;
    for (r, &idx) in row_indices.iter().enumerate() {
        let sr = idx as usize;
        if sr < total_rows {
            dst[r * cols..(r + 1) * cols].copy_from_slice(&src[sr * cols..(sr + 1) * cols]);
        }
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn run_argmax_stage1_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: ArgmaxRowsParams = args.bytes_as(3)?;
    let rows = p.rows as usize;
    let vocab = p.vocab_size as usize;
    let nb = p.num_blocks as usize;
    if rows == 0 || vocab == 0 || nb == 0 {
        return Ok(());
    }
    let logits = args.buffer_slice::<bf16>(0, rows * vocab)?;
    let partial_vals = args.buffer_mut_slice::<f32>(1, rows * nb)?;
    let partial_idxs = args.buffer_mut_slice::<u32>(2, rows * nb)?;

    partial_vals
        .par_chunks_mut(nb)
        .zip(partial_idxs.par_chunks_mut(nb))
        .enumerate()
        .for_each(|(r, (pv, pi))| {
            let row = &logits[r * vocab..(r + 1) * vocab];
            for b in 0..nb {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = u32::MAX;
                let mut i = b;
                while i < vocab {
                    let v = apply_softcap(bf16_f32(row[i]), p.softcap);
                    let iu = i as u32;
                    if v > best_v || (v == best_v && iu < best_i) {
                        best_v = v;
                        best_i = iu;
                    }
                    i += nb;
                }
                pv[b] = best_v;
                pi[b] = best_i;
            }
        });
    Ok(())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn run_gumbel_max_stage1_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: GumbelMaxRowsParams = args.bytes_as(3)?;
    let rows = p.rows as usize;
    let vocab = p.vocab_size as usize;
    let nb = p.num_blocks as usize;
    if rows == 0 || vocab == 0 || nb == 0 {
        return Ok(());
    }
    let logits = args.buffer_slice::<bf16>(0, rows * vocab)?;
    let partial_vals = args.buffer_mut_slice::<f32>(1, rows * nb)?;
    let partial_idxs = args.buffer_mut_slice::<u32>(2, rows * nb)?;

    partial_vals
        .par_chunks_mut(nb)
        .zip(partial_idxs.par_chunks_mut(nb))
        .enumerate()
        .for_each(|(r, (pv, pi))| {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let ru = r as u32;
            let k0 = p.seed_lo ^ ru.wrapping_mul(0x9E37_79B1_u32);
            let k1 = p.seed_hi ^ p.step.wrapping_mul(0x85EB_CA77_u32);
            for b in 0..nb {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = u32::MAX;
                let mut i = b;
                while i < vocab {
                    let iu = i as u32;
                    let z = apply_softcap(bf16_f32(row[i]), p.softcap) * p.inv_temp;
                    let rnd = philox_u32(iu, ru ^ (p.step << 16), k0, k1);
                    let u = ((rnd >> 8) as f32 + 0.5) * 5.960_464_5e-8_f32;
                    let gumbel = -(-(u.max(1e-7).ln())).ln();
                    let v = z + gumbel;
                    if v > best_v || (v == best_v && iu < best_i) {
                        best_v = v;
                        best_i = iu;
                    }
                    i += nb;
                }
                pv[b] = best_v;
                pi[b] = best_i;
            }
        });
    Ok(())
}

fn run_argmax_stage2_f32(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: ArgmaxRowsParams = args.bytes_as(3)?;
    let rows = p.rows as usize;
    let nb = p.num_blocks as usize;
    if rows == 0 || nb == 0 {
        return Ok(());
    }
    let partial_vals = args.buffer_slice::<f32>(0, rows * nb)?;
    let partial_idxs = args.buffer_slice::<u32>(1, rows * nb)?;
    let out_ids = args.buffer_mut_slice::<u32>(2, rows)?;

    for (r, out_id) in out_ids.iter_mut().enumerate() {
        let base = r * nb;
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = u32::MAX;
        for b in 0..nb {
            let v = partial_vals[base + b];
            let idx = partial_idxs[base + b];
            if v > best_v || (v == best_v && idx < best_i) {
                best_v = v;
                best_i = idx;
            }
        }
        *out_id = if best_i == u32::MAX { 0 } else { best_i };
    }
    Ok(())
}

/// Registers all CPU reference paged-inference kernels into `b`.
pub(crate) fn register_cpu_paged_infer_kernels(b: &mut CpuLibraryBuilder) {
    b.register("paged_kv_scatter_bf16", run_paged_kv_scatter_bf16);
    b.register("paged_kv_scatter_fp8", run_paged_kv_scatter_fp8);
    b.register("paged_gqa_decode_bf16", run_paged_gqa_decode_bf16);
    b.register("paged_gqa_decode_fp8", run_paged_gqa_decode_fp8);
    b.register("paged_gather_rows_bf16", run_gather_rows_bf16);
    b.register("paged_argmax_rows_stage1_bf16", run_argmax_stage1_bf16);
    b.register(
        "paged_gumbel_max_rows_stage1_bf16",
        run_gumbel_max_stage1_bf16,
    );
    b.register("paged_argmax_rows_stage2_f32", run_argmax_stage2_f32);
}
