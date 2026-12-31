//! Pure-Rust zero-`unsafe` CPU reference kernels for [`crate::SharedGgufOps`] and
//! [`crate::SharedGgufMoeOps`] (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`
//! QMV/QMM/Embedding/MoE + 2D Block-FP8 GEMV/GEMM) (`clade:RFC-176`, `clade:DES-602`).
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_core::{GgmlType, Result, dequantize_gguf_bytes_to_f32, f8e4m3_to_f32};
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder};

use crate::{
    gguf_moe::GgufMoeParams,
    gguf_quant::{BlockFp8MatParams, GgufEmbedParams, GgufMatParams},
};

#[inline(always)]
fn bf16_f32(v: bf16) -> f32 {
    f32::from_bits(u32::from(v.to_bits()) << 16)
}

#[inline(always)]
fn silu_f32(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

fn run_gguf_mat_bf16(args: &CpuDispatchArgs<'_>, ggml_type: GgmlType) -> Result<()> {
    let p: GgufMatParams = args.bytes_as(3)?;
    let m = p.m_dim as usize;
    let n = p.n_dim as usize;
    let k = p.k_dim as usize;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let bb = ggml_type.block_bytes().unwrap_or(0);
    let row_bytes = (p.blocks_per_row as usize) * bb;
    let a = args.buffer_slice::<bf16>(0, m * k)?;
    let w_raw = args.buffer_bytes(1)?;
    let out = args.buffer_mut_slice::<bf16>(2, m * n)?;

    let w_f32 = dequantize_gguf_bytes_to_f32(ggml_type, &w_raw[..n * row_bytes], n * k)?;
    let a_f32: Vec<f32> = a.iter().copied().map(bf16_f32).collect();

    out.par_chunks_mut(n)
        .enumerate()
        .for_each(|(row_m, dst_row)| {
            let a_row = &a_f32[row_m * k..(row_m + 1) * k];
            for (row_n, dst) in dst_row.iter_mut().enumerate() {
                let w_row = &w_f32[row_n * k..(row_n + 1) * k];
                let mut acc = 0.0_f32;
                for c in 0..k {
                    acc = w_row[c].mul_add(a_row[c], acc);
                }
                *dst = bf16::from_f32(acc);
            }
        });
    Ok(())
}

fn run_gguf_embed_bf16(args: &CpuDispatchArgs<'_>, ggml_type: GgmlType) -> Result<()> {
    let p: GgufEmbedParams = args.bytes_as(3)?;
    let num_tokens = p.num_tokens as usize;
    let vocab = p.vocab_size as usize;
    let hidden = p.hidden_dim as usize;
    if num_tokens == 0 || hidden == 0 {
        return Ok(());
    }
    let bb = ggml_type.block_bytes().unwrap_or(0);
    let row_bytes = (p.blocks_per_row as usize) * bb;
    let token_ids = args.buffer_slice::<u32>(0, num_tokens)?;
    let w_raw = args.buffer_bytes(1)?;
    let out = args.buffer_mut_slice::<bf16>(2, num_tokens * hidden)?;

    for (t, &tok) in token_ids.iter().enumerate() {
        let dst = &mut out[t * hidden..(t + 1) * hidden];
        if (tok as usize) >= vocab {
            dst.fill(bf16::from_f32(0.0));
            continue;
        }
        let off = (tok as usize) * row_bytes;
        let row_f32 =
            dequantize_gguf_bytes_to_f32(ggml_type, &w_raw[off..off + row_bytes], hidden)?;
        for (d, &v) in dst.iter_mut().zip(&row_f32) {
            *d = bf16::from_f32(v);
        }
    }
    Ok(())
}

fn run_gguf_moe_gate_up_bf16(args: &CpuDispatchArgs<'_>, ggml_type: GgmlType) -> Result<()> {
    let p: GgufMoeParams = args.bytes_as(5)?;
    let num_tokens = p.num_tokens as usize;
    let top_k = p.top_k as usize;
    let num_experts = p.num_experts as usize;
    let out_dim = p.out_dim as usize;
    let in_dim = p.in_dim as usize;
    if num_tokens == 0 || top_k == 0 || out_dim == 0 || in_dim == 0 {
        return Ok(());
    }
    let bb = ggml_type.block_bytes().unwrap_or(0);
    let exp_bytes = out_dim * (p.blocks_per_row as usize) * bb;
    let slots = num_tokens * top_k;
    let x = args.buffer_slice::<bf16>(0, num_tokens * in_dim)?;
    let expert_ids = args.buffer_slice::<u32>(1, slots)?;
    let wg_raw = args.buffer_bytes(2)?;
    let wu_raw = args.buffer_bytes(3)?;
    let out = args.buffer_mut_slice::<bf16>(4, slots * out_dim)?;
    let x_f32: Vec<f32> = x.iter().copied().map(bf16_f32).collect();

    for slot in 0..slots {
        let tok = slot / top_k;
        let e = expert_ids[slot] as usize;
        let dst = &mut out[slot * out_dim..(slot + 1) * out_dim];
        if e >= num_experts {
            dst.fill(bf16::from_f32(0.0));
            continue;
        }
        let off = e * exp_bytes;
        let wg = dequantize_gguf_bytes_to_f32(
            ggml_type,
            &wg_raw[off..off + exp_bytes],
            out_dim * in_dim,
        )?;
        let wu = dequantize_gguf_bytes_to_f32(
            ggml_type,
            &wu_raw[off..off + exp_bytes],
            out_dim * in_dim,
        )?;
        let a_row = &x_f32[tok * in_dim..(tok + 1) * in_dim];
        for (row, d) in dst.iter_mut().enumerate() {
            let mut g_acc = 0.0_f32;
            let mut u_acc = 0.0_f32;
            let g_row = &wg[row * in_dim..(row + 1) * in_dim];
            let u_row = &wu[row * in_dim..(row + 1) * in_dim];
            for c in 0..in_dim {
                g_acc = g_row[c].mul_add(a_row[c], g_acc);
                u_acc = u_row[c].mul_add(a_row[c], u_acc);
            }
            *d = bf16::from_f32(silu_f32(g_acc) * u_acc);
        }
    }
    Ok(())
}

fn run_gguf_moe_down_sum_bf16(args: &CpuDispatchArgs<'_>, ggml_type: GgmlType) -> Result<()> {
    let p: GgufMoeParams = args.bytes_as(5)?;
    let num_tokens = p.num_tokens as usize;
    let top_k = p.top_k as usize;
    let num_experts = p.num_experts as usize;
    let out_dim = p.out_dim as usize;
    let in_dim = p.in_dim as usize;
    if num_tokens == 0 || top_k == 0 || out_dim == 0 || in_dim == 0 {
        return Ok(());
    }
    let bb = ggml_type.block_bytes().unwrap_or(0);
    let exp_bytes = out_dim * (p.blocks_per_row as usize) * bb;
    let slots = num_tokens * top_k;
    let inter = args.buffer_slice::<bf16>(0, slots * in_dim)?;
    let expert_ids = args.buffer_slice::<u32>(1, slots)?;
    let expert_weights = args.buffer_slice::<f32>(2, slots)?;
    let wd_raw = args.buffer_bytes(3)?;
    let out = args.buffer_mut_slice::<bf16>(4, num_tokens * out_dim)?;
    let inter_f32: Vec<f32> = inter.iter().copied().map(bf16_f32).collect();

    for tok in 0..num_tokens {
        let mut accum = vec![0.0_f32; out_dim];
        for k in 0..top_k {
            let slot = tok * top_k + k;
            let e = expert_ids[slot] as usize;
            let wt = expert_weights[slot];
            if e >= num_experts || wt == 0.0 {
                continue;
            }
            let off = e * exp_bytes;
            let wd = dequantize_gguf_bytes_to_f32(
                ggml_type,
                &wd_raw[off..off + exp_bytes],
                out_dim * in_dim,
            )?;
            let a_row = &inter_f32[slot * in_dim..(slot + 1) * in_dim];
            for (row, acc_slot) in accum.iter_mut().enumerate() {
                let w_row = &wd[row * in_dim..(row + 1) * in_dim];
                let mut dot = 0.0_f32;
                for c in 0..in_dim {
                    dot = w_row[c].mul_add(a_row[c], dot);
                }
                *acc_slot = wt.mul_add(dot, *acc_slot);
            }
        }
        let dst = &mut out[tok * out_dim..(tok + 1) * out_dim];
        for (d, v) in dst.iter_mut().zip(accum) {
            *d = bf16::from_f32(v);
        }
    }
    Ok(())
}

fn run_block_fp8_mat_bf16(args: &CpuDispatchArgs<'_>) -> Result<()> {
    let p: BlockFp8MatParams = args.bytes_as(4)?;
    let m = p.m_dim as usize;
    let n = p.n_dim as usize;
    let k = p.k_dim as usize;
    let bn = p.block_n as usize;
    let bk = p.block_k as usize;
    let scale_cols = p.scale_cols as usize;
    if m == 0 || n == 0 || k == 0 || bn == 0 || bk == 0 {
        return Ok(());
    }
    let scale_rows = n.div_ceil(bn);
    let a = args.buffer_slice::<bf16>(0, m * k)?;
    let w_fp8 = args.buffer_slice::<u8>(1, n * k)?;
    let scale_inv = args.buffer_slice::<f32>(2, scale_rows * scale_cols)?;
    let out = args.buffer_mut_slice::<bf16>(3, m * n)?;
    let a_f32: Vec<f32> = a.iter().copied().map(bf16_f32).collect();

    out.par_chunks_mut(n)
        .enumerate()
        .for_each(|(row_m, dst_row)| {
            let a_row = &a_f32[row_m * k..(row_m + 1) * k];
            for (row_n, dst) in dst_row.iter_mut().enumerate() {
                let br = row_n / bn;
                let w_row = &w_fp8[row_n * k..(row_n + 1) * k];
                let mut acc = 0.0_f32;
                for bc in 0..scale_cols {
                    let c0 = bc * bk;
                    let c1 = (c0 + bk).min(k);
                    let mut tile = 0.0_f32;
                    for c in c0..c1 {
                        tile = f8e4m3_to_f32(w_row[c]).mul_add(a_row[c], tile);
                    }
                    acc = tile.mul_add(scale_inv[br * scale_cols + bc], acc);
                }
                *dst = bf16::from_f32(acc);
            }
        });
    Ok(())
}

/// Registers all GGUF quantized (dense, embedding, 3D MoE) and 2D Block-FP8 kernels.
pub(crate) fn register_cpu_gguf_kernels(b: &mut CpuLibraryBuilder) {
    let entries: [(&str, GgmlType); 8] = [
        ("q8_0", GgmlType::Q8_0),
        ("q4_0", GgmlType::Q4_0),
        ("q3_k", GgmlType::Q3K),
        ("q4_k", GgmlType::Q4K),
        ("q5_k", GgmlType::Q5K),
        ("q6_k", GgmlType::Q6K),
        ("iq4_nl", GgmlType::Iq4Nl),
        ("iq4_xs", GgmlType::Iq4Xs),
    ];
    for (tag, ty) in entries {
        b.register(format!("gguf_qmv_{tag}_bf16"), move |args| {
            run_gguf_mat_bf16(args, ty)
        });
        b.register(format!("gguf_qmm_{tag}_bf16"), move |args| {
            run_gguf_mat_bf16(args, ty)
        });
        b.register(format!("gguf_embed_{tag}_bf16"), move |args| {
            run_gguf_embed_bf16(args, ty)
        });
        b.register(format!("gguf_moe_gate_up_swiglu_{tag}_bf16"), move |args| {
            run_gguf_moe_gate_up_bf16(args, ty)
        });
        b.register(format!("gguf_moe_down_sum_{tag}_bf16"), move |args| {
            run_gguf_moe_down_sum_bf16(args, ty)
        });
    }
    b.register("block_fp8_gemv_bf16", run_block_fp8_mat_bf16);
    b.register("block_fp8_gemm_bf16", run_block_fp8_mat_bf16);
}
