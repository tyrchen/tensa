//! Pure-Rust zero-`unsafe` CPU reference kernels for [`crate::SharedGgufOps`] (`Q8_0`, `Q4_0`,
//! `Q4_K`, `Q6_K`, `IQ4_XS` QMV/QMM/Embedding + 2D Block-FP8 GEMV/GEMM) (`clade:RFC-176`,
//! `clade:DES-602`).
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_core::{GgmlType, Result, dequantize_gguf_bytes_to_f32, f8e4m3_to_f32};
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder};

use crate::gguf_quant::{BlockFp8MatParams, GgufEmbedParams, GgufMatParams};

#[inline(always)]
fn bf16_f32(v: bf16) -> f32 {
    f32::from_bits(u32::from(v.to_bits()) << 16)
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

/// Registers all GGUF quantized and 2D Block-FP8 kernels on a [`CpuLibraryBuilder`].
pub(crate) fn register_cpu_gguf_kernels(b: &mut CpuLibraryBuilder) {
    let pairs: [(&str, &str, &str, GgmlType); 5] = [
        (
            "gguf_qmv_q8_0_bf16",
            "gguf_qmm_q8_0_bf16",
            "gguf_embed_q8_0_bf16",
            GgmlType::Q8_0,
        ),
        (
            "gguf_qmv_q4_0_bf16",
            "gguf_qmm_q4_0_bf16",
            "gguf_embed_q4_0_bf16",
            GgmlType::Q4_0,
        ),
        (
            "gguf_qmv_q4_k_bf16",
            "gguf_qmm_q4_k_bf16",
            "gguf_embed_q4_k_bf16",
            GgmlType::Q4K,
        ),
        (
            "gguf_qmv_q6_k_bf16",
            "gguf_qmm_q6_k_bf16",
            "gguf_embed_q6_k_bf16",
            GgmlType::Q6K,
        ),
        (
            "gguf_qmv_iq4_xs_bf16",
            "gguf_qmm_iq4_xs_bf16",
            "gguf_embed_iq4_xs_bf16",
            GgmlType::Iq4Xs,
        ),
    ];
    for (qmv, qmm, emb, ty) in pairs {
        b.register(qmv, move |args| run_gguf_mat_bf16(args, ty));
        b.register(qmm, move |args| run_gguf_mat_bf16(args, ty));
        b.register(emb, move |args| run_gguf_embed_bf16(args, ty));
    }
    b.register("block_fp8_gemv_bf16", run_block_fp8_mat_bf16);
    b.register("block_fp8_gemm_bf16", run_block_fp8_mat_bf16);
}
