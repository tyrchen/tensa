//! Pure-Rust zero-`unsafe` CPU reference kernels implementing the `tensa-ops` BF16, MLA,
//! SwiGLU-MoE, and Sigmoid-Bias Router kernel ABIs for [`tensa_cpu::CpuContext`]
//! (`clade:RFC-176`, `clade:DES-604`).
//!
//! Enables running the exact same generic [`crate::MlaLmModel<B>`] codepath on `CpuContext`
//! alongside Apple Metal and NVIDIA CUDA with bit-compatible math.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{BackendError, Result};
use tensa_cpu::{CpuDispatchArgs, CpuLibrary, CpuLibraryBuilder};
use tensa_ops::{
    MlaAttnParams, MlaBatchedHeadProjParams, MlaHeadGateParams, MlaKvAppendParams, MlaRopeParams,
    MlaSplit2dParams, MoeFusedRouterParams, MoeSigmoidRouterParams, SwiGluMoeParams,
};

#[inline]
fn bf16_to_f32(v: bf16) -> f32 {
    f32::from_bits(u32::from(v.to_bits()) << 16)
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= -80.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

/// Builds a [`CpuLibrary`] implementing all dense BF16, MLA, SwiGLU-MoE, and Sigmoid-Bias Router
/// kernels required by [`crate::MlaLmOps<tensa_cpu::CpuContext>`].
pub(crate) fn build_mla_cpu_library() -> CpuLibrary {
    let mut b = CpuLibrary::builder("tensa_mla_lm_cpu");
    register_bf16_kernels(&mut b);
    register_mla_kernels(&mut b);
    register_moe_kernels(&mut b);
    b.build()
}

fn run_bf16_matmul(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    out: &mut [bf16],
    m: usize,
    k: usize,
    n: usize,
) {
    for row_m in 0..m {
        let x_row = &x[row_m * k..(row_m + 1) * k];
        let y_row = &mut out[row_m * n..(row_m + 1) * n];
        for (row_n, dst) in y_row.iter_mut().enumerate() {
            let w_row = &w[row_n * k..(row_n + 1) * k];
            let mut acc = 0.0_f32;
            for c in 0..k {
                acc = bf16_to_f32(x_row[c]).mul_add(bf16_to_f32(w_row[c]), acc);
            }
            if let Some(bs) = bias {
                acc += bf16_to_f32(bs[row_n]);
            }
            *dst = bf16::from_f32(acc);
        }
    }
}

fn register_bf16_kernels(b: &mut CpuLibraryBuilder) {
    b.register("bf16_gemv", |args| {
        let k = args.bytes_as::<u32>(4)? as usize;
        let n = args.bytes_as::<u32>(5)? as usize;
        let has_bias = args.bytes_as::<u32>(6)? != 0;
        let x = args.buffer_slice::<bf16>(0, k)?.to_vec();
        let w = args.buffer_slice::<bf16>(1, n * k)?.to_vec();
        let bias = if has_bias {
            Some(args.buffer_slice::<bf16>(2, n)?.to_vec())
        } else {
            None
        };
        let out = args.buffer_mut_slice::<bf16>(3, n)?;
        run_bf16_matmul(&x, &w, bias.as_deref(), out, 1, k, n);
        Ok(())
    });

    let gemm_fn = |args: &CpuDispatchArgs<'_>| -> Result<()> {
        let m = args.bytes_as::<u32>(4)? as usize;
        let k = args.bytes_as::<u32>(5)? as usize;
        let n = args.bytes_as::<u32>(6)? as usize;
        let has_bias = args.bytes_as::<u32>(7)? != 0;
        let x = args.buffer_slice::<bf16>(0, m * k)?.to_vec();
        let w = args.buffer_slice::<bf16>(1, n * k)?.to_vec();
        let bias = if has_bias {
            Some(args.buffer_slice::<bf16>(2, n)?.to_vec())
        } else {
            None
        };
        let out = args.buffer_mut_slice::<bf16>(3, m * n)?;
        run_bf16_matmul(&x, &w, bias.as_deref(), out, m, k, n);
        Ok(())
    };
    b.register("bf16_gemv_smallm", gemm_fn);
    b.register("bf16_gemm", gemm_fn);

    b.register("embed_lookup_bf16", |args| {
        let seq_len = args.bytes_as::<u32>(3)? as usize;
        let d = args.bytes_as::<u32>(4)? as usize;
        let vocab = args.bytes_as::<u32>(5)? as usize;
        let scale = args.bytes_as::<f32>(6)?;
        let ids = args.buffer_slice::<u32>(0, seq_len)?.to_vec();
        let table = args.buffer_slice::<bf16>(1, vocab * d)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(2, seq_len * d)?;
        for (t, &tid) in ids.iter().enumerate() {
            let dst = &mut out[t * d..(t + 1) * d];
            if (tid as usize) < vocab {
                let src = &table[(tid as usize) * d..(tid as usize + 1) * d];
                if (scale - 1.0).abs() <= f32::EPSILON {
                    dst.copy_from_slice(src);
                } else {
                    for (o, &s) in dst.iter_mut().zip(src) {
                        *o = bf16::from_f32(bf16_to_f32(s) * scale);
                    }
                }
            } else {
                dst.fill(bf16::ZERO);
            }
        }
        Ok(())
    });

    b.register("rmsnorm_bf16", |args| {
        let rows = args.threadgroups().0;
        let d = args.bytes_as::<u32>(3)? as usize;
        let eps = args.bytes_as::<f32>(4)?;
        let x = args.buffer_slice::<bf16>(0, rows * d)?.to_vec();
        let w = args.buffer_slice::<bf16>(1, d)?.to_vec();
        let y = args.buffer_mut_slice::<bf16>(2, rows * d)?;
        let inv_d = 1.0_f32 / (d as f32);
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            let yr = &mut y[r * d..(r + 1) * d];
            let sq: f32 = xr
                .iter()
                .map(|&v| {
                    let f = bf16_to_f32(v);
                    f * f
                })
                .sum();
            let inv_rms = (sq * inv_d + eps).sqrt().recip();
            for j in 0..d {
                yr[j] = bf16::from_f32(bf16_to_f32(xr[j]) * inv_rms * bf16_to_f32(w[j]));
            }
        }
        Ok(())
    });

    b.register("add_rmsnorm_bf16", |args| {
        let rows = args.threadgroups().0;
        let scale = args.bytes_as::<f32>(5)?;
        let d = args.bytes_as::<u32>(6)? as usize;
        let eps = args.bytes_as::<f32>(7)?;
        let a = args.buffer_slice::<bf16>(0, rows * d)?.to_vec();
        let b_in = args.buffer_slice::<bf16>(1, rows * d)?.to_vec();
        let w = args.buffer_slice::<bf16>(2, d)?.to_vec();
        let mut res = vec![bf16::ZERO; rows * d];
        let mut norm = vec![bf16::ZERO; rows * d];
        let inv_d = 1.0_f32 / (d as f32);
        for r in 0..rows {
            let off = r * d;
            let mut sq = 0.0_f32;
            let mut tmp = vec![0.0_f32; d];
            for j in 0..d {
                let v = scale.mul_add(bf16_to_f32(b_in[off + j]), bf16_to_f32(a[off + j]));
                let bf = bf16::from_f32(v);
                res[off + j] = bf;
                let vf = bf16_to_f32(bf);
                tmp[j] = vf;
                sq = vf.mul_add(vf, sq);
            }
            let inv_rms = (sq * inv_d + eps).sqrt().recip();
            for j in 0..d {
                norm[off + j] = bf16::from_f32(tmp[j] * inv_rms * bf16_to_f32(w[j]));
            }
        }
        args.buffer_mut_slice::<bf16>(3, rows * d)?
            .copy_from_slice(&res);
        args.buffer_mut_slice::<bf16>(4, rows * d)?
            .copy_from_slice(&norm);
        Ok(())
    });

    b.register("swiglu_bf16", |args| {
        let count = args.bytes_as::<u32>(3)? as usize;
        let g = args.buffer_slice::<bf16>(0, count)?.to_vec();
        let u = args.buffer_slice::<bf16>(1, count)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(2, count)?;
        for i in 0..count {
            out[i] = bf16::from_f32(silu_f32(bf16_to_f32(g[i])) * bf16_to_f32(u[i]));
        }
        Ok(())
    });

    b.register("swiglu_split_bf16", |args| {
        let rows = args.bytes_as::<u32>(2)? as usize;
        let inter = args.bytes_as::<u32>(3)? as usize;
        let gu = args.buffer_slice::<bf16>(0, rows * inter * 2)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(1, rows * inter)?;
        for r in 0..rows {
            let g_off = r * 2 * inter;
            let u_off = g_off + inter;
            for c in 0..inter {
                out[r * inter + c] = bf16::from_f32(
                    silu_f32(bf16_to_f32(gu[g_off + c])) * bf16_to_f32(gu[u_off + c]),
                );
            }
        }
        Ok(())
    });

    b.register("silu_bf16", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let x = args.buffer_slice::<bf16>(0, count)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(1, count)?;
        for i in 0..count {
            out[i] = bf16::from_f32(silu_f32(bf16_to_f32(x[i])));
        }
        Ok(())
    });

    b.register("add_scaled_bf16", |args| {
        let scale = args.bytes_as::<f32>(3)?;
        let count = args.bytes_as::<u32>(4)? as usize;
        let a = args.buffer_slice::<bf16>(0, count)?.to_vec();
        let b_in = args.buffer_slice::<bf16>(1, count)?.to_vec();
        let dst = args.buffer_mut_slice::<bf16>(2, count)?;
        for i in 0..count {
            dst[i] = bf16::from_f32(scale.mul_add(bf16_to_f32(b_in[i]), bf16_to_f32(a[i])));
        }
        Ok(())
    });

    b.register("f32_to_bf16", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let src = args.buffer_slice::<f32>(0, count)?.to_vec();
        let dst = args.buffer_mut_slice::<bf16>(1, count)?;
        for i in 0..count {
            dst[i] = bf16::from_f32(src[i]);
        }
        Ok(())
    });

    b.register("bf16_to_f32", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let src = args.buffer_slice::<bf16>(0, count)?.to_vec();
        let dst = args.buffer_mut_slice::<f32>(1, count)?;
        for i in 0..count {
            dst[i] = bf16_to_f32(src[i]);
        }
        Ok(())
    });
}

fn run_mla_rope(x_in: &[bf16], x_out: &mut [bf16], p: MlaRopeParams, start_pos: usize) {
    let t_len = p.num_tokens as usize;
    let n_heads = p.n_heads as usize;
    let d = p.rope_dim as usize;
    let half_d = d / 2;
    for t in 0..t_len {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * d;
            for i in 0..half_d {
                let freq = p.rope_theta.powf(-((2 * i) as f32) / (d as f32));
                let phase = pos * freq;
                let (s, c) = phase.sin_cos();
                let (a, b_val) = if p.layout_mode == 2 {
                    (
                        bf16_to_f32(x_in[base + i]),
                        bf16_to_f32(x_in[base + half_d + i]),
                    )
                } else {
                    (
                        bf16_to_f32(x_in[base + 2 * i]),
                        bf16_to_f32(x_in[base + 2 * i + 1]),
                    )
                };
                let ra = a * c - b_val * s;
                let rb = b_val * c + a * s;
                if p.layout_mode == 1 {
                    x_out[base + 2 * i] = bf16::from_f32(ra);
                    x_out[base + 2 * i + 1] = bf16::from_f32(rb);
                } else {
                    x_out[base + i] = bf16::from_f32(ra);
                    x_out[base + half_d + i] = bf16::from_f32(rb);
                }
            }
        }
    }
}

fn register_mla_kernels(b: &mut CpuLibraryBuilder) {
    b.register("mla_rope_bf16", |args| {
        let p: MlaRopeParams = args.bytes_as(2)?;
        let n = (p.num_tokens as usize) * (p.n_heads as usize) * (p.rope_dim as usize);
        let x_in = args.buffer_slice::<bf16>(0, n)?.to_vec();
        let x_out = args.buffer_mut_slice::<bf16>(1, n)?;
        run_mla_rope(&x_in, x_out, p, p.start_pos as usize);
        Ok(())
    });

    b.register("mla_rope_devpos_bf16", |args| {
        let p: MlaRopeParams = args.bytes_as(3)?;
        let start_pos = args.buffer_slice::<u32>(2, 1)?[0] as usize;
        let n = (p.num_tokens as usize) * (p.n_heads as usize) * (p.rope_dim as usize);
        let x_in = args.buffer_slice::<bf16>(0, n)?.to_vec();
        let x_out = args.buffer_mut_slice::<bf16>(1, n)?;
        run_mla_rope(&x_in, x_out, p, start_pos);
        Ok(())
    });

    b.register("mla_kv_append_bf16", |args| {
        let p: MlaKvAppendParams = args.bytes_as(3)?;
        let t_len = p.num_tokens as usize;
        let dk = p.kv_lora_rank as usize;
        let dr = p.rope_dim as usize;
        let stride = dk + dr;
        let cap = p.capacity as usize;
        let start_pos = p.start_pos as usize;
        let c_kv = args.buffer_slice::<bf16>(0, t_len * dk)?.to_vec();
        let k_rope = args.buffer_slice::<bf16>(1, t_len * dr)?.to_vec();
        let kv_cache = args.buffer_mut_slice::<bf16>(2, cap * stride)?;
        for t in 0..t_len {
            let pos = start_pos + t;
            if pos >= cap {
                continue;
            }
            let dst = &mut kv_cache[pos * stride..(pos + 1) * stride];
            dst[..dk].copy_from_slice(&c_kv[t * dk..(t + 1) * dk]);
            dst[dk..stride].copy_from_slice(&k_rope[t * dr..(t + 1) * dr]);
        }
        Ok(())
    });

    b.register("mla_kv_append_devpos_bf16", |args| {
        let p: MlaKvAppendParams = args.bytes_as(4)?;
        let start_pos = args.buffer_slice::<u32>(3, 1)?[0] as usize;
        let t_len = p.num_tokens as usize;
        let dk = p.kv_lora_rank as usize;
        let dr = p.rope_dim as usize;
        let stride = dk + dr;
        let cap = p.capacity as usize;
        let c_kv = args.buffer_slice::<bf16>(0, t_len * dk)?.to_vec();
        let k_rope = args.buffer_slice::<bf16>(1, t_len * dr)?.to_vec();
        let kv_cache = args.buffer_mut_slice::<bf16>(2, cap * stride)?;
        for t in 0..t_len {
            let pos = start_pos + t;
            if pos >= cap {
                continue;
            }
            let dst = &mut kv_cache[pos * stride..(pos + 1) * stride];
            dst[..dk].copy_from_slice(&c_kv[t * dk..(t + 1) * dk]);
            dst[dk..stride].copy_from_slice(&k_rope[t * dr..(t + 1) * dr]);
        }
        Ok(())
    });

    b.register("mla_attn_absorbed_bf16", |args| {
        let p: MlaAttnParams = args.bytes_as(4)?;
        let q_len = p.q_len as usize;
        let kv_len = p.kv_len as usize;
        let start_pos = p.start_pos as usize;
        let h_cnt = p.n_heads as usize;
        let dk = p.kv_lora_rank as usize;
        let dr = p.rope_dim as usize;
        let stride = dk + dr;
        let q_abs = args.buffer_slice::<bf16>(0, q_len * h_cnt * dk)?.to_vec();
        let q_rope = args.buffer_slice::<bf16>(1, q_len * h_cnt * dr)?.to_vec();
        let kv = args.buffer_slice::<bf16>(2, kv_len * stride)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(3, q_len * h_cnt * dk)?;

        for qi in 0..q_len {
            let max_k = if p.preview_bidir != 0 {
                kv_len
            } else {
                (start_pos + qi + 1).min(kv_len)
            };
            for h in 0..h_cnt {
                let qk_off = (qi * h_cnt + h) * dk;
                let qr_off = (qi * h_cnt + h) * dr;
                let mut scores = vec![0.0_f32; max_k];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, score_slot) in scores.iter_mut().enumerate().take(max_k) {
                    let row = &kv[ki * stride..(ki + 1) * stride];
                    let mut dot = 0.0_f32;
                    for d in 0..dk {
                        dot = bf16_to_f32(q_abs[qk_off + d]).mul_add(bf16_to_f32(row[d]), dot);
                    }
                    for d in 0..dr {
                        dot =
                            bf16_to_f32(q_rope[qr_off + d]).mul_add(bf16_to_f32(row[dk + d]), dot);
                    }
                    let s = dot * p.scale;
                    *score_slot = s;
                    max_s = max_s.max(s);
                }
                let mut acc = vec![0.0_f32; dk];
                let mut denom = 0.0_f32;
                for (ki, &s) in scores.iter().enumerate() {
                    let w = (s - max_s).exp();
                    denom += w;
                    let row = &kv[ki * stride..ki * stride + dk];
                    for d in 0..dk {
                        acc[d] = w.mul_add(bf16_to_f32(row[d]), acc[d]);
                    }
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let dst = &mut out[qk_off..qk_off + dk];
                for d in 0..dk {
                    dst[d] = bf16::from_f32(acc[d] * inv);
                }
            }
        }
        Ok(())
    });

    b.register("mla_decode_splitkv_pass1_bf16", |args| {
        let p: MlaAttnParams = args.bytes_as(5)?;
        let kv_len = p.kv_len as usize;
        let h_cnt = p.n_heads as usize;
        let dk = p.kv_lora_rank as usize;
        let dr = p.rope_dim as usize;
        let splits = p.num_splits as usize;
        let stride = dk + dr;
        let q_abs = args.buffer_slice::<bf16>(0, h_cnt * dk)?.to_vec();
        let q_rope = args.buffer_slice::<bf16>(1, h_cnt * dr)?.to_vec();
        let kv = args.buffer_slice::<bf16>(2, kv_len * stride)?.to_vec();
        let mut po = vec![0.0_f32; h_cnt * splits * dk];
        let mut plse = vec![f32::NEG_INFINITY; h_cnt * splits];
        let chunk = kv_len.div_ceil(splits);
        for h in 0..h_cnt {
            for sp in 0..splits {
                let k_start = sp * chunk;
                let k_end = (k_start + chunk).min(kv_len);
                if k_start >= k_end {
                    continue;
                }
                let mut m_run = f32::NEG_INFINITY;
                let mut l_run = 0.0_f32;
                let mut acc = vec![0.0_f32; dk];
                for ki in k_start..k_end {
                    let row = &kv[ki * stride..(ki + 1) * stride];
                    let mut dot = 0.0_f32;
                    for d in 0..dk {
                        dot = bf16_to_f32(q_abs[h * dk + d]).mul_add(bf16_to_f32(row[d]), dot);
                    }
                    for d in 0..dr {
                        dot =
                            bf16_to_f32(q_rope[h * dr + d]).mul_add(bf16_to_f32(row[dk + d]), dot);
                    }
                    let s = dot * p.scale;
                    let m_new = m_run.max(s);
                    let alpha = if m_run.is_infinite() {
                        0.0
                    } else {
                        (m_run - m_new).exp()
                    };
                    let w = (s - m_new).exp();
                    l_run = l_run * alpha + w;
                    for d in 0..dk {
                        acc[d] = w.mul_add(bf16_to_f32(row[d]), acc[d] * alpha);
                    }
                    m_run = m_new;
                }
                let inv_l = if l_run > 0.0 { 1.0 / l_run } else { 0.0 };
                let dst_off = (h * splits + sp) * dk;
                for d in 0..dk {
                    po[dst_off + d] = acc[d] * inv_l;
                }
                plse[h * splits + sp] = if l_run > 0.0 {
                    m_run + l_run.ln()
                } else {
                    f32::NEG_INFINITY
                };
            }
        }
        args.buffer_mut_slice::<f32>(3, h_cnt * splits * dk)?
            .copy_from_slice(&po);
        args.buffer_mut_slice::<f32>(4, h_cnt * splits)?
            .copy_from_slice(&plse);
        Ok(())
    });

    b.register("mla_decode_splitkv_pass2_bf16", |args| {
        let p: MlaAttnParams = args.bytes_as(3)?;
        let h_cnt = p.n_heads as usize;
        let dk = p.kv_lora_rank as usize;
        let splits = p.num_splits as usize;
        let po = args.buffer_slice::<f32>(0, h_cnt * splits * dk)?.to_vec();
        let plse = args.buffer_slice::<f32>(1, h_cnt * splits)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(2, h_cnt * dk)?;
        for h in 0..h_cnt {
            let mut m_max = f32::NEG_INFINITY;
            for sp in 0..splits {
                m_max = m_max.max(plse[h * splits + sp]);
            }
            let mut denom = 0.0_f32;
            for sp in 0..splits {
                let lse = plse[h * splits + sp];
                if lse > -1e30 {
                    denom += (lse - m_max).exp();
                }
            }
            let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            for d in 0..dk {
                let mut acc = 0.0_f32;
                for sp in 0..splits {
                    let lse = plse[h * splits + sp];
                    if lse > -1e30 {
                        let w = (lse - m_max).exp() * inv_d;
                        acc = w.mul_add(po[(h * splits + sp) * dk + d], acc);
                    }
                }
                out[h * dk + d] = bf16::from_f32(acc);
            }
        }
        Ok(())
    });

    b.register("mla_head_gate_bf16", |args| {
        let p: MlaHeadGateParams = args.bytes_as(2)?;
        let t_len = p.num_tokens as usize;
        let h_cnt = p.n_heads as usize;
        let hd = p.head_dim as usize;
        let gate = args.buffer_slice::<bf16>(1, t_len * h_cnt)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(0, t_len * h_cnt * hd)?;
        for t in 0..t_len {
            for h in 0..h_cnt {
                let s = sigmoid_f32(bf16_to_f32(gate[t * h_cnt + h]));
                let off = (t * h_cnt + h) * hd;
                for v in &mut out[off..off + hd] {
                    *v = bf16::from_f32(bf16_to_f32(*v) * s);
                }
            }
        }
        Ok(())
    });

    b.register("mla_batched_head_proj_bf16", |args| {
        let p: MlaBatchedHeadProjParams = args.bytes_as(3)?;
        let t_len = p.num_tokens as usize;
        let h_cnt = p.n_heads as usize;
        let k_in = p.k_in as usize;
        let n_out = p.n_out as usize;
        let x = args.buffer_slice::<bf16>(0, t_len * h_cnt * k_in)?.to_vec();
        let w = args.buffer_slice::<bf16>(1, h_cnt * n_out * k_in)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(2, t_len * h_cnt * n_out)?;
        for t in 0..t_len {
            for h in 0..h_cnt {
                let x_row = &x[(t * h_cnt + h) * k_in..(t * h_cnt + h + 1) * k_in];
                for n in 0..n_out {
                    let w_row = &w[(h * n_out + n) * k_in..(h * n_out + n + 1) * k_in];
                    let mut acc = 0.0_f32;
                    for k in 0..k_in {
                        acc = bf16_to_f32(x_row[k]).mul_add(bf16_to_f32(w_row[k]), acc);
                    }
                    out[(t * h_cnt + h) * n_out + n] = bf16::from_f32(acc);
                }
            }
        }
        Ok(())
    });

    b.register("mla_split_2d_bf16", |args| {
        let p: MlaSplit2dParams = args.bytes_as(3)?;
        let rows = p.num_rows as usize;
        let dim_a = p.dim_a as usize;
        let dim_b = p.dim_b as usize;
        let total = dim_a + dim_b;
        let src = args.buffer_slice::<bf16>(0, rows * total)?.to_vec();
        let mut a = vec![bf16::ZERO; rows * dim_a];
        let mut b_out = vec![bf16::ZERO; rows * dim_b];
        for r in 0..rows {
            let row = &src[r * total..(r + 1) * total];
            a[r * dim_a..(r + 1) * dim_a].copy_from_slice(&row[..dim_a]);
            b_out[r * dim_b..(r + 1) * dim_b].copy_from_slice(&row[dim_a..total]);
        }
        args.buffer_mut_slice::<bf16>(1, rows * dim_a)?
            .copy_from_slice(&a);
        args.buffer_mut_slice::<bf16>(2, rows * dim_b)?
            .copy_from_slice(&b_out);
        Ok(())
    });
}

#[allow(clippy::too_many_arguments)]
fn run_sigmoid_bias_router_rows(
    logits: &[f32],
    bias: Option<&[f32]>,
    topk_idx: &mut [u32],
    topk_w: &mut [f32],
    t_len: usize,
    e_cnt: usize,
    k_cnt: usize,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
    route_scale: f32,
    norm_eps: f32,
) {
    for t in 0..t_len {
        let row = &logits[t * e_cnt..(t + 1) * e_cnt];
        let mut sc = vec![0.0_f32; e_cnt];
        let mut ch = vec![0.0_f32; e_cnt];
        for e in 0..e_cnt {
            let s = sigmoid_f32(row[e]);
            sc[e] = s;
            ch[e] = bias.map_or(s, |bs| s + bs[e]);
        }
        if n_group > 1 && topk_group < n_group {
            let g_size = e_cnt / n_group;
            let mut g_scores = vec![0.0_f32; n_group];
            for (g, gs) in g_scores.iter_mut().enumerate() {
                let mut top1 = f32::NEG_INFINITY;
                let mut top2 = f32::NEG_INFINITY;
                for &v in &ch[g * g_size..(g + 1) * g_size] {
                    if v > top1 {
                        top2 = top1;
                        top1 = v;
                    } else if v > top2 {
                        top2 = v;
                    }
                }
                *gs = if g_size >= 2 { top1 + top2 } else { top1 };
            }
            let mut allowed = vec![false; n_group];
            for _ in 0..topk_group {
                let mut best_g = None;
                let mut best_v = f32::NEG_INFINITY;
                for (g, &v) in g_scores.iter().enumerate() {
                    if !allowed[g] && v > best_v {
                        best_v = v;
                        best_g = Some(g);
                    }
                }
                if let Some(g) = best_g {
                    allowed[g] = true;
                }
            }
            for e in 0..e_cnt {
                if !allowed[e / g_size] {
                    ch[e] = f32::NEG_INFINITY;
                }
            }
        }
        let mut sel_idx = vec![0_u32; k_cnt];
        let mut sel_w = vec![0.0_f32; k_cnt];
        let mut w_sum = 0.0_f32;
        for slot in 0..k_cnt {
            let mut best_e = 0_usize;
            let mut best_v = f32::NEG_INFINITY;
            for (e, &v) in ch.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_e = e;
                }
            }
            sel_idx[slot] = best_e as u32;
            sel_w[slot] = sc[best_e];
            w_sum += sc[best_e];
            ch[best_e] = f32::NEG_INFINITY;
        }
        let mult = if norm_topk_prob {
            route_scale / (w_sum + norm_eps)
        } else {
            route_scale
        };
        for slot in 0..k_cnt {
            topk_idx[t * k_cnt + slot] = sel_idx[slot];
            topk_w[t * k_cnt + slot] = sel_w[slot] * mult;
        }
    }
}

fn register_moe_kernels(b: &mut CpuLibraryBuilder) {
    b.register("moe_swiglu_gate_up_bf16", |args| {
        let p: SwiGluMoeParams = args.bytes_as(5)?;
        let (t_len, d, inter, e_cnt, k_cnt) = (
            p.num_tokens as usize,
            p.hidden_dim as usize,
            p.inter_dim as usize,
            p.num_experts as usize,
            p.top_k as usize,
        );
        let x = args.buffer_slice::<bf16>(0, t_len * d)?.to_vec();
        let topk_idx = args.buffer_slice::<u32>(1, t_len * k_cnt)?.to_vec();
        let wg = args.buffer_slice::<bf16>(2, e_cnt * inter * d)?.to_vec();
        let wu = args.buffer_slice::<bf16>(3, e_cnt * inter * d)?.to_vec();
        let act = args.buffer_mut_slice::<bf16>(4, t_len * k_cnt * inter)?;
        for t in 0..t_len {
            let xr = &x[t * d..(t + 1) * d];
            for ks in 0..k_cnt {
                let e = topk_idx[t * k_cnt + ks] as usize;
                let dst = &mut act[(t * k_cnt + ks) * inter..(t * k_cnt + ks + 1) * inter];
                if e >= e_cnt {
                    dst.fill(bf16::ZERO);
                    continue;
                }
                for (row, o) in dst.iter_mut().enumerate() {
                    let w_off = (e * inter + row) * d;
                    let mut ga = 0.0_f32;
                    let mut ua = 0.0_f32;
                    for c in 0..d {
                        let xv = bf16_to_f32(xr[c]);
                        ga = xv.mul_add(bf16_to_f32(wg[w_off + c]), ga);
                        ua = xv.mul_add(bf16_to_f32(wu[w_off + c]), ua);
                    }
                    *o = bf16::from_f32(silu_f32(ga) * ua);
                }
            }
        }
        Ok(())
    });

    b.register("moe_swiglu_down_reduce_bf16", |args| {
        let p: SwiGluMoeParams = args.bytes_as(6)?;
        let (t_len, d, inter, e_cnt, k_cnt) = (
            p.num_tokens as usize,
            p.hidden_dim as usize,
            p.inter_dim as usize,
            p.num_experts as usize,
            p.top_k as usize,
        );
        let act = args
            .buffer_slice::<bf16>(0, t_len * k_cnt * inter)?
            .to_vec();
        let topk_idx = args.buffer_slice::<u32>(1, t_len * k_cnt)?.to_vec();
        let topk_w = args.buffer_slice::<f32>(2, t_len * k_cnt)?.to_vec();
        let wd = args.buffer_slice::<bf16>(3, e_cnt * d * inter)?.to_vec();
        let shared = if p.add_shared != 0 {
            Some(args.buffer_slice::<bf16>(4, t_len * d)?.to_vec())
        } else {
            None
        };
        let out = args.buffer_mut_slice::<bf16>(5, t_len * d)?;
        for t in 0..t_len {
            let dst = &mut out[t * d..(t + 1) * d];
            for (row, o) in dst.iter_mut().enumerate() {
                let mut total = 0.0_f32;
                for ks in 0..k_cnt {
                    let e = topk_idx[t * k_cnt + ks] as usize;
                    if e >= e_cnt {
                        continue;
                    }
                    let wt = topk_w[t * k_cnt + ks];
                    let a_off = (t * k_cnt + ks) * inter;
                    let w_off = (e * d + row) * inter;
                    let mut acc = 0.0_f32;
                    for i in 0..inter {
                        acc = bf16_to_f32(act[a_off + i]).mul_add(bf16_to_f32(wd[w_off + i]), acc);
                    }
                    total = wt.mul_add(acc, total);
                }
                if let Some(ref sh) = shared {
                    total += bf16_to_f32(sh[t * d + row]);
                }
                *o = bf16::from_f32(total);
            }
        }
        Ok(())
    });

    let unsupported_q4 = |args: &CpuDispatchArgs<'_>| -> Result<()> {
        Err(BackendError::Pipeline {
            name: args.kernel_name().to_owned(),
            reason: "kernel is GPU-only on CPU reference backend".to_owned(),
        })
    };
    for name in [
        "moe_swiglu_gate_up_q4",
        "moe_swiglu_down_reduce_q4",
        "moe_swiglu_group_tokens",
        "moe_swiglu_gate_up_grouped_q4",
        "moe_swiglu_down_grouped_q4",
        "moe_swiglu_weighted_reduce_bf16",
        "bf16_logits_topk_pass1_f32",
        "bf16_logits_topk_pass2_f32",
    ] {
        b.register(name, unsupported_q4);
    }

    b.register("moe_sigmoid_bias_router_f32", |args| {
        let p: MoeSigmoidRouterParams = args.bytes_as(4)?;
        let (t, e, k) = (
            p.num_tokens as usize,
            p.num_experts as usize,
            p.top_k as usize,
        );
        let logits = args.buffer_slice::<f32>(0, t * e)?.to_vec();
        let bias = if p.has_bias != 0 {
            Some(args.buffer_slice::<f32>(1, e)?.to_vec())
        } else {
            None
        };
        let mut idx = vec![0_u32; t * k];
        let mut w = vec![0.0_f32; t * k];
        run_sigmoid_bias_router_rows(
            &logits,
            bias.as_deref(),
            &mut idx,
            &mut w,
            t,
            e,
            k,
            p.n_group as usize,
            p.topk_group as usize,
            p.norm_topk_prob != 0,
            p.route_scale,
            p.norm_eps,
        );
        args.buffer_mut_slice::<u32>(2, t * k)?
            .copy_from_slice(&idx);
        args.buffer_mut_slice::<f32>(3, t * k)?.copy_from_slice(&w);
        Ok(())
    });

    b.register("moe_sigmoid_bias_router_bf16", |args| {
        let p: MoeSigmoidRouterParams = args.bytes_as(4)?;
        let (t, e, k) = (
            p.num_tokens as usize,
            p.num_experts as usize,
            p.top_k as usize,
        );
        let logits: Vec<f32> = args
            .buffer_slice::<bf16>(0, t * e)?
            .iter()
            .copied()
            .map(bf16_to_f32)
            .collect();
        let bias = if p.has_bias != 0 {
            Some(args.buffer_slice::<f32>(1, e)?.to_vec())
        } else {
            None
        };
        let mut idx = vec![0_u32; t * k];
        let mut w = vec![0.0_f32; t * k];
        run_sigmoid_bias_router_rows(
            &logits,
            bias.as_deref(),
            &mut idx,
            &mut w,
            t,
            e,
            k,
            p.n_group as usize,
            p.topk_group as usize,
            p.norm_topk_prob != 0,
            p.route_scale,
            p.norm_eps,
        );
        args.buffer_mut_slice::<u32>(2, t * k)?
            .copy_from_slice(&idx);
        args.buffer_mut_slice::<f32>(3, t * k)?.copy_from_slice(&w);
        Ok(())
    });

    b.register("moe_linear_sigmoid_bias_router_bf16", |args| {
        let p: MoeFusedRouterParams = args.bytes_as(5)?;
        let (t, d, e, k) = (
            p.num_tokens as usize,
            p.hidden_dim as usize,
            p.num_experts as usize,
            p.top_k as usize,
        );
        let x = args.buffer_slice::<bf16>(0, t * d)?.to_vec();
        let gate_w = args.buffer_slice::<bf16>(1, e * d)?.to_vec();
        let bias = if p.has_bias != 0 {
            Some(args.buffer_slice::<f32>(2, e)?.to_vec())
        } else {
            None
        };
        let mut logits = vec![0.0_f32; t * e];
        for ti in 0..t {
            let xr = &x[ti * d..(ti + 1) * d];
            for ei in 0..e {
                let wr = &gate_w[ei * d..(ei + 1) * d];
                let mut acc = 0.0_f32;
                for c in 0..d {
                    acc = bf16_to_f32(xr[c]).mul_add(bf16_to_f32(wr[c]), acc);
                }
                logits[ti * e + ei] = acc;
            }
        }
        let mut idx = vec![0_u32; t * k];
        let mut w = vec![0.0_f32; t * k];
        run_sigmoid_bias_router_rows(
            &logits,
            bias.as_deref(),
            &mut idx,
            &mut w,
            t,
            e,
            k,
            p.n_group as usize,
            p.topk_group as usize,
            p.norm_topk_prob != 0,
            p.route_scale,
            p.norm_eps,
        );
        args.buffer_mut_slice::<u32>(3, t * k)?
            .copy_from_slice(&idx);
        args.buffer_mut_slice::<f32>(4, t * k)?.copy_from_slice(&w);
        Ok(())
    });
}
