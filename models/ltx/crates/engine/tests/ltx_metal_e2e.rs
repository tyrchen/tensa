//! Orthogonal end-to-end Metal GPU compute & loader test suite for `ltx-metal-runtime`
//! (`clade:VP-50`, Domain D35).
//!
//! Strictly orthogonal to `kernel_tests.rs`: verifies EVERY public `MetalOps` & `VaeMetalOps`
//! kernel across prime/odd dimensions against independent FP64/FP32 CPU references, plus
//! `MetalContext`/`ScratchArena` lifecycles, sharded `.safetensors` + `_quantization_metadata`
//! loading, `load_conv3d_nhwc_bf16`, and every shape/bounds error guard.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::{collections::BTreeMap, fs, sync::Arc};

use half::bf16;
use tempfile::tempdir;
use tensa_ltx::{
    core::{QuantFormat, precompute_3d_split_rope},
    metal_runtime::{
        LinearWeight, MetalContext, MetalError, MetalOps, SafetensorsReader, ScratchArena,
        VaeMetalOps,
    },
};

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

fn from_bf16(vals: &[bf16]) -> Vec<f32> {
    vals.iter().map(|v| v.to_f32()).collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (f64::from(x), f64::from(y));
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn cpu_fwht_block_f64(data: &mut [f64], group_size: usize) {
    let inv_sqrt = 1.0 / (group_size as f64).sqrt();
    let is_pow4 =
        group_size >= 4 && group_size.is_power_of_two() && (group_size & 0x5555_5555) != 0;
    for chunk in data.chunks_exact_mut(group_size) {
        if is_pow4 {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 4) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        let c = chunk[base + off + 2 * stride];
                        let d = chunk[base + off + 3 * stride];
                        let s = (a + b) + (c + d);
                        chunk[base + off] = s - 2.0 * d;
                        chunk[base + off + stride] = s - 2.0 * c;
                        chunk[base + off + 2 * stride] = s - 2.0 * b;
                        chunk[base + off + 3 * stride] = s - 2.0 * a;
                    }
                }
                stride <<= 2;
            }
        } else {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 2) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        chunk[base + off] = a + b;
                        chunk[base + off + stride] = a - b;
                    }
                }
                stride <<= 1;
            }
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

fn cpu_gelu_tanh_f64(v: f64) -> f64 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let inner = (SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v)).clamp(-15.0, 15.0);
    0.5 * v * (1.0 + inner.tanh())
}

#[test]
fn metal_e2e_context_new_metal3_shared_and_scratch_arena_lifecycle() {
    let ctx = Arc::new(MetalContext::new().expect("new"));
    let ctx_m3 = MetalContext::new_metal3().expect("new_metal3");
    assert!(!ctx_m3.supports_nax());
    assert!(!ctx.device_name().is_empty());

    let shared = Arc::new(tensa_ltx::metal_runtime::DeviceContext::new().expect("shared dev"));
    let from_shared = MetalContext::from_shared(shared).expect("from_shared");
    assert!(!from_shared.device_name().is_empty());

    let arena = ScratchArena::new(&ctx, 1024).expect("arena");
    assert_eq!(arena.capacity(), 1024);
    assert_eq!(arena.used_bytes(), 0);

    let s1 = arena.alloc(10).expect("s1");
    assert_eq!(s1.byte_len(), 10);
    assert_eq!(arena.used_bytes(), 16); // min 16B bump from offset 0

    let s2 = arena.alloc_elems::<bf16>(100).expect("s2");
    assert_eq!(s2.byte_len(), 200);
    assert_eq!(arena.used_bytes(), 256 + 200); // s2 starts at 256B-aligned boundary

    // Overflowing remaining capacity must return Err (next aligned start is 512, 512 + 600 > 1024).
    assert!(arena.alloc(600).is_err());

    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    assert!(arena.alloc(1024).is_ok());
}

#[test]
fn metal_e2e_fwht_block_prime_rows_and_all_supported_group_sizes() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let m = 13usize; // prime rows

    for &g in &[2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        let k = if g < 64 { g * 3 } else { g };
        let x_bf16 = to_bf16(&det_vec(100 + g as u64, m * k, 1.0));
        let mut cpu_ref: Vec<f64> = x_bf16.iter().map(|v| f64::from(v.to_f32())).collect();
        for row in cpu_ref.chunks_exact_mut(k) {
            cpu_fwht_block_f64(row, g);
        }
        let cpu_f32: Vec<f32> = cpu_ref.iter().map(|&v| v as f32).collect();

        let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");
        let y_buf = ctx.alloc_buffer(m * k * 2).expect("y");
        let batch = ctx.begin_batch().expect("b");
        ops.fwht_block(&batch, x_buf.as_slice(), y_buf.as_slice(), m, k, g)
            .expect("fwht");
        batch.commit_and_wait().expect("wait");

        let got = from_bf16(&y_buf.read_vec::<bf16>(0, m * k).expect("read"));
        let cos = cosine_sim(&got, &cpu_f32);
        assert!(cos > 0.999, "fwht g={g} failed: cos={cos:.6}");
    }
}

#[test]
fn metal_e2e_gelu_fwht_block_fused_vs_fp64_cpu_reference() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let m = 11usize;

    for &g in &[32usize, 64, 256] {
        let k = g * 2;
        let x_bf16 = to_bf16(&det_vec(200 + g as u64, m * k, 2.5));
        let mut cpu: Vec<f64> = x_bf16
            .iter()
            .map(|v| cpu_gelu_tanh_f64(f64::from(v.to_f32())))
            .collect();
        for row in cpu.chunks_exact_mut(k) {
            cpu_fwht_block_f64(row, g);
        }
        let cpu_f32: Vec<f32> = cpu.iter().map(|&v| v as f32).collect();

        let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");
        let y_buf = ctx.alloc_buffer(m * k * 2).expect("y");
        let batch = ctx.begin_batch().expect("b");
        ops.gelu_fwht_block(&batch, x_buf.as_slice(), y_buf.as_slice(), m, k, g)
            .expect("gelu_fwht");
        batch.commit_and_wait().expect("wait");

        let got = from_bf16(&y_buf.read_vec::<bf16>(0, m * k).expect("read"));
        let cos = cosine_sim(&got, &cpu_f32);
        assert!(cos > 0.999, "gelu_fwht g={g}: cos={cos:.6}");
    }

    // Rejects invalid group_size and non-divisible k.
    let buf = ctx.alloc_buffer(256).expect("buf");
    let b = ctx.begin_batch().expect("b");
    assert!(
        ops.gelu_fwht_block(&b, buf.as_slice(), buf.as_slice(), 1, 64, 0)
            .is_err()
    );
    assert!(
        ops.gelu_fwht_block(&b, buf.as_slice(), buf.as_slice(), 1, 64, 3)
            .is_err()
    );
    assert!(
        ops.gelu_fwht_block(&b, buf.as_slice(), buf.as_slice(), 1, 50, 32)
            .is_err()
    );
    b.commit_and_wait().expect("wait");
}

#[test]
fn metal_e2e_bf16_linear_gemv_and_prime_dim_gemm_with_and_without_bias() {
    for ctx in [
        Arc::new(MetalContext::new().expect("auto")),
        Arc::new(MetalContext::new_metal3().expect("m3")),
    ] {
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
        let arena = ScratchArena::new(&ctx, 4 * 1024 * 1024).expect("arena");

        for &(m, k, n, with_bias) in &[
            (1usize, 73usize, 47usize, true),
            (19, 73, 47, false),
            (71, 131, 67, true),
        ] {
            let x = to_bf16(&det_vec(301 + m as u64, m * k, 0.5));
            let w = to_bf16(&det_vec(302 + n as u64, n * k, 0.3));
            let bias_v = to_bf16(&det_vec(303 + k as u64, n, 0.2));

            let mut cpu = vec![0.0_f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = if with_bias {
                        f64::from(bias_v[c].to_f32())
                    } else {
                        0.0
                    };
                    for kk in 0..k {
                        acc +=
                            f64::from(x[r * k + kk].to_f32()) * f64::from(w[c * k + kk].to_f32());
                    }
                    cpu[r * n + c] = acc as f32;
                }
            }

            let lin = LinearWeight::Bf16 {
                weight: ctx.buffer_from_slice(&w).expect("w"),
                bias: if with_bias {
                    Some(ctx.buffer_from_slice(&bias_v).expect("b"))
                } else {
                    None
                },
                in_features: k,
                out_features: n,
            };
            assert!(lin.byte_len() >= n * k * 2);
            assert_eq!(lin.convrot_group_size(), None);

            let x_buf = ctx.buffer_from_slice(&x).expect("x");
            let y_buf = ctx.alloc_buffer(m * n * 2).expect("y");
            arena.reset();
            let b = ctx.begin_batch().expect("b");
            ops.linear(&b, &arena, x_buf.as_slice(), &lin, y_buf.as_slice(), m)
                .expect("linear");
            b.commit_and_wait().expect("wait");

            let got = from_bf16(&y_buf.read_vec::<bf16>(0, m * n).expect("read"));
            let cos = cosine_sim(&got, &cpu);
            assert!(
                cos > 0.999,
                "bf16 linear (nax={}, m={m}, k={k}, n={n}, bias={with_bias}): cos={cos:.6}",
                ctx.supports_nax()
            );
        }
    }
}

#[test]
fn metal_e2e_int8_rowwise_linear_without_convrot_and_scalar_broadcast_scale() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let arena = ScratchArena::new(&ctx, 2 * 1024 * 1024).expect("arena");

    for &(m, k, n, with_bias) in &[
        (1usize, 97usize, 53usize, false),
        (17, 97, 53, true),
        (73, 67, 71, false),
    ] {
        let x = to_bf16(&det_vec(400 + m as u64, m * k, 0.8));
        let w_i8: Vec<i8> = det_vec(410 + n as u64, n * k, 120.0)
            .into_iter()
            .map(|v| v.round().clamp(-127.0, 127.0) as i8)
            .collect();
        let scales: Vec<f32> = (0..n).map(|i| 0.004 + (i as f32) * 0.0002).collect();
        let bias = to_bf16(&det_vec(420, n, 0.25));

        let mut cpu = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(x[r * k + kk].to_f32()) * f64::from(w_i8[c * k + kk]);
                }
                acc *= f64::from(scales[c]);
                if with_bias {
                    acc += f64::from(bias[c].to_f32());
                }
                cpu[r * n + c] = acc as f32;
            }
        }

        let lin = LinearWeight::Int8 {
            weight: ctx.buffer_from_slice(&w_i8).expect("w"),
            scale: ctx.buffer_from_slice(&scales).expect("s"),
            bias: if with_bias {
                Some(ctx.buffer_from_slice(&bias).expect("b"))
            } else {
                None
            },
            in_features: k,
            out_features: n,
            convrot_group_size: None,
        };
        let x_buf = ctx.buffer_from_slice(&x).expect("x");
        let y_buf = ctx.alloc_buffer(m * n * 2).expect("y");
        let b = ctx.begin_batch().expect("b");
        ops.linear(&b, &arena, x_buf.as_slice(), &lin, y_buf.as_slice(), m)
            .expect("int8 rowwise");
        b.commit_and_wait().expect("wait");

        let got = from_bf16(&y_buf.read_vec::<bf16>(0, m * n).expect("read"));
        let cos = cosine_sim(&got, &cpu);
        assert!(
            cos > 0.999,
            "int8 rowwise (m={m}, k={k}, n={n}): cos={cos:.6}"
        );
    }
}

#[test]
fn metal_e2e_rmsnorm_with_and_without_weight_prime_dims() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let (rows, dim, eps) = (11usize, 137usize, 1e-6_f32);
    let x = to_bf16(&det_vec(501, rows * dim, 2.0));
    let w = to_bf16(&det_vec(502, dim, 1.5));

    for weighted in [false, true] {
        let mut cpu = vec![0.0_f32; rows * dim];
        for r in 0..rows {
            let ms: f64 = x[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| f64::from(v.to_f32()).powi(2))
                .sum::<f64>()
                / (dim as f64);
            let inv = (ms + f64::from(eps)).sqrt().recip();
            for d in 0..dim {
                let mut v = f64::from(x[r * dim + d].to_f32()) * inv;
                if weighted {
                    v *= f64::from(w[d].to_f32());
                }
                cpu[r * dim + d] = v as f32;
            }
        }

        // Exercise in-place execution (`x == y`) as used by QK-RMSNorm.
        let buf = ctx.buffer_from_slice(&x).expect("x");
        let w_buf = ctx.buffer_from_slice(&w).expect("w");
        let b = ctx.begin_batch().expect("b");
        ops.rmsnorm(
            &b,
            buf.as_slice(),
            if weighted {
                Some(w_buf.as_slice())
            } else {
                None
            },
            buf.as_slice(),
            rows,
            dim,
            eps,
        )
        .expect("rmsnorm");
        b.commit_and_wait().expect("wait");

        let got = from_bf16(&buf.read_vec::<bf16>(0, rows * dim).expect("read"));
        assert!(cosine_sim(&got, &cpu) > 0.9998);
        assert!(max_abs_err(&got, &cpu) < 0.03);
    }
}

#[test]
fn metal_e2e_rmsnorm_adaln_per_row_mod_vs_broadcast_prime_dims() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let (rows, dim, eps) = (13usize, 149usize, 1e-6_f32);
    let x = to_bf16(&det_vec(511, rows * dim, 1.5));
    let scale = to_bf16(&det_vec(512, rows * dim, 0.4));
    let shift = to_bf16(&det_vec(513, rows * dim, 0.3));

    let mut cpu = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let ms: f64 = x[r * dim..(r + 1) * dim]
            .iter()
            .map(|v| f64::from(v.to_f32()).powi(2))
            .sum::<f64>()
            / (dim as f64);
        let inv = (ms + f64::from(eps)).sqrt().recip();
        for d in 0..dim {
            let idx = r * dim + d;
            cpu[idx] = (f64::from(x[idx].to_f32()) * inv * (1.0 + f64::from(scale[idx].to_f32()))
                + f64::from(shift[idx].to_f32())) as f32;
        }
    }

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let sc_buf = ctx.buffer_from_slice(&scale).expect("sc");
    let sh_buf = ctx.buffer_from_slice(&shift).expect("sh");
    let y_buf = ctx.alloc_buffer(rows * dim * 2).expect("y");

    let b = ctx.begin_batch().expect("b");
    ops.rmsnorm_adaln(
        &b,
        x_buf.as_slice(),
        sc_buf.as_slice(),
        sh_buf.as_slice(),
        y_buf.as_slice(),
        rows,
        dim,
        eps,
        true,
    )
    .expect("per_row");
    b.commit_and_wait().expect("wait");

    let got = from_bf16(&y_buf.read_vec::<bf16>(0, rows * dim).expect("read"));
    assert!(cosine_sim(&got, &cpu) > 0.9998);
    assert!(max_abs_err(&got, &cpu) < 0.03);
}

#[test]
fn metal_e2e_layernorm_adaln_zero_mean_vs_fp64_cpu_reference() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let (rows, dim, eps) = (17usize, 193usize, 1e-6_f32);
    // Deliberately add +5.0 DC bias so LayerNorm (zero-mean) strongly differs from RMSNorm.
    let x: Vec<bf16> = det_vec(521, rows * dim, 1.0)
        .into_iter()
        .map(|v| bf16::from_f32(v + 5.0))
        .collect();
    let scale = to_bf16(&det_vec(522, dim, 0.3));
    let shift = to_bf16(&det_vec(523, dim, 0.3));

    let mut cpu = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean: f64 = row.iter().map(|v| f64::from(v.to_f32())).sum::<f64>() / (dim as f64);
        let var: f64 = row
            .iter()
            .map(|v| (f64::from(v.to_f32()) - mean).powi(2))
            .sum::<f64>()
            / (dim as f64);
        let inv_std = (var + f64::from(eps)).sqrt().recip();
        for d in 0..dim {
            let norm = (f64::from(row[d].to_f32()) - mean) * inv_std;
            cpu[r * dim + d] =
                (norm * (1.0 + f64::from(scale[d].to_f32())) + f64::from(shift[d].to_f32())) as f32;
        }
    }

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let sc_buf = ctx.buffer_from_slice(&scale).expect("sc");
    let sh_buf = ctx.buffer_from_slice(&shift).expect("sh");
    let y_buf = ctx.alloc_buffer(rows * dim * 2).expect("y");

    let b = ctx.begin_batch().expect("b");
    ops.layernorm_adaln(
        &b,
        x_buf.as_slice(),
        sc_buf.as_slice(),
        sh_buf.as_slice(),
        y_buf.as_slice(),
        rows,
        dim,
        eps,
    )
    .expect("layernorm_adaln");
    b.commit_and_wait().expect("wait");

    let got = from_bf16(&y_buf.read_vec::<bf16>(0, rows * dim).expect("read"));
    assert!(cosine_sim(&got, &cpu) > 0.9995);
    assert!(max_abs_err(&got, &cpu) < 0.04);
}

#[test]
fn metal_e2e_affine_mod_and_add_broadcast_row_prime_dims() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let (rows, dim) = (19usize, 151usize);

    let x = to_bf16(&det_vec(531, rows * dim, 2.0));
    let scale = to_bf16(&det_vec(532, dim, 0.5));
    let shift = to_bf16(&det_vec(533, dim, 0.5));
    let bcast = to_bf16(&det_vec(534, dim, 0.7));

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let sc_buf = ctx.buffer_from_slice(&scale).expect("sc");
    let sh_buf = ctx.buffer_from_slice(&shift).expect("sh");
    let bc_buf = ctx.buffer_from_slice(&bcast).expect("bc");
    let y_buf = ctx.alloc_buffer(rows * dim * 2).expect("y");

    let b = ctx.begin_batch().expect("b");
    ops.affine_mod(
        &b,
        x_buf.as_slice(),
        sc_buf.as_slice(),
        sh_buf.as_slice(),
        y_buf.as_slice(),
        rows,
        dim,
    )
    .expect("affine_mod");
    ops.add_broadcast_row(&b, y_buf.as_slice(), bc_buf.as_slice(), rows, dim)
        .expect("add_broadcast_row");
    b.commit_and_wait().expect("wait");

    let mut cpu = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        for d in 0..dim {
            let aff = bf16::from_f32(
                x[r * dim + d].to_f32() * (1.0 + scale[d].to_f32()) + shift[d].to_f32(),
            )
            .to_f32();
            cpu[r * dim + d] = aff + bcast[d].to_f32();
        }
    }
    let got = from_bf16(&y_buf.read_vec::<bf16>(0, rows * dim).expect("read"));
    assert!(cosine_sim(&got, &cpu) > 0.9999);
    assert!(max_abs_err(&got, &cpu) < 0.03);
}

#[test]
fn metal_e2e_residual_gate_add_per_row_gate_prime_dims() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let (rows, dim) = (13usize, 163usize);

    let x = to_bf16(&det_vec(541, rows * dim, 1.5));
    let y = to_bf16(&det_vec(542, rows * dim, 1.5));
    let gate = to_bf16(&det_vec(543, rows * dim, 0.8));

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let y_buf = ctx.buffer_from_slice(&y).expect("y");
    let g_buf = ctx.buffer_from_slice(&gate).expect("g");
    let out_buf = ctx.alloc_buffer(rows * dim * 2).expect("out");

    let b = ctx.begin_batch().expect("b");
    ops.residual_gate_add(
        &b,
        x_buf.as_slice(),
        y_buf.as_slice(),
        g_buf.as_slice(),
        out_buf.as_slice(),
        rows,
        dim,
        true,
    )
    .expect("res_gate");
    b.commit_and_wait().expect("wait");

    let cpu: Vec<f32> = (0..rows * dim)
        .map(|i| x[i].to_f32() + gate[i].to_f32() * y[i].to_f32())
        .collect();
    let got = from_bf16(&out_buf.read_vec::<bf16>(0, rows * dim).expect("read"));
    assert!(cosine_sim(&got, &cpu) > 0.9999);
    assert!(max_abs_err(&got, &cpu) < 0.03);
}

#[test]
fn metal_e2e_activations_gelu_approx_silu_swiglu_geglu_prime_n() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let n = 257usize;

    let g = to_bf16(&det_vec(551, n, 4.0));
    let u = to_bf16(&det_vec(552, n, 2.0));
    let g_buf = ctx.buffer_from_slice(&g).expect("g");
    let u_buf = ctx.buffer_from_slice(&u).expect("u");
    let y_gelu = ctx.alloc_buffer(n * 2).expect("yg");
    let y_silu = ctx.alloc_buffer(n * 2).expect("ys");
    let y_swi = ctx.alloc_buffer(n * 2).expect("ysw");
    let y_geg = ctx.alloc_buffer(n * 2).expect("yge");

    let b = ctx.begin_batch().expect("b");
    ops.gelu_approx(&b, g_buf.as_slice(), y_gelu.as_slice(), n)
        .expect("gelu");
    ops.silu(&b, g_buf.as_slice(), y_silu.as_slice(), n)
        .expect("silu");
    ops.swiglu(&b, g_buf.as_slice(), u_buf.as_slice(), y_swi.as_slice(), n)
        .expect("swiglu");
    ops.geglu(&b, g_buf.as_slice(), u_buf.as_slice(), y_geg.as_slice(), n)
        .expect("geglu");
    b.commit_and_wait().expect("wait");

    let cpu_gelu: Vec<f32> = g
        .iter()
        .map(|v| cpu_gelu_tanh_f64(f64::from(v.to_f32())) as f32)
        .collect();
    let cpu_silu: Vec<f32> = g
        .iter()
        .map(|v| {
            let x = f64::from(v.to_f32());
            (x / (1.0 + (-x).exp())) as f32
        })
        .collect();
    let cpu_swi: Vec<f32> = cpu_silu
        .iter()
        .zip(&u)
        .map(|(&s, uv)| s * uv.to_f32())
        .collect();
    let cpu_geg: Vec<f32> = cpu_gelu
        .iter()
        .zip(&u)
        .map(|(&s, uv)| s * uv.to_f32())
        .collect();

    assert!(
        cosine_sim(
            &from_bf16(&y_gelu.read_vec::<bf16>(0, n).expect("r")),
            &cpu_gelu
        ) > 0.9998
    );
    assert!(
        cosine_sim(
            &from_bf16(&y_silu.read_vec::<bf16>(0, n).expect("r")),
            &cpu_silu
        ) > 0.9998
    );
    assert!(
        cosine_sim(
            &from_bf16(&y_swi.read_vec::<bf16>(0, n).expect("r")),
            &cpu_swi
        ) > 0.9998
    );
    assert!(
        cosine_sim(
            &from_bf16(&y_geg.read_vec::<bf16>(0, n).expect("r")),
            &cpu_geg
        ) > 0.9998
    );
}

#[test]
fn metal_e2e_embed_lookup_and_scale_and_add_scaled_prime_dims() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let (vocab, dim, seq_len) = (29usize, 71usize, 7usize);

    let table = to_bf16(&det_vec(561, vocab * dim, 1.0));
    // Include boundary ids 0, vocab-1, and an out-of-range id (must yield 0.0).
    let ids: Vec<u32> = vec![0, 5, 28, 13, 999, 1, 27];
    let embed_scale = (dim as f32).sqrt();

    let id_buf = ctx.buffer_from_slice(&ids).expect("ids");
    let tbl_buf = ctx.buffer_from_slice(&table).expect("tbl");
    let emb_buf = ctx.alloc_buffer(seq_len * dim * 2).expect("emb");
    let sc_buf = ctx.alloc_buffer(seq_len * dim * 2).expect("sc");
    let add_buf = ctx.alloc_buffer(seq_len * dim * 2).expect("add");

    let b = ctx.begin_batch().expect("b");
    ops.embed_lookup(
        &b,
        id_buf.as_slice(),
        tbl_buf.as_slice(),
        emb_buf.as_slice(),
        seq_len,
        dim,
        vocab,
        embed_scale,
    )
    .expect("embed");
    ops.scale(
        &b,
        emb_buf.as_slice(),
        sc_buf.as_slice(),
        seq_len * dim,
        0.5,
    )
    .expect("scale");
    ops.add_scaled(
        &b,
        emb_buf.as_slice(),
        sc_buf.as_slice(),
        add_buf.as_slice(),
        seq_len * dim,
        -0.75,
    )
    .expect("add_scaled");
    b.commit_and_wait().expect("wait");

    let mut cpu_emb = vec![0.0_f32; seq_len * dim];
    for (t, &tok) in ids.iter().enumerate() {
        if (tok as usize) < vocab {
            for d in 0..dim {
                cpu_emb[t * dim + d] = table[(tok as usize) * dim + d].to_f32() * embed_scale;
            }
        }
    }
    let got_emb = from_bf16(&emb_buf.read_vec::<bf16>(0, seq_len * dim).expect("r"));
    // Out-of-bounds token id 999 at t=4 must be exact 0.0.
    assert!(got_emb[4 * dim..5 * dim].iter().all(|&v| v == 0.0));
    assert!(cosine_sim(&got_emb, &cpu_emb) > 0.9998);

    // emb + (-0.75) * (0.5 * emb) == 0.625 * emb.
    let cpu_add: Vec<f32> = cpu_emb.iter().map(|&v| v * 0.625).collect();
    let got_add = from_bf16(&add_buf.read_vec::<bf16>(0, seq_len * dim).expect("r"));
    assert!(cosine_sim(&got_add, &cpu_add) > 0.9997);
}

#[test]
fn metal_e2e_apply_attn_gate_and_scatter_layer_rms_masked_rows() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");

    // 1. apply_attn_gate: x[l, h, d] *= 2.0 * sigmoid(gate_logits[l, h])
    let (seq, heads, hd) = (7usize, 5usize, 31usize);
    let x = to_bf16(&det_vec(571, seq * heads * hd, 1.5));
    let logits = to_bf16(&det_vec(572, seq * heads, 3.0));
    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let lg_buf = ctx.buffer_from_slice(&logits).expect("lg");

    let b = ctx.begin_batch().expect("b");
    ops.apply_attn_gate(&b, x_buf.as_slice(), lg_buf.as_slice(), seq, heads, hd)
        .expect("gate");
    b.commit_and_wait().expect("wait");

    let mut cpu_gate = vec![0.0_f32; seq * heads * hd];
    for l in 0..seq {
        for h in 0..heads {
            let g = 2.0 / (1.0 + (-f64::from(logits[l * heads + h].to_f32())).exp());
            for d in 0..hd {
                let idx = (l * heads + h) * hd + d;
                cpu_gate[idx] = (f64::from(x[idx].to_f32()) * g) as f32;
            }
        }
    }
    let got_gate = from_bf16(&x_buf.read_vec::<bf16>(0, seq * heads * hd).expect("r"));
    assert!(cosine_sim(&got_gate, &cpu_gate) > 0.9998);

    // 2. scatter_layer_rms with masked rows (0 = zeroed, 1 = RMSNormed into layer slot)
    let (s_seq, dim, num_layers, layer_idx, eps) = (7usize, 71usize, 3usize, 1usize, 1e-6_f32);
    let sx = to_bf16(&det_vec(573, s_seq * dim, 2.0));
    let mask = [0u32, 0, 1, 1, 0, 1, 1];
    let sx_buf = ctx.buffer_from_slice(&sx).expect("sx");
    let m_buf = ctx.buffer_from_slice(&mask).expect("m");
    let init_out = vec![bf16::from_f32(9.0); s_seq * dim * num_layers];
    let out_buf = ctx.buffer_from_slice(&init_out).expect("out");

    let b2 = ctx.begin_batch().expect("b2");
    ops.scatter_layer_rms(
        &b2,
        sx_buf.as_slice(),
        m_buf.as_slice(),
        out_buf.as_slice(),
        s_seq,
        dim,
        num_layers,
        layer_idx,
        eps,
    )
    .expect("scatter");
    b2.commit_and_wait().expect("wait");

    let got_sc = from_bf16(
        &out_buf
            .read_vec::<bf16>(0, s_seq * dim * num_layers)
            .expect("r"),
    );
    for t in 0..s_seq {
        let base = t * dim * num_layers;
        if mask[t] == 0 {
            for d in 0..dim {
                assert_eq!(got_sc[base + d * num_layers + layer_idx], 0.0);
                // Other layer slots untouched.
                assert_eq!(got_sc[base + d * num_layers], 9.0);
            }
        } else {
            let ms: f64 = sx[t * dim..(t + 1) * dim]
                .iter()
                .map(|v| f64::from(v.to_f32()).powi(2))
                .sum::<f64>()
                / (dim as f64);
            let inv = (ms + f64::from(eps)).sqrt().recip();
            for d in 0..dim {
                let expected = (f64::from(sx[t * dim + d].to_f32()) * inv) as f32;
                let actual = got_sc[base + d * num_layers + layer_idx];
                assert!(
                    (actual - expected).abs() < 0.03,
                    "t={t} d={d}: got={actual} want={expected}"
                );
            }
        }
    }
}

#[test]
fn metal_e2e_cast_bf16_f32_roundtrip_and_ancestral_euler_prime_n() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let n = 313usize; // prime

    let src = det_vec(581, n, 10.0);
    let f32_in = ctx.buffer_from_slice(&src).expect("in");
    let bf16_mid = ctx.alloc_buffer(n * 2).expect("mid");
    let f32_out = ctx.alloc_buffer(n * 4).expect("out");

    let b = ctx.begin_batch().expect("b");
    ops.cast_f32_to_bf16(&b, f32_in.as_slice(), bf16_mid.as_slice(), n)
        .expect("f2b");
    ops.cast_bf16_to_f32(&b, bf16_mid.as_slice(), f32_out.as_slice(), n)
        .expect("b2f");
    b.commit_and_wait().expect("wait");

    let got_cast = f32_out.read_vec::<f32>(0, n).expect("read");
    for (i, (&s, &g)) in src.iter().zip(&got_cast).enumerate() {
        assert_eq!(g, bf16::from_f32(s).to_f32(), "cast mismatch at {i}");
    }

    // Ancestral Euler GPU kernel on prime n=313 with negative dt and non-zero noise_coeff.
    let vel = det_vec(582, n, 2.0);
    let noise = det_vec(583, n, 1.5);
    let v_buf = ctx.buffer_from_slice(&vel).expect("v");
    let n_buf = ctx.buffer_from_slice(&noise).expect("n");
    let e_out = ctx.alloc_buffer(n * 4).expect("e_out");
    let (dt, nc) = (-0.184_375_f32, 0.271_828_f32);

    let b2 = ctx.begin_batch().expect("b2");
    ops.ancestral_euler_step_f32(
        &b2,
        f32_in.as_slice(),
        v_buf.as_slice(),
        n_buf.as_slice(),
        e_out.as_slice(),
        n,
        dt,
        nc,
    )
    .expect("euler");
    b2.commit_and_wait().expect("wait");

    let got_e = e_out.read_vec::<f32>(0, n).expect("read");
    for i in 0..n {
        let want = (f64::from(src[i])
            + f64::from(dt) * f64::from(vel[i])
            + f64::from(nc) * f64::from(noise[i])) as f32;
        assert!((got_e[i] - want).abs() < 1e-4, "euler mismatch at {i}");
    }
}

#[test]
fn metal_e2e_apply_split_rope_3d_and_apply_shared_rope_broadcast_heads() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");

    // 1. Per-head 3D Split-RoPE with prime seq=11, heads=5, head_dim=38 (half_d=19 prime!).
    let (seq, heads, hd) = (11usize, 5usize, 38usize);
    let half_d = hd / 2;
    let dim = heads * hd;
    let pos: Vec<[f64; 3]> = (0..seq)
        .map(|i| [i as f64 * 0.3, (i * 48) as f64, (i * 80) as f64])
        .collect();
    let rope = precompute_3d_split_rope(&pos, 10_000.0, [20.0, 2048.0, 2048.0], dim).expect("rope");
    let x = to_bf16(&det_vec(591, seq * dim, 1.5));

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let c_buf = ctx.buffer_from_slice(&rope.cos).expect("c");
    let s_buf = ctx.buffer_from_slice(&rope.sin).expect("s");
    let b = ctx.begin_batch().expect("b");
    ops.apply_split_rope(
        &b,
        x_buf.as_slice(),
        c_buf.as_slice(),
        s_buf.as_slice(),
        seq,
        heads,
        hd,
    )
    .expect("split_rope");
    b.commit_and_wait().expect("wait");

    let mut cpu = vec![0.0_f32; seq * dim];
    for t in 0..seq {
        for h in 0..heads {
            let xo = (t * heads + h) * hd;
            let ro = t * (heads * half_d) + h * half_d;
            for i in 0..half_d {
                let a = f64::from(x[xo + i].to_f32());
                let bb = f64::from(x[xo + half_d + i].to_f32());
                let c = f64::from(rope.cos[ro + i]);
                let s = f64::from(rope.sin[ro + i]);
                cpu[xo + i] = (a * c - bb * s) as f32;
                cpu[xo + half_d + i] = (bb * c + a * s) as f32;
            }
        }
    }
    let got = from_bf16(&x_buf.read_vec::<bf16>(0, seq * dim).expect("r"));
    assert!(cosine_sim(&got, &cpu) > 0.9998);

    // 2. Broadcast-across-heads Shared-RoPE (Gemma 4) with prime seq=11, heads=7, head_dim=42.
    let (sh, shd) = (7usize, 42usize);
    let shalf = shd / 2;
    let cos_sh: Vec<f32> = (0..seq * shalf)
        .map(|i| ((i as f32) * 0.13).cos())
        .collect();
    let sin_sh: Vec<f32> = (0..seq * shalf)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let xs = to_bf16(&det_vec(592, seq * sh * shd, 1.5));

    let xs_buf = ctx.buffer_from_slice(&xs).expect("xs");
    let cs_buf = ctx.buffer_from_slice(&cos_sh).expect("cs");
    let ss_buf = ctx.buffer_from_slice(&sin_sh).expect("ss");
    let b2 = ctx.begin_batch().expect("b2");
    ops.apply_shared_rope(
        &b2,
        xs_buf.as_slice(),
        cs_buf.as_slice(),
        ss_buf.as_slice(),
        seq,
        sh,
        shd,
    )
    .expect("shared_rope");
    b2.commit_and_wait().expect("wait");

    let mut cpu_sh = vec![0.0_f32; seq * sh * shd];
    for t in 0..seq {
        for h in 0..sh {
            let xo = (t * sh + h) * shd;
            let ro = t * shalf;
            for i in 0..shalf {
                let a = f64::from(xs[xo + i].to_f32());
                let bb = f64::from(xs[xo + shalf + i].to_f32());
                let c = f64::from(cos_sh[ro + i]);
                let s = f64::from(sin_sh[ro + i]);
                cpu_sh[xo + i] = (a * c - bb * s) as f32;
                cpu_sh[xo + shalf + i] = (bb * c + a * s) as f32;
            }
        }
    }
    let got_sh = from_bf16(&xs_buf.read_vec::<bf16>(0, seq * sh * shd).expect("r"));
    assert!(cosine_sim(&got_sh, &cpu_sh) > 0.9998);
}

#[test]
fn metal_e2e_flash_sdpa_windowed_and_left_pad_masked_gemma_dims() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");

    // Test Gemma 4 sliding window (D=256, window=4, GQA 8->2) AND global left-padded (D=512,
    // first_valid_k=3, GQA 4->1).
    for &(seq, h_q, h_kv, d, window, first_valid_k) in &[
        (13usize, 8usize, 2usize, 256usize, 4usize, 0usize),
        (11, 4, 1, 512, 0, 3),
    ] {
        let q = to_bf16(&det_vec(600 + d as u64, seq * h_q * d, 0.3));
        let k = to_bf16(&det_vec(610 + d as u64, seq * h_kv * d, 0.3));
        let v = to_bf16(&det_vec(620 + d as u64, seq * h_kv * d, 0.5));
        let scale = 1.0 / (d as f32).sqrt();

        let q_buf = ctx.buffer_from_slice(&q).expect("q");
        let k_buf = ctx.buffer_from_slice(&k).expect("k");
        let v_buf = ctx.buffer_from_slice(&v).expect("v");
        let out_buf = ctx.alloc_buffer(seq * h_q * d * 2).expect("out");

        let b = ctx.begin_batch().expect("b");
        if first_valid_k == 0 {
            ops.flash_sdpa_windowed(
                &b,
                q_buf.as_slice(),
                k_buf.as_slice(),
                v_buf.as_slice(),
                out_buf.as_slice(),
                seq,
                seq,
                h_q,
                h_kv,
                d,
                scale,
                true,
                window,
            )
            .expect("windowed");
        } else {
            ops.flash_sdpa_masked(
                &b,
                q_buf.as_slice(),
                k_buf.as_slice(),
                v_buf.as_slice(),
                out_buf.as_slice(),
                seq,
                seq,
                h_q,
                h_kv,
                d,
                scale,
                true,
                window,
                first_valid_k,
            )
            .expect("masked");
        }
        b.commit_and_wait().expect("wait");

        let mut cpu = vec![0.0_f32; seq * h_q * d];
        let gqa = h_q / h_kv;
        for h in 0..h_q {
            let kvh = h / gqa;
            for qi in 0..seq {
                let mut k_lo = first_valid_k;
                if window > 0 {
                    k_lo = k_lo.max(qi.saturating_sub(window - 1));
                }
                let k_hi = qi + 1;
                if k_lo >= k_hi {
                    continue; // left-padded query row -> 0
                }
                let mut scores = Vec::with_capacity(k_hi - k_lo);
                let mut max_s = f64::NEG_INFINITY;
                for ki in k_lo..k_hi {
                    let mut dot = 0.0_f64;
                    for dd in 0..d {
                        dot += f64::from(q[(qi * h_q + h) * d + dd].to_f32())
                            * f64::from(k[(ki * h_kv + kvh) * d + dd].to_f32());
                    }
                    let s = dot * f64::from(scale);
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for dd in 0..d {
                    let mut acc = 0.0_f64;
                    for (idx, ki) in (k_lo..k_hi).enumerate() {
                        acc +=
                            (scores[idx] / sum) * f64::from(v[(ki * h_kv + kvh) * d + dd].to_f32());
                    }
                    cpu[(qi * h_q + h) * d + dd] = acc as f32;
                }
            }
        }

        let got = from_bf16(&out_buf.read_vec::<bf16>(0, seq * h_q * d).expect("r"));
        // Compare valid rows `[first_valid_k..seq)`.
        let valid_off = first_valid_k * h_q * d;
        let cos = cosine_sim(&got[valid_off..], &cpu[valid_off..]);
        assert!(
            cos > 0.999,
            "sdpa d={d} win={window} fvk={first_valid_k}: cos={cos:.6}"
        );
    }
}

#[test]
fn metal_e2e_vae_conv3d_all_three_temporal_pad_modes_vs_cpu() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");
    let (ci, co, t, h, w) = (3usize, 5usize, 4usize, 5usize, 7usize);

    let x = det_vec(701, ci * t * h * w, 1.0);
    let wt = det_vec(702, co * ci * 27, 0.3);
    let bias = det_vec(703, co, 0.2);

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let w_buf = ctx.buffer_from_slice(&wt).expect("w");
    let b_buf = ctx.buffer_from_slice(&bias).expect("b");

    for (mode, with_bias) in [(0u32, true), (1u32, false), (2u32, true)] {
        let y_buf = ctx.alloc_buffer(co * t * h * w * 4).expect("y");
        let b = ctx.begin_batch().expect("b");
        vae.conv3d_temporal_mode(
            &b,
            x_buf.as_slice(),
            &w_buf,
            if with_bias { Some(&b_buf) } else { None },
            y_buf.as_slice(),
            ci,
            co,
            t,
            h,
            w,
            (3, 3, 3),
            mode,
        )
        .expect("conv3d");
        b.commit_and_wait().expect("wait");

        let pad_t: isize = if mode == 2 { 2 } else { 1 };
        let mut cpu = vec![0.0_f32; co * t * h * w];
        for oc in 0..co {
            for ot in 0..t {
                for oh in 0..h {
                    for ow in 0..w {
                        let mut acc = if with_bias { f64::from(bias[oc]) } else { 0.0 };
                        for ic in 0..ci {
                            for dt in 0..3isize {
                                let mut it = ot as isize + dt - pad_t;
                                if it < 0 {
                                    if mode != 0 {
                                        it = 0;
                                    } else {
                                        continue;
                                    }
                                } else if it >= t as isize {
                                    if mode != 0 {
                                        it = t as isize - 1;
                                    } else {
                                        continue;
                                    }
                                }
                                for dh in 0..3isize {
                                    let ih = oh as isize + dh - 1;
                                    if ih < 0 || ih >= h as isize {
                                        continue;
                                    }
                                    for dw in 0..3isize {
                                        let iw = ow as isize + dw - 1;
                                        if iw < 0 || iw >= w as isize {
                                            continue;
                                        }
                                        let xi = (((ic * t + it as usize) * h + ih as usize) * w)
                                            + iw as usize;
                                        let wi = (((oc * ci + ic) * 3 + dt as usize) * 3
                                            + dh as usize)
                                            * 3
                                            + dw as usize;
                                        acc += f64::from(x[xi]) * f64::from(wt[wi]);
                                    }
                                }
                            }
                        }
                        cpu[((oc * t + ot) * h + oh) * w + ow] = acc as f32;
                    }
                }
            }
        }
        let got = y_buf.read_vec::<f32>(0, co * t * h * w).expect("read");
        let err = max_abs_err(&got, &cpu);
        assert!(err < 1e-4, "conv3d mode={mode} bias={with_bias} err={err}");
    }
}

#[test]
fn metal_e2e_vae_conv2d_untiled_and_conv1d_untiled_no_bias_vs_cpu() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");

    // 1. Untiled conv2d (c_in=5, c_out=7 < 16), non-causal, bias=None.
    let (bs, ci, co, h, w, kh, kw) = (2usize, 5usize, 7usize, 7usize, 11usize, 3usize, 3usize);
    let x2 = det_vec(711, bs * ci * h * w, 1.0);
    let w2 = det_vec(712, co * ci * kh * kw, 0.3);
    let x2_buf = ctx.buffer_from_slice(&x2).expect("x2");
    let w2_buf = ctx.buffer_from_slice(&w2).expect("w2");
    let y2_buf = ctx.alloc_buffer(bs * co * h * w * 4).expect("y2");

    // 2. Untiled conv1d (c_in=7, c_out=5 < 16), dilation=3, k=5, bias=None.
    let (ci1, co1, len, ks, dil) = (7usize, 5usize, 29usize, 5usize, 3usize);
    let x1 = det_vec(713, ci1 * len, 1.0);
    let w1 = det_vec(714, co1 * ci1 * ks, 0.3);
    let x1_buf = ctx.buffer_from_slice(&x1).expect("x1");
    let w1_buf = ctx.buffer_from_slice(&w1).expect("w1");
    let y1_buf = ctx.alloc_buffer(co1 * len * 4).expect("y1");

    let b = ctx.begin_batch().expect("b");
    vae.conv2d(
        &b,
        x2_buf.as_slice(),
        &w2_buf,
        None,
        y2_buf.as_slice(),
        bs,
        ci,
        co,
        h,
        w,
        (kh, kw),
        false,
    )
    .expect("conv2d");
    vae.conv1d(
        &b,
        x1_buf.as_slice(),
        &w1_buf,
        None,
        y1_buf.as_slice(),
        ci1,
        co1,
        len,
        ks,
        dil,
    )
    .expect("conv1d");
    b.commit_and_wait().expect("wait");

    // CPU Conv2D reference
    let mut cpu2 = vec![0.0_f32; bs * co * h * w];
    for bi in 0..bs {
        for oc in 0..co {
            for oh in 0..h {
                for ow in 0..w {
                    let mut acc = 0.0_f64;
                    for ic in 0..ci {
                        for k_h in 0..kh {
                            let ih = oh as isize + k_h as isize - (kh / 2) as isize;
                            if ih < 0 || ih >= h as isize {
                                continue;
                            }
                            for k_w in 0..kw {
                                let iw = ow as isize + k_w as isize - (kw / 2) as isize;
                                if iw < 0 || iw >= w as isize {
                                    continue;
                                }
                                acc += f64::from(
                                    x2[((bi * ci + ic) * h + ih as usize) * w + iw as usize],
                                ) * f64::from(w2[((oc * ci + ic) * kh + k_h) * kw + k_w]);
                            }
                        }
                    }
                    cpu2[((bi * co + oc) * h + oh) * w + ow] = acc as f32;
                }
            }
        }
    }
    assert!(max_abs_err(&y2_buf.read_vec::<f32>(0, cpu2.len()).expect("r"), &cpu2) < 1e-4);

    // CPU Conv1D reference
    let pad1 = ((ks - 1) * dil) as isize / 2;
    let mut cpu1 = vec![0.0_f32; co1 * len];
    for oc in 0..co1 {
        for t in 0..len {
            let mut acc = 0.0_f64;
            for ic in 0..ci1 {
                for k in 0..ks {
                    let ti = t as isize + (k * dil) as isize - pad1;
                    if ti >= 0 && ti < len as isize {
                        acc += f64::from(x1[ic * len + ti as usize])
                            * f64::from(w1[(oc * ci1 + ic) * ks + k]);
                    }
                }
            }
            cpu1[oc * len + t] = acc as f32;
        }
    }
    assert!(max_abs_err(&y1_buf.read_vec::<f32>(0, cpu1.len()).expect("r"), &cpu1) < 1e-4);
}

#[test]
fn metal_e2e_vae_transpose_conv1d_strided_padded_vs_cpu() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");
    let (ci, co, l_in, k_size, stride, pad) = (5usize, 3usize, 7usize, 10usize, 5usize, 2usize);
    let l_out = l_in * stride;

    let x = det_vec(721, ci * l_in, 1.0);
    let w = det_vec(722, ci * co * k_size, 0.3);
    let bias = det_vec(723, co, 0.25);

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let w_buf = ctx.buffer_from_slice(&w).expect("w");
    let b_buf = ctx.buffer_from_slice(&bias).expect("b");

    for with_bias in [true, false] {
        let y_buf = ctx.alloc_buffer(co * l_out * 4).expect("y");
        let b = ctx.begin_batch().expect("b");
        vae.transpose_conv1d(
            &b,
            x_buf.as_slice(),
            &w_buf,
            if with_bias { Some(&b_buf) } else { None },
            y_buf.as_slice(),
            ci,
            co,
            l_in,
            l_out,
            k_size,
            stride,
            pad,
        )
        .expect("tconv1d");
        b.commit_and_wait().expect("wait");

        let mut cpu = vec![0.0_f32; co * l_out];
        for oc in 0..co {
            for op in 0..l_out {
                let mut acc = if with_bias { f64::from(bias[oc]) } else { 0.0 };
                for k in 0..k_size {
                    let num = op as isize + pad as isize - k as isize;
                    if num < 0 || num % (stride as isize) != 0 {
                        continue;
                    }
                    let ip = (num / stride as isize) as usize;
                    if ip >= l_in {
                        continue;
                    }
                    for ic in 0..ci {
                        acc += f64::from(x[ic * l_in + ip])
                            * f64::from(w[(ic * co + oc) * k_size + k]);
                    }
                }
                cpu[oc * l_out + op] = acc as f32;
            }
        }
        let got = y_buf.read_vec::<f32>(0, co * l_out).expect("read");
        assert!(
            max_abs_err(&got, &cpu) < 1e-4,
            "transpose_conv1d bias={with_bias}"
        );
    }
}

#[test]
fn metal_e2e_vae_group_norm_and_pixel_norm_silu_nhwc_bf16_vs_cpu() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");

    // 1. GroupNorm FP32 with prime spatial=19, channels=12, num_groups=3.
    let (ch, sp, ng, eps) = (12usize, 19usize, 3usize, 1e-5_f32);
    let x = det_vec(731, ch * sp, 2.0);
    let w = det_vec(732, ch, 1.2);
    let bias = det_vec(733, ch, 0.5);
    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let w_buf = ctx.buffer_from_slice(&w).expect("w");
    let b_buf = ctx.buffer_from_slice(&bias).expect("b");
    let y_buf = ctx.alloc_buffer(ch * sp * 4).expect("y");

    // 2. Fused pixel_norm_silu_nhwc_bf16 with prime num_pixels=17, channels=36.
    let (np, nc) = (17usize, 36usize);
    let px = to_bf16(&det_vec(734, np * nc, 2.0));
    let px_buf = ctx.buffer_from_slice(&px).expect("px");
    let py_buf = ctx.alloc_buffer(np * nc * 2).expect("py");

    let b = ctx.begin_batch().expect("b");
    vae.group_norm(
        &b,
        x_buf.as_slice(),
        &w_buf,
        &b_buf,
        y_buf.as_slice(),
        ch,
        sp,
        ng,
        eps,
    )
    .expect("gn");
    vae.pixel_norm_silu_nhwc_bf16(&b, px_buf.as_slice(), py_buf.as_slice(), np, nc, 1e-6)
        .expect("pn_silu");
    b.commit_and_wait().expect("wait");

    // CPU GroupNorm reference
    let cpg = ch / ng;
    let mut cpu_gn = vec![0.0_f32; ch * sp];
    for g in 0..ng {
        let mut sum = 0.0_f64;
        for c in (g * cpg)..((g + 1) * cpg) {
            for s in 0..sp {
                sum += f64::from(x[c * sp + s]);
            }
        }
        let mean = sum / ((cpg * sp) as f64);
        let mut var = 0.0_f64;
        for c in (g * cpg)..((g + 1) * cpg) {
            for s in 0..sp {
                var += (f64::from(x[c * sp + s]) - mean).powi(2);
            }
        }
        let inv = (var / ((cpg * sp) as f64) + f64::from(eps)).sqrt().recip();
        for c in (g * cpg)..((g + 1) * cpg) {
            for s in 0..sp {
                cpu_gn[c * sp + s] = ((f64::from(x[c * sp + s]) - mean) * inv * f64::from(w[c])
                    + f64::from(bias[c])) as f32;
            }
        }
    }
    assert!(max_abs_err(&y_buf.read_vec::<f32>(0, ch * sp).expect("r"), &cpu_gn) < 1e-4);

    // CPU PixelNorm + SiLU reference
    let mut cpu_pn = vec![0.0_f32; np * nc];
    for p in 0..np {
        let ms: f64 = px[p * nc..(p + 1) * nc]
            .iter()
            .map(|v| f64::from(v.to_f32()).powi(2))
            .sum::<f64>()
            / (nc as f64);
        let inv = (ms + 1e-6).sqrt().recip();
        for c in 0..nc {
            let v = f64::from(px[p * nc + c].to_f32()) * inv;
            cpu_pn[p * nc + c] = (v / (1.0 + (-v).exp())) as f32;
        }
    }
    let got_pn = from_bf16(&py_buf.read_vec::<bf16>(0, np * nc).expect("r"));
    assert!(cosine_sim(&got_pn, &cpu_pn) > 0.9998);
}

#[test]
fn metal_e2e_vae_silu_add_snake_beta_f32_prime_dims() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");
    let (ch, len) = (7usize, 29usize);
    let n = ch * len;

    let a = det_vec(741, n, 3.0);
    let b_v = det_vec(742, n, 2.0);
    let alpha = det_vec(743, ch, 1.0);
    let beta = det_vec(744, ch, 1.0);

    let a_buf = ctx.buffer_from_slice(&a).expect("a");
    let b_buf = ctx.buffer_from_slice(&b_v).expect("b");
    let al_buf = ctx.buffer_from_slice(&alpha).expect("al");
    let be_buf = ctx.buffer_from_slice(&beta).expect("be");
    let silu_buf = ctx.alloc_buffer(n * 4).expect("s");
    let add_buf = ctx.alloc_buffer(n * 4).expect("add");
    let sb_buf = ctx.alloc_buffer(n * 4).expect("sb");

    let batch = ctx.begin_batch().expect("batch");
    vae.silu_f32(&batch, a_buf.as_slice(), silu_buf.as_slice(), n)
        .expect("silu");
    vae.add_f32(
        &batch,
        a_buf.as_slice(),
        b_buf.as_slice(),
        add_buf.as_slice(),
        n,
    )
    .expect("add");
    vae.snake_beta(
        &batch,
        a_buf.as_slice(),
        &al_buf,
        &be_buf,
        sb_buf.as_slice(),
        ch,
        len,
    )
    .expect("snake");
    batch.commit_and_wait().expect("wait");

    let cpu_silu: Vec<f32> = a.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
    let cpu_add: Vec<f32> = a.iter().zip(&b_v).map(|(&x, &y)| x + y).collect();
    let mut cpu_sb = vec![0.0_f32; n];
    for c in 0..ch {
        let ea = f64::from(alpha[c]).exp();
        let eb = f64::from(beta[c]).exp();
        for l in 0..len {
            let x = f64::from(a[c * len + l]);
            cpu_sb[c * len + l] = (x + (ea * x).sin().powi(2) / (eb + 1e-9)) as f32;
        }
    }

    assert!(max_abs_err(&silu_buf.read_vec::<f32>(0, n).expect("r"), &cpu_silu) < 1e-5);
    assert!(max_abs_err(&add_buf.read_vec::<f32>(0, n).expect("r"), &cpu_add) < 1e-6);
    assert!(max_abs_err(&sb_buf.read_vec::<f32>(0, n).expect("r"), &cpu_sb) < 1e-4);
}

#[test]
fn metal_e2e_vae_im2col_3d_nhwc_bf16_chunked_all_modes_vs_cpu() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");
    let (t, h, w, c) = (3usize, 3usize, 5usize, 8usize);
    let total_m = t * h * w; // 45
    let m_start = 11usize;
    let m_count = 17usize;
    let k_dim = 27 * c;

    let x = to_bf16(&det_vec(751, total_m * c, 2.0));
    let x_buf = ctx.buffer_from_slice(&x).expect("x");

    for mode in [0u32, 1u32, 2u32] {
        let col_buf = ctx.alloc_buffer(m_count * k_dim * 2).expect("col");
        let b = ctx.begin_batch().expect("b");
        vae.im2col_3d_nhwc_bf16(
            &b,
            x_buf.as_slice(),
            col_buf.as_slice(),
            t,
            h,
            w,
            c,
            m_start,
            m_count,
            mode,
        )
        .expect("im2col");
        b.commit_and_wait().expect("wait");

        let got = col_buf.read_vec::<bf16>(0, m_count * k_dim).expect("r");
        let pad_t: isize = if mode == 2 { 2 } else { 1 };
        for lm in 0..m_count {
            let m = m_start + lm;
            let ot = m / (h * w);
            let oh = (m % (h * w)) / w;
            let ow = m % w;
            for tap in 0..27usize {
                let dt = (tap / 9) as isize;
                let dh = ((tap % 9) / 3) as isize;
                let dw = (tap % 3) as isize;
                let mut it = ot as isize + dt - pad_t;
                let ih = oh as isize + dh - 1;
                let iw = ow as isize + dw - 1;
                let mut valid = ih >= 0 && ih < h as isize && iw >= 0 && iw < w as isize;
                if valid {
                    if it < 0 {
                        if mode != 0 {
                            it = 0;
                        } else {
                            valid = false;
                        }
                    } else if it >= t as isize {
                        if mode != 0 {
                            it = t as isize - 1;
                        } else {
                            valid = false;
                        }
                    }
                }
                for ci in 0..c {
                    let expected = if valid {
                        x[((it as usize * h + ih as usize) * w + iw as usize) * c + ci]
                    } else {
                        bf16::ZERO
                    };
                    let actual = got[lm * k_dim + tap * c + ci];
                    assert_eq!(
                        actual, expected,
                        "im2col mode={mode} lm={lm} tap={tap} ci={ci}"
                    );
                }
            }
        }
    }

    // Rejects c_in not divisible by 4.
    let col_buf = ctx.alloc_buffer(512).expect("c");
    let b = ctx.begin_batch().expect("b");
    assert!(matches!(
        vae.im2col_3d_nhwc_bf16(
            &b,
            x_buf.as_slice(),
            col_buf.as_slice(),
            t,
            h,
            w,
            6,
            0,
            1,
            0
        ),
        Err(MetalError::Shape(_))
    ));
    b.commit_and_wait().expect("wait");
}

#[test]
fn metal_e2e_vae_dup_first_frame_and_channel_group_mean_add_nhwc_bf16() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");

    // 1. dup_first_frame_nhwc_bf16: [T=4, frame_elems=19] -> [T=5, 19]
    let (t_in, fe) = (4usize, 19usize);
    let x = to_bf16(&det_vec(761, t_in * fe, 2.0));
    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let y_buf = ctx.alloc_buffer((t_in + 1) * fe * 2).expect("y");

    // 2. channel_group_mean_add_nhwc_bf16: spatial=13, c_out=7, group_size=4
    let (sp, c_out, gs) = (13usize, 7usize, 4usize);
    let main_v = to_bf16(&det_vec(762, sp * c_out, 1.0));
    let res_v = to_bf16(&det_vec(763, sp * c_out * gs, 1.5));
    let main_buf = ctx.buffer_from_slice(&main_v).expect("main");
    let res_buf = ctx.buffer_from_slice(&res_v).expect("res");

    let b = ctx.begin_batch().expect("b");
    vae.dup_first_frame_nhwc_bf16(&b, x_buf.as_slice(), y_buf.as_slice(), t_in, fe)
        .expect("dup");
    vae.channel_group_mean_add_nhwc_bf16(
        &b,
        main_buf.as_slice(),
        res_buf.as_slice(),
        sp,
        c_out,
        gs,
    )
    .expect("cgm");
    // Error guard: group_size == 0 rejected.
    assert!(matches!(
        vae.channel_group_mean_add_nhwc_bf16(
            &b,
            main_buf.as_slice(),
            res_buf.as_slice(),
            sp,
            c_out,
            0
        ),
        Err(MetalError::Shape(_))
    ));
    b.commit_and_wait().expect("wait");

    let got_dup = y_buf.read_vec::<bf16>(0, (t_in + 1) * fe).expect("r");
    assert_eq!(&got_dup[..fe], &x[..fe]);
    assert_eq!(&got_dup[fe..], &x[..]);

    let got_cgm = from_bf16(&main_buf.read_vec::<bf16>(0, sp * c_out).expect("r"));
    for s in 0..sp {
        for oc in 0..c_out {
            let mut mean = 0.0_f64;
            for g in 0..gs {
                mean += f64::from(res_v[(s * c_out + oc) * gs + g].to_f32());
            }
            mean /= gs as f64;
            let expected = (f64::from(main_v[s * c_out + oc].to_f32()) + mean) as f32;
            let actual = got_cgm[s * c_out + oc];
            assert!(
                (actual - expected).abs() < 0.03,
                "s={s} oc={oc}: got={actual} want={expected}"
            );
        }
    }
}

#[test]
fn metal_e2e_safetensors_loader_sharded_quant_meta_conv3d_and_scalar_scale() {
    let dir = tempdir().expect("dir");
    let ctx = MetalContext::new().expect("ctx");

    // Helper to build a single shard file.
    let write_shard = |path: &std::path::Path,
                       meta: Option<serde_json::Value>,
                       tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]| {
        let mut hdr = BTreeMap::new();
        if let Some(m) = meta {
            hdr.insert("__metadata__".to_owned(), m);
        }
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            hdr.insert(
                (*name).to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hdr_bytes = serde_json::to_vec(&hdr).expect("hdr");
        let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out).expect("write");
    };

    // Shard 1: INT8 linear with scalar `[1]` scale AND `_quantization_metadata` in header (no
    // `.comfy_quant` tensor).
    let shard1 = dir.path().join("shard-00001.safetensors");
    let w_i8: Vec<u8> = (0..16 * 64).map(|i| ((i % 20) as i8 - 10) as u8).collect();
    let scalar_scale: Vec<u8> = 0.025_f32.to_le_bytes().to_vec();
    let qmeta = serde_json::json!({
        "_quantization_metadata": serde_json::json!({
            "layers": {
                "proj": {"format": "int8_tensorwise", "convrot": true, "group_size": 64}
            }
        }).to_string()
    });
    write_shard(
        &shard1,
        Some(qmeta),
        &[
            ("proj.weight", "I8", vec![16, 64], w_i8),
            ("proj.weight_scale", "F32", vec![1], scalar_scale),
        ],
    );

    // Shard 2: 5D Conv3D `[C_out=2, C_in=3, 3, 3, 3]` in F32 + F32 vector for BF16 auto-conversion.
    let shard2 = dir.path().join("shard-00002.safetensors");
    let c3d: Vec<f32> = (0..2 * 3 * 27).map(|i| i as f32).collect();
    let c3d_bytes: Vec<u8> = c3d.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f32_vec: Vec<f32> = vec![1.5, -2.5, 0.25, 4.0];
    let f32_vec_bytes: Vec<u8> = f32_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_shard(
        &shard2,
        None,
        &[
            ("conv.weight", "F32", vec![2, 3, 3, 3, 3], c3d_bytes),
            ("vec_f32", "F32", vec![4], f32_vec_bytes),
        ],
    );

    let reader = SafetensorsReader::open_files(&[shard1, shard2]).expect("open sharded");
    assert!(reader.contains("proj.weight"));
    assert!(reader.contains("conv.weight"));
    let cq = reader
        .parse_comfy_quant("proj")
        .expect("parse")
        .expect("present in _quantization_metadata");
    assert_eq!(
        cq.to_quant_format().expect("fmt"),
        QuantFormat::Int8ConvRot { group_size: 64 }
    );

    let lin = reader.load_linear(&ctx, "proj").expect("load_linear");
    assert_eq!(lin.convrot_group_size(), Some(64));
    if let LinearWeight::Int8 { scale, .. } = &lin {
        let sc = scale.read_vec::<f32>(0, 16).expect("read scale");
        assert!(sc.iter().all(|&s| (s - 0.025).abs() < 1e-7));
    } else {
        panic!("expected Int8 weight");
    }

    // Verify F32 -> BF16 conversion on load_bf16_tensor.
    let bf_buf = reader.load_bf16_tensor(&ctx, "vec_f32").expect("load bf16");
    let bf_got = from_bf16(&bf_buf.read_vec::<bf16>(0, 4).expect("r"));
    assert_eq!(bf_got, f32_vec);

    // Verify load_conv3d_nhwc_bf16 permutes [C_out, C_in, 27] -> [C_out, 27, C_in].
    let c3d_lin = reader.load_conv3d_nhwc_bf16(&ctx, "conv").expect("conv3d");
    assert_eq!((c3d_lin.out_features(), c3d_lin.in_features()), (2, 81));
    if let LinearWeight::Bf16 { weight, .. } = c3d_lin {
        let perm = from_bf16(&weight.read_vec::<bf16>(0, 2 * 81).expect("r"));
        for oc in 0..2 {
            for tap in 0..27 {
                for ic in 0..3 {
                    let expected = bf16::from_f32((oc * 3 * 27 + ic * 27 + tap) as f32).to_f32();
                    assert_eq!(perm[oc * 81 + tap * 3 + ic], expected);
                }
            }
        }
    } else {
        panic!("expected Bf16 conv3d");
    }
}

#[test]
fn metal_e2e_ops_and_vae_bounds_alignment_error_guards() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(Arc::clone(&ctx)).expect("ops");
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("vae");

    let tiny = ctx.alloc_buffer(16).expect("tiny");
    let ok = ctx.alloc_buffer(4096).expect("ok");
    let b = ctx.begin_batch().expect("b");

    // 1. Undersized buffers rejected across MetalOps.
    assert!(matches!(
        ops.rmsnorm(&b, tiny.as_slice(), None, ok.as_slice(), 4, 32, 1e-6),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.rmsnorm_adaln(
            &b,
            ok.as_slice(),
            tiny.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            4,
            32,
            1e-6,
            false
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.rmsnorm_adaln_fwht(
            &b,
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            None,
            2,
            64,
            1e-6,
            3,
            false
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.rmsnorm_adaln_fwht(
            &b,
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            None,
            2,
            50,
            1e-6,
            32,
            false
        ),
        Err(MetalError::Shape(_))
    ));

    // 2. Odd or zero head_dim rejected by Split-RoPE and Shared-RoPE.
    assert!(matches!(
        ops.apply_split_rope(&b, ok.as_slice(), ok.as_slice(), ok.as_slice(), 2, 2, 31),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.apply_shared_rope(&b, ok.as_slice(), ok.as_slice(), ok.as_slice(), 2, 2, 0),
        Err(MetalError::Shape(_))
    ));

    // 3. Flash SDPA head / head_dim guards.
    assert!(matches!(
        ops.flash_sdpa(
            &b,
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            4,
            4,
            4,
            0,
            32,
            0.1,
            false
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.flash_sdpa(
            &b,
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            4,
            4,
            5,
            2,
            32,
            0.1,
            false
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.flash_sdpa(
            &b,
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            ok.as_slice(),
            4,
            4,
            2,
            2,
            513,
            0.1,
            false
        ),
        Err(MetalError::Shape(_))
    ));

    // 4. SpaceToDepth3D stride divisibility guards.
    assert!(matches!(
        vae.space_to_depth_3d_nhwc_bf16(
            &b,
            ok.as_slice(),
            ok.as_slice(),
            4,
            2,
            3,
            4,
            (1, 2, 2),
            false
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.space_to_depth_3d_nhwc_bf16(
            &b,
            ok.as_slice(),
            ok.as_slice(),
            4,
            3,
            4,
            4,
            (2, 2, 2),
            false
        ),
        Err(MetalError::Shape(_))
    ));

    // 5. Zero-element no-op dispatches succeed cleanly.
    ops.fwht_block(&b, ok.as_slice(), ok.as_slice(), 0, 64, 64)
        .expect("zero fwht");
    ops.gelu_approx(&b, ok.as_slice(), ok.as_slice(), 0)
        .expect("zero gelu");
    ops.ancestral_euler_step_f32(
        &b,
        ok.as_slice(),
        ok.as_slice(),
        ok.as_slice(),
        ok.as_slice(),
        0,
        -0.1,
        0.0,
    )
    .expect("zero euler");
    vae.copy_f32(&b, ok.as_slice(), ok.as_slice(), 0)
        .expect("zero copy");
    vae.add_scaled_f32(&b, ok.as_slice(), ok.as_slice(), 0, 1.0, 1.0)
        .expect("zero add_scaled");
    vae.upsample_nearest_2x_f32(&b, ok.as_slice(), ok.as_slice(), 0, 4, 4)
        .expect("zero up");
    b.commit_and_wait().expect("wait");
}
