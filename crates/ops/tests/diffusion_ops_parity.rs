//! Numerical parity tests for [`tensa_ops::SharedDiffusionOps`] across CPU (`CpuContext`) and
//! Apple Metal GPU (`MetalContext`) against independent FP64 reference implementations
//! (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::cast_precision_loss)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, Placement};
use tensa_ops::SharedDiffusionOps;

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f32) / ((1_u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn from_bf16(v: &[bf16]) -> Vec<f32> {
    v.iter().map(|&x| x.to_f32()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[allow(clippy::too_many_arguments)]
fn ref_adaln_f64(
    x: &[bf16],
    shift: &[bf16],
    scale: &[bf16],
    num_tokens: usize,
    hidden_dim: usize,
    broadcast_cond: bool,
    use_rmsnorm: bool,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_tokens * hidden_dim];
    let d_f = hidden_dim as f64;
    for t in 0..num_tokens {
        let base = t * hidden_dim;
        let cbase = if broadcast_cond { 0 } else { base };
        let (mean, inv_std) = if use_rmsnorm {
            let sq: f64 = (0..hidden_dim)
                .map(|j| {
                    let v = f64::from(x[base + j].to_f32());
                    v * v
                })
                .sum();
            (0.0_f64, 1.0 / (sq / d_f + f64::from(eps)).sqrt())
        } else {
            let sum: f64 = (0..hidden_dim)
                .map(|j| f64::from(x[base + j].to_f32()))
                .sum();
            let mean = sum / d_f;
            let var: f64 = (0..hidden_dim)
                .map(|j| {
                    let diff = f64::from(x[base + j].to_f32()) - mean;
                    diff * diff
                })
                .sum();
            (mean, 1.0 / (var / d_f + f64::from(eps)).sqrt())
        };
        for j in 0..hidden_dim {
            let nx = (f64::from(x[base + j].to_f32()) - mean) * inv_std;
            let sc = f64::from(scale[cbase + j].to_f32());
            let sh = f64::from(shift[cbase + j].to_f32());
            out[base + j] = bf16::from_f32((nx * (1.0 + sc) + sh) as f32).to_f32();
        }
    }
    out
}

fn ref_gated_residual_f64(
    residual: &[bf16],
    x: &[bf16],
    gate: &[bf16],
    num_tokens: usize,
    hidden_dim: usize,
    broadcast_gate: bool,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        let base = t * hidden_dim;
        let gbase = if broadcast_gate { 0 } else { base };
        for j in 0..hidden_dim {
            let r = f64::from(residual[base + j].to_f32());
            let xv = f64::from(x[base + j].to_f32());
            let g = f64::from(gate[gbase + j].to_f32());
            out[base + j] = bf16::from_f32((r + g * xv) as f32).to_f32();
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_rope_nd_f64(
    x: &[bf16],
    pos_ids: &[i32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    axis_dims: [u32; 3],
    interleaved: bool,
    theta: f32,
) -> Vec<f32> {
    let mut out: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let d0 = axis_dims[0] as usize;
    let d1 = axis_dims[1] as usize;
    let d2 = axis_dims[2] as usize;
    let axes = [
        (0usize, d0, 0usize),
        (1usize, d1, 2 * d0),
        (2usize, d2, 2 * (d0 + d1)),
    ];

    for tok in 0..num_tokens {
        let coords = [pos_ids[tok * 3], pos_ids[tok * 3 + 1], pos_ids[tok * 3 + 2]];
        for h in 0..num_heads {
            let base = (tok * num_heads + h) * head_dim;
            for &(axis, axis_d, axis_base) in &axes {
                if axis_d == 0 {
                    continue;
                }
                let pos = f64::from(coords[axis]);
                for i in 0..axis_d {
                    let inv_freq = f64::from(theta).powf(-(i as f64) / (axis_d as f64));
                    let (s, c) = (pos * inv_freq).sin_cos();
                    let (p0, p1) = if interleaved {
                        (base + axis_base + 2 * i, base + axis_base + 2 * i + 1)
                    } else {
                        (base + axis_base + i, base + axis_base + axis_d + i)
                    };
                    let x0 = f64::from(x[p0].to_f32());
                    let x1 = f64::from(x[p1].to_f32());
                    out[p0] = bf16::from_f32((x0 * c - x1 * s) as f32).to_f32();
                    out[p1] = bf16::from_f32((x0 * s + x1 * c) as f32).to_f32();
                }
            }
        }
    }
    out
}

fn ref_timestep_sinusoidal_f64(
    timesteps: &[f32],
    dim: usize,
    max_period: f32,
    time_scale: f32,
) -> Vec<f32> {
    let half_d = dim / 2;
    let log_mp = f64::from(max_period).ln();
    let mut out = vec![0.0_f32; timesteps.len() * dim];
    for (b, &t) in timesteps.iter().enumerate() {
        let base = b * dim;
        let scaled = f64::from(t) * f64::from(time_scale);
        for i in 0..half_d {
            let freq = (-log_mp * (i as f64) / (half_d as f64)).exp();
            let (s, c) = (scaled * freq).sin_cos();
            out[base + i] = c as f32;
            out[base + half_d + i] = s as f32;
        }
        if !dim.is_multiple_of(2) {
            out[base + dim - 1] = 0.0;
        }
    }
    out
}

fn verify_all_diffusion_ops<B: Backend>(dev: &Arc<B>, ops: &SharedDiffusionOps<B>) {
    // 1. adaln_modulate_bf16: LayerNorm + RMSNorm x broadcast + per-token x aligned + unaligned D
    for &(num_tokens, hidden_dim, broadcast_cond, use_rmsnorm) in &[
        (13usize, 300usize, true, false),
        (17, 512, false, false),
        (11, 256, true, true),
        (19, 384, false, true),
    ] {
        // Add a +12.0 DC bias to verify LayerNorm does not suffer catastrophic cancellation.
        let mut x_raw = det_vec(num_tokens * hidden_dim, 101 + hidden_dim as u64, 1.5);
        for v in &mut x_raw {
            *v += 12.0;
        }
        let cond_rows = if broadcast_cond { 1 } else { num_tokens };
        let x = to_bf16(&x_raw);
        let shift = to_bf16(&det_vec(cond_rows * hidden_dim, 202, 0.4));
        let scale = to_bf16(&det_vec(cond_rows * hidden_dim, 303, 0.35));
        let eps = 1e-6_f32;

        let x_buf = dev.buffer_from_slice(&x).expect("upload x");
        let sh_buf = dev.buffer_from_slice(&shift).expect("upload shift");
        let sc_buf = dev.buffer_from_slice(&scale).expect("upload scale");
        let y_buf = dev
            .alloc_zeroed_buffer(x.len() * 2, Placement::Host)
            .expect("alloc y");

        let mut batch = dev.begin_batch().expect("batch");
        ops.adaln_modulate_bf16(
            &mut batch,
            x_buf.view(),
            sh_buf.view(),
            sc_buf.view(),
            y_buf.view(),
            num_tokens,
            hidden_dim,
            broadcast_cond,
            use_rmsnorm,
            eps,
        )
        .expect("adaln_modulate_bf16");
        batch.commit_and_wait().expect("commit");

        let got = from_bf16(&y_buf.to_vec::<bf16>().expect("read y"));
        let expected = ref_adaln_f64(
            &x,
            &shift,
            &scale,
            num_tokens,
            hidden_dim,
            broadcast_cond,
            use_rmsnorm,
            eps,
        );
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff <= 3e-2,
            "adaln_modulate_bf16 mismatch on {} (T={num_tokens}, D={hidden_dim}, \
             bc={broadcast_cond}, rms={use_rmsnorm}): max_diff={diff}",
            B::NAME
        );

        // Verify in-place aliasing `y == x` produces bit-identical results.
        let mut batch_ip = dev.begin_batch().expect("batch in-place");
        ops.adaln_modulate_bf16(
            &mut batch_ip,
            x_buf.view(),
            sh_buf.view(),
            sc_buf.view(),
            x_buf.view(),
            num_tokens,
            hidden_dim,
            broadcast_cond,
            use_rmsnorm,
            eps,
        )
        .expect("adaln in-place");
        batch_ip.commit_and_wait().expect("commit in-place");
        let got_ip = from_bf16(&x_buf.to_vec::<bf16>().expect("read y in-place"));
        assert_eq!(got, got_ip, "adaln in-place must match out-of-place");
    }

    // 2. gated_residual_add_bf16: broadcast + per-token + in-place
    for &(num_tokens, hidden_dim, broadcast_gate) in
        &[(9usize, 260usize, true), (15, 512, false), (7, 128, true)]
    {
        let residual = to_bf16(&det_vec(num_tokens * hidden_dim, 401, 1.2));
        let x = to_bf16(&det_vec(num_tokens * hidden_dim, 402, 0.9));
        let gate_rows = if broadcast_gate { 1 } else { num_tokens };
        let gate = to_bf16(&det_vec(gate_rows * hidden_dim, 403, 0.5));

        let r_buf = dev.buffer_from_slice(&residual).expect("upload r");
        let x_buf = dev.buffer_from_slice(&x).expect("upload x");
        let g_buf = dev.buffer_from_slice(&gate).expect("upload g");
        let out_buf = dev
            .alloc_zeroed_buffer(residual.len() * 2, Placement::Host)
            .expect("alloc out");

        let mut batch = dev.begin_batch().expect("batch");
        ops.gated_residual_add_bf16(
            &mut batch,
            r_buf.view(),
            x_buf.view(),
            g_buf.view(),
            out_buf.view(),
            num_tokens,
            hidden_dim,
            broadcast_gate,
        )
        .expect("gated_residual_add_bf16");
        batch.commit_and_wait().expect("commit");

        let got = from_bf16(&out_buf.to_vec::<bf16>().expect("read out"));
        let expected =
            ref_gated_residual_f64(&residual, &x, &gate, num_tokens, hidden_dim, broadcast_gate);
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff <= 2e-2,
            "gated_residual_add_bf16 mismatch on {} (T={num_tokens}, D={hidden_dim}, \
             bc={broadcast_gate}): max_diff={diff}",
            B::NAME
        );

        // In-place aliasing `out == residual`.
        let mut batch_ip = dev.begin_batch().expect("batch in-place");
        ops.gated_residual_add_bf16(
            &mut batch_ip,
            r_buf.view(),
            x_buf.view(),
            g_buf.view(),
            r_buf.view(),
            num_tokens,
            hidden_dim,
            broadcast_gate,
        )
        .expect("gated residual in-place");
        batch_ip.commit_and_wait().expect("commit in-place");
        let got_ip = from_bf16(&r_buf.to_vec::<bf16>().expect("read in-place"));
        assert_eq!(got, got_ip, "gated_residual_add in-place mismatch");
    }

    // 3. rope_nd_bf16: 2D partial RoPE + 3D FLUX/Wan full RoPE (interleaved & half-split)
    let rope_cases = [
        // 2D partial RoPE with tail passthrough (2*(0+24+24) = 96 < 128)
        (
            12usize,
            6usize,
            128usize,
            [0u32, 24, 24],
            true,
            10_000.0_f32,
        ),
        (12, 6, 128, [0, 24, 24], false, 10_000.0_f32),
        // 3D FLUX / Wan full RoPE (2*(8+28+28) = 128)
        (16, 4, 128, [8, 28, 28], true, 10_000.0_f32),
        (16, 4, 128, [8, 28, 28], false, 100_000.0_f32),
    ];
    for &(num_tokens, num_heads, head_dim, axis_dims, interleaved, theta) in &rope_cases {
        let x = to_bf16(&det_vec(num_tokens * num_heads * head_dim, 501, 1.0));
        // Non-trivial 3D coordinates including zero text prefix, negative offsets, and grid coords.
        let mut pos_ids = Vec::with_capacity(num_tokens * 3);
        for tok in 0..num_tokens {
            if tok < 2 {
                pos_ids.extend_from_slice(&[0_i32, 0, 0]);
            } else {
                let idx = (tok - 2) as i32;
                pos_ids.extend_from_slice(&[idx / 4 - 1, (idx % 4) * 3, (idx * 5) % 11 - 2]);
            }
        }

        let x_buf = dev.buffer_from_slice(&x).expect("upload x");
        let pos_buf = dev.buffer_from_slice(&pos_ids).expect("upload pos");
        let y_buf = dev
            .alloc_zeroed_buffer(x.len() * 2, Placement::Host)
            .expect("alloc y");

        let mut batch = dev.begin_batch().expect("batch");
        ops.rope_nd_bf16(
            &mut batch,
            x_buf.view(),
            pos_buf.view(),
            y_buf.view(),
            num_tokens,
            num_heads,
            head_dim,
            axis_dims,
            interleaved,
            theta,
        )
        .expect("rope_nd_bf16");
        batch.commit_and_wait().expect("commit");

        let got = from_bf16(&y_buf.to_vec::<bf16>().expect("read y"));
        let expected = ref_rope_nd_f64(
            &x,
            &pos_ids,
            num_tokens,
            num_heads,
            head_dim,
            axis_dims,
            interleaved,
            theta,
        );
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff <= 2e-2,
            "rope_nd_bf16 mismatch on {} (axis={axis_dims:?}, interleaved={interleaved}): \
             max_diff={diff}",
            B::NAME
        );

        // Verify tail passthrough channels are bit-exact when partial RoPE is active.
        let rot_end = 2 * (axis_dims[0] + axis_dims[1] + axis_dims[2]) as usize;
        if rot_end < head_dim {
            let y_raw = y_buf.to_vec::<bf16>().expect("read raw y");
            for tok in 0..num_tokens {
                for h in 0..num_heads {
                    let base = (tok * num_heads + h) * head_dim;
                    assert_eq!(
                        &y_raw[base + rot_end..base + head_dim],
                        &x[base + rot_end..base + head_dim],
                        "tail passthrough channels must be bit-identical"
                    );
                }
            }
        }

        // Verify in-place aliasing `y == x`.
        let mut batch_ip = dev.begin_batch().expect("batch in-place");
        ops.rope_nd_bf16(
            &mut batch_ip,
            x_buf.view(),
            pos_buf.view(),
            x_buf.view(),
            num_tokens,
            num_heads,
            head_dim,
            axis_dims,
            interleaved,
            theta,
        )
        .expect("rope_nd in-place");
        batch_ip.commit_and_wait().expect("commit in-place");
        let got_ip = from_bf16(&x_buf.to_vec::<bf16>().expect("read in-place"));
        assert_eq!(got, got_ip, "rope_nd in-place mismatch");
    }

    // 4. timestep_sinusoidal_embed_f32: even + odd dimensions
    let timesteps = [0.0_f32, 0.125, 0.5, 0.875, 1.0];
    for &(dim, max_period, time_scale) in &[
        (256usize, 10_000.0_f32, 1000.0_f32),
        (129, 10_000.0_f32, 1.0_f32),
        (64, 1_000.0_f32, 500.0_f32),
    ] {
        let ts_buf = dev.buffer_from_slice(&timesteps).expect("upload timesteps");
        let out_buf = dev
            .alloc_zeroed_buffer(timesteps.len() * dim * 4, Placement::Host)
            .expect("alloc out");

        let mut batch = dev.begin_batch().expect("batch");
        ops.timestep_sinusoidal_embed_f32(
            &mut batch,
            ts_buf.view(),
            out_buf.view(),
            timesteps.len(),
            dim,
            max_period,
            time_scale,
        )
        .expect("timestep_sinusoidal_embed_f32");
        batch.commit_and_wait().expect("commit");

        let got = out_buf.to_vec::<f32>().expect("read embed");
        let expected = ref_timestep_sinusoidal_f64(&timesteps, dim, max_period, time_scale);
        let diff = max_abs_diff(&got, &expected);
        // At arg = t * time_scale = 1000 rad, 1 FP32 ULP of phase is ~1.2e-4 rad.
        let tol = if time_scale > 10.0 { 1.5e-4 } else { 2e-6 };
        assert!(
            diff < tol,
            "timestep_sinusoidal_embed_f32 mismatch on {} (dim={dim}, scale={time_scale}): \
             max_diff={diff} >= {tol}",
            B::NAME
        );
        // At t = 0: cos(0) = 1.0 for first half, sin(0) = 0.0 for second half.
        let half_d = dim / 2;
        for &c in &got[..half_d] {
            assert!((c - 1.0).abs() < 1e-6);
        }
        for &s in &got[half_d..dim] {
            assert!(s.abs() < 1e-6);
        }
    }

    // 5. Argument validation checks
    let tiny = dev.alloc_zeroed_buffer(4, Placement::Host).expect("tiny");
    let mut batch = dev.begin_batch().expect("batch");
    assert!(matches!(
        ops.adaln_modulate_bf16(
            &mut batch,
            tiny.view(),
            tiny.view(),
            tiny.view(),
            tiny.view(),
            1,
            4,
            true,
            false,
            0.0
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        ops.rope_nd_bf16(
            &mut batch,
            tiny.view(),
            tiny.view(),
            tiny.view(),
            1,
            1,
            8,
            [2, 2, 2], // 2*(2+2+2) = 12 > 8
            true,
            10_000.0
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        ops.timestep_sinusoidal_embed_f32(
            &mut batch,
            tiny.view(),
            tiny.view(),
            1,
            1, // dim < 2
            10_000.0,
            1.0
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
}

#[cfg(feature = "cpu")]
#[test]
fn test_should_match_fp64_reference_for_diffusion_ops_on_cpu() {
    let dev = Arc::new(tensa_cpu::CpuContext::new());
    let lib = tensa_ops::CpuOpsLibrary::load();
    let ops = SharedDiffusionOps::from_library(lib.library()).expect("cpu diffusion ops");
    verify_all_diffusion_ops(&dev, &ops);
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn test_should_match_fp64_reference_for_diffusion_ops_on_metal_gpu() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let lib =
        tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
    let ops = SharedDiffusionOps::from_library(lib.library()).expect("metal diffusion ops");
    verify_all_diffusion_ops(&dev, &ops);
}
