//! Exact numerical parity tests for [`tensa_ops::SharedMRoPeOps`] (`mrope_bf16`) across CPU,
//! Apple Metal GPU, and NVIDIA CUDA GPU against an independent FP32 reference implementation.
//!
//! Covers:
//! - 2D ViT spatial RoPE (`Vit2dLocalFreq` for Qwen2.5-VL / Qwen3-VL with `spatial_merge_size=2`
//!   block-major grids, and `Vit2dPixtral` for Pixtral-ViT with raster grids)
//! - 3D `[T, H, W]` multimodal sequence mRoPE (`Contiguous3d` Qwen2.5-VL and `Interleaved3d`
//!   Qwen3-VL / Qwen4) across mixed text + image + multi-frame video sequences
//! - Partial mRoPE tail-channel bit-exact passthrough (e.g. `head_dim=128, rotary_dim=64`)
//! - Exact 1D NeoX RoPE degeneration on pure text tokens (`pos_t == pos_h == pos_w`)
//! - In-place aliasing (`y == x`) bit-identical to out-of-place execution
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::cast_precision_loss)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    MRoPeMode, MRoPeSectionSpec, MultimodalSpan, SharedMRoPeOps, build_mrope_3d_positions,
    build_vit_2d_positions, encode_mrope_bf16,
};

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

/// Independent exact FP32 reference matching Hugging Face PyTorch Qwen2.5-VL / Qwen3-VL / Pixtral.
fn ref_mrope_f32(
    x: &[bf16],
    pos_ids: &[i32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    spec: MRoPeSectionSpec,
) -> Vec<f32> {
    let mut out: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let [s0, s1, s2] = spec.mrope_section;
    let half_rot = s0 + s1 + s2;

    for tok in 0..num_tokens {
        let coords = [pos_ids[tok * 3], pos_ids[tok * 3 + 1], pos_ids[tok * 3 + 2]];
        for h in 0..num_heads {
            let base = (tok * num_heads + h) * head_dim;
            for j in 0..half_rot {
                let (axis, inv_freq) = match spec.mode {
                    MRoPeMode::Contiguous3d => {
                        let ax = if j < s0 {
                            0
                        } else if j < s0 + s1 {
                            1
                        } else {
                            2
                        };
                        let freq =
                            f64::from(spec.theta).powf(-((2 * j) as f64) / ((2 * half_rot) as f64));
                        (ax, freq)
                    }
                    MRoPeMode::Interleaved3d => {
                        let ax = if j % 3 == 1 && j < s1 * 3 {
                            1
                        } else if j % 3 == 2 && j < s2 * 3 {
                            2
                        } else {
                            0
                        };
                        let freq =
                            f64::from(spec.theta).powf(-((2 * j) as f64) / ((2 * half_rot) as f64));
                        (ax, freq)
                    }
                    MRoPeMode::Vit2dLocalFreq => {
                        if j < s1 {
                            let freq =
                                f64::from(spec.theta).powf(-((2 * j) as f64) / ((2 * s1) as f64));
                            (1, freq)
                        } else {
                            let k = j - s1;
                            let freq =
                                f64::from(spec.theta).powf(-((2 * k) as f64) / ((2 * s2) as f64));
                            (2, freq)
                        }
                    }
                    MRoPeMode::Vit2dPixtral => {
                        let (ax, idx) = if j < s1 {
                            (1, 2 * j)
                        } else {
                            (2, 2 * (j - s1) + 1)
                        };
                        let freq = f64::from(spec.theta)
                            .powf(-((2 * idx) as f64) / ((2 * half_rot) as f64));
                        (ax, freq)
                    }
                };
                let ang = f64::from(coords[axis]) * inv_freq;
                let (s, c) = ang.sin_cos();
                let x0 = f64::from(x[base + j].to_f32());
                let x1 = f64::from(x[base + half_rot + j].to_f32());
                out[base + j] = (x0 * c - x1 * s) as f32;
                out[base + half_rot + j] = (x0 * s + x1 * c) as f32;
            }
        }
    }
    out
}

/// Independent 1D NeoX RoPE reference for verifying exact text-only degeneration.
fn ref_1d_neox_rope_f32(
    x: &[bf16],
    positions: &[i32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let mut out: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let half_rot = rotary_dim / 2;
    for (tok, &raw_pos) in positions.iter().take(num_tokens).enumerate() {
        let pos = f64::from(raw_pos);
        for h in 0..num_heads {
            let base = (tok * num_heads + h) * head_dim;
            for j in 0..half_rot {
                let freq = f64::from(theta).powf(-((2 * j) as f64) / (rotary_dim as f64));
                let (s, c) = (pos * freq).sin_cos();
                let x0 = f64::from(x[base + j].to_f32());
                let x1 = f64::from(x[base + half_rot + j].to_f32());
                out[base + j] = (x0 * c - x1 * s) as f32;
                out[base + half_rot + j] = (x0 * s + x1 * c) as f32;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_case<B: Backend>(
    dev: &Arc<B>,
    ops: &SharedMRoPeOps<B>,
    label: &str,
    pos_ids: &[i32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    spec: MRoPeSectionSpec,
    seed: u64,
) {
    let x = to_bf16(&det_vec(num_tokens * num_heads * head_dim, seed, 0.75));
    let x_buf = dev.buffer_from_slice(&x).expect("upload x");
    let pos_buf = dev.buffer_from_slice(pos_ids).expect("upload pos_ids");
    let y_buf = dev
        .alloc_zeroed_buffer(x.len() * 2, Placement::Host)
        .expect("alloc y");

    let mut batch = dev.begin_batch().expect("batch");
    encode_mrope_bf16(
        ops,
        &mut batch,
        x_buf.view(),
        pos_buf.view(),
        y_buf.view(),
        num_tokens,
        num_heads,
        head_dim,
        spec,
    )
    .expect("encode_mrope_bf16");
    batch.commit_and_wait().expect("commit");

    let y_raw = y_buf.to_vec::<bf16>().expect("read y");
    let got = from_bf16(&y_raw);
    let expected = ref_mrope_f32(&x, pos_ids, num_tokens, num_heads, head_dim, spec);
    let diff = max_abs_diff(&got, &expected);
    assert!(
        diff < 5e-3,
        "mRoPE parity failure on {} [{label}]: max_abs_diff={diff} >= 5e-3",
        B::NAME
    );

    // Partial RoPE tail passthrough must be bit-identical.
    let rot_dim = spec.rotary_dim();
    if rot_dim < head_dim {
        for tok in 0..num_tokens {
            for h in 0..num_heads {
                let base = (tok * num_heads + h) * head_dim;
                assert_eq!(
                    &y_raw[base + rot_dim..base + head_dim],
                    &x[base + rot_dim..base + head_dim],
                    "partial mRoPE tail channels must be bit-identical [{label}]"
                );
            }
        }
    }

    // In-place aliasing `y == x` must produce bit-identical output.
    let mut batch_ip = dev.begin_batch().expect("batch in-place");
    ops.encode_mrope_bf16(
        &mut batch_ip,
        x_buf.view(),
        pos_buf.view(),
        x_buf.view(),
        num_tokens,
        num_heads,
        head_dim,
        spec,
    )
    .expect("encode_mrope_bf16 in-place");
    batch_ip.commit_and_wait().expect("commit in-place");
    let got_ip = x_buf.to_vec::<bf16>().expect("read in-place");
    assert_eq!(
        y_raw, got_ip,
        "in-place mRoPE must be bit-identical to out-of-place [{label}]"
    );
}

fn verify_mrope_backend<B: Backend>(dev: &Arc<B>, ops: &SharedMRoPeOps<B>) {
    // 1. 2D ViT spatial RoPE (Qwen-NaViT with multi-image dynamic grids & merge=2)
    let navit_grids = [[1usize, 4, 6], [1, 4, 4]]; // 24 + 16 = 40 patches
    let navit_pos = build_vit_2d_positions(&navit_grids, 2).expect("navit 2d pos");
    assert_eq!(navit_pos.len(), 40 * 3);
    // Block (0,0) of first image: (0,0,0), (0,0,1), (0,1,0), (0,1,1)
    assert_eq!(&navit_pos[0..12], &[0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1]);
    run_case(
        dev,
        ops,
        "vit_2d_qwen_navit_d64",
        &navit_pos,
        40,
        4,
        64,
        MRoPeSectionSpec::vit_2d(64, 10_000.0),
        101,
    );
    run_case(
        dev,
        ops,
        "vit_2d_qwen_navit_d72",
        &navit_pos,
        40,
        3,
        72,
        MRoPeSectionSpec::vit_2d(72, 10_000.0),
        102,
    );

    // 2. 2D ViT spatial RoPE (Pixtral-ViT raster order, merge=1)
    let pixtral_grids = [[1usize, 3, 5], [1, 4, 4]]; // 15 + 16 = 31 patches
    let pixtral_pos = build_vit_2d_positions(&pixtral_grids, 1).expect("pixtral 2d pos");
    assert_eq!(pixtral_pos.len(), 31 * 3);
    assert_eq!(&pixtral_pos[0..9], &[0, 0, 0, 0, 0, 1, 0, 0, 2]);
    run_case(
        dev,
        ops,
        "vit_2d_pixtral_d64",
        &pixtral_pos,
        31,
        4,
        64,
        MRoPeSectionSpec::pixtral_2d(64, 10_000.0),
        201,
    );

    // 3. 3D multimodal sequence: Text(3) + Image(1x2x3=6) + Text(2) + Video(3x2x2=12) + Text(2)
    // Total seq_len = 25.
    let spans = [
        MultimodalSpan {
            token_start: 3,
            grid_t: 1,
            grid_h: 2,
            grid_w: 3,
        },
        MultimodalSpan {
            token_start: 11,
            grid_t: 3,
            grid_h: 2,
            grid_w: 2,
        },
    ];
    let pos_3d = build_mrope_3d_positions(25, &spans, 0).expect("3d positions");
    assert_eq!(pos_3d.at(0), Some([0, 0, 0]));
    assert_eq!(pos_3d.at(2), Some([2, 2, 2]));
    // Image starts at cur_pos=3 -> max coord = 3 + 2 = 5 -> next cur_pos = 6.
    assert_eq!(pos_3d.at(3), Some([3, 3, 3]));
    assert_eq!(pos_3d.at(5), Some([3, 3, 5]));
    assert_eq!(pos_3d.at(8), Some([3, 4, 5]));
    // Mid text: 6, 7
    assert_eq!(pos_3d.at(9), Some([6, 6, 6]));
    assert_eq!(pos_3d.at(10), Some([7, 7, 7]));
    // Video starts at cur_pos=8 with grid (3, 2, 2): t in 8..=10, h in 8..=9, w in 8..=9 -> max=10
    assert_eq!(pos_3d.at(11), Some([8, 8, 8]));
    assert_eq!(pos_3d.at(22), Some([10, 9, 9]));
    // Trailing text: 11, 12 -> max_pos = 12 -> rope_delta = 13 - 25 = -12
    assert_eq!(pos_3d.at(23), Some([11, 11, 11]));
    assert_eq!(pos_3d.at(24), Some([12, 12, 12]));
    assert_eq!(pos_3d.rope_delta, -12);

    // 3a. Qwen2.5-VL Contiguous 3D mRoPE (head_dim=128, [16, 24, 24])
    run_case(
        dev,
        ops,
        "mrope_3d_qwen2_5_vl_contiguous_d128",
        &pos_3d.pos_ids,
        25,
        4,
        128,
        MRoPeSectionSpec::qwen2_5_vl_3d([16, 24, 24], 1_000_000.0),
        301,
    );

    // 3b. Qwen3-VL Interleaved 3D mRoPE (head_dim=128, [24, 20, 20])
    run_case(
        dev,
        ops,
        "mrope_3d_qwen3_vl_interleaved_d128",
        &pos_3d.pos_ids,
        25,
        4,
        128,
        MRoPeSectionSpec::qwen3_vl_3d([24, 20, 20], 1_000_000.0),
        302,
    );

    // 3c. Partial Interleaved 3D mRoPE (Qwen4 style: head_dim=128, rotary_dim=64, [11, 11, 10])
    run_case(
        dev,
        ops,
        "mrope_3d_partial_interleaved_d128_rot64",
        &pos_3d.pos_ids,
        25,
        3,
        128,
        MRoPeSectionSpec::qwen3_vl_3d([11, 11, 10], 1_000_000.0),
        303,
    );

    // 4. Pure-text 1D NeoX RoPE degeneration check for BOTH 3D modes
    let text_pos = build_mrope_3d_positions(12, &[], 5).expect("text-only 3d pos");
    assert_eq!(text_pos.rope_delta, 0);
    let linear_pos: Vec<i32> = (5..17).collect();
    let x_text = to_bf16(&det_vec(12 * 2 * 64, 401, 0.75));
    let ref_1d = ref_1d_neox_rope_f32(&x_text, &linear_pos, 12, 2, 64, 64, 1_000_000.0);
    for spec in [
        MRoPeSectionSpec::qwen2_5_vl_3d([8, 12, 12], 1_000_000.0),
        MRoPeSectionSpec::qwen3_vl_3d([11, 11, 10], 1_000_000.0),
    ] {
        let x_buf = dev.buffer_from_slice(&x_text).expect("upload x");
        let p_buf = dev
            .buffer_from_slice(&text_pos.pos_ids)
            .expect("upload pos");
        let y_buf = dev
            .alloc_zeroed_buffer(x_text.len() * 2, Placement::Host)
            .expect("alloc y");
        let mut batch = dev.begin_batch().expect("batch");
        ops.encode_mrope_bf16(
            &mut batch,
            x_buf.view(),
            p_buf.view(),
            y_buf.view(),
            12,
            2,
            64,
            spec,
        )
        .expect("text degeneration");
        batch.commit_and_wait().expect("commit");
        let got = from_bf16(&y_buf.to_vec::<bf16>().expect("read y"));
        let diff = max_abs_diff(&got, &ref_1d);
        assert!(
            diff < 5e-3,
            "pure-text mRoPE did not degenerate to 1D NeoX RoPE ({:?}): diff={diff}",
            spec.mode
        );
    }

    // 5. Validation error coverage
    let tiny = dev.alloc_zeroed_buffer(4, Placement::Host).expect("tiny");
    let mut batch = dev.begin_batch().expect("batch");
    assert!(matches!(
        ops.encode_mrope_bf16(
            &mut batch,
            tiny.view(),
            tiny.view(),
            tiny.view(),
            1,
            1,
            8,
            MRoPeSectionSpec::qwen2_5_vl_3d([2, 2, 2], 10_000.0), // 2*6 = 12 > 8
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        ops.encode_mrope_bf16(
            &mut batch,
            tiny.view(),
            tiny.view(),
            tiny.view(),
            1,
            1,
            8,
            MRoPeSectionSpec::vit_2d(8, 0.0), // theta <= 0
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
}

#[cfg(feature = "cpu")]
#[test]
fn test_should_match_fp32_reference_for_mrope_2d_and_3d_on_cpu() {
    let dev = Arc::new(tensa_cpu::CpuContext::new());
    let lib = tensa_ops::CpuOpsLibrary::load();
    let ops = SharedMRoPeOps::from_library(lib.library()).expect("cpu mrope ops");
    verify_mrope_backend(&dev, &ops);
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
#[test]
fn test_should_match_fp32_reference_for_mrope_2d_and_3d_on_metal_gpu() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let lib =
        tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
    let ops = SharedMRoPeOps::from_library(lib.library()).expect("metal mrope ops");
    verify_mrope_backend(&dev, &ops);
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_match_fp32_reference_for_mrope_2d_and_3d_on_cuda_gpu() {
    let dev =
        Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext::with_ordinal"));
    let lib =
        tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
    let ops = SharedMRoPeOps::from_library(lib.library()).expect("cuda mrope ops");
    verify_mrope_backend(&dev, &ops);
}
