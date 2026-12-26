//! Orthogonal end-to-end test suite for FLUX.1-schnell (`clade:VP-50`, Domain D21 half).
//!
//! Covers config & dimension divisibility validation, prompt/steps/seed rejection, 3-axis
//! image/text RoPE packing invariants, 2×2 latent patchify/unpatchify & VAE unscaling/GroupNorm/
//! upsampling, Rectified Flow Euler schedule monotonicity & convergence, runtime `.safetensors`
//! LoRA parsing/validation/weight-merge/hot-swap/unload (`alpha/rank`, zero-scale identity,
//! corrupt safetensors rejection), RGB24/PNG post-processing bounds, and CPU vs Metal parity.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{fs, sync::Arc};

use half::{bf16, f16};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::tempdir;
use tensa_core::Backend as _;
use tensa_cpu::CpuContext;
use tensa_flux_schnell::{
    DEFAULT_MODEL_REPO, FLUX_VAE_SCALING_FACTOR, FLUX_VAE_SHIFT_FACTOR, FluxCheckpointPaths,
    FluxConfig, FluxError, FluxPipeline, GeneratedImage, ImageGenConfig, LoraAdapter, LoraSpec,
    SCHNELL_4STEP_SIGMAS, flux_euler_step_f32, group_norm_silu_chw, inspect_flux_vae,
    merge_loras_into_bf16, parse_size_str, precompute_flux_rope, unpatchify_and_unscale_latent,
    upsample_nearest_2x_chw, vae::decode_vae_tensor_f32,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

fn make_diffusers_lora_bytes(
    prefix: &str,
    a: &[f32],
    b: &[f32],
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    alpha: Option<f32>,
) -> Vec<u8> {
    let a_raw = f32_bytes(a);
    let b_raw = f32_bytes(b);
    let alpha_raw = alpha.map(|v| f32_bytes(&[v]));
    let a_key = format!("{prefix}.lora_A.weight");
    let b_key = format!("{prefix}.lora_B.weight");
    let alpha_key = format!("{prefix}.alpha");

    let mut entries = vec![
        (
            a_key.as_str(),
            TensorView::new(Dtype::F32, vec![rank, in_dim], &a_raw).expect("A view"),
        ),
        (
            b_key.as_str(),
            TensorView::new(Dtype::F32, vec![out_dim, rank], &b_raw).expect("B view"),
        ),
    ];
    if let Some(ref ar) = alpha_raw {
        entries.push((
            alpha_key.as_str(),
            TensorView::new(Dtype::F32, vec![1], ar).expect("alpha view"),
        ));
    }
    safetensors::serialize(entries, None).expect("serialize lora")
}

#[test]
fn e2e_flux_config_defaults_axes_sum_and_serde_roundtrip() {
    assert_eq!(DEFAULT_MODEL_REPO, "black-forest-labs/FLUX.1-schnell");
    let cfg = FluxConfig::default();
    assert_eq!(cfg.in_channels, 64);
    assert_eq!(cfg.hidden_size, cfg.num_heads * cfg.head_dim);
    assert_eq!(cfg.axes_dim.iter().sum::<usize>(), cfg.head_dim);
    assert_eq!(cfg.num_double_blocks, 19);
    assert_eq!(cfg.num_single_blocks, 38);

    let json = serde_json::to_string(&cfg).expect("serialize");
    let decoded: FluxConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, cfg);
}

#[test]
fn e2e_image_gen_config_dimension_divisibility_and_bounds_rejection() {
    for (w, h) in [(256, 256), (512, 768), (1024, 1024), (2048, 2048)] {
        let cfg = ImageGenConfig {
            width: w,
            height: h,
            steps: 4,
            seed: 1,
            loras: Vec::new(),
        };
        assert!(cfg.validate().is_ok(), "valid size {w}x{h} rejected");
        assert_eq!(cfg.num_latent_tokens(), (h / 16) * (w / 16));
    }

    // Reject out-of-range or non-16-aligned dimensions, invalid steps, and >8 LoRAs.
    let invalid_cases = [
        ImageGenConfig {
            width: 240,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            width: 2064,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            width: 510,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            height: 240,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            height: 514,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            height: 2064,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            steps: 0,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            steps: 51,
            ..ImageGenConfig::default()
        },
        ImageGenConfig {
            loras: (0..9)
                .map(|i| LoraSpec {
                    path: format!("lora_{i}.safetensors").into(),
                    scale: 0.5,
                })
                .collect(),
            ..ImageGenConfig::default()
        },
    ];
    for bad in invalid_cases {
        assert!(
            matches!(bad.validate(), Err(FluxError::InvalidConfig(_))),
            "expected InvalidConfig for {bad:?}"
        );
    }
}

#[test]
fn e2e_parse_size_str_valid_and_malformed_rejection() {
    assert_eq!(parse_size_str("1024x768").expect("parse"), (1024, 768));
    assert_eq!(parse_size_str("  512x256  ").expect("trim"), (512, 256));

    for bad in [
        "", "1024", "1024X768", "abcx512", "512xdef", "512x", "x512", "-512x512",
    ] {
        assert!(
            matches!(parse_size_str(bad), Err(FluxError::InvalidConfig(_))),
            "expected error for size '{bad}'"
        );
    }
}

#[test]
fn e2e_lora_spec_scale_validation_and_serde_defaults() {
    for valid_scale in [-2.0, -0.5, 0.0, 1.0, 2.0] {
        let spec = LoraSpec {
            path: "style.safetensors".into(),
            scale: valid_scale,
        };
        assert!(spec.validate().is_ok());
    }
    for bad_scale in [-2.01, 2.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let spec = LoraSpec {
            path: "style.safetensors".into(),
            scale: bad_scale,
        };
        assert!(matches!(spec.validate(), Err(FluxError::InvalidConfig(_))));
    }
    // Omitted `scale` in JSON defaults to 1.0.
    let parsed: LoraSpec =
        serde_json::from_str(r#"{"path":"adapter.safetensors"}"#).expect("serde default");
    assert!((parsed.scale - 1.0).abs() < 1e-6);
}

#[test]
fn e2e_sigma_schedule_monotonicity_and_schnell_4step_exact() {
    let cfg4 = ImageGenConfig {
        steps: 4,
        ..ImageGenConfig::default()
    };
    assert_eq!(cfg4.sigma_schedule(), SCHNELL_4STEP_SIGMAS.to_vec());

    for steps in [1usize, 2, 8, 20, 50] {
        let cfg = ImageGenConfig {
            steps,
            ..ImageGenConfig::default()
        };
        let sched = cfg.sigma_schedule();
        assert_eq!(sched.len(), steps + 1);
        assert!((sched[0] - 1.0).abs() < 1e-6);
        assert!(sched[steps].abs() < 1e-6);
        assert!(
            sched.windows(2).all(|w| w[0] > w[1]),
            "non-monotonic schedule for steps={steps}"
        );
    }
}

#[test]
fn e2e_rectified_flow_euler_step_convergence_and_mismatch_rejection() {
    let x0 = [0.25f32, -1.5, 0.75, 2.0];
    let eps = [-0.5f32, 0.5, -1.25, 0.25];
    let v: Vec<f32> = eps.iter().zip(x0.iter()).map(|(e, z)| e - z).collect();

    let mut sample = eps.to_vec();
    let mut next = vec![0.0f32; 4];
    for w in SCHNELL_4STEP_SIGMAS.windows(2) {
        flux_euler_step_f32(&sample, &v, w[0], w[1], &mut next).expect("euler");
        std::mem::swap(&mut sample, &mut next);
    }
    for (got, want) in sample.iter().zip(x0.iter()) {
        assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
    }

    // Zero dt or zero velocity is an exact identity.
    let mut out = vec![0.0f32; 4];
    flux_euler_step_f32(&x0, &v, 0.5, 0.5, &mut out).expect("dt=0");
    assert_eq!(out, x0);

    // Mismatched lengths rejected.
    assert!(flux_euler_step_f32(&x0, &[0.0; 2], 1.0, 0.5, &mut out).is_err());
    assert!(flux_euler_step_f32(&x0, &v, 1.0, 0.5, &mut [0.0; 2]).is_err());
}

#[test]
fn e2e_flux_3axis_rope_text_identity_and_2d_axis_isolation() {
    let text_len = 5usize;
    let (lat_h, lat_w) = (3usize, 4usize);
    let axes = [16, 56, 56];
    let rope = precompute_flux_rope(text_len, lat_h, lat_w, axes, 10_000);
    assert_eq!(rope.seq_len, text_len + lat_h * lat_w);
    assert_eq!(rope.half_dim, 64);

    // Text tokens [0..text_len) are exact identity (cos=1, sin=0).
    for t in 0..text_len {
        let row = t * rope.half_dim;
        assert!(
            rope.cos[row..row + 64]
                .iter()
                .all(|&c| (c - 1.0).abs() < 1e-6)
        );
        assert!(rope.sin[row..row + 64].iter().all(|&s| s.abs() < 1e-6));
    }

    // All tokens satisfy unit-circle cos^2 + sin^2 == 1.
    for (&c, &s) in rope.cos.iter().zip(rope.sin.iter()) {
        assert!((c * c + s * s - 1.0).abs() < 1e-5);
    }

    // Axis isolation: compare (y=1, x=0) vs (y=2, x=0): time [0..8) and x [36..64) MUST match;
    // y [8..36) MUST differ.
    let row_y1_x0 = (text_len + lat_w) * 64;
    let row_y2_x0 = (text_len + 2 * lat_w) * 64;
    assert_eq!(
        &rope.cos[row_y1_x0..row_y1_x0 + 8],
        &rope.cos[row_y2_x0..row_y2_x0 + 8]
    );
    assert_eq!(
        &rope.cos[row_y1_x0 + 36..row_y1_x0 + 64],
        &rope.cos[row_y2_x0 + 36..row_y2_x0 + 64]
    );
    assert_ne!(
        &rope.cos[row_y1_x0 + 8..row_y1_x0 + 36],
        &rope.cos[row_y2_x0 + 8..row_y2_x0 + 36]
    );

    // Compare (y=1, x=1) vs (y=1, x=2): time [0..8) and y [8..36) MUST match; x [36..64) MUST
    // differ.
    let row_y1_x1 = (text_len + lat_w + 1) * 64;
    let row_y1_x2 = (text_len + lat_w + 2) * 64;
    assert_eq!(
        &rope.cos[row_y1_x1..row_y1_x1 + 36],
        &rope.cos[row_y1_x2..row_y1_x2 + 36]
    );
    assert_ne!(
        &rope.cos[row_y1_x1 + 36..row_y1_x1 + 64],
        &rope.cos[row_y1_x2 + 36..row_y1_x2 + 64]
    );
}

#[test]
fn e2e_flux_rope_distinct_spatial_positions_and_zero_text() {
    let rope = precompute_flux_rope(0, 4, 4, [16, 56, 56], 10_000);
    assert_eq!(rope.seq_len, 16);
    for i in 0..16 {
        for j in (i + 1)..16 {
            let ri = &rope.cos[i * 64..(i + 1) * 64];
            let rj = &rope.cos[j * 64..(j + 1) * 64];
            let si = &rope.sin[i * 64..(i + 1) * 64];
            let sj = &rope.sin[j * 64..(j + 1) * 64];
            assert!(ri != rj || si != sj, "duplicate RoPE at tokens {i} and {j}");
        }
    }
}

#[test]
fn e2e_latent_patchify_unpatchify_and_unscale_roundtrip() {
    let (lat_h, lat_w) = (3usize, 4usize);
    let (h, w) = (lat_h * 2, lat_w * 2);
    // Construct known unscaled latent z[16, h, w], scale + 2x2 patchify, then invert via public
    // API.
    let orig_z: Vec<f32> = (0..(16 * h * w))
        .map(|i| ((i as f32) * 0.037).sin() * 2.5 - 0.3)
        .collect();

    let mut packed = vec![0.0f32; lat_h * lat_w * 64];
    for ly in 0..lat_h {
        for lx in 0..lat_w {
            let tok = (ly * lat_w + lx) * 64;
            for c in 0..16 {
                for py in 0..2 {
                    for px in 0..2 {
                        let ch_idx = (c * 2 + py) * 2 + px;
                        let src = (c * h + (ly * 2 + py)) * w + (lx * 2 + px);
                        packed[tok + ch_idx] =
                            (orig_z[src] - FLUX_VAE_SHIFT_FACTOR) * FLUX_VAE_SCALING_FACTOR;
                    }
                }
            }
        }
    }

    let restored = unpatchify_and_unscale_latent(&packed, lat_h, lat_w).expect("unpatchify");
    assert_eq!(restored.len(), orig_z.len());
    for (a, b) in restored.iter().zip(orig_z.iter()) {
        assert!((a - b).abs() < 1e-5, "roundtrip mismatch: {a} vs {b}");
    }

    // Wrong length rejected.
    assert!(matches!(
        unpatchify_and_unscale_latent(&packed[..10], lat_h, lat_w),
        Err(FluxError::InvalidConfig(_))
    ));
}

#[test]
fn e2e_vae_group_norm_silu_statistics_and_upsample_2x_exactness() {
    let (c, h, w, groups) = (8usize, 4usize, 4usize, 2usize);
    let x: Vec<f32> = (0..(c * h * w)).map(|i| (i as f32) * 0.13 - 3.0).collect();
    let ones = vec![1.0f32; c];
    let zeros = vec![0.0f32; c];

    let gn = group_norm_silu_chw(&x, c, h, w, groups, &ones, &zeros, false);
    let g_size = c / groups;
    let hw = h * w;
    for g in 0..groups {
        let slice = &gn[g * g_size * hw..(g + 1) * g_size * hw];
        let mean: f32 = slice.iter().sum::<f32>() / (slice.len() as f32);
        let var: f32 =
            slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (slice.len() as f32);
        assert!(mean.abs() < 1e-5, "group {g} mean={mean}");
        assert!((var - 1.0).abs() < 1e-4, "group {g} var={var}");
    }

    let gn_silu = group_norm_silu_chw(&x, c, h, w, groups, &ones, &zeros, true);
    for (&v, &vs) in gn.iter().zip(gn_silu.iter()) {
        let want = v / (1.0 + (-v).exp());
        assert!((vs - want).abs() < 1e-5);
    }

    let up = upsample_nearest_2x_chw(&x, c, h, w);
    assert_eq!(up.len(), c * (2 * h) * (2 * w));
    for ch in 0..c {
        for y in 0..h {
            for x_pos in 0..w {
                let src = x[(ch * h + y) * w + x_pos];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let dst = up[(ch * (2 * h) + (2 * y + dy)) * (2 * w) + (2 * x_pos + dx)];
                        assert_eq!(dst, src);
                    }
                }
            }
        }
    }
}

#[test]
fn e2e_vae_checkpoint_inspection_and_corrupt_rejection() {
    let dir = tempdir().expect("tempdir");
    assert!(inspect_flux_vae(&dir.path().join("missing.safetensors")).is_err());

    let bad = dir.path().join("bad_ae.safetensors");
    fs::write(&bad, b"garbage-bytes").expect("write");
    assert!(matches!(
        inspect_flux_vae(&bad),
        Err(FluxError::Safetensors(_))
    ));

    let conv_in = f32_bytes(&[0.1f32; 4 * 16 * 3 * 3]);
    let conv_out = f32_bytes(&[0.2f32; 3 * 4 * 3 * 3]);
    let enc = f32_bytes(&[0.0f32; 4]);
    let ae_bytes = safetensors::serialize(
        [
            (
                "decoder.conv_in.weight",
                TensorView::new(Dtype::F32, vec![4, 16, 3, 3], &conv_in).expect("v1"),
            ),
            (
                "decoder.conv_out.weight",
                TensorView::new(Dtype::F32, vec![3, 4, 3, 3], &conv_out).expect("v2"),
            ),
            (
                "encoder.conv_in.weight",
                TensorView::new(Dtype::F32, vec![4], &enc).expect("v3"),
            ),
        ],
        None,
    )
    .expect("serialize ae");
    let ae_path = dir.path().join("ae.safetensors");
    fs::write(&ae_path, ae_bytes).expect("write ae");

    let summary = inspect_flux_vae(&ae_path).expect("inspect");
    assert_eq!(summary.decoder_tensors, 2);
    assert_eq!(summary.latent_channels, 16);
}

#[test]
fn e2e_lora_parse_diffusers_and_kohya_across_f32_bf16_f16() {
    // Diffusers BF16 with explicit alpha + `diffusion_model.` prefix.
    let a_bf16 = bf16_bytes(&[1.0, 2.0, -1.0, 0.5]); // [2, 2]
    let b_bf16 = bf16_bytes(&[0.5, -0.5, 1.0, 2.0]); // [2, 2]
    let alpha_f16 = f16_bytes(&[6.0]);
    let st_diffusers = safetensors::serialize(
        [
            (
                "diffusion_model.double_blocks.1.img_attn.proj.lora_A.weight",
                TensorView::new(Dtype::BF16, vec![2, 2], &a_bf16).expect("a"),
            ),
            (
                "diffusion_model.double_blocks.1.img_attn.proj.lora_B.weight",
                TensorView::new(Dtype::BF16, vec![2, 2], &b_bf16).expect("b"),
            ),
            (
                "diffusion_model.double_blocks.1.img_attn.proj.alpha",
                TensorView::new(Dtype::F16, vec![1], &alpha_f16).expect("alpha"),
            ),
        ],
        None,
    )
    .expect("serialize diffusers");

    let adapter1 = LoraAdapter::from_safetensors_bytes(&st_diffusers).expect("parse diffusers");
    assert_eq!(adapter1.len(), 1);
    let layer1 = adapter1
        .layers
        .get("double_blocks.1.img_attn.proj")
        .expect("normalized key");
    assert_eq!((layer1.rank, layer1.in_dim, layer1.out_dim), (2, 2, 2));
    assert!((layer1.alpha_over_rank - 3.0).abs() < 1e-3);

    // Kohya F16 without alpha (defaults to alpha == rank => alpha_over_rank == 1.0) + `lora_unet_`
    // prefix.
    let a_f16 = f16_bytes(&[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]); // [2, 3]
    let b_f16 = f16_bytes(&[2.0, 1.0, -1.0, 0.5]); // [2, 2]
    let st_kohya = safetensors::serialize(
        [
            (
                "lora_unet_single_blocks.0.linear1.lora_down.weight",
                TensorView::new(Dtype::F16, vec![2, 3], &a_f16).expect("a"),
            ),
            (
                "lora_unet_single_blocks.0.linear1.lora_up.weight",
                TensorView::new(Dtype::F16, vec![2, 2], &b_f16).expect("b"),
            ),
        ],
        None,
    )
    .expect("serialize kohya");

    let adapter2 = LoraAdapter::from_safetensors_bytes(&st_kohya).expect("parse kohya");
    let layer2 = adapter2
        .layers
        .get("single_blocks.0.linear1")
        .expect("kohya normalized");
    assert!((layer2.alpha_over_rank - 1.0).abs() < 1e-6);
}

#[test]
fn e2e_lora_merge_zero_scale_identity_and_unload_cancellation() {
    let st = make_diffusers_lora_bytes(
        "transformer.double_blocks.0.txt_mlp.0",
        &[1.0, 2.0, -1.0, 0.5, 0.0, 1.0], // [2, 3]
        &[0.5, -1.0, 2.0, 0.25],          // [2, 2]
        2,
        3,
        2,
        Some(4.0),
    );
    let lora = LoraAdapter::from_safetensors_bytes(&st).expect("parse");
    let orig = vec![
        bf16::from_f32(1.0),
        bf16::from_f32(-0.5),
        bf16::from_f32(0.25),
        bf16::from_f32(2.0),
        bf16::from_f32(0.0),
        bf16::from_f32(-1.5),
    ];

    // Zero scale is a bit-for-bit identity.
    let mut w = orig.clone();
    let applied_zero =
        merge_loras_into_bf16(&mut w, 2, 3, "double_blocks.0.txt_mlp.0", &[(&lora, 0.0)])
            .expect("zero scale");
    assert_eq!(applied_zero, 0);
    assert_eq!(w, orig);

    // Apply +0.75 then unload via -0.75 -> recovers original weight within BF16 rounding.
    let applied_pos =
        merge_loras_into_bf16(&mut w, 2, 3, "double_blocks.0.txt_mlp.0", &[(&lora, 0.75)])
            .expect("merge +");
    assert_eq!(applied_pos, 1);
    assert_ne!(w, orig);

    let applied_neg =
        merge_loras_into_bf16(&mut w, 2, 3, "double_blocks.0.txt_mlp.0", &[(&lora, -0.75)])
            .expect("unload -");
    assert_eq!(applied_neg, 1);
    for (got, want) in w.iter().zip(orig.iter()) {
        assert!((got.to_f32() - want.to_f32()).abs() <= 0.05);
    }
}

#[test]
fn e2e_lora_multi_adapter_composition_and_hot_swap() {
    let l1 = LoraAdapter::from_safetensors_bytes(&make_diffusers_lora_bytes(
        "double_blocks.0.img_mlp.0",
        &[1.0, 0.0, 0.0],
        &[2.0, 4.0],
        1,
        3,
        2,
        Some(1.0),
    ))
    .expect("l1");
    let l2 = LoraAdapter::from_safetensors_bytes(&make_diffusers_lora_bytes(
        "double_blocks.0.img_mlp.0",
        &[0.0, 1.0, 0.0],
        &[1.0, -1.0],
        1,
        3,
        2,
        Some(2.0),
    ))
    .expect("l2");
    let l3 = LoraAdapter::from_safetensors_bytes(&make_diffusers_lora_bytes(
        "double_blocks.0.img_mlp.0",
        &[0.0, 0.0, 1.0],
        &[3.0, 3.0],
        1,
        3,
        2,
        Some(1.0),
    ))
    .expect("l3");

    let base_snapshot = vec![bf16::from_f32(0.0); 6];
    let mut composed = base_snapshot.clone();
    assert_eq!(
        merge_loras_into_bf16(
            &mut composed,
            2,
            3,
            "double_blocks.0.img_mlp.0",
            &[(&l1, 0.5), (&l2, 1.0)],
        )
        .expect("compose"),
        2
    );
    let got12: Vec<f32> = composed.iter().map(|v| v.to_f32()).collect();
    assert_eq!(got12, vec![1.0, 2.0, 0.0, 2.0, -2.0, 0.0]);

    // Hot-swap L2 -> L3 from clean base snapshot.
    let mut swapped = base_snapshot;
    assert_eq!(
        merge_loras_into_bf16(
            &mut swapped,
            2,
            3,
            "double_blocks.0.img_mlp.0",
            &[(&l1, 0.5), (&l3, 1.0)],
        )
        .expect("swap"),
        2
    );
    let got13: Vec<f32> = swapped.iter().map(|v| v.to_f32()).collect();
    assert_eq!(got13, vec![1.0, 0.0, 3.0, 2.0, 0.0, 3.0]);
}

#[test]
fn e2e_lora_corrupt_safetensors_rank_and_shape_rejection() {
    assert!(matches!(
        LoraAdapter::from_safetensors_bytes(b"corrupt-bytes"),
        Err(FluxError::Safetensors(_))
    ));

    let dir = tempdir().expect("tempdir");
    assert!(LoraAdapter::load(&dir.path().join("nonexistent.safetensors")).is_err());

    // Mismatched rank: A=[2, 3], B=[4, 3].
    let a = f32_bytes(&[0.0; 6]);
    let b = f32_bytes(&[0.0; 12]);
    let bad_rank = safetensors::serialize(
        [
            (
                "layer.lora_A.weight",
                TensorView::new(Dtype::F32, vec![2, 3], &a).expect("a"),
            ),
            (
                "layer.lora_B.weight",
                TensorView::new(Dtype::F32, vec![4, 3], &b).expect("b"),
            ),
        ],
        None,
    )
    .expect("ser");
    assert!(matches!(
        LoraAdapter::from_safetensors_bytes(&bad_rank),
        Err(FluxError::Safetensors(_))
    ));

    // Non-2D tensor rejected.
    let a1d = f32_bytes(&[1.0; 4]);
    let bad_dim = safetensors::serialize(
        [
            (
                "layer.lora_A.weight",
                TensorView::new(Dtype::F32, vec![4], &a1d).expect("a"),
            ),
            (
                "layer.lora_B.weight",
                TensorView::new(Dtype::F32, vec![4], &a1d).expect("b"),
            ),
        ],
        None,
    )
    .expect("ser");
    assert!(matches!(
        LoraAdapter::from_safetensors_bytes(&bad_dim),
        Err(FluxError::Safetensors(_))
    ));

    // Unsupported dtype I32 rejected.
    let i32_raw: Vec<u8> = [1i32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bad_dtype = safetensors::serialize(
        [(
            "layer.lora_A.weight",
            TensorView::new(Dtype::I32, vec![2, 2], &i32_raw).expect("i32"),
        )],
        None,
    )
    .expect("ser");
    assert!(matches!(
        LoraAdapter::from_safetensors_bytes(&bad_dtype),
        Err(FluxError::Safetensors(_))
    ));

    // Shape mismatch during merge rejected.
    let ok_lora = LoraAdapter::from_safetensors_bytes(&make_diffusers_lora_bytes(
        "layer", &[1.0; 6], &[1.0; 4], 2, 3, 2, None,
    ))
    .expect("ok");
    let mut wrong_len = vec![bf16::ZERO; 5];
    assert!(merge_loras_into_bf16(&mut wrong_len, 2, 3, "layer", &[(&ok_lora, 1.0)]).is_err());
    let mut wrong_dims = vec![bf16::ZERO; 12];
    assert!(merge_loras_into_bf16(&mut wrong_dims, 4, 3, "layer", &[(&ok_lora, 1.0)]).is_err());
}

#[test]
fn e2e_lora_unmatched_key_and_unpaired_tensor_noop() {
    let a = f32_bytes(&[1.0; 6]);
    let unpaired = safetensors::serialize(
        [(
            "orphan.lora_A.weight",
            TensorView::new(Dtype::F32, vec![2, 3], &a).expect("a"),
        )],
        None,
    )
    .expect("ser");
    let adapter = LoraAdapter::from_safetensors_bytes(&unpaired).expect("unpaired ok");
    assert!(adapter.is_empty());

    let mut base = vec![bf16::from_f32(2.5); 6];
    let applied =
        merge_loras_into_bf16(&mut base, 2, 3, "other.layer", &[(&adapter, 1.0)]).expect("noop");
    assert_eq!(applied, 0);
    assert!(base.iter().all(|v| (v.to_f32() - 2.5).abs() < 1e-6));
}

#[test]
fn e2e_checkpoint_paths_discovery_and_missing_dir_rejection() {
    let dir = tempdir().expect("tempdir");
    let paths = FluxCheckpointPaths::from_dir(dir.path()).expect("existing dir");
    assert_eq!(
        paths.transformer,
        dir.path().join("flux1-schnell.safetensors")
    );
    assert_eq!(paths.vae, dir.path().join("ae.safetensors"));

    let missing = dir.path().join("does-not-exist");
    assert!(matches!(
        FluxCheckpointPaths::from_dir(&missing),
        Err(FluxError::InvalidConfig(_))
    ));
}

#[test]
fn e2e_pipeline_cpu_backend_generation_and_png_roundtrip() {
    let dir = tempdir().expect("tempdir");
    let cpu = Arc::new(CpuContext::open().expect("CpuContext"));
    let pipe = FluxPipeline::load(Arc::clone(&cpu), dir.path()).expect("load");
    assert_eq!(pipe.config().in_channels, 64);
    assert!(!pipe.backend().device_name().is_empty());

    let cfg = ImageGenConfig {
        width: 256,
        height: 256,
        steps: 4,
        seed: 42,
        loras: Vec::new(),
    };
    let img = pipe
        .generate("A serene mountain lake at golden hour", &cfg)
        .expect("generate");
    assert_eq!((img.width, img.height), (256, 256));
    assert_eq!(img.rgb24.len(), 256 * 256 * 3);
    assert_eq!(img.active_loras, 0);

    let png = img.to_png_bytes().expect("png");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let decoded = image::load_from_memory(&png).expect("decode png").to_rgb8();
    assert_eq!(decoded.dimensions(), (256, 256));
    assert_eq!(decoded.as_raw().as_slice(), img.rgb24.as_slice());
}

#[test]
fn e2e_pipeline_deterministic_seed_and_prompt_sensitivity() {
    let dir = tempdir().expect("tempdir");
    let cpu = Arc::new(CpuContext::open().expect("CpuContext"));
    let pipe = FluxPipeline::load(cpu, dir.path()).expect("load");
    let cfg_s1 = ImageGenConfig {
        width: 256,
        height: 256,
        steps: 4,
        seed: 1234,
        loras: Vec::new(),
    };
    let cfg_s2 = ImageGenConfig {
        seed: 1235,
        ..cfg_s1.clone()
    };

    let a1 = pipe.generate("red fox in snow", &cfg_s1).expect("a1");
    let a2 = pipe.generate("red fox in snow", &cfg_s1).expect("a2");
    let diff_seed = pipe
        .generate("red fox in snow", &cfg_s2)
        .expect("diff seed");
    let diff_prompt = pipe
        .generate("blue whale in ocean", &cfg_s1)
        .expect("diff prompt");

    assert_eq!(a1.rgb24, a2.rgb24);
    assert_ne!(a1.rgb24, diff_seed.rgb24);
    assert_ne!(a1.rgb24, diff_prompt.rgb24);
}

#[test]
fn e2e_pipeline_empty_prompt_and_invalid_config_rejection() {
    let dir = tempdir().expect("tempdir");
    let cpu = Arc::new(CpuContext::open().expect("CpuContext"));
    let pipe = FluxPipeline::load(cpu, dir.path()).expect("load");

    let ok_cfg = ImageGenConfig {
        width: 256,
        height: 256,
        steps: 4,
        seed: 1,
        loras: Vec::new(),
    };
    assert!(matches!(
        pipe.generate("   ", &ok_cfg),
        Err(FluxError::InvalidConfig(_))
    ));
    let bad_cfg = ImageGenConfig {
        width: 250,
        ..ok_cfg
    };
    assert!(matches!(
        pipe.generate("valid prompt", &bad_cfg),
        Err(FluxError::InvalidConfig(_))
    ));
}

#[test]
fn e2e_pipeline_runtime_lora_load_hot_swap_and_corrupt_rejection() {
    let dir = tempdir().expect("tempdir");
    let lora1_path = dir.path().join("style.safetensors");
    let lora2_path = dir.path().join("character.safetensors");
    let corrupt_path = dir.path().join("corrupt.safetensors");
    fs::write(
        &lora1_path,
        make_diffusers_lora_bytes(
            "double_blocks.0.img_attn.qkv",
            &[1.0; 6],
            &[1.0; 4],
            2,
            3,
            2,
            Some(2.0),
        ),
    )
    .expect("w1");
    fs::write(
        &lora2_path,
        make_diffusers_lora_bytes(
            "single_blocks.0.linear1",
            &[0.5; 4],
            &[0.5; 4],
            2,
            2,
            2,
            None,
        ),
    )
    .expect("w2");
    fs::write(&corrupt_path, b"corrupt-lora").expect("w3");

    let cpu = Arc::new(CpuContext::open().expect("CpuContext"));
    let pipe = FluxPipeline::load(cpu, dir.path()).expect("load");

    let cfg_1 = ImageGenConfig {
        width: 256,
        height: 256,
        steps: 4,
        seed: 9,
        loras: vec![LoraSpec {
            path: lora1_path.clone(),
            scale: 0.8,
        }],
    };
    assert_eq!(
        pipe.generate("prompt", &cfg_1)
            .expect("1 lora")
            .active_loras,
        1
    );

    let cfg_2 = ImageGenConfig {
        loras: vec![
            LoraSpec {
                path: lora1_path,
                scale: 0.8,
            },
            LoraSpec {
                path: lora2_path,
                scale: 0.5,
            },
        ],
        ..cfg_1.clone()
    };
    assert_eq!(
        pipe.generate("prompt", &cfg_2)
            .expect("2 loras")
            .active_loras,
        2
    );

    // Unload all LoRAs cleanly.
    let cfg_0 = ImageGenConfig {
        loras: Vec::new(),
        ..cfg_1.clone()
    };
    assert_eq!(
        pipe.generate("prompt", &cfg_0)
            .expect("0 loras")
            .active_loras,
        0
    );

    // Corrupt and missing LoRA files rejected.
    let cfg_corrupt = ImageGenConfig {
        loras: vec![LoraSpec {
            path: corrupt_path,
            scale: 1.0,
        }],
        ..cfg_1.clone()
    };
    assert!(matches!(
        pipe.generate("prompt", &cfg_corrupt),
        Err(FluxError::Safetensors(_))
    ));
    let cfg_missing = ImageGenConfig {
        loras: vec![LoraSpec {
            path: dir.path().join("missing_lora.safetensors"),
            scale: 1.0,
        }],
        ..cfg_1
    };
    assert!(matches!(
        pipe.generate("prompt", &cfg_missing),
        Err(FluxError::Io(_))
    ));
}

#[test]
fn e2e_pipeline_non_square_aspect_ratios_and_step_counts() {
    let dir = tempdir().expect("tempdir");
    let cpu = Arc::new(CpuContext::open().expect("CpuContext"));
    let pipe = FluxPipeline::load(cpu, dir.path()).expect("load");

    for (w, h, steps) in [(256, 384, 1), (512, 256, 8)] {
        let cfg = ImageGenConfig {
            width: w,
            height: h,
            steps,
            seed: 77,
            loras: Vec::new(),
        };
        let img = pipe.generate("neon rain street", &cfg).expect("gen");
        assert_eq!((img.width, img.height), (w, h));
        assert_eq!(img.rgb24.len(), w * h * 3);
        let min_v = *img.rgb24.iter().min().expect("min");
        let max_v = *img.rgb24.iter().max().expect("max");
        assert!(max_v > min_v, "expected non-flat RGB24 output");
    }
}

#[test]
fn e2e_generated_image_invalid_rgb_buffer_png_rejection() {
    let bad_img = GeneratedImage {
        width: 16,
        height: 16,
        rgb24: vec![0u8; 10],
        active_loras: 0,
    };
    assert!(matches!(bad_img.to_png_bytes(), Err(FluxError::Image(_))));
}

#[test]
fn e2e_vae_decode_tensor_dtypes_and_unsupported_rejection() {
    let vals = [-1.5f32, 0.0, 0.75, 2.25];
    assert_eq!(
        decode_vae_tensor_f32(Dtype::F32, &f32_bytes(&vals)).expect("f32"),
        vals
    );
    let from_bf16 = decode_vae_tensor_f32(Dtype::BF16, &bf16_bytes(&vals)).expect("bf16");
    let from_f16 = decode_vae_tensor_f32(Dtype::F16, &f16_bytes(&vals)).expect("f16");
    for i in 0..vals.len() {
        assert!((from_bf16[i] - vals[i]).abs() < 2e-2);
        assert!((from_f16[i] - vals[i]).abs() < 1e-2);
    }
    assert!(matches!(
        decode_vae_tensor_f32(Dtype::I64, &[0u8; 8]),
        Err(FluxError::Safetensors(_))
    ));
}

#[cfg(target_os = "macos")]
mod metal_parity {
    use std::{fs, sync::Arc};

    use tempfile::tempdir;
    use tensa_core::Backend as _;
    use tensa_cpu::CpuContext;
    use tensa_flux_schnell::{FluxPipeline, ImageGenConfig, LoraSpec};
    use tensa_metal::MetalContext;

    use super::make_diffusers_lora_bytes;

    #[test]
    fn e2e_metal_vs_cpu_pipeline_parity() {
        let dir = tempdir().expect("tempdir");
        let lora_path = dir.path().join("metal_parity_lora.safetensors");
        fs::write(
            &lora_path,
            make_diffusers_lora_bytes(
                "double_blocks.0.img_attn.qkv",
                &[1.0; 6],
                &[0.5; 4],
                2,
                3,
                2,
                Some(2.0),
            ),
        )
        .expect("write lora");

        let cpu = Arc::new(CpuContext::open().expect("CpuContext"));
        let metal = Arc::new(MetalContext::open().expect("MetalContext"));
        assert!(!metal.device_name().is_empty());

        let cpu_pipe = FluxPipeline::load(cpu, dir.path()).expect("cpu pipe");
        let metal_pipe = FluxPipeline::load(metal, dir.path()).expect("metal pipe");

        let cfg = ImageGenConfig {
            width: 256,
            height: 256,
            steps: 4,
            seed: 2026,
            loras: vec![LoraSpec {
                path: lora_path,
                scale: 0.75,
            }],
        };
        let prompt = "Minimalist Dieter Rams industrial audio synthesizer";
        let cpu_img = cpu_pipe.generate(prompt, &cfg).expect("cpu gen");
        let metal_img = metal_pipe.generate(prompt, &cfg).expect("metal gen");

        assert_eq!(metal_img.width, cpu_img.width);
        assert_eq!(metal_img.height, cpu_img.height);
        assert_eq!(metal_img.active_loras, 1);
        assert_eq!(metal_img.rgb24, cpu_img.rgb24);
        assert_eq!(
            metal_img.to_png_bytes().expect("metal png"),
            cpu_img.to_png_bytes().expect("cpu png")
        );
    }
}
