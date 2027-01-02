//! Orthogonal end-to-end test suite for Wan 2.2 Video (`clade:VP-50`, Domain D20).
//!
//! Covers config/variant/resolution/frame-count (`4k+1`, `16px`/`32px` alignment) validation,
//! FP8 E4M3 quantization/dequantization accuracy & edge values, 3D factorized RoPE & sinusoidal
//! timestep invariants, FlowMatch Euler/UniPC-BH2 schedules & high/low-noise MoE expert switching,
//! UMT5 relative position bucketing & masking, LoRA ComfyUI/Diffusers normalization & BF16/FP8
//! merging, RGB center-crop resize, checkpoint discovery & rejection, plus macOS Metal GPU E2E
//! tests including **3D causal VAE frame-causality** (modifying future frame MUST NOT leak into
//! past frames), synthetic FP8 DiT & dual-expert MoE routing, UMT5 encoding, and CPU-vs-Metal
//! kernel parity.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

mod common;

use std::fs;

use common::ckpt::{f32_bytes, rel_l2, write_st_entries};
use half::bf16;
use safetensors::Dtype;
use tempfile::tempdir;
use tensa_core::{
    F8E4M3_MAX, F8E4M3_MIN_SUBNORMAL, dequantize_f8e4m3_to_f32, f8e4m3_to_bf16, f8e4m3_to_f32,
    f32_to_f8e4m3, quantize_f32_to_f8e4m3_per_tensor,
};
use tensa_wan::{
    core::{
        FlowMatchScheduler, RgbFrame, WanDitConfig, WanError, WanExpertSlot, WanGenerationRequest,
        WanLoraSet, WanUmt5Config, WanVaeConfig, WanVaeVersion, WanVariant, build_flow_sigmas,
        build_wan_rope_3d_tables, select_moe_expert, sinusoidal_timestep_embedding,
        wan_rope_axis_dims,
    },
    pipeline::{WanModelRegistry, resize_center_crop_rgb, sample_standard_normal},
    umt5::{build_umt5_rel_pos_bias, umt5_relative_position_bucket},
};

#[test]
fn e2e_wan_variant_presets_and_dit_config_validation() {
    let (i2v, t2v, ti2v) = (
        WanDitConfig::i2v_a14b(),
        WanDitConfig::t2v_a14b(),
        WanDitConfig::ti2v_5b(),
    );
    assert!(i2v.validate().is_ok() && t2v.validate().is_ok() && ti2v.validate().is_ok());

    assert!(WanVariant::I2vA14b.is_moe_dual_expert());
    assert!(WanVariant::T2vA14b.is_moe_dual_expert());
    assert!(!WanVariant::Ti2v5b.is_moe_dual_expert());
    assert_eq!(WanVariant::I2vA14b.default_boundary_ratio(), Some(0.900));
    assert_eq!(WanVariant::T2vA14b.default_boundary_ratio(), Some(0.875));
    assert_eq!(WanVariant::Ti2v5b.default_boundary_ratio(), None);
    assert_eq!((i2v.in_dim, t2v.in_dim, ti2v.in_dim), (36, 16, 48));

    for bad in [
        WanDitConfig {
            dim: 5000,
            ..i2v.clone()
        },
        WanDitConfig {
            num_heads: 0,
            ..i2v.clone()
        },
        WanDitConfig {
            patch_size: [1, 0, 2],
            ..i2v
        },
    ] {
        assert!(matches!(bad.validate(), Err(WanError::InvalidConfig(_))));
    }
}

#[test]
fn e2e_wan_generation_request_4k_plus_1_and_alignment_rejection() {
    let (dit_a14b, vae21) = (WanDitConfig::i2v_a14b(), WanVaeConfig::wan21());
    let (dit_5b, vae22) = (WanDitConfig::ti2v_5b(), WanVaeConfig::wan22());

    let req_48 = WanGenerationRequest {
        prompt: "A golden retriever running on a beach".to_owned(),
        width: 48,
        height: 48,
        num_frames: 17,
        ..WanGenerationRequest::default()
    };
    assert!(req_48.validate(&dit_a14b, &vae21).is_ok());
    assert!(matches!(
        req_48.validate(&dit_5b, &vae22),
        Err(WanError::InvalidInput(_))
    ));

    for nf in [1usize, 5, 17, 65, 81] {
        let req = WanGenerationRequest {
            prompt: "cinematic ocean waves".to_owned(),
            width: 64,
            height: 64,
            num_frames: nf,
            ..WanGenerationRequest::default()
        };
        assert!(req.validate(&dit_5b, &vae22).is_ok(), "nf={nf} failed");
    }

    for bad_nf in [0usize, 2, 4, 16, 64, 80] {
        let req = WanGenerationRequest {
            prompt: "waves".to_owned(),
            width: 64,
            height: 64,
            num_frames: bad_nf,
            ..WanGenerationRequest::default()
        };
        assert!(
            req.validate(&dit_5b, &vae22).is_err(),
            "nf={bad_nf} should fail"
        );
    }
    for req in [
        WanGenerationRequest {
            prompt: "   ".to_owned(),
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            steps: 0,
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            steps: 101,
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            frame_rate: 0.0,
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            frame_rate: f32::NAN,
            ..WanGenerationRequest::default()
        },
    ] {
        assert!(req.validate(&dit_a14b, &vae21).is_err());
    }
}

#[test]
fn e2e_wan_vae_configs_channel_stats_and_scale_invariants() {
    for (cfg, ver, dims) in [
        (
            WanVaeConfig::wan21(),
            WanVaeVersion::Wan21,
            (16usize, 8usize, 4usize, 1usize),
        ),
        (WanVaeConfig::wan22(), WanVaeVersion::Wan22, (48, 16, 4, 2)),
    ] {
        assert_eq!(cfg.version, ver);
        assert_eq!(
            (
                cfg.z_dim,
                cfg.spatial_scale,
                cfg.temporal_scale,
                cfg.patch_size
            ),
            dims
        );
        assert_eq!(cfg.latents_mean.len(), dims.0);
        assert_eq!(cfg.latents_std.len(), dims.0);
        assert!(cfg.latents_mean.iter().all(|v| v.is_finite()));
        assert!(cfg.latents_std.iter().all(|&v| v.is_finite() && v > 0.0));
    }
}

#[test]
fn e2e_fp8_e4m3_block_scaling_dequantization_and_edge_values() {
    assert_eq!(f8e4m3_to_f32(0x00), 0.0);
    assert_eq!(f8e4m3_to_f32(0x80), -0.0);
    assert!(f8e4m3_to_f32(0x7F).is_nan());
    assert!(f8e4m3_to_f32(0xFF).is_nan());
    assert!((f8e4m3_to_f32(0x7E) - F8E4M3_MAX).abs() < 1e-6);
    assert!((f8e4m3_to_f32(0xFE) + F8E4M3_MAX).abs() < 1e-6);
    assert!((f8e4m3_to_f32(0x01) - F8E4M3_MIN_SUBNORMAL).abs() < 1e-9);

    assert_eq!(f32_to_f8e4m3(10_000.0), 0x7E);
    assert_eq!(f32_to_f8e4m3(-10_000.0), 0xFE);
    assert_eq!(f32_to_f8e4m3(f32::NAN), 0x7F);
    for x in [0.125f32, 0.75, 3.5, 18.0, 240.0] {
        let pos = f8e4m3_to_f32(f32_to_f8e4m3(x));
        let neg = f8e4m3_to_f32(f32_to_f8e4m3(-x));
        assert!((pos + neg).abs() < 1e-6);
        let b = f8e4m3_to_bf16(f32_to_f8e4m3(x)).to_f32();
        assert!((b - pos).abs() <= pos.abs() * 0.01 + 1e-4);
    }

    let (qz, sz) = quantize_f32_to_f8e4m3_per_tensor(&[0.0; 16]);
    assert!(sz.is_finite() && sz > 0.0);
    assert!(dequantize_f8e4m3_to_f32(&qz, sz).iter().all(|&v| v == 0.0));

    let weights = sample_standard_normal(55, 2048);
    let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(&weights);
    let deq = dequantize_f8e4m3_to_f32(&q, scale);
    let err = rel_l2(&deq, &weights);
    assert!(err < 0.04, "FP8 E4M3 quantization rel_l2 too high: {err}");
}

#[test]
fn e2e_wan_3d_rope_factorized_axis_isolation_and_rejection() {
    assert_eq!(wan_rope_axis_dims(128), (44, 42, 42));
    assert_eq!(wan_rope_axis_dims(64), (24, 20, 20));

    let (gt, gh, gw, hd) = (2usize, 3usize, 4usize, 128usize);
    let half_d = hd / 2;
    let (cos, sin) = build_wan_rope_3d_tables(gt, gh, gw, hd, 10_000.0).expect("rope");
    assert_eq!(cos.len(), gt * gh * gw * half_d);
    assert_eq!(sin.len(), cos.len());
    for (&c, &s) in cos.iter().zip(sin.iter()) {
        assert!((c * c + s * s - 1.0).abs() < 1e-5);
    }

    let idx = |t: usize, h: usize, w: usize| ((t * gh + h) * gw + w) * half_d;
    let (t_half, h_half) = (22usize, 21usize);
    let (r000, r100, r010) = (idx(0, 0, 0), idx(1, 0, 0), idx(0, 1, 0));
    assert_eq!(
        &cos[r000 + t_half..r000 + half_d],
        &cos[r100 + t_half..r100 + half_d]
    );
    assert_ne!(&cos[r000..r000 + t_half], &cos[r100..r100 + t_half]);

    assert_eq!(&cos[r000..r000 + t_half], &cos[r010..r010 + t_half]);
    assert_eq!(
        &cos[r000 + t_half + h_half..r000 + half_d],
        &cos[r010 + t_half + h_half..r010 + half_d]
    );
    assert_ne!(
        &cos[r000 + t_half..r000 + t_half + h_half],
        &cos[r010 + t_half..r010 + t_half + h_half]
    );

    for (t, h, w, d) in [
        (0, 2, 2, 128),
        (2, 0, 2, 128),
        (2, 2, 0, 128),
        (2, 2, 2, 0),
        (2, 2, 2, 63),
    ] {
        assert!(build_wan_rope_3d_tables(t, h, w, d, 10_000.0).is_err());
    }
}

#[test]
fn e2e_wan_sinusoidal_timestep_embedding_unit_pairs_and_sensitivity() {
    let (e0, e500, e900) = (
        sinusoidal_timestep_embedding(0.0, 256),
        sinusoidal_timestep_embedding(500.0, 256),
        sinusoidal_timestep_embedding(900.0, 256),
    );
    assert_ne!(e0, e500);
    assert_ne!(e500, e900);
    for emb in [&e0, &e500, &e900] {
        for i in 0..128 {
            assert!(
                (emb[i] * emb[i] + emb[128 + i] * emb[128 + i] - 1.0).abs() < 1e-5,
                "unit norm violated at {i}"
            );
        }
    }
}

#[test]
fn e2e_wan_flow_match_sigma_schedule_monotonicity_and_shift_bias() {
    for (n, s) in [(0, 5.0), (8, 0.0), (8, -2.0), (8, f32::NAN)] {
        assert!(build_flow_sigmas(n, s).is_err());
    }
    let s1 = build_flow_sigmas(10, 1.0).expect("s1");
    let s5 = build_flow_sigmas(10, 5.0).expect("s5");
    for s in [&s1, &s5] {
        assert_eq!(s.len(), 11);
        assert!((s[0] - 1.0).abs() < 1e-6);
        assert_eq!(s[10], 0.0);
        assert!(s.windows(2).all(|w| w[0] > w[1]));
    }
    for k in 1..10 {
        assert!(
            s5[k] > s1[k],
            "shift=5.0 must bias interior sigma[{k}] upward"
        );
    }
}

#[test]
fn e2e_wan_moe_high_low_noise_schedule_transition_monotonicity() {
    let sched = FlowMatchScheduler::new(12, 5.0, true).expect("sched");
    assert_eq!(sched.num_steps(), 12);
    assert_eq!(sched.sigmas().len(), 13);

    let slots: Vec<WanExpertSlot> = (0..sched.num_steps())
        .map(|i| {
            select_moe_expert(
                sched.timestep(i),
                WanVariant::I2vA14b.default_boundary_ratio(),
            )
        })
        .collect();
    assert_eq!(slots[0], WanExpertSlot::HighNoise);
    assert_eq!(*slots.last().expect("last"), WanExpertSlot::LowNoise);
    let mut saw_low = false;
    for slot in slots {
        if slot == WanExpertSlot::LowNoise {
            saw_low = true;
        } else {
            assert!(
                !saw_low,
                "HighNoise must never reappear after switching to LowNoise"
            );
        }
    }

    for i in 0..sched.num_steps() {
        assert_eq!(
            select_moe_expert(
                sched.timestep(i),
                WanVariant::Ti2v5b.default_boundary_ratio()
            ),
            WanExpertSlot::HighNoise
        );
    }
}

#[test]
fn e2e_wan_flow_match_euler_vs_unipc_accuracy_and_error_guards() {
    let (x0, eps, c) = (
        [1.0f32, -0.5, 0.25, 2.0],
        [-1.0f32, 1.5, -0.75, -0.5],
        [0.6f32, -0.4, 0.8, -0.5],
    );
    let run = |use_unipc: bool| -> f32 {
        let mut sched = FlowMatchScheduler::new(16, 1.0, use_unipc).expect("sched");
        let mut sample = eps.to_vec();
        for i in 0..sched.num_steps() {
            let s = sched.sigmas()[i];
            let v: Vec<f32> = (0..4)
                .map(|k| (eps[k] - x0[k]) + 0.5 * (1.0 - 2.0 * s) * c[k])
                .collect();
            sched.step(i, &v, &mut sample).expect("step");
        }
        sample
            .iter()
            .zip(x0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    };
    let (err_euler, err_unipc) = (run(false), run(true));
    assert!(
        err_euler < 0.05 && err_unipc < 0.05,
        "euler={err_euler}, unipc={err_unipc}"
    );

    let mut guard = FlowMatchScheduler::new(4, 5.0, true).expect("guard");
    let mut buf = vec![0.0f32; 4];
    assert!(guard.step(4, &[0.0; 4], &mut buf).is_err());
    assert!(guard.step(0, &[0.0; 2], &mut buf).is_err());
}

#[test]
fn e2e_umt5_relative_position_bucket_asymmetry_and_toeplitz_bias() {
    let (num_buckets, max_dist) = (32usize, 128usize);
    assert_eq!(umt5_relative_position_bucket(0, num_buckets, max_dist), 0);
    for d in 1..=200i32 {
        let b_neg = umt5_relative_position_bucket(-d, num_buckets, max_dist);
        let b_pos = umt5_relative_position_bucket(d, num_buckets, max_dist);
        assert!(b_neg < 16, "negative dist -{d} bucket {b_neg} >= 16");
        assert!(
            (16..32).contains(&b_pos),
            "positive dist +{d} bucket {b_pos} out of 16..32"
        );
    }
    assert_eq!(
        umt5_relative_position_bucket(128, num_buckets, max_dist),
        umt5_relative_position_bucket(512, num_buckets, max_dist)
    );
    assert_eq!(
        umt5_relative_position_bucket(-128, num_buckets, max_dist),
        umt5_relative_position_bucket(-512, num_buckets, max_dist)
    );

    let (num_heads, seq_len) = (4usize, 6usize);
    let table: Vec<f32> = (0..(num_buckets * num_heads))
        .map(|i| (i as f32) * 0.01 - 0.5)
        .collect();
    let bias = build_umt5_rel_pos_bias(&table, seq_len, num_heads, num_buckets, max_dist);
    assert_eq!(bias.len(), num_heads * seq_len * seq_len);
    for h in 0..num_heads {
        for i in 0..(seq_len - 1) {
            for j in 0..(seq_len - 1) {
                assert_eq!(
                    bias[(h * seq_len + i) * seq_len + j],
                    bias[(h * seq_len + (i + 1)) * seq_len + (j + 1)],
                    "Toeplitz invariant violated at h={h}, i={i}, j={j}"
                );
            }
        }
    }
}

#[test]
fn e2e_umt5_config_defaults_invariants() {
    let cfg = WanUmt5Config::default();
    assert_eq!(cfg.d_model, cfg.num_heads * cfg.d_kv);
    assert_eq!(cfg.d_model, 4096);
    assert_eq!(cfg.num_layers, 24);
    assert_eq!(cfg.max_seq_len, 512);
    assert_ne!(cfg.pad_token_id, cfg.eos_token_id);
}

#[test]
fn e2e_wan_lora_comfyui_and_diffusers_normalization_bf16_merge_and_errors() {
    let dir = tempdir().expect("tempdir");
    assert!(WanLoraSet::load(&dir.path().join("missing.safetensors"), 1.0).is_err());
    let bad = dir.path().join("bad.safetensors");
    fs::write(&bad, b"corrupt").expect("write");
    assert!(WanLoraSet::load(&bad, 1.0).is_err());

    let bad_rank = dir.path().join("bad_rank.safetensors");
    write_st_entries(
        &bad_rank,
        &[
            (
                "diffusion_model.blocks.0.self_attn.q.lora_down.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[0.0; 8]),
            ),
            (
                "diffusion_model.blocks.0.self_attn.q.lora_up.weight",
                Dtype::F32,
                vec![4, 3],
                f32_bytes(&[0.0; 12]),
            ),
        ],
    )
    .expect("write bad rank");
    assert!(WanLoraSet::load(&bad_rank, 1.0).is_err());

    let ok_path = dir.path().join("valid_lora.safetensors");
    write_st_entries(
        &ok_path,
        &[
            (
                "transformer.blocks.0.self_attn.q.lora_A.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            ),
            (
                "transformer.blocks.0.self_attn.q.lora_B.weight",
                Dtype::F32,
                vec![2, 2],
                f32_bytes(&[2.0, 0.0, 0.0, 3.0]),
            ),
            (
                "transformer.blocks.0.self_attn.q.alpha",
                Dtype::F32,
                vec![],
                f32_bytes(&[4.0]),
            ),
            (
                "diffusion_model.blocks.0.self_attn.k.lora_down.weight",
                Dtype::F32,
                vec![1, 4],
                f32_bytes(&[0.0, 0.0, 1.0, 0.0]),
            ),
            (
                "diffusion_model.blocks.0.self_attn.k.lora_up.weight",
                Dtype::F32,
                vec![2, 1],
                f32_bytes(&[1.0, -1.0]),
            ),
        ],
    )
    .expect("write valid lora");

    let set = WanLoraSet::load(&ok_path, 0.5).expect("load lora");
    assert_eq!(set.len(), 2);
    assert!(!set.is_empty());
    assert!((set.strength() - 0.5).abs() < 1e-6);
    assert!(set.get("blocks.0.self_attn.q").is_some());
    assert!(set.get("blocks.0.self_attn.k").is_some());

    let mut w_bf16: Vec<u16> = vec![bf16::from_f32(1.0).to_bits(); 8];
    set.merge_into_bf16("blocks.0.self_attn.q", &mut w_bf16, 2, 4);
    let got: Vec<f32> = w_bf16
        .iter()
        .map(|&b| bf16::from_bits(b).to_f32())
        .collect();
    assert_eq!(got, vec![3.0, 1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 1.0]);

    let zero_set = WanLoraSet::load(&ok_path, 0.0).expect("zero strength");
    let orig: Vec<u16> = vec![bf16::from_f32(1.5).to_bits(); 8];
    let mut untouched = orig.clone();
    zero_set.merge_into_bf16("blocks.0.self_attn.q", &mut untouched, 2, 4);
    assert_eq!(untouched, orig);
}

#[test]
fn e2e_wan_lora_fp8_merge_rescaling_and_mismatch_safety() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("fp8_lora.safetensors");
    write_st_entries(
        &path,
        &[
            (
                "blocks.0.ffn.0.lora_down.weight",
                Dtype::F32,
                vec![1, 4],
                f32_bytes(&[1.0, 0.0, 0.0, 0.0]),
            ),
            (
                "blocks.0.ffn.0.lora_up.weight",
                Dtype::F32,
                vec![4, 1],
                f32_bytes(&[10.0, 0.0, 0.0, 0.0]),
            ),
        ],
    )
    .expect("write fp8 lora");
    let set = WanLoraSet::load(&path, 1.0).expect("load");
    let (base_q, base_scale) = quantize_f32_to_f8e4m3_per_tensor(&[0.25f32; 16]);

    assert!(
        set.merge_into_fp8("unknown", &base_q, base_scale, 4, 4)
            .is_none()
    );
    assert!(
        set.merge_into_fp8("blocks.0.ffn.0", &base_q, base_scale, 2, 4)
            .is_none()
    );

    let (merged_q, new_scale) = set
        .merge_into_fp8("blocks.0.ffn.0", &base_q, base_scale, 4, 4)
        .expect("merged");
    assert!(new_scale > base_scale);
    let v00 = f8e4m3_to_f32(merged_q[0]) * new_scale;
    assert!((v00 - 10.25).abs() < 0.6, "expected ~10.25, got {v00}");
}

#[test]
fn e2e_wan_rgb_frame_validation_and_center_crop_resize_invariants() {
    assert!(RgbFrame::new(0, 8, Vec::new()).is_err());
    assert!(RgbFrame::new(8, 0, Vec::new()).is_err());
    assert!(RgbFrame::new(4, 4, vec![0; 47]).is_err());

    let mut rgb = vec![0u8; 16 * 4 * 3];
    for y in 0..4 {
        for x in 0..16 {
            let off = (y * 16 + x) * 3;
            let px = if (6..10).contains(&x) {
                [0u8, 240, 0]
            } else {
                [240, 0, 0]
            };
            rgb[off..off + 3].copy_from_slice(&px);
        }
    }
    let cropped =
        resize_center_crop_rgb(&RgbFrame::new(16, 4, rgb).expect("wide"), 4, 4).expect("crop");
    assert_eq!((cropped.width, cropped.height), (4, 4));
    for px in cropped.rgb.as_chunks::<3>().0 {
        assert_eq!(px[0], 0, "red margin leaked into center crop");
        assert_eq!(px[1], 240);
    }

    assert_eq!(
        resize_center_crop_rgb(&cropped, 4, 4).expect("id").rgb,
        cropped.rgb
    );
    assert!(resize_center_crop_rgb(&cropped, 0, 4).is_err());
    assert!(resize_center_crop_rgb(&cropped, 4, 0).is_err());
}

#[test]
fn e2e_wan_standard_normal_sampler_determinism_and_odd_counts() {
    assert!(sample_standard_normal(1, 0).is_empty());
    let odd = sample_standard_normal(42, 13);
    assert_eq!(odd.len(), 13);
    assert_eq!(odd, sample_standard_normal(42, 13));
    assert_ne!(odd, sample_standard_normal(43, 13));
    assert!(odd.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_wan_model_registry_variant_disambiguation_and_missing_rejection() {
    let dir = tempdir().expect("tempdir");
    assert!(
        WanModelRegistry::new(dir.path().join("no-such-dir"))
            .discover()
            .is_err()
    );

    let root = dir.path().join("wan_hub");
    fs::create_dir_all(&root).expect("mkdir");
    for name in [
        "wan2.2_i2v_high_noise_14B_fp8.safetensors",
        "wan2.2_i2v_low_noise_14B_fp8.safetensors",
        "wan2.2_ti2v_5B_fp16.safetensors",
        "umt5_xxl_fp8.safetensors",
        "wan_2.1_vae.safetensors",
        "wan2.2_vae.safetensors",
    ] {
        fs::write(root.join(name), b"").expect("touch");
    }

    let reg = WanModelRegistry::new(root);
    assert!(reg.discover().is_err());

    let ext_tok = dir.path().join("ext_tokenizer.json");
    fs::write(&ext_tok, b"{}").expect("tok");

    let paths_5b = reg
        .discover_variant(Some(WanVariant::Ti2v5b), Some(&ext_tok))
        .expect("discover 5b");
    assert_eq!(paths_5b.variant, WanVariant::Ti2v5b);
    assert!(paths_5b.dit_low_paths.is_empty());
    assert!(
        paths_5b
            .vae_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("wan2.2_vae"))
    );

    let paths_14b = reg
        .discover_variant(Some(WanVariant::I2vA14b), Some(&ext_tok))
        .expect("discover 14b");
    assert_eq!(paths_14b.variant, WanVariant::I2vA14b);
    assert_eq!(paths_14b.dit_low_paths.len(), 1);
    assert!(
        paths_14b
            .vae_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("wan_2.1_vae"))
    );

    assert!(
        reg.discover_variant(Some(WanVariant::T2vA14b), Some(&ext_tok))
            .is_err()
    );
}

#[test]
fn e2e_wan_lora_alpha_dtype_variants_and_zero_strength_fp8_noop() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("alpha_dtypes.safetensors");
    write_st_entries(
        &path,
        &[
            (
                "blocks.0.self_attn.q.lora_down.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[1.0; 8]),
            ),
            (
                "blocks.0.self_attn.q.lora_up.weight",
                Dtype::F32,
                vec![4, 2],
                f32_bytes(&[1.0; 8]),
            ),
            (
                "blocks.0.self_attn.q.alpha",
                Dtype::BF16,
                vec![],
                bf16::from_f32(6.0).to_le_bytes().to_vec(),
            ),
            (
                "blocks.0.self_attn.k.lora_down.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[1.0; 8]),
            ),
            (
                "blocks.0.self_attn.k.lora_up.weight",
                Dtype::F32,
                vec![4, 2],
                f32_bytes(&[1.0; 8]),
            ),
            (
                "blocks.0.self_attn.k.alpha",
                Dtype::F16,
                vec![],
                half::f16::from_f32(8.0).to_le_bytes().to_vec(),
            ),
            (
                "blocks.0.self_attn.v.lora_down.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[1.0; 8]),
            ),
            (
                "blocks.0.self_attn.v.lora_up.weight",
                Dtype::F32,
                vec![4, 2],
                f32_bytes(&[1.0; 8]),
            ),
            (
                "blocks.0.self_attn.v.alpha",
                Dtype::I64,
                vec![],
                10i64.to_le_bytes().to_vec(),
            ),
        ],
    )
    .expect("write alphas");

    let set = WanLoraSet::load(&path, 1.0).expect("load multi-alpha");
    assert!((set.get("blocks.0.self_attn.q").expect("q").scale - 3.0).abs() < 1e-3);
    assert!((set.get("blocks.0.self_attn.k").expect("k").scale - 4.0).abs() < 1e-3);
    assert!((set.get("blocks.0.self_attn.v").expect("v").scale - 5.0).abs() < 1e-3);

    let zero_set = WanLoraSet::load(&path, 0.0).expect("load zero");
    let (q, s) = quantize_f32_to_f8e4m3_per_tensor(&[0.5; 16]);
    assert!(
        zero_set
            .merge_into_fp8("blocks.0.self_attn.q", &q, s, 4, 4)
            .is_none()
    );
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_gpu_e2e {
    use half::bf16;
    use tempfile::tempdir;
    use tensa_core::{Backend, dequantize_f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};
    use tensa_wan::{
        core::{WanDitConfig, WanUmt5Config, WanVariant, build_wan_rope_3d_tables},
        dit::{WanDitModel, WanDualExpertDit},
        umt5::WanUmt5Encoder,
    };

    use super::common::{
        ckpt::{cosine_sim, det_vec, write_st_map},
        cpu_ref::{cpu_adaln, cpu_linear, cpu_rope_3d},
        dit_umt5::{
            build_umt5_tensors, tiny_dit_cfg, tiny_umt5_cfg, write_dit_ckpt,
            write_wordlevel_tokenizer,
        },
        gpu::{assert_vram_reclaimed, open_gpu, run_causal_im2col_conv3d_bf16},
    };

    fn mini_dit_cfg() -> WanDitConfig {
        tiny_dit_cfg(WanVariant::I2vA14b, 128, 1, 16, 16, 8)
    }

    #[test]
    fn e2e_wan_metal_3d_causal_vae_frame_causality_and_cache_continuity() {
        let (_, gpu) = open_gpu().expect("WanGpu");
        let (c_in, c_out, t_in, h, w) = (8usize, 12usize, 4usize, 4usize, 4usize);
        let (frame_in, frame_out, k_total) = (h * w * c_in, h * w * c_out, 27 * c_in);

        let x_orig = det_vec(701, t_in * frame_in, 0.8);
        let mut x_future_perturbed = x_orig.clone();
        for v in &mut x_future_perturbed[3 * frame_in..4 * frame_in] {
            *v = -*v * 5.0 + 3.0;
        }
        let w_buf = gpu
            .buffer_from_f32_as_bf16(&det_vec(702, c_out * k_total, 0.1))
            .expect("w");
        let b_buf = gpu
            .buffer_from_f32_as_bf16(&det_vec(703, c_out, 0.05))
            .expect("b");
        let run_conv = |input: &[f32], t_len: usize, cache: Option<(&[f32], usize)>| {
            run_causal_im2col_conv3d_bf16(
                &gpu, input, cache, &w_buf, &b_buf, c_in, c_out, t_len, h, w, false,
            )
            .expect("conv3d")
        };

        let out_orig = run_conv(&x_orig, 4, None);
        let out_pert = run_conv(&x_future_perturbed, 4, None);

        assert_eq!(
            &out_orig[0..3 * frame_out],
            &out_pert[0..3 * frame_out],
            "FUTURE-TO-PAST LEAKAGE detected in 3D causal VAE convolution!"
        );
        assert_ne!(
            &out_orig[3 * frame_out..4 * frame_out],
            &out_pert[3 * frame_out..4 * frame_out],
            "perturbing frame 3 had no effect on frame 3"
        );

        let chunk0 = run_conv(&x_orig[0..2 * frame_in], 2, None);
        let chunk1 = run_conv(
            &x_orig[2 * frame_in..4 * frame_in],
            2,
            Some((&x_orig[0..2 * frame_in], 2)),
        );
        assert_eq!(&chunk0[..], &out_orig[0..2 * frame_out]);
        assert_eq!(&chunk1[..], &out_orig[2 * frame_out..4 * frame_out]);
    }

    #[test]
    fn e2e_wan_metal_dit_determinism_and_conditioning_sensitivity() {
        let (backend, gpu) = open_gpu().expect("WanGpu");
        let cfg = mini_dit_cfg();
        let dir = tempdir().expect("tempdir");
        let ckpt = dir.path().join("mini_dit.safetensors");
        write_dit_ckpt(&ckpt, &cfg, 0, true).expect("write dit");

        let (t_lat, h_lat, w_lat) = (2usize, 4usize, 4usize);
        let latent = det_vec(801, cfg.in_dim * t_lat * h_lat * w_lat, 0.5);
        let text_a = gpu
            .buffer_from_f32_as_bf16(&det_vec(802, cfg.text_len * cfg.text_dim, 0.5))
            .expect("ta");
        let text_b = gpu
            .buffer_from_f32_as_bf16(&det_vec(803, cfg.text_len * cfg.text_dim, 0.5))
            .expect("tb");

        let before = backend.current_allocated_bytes();
        {
            let model = WanDitModel::load(&gpu, cfg.clone(), &[ckpt], None).expect("load");
            let y1 = model
                .forward(
                    &gpu,
                    &latent,
                    t_lat,
                    h_lat,
                    w_lat,
                    800.0,
                    &text_a,
                    cfg.text_len,
                )
                .expect("f1");
            let y2 = model
                .forward(
                    &gpu,
                    &latent,
                    t_lat,
                    h_lat,
                    w_lat,
                    800.0,
                    &text_a,
                    cfg.text_len,
                )
                .expect("f2");
            let y_txt = model
                .forward(
                    &gpu,
                    &latent,
                    t_lat,
                    h_lat,
                    w_lat,
                    800.0,
                    &text_b,
                    cfg.text_len,
                )
                .expect("f_txt");
            let y_t = model
                .forward(
                    &gpu,
                    &latent,
                    t_lat,
                    h_lat,
                    w_lat,
                    200.0,
                    &text_a,
                    cfg.text_len,
                )
                .expect("f_t");

            assert_eq!(y1.len(), cfg.out_dim * t_lat * h_lat * w_lat);
            assert!(y1.iter().all(|v| v.is_finite()));
            assert_eq!(y1, y2, "DiT forward must be deterministic");
            assert_ne!(y1, y_txt, "DiT must respond to text conditioning");
            assert_ne!(y1, y_t, "DiT must respond to timestep conditioning");
        }
        assert_vram_reclaimed(&backend, before, 2 * 1024 * 1024, "DiT");
    }

    #[test]
    fn e2e_wan_metal_dual_expert_dit_moe_switching_and_eviction() {
        let (_, gpu) = open_gpu().expect("WanGpu");
        let cfg = mini_dit_cfg();
        let dir = tempdir().expect("tempdir");
        let (hi_ckpt, lo_ckpt) = (
            dir.path().join("hi.safetensors"),
            dir.path().join("lo.safetensors"),
        );
        write_dit_ckpt(&hi_ckpt, &cfg, 100, true).expect("hi");
        write_dit_ckpt(&lo_ckpt, &cfg, 500, true).expect("lo");

        let mut dual =
            WanDualExpertDit::new(cfg.clone(), vec![hi_ckpt], vec![lo_ckpt], None, None, 1.0);
        let (t_lat, h_lat, w_lat) = (2usize, 4usize, 4usize);
        let latent = det_vec(810, cfg.in_dim * t_lat * h_lat * w_lat, 0.5);
        let text = gpu
            .buffer_from_f32_as_bf16(&det_vec(811, cfg.text_len * cfg.text_dim, 0.5))
            .expect("text");

        let out_hi = dual
            .forward_for_timestep(
                &gpu,
                &latent,
                t_lat,
                h_lat,
                w_lat,
                950.0,
                &text,
                cfg.text_len,
            )
            .expect("hi");
        assert!(dual.resident_bytes() > 0);
        let out_lo = dual
            .forward_for_timestep(
                &gpu,
                &latent,
                t_lat,
                h_lat,
                w_lat,
                500.0,
                &text,
                cfg.text_len,
            )
            .expect("lo");
        assert!(out_hi.iter().all(|v| v.is_finite()) && out_lo.iter().all(|v| v.is_finite()));
        assert_ne!(out_hi, out_lo);

        dual.evict();
        assert_eq!(dual.resident_bytes(), 0);
    }

    #[test]
    fn e2e_wan_metal_umt5_encoder_active_masking_and_prompt_sensitivity() {
        let (_, gpu) = open_gpu().expect("WanGpu");
        let cfg = tiny_umt5_cfg(16, 64, 1, 12);
        let d = cfg.d_model;
        let dir = tempdir().expect("tempdir");
        let ckpt = dir.path().join("umt5.safetensors");
        let tok_path = dir.path().join("tokenizer.json");
        write_st_map(
            &ckpt,
            &build_umt5_tensors(&cfg, "shared.weight", false, true, 900),
        )
        .expect("umt5");
        write_wordlevel_tokenizer(&tok_path, &["ocean", "waves", "forest"]).expect("tok");

        let enc = WanUmt5Encoder::load(&gpu, cfg.clone(), &[ckpt], &tok_path).expect("load");
        assert_eq!(enc.tokenize("ocean waves").expect("tok a"), vec![2, 3, 1]);

        let out_a = gpu
            .read_bf16_as_f32(
                &enc.encode(&gpu, "ocean waves").expect("enc a"),
                cfg.max_seq_len * d,
            )
            .expect("read a");
        let out_b = gpu
            .read_bf16_as_f32(
                &enc.encode(&gpu, "forest waves").expect("enc b"),
                cfg.max_seq_len * d,
            )
            .expect("read b");
        assert!(out_a[3 * d..].iter().all(|&v| v == 0.0));
        assert!(out_b[3 * d..].iter().all(|&v| v == 0.0));
        assert_ne!(&out_a[..3 * d], &out_b[..3 * d]);
    }

    #[test]
    fn e2e_wan_metal_fp8_gemm_and_gemv_cpu_parity() {
        let (_, gpu) = open_gpu().expect("WanGpu");
        let (k, n) = (64usize, 48usize);
        let (w_f32, b_f32) = (det_vec(950, n * k, 0.3), det_vec(951, n, 0.1));
        let (w_q, w_scale) = quantize_f32_to_f8e4m3_per_tensor(&w_f32);
        let w_deq = dequantize_f8e4m3_to_f32(&w_q, w_scale);

        let w_buf = gpu.buffer_from_slice(&w_q).expect("w");
        let s_buf = gpu.buffer_from_slice(&[w_scale]).expect("s");
        let b_buf = gpu.buffer_from_f32_as_bf16(&b_f32).expect("b");

        for m in [1usize, 32usize] {
            let x_f32 = det_vec(952 + m as u64, m * k, 0.5);
            let x_buf = gpu.buffer_from_f32_as_bf16(&x_f32).expect("x");
            let y_buf = gpu.alloc_buffer(m * n * 2).expect("y");
            let batch = gpu.begin_batch().expect("batch");
            gpu.ops()
                .linear_fp8_bf16(
                    &batch,
                    x_buf.as_slice(),
                    &w_buf,
                    &s_buf,
                    Some(&b_buf),
                    y_buf.as_slice(),
                    m,
                    k,
                    n,
                    false,
                )
                .expect("fp8 linear");
            batch.commit_and_wait().expect("commit");
            let got = gpu.read_bf16_as_f32(&y_buf, m * n).expect("read");
            let cpu = cpu_linear(&x_f32, &w_deq, Some(&b_f32), m, k, n);
            assert!(
                cosine_sim(&got, &cpu) > 0.998,
                "FP8 linear m={m} cosine sim too low"
            );
        }
    }

    #[test]
    fn e2e_wan_metal_3d_rope_adaln_and_gate_residual_cpu_parity() {
        let (_, gpu) = open_gpu().expect("WanGpu");
        let (gt, gh, gw, nh, hd) = (2usize, 2usize, 2usize, 2usize, 64usize);
        let (seq, d) = (gt * gh * gw, nh * hd);

        let (cos_tbl, sin_tbl) = build_wan_rope_3d_tables(gt, gh, gw, hd, 10_000.0).expect("rope");
        let x_f32 = det_vec(960, seq * d, 0.8);
        let x_buf = gpu.buffer_from_f32_as_bf16(&x_f32).expect("x");
        let cos_buf = gpu.buffer_from_slice(&cos_tbl).expect("cos");
        let sin_buf = gpu.buffer_from_slice(&sin_tbl).expect("sin");
        let batch = gpu.begin_batch().expect("b");
        gpu.rope_3d_bf16(&batch, x_buf.as_slice(), &cos_buf, &sin_buf, seq, nh, hd)
            .expect("rope_3d");
        batch.commit_and_wait().expect("commit");
        let rope_gpu = gpu.read_bf16_as_f32(&x_buf, seq * d).expect("read");

        let mut rope_cpu = x_f32.clone();
        cpu_rope_3d(&mut rope_cpu, &cos_tbl, &sin_tbl, seq, nh, hd);
        assert!(cosine_sim(&rope_gpu, &rope_cpu) > 0.999);

        let (shift, scale, gate) = (
            det_vec(961, d, 0.2),
            det_vec(962, d, 0.2),
            det_vec(963, d, 0.5),
        );
        let x2_buf = gpu.buffer_from_f32_as_bf16(&x_f32).expect("x2");
        let sh_buf = gpu.buffer_from_slice(&shift).expect("sh");
        let sc_buf = gpu.buffer_from_slice(&scale).expect("sc");
        let g_buf = gpu.buffer_from_slice(&gate).expect("g");
        let adaln_buf = gpu.alloc_buffer(seq * d * 2).expect("adaln");
        let batch2 = gpu.begin_batch().expect("b2");
        gpu.adaln_modulate_bf16(
            &batch2,
            x2_buf.as_slice(),
            sh_buf.as_slice(),
            sc_buf.as_slice(),
            adaln_buf.as_slice(),
            seq,
            d,
            1e-6,
        )
        .expect("adaln");
        gpu.gate_residual_bf16(
            &batch2,
            x2_buf.as_slice(),
            adaln_buf.as_slice(),
            g_buf.as_slice(),
            seq,
            d,
        )
        .expect("gate");
        batch2.commit_and_wait().expect("commit2");
        let res_gpu = gpu.read_bf16_as_f32(&x2_buf, seq * d).expect("read res");

        let adaln_cpu = cpu_adaln(&x_f32, &shift, &scale, seq, d, 1e-6);
        let res_cpu: Vec<f32> = (0..seq * d)
            .map(|idx| x_f32[idx] + gate[idx % d] * adaln_cpu[idx])
            .collect();
        assert!(cosine_sim(&res_gpu, &res_cpu) > 0.999);
    }

    #[test]
    fn e2e_wan_metal_vae_upsample_2x_and_time_unshuffle_parity() {
        let (_, gpu) = open_gpu().expect("WanGpu");

        let (t, h, w, c) = (2usize, 3usize, 4usize, 6usize);
        let x = det_vec(970, t * h * w * c, 1.0);
        let x_buf = gpu.buffer_from_f32_as_bf16(&x).expect("x");
        let up_buf = gpu.alloc_buffer(t * (2 * h) * (2 * w) * c * 2).expect("up");
        let batch = gpu.begin_batch().expect("b");
        gpu.upsample_2x_nhwc_bf16(&batch, x_buf.as_slice(), up_buf.as_slice(), t, h, w, c)
            .expect("upsample");
        batch.commit_and_wait().expect("commit");
        let up_got = gpu
            .read_bf16_as_f32(&up_buf, t * 2 * h * 2 * w * c)
            .expect("read up");
        for ti in 0..t {
            for yi in 0..(2 * h) {
                for xi in 0..(2 * w) {
                    for ci in 0..c {
                        let want =
                            bf16::from_f32(x[((ti * h + yi / 2) * w + xi / 2) * c + ci]).to_f32();
                        assert_eq!(up_got[((ti * 2 * h + yi) * (2 * w) + xi) * c + ci], want);
                    }
                }
            }
        }

        let (t_in, hw, c_out) = (2usize, 6usize, 4usize);
        let tu_in = det_vec(971, t_in * hw * 2 * c_out, 1.0);
        let tu_buf = gpu.buffer_from_f32_as_bf16(&tu_in).expect("tu_in");
        let tu_out = gpu.alloc_buffer(2 * t_in * hw * c_out * 2).expect("tu_out");
        let batch2 = gpu.begin_batch().expect("b2");
        gpu.time_unshuffle_2x_nhwc_bf16(
            &batch2,
            tu_buf.as_slice(),
            tu_out.as_slice(),
            t_in,
            hw,
            c_out,
        )
        .expect("time_unshuffle");
        batch2.commit_and_wait().expect("commit2");
        let got_tu = gpu
            .read_bf16_as_f32(&tu_out, 2 * t_in * hw * c_out)
            .expect("read tu");
        for ti in 0..t_in {
            for sub in 0..2 {
                for s in 0..hw {
                    for ci in 0..c_out {
                        let want =
                            bf16::from_f32(tu_in[(ti * hw + s) * (2 * c_out) + sub * c_out + ci])
                                .to_f32();
                        assert_eq!(got_tu[((ti * 2 + sub) * hw + s) * c_out + ci], want);
                    }
                }
            }
        }
    }

    #[test]
    fn e2e_wan_metal_corrupt_and_missing_checkpoint_rejection() {
        let (_, gpu) = open_gpu().expect("WanGpu");
        let dir = tempdir().expect("tempdir");
        let corrupt = dir.path().join("corrupt.safetensors");
        std::fs::write(&corrupt, b"not-safetensors").expect("write");
        let bad_tok = dir.path().join("bad_tok.json");
        std::fs::write(&bad_tok, b"{bad").expect("write");

        let cfg = mini_dit_cfg();
        assert!(
            WanDitModel::load(
                &gpu,
                cfg.clone(),
                &[dir.path().join("missing.safetensors")],
                None
            )
            .is_err()
        );
        assert!(WanDitModel::load(&gpu, cfg, std::slice::from_ref(&corrupt), None).is_err());
        assert!(
            WanUmt5Encoder::load(&gpu, WanUmt5Config::default(), &[corrupt], &bad_tok).is_err()
        );
    }
}
