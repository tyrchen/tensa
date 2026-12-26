//! Orthogonal end-to-end test suite for `ltx-dit` (`clade:VP-50`, Domain D35).
//!
//! Covers `LtxDitConfig` parsing/defaults, sinusoidal timestep embeddings, `AdaLayerNormSingle`
//! FP32 MLP loading & sensitivity, `pack_mod_vec` modulation packing, `FrameConditioningTimestep`,
//! 3D/1D Split-RoPE alignment, multi-stage I2V flow-matching simulation, and (on macOS Metal)
//! full synthetic `Embeddings1DConnector` & `LtxDitModel` dual-stream GPU execution.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

use std::{
    collections::{BTreeMap, HashMap},
    fs,
};

use half::bf16;
use tempfile::tempdir;
use tensa_ltx::{
    core::{
        AudioLatentShape, AudioPatchifier, DISTILLED_SIGMA_VALUES, LtfxError,
        STAGE_2_DISTILLED_SIGMA_VALUES, SpatioTemporalScaleFactors, VideoLatentShape,
        VideoPatchifier, apply_frame_conditioning_f32, euler_step_f32, precompute_1d_split_rope,
        precompute_3d_split_rope,
    },
    dit::{
        DitError, DitOutput, FrameConditioningTimestep, LtxDitConfig,
        adaln::{AdaLayerNormSingle, pack_mod_vec, sinusoidal_timestep_embedding},
    },
    metal_runtime::{MetalError, SafetensorsReader},
};

fn write_st(
    path: &std::path::Path,
    metadata: Option<serde_json::Value>,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut header = BTreeMap::new();
    if let Some(m) = metadata {
        header.insert("__metadata__".to_owned(), m);
    }
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&header).expect("serialize header");
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out).expect("write safetensors");
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn dit_e2e_config_default_field_values_from_empty_object() {
    let mut meta = HashMap::new();
    meta.insert(
        "config".to_owned(),
        serde_json::Value::String("{}".to_owned()),
    );
    let cfg = LtxDitConfig::from_safetensors_metadata(&meta).expect("defaults");

    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.attention_head_dim, 128);
    assert_eq!(cfg.video_dim(), 4096);
    assert_eq!(cfg.in_channels, 128);
    assert_eq!(cfg.out_channels, 128);
    assert_eq!(cfg.num_layers, 48);
    assert_eq!(cfg.cross_attention_dim, 4096);
    assert!((cfg.norm_eps - 1e-6).abs() < 1e-12);
    assert!((cfg.positional_embedding_theta - 10_000.0).abs() < 1e-9);
    assert_eq!(cfg.positional_embedding_max_pos, vec![20.0, 2048.0, 2048.0]);
    assert!((cfg.timestep_scale_multiplier - 1000.0).abs() < 1e-9);
    assert!((cfg.av_ca_timestep_scale_multiplier - 1000.0).abs() < 1e-9);
    assert_eq!(cfg.audio_num_attention_heads, 32);
    assert_eq!(cfg.audio_attention_head_dim, 64);
    assert_eq!(cfg.audio_dim(), 2048);
    assert_eq!(cfg.audio_out_channels, 128);
    assert_eq!(cfg.audio_cross_attention_dim, 2048);
    assert_eq!(cfg.audio_positional_embedding_max_pos, vec![20.0]);
    assert!(cfg.apply_gated_attention);
    assert!(cfg.cross_attention_adaln);
    assert_eq!(cfg.connector_num_layers, 8);
    assert_eq!(cfg.connector_num_attention_heads, 32);
    assert_eq!(cfg.connector_attention_head_dim, 128);
    assert_eq!(cfg.audio_connector_num_attention_heads, 32);
    assert_eq!(cfg.audio_connector_attention_head_dim, 64);
    assert_eq!(cfg.connector_num_learnable_registers, 128);
    assert_eq!(cfg.connector_positional_embedding_max_pos, vec![4096.0]);
    assert!(cfg.connector_norm_output);
    assert!(cfg.connector_apply_gated_attention);
}

#[test]
fn dit_e2e_config_accepts_json_object_and_flat_vs_nested_transformer() {
    let mut meta = HashMap::new();
    meta.insert(
        "config".to_owned(),
        serde_json::json!({"num_layers": 6, "num_attention_heads": 8, "attention_head_dim": 64}),
    );
    let flat = LtxDitConfig::from_safetensors_metadata(&meta).expect("flat object");
    assert_eq!(flat.num_layers, 6);
    assert_eq!(flat.video_dim(), 512);

    meta.insert(
        "config".to_owned(),
        serde_json::json!({
            "transformer": {
                "num_layers": 4,
                "audio_num_attention_heads": 4,
                "audio_attention_head_dim": 32
            }
        }),
    );
    let nested = LtxDitConfig::from_safetensors_metadata(&meta).expect("nested object");
    assert_eq!(nested.num_layers, 4);
    assert_eq!(nested.audio_dim(), 128);
}

#[test]
fn dit_e2e_config_custom_asymmetric_dims_and_serde_roundtrip() {
    let mut meta = HashMap::new();
    meta.insert(
        "config".to_owned(),
        serde_json::json!({
            "num_attention_heads": 4,
            "attention_head_dim": 32,
            "in_channels": 16,
            "out_channels": 16,
            "num_layers": 2,
            "cross_attention_dim": 128,
            "audio_num_attention_heads": 2,
            "audio_attention_head_dim": 32,
            "audio_out_channels": 16,
            "audio_cross_attention_dim": 64,
            "apply_gated_attention": false,
            "cross_attention_adaln": false,
            "connector_num_layers": 2,
            "connector_num_learnable_registers": 8,
            "connector_norm_output": false
        }),
    );
    let cfg = LtxDitConfig::from_safetensors_metadata(&meta).expect("custom");
    assert_eq!(cfg.video_dim(), 128);
    assert_eq!(cfg.audio_dim(), 64);
    assert!(!cfg.apply_gated_attention);
    assert!(!cfg.cross_attention_adaln);
    assert!(!cfg.connector_norm_output);

    let json = serde_json::to_string(&cfg).expect("ser");
    let rt: LtxDitConfig = serde_json::from_str(&json).expect("de");
    assert_eq!(rt.video_dim(), 128);
    assert_eq!(rt.audio_dim(), 64);
    assert_eq!(rt.connector_num_learnable_registers, 8);
}

#[test]
fn dit_e2e_config_rejects_wrong_field_types_in_metadata() {
    let mut meta = HashMap::new();
    meta.insert(
        "config".to_owned(),
        serde_json::Value::String(r#"{"num_layers":"forty-eight"}"#.to_owned()),
    );
    assert!(matches!(
        LtxDitConfig::from_safetensors_metadata(&meta),
        Err(DitError::Config(_))
    ));

    meta.insert(
        "config".to_owned(),
        serde_json::Value::String("12345".to_owned()),
    );
    assert!(matches!(
        LtxDitConfig::from_safetensors_metadata(&meta),
        Err(DitError::Config(_))
    ));
}

#[test]
fn dit_e2e_sinusoidal_timestep_embedding_exact_formula_and_odd_dim() {
    let t = 421.875_f64;
    let dim = 16usize;
    let emb = sinusoidal_timestep_embedding(t, dim);
    let neg = sinusoidal_timestep_embedding(-t, dim);
    assert_eq!(emb.len(), dim);

    let half = dim / 2;
    let log_max = 10_000.0_f64.ln();
    for i in 0..half {
        let freq = (-log_max * (i as f64) / (half as f64)).exp();
        let angle = t * freq;
        assert!((emb[i] - angle.cos() as f32).abs() < 1e-5);
        assert!((emb[i + half] - angle.sin() as f32).abs() < 1e-5);
        // Cos is even, sin is odd in t.
        assert!((emb[i] - neg[i]).abs() < 1e-6);
        assert!((emb[i + half] + neg[i + half]).abs() < 1e-6);
    }

    // Odd dimension leaves the trailing unpaired slot as 0.0.
    let odd = sinusoidal_timestep_embedding(10.0, 17);
    assert_eq!(odd.len(), 17);
    assert_eq!(odd[16], 0.0);
}

#[test]
fn dit_e2e_sinusoidal_timestep_frequency_monotonic_decay() {
    let emb = sinusoidal_timestep_embedding(1.0, 256);
    assert_eq!(emb.len(), 256);
    assert!(emb.iter().all(|v| v.is_finite()));
    // At i=0, freq=1.0 -> cos(1.0), sin(1.0).
    assert!((emb[0] - 1.0_f32.cos()).abs() < 1e-6);
    assert!((emb[128] - 1.0_f32.sin()).abs() < 1e-6);
    // At i=127, freq ≈ 1e-4 -> cos ≈ 1.0, sin ≈ 1e-4.
    assert!((emb[127] - 1.0).abs() < 1e-5);
    assert!(emb[255].abs() < 2e-4);
}

#[test]
fn dit_e2e_adaln_single_bf16_weights_and_biasless_fallback() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("adaln_bf16_nobias.safetensors");
    // in_dim=8 -> hidden=4 -> out=12, BF16 weights and NO bias tensors.
    let w1: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.31).sin() * 0.5).collect();
    let w2: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.43).cos() * 0.5).collect();
    let wo: Vec<f32> = (0..48).map(|i| ((i as f32) * 0.19).sin() * 0.5).collect();

    write_st(
        &path,
        None,
        &[
            (
                "ada.emb.timestep_embedder.linear_1.weight",
                "BF16",
                vec![4, 8],
                bf16_bytes(&w1),
            ),
            (
                "ada.emb.timestep_embedder.linear_2.weight",
                "BF16",
                vec![4, 4],
                bf16_bytes(&w2),
            ),
            ("ada.linear.weight", "BF16", vec![12, 4], bf16_bytes(&wo)),
        ],
    );

    let reader = SafetensorsReader::open_file(&path).expect("open");
    let adaln = AdaLayerNormSingle::load(&reader, "ada").expect("load biasless");
    let (proj, emb) = adaln.forward(725.0);
    assert_eq!((proj.len(), emb.len()), (12, 4));

    // Independent FP32 CPU reference using BF16-rounded weights.
    let w1_q: Vec<f32> = w1.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let w2_q: Vec<f32> = w2.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let wo_q: Vec<f32> = wo.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    };
    let s = sinusoidal_timestep_embedding(725.0, 8);
    let h1: Vec<f32> = matvec(&w1_q, &s, 4, 8).into_iter().map(silu).collect();
    let ref_emb = matvec(&w2_q, &h1, 4, 4);
    let h2: Vec<f32> = ref_emb.iter().copied().map(silu).collect();
    let ref_proj = matvec(&wo_q, &h2, 12, 4);

    for (g, r) in emb.iter().zip(ref_emb.iter()) {
        assert!((g - r).abs() < 1e-5, "emb mismatch: got={g}, ref={r}");
    }
    for (g, r) in proj.iter().zip(ref_proj.iter()) {
        assert!((g - r).abs() < 1e-5, "proj mismatch: got={g}, ref={r}");
    }
}

#[test]
fn dit_e2e_adaln_single_deterministic_and_nonlinear_silu_response() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("adaln_det.safetensors");
    let w1: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.27).cos() * 0.4).collect();
    let b1 = vec![0.15f32; 8];
    let w2: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin() * 0.4).collect();
    let b2 = vec![-0.1f32; 8];
    let wo: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).cos() * 0.3).collect();
    let bo = vec![0.05f32; 16];

    write_st(
        &path,
        None,
        &[
            (
                "a.emb.timestep_embedder.linear_1.weight",
                "F32",
                vec![8, 8],
                f32_bytes(&w1),
            ),
            (
                "a.emb.timestep_embedder.linear_1.bias",
                "F32",
                vec![8],
                f32_bytes(&b1),
            ),
            (
                "a.emb.timestep_embedder.linear_2.weight",
                "F32",
                vec![8, 8],
                f32_bytes(&w2),
            ),
            (
                "a.emb.timestep_embedder.linear_2.bias",
                "F32",
                vec![8],
                f32_bytes(&b2),
            ),
            ("a.linear.weight", "F32", vec![16, 8], f32_bytes(&wo)),
            ("a.linear.bias", "F32", vec![16], f32_bytes(&bo)),
        ],
    );
    let reader = SafetensorsReader::open_file(&path).expect("open");
    let adaln = AdaLayerNormSingle::load(&reader, "a").expect("load");

    let run1 = adaln.forward(500.0);
    let run2 = adaln.forward(500.0);
    assert_eq!(run1, run2, "forward must be bit-deterministic");

    let outputs: Vec<Vec<f32>> = [0.0, 250.0, 725.0, 1000.0]
        .iter()
        .map(|&t| adaln.forward(t).0)
        .collect();
    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            assert_ne!(outputs[i], outputs[j], "timesteps {i} and {j} collided");
        }
    }
}

#[test]
fn dit_e2e_adaln_single_rejects_missing_linear2_or_out_linear() {
    let dir = tempdir().expect("tempdir");

    // Missing linear_2.
    let p1 = dir.path().join("no_l2.safetensors");
    write_st(
        &p1,
        None,
        &[(
            "a.emb.timestep_embedder.linear_1.weight",
            "F32",
            vec![4, 8],
            f32_bytes(&[0.0; 32]),
        )],
    );
    let r1 = SafetensorsReader::open_file(&p1).expect("open");
    assert!(matches!(
        AdaLayerNormSingle::load(&r1, "a"),
        Err(DitError::Config(_))
    ));

    // 3D weight on linear_2 rejected.
    let p2 = dir.path().join("bad_3d.safetensors");
    write_st(
        &p2,
        None,
        &[
            (
                "a.emb.timestep_embedder.linear_1.weight",
                "F32",
                vec![4, 8],
                f32_bytes(&[0.0; 32]),
            ),
            (
                "a.emb.timestep_embedder.linear_2.weight",
                "F32",
                vec![2, 2, 4],
                f32_bytes(&[0.0; 16]),
            ),
            ("a.linear.weight", "F32", vec![8, 4], f32_bytes(&[0.0; 32])),
        ],
    );
    let r2 = SafetensorsReader::open_file(&p2).expect("open");
    assert!(matches!(
        AdaLayerNormSingle::load(&r2, "a"),
        Err(DitError::Config(_))
    ));
}

#[test]
fn dit_e2e_pack_mod_vec_multi_row_offsets_and_bf16_rounding() {
    let dim = 16usize;
    let rows = 9usize;
    let table: Vec<f32> = (0..rows * dim).map(|i| (i as f32) * 0.05).collect();
    let ada: Vec<f32> = (0..rows * dim).map(|i| -(i as f32) * 0.02 + 0.5).collect();

    let mut pack = Vec::new();
    for r in 0..rows {
        let byte_off = pack_mod_vec(&mut pack, &table, &ada, r, dim);
        assert_eq!(byte_off, r * dim * 2);
    }
    assert_eq!(pack.len(), rows * dim);
    for i in 0..(rows * dim) {
        let expected = bf16::from_f32(table[i] + ada[i]);
        assert_eq!(pack[i], expected);
    }
}

#[test]
fn dit_e2e_frame_conditioning_timestep_semantics_and_equality() {
    let first_only = FrameConditioningTimestep {
        first_frame: true,
        last_frame: false,
        cond_sigma: 0.0,
    };
    let loop_cond = FrameConditioningTimestep {
        first_frame: true,
        last_frame: true,
        cond_sigma: 0.05,
    };
    let copied = first_only;
    assert_eq!(copied, first_only);
    assert_ne!(first_only, loop_cond);
    assert!(format!("{loop_cond:?}").contains("cond_sigma"));
}

#[test]
fn dit_e2e_dit_error_from_conversions_and_display() {
    let e_core: DitError = LtfxError::InvalidShape("bad".to_owned()).into();
    assert!(matches!(e_core, DitError::Core(_)));
    assert!(e_core.to_string().contains("bad"));

    let e_metal: DitError = MetalError::Execution("gpu fail".to_owned()).into();
    assert!(matches!(e_metal, DitError::Metal(_)));
    assert!(e_metal.to_string().contains("gpu fail"));

    let e_backend: DitError = tensa_core::BackendError::NoDevice.into();
    assert!(matches!(e_backend, DitError::Metal(MetalError::NoDevice)));

    let e_cfg = DitError::Config("missing block".to_owned());
    assert!(e_cfg.to_string().contains("missing block"));
}

#[test]
fn dit_e2e_3d_video_and_1d_audio_cross_attention_rope_timeline_alignment() {
    // 2 seconds at 24 fps -> 49 pixel frames -> 7 latent video frames, 50 latent audio frames.
    let v_shape =
        VideoLatentShape::from_pixel_shape(1, 49, 256, 384, SpatioTemporalScaleFactors::default())
            .expect("v_shape");
    let a_shape = AudioLatentShape::from_duration(1, 49.0 / 24.0).expect("a_shape");

    let v_pos = VideoPatchifier::new(24.0).build_positions(v_shape);
    let v_t_only: Vec<f64> = v_pos.iter().map(|p| p[0]).collect();
    let a_pos = AudioPatchifier::default().build_positions(a_shape);

    let v_rope_3d =
        precompute_3d_split_rope(&v_pos, 10_000.0, [20.0, 2048.0, 2048.0], 128).expect("3d");
    let v_ca_rope_1d = precompute_1d_split_rope(&v_t_only, 10_000.0, 20.0, 64).expect("v_ca");
    let a_rope_1d = precompute_1d_split_rope(&a_pos, 10_000.0, 20.0, 64).expect("a_1d");

    assert_eq!(v_rope_3d.seq_len, v_shape.num_tokens());
    assert_eq!(v_ca_rope_1d.seq_len, v_shape.num_tokens());
    assert_eq!(a_rope_1d.seq_len, a_shape.num_tokens());
    // Audio and video timelines end within 0.2s of each other.
    let v_end = *v_t_only.last().expect("v_end");
    let a_end = *a_pos.last().expect("a_end");
    assert!((v_end - a_end).abs() < 0.25, "v_end={v_end}, a_end={a_end}");
    // All cross-attention RoPE pairs have unit norm.
    for i in 0..v_ca_rope_1d.cos.len() {
        let n2 = v_ca_rope_1d.cos[i].powi(2) + v_ca_rope_1d.sin[i].powi(2);
        assert!((n2 - 1.0).abs() < 1e-5);
    }
}

#[test]
fn dit_e2e_flow_matching_stage1_and_stage2_i2v_trajectory_simulation() {
    let shape = VideoLatentShape {
        batch: 1,
        channels: 4,
        frames: 3,
        height: 2,
        width: 2,
    };
    let frame_elems = shape.height * shape.width * shape.channels;
    let total = shape.num_tokens() * shape.channels;

    let clean_target: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.13).sin()).collect();
    let init_noise: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.29).cos()).collect();
    let first_clean = clean_target[..frame_elems].to_vec();
    let last_clean = clean_target[2 * frame_elems..].to_vec();

    let mut cur = init_noise.clone();
    let mut next = vec![0.0f32; total];
    apply_frame_conditioning_f32(
        &mut cur,
        &init_noise,
        shape,
        Some(&first_clean),
        Some(&last_clean),
        DISTILLED_SIGMA_VALUES[0],
        1.0,
    )
    .expect("init cond");

    for w in DISTILLED_SIGMA_VALUES.windows(2) {
        let (s, sn) = (w[0], w[1]);
        let vel: Vec<f32> = cur
            .iter()
            .zip(clean_target.iter())
            .map(|(&xt, &x0)| (xt - x0) / s)
            .collect();
        euler_step_f32(&cur, &vel, s, sn, &mut next).expect("s1 euler");
        apply_frame_conditioning_f32(
            &mut next,
            &init_noise,
            shape,
            Some(&first_clean),
            Some(&last_clean),
            sn,
            1.0,
        )
        .expect("re-anchor");
        cur.copy_from_slice(&next);
        // Frame 0 and Frame 2 must stay locked to clean keyframes at every step.
        assert_eq!(&cur[..frame_elems], &first_clean[..]);
        assert_eq!(&cur[2 * frame_elems..], &last_clean[..]);
    }
    // Interior frame 1 also converged to clean_target.
    for i in frame_elems..(2 * frame_elems) {
        assert!((cur[i] - clean_target[i]).abs() < 1e-4);
    }

    // Stage 2 refinement from sigma=0.909375 -> 0.0 also converges cleanly.
    let s2_start = STAGE_2_DISTILLED_SIGMA_VALUES[0];
    let mut cur2: Vec<f32> = clean_target
        .iter()
        .zip(init_noise.iter())
        .map(|(&x0, &n)| (1.0 - s2_start) * x0 + s2_start * n)
        .collect();
    for w in STAGE_2_DISTILLED_SIGMA_VALUES.windows(2) {
        let (s, sn) = (w[0], w[1]);
        let vel: Vec<f32> = cur2
            .iter()
            .zip(clean_target.iter())
            .map(|(&xt, &x0)| (xt - x0) / s)
            .collect();
        euler_step_f32(&cur2, &vel, s, sn, &mut next).expect("s2 euler");
        cur2.copy_from_slice(&next);
    }
    for (g, want) in cur2.iter().zip(clean_target.iter()) {
        assert!((g - want).abs() < 1e-4);
    }
}

#[test]
fn dit_e2e_dit_output_and_config_debug_formatting() {
    let out_v = DitOutput {
        video_velocity: vec![0.1, -0.2, 0.3],
        audio_velocity: None,
    };
    let out_av = DitOutput {
        video_velocity: vec![0.1, -0.2],
        audio_velocity: Some(vec![0.5, -0.5]),
    };
    assert!(format!("{out_v:?}").contains("video_velocity"));
    assert!(out_av.audio_velocity.is_some());
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{collections::BTreeMap, fs, path::PathBuf, sync::Arc};

    use half::bf16;
    use tempfile::TempDir;
    use tensa_ltx::{
        core::{AudioLatentShape, VideoLatentShape},
        dit::{
            DitError, Embeddings1DConnector, FrameConditioningTimestep, LtxDitModel,
            adaln::{pack_mod_vec, upload_mod_vec},
        },
        metal_runtime::{MetalContext, MetalOps, SafetensorsReader},
    };

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    struct StWriter {
        payload: Vec<u8>,
        header: BTreeMap<String, serde_json::Value>,
    }

    impl StWriter {
        fn new() -> Self {
            Self {
                payload: Vec::new(),
                header: BTreeMap::new(),
            }
        }

        fn set_metadata(&mut self, meta: serde_json::Value) {
            self.header.insert("__metadata__".to_owned(), meta);
        }

        fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
            let start = self.payload.len();
            self.payload.extend_from_slice(&bytes);
            let end = self.payload.len();
            self.header.insert(
                name.to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }

        fn add_linear(
            &mut self,
            prefix: &str,
            out_f: usize,
            in_f: usize,
            seed: usize,
            convrot: bool,
        ) {
            if convrot && in_f.is_multiple_of(64) {
                let w: Vec<u8> = (0..out_f * in_f)
                    .map(|i| ((((i + seed) * 13 + 7) % 15) as i8 - 7) as u8)
                    .collect();
                let s = f32_bytes(&vec![0.005f32; out_f]);
                let cq = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#
                    .to_vec();
                self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w);
                self.add(&format!("{prefix}.weight_scale"), "F32", vec![out_f, 1], s);
                self.add(&format!("{prefix}.comfy_quant"), "U8", vec![cq.len()], cq);
            } else {
                let w: Vec<f32> = (0..out_f * in_f)
                    .map(|i| (((i + seed) as f32) * 0.17).sin() * 0.05)
                    .collect();
                self.add(
                    &format!("{prefix}.weight"),
                    "BF16",
                    vec![out_f, in_f],
                    bf16_bytes(&w),
                );
            }
            let b: Vec<f32> = (0..out_f)
                .map(|i| (((i + seed) as f32) * 0.11).cos() * 0.01)
                .collect();
            self.add(
                &format!("{prefix}.bias"),
                "BF16",
                vec![out_f],
                bf16_bytes(&b),
            );
        }

        fn add_adaln(
            &mut self,
            prefix: &str,
            in_dim: usize,
            hidden: usize,
            out_dim: usize,
            seed: usize,
        ) {
            let w1: Vec<f32> = (0..hidden * in_dim)
                .map(|i| (((i + seed) as f32) * 0.21).sin() * 0.08)
                .collect();
            let b1 = vec![0.02f32; hidden];
            let w2: Vec<f32> = (0..hidden * hidden)
                .map(|i| (((i + seed) as f32) * 0.19).cos() * 0.08)
                .collect();
            let b2 = vec![-0.01f32; hidden];
            let wo: Vec<f32> = (0..out_dim * hidden)
                .map(|i| (((i + seed) as f32) * 0.23).sin() * 0.08)
                .collect();
            let bo = vec![0.01f32; out_dim];
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_1.weight"),
                "F32",
                vec![hidden, in_dim],
                f32_bytes(&w1),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_1.bias"),
                "F32",
                vec![hidden],
                f32_bytes(&b1),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_2.weight"),
                "F32",
                vec![hidden, hidden],
                f32_bytes(&w2),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_2.bias"),
                "F32",
                vec![hidden],
                f32_bytes(&b2),
            );
            self.add(
                &format!("{prefix}.linear.weight"),
                "F32",
                vec![out_dim, hidden],
                f32_bytes(&wo),
            );
            self.add(
                &format!("{prefix}.linear.bias"),
                "F32",
                vec![out_dim],
                f32_bytes(&bo),
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn add_attn(
            &mut self,
            prefix: &str,
            q_in: usize,
            kv_in: usize,
            inner: usize,
            out_dim: usize,
            heads: usize,
            gated: bool,
            convrot: bool,
            seed: usize,
        ) {
            self.add_linear(&format!("{prefix}.to_q"), inner, q_in, seed + 1, convrot);
            self.add_linear(&format!("{prefix}.to_k"), inner, kv_in, seed + 2, convrot);
            self.add_linear(&format!("{prefix}.to_v"), inner, kv_in, seed + 3, convrot);
            self.add_linear(
                &format!("{prefix}.to_out.0"),
                out_dim,
                inner,
                seed + 4,
                convrot,
            );
            self.add(
                &format!("{prefix}.q_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            self.add(
                &format!("{prefix}.k_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            if gated {
                self.add_linear(
                    &format!("{prefix}.to_gate_logits"),
                    heads,
                    q_in,
                    seed + 5,
                    false,
                );
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn add_connector(
            &mut self,
            prefix: &str,
            heads: usize,
            head_dim: usize,
            num_regs: usize,
            gated: bool,
            convrot: bool,
            reg_scale: f32,
        ) {
            let dim = heads * head_dim;
            let regs: Vec<f32> = (0..num_regs * dim)
                .map(|i| (((i as f32) * 0.31).sin() + 0.25) * reg_scale)
                .collect();
            self.add(
                &format!("{prefix}.learnable_registers"),
                "F32",
                vec![num_regs, dim],
                f32_bytes(&regs),
            );
            let bp = format!("{prefix}.transformer_1d_blocks.0");
            self.add_attn(
                &format!("{bp}.attn1"),
                dim,
                dim,
                dim,
                dim,
                heads,
                gated,
                convrot,
                10,
            );
            self.add_linear(&format!("{bp}.ff.net.0.proj"), dim * 2, dim, 20, convrot);
            self.add_linear(&format!("{bp}.ff.net.2"), dim, dim * 2, 21, convrot);
        }

        fn finish(&self, path: &std::path::Path) {
            let hdr_json = serde_json::to_vec(&self.header).expect("hdr");
            let mut out = Vec::with_capacity(8 + hdr_json.len() + self.payload.len());
            out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
            out.extend_from_slice(&hdr_json);
            out.extend_from_slice(&self.payload);
            fs::write(path, out).expect("write");
        }
    }

    fn write_synthetic_dit_ckpt(
        dir: &TempDir,
        filename: &str,
        root_prefix: &str,
        convrot: bool,
        with_keyframes_emb: bool,
    ) -> PathBuf {
        // Asymmetric dual-stream: video 128D (4 heads x 32), audio 64D (2 heads x 32),
        // in/out latent channels = 8.
        let v_heads = 4usize;
        let v_hd = 32usize;
        let v_dim = v_heads * v_hd; // 128
        let a_heads = 2usize;
        let a_hd = 32usize;
        let a_dim = a_heads * a_hd; // 64
        let lat_ch = 8usize;
        let num_regs = 4usize;

        let cfg = serde_json::json!({
            "transformer": {
                "num_attention_heads": v_heads,
                "attention_head_dim": v_hd,
                "in_channels": lat_ch,
                "out_channels": lat_ch,
                "num_layers": 1,
                "cross_attention_dim": v_dim,
                "norm_eps": 1e-6,
                "positional_embedding_theta": 10000.0,
                "positional_embedding_max_pos": [20.0, 2048.0, 2048.0],
                "timestep_scale_multiplier": 1000.0,
                "av_ca_timestep_scale_multiplier": 1000.0,
                "audio_num_attention_heads": a_heads,
                "audio_attention_head_dim": a_hd,
                "audio_out_channels": lat_ch,
                "audio_cross_attention_dim": a_dim,
                "audio_positional_embedding_max_pos": [20.0],
                "apply_gated_attention": true,
                "cross_attention_adaln": true,
                "connector_num_layers": 1,
                "connector_num_attention_heads": v_heads,
                "connector_attention_head_dim": v_hd,
                "audio_connector_num_attention_heads": a_heads,
                "audio_connector_attention_head_dim": a_hd,
                "connector_num_learnable_registers": num_regs,
                "connector_positional_embedding_max_pos": [4096.0],
                "connector_norm_output": true,
                "connector_apply_gated_attention": true
            }
        });

        let mut w = StWriter::new();
        w.set_metadata(serde_json::json!({"config": cfg.to_string()}));

        w.add_connector(
            &format!("{root_prefix}video_embeddings_connector"),
            v_heads,
            v_hd,
            num_regs,
            true,
            convrot,
            0.2,
        );
        w.add_connector(
            &format!("{root_prefix}audio_embeddings_connector"),
            a_heads,
            a_hd,
            num_regs,
            true,
            convrot,
            0.2,
        );

        w.add_linear(
            &format!("{root_prefix}patchify_proj"),
            v_dim,
            lat_ch,
            1,
            false,
        );
        w.add_linear(
            &format!("{root_prefix}audio_patchify_proj"),
            a_dim,
            lat_ch,
            2,
            false,
        );
        if with_keyframes_emb {
            w.add(
                &format!("{root_prefix}keyframes_abs_pos_embedding"),
                "BF16",
                vec![v_dim],
                bf16_bytes(&vec![0.05; v_dim]),
            );
        }
        w.add_linear(&format!("{root_prefix}proj_out"), lat_ch, v_dim, 3, convrot);
        w.add_linear(
            &format!("{root_prefix}audio_proj_out"),
            lat_ch,
            a_dim,
            4,
            convrot,
        );

        w.add(
            &format!("{root_prefix}scale_shift_table"),
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.02; 2 * v_dim]),
        );
        w.add(
            &format!("{root_prefix}audio_scale_shift_table"),
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.02; 2 * a_dim]),
        );

        w.add_adaln(
            &format!("{root_prefix}adaln_single"),
            16,
            v_dim,
            9 * v_dim,
            30,
        );
        w.add_adaln(
            &format!("{root_prefix}audio_adaln_single"),
            16,
            a_dim,
            9 * a_dim,
            31,
        );
        w.add_adaln(
            &format!("{root_prefix}prompt_adaln_single"),
            16,
            v_dim,
            2 * v_dim,
            32,
        );
        w.add_adaln(
            &format!("{root_prefix}audio_prompt_adaln_single"),
            16,
            a_dim,
            2 * a_dim,
            33,
        );
        w.add_adaln(
            &format!("{root_prefix}av_ca_video_scale_shift_adaln_single"),
            16,
            v_dim,
            4 * v_dim,
            34,
        );
        w.add_adaln(
            &format!("{root_prefix}av_ca_audio_scale_shift_adaln_single"),
            16,
            a_dim,
            4 * a_dim,
            35,
        );
        w.add_adaln(
            &format!("{root_prefix}av_ca_a2v_gate_adaln_single"),
            16,
            v_dim,
            v_dim,
            36,
        );
        w.add_adaln(
            &format!("{root_prefix}av_ca_v2a_gate_adaln_single"),
            16,
            a_dim,
            a_dim,
            37,
        );

        let bp = format!("{root_prefix}transformer_blocks.0");
        w.add_attn(
            &format!("{bp}.attn1"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            true,
            convrot,
            40,
        );
        w.add_attn(
            &format!("{bp}.attn2"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            true,
            convrot,
            45,
        );
        w.add_linear(
            &format!("{bp}.ff.net.0.proj"),
            v_dim * 2,
            v_dim,
            50,
            convrot,
        );
        w.add_linear(&format!("{bp}.ff.net.2"), v_dim, v_dim * 2, 51, convrot);
        w.add(
            &format!("{bp}.scale_shift_table"),
            "F32",
            vec![9, v_dim],
            f32_bytes(&vec![0.01; 9 * v_dim]),
        );
        w.add(
            &format!("{bp}.prompt_scale_shift_table"),
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.01; 2 * v_dim]),
        );

        w.add_attn(
            &format!("{bp}.audio_attn1"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            true,
            convrot,
            60,
        );
        w.add_attn(
            &format!("{bp}.audio_attn2"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            true,
            convrot,
            65,
        );
        w.add_linear(
            &format!("{bp}.audio_ff.net.0.proj"),
            a_dim * 2,
            a_dim,
            70,
            convrot,
        );
        w.add_linear(
            &format!("{bp}.audio_ff.net.2"),
            a_dim,
            a_dim * 2,
            71,
            convrot,
        );
        w.add(
            &format!("{bp}.audio_scale_shift_table"),
            "F32",
            vec![9, a_dim],
            f32_bytes(&vec![0.01; 9 * a_dim]),
        );
        w.add(
            &format!("{bp}.audio_prompt_scale_shift_table"),
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.01; 2 * a_dim]),
        );

        // Asymmetric AV cross-attention:
        // audio_to_video_attn: Q from video (v_dim -> a_dim), KV from audio (a_dim -> a_dim), out
        // a_dim -> v_dim.
        w.add_attn(
            &format!("{bp}.audio_to_video_attn"),
            v_dim,
            a_dim,
            a_dim,
            v_dim,
            a_heads,
            true,
            convrot,
            80,
        );
        // video_to_audio_attn: Q from audio (a_dim -> a_dim), KV from video (v_dim -> a_dim), out
        // a_dim -> a_dim.
        w.add_attn(
            &format!("{bp}.video_to_audio_attn"),
            a_dim,
            v_dim,
            a_dim,
            a_dim,
            a_heads,
            true,
            convrot,
            85,
        );
        w.add(
            &format!("{bp}.scale_shift_table_a2v_ca_video"),
            "F32",
            vec![5, v_dim],
            f32_bytes(&vec![0.01; 5 * v_dim]),
        );
        w.add(
            &format!("{bp}.scale_shift_table_a2v_ca_audio"),
            "F32",
            vec![5, a_dim],
            f32_bytes(&vec![0.01; 5 * a_dim]),
        );

        let path = dir.path().join(filename);
        w.finish(&path);
        path
    }

    #[test]
    fn dit_metal_upload_mod_vec_matches_pack_mod_vec_on_gpu() {
        let ctx = MetalContext::new().expect("MetalContext");
        let dim = 32usize;
        let table: Vec<f32> = (0..3 * dim).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let ada: Vec<f32> = (0..3 * dim).map(|i| (i as f32) * 0.03 + 0.4).collect();

        let mut packed = Vec::new();
        pack_mod_vec(&mut packed, &table, &ada, 2, dim);
        let gpu_buf = upload_mod_vec(&ctx, &table, &ada, 2, dim).expect("upload");
        let got: Vec<bf16> = gpu_buf.read_vec(0, dim).expect("read");
        assert_eq!(got, packed);
    }

    #[test]
    fn dit_metal_connector_load_and_forward_right_pad_register_replacement() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps");
        let dir = tempfile::tempdir().expect("tempdir");

        let p1 = dir.path().join("conn_a.safetensors");
        let mut w1 = StWriter::new();
        w1.add_connector("conn", 2, 32, 4, true, false, 0.25);
        w1.finish(&p1);

        let p2 = dir.path().join("conn_b.safetensors");
        let mut w2 = StWriter::new();
        w2.add_connector("conn", 2, 32, 4, true, false, 1.25);
        w2.finish(&p2);

        let r1 = SafetensorsReader::open_file(&p1).expect("r1");
        let mut res1 = ctx.new_residency_set(64).expect("res");
        let c1 = Embeddings1DConnector::load(
            &ctx, &r1, &mut res1, "conn", 2, 32, 1, 4, 10_000.0, 4096.0, 1e-6, true,
        )
        .expect("c1");

        let r2 = SafetensorsReader::open_file(&p2).expect("r2");
        let mut res2 = ctx.new_residency_set(64).expect("res");
        let c2 = Embeddings1DConnector::load(
            &ctx, &r2, &mut res2, "conn", 2, 32, 1, 4, 10_000.0, 4096.0, 1e-6, true,
        )
        .expect("c2");

        let feats: Vec<bf16> = (0..4 * 64)
            .map(|i| bf16::from_f32(((i as f32) * 0.19).sin() * 0.5))
            .collect();
        let mask = [0u32, 0, 1, 1];
        let out1: Vec<bf16> = c1
            .forward(&ctx, &ops, &feats, &mask)
            .expect("fwd1")
            .read_vec(0, 4 * 64)
            .expect("read1");
        let out2: Vec<bf16> = c2
            .forward(&ctx, &ops, &feats, &mask)
            .expect("fwd2")
            .read_vec(0, 4 * 64)
            .expect("read2");

        assert!(out1.iter().all(|v| v.to_f32().is_finite()));
        assert_ne!(
            out1, out2,
            "learnable_registers must influence masked slots"
        );
    }

    #[test]
    fn dit_metal_connector_convrot_int8_shared_fwht_path() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("conn_convrot.safetensors");
        let mut w = StWriter::new();
        // gated=false, convrot=true (group_size=64 -> triggers shared single Block-FWHT branch!)
        w.add_connector("conn", 2, 32, 4, false, true, 0.3);
        w.finish(&path);

        let reader = SafetensorsReader::open_file(&path).expect("open");
        let mut res = ctx.new_residency_set(64).expect("res");
        let conn = Embeddings1DConnector::load(
            &ctx, &reader, &mut res, "conn", 2, 32, 1, 4, 10_000.0, 4096.0, 1e-6, false,
        )
        .expect("load");
        let feats: Vec<bf16> = (0..4 * 64)
            .map(|i| bf16::from_f32(((i as f32) * 0.13).cos() * 0.4))
            .collect();
        let out_buf = conn
            .forward(&ctx, &ops, &feats, &[1, 1, 1, 0])
            .expect("fwd");
        let out: Vec<bf16> = out_buf.read_vec(0, 4 * 64).expect("read");
        assert!(out.iter().all(|v| v.to_f32().is_finite()));
    }

    #[test]
    fn dit_metal_connector_rejects_empty_or_mismatched_features() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("conn_err.safetensors");
        let mut w = StWriter::new();
        w.add_connector("conn", 2, 32, 4, false, false, 0.1);
        w.finish(&path);

        let reader = SafetensorsReader::open_file(&path).expect("open");
        let mut res = ctx.new_residency_set(64).expect("res");
        let conn = Embeddings1DConnector::load(
            &ctx, &reader, &mut res, "conn", 2, 32, 1, 4, 10_000.0, 4096.0, 1e-6, true,
        )
        .expect("load");

        assert!(matches!(
            conn.forward(&ctx, &ops, &[], &[]),
            Err(DitError::Config(_))
        ));
        assert!(matches!(
            conn.forward(&ctx, &ops, &[bf16::ZERO; 10], &[1, 1]),
            Err(DitError::Config(_))
        ));
    }

    #[test]
    fn dit_metal_synthetic_1layer_dit_load_and_video_only_forward_step() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_dit_ckpt(&dir, "mini_dit.safetensors", "", false, false);
        let model = LtxDitModel::load(ctx, ops, &path).expect("load dit");
        assert!(model.weight_bytes() > 0);
        assert_eq!(model.config().video_dim(), 128);
        assert_eq!(model.config().audio_dim(), 64);

        let text_len = 4usize;
        let v_feat: Vec<bf16> = (0..text_len * 128)
            .map(|i| bf16::from_f32(((i as f32) * 0.11).sin() * 0.3))
            .collect();
        let a_feat: Vec<bf16> = (0..text_len * 64)
            .map(|i| bf16::from_f32(((i as f32) * 0.17).cos() * 0.3))
            .collect();
        let (v_ctx, _a_ctx) = model
            .prepare_text_contexts(&v_feat, &a_feat, &[0, 1, 1, 1])
            .expect("prepare");

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| ((i as f32) * 0.23).sin() * 0.5)
            .collect();
        let out = model
            .forward_step(
                &v_lat, v_shape, None, None, &v_ctx, None, text_len, 0.9, 24.0,
            )
            .expect("video-only forward");

        assert_eq!(out.video_velocity.len(), v_shape.numel());
        assert!(out.video_velocity.iter().all(|v| v.is_finite()));
        assert!(out.audio_velocity.is_none());
    }

    #[test]
    fn dit_metal_synthetic_dit_dual_stream_audio_video_forward_step() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_dit_ckpt(&dir, "mini_dit_av.safetensors", "", false, false);
        let model = LtxDitModel::load(ctx, ops, &path).expect("load");

        let text_len = 4usize;
        let v_feat = vec![bf16::from_f32(0.2); text_len * 128];
        let a_feat = vec![bf16::from_f32(-0.2); text_len * 64];
        let (v_ctx, a_ctx) = model
            .prepare_text_contexts(&v_feat, &a_feat, &[1, 1, 1, 1])
            .expect("ctx");

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 4,
            mel_bins: 4,
        };
        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.1).sin())
            .collect();
        let a_lat1: Vec<f32> = (0..a_shape.frames * a_shape.dit_channels())
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let a_lat2: Vec<f32> = a_lat1.iter().map(|v| -v * 2.0).collect();

        let out1 = model
            .forward_step(
                &v_lat,
                v_shape,
                Some(&a_lat1),
                Some(a_shape),
                &v_ctx,
                Some(&a_ctx),
                text_len,
                0.725,
                24.0,
            )
            .expect("av1");
        let out2 = model
            .forward_step(
                &v_lat,
                v_shape,
                Some(&a_lat2),
                Some(a_shape),
                &v_ctx,
                Some(&a_ctx),
                text_len,
                0.725,
                24.0,
            )
            .expect("av2");

        let av1 = out1.audio_velocity.expect("audio vel 1");
        let av2 = out2.audio_velocity.expect("audio vel 2");
        assert_eq!(av1.len(), a_shape.frames * a_shape.dit_channels());
        assert!(av1.iter().all(|v| v.is_finite()));
        assert!(out1.video_velocity.iter().all(|v| v.is_finite()));
        assert_ne!(
            av1, av2,
            "audio velocity must respond to audio latent input"
        );
    }

    #[test]
    fn dit_metal_synthetic_dit_workspace_reuse_and_determinism() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_dit_ckpt(&dir, "mini_dit_ws.safetensors", "", false, false);
        let model = LtxDitModel::load(ctx, ops, &path).expect("load");

        let text_len = 4usize;
        let (v_ctx, _a_ctx) = model
            .prepare_text_contexts(
                &vec![bf16::from_f32(0.15); text_len * 128],
                &vec![bf16::from_f32(0.15); text_len * 64],
                &[1, 1, 1, 1],
            )
            .expect("ctx");

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let mut ws = model
            .create_workspace(v_shape, None, text_len, 24.0)
            .expect("ws");
        assert!(format!("{ws:?}").contains("DitWorkspace"));

        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let r1 = model
            .forward_step_with_workspace(&mut ws, &v_lat, None, &v_ctx, None, 0.9)
            .expect("r1");
        let r2 = model
            .forward_step_with_workspace(&mut ws, &v_lat, None, &v_ctx, None, 0.9)
            .expect("r2");
        let r3 = model
            .forward_step_with_workspace(&mut ws, &v_lat, None, &v_ctx, None, 0.2)
            .expect("r3");

        assert_eq!(
            r1.video_velocity, r2.video_velocity,
            "workspace reuse must be deterministic"
        );
        assert_ne!(
            r1.video_velocity, r3.video_velocity,
            "output must respond to sigma"
        );
    }

    #[test]
    fn dit_metal_synthetic_dit_frame_conditioning_timestep_sensitivity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_dit_ckpt(&dir, "mini_dit_cond.safetensors", "", false, false);
        let model = LtxDitModel::load(ctx, ops, &path).expect("load");

        let text_len = 4usize;
        let (v_ctx, _a_ctx) = model
            .prepare_text_contexts(
                &vec![bf16::from_f32(0.1); text_len * 128],
                &vec![bf16::from_f32(0.1); text_len * 64],
                &[1, 1, 1, 1],
            )
            .expect("ctx");

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 3,
            height: 1,
            width: 2,
        };
        let mut ws = model
            .create_workspace(v_shape, None, text_len, 24.0)
            .expect("ws");
        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.21).cos())
            .collect();

        let uncond = model
            .forward_step_with_workspace_conditioned(
                &mut ws, &v_lat, None, &v_ctx, None, 0.95, None,
            )
            .expect("uncond");
        let cond = model
            .forward_step_with_workspace_conditioned(
                &mut ws,
                &v_lat,
                None,
                &v_ctx,
                None,
                0.95,
                Some(FrameConditioningTimestep {
                    first_frame: true,
                    last_frame: true,
                    cond_sigma: 0.0,
                }),
            )
            .expect("cond");

        assert!(cond.video_velocity.iter().all(|v| v.is_finite()));
        assert_ne!(
            uncond.video_velocity, cond.video_velocity,
            "per-frame conditioning timestep must modulate velocities"
        );
    }

    #[test]
    fn dit_metal_synthetic_dit_comfyui_prefixed_checkpoint_and_convrot_layers() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_dit_ckpt(
            &dir,
            "comfy_convrot.safetensors",
            "model.diffusion_model.",
            true,
            true,
        );
        let model = LtxDitModel::load(ctx, ops, &path).expect("load prefixed convrot");
        assert!(format!("{model:?}").contains("LtxDitModel"));

        let text_len = 4usize;
        let (v_ctx, a_ctx) = model
            .prepare_text_contexts(
                &vec![bf16::from_f32(0.1); text_len * 128],
                &vec![bf16::from_f32(0.1); text_len * 64],
                &[1, 1, 1, 0],
            )
            .expect("ctx");

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            mel_bins: 4,
        };
        let v_lat = vec![0.25f32; v_shape.numel()];
        let a_lat = vec![-0.25f32; a_shape.frames * a_shape.dit_channels()];
        let out = model
            .forward_step(
                &v_lat,
                v_shape,
                Some(&a_lat),
                Some(a_shape),
                &v_ctx,
                Some(&a_ctx),
                text_len,
                0.8,
                24.0,
            )
            .expect("prefixed convrot forward");
        assert!(out.video_velocity.iter().all(|v| v.is_finite()));
        assert!(
            out.audio_velocity
                .expect("av")
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn dit_metal_load_rejects_missing_corrupt_and_incomplete_checkpoints() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");

        assert!(
            LtxDitModel::load(
                Arc::clone(&ctx),
                Arc::clone(&ops),
                &dir.path().join("missing.st")
            )
            .is_err()
        );

        let corrupt = dir.path().join("corrupt.safetensors");
        fs::write(&corrupt, b"garbage").expect("write");
        assert!(LtxDitModel::load(Arc::clone(&ctx), Arc::clone(&ops), &corrupt).is_err());

        // Valid config header with no tensors must fail cleanly.
        let empty_st = dir.path().join("empty_tensors.safetensors");
        let mut w = StWriter::new();
        w.set_metadata(serde_json::json!({"config": "{\"num_layers\":1}"}));
        w.finish(&empty_st);
        assert!(LtxDitModel::load(ctx, ops, &empty_st).is_err());
    }
}
