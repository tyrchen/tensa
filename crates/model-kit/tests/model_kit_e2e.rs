//! Orthogonal end-to-end tests for `tensa-model-kit` across CPU, Apple Metal, and NVIDIA CUDA.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use std::{collections::BTreeMap, sync::Arc};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_core::{Backend, DeviceBuffer, quantize_bf16_mlx_affine};
use tensa_cpu::CpuContext;
use tensa_model_kit::{
    AutoregressiveDecodeSession, KvCacheConfig, KvDType, KvLayerLayout, MlpActivation,
    ModelKitError, ModelWeightLoader, NormPlacement, SamplerConfig, SamplingRng,
    TransformerBlockConfig, UnifiedKvCache, WeightLoaderRef, apply_repetition_penalty,
    apply_window_frequency_repetition_penalty, argmax_logits, sample_from_distribution,
    sample_next_token, sample_next_token_lenient, truncated_candidates, truncated_distribution,
    truncated_distribution_lenient, weight_loader,
};
use tensa_ops::{
    ActivationDType, LoadTimeQuantBits, SharedInferOps, SharedLinearWeight,
    SpeculativeDecoderConfig, decode_graph_key,
};

#[cfg(feature = "cuda")]
fn try_cuda_context() -> Option<Arc<tensa_cuda::CudaContext>> {
    tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
}

// ============================================================================
// 1. Sampler distributions, tie-breaking, penalties, and NaN/edge guards
// ============================================================================

#[test]
fn sampler_greedy_tie_breaking_and_nan_guards() {
    // Exact tie at 5.0 must pick lowest token ID (1).
    let logits = [1.0_f32, 5.0, 5.0, 5.0, 2.0];
    assert_eq!(argmax_logits(&logits).expect("argmax"), 1);

    // NaN must be rejected in strict mode.
    let nan_logits = [1.0_f32, f32::NAN, 3.0];
    assert!(matches!(
        argmax_logits(&nan_logits),
        Err(ModelKitError::Numerical(_))
    ));
    let mut nan_buf = nan_logits;
    let mut rng = SamplingRng::new(7);
    assert!(matches!(
        sample_next_token(&mut nan_buf, &[], &SamplerConfig::default(), &mut rng),
        Err(ModelKitError::Numerical(_))
    ));

    // All -inf must be rejected in strict mode.
    let mut neg_inf = [f32::NEG_INFINITY; 4];
    assert!(matches!(
        sample_next_token(&mut neg_inf, &[], &SamplerConfig::default(), &mut rng),
        Err(ModelKitError::Numerical(_))
    ));

    // Lenient mode always produces a valid token ID even on NaN / all -inf.
    assert_eq!(
        sample_next_token_lenient(&nan_logits, &SamplerConfig::greedy(), &mut rng)
            .expect("lenient nan"),
        2
    );
    assert_eq!(
        sample_next_token_lenient(&neg_inf, &SamplerConfig::default(), &mut rng)
            .expect("lenient neg_inf"),
        0
    );

    // Empty logits rejected.
    assert!(matches!(
        argmax_logits(&[]),
        Err(ModelKitError::InvalidInput(_))
    ));

    // Extreme finite logits with small temperature must not overflow to +inf before softmax.
    let extreme = [f32::MAX * 0.5, f32::MAX * 0.9, -f32::MAX * 0.5];
    let extreme_cfg = SamplerConfig {
        temperature: 0.05,
        top_k: 2,
        top_p: 0.9,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: 1,
    };
    let extreme_dist = truncated_distribution(&extreme, &extreme_cfg).expect("extreme logits");
    assert_eq!(extreme_dist[0].0, 1);
}

#[test]
fn sampler_topk_minp_topp_and_deterministic_seed() {
    // Top-K lowest-ID tie-breaking.
    let tied = [1.0_f32, 5.0, 5.0, 5.0, 2.0];
    let cfg_topk = SamplerConfig {
        temperature: 1.0,
        top_k: 2,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: 99,
    };
    let dist = truncated_distribution(&tied, &cfg_topk).expect("dist");
    assert_eq!(dist.len(), 2);
    assert_eq!(dist[0].0, 1);
    assert_eq!(dist[1].0, 2);
    assert!((dist[0].1 - 0.5).abs() < 1e-5);
    assert!((dist[1].1 - 0.5).abs() < 1e-5);

    // Min-P filters out low-probability tail while keeping top-1.
    // Raw exp diffs: token 0 -> exp(0)=1.0, token 1 -> exp(-0.5)~0.6065, token 2 ->
    // exp(-4.0)~0.0183
    let logits = [4.0_f32, 3.5, 0.0];
    let cfg_minp = SamplerConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.2,
        repetition_penalty: 1.0,
        seed: 123,
    };
    let dist_minp = truncated_distribution(&logits, &cfg_minp).expect("min_p dist");
    assert_eq!(dist_minp.len(), 2);
    assert_eq!(dist_minp[0].0, 0);
    assert_eq!(dist_minp[1].0, 1);
    let sum: f32 = dist_minp.iter().map(|&(_, p)| p).sum();
    assert!((sum - 1.0).abs() < 1e-5);

    // Tiny top_p still retains at least top-1.
    let cfg_tiny_p = SamplerConfig {
        top_p: 0.01,
        min_p: 0.0,
        ..cfg_minp
    };
    let dist_tiny = truncated_distribution(&logits, &cfg_tiny_p).expect("tiny top_p");
    assert_eq!(dist_tiny.len(), 1);
    assert_eq!(dist_tiny[0].0, 0);

    // Deterministic seed reproducibility across repeated draws & candidate-list parity.
    let candidates: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    let dist_cand = truncated_candidates(&candidates, &cfg_minp).expect("cand dist");
    assert_eq!(dist_minp, dist_cand);

    let mut r1 = SamplingRng::new(2026);
    let mut r2 = SamplingRng::new(2026);
    for _ in 0..32 {
        let a = sample_from_distribution(&dist_minp, &mut r1).expect("draw1");
        let b = sample_from_distribution(&dist_cand, &mut r2).expect("draw2");
        assert_eq!(a, b);
    }
}

#[test]
fn sampler_unique_and_window_frequency_repetition_penalties() {
    // Unique penalty applies once per distinct token regardless of repeat count.
    let mut logits = [4.0_f32, -2.0, 3.0];
    apply_repetition_penalty(&mut logits, &[0, 0, 0, 1, 1], 2.0);
    assert!((logits[0] - 2.0).abs() < 1e-6);
    assert!((logits[1] - (-4.0)).abs() < 1e-6);
    assert!((logits[2] - 3.0).abs() < 1e-6);

    // Window frequency penalty raises penalty to occurrence count within trailing window.
    let mut w_logits = [2.0_f32, -2.0, 3.0, 4.0];
    apply_window_frequency_repetition_penalty(&mut w_logits, &[2, 0, 1, 0], 1.5, 3);
    assert!((w_logits[0] - (2.0 / 2.25)).abs() < 1e-5);
    assert!((w_logits[1] - (-3.0)).abs() < 1e-5);
    assert!((w_logits[2] - 3.0).abs() < 1e-6);
}

#[test]
fn sampler_lenient_fast_distribution_parity_and_rng_state_roundtrip() {
    let mut logits = vec![-12.0_f32; 2048];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = -18.0 + ((i * 7919) % 100) as f32 * 0.05;
    }
    logits[10] = 9.5;
    logits[42] = 9.1;
    logits[100] = 8.4;
    logits[500] = 7.2;
    logits[999] = 6.0;

    let recent = [10_u32, 42, 10];
    for cfg in [
        // Sharp top-p (hits fast 16-nat path).
        SamplerConfig {
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.15,
            seed: 1,
        },
        // Top-k + top-p.
        SamplerConfig {
            temperature: 0.8,
            top_k: 5,
            top_p: 0.99,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 2,
        },
        // Min-p + top-p.
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.98,
            min_p: 0.05,
            repetition_penalty: 1.1,
            seed: 3,
        },
        // Flat distribution (forces full-vocab fallback).
        SamplerConfig {
            temperature: 8.0,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 4,
        },
    ] {
        let fast = truncated_distribution_lenient(&logits, &recent, &cfg).expect("lenient dist");
        let mut penalized = logits.clone();
        apply_repetition_penalty(&mut penalized, &recent, cfg.repetition_penalty);
        let strict = truncated_distribution(&penalized, &cfg).expect("strict dist");
        assert_eq!(fast.len(), strict.len());
        for ((fi, fp), (si, sp)) in fast.iter().zip(strict.iter()) {
            assert_eq!(fi, si);
            assert!((fp - sp).abs() < 1e-5, "tok {fi}: fast={fp} strict={sp}");
        }
    }

    // NaN / +/-inf ignored; all-non-finite falls back to [(0, 1.0)]; empty rejected.
    let messy = [1.0_f32, f32::NAN, 4.0, f32::INFINITY, f32::NEG_INFINITY];
    let greedy_dist =
        truncated_distribution_lenient(&messy, &[], &SamplerConfig::greedy()).expect("messy");
    assert_eq!(greedy_dist, vec![(2, 1.0_f32)]);

    let all_nan = [f32::NAN, f32::NEG_INFINITY];
    let fallback_dist =
        truncated_distribution_lenient(&all_nan, &[], &SamplerConfig::default()).expect("all nan");
    assert_eq!(fallback_dist, vec![(0, 1.0_f32)]);

    assert!(matches!(
        truncated_distribution_lenient(&[], &[], &SamplerConfig::default()),
        Err(ModelKitError::InvalidInput(_))
    ));

    // SamplingRng::state() external state roundtrip matches continuous SamplingRng identically.
    let mut continuous = SamplingRng::from_raw_state(0xDEAD_BEEF_CAFE_BABE);
    let mut raw_state = continuous.state();
    for _ in 0..16 {
        let expected = continuous.next_f32();
        let mut stepped = SamplingRng::from_raw_state(raw_state);
        let actual = stepped.next_f32();
        raw_state = stepped.state();
        assert_eq!(actual.to_bits(), expected.to_bits());
        assert_eq!(raw_state, continuous.state());
    }
}

// ============================================================================
// 2. ModelWeightLoader safetensors roundtrip + error guards (CPU/Metal/CUDA)
// ============================================================================

fn verify_weight_loader_roundtrip<B: Backend>(dev: Arc<B>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let st_path = dir.path().join("model.safetensors");

    let out_dim = 64_usize;
    let in_dim = 64_usize;
    let f32_vals: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let bf16_bytes: Vec<u8> = f32_vals
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = (0..16)
        .flat_map(|i| f16::from_f32(i as f32 * 0.25).to_le_bytes())
        .collect();
    let norm_bytes: Vec<u8> = (0..in_dim)
        .flat_map(|i| bf16::from_f32(0.1 * (i as f32)).to_le_bytes())
        .collect();
    let bias_bytes: Vec<u8> = (0..out_dim)
        .flat_map(|i| (i as f32 * -0.01).to_le_bytes())
        .collect();
    let u32_bytes: Vec<u8> = [1_u32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    // Also synthesize a valid MLX affine Q4 triplet [64, 64] with group_size=64.
    let (w_q, scales, biases) =
        quantize_bf16_mlx_affine(&bf16_bytes, out_dim, in_dim, 4, 64).expect("mlx quantize");
    let w_q_bytes: Vec<u8> = w_q.iter().flat_map(|u| u.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases.iter().flat_map(|b| b.to_le_bytes()).collect();

    // Synthesize 3D pre-stacked MLX affine Q4 triplet [2, 32, 64/8] (total out_dim = 64).
    let raw_u8_bytes: Vec<u8> = (0..32_u8).collect();
    let scalar_f32_bytes = 2.5_f32.to_le_bytes();

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "proj.weight".to_owned(),
        TensorView::new(StDtype::BF16, vec![out_dim, in_dim], &bf16_bytes).expect("bf16 view"),
    );
    tensors.insert(
        "small_f16".to_owned(),
        TensorView::new(StDtype::F16, vec![4, 4], &f16_bytes).expect("f16 view"),
    );
    tensors.insert(
        "norm.weight".to_owned(),
        TensorView::new(StDtype::BF16, vec![in_dim], &norm_bytes).expect("norm view"),
    );
    tensors.insert(
        "proj.bias".to_owned(),
        TensorView::new(StDtype::F32, vec![out_dim], &bias_bytes).expect("bias view"),
    );
    tensors.insert(
        "meta_u32".to_owned(),
        TensorView::new(StDtype::U32, vec![4], &u32_bytes).expect("u32 view"),
    );
    tensors.insert(
        "raw_u8".to_owned(),
        TensorView::new(StDtype::U8, vec![2, 16], &raw_u8_bytes).expect("u8 view"),
    );
    tensors.insert(
        "scalar_scale".to_owned(),
        TensorView::new(StDtype::F32, vec![], &scalar_f32_bytes).expect("scalar view"),
    );
    tensors.insert(
        "qproj.weight".to_owned(),
        TensorView::new(StDtype::U32, vec![out_dim, in_dim / 8], &w_q_bytes).expect("wq view"),
    );
    tensors.insert(
        "qproj.scales".to_owned(),
        TensorView::new(StDtype::BF16, vec![out_dim, 1], &s_bytes).expect("s view"),
    );
    tensors.insert(
        "qproj.biases".to_owned(),
        TensorView::new(StDtype::BF16, vec![out_dim, 1], &b_bytes).expect("b view"),
    );
    tensors.insert(
        "qmoe3d.weight".to_owned(),
        TensorView::new(StDtype::U32, vec![2, out_dim / 2, in_dim / 8], &w_q_bytes)
            .expect("wq3d view"),
    );
    tensors.insert(
        "qmoe3d.scales".to_owned(),
        TensorView::new(StDtype::BF16, vec![2, out_dim / 2, 1], &s_bytes).expect("s3d view"),
    );
    tensors.insert(
        "qmoe3d.biases".to_owned(),
        TensorView::new(StDtype::BF16, vec![2, out_dim / 2, 1], &b_bytes).expect("b3d view"),
    );

    let serialized = safetensors::serialize(&tensors, None).expect("serialize");
    std::fs::write(&st_path, serialized).expect("write safetensors");

    let loader = ModelWeightLoader::open(Arc::clone(&dev), dir.path()).expect("open loader");

    // Typed loads + exact shape checks.
    let bf16_buf = loader
        .load_bf16("proj.weight", &[out_dim, in_dim])
        .expect("load_bf16");
    assert_eq!(bf16_buf.len_bytes(), out_dim * in_dim * 2);

    let f16_buf = loader.load_f16("small_f16", &[4, 4]).expect("load_f16");
    assert_eq!(f16_buf.len_bytes(), 16 * 2);

    let f32_from_f16 = loader
        .load_f32("small_f16", &[4, 4])
        .expect("load_f32 from f16");
    let got_f32: Vec<f32> = f32_from_f16.to_vec().expect("to_vec f32");
    assert!((got_f32[4] - 1.0).abs() < 1e-4);

    // Norm with add_one folding.
    let norm_plus_one = loader
        .load_norm_bf16("norm.weight", in_dim, true)
        .expect("norm + 1");
    let norm_bits: Vec<u16> = norm_plus_one.to_vec().expect("norm bits");
    assert!((bf16::from_bits(norm_bits[0]).to_f32() - 1.0).abs() < 1e-3);
    assert!((bf16::from_bits(norm_bits[5]).to_f32() - 1.5).abs() < 2e-2);

    // Optional bias present & absent.
    assert!(
        loader
            .load_optional_bias_f32("proj.bias", out_dim)
            .expect("opt bias present")
            .is_some()
    );
    assert!(
        loader
            .load_optional_bias_bf16("proj.nonexistent_bias", out_dim)
            .expect("opt bias absent")
            .is_none()
    );

    // Dense BF16 linear, load-time Q8 linear, and MLX Q4 linear (with Marlin on SM80+).
    let dense_lin = loader
        .load_linear("proj", out_dim, in_dim, Some(LoadTimeQuantBits::None), None)
        .expect("dense linear");
    assert_eq!(dense_lin.dims(), (out_dim, in_dim));
    assert!(dense_lin.as_bf16().is_some());

    let q8_lin = loader
        .load_linear(
            "proj",
            out_dim,
            in_dim,
            Some(LoadTimeQuantBits::Q8),
            Some(false),
        )
        .expect("q8 linear");
    assert_eq!(q8_lin.dims(), (out_dim, in_dim));
    assert!(matches!(q8_lin, SharedLinearWeight::Quant(_)));

    let mlx_q4_lin = loader
        .load_linear("qproj", out_dim, in_dim, None, Some(true))
        .expect("mlx q4 linear");
    assert_eq!(mlx_q4_lin.dims(), (out_dim, in_dim));
    assert!(mlx_q4_lin.memory_bytes() > 0);

    // Error guards: MissingTensor, ShapeMismatch, UnsupportedDtype.
    assert!(matches!(
        loader.load_bf16("does.not.exist", &[4]),
        Err(ModelKitError::MissingTensor { .. })
    ));
    assert!(matches!(
        loader.load_bf16("proj.weight", &[out_dim, in_dim + 1]),
        Err(ModelKitError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        loader.load_bf16("meta_u32", &[4]),
        Err(ModelKitError::UnsupportedDtype { .. })
    ));

    // Candidate resolution, validate_shape_any, and load_raw.
    assert_eq!(
        loader
            .resolve_candidate(&["missing.a", "proj.weight", "norm.weight"])
            .expect("resolve second candidate"),
        "proj.weight"
    );
    assert!(matches!(
        loader.resolve_candidate(&["missing.a", "missing.b"]),
        Err(ModelKitError::MissingTensor { .. })
    ));
    assert!(matches!(
        loader.resolve_candidate(&[]),
        Err(ModelKitError::MissingTensor { .. })
    ));
    assert_eq!(
        loader
            .validate_shape_any("small_f16", &[&[2, 8], &[4, 4]])
            .expect("validate_shape_any")
            .shape,
        vec![4, 4]
    );
    assert!(matches!(
        loader.validate_shape_any("small_f16", &[&[2, 8], &[16]]),
        Err(ModelKitError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        loader.validate_shape_any("small_f16", &[]),
        Err(ModelKitError::InvalidInput(_))
    ));

    let raw_buf = loader
        .load_raw("raw_u8", StDtype::U8, &[2, 16])
        .expect("load_raw u8");
    assert_eq!(raw_buf.len_bytes(), 32);
    assert!(matches!(
        loader.load_raw("raw_u8", StDtype::F8_E4M3, &[2, 16]),
        Err(ModelKitError::UnsupportedDtype { .. })
    ));
    assert!(matches!(
        loader.load_raw("raw_u8", StDtype::U8, &[32]),
        Err(ModelKitError::ShapeMismatch { .. })
    ));

    // Candidate-aware BF16 / F32 loaders.
    let bf16_any = loader
        .load_bf16_any(&["nope", "small_f16"], &[&[16], &[4, 4]])
        .expect("load_bf16_any");
    assert_eq!(bf16_any.len_bytes(), 32);
    let f32_any = loader
        .load_f32_any(&["nope", "proj.bias"], &[&[out_dim]])
        .expect("load_f32_any");
    assert_eq!(f32_any.len_bytes(), out_dim * 4);

    // Element-count-validated host & device loaders.
    let f32_vec = loader.load_f32_vec("small_f16", 16).expect("load_f32_vec");
    assert_eq!(f32_vec.len(), 16);
    assert!((f32_vec[8] - 2.0).abs() < 1e-4);
    assert!(matches!(
        loader.load_f32_vec("small_f16", 15),
        Err(ModelKitError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        loader.load_f32_vec("meta_u32", 4),
        Err(ModelKitError::UnsupportedDtype { .. })
    ));

    let bf16_host = loader
        .load_bf16_bytes("proj.bias", out_dim)
        .expect("load_bf16_bytes");
    assert_eq!(bf16_host.len(), out_dim * 2);
    assert!(matches!(
        loader.load_bf16_bytes("meta_u32", 4),
        Err(ModelKitError::UnsupportedDtype { .. })
    ));

    let f32_elem_buf = loader
        .load_f32_by_elems("small_f16", 16)
        .expect("load_f32_by_elems");
    assert_eq!(f32_elem_buf.len_bytes(), 16 * 4);
    let bf16_elem_buf = loader
        .load_bf16_by_elems("proj.weight", out_dim * in_dim)
        .expect("load_bf16_by_elems");
    assert_eq!(bf16_elem_buf.len_bytes(), out_dim * in_dim * 2);

    // MLX quant weight loading (both 2D and 3D pre-stacked MoE) + geometry error guards.
    let q2d = loader
        .load_mlx_quant_weight("qproj", out_dim, in_dim, 4, 64)
        .expect("load_mlx_quant_weight 2d");
    assert_eq!(q2d.out_dim as usize, out_dim);
    assert_eq!(q2d.in_dim as usize, in_dim);
    assert_eq!(q2d.bits, 4);
    assert_eq!(q2d.group_size, 64);

    let q3d = loader
        .load_mlx_quant_weight("qmoe3d", out_dim, in_dim, 4, 64)
        .expect("load_mlx_quant_weight 3d");
    assert_eq!(q3d.w_q.len_bytes(), w_q_bytes.len());
    assert_eq!(q3d.scales.len_bytes(), out_dim * 2);

    assert!(matches!(
        loader.load_mlx_quant_weight("qproj", out_dim, in_dim, 3, 64),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        loader.load_mlx_quant_weight("qproj", out_dim, in_dim, 4, 0),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        loader.load_mlx_quant_weight("qproj", out_dim, in_dim, 4, 48),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        loader.load_mlx_quant_weight("qproj", out_dim, in_dim, 8, 64),
        Err(ModelKitError::ByteSizeMismatch { .. })
    ));
    assert!(matches!(
        loader.load_mlx_quant_weight("missing_qproj", out_dim, in_dim, 4, 64),
        Err(ModelKitError::MissingTensor { .. })
    ));

    // Borrowed WeightLoaderRef and standalone host repo helpers.
    let borrowed = WeightLoaderRef::new(dev.as_ref(), loader.repo());
    assert_eq!(
        borrowed
            .load_raw("raw_u8", StDtype::U8, &[2, 16])
            .expect("borrowed load_raw")
            .len_bytes(),
        32
    );
    assert!(
        (weight_loader::read_scalar_f32(loader.repo(), "scalar_scale").expect("scalar") - 2.5)
            .abs()
            < 1e-6
    );
    assert_eq!(
        weight_loader::read_u8_bytes(loader.repo(), "raw_u8", 32)
            .expect("u8 bytes")
            .len(),
        32
    );
    assert!(matches!(
        weight_loader::read_u8_bytes(loader.repo(), "raw_u8", 31),
        Err(ModelKitError::ByteSizeMismatch { .. })
    ));
    assert!(matches!(
        weight_loader::read_u8_bytes(loader.repo(), "meta_u32", 16),
        Err(ModelKitError::UnsupportedDtype { .. })
    ));
    assert!(matches!(
        weight_loader::to_bf16_bytes("odd", StDtype::BF16, &[1, 2, 3]),
        Err(ModelKitError::ByteSizeMismatch { .. })
    ));
}

#[test]
fn weight_loader_roundtrip_cpu() {
    verify_weight_loader_roundtrip(Arc::new(CpuContext::new()));
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn weight_loader_roundtrip_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_weight_loader_roundtrip(metal);
}

#[cfg(feature = "cuda")]
#[test]
fn weight_loader_roundtrip_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_weight_loader_roundtrip(cuda);
}

// ============================================================================
// 3. UnifiedKvCache full/sliding-window truncate & snapshot/restore isolation
// ============================================================================

fn verify_kv_cache_full_and_sliding<B: Backend>(dev: Arc<B>, d2d_ops: Option<&SharedInferOps<B>>) {
    // Hybrid cache: layer 0 = Full, layer 1 = SlidingWindow { window_size: 4 }.
    let cfg = KvCacheConfig {
        layer_layouts: vec![
            KvLayerLayout::Full,
            KvLayerLayout::SlidingWindow { window_size: 4 },
        ],
        num_kv_heads: 2,
        head_dim: 8,
        max_seq_len: 12,
        max_batch: 2,
        dtype: KvDType::Bf16,
    };
    let row_bytes = cfg.row_bytes();
    assert_eq!(row_bytes, 2 * 8 * 2);

    let mut kv = UnifiedKvCache::new(dev.as_ref(), cfg).expect("new kv");
    assert_eq!(kv.layer_capacity(0).expect("cap0"), 12);
    assert_eq!(kv.layer_capacity(1).expect("cap1"), 4);

    // Write 3 tokens into both layers (pre-wrap for sliding window).
    for pos in 0..3_usize {
        let k_row = vec![(pos as u8).wrapping_add(10); row_bytes];
        let v_row = vec![(pos as u8).wrapping_add(100); row_bytes];
        kv.write_row_bytes(dev.as_ref(), 0, pos, &k_row, &v_row)
            .expect("write L0");
        kv.write_row_bytes(dev.as_ref(), 1, pos, &k_row, &v_row)
            .expect("write L1");
        kv.advance(dev.as_ref(), &[1000 + pos as u32])
            .expect("advance");
    }
    assert_eq!(kv.seq_len(), 3);
    assert_eq!(kv.effective_kv_len(0).expect("eff0"), 3);
    assert_eq!(kv.effective_kv_len(1).expect("eff1"), 3);

    // Capture prefix snapshot at seq_len == 3 (both generic and D2D when available).
    let snap = kv.snapshot(dev.as_ref()).expect("snapshot");
    let snap_d2d = d2d_ops.map(|ops| kv.snapshot_d2d(dev.as_ref(), ops).expect("snapshot_d2d"));
    assert_eq!(snap.seq_len(), 3);
    assert_eq!(snap.tokens(), &[1000, 1001, 1002]);

    // Pre-wrap O(1) truncate to len=2 succeeds cleanly on hybrid full+sliding cache.
    kv.truncate(dev.as_ref(), 2).expect("pre-wrap truncate");
    assert_eq!(kv.seq_len(), 2);
    assert_eq!(kv.tokens(), &[1000, 1001]);

    // Mutate and wrap sliding window past window_size=4 (advance up to seq_len == 6).
    for pos in 2..6_usize {
        let k_row = vec![(pos as u8).wrapping_add(200); row_bytes];
        let v_row = vec![(pos as u8).wrapping_add(50); row_bytes];
        kv.write_row_bytes(dev.as_ref(), 0, pos, &k_row, &v_row)
            .expect("write L0");
        kv.write_row_bytes(dev.as_ref(), 1, pos, &k_row, &v_row)
            .expect("write L1");
        kv.advance(dev.as_ref(), &[2000 + pos as u32])
            .expect("advance");
    }
    assert_eq!(kv.seq_len(), 6);
    assert_eq!(kv.effective_kv_len(0).expect("eff0"), 6);
    assert_eq!(kv.effective_kv_len(1).expect("eff1"), 4);
    assert_eq!(kv.slot_for_pos(1, 5).expect("slot5"), 1);

    // Post-wrap interior O(1) truncate must be rejected cleanly to prevent silent ring corruption.
    assert!(matches!(
        kv.truncate(dev.as_ref(), 3),
        Err(ModelKitError::SnapshotMismatch(_))
    ));

    // Restoring prefix snapshot isolates completely from post-snapshot mutations!
    kv.restore(dev.as_ref(), &snap).expect("restore");
    assert_eq!(kv.seq_len(), 3);
    assert_eq!(kv.tokens(), &[1000, 1001, 1002]);
    let mut k_out = vec![0_u8; row_bytes];
    let mut v_out = vec![0_u8; row_bytes];
    kv.read_row_bytes(dev.as_ref(), 1, 2, &mut k_out, &mut v_out)
        .expect("read restored L1 pos 2");
    assert_eq!(k_out, vec![12_u8; row_bytes]);
    assert_eq!(v_out, vec![102_u8; row_bytes]);

    // If GPU D2D snapshot was captured, overwrite and verify restore_d2d bit-exactness too!
    if let (Some(ops), Some(d2d)) = (d2d_ops, snap_d2d.as_ref()) {
        let poison = vec![0xEE_u8; row_bytes];
        kv.write_row_bytes(dev.as_ref(), 0, 1, &poison, &poison)
            .expect("poison L0");
        kv.write_row_bytes(dev.as_ref(), 1, 1, &poison, &poison)
            .expect("poison L1");
        kv.clear(dev.as_ref()).expect("clear");
        assert_eq!(kv.seq_len(), 0);

        kv.restore_d2d(dev.as_ref(), ops, d2d).expect("restore_d2d");
        assert_eq!(kv.seq_len(), 3);
        kv.read_row_bytes(dev.as_ref(), 0, 1, &mut k_out, &mut v_out)
            .expect("read d2d L0 pos 1");
        assert_eq!(k_out, vec![11_u8; row_bytes]);
        assert_eq!(v_out, vec![101_u8; row_bytes]);
    }
}

#[test]
fn kv_cache_full_sliding_and_snapshot_cpu() {
    verify_kv_cache_full_and_sliding(Arc::new(CpuContext::new()), None);
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn kv_cache_full_sliding_and_snapshot_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&metal)).expect("ops lib");
    let ops =
        SharedInferOps::from_library(lib.library(), ActivationDType::Bf16).expect("infer ops");
    verify_kv_cache_full_and_sliding(metal, Some(&ops));
}

#[cfg(feature = "cuda")]
#[test]
fn kv_cache_full_sliding_and_snapshot_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&cuda)).expect("cuda ops lib");
    let ops =
        SharedInferOps::from_library(lib.library(), ActivationDType::Bf16).expect("infer ops");
    verify_kv_cache_full_and_sliding(cuda, Some(&ops));
}

// ============================================================================
// 4. TransformerBlockConfig + AutoregressiveDecodeSession decode & rollback
// ============================================================================

#[test]
fn transformer_block_config_validation_and_geometry() {
    let gqa = TransformerBlockConfig {
        hidden_size: 2048,
        num_attention_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        intermediate_size: 6144,
        norm_placement: NormPlacement::PreAndPostNorm,
        rms_norm_eps: 1e-6,
        qk_norm: true,
        rope_theta: 1_000_000.0,
        mlp_activation: MlpActivation::GeGlu,
        attention_layout: KvLayerLayout::SlidingWindow { window_size: 512 },
    };
    gqa.validate().expect("valid gqa");
    assert_eq!(gqa.gqa_ratio(), 4);
    assert!(gqa.is_gqa());
    assert!(!gqa.is_mqa());
    assert!(gqa.has_gated_mlp());
    assert_eq!(gqa.q_proj_dim(), 2048);
    assert_eq!(gqa.kv_proj_dim(), 512);
    assert_eq!(gqa.kv_row_bytes(KvDType::Bf16), 1024);

    let relu2_mqa = TransformerBlockConfig {
        num_kv_heads: 1,
        mlp_activation: MlpActivation::Relu2,
        ..gqa.clone()
    };
    relu2_mqa.validate().expect("valid relu2 mqa");
    assert!(relu2_mqa.is_mqa());
    assert!(!relu2_mqa.has_gated_mlp());

    let bad_heads = TransformerBlockConfig {
        num_kv_heads: 3,
        ..gqa
    };
    assert!(matches!(
        bad_heads.validate(),
        Err(ModelKitError::InvalidConfig(_))
    ));
}

fn verify_decode_session_and_speculative_rollback<B: Backend>(dev: Arc<B>) {
    let vocab = 16_usize;
    let kv_cfg = KvCacheConfig::uniform_full(2, 2, 4, 64);
    let spec_cfg = SpeculativeDecoderConfig::new(2, 3, 3);
    let mut session = AutoregressiveDecodeSession::new(
        Arc::clone(&dev),
        kv_cfg,
        SamplerConfig::greedy(),
        spec_cfg,
    )
    .expect("new session");

    // Deterministic synthetic target model:
    // After prompt [1, 2, 3, 4, 1, 2], N-gram drafter will see suffix [1, 2] and draft [3, 4, 1].
    // Target model agrees on token 3 (accept 1st draft), disagrees on token 4 (wants token 9!).
    let prompt = [1_u32, 2, 3, 4, 1];
    let first = session
        .prefill(&prompt, |_kv, _toks| {
            let mut logits = vec![-5.0_f32; vocab];
            logits[2] = 8.0; // produces token 2 -> history ends with [..., 1, 2]
            Ok(logits)
        })
        .expect("prefill");
    assert_eq!(first, 2);
    assert_eq!(session.seq_len(), 5);
    assert_eq!(session.history(), &[1, 2, 3, 4, 1, 2]);

    // Capture prefix snapshot right after prefill.
    let prefix_snap = session.snapshot_prefix().expect("snapshot prefix");

    // Speculative verify step: drafter proposes [3, 4, 1]; target wants [3, 9, ...].
    // Must accept draft 0 (token 3), reject draft 1 (4 != 9), emit [3, 9], and rollback KV cache
    // from 5 + 4 = 9 back to 5 + 2 = 7!
    let outcome = session
        .speculative_step(8, vocab, |_kv, verify_toks| {
            assert_eq!(verify_toks, &[2, 3, 4, 1]);
            let mut rows = vec![-5.0_f32; verify_toks.len() * vocab];
            rows[3] = 10.0; // row 0 (for cur_tok=2): agrees with draft 3
            rows[vocab + 9] = 10.0; // row 1 (for draft=3): disagrees with draft 4 -> emits 9
            rows[2 * vocab + 5] = 10.0;
            rows[3 * vocab + 6] = 10.0;
            Ok(rows)
        })
        .expect("spec step");

    assert_eq!(outcome.drafted_tokens, 3);
    assert_eq!(outcome.accepted_drafts, 1);
    assert!(outcome.rolled_back);
    assert_eq!(outcome.emitted_tokens, vec![3, 9]);
    assert_eq!(session.seq_len(), 7);
    assert_eq!(session.generated(), &[2, 3, 9]);
    assert_eq!(session.spec_stats().verify_steps, 1);
    assert_eq!(session.spec_stats().accepted_tokens, 1);

    // Follow up with regular 1-token decode_step via DecodeStepGraph.
    let gkey = decode_graph_key(&[1, vocab as u64]);
    let next = session
        .decode_step(gkey, |_kv, input_tok, logits_out| {
            assert_eq!(input_tok, 9);
            logits_out.clear();
            logits_out.resize(vocab, -5.0);
            logits_out[11] = 10.0;
            Ok(())
        })
        .expect("decode_step");
    assert_eq!(next, 11);
    assert_eq!(session.seq_len(), 8);
    assert_eq!(session.generated(), &[2, 3, 9, 11]);
    assert_eq!(session.graph_stats().eager_runs, 1);

    // Restore prefix snapshot and verify clean isolation back to post-prefill state.
    session
        .restore_prefix(&prefix_snap)
        .expect("restore prefix");
    assert_eq!(session.seq_len(), 5);
    assert_eq!(session.history(), &[1, 2, 3, 4, 1, 2]);
    assert_eq!(session.generated(), &[2]);
}

#[test]
fn decode_session_and_rollback_cpu() {
    verify_decode_session_and_speculative_rollback(Arc::new(CpuContext::new()));
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn decode_session_and_rollback_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_decode_session_and_speculative_rollback(metal);
}

#[cfg(feature = "cuda")]
#[test]
fn decode_session_and_rollback_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_decode_session_and_speculative_rollback(cuda);
}

// ============================================================================
// 5. Shared Runtime Context, Tier, Scratch Arena & Error Classification
// ============================================================================

#[test]
fn runtime_tier_metallib_bytes_and_error_classification() {
    use tensa_core::{BackendError, MetalTier, TieredMetallib};
    use tensa_model_kit::runtime::{
        BackendErrorClass, RuntimeTier, classify_backend_error, selected_metallib_bytes,
    };

    assert_eq!(
        RuntimeTier::from(MetalTier::Metal41),
        RuntimeTier::Metal4Nax
    );
    assert_eq!(RuntimeTier::from(MetalTier::Metal4), RuntimeTier::Metal4Nax);
    assert_eq!(RuntimeTier::from(MetalTier::Metal3), RuntimeTier::Metal3);
    assert_eq!(
        RuntimeTier::from(MetalTier::Metal2),
        RuntimeTier::Metal2Compat
    );
    assert_eq!(RuntimeTier::Cuda.to_string(), "NVIDIA CUDA (NVRTC)");

    let m = TieredMetallib {
        name: "test",
        metal2: Some(&[1u8; 20]),
        metal3: &[2u8; 30],
        metal4: Some(&[3u8; 40]),
        metal41: None,
    };
    assert_eq!(selected_metallib_bytes(&m, MetalTier::Metal2), 20);
    assert_eq!(selected_metallib_bytes(&m, MetalTier::Metal3), 30);
    assert_eq!(selected_metallib_bytes(&m, MetalTier::Metal4), 40);
    assert_eq!(selected_metallib_bytes(&m, MetalTier::Metal41), 40);

    assert!(matches!(
        classify_backend_error(BackendError::NoDevice, true),
        BackendErrorClass::NoDevice
    ));
    assert!(matches!(
        classify_backend_error(
            BackendError::Pipeline {
                name: "k".to_owned(),
                reason: "symbol not found".to_owned(),
            },
            true
        ),
        BackendErrorClass::MissingKernel(ref s) if s == "k"
    ));
    assert!(matches!(
        classify_backend_error(
            BackendError::Pipeline {
                name: "k".to_owned(),
                reason: "compile failed".to_owned(),
            },
            true
        ),
        BackendErrorClass::Init(ref s) if s == "k: compile failed"
    ));
    assert!(matches!(
        classify_backend_error(
            BackendError::Pipeline {
                name: "k".to_owned(),
                reason: "compile failed".to_owned(),
            },
            false
        ),
        BackendErrorClass::MissingKernel(ref s) if s == "k: compile failed"
    ));
    assert!(matches!(
        classify_backend_error(
            BackendError::InvalidArgs {
                kernel: "op",
                reason: "bad".to_owned(),
            },
            false
        ),
        BackendErrorClass::Shape(ref s) if s == "op: bad"
    ));
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
#[test]
fn runtime_gpu_context_and_scratch_arena_metal() {
    use tensa_model_kit::runtime::{
        BackendRuntime, GpuScratchArena, ModelGpuRuntime, ModelGpuRuntimeWithBf16, RuntimeTier,
    };

    let rt = ModelGpuRuntime::open_metal(&tensa_ops::TENSA_OPS_METALLIB, "bf16_gemm_nax", None)
        .expect("open shared Metal GPU runtime");
    assert!(rt.aot_metallib_bytes() > 0);
    assert_eq!(rt.aot_metallib_kb(), rt.aot_metallib_bytes() / 1024);
    assert_ne!(rt.tier(), RuntimeTier::Cuda);

    let arena = GpuScratchArena::new(rt.inner(), 4096).expect("arena");
    assert_eq!(arena.capacity(), 4096);
    assert_eq!(arena.used_bytes(), 0);
    let s1 = arena.alloc_elems::<f32>(32).expect("alloc f32");
    assert_eq!(s1.byte_len(), 128);
    assert!(arena.used_bytes() >= 128);
    arena.reset();
    assert_eq!(arena.used_bytes(), 0);

    let with_bf16 = ModelGpuRuntimeWithBf16::from_runtime(rt).expect("with bf16");
    assert!(
        with_bf16
            .shared_bf16()
            .bf16_gemv_pipeline()
            .max_threads_per_tg()
            > 0
    );

    let dev = BackendRuntime::open_default_device().expect("default metal device");
    let brt = BackendRuntime::from_shared_metallib(dev, &tensa_ops::TENSA_OPS_METALLIB, "test")
        .expect("backend runtime");
    assert!(brt.library_bytes() > 0);
    let (dense, _quant) = brt
        .load_shared_dense_and_quant_ops()
        .expect("load dense+quant");
    assert_eq!(dense.supports_nax(), brt.has_nax());
}

#[cfg(feature = "cuda")]
#[test]
fn runtime_gpu_context_and_scratch_arena_cuda() {
    use tensa_model_kit::runtime::{
        BackendRuntime, GpuScratchArena, ModelGpuRuntime, ModelGpuRuntimeWithBf16, RuntimeTier,
    };

    let Some(cuda) = try_cuda_context() else {
        return;
    };
    let rt =
        ModelGpuRuntime::from_shared_cuda(Arc::clone(&cuda), &tensa_ops::TENSA_OPS_CUDA_BUNDLE)
            .expect("open shared CUDA GPU runtime");
    assert_eq!(rt.tier(), RuntimeTier::Cuda);
    assert!(rt.aot_metallib_bytes() > 0);

    let arena = GpuScratchArena::new(rt.inner(), 4096).expect("arena");
    let _s1 = arena.alloc_elems::<f32>(32).expect("alloc f32");
    arena.reset();
    assert_eq!(arena.used_bytes(), 0);

    let _with_bf16 = ModelGpuRuntimeWithBf16::from_runtime(rt).expect("with bf16");
    let brt =
        BackendRuntime::from_shared_cuda_bundle(cuda, &tensa_ops::TENSA_OPS_CUDA_BUNDLE, "test")
            .expect("backend runtime");
    assert!(brt.library_bytes() > 0);
    let _ = brt
        .load_shared_dense_and_quant_ops()
        .expect("load dense+quant");
}
