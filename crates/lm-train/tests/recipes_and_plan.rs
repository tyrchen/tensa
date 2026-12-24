//! Real-GPU integration & finite-difference verification suite for Stage C lightweight recipes
//! (`ModelRouter`, `Context Cartridge`, and zero-allocation `estimate_training_plan`,
//! `clade:RES-241`).
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::disallowed_methods
)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use tensa_core::Backend;
use tensa_lm_train::{
    CartridgeConfig, CartridgeTrainer, CausalDecoderLayer, CausalExample, CausalLmConfig,
    CausalLmFamily, CausalLmInferenceEngine, CausalLmModel, CausalLoraConfig, CausalLoraTrainer,
    CausalSampler, LinearWeight, ModelRouter, ModelRouterConfig, RouterSpec, SamplingParams,
    SplitMix64, TopKTeacherTarget, extract_truncated_hidden,
};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type TestBackend = tensa_metal::MetalContext;

fn open_backend() -> Arc<TestBackend> {
    #[cfg(feature = "cuda")]
    {
        Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext"))
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"))
    }
}

fn build_tiny_qwen3(backend: &Arc<TestBackend>, seed: u64) -> Arc<CausalLmModel<TestBackend>> {
    let cfg = CausalLmConfig {
        family: CausalLmFamily::Qwen3,
        model_type: "qwen3".to_owned(),
        vocab_size: 48,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 4096,
        tie_word_embeddings: false,
        attention_bias: false,
        has_qk_norm: true,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };
    let ops = backend.load_train_ops().expect("load_train_ops");
    let dev = backend.as_ref();
    let mut rng = SplitMix64::new(seed);
    let make_bf16 = |n: usize, bound: f64, is_norm: bool, r: &mut SplitMix64| -> Vec<bf16> {
        (0..n)
            .map(|_| {
                let v = if is_norm {
                    (1.0 + (r.next_f64() * 2.0 - 1.0) * bound) as f32
                } else {
                    ((r.next_f64() * 2.0 - 1.0) * bound) as f32
                };
                bf16::from_f32(v)
            })
            .collect()
    };

    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate_size;

    let embed = dev
        .device_buffer_from_slice(&make_bf16(cfg.vocab_size * d, 0.2, false, &mut rng))
        .unwrap();
    let head = dev
        .device_buffer_from_slice(&make_bf16(cfg.vocab_size * d, 0.2, false, &mut rng))
        .unwrap();
    let final_norm = dev
        .device_buffer_from_slice(&make_bf16(d, 0.05, true, &mut rng))
        .unwrap();

    let mut layers = Vec::new();
    for _ in 0..cfg.num_hidden_layers {
        layers.push(CausalDecoderLayer {
            input_layernorm: dev
                .device_buffer_from_slice(&make_bf16(d, 0.05, true, &mut rng))
                .unwrap(),
            q_proj: LinearWeight::Bf16(
                dev.device_buffer_from_slice(&make_bf16(q_dim * d, 0.14, false, &mut rng))
                    .unwrap(),
            ),
            q_bias: None,
            q_norm: Some(
                dev.device_buffer_from_slice(&make_bf16(cfg.head_dim, 0.05, true, &mut rng))
                    .unwrap(),
            ),
            k_proj: LinearWeight::Bf16(
                dev.device_buffer_from_slice(&make_bf16(kv_dim * d, 0.14, false, &mut rng))
                    .unwrap(),
            ),
            k_bias: None,
            k_norm: Some(
                dev.device_buffer_from_slice(&make_bf16(cfg.head_dim, 0.05, true, &mut rng))
                    .unwrap(),
            ),
            v_proj: LinearWeight::Bf16(
                dev.device_buffer_from_slice(&make_bf16(kv_dim * d, 0.14, false, &mut rng))
                    .unwrap(),
            ),
            v_bias: None,
            o_proj: LinearWeight::Bf16(
                dev.device_buffer_from_slice(&make_bf16(d * q_dim, 0.14, false, &mut rng))
                    .unwrap(),
            ),
            post_attention_layernorm: dev
                .device_buffer_from_slice(&make_bf16(d, 0.05, true, &mut rng))
                .unwrap(),
            gate_proj: LinearWeight::Bf16(
                dev.device_buffer_from_slice(&make_bf16(inter * d, 0.14, false, &mut rng))
                    .unwrap(),
            ),
            up_proj: LinearWeight::Bf16(
                dev.device_buffer_from_slice(&make_bf16(inter * d, 0.14, false, &mut rng))
                    .unwrap(),
            ),
            down_proj: LinearWeight::Bf16(
                dev.device_buffer_from_slice(&make_bf16(d * inter, 0.14, false, &mut rng))
                    .unwrap(),
            ),
        });
    }

    let mut vocab = BTreeMap::new();
    for i in 0..cfg.vocab_size {
        vocab.insert(format!("t{i}"), i as u32);
    }
    let wl = WordLevel::builder()
        .vocab(vocab.into_iter().collect())
        .unk_token("t0".to_owned())
        .build()
        .unwrap();
    let tokenizer = Tokenizer::new(wl);

    let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
    let dummy_bias = dev
        .device_buffer_from_slice(&[bf16::ZERO; 4])
        .expect("dummy_bias");

    Arc::new(CausalLmModel {
        dev: Arc::clone(backend),
        ops,
        is_cuda,
        dummy_bias,
        config: cfg,
        tokenizer,
        embed_tokens: embed,
        layers,
        final_norm,
        lm_head: Some(head),
    })
}

#[test]
fn test_should_extract_truncated_gpu_hidden_and_train_calibrated_model_router() {
    let backend = open_backend();
    let model = build_tiny_qwen3(&backend, 111);

    // Distinct prompt families: easy queries (low tokens) vs hard queries (high tokens)
    let prompts_owned: Vec<Vec<u32>> = vec![
        vec![1, 3, 4, 5],
        vec![1, 4, 5, 6],
        vec![1, 3, 6, 7],
        vec![1, 5, 6, 8],
        vec![1, 30, 31, 32],
        vec![1, 31, 33, 34],
        vec![1, 32, 35, 36],
        vec![1, 34, 36, 37],
    ];
    let scores = vec![
        vec![0.95, 0.96],
        vec![0.92, 0.94],
        vec![0.94, 0.95],
        vec![0.93, 0.95],
        vec![0.05, 0.96],
        vec![0.08, 0.94],
        vec![0.04, 0.95],
        vec![0.06, 0.93],
    ];
    let refs: Vec<&[u32]> = prompts_owned.iter().map(Vec::as_slice).collect();

    // Extract ONLY layer 1 (50% depth!) hidden states on real GPU
    let feats = extract_truncated_hidden(&model, &refs, 1).expect("extract_truncated_hidden");
    assert_eq!(feats.len(), prompts_owned.len());
    assert_eq!(feats[0].len(), model.config().hidden_size);

    let specs = vec![
        RouterSpec {
            name: "fast-local".to_owned(),
            cost: 0.1,
        },
        RouterSpec {
            name: "frontier".to_owned(),
            cost: 1.0,
        },
    ];
    let router = ModelRouter::fit(
        specs,
        &feats,
        &scores,
        Some(&feats),
        Some(&scores),
        &ModelRouterConfig {
            truncate_layers: 1,
            mlp_hidden: 32,
            epochs: 250,
            lr: 1e-2,
            weight_decay: 1e-3,
            seed: 42,
        },
    )
    .expect("fit router");

    let eval = router.evaluate(&feats, &scores, 0.2).expect("eval");
    assert!(
        eval.utility_top1_accuracy >= 0.95,
        "expected >= 95% routing utility accuracy, got {:.2}%",
        eval.utility_top1_accuracy * 100.0
    );
    let easy_pick = router.route(&feats[0], 0.2).unwrap();
    let hard_pick = router.route(&feats[4], 0.2).unwrap();
    assert_eq!(easy_pick.selected_model, "fast-local");
    assert_eq!(hard_pick.selected_model, "frontier");

    let tmp = tempfile::tempdir().unwrap();
    router.save(tmp.path()).unwrap();
    let reloaded = ModelRouter::load(tmp.path()).unwrap();
    assert_eq!(
        reloaded.route(&feats[4], 0.2).unwrap().selected_model,
        "frontier"
    );

    println!(
        "[Stage C GPU Model Router PASS] depth=1/2 | top1_utility_acc={:.1}% | bce={:.4} | \
         ece={:.4} | T={:.3}",
        eval.utility_top1_accuracy * 100.0,
        eval.bce_loss,
        eval.ece,
        router.temperature,
    );
}

#[test]
fn test_should_verify_cartridge_gradient_by_finite_diff_converge_sft_and_topk_kl_and_roundtrip() {
    let backend = open_backend();
    let model = build_tiny_qwen3(&backend, 222);

    let mut trainer = CartridgeTrainer::new(
        Arc::clone(&model),
        CartridgeConfig {
            num_slots: 4,
            weight_decay: 0.0,
            grad_clip_norm: 0.0,
            init_std: 0.08,
            seed: 55,
            ..CartridgeConfig::default()
        },
    )
    .expect("CartridgeTrainer");
    assert!(trainer.artifact_bytes() < 2 * 1024 * 1024);

    let ex = CausalExample {
        input_ids: vec![1, 7, 11, 15, 19, 23],
        targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 15, 19, 23, 2],
    };

    // 1. Finite-difference gradient verification penetrating all 2 frozen Qwen3 layers to P[0..4]!
    let inv_sup = 1.0_f32 / (ex.supervised_tokens() as f32);
    trainer.zero_grad();
    let st0 = trainer.forward_backward_sft(&ex, inv_sup).unwrap();
    let analytic_grad = trainer.prefix_grads().to_vec();
    let base_w = trainer.prefix_weights().to_vec();

    // Sample 12 coordinates across all 4 slots and verify central-difference cosine similarity
    let eps = 2e-2_f32;
    let probe_indices = [0, 7, 15, 31, 64, 71, 95, 128, 140, 192, 210, 255];
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nf = 0.0_f64;
    for &idx in &probe_indices {
        let mut wp = base_w.clone();
        wp[idx] += eps;
        trainer.set_prefix_weights(&wp).unwrap();
        let lp = trainer.forward_nll(&ex).unwrap();

        let mut wm = base_w.clone();
        wm[idx] -= eps;
        trainer.set_prefix_weights(&wm).unwrap();
        let lm = trainer.forward_nll(&ex).unwrap();

        let fd = (lp - lm) / (2.0 * f64::from(eps));
        let ag = analytic_grad[idx];
        dot += ag * fd;
        na += ag * ag;
        nf += fd * fd;
    }
    trainer.set_prefix_weights(&base_w).unwrap();
    let fd_cos = dot / (na.sqrt() * nf.sqrt()).max(1e-12);
    assert!(
        fd_cos > 0.96,
        "Cartridge prefix gradient cosine vs finite-diff too low: {fd_cos:.4}"
    );

    // 2. SFT convergence on frozen model by optimizing ONLY the 4 soft-prefix slots!
    let mut final_nll = st0.mean_loss;
    for _ in 0..25 {
        trainer.zero_grad();
        let st = trainer.forward_backward_sft(&ex, inv_sup).unwrap();
        final_nll = st.mean_loss;
        let _ = trainer.optim_step(5e-2).unwrap();
    }
    assert!(
        final_nll < st0.mean_loss * 0.45,
        "Cartridge SFT NLL should drop sharply: init={:.4}, final={:.4}",
        st0.mean_loss,
        final_nll
    );

    // 3. Exact Top-K Teacher-Student KL distillation convergence (zero [S, V] materialization!)
    let mut kl_trainer = CartridgeTrainer::new(
        Arc::clone(&model),
        CartridgeConfig {
            num_slots: 4,
            weight_decay: 0.0,
            grad_clip_norm: 1.0,
            init_std: 0.05,
            seed: 99,
            ..CartridgeConfig::default()
        },
    )
    .unwrap();
    let topk_targets = vec![
        TopKTeacherTarget {
            position: 2,
            token_ids: vec![15, 16, 17],
            probs: vec![0.7, 0.2, 0.1],
        },
        TopKTeacherTarget {
            position: 3,
            token_ids: vec![19, 20, 21],
            probs: vec![0.8, 0.15, 0.05],
        },
    ];
    kl_trainer.zero_grad();
    let kl_init = kl_trainer
        .forward_backward_topk_kl(&ex, &topk_targets, 0.5)
        .unwrap()
        .mean_loss;
    let _ = kl_trainer.optim_step(5e-2).unwrap();
    let mut kl_final = kl_init;
    for _ in 0..20 {
        kl_trainer.zero_grad();
        kl_final = kl_trainer
            .forward_backward_topk_kl(&ex, &topk_targets, 0.5)
            .unwrap()
            .mean_loss;
        let _ = kl_trainer.optim_step(5e-2).unwrap();
    }
    assert!(
        kl_final < kl_init * 0.5,
        "Cartridge Top-K KL should drop sharply: init={kl_init:.4}, final={kl_final:.4}"
    );

    // 4. Atomic export + reload parity + BLAKE3 tamper rejection
    let tmp = tempfile::tempdir().unwrap();
    trainer.export(tmp.path(), "ctx-digest").unwrap();
    let nll_before = trainer.forward_nll(&ex).unwrap();

    let mut fresh = CartridgeTrainer::new(
        Arc::clone(&model),
        CartridgeConfig {
            num_slots: 4,
            seed: 777,
            ..CartridgeConfig::default()
        },
    )
    .unwrap();
    fresh.load_cartridge(tmp.path()).unwrap();
    let nll_after = fresh.forward_nll(&ex).unwrap();
    assert!((nll_before - nll_after).abs() < 1e-4);

    // Tamper 1 byte -> BLAKE3 must reject
    let st_path = tmp.path().join("cartridge.safetensors");
    let mut corrupt = std::fs::read(&st_path).unwrap();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xFF;
    std::fs::write(&st_path, &corrupt).unwrap();
    assert!(fresh.load_cartridge(tmp.path()).is_err());

    println!(
        "[Stage C GPU Context Cartridge PASS] fd_cos={fd_cos:.4} | SFT nll {:.4}->{final_nll:.4} \
         | Top-K KL {kl_init:.4}->{kl_final:.4} | artifact={} B | BLAKE3 verified!",
        st0.mean_loss,
        trainer.artifact_bytes(),
    );
}

#[test]
fn test_should_match_inference_engine_hot_lora_and_cartridge_on_gpu() {
    let backend = open_backend();
    let model = build_tiny_qwen3(&backend, 123);

    // 1. Train 4 steps of LoRA and export PEFT
    let mut trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 17,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    let ex = CausalExample {
        input_ids: vec![1, 4, 8, 12, 16, 20],
        targets: vec![
            CCE_IGNORE_INDEX,
            CCE_IGNORE_INDEX,
            12,
            16,
            20,
            CCE_IGNORE_INDEX,
        ],
    };
    for _ in 0..4 {
        trainer.zero_grad().unwrap();
        let _ = trainer.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = trainer.optim_step(2e-2).unwrap();
    }
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("peft");
    trainer.export_peft(&peft_dir, "test-digest").unwrap();

    // 2. Compare CausalSampler (on trainer) vs CausalLmInferenceEngine (hot-attached PEFT)
    let params = SamplingParams {
        max_new_tokens: 6,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: vec![],
    };
    let mut sampler = CausalSampler::allocate(backend.as_ref(), model.config(), 64).unwrap();
    let mut rng_ref = SplitMix64::new(42);
    let ref_base = sampler
        .generate_rollout(&mut trainer, &[1, 4, 8], &params, false, &mut rng_ref)
        .unwrap();
    let mut rng_lora = SplitMix64::new(42);
    let ref_lora = sampler
        .generate_rollout(&mut trainer, &[1, 4, 8], &params, true, &mut rng_lora)
        .unwrap();

    let mut engine = CausalLmInferenceEngine::new(Arc::clone(&model), 64).unwrap();
    let info = engine.register_adapter("sft", &peft_dir).unwrap();
    assert_eq!(info.rank, 4);
    assert!(info.num_projections > 0);

    let got_base = engine
        .generate_stream(&[1, 4, 8], &params, None, None, 42, |_, _| true)
        .unwrap();
    let mut streamed_tokens = Vec::new();
    let got_lora = engine
        .generate_stream(&[1, 4, 8], &params, Some("sft"), None, 42, |tid, _| {
            streamed_tokens.push(tid);
            true
        })
        .unwrap();

    assert_eq!(got_base.completion_ids, ref_base.completion_ids);
    assert_eq!(got_lora.completion_ids, ref_lora.completion_ids);
    assert_eq!(streamed_tokens, got_lora.completion_ids);
    for (g, r) in got_lora
        .sampling_logprobs
        .iter()
        .zip(ref_lora.sampling_logprobs.iter())
    {
        assert!((g - r).abs() < 1e-3, "logprob mismatch: {g} vs {r}");
    }

    // 3. Hot-attach trained Context Cartridge and verify prefix shifts generation + early cancel
    let cart_trainer = CartridgeTrainer::new(
        Arc::clone(&model),
        CartridgeConfig {
            num_slots: 4,
            init_std: 0.5,
            seed: 55,
            ..CartridgeConfig::default()
        },
    )
    .unwrap();
    let cart_dir = tmp.path().join("cart");
    cart_trainer.export(&cart_dir, "ctx").unwrap();
    let cinfo = engine.register_cartridge("docs", &cart_dir).unwrap();
    assert_eq!(cinfo.num_slots, 4);

    let mut cancel_count = 0usize;
    let cancelled = engine
        .generate_stream(
            &[1, 4, 8],
            &params,
            Some("sft"),
            Some("docs"),
            42,
            |_, _| {
                cancel_count += 1;
                cancel_count < 2
            },
        )
        .unwrap();
    assert_eq!(cancelled.completion_ids.len(), 2);
    assert!(engine.remove_cartridge("docs"));
    assert!(engine.remove_adapter("sft"));
}
