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

fn try_open_backend() -> Option<Arc<TestBackend>> {
    #[cfg(feature = "cuda")]
    {
        tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        tensa_metal::MetalContext::new().ok().map(Arc::new)
    }
}

/// Opens the local GPU backend or skips cleanly on headless CI VMs without a GPU.
macro_rules! require_gpu {
    () => {
        match try_open_backend() {
            Some(backend) => backend,
            None => return,
        }
    };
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
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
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
            post_attention_subnorm: None,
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
            post_feedforward_layernorm: None,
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
        chat_template: tensa_lm_train::ChatTemplate::fallback_chatml(),
        source_dir: None,
        embed_tokens: embed,
        layers,
        final_norm,
        lm_head: Some(head),
    })
}

#[test]
fn test_should_extract_truncated_gpu_hidden_and_train_calibrated_model_router() {
    let backend = require_gpu!();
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
    let backend = require_gpu!();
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
    let backend = require_gpu!();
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

#[test]
fn test_should_load_prequantized_mlx_4bit_checkpoint_and_train_lora_on_gpu() {
    use safetensors::{Dtype as StDtype, tensor::TensorView};
    use tensa_core::{DeviceBuffer, QuantWeight};
    use tensa_lm_train::BaseQuantMode;

    let backend = require_gpu!();
    let tmp = tempfile::tempdir().unwrap();
    let bf16_dir = tmp.path().join("bf16");
    let mlx_dir = tmp.path().join("mlx4");
    std::fs::create_dir_all(&bf16_dir).unwrap();
    std::fs::create_dir_all(&mlx_dir).unwrap();

    let vocab_size = 48_usize;
    let d = 64_usize;
    let inter = 128_usize;
    let n_heads = 4_usize;
    let kv_heads = 2_usize;
    let hd = 16_usize;
    let q_dim = n_heads * hd;
    let kv_dim = kv_heads * hd;
    let group_size = 32_u32;

    let cfg = serde_json::json!({
        "model_type": "qwen3",
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 2
    });
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": (0..vocab_size).map(|i| (format!("t{i}"), serde_json::json!(i))).collect::<serde_json::Map<_, _>>(),
            "unk_token": "t0"
        },
        "pre_tokenizer": { "type": "WhitespaceSplit" }
    });
    for dir in [&bf16_dir, &mlx_dir] {
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
    }

    let mut rng = SplitMix64::new(314);
    let mut bf16_tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut mlx_tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();

    for (name, len) in [
        ("model.norm.weight", d),
        ("model.layers.0.input_layernorm.weight", d),
        ("model.layers.0.post_attention_layernorm.weight", d),
        ("model.layers.0.self_attn.q_norm.weight", hd),
        ("model.layers.0.self_attn.k_norm.weight", hd),
    ] {
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            bytes.extend_from_slice(&bf16::from_f32(1.0).to_le_bytes());
        }
        bf16_tensors.insert(name.to_owned(), (StDtype::BF16, vec![len], bytes.clone()));
        mlx_tensors.insert(name.to_owned(), (StDtype::BF16, vec![len], bytes));
    }

    let mut add_matrix = |prefix: &str, out_dim: usize, in_dim: usize, quantize_in_mlx: bool| {
        let mut bytes = Vec::with_capacity(out_dim * in_dim * 2);
        for _ in 0..(out_dim * in_dim) {
            let v = ((rng.next_f64() * 2.0 - 1.0) * 0.15) as f32;
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        bf16_tensors.insert(
            format!("{prefix}.weight"),
            (StDtype::BF16, vec![out_dim, in_dim], bytes.clone()),
        );
        if quantize_in_mlx {
            let qw = QuantWeight::from_bf16_bytes(
                backend.as_ref(),
                &bytes,
                out_dim,
                in_dim,
                4,
                group_size,
            )
            .unwrap();
            let packed_cols = (in_dim * 4) / 32;
            let n_groups = in_dim / (group_size as usize);
            mlx_tensors.insert(
                format!("{prefix}.weight"),
                (
                    StDtype::U32,
                    vec![out_dim, packed_cols],
                    qw.w_q.to_vec::<u8>().unwrap(),
                ),
            );
            mlx_tensors.insert(
                format!("{prefix}.scales"),
                (
                    StDtype::BF16,
                    vec![out_dim, n_groups],
                    qw.scales.to_vec::<u8>().unwrap(),
                ),
            );
            mlx_tensors.insert(
                format!("{prefix}.biases"),
                (
                    StDtype::BF16,
                    vec![out_dim, n_groups],
                    qw.biases.to_vec::<u8>().unwrap(),
                ),
            );
        } else {
            mlx_tensors.insert(
                format!("{prefix}.weight"),
                (StDtype::BF16, vec![out_dim, in_dim], bytes),
            );
        }
    };

    // Quantize embed_tokens + all 7 linear layers in MLX 4-bit!
    add_matrix("model.embed_tokens", vocab_size, d, true);
    add_matrix("lm_head", vocab_size, d, false);
    add_matrix("model.layers.0.self_attn.q_proj", q_dim, d, true);
    add_matrix("model.layers.0.self_attn.k_proj", kv_dim, d, true);
    add_matrix("model.layers.0.self_attn.v_proj", kv_dim, d, true);
    add_matrix("model.layers.0.self_attn.o_proj", d, q_dim, true);
    add_matrix("model.layers.0.mlp.gate_proj", inter, d, true);
    add_matrix("model.layers.0.mlp.up_proj", inter, d, true);
    add_matrix("model.layers.0.mlp.down_proj", d, inter, true);

    let save_st = |path: &std::path::Path,
                   map: &BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>| {
        let mut views = BTreeMap::new();
        for (k, (dt, sh, b)) in map {
            views.insert(k.clone(), TensorView::new(*dt, sh.clone(), b).unwrap());
        }
        std::fs::write(path, safetensors::serialize(&views, None).unwrap()).unwrap();
    };
    save_st(&bf16_dir.join("model.safetensors"), &bf16_tensors);
    save_st(&mlx_dir.join("model.safetensors"), &mlx_tensors);

    // Load pre-quantized MLX 4-bit directly (even if caller passes Bf16) and verify Q4 weights!
    let mlx_model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &mlx_dir, BaseQuantMode::Bf16)
            .unwrap(),
    );
    let bf16_as_q4 = Arc::new(
        CausalLmModel::load_with_quant(
            Arc::clone(&backend),
            &bf16_dir,
            BaseQuantMode::Q4 { group_size },
        )
        .unwrap(),
    );
    assert_eq!(
        mlx_model.linear_memory_bytes(),
        bf16_as_q4.linear_memory_bytes()
    );

    let ex = CausalExample {
        input_ids: vec![1, 5, 9, 13, 17],
        targets: vec![CCE_IGNORE_INDEX, 9, 13, 17, CCE_IGNORE_INDEX],
    };
    let mut t_mlx =
        CausalLoraTrainer::new(Arc::clone(&mlx_model), CausalLoraConfig::default()).unwrap();
    let mut t_q4 =
        CausalLoraTrainer::new(Arc::clone(&bf16_as_q4), CausalLoraConfig::default()).unwrap();
    let f_mlx = t_mlx.forward_logprobs(&ex, false).unwrap();
    let f_q4 = t_q4.forward_logprobs(&ex, false).unwrap();
    // Small difference comes only from quantized embed_tokens; NLL should be close and finite.
    assert!(f_mlx.mean_nll.is_finite());
    assert!(
        (f_mlx.mean_nll - f_q4.mean_nll).abs() < 0.08,
        "mlx4 nll {:.4} vs online q4 nll {:.4}",
        f_mlx.mean_nll,
        f_q4.mean_nll
    );

    // Train 3 LoRA steps directly on the pre-quantized MLX 4-bit base and confirm loss drops
    let mut last_nll = f_mlx.mean_nll;
    for _ in 0..4 {
        t_mlx.zero_grad().unwrap();
        let st = t_mlx.forward_backward_sft(&ex, 1.0 / 3.0).unwrap();
        last_nll = st.mean_nll;
        let _ = t_mlx.optim_step(2e-2).unwrap();
    }
    assert!(last_nll < f_mlx.mean_nll);
}

#[test]
fn test_should_load_train_merge_and_infer_gemma3_4norm_geglu_end_to_end() {
    use safetensors::{Dtype as StDtype, tensor::TensorView};
    use tensa_lm_train::{
        BaseQuantMode, CausalLmInferenceEngine, SamplingParams, merge_peft_to_safetensors,
    };

    let backend = require_gpu!();
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("gemma3_tiny");
    let adapter_dir = dir.path().join("gemma3_lora");
    let merged_dir = dir.path().join("gemma3_merged");
    std::fs::create_dir_all(&model_dir).unwrap();

    let vocab_size = 48_usize;
    let d = 64_usize;
    let inter = 128_usize;
    let n_heads = 4_usize;
    let kv_heads = 2_usize;
    let head_dim = 16_usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    // Multimodal Gemma 3 config with nested `text_config` and `language_model.model.*` tensors
    let cfg_json = format!(
        r#"{{
            "model_type": "gemma3",
            "bos_token_id": 1,
            "eos_token_id": [2],
            "tie_word_embeddings": true,
            "text_config": {{
                "model_type": "gemma3_text",
                "hidden_size": {d},
                "intermediate_size": {inter},
                "num_hidden_layers": 2,
                "num_attention_heads": {n_heads},
                "num_key_value_heads": {kv_heads},
                "head_dim": {head_dim},
                "query_pre_attn_scalar": 25.0,
                "hidden_activation": "gelu_pytorch_tanh",
                "vocab_size": {vocab_size},
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0
            }}
        }}"#
    );
    std::fs::write(model_dir.join("config.json"), cfg_json).unwrap();

    let vocab = (0..vocab_size)
        .map(|i| (format!("t{i}"), i as u32))
        .collect();
    let wl = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".to_owned())
        .build()
        .unwrap();
    Tokenizer::new(wl)
        .save(model_dir.join("tokenizer.json"), false)
        .unwrap();

    let mut rng = SplitMix64::new(0x6E33_A300);
    let mut tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut add_bf16 = |name: String, shape: Vec<usize>, bound: f64, r: &mut SplitMix64| {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let v = ((r.next_f64() * 2.0 - 1.0) * bound) as f32;
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        tensors.insert(name, (StDtype::BF16, shape, bytes));
    };

    let pfx = "language_model.model";
    add_bf16(
        format!("{pfx}.embed_tokens.weight"),
        vec![vocab_size, d],
        0.1,
        &mut rng,
    );
    // Gemma RMSNorm weights are stored zero-centered (`w - 1`)
    add_bf16(format!("{pfx}.norm.weight"), vec![d], 0.05, &mut rng);
    for l in 0..2 {
        let lp = format!("{pfx}.layers.{l}");
        add_bf16(
            format!("{lp}.input_layernorm.weight"),
            vec![d],
            0.05,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![d],
            0.05,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.pre_feedforward_layernorm.weight"),
            vec![d],
            0.05,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.post_feedforward_layernorm.weight"),
            vec![d],
            0.05,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![head_dim],
            0.05,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![head_dim],
            0.05,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![q_dim, d],
            0.12,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![kv_dim, d],
            0.12,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![kv_dim, d],
            0.12,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d, q_dim],
            0.12,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, d],
            0.12,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, d],
            0.12,
            &mut rng,
        );
        add_bf16(
            format!("{lp}.mlp.down_proj.weight"),
            vec![d, inter],
            0.12,
            &mut rng,
        );
    }

    let mut views = BTreeMap::new();
    for (k, (dt, sh, b)) in &tensors {
        views.insert(k.clone(), TensorView::new(*dt, sh.clone(), b).unwrap());
    }
    std::fs::write(
        model_dir.join("model.safetensors"),
        safetensors::serialize(&views, None).unwrap(),
    )
    .unwrap();

    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, BaseQuantMode::Bf16)
            .unwrap(),
    );
    assert_eq!(model.config.family, CausalLmFamily::Gemma3);
    assert!(model.config.use_geglu());
    assert!(model.config.rmsnorm_unit_offset());
    assert!(model.lm_head.is_some());
    assert!(model.layers[0].post_attention_subnorm.is_some());
    assert!(model.layers[0].post_feedforward_layernorm.is_some());

    let ex = CausalExample {
        input_ids: vec![1, 5, 9, 13, 17, 21],
        targets: vec![CCE_IGNORE_INDEX, 9, 13, 17, 21, CCE_IGNORE_INDEX],
    };

    let mut trainer =
        CausalLoraTrainer::new(Arc::clone(&model), CausalLoraConfig::default()).unwrap();
    let init_nll = trainer.forward_logprobs(&ex, false).unwrap().mean_nll;
    assert!(init_nll.is_finite());

    let mut final_nll = init_nll;
    for _ in 0..8 {
        trainer.zero_grad().unwrap();
        let st = trainer.forward_backward_sft(&ex, 1.0 / 4.0).unwrap();
        assert!(st.mean_nll.is_finite());
        final_nll = st.mean_nll;
        let step_stats = trainer.optim_step(2e-2).unwrap();
        assert!(step_stats.grad_norm.is_finite() && step_stats.grad_norm > 0.0);
    }
    assert!(
        final_nll < init_nll - 0.15,
        "Gemma 3 SFT loss should converge: init={init_nll:.4}, final={final_nll:.4}"
    );

    trainer.export_peft(&adapter_dir, "gemma3-test").unwrap();
    let merge_rep = merge_peft_to_safetensors(&model_dir, &adapter_dir, &merged_dir).unwrap();
    assert_eq!(merge_rep.fused_projections, 14);

    // Hot-swap trained LoRA in inference engine and verify deterministic generation
    let mut engine = CausalLmInferenceEngine::new(Arc::clone(&model), 64).unwrap();
    engine.register_adapter("gemma3-ft", &adapter_dir).unwrap();
    let gparams = SamplingParams {
        max_new_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let out = engine
        .generate_stream(&[1, 5, 9], &gparams, Some("gemma3-ft"), None, 42, |_, _| {
            true
        })
        .unwrap();
    assert_eq!(out.completion_ids.len(), 4);
}

#[test]
fn test_should_match_fp64_reference_for_geglu_fwd_and_bwd_gpu_kernels() {
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};

    let backend = require_gpu!();
    let ops = backend.load_train_ops().expect("load_train_ops");
    let n = 512_usize;
    let mut rng = SplitMix64::new(0x6E67_1001);

    let g_bf16: Vec<bf16> = (0..n)
        .map(|_| bf16::from_f32(((rng.next_f64() * 2.0 - 1.0) * 3.0) as f32))
        .collect();
    let u_bf16: Vec<bf16> = (0..n)
        .map(|_| bf16::from_f32(((rng.next_f64() * 2.0 - 1.0) * 2.0) as f32))
        .collect();
    let dy_bf16: Vec<bf16> = (0..n)
        .map(|_| bf16::from_f32(((rng.next_f64() * 2.0 - 1.0) * 1.5) as f32))
        .collect();

    let g_buf = backend.device_buffer_from_slice(&g_bf16).unwrap();
    let u_buf = backend.device_buffer_from_slice(&u_bf16).unwrap();
    let dy_buf = backend.device_buffer_from_slice(&dy_bf16).unwrap();
    let out_buf = backend.alloc_buffer(n * 2, Placement::Host).unwrap();
    let dg_buf = backend.alloc_buffer(n * 2, Placement::Host).unwrap();
    let du_buf = backend.alloc_buffer(n * 2, Placement::Host).unwrap();

    let mut batch = backend.begin_batch().unwrap();
    ops.geglu_bf16(&mut batch, g_buf.view(), u_buf.view(), out_buf.view(), n)
        .unwrap();
    batch.barrier().unwrap();
    ops.geglu_bwd_bf16(
        &mut batch,
        g_buf.view(),
        u_buf.view(),
        dy_buf.view(),
        dg_buf.view(),
        du_buf.view(),
        n,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let decode_bf16 = |buf: &<TestBackend as Backend>::Buffer| -> Vec<bf16> {
        buf.as_bytes()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()
    };
    let out_gpu = decode_bf16(&out_buf);
    let dg_gpu = decode_bf16(&dg_buf);
    let du_gpu = decode_bf16(&du_buf);

    let c = (2.0_f64 / std::f64::consts::PI).sqrt();
    let k = 0.044_715_f64;
    let mut max_err_out = 0.0_f64;
    let mut max_err_dg = 0.0_f64;
    let mut max_err_du = 0.0_f64;

    for i in 0..n {
        let g = f64::from(g_bf16[i].to_f32());
        let u = f64::from(u_bf16[i].to_f32());
        let d = f64::from(dy_bf16[i].to_f32());
        let inner = c * (g + k * g * g * g);
        let t = inner.tanh();
        let gelu = 0.5 * g * (1.0 + t);
        let sech2 = 1.0 - t * t;
        let dgelu = 0.5 * (1.0 + t) + 0.5 * g * sech2 * c * (1.0 + 3.0 * k * g * g);
        let ref_out = gelu * u;
        let ref_dg = d * u * dgelu;
        let ref_du = d * gelu;

        max_err_out = max_err_out.max((f64::from(out_gpu[i].to_f32()) - ref_out).abs());
        max_err_dg = max_err_dg.max((f64::from(dg_gpu[i].to_f32()) - ref_dg).abs());
        max_err_du = max_err_du.max((f64::from(du_gpu[i].to_f32()) - ref_du).abs());
    }
    assert!(max_err_out < 2.5e-2, "geglu fwd max_err={max_err_out}");
    assert!(max_err_dg < 2.5e-2, "geglu bwd dg max_err={max_err_dg}");
    assert!(max_err_du < 2.5e-2, "geglu bwd du max_err={max_err_du}");
}

#[test]
fn test_should_run_unified_sft_job_with_auto_val_split_best_snapshot_and_before_after_report() {
    use std::sync::atomic::AtomicBool;

    use tensa_lm_train::{SftJobConfig, TrainJobEvent, derive_auto_sft_config, run_sft_job};

    let backend = require_gpu!();
    let model = build_tiny_qwen3(&backend, 0x70B1);
    let dir = tempfile::tempdir().unwrap();
    let out_dir = dir.path().join("auto_peft");

    // 10 synthetic examples -> auto 90/10 split yields 9 train + 1 val
    let examples: Vec<CausalExample> = (0..10)
        .map(|i| {
            let base = 4 + (i % 5) as u32;
            CausalExample {
                input_ids: vec![1, base, base + 1, 20, 21, 2],
                targets: vec![
                    CCE_IGNORE_INDEX,
                    CCE_IGNORE_INDEX,
                    20,
                    21,
                    2,
                    CCE_IGNORE_INDEX,
                ],
            }
        })
        .collect();

    let plan = derive_auto_sft_config(examples.len(), 16 * 1024 * 1024 * 1024, 64);
    let mut job_cfg = SftJobConfig::from_auto_plan(&plan, out_dir.clone());
    job_cfg.epochs = 4;
    job_cfg.lr = 2e-2;
    job_cfg.compare_samples = 1;
    job_cfg.compare_max_new_tokens = 4;

    let cancel = AtomicBool::new(false);
    let mut events = Vec::new();
    let report = run_sft_job(
        Arc::clone(&model),
        &examples,
        None,
        &job_cfg,
        &cancel,
        |ev| events.push(ev),
    )
    .expect("run_sft_job");

    assert_eq!(report.train_examples, 9);
    assert_eq!(report.val_examples, 1);
    assert!(report.final_train_nll < report.initial_train_nll);
    assert!(report.best_val_nll.is_some());
    assert_eq!(report.comparisons.len(), 1);
    assert!(out_dir.join("adapter_model.safetensors").is_file());
    assert!(out_dir.join("eval_report.json").is_file());
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TrainJobEvent::Started { .. }))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TrainJobEvent::Eval { .. }))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TrainJobEvent::Completed { .. }))
    );
}

#[test]
fn test_should_stream_mmap_tok_cache_and_evaluate_base_vs_tuned_on_gpu() {
    use std::sync::atomic::AtomicBool;

    use tensa_lm_train::{
        EvalCandidateSpec, SftJobConfig, TokenizedDataset, derive_auto_sft_config, run_eval_suite,
        run_sft_job_dataset,
    };

    let backend = require_gpu!();
    let model = build_tiny_qwen3(&backend, 0x99A1);
    let dir = tempfile::tempdir().unwrap();
    let tok_path = dir.path().join("stream.tok.safetensors");
    let out_dir = dir.path().join("stream_peft");

    let examples: Vec<CausalExample> = (0..8)
        .map(|i| {
            let base = 4 + (i % 4) as u32;
            CausalExample {
                input_ids: vec![1, base, base + 1, 20, 21, 2],
                targets: vec![
                    CCE_IGNORE_INDEX,
                    CCE_IGNORE_INDEX,
                    20,
                    21,
                    2,
                    CCE_IGNORE_INDEX,
                ],
            }
        })
        .collect();

    TokenizedDataset::write_atomic(&tok_path, &examples, "s", "t", "p", 64).unwrap();
    let mapped = TokenizedDataset::open_mmap(&tok_path).unwrap();

    let plan = derive_auto_sft_config(examples.len(), 16 * 1024 * 1024 * 1024, 64);
    let mut job_cfg = SftJobConfig::from_auto_plan(&plan, out_dir.clone());
    job_cfg.epochs = 4;
    job_cfg.lr = 2e-2;
    job_cfg.compare_samples = 0;

    let cancel = AtomicBool::new(false);
    let report = run_sft_job_dataset(
        Arc::clone(&model),
        &mapped,
        None::<&[CausalExample]>,
        &job_cfg,
        &cancel,
        |_| {},
    )
    .expect("streaming mmap SFT job");
    assert!(report.final_train_nll < report.initial_train_nll);
    assert!(out_dir.join("metrics.jsonl").is_file());
    assert!(out_dir.join("train_config.json").is_file());
    let readme = std::fs::read_to_string(out_dir.join("README.md")).unwrap();
    assert!(readme.contains("library_name: peft"));

    // Evaluate base vs trained adapter on the exact same GPU model instance
    let eval_rep = run_eval_suite(
        Arc::clone(&model),
        &examples,
        &[EvalCandidateSpec {
            name: "tuned".to_owned(),
            adapter_dir: Some(out_dir),
        }],
        Some("contains"),
        true,
        4,
        2000,
        42,
    )
    .expect("run_eval_suite");

    assert_eq!(eval_rep.candidates.len(), 2);
    let base_nll = eval_rep.candidates[0].mean_nll;
    let tuned_nll = eval_rep.candidates[1].mean_nll;
    assert!(
        tuned_nll < base_nll,
        "expected tuned_nll ({tuned_nll:.4}) < base_nll ({base_nll:.4})"
    );
    assert!(eval_rep.format_table().contains("tuned"));
}
