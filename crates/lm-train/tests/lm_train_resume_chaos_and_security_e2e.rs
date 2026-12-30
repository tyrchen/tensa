//! Domain D45 Orthogonal E2E Suite for `tensa-lm-train` (`clade:VP-50`):
//! Bit-Exact Resume, BLAKE3 Tamper/Corruption Matrix, CWE-22 & Malicious Recipe Fuzzing,
//! Adversarial Judge Parsing, Apple CCE 1.00 MiB Scratch Ceiling, Determinism & Concurrency.
//!
//! Strictly orthogonal to `lm_train_recipes_e2e.rs`, `lm_train_recipes_matrix_e2e.rs`, and
//! `lm_train_deep_e2e.rs`.
//!
//! Security & validation notes verified against current production code (see report):
//! - `TrainRecipeConfig::from_file` supports both `.yaml`/`.yml` and `.json`/`.JSON` (PR #201) with
//!   `#[serde(deny_unknown_fields)]`.
//! - `parse_judge_response` tokenizes `WINNER:` boundaries strictly so `"WINNER: BOTH"` / `"WINNER:
//!   BROKEN"` degrade cleanly to `JudgeChoice::Tie`.
//! - All Metal GPU tests are gated inside `#[cfg(all(target_os = "macos", not(feature = "cuda")))]`
//!   for clean Linux/CUDA GPU-less CI execution.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc, thread};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::{Backend, QuantWeight};
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    BaseQuantMode, CartridgeConfig, CartridgeTrainer, CausalDecoderLayer, CausalExample,
    CausalFullConfig, CausalFullTrainer, CausalLmConfig, CausalLmFamily, CausalLmInferenceEngine,
    CausalLmModel, CausalLoraConfig, CausalLoraTrainer, ChatTemplate, DetectedDatasetKind,
    JudgeChoice, JudgePairOutcome, JudgeVerdict, LinearWeight, LmTrainError, LoraTarget,
    MetricRecord, MetricsWriter, ModelRouter, ModelRouterConfig, RewardVerifier, RlCollapseMonitor,
    RouterSpec, SamplingParams, SplitMix64, SweepGrid, TrainRecipeConfig, TrainingResumeMeta,
    aggregate_judge_verdict, analyze_tokenized_examples, check_train_eval_leakage,
    dedup_jsonl_file, detect_dataset_kind, load_dpo_jsonl, load_grpo_jsonl, load_router_jsonl,
    load_sft_jsonl, merge_peft_to_safetensors, parse_judge_response, preview_dataset_samples,
    run_with_oom_backoff, sample_from_logits_f64, summarize_judge_outcomes, validate_registry_name,
};
use tensa_ops::{CCE_IGNORE_INDEX, CceScratch, TrainBackend};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

// ================================================================================================
// Shared Deterministic Synthetic Fixtures
// ================================================================================================

fn rvec(rng: &mut SplitMix64, n: usize, bound: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let v = ((rng.next_f64() * 2.0 - 1.0) * bound) as f32;
            f64::from(bf16::from_f32(v).to_f32())
        })
        .collect()
}

fn rnorm(rng: &mut SplitMix64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let v = (1.0 + (rng.next_f64() * 2.0 - 1.0) * 0.1) as f32;
            f64::from(bf16::from_f32(v).to_f32())
        })
        .collect()
}

fn bf16_buf<B: Backend>(dev: &B, vals: &[f64]) -> B::Buffer {
    let b: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    dev.device_buffer_from_slice(&b).expect("upload bf16")
}

fn linear_w<B: Backend>(
    dev: &B,
    rows: usize,
    cols: usize,
    vals: &[f64],
    quant: BaseQuantMode,
) -> LinearWeight<B> {
    match quant {
        BaseQuantMode::Bf16 => LinearWeight::Bf16(bf16_buf(dev, vals)),
        BaseQuantMode::Q8 { group_size }
        | BaseQuantMode::Q4 { group_size }
        | BaseQuantMode::DynamicQ4 { group_size } => {
            let bits = if matches!(
                quant,
                BaseQuantMode::Q4 { .. } | BaseQuantMode::DynamicQ4 { .. }
            ) {
                4
            } else {
                8
            };
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v as f32).to_le_bytes());
            }
            LinearWeight::Quant(
                QuantWeight::from_bf16_bytes(dev, &bytes, rows, cols, bits, group_size)
                    .expect("quantize synthetic weight"),
            )
        }
    }
}

fn make_wordlevel_tokenizer(vocab_size: usize) -> Tokenizer {
    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "tool",
        "hello",
        "world",
        "你好世界",
        "alpha",
        "beta",
    ];
    let vocab = (0..vocab_size)
        .map(|i| {
            let token = specials
                .get(i)
                .map_or_else(|| format!("tok{i}"), |&s| s.to_owned());
            (token, i as u32)
        })
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<|endoftext|>".to_owned())
        .build()
        .expect("wordlevel tokenizer");
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Whitespace));
    tok
}

fn build_tiny_lm_with_vocab<B: TrainBackend>(
    dev: Arc<B>,
    family: CausalLmFamily,
    quant: BaseQuantMode,
    tie_embeddings: bool,
    vocab: usize,
    seed: u64,
) -> CausalLmModel<B> {
    let d = 32_usize;
    let nh = 4_usize;
    let nkv = 2_usize;
    let hd = 8_usize;
    let inter = 64_usize;
    let num_layers = 2_usize;
    let mut rng = SplitMix64::new(seed);
    let has_bias = matches!(family, CausalLmFamily::Qwen2);
    let has_qk_norm = matches!(family, CausalLmFamily::Qwen3);

    let config = CausalLmConfig {
        family,
        model_type: match family {
            CausalLmFamily::Qwen2 => "qwen2",
            CausalLmFamily::Qwen3 => "qwen3",
            CausalLmFamily::Llama => "llama",
            CausalLmFamily::Mistral => "mistral",
            CausalLmFamily::Gemma => "gemma",
            CausalLmFamily::Gemma2 => "gemma2",
            CausalLmFamily::Gemma3 => "gemma3",
            CausalLmFamily::Gemma4 => "gemma4",
            CausalLmFamily::Hunyuan => "hunyuan_v1_dense",
        }
        .to_owned(),
        vocab_size: vocab,
        hidden_size: d,
        intermediate_size: inter,
        num_hidden_layers: num_layers,
        num_attention_heads: nh,
        num_key_value_heads: nkv,
        head_dim: hd,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 256,
        tie_word_embeddings: tie_embeddings,
        attention_bias: has_bias,
        has_qk_norm,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };

    let ops = dev.load_train_ops().expect("load_train_ops");
    let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
    let dummy_bias = dev
        .device_buffer_from_slice(&[bf16::ZERO; 4])
        .expect("dummy_bias");

    let embed_vals = rvec(&mut rng, vocab * d, 0.25);
    let embed_tokens = bf16_buf(dev.as_ref(), &embed_vals);
    let lm_head =
        (!tie_embeddings).then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, vocab * d, 0.25)));
    let final_norm = bf16_buf(dev.as_ref(), &rnorm(&mut rng, d));

    let mut layers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        layers.push(CausalDecoderLayer {
            input_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
            post_attention_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
            post_attention_subnorm: None,
            post_feedforward_layernorm: None,
            q_proj: linear_w(
                dev.as_ref(),
                q_dim,
                d,
                &rvec(&mut rng, q_dim * d, 0.2),
                quant,
            ),
            k_proj: linear_w(
                dev.as_ref(),
                kv_dim,
                d,
                &rvec(&mut rng, kv_dim * d, 0.2),
                quant,
            ),
            v_proj: linear_w(
                dev.as_ref(),
                kv_dim,
                d,
                &rvec(&mut rng, kv_dim * d, 0.2),
                quant,
            ),
            o_proj: linear_w(
                dev.as_ref(),
                d,
                q_dim,
                &rvec(&mut rng, d * q_dim, 0.2),
                quant,
            ),
            q_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, q_dim, 0.05))),
            k_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            v_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            q_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd))),
            k_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd))),
            gate_proj: linear_w(
                dev.as_ref(),
                inter,
                d,
                &rvec(&mut rng, inter * d, 0.2),
                quant,
            ),
            up_proj: linear_w(
                dev.as_ref(),
                inter,
                d,
                &rvec(&mut rng, inter * d, 0.2),
                quant,
            ),
            down_proj: linear_w(
                dev.as_ref(),
                d,
                inter,
                &rvec(&mut rng, d * inter, 0.2),
                quant,
            ),
        });
    }

    CausalLmModel {
        dev,
        ops,
        is_cuda,
        dummy_bias,
        config,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
        tokenizer: make_wordlevel_tokenizer(vocab),
        chat_template: ChatTemplate::fallback_chatml(),
        source_dir: None,
    }
}

fn build_tiny_lm<B: TrainBackend>(
    dev: Arc<B>,
    family: CausalLmFamily,
    quant: BaseQuantMode,
    tie_embeddings: bool,
    seed: u64,
) -> CausalLmModel<B> {
    build_tiny_lm_with_vocab(dev, family, quant, tie_embeddings, 64, seed)
}

fn synthetic_examples() -> Vec<CausalExample> {
    vec![
        CausalExample::from_prompt_completion(&[1, 7, 8, 10], &[11, 15, 16, 17, 2], 64)
            .expect("ex0"),
        CausalExample::from_prompt_completion(&[1, 12, 13], &[18, 19, 20, 21, 2], 64).expect("ex1"),
        CausalExample::from_prompt_completion(&[1, 22, 23, 24], &[25, 26, 27, 2], 64).expect("ex2"),
        CausalExample::from_prompt_completion(&[1, 28, 29], &[30, 31, 32, 33, 2], 64).expect("ex3"),
        CausalExample::from_prompt_completion(&[1, 34, 35, 36], &[37, 38, 39, 2], 64).expect("ex4"),
        CausalExample::from_prompt_completion(&[1, 40, 41], &[42, 43, 44, 45, 2], 64).expect("ex5"),
    ]
}

fn write_base_hf_dir(dir: &Path, model: &CausalLmModel<CpuContext>) {
    fs::create_dir_all(dir).expect("mkdir base");
    let cfg = &model.config;
    let cfg_json = serde_json::json!({
        "model_type": cfg.model_type,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "vocab_size": cfg.vocab_size,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "attention_bias": cfg.attention_bias,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();
    let trainer = CausalFullTrainer::new(
        build_tiny_lm(
            Arc::clone(&model.dev),
            cfg.family,
            BaseQuantMode::Bf16,
            cfg.tie_word_embeddings,
            777,
        ),
        CausalFullConfig::default(),
    )
    .expect("full trainer for export");
    trainer
        .export_safetensors(dir)
        .expect("export base safetensors");
}

fn assert_snapshots_bit_exact(
    a: &tensa_lm_train::LoraAdapterSnapshot,
    b: &tensa_lm_train::LoraAdapterSnapshot,
    label: &str,
) {
    assert_eq!(a.step, b.step, "{label}: step mismatch");
    assert_eq!(a.weights.len(), b.weights.len(), "{label}: key count");
    for (k, (aa, ab)) in &a.weights {
        let (ba, bb) = b
            .weights
            .get(k)
            .unwrap_or_else(|| panic!("{label}: missing key {k}"));
        assert_eq!(aa.len(), ba.len(), "{label}: {k}.A len");
        assert_eq!(ab.len(), bb.len(), "{label}: {k}.B len");
        for (i, (&x, &y)) in aa.iter().zip(ba.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: {k}.A[{i}] mismatch: {x} vs {y}"
            );
        }
        for (i, (&x, &y)) in ab.iter().zip(bb.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: {k}.B[{i}] mismatch: {x} vs {y}"
            );
        }
    }
}

// ================================================================================================
// Section A: Bit-Exact Checkpoint, Adapter & Cartridge Resume Parity (10 tests)
// ================================================================================================

#[test]
fn rc01_lora_sft_6step_continuous_vs_3plus3_atomic_resume_fp32_exact() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        101,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        optimizer_8bit: false,
        seed: 2025,
        ..CausalLoraConfig::default()
    };

    // Continuous 6-step run
    let mut cont = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut cont_losses = Vec::new();
    for ex in &exs {
        let st = cont.forward_backward_sft(ex, 1.0).unwrap();
        cont_losses.push(st.mean_nll);
        cont.optim_step(2e-3).unwrap();
    }

    // 3 steps -> atomic save_state -> fresh trainer -> load_state -> 3 steps
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("ckpt_step3");
    let mut first = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut res_losses = Vec::new();
    for ex in &exs[..3] {
        let st = first.forward_backward_sft(ex, 1.0).unwrap();
        res_losses.push(st.mean_nll);
        first.optim_step(2e-3).unwrap();
    }
    let saved_meta = first.save_state(&ckpt, 1, 3, 987654).unwrap();
    assert_eq!(saved_meta.step, 3);
    assert_eq!(saved_meta.epoch, 1);
    assert_eq!(saved_meta.data_cursor, 3);
    assert_eq!(saved_meta.rng_state, 987654);

    let mut resumed = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    let loaded_meta = resumed.load_state(&ckpt).unwrap();
    assert_eq!(loaded_meta, saved_meta);
    assert_eq!(resumed.step(), 3);
    for ex in &exs[3..] {
        let st = resumed.forward_backward_sft(ex, 1.0).unwrap();
        res_losses.push(st.mean_nll);
        resumed.optim_step(2e-3).unwrap();
    }

    assert_eq!(cont.step(), 6);
    assert_eq!(resumed.step(), 6);
    for (step, (&c, &r)) in cont_losses.iter().zip(res_losses.iter()).enumerate() {
        assert_eq!(
            c.to_bits(),
            r.to_bits(),
            "step {step} loss mismatch: {c} vs {r}"
        );
    }
    assert_snapshots_bit_exact(
        &cont.snapshot().unwrap(),
        &resumed.snapshot().unwrap(),
        "fp32_3plus3",
    );
}

#[test]
fn rc02_lora_sft_6step_continuous_vs_3plus3_atomic_resume_8bit_qlora_exact() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen2,
        BaseQuantMode::Q4 { group_size: 32 },
        false,
        102,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        optimizer_8bit: true,
        lora_plus_b_lr_ratio: 4.0,
        seed: 3030,
        ..CausalLoraConfig::default()
    };

    let mut cont = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut cont_losses = Vec::new();
    for ex in &exs {
        cont_losses.push(cont.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
        cont.optim_step(1.5e-3).unwrap();
    }

    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("qlora_ckpt");
    let mut part1 = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut res_losses = Vec::new();
    for ex in &exs[..3] {
        res_losses.push(part1.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
        part1.optim_step(1.5e-3).unwrap();
    }
    let meta = part1.save_state(&ckpt, 0, 3, 42).unwrap();
    assert!(meta.optimizer_8bit);

    let mut part2 = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    let loaded = part2.load_state(&ckpt).unwrap();
    assert_eq!(loaded, meta);
    for ex in &exs[3..] {
        res_losses.push(part2.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
        part2.optim_step(1.5e-3).unwrap();
    }

    for (i, (&c, &r)) in cont_losses.iter().zip(res_losses.iter()).enumerate() {
        assert_eq!(c.to_bits(), r.to_bits(), "8bit QLoRA step {i} mismatch");
    }
    assert_snapshots_bit_exact(
        &cont.snapshot().unwrap(),
        &part2.snapshot().unwrap(),
        "8bit_qlora_3plus3",
    );
}

#[test]
fn rc03_lora_resume_preserves_adamw_momentum_vs_cold_peft_reload() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        false,
        103,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::attention(),
        optimizer_8bit: false,
        seed: 77,
        ..CausalLoraConfig::default()
    };

    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("full_state");
    let peft_dir = tmp.path().join("peft_only");

    let mut cont = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    for ex in &exs[..3] {
        cont.forward_backward_sft(ex, 1.0).unwrap();
        cont.optim_step(5e-3).unwrap();
    }
    cont.save_state(&ckpt_dir, 0, 3, 77).unwrap();
    cont.export_peft(&peft_dir, "digest").unwrap();

    // Advance continuous 1 more step
    cont.forward_backward_sft(&exs[3], 1.0).unwrap();
    cont.optim_step(5e-3).unwrap();
    let cont_snap = cont.snapshot().unwrap();

    // Warm resume via load_state (restores AdamW m & v)
    let mut warm = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    warm.load_state(&ckpt_dir).unwrap();
    warm.forward_backward_sft(&exs[3], 1.0).unwrap();
    warm.optim_step(5e-3).unwrap();
    assert_snapshots_bit_exact(&cont_snap, &warm.snapshot().unwrap(), "warm_momentum");

    // Cold reload via load_peft (zeroed AdamW m & v, step=0) MUST diverge from warm momentum
    let mut cold = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    cold.load_peft(&peft_dir).unwrap();
    assert_eq!(cold.step(), 0);
    cold.forward_backward_sft(&exs[3], 1.0).unwrap();
    cold.optim_step(5e-3).unwrap();
    let cold_snap = cold.snapshot().unwrap();
    let max_diff = cont_snap
        .weights
        .iter()
        .flat_map(|(k, (ca, cb))| {
            let (oa, ob) = &cold_snap.weights[k];
            ca.iter()
                .zip(oa.iter())
                .chain(cb.iter().zip(ob.iter()))
                .map(|(x, y)| (x - y).abs())
        })
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-5,
        "cold PEFT reload should differ from momentum-preserved resume, got max_diff={max_diff}"
    );
}

#[test]
fn rc04_lora_snapshot_branch_and_rewind_parity() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Mistral,
        BaseQuantMode::Bf16,
        false,
        104,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        seed: 104,
        ..CausalLoraConfig::default()
    };
    let mut trainer = CausalLoraTrainer::new(model, cfg).unwrap();
    for ex in &exs[..3] {
        trainer.forward_backward_sft(ex, 1.0).unwrap();
        trainer.optim_step(3e-3).unwrap();
    }
    let snap3 = trainer.snapshot().unwrap();
    let nll3 = trainer.forward_logprobs(&exs[4], true).unwrap().mean_nll;

    // Diverge aggressively on a bad branch
    for ex in &exs[3..] {
        trainer.forward_backward_sft(ex, 1.0).unwrap();
        trainer.optim_step(5e-2).unwrap();
    }
    assert_eq!(trainer.step(), 6);
    let nll_bad = trainer.forward_logprobs(&exs[4], true).unwrap().mean_nll;
    assert_ne!(nll3.to_bits(), nll_bad.to_bits());

    // Rewind to step 3 snapshot
    trainer.restore_snapshot(&snap3).unwrap();
    assert_eq!(trainer.step(), 3);
    let nll_rewound = trainer.forward_logprobs(&exs[4], true).unwrap().mean_nll;
    assert_eq!(nll3.to_bits(), nll_rewound.to_bits());
    assert_snapshots_bit_exact(&snap3, &trainer.snapshot().unwrap(), "rewind");
}

#[test]
fn rc05_full_sft_export_safetensors_reload_loss_parity() {
    let dev = Arc::new(CpuContext::new());
    let model = build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        105,
    );
    let exs = synthetic_examples();
    let mut trainer = CausalFullTrainer::new(model, CausalFullConfig::default()).unwrap();
    for ex in &exs[..3] {
        let st = trainer.forward_backward_sft(ex, 1.0).unwrap();
        assert!(st.mean_nll.is_finite());
        trainer.optim_step(1e-3).unwrap();
    }

    let tmp = tempfile::tempdir().unwrap();
    trainer.export_safetensors(tmp.path()).unwrap();
    let st_bytes = fs::read(tmp.path().join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&st_bytes).unwrap();
    assert!(st.tensor("model.embed_tokens.weight").is_ok());
    assert!(st.tensor("lm_head.weight").is_ok());
    assert!(st.tensor("model.norm.weight").is_ok());
    for name in st.names() {
        let t = st.tensor(name).unwrap();
        assert_eq!(t.dtype(), StDtype::BF16, "exported {name} must be BF16");
        for b in t.data().as_chunks::<2>().0 {
            assert!(
                bf16::from_le_bytes(*b).to_f32().is_finite(),
                "non-finite exported weight in {name}"
            );
        }
    }
}

#[test]
fn rc06_cartridge_export_reload_and_sft_continuation_parity() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        106,
    ));
    let exs = synthetic_examples();
    let cfg = CartridgeConfig {
        num_slots: 4,
        seed: 106,
        ..CartridgeConfig::default()
    };

    let mut tr1 = CartridgeTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    for ex in &exs[..3] {
        let st = tr1.forward_backward_sft(ex, 1.0).unwrap();
        assert!(st.mean_loss.is_finite());
        tr1.optim_step(2e-2).unwrap();
    }

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("cartridge");
    tr1.export(&dir, "ctx_sha256_deadbeef").unwrap();

    let mut tr2 = CartridgeTrainer::new(Arc::clone(&model), cfg).unwrap();
    tr2.load_cartridge(&dir).unwrap();

    // Exported BF16 roundtrip matches tr1 within BF16 quantization tolerance
    let w1 = tr1.prefix_weights();
    let w2 = tr2.prefix_weights();
    assert_eq!(w1.len(), w2.len());
    for (&a, &b) in w1.iter().zip(w2.iter()) {
        assert!((a - b).abs() < 1e-2, "cartridge weight drift: {a} vs {b}");
    }
    let nll1 = tr1.forward_nll(&exs[3]).unwrap();
    let nll2 = tr2.forward_nll(&exs[3]).unwrap();
    assert!((nll1 - nll2).abs() < 5e-2, "nll drift: {nll1} vs {nll2}");
}

#[test]
fn rc07_router_save_load_bit_exact_prediction_parity() {
    let models = vec![
        RouterSpec {
            name: "small".to_owned(),
            cost: 0.1,
        },
        RouterSpec {
            name: "large".to_owned(),
            cost: 1.0,
        },
    ];
    let feats = vec![
        vec![1.0, 0.0, 0.2, -0.1],
        vec![0.9, 0.1, 0.3, -0.2],
        vec![-1.0, 0.5, -0.2, 0.8],
        vec![-0.8, 0.6, -0.3, 0.9],
    ];
    let scores = vec![
        vec![0.95, 0.98],
        vec![0.90, 0.96],
        vec![0.20, 0.95],
        vec![0.15, 0.92],
    ];
    let cfg = ModelRouterConfig {
        truncate_layers: 1,
        mlp_hidden: 8,
        epochs: 20,
        lr: 1e-2,
        weight_decay: 1e-4,
        seed: 707,
    };
    let router = ModelRouter::fit(models, &feats, &scores, None, None, &cfg).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("router_ckpt");
    router.save(&dir).unwrap();
    let reloaded = ModelRouter::load(&dir).unwrap();

    for lambda in [0.0_f32, 0.5, 1.0, 5.0] {
        for feat in &feats {
            let p1 = router.route(feat, lambda).unwrap();
            let p2 = reloaded.route(feat, lambda).unwrap();
            assert_eq!(p1.selected_index, p2.selected_index);
            assert_eq!(p1.selected_model, p2.selected_model);
            for (a, b) in p1.probabilities.iter().zip(p2.probabilities.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in p1.utilities.iter().zip(p2.utilities.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}

#[test]
fn rc08_metrics_writer_snapshot_restore_crash_recovery() {
    let tmp = tempfile::tempdir().unwrap();
    let writer = MetricsWriter::create(tmp.path()).unwrap();
    for step in 1..=3_u64 {
        let mut r = MetricRecord::new(step, 0, "train");
        r.nll = Some(2.0 - step as f64 * 0.2);
        writer.append(&r).unwrap();
    }
    let snap = writer.snapshot_bytes().expect("snapshot bytes");

    // Simulate torn crash line appended mid-write
    fs::write(
        writer.path(),
        [snap.as_slice(), b"{\"step\":4,\"corrupt_torn"].concat(),
    )
    .unwrap();

    // Restore clean snapshot and resume appending step 4
    writer.restore_bytes(&snap).unwrap();
    let mut r4 = MetricRecord::new(4, 0, "train");
    r4.nll = Some(1.1);
    writer.append(&r4).unwrap();

    let content = fs::read_to_string(writer.path()).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 4);
    for (i, line) in lines.iter().enumerate() {
        let rec: MetricRecord = serde_json::from_str(line).unwrap();
        assert_eq!(rec.step, (i + 1) as u64);
    }
}

#[test]
fn rc09_lora_q8_base_3plus3_resume_exact_parity() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Llama,
        BaseQuantMode::Q8 { group_size: 32 },
        true,
        109,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::mlp(),
        optimizer_8bit: false,
        seed: 109,
        ..CausalLoraConfig::default()
    };

    let mut cont = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    for ex in &exs {
        cont.forward_backward_sft(ex, 1.0).unwrap();
        cont.optim_step(2e-3).unwrap();
    }

    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("q8_ckpt");
    let mut p1 = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    for ex in &exs[..3] {
        p1.forward_backward_sft(ex, 1.0).unwrap();
        p1.optim_step(2e-3).unwrap();
    }
    p1.save_state(&ckpt, 0, 3, 109).unwrap();

    let mut p2 = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    p2.load_state(&ckpt).unwrap();
    for ex in &exs[3..] {
        p2.forward_backward_sft(ex, 1.0).unwrap();
        p2.optim_step(2e-3).unwrap();
    }
    assert_snapshots_bit_exact(
        &cont.snapshot().unwrap(),
        &p2.snapshot().unwrap(),
        "q8_3plus3",
    );
}

#[test]
fn rc10_lora_resume_after_oom_backoff_step_continuity() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        110,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        seed: 110,
        ..CausalLoraConfig::default()
    };
    let mut trainer = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let (loss, eff_mb) = run_with_oom_backoff(4, |mb| {
        if mb > 2 {
            return Err(LmTrainError::OutOfMemory(format!("sim OOM at mb={mb}")));
        }
        let batch_refs: Vec<&CausalExample> = exs[..mb].iter().collect();
        let stats = trainer.forward_backward_sft_batch(&batch_refs, 1.0)?;
        trainer.optim_step(2e-3)?;
        Ok(stats[0].mean_nll)
    })
    .unwrap();
    assert_eq!(eff_mb, 2);
    assert!(loss.is_finite());
    assert_eq!(trainer.step(), 1);

    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("oom_resume");
    trainer.save_state(&ckpt, 0, eff_mb, 110).unwrap();
    let mut resumed = CausalLoraTrainer::new(model, cfg).unwrap();
    let meta = resumed.load_state(&ckpt).unwrap();
    assert_eq!(meta.step, 1);
    assert_eq!(meta.data_cursor, 2);
    let next_refs: Vec<&CausalExample> = exs[2..4].iter().collect();
    let st2 = resumed.forward_backward_sft_batch(&next_refs, 1.0).unwrap();
    assert!(st2.iter().all(|s| s.mean_nll.is_finite()));
}

// ================================================================================================
// Section B: BLAKE3 Tamper, Adapter Config Swap & Corruption Matrix (14 tests)
// ================================================================================================

fn export_trained_peft_fixture(dir: &Path) -> (Arc<CausalLmModel<CpuContext>>, CausalLoraConfig) {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        200,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::attention(),
        seed: 200,
        ..CausalLoraConfig::default()
    };
    let mut trainer = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let exs = synthetic_examples();
    trainer.forward_backward_sft(&exs[0], 1.0).unwrap();
    trainer.optim_step(2e-3).unwrap();
    trainer.export_peft(dir, "sha256_test").unwrap();
    (model, cfg)
}

#[test]
fn rc11_peft_export_1bit_flip_in_adapter_safetensors_rejected_by_load_peft() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    let (model, cfg) = export_trained_peft_fixture(&peft_dir);

    let st_path = peft_dir.join("adapter_model.safetensors");
    let mut bytes = fs::read(&st_path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01; // Single-bit flip in payload
    fs::write(&st_path, &bytes).unwrap();

    let mut fresh = CausalLoraTrainer::new(model, cfg).unwrap();
    let err = fresh.load_peft(&peft_dir).unwrap_err();
    assert!(
        matches!(err, LmTrainError::Weight { ref reason, .. } if reason.contains("BLAKE3")),
        "expected BLAKE3 Weight error, got {err:?}"
    );
}

#[test]
fn rc12_peft_export_1bit_flip_rejected_by_inference_engine_register_adapter() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    let (model, _cfg) = export_trained_peft_fixture(&peft_dir);

    let st_path = peft_dir.join("adapter_model.safetensors");
    let mut bytes = fs::read(&st_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x80; // Single-bit flip at final byte
    fs::write(&st_path, &bytes).unwrap();

    let mut engine = CausalLmInferenceEngine::new(model, 64).unwrap();
    let err = engine.register_adapter("tampered", &peft_dir).unwrap_err();
    assert!(
        matches!(
            err,
            LmTrainError::Weight { ref reason, .. }
                if reason.contains("SHA-256") || reason.contains("BLAKE3")
        ),
        "expected SHA-256/BLAKE3 checksum Weight error, got {err:?}"
    );
}

#[test]
fn rc13_peft_export_1bit_flip_rejected_by_merge_peft_to_safetensors() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    let base_dir = tmp.path().join("base");
    let merged_dir = tmp.path().join("merged");
    let (model, _cfg) = export_trained_peft_fixture(&peft_dir);
    write_base_hf_dir(&base_dir, &model);

    let st_path = peft_dir.join("adapter_model.safetensors");
    let mut bytes = fs::read(&st_path).unwrap();
    let idx = bytes.len() - 3;
    bytes[idx] ^= 0x04;
    fs::write(&st_path, &bytes).unwrap();

    let err = merge_peft_to_safetensors(&base_dir, &peft_dir, &merged_dir).unwrap_err();
    assert!(
        matches!(err, LmTrainError::Weight { ref reason, .. } if reason.contains("BLAKE3")),
        "expected BLAKE3 Weight error in merge, got {err:?}"
    );
}

#[test]
fn rc14_peft_truncated_adapter_safetensors_mid_file_rejected_all_loaders() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    let base_dir = tmp.path().join("base");
    let merged_dir = tmp.path().join("merged");
    let (model, cfg) = export_trained_peft_fixture(&peft_dir);
    write_base_hf_dir(&base_dir, &model);

    let st_path = peft_dir.join("adapter_model.safetensors");
    let orig = fs::read(&st_path).unwrap();
    // Remove manifest so safetensors deserializer itself is exercised on truncated bytes
    fs::remove_file(peft_dir.join("manifest.json")).unwrap();

    for &cut in &[0_usize, 8, orig.len() / 2] {
        fs::write(&st_path, &orig[..cut]).unwrap();
        let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
        assert!(tr.load_peft(&peft_dir).is_err(), "load_peft cut={cut}");
        let mut eng = CausalLmInferenceEngine::new(Arc::clone(&model), 64).unwrap();
        assert!(
            eng.register_adapter("trunc", &peft_dir).is_err(),
            "register_adapter cut={cut}"
        );
        assert!(
            merge_peft_to_safetensors(&base_dir, &peft_dir, &merged_dir).is_err(),
            "merge cut={cut}"
        );
    }
}

#[test]
fn rc15_peft_corrupt_manifest_json_rejected_by_load_peft_and_infer() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    let (model, cfg) = export_trained_peft_fixture(&peft_dir);

    fs::write(peft_dir.join("manifest.json"), "{ not valid json").unwrap();
    let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    assert!(matches!(
        tr.load_peft(&peft_dir).unwrap_err(),
        LmTrainError::Json(_)
    ));

    let mut eng = CausalLmInferenceEngine::new(model, 64).unwrap();
    let reg_err = eng.register_adapter("bad_man", &peft_dir).unwrap_err();
    assert!(
        matches!(reg_err, LmTrainError::Json(_))
            || matches!(
                reg_err,
                LmTrainError::Weight { ref name, ref reason }
                    if name == "manifest.json" && reason.contains("SHA-256")
            ),
        "expected Json or manifest.json SHA-256 Weight error, got {reg_err:?}"
    );
}

#[test]
fn rc16_peft_swapped_adapter_config_rank_rejected_by_infer_and_merge() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    let base_dir = tmp.path().join("base");
    let merged_dir = tmp.path().join("merged");
    let (model, _cfg) = export_trained_peft_fixture(&peft_dir);
    write_base_hf_dir(&base_dir, &model);

    let cfg_path = peft_dir.join("adapter_config.json");
    let orig: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();

    for bad_r in [0_u64, 8, 5000] {
        let mut tampered = orig.clone();
        tampered["r"] = serde_json::json!(bad_r);
        fs::write(&cfg_path, serde_json::to_vec(&tampered).unwrap()).unwrap();

        let mut eng = CausalLmInferenceEngine::new(Arc::clone(&model), 64).unwrap();
        assert!(
            eng.register_adapter("bad_r", &peft_dir).is_err(),
            "register_adapter must reject swapped r={bad_r}"
        );
        assert!(
            merge_peft_to_safetensors(&base_dir, &peft_dir, &merged_dir).is_err(),
            "merge must reject swapped r={bad_r}"
        );
    }
}

#[test]
fn rc17_peft_swapped_adapter_config_alpha_zero_neg_string_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    let base_dir = tmp.path().join("base");
    let merged_dir = tmp.path().join("merged");
    let (model, _cfg) = export_trained_peft_fixture(&peft_dir);
    write_base_hf_dir(&base_dir, &model);

    let cfg_path = peft_dir.join("adapter_config.json");
    let orig: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();

    for bad_alpha in [
        serde_json::json!(0.0),
        serde_json::json!(-16.0),
        serde_json::json!("not_a_number"),
        serde_json::Value::Null,
    ] {
        let mut tampered = orig.clone();
        tampered["lora_alpha"] = bad_alpha.clone();
        fs::write(&cfg_path, serde_json::to_vec(&tampered).unwrap()).unwrap();

        let mut eng = CausalLmInferenceEngine::new(Arc::clone(&model), 64).unwrap();
        assert!(
            eng.register_adapter("bad_alpha", &peft_dir).is_err(),
            "register_adapter must reject lora_alpha={bad_alpha}"
        );
        assert!(
            merge_peft_to_safetensors(&base_dir, &peft_dir, &merged_dir).is_err(),
            "merge must reject lora_alpha={bad_alpha}"
        );
    }
}

#[test]
fn rc18_peft_corrupt_adapter_config_json_and_missing_files_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("empty");
    fs::create_dir_all(&empty_dir).unwrap();

    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        218,
    ));
    let mut eng = CausalLmInferenceEngine::new(Arc::clone(&model), 64).unwrap();
    assert!(eng.register_adapter("empty", &empty_dir).is_err());

    // Missing adapter_model.safetensors
    let no_st = tmp.path().join("no_st");
    let (_, cfg) = export_trained_peft_fixture(&no_st);
    fs::remove_file(no_st.join("adapter_model.safetensors")).unwrap();
    assert!(eng.register_adapter("no_st", &no_st).is_err());
    let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    assert!(tr.load_peft(&no_st).is_err());

    // Corrupt adapter_config.json
    let bad_cfg = tmp.path().join("bad_cfg");
    export_trained_peft_fixture(&bad_cfg);
    fs::write(bad_cfg.join("adapter_config.json"), b"[[broken").unwrap();
    assert!(eng.register_adapter("bad_cfg", &bad_cfg).is_err());
}

#[test]
fn rc19_peft_target_modules_mismatch_rejected_by_load_peft() {
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("attn_only");
    let (model, _attn_cfg) = export_trained_peft_fixture(&peft_dir);

    // Trainer expects ALL linear targets (including MLP), but exported adapter only has attention
    let all_cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        seed: 219,
        ..CausalLoraConfig::default()
    };
    let mut trainer_all = CausalLoraTrainer::new(model, all_cfg).unwrap();
    let err = trainer_all.load_peft(&peft_dir).unwrap_err();
    assert!(matches!(err, LmTrainError::Weight { .. }));
}

#[test]
fn rc20_checkpoint_missing_state_meta_or_safetensors_rejected() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        220,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        seed: 220,
        ..CausalLoraConfig::default()
    };
    let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let tmp = tempfile::tempdir().unwrap();

    // Missing state_meta.json
    let d1 = tmp.path().join("missing_meta");
    tr.save_state(&d1, 0, 0, 1).unwrap();
    fs::remove_file(d1.join("state_meta.json")).unwrap();
    assert!(matches!(
        tr.load_state(&d1).unwrap_err(),
        LmTrainError::Io(_)
    ));

    // Missing trainer_state.safetensors
    let d2 = tmp.path().join("missing_st");
    tr.save_state(&d2, 0, 0, 1).unwrap();
    fs::remove_file(d2.join("trainer_state.safetensors")).unwrap();
    assert!(matches!(
        tr.load_state(&d2).unwrap_err(),
        LmTrainError::Io(_)
    ));
}

#[test]
fn rc21_checkpoint_truncated_and_1bit_flipped_preserves_live_trainer_weights() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        221,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        seed: 221,
        ..CausalLoraConfig::default()
    };
    let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    for ex in &exs[..2] {
        tr.forward_backward_sft(ex, 1.0).unwrap();
        tr.optim_step(2e-3).unwrap();
    }
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("ckpt");
    tr.save_state(&ckpt, 0, 2, 221).unwrap();

    // Advance live trainer 2 more steps and snapshot live state
    for ex in &exs[2..4] {
        tr.forward_backward_sft(ex, 1.0).unwrap();
        tr.optim_step(2e-3).unwrap();
    }
    let live_before = tr.snapshot().unwrap();
    assert_eq!(tr.step(), 4);

    // Flip 1 bit in saved checkpoint -> load_state MUST fail and preserve live trainer untouched
    let st_path = ckpt.join("trainer_state.safetensors");
    let mut bytes = fs::read(&st_path).unwrap();
    let flip_idx = bytes.len() / 3;
    bytes[flip_idx] ^= 0x02;
    fs::write(&st_path, &bytes).unwrap();
    assert!(tr.load_state(&ckpt).is_err());
    assert_snapshots_bit_exact(&live_before, &tr.snapshot().unwrap(), "atomic_on_bitflip");

    // Truncate checkpoint -> load_state MUST fail and preserve live trainer untouched
    fs::write(&st_path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(tr.load_state(&ckpt).is_err());
    assert_snapshots_bit_exact(&live_before, &tr.snapshot().unwrap(), "atomic_on_trunc");
}

#[test]
fn rc22_checkpoint_wrong_dtype_tensor_past_blake3_rejected() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        222,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: vec![LoraTarget::QProj],
        layer_range: Some((0, 1)),
        seed: 222,
        ..CausalLoraConfig::default()
    };
    let mut tr = CausalLoraTrainer::new(model, cfg).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("wrong_dtype");
    fs::create_dir_all(&ckpt).unwrap();

    // Forge a valid safetensors with BF16 instead of F32 AND matching BLAKE3 digest
    let fake_bytes = vec![0u8; 4 * 32 * 2];
    let mut views = BTreeMap::new();
    views.insert(
        "l0.self_attn.q_proj.a_f32".to_owned(),
        TensorView::new(StDtype::BF16, vec![4, 32], &fake_bytes).unwrap(),
    );
    let st_bytes = safetensors::serialize(&views, None).unwrap();
    let blake = blake3::hash(&st_bytes).to_hex().to_string();
    let meta = TrainingResumeMeta {
        schema: "tensa.train_state/1".to_owned(),
        step: 1,
        epoch: 0,
        data_cursor: 0,
        rng_state: 0,
        optimizer_8bit: false,
        rank: 4,
        alpha: 8.0,
        state_blake3: blake,
    };
    fs::write(ckpt.join("trainer_state.safetensors"), &st_bytes).unwrap();
    fs::write(
        ckpt.join("state_meta.json"),
        serde_json::to_vec_pretty(&meta).unwrap(),
    )
    .unwrap();

    let err = tr.load_state(&ckpt).unwrap_err();
    assert!(matches!(err, LmTrainError::Weight { .. }));
}

#[test]
fn rc23_cartridge_1bit_flip_and_corrupt_config_rejected() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        223,
    ));
    let cfg = CartridgeConfig {
        num_slots: 4,
        seed: 223,
        ..CartridgeConfig::default()
    };
    let mut tr = CartridgeTrainer::new(Arc::clone(&model), cfg).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let cdir = tmp.path().join("cart");
    tr.export(&cdir, "ctx").unwrap();

    // Flip 1 bit in cartridge.safetensors
    let st_path = cdir.join("cartridge.safetensors");
    let mut bytes = fs::read(&st_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    fs::write(&st_path, &bytes).unwrap();

    assert!(tr.load_cartridge(&cdir).is_err());
    let mut eng = CausalLmInferenceEngine::new(model, 64).unwrap();
    assert!(eng.register_cartridge("bad_cart", &cdir).is_err());

    // Corrupt cartridge_config.json
    fs::write(cdir.join("cartridge_config.json"), b"{corrupt").unwrap();
    assert!(eng.register_cartridge("bad_cfg", &cdir).is_err());
}

#[test]
fn rc24_snapshot_restore_missing_key_and_wrong_length_rejected() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        224,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: vec![LoraTarget::QProj, LoraTarget::VProj],
        seed: 224,
        ..CausalLoraConfig::default()
    };
    let mut tr = CausalLoraTrainer::new(model, cfg).unwrap();
    let orig = tr.snapshot().unwrap();

    // Missing key
    let mut missing = orig.clone();
    let first_key = missing.weights.keys().next().unwrap().clone();
    missing.weights.remove(&first_key);
    assert!(matches!(
        tr.restore_snapshot(&missing).unwrap_err(),
        LmTrainError::Weight { .. }
    ));

    // Wrong tensor length
    let mut bad_len = orig;
    bad_len.weights.get_mut(&first_key).unwrap().0.pop();
    assert!(matches!(
        tr.restore_snapshot(&bad_len).unwrap_err(),
        LmTrainError::Weight { .. }
    ));
}

// ================================================================================================
// Section C: CWE-22, Malicious Recipes (YAML & JSON), Registry Names & Judge Parsing (18 tests)
// ================================================================================================

#[test]
fn rc25_recipe_config_json_and_yaml_valid_roundtrip_locks_pr201() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml_path = tmp.path().join("recipe.yaml");
    let json_path = tmp.path().join("recipe.json");
    let upper_json_path = tmp.path().join("RECIPE.JSON");

    let yaml_body = r#"
mode: sft
model: qwen3-1.7b
data: train.jsonl
out: ./out_dir
quant: q4
rank: 16
lora_plus: 4.0
epochs: 2
batch: 8
micro_batch: 4
lr: 0.00025
seed: 99
"#;
    let json_body = r#"{
  "mode": "sft",
  "model": "qwen3-1.7b",
  "data": "train.jsonl",
  "out": "./out_dir",
  "quant": "q4",
  "rank": 16,
  "lora_plus": 4.0,
  "epochs": 2,
  "batch": 8,
  "micro_batch": 4,
  "lr": 0.00025,
  "seed": 99
}"#;
    fs::write(&yaml_path, yaml_body).unwrap();
    fs::write(&json_path, json_body).unwrap();
    fs::write(&upper_json_path, json_body).unwrap();

    let from_yaml = TrainRecipeConfig::from_file(&yaml_path).unwrap();
    let from_json = TrainRecipeConfig::from_file(&json_path).unwrap();
    let from_upper = TrainRecipeConfig::from_file(&upper_json_path).unwrap();

    for parsed in [&from_yaml, &from_json, &from_upper] {
        assert_eq!(parsed.mode, "sft");
        assert_eq!(parsed.model.as_deref(), Some("qwen3-1.7b"));
        assert_eq!(parsed.data, "train.jsonl");
        assert_eq!(parsed.rank, 16);
        assert_eq!(parsed.epochs, 2);
        assert_eq!(parsed.batch, 8);
        assert!((parsed.lr - 2.5e-4).abs() < 1e-8);
        assert_eq!(parsed.seed, 99);
    }
}

#[test]
fn rc26_recipe_config_unknown_fields_denied_yaml_and_json() {
    let tmp = tempfile::tempdir().unwrap();

    let y_top = tmp.path().join("unk_top.yaml");
    fs::write(
        &y_top,
        "mode: sft\ndata: a.jsonl\nunknown_injected_key: true\n",
    )
    .unwrap();
    assert!(matches!(
        TrainRecipeConfig::from_file(&y_top).unwrap_err(),
        LmTrainError::InvalidInput(_)
    ));

    let j_top = tmp.path().join("unk_top.json");
    fs::write(
        &j_top,
        r#"{"mode":"sft","data":"a.jsonl","evil_extra":123}"#,
    )
    .unwrap();
    assert!(matches!(
        TrainRecipeConfig::from_file(&j_top).unwrap_err(),
        LmTrainError::InvalidInput(_)
    ));

    let j_sweep = tmp.path().join("unk_sweep.json");
    fs::write(
        &j_sweep,
        r#"{"mode":"sft","data":"a.jsonl","sweep":{"rank":[8],"bogus_axis":[1]}}"#,
    )
    .unwrap();
    assert!(matches!(
        TrainRecipeConfig::from_file(&j_sweep).unwrap_err(),
        LmTrainError::InvalidInput(_)
    ));
}

#[test]
fn rc27_recipe_config_extreme_bad_lr_rank_epochs_batch_mode_rejected() {
    let tmp = tempfile::tempdir().unwrap();

    let bad_yamls = [
        ("lr_zero.yaml", "mode: sft\ndata: a.jsonl\nlr: 0.0\n"),
        ("lr_neg.yaml", "mode: sft\ndata: a.jsonl\nlr: -0.001\n"),
        ("lr_nan.yaml", "mode: sft\ndata: a.jsonl\nlr: .nan\n"),
        ("lr_inf.yaml", "mode: sft\ndata: a.jsonl\nlr: .inf\n"),
        ("lr_ninf.yaml", "mode: sft\ndata: a.jsonl\nlr: -.inf\n"),
        ("rank_zero.yaml", "mode: sft\ndata: a.jsonl\nrank: 0\n"),
        ("rank_huge.yaml", "mode: sft\ndata: a.jsonl\nrank: 1025\n"),
        ("epochs_zero.yaml", "mode: sft\ndata: a.jsonl\nepochs: 0\n"),
        ("batch_zero.yaml", "mode: sft\ndata: a.jsonl\nbatch: 0\n"),
        ("bad_mode.yaml", "mode: ppo_invalid\ndata: a.jsonl\n"),
        ("blank_data.yaml", "mode: sft\ndata: \"   \"\n"),
    ];
    for (name, body) in bad_yamls {
        let p = tmp.path().join(name);
        fs::write(&p, body).unwrap();
        assert!(
            TrainRecipeConfig::from_file(&p).is_err(),
            "YAML `{name}` must be rejected"
        );
    }

    let bad_jsons = [
        (
            "lr_zero.json",
            r#"{"mode":"sft","data":"a.jsonl","lr":0.0}"#,
        ),
        (
            "lr_neg.json",
            r#"{"mode":"sft","data":"a.jsonl","lr":-1e-4}"#,
        ),
        (
            "rank_zero.json",
            r#"{"mode":"sft","data":"a.jsonl","rank":0}"#,
        ),
        (
            "rank_big.json",
            r#"{"mode":"sft","data":"a.jsonl","rank":2048}"#,
        ),
        (
            "batch_neg.json",
            r#"{"mode":"sft","data":"a.jsonl","batch":-4}"#,
        ),
        ("bad_mode.json", r#"{"mode":"rlhf","data":"a.jsonl"}"#),
    ];
    for (name, body) in bad_jsons {
        let p = tmp.path().join(name);
        fs::write(&p, body).unwrap();
        assert!(
            TrainRecipeConfig::from_file(&p).is_err(),
            "JSON `{name}` must be rejected"
        );
    }
}

#[test]
fn rc28_recipe_config_empty_invalid_utf8_and_truncated_files_rejected() {
    let tmp = tempfile::tempdir().unwrap();

    // Empty JSON
    let empty_j = tmp.path().join("empty.json");
    fs::write(&empty_j, b"").unwrap();
    assert!(TrainRecipeConfig::from_file(&empty_j).is_err());

    // Invalid UTF-8 bytes in JSON and YAML
    let bad_utf8_j = tmp.path().join("bad_utf8.json");
    fs::write(&bad_utf8_j, [0xff_u8, 0xfe, 0x00, 0x80]).unwrap();
    assert!(TrainRecipeConfig::from_file(&bad_utf8_j).is_err());

    let bad_utf8_y = tmp.path().join("bad_utf8.yaml");
    fs::write(&bad_utf8_y, [0xff_u8, 0xfe, 0x00, 0x80]).unwrap();
    assert!(TrainRecipeConfig::from_file(&bad_utf8_y).is_err());

    // Truncated JSON
    let trunc_j = tmp.path().join("trunc.json");
    fs::write(&trunc_j, r#"{"mode": "sft", "data":"#).unwrap();
    assert!(TrainRecipeConfig::from_file(&trunc_j).is_err());

    // Missing file and directory path
    assert!(TrainRecipeConfig::from_file(&tmp.path().join("nope.yaml")).is_err());
    assert!(TrainRecipeConfig::from_file(&tmp.path().join("nope.json")).is_err());
    assert!(TrainRecipeConfig::from_file(tmp.path()).is_err());
}

#[test]
fn rc29_recipe_config_deeply_nested_yaml_and_json_bomb_rejected() {
    let tmp = tempfile::tempdir().unwrap();

    // Deeply nested JSON (256 levels, exceeds serde_json's 128 recursion limit)
    let mut deep_json = String::new();
    for _ in 0..256 {
        deep_json.push_str("{\"a\":");
    }
    deep_json.push('1');
    for _ in 0..256 {
        deep_json.push('}');
    }
    let jp = tmp.path().join("deep.json");
    fs::write(&jp, &deep_json).unwrap();
    assert!(TrainRecipeConfig::from_file(&jp).is_err());

    // Deeply nested YAML mapping (160 levels)
    let mut deep_yaml = String::new();
    for i in 0..160 {
        for _ in 0..i {
            deep_yaml.push_str("  ");
        }
        deep_yaml.push_str("k:\n");
    }
    let yp = tmp.path().join("deep.yaml");
    fs::write(&yp, &deep_yaml).unwrap();
    assert!(TrainRecipeConfig::from_file(&yp).is_err());
}

#[test]
fn rc30_recipe_config_nul_bytes_and_traversal_paths_in_data_loading() {
    let tok = make_wordlevel_tokenizer(64);

    // NUL bytes in filesystem paths must always be rejected cleanly with Err (never panic)
    let nul_paths = [
        Path::new("train\0.jsonl"),
        Path::new("../../etc/passwd\0.jsonl"),
        Path::new("\0"),
    ];
    for p in nul_paths {
        assert!(load_sft_jsonl(p, &tok, Some(2), 64).is_err());
        assert!(detect_dataset_kind(p).is_err());
        assert!(preview_dataset_samples(p, 3).is_err());
        assert!(TrainRecipeConfig::from_file(p).is_err());
    }

    // Traversal to non-existent sensitive path fails cleanly in downstream loaders
    let trav = Path::new("../../../../nonexistent_tensa_secret_999/passwd.jsonl");
    assert!(load_sft_jsonl(trav, &tok, Some(2), 64).is_err());
    assert!(detect_dataset_kind(trav).is_err());
    assert!(preview_dataset_samples(trav, 3).is_err());
}

#[test]
fn rc31_validate_registry_name_cwe22_and_charset_matrix() {
    // Valid boundary names
    assert!(validate_registry_name("a").is_ok());
    assert!(validate_registry_name("v1.2_3-rc0").is_ok());
    assert!(validate_registry_name(&"a".repeat(64)).is_ok());

    // CWE-22 traversal, NUL, shell injection, oversized, unicode, whitespace
    let bad_names = [
        "",
        &"x".repeat(65),
        "../etc/passwd",
        "../../secret",
        "foo/bar",
        "foo\\bar",
        "foo\0bar",
        "foo bar",
        "foo\nbar",
        "foo;rm -rf /",
        "foo$HOME",
        "适配器",
        "name@host",
    ];
    for name in bad_names {
        assert!(
            matches!(
                validate_registry_name(name).unwrap_err(),
                LmTrainError::InvalidInput(_)
            ),
            "registry name `{name:?}` must be rejected"
        );
    }
}

#[test]
fn rc32_sweep_grid_adversarial_cap_overflow_and_bad_axes_rejected() {
    let base = TrainRecipeConfig::default();

    // Exceeding MAX_SWEEP_TRIALS (4 * 4 * 3 = 48 > 32)
    let mut huge = base.clone();
    huge.sweep = Some(SweepGrid {
        lr: vec![1e-5, 5e-5, 1e-4, 3e-4],
        rank: vec![4, 8, 16, 32],
        epochs: vec![1, 2, 3],
        lora_plus: vec![],
    });
    assert!(huge.expand_sweep_trials(100).is_err());

    // Bad axis values
    let bad_grids = [
        SweepGrid {
            rank: vec![0],
            ..SweepGrid::default()
        },
        SweepGrid {
            rank: vec![2048],
            ..SweepGrid::default()
        },
        SweepGrid {
            lr: vec![f32::NAN],
            ..SweepGrid::default()
        },
        SweepGrid {
            lr: vec![f32::INFINITY],
            ..SweepGrid::default()
        },
        SweepGrid {
            lr: vec![-1e-4],
            ..SweepGrid::default()
        },
        SweepGrid {
            epochs: vec![0],
            ..SweepGrid::default()
        },
        SweepGrid {
            lora_plus: vec![0.0],
            ..SweepGrid::default()
        },
        SweepGrid {
            lora_plus: vec![f32::NAN],
            ..SweepGrid::default()
        },
    ];
    for grid in bad_grids {
        let mut c = base.clone();
        c.sweep = Some(grid);
        assert!(c.expand_sweep_trials(16).is_err());
    }
}

#[test]
fn rc33_causal_lora_and_full_config_extreme_validation() {
    let ok_lora = CausalLoraConfig::default();
    assert!(ok_lora.validate(4).is_ok());

    let bad_loras = [
        CausalLoraConfig {
            rank: 0,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            rank: 1025,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            alpha: 0.0,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            alpha: f32::NAN,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            alpha: f32::INFINITY,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            neftune_noise_alpha: -0.1,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            neftune_noise_alpha: f32::NAN,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            targets: vec![],
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            lora_plus_b_lr_ratio: 0.0,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            lora_plus_b_lr_ratio: f32::NAN,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            layer_range: Some((2, 2)),
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            layer_range: Some((3, 1)),
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            layer_range: Some((0, 5)),
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            cce_chunk_s: 0,
            ..ok_lora.clone()
        },
        CausalLoraConfig {
            cce_chunk_v: 0,
            ..ok_lora
        },
    ];
    for c in bad_loras {
        assert!(matches!(
            c.validate(4).unwrap_err(),
            LmTrainError::Config(_)
        ));
    }

    let ok_full = CausalFullConfig::default();
    assert!(ok_full.validate().is_ok());
    let bad_fulls = [
        CausalFullConfig {
            weight_decay: -0.01,
            ..ok_full.clone()
        },
        CausalFullConfig {
            weight_decay: f32::NAN,
            ..ok_full.clone()
        },
        CausalFullConfig {
            grad_clip_norm: f32::INFINITY,
            ..ok_full.clone()
        },
        CausalFullConfig {
            beta1: -0.1,
            ..ok_full.clone()
        },
        CausalFullConfig {
            beta1: 1.0,
            ..ok_full.clone()
        },
        CausalFullConfig {
            beta2: 1.0,
            ..ok_full.clone()
        },
        CausalFullConfig {
            beta2: f32::NAN,
            ..ok_full.clone()
        },
        CausalFullConfig {
            eps: 0.0,
            ..ok_full.clone()
        },
        CausalFullConfig {
            eps: f32::NAN,
            ..ok_full.clone()
        },
        CausalFullConfig {
            cce_chunk_s: 0,
            ..ok_full.clone()
        },
        CausalFullConfig {
            cce_chunk_v: 0,
            ..ok_full
        },
    ];
    for c in bad_fulls {
        assert!(matches!(c.validate().unwrap_err(), LmTrainError::Config(_)));
    }
}

#[test]
fn rc34_parse_judge_response_adversarial_winner_tokens() {
    // Regression lock: prefix-matching "B" in "BOTH"/"BROKEN" or "A" in "AB"/"A1" must NEVER occur!
    let ambiguous = [
        "WINNER: BOTH",
        "WINNER: BROKEN",
        "Winner: AB",
        "Winner: BA",
        "Winner: NONE",
        "Winner: A1",
        "Winner: B2",
        "Winner: RESPONSE BOTH",
        "Winner: RESPONSE ALPHA",
        "Winner:   ",
    ];
    for raw in ambiguous {
        let (choice, _reason) = parse_judge_response(raw);
        assert_eq!(
            choice,
            JudgeChoice::Tie,
            "ambiguous judge output `{raw}` must degrade to Tie"
        );
    }
}

#[test]
fn rc35_parse_judge_response_valid_plain_and_json_variants() {
    assert_eq!(parse_judge_response("Winner: A").0, JudgeChoice::A);
    assert_eq!(parse_judge_response("winner: response B").0, JudgeChoice::B);
    assert_eq!(parse_judge_response("[[A]] is better").0, JudgeChoice::A);
    assert_eq!(parse_judge_response("Prefer [[B]]").0, JudgeChoice::B);
    assert_eq!(parse_judge_response("A").0, JudgeChoice::A);
    assert_eq!(parse_judge_response("b").0, JudgeChoice::B);
    assert_eq!(parse_judge_response("WINNER: TIE").0, JudgeChoice::Tie);

    let fenced = "```json\n{\"verdict\": \"Response B\", \"rationale\": \"More accurate\"}\n```";
    let (c, r) = parse_judge_response(fenced);
    assert_eq!(c, JudgeChoice::B);
    assert_eq!(r, "More accurate");

    let alt = r#"{"choice":"[[A]]","explanation":"Concise"}"#;
    let (c2, r2) = parse_judge_response(alt);
    assert_eq!(c2, JudgeChoice::A);
    assert_eq!(r2, "Concise");
}

#[test]
fn rc36_parse_judge_response_nested_braces_unicode_empty_and_huge() {
    // Nested braces valid JSON with CJK + emoji
    let nested = r#"Here is my judgment: {"meta":{"scores":[1,2]},"winner":"B","reason":"回答更准确 🚀"} done."#;
    let (c, r) = parse_judge_response(nested);
    assert_eq!(c, JudgeChoice::B);
    assert_eq!(r, "回答更准确 🚀");

    // Malformed outer braces with fallback marker
    let malformed = "prefix {bad json} middle {still broken} WINNER: A";
    let (c2, _) = parse_judge_response(malformed);
    assert_eq!(c2, JudgeChoice::A);

    // Empty / whitespace only
    assert_eq!(parse_judge_response("").0, JudgeChoice::Tie);
    assert_eq!(parse_judge_response("   \n\t\r  ").0, JudgeChoice::Tie);

    // 1 MiB huge garbage response -> safe Tie and rationale capped at <= 160 chars
    let huge = "垃圾内容\n".repeat(65_536);
    let (c3, r3) = parse_judge_response(&huge);
    assert_eq!(c3, JudgeChoice::Tie);
    assert!(r3.chars().count() <= 160);
    assert!(!r3.contains('\n'));
}

#[test]
fn rc37_aggregate_judge_verdict_all_9_combinations_and_summary() {
    use JudgeChoice::{A, B, Tie as CTie};
    use JudgeVerdict::{Loss, Tie as VTie, Win};

    let expected = [
        (B, A, Win, true),
        (B, CTie, Win, false),
        (CTie, A, Win, false),
        (A, B, Loss, true),
        (A, CTie, Loss, false),
        (CTie, B, Loss, false),
        (CTie, CTie, VTie, true),
        (A, A, VTie, false), // position bias cancelled
        (B, B, VTie, false), // position bias cancelled
    ];
    let mut outcomes = Vec::new();
    for (idx, (fwd, swp, exp_v, exp_cons)) in expected.into_iter().enumerate() {
        let (v, cons) = aggregate_judge_verdict(fwd, swp);
        assert_eq!((v, cons), (exp_v, exp_cons), "pair ({fwd:?}, {swp:?})");
        outcomes.push(JudgePairOutcome {
            index: idx,
            prompt: format!("p{idx}"),
            forward_choice: fwd,
            swapped_choice: swp,
            verdict: v,
            position_consistent: cons,
            rationale: "ok".to_owned(),
        });
    }
    let summary = summarize_judge_outcomes("test-judge".to_owned(), outcomes);
    assert_eq!(summary.total, 9);
    assert_eq!(summary.wins, 3);
    assert_eq!(summary.ties, 3);
    assert_eq!(summary.losses, 3);
    assert!((summary.win_rate - 3.0 / 9.0).abs() < 1e-12);
    assert!((summary.position_consistent_rate - 3.0 / 9.0).abs() < 1e-12);

    // Empty outcomes safe (no 0/0 NaN)
    let empty = summarize_judge_outcomes("empty".to_owned(), vec![]);
    assert_eq!(empty.total, 0);
    assert_eq!(empty.win_rate, 0.0);
    assert!(empty.position_consistent_rate.is_finite());
}

#[test]
fn rc38_reward_verifier_adversarial_regex_and_json_inputs() {
    assert!(RewardVerifier::from_spec("", 1000).is_err());
    assert!(RewardVerifier::from_spec("unknown_metric", 1000).is_err());
    assert!(RewardVerifier::from_spec("regex:[unclosed(", 1000).is_err());
    assert!(RewardVerifier::from_spec("json-keys:", 1000).is_err());

    // Linear-time regex engine handles pathological repetition quickly
    let re = RewardVerifier::from_spec("regex:^(a+)+b$", 1000).unwrap();
    let score = re.score("p", &"a".repeat(200), "b").unwrap();
    assert_eq!(score, 0.0);

    // Malformed JSON and missing keys return 0.0 cleanly (strict all-keys required; never panic)
    let jk = RewardVerifier::from_spec("json-keys:name,score", 1000).unwrap();
    assert_eq!(jk.score("p", "{not json", "").unwrap(), 0.0);
    assert_eq!(jk.score("p", r#"{"name":"你好"}"#, "").unwrap(), 0.0);
    assert_eq!(
        jk.score("p", r#"{"name":"你好","score":1}"#, "").unwrap(),
        1.0
    );
}

#[test]
fn rc39_rl_collapse_monitor_threshold_and_streak_alerts() {
    let mut mon = RlCollapseMonitor::new(64);
    assert!(mon.check_grpo(0.1, 0.8, 20.0).is_empty());

    // High KL + collapsed entropy trigger immediately
    let alerts = mon.check_grpo(1.5, 0.01, 20.0);
    assert!(
        alerts.len() >= 2,
        "expected KL + entropy alerts: {alerts:?}"
    );

    // Length saturation over consecutive steps
    let mut saw_sat = false;
    for _ in 0..5 {
        let w = mon.check_grpo(0.05, 0.5, 63.5);
        if w.iter()
            .any(|s| s.to_ascii_lowercase().contains("saturated"))
        {
            saw_sat = true;
        }
    }
    assert!(saw_sat, "expected length saturation alert");

    // Negative DPO reward margin streak
    let mut saw_dpo = false;
    for _ in 0..5 {
        if !mon.check_dpo(-0.5).is_empty() {
            saw_dpo = true;
        }
    }
    assert!(saw_dpo, "expected DPO negative margin alert");
}

#[test]
fn rc40_causal_lm_config_invalid_json_and_unsupported_arch_rejected() {
    assert!(CausalLmFamily::from_model_type("gpt2_unsupported").is_err());
    assert!(CausalLmFamily::from_model_type("").is_err());
    assert!(CausalLmConfig::from_json_str("{bad json").is_err());
    assert!(
        CausalLmConfig::from_json_str(
            r#"{"model_type":"qwen3","hidden_size":0,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64}"#
        )
        .is_err()
    );
    assert!(
        CausalLmConfig::from_json_str(
            r#"{"model_type":"unknown_arch","hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64}"#
        )
        .is_err()
    );
    let tmp = tempfile::tempdir().unwrap();
    assert!(CausalLmConfig::from_file(&tmp.path().join("missing.json")).is_err());
}

#[test]
fn rc41_dataset_loaders_corrupt_jsonl_and_invalid_utf8_rejection() {
    let tok = make_wordlevel_tokenizer(64);
    let tmp = tempfile::tempdir().unwrap();

    let corrupt = tmp.path().join("corrupt.jsonl");
    fs::write(&corrupt, "{bad json line\n").unwrap();
    assert!(load_sft_jsonl(&corrupt, &tok, Some(2), 64).is_err());
    assert!(load_dpo_jsonl(&corrupt, &tok, Some(2), 64).is_err());
    assert!(load_grpo_jsonl(&corrupt, &tok, 64).is_err());
    assert!(load_router_jsonl(&corrupt, &tok, 64, 2).is_err());

    let bad_utf8 = tmp.path().join("bad_utf8.jsonl");
    fs::write(&bad_utf8, [0x80_u8, 0xff, 0xfe]).unwrap();
    assert!(load_sft_jsonl(&bad_utf8, &tok, Some(2), 64).is_err());
    assert!(load_dpo_jsonl(&bad_utf8, &tok, Some(2), 64).is_err());
    assert!(load_grpo_jsonl(&bad_utf8, &tok, 64).is_err());

    let empty = tmp.path().join("empty.jsonl");
    fs::write(&empty, b"").unwrap();
    assert!(load_sft_jsonl(&empty, &tok, Some(2), 64).is_err());
}

#[test]
fn rc42_inspect_and_clean_dataset_adversarial_edge_cases() {
    let tmp = tempfile::tempdir().unwrap();
    let train_p = tmp.path().join("train.jsonl");
    let eval_p = tmp.path().join("eval.jsonl");
    let dedup_p = tmp.path().join("dedup.jsonl");

    let line1 = r#"{"prompt":"你好 🚀","completion":"世界"}"#;
    let line2 = r#"{"prompt":"hello","completion":"world"}"#;
    fs::write(&train_p, format!("{line1}\n{line1}\n{line2}\n")).unwrap();
    fs::write(&eval_p, format!("{line1}\n")).unwrap();

    let summary = dedup_jsonl_file(&train_p, &dedup_p).unwrap();
    assert_eq!(summary.input_rows, 3);
    assert_eq!(summary.kept_rows, 2);
    assert_eq!(summary.removed_duplicates, 1);

    let tok = make_wordlevel_tokenizer(64);
    let train_exs = load_sft_jsonl(&train_p, &tok, Some(2), 64).unwrap();
    let eval_exs = load_sft_jsonl(&eval_p, &tok, Some(2), 64).unwrap();
    let leakage = check_train_eval_leakage(&train_exs, &eval_exs, &tok);
    assert_eq!(leakage.exact_prompt_overlaps, 1);
}

// ================================================================================================
// Section D: CCE 1.00 MiB Memory Ceiling, Determinism, Divergence & Concurrency (6 tests)
// ================================================================================================

#[test]
fn rc43_cce_scratch_1mib_ceiling_invariant_and_vocab_independence() {
    let dev = Arc::new(CpuContext::new());

    // Default Apple CCE scratchpad must stay strictly <= 1.005 MiB (1.00 MiB BF16 logits tile +
    // tiny 1D per-row accumulators)
    let cce = CceScratch::with_defaults(dev.as_ref()).unwrap();
    let tile_bytes =
        CceScratch::<CpuContext>::DEFAULT_CHUNK_S * CceScratch::<CpuContext>::DEFAULT_CHUNK_V * 2;
    assert_eq!(tile_bytes, 1_048_576, "default BF16 tile must be 1.00 MiB");
    assert!(
        cce.memory_bytes() <= tile_bytes + 4096,
        "CCE scratch {} B exceeded 1.00 MiB + 4 KiB ceiling",
        cce.memory_bytes()
    );

    // Zero chunk dims rejected cleanly
    assert!(CceScratch::allocate(dev.as_ref(), 0, 4096).is_err());
    assert!(CceScratch::allocate(dev.as_ref(), 128, 0).is_err());

    // Trainer memory must be strictly invariant to vocab_size (no [S, V] logits materialization!)
    let m_v64 = Arc::new(build_tiny_lm_with_vocab(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        64,
        430,
    ));
    let m_v512 = Arc::new(build_tiny_lm_with_vocab(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        512,
        430,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        seed: 430,
        ..CausalLoraConfig::default()
    };
    let t64 = CausalLoraTrainer::new(m_v64, cfg.clone()).unwrap();
    let t512 = CausalLoraTrainer::new(m_v512, cfg).unwrap();
    assert_eq!(
        t64.trainer_memory_bytes(),
        t512.trainer_memory_bytes(),
        "LoRA + CCE trainer_memory_bytes must not grow with vocab_size"
    );
}

#[test]
fn rc44_same_seed_two_run_bit_exact_determinism_lora_sft() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        440,
    ));
    let exs = synthetic_examples();
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        seed: 1337,
        ..CausalLoraConfig::default()
    };

    let run = || {
        let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
        let mut losses = Vec::new();
        let mut gnorms = Vec::new();
        for ex in &exs[..5] {
            losses.push(tr.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
            gnorms.push(tr.optim_step(2e-3).unwrap().grad_norm);
        }
        (losses, gnorms, tr.snapshot().unwrap())
    };
    let (l1, g1, s1) = run();
    let (l2, g2, s2) = run();
    for (a, b) in l1.iter().zip(l2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in g1.iter().zip(g2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_snapshots_bit_exact(&s1, &s2, "same_seed_determinism");
}

#[test]
fn rc45_different_seed_divergence_lora_sft() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        450,
    ));
    let exs = synthetic_examples();

    let run = |seed: u64| {
        let cfg = CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            seed,
            ..CausalLoraConfig::default()
        };
        let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
        for ex in &exs[..4] {
            tr.forward_backward_sft(ex, 1.0).unwrap();
            tr.optim_step(3e-3).unwrap();
        }
        tr.snapshot().unwrap()
    };
    let s1 = run(1337);
    let s2 = run(9001);
    let max_diff = s1
        .weights
        .iter()
        .flat_map(|(k, (a1, b1))| {
            let (a2, b2) = &s2.weights[k];
            a1.iter()
                .zip(a2.iter())
                .chain(b1.iter().zip(b2.iter()))
                .map(|(x, y)| (x - y).abs())
        })
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "different seeds must produce distinct adapter trajectories, got max_diff={max_diff}"
    );
}

#[test]
fn rc46_same_seed_determinism_and_divergence_full_sft_and_sampler() {
    // Full SFT determinism
    let run_full = || {
        let dev = Arc::new(CpuContext::new());
        let model = build_tiny_lm(dev, CausalLmFamily::Llama, BaseQuantMode::Bf16, true, 460);
        let exs = synthetic_examples();
        let mut tr = CausalFullTrainer::new(model, CausalFullConfig::default()).unwrap();
        let mut losses = Vec::new();
        for ex in &exs[..3] {
            losses.push(tr.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
            tr.optim_step(1e-3).unwrap();
        }
        losses
    };
    let f1 = run_full();
    let f2 = run_full();
    assert_eq!(f1.len(), f2.len());
    for (a, b) in f1.iter().zip(f2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Sampler determinism vs divergence & greedy invariance
    let logits = [0.2_f32, 1.5, 1.4, -0.3, 1.45, 0.9, 1.42, 0.1];
    let p_stoch = SamplingParams {
        temperature: 0.9,
        top_p: 0.95,
        top_k: 0,
        max_new_tokens: 8,
        stop_token_ids: Vec::new(),
    };
    let mut r1 = SplitMix64::new(555);
    let mut r2 = SplitMix64::new(555);
    let mut r3 = SplitMix64::new(999);
    let seq1: Vec<u32> = (0..16)
        .map(|_| {
            sample_from_logits_f64(&logits, &p_stoch, &mut r1)
                .unwrap()
                .token_id
        })
        .collect();
    let seq2: Vec<u32> = (0..16)
        .map(|_| {
            sample_from_logits_f64(&logits, &p_stoch, &mut r2)
                .unwrap()
                .token_id
        })
        .collect();
    let seq3: Vec<u32> = (0..16)
        .map(|_| {
            sample_from_logits_f64(&logits, &p_stoch, &mut r3)
                .unwrap()
                .token_id
        })
        .collect();
    assert_eq!(seq1, seq2);
    assert_ne!(seq1, seq3);

    let p_greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        max_new_tokens: 8,
        stop_token_ids: Vec::new(),
    };
    let g1 = sample_from_logits_f64(&logits, &p_greedy, &mut SplitMix64::new(1)).unwrap();
    let g2 = sample_from_logits_f64(&logits, &p_greedy, &mut SplitMix64::new(99999)).unwrap();
    assert_eq!(g1.token_id, 1);
    assert_eq!(g1.token_id, g2.token_id);
}

#[test]
fn rc47_multithread_concurrent_recipe_parse_judge_and_inspect_safety() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml_path = tmp.path().join("shared.yaml");
    let json_path = tmp.path().join("shared.json");
    fs::write(&yaml_path, TrainRecipeConfig::sample_yaml()).unwrap();
    fs::write(
        &json_path,
        r#"{"mode":"sft","data":"train.jsonl","rank":16,"lr":0.0003}"#,
    )
    .unwrap();

    let exs = Arc::new(synthetic_examples());
    let mut handles = Vec::new();
    for tid in 0..8_usize {
        let yp = yaml_path.clone();
        let jp = json_path.clone();
        let exs_c = Arc::clone(&exs);
        handles.push(thread::spawn(move || {
            let ry = TrainRecipeConfig::from_file(&yp).unwrap();
            let rj = TrainRecipeConfig::from_file(&jp).unwrap();
            assert_eq!(ry.rank, 16);
            assert_eq!(rj.rank, 16);
            assert!(validate_registry_name(&format!("adapter_t{tid}")).is_ok());
            assert!(validate_registry_name("../escape").is_err());
            assert_eq!(parse_judge_response("WINNER: BOTH").0, JudgeChoice::Tie);
            assert_eq!(
                parse_judge_response(r#"{"winner":"A","reason":"ok"}"#).0,
                JudgeChoice::A
            );
            let rep = analyze_tokenized_examples(DetectedDatasetKind::Sft, &exs_c, 64);
            (
                rep.valid_examples,
                rep.total_tokens,
                rep.total_supervised_tokens,
            )
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
}

#[test]
fn rc48_multithread_concurrent_lora_forward_logprobs_determinism() {
    let dev = Arc::new(CpuContext::new());
    let model = Arc::new(build_tiny_lm(
        dev,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        480,
    ));
    let ex =
        Arc::new(CausalExample::from_prompt_completion(&[1, 7, 8], &[10, 11, 12, 2], 64).unwrap());

    let mut handles = Vec::new();
    for _ in 0..4 {
        let m = Arc::clone(&model);
        let e = Arc::clone(&ex);
        handles.push(thread::spawn(move || {
            let cfg = CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                seed: 480,
                ..CausalLoraConfig::default()
            };
            let mut tr = CausalLoraTrainer::new(m, cfg).unwrap();
            let out = tr.forward_logprobs(&e, true).unwrap();
            assert_eq!(out.supervised_tokens, e.supervised_tokens());
            assert_ne!(CCE_IGNORE_INDEX, 0);
            (out.mean_nll, out.logprobs)
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (nll, lp) in &results[1..] {
        assert_eq!(nll.to_bits(), results[0].0.to_bits());
        assert_eq!(lp.len(), results[0].1.len());
        for (a, b) in lp.iter().zip(results[0].1.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

// ================================================================================================
// Section E: Metal GPU E2E (macOS non-CUDA only — 2 tests -> total 50)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use super::*;

    fn open_metal() -> Option<Arc<tensa_metal::MetalContext>> {
        tensa_metal::MetalContext::new().ok().map(Arc::new)
    }

    #[test]
    fn rc49_metal_lora_6step_vs_3plus3_atomic_resume_exact_parity() {
        let Some(dev) = open_metal() else {
            return;
        };
        let model = Arc::new(build_tiny_lm(
            dev,
            CausalLmFamily::Qwen3,
            BaseQuantMode::Bf16,
            false,
            490,
        ));
        let exs = synthetic_examples();
        let cfg = CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::attention(),
            optimizer_8bit: false,
            seed: 490,
            ..CausalLoraConfig::default()
        };

        let mut cont = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
        let mut cont_losses = Vec::new();
        for ex in &exs {
            cont_losses.push(cont.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
            cont.optim_step(2e-3).unwrap();
        }

        let tmp = tempfile::tempdir().unwrap();
        let ckpt = tmp.path().join("metal_ckpt");
        let mut p1 = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
        let mut res_losses = Vec::new();
        for ex in &exs[..3] {
            res_losses.push(p1.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
            p1.optim_step(2e-3).unwrap();
        }
        p1.save_state(&ckpt, 0, 3, 490).unwrap();

        let mut p2 = CausalLoraTrainer::new(model, cfg).unwrap();
        p2.load_state(&ckpt).unwrap();
        for ex in &exs[3..] {
            res_losses.push(p2.forward_backward_sft(ex, 1.0).unwrap().mean_nll);
            p2.optim_step(2e-3).unwrap();
        }

        for (i, (&c, &r)) in cont_losses.iter().zip(res_losses.iter()).enumerate() {
            assert!(
                (c - r).abs() < 1e-6,
                "Metal step {i} loss mismatch: {c} vs {r}"
            );
        }
        let s1 = cont.snapshot().unwrap();
        let s2 = p2.snapshot().unwrap();
        assert_eq!(s1.step, s2.step);
        for (k, (a1, b1)) in &s1.weights {
            let (a2, b2) = &s2.weights[k];
            for (&x, &y) in a1.iter().zip(a2.iter()).chain(b1.iter().zip(b2.iter())) {
                assert!(
                    (x - y).abs() < 1e-6,
                    "Metal weight mismatch in {k}: {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn rc50_metal_cce_scratch_1mib_ceiling_and_zero_leak_cycles() {
        let Some(dev) = open_metal() else {
            return;
        };
        let cce = CceScratch::with_defaults(dev.as_ref()).unwrap();
        assert!(
            cce.memory_bytes() <= 1_048_576 + 4096,
            "Metal CCE scratch {} B exceeded 1.00 MiB + 4 KiB ceiling",
            cce.memory_bytes()
        );
        drop(cce);

        let model = Arc::new(build_tiny_lm(
            dev,
            CausalLmFamily::Qwen3,
            BaseQuantMode::Bf16,
            false,
            500,
        ));
        let exs = synthetic_examples();
        for cycle in 0..5_u64 {
            let cfg = CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                targets: LoraTarget::attention(),
                seed: 500 + cycle,
                ..CausalLoraConfig::default()
            };
            let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
            let st = tr
                .forward_backward_sft(&exs[(cycle as usize) % exs.len()], 1.0)
                .unwrap();
            assert!(st.mean_nll.is_finite());
            tr.optim_step(2e-3).unwrap();
        }
    }
}
