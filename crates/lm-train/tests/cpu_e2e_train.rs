//! End-to-end Causal LM training test running entirely on [`tensa_cpu::CpuContext`] with zero
//! GPU requirement (`clade:DES-497`).
//!
//! Verifies that a synthetic 2-layer Qwen3 Causal LM trains smoothly on CPU across:
//! 1. Full-sequence BF16 LoRA SFT with Apple CCE (`forward_backward_sft` + `optim_step`),
//! 2. Zero-materialization Q4 QLoRA + 8-bit quantized AdamW convergence, and
//! 3. Zero-copy DPO preference margin optimization.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, QuantWeight};
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    BaseQuantMode, CausalDecoderLayer, CausalExample, CausalLmConfig, CausalLmFamily,
    CausalLmModel, CausalLoraConfig, CausalLoraTrainer, ChatTemplate, DpoExample, LinearWeight,
    LoraTarget, SplitMix64, dpo_step_batch,
};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

fn rvec(rng: &mut SplitMix64, n: usize, bound: f64) -> Vec<f64> {
    (0..n)
        .map(|_| (rng.next_f64() * 2.0 - 1.0) * bound)
        .collect()
}

fn bf16_buf<B: Backend>(dev: &B, vals: &[f64]) -> B::Buffer {
    let data: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    dev.device_buffer_from_slice(&data).expect("upload bf16")
}

fn linear_w<B: Backend>(
    dev: &B,
    vals: &[f64],
    out_dim: usize,
    in_dim: usize,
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
                QuantWeight::from_bf16_bytes(dev, &bytes, out_dim, in_dim, bits, group_size)
                    .expect("quantize synthetic weight"),
            )
        }
    }
}

fn build_synthetic_qwen3_cpu(
    dev: &Arc<CpuContext>,
    quant: BaseQuantMode,
    seed: u64,
) -> Arc<CausalLmModel<CpuContext>> {
    let ops = dev.load_train_ops().expect("load CPU train ops");
    let cfg = CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        vocab_size: 96,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 256,
        tie_word_embeddings: false,
        attention_bias: false,
        has_qk_norm: true,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };

    let mut rng = SplitMix64::new(seed);
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let hd = cfg.head_dim;

    let embed_tokens = bf16_buf(dev.as_ref(), &rvec(&mut rng, cfg.vocab_size * d, 0.25));
    let final_norm = bf16_buf(dev.as_ref(), &vec![1.0_f64; d]);
    let lm_head = Some(bf16_buf(
        dev.as_ref(),
        &rvec(&mut rng, cfg.vocab_size * d, 0.2),
    ));

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        layers.push(CausalDecoderLayer {
            input_layernorm: bf16_buf(dev.as_ref(), &vec![1.0_f64; d]),
            q_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, q_dim * d, 0.15),
                q_dim,
                d,
                quant,
            ),
            q_bias: None,
            q_norm: Some(bf16_buf(dev.as_ref(), &vec![1.0_f64; hd])),
            k_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, kv_dim * d, 0.15),
                kv_dim,
                d,
                quant,
            ),
            k_bias: None,
            k_norm: Some(bf16_buf(dev.as_ref(), &vec![1.0_f64; hd])),
            v_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, kv_dim * d, 0.15),
                kv_dim,
                d,
                quant,
            ),
            v_bias: None,
            o_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * q_dim, 0.15),
                d,
                q_dim,
                quant,
            ),
            post_attention_subnorm: None,
            post_attention_layernorm: bf16_buf(dev.as_ref(), &vec![1.0_f64; d]),
            gate_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, inter * d, 0.15),
                inter,
                d,
                quant,
            ),
            up_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, inter * d, 0.15),
                inter,
                d,
                quant,
            ),
            down_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * inter, 0.15),
                d,
                inter,
                quant,
            ),
            post_feedforward_layernorm: None,
        });
    }

    let vocab = (0..cfg.vocab_size as u32)
        .map(|i| (format!("tok{i}"), i))
        .collect();
    let wl = WordLevel::builder()
        .vocab(vocab)
        .unk_token("tok0".to_owned())
        .build()
        .expect("build wordlevel");
    let tokenizer = Tokenizer::new(wl);

    Arc::new(CausalLmModel {
        dev: Arc::clone(dev),
        ops,
        is_cuda: false,
        dummy_bias: dev
            .alloc_zeroed_buffer(64, tensa_core::Placement::Device)
            .expect("dummy bias"),
        config: cfg,
        tokenizer,
        chat_template: ChatTemplate::default(),
        source_dir: None,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
    })
}

#[test]
fn test_should_converge_bf16_sft_and_q4_qlora_8bit_adamw_on_cpu() {
    let dev = Arc::new(CpuContext::open().unwrap());
    let example = CausalExample {
        input_ids: vec![1, 5, 12, 23, 34, 45, 56, 67],
        targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 23, 34, 45, 56, 67, 2],
    };

    // 1. BF16 LoRA SFT convergence
    let model = build_synthetic_qwen3_cpu(&dev, BaseQuantMode::Bf16, 42);
    let lora_cfg = CausalLoraConfig {
        rank: 8,
        alpha: 16.0,
        targets: LoraTarget::all(),
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        ..CausalLoraConfig::default()
    };
    let mut trainer = CausalLoraTrainer::new(model, lora_cfg).unwrap();
    let mut losses = Vec::new();
    for _ in 0..8 {
        let stats = trainer.forward_backward_sft(&example, 1.0).unwrap();
        losses.push(stats.mean_nll);
        let opt = trainer.optim_step(2e-2).unwrap();
        assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
    }
    assert!(
        losses[7] < losses[0] * 0.45,
        "BF16 CPU SFT failed to converge: {losses:?}"
    );

    // 2. Q4 QLoRA + 8-bit AdamW convergence
    let q_model = build_synthetic_qwen3_cpu(&dev, BaseQuantMode::Q4 { group_size: 32 }, 99);
    let q_cfg = CausalLoraConfig {
        rank: 8,
        alpha: 16.0,
        targets: LoraTarget::all(),
        optimizer_8bit: true,
        lora_plus_b_lr_ratio: 4.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        ..CausalLoraConfig::default()
    };
    let mut q_trainer = CausalLoraTrainer::new(q_model, q_cfg).unwrap();
    let mut q_losses = Vec::new();
    for _ in 0..8 {
        let stats = q_trainer.forward_backward_sft(&example, 1.0).unwrap();
        q_losses.push(stats.mean_nll);
        q_trainer.optim_step(2e-2).unwrap();
    }
    assert!(
        q_losses[7] < q_losses[0] * 0.5,
        "Q4 QLoRA 8-bit AdamW CPU SFT failed to converge: {q_losses:?}"
    );

    // 3. Zero-copy DPO on CPU
    let dpo_ex = DpoExample {
        chosen: CausalExample {
            input_ids: vec![1, 7, 11, 22, 33, 44],
            targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 22, 33, 44, 2],
        },
        rejected: CausalExample {
            input_ids: vec![1, 7, 11, 80, 81, 82],
            targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 80, 81, 82, 2],
        },
    };
    let mut margins = Vec::new();
    for _ in 0..6 {
        let stats = dpo_step_batch(&mut q_trainer, &[&dpo_ex], 0.1, 1e-2).unwrap();
        margins.push(stats.mean_margin);
    }
    assert!(
        margins[5] > margins[0] + 0.5,
        "CPU DPO margin failed to rise: {margins:?}"
    );
}

#[test]
fn test_wave1_prefix_sharing_group_rollout_parity_and_dapo_dynamic_sampling() {
    use tensa_lm_train::{
        CausalSampler, GenerativeGrpoConfig, GenerativeGrpoTrainer, PolicyLossKind, SamplingParams,
        SplitMix64,
    };

    let dev = Arc::new(CpuContext::open().expect("open CPU backend"));
    let model = build_synthetic_qwen3_cpu(&dev, BaseQuantMode::Bf16, 123);
    let mut trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::all(),
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .expect("trainer");

    // 1. Prefix-sharing `generate_rollout_group` MUST match `G` independent `generate_rollout`
    // calls bit-for-bit across tokens, logprobs, and entropies (zero stale KV leakage).
    let mut sampler_group = CausalSampler::allocate(dev.as_ref(), model.config(), 32).unwrap();
    let mut sampler_indep = CausalSampler::allocate(dev.as_ref(), model.config(), 32).unwrap();
    let prompt = [1_u32, 5, 9, 13, 17];
    let params = SamplingParams {
        max_new_tokens: 6,
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: vec![2],
    };
    let mut rng_group = SplitMix64::new(777);
    let mut rng_indep = SplitMix64::new(777);

    let grouped = sampler_group
        .generate_rollout_group(&mut trainer, &prompt, 4, &params, true, &mut rng_group)
        .expect("group rollout");
    assert_eq!(grouped.len(), 4);
    for (g_idx, got) in grouped.iter().enumerate() {
        let expected = sampler_indep
            .generate_rollout(&mut trainer, &prompt, &params, true, &mut rng_indep)
            .expect("independent rollout");
        assert_eq!(
            got.completion_ids, expected.completion_ids,
            "rollout {g_idx} tokens diverged between prefix-sharing and independent prefill"
        );
        assert_eq!(got.finished_eos, expected.finished_eos);
        for (t, (&a, &b)) in got
            .sampling_logprobs
            .iter()
            .zip(&expected.sampling_logprobs)
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-6,
                "rollout {g_idx} step {t} logprob mismatch: {a} vs {b}"
            );
        }
    }
    // Boundary rejection: group_size == 0 must error cleanly.
    assert!(
        sampler_group
            .generate_rollout_group(&mut trainer, &prompt, 0, &params, true, &mut rng_group)
            .is_err()
    );

    // 2. DAPO dynamic_sampling: all-tied rewards MUST skip all groups and leave step unchanged!
    let mut dapo_cfg = GenerativeGrpoConfig::dapo_default(4);
    dapo_cfg.group_size = 3;
    dapo_cfg.policy_loss = PolicyLossKind::Gspo;
    let mut grpo = GenerativeGrpoTrainer::new(trainer, dapo_cfg).expect("grpo trainer");
    let step_before = grpo.trainer().step();
    let st_skip = grpo
        .step_batch(&[&prompt[..], &[1, 3, 7]], 1e-3, |_pi, _comp| 1.0)
        .expect("all-zero-variance step");
    assert_eq!(st_skip.skipped_zero_variance_groups, 2);
    assert_eq!(grpo.trainer().step(), step_before);
    assert_eq!(st_skip.mean_loss, 0.0);

    // 3. Partial skip + active GSPO/CISPO update advances step by exactly 1.
    let mut call_idx = 0_usize;
    let st_active = grpo
        .step_batch(&[&prompt[..], &[1, 3, 7]], 1e-3, |pi, _comp| {
            call_idx += 1;
            if pi == 0 || call_idx.is_multiple_of(2) {
                1.0 // group 0 tied -> skipped; group 1 alternates 1.0 / 0.0
            } else {
                0.0
            }
        })
        .expect("partial-skip active step");
    assert_eq!(st_active.skipped_zero_variance_groups, 1);
    assert_eq!(grpo.trainer().step(), step_before + 1);
    assert!(st_active.mean_loss.is_finite());
}

#[test]
fn test_wave3_preflight_probe_with_lr_finder_restores_exact_weights() {
    use tensa_lm_train::{PreFlightProbeConfig, run_preflight_probe};

    let dev = Arc::new(CpuContext::open().expect("open CPU backend"));
    let model = build_synthetic_qwen3_cpu(&dev, BaseQuantMode::Bf16, 321);
    let mut trainer = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::all(),
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .expect("trainer");

    let examples = vec![
        CausalExample {
            input_ids: vec![1, 5, 9, 13, 17, 21],
            targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 13, 17, 21, 2],
        },
        CausalExample {
            input_ids: vec![1, 6, 10, 14, 18, 22],
            targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 14, 18, 22, 2],
        },
    ];

    let snap_before = trainer.snapshot().expect("snapshot before");
    let opt_before = trainer
        .snapshot_optimizer_state()
        .expect("opt snapshot before");
    let report = run_preflight_probe(
        &mut trainer,
        &examples,
        &PreFlightProbeConfig {
            initial_micro_batch: 2,
            probe_steps: 2,
            run_lr_finder: true,
            lr_start: 1.0e-5,
            lr_end: 1.0e-2,
            lr_steps: 4,
            total_dataset_tokens: 1200,
        },
    )
    .expect("preflight probe");

    assert_eq!(report.recommended_micro_batch, 2);
    assert!(report.initial_loss.is_finite() && report.initial_loss > 0.0);
    assert!(report.measured_tok_per_sec > 0.0);
    assert!(report.estimated_epoch_secs > 0.0);
    assert!(!report.lr_curve.is_empty());
    assert!(report.recommended_lr.is_some());

    // Exact weight, step, AND AdamW moment preservation after probe + LR finder.
    let snap_after = trainer.snapshot().expect("snapshot after");
    let opt_after = trainer
        .snapshot_optimizer_state()
        .expect("opt snapshot after");
    assert_eq!(snap_before.step, snap_after.step);
    assert_eq!(snap_before.weights.len(), snap_after.weights.len());
    for ((n1, v1), (n2, v2)) in snap_before.weights.iter().zip(&snap_after.weights) {
        assert_eq!(n1, n2);
        assert_eq!(v1, v2, "probe leaked weight change in `{n1}`");
    }
    assert_eq!(opt_before, opt_after, "probe leaked AdamW moment drift");
}

#[test]
fn test_wave4_mxfp8_and_nvfp4_full_training_converges_on_cpu() {
    use tensa_lm_train::{BlockPrecisionMode, CausalFullConfig, CausalFullTrainer};

    let dev = Arc::new(CpuContext::open().expect("open CPU backend"));
    let example = CausalExample {
        input_ids: vec![1, 7, 11, 22, 33, 44],
        targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 22, 33, 44, 2],
    };

    for (mode, stochastic) in [
        (BlockPrecisionMode::MxFp8, false),
        (BlockPrecisionMode::NvFp4, true),
    ] {
        let model = Arc::try_unwrap(build_synthetic_qwen3_cpu(&dev, BaseQuantMode::Bf16, 404))
            .expect("unique arc");
        let cfg = CausalFullConfig {
            precision_mode: mode,
            stochastic_rounding: stochastic,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalFullConfig::default()
        };
        let mut trainer = CausalFullTrainer::new(model, cfg).expect("full trainer");
        let mut losses = Vec::new();
        for _ in 0..8 {
            let bq = trainer
                .apply_block_precision_weights()
                .expect("apply block precision");
            assert!(
                bq.tensors_quantized > 0,
                "expected 2D linear layers to be quantized under {mode:?}"
            );
            assert!(
                bq.tensors_skipped > 0,
                "expected 1D norms/embeddings to be preserved in BF16 under {mode:?}"
            );
            trainer.zero_grad().expect("zero grad");
            let st = trainer
                .forward_backward_sft_batch(&[&example], 1.0)
                .expect("fwd bwd");
            losses.push(st[0].mean_nll);
            let opt = trainer.optim_step(2e-2).expect("optim step");
            assert!(opt.grad_norm.is_finite());
        }
        assert!(
            losses[7] < losses[0] * 0.6,
            "{mode:?} full training failed to converge: {losses:?}"
        );
    }
}

#[test]
fn test_des569_lora_zero_sync_optim_matches_sync_optim_and_step_graphs() {
    let dev = Arc::new(CpuContext::open().expect("open CPU backend"));
    let example = CausalExample {
        input_ids: vec![1, 5, 9, 13, 17, 21, 25, 29],
        targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 9, 13, 17, 21, 25, 2],
    };

    for (optimizer_8bit, grad_clip_norm, tol) in [
        (false, 0.0_f32, 1e-5_f32),
        (true, 0.0_f32, 1e-5_f32),
        (false, 1.0_f32, 5e-4_f32),
        (true, 1.0_f32, 2e-3_f32),
    ] {
        let model_a = build_synthetic_qwen3_cpu(&dev, BaseQuantMode::Bf16, 707);
        let model_b = build_synthetic_qwen3_cpu(&dev, BaseQuantMode::Bf16, 707);
        let cfg = CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::all(),
            weight_decay: 0.01,
            lora_plus_b_lr_ratio: 4.0,
            grad_clip_norm,
            optimizer_8bit,
            seed: 99,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        };
        let mut sync_tr = CausalLoraTrainer::new(model_a, cfg.clone()).expect("sync trainer");
        let mut zsync_tr = CausalLoraTrainer::new(model_b, cfg).expect("zero-sync trainer");

        let inv_sup = 1.0 / (example.supervised_tokens() as f32);
        sync_tr.zero_grad().expect("zero grad");
        zsync_tr.zero_grad().expect("zero grad");
        for _ in 0..4 {
            let _ = sync_tr
                .forward_backward_sft_batch(&[&example], inv_sup)
                .expect("sync fwd bwd");
            let _ = sync_tr.optim_step(5e-3).expect("sync optim");

            zsync_tr
                .forward_backward_sft_batch_zero_sync(&[&example], inv_sup)
                .expect("zsync fwd bwd");
            let _ = zsync_tr
                .optim_step_zero_sync_auto(5e-3)
                .expect("zsync optim");
        }
        assert_eq!(sync_tr.step(), 4);
        assert_eq!(zsync_tr.step(), 4);
        assert!(!zsync_tr.step_graph_stats().enabled);

        let snap_a = sync_tr.snapshot().expect("snap sync");
        let snap_b = zsync_tr.snapshot().expect("snap zsync");
        assert_eq!(snap_a.weights.len(), snap_b.weights.len());
        let mut max_diff = 0.0_f32;
        for ((ka, (aa, ba)), (kb, (ab, bb))) in snap_a.weights.iter().zip(&snap_b.weights) {
            assert_eq!(ka, kb);
            for (&x, &y) in aa.iter().chain(ba.iter()).zip(ab.iter().chain(bb.iter())) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        assert!(
            max_diff < tol,
            "LoRA zero-sync optim diverged from sync optim (optimizer_8bit={optimizer_8bit}, \
             clip={grad_clip_norm}): max_diff={max_diff} >= tol={tol}"
        );
    }
}
