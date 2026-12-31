//! Unit tests for [`super::CausalSampler`] and [`super::sample_from_logits_f64`].
#![forbid(unsafe_code)]

use super::*;

#[test]
fn test_should_compute_exact_greedy_and_filtered_sampling_logprobs_and_entropy() {
    let logits = vec![1.0_f32, 3.0, 2.0, -1.0];
    let mut rng = SplitMix64::new(7);

    let greedy = sample_from_logits_f64(
        &logits,
        &SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        &mut rng,
    )
    .expect("greedy");
    assert_eq!(greedy.token_id, 1);
    let sum: f64 = logits.iter().map(|&z| (f64::from(z) - 3.0).exp()).sum();
    let expected_lp = -sum.ln();
    assert!((f64::from(greedy.logprob) - expected_lp).abs() < 1e-5);
    assert!(greedy.entropy > 0.0);

    // Top-k = 1 must always select argmax with logprob = 0.0 and entropy = 0.0
    let tk1 = sample_from_logits_f64(
        &logits,
        &SamplingParams {
            temperature: 1.0,
            top_k: 1,
            ..SamplingParams::default()
        },
        &mut rng,
    )
    .expect("top_k=1");
    assert_eq!(tk1.token_id, 1);
    assert!(tk1.logprob.abs() < 1e-6);
    assert!(tk1.entropy.abs() < 1e-6);
}

#[test]
#[allow(clippy::expect_used, clippy::cast_possible_truncation)]
fn test_should_grow_lora_scratch_for_long_prompt_rollout() {
    use std::sync::Arc;

    use half::bf16;
    use tensa_cpu::CpuContext;
    use tensa_ops::TrainBackend;
    use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

    use crate::{
        config::CausalLmFamily,
        lora::CausalLoraConfig,
        model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
        template::ChatTemplate,
    };

    let dev = Arc::new(CpuContext::new());
    let ops = dev.load_train_ops().expect("load CPU train ops");
    let cfg = CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 8,
        vocab_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 512,
        tie_word_embeddings: false,
        attention_bias: false,
        has_qk_norm: false,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };
    let mut rng = SplitMix64::new(101);
    let mk_bf16 = |n: usize, scale: f64, r: &mut SplitMix64| {
        let vals: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(((r.next_f64() * 2.0 - 1.0) * scale) as f32))
            .collect();
        dev.device_buffer_from_slice(&vals).expect("bf16 buf")
    };
    let mk_ones = |n: usize| {
        let vals = vec![bf16::from_f32(1.0); n];
        dev.device_buffer_from_slice(&vals).expect("ones buf")
    };
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let layer = CausalDecoderLayer {
        input_layernorm: mk_ones(d),
        q_proj: LinearWeight::Bf16(mk_bf16(q_dim * d, 0.15, &mut rng)),
        q_bias: None,
        q_norm: None,
        k_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.15, &mut rng)),
        k_bias: None,
        k_norm: None,
        v_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.15, &mut rng)),
        v_bias: None,
        o_proj: LinearWeight::Bf16(mk_bf16(d * q_dim, 0.15, &mut rng)),
        post_attention_subnorm: None,
        post_attention_layernorm: mk_ones(d),
        gate_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.15, &mut rng)),
        up_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.15, &mut rng)),
        down_proj: LinearWeight::Bf16(mk_bf16(d * inter, 0.15, &mut rng)),
        post_feedforward_layernorm: None,
    };
    let model = Arc::new(CausalLmModel {
        dev: Arc::clone(&dev),
        ops,
        is_cuda: false,
        dummy_bias: dev
            .device_buffer_from_slice(&[bf16::ZERO; 4])
            .expect("dummy"),
        embed_tokens: mk_bf16(cfg.vocab_size * d, 0.2, &mut rng),
        layers: vec![layer],
        final_norm: mk_ones(d),
        lm_head: Some(mk_bf16(cfg.vocab_size * d, 0.2, &mut rng)),
        config: cfg,
        tokenizer: Tokenizer::new(WordLevel::default()),
        chat_template: ChatTemplate::fallback_chatml(),
        source_dir: None,
    });

    // Fresh trainer starts with initial scratch `max_seq == 256` (no prior SFT).
    let mut trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            ..CausalLoraConfig::default()
        },
    )
    .expect("trainer");
    assert_eq!(trainer.scratch.max_seq, 256);

    let mut sampler = CausalSampler::allocate(dev.as_ref(), model.config(), 64).expect("smp");
    // Prompt strictly longer than initial `trainer.scratch.max_seq` (300 > 256).
    let long_prompt: Vec<u32> = (0..300).map(|i| (i % 30) as u32 + 1).collect();
    let params = SamplingParams {
        max_new_tokens: 4,
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: Vec::new(),
    };

    // Base-only rollout (apply_lora == false) succeeds without growing trainer.scratch.
    let base_roll = sampler
        .generate_rollout(&mut trainer, &long_prompt, &params, false, &mut rng)
        .expect("base rollout");
    assert_eq!(base_roll.completion_ids.len(), 4);
    assert_eq!(trainer.scratch.max_seq, 256);

    // LoRA rollout (apply_lora == true) grows trainer.scratch and completes cleanly.
    let lora_roll = sampler
        .generate_rollout(&mut trainer, &long_prompt, &params, true, &mut rng)
        .expect("lora rollout");
    assert_eq!(lora_roll.completion_ids.len(), 4);
    assert!(lora_roll.sampling_logprobs.iter().all(|v| v.is_finite()));
    assert!(
        lora_roll
            .entropies
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
    );
    assert!(trainer.scratch.max_seq >= long_prompt.len());

    // Group rollout with a second fresh trainer also grows scratch cleanly.
    let mut trainer2 = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            ..CausalLoraConfig::default()
        },
    )
    .expect("trainer2");
    assert_eq!(trainer2.scratch.max_seq, 256);
    let group = sampler
        .generate_rollout_group(&mut trainer2, &long_prompt, 2, &params, true, &mut rng)
        .expect("lora group rollout");
    assert_eq!(group.len(), 2);
    assert!(group.iter().all(|r| r.completion_ids.len() == 4));
    assert!(trainer2.scratch.max_seq >= long_prompt.len());
}
