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
        BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
            let bits = if matches!(quant, BaseQuantMode::Q4 { .. }) {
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
