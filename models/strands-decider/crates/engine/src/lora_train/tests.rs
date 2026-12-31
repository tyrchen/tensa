#![allow(clippy::expect_used, clippy::disallowed_methods)]

use std::sync::Arc;

use half::bf16;
use serde::Deserialize;
use tensa_core::Backend;
use tensa_ops::ReadoutLossMode;

use super::{
    state::LayerLora,
    test_helpers::{
        bf16_buf, build_synthetic_model, build_synthetic_model_with_quant, cosine_sim,
        dummy_tokenizer, open_test_backend, read_all_lora_grads, rel_l2,
    },
    *,
};
use crate::{
    codes::MAX_CODES,
    config::{
        DecisionConfig, Gemma4DeciderTextConfig, Gemma4RopeParameters, LayerAttentionType,
        RopeParams, StrandsDeciderConfig,
    },
    model::{
        AttnProj, BaseQuantMode, DeciderLayer, LayerPleWeights, LinearWeight, PleWeights,
        StrandsDeciderModel,
    },
};

#[test]
fn test_should_match_zero_shot_at_step_zero_reduce_loss_and_roundtrip_peft() {
    let dev = open_test_backend();
    let model = build_synthetic_model(dev);
    let ex = LoraExample {
        state_ids: vec![3, 17, 29, 41, 7],
        question_ids: vec![12, 55, 19, 8],
        num_options: 7,
        target: 3,
        loss_mode: ReadoutLossMode::CrossEntropy,
    };

    // 1. Zero-shot reference from inference engine
    let zs_probs = model
        .forward_token_ids(
            &ex.state_ids,
            &[ex.question_ids.as_slice()],
            &[ex.num_options],
        )
        .expect("zero-shot forward");

    // 2. Step-0 LoRA trainer (B = 0) must match zero-shot probs identically
    let mut trainer = LoraTrainer::new(
        Arc::clone(&model),
        LoraConfig {
            rank: 8,
            alpha: 16.0,
            ..LoraConfig::default()
        },
    )
    .expect("init trainer");
    let step0 = trainer.forward_example(&ex).expect("step0 eval");
    for (a, b) in step0.probs.iter().zip(&zs_probs[0]) {
        assert!(
            (a - b).abs() < 1e-3,
            "step-0 LoRA prob mismatch vs zero-shot: {a} vs {b}"
        );
    }

    // 3. 6 gradient steps must monotonically reduce loss
    let mut losses = Vec::new();
    for _ in 0..6 {
        let st = trainer.forward_backward(&ex, 1.0).expect("fwd_bwd");
        assert!(st.loss.is_finite());
        losses.push(st.loss);
        let opt = trainer.optim_step(2e-3).expect("optim_step");
        assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
    }
    assert!(
        losses[5] < losses[0] * 0.5,
        "expected substantial loss drop over 6 steps, got {losses:?}"
    );

    // 4. PEFT export + reload roundtrip parity + BLAKE3 tamper detection
    let trained_eval = trainer.forward_example(&ex).expect("trained eval");
    let dir = tempfile::tempdir().expect("tempdir");
    trainer
        .export_peft(dir.path(), "deadbeef")
        .expect("export peft");

    let mut trainer2 = LoraTrainer::new(
        Arc::clone(&model),
        LoraConfig {
            rank: 8,
            alpha: 16.0,
            ..LoraConfig::default()
        },
    )
    .expect("init trainer2");
    trainer2.load_peft(dir.path()).expect("load peft");
    let reloaded_eval = trainer2.forward_example(&ex).expect("reloaded eval");
    for (a, b) in trained_eval
        .raw_logits
        .iter()
        .zip(&reloaded_eval.raw_logits)
    {
        assert!((a - b).abs() < 1e-4, "PEFT reload mismatch: {a} vs {b}");
    }

    // Tamper safetensors -> BLAKE3 check must reject
    let st_path = dir.path().join("adapter_model.safetensors");
    let mut bytes = std::fs::read(&st_path).expect("read st");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    std::fs::write(&st_path, &bytes).expect("write tampered");
    assert!(
        trainer2.load_peft(dir.path()).is_err(),
        "tampered PEFT adapter must fail BLAKE3 verification"
    );
}

#[test]
fn test_should_match_sequential_gradients_with_packed_varlen_microbatch() {
    let dev = open_test_backend();
    let model = build_synthetic_model(dev);
    // 4 variable-length examples with distinct state_len, question_len, and target
    let examples = [
        LoraExample {
            state_ids: vec![3, 17, 29],
            question_ids: vec![12, 55, 19, 8],
            num_options: 7,
            target: 2,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
        LoraExample {
            state_ids: vec![4, 8, 15, 16, 23],
            question_ids: vec![42, 7, 11, 13, 31, 5],
            num_options: 7,
            target: 5,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
        LoraExample {
            state_ids: vec![9, 10, 11, 12],
            question_ids: vec![20, 21, 22, 23, 24],
            num_options: 7,
            target: 0,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
        LoraExample {
            state_ids: vec![1, 2, 3, 4, 5, 6],
            question_ids: vec![30, 31, 32, 33, 34, 35, 36],
            num_options: 7,
            target: 6,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
    ];
    let ex_refs: Vec<&LoraExample> = examples.iter().collect();
    let weights = [0.25_f32; 4];

    for ckpt_thresh in [1024_usize, 0_usize] {
        let mut trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                checkpoint_threshold_seq: ckpt_thresh,
                ..LoraConfig::default()
            },
        )
        .expect("init trainer");
        // Take 1 step first so LoRA B != 0 (tests BOTH dA, dB, and dx_lora paths!)
        trainer.forward_backward(&examples[0], 1.0).expect("seed");
        trainer.optim_step(1e-2).expect("seed step");

        // 1. Packed forward_batch vs sequential forward_example
        let seq_evals: Vec<LoraEvalOutput> = examples
            .iter()
            .map(|e| trainer.forward_example(e).expect("seq eval"))
            .collect();
        let batch_evals = trainer.forward_batch(&ex_refs).expect("batch eval");
        for (bi, (s, b)) in seq_evals.iter().zip(&batch_evals).enumerate() {
            let s_f64: Vec<f64> = s.raw_logits.iter().map(|&v| f64::from(v)).collect();
            let err = rel_l2(&b.raw_logits, &s_f64);
            let cos = cosine_sim(&b.raw_logits, &s_f64);
            assert!(
                err < 1e-2 && cos > 0.9999,
                "[ckpt={ckpt_thresh}] forward_batch[{bi}] logit drift vs seq: rel_l2={err:.6}, \
                 cos={cos:.6}"
            );
        }

        // 2. Sequential B=1 gradient accumulation vs packed B=4 forward_backward_batch
        trainer.zero_grad().expect("zero seq");
        let mut seq_losses = Vec::new();
        for (ex, &w) in examples.iter().zip(&weights) {
            seq_losses.push(trainer.forward_backward(ex, w).expect("seq fb").loss);
        }
        let seq_grads = read_all_lora_grads(&trainer);

        trainer.zero_grad().expect("zero batch");
        let batch_stats = trainer
            .forward_backward_batch(&ex_refs, &weights)
            .expect("batch fb");
        let batch_grads = read_all_lora_grads(&trainer);

        for (bi, (&sl, bs)) in seq_losses.iter().zip(&batch_stats).enumerate() {
            assert!(
                (sl - bs.loss).abs() < 5e-3,
                "[ckpt={ckpt_thresh}] loss[{bi}] mismatch: seq={sl:.6}, batch={:.6}",
                bs.loss
            );
        }
        assert_eq!(seq_grads.len(), 48);
        let mut max_err = 0.0_f64;
        let mut min_cos = 1.0_f64;
        let mut worst_k = String::new();
        for (k, sg) in &seq_grads {
            let sg_f64: Vec<f64> = sg.iter().map(|&v| f64::from(v)).collect();
            let bg = &batch_grads[k];
            let err = rel_l2(bg, &sg_f64);
            let cos = cosine_sim(bg, &sg_f64);
            if err > max_err {
                max_err = err;
                worst_k = k.clone();
            }
            if cos < min_cos {
                min_cos = cos;
            }
            assert!(
                err < 1.5e-2 && cos > 0.9998,
                "[ckpt={ckpt_thresh}] packed B=4 grad mismatch on {k}: rel_l2={err:.6}, \
                 cos={cos:.6}"
            );
        }

        // 3. Packed B=4 forward_backward_custom_batch vs 4x sequential forward_backward_custom
        let custom_grad = |raw: &[f32], bi: usize| -> Vec<f32> {
            raw.iter()
                .enumerate()
                .map(|(j, &v)| 0.05 * (v - (bi as f32 * 0.1 + j as f32 * 0.03)))
                .collect()
        };
        trainer.zero_grad().expect("zero custom seq");
        for (bi, ex) in examples.iter().enumerate() {
            trainer
                .forward_backward_custom(ex, |raw| Ok(((), custom_grad(raw, bi))))
                .expect("custom seq");
        }
        let custom_seq_grads = read_all_lora_grads(&trainer);

        trainer.zero_grad().expect("zero custom batch");
        trainer
            .forward_backward_custom_batch(&ex_refs, |bi, raw| Ok(((), custom_grad(raw, bi))))
            .expect("custom batch");
        let custom_batch_grads = read_all_lora_grads(&trainer);
        let mut max_custom_err = 0.0_f64;
        for (k, sg) in &custom_seq_grads {
            let sg_f64: Vec<f64> = sg.iter().map(|&v| f64::from(v)).collect();
            let err = rel_l2(&custom_batch_grads[k], &sg_f64);
            let cos = cosine_sim(&custom_batch_grads[k], &sg_f64);
            max_custom_err = max_custom_err.max(err);
            assert!(
                err < 1.5e-2 && cos > 0.9998,
                "[ckpt={ckpt_thresh}] custom packed B=4 grad mismatch on {k}: rel_l2={err:.6}, \
                 cos={cos:.6}"
            );
        }
        eprintln!(
            "[ckpt={ckpt_thresh}] Packed varlen B=4 vs 4x seq PASS (48/48): ce_worst={worst_k} \
             (rel_l2={max_err:.6}, min_cos={min_cos:.6}), custom_worst={max_custom_err:.6}"
        );
    }
}

#[test]
fn test_should_converge_and_preserve_packed_parity_with_fused_qlora_q4_and_q8() {
    let dev = open_test_backend();
    let bf16_model = build_synthetic_model(Arc::clone(&dev));
    let bf16_lin_bytes = bf16_model.linear_memory_bytes();

    let examples = [
        LoraExample {
            state_ids: vec![3, 17, 29],
            question_ids: vec![12, 55, 19, 8],
            num_options: 7,
            target: 2,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
        LoraExample {
            state_ids: vec![4, 8, 15, 16, 23],
            question_ids: vec![42, 7, 11, 13, 31, 5],
            num_options: 7,
            target: 5,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
        LoraExample {
            state_ids: vec![9, 10, 11, 12],
            question_ids: vec![20, 21, 22, 23, 24],
            num_options: 7,
            target: 0,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
        LoraExample {
            state_ids: vec![1, 2, 3, 4, 5, 6],
            question_ids: vec![30, 31, 32, 33, 34, 35, 36],
            num_options: 7,
            target: 6,
            loss_mode: ReadoutLossMode::CrossEntropy,
        },
    ];
    let ex_refs: Vec<&LoraExample> = examples.iter().collect();
    let weights = [0.25_f32; 4];

    for (qmode, min_compression) in [
        (BaseQuantMode::Q8 { group_size: 32 }, 1.7_f64),
        (BaseQuantMode::Q4 { group_size: 32 }, 2.9_f64),
    ] {
        let qmodel = build_synthetic_model_with_quant(Arc::clone(&dev), qmode);
        let compression = (bf16_lin_bytes as f64) / (qmodel.linear_memory_bytes() as f64);
        assert!(
            compression >= min_compression,
            "{qmode:?} linear compression {compression:.2}x < {min_compression}x"
        );

        let mut trainer = LoraTrainer::new(
            Arc::clone(&qmodel),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                ..LoraConfig::default()
            },
        )
        .expect("init QLoRA trainer");

        // 1. Step-0 QLoRA matches quantized zero-shot inference identically
        let zs_probs = qmodel
            .forward_token_ids(
                &examples[0].state_ids,
                &[examples[0].question_ids.as_slice()],
                &[examples[0].num_options],
            )
            .expect("quant zs");
        let step0 = trainer.forward_example(&examples[0]).expect("step0");
        for (a, b) in step0.probs.iter().zip(&zs_probs[0]) {
            assert!(
                (a - b).abs() < 1e-3,
                "{qmode:?} step-0 drift vs quant zero-shot: {a} vs {b}"
            );
        }

        // 2. 6 QLoRA steps must sharply reduce loss
        let mut losses = Vec::new();
        for _ in 0..6 {
            let st = trainer
                .forward_backward(&examples[0], 1.0)
                .expect("qlora fb");
            assert!(st.loss.is_finite());
            losses.push(st.loss);
            let opt = trainer.optim_step(2e-3).expect("qlora optim");
            assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
        }
        assert!(
            losses[5] < losses[0] * 0.5,
            "{qmode:?} expected sharp loss drop, got {losses:?}"
        );

        // 3. Packed B=4 varlen gradients must match 4x sequential B=1 on quantized base!
        trainer.zero_grad().expect("zero seq");
        for (ex, &w) in examples.iter().zip(&weights) {
            trainer.forward_backward(ex, w).expect("seq fb");
        }
        let seq_grads = read_all_lora_grads(&trainer);

        trainer.zero_grad().expect("zero batch");
        trainer
            .forward_backward_batch(&ex_refs, &weights)
            .expect("batch fb");
        let batch_grads = read_all_lora_grads(&trainer);

        let mut worst_err = 0.0_f64;
        let mut min_cos = 1.0_f64;
        for (k, sg) in &seq_grads {
            let sg_f64: Vec<f64> = sg.iter().map(|&v| f64::from(v)).collect();
            let err = rel_l2(&batch_grads[k], &sg_f64);
            let cos = cosine_sim(&batch_grads[k], &sg_f64);
            worst_err = worst_err.max(err);
            min_cos = min_cos.min(cos);
            assert!(
                err < 3e-2 && cos > 0.999,
                "{qmode:?} packed B=4 grad mismatch on {k}: rel_l2={err:.6}, cos={cos:.6}"
            );
        }
        eprintln!(
            "[QLoRA {qmode:?} PASS] linear_compression={compression:.2}x | loss {:.3}->{:.3} | \
             B=4 worst_rel_l2={worst_err:.6}, min_cos={min_cos:.6}",
            losses[0], losses[5]
        );
    }
}

#[derive(Deserialize)]
struct GoldenMeta {
    vocab: usize,
    hidden_size: usize,
    intermediate_size: usize,
    ple_dim: usize,
    n_heads: usize,
    sl_kv_h: usize,
    fl_kv_h: usize,
    sl_hd: usize,
    fl_hd: usize,
    rank: usize,
    alpha: f32,
    eps: f32,
    softcap: f32,
    temperature: f32,
    emd_weight: f32,
    num_options: usize,
    target: usize,
    state_ids: Vec<u32>,
    question_ids: Vec<u32>,
    layer_scalars: Vec<f32>,
}

#[derive(Deserialize)]
struct GoldenLayer {
    input_layernorm: Vec<f64>,
    q_norm: Vec<f64>,
    q_proj: Vec<f64>,
    k_proj: Option<Vec<f64>>,
    v_proj: Option<Vec<f64>>,
    k_norm: Option<Vec<f64>>,
    o_proj: Vec<f64>,
    post_attention_layernorm: Vec<f64>,
    pre_feedforward_layernorm: Vec<f64>,
    gate_proj: Vec<f64>,
    up_proj: Vec<f64>,
    down_proj: Vec<f64>,
    post_feedforward_layernorm: Vec<f64>,
    ple_input_gate: Vec<f64>,
    ple_projection: Vec<f64>,
    ple_post_norm: Vec<f64>,
    layer_scalar: f32,
}

#[derive(Deserialize)]
struct GoldenWeights {
    embed_tokens: Vec<f64>,
    embed_tokens_per_layer: Vec<f64>,
    per_layer_model_projection: Vec<f64>,
    per_layer_projection_norm: Vec<f64>,
    final_norm: Vec<f64>,
    readout_weight: Vec<f64>,
    layers: Vec<GoldenLayer>,
}

#[derive(Deserialize)]
struct GoldenLoraAb {
    #[serde(rename = "A")]
    a: Vec<f64>,
    #[serde(rename = "B")]
    b: Vec<f64>,
}

#[derive(Deserialize)]
struct GoldenCase {
    raw_logits: Vec<f64>,
    loss: f64,
    grads: std::collections::HashMap<String, Vec<f64>>,
}

#[derive(Deserialize)]
struct GoldenFixture {
    meta: GoldenMeta,
    weights: GoldenWeights,
    lora_init: std::collections::HashMap<String, GoldenLoraAb>,
    ce: GoldenCase,
    score_emd: GoldenCase,
    ce_bf16: GoldenCase,
    score_emd_bf16: GoldenCase,
}

#[test]
fn test_should_match_pytorch_fp64_autograd_on_4layer_gemma4_with_kv_sharing_and_ple() {
    let Ok(path) = std::env::var("TENSA_PYTORCH_LORA_GOLDEN_JSON") else {
        return;
    };
    let raw = std::fs::read_to_string(&path).expect("read golden json");
    let fx: GoldenFixture = serde_json::from_str(&raw).expect("parse golden json");
    let m = &fx.meta;
    assert_eq!(m.layer_scalars.len(), 4);

    let dev = open_test_backend();
    let layer_types = vec![
        LayerAttentionType::SlidingAttention,
        LayerAttentionType::FullAttention,
        LayerAttentionType::SlidingAttention,
        LayerAttentionType::FullAttention,
    ];
    let tc = Gemma4DeciderTextConfig {
        hidden_size: m.hidden_size,
        intermediate_size: m.intermediate_size,
        num_hidden_layers: 4,
        num_attention_heads: m.n_heads,
        num_key_value_heads: m.sl_kv_h,
        num_global_key_value_heads: Some(m.fl_kv_h),
        head_dim: m.sl_hd,
        global_head_dim: m.fl_hd,
        sliding_window: Some(512),
        max_position_embeddings: 131_072,
        attention_k_eq_v: false,
        hidden_size_per_layer_input: m.ple_dim,
        num_kv_shared_layers: 2,
        use_double_wide_mlp: true,
        enable_moe_block: false,
        tie_word_embeddings: true,
        vocab_size: m.vocab,
        vocab_size_per_layer_input: m.vocab,
        rms_norm_eps: m.eps,
        final_logit_softcapping: m.softcap,
        bos_token_id: 2,
        pad_token_id: 0,
        eos_token_id: None,
        layer_types,
        rope_parameters: Gemma4RopeParameters {
            sliding_attention: RopeParams {
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
                rope_type: "default".to_owned(),
            },
            full_attention: RopeParams {
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 0.25,
                rope_type: "proportional".to_owned(),
            },
        },
    };
    let config = StrandsDeciderConfig {
        model_type: "gemma4".to_owned(),
        image_token_id: 258_880,
        boi_token_id: 255_999,
        eoi_token_id: 258_882,
        vision_soft_tokens_per_image: 280,
        text: tc.clone(),
        vision: None,
        decision: DecisionConfig {
            interface: "strands-decider".to_owned(),
            format_version: 1,
            prompt: "strands-chat".to_owned(),
            inputs: vec!["text".to_owned()],
            codes: (0..MAX_CODES).map(|i| format!("C{i}")).collect(),
            token_ids: (0..MAX_CODES as u32).collect(),
            temperature: m.temperature,
            final_logit_softcapping: m.softcap,
            attention_mode: "prefix_bidir".to_owned(),
            pooling: "last".to_owned(),
            max_length_validated: 4096,
        },
    };

    let w = &fx.weights;
    let ple = Some(PleWeights {
        embed_tokens_per_layer: bf16_buf(dev.as_ref(), &w.embed_tokens_per_layer),
        per_layer_model_projection: bf16_buf(dev.as_ref(), &w.per_layer_model_projection),
        per_layer_projection_norm: bf16_buf(dev.as_ref(), &w.per_layer_projection_norm),
    });
    let mut layers = Vec::new();
    for (l, gl) in w.layers.iter().enumerate() {
        let (hd, kvh, k_eq_v) = tc.layer_attn_dims(l);
        let li = tc.layer_intermediate_size(l);
        let attn_proj = if tc.is_kv_shared_layer(l) {
            AttnProj::SharedQOnly {
                q_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.q_proj)),
            }
        } else {
            let mut qkv = gl.q_proj.clone();
            qkv.extend(gl.k_proj.as_ref().expect("k_proj"));
            qkv.extend(gl.v_proj.as_ref().expect("v_proj"));
            AttnProj::FusedQkv {
                qkv_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &qkv)),
                k_norm: bf16_buf(dev.as_ref(), gl.k_norm.as_ref().expect("k_norm")),
                k_eq_v,
            }
        };
        let mut gu = gl.gate_proj.clone();
        gu.extend(&gl.up_proj);
        layers.push(DeciderLayer {
            attn_type: tc.layer_types[l],
            head_dim: hd,
            kv_heads: kvh,
            inter_dim: li,
            stores_shared_kv: tc.stores_shared_kv(l),
            input_layernorm: bf16_buf(dev.as_ref(), &gl.input_layernorm),
            attn_proj,
            q_norm: bf16_buf(dev.as_ref(), &gl.q_norm),
            o_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.o_proj)),
            post_attention_layernorm: bf16_buf(dev.as_ref(), &gl.post_attention_layernorm),
            pre_feedforward_layernorm: bf16_buf(dev.as_ref(), &gl.pre_feedforward_layernorm),
            gate_up_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gu)),
            down_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.down_proj)),
            post_feedforward_layernorm: bf16_buf(dev.as_ref(), &gl.post_feedforward_layernorm),
            ple: Some(LayerPleWeights {
                input_gate: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.ple_input_gate)),
                projection: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.ple_projection)),
                post_norm: bf16_buf(dev.as_ref(), &gl.ple_post_norm),
            }),
            layer_scalar: gl.layer_scalar,
        });
    }
    let readout_weight: Vec<bf16> = w
        .readout_weight
        .iter()
        .map(|&v| bf16::from_f32(v as f32))
        .collect();
    let model = Arc::new(
        StrandsDeciderModel::from_synthetic_parts(
            Arc::clone(&dev),
            config,
            dummy_tokenizer(),
            bf16_buf(dev.as_ref(), &w.embed_tokens),
            ple,
            layers,
            bf16_buf(dev.as_ref(), &w.final_norm),
            readout_weight,
        )
        .expect("build golden model"),
    );

    for ckpt_thresh in [1024_usize, 0_usize] {
        let mut trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: m.rank,
                alpha: m.alpha,
                emd_weight: m.emd_weight,
                checkpoint_threshold_seq: ckpt_thresh,
                ..LoraConfig::default()
            },
        )
        .expect("init golden trainer");

        // Load exact non-zero LoRA A & B from PyTorch golden fixture
        for p in trainer.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let key = format!("l{}.{}", p.layer, p.target.peft_module_name());
            let ab = &fx.lora_init[&key];
            let a_f32: Vec<f32> = ab.a.iter().map(|&v| v as f32).collect();
            let b_f32: Vec<f32> = ab.b.iter().map(|&v| v as f32).collect();
            p.a_f32 = dev.device_buffer_from_slice(&a_f32).expect("a_f32");
            p.a_bf16 = bf16_buf(dev.as_ref(), &ab.a);
            p.b_f32 = dev.device_buffer_from_slice(&b_f32).expect("b_f32");
            p.b_bf16 = bf16_buf(dev.as_ref(), &ab.b);
        }

        for (label, loss_mode, case_fp64, case_bf16) in [
            ("CE", ReadoutLossMode::CrossEntropy, &fx.ce, &fx.ce_bf16),
            (
                "ScoreEmd",
                ReadoutLossMode::ScoreEmd,
                &fx.score_emd,
                &fx.score_emd_bf16,
            ),
        ] {
            trainer.zero_grad().expect("zero_grad");
            let ex = LoraExample {
                state_ids: m.state_ids.clone(),
                question_ids: m.question_ids.clone(),
                num_options: m.num_options,
                target: m.target,
                loss_mode,
            };
            let ev = trainer.forward_example(&ex).expect("fwd");
            let logit_err_bf16 = rel_l2(&ev.raw_logits, &case_bf16.raw_logits);
            let logit_err_fp64 = rel_l2(&ev.raw_logits, &case_fp64.raw_logits);
            let st = trainer.forward_backward(&ex, 1.0).expect("fwd_bwd");
            let loss_err_bf16 =
                (f64::from(st.loss) - case_bf16.loss).abs() / case_bf16.loss.abs().max(1e-6);

            let mut max_bf16_err = 0.0_f64;
            let mut min_fp64_cos = 1.0_f64;
            let mut worst_bf16_name = String::new();
            let mut worst_cos_name = String::new();
            let all_grads = read_all_lora_grads(&trainer);
            let checked = all_grads.len();
            for (gkey, grad) in &all_grads {
                let err_bf16 = rel_l2(grad, &case_bf16.grads[gkey]);
                let cos_bf16 = cosine_sim(grad, &case_bf16.grads[gkey]);
                let cos_fp64 = cosine_sim(grad, &case_fp64.grads[gkey]);
                if err_bf16 > max_bf16_err {
                    max_bf16_err = err_bf16;
                    worst_bf16_name = gkey.clone();
                }
                if cos_fp64 < min_fp64_cos {
                    min_fp64_cos = cos_fp64;
                    worst_cos_name = gkey.clone();
                }
                assert!(
                    err_bf16 < 6e-2 && cos_bf16 > 0.998,
                    "[{label} ckpt={ckpt_thresh}] {gkey} vs PyTorch BF16 rel_l2={err_bf16:.6}, \
                     cos={cos_bf16:.6}"
                );
                assert!(
                    cos_fp64 > 0.98,
                    "[{label} ckpt={ckpt_thresh}] {gkey} vs PyTorch FP64 cosine={cos_fp64:.6} < \
                     0.98"
                );
            }
            assert_eq!(checked, 48, "expected all 48 LoRA gradient tensors checked");
            assert!(
                logit_err_bf16 < 1.5e-2 && loss_err_bf16 < 1e-2,
                "[{label} ckpt={ckpt_thresh}] logits_bf16={logit_err_bf16:.6}, \
                 loss_bf16={loss_err_bf16:.6}"
            );
            eprintln!(
                "[{label} ckpt={ckpt_thresh}] PyTorch 4-layer golden PASS ({checked}/48): \
                 logits_bf16={logit_err_bf16:.6} (fp64={logit_err_fp64:.6}), \
                 loss_bf16={loss_err_bf16:.6}, worst_grad_bf16={worst_bf16_name} \
                 ({max_bf16_err:.6}), min_fp64_cos={worst_cos_name} ({min_fp64_cos:.6})"
            );
        }
    }
}

#[test]
fn test_should_merge_lora_into_bf16_base_with_zero_inference_divergence_and_support_lora_plus() {
    let dev = open_test_backend();
    let model = build_synthetic_model(Arc::clone(&dev));
    let cfg = LoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        layer_range: None,
        seed: 99,
        weight_decay: 0.01,
        lora_plus_b_lr_ratio: 4.0,
        ..LoraConfig::default()
    };
    let mut trainer = LoraTrainer::new(Arc::clone(&model), cfg).expect("init trainer");

    let ex = LoraExample {
        state_ids: vec![11, 22, 33, 44, 55, 66],
        question_ids: vec![77, 88, 99, 101],
        num_options: 5,
        target: 3,
        loss_mode: ReadoutLossMode::CrossEntropy,
    };
    let loss0 = trainer.forward_example(&ex).expect("fwd0").nll;
    for _ in 0..5 {
        trainer.forward_backward(&ex, 1.0).expect("fwd_bwd");
        trainer.optim_step(4e-3).expect("optim_step");
    }
    let adapted = trainer.forward_example(&ex).expect("adapted");
    assert!(
        adapted.nll < loss0 * 0.5,
        "LoRA+ failed to converge: {loss0:.4} -> {:.4}",
        adapted.nll
    );

    // Merge trained adapters in-place into base BF16 weights on GPU
    let merged_count = trainer
        .merge_into_base_bf16()
        .expect("merge_into_base_bf16");
    assert_eq!(merged_count, 24, "expected all 24 LoRA adapters merged");

    // Plain zero-overhead base model inference must match LoRA-active forward probabilities!
    let merged_probs = model
        .forward_token_ids(
            &ex.state_ids,
            &[ex.question_ids.as_slice()],
            &[ex.num_options],
        )
        .expect("merged base inference");
    let max_diff = adapted
        .probs
        .iter()
        .zip(&merged_probs[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 5e-3,
        "merged base inference diverged from LoRA forward: max_prob_diff={max_diff:.6}"
    );
    eprintln!(
        "[LoRA+ & Merge PASS] nll {loss0:.4}->{:.4} | merged={merged_count} adapters | \
         zero-overhead merged vs LoRA max_prob_diff={max_diff:.6}",
        adapted.nll
    );
}

#[test]
#[allow(clippy::disallowed_methods)]
fn test_should_export_peft_and_apply_offline_with_8bit_adamw() {
    let dev = open_test_backend();
    let model_fp32 = build_synthetic_model(Arc::clone(&dev));
    let model_q8 = build_synthetic_model(Arc::clone(&dev));

    let base_cfg = LoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        layer_range: None,
        seed: 123,
        weight_decay: 0.01,
        lora_plus_b_lr_ratio: 4.0,
        optimizer_8bit: false,
        ..LoraConfig::default()
    };
    let q8_cfg = LoraConfig {
        optimizer_8bit: true,
        ..base_cfg.clone()
    };
    let tr_fp32 = LoraTrainer::new(Arc::clone(&model_fp32), base_cfg).expect("fp32 trainer");
    let mut tr_q8 = LoraTrainer::new(Arc::clone(&model_q8), q8_cfg).expect("q8 trainer");
    assert!(
        tr_q8.trainer_memory_bytes() < tr_fp32.trainer_memory_bytes(),
        "8-bit AdamW must reduce trainer memory: q8={} >= fp32={}",
        tr_q8.trainer_memory_bytes(),
        tr_fp32.trainer_memory_bytes()
    );

    let ex = LoraExample {
        state_ids: vec![7, 13, 19, 23, 29, 31],
        question_ids: vec![37, 41, 43, 47],
        num_options: 5,
        target: 2,
        loss_mode: ReadoutLossMode::CrossEntropy,
    };
    let nll0 = tr_q8.forward_example(&ex).expect("fwd0").nll;
    for _ in 0..6 {
        tr_q8.forward_backward(&ex, 1.0).expect("fwd_bwd");
        tr_q8.optim_step(4e-3).expect("optim_step");
    }
    let adapted = tr_q8.forward_example(&ex).expect("adapted");
    assert!(
        adapted.nll < nll0 * 0.4,
        "8-bit AdamW LoRA+ failed to converge: {nll0:.4} -> {:.4}",
        adapted.nll
    );

    // Export to standard HF PEFT directory, then load into a fresh base model & merge offline!
    let dir = std::env::temp_dir().join(format!("tensa_peft_offline_merge_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tr_q8.export_peft(&dir, "test-sha").expect("export_peft");

    let fresh = build_synthetic_model(Arc::clone(&dev));
    let merged = fresh.apply_peft_adapter(&dir).expect("apply_peft_adapter");
    assert_eq!(merged, 24);
    let _ = std::fs::remove_dir_all(&dir);

    let probs_merged = fresh
        .forward_token_ids(
            &ex.state_ids,
            &[ex.question_ids.as_slice()],
            &[ex.num_options],
        )
        .expect("merged fwd");
    let max_diff = adapted
        .probs
        .iter()
        .zip(&probs_merged[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 5e-3,
        "offline PEFT merge diverged: max_prob_diff={max_diff:.6}"
    );
    eprintln!(
        "[8-bit AdamW + Offline PEFT Merge PASS] nll {nll0:.4}->{:.4} | merged={merged} | \
         max_prob_diff={max_diff:.6}",
        adapted.nll
    );
}
