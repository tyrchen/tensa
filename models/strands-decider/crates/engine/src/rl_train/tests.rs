use super::*;

#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_should_match_finite_difference_gradients_for_grpo_and_exact_rl() {
        let raw_logits = [1.4_f32, -0.7, 2.3, 0.2, -1.9, 0.85, -0.15];
        let ref_raw = [0.5_f32, -0.2, 1.1, 0.9, -1.0, 0.1, 0.3];
        let softcap = 30.0_f32;
        let temp = 1.5456_f32;
        let (_, ref_lp_f64, _) =
            policy_log_probs_f64(&ref_raw, softcap, temp).expect("ref log probs");
        let ref_lp: Vec<f32> = ref_lp_f64.iter().map(|&v| v as f32).collect();

        // Test GRPO with BOTH active and clipped ratios (positive & negative advantages)
        let actions = [2, 0, 4, 2, 1, 6, 3, 5];
        // Construct old_log_probs deliberately shifted so some ratios > 1.2 (clipped for A>0)
        // and some ratios < 0.8 (clipped for A<0), while others remain strictly interior.
        let (_, cur_lp, _) =
            policy_log_probs_f64(&raw_logits, softcap, temp).expect("cur log probs");
        let shifts = [0.05_f64, -0.35, 0.35, -0.05, 0.02, -0.03, 0.40, -0.40];
        let old_lp: Vec<f32> = actions
            .iter()
            .zip(&shifts)
            .map(|(&a, &s)| (cur_lp[a] + s) as f32)
            .collect();
        let rewards = [5.0_f32, 5.0, -5.0, 1.0, -1.0, 0.0, 5.0, -5.0];

        for mode in [
            AdvantageMode::GrpoNormalized,
            AdvantageMode::Rloo,
            AdvantageMode::RawCentered,
        ] {
            let adv = compute_advantages(&rewards, mode);
            let out = grpo_loss_and_grad(
                &raw_logits,
                &ref_lp,
                &actions,
                &old_lp,
                &adv,
                softcap,
                temp,
                0.2,
                0.25,
                0.08,
                0.03,
                0.5,
            )
            .expect("grpo grad");
            assert!(out.kl >= 0.0 && out.entropy >= 0.0);
            assert!(
                out.clip_fraction > 0.0 && out.clip_fraction < 1.0,
                "expected partial clipping to test both active and clipped branches, got {}",
                out.clip_fraction
            );

            let eps = 1e-3_f32;
            for i in 0..raw_logits.len() {
                let mut plus = raw_logits;
                let mut minus = raw_logits;
                plus[i] += eps;
                minus[i] -= eps;
                let delta = f64::from(plus[i]) - f64::from(minus[i]);
                let l_plus = grpo_loss_and_grad(
                    &plus, &ref_lp, &actions, &old_lp, &adv, softcap, temp, 0.2, 0.25, 0.08, 0.03,
                    0.5,
                )
                .expect("plus")
                .total_loss;
                let l_minus = grpo_loss_and_grad(
                    &minus, &ref_lp, &actions, &old_lp, &adv, softcap, temp, 0.2, 0.25, 0.08, 0.03,
                    0.5,
                )
                .expect("minus")
                .total_loss;
                let fd = 0.5 * (l_plus - l_minus) / delta;
                let analytical = f64::from(out.d_logits_raw[i]);
                assert!(
                    (fd - analytical).abs() < 1e-6,
                    "GRPO ({mode:?}) fd mismatch at {i}: analytical={analytical:.8}, fd={fd:.8}"
                );
            }
        }

        // Test exact expected-reward RL gradient against finite differences
        let option_rewards = [-1.0_f32, -5.0, 5.0, -1.0, -5.0, 1.0, -1.0];
        let ex_out = exact_expected_reward_loss_and_grad(
            &raw_logits,
            &ref_lp,
            &option_rewards,
            softcap,
            temp,
            0.08,
            0.03,
            0.5,
        )
        .expect("exact rl grad");
        let eps = 1e-3_f32;
        for i in 0..raw_logits.len() {
            let mut plus = raw_logits;
            let mut minus = raw_logits;
            plus[i] += eps;
            minus[i] -= eps;
            let delta = f64::from(plus[i]) - f64::from(minus[i]);
            let l_plus = exact_expected_reward_loss_and_grad(
                &plus,
                &ref_lp,
                &option_rewards,
                softcap,
                temp,
                0.08,
                0.03,
                0.5,
            )
            .expect("plus")
            .total_loss;
            let l_minus = exact_expected_reward_loss_and_grad(
                &minus,
                &ref_lp,
                &option_rewards,
                softcap,
                temp,
                0.08,
                0.03,
                0.5,
            )
            .expect("minus")
            .total_loss;
            let fd = 0.5 * (l_plus - l_minus) / delta;
            let analytical = f64::from(ex_out.d_logits_raw[i]);
            assert!(
                (fd - analytical).abs() < 1e-6,
                "Exact RL fd mismatch at {i}: analytical={analytical:.8}, fd={fd:.8}"
            );
        }
    }

    #[test]
    fn test_should_preserve_reward_scale_in_rloo_and_zero_unanimous_grpo() {
        let low_stakes = [1.0_f32, -1.0, 1.0, -1.0];
        let high_stakes = [5.0_f32, -5.0, 5.0, -5.0];
        let grpo_lo = compute_advantages(&low_stakes, AdvantageMode::GrpoNormalized);
        let grpo_hi = compute_advantages(&high_stakes, AdvantageMode::GrpoNormalized);
        assert!(
            (grpo_lo[0] - grpo_hi[0]).abs() < 1e-5,
            "GRPO std-norm equalizes scales"
        );
        let rloo_lo = compute_advantages(&low_stakes, AdvantageMode::Rloo);
        let rloo_hi = compute_advantages(&high_stakes, AdvantageMode::Rloo);
        assert!(
            (rloo_hi[0] / rloo_lo[0] - 5.0).abs() < 1e-5,
            "RLOO must preserve exact 5x asymmetric stakes"
        );
        let unanimous = [3.0_f32; 8];
        assert!(
            compute_advantages(&unanimous, AdvantageMode::GrpoNormalized)
                .iter()
                .all(|&a| a == 0.0)
        );
    }
}

#[cfg(all(test, any(target_os = "macos", feature = "cuda")))]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod gpu_tests {
    use std::sync::Arc;

    use half::bf16;
    use serde::Deserialize;
    use tensa_ops::ReadoutLossMode;

    use super::*;
    use crate::{
        codes::MAX_CODES,
        config::{
            DecisionConfig, Gemma4DeciderTextConfig, Gemma4RopeParameters, LayerAttentionType,
            RopeParams, StrandsDeciderConfig,
        },
        lora_train::{
            LoraConfig, LoraExample, LoraTrainer,
            test_helpers::{
                bf16_buf, build_synthetic_model, cosine_sim, dummy_tokenizer,
                load_lora_ab_from_map, open_test_backend, read_all_lora_grads, rel_l2,
            },
        },
        model::{
            AttnProj, DeciderLayer, LayerPleWeights, LinearWeight, PleWeights, StrandsDeciderModel,
        },
    };

    #[test]
    fn test_should_optimize_asymmetric_reward_with_zero_copy_reference_on_gpu() {
        let dev = open_test_backend();
        let model = build_synthetic_model(dev);
        let ex = LoraExample {
            state_ids: vec![3, 17, 29, 41, 7],
            question_ids: vec![12, 55, 19, 8],
            num_options: 7,
            target: 5,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };

        let trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                ..LoraConfig::default()
            },
        )
        .expect("init lora trainer");

        let mut rl = RlTrainer::new(
            trainer,
            RlConfig {
                group_size: 16,
                kl_coef: 0.05,
                entropy_coef: 0.01,
                ppo_epochs: 2,
                advantage_mode: AdvantageMode::Rloo,
                seed: 123,
                ..RlConfig::default()
            },
        )
        .expect("init rl trainer");

        // Record step-0 zero-copy base reference logits
        let ref_ev0 = rl.trainer_mut().forward_base_reference(&ex).expect("ref0");
        let cached_refs = rl
            .precompute_ref_logprobs(std::slice::from_ref(&ex))
            .expect("precompute");
        let ref_slices: Vec<&[f32]> = cached_refs.iter().map(Vec::as_slice).collect();

        // Asymmetric reward: option 5 gives +5.0, option 2 gives +1.0, others -2.0
        let reward_of = |a: usize| match a {
            5 => 5.0_f32,
            2 => 1.0_f32,
            _ => -2.0_f32,
        };
        let p0 = rl.trainer_mut().forward_example(&ex).expect("eval0").probs[5];

        let mut last_stats = None;
        for _ in 0..8 {
            let st = rl
                .step_batch(&[&ex], Some(&ref_slices), 3e-3, |_, a| reward_of(a))
                .expect("rl step");
            assert!(st.mean_kl.is_finite() && st.mean_kl >= 0.0);
            assert!(st.mean_entropy.is_finite() && st.mean_entropy >= 0.0);
            last_stats = Some(st);
        }

        let p_after = rl.trainer_mut().forward_example(&ex).expect("eval1").probs[5];
        assert!(
            p_after > p0 + 0.35,
            "RL GRPO/RLOO failed to concentrate mass on +5.0 option: p0={p0:.4} -> \
             p_after={p_after:.4}"
        );

        // Zero-copy reference policy must remain bit-identical after RL updates!
        let ref_ev1 = rl.trainer_mut().forward_base_reference(&ex).expect("ref1");
        assert_eq!(
            ref_ev0.raw_logits, ref_ev1.raw_logits,
            "zero-copy reference policy mutated during LoRA RL training!"
        );
        let st = last_stats.expect("stats");
        assert!(st.mean_kl > 0.01, "expected positive KL after policy shift");
    }

    #[test]
    fn test_should_converge_with_exact_expected_reward_mode_on_gpu() {
        let dev = open_test_backend();
        let model = build_synthetic_model(dev);
        let ex = LoraExample {
            state_ids: vec![5, 11, 23, 37, 2],
            question_ids: vec![9, 14, 28, 31],
            num_options: 7,
            target: 4,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };
        let trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                ..LoraConfig::default()
            },
        )
        .expect("init lora trainer");
        let mut rl = RlTrainer::new(
            trainer,
            RlConfig {
                kl_coef: 0.05,
                entropy_coef: 0.0,
                ..RlConfig::default()
            },
        )
        .expect("init rl trainer");

        let rewards = vec![-2.0_f32, -2.0, -2.0, -2.0, 5.0, -2.0, 1.0];
        let mut exp_rewards = Vec::new();
        for _ in 0..8 {
            let st = rl
                .step_batch_exact(&[&ex], None, 3e-3, |_, _| rewards.clone())
                .expect("exact step");
            exp_rewards.push(st.mean_reward);
        }
        assert!(
            exp_rewards[7] > exp_rewards[0] + 3.0,
            "exact expected-reward RL should rise strongly: {exp_rewards:?}"
        );
    }

    #[derive(Deserialize)]
    struct RlGoldenMeta {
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
        num_options: usize,
        state_ids: Vec<u32>,
        question_ids: Vec<u32>,
        clip_eps_low: f32,
        clip_eps_high: f32,
        kl_coef: f32,
        entropy_coef: f32,
        actions: Vec<usize>,
        old_log_probs: Vec<f32>,
        advantages: Vec<f32>,
        option_rewards: Vec<f32>,
    }

    #[derive(Deserialize)]
    struct RlGoldenLayer {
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
    struct RlGoldenWeights {
        embed_tokens: Vec<f64>,
        embed_tokens_per_layer: Vec<f64>,
        per_layer_model_projection: Vec<f64>,
        per_layer_projection_norm: Vec<f64>,
        final_norm: Vec<f64>,
        readout_weight: Vec<f64>,
        layers: Vec<RlGoldenLayer>,
    }

    #[derive(Deserialize)]
    struct RlGoldenAb {
        #[serde(rename = "A")]
        a: Vec<f64>,
        #[serde(rename = "B")]
        b: Vec<f64>,
    }

    #[derive(Deserialize)]
    struct RlGoldenCase {
        total_loss: f64,
        kl: f64,
        entropy: f64,
        grads: std::collections::HashMap<String, Vec<f64>>,
    }

    #[derive(Deserialize)]
    struct RlGoldenFixture {
        meta: RlGoldenMeta,
        weights: RlGoldenWeights,
        lora_init: std::collections::HashMap<String, RlGoldenAb>,
        grpo_fp64: RlGoldenCase,
        grpo_bf16: RlGoldenCase,
        exact_fp64: RlGoldenCase,
        exact_bf16: RlGoldenCase,
    }

    #[test]
    fn test_should_match_pytorch_fp64_autograd_for_4layer_grpo_and_exact_rl() {
        let Ok(path) = std::env::var("TENSA_PYTORCH_RL_GOLDEN_JSON") else {
            return;
        };
        let raw = std::fs::read_to_string(&path).expect("read rl golden json");
        let fx: RlGoldenFixture = serde_json::from_str(&raw).expect("parse rl golden json");
        let m = &fx.meta;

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
            .expect("build golden rl model"),
        );

        let mut trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: m.rank,
                alpha: m.alpha,
                ..LoraConfig::default()
            },
        )
        .expect("init golden rl trainer");

        let ab_map: std::collections::HashMap<String, (Vec<f64>, Vec<f64>)> = fx
            .lora_init
            .iter()
            .map(|(k, v)| (k.clone(), (v.a.clone(), v.b.clone())))
            .collect();
        load_lora_ab_from_map(&mut trainer, &ab_map);

        let ex = LoraExample {
            state_ids: m.state_ids.clone(),
            question_ids: m.question_ids.clone(),
            num_options: m.num_options,
            target: 0,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };

        // Zero-copy base reference log_probs
        let ref_ev = trainer.forward_base_reference(&ex).expect("ref fwd");
        let (_, ref_lp_f64, _) =
            policy_log_probs_f64(&ref_ev.raw_logits, m.softcap, m.temperature).expect("ref lp");
        let ref_lp: Vec<f32> = ref_lp_f64.iter().map(|&v| v as f32).collect();

        // 1. Clipped GRPO + exact analytical KL + entropy
        trainer.zero_grad().expect("zero grad");
        let (grpo_out, _) = trainer
            .forward_backward_custom(&ex, |raw_logits| {
                let g = grpo_loss_and_grad(
                    raw_logits,
                    &ref_lp,
                    &m.actions,
                    &m.old_log_probs,
                    &m.advantages,
                    m.softcap,
                    m.temperature,
                    m.clip_eps_low,
                    m.clip_eps_high,
                    m.kl_coef,
                    m.entropy_coef,
                    1.0,
                )?;
                let d = g.d_logits_raw.clone();
                Ok((g, d))
            })
            .expect("grpo fwd_bwd");
        let grpo_grads = read_all_lora_grads(&trainer);

        // 2. Exact expected-reward RL + exact analytical KL + entropy
        trainer.zero_grad().expect("zero grad");
        let (exact_out, _) = trainer
            .forward_backward_custom(&ex, |raw_logits| {
                let g = exact_expected_reward_loss_and_grad(
                    raw_logits,
                    &ref_lp,
                    &m.option_rewards,
                    m.softcap,
                    m.temperature,
                    m.kl_coef,
                    m.entropy_coef,
                    1.0,
                )?;
                let d = g.d_logits_raw.clone();
                Ok((g, d))
            })
            .expect("exact fwd_bwd");
        let exact_grads = read_all_lora_grads(&trainer);

        for (label, got_out, got_grads, case_fp64, case_bf16) in [
            ("GRPO", &grpo_out, &grpo_grads, &fx.grpo_fp64, &fx.grpo_bf16),
            (
                "ExactRL",
                &exact_out,
                &exact_grads,
                &fx.exact_fp64,
                &fx.exact_bf16,
            ),
        ] {
            let loss_err = (got_out.total_loss - case_bf16.total_loss).abs()
                / case_bf16.total_loss.abs().max(1e-4);
            let kl_err = (got_out.kl - case_bf16.kl).abs() / case_bf16.kl.abs().max(1e-4);
            let ent_err =
                (got_out.entropy - case_bf16.entropy).abs() / case_bf16.entropy.abs().max(1e-4);
            assert!(
                loss_err < 2.5e-2 && kl_err < 5e-2 && ent_err < 2e-2,
                "[{label}] scalar mismatch: loss_err={loss_err:.6}, kl_err={kl_err:.6}, \
                 ent_err={ent_err:.6}"
            );

            let (max_rel_l2, min_cos_bf16) =
                if tensa_core::Backend::caps(dev.as_ref()).has_native_bf16 {
                    (1e-1, 0.995)
                } else {
                    (0.18, 0.985)
                };
            let mut max_bf16_err = 0.0_f64;
            let mut min_fp64_cos = 1.0_f64;
            let mut worst_name = String::new();
            for (gkey, grad) in got_grads {
                let err_bf16 = rel_l2(grad, &case_bf16.grads[gkey]);
                let cos_bf16 = cosine_sim(grad, &case_bf16.grads[gkey]);
                let cos_fp64 = cosine_sim(grad, &case_fp64.grads[gkey]);
                if err_bf16 > max_bf16_err {
                    max_bf16_err = err_bf16;
                    worst_name = gkey.clone();
                }
                if cos_fp64 < min_fp64_cos {
                    min_fp64_cos = cos_fp64;
                }
                assert!(
                    err_bf16 < max_rel_l2 && cos_bf16 > min_cos_bf16,
                    "[{label}] {gkey} vs PyTorch BF16 rel_l2={err_bf16:.6}, cos={cos_bf16:.6}"
                );
                assert!(
                    cos_fp64 > 0.97,
                    "[{label}] {gkey} vs PyTorch FP64 cos={cos_fp64:.6}"
                );
            }
            assert_eq!(got_grads.len(), 48);
            eprintln!(
                "[{label}] PyTorch 4-layer RL golden PASS (48/48): loss_err={loss_err:.6}, \
                 kl_err={kl_err:.6}, ent_err={ent_err:.6}, worst_bf16={worst_name} \
                 ({max_bf16_err:.6}), min_fp64_cos={min_fp64_cos:.6}"
            );
        }
    }
}
