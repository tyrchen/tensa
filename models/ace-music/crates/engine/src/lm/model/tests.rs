#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::sync::Arc;

use half::bf16;

use super::*;
use crate::{
    core::{LoopDepth, Stage},
    lm::sampler::{
        DeterministicRng, VocabLayout, apply_stage_vocab_mask, apply_window_repetition_penalty,
        sample_from_logits,
    },
    metal_runtime::{LinearWeight, MetalBuffer, MetalContext, quantize_bf16_to_int4_g32},
};

fn make_bf16_buf(ctx: &MetalContext, len: usize, scale: f32) -> MetalBuffer {
    let vals: Vec<bf16> = (0..len)
        .map(|i| bf16::from_f32((((i * 13) % 29) as f32 - 14.0) * scale))
        .collect();
    ctx.buffer_from_slice(&vals)
        .unwrap_or_else(|_| unreachable!())
}

fn make_linear(ctx: &MetalContext, out_f: usize, in_f: usize, quant4: bool) -> LinearWeight {
    let vals: Vec<bf16> = (0..out_f * in_f)
        .map(|i| bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.02))
        .collect();
    if quant4 && in_f.is_multiple_of(32) {
        quantize_bf16_to_int4_g32(ctx, &vals, out_f, in_f, None).unwrap_or_else(|_| unreachable!())
    } else {
        LinearWeight::Bf16 {
            weight: ctx
                .buffer_from_slice(&vals)
                .unwrap_or_else(|_| unreachable!()),
            bias: None,
            in_features: in_f,
            out_features: out_f,
        }
    }
}

#[test]
fn test_should_run_synthetic_looped_qwen35_prefill_and_music_decode_on_metal() {
    let ctx = Arc::new(MetalContext::new().unwrap_or_else(|_| unreachable!()));
    // Mini 12-physical-layer looped Qwen3.5 (4 prelude + 4 core x 2 + 4 coda = 16 logical
    // layers)
    let cfg = LoopedQwen35Config {
        hidden_size: 64,
        intermediate_size: 128,
        num_physical_layers: 12,
        core_start: 4,
        core_end: 8,
        full_attention_interval: 4,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        rotary_dim: 16,
        rope_theta: 10_000_000.0,
        gdn_num_k_heads: 2,
        gdn_num_v_heads: 2,
        gdn_head_k_dim: 32,
        gdn_head_v_dim: 32,
        gdn_conv_kernel: 4,
        vocab_size: 128,
        rms_norm_eps: 1e-6,
        max_seq_len: 64,
        loop_depth: LoopDepth::Two,
    };
    let vocab = VocabLayout {
        vocab_size: 128,
        text_limit: 80,
        first_music_id: 88,
        last_music_id: 119,
        eos_token_id: 126,
        im_end_token_id: 127,
        think_end_token_id: 82,
    };

    let conv_dim = cfg.gdn_conv_dim();
    let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
    let q_tot = cfg.num_q_heads * cfg.head_dim;
    let kv_tot = cfg.num_kv_heads * cfg.head_dim;

    let mut layers = Vec::with_capacity(cfg.num_physical_layers);
    for i in 0..cfg.num_physical_layers {
        if cfg.is_full_attention(i) {
            layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                input_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                q_proj: make_linear(&ctx, 2 * q_tot, cfg.hidden_size, true),
                k_proj: make_linear(&ctx, kv_tot, cfg.hidden_size, true),
                v_proj: make_linear(&ctx, kv_tot, cfg.hidden_size, true),
                q_norm: make_bf16_buf(&ctx, cfg.head_dim, 0.01),
                k_norm: make_bf16_buf(&ctx, cfg.head_dim, 0.01),
                o_proj: make_linear(&ctx, cfg.hidden_size, q_tot, true),
                post_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                mlp_gate_up: make_linear(&ctx, 2 * cfg.intermediate_size, cfg.hidden_size, true),
                mlp_down: make_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, true),
            }));
        } else {
            layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                input_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                in_proj_qkv: make_linear(&ctx, conv_dim, cfg.hidden_size, true),
                in_proj_z: make_linear(&ctx, val_dim, cfg.hidden_size, true),
                in_proj_b: make_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, false),
                in_proj_a: make_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, false),
                conv1d_weight: make_bf16_buf(&ctx, conv_dim * cfg.gdn_conv_kernel, 0.05),
                a_log_f32: ctx
                    .buffer_from_slice(&vec![-1.0f32; cfg.gdn_num_v_heads])
                    .unwrap_or_else(|_| unreachable!()),
                dt_bias_f32: ctx
                    .buffer_from_slice(&vec![0.2f32; cfg.gdn_num_v_heads])
                    .unwrap_or_else(|_| unreachable!()),
                norm_weight: ctx
                    .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                    .unwrap_or_else(|_| unreachable!()),
                out_proj: make_linear(&ctx, cfg.hidden_size, val_dim, true),
                post_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                mlp_gate_up: make_linear(&ctx, 2 * cfg.intermediate_size, cfg.hidden_size, true),
                mlp_down: make_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, true),
            }));
        }
    }

    let loop_boundary = LoopBoundaryWeights {
        projection: make_linear(&ctx, cfg.hidden_size, cfg.hidden_size, false),
        scale_f32: ctx
            .buffer_from_slice(&vec![0.5f32; cfg.hidden_size])
            .unwrap_or_else(|_| unreachable!()),
        decay_f32: ctx
            .buffer_from_slice(&vec![0.7f32; cfg.hidden_size])
            .unwrap_or_else(|_| unreachable!()),
        initial_state: make_bf16_buf(&ctx, cfg.max_seq_len * cfg.hidden_size, 0.01),
        ortho_eps: Some(1e-6),
    };

    let model = LoopedQwen35Model::from_parts(
        Arc::clone(&ctx),
        cfg,
        make_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 0.03),
        layers,
        loop_boundary,
        make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
    );
    assert!(model.is_ok());

    if let Ok(model) = model {
        let state = LmState::new(&ctx, &cfg);
        assert!(state.is_ok());
        if let Ok(mut state) = state {
            // 1) Prefill 4 tokens in Plan stage
            let plan_logits = model.forward_logits(&mut state, &[1, 2, 3, 4], Stage::Plan, &vocab);
            assert!(plan_logits.is_ok());
            assert_eq!(state.position(), 4);

            // 2) Generate 5 music tokens using sliced 34-row music head + exact f32 sampler
            let mut rng = DeterministicRng::new(42);
            let mut history = Vec::new();
            let mut cur = 88u32;
            let params = crate::core::SamplingParams::music_default();
            for _ in 0..5 {
                let logits = model.forward_logits(&mut state, &[cur], Stage::Music, &vocab);
                assert!(logits.is_ok());
                if let Ok(mut logits) = logits {
                    apply_stage_vocab_mask(&mut logits, Stage::Music, &vocab);
                    apply_window_repetition_penalty(
                        &mut logits,
                        &history,
                        params.penalty,
                        params.window,
                    );
                    let tok = sample_from_logits(&logits, &params, &mut rng);
                    assert!(tok.is_ok());
                    if let Ok(tok) = tok {
                        assert!(
                            (tok >= vocab.first_music_id && tok <= vocab.last_music_id)
                                || vocab.is_stop_token(Stage::Music, tok)
                        );
                        history.push(tok);
                        cur = tok;
                    }
                }
            }
            assert_eq!(state.position(), 9);

            // 3) Prove non-destructive verify + partial commit (keep = 1, 3, 5) matches plain
            //    1-by-1 decode logits identically (zero GDN/conv/KV drift).
            let tap_layers = [1usize, 4, 8, 12, 15];
            for keep in [1usize, 3, 5] {
                let mut st_ref = LmState::new(&ctx, &cfg).unwrap_or_else(|_| unreachable!());
                let mut st_spec = LmState::new(&ctx, &cfg).unwrap_or_else(|_| unreachable!());
                let mut cap =
                    SpecVerifyCapture::new(&ctx, &cfg, 6, 5).unwrap_or_else(|_| unreachable!());

                let _ = model
                    .forward_logits(&mut st_ref, &[1, 2, 3, 4], Stage::Music, &vocab)
                    .unwrap_or_else(|_| unreachable!());
                let _ = model
                    .prefill_with_taps(
                        &mut st_spec,
                        &[1, 2, 3, 4],
                        Stage::Music,
                        &vocab,
                        &tap_layers,
                        |_, _| Ok(()),
                    )
                    .unwrap_or_else(|_| unreachable!());

                let block = [88u32, 91, 95, 102, 108];
                let blk = model
                    .verify_block_with_taps(
                        &mut st_spec,
                        &mut cap,
                        &block,
                        Stage::Music,
                        &vocab,
                        &tap_layers,
                    )
                    .unwrap_or_else(|_| unreachable!());
                assert_eq!(st_spec.position(), 4, "verify must not advance position");
                model
                    .commit_verified_prefix(&mut st_spec, &cap, keep)
                    .unwrap_or_else(|_| unreachable!());
                assert_eq!(st_spec.position(), 4 + keep);

                let mut ref_last = None;
                for &tok in &block[..keep] {
                    ref_last = Some(
                        model
                            .forward_music_logits_sliced(&mut st_ref, &[tok], &vocab)
                            .unwrap_or_else(|_| unreachable!()),
                    );
                }
                if let (
                    StageBlockLogits::Music {
                        music_count,
                        music: blk_m,
                        ..
                    },
                    Some((rm, _, _)),
                ) = (&blk, &ref_last)
                {
                    let row = &blk_m[(keep - 1) * music_count..keep * music_count];
                    let ver_err = row
                        .iter()
                        .zip(rm.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        ver_err < 1e-3,
                        "keep={keep} verify row drifted from 1-by-1 decode: ver_err={ver_err}"
                    );
                }

                // Next-token logits after partial commit must match plain decode identically.
                let (ref_m, ref_eos, ref_im) = model
                    .forward_music_logits_sliced(&mut st_ref, &[111], &vocab)
                    .unwrap_or_else(|_| unreachable!());
                let (spec_m, spec_eos, spec_im) = model
                    .forward_music_logits_sliced(&mut st_spec, &[111], &vocab)
                    .unwrap_or_else(|_| unreachable!());
                let max_err = ref_m
                    .iter()
                    .zip(spec_m.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
                    .max((ref_eos - spec_eos).abs())
                    .max((ref_im - spec_im).abs());
                assert!(
                    max_err < 1e-3,
                    "keep={keep} partial commit drifted from 1-by-1 decode: max_err={max_err}"
                );
            }
        }
    }
}
