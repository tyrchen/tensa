//! Real-GPU CUDA Graph E2E parity & lifecycle verification for `tensa-ace-music`
//! (`LoopedQwen35Model::forward_solo_decode_graphed` + `LmState::reset()`).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(clippy::cast_precision_loss, clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use half::bf16;
use tensa_ace_music::{
    core::{LoopDepth, Stage},
    lm::{
        FullAttnLayerWeights, GdnLayerWeights, LmState, LoopBoundaryWeights, LoopedQwen35Config,
        LoopedQwen35Model, PhysicalLayerWeights, VocabLayout,
    },
    metal_runtime::{LinearWeight, MetalBuffer, MetalContext},
};

fn try_cuda_ctx() -> Option<Arc<MetalContext>> {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Arc::new(c),
        Err(tensa_core::BackendError::NoDevice) => return None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    };
    Some(Arc::new(
        MetalContext::from_shared(cuda).expect("ace-music MetalContext::from_shared"),
    ))
}

fn mini_cfg(depth: LoopDepth, max_seq_len: usize) -> LoopedQwen35Config {
    LoopedQwen35Config {
        hidden_size: 32,
        intermediate_size: 64,
        num_physical_layers: 6,
        core_start: 2,
        core_end: 4,
        full_attention_interval: 2,
        num_q_heads: 2,
        num_kv_heads: 1,
        head_dim: 32,
        rotary_dim: 16,
        rope_theta: 10_000_000.0,
        gdn_num_k_heads: 1,
        gdn_num_v_heads: 1,
        gdn_head_k_dim: 32,
        gdn_head_v_dim: 32,
        gdn_conv_kernel: 4,
        vocab_size: 64,
        rms_norm_eps: 1e-6,
        max_seq_len,
        loop_depth: depth,
    }
}

fn mini_vocab() -> VocabLayout {
    VocabLayout {
        vocab_size: 64,
        text_limit: 40,
        first_music_id: 44,
        last_music_id: 59,
        eos_token_id: 62,
        im_end_token_id: 63,
        think_end_token_id: 42,
    }
}

fn det_bf16_buf(ctx: &MetalContext, len: usize, salt: usize, scale: f32) -> MetalBuffer {
    let vals: Vec<bf16> = (0..len)
        .map(|i| {
            let x = (((i * 13 + salt * 7) % 29) as f32 - 14.0) * scale;
            bf16::from_f32(x)
        })
        .collect();
    ctx.buffer_from_slice(&vals).expect("bf16 buf")
}

fn det_linear(ctx: &MetalContext, out_f: usize, in_f: usize, salt: usize) -> LinearWeight {
    let vals: Vec<bf16> = (0..out_f * in_f)
        .map(|i| {
            let x = (((i * 7 + salt * 5) % 19) as f32 - 9.0) * 0.02;
            bf16::from_f32(x)
        })
        .collect();
    LinearWeight::Bf16 {
        weight: ctx.buffer_from_slice(&vals).expect("w"),
        bias: None,
        in_features: in_f,
        out_features: out_f,
    }
}

fn build_mini_model(ctx: Arc<MetalContext>, cfg: LoopedQwen35Config) -> LoopedQwen35Model {
    let conv_dim = cfg.gdn_conv_dim();
    let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
    let q_tot = cfg.num_q_heads * cfg.head_dim;
    let kv_tot = cfg.num_kv_heads * cfg.head_dim;

    let mut layers = Vec::with_capacity(cfg.num_physical_layers);
    for i in 0..cfg.num_physical_layers {
        if cfg.is_full_attention(i) {
            layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 1, 0.01),
                q_proj: det_linear(&ctx, 2 * q_tot, cfg.hidden_size, i + 2),
                k_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 3),
                v_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 4),
                q_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 5, 0.01),
                k_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 6, 0.01),
                o_proj: det_linear(&ctx, cfg.hidden_size, q_tot, i + 7),
                post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 8, 0.01),
                mlp_gate_up: det_linear(&ctx, 2 * cfg.intermediate_size, cfg.hidden_size, i + 9),
                mlp_down: det_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, i + 10),
            }));
        } else {
            layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 11, 0.01),
                in_proj_qkv: det_linear(&ctx, conv_dim, cfg.hidden_size, i + 12),
                in_proj_z: det_linear(&ctx, val_dim, cfg.hidden_size, i + 13),
                in_proj_b: det_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 14),
                in_proj_a: det_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 15),
                conv1d_weight: det_bf16_buf(&ctx, conv_dim * cfg.gdn_conv_kernel, i + 16, 0.04),
                a_log_f32: ctx
                    .buffer_from_slice(&vec![-1.0f32; cfg.gdn_num_v_heads])
                    .expect("a_log"),
                dt_bias_f32: ctx
                    .buffer_from_slice(&vec![0.1f32; cfg.gdn_num_v_heads])
                    .expect("dt_bias"),
                norm_weight: ctx
                    .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                    .expect("norm"),
                out_proj: det_linear(&ctx, cfg.hidden_size, val_dim, i + 17),
                post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 18, 0.01),
                mlp_gate_up: det_linear(&ctx, 2 * cfg.intermediate_size, cfg.hidden_size, i + 19),
                mlp_down: det_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, i + 20),
            }));
        }
    }

    let loop_boundary = LoopBoundaryWeights {
        projection: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 99),
        scale_f32: ctx
            .buffer_from_slice(&vec![0.5f32; cfg.hidden_size])
            .expect("scale"),
        decay_f32: ctx
            .buffer_from_slice(&vec![0.7f32; cfg.hidden_size])
            .expect("decay"),
        initial_state: det_bf16_buf(&ctx, cfg.max_seq_len * cfg.hidden_size, 101, 0.01),
        ortho_eps: Some(1e-6),
    };

    LoopedQwen35Model::from_parts(
        Arc::clone(&ctx),
        cfg,
        det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 103, 0.03),
        layers,
        loop_boundary,
        det_bf16_buf(&ctx, cfg.hidden_size, 107, 0.01),
    )
    .expect("from_parts")
}

#[test]
fn ace_music_cuda_graph_solo_decode_parity_and_reset_invalidation() {
    let Some(ctx) = try_cuda_ctx() else {
        return;
    };
    let cfg = mini_cfg(LoopDepth::Two, 32);
    let vocab = mini_vocab();
    let model = build_mini_model(Arc::clone(&ctx), cfg);

    let mut st_eager = LmState::new(&ctx, &cfg).expect("st_eager");
    st_eager.set_decode_graph_enabled(false);
    let mut st_graphed = LmState::new(&ctx, &cfg).expect("st_graphed");

    let prompt = [1u32, 4, 7, 10];
    let _ = model
        .forward_logits(&mut st_eager, &prompt, Stage::Plan, &vocab)
        .expect("prefill eager");
    let _ = model
        .forward_logits(&mut st_graphed, &prompt, Stage::Plan, &vocab)
        .expect("prefill graphed");

    let steps = 8usize;
    let mut run1_graphed = Vec::with_capacity(steps);
    for step in 0..steps {
        let tok = 44 + (step as u32 % 12);
        let l_eager = model
            .forward_logits(&mut st_eager, &[tok], Stage::Music, &vocab)
            .expect("eager decode");
        let l_graph = model
            .forward_logits(&mut st_graphed, &[tok], Stage::Music, &vocab)
            .expect("graphed decode");

        let slice = vocab.first_music_id as usize..=vocab.last_music_id as usize;
        assert!(
            l_graph[slice.clone()].iter().all(|v| v.is_finite()),
            "step {step}: non-finite graphed music logits"
        );
        let max_diff = l_eager[slice.clone()]
            .iter()
            .zip(l_graph[slice].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "step {step}: graphed vs eager logit drift {max_diff}"
        );
        run1_graphed.push(l_graph);
    }

    let eager_stats = st_eager.decode_graph_stats();
    assert_eq!(eager_stats.captures, 0);
    assert_eq!(eager_stats.replays, 0);

    let gstats = st_graphed.decode_graph_stats();
    assert!(
        gstats.captures >= 1 && gstats.replays >= 1 && gstats.capture_fallbacks == 0,
        "expected zero-update CUDA Graph capture+replay on ace-music: {gstats:?}"
    );
    assert_eq!(st_graphed.position(), prompt.len() + steps);

    // LmState::reset() invalidates the captured graph cleanly; follow-up run must re-capture
    // and reproduce run 1 logits with zero ghost state.
    st_graphed.reset().expect("reset");
    assert_eq!(st_graphed.position(), 0);
    let _ = model
        .forward_logits(&mut st_graphed, &prompt, Stage::Plan, &vocab)
        .expect("prefill 2");
    for (step, expected) in run1_graphed.iter().enumerate() {
        let tok = 44 + (step as u32 % 12);
        let l_again = model
            .forward_logits(&mut st_graphed, &[tok], Stage::Music, &vocab)
            .expect("decode 2");
        let slice = vocab.first_music_id as usize..=vocab.last_music_id as usize;
        let max_diff = expected[slice.clone()]
            .iter()
            .zip(l_again[slice].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "post-reset step {step}: drift {max_diff} vs run 1"
        );
    }

    let gstats2 = st_graphed.decode_graph_stats();
    assert!(
        gstats2.captures > gstats.captures && gstats2.replays > gstats.replays,
        "expected re-capture and replay after LmState::reset(): before={gstats:?} \
         after={gstats2:?}"
    );
}
