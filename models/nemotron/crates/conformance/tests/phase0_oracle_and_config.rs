//! Phase 0 conformance tests (`clade:PLAN-122`):
//! 1. Multi-dialect `config.json` parsing (Official BF16, MLX-4bit, ModelOpt NVFP4) + fail-closed
//!    validation.
//! 2. Exact numerical equivalence between Mamba-2 Chunked SSD (`Q = chunk_size`) and step-by-step
//!    recurrence across unaligned lengths and non-zero initial states.
//! 3. Full hybrid M/E/* `NemotronHForCausalLM` equivalence: single prefill vs prefix+suffix
//!    incremental prefill vs token-by-token decode.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use nemotron_conformance::{
    NemotronRefCache, NemotronRefModel, mamba2_chunked_ssd_ref, mamba2_step_ref,
    reference::Mamba2RefState,
};
use tensa_nemotron::{BlockType, NemotronConfig, NemotronError};

const OFFICIAL_BF16_CONFIG: &str = r#"{
  "architectures": ["NemotronHForCausalLM"],
  "attention_bias": false,
  "bos_token_id": 1,
  "chunk_size": 128,
  "conv_kernel": 4,
  "eos_token_id": 11,
  "head_dim": 128,
  "hidden_size": 2688,
  "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
  "intermediate_size": 1856,
  "layer_norm_epsilon": 1e-05,
  "mamba_head_dim": 64,
  "mamba_hidden_act": "silu",
  "mamba_num_heads": 64,
  "mamba_proj_bias": false,
  "max_position_embeddings": 1048576,
  "mlp_bias": false,
  "mlp_hidden_act": "relu2",
  "model_type": "nemotron_h",
  "moe_intermediate_size": 1856,
  "moe_shared_expert_intermediate_size": 3712,
  "n_group": 1,
  "n_groups": 8,
  "n_routed_experts": 128,
  "n_shared_experts": 1,
  "norm_eps": 1e-05,
  "norm_topk_prob": true,
  "num_attention_heads": 32,
  "num_experts_per_tok": 6,
  "num_hidden_layers": 52,
  "num_key_value_heads": 2,
  "pad_token_id": 0,
  "routed_scaling_factor": 2.5,
  "ssm_state_size": 128,
  "tie_word_embeddings": false,
  "topk_group": 1,
  "use_bias": false,
  "use_conv_bias": true,
  "vocab_size": 131072
}"#;

const MLX_4BIT_CONFIG: &str = r#"{
  "architectures": ["NemotronHForCausalLM"],
  "attention_bias": false,
  "bos_token_id": 1,
  "chunk_size": 128,
  "conv_kernel": 4,
  "eos_token_id": [2, 11],
  "head_dim": 128,
  "hidden_size": 2688,
  "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
  "intermediate_size": 1856,
  "layer_norm_epsilon": 1e-05,
  "mamba_head_dim": 64,
  "mamba_hidden_act": "silu",
  "mamba_num_heads": 64,
  "mamba_proj_bias": false,
  "max_position_embeddings": 1048576,
  "mlp_bias": false,
  "mlp_hidden_act": "relu2",
  "model_type": "nemotron_h",
  "moe_intermediate_size": 1856,
  "moe_shared_expert_intermediate_size": 3712,
  "n_group": 1,
  "n_groups": 8,
  "n_routed_experts": 128,
  "n_shared_experts": 1,
  "norm_eps": 1e-05,
  "norm_topk_prob": true,
  "num_attention_heads": 32,
  "num_experts_per_tok": 6,
  "num_hidden_layers": 52,
  "num_key_value_heads": 2,
  "pad_token_id": 0,
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "routed_scaling_factor": 2.5,
  "ssm_state_size": 128,
  "tie_word_embeddings": false,
  "topk_group": 1,
  "use_bias": false,
  "use_conv_bias": true,
  "vocab_size": 131072
}"#;

const MODELOPT_NVFP4_CONFIG: &str = r#"{
  "architectures": ["NemotronHForCausalLM"],
  "attention_bias": false,
  "bos_token_id": 1,
  "chunk_size": 128,
  "conv_kernel": 4,
  "eos_token_id": 11,
  "head_dim": 128,
  "hidden_size": 2688,
  "intermediate_size": 1856,
  "layer_norm_epsilon": 1e-05,
  "layers_block_type": [
    "linear_attention", "moe", "linear_attention", "moe", "linear_attention", "full_attention",
    "moe", "linear_attention", "moe", "linear_attention", "moe", "linear_attention", "full_attention",
    "moe", "linear_attention", "moe", "linear_attention", "moe", "linear_attention", "full_attention",
    "moe", "linear_attention", "moe", "linear_attention", "moe", "linear_attention", "full_attention",
    "moe", "linear_attention", "moe", "linear_attention", "moe", "linear_attention", "full_attention",
    "moe", "linear_attention", "moe", "linear_attention", "moe", "linear_attention", "moe",
    "linear_attention", "full_attention", "moe", "linear_attention", "moe", "linear_attention",
    "moe", "linear_attention", "moe", "linear_attention", "moe"
  ],
  "mamba_head_dim": 64,
  "mamba_hidden_act": "silu",
  "mamba_num_heads": 64,
  "mamba_proj_bias": false,
  "max_position_embeddings": 1048576,
  "mlp_bias": false,
  "mlp_hidden_act": "relu2",
  "model_type": "nemotron_h",
  "moe_intermediate_size": 1856,
  "moe_latent_size": null,
  "moe_shared_expert_intermediate_size": 3712,
  "n_group": 1,
  "n_groups": 8,
  "n_routed_experts": 128,
  "n_shared_experts": 1,
  "norm_topk_prob": true,
  "num_attention_heads": 32,
  "num_experts_per_tok": 6,
  "num_hidden_layers": 52,
  "num_key_value_heads": 2,
  "pad_token_id": 0,
  "routed_scaling_factor": 2.5,
  "ssm_state_size": 128,
  "tie_word_embeddings": false,
  "topk_group": 1,
  "use_bias": false,
  "use_conv_bias": true,
  "vocab_size": 131072
}"#;

fn synthetic_cfg() -> NemotronConfig {
    let json = r#"{
      "model_type": "nemotron_h",
      "vocab_size": 64,
      "hidden_size": 32,
      "num_hidden_layers": 6,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 16,
      "intermediate_size": 48,
      "moe_intermediate_size": 32,
      "moe_shared_expert_intermediate_size": 48,
      "n_routed_experts": 8,
      "n_shared_experts": 1,
      "num_experts_per_tok": 2,
      "n_group": 2,
      "topk_group": 1,
      "norm_topk_prob": true,
      "routed_scaling_factor": 2.5,
      "mamba_num_heads": 8,
      "mamba_head_dim": 8,
      "ssm_state_size": 16,
      "conv_kernel": 4,
      "n_groups": 2,
      "chunk_size": 8,
      "use_conv_bias": true,
      "layer_norm_epsilon": 1e-5,
      "hybrid_override_pattern": "MEM*E-",
      "mlp_hidden_act": "relu2",
      "mamba_hidden_act": "silu",
      "eos_token_id": [2, 11]
    }"#;
    NemotronConfig::from_json_bytes(json.as_bytes()).expect("valid synthetic config")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_should_parse_all_three_cascade3_config_dialects_identically() {
    let bf16 = NemotronConfig::from_json_bytes(OFFICIAL_BF16_CONFIG.as_bytes())
        .expect("official bf16 config");
    let mlx = NemotronConfig::from_json_bytes(MLX_4BIT_CONFIG.as_bytes()).expect("mlx 4bit config");
    let nvfp4 = NemotronConfig::from_json_bytes(MODELOPT_NVFP4_CONFIG.as_bytes())
        .expect("modelopt nvfp4 config");

    for cfg in [&bf16, &mlx, &nvfp4] {
        let sched = cfg.schedule();
        assert_eq!(sched.slots.len(), 52);
        assert_eq!(sched.num_mamba, 23);
        assert_eq!(sched.num_moe, 23);
        assert_eq!(sched.num_attention, 6);
        assert_eq!(sched.num_mlp, 0);
        assert_eq!(cfg.mamba_d_inner(), 4096);
        assert_eq!(cfg.mamba_conv_dim(), 6144);
        assert_eq!(cfg.mamba_in_proj_dim(), 10_304);
        assert_eq!(cfg.mamba_norm_group_size(), 512);
        assert_eq!(cfg.mamba_heads_per_group(), 8);
        assert!((cfg.norm_eps - 1e-5).abs() < 1e-12);
    }

    assert_eq!(bf16.block_types, mlx.block_types);
    assert_eq!(bf16.block_types, nvfp4.block_types);
    assert_eq!(bf16.eos_token_ids, vec![11]);
    assert_eq!(mlx.eos_token_ids, vec![2, 11]);
    let q = mlx.mlx_quant.expect("mlx quantization metadata");
    assert_eq!(q.bits, 4);
    assert_eq!(q.group_size, 64);

    // Verify exact 6 attention layer indices: 5, 12, 19, 26, 33, 42
    let attn_indices: Vec<usize> = bf16
        .block_types
        .iter()
        .enumerate()
        .filter_map(|(i, &bt)| (bt == BlockType::Attention).then_some(i))
        .collect();
    assert_eq!(attn_indices, vec![5, 12, 19, 26, 33, 42]);
}

#[test]
fn test_should_reject_invalid_and_unsupported_configs_fail_closed() {
    let bad_latent = OFFICIAL_BF16_CONFIG.replace(
        "\"n_group\": 1,",
        "\"n_group\": 1, \"moe_latent_size\": 512,",
    );
    assert!(matches!(
        NemotronConfig::from_json_bytes(bad_latent.as_bytes()),
        Err(NemotronError::UnsupportedFeature(_))
    ));

    let bad_groups = OFFICIAL_BF16_CONFIG.replace("\"n_groups\": 8,", "\"n_groups\": 7,");
    assert!(matches!(
        NemotronConfig::from_json_bytes(bad_groups.as_bytes()),
        Err(NemotronError::InvalidConfig(_))
    ));

    let bad_pattern = OFFICIAL_BF16_CONFIG.replace("\"MEMEM", "\"XEMEM");
    assert!(matches!(
        NemotronConfig::from_json_bytes(bad_pattern.as_bytes()),
        Err(NemotronError::InvalidConfig(_))
    ));
}

#[test]
fn test_should_match_chunked_ssd_and_step_recurrence_across_unaligned_and_resumed_sequences() {
    let cfg = synthetic_cfg();
    let model = NemotronRefModel::synthetic(cfg.clone(), 0xC0DE_0001);
    let mamba_layer = match &model.layers[0] {
        nemotron_conformance::NemotronRefLayer::Mamba(m) => m,
        other => panic!("expected mamba layer 0, got {other:?}"),
    };

    // Unaligned sequence length 29 with chunk_size = 8 (3 full chunks + 5-token tail)
    let mut rng = nemotron_conformance::reference::DetRng::new(0xBEEF);
    let total_t = 29usize;
    let x = rng.vec_f32(total_t * cfg.hidden_size, 0.25);

    let mut st_step = Mamba2RefState::zeros(&cfg);
    let y_step = mamba2_step_ref(&cfg, mamba_layer, &x, total_t, &mut st_step);

    let mut st_chunk = Mamba2RefState::zeros(&cfg);
    let y_chunk = mamba2_chunked_ssd_ref(&cfg, mamba_layer, &x, total_t, &mut st_chunk);

    assert!(
        max_abs_diff(&y_step, &y_chunk) < 1e-5,
        "chunked SSD vs step mismatch: {}",
        max_abs_diff(&y_step, &y_chunk)
    );
    assert!(max_abs_diff(&st_step.ssm_state, &st_chunk.ssm_state) < 1e-5);
    assert!(max_abs_diff(&st_step.conv_state, &st_chunk.conv_state) < 1e-6);

    // Split into prefix(11) + incremental chunk(13) + single-token steps(5)
    let mut st_split = Mamba2RefState::zeros(&cfg);
    let d = cfg.hidden_size;
    let mut y_split = Vec::with_capacity(total_t * d);
    y_split.extend_from_slice(&mamba2_chunked_ssd_ref(
        &cfg,
        mamba_layer,
        &x[..11 * d],
        11,
        &mut st_split,
    ));
    y_split.extend_from_slice(&mamba2_chunked_ssd_ref(
        &cfg,
        mamba_layer,
        &x[11 * d..24 * d],
        13,
        &mut st_split,
    ));
    for s in 24..total_t {
        y_split.extend_from_slice(&mamba2_step_ref(
            &cfg,
            mamba_layer,
            &x[s * d..(s + 1) * d],
            1,
            &mut st_split,
        ));
    }

    assert!(
        max_abs_diff(&y_step, &y_split) < 1e-5,
        "resumed prefix+suffix mismatch: {}",
        max_abs_diff(&y_step, &y_split)
    );
    assert!(max_abs_diff(&st_step.ssm_state, &st_split.ssm_state) < 1e-5);
}

#[test]
fn test_should_match_full_hybrid_model_prefill_resumed_and_token_by_token() {
    let cfg = synthetic_cfg();
    let model = NemotronRefModel::synthetic(cfg.clone(), 0xC0DE_0002);
    let tokens: Vec<u32> = (0..21).map(|i| (i * 7 + 3) % 64).collect();

    let mut c_full = NemotronRefCache::new(&cfg);
    let logits_full = model.forward(&tokens, &mut c_full, true);

    let mut c_split = NemotronRefCache::new(&cfg);
    let mut logits_split = model.forward(&tokens[..13], &mut c_split, true);
    logits_split.extend_from_slice(&model.forward(&tokens[13..18], &mut c_split, true));
    for &tok in &tokens[18..] {
        logits_split.extend_from_slice(&model.forward(&[tok], &mut c_split, false));
    }

    let mut c_step = NemotronRefCache::new(&cfg);
    let mut logits_step = Vec::with_capacity(logits_full.len());
    for &tok in &tokens {
        logits_step.extend_from_slice(&model.forward(&[tok], &mut c_step, false));
    }

    assert!(
        max_abs_diff(&logits_full, &logits_split) < 1e-5,
        "full vs split logits diff: {}",
        max_abs_diff(&logits_full, &logits_split)
    );
    assert!(
        max_abs_diff(&logits_full, &logits_step) < 1e-5,
        "full vs step logits diff: {}",
        max_abs_diff(&logits_full, &logits_step)
    );

    // Greedy argmax must be 100% identical at every position.
    let v = cfg.vocab_size;
    for pos in 0..tokens.len() {
        let argmax = |slice: &[f32]| -> usize {
            slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i)
        };
        assert_eq!(
            argmax(&logits_full[pos * v..(pos + 1) * v]),
            argmax(&logits_step[pos * v..(pos + 1) * v]),
            "argmax diverged at position {pos}"
        );
    }
}
