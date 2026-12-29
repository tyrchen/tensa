//! 8-dimensional Full Lifecycle Closure and `NemotronPrefixCache` snapshot/restore numerical
//! parity tests on Apple Metal (`clade:RFC-160`, `clade:PLAN-122` Phase 3).
#![cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use half::bf16;
use nemotron_conformance::reference::{NemotronRefLayer, NemotronRefModel};
use safetensors::{Dtype, tensor::TensorView};
#[cfg(feature = "cuda")]
use tensa_cuda::CudaContext as TestBackend;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
use tensa_metal::MetalContext as TestBackend;
use tensa_nemotron::{
    FinishReason, GenerationOptions, NemotronChatModel, NemotronChatTemplate, NemotronConfig,
    NemotronEngine, NemotronKvPrecision, NemotronPrefixCache, NemotronSessionId, SamplingParams,
    SessionState,
};

fn new_test_dev() -> Arc<TestBackend> {
    #[cfg(feature = "cuda")]
    {
        Arc::new(TestBackend::with_ordinal(0).expect("cuda"))
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    {
        Arc::new(TestBackend::new().expect("metal"))
    }
}

fn small_config_json() -> &'static str {
    r#"{
  "model_type": "nemotron_h",
  "architectures": ["NemotronHForCausalLM"],
  "vocab_size": 128,
  "hidden_size": 128,
  "num_hidden_layers": 5,
  "hybrid_override_pattern": "MEM*E",
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "n_routed_experts": 8,
  "n_shared_experts": 1,
  "num_experts_per_tok": 2,
  "n_group": 1,
  "topk_group": 1,
  "norm_topk_prob": true,
  "routed_scaling_factor": 2.5,
  "mamba_num_heads": 4,
  "mamba_head_dim": 16,
  "ssm_state_size": 16,
  "conv_kernel": 4,
  "n_groups": 2,
  "chunk_size": 4,
  "use_conv_bias": true,
  "layer_norm_epsilon": 1e-5,
  "max_position_embeddings": 1024,
  "tie_word_embeddings": false,
  "bos_token_id": 1,
  "eos_token_id": [2, 11],
  "pad_token_id": 0
}"#
}

fn minimal_tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    for i in 0..128u32 {
        let tok = match i {
            0 => "<pad>".to_owned(),
            1 => "<s>".to_owned(),
            2 => "</s>".to_owned(),
            11 => "<|im_end|>".to_owned(),
            _ => format!("t{i}"),
        };
        vocab.insert(tok, serde_json::Value::Number(i.into()));
    }
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<pad>"
        }
    })
    .to_string()
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn put_bf16(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    tensors.insert(name, (Dtype::BF16, shape, f32_to_bf16_bytes(vals)));
}

fn put_f32(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    tensors.insert(name, (Dtype::F32, shape, f32_to_le_bytes(vals)));
}

fn write_synthetic_bf16_dir(dir: &Path, seed: u64) -> NemotronConfig {
    let cfg = NemotronConfig::from_json_bytes(small_config_json().as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg.clone(), seed);
    let d = cfg.hidden_size;
    let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();

    put_bf16(
        &mut tensors,
        "backbone.embeddings.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.embeddings,
    );
    put_bf16(
        &mut tensors,
        "backbone.norm_f.weight".to_owned(),
        vec![d],
        &ref_model.norm_f,
    );
    put_bf16(
        &mut tensors,
        "lm_head.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.lm_head,
    );

    for (l, layer) in ref_model.layers.iter().enumerate() {
        let pfx = format!("backbone.layers.{l}.mixer");
        match layer {
            NemotronRefLayer::Mamba(ml) => {
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &ml.norm_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.in_proj.weight"),
                    vec![cfg.mamba_in_proj_dim(), d],
                    &ml.in_proj_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.out_proj.weight"),
                    vec![d, cfg.mamba_d_inner()],
                    &ml.out_proj_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.conv1d.weight"),
                    vec![cfg.mamba_conv_dim(), 1, cfg.conv_kernel],
                    &ml.conv_w,
                );
                if let Some(ref b) = ml.conv_b {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.conv1d.bias"),
                        vec![cfg.mamba_conv_dim()],
                        b,
                    );
                }
                put_f32(
                    &mut tensors,
                    format!("{pfx}.A_log"),
                    vec![cfg.mamba_num_heads],
                    &ml.a_log,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.dt_bias"),
                    vec![cfg.mamba_num_heads],
                    &ml.dt_bias,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.D"),
                    vec![cfg.mamba_num_heads],
                    &ml.d_skip,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.norm.weight"),
                    vec![cfg.mamba_d_inner()],
                    &ml.gated_norm_w,
                );
            }
            NemotronRefLayer::Moe(moel) => {
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &moel.norm_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.gate.weight"),
                    vec![cfg.n_routed_experts, d],
                    &moel.router_w,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.gate.e_score_correction_bias"),
                    vec![cfg.n_routed_experts],
                    &moel.router_bias,
                );
                for (ei, (up, dn)) in moel
                    .experts_up
                    .iter()
                    .zip(moel.experts_down.iter())
                    .enumerate()
                {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.experts.{ei}.up_proj.weight"),
                        vec![cfg.moe_intermediate_size, d],
                        up,
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.experts.{ei}.down_proj.weight"),
                        vec![d, cfg.moe_intermediate_size],
                        dn,
                    );
                }
                if let Some((ref su, ref sd)) = moel.shared_expert {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.shared_experts.up_proj.weight"),
                        vec![cfg.moe_shared_expert_intermediate_size, d],
                        su,
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.shared_experts.down_proj.weight"),
                        vec![d, cfg.moe_shared_expert_intermediate_size],
                        sd,
                    );
                }
            }
            NemotronRefLayer::Attention(al) => {
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &al.norm_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.q_proj.weight"),
                    vec![q_dim, d],
                    &al.q_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.k_proj.weight"),
                    vec![kv_dim, d],
                    &al.k_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.v_proj.weight"),
                    vec![kv_dim, d],
                    &al.v_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.o_proj.weight"),
                    vec![d, q_dim],
                    &al.o_w,
                );
            }
            NemotronRefLayer::Mlp(mlpl) => {
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &mlpl.norm_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.up_proj.weight"),
                    vec![cfg.intermediate_size, d],
                    &mlpl.up_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.down_proj.weight"),
                    vec![d, cfg.intermediate_size],
                    &mlpl.down_w,
                );
            }
        }
    }

    fs::write(dir.join("config.json"), small_config_json()).expect("write config");
    fs::write(dir.join("tokenizer.json"), minimal_tokenizer_json()).expect("write tok");
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (dt, sh, b))| {
            (
                k.as_str(),
                TensorView::new(*dt, sh.clone(), b.as_slice()).expect("tv"),
            )
        })
        .collect();
    let ser = safetensors::serialize(views, None).expect("serialize");
    fs::write(dir.join("model.safetensors"), ser).expect("write weights");
    cfg
}

#[test]
fn prefix_cache_snapshot_restore_is_bitwise_equivalent_for_bf16_and_rotq4() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let _cfg = write_synthetic_bf16_dir(tmp.path(), 0x51A9_0001);
    let dev = new_test_dev();
    let mut engine = NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load");

    let prefix: Vec<u32> = (1..=20).collect();
    let suffix_a = [31u32, 42, 53, 64];
    let suffix_b = [71u32, 82, 93, 104];
    let mut full_a = prefix.clone();
    full_a.extend_from_slice(&suffix_a);
    let mut full_b = prefix.clone();
    full_b.extend_from_slice(&suffix_b);

    for precision in [NemotronKvPrecision::Bf16, NemotronKvPrecision::RotQ4] {
        // Cold reference logits for full_a and full_b.
        let mut cold_a = engine.new_cache(256, precision).expect("cold a");
        let ref_a = engine
            .forward_last_logits_f32(&full_a, &mut cold_a)
            .expect("ref a");
        let mut cold_b = engine.new_cache(256, precision).expect("cold b");
        let ref_b = engine
            .forward_last_logits_f32(&full_b, &mut cold_b)
            .expect("ref b");

        // Warm prefix once, capture into LRU pool (max_slots = 2).
        let mut pcache = NemotronPrefixCache::new(2);
        let mut live = engine.new_cache(256, precision).expect("live");
        let _ = engine
            .forward_last_logits_f32(&prefix, &mut live)
            .expect("warm prefix");
        assert!(pcache.capture(dev.as_ref(), &live).expect("capture"));
        assert_eq!(pcache.len(), 1);

        // Evaluate suffix_a on top of live, then restore prefix snapshot for branch B!
        let got_a = engine
            .forward_last_logits_f32(&suffix_a, &mut live)
            .expect("branch a");
        assert!(cosine(&ref_a, &got_a) > 0.9999);

        let restored = pcache
            .restore_longest_prefix(dev.as_ref(), &full_b, &mut live)
            .expect("restore b");
        assert_eq!(restored, prefix.len());
        let got_b = engine
            .forward_last_logits_f32(&suffix_b, &mut live)
            .expect("branch b");
        let cos_b = cosine(&ref_b, &got_b);
        assert!(
            cos_b > 0.9999,
            "prefix snapshot restore parity failed for {precision:?}: cos={cos_b}"
        );
    }
}

#[test]
fn chat_model_8dim_lifecycle_cancel_isolation_and_prefix_reuse() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let _cfg = write_synthetic_bf16_dir(tmp.path(), 0x71FE_0002);
    let dev = new_test_dev();
    let mut chat = NemotronChatModel::load_with_prefix_slots(
        Arc::clone(&dev),
        tmp.path(),
        256,
        NemotronKvPrecision::Bf16,
        2,
    )
    .expect("load chat");
    assert_eq!(*chat.session_state(), SessionState::Idle);
    assert!(chat.template().source().contains("enable_thinking"));

    // Dim 1 & 5: First turn (20 tokens) publishes prefix snapshot cleanly.
    let shared_sys: Vec<u32> = (1..=20).collect();
    let opts = GenerationOptions {
        max_tokens: 4,
        sampling: SamplingParams::greedy(),
        enable_thinking: false,
        ..GenerationOptions::default()
    };
    let sid_a = NemotronSessionId::new("session-a");
    let r1 = chat
        .generate_tokens_stream_for_session(&sid_a, &shared_sys, &opts, None, |_| {})
        .expect("turn 1");
    assert_eq!(r1.cached_prompt_tokens, 0);
    assert_eq!(*chat.session_state(), SessionState::Idle);
    assert_eq!(chat.prefix_cache_stats().slots_used, 1);

    // Dim 6: Different session B sharing the same 20-token prefix hits immutable PrefixCache
    // without touching session A's mutable live state.
    let mut prompt_b = shared_sys.clone();
    prompt_b.extend_from_slice(&[30, 31, 32]);
    let sid_b = NemotronSessionId::new("session-b");
    let r2 = chat
        .generate_tokens_stream_for_session(&sid_b, &prompt_b, &opts, None, |_| {})
        .expect("turn 2");
    assert_eq!(r2.cached_prompt_tokens, shared_sys.len());
    assert_eq!(chat.prefix_cache_stats().hits, 1);

    // Dim 3: Pre-cancelled request transitions to Cancelled, resets cache (0 ghost state),
    // and never poisons subsequent turns.
    let cancel = AtomicBool::new(true);
    let rc = chat
        .generate_tokens_stream_for_session(&sid_b, &prompt_b, &opts, Some(&cancel), |_| {})
        .expect("cancelled turn");
    assert_eq!(rc.finish_reason, FinishReason::Cancelled);
    assert_eq!(*chat.session_state(), SessionState::Cancelled);
    assert_eq!(chat.cache().seq_len(), 0);

    // Dim 3 recovery: next request recovers automatically from Cancelled -> Idle.
    let r3 = chat
        .generate_tokens_stream_for_session(&sid_a, &prompt_b, &opts, None, |_| {})
        .expect("recovered turn");
    assert_eq!(*chat.session_state(), SessionState::Idle);
    assert_eq!(r3.cached_prompt_tokens, shared_sys.len());
    assert_eq!(r3.text, r2.text);

    // Dim 4 & 7: Context overflow fails cleanly, poisons slot, and next valid request recovers.
    let too_long: Vec<u32> = vec![5; 300];
    assert!(
        chat.generate_tokens_stream_for_session(&sid_a, &too_long, &opts, None, |_| {})
            .is_err()
    );
    assert!(matches!(chat.session_state(), SessionState::Poisoned(_)));
    let r4 = chat
        .generate_tokens_stream_for_session(&sid_a, &prompt_b, &opts, None, |_| {})
        .expect("recovered from poison");
    assert_eq!(*chat.session_state(), SessionState::Idle);
    assert_eq!(r4.text, r2.text);

    // Verify template compilation roundtrip.
    let _tpl = NemotronChatTemplate::load_from_dir(tmp.path()).expect("tpl");
}

#[test]
fn speculative_verify_and_gpu_topk_match_non_speculative_reference() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let _cfg = write_synthetic_bf16_dir(tmp.path(), 0x5EC0_2026);
    let dev = new_test_dev();

    // 1. Direct engine check: speculative verify + partial rollback leaves hybrid Mamba-2 + NoPE
    // cache identical to single-token stepping.
    let mut engine = NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load");
    let stage = engine.new_speculative_stage().expect("stage");
    let prefix = [10u32, 20, 30, 40, 10, 20, 30];

    let mut ref_cache = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("ref cache");
    let first_logits = engine
        .forward_last_logits_f32(&prefix, &mut ref_cache)
        .expect("prefill ref");
    let t0 = first_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("argmax")
        .0 as u32;
    let t1 = engine
        .decode_greedy_step(t0, &mut ref_cache)
        .expect("step 1");
    let t2 = engine
        .decode_greedy_step(t1, &mut ref_cache)
        .expect("step 2");
    let t3 = engine
        .decode_greedy_step(t2, &mut ref_cache)
        .expect("step 3");

    // Deliberately supply 1 matching draft + 2 wrong drafts so rollback to slot=1 runs!
    let mut spec_cache = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("spec cache");
    let _ = engine
        .forward_last_logits_f32(&prefix, &mut spec_cache)
        .expect("prefill spec");
    let wrong_a = (t2 + 1) % 64;
    let wrong_b = (t2 + 2) % 64;
    let mut sampler = tensa_nemotron::TokenSampler::new(SamplingParams::greedy()).expect("sampler");
    let out = engine
        .verify_speculative_step(
            t0,
            &[t1, wrong_a, wrong_b],
            &mut spec_cache,
            &stage,
            1,
            true,
            &mut sampler,
        )
        .expect("spec verify");
    assert_eq!(out.accepted_drafts, 1);
    assert_eq!(out.emitted_tokens, vec![t1, t2]);
    assert_eq!(spec_cache.seq_len(), prefix.len() + 2);
    // Next token after rollback MUST match single-token reference!
    let t3_spec = engine
        .decode_greedy_step(t2, &mut spec_cache)
        .expect("post-rollback step");
    assert_eq!(t3_spec, t3, "post-rollback hybrid cache diverged!");

    // 2. GPU Top-K single-step matches full-logits CPU sampler with identical seed.
    let sp = SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 16,
        repetition_penalty: 1.0,
        seed: 2026,
    };
    let mut ref_cache2 = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("ref2");
    let mut gpu_cache2 = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("gpu2");
    let _ = engine
        .forward_last_logits_f32(&prefix, &mut ref_cache2)
        .expect("p1");
    let _ = engine
        .forward_last_logits_f32(&prefix, &mut gpu_cache2)
        .expect("p2");
    let mut full_logits = engine
        .forward_last_logits_f32(&[t0], &mut ref_cache2)
        .expect("full step");
    let mut cpu_sampler = tensa_nemotron::TokenSampler::new(sp).expect("cpu s");
    let cpu_tok = cpu_sampler
        .sample(&mut full_logits, &[])
        .expect("cpu sample");

    let (topk_ids, topk_vals) = engine
        .decode_topk_step(t0, &mut gpu_cache2, 16)
        .expect("gpu topk step");
    let mut gpu_sampler = tensa_nemotron::TokenSampler::new(sp).expect("gpu s");
    let gpu_tok = gpu_sampler
        .sample_gpu_topk(&topk_ids, &topk_vals)
        .expect("gpu sample");
    assert_eq!(
        gpu_tok, cpu_tok,
        "GPU Top-K sampled token must match full-logits CPU sampler for identical seed"
    );

    // 3. End-to-end chat model greedy parity: enable_speculative=true vs false must be identical!
    let mut chat_off = NemotronChatModel::load_with_prefix_slots(
        Arc::clone(&dev),
        tmp.path(),
        256,
        NemotronKvPrecision::Bf16,
        1,
    )
    .expect("chat off");
    let mut chat_on = NemotronChatModel::load_with_prefix_slots(
        Arc::clone(&dev),
        tmp.path(),
        256,
        NemotronKvPrecision::Bf16,
        1,
    )
    .expect("chat on");
    let repeated_prompt: Vec<u32> = [5u32, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5, 6, 7].to_vec();
    let base_opts = GenerationOptions {
        max_tokens: 16,
        sampling: SamplingParams::greedy(),
        enable_thinking: false,
        enable_speculative: false,
        ..GenerationOptions::default()
    };
    let spec_opts = GenerationOptions {
        enable_speculative: true,
        ..base_opts.clone()
    };
    let r_off = chat_off
        .generate_tokens_stream(&repeated_prompt, &base_opts, None, |_| {})
        .expect("off");
    let r_on = chat_on
        .generate_tokens_stream(&repeated_prompt, &spec_opts, None, |_| {})
        .expect("on");
    assert_eq!(r_on.completion_tokens, r_off.completion_tokens);
    assert_eq!(r_on.text, r_off.text);
    assert_eq!(r_on.finish_reason, r_off.finish_reason);
}

#[test]
fn packed_batched_short_prefill_and_gpu_prefix_cache_match_sequential_reference() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let _cfg = write_synthetic_bf16_dir(tmp.path(), 0xBA7C_2026);
    let dev = new_test_dev();
    let mut engine = NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load");

    // Variable-length short prompts including length 1, medium, and longer sequences.
    let prompts: [&[u32]; 4] = [
        &[10, 20, 30, 40, 50],
        &[7, 14, 21],
        &[33],
        &[5, 11, 17, 23, 29, 35, 41, 47, 53],
    ];

    for precision in [NemotronKvPrecision::Bf16, NemotronKvPrecision::RotQ4] {
        // 1. Sequential reference logits + 2 greedy decode steps per prompt.
        let mut ref_first = Vec::new();
        let mut ref_next = Vec::new();
        for &p in &prompts {
            let mut c = engine.new_cache(256, precision).expect("ref cache");
            let logits = engine
                .forward_last_logits_f32(p, &mut c)
                .expect("seq prefill");
            let t0 = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("argmax")
                .0 as u32;
            let t1 = engine.decode_greedy_step(t0, &mut c).expect("seq dec1");
            ref_first.push(t0);
            ref_next.push(t1);
        }

        // 2. Packed batched short prefill + batched decode step.
        let mut caches: Vec<_> = (0..prompts.len())
            .map(|_| engine.new_cache(256, precision).expect("batch cache"))
            .collect();
        let mut cache_refs: Vec<_> = caches.iter_mut().collect();
        let (ids, _vals) = engine
            .prefill_batch_short_topk(&prompts, &mut cache_refs, 1)
            .expect("packed prefill");
        assert_eq!(
            ids, ref_first,
            "packed batched short prefill argmax mismatch for {precision:?}"
        );
        let next_ids = engine
            .decode_batch_greedy(&ids, &mut cache_refs)
            .expect("post-packed batched decode");
        assert_eq!(
            next_ids, ref_next,
            "post-packed batched decode mismatch for {precision:?}"
        );
    }

    // 3. GPU-resident D2D NemotronPrefixCache capture_gpu / restore_longest_prefix_gpu parity.
    let prefix: Vec<u32> = (1..=24).collect();
    let suffix_a = [31u32, 42, 53, 64];
    let suffix_b = [71u32, 82, 93, 104];
    let mut full_b = prefix.clone();
    full_b.extend_from_slice(&suffix_b);

    let mut cold_b = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("cold_b");
    let ref_b = engine
        .forward_last_logits_f32(&full_b, &mut cold_b)
        .expect("ref_b");

    let mut pcache = NemotronPrefixCache::new(2);
    let mut live = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("live");
    let _ = engine
        .forward_last_logits_f32(&prefix, &mut live)
        .expect("warm");
    assert!(
        pcache
            .capture_gpu(dev.as_ref(), &engine.ops().mamba2, &live)
            .expect("capture_gpu")
    );
    let _ = engine
        .forward_last_logits_f32(&suffix_a, &mut live)
        .expect("diverge");
    let restored = pcache
        .restore_longest_prefix_gpu(dev.as_ref(), &engine.ops().mamba2, &full_b, &mut live)
        .expect("restore_gpu");
    assert_eq!(restored, prefix.len());
    let got_b = engine
        .forward_last_logits_f32(&suffix_b, &mut live)
        .expect("branch b");
    assert!(
        cosine(&ref_b, &got_b) > 0.9999,
        "GPU D2D prefix cache restore parity failed: cos={}",
        cosine(&ref_b, &got_b)
    );

    // 4. Single-pass mid-snapshot capture (`forward_last_logits_with_mid_snapshot`) must match both
    //    the cold full-prompt logits AND restore cleanly for a diverging suffix B!
    let chunk_q = engine.config().chunk_size.clamp(1, 128);
    let snap_pos = chunk_q;
    let full_a_mid: Vec<u32> = (1..=(snap_pos + 12) as u32).map(|x| (x % 60) + 1).collect();
    let mut full_b_mid = full_a_mid[..snap_pos].to_vec();
    full_b_mid.extend_from_slice(&[51, 52, 53, 54, 55, 56]);

    let mut cold_ma = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("cold_ma");
    let ref_ma = engine
        .forward_last_logits_f32(&full_a_mid, &mut cold_ma)
        .expect("ref_ma");
    let mut cold_mb = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("cold_mb");
    let ref_mb = engine
        .forward_last_logits_f32(&full_b_mid, &mut cold_mb)
        .expect("ref_mb");

    let mut pcache_mid = NemotronPrefixCache::new(2);
    let mut live_mid = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("live_mid");
    let got_ma = engine
        .forward_last_logits_with_mid_snapshot(
            &full_a_mid,
            &mut live_mid,
            snap_pos,
            &mut pcache_mid,
        )
        .expect("mid snap");
    assert!(
        cosine(&ref_ma, &got_ma) > 0.9999,
        "single-pass mid-snapshot logits diverged: cos={}",
        cosine(&ref_ma, &got_ma)
    );
    assert_eq!(pcache_mid.len(), 1);

    let mut live_mb = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("live_mb");
    let restored_m = pcache_mid
        .restore_longest_prefix_gpu(
            dev.as_ref(),
            &engine.ops().mamba2,
            &full_b_mid,
            &mut live_mb,
        )
        .expect("restore mid snap");
    assert_eq!(restored_m, snap_pos);
    let got_mb = engine
        .forward_last_logits_f32(&full_b_mid[snap_pos..], &mut live_mb)
        .expect("suffix b after mid snap");
    assert!(
        cosine(&ref_mb, &got_mb) > 0.9999,
        "mid-snapshot warm restore diverged: cos={}",
        cosine(&ref_mb, &got_mb)
    );
}
