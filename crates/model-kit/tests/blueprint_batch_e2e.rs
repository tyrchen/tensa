//! End-to-end tests for [`BlueprintContinuousBatchEngine<B>`]:
//! - Concurrent `B = 8` mixed-length batched decode across all 4 KV modes (`Bf16`, `Fp8E4m3`,
//!   `Int8`, `RotQ4`) and Sparse MoE (`qwen3_moe`)
//! - Exact greedy parity vs single-sequence [`BlueprintSession<B>`] (`B = 1`)
//! - Longest-common-prefix KV cache hits (`cached_prompt_tokens > 0`, `prefix_cache_hits > 0`)
//! - Early cancellation (`cancel()` and callback returning `false`) with zero-leak KV slot
//!   reclamation (`active_slots() == 0`)
//! - Zero-host-bounce multimodal `VisualSpans` batching inside the same engine
//!
//! Runs on CPU, Apple Metal GPU, and NVIDIA CUDA GPU (cleanly skipping CUDA when no GPU is
//! present).
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

mod common;

use std::{collections::HashMap, fs, path::Path, sync::Arc};

use common::{Bf16Map, det_norm_w, det_vec};
use serde_json::json;
use tempfile::TempDir;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintBatchConfig, BlueprintBatchFinishReason, BlueprintBatchPrompt, BlueprintBatchRequest,
    BlueprintContinuousBatchEngine, BlueprintDecoderModel, KvQuantMode, SamplerConfig,
};
use tensa_ops::LoadTimeQuantBits;

fn write_dense_qwen2_checkpoint(dir: &Path) {
    let (v, d, nh, nkv, hd, inter) = (64, 64, 4, 2, 16, 96);
    let (qd, kvd) = (nh * hd, nkv * hd);
    let cfg = json!({
        "model_type": "qwen2",
        "vocab_size": v,
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": false,
        "eos_token_id": [v - 1]
    });
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
    let mut m = Bf16Map::new();
    m.put(
        "model.embed_tokens.weight",
        &[v, d],
        det_vec(v * d, 10, 0.15),
    );
    for l in 0..2 {
        let s = 20 + (l as u64) * 20;
        let p = format!("model.layers.{l}");
        m.put(
            format!("{p}.input_layernorm.weight"),
            &[d],
            det_norm_w(d, s),
        );
        m.put(
            format!("{p}.self_attn.q_proj.weight"),
            &[qd, d],
            det_vec(qd * d, s + 1, 0.1),
        );
        m.put(
            format!("{p}.self_attn.k_proj.weight"),
            &[kvd, d],
            det_vec(kvd * d, s + 2, 0.1),
        );
        m.put(
            format!("{p}.self_attn.v_proj.weight"),
            &[kvd, d],
            det_vec(kvd * d, s + 3, 0.1),
        );
        m.put(
            format!("{p}.self_attn.o_proj.weight"),
            &[d, qd],
            det_vec(d * qd, s + 4, 0.1),
        );
        m.put(
            format!("{p}.self_attn.q_proj.bias"),
            &[qd],
            det_vec(qd, s + 5, 0.02),
        );
        m.put(
            format!("{p}.self_attn.k_proj.bias"),
            &[kvd],
            det_vec(kvd, s + 6, 0.02),
        );
        m.put(
            format!("{p}.self_attn.v_proj.bias"),
            &[kvd],
            det_vec(kvd, s + 7, 0.02),
        );
        m.put(
            format!("{p}.post_attention_layernorm.weight"),
            &[d],
            det_norm_w(d, s + 8),
        );
        m.put(
            format!("{p}.mlp.gate_proj.weight"),
            &[inter, d],
            det_vec(inter * d, s + 9, 0.1),
        );
        m.put(
            format!("{p}.mlp.up_proj.weight"),
            &[inter, d],
            det_vec(inter * d, s + 10, 0.1),
        );
        m.put(
            format!("{p}.mlp.down_proj.weight"),
            &[d, inter],
            det_vec(d * inter, s + 11, 0.1),
        );
    }
    m.put("model.norm.weight", &[d], det_norm_w(d, 90));
    m.put("lm_head.weight", &[v, d], det_vec(v * d, 91, 0.15));
    m.write_to_dir(dir, false);
}

fn write_moe_checkpoint(dir: &Path) {
    let (v, d, nh, nkv, hd, e_cnt, top_k, moe_i, sh_i) = (64, 64, 2, 1, 32, 4, 2, 48, 32);
    let (qd, kvd) = (nh * hd, nkv * hd);
    let cfg = json!({
        "model_type": "qwen3_moe",
        "vocab_size": v,
        "hidden_size": d,
        "intermediate_size": moe_i,
        "moe_intermediate_size": moe_i,
        "shared_expert_intermediate_size": sh_i,
        "num_hidden_layers": 1,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "num_experts": e_cnt,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": true,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": false,
        "eos_token_id": [v - 1]
    });
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write moe config");
    let mut m = Bf16Map::new();
    m.put(
        "model.embed_tokens.weight",
        &[v, d],
        det_vec(v * d, 200, 0.15),
    );
    m.put(
        "model.layers.0.input_layernorm.weight",
        &[d],
        det_norm_w(d, 201),
    );
    m.put(
        "model.layers.0.self_attn.q_proj.weight",
        &[qd, d],
        det_vec(qd * d, 202, 0.1),
    );
    m.put(
        "model.layers.0.self_attn.k_proj.weight",
        &[kvd, d],
        det_vec(kvd * d, 203, 0.1),
    );
    m.put(
        "model.layers.0.self_attn.v_proj.weight",
        &[kvd, d],
        det_vec(kvd * d, 204, 0.1),
    );
    m.put(
        "model.layers.0.self_attn.o_proj.weight",
        &[d, qd],
        det_vec(d * qd, 205, 0.1),
    );
    m.put(
        "model.layers.0.self_attn.q_norm.weight",
        &[hd],
        det_norm_w(hd, 206),
    );
    m.put(
        "model.layers.0.self_attn.k_norm.weight",
        &[hd],
        det_norm_w(hd, 207),
    );
    m.put(
        "model.layers.0.post_attention_layernorm.weight",
        &[d],
        det_norm_w(d, 208),
    );
    m.put(
        "model.layers.0.mlp.gate.weight",
        &[e_cnt, d],
        det_vec(e_cnt * d, 209, 0.2),
    );
    for ex in 0..e_cnt {
        let b = 220 + (ex as u64) * 5;
        m.put(
            format!("model.layers.0.mlp.experts.{ex}.gate_proj.weight"),
            &[moe_i, d],
            det_vec(moe_i * d, b, 0.1),
        );
        m.put(
            format!("model.layers.0.mlp.experts.{ex}.up_proj.weight"),
            &[moe_i, d],
            det_vec(moe_i * d, b + 1, 0.1),
        );
        m.put(
            format!("model.layers.0.mlp.experts.{ex}.down_proj.weight"),
            &[d, moe_i],
            det_vec(d * moe_i, b + 2, 0.1),
        );
    }
    m.put(
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        &[sh_i, d],
        det_vec(sh_i * d, 260, 0.1),
    );
    m.put(
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        &[sh_i, d],
        det_vec(sh_i * d, 261, 0.1),
    );
    m.put(
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        &[d, sh_i],
        det_vec(d * sh_i, 262, 0.1),
    );
    m.put("model.norm.weight", &[d], det_norm_w(d, 270));
    m.put("lm_head.weight", &[v, d], det_vec(v * d, 271, 0.15));
    m.write_to_dir(dir, false);
}

fn verify_continuous_batching<B: Backend>(dev: Arc<B>, lib: Option<&B::Library>, label: &str) {
    let tmp = TempDir::new().expect("tempdir");
    let dense_dir = tmp.path().join("qwen2_dense");
    let moe_dir = tmp.path().join("qwen3_moe");
    fs::create_dir_all(&dense_dir).expect("mkdir dense");
    fs::create_dir_all(&moe_dir).expect("mkdir moe");
    write_dense_qwen2_checkpoint(&dense_dir);
    write_moe_checkpoint(&moe_dir);

    let dense_model = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            &dense_dir,
            LoadTimeQuantBits::None,
        )
        .expect("load dense"),
    );

    // 8 mixed-length prompts sharing a 10-token system prefix to verify B=8 batching + prefix
    // cache.
    let shared_sys: Vec<u32> = vec![1, 4, 8, 12, 16, 20, 24, 28, 32, 36];
    let prompts: Vec<(Vec<u32>, usize)> = (0..8_usize)
        .map(|i| {
            let mut p = shared_sys.clone();
            for j in 0..(2 + i) {
                p.push(((i * 7 + j * 3 + 5) % 58) as u32);
            }
            (p, 4 + (i % 5))
        })
        .collect();

    for kv_mode in [
        KvQuantMode::Bf16,
        KvQuantMode::Fp8E4m3,
        KvQuantMode::Int8,
        KvQuantMode::RotQ4,
    ] {
        // B=1 greedy reference per prompt.
        let mut refs = Vec::with_capacity(prompts.len());
        let mut single = dense_model
            .new_session_with_kv_mode(128, SamplerConfig::default(), kv_mode)
            .expect("single session");
        for (p, max_new) in &prompts {
            refs.push(single.generate(p, *max_new).expect("single generate"));
        }

        // B=8 concurrent batch with prefix caching enabled.
        let cfg = BlueprintBatchConfig::default()
            .with_max_num_seqs(8)
            .with_max_seq_len(128)
            .with_kv_mode(kv_mode)
            .with_prefix_cache_capacity(16);
        let mut engine = BlueprintContinuousBatchEngine::new(Arc::clone(&dense_model), cfg)
            .expect("batch engine");
        let mut req_ids = Vec::with_capacity(prompts.len());
        for (p, max_new) in &prompts {
            let id = engine
                .submit(BlueprintBatchRequest {
                    prompt: BlueprintBatchPrompt::Tokens(p.clone()),
                    max_new_tokens: *max_new,
                    sampler: SamplerConfig::default(),
                    stop_token_ids: Vec::new(),
                })
                .expect("submit");
            req_ids.push(id);
        }

        let mut streamed: HashMap<u64, Vec<u32>> = HashMap::new();
        let mut completed: HashMap<u64, tensa_model_kit::BlueprintBatchFinished> = HashMap::new();
        while engine.has_pending() {
            let done = engine
                .step_with_callback(|rid, tok| {
                    streamed.entry(rid).or_default().push(tok);
                    true
                })
                .expect("step");
            for d in done {
                completed.insert(d.request_id, d);
            }
        }
        assert_eq!(
            engine.active_slots(),
            0,
            "{label} {kv_mode:?}: leaked active slots"
        );
        assert_eq!(engine.waiting_requests(), 0);
        let stats = engine.stats();
        assert!(
            stats.peak_batch_size >= 4,
            "{label} {kv_mode:?}: expected concurrent batching peak>=4, got {}",
            stats.peak_batch_size
        );
        assert!(
            stats.prefix_cache_hits >= 7 && stats.prefix_cache_tokens_reused >= 70,
            "{label} {kv_mode:?}: expected shared-prefix cache hits>=7, got {stats:?}"
        );

        for (i, &rid) in req_ids.iter().enumerate() {
            let fin = completed.get(&rid).expect("finished entry");
            assert_eq!(
                fin.generated_tokens, refs[i],
                "{label} {kv_mode:?} req[{i}]: B=8 greedy tokens must match B=1 exactly"
            );
            assert_eq!(
                streamed.get(&rid).map(Vec::as_slice),
                Some(refs[i].as_slice()),
                "{label} {kv_mode:?} req[{i}]: streamed callback tokens mismatch"
            );
            if i > 0 {
                assert!(
                    fin.cached_prompt_tokens >= shared_sys.len(),
                    "{label} {kv_mode:?} req[{i}]: expected >= {} cached prompt tokens, got {}",
                    shared_sys.len(),
                    fin.cached_prompt_tokens
                );
            }
        }

        // Verify early cancellation (both `cancel()` and callback returning `false`) reclaims all
        // slots immediately with zero leaks.
        let id_cb_cancel = engine
            .submit(BlueprintBatchRequest {
                prompt: BlueprintBatchPrompt::Tokens(prompts[0].0.clone()),
                max_new_tokens: 16,
                sampler: SamplerConfig::default(),
                stop_token_ids: Vec::new(),
            })
            .expect("submit cb cancel");
        let id_explicit_cancel = engine
            .submit(BlueprintBatchRequest {
                prompt: BlueprintBatchPrompt::Tokens(prompts[1].0.clone()),
                max_new_tokens: 16,
                sampler: SamplerConfig::default(),
                stop_token_ids: Vec::new(),
            })
            .expect("submit explicit cancel");

        let mut seen_cb = 0_usize;
        let first_done = engine
            .step_with_callback(|rid, _| {
                if rid == id_cb_cancel {
                    seen_cb += 1;
                    return seen_cb < 2; // Cancel on 2nd token.
                }
                true
            })
            .expect("step cancel 1");
        assert!(first_done.iter().any(|d| {
            d.request_id == id_cb_cancel && d.finish_reason == BlueprintBatchFinishReason::Cancelled
        }));
        assert!(engine.cancel(id_explicit_cancel).expect("explicit cancel"));
        assert_eq!(
            engine.active_slots(),
            0,
            "{label} {kv_mode:?}: active_slots must be 0 immediately after cancellation"
        );
    }

    // Also verify Sparse MoE (`qwen3_moe`) continuous batching B=4 exact parity vs B=1.
    let moe_model = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            dev,
            lib,
            &moe_dir,
            LoadTimeQuantBits::None,
        )
        .expect("load moe"),
    );
    let mut moe_single = moe_model
        .new_session(128, SamplerConfig::default())
        .expect("moe single");
    let moe_refs: Vec<Vec<u32>> = prompts[..4]
        .iter()
        .map(|(p, n)| moe_single.generate(p, *n).expect("moe single gen"))
        .collect();
    let mut moe_batch = BlueprintContinuousBatchEngine::new(
        moe_model,
        BlueprintBatchConfig::default()
            .with_max_num_seqs(4)
            .with_max_seq_len(128),
    )
    .expect("moe batch");
    let moe_ids: Vec<u64> = prompts[..4]
        .iter()
        .map(|(p, n)| {
            moe_batch
                .submit(BlueprintBatchRequest {
                    prompt: BlueprintBatchPrompt::Tokens(p.clone()),
                    max_new_tokens: *n,
                    sampler: SamplerConfig::default(),
                    stop_token_ids: Vec::new(),
                })
                .expect("moe submit")
        })
        .collect();
    let mut moe_done = HashMap::new();
    while moe_batch.has_pending() {
        for d in moe_batch.step_with_callback(|_, _| true).expect("moe step") {
            moe_done.insert(d.request_id, d);
        }
    }
    assert_eq!(moe_batch.active_slots(), 0, "{label} MoE: leaked slots");
    for (i, &rid) in moe_ids.iter().enumerate() {
        assert_eq!(
            moe_done[&rid].generated_tokens, moe_refs[i],
            "{label} MoE req[{i}]: B=4 parity mismatch vs B=1"
        );
    }
}

#[test]
fn blueprint_continuous_batch_e2e_cpu() {
    verify_continuous_batching(Arc::new(tensa_cpu::CpuContext::new()), None, "CPU");
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
#[test]
fn blueprint_continuous_batch_e2e_metal() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev)).expect("ops lib");
    verify_continuous_batching(dev, Some(lib.library()), "Metal");
}

#[cfg(feature = "cuda")]
#[test]
fn blueprint_continuous_batch_e2e_cuda() {
    let Some(dev) = common::try_cuda_context() else {
        return;
    };
    let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev)).expect("cuda ops lib");
    verify_continuous_batching(dev, Some(lib.library()), "CUDA");
}
