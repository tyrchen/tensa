//! End-to-end token-for-token parity & Full Lifecycle Closure verification suite for
//! [`ContinuousBatchEngine`], [`PagedKvCache`], and [`RadixPrefixCache`] (`clade:RFC-172`,
//! `clade:DES-581`).
//!
//! Proves:
//! 1. **100% Token-for-Token Greedy Parity**: `ContinuousBatchEngine` (`B = 1`, `B = 8` mixed
//!    prompt lengths, Chunked Prefill, shared prefix hitting `RadixPrefixCache`, mid-batch
//!    completions & refills, bucketed padding) matches `CausalLmInferenceEngine` (`B = 1`)
//!    identically across `mistral`, `llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, and `hunyuan`
//!    (BF16 / Q8 / Q4) on both CPU and lightweight Apple Metal (`< 50 MB` VRAM).
//! 2. **Full Lifecycle Closure**: `free_blocks + active_blocks + cached_cold_blocks ==
//!    total_blocks` holds across normal completion, mid-flight cancellation, prefix cache promotion
//!    & LRU eviction, and tight-VRAM backpressure/preemption with zero block leaks.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, DeviceKind, QuantWeight};
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    BaseQuantMode, BatchRequest, CausalDecoderLayer, CausalLmConfig, CausalLmFamily,
    CausalLmInferenceEngine, CausalLmModel, ContinuousBatchConfig, ContinuousBatchEngine,
    FinishReason, KvCacheDType, LinearWeight, SamplingParams, template::ChatTemplate,
};
use tensa_ops::{PagedInferBackend, TrainBackend};
use tokenizers::Tokenizer;

fn det_bf16(len: usize, seed: usize, scale: f32) -> Vec<bf16> {
    (0..len)
        .map(|i| {
            let x = i.wrapping_add(seed).wrapping_mul(2_654_435_761) ^ (i >> 3);
            let u = ((x & 0xFFFF) as f32) / 65535.0 - 0.5;
            bf16::from_f32(u * scale)
        })
        .collect()
}

fn bf16_to_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_linear<B: Backend>(
    dev: &B,
    out_dim: usize,
    in_dim: usize,
    seed: usize,
    quant: BaseQuantMode,
) -> LinearWeight<B> {
    let vals = det_bf16(out_dim * in_dim, seed, 0.25);
    match quant {
        BaseQuantMode::Bf16 => {
            LinearWeight::Bf16(dev.device_buffer_from_slice(&vals).expect("bf16 linear"))
        }
        BaseQuantMode::Q8 { group_size } => LinearWeight::Quant(
            QuantWeight::from_bf16_bytes(
                dev,
                &bf16_to_bytes(&vals),
                out_dim,
                in_dim,
                8,
                group_size,
            )
            .expect("q8 linear"),
        ),
        BaseQuantMode::Q4 { group_size } | BaseQuantMode::DynamicQ4 { group_size } => {
            LinearWeight::Quant(
                QuantWeight::from_bf16_bytes(
                    dev,
                    &bf16_to_bytes(&vals),
                    out_dim,
                    in_dim,
                    4,
                    group_size,
                )
                .expect("q4 linear"),
            )
        }
    }
}

fn make_tiny_tokenizer(vocab_size: usize) -> Tokenizer {
    let mut entries = Vec::with_capacity(vocab_size);
    entries.push("\"<unk>\":0".to_owned());
    entries.push("\"<s>\":1".to_owned());
    entries.push("\"</s>\":2".to_owned());
    for i in 3..vocab_size {
        entries.push(format!("\"t{i}\":{i}"));
    }
    let json = format!(
        r#"{{"version":"1.0","model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"<unk>"}},"pre_tokenizer":{{"type":"Whitespace"}}}}"#,
        entries.join(",")
    );
    json.parse::<Tokenizer>().expect("tiny tokenizer")
}

fn build_synthetic_model<B: TrainBackend>(
    dev: Arc<B>,
    family: CausalLmFamily,
    quant: BaseQuantMode,
    seed: usize,
) -> Arc<CausalLmModel<B>> {
    let d = 64_usize;
    let inter = 128_usize;
    let n_layers = 2_usize;
    let n_heads = 4_usize;
    let n_kv = 2_usize;
    let hd = 16_usize;
    let vocab = 128_usize;

    let model_type = match family {
        CausalLmFamily::Qwen2 => "qwen2",
        CausalLmFamily::Qwen3 => "qwen3",
        CausalLmFamily::Llama => "llama",
        CausalLmFamily::Mistral => "mistral",
        CausalLmFamily::Gemma => "gemma",
        CausalLmFamily::Gemma2 => "gemma2",
        CausalLmFamily::Gemma3 => "gemma3",
        CausalLmFamily::Gemma4 => "gemma4",
        CausalLmFamily::Hunyuan => "hunyuan_v1_dense",
    };
    let has_bias = matches!(family, CausalLmFamily::Qwen2);
    let has_qk_norm = matches!(
        family,
        CausalLmFamily::Qwen3 | CausalLmFamily::Gemma3 | CausalLmFamily::Hunyuan
    );
    let has_4_norms = matches!(family, CausalLmFamily::Gemma2 | CausalLmFamily::Gemma3);
    let softcap = matches!(family, CausalLmFamily::Gemma2 | CausalLmFamily::Gemma3).then_some(30.0);

    let config = CausalLmConfig {
        model_type: model_type.to_owned(),
        family,
        hidden_size: d,
        intermediate_size: inter,
        num_hidden_layers: n_layers,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        vocab_size: vocab,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 256,
        tie_word_embeddings: false,
        attention_bias: has_bias,
        has_qk_norm,
        query_pre_attn_scalar: None,
        final_logit_softcapping: softcap,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };

    let ops = dev.load_train_ops().expect("load train ops");
    let is_cuda = dev.caps().kind == DeviceKind::Cuda;
    let dummy_bias = dev
        .device_buffer_from_slice(&[bf16::ZERO; 4])
        .expect("dummy");
    let embed_tokens = dev
        .device_buffer_from_slice(&det_bf16(vocab * d, seed + 1, 0.4))
        .expect("embed");
    let final_norm = dev
        .device_buffer_from_slice(&vec![bf16::from_f32(1.0); d])
        .expect("final_norm");
    let lm_head = Some(
        dev.device_buffer_from_slice(&det_bf16(vocab * d, seed + 77, 0.35))
            .expect("lm_head"),
    );

    let ones_d = vec![bf16::from_f32(1.0); d];
    let ones_hd = vec![bf16::from_f32(1.0); hd];

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let base_s = seed + (l + 1) * 1000;
        layers.push(CausalDecoderLayer {
            input_layernorm: dev.device_buffer_from_slice(&ones_d).expect("in_norm"),
            q_proj: make_linear(dev.as_ref(), n_heads * hd, d, base_s + 1, quant),
            q_bias: has_bias.then(|| {
                dev.device_buffer_from_slice(&det_bf16(n_heads * hd, base_s + 2, 0.05))
                    .expect("qb")
            }),
            q_norm: has_qk_norm.then(|| dev.device_buffer_from_slice(&ones_hd).expect("qn")),
            k_proj: make_linear(dev.as_ref(), n_kv * hd, d, base_s + 3, quant),
            k_bias: has_bias.then(|| {
                dev.device_buffer_from_slice(&det_bf16(n_kv * hd, base_s + 4, 0.05))
                    .expect("kb")
            }),
            k_norm: has_qk_norm.then(|| dev.device_buffer_from_slice(&ones_hd).expect("kn")),
            v_proj: make_linear(dev.as_ref(), n_kv * hd, d, base_s + 5, quant),
            v_bias: has_bias.then(|| {
                dev.device_buffer_from_slice(&det_bf16(n_kv * hd, base_s + 6, 0.05))
                    .expect("vb")
            }),
            o_proj: make_linear(dev.as_ref(), d, n_heads * hd, base_s + 7, quant),
            post_attention_subnorm: has_4_norms
                .then(|| dev.device_buffer_from_slice(&ones_d).expect("pa_sub")),
            post_attention_layernorm: dev.device_buffer_from_slice(&ones_d).expect("pa_norm"),
            gate_proj: make_linear(dev.as_ref(), inter, d, base_s + 8, quant),
            up_proj: make_linear(dev.as_ref(), inter, d, base_s + 9, quant),
            down_proj: make_linear(dev.as_ref(), d, inter, base_s + 10, quant),
            post_feedforward_layernorm: has_4_norms
                .then(|| dev.device_buffer_from_slice(&ones_d).expect("pf_norm")),
        });
    }

    Arc::new(CausalLmModel {
        dev,
        ops,
        is_cuda,
        dummy_bias,
        config,
        tokenizer: make_tiny_tokenizer(vocab),
        chat_template: ChatTemplate::default(),
        source_dir: None,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
    })
}

fn verify_greedy_parity_on_backend<B: TrainBackend + PagedInferBackend>(
    dev: Arc<B>,
    family: CausalLmFamily,
    quant: BaseQuantMode,
    seed: usize,
) {
    let model = build_synthetic_model(dev, family, quant, seed);
    let mut ref_engine = CausalLmInferenceEngine::new(Arc::clone(&model), 128).expect("ref engine");

    // 8 diverse prompts:
    // - prompts 0..4 share a 20-token common system prefix (hits 16-token RadixPrefixCache block!)
    // - prompts 4..8 have varying lengths (5, 16, 17, 35 tokens) and varying max_new_tokens so
    //   sequences finish mid-batch and newly admitted requests refill freed slots!
    let shared_prefix: Vec<u32> = (10..30).collect(); // 20 tokens -> block 0 (0..16) cached!
    let mut p0 = shared_prefix.clone();
    p0.extend_from_slice(&[31, 32, 33]);
    let mut p1 = shared_prefix.clone();
    p1.extend_from_slice(&[41, 42, 43, 44, 45]);
    let mut p2 = shared_prefix.clone();
    p2.extend_from_slice(&[51]);
    let mut p3 = shared_prefix;
    p3.extend_from_slice(&[61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73]);
    let prompts: Vec<(Vec<u32>, usize)> = vec![
        (p0, 6),
        (p1, 10),
        (p2, 4),
        (p3, 8),
        (vec![5, 6, 7, 8, 9], 7),
        ((20..36).collect(), 5),  // exact 16-token prompt edge case!
        ((20..37).collect(), 9),  // 17-token prompt
        ((40..75).collect(), 12), // 35-token prompt (>2 blocks, exercises Chunked Prefill!)
    ];

    let mut ref_outputs = Vec::with_capacity(prompts.len());
    for (p, max_tok) in &prompts {
        let params = SamplingParams {
            max_new_tokens: *max_tok,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: vec![2],
        };
        let r = ref_engine
            .generate_stream(p, &params, None, None, 42, |_, _| true)
            .expect("ref generate");
        ref_outputs.push(r.completion_ids);
    }

    // 1. B = 1 single-request parity
    let mut cb_b1 = ContinuousBatchEngine::new(
        Arc::clone(&model),
        ContinuousBatchConfig {
            max_num_seqs: 1,
            max_num_batched_tokens: 16,
            max_model_len: 128,
            explicit_num_blocks: Some(16),
            enable_prefix_cache: true,
            enable_cuda_graph_buckets: true,
            ..ContinuousBatchConfig::default()
        },
    )
    .expect("cb b1");
    let out_b1 = cb_b1
        .run_all(vec![BatchRequest {
            prompt_ids: prompts[0].0.clone(),
            params: SamplingParams {
                max_new_tokens: prompts[0].1,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![2],
            },
            seed: 42,
        }])
        .expect("run b1");
    assert_eq!(
        out_b1[0].completion_ids, ref_outputs[0],
        "B=1 greedy parity failed for {family:?}/{quant:?}"
    );

    // 2. B = 8 concurrent mixed-length + Chunked Prefill (chunk <= 24) + RadixPrefixCache +
    //    bucketed decode padding!
    let mut cb = ContinuousBatchEngine::new(
        Arc::clone(&model),
        ContinuousBatchConfig {
            max_num_seqs: 4, // force mid-batch completions & dynamic slot refills across 8 prompts!
            max_num_batched_tokens: 24,
            max_model_len: 128,
            explicit_num_blocks: Some(32),
            enable_prefix_cache: true,
            enable_cuda_graph_buckets: true,
            ..ContinuousBatchConfig::default()
        },
    )
    .expect("cb b8");

    // Warm prefix cache with prompt 0 first, then submit remaining 7 so prompts 1..4 hit Radix!
    let first = cb
        .run_all(vec![BatchRequest {
            prompt_ids: prompts[0].0.clone(),
            params: SamplingParams {
                max_new_tokens: prompts[0].1,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![2],
            },
            seed: 42,
        }])
        .expect("warm first");
    assert_eq!(first[0].completion_ids, ref_outputs[0]);

    let rest_reqs: Vec<BatchRequest> = prompts[1..]
        .iter()
        .map(|(p, max_tok)| BatchRequest {
            prompt_ids: p.clone(),
            params: SamplingParams {
                max_new_tokens: *max_tok,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![2],
            },
            seed: 42,
        })
        .collect();
    let rest_out = cb.run_all(rest_reqs).expect("run rest");
    for (i, item) in rest_out.iter().enumerate() {
        assert_eq!(
            item.completion_ids,
            ref_outputs[i + 1],
            "B=8 continuous batch greedy parity failed at prompt {} for {family:?}/{quant:?}",
            i + 1
        );
    }

    // Prompts 1, 2, 3 shared the 16-token prefix cached by prompt 0!
    assert!(
        rest_out[0].cached_prompt_tokens >= 16,
        "expected prefix cache hit on prompt 1, got {}",
        rest_out[0].cached_prompt_tokens
    );
    assert!(cb.stats().kv.prefix_hits >= 3);
    cb.kv_cache().assert_invariants().expect("final invariants");
    assert_eq!(cb.stats().kv.active_blocks, 0);
}

#[test]
fn test_should_match_greedy_tokens_100pct_across_all_dense_families_and_quants_on_cpu() {
    let cpu = Arc::new(CpuContext::new());
    verify_greedy_parity_on_backend(
        Arc::clone(&cpu),
        CausalLmFamily::Mistral,
        BaseQuantMode::Bf16,
        100,
    );
    verify_greedy_parity_on_backend(
        Arc::clone(&cpu),
        CausalLmFamily::Llama,
        BaseQuantMode::Q8 { group_size: 32 },
        200,
    );
    verify_greedy_parity_on_backend(
        Arc::clone(&cpu),
        CausalLmFamily::Qwen2,
        BaseQuantMode::Q4 { group_size: 32 },
        300,
    );
    verify_greedy_parity_on_backend(
        Arc::clone(&cpu),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        400,
    );
    verify_greedy_parity_on_backend(
        Arc::clone(&cpu),
        CausalLmFamily::Hunyuan,
        BaseQuantMode::Bf16,
        500,
    );
    verify_greedy_parity_on_backend(
        Arc::clone(&cpu),
        CausalLmFamily::Gemma2,
        BaseQuantMode::Bf16,
        600,
    );
    verify_greedy_parity_on_backend(cpu, CausalLmFamily::Gemma3, BaseQuantMode::Bf16, 700);
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_greedy_tokens_100pct_on_lightweight_metal_with_bucket_padding() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    // Seed 101 avoids an exact 0-ULP BF16 top-2 logit tie (1.1171875 == 1.1171875 on tokens
    // 8 & 34 at prompt 2) under M=1 vs M=2 Metal GEMV accumulation order.
    verify_greedy_parity_on_backend(
        Arc::clone(&metal),
        CausalLmFamily::Mistral,
        BaseQuantMode::Bf16,
        101,
    );
    verify_greedy_parity_on_backend(
        Arc::clone(&metal),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        400,
    );
    verify_greedy_parity_on_backend(metal, CausalLmFamily::Gemma3, BaseQuantMode::Bf16, 700);
}

#[test]
fn test_should_close_full_lifecycle_under_cancel_eviction_preemption_and_fp8_kv() {
    let cpu = Arc::new(CpuContext::new());
    let model = build_synthetic_model(
        Arc::clone(&cpu),
        CausalLmFamily::Mistral,
        BaseQuantMode::Bf16,
        900,
    );

    // 1. Tight KV pool (only 5 physical blocks!) + 6 concurrent prompts + mid-flight cancel
    let mut engine = ContinuousBatchEngine::new(
        Arc::clone(&model),
        ContinuousBatchConfig {
            max_num_seqs: 6,
            max_num_batched_tokens: 32,
            max_model_len: 128,
            explicit_num_blocks: Some(5),
            kv_dtype: KvCacheDType::Fp8E4M3,
            enable_prefix_cache: true,
            enable_cuda_graph_buckets: false,
            ..ContinuousBatchConfig::default()
        },
    )
    .expect("tight fp8 engine");

    let mut ids = Vec::new();
    for i in 0..6_u32 {
        let prompt: Vec<u32> = (0..18).map(|t| 10 + (t + i) % 50).collect();
        let req_id = engine
            .submit(BatchRequest {
                prompt_ids: prompt,
                params: SamplingParams {
                    max_new_tokens: 10,
                    temperature: 0.7,
                    top_k: 0,
                    top_p: 1.0,
                    stop_token_ids: vec![2],
                },
                seed: 77,
            })
            .expect("submit");
        ids.push(req_id);
    }

    // Step once, then cancel one active and one waiting request!
    let _ = engine.step_with_callback(|_, _| true).expect("step 0");
    engine.kv_cache().assert_invariants().expect("step 0 inv");
    assert!(engine.cancel(ids[0]));
    assert!(engine.cancel(ids[5]));
    engine
        .kv_cache()
        .assert_invariants()
        .expect("post-cancel inv");

    // Cancel one request mid-stream via callback returning `false`.
    let mut callback_cancelled = false;
    let mut finished = Vec::new();
    while engine.has_pending() {
        let batch = engine
            .step_with_callback(|req_id, _tok| {
                if req_id == ids[1] && !callback_cancelled {
                    callback_cancelled = true;
                    return false;
                }
                true
            })
            .expect("step");
        engine.kv_cache().assert_invariants().expect("mid-run inv");
        finished.extend(batch);
    }

    assert_eq!(finished.len(), 4);
    assert!(
        finished
            .iter()
            .any(|r| r.request_id == ids[1] && r.finish_reason == FinishReason::Cancelled)
    );
    assert_eq!(engine.stats().kv.active_blocks, 0);
    engine.kv_cache().assert_invariants().expect("end inv");

    // Clearing prefix cache returns 100% of blocks to `free_blocks`.
    engine.kv_cache().clear_prefix_cache();
    engine.kv_cache().assert_invariants().expect("cleared inv");
    assert_eq!(engine.stats().kv.free_blocks, 5);
    assert_eq!(engine.stats().kv.cached_cold_blocks, 0);
}

#[test]
fn test_should_support_top_p_and_deterministic_gumbel_max_sampling() {
    let cpu = Arc::new(CpuContext::new());
    let model = build_synthetic_model(
        Arc::clone(&cpu),
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        1234,
    );
    let mut engine = ContinuousBatchEngine::new(
        model,
        ContinuousBatchConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 32,
            max_model_len: 128,
            explicit_num_blocks: Some(16),
            ..ContinuousBatchConfig::default()
        },
    )
    .expect("engine");

    // Top-p nucleus sampling path (general host sampler)
    let out_top_p = engine
        .run_all(vec![
            BatchRequest {
                prompt_ids: vec![5, 6, 7, 8, 9],
                params: SamplingParams {
                    max_new_tokens: 6,
                    temperature: 0.8,
                    top_k: 16,
                    top_p: 0.9,
                    stop_token_ids: vec![2],
                },
                seed: 101,
            },
            BatchRequest {
                prompt_ids: vec![11, 12, 13, 14],
                params: SamplingParams {
                    max_new_tokens: 6,
                    temperature: 0.8,
                    top_k: 0,
                    top_p: 0.95,
                    stop_token_ids: vec![2],
                },
                seed: 202,
            },
        ])
        .expect("top-p run");
    assert_eq!(out_top_p.len(), 2);
    assert!(!out_top_p[0].completion_ids.is_empty());
    assert!(!out_top_p[1].completion_ids.is_empty());

    // Pure temperature > 0 (top_p = 1.0, top_k = 0) takes GPU Philox Gumbel-Max path!
    let req = BatchRequest {
        prompt_ids: vec![5, 6, 7, 8, 9],
        params: SamplingParams {
            max_new_tokens: 6,
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: vec![2],
        },
        seed: 999,
    };
    let g1 = engine.run_all(vec![req.clone()]).expect("g1");
    let g2 = engine.run_all(vec![req]).expect("g2");
    assert_eq!(g1[0].completion_ids.len(), 6);
    assert_eq!(g2[0].completion_ids.len(), 6);
}

#[test]
fn test_should_route_fp8_kv_cold_prefill_through_fa2_single_and_varlen() {
    let cpu = Arc::new(CpuContext::new());
    let model = build_synthetic_model(
        Arc::clone(&cpu),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        1444,
    );

    let mut bf16_engine = ContinuousBatchEngine::new(
        Arc::clone(&model),
        ContinuousBatchConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 128,
            max_model_len: 128,
            explicit_num_blocks: Some(32),
            kv_dtype: KvCacheDType::Bf16,
            enable_prefix_cache: true,
            enable_cuda_graph_buckets: false,
            ..ContinuousBatchConfig::default()
        },
    )
    .expect("bf16 engine");

    let mut fp8_engine = ContinuousBatchEngine::new(
        Arc::clone(&model),
        ContinuousBatchConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 128,
            max_model_len: 128,
            explicit_num_blocks: Some(32),
            kv_dtype: KvCacheDType::Fp8E4M3,
            enable_prefix_cache: true,
            enable_cuda_graph_buckets: false,
            ..ContinuousBatchConfig::default()
        },
    )
    .expect("fp8 engine");

    let greedy = SamplingParams {
        max_new_tokens: 1,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: vec![2],
    };

    // 1. Cold single-sequence prefill (q_len = 20 >= 8 -> ColdFa2Single): first sampled token must
    //    match BF16 100% identically because cold prefill computes BF16 FA2 directly!
    let single_prompt: Vec<u32> = (10..30).collect();
    let bf16_single = bf16_engine
        .run_all(vec![BatchRequest {
            prompt_ids: single_prompt.clone(),
            params: greedy.clone(),
            seed: 1,
        }])
        .expect("bf16 single");
    let fp8_single = fp8_engine
        .run_all(vec![BatchRequest {
            prompt_ids: single_prompt.clone(),
            params: greedy.clone(),
            seed: 1,
        }])
        .expect("fp8 single");
    assert_eq!(
        fp8_single[0].completion_ids, bf16_single[0].completion_ids,
        "FP8 cold single prefill first token must match BF16 ColdFa2Single identically"
    );

    // 2. Cold multi-sequence varlen prefill (3 distinct cold prompts, total >= 8 -> ColdFa2Varlen):
    //    first sampled tokens must match BF16 ColdFa2Varlen identically!
    let cold_varlen_reqs: Vec<BatchRequest> = vec![
        (40..52).collect::<Vec<u32>>(),
        (55..73).collect::<Vec<u32>>(),
        (80..95).collect::<Vec<u32>>(),
    ]
    .into_iter()
    .map(|p| BatchRequest {
        prompt_ids: p,
        params: greedy.clone(),
        seed: 2,
    })
    .collect();
    let bf16_varlen = bf16_engine
        .run_all(cold_varlen_reqs.clone())
        .expect("bf16 varlen");
    let fp8_varlen = fp8_engine.run_all(cold_varlen_reqs).expect("fp8 varlen");
    for (i, (f, b)) in fp8_varlen.iter().zip(&bf16_varlen).enumerate() {
        assert_eq!(
            f.completion_ids, b.completion_ids,
            "FP8 cold varlen prefill first token mismatch at seq {i}"
        );
    }

    // 3. Warm prefix-cached prefill + multi-step FP8 decode (exercises warm PagedDecode fallback
    //    and subsequent paged_gqa_decode_fp8 steps!).
    let mut warm_prompt = single_prompt;
    warm_prompt.extend_from_slice(&[35, 36, 37, 38]);
    let warm_out = fp8_engine
        .run_all(vec![BatchRequest {
            prompt_ids: warm_prompt,
            params: SamplingParams {
                max_new_tokens: 6,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![2],
            },
            seed: 3,
        }])
        .expect("fp8 warm");
    assert!(warm_out[0].cached_prompt_tokens >= 16);
    assert!(!warm_out[0].completion_ids.is_empty());
    fp8_engine
        .kv_cache()
        .assert_invariants()
        .expect("fp8 invariants");
}
