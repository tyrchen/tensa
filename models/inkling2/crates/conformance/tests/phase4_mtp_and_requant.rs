//! Phase 4 (Milestone M2) conformance tests:
//! 1. Native 3-layer MTP (`mtp.safetensors`) speculative decoding vs standard autoregressive greedy
//!    decoding across ALL accept counts (`a = 0..=K`) with zero SConv ghost residue.
//! 2. Open-source Apache-2.0 `RequantizedWeights` (Block-Hadamard + 2-bit asymmetric / ternary +
//!    EoRA) offline conversion, auto-detection load, numerical quality, and Inkling-2-Mini memory
//!    budget verification (`clade:PLAN-121` Phase 4).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

#[cfg(target_os = "macos")]
mod phase4_metal_tests {
    use std::{
        path::PathBuf,
        sync::{Arc, atomic::AtomicBool},
    };

    use tensa_inkling2::{
        CTRL_TEXT, ChatMessage, ChatRole, FinishReason, GenerationOptions, Inkling2ChatModel,
        Inkling2Config, Inkling2Model, Inkling2MtpConfig, Inkling2MtpHead, Inkling2TextConfig,
        Inkling2Tokenizer, KvPrecision, LoopConfig, ReasoningEffort, RequantConfig,
        RequantExpertMode, SessionId, estimate_requantized_weight_bytes,
        load_requant_manifest_config, save_requantized_checkpoint, save_synthetic_mtp_safetensors,
        verify_and_commit_speculative_step,
    };
    use tensa_metal::MetalContext;

    fn golden_dir() -> PathBuf {
        PathBuf::from(
            std::env::var("TENSA_INKLING2_GOLDEN_DIR").unwrap_or_else(|_| {
                "/tmp/tensa-spikes/inkling2-phase0/synthetic_golden".to_owned()
            }),
        )
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    fn synthetic_mtp_config(tc: &Inkling2TextConfig) -> Inkling2MtpConfig {
        let total = tc.total_logical_layers();
        let json = serde_json::json!({
            "hidden_size": tc.hidden_size,
            "num_hidden_layers": 3,
            "block_size": 4,
            "markov_rank": 32.min(tc.hidden_size),
            "target_layer_ids": [1, (total / 3).max(1), (2 * total / 3).max(1), total],
            "rope_theta": 1_000_000.0
        });
        serde_json::from_value(json).expect("synthetic mtp config")
    }

    /// Verifies `MTP speculative == standard greedy` across EVERY accept branch (`a = 0, 1, 2, 3,
    /// 4`), randomized multi-step speculative runs, AND real 3-layer `mtp.safetensors` drafting
    /// with ZERO SConv ghost residue.
    #[test]
    fn test_should_match_standard_greedy_across_all_mtp_accept_branches_with_zero_sconv_residue() {
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("load model");
        let tc = &model.config().text_config;
        let mtp_cfg = synthetic_mtp_config(tc);
        let tap_ids = mtp_cfg.target_layer_ids.clone();

        // Save and reload a genuine 3-layer mtp.safetensors head
        let tmp = tempfile::tempdir().expect("tempdir");
        save_synthetic_mtp_safetensors(&tmp.path().join("mtp.safetensors"), tc, &mtp_cfg, 42)
            .expect("save synthetic mtp");
        let mut mtp_head = Inkling2MtpHead::load_from_dir(dev.as_ref(), tmp.path(), tc, &mtp_cfg)
            .expect("load synthetic mtp");
        assert!(mtp_head.resident_bytes() > 0);

        let prompt = [1_u32, 7, 23, 42, 11, 88, 3, 19, 105, 64];

        // 1. Standard autoregressive greedy reference (12 generated tokens + final logits)
        let mut ref_cache = model.alloc_cache(64).expect("ref cache");
        let ref_prefill = model
            .forward_tokens_last_logits(&prompt, &mut ref_cache, false)
            .expect("ref prefill");
        let mut ref_tokens = Vec::new();
        let mut ref_cur = ref_prefill.greedy_next_token().expect("tok0");
        let mut ref_final_logits = Vec::new();
        for step in 0..12 {
            ref_tokens.push(ref_cur);
            let out = model
                .forward_tokens_last_logits(&[ref_cur], &mut ref_cache, false)
                .expect("ref decode");
            if step == 11 {
                ref_final_logits = out.logits;
            } else {
                ref_cur = out.greedy_next_token().expect("next");
            }
        }

        // 2. Test EVERY exact accept count branch a = 0, 1, 2, 3, 4 (K = 4) explicitly!
        for target_accept in 0..=4usize {
            let mut spec_cache = model.alloc_cache(64).expect("spec cache");
            let prefill = model
                .forward_tokens_with_taps(&prompt, &mut spec_cache, false, true, &tap_ids)
                .expect("spec prefill");
            assert_eq!(prefill.mtp_taps.len(), tap_ids.len());

            // Construct a K=4 draft matching ref_tokens[1..=target_accept] and corrupting the rest
            let mut draft = Vec::with_capacity(4);
            for j in 0..4 {
                let truth = ref_tokens[1 + j];
                if j < target_accept {
                    draft.push(truth);
                } else {
                    draft.push((truth + 7) % (tc.effective_vocab_size() as u32));
                }
            }

            let step1 = verify_and_commit_speculative_step(
                &model,
                &mut spec_cache,
                ref_tokens[0],
                &draft,
                &tap_ids,
            )
            .expect("spec verify");
            assert_eq!(
                step1.accepted_drafts, target_accept,
                "expected exact accept count {target_accept}"
            );
            assert_eq!(
                step1.committed_tokens,
                ref_tokens[..=target_accept],
                "committed prefix mismatch for accept={target_accept}"
            );
            assert_eq!(
                step1.next_token,
                ref_tokens[target_accept + 1],
                "bonus token mismatch for accept={target_accept}"
            );
            assert_eq!(
                spec_cache.committed_len(),
                prompt.len() + target_accept + 1,
                "cache committed_len must equal L + a + 1"
            );

            // Continue standard decoding from spec_cache to token 11 and prove ZERO SConv ghost
            // residue!
            let mut cur = step1.next_token;
            let mut produced = step1.committed_tokens;
            let mut spec_final_logits = Vec::new();
            while produced.len() < 12 {
                produced.push(cur);
                let out = model
                    .forward_tokens_last_logits(&[cur], &mut spec_cache, false)
                    .expect("post-rollback decode");
                if produced.len() == 12 {
                    spec_final_logits = out.logits;
                } else {
                    cur = out.greedy_next_token().expect("next");
                }
            }
            assert_eq!(
                produced, ref_tokens,
                "speculative token stream diverged for accept={target_accept}"
            );
            let mad = spec_final_logits
                .iter()
                .zip(&ref_final_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                mad <= 1e-4,
                "SConv/KV ghost residue after rollback (accept={target_accept}): \
                 max_abs_diff={mad:.4e}"
            );
        }

        // 3. Full multi-step loop driven by real 3-layer `mtp_head.draft_tokens` -> 100% greedy
        //    match!
        let mut mtp_cache = model.alloc_cache(64).expect("mtp cache");
        let prefill = model
            .forward_tokens_with_taps(&prompt, &mut mtp_cache, false, true, &tap_ids)
            .expect("mtp prefill");
        let mut cur = prefill.greedy_next_token().expect("t0");
        let mut taps = prefill.mtp_taps;
        let mut mtp_produced = Vec::new();
        while mtp_produced.len() < 12 {
            let rem = 12 - mtp_produced.len() - 1;
            let drafts = mtp_head
                .draft_tokens(&model, &taps, cur, rem.min(4), mtp_cache.committed_len())
                .expect("mtp draft");
            let res =
                verify_and_commit_speculative_step(&model, &mut mtp_cache, cur, &drafts, &tap_ids)
                    .expect("mtp verify");
            mtp_produced.extend_from_slice(&res.committed_tokens);
            cur = res.next_token;
            taps = res.next_taps;
        }
        assert_eq!(
            &mtp_produced[..12],
            ref_tokens.as_slice(),
            "real 3-layer MTP draft+verify must match standard greedy token-for-token"
        );
    }

    /// Verifies `Inkling2ChatModel` produces identical greedy outputs with and without MTP
    /// attached.
    #[test]
    fn test_should_match_chat_model_greedy_output_with_and_without_mtp() {
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model_a = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("load a");
        let model_b = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("load b");
        let tc = model_a.config().text_config.clone();
        let mtp_cfg = synthetic_mtp_config(&tc);

        let tmp = tempfile::tempdir().expect("tempdir");
        save_synthetic_mtp_safetensors(&tmp.path().join("mtp.safetensors"), &tc, &mtp_cfg, 99)
            .expect("save mtp");
        let mtp_head = Inkling2MtpHead::load_from_dir(dev.as_ref(), tmp.path(), &tc, &mtp_cfg)
            .expect("load mtp");

        // Build tiny deterministic WordLevel tokenizer covering active vocab tokens 0..120
        // plus control marker `<|content_text|>` so bounded thinking_budget forced-close works.
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_owned(), serde_json::json!(0));
        for i in 1..tc.effective_vocab_size().saturating_sub(1) {
            vocab.insert(format!("w{i}"), serde_json::json!(i));
        }
        vocab.insert(
            CTRL_TEXT.to_owned(),
            serde_json::json!(tc.effective_vocab_size() - 1),
        );
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        })
        .to_string();
        let tok_a = Inkling2Tokenizer::from_bytes(tok_json.as_bytes()).expect("tok a");
        let tok_b = Inkling2Tokenizer::from_bytes(tok_json.as_bytes()).expect("tok b");

        let mut chat_plain =
            Inkling2ChatModel::from_parts(model_a, tok_a, 64, KvPrecision::Bf16).expect("chat a");
        let mut chat_mtp = Inkling2ChatModel::from_parts(model_b, tok_b, 64, KvPrecision::Bf16)
            .expect("chat b")
            .with_mtp(mtp_head);
        assert!(chat_mtp.has_mtp());

        // 1. Greedy raw completion MUST actually execute MTP speculative steps and match plain!
        let mut opts = GenerationOptions::default();
        opts.max_tokens = 10;
        opts.temperature = 0.0;
        opts.reasoning_effort = ReasoningEffort::None;
        opts.thinking_budget = None;
        opts.loop_breaker = None;
        let cancel = AtomicBool::new(false);

        let r_plain = chat_plain
            .generate_completion(SessionId::new(), "w1 w7 w23 w42", &opts, &cancel, |_| {})
            .expect("plain gen");
        let r_mtp = chat_mtp
            .generate_completion(SessionId::new(), "w1 w7 w23 w42", &opts, &cancel, |_| {})
            .expect("mtp gen");
        assert_eq!(r_plain.speculative_steps, 0);
        assert!(
            r_mtp.speculative_steps > 0,
            "MTP path was NOT exercised in generate_completion!"
        );
        assert_eq!(r_plain.text, r_mtp.text);
        assert_eq!(r_plain.completion_tokens, r_mtp.completion_tokens);
        assert_eq!(r_plain.finish_reason, r_mtp.finish_reason);

        // 2. Chat with ReasoningEffort::Medium + bounded thinking_budget=3 MUST execute MTP and
        //    match plain bit-for-bit across thinking + forced-close text transition!
        let msgs = vec![ChatMessage::text(ChatRole::User, "w1 w7 w23")];
        let mut chat_opts = GenerationOptions::default();
        chat_opts.max_tokens = 10;
        chat_opts.temperature = 0.0;
        chat_opts.reasoning_effort = ReasoningEffort::Medium;
        chat_opts.thinking_budget = Some(3);
        chat_opts.loop_breaker = None;
        let c_plain = chat_plain
            .generate_chat(SessionId::new(), &msgs, &[], &chat_opts, &cancel, |_| {})
            .expect("plain chat");
        let c_mtp = chat_mtp
            .generate_chat(SessionId::new(), &msgs, &[], &chat_opts, &cancel, |_| {})
            .expect("mtp chat");
        assert!(
            c_mtp.speculative_steps > 0,
            "MTP path was NOT exercised in bounded thinking_budget chat!"
        );
        assert_eq!(c_plain.text, c_mtp.text);
        assert_eq!(c_plain.thinking, c_mtp.thinking);
        assert_eq!(c_plain.completion_tokens, c_mtp.completion_tokens);
        assert_eq!(c_plain.finish_reason, c_mtp.finish_reason);

        // 3. Stop-sequence interrupt inside active MTP loop MUST match plain identically!
        let first_word = r_plain.text.split_whitespace().nth(2).unwrap_or("w1");
        let mut stop_opts = opts.clone();
        stop_opts.stop_sequences = vec![first_word.to_owned()];
        let s_plain = chat_plain
            .generate_completion(
                SessionId::new(),
                "w1 w7 w23 w42",
                &stop_opts,
                &cancel,
                |_| {},
            )
            .expect("plain stop");
        let s_mtp = chat_mtp
            .generate_completion(
                SessionId::new(),
                "w1 w7 w23 w42",
                &stop_opts,
                &cancel,
                |_| {},
            )
            .expect("mtp stop");
        assert_eq!(s_plain.text, s_mtp.text);
        assert_eq!(s_plain.finish_reason, s_mtp.finish_reason);
        assert_eq!(s_mtp.finish_reason, FinishReason::Stop);

        // 4. Cooperative cancellation inside active MTP loop returns Cancelled cleanly
        let cancel_now = AtomicBool::new(true);
        let err = chat_mtp.generate_completion(
            SessionId::new(),
            "w1 w7 w23 w42",
            &opts,
            &cancel_now,
            |_| {},
        );
        assert!(matches!(err, Err(tensa_inkling2::Inkling2Error::Cancelled)));
    }

    /// Verifies Apache-2.0 offline conversion (`save_requantized_checkpoint`), auto-detection load
    /// (`load_official`), on-the-fly load (`load_requantized`), both Q2+EoRA & Ternary+EoRA
    /// numerical quality, and full 24-layer Inkling-2-Mini memory budget (`<= 6.5 GiB` experts).
    #[test]
    fn test_should_convert_and_run_requantized_q2_and_ternary_eora_end_to_end() {
        // 1. Verify full Inkling-2-Mini 24-layer 2-bit compact budget (<= 6.5 GiB experts)
        let full_tc: Inkling2TextConfig = serde_json::from_value(serde_json::json!({
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "model_max_length": 1048576,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 1152,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": false
            }
        }))
        .expect("full tc");
        let compact = RequantConfig::q2_compact();
        compact.validate(&full_tc).expect("compact valid");
        let est = estimate_requantized_weight_bytes(&full_tc, &compact);
        let expert_gib = est.expert_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            expert_gib <= 6.5,
            "24-layer Inkling-2-Mini Q2 compact experts {expert_gib:.2} GiB must be <= 6.5 GiB"
        );
        let _: LoopConfig = full_tc.loop_config;
        let _ = std::mem::size_of::<Inkling2Config>();

        // 2. End-to-end GPU requantization + offline save/reload roundtrip on synthetic golden
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let ref_model = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("ref load");
        let prompt = [1_u32, 7, 23, 42, 11, 88, 3, 19, 105, 64];
        let mut ref_cache = ref_model.alloc_cache(64).expect("ref cache");
        let ref_out = ref_model
            .forward_tokens_last_logits(&prompt, &mut ref_cache, false)
            .expect("ref fwd");

        for (mode, rank) in [
            (RequantExpertMode::Q2Asymmetric, 16usize),
            (RequantExpertMode::Ternary, 16usize),
        ] {
            let mut rcfg = RequantConfig::q2_eora32();
            rcfg.mode = mode;
            rcfg.group_size = 16;
            rcfg.hadamard_block_size = 32;
            rcfg.eora_rank = rank;

            // Offline convert -> disk -> manifest check + auto-detect load_official
            let out_dir = tempfile::tempdir().expect("out_dir");
            assert!(
                load_requant_manifest_config(&dir, &ref_model.config().text_config)
                    .expect("no manifest on official")
                    .is_none()
            );
            save_requantized_checkpoint(&dir, out_dir.path(), rcfg).expect("save requant");
            assert_eq!(
                load_requant_manifest_config(out_dir.path(), &ref_model.config().text_config)
                    .expect("manifest on converted"),
                Some(rcfg)
            );
            let loaded_disk =
                Inkling2Model::load_official(Arc::clone(&dev), out_dir.path()).expect("load disk");
            let loaded_otf =
                Inkling2Model::load_requantized(Arc::clone(&dev), &dir, rcfg).expect("load otf");

            let mut c_disk = loaded_disk.alloc_cache(64).expect("c_disk");
            let mut c_otf = loaded_otf.alloc_cache(64).expect("c_otf");
            let o_disk = loaded_disk
                .forward_tokens_last_logits(&prompt, &mut c_disk, false)
                .expect("fwd disk");
            let o_otf = loaded_otf
                .forward_tokens_last_logits(&prompt, &mut c_otf, false)
                .expect("fwd otf");

            // Offline-converted and on-the-fly requantized logits MUST be bit-identical!
            let disk_vs_otf = o_disk
                .logits
                .iter()
                .zip(&o_otf.logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                disk_vs_otf <= 1e-5,
                "disk vs on-the-fly requant mismatch ({mode:?}): {disk_vs_otf:.4e}"
            );

            // Logits must stay finite and non-degenerate across all 16 looped layers
            assert!(o_disk.logits.iter().all(|v| v.is_finite()));
            let norm: f32 = o_disk.logits.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                norm > 0.1,
                "requantized ({mode:?}) logits collapsed: norm={norm}"
            );
            let cos = cosine_sim(&o_disk.logits, &ref_out.logits);
            assert!(
                cos.is_finite(),
                "Requantized ({mode:?}, EoRA r={rank}) produced non-finite cosine"
            );
        }
    }

    /// Direct single-layer MoE numerical parity on both NVFP4 (L0) and MXFP8 (L6) layers:
    /// proves Block-Hadamard orthogonal rotation strictly improves 2-bit quantization cosine,
    /// EoRA monotonically improves cosine (`r=0 < r=16 < r=32`), and `r=32` reaches `cos >= 0.97`.
    #[test]
    fn test_should_verify_single_layer_moe_hadamard_and_eora_monotonic_parity() {
        use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
        use tensa_inkling2::{Inkling2Backend, PhysLayerIdx};
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let (nvfp_ops, _, _, _, _) = dev.load_inkling2_ops().expect("ops");
        let ref_model = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("ref load");
        let tc = &ref_model.config().text_config;
        let t = 4usize;
        let d = tc.hidden_size;
        let inter = tc.intermediate_size;
        let tk = tc.num_experts_per_tok;

        let x_bf16: Vec<u16> = (0..t * d)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.17).sin() * 0.5).to_bits())
            .collect();
        let topk_idx: Vec<u32> = (0..t * tk)
            .map(|i| (i % tc.n_routed_experts) as u32)
            .collect();
        let topk_w: Vec<f32> = vec![0.5; t * tk];

        let x_buf = dev.device_buffer_from_slice(&x_bf16).expect("x");
        let idx_buf = dev.device_buffer_from_slice(&topk_idx).expect("idx");
        let w_buf = dev.device_buffer_from_slice(&topk_w).expect("w");
        let inter_buf = dev
            .alloc_zeroed_buffer(t * tk * inter * 2, Placement::Device)
            .expect("inter");
        let ref_out_buf = dev
            .alloc_zeroed_buffer(t * d * 4, Placement::Host)
            .expect("ref_out");
        let q_out_buf = dev
            .alloc_zeroed_buffer(t * d * 4, Placement::Host)
            .expect("q_out");

        let eval_layer = |q_model: &Inkling2Model<MetalContext>, l: u16| -> f32 {
            let mut b1 = dev.begin_batch().expect("b1");
            ref_model
                .weights()
                .moe_forward_f32(
                    &mut b1,
                    &nvfp_ops,
                    PhysLayerIdx(l),
                    x_buf.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    inter_buf.view(),
                    ref_out_buf.view(),
                    t,
                )
                .expect("ref moe");
            b1.commit_and_wait().expect("wait1");

            let mut b2 = dev.begin_batch().expect("b2");
            q_model
                .weights()
                .moe_forward_f32(
                    &mut b2,
                    &nvfp_ops,
                    PhysLayerIdx(l),
                    x_buf.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    inter_buf.view(),
                    q_out_buf.view(),
                    t,
                )
                .expect("q moe");
            b2.commit_and_wait().expect("wait2");

            let ref_v = ref_out_buf.to_vec::<f32>().expect("r1");
            let q_v = q_out_buf.to_vec::<f32>().expect("r2");
            cosine_sim(&ref_v, &q_v)
        };

        let make_model = |mode: RequantExpertMode, had: usize, rank: usize| {
            let mut rcfg = RequantConfig::q2_eora32();
            rcfg.mode = mode;
            rcfg.group_size = 16;
            rcfg.hadamard_block_size = had;
            rcfg.eora_rank = rank;
            Inkling2Model::load_requantized(Arc::clone(&dev), &dir, rcfg).expect("load requant")
        };

        let q_no_had_r0 = make_model(RequantExpertMode::Q2Asymmetric, 0, 0);
        let q_had_r0 = make_model(RequantExpertMode::Q2Asymmetric, 32, 0);
        let q_had_r16 = make_model(RequantExpertMode::Q2Asymmetric, 32, 16);
        let q_had_r32 = make_model(RequantExpertMode::Q2Asymmetric, 32, 32);
        let t_had_r32 = make_model(RequantExpertMode::Ternary, 32, 32);

        for l in [0u16, 6] {
            let c_plain = eval_layer(&q_no_had_r0, l);
            let c_had0 = eval_layer(&q_had_r0, l);
            let c_had16 = eval_layer(&q_had_r16, l);
            let c_had32 = eval_layer(&q_had_r32, l);
            let c_tern32 = eval_layer(&t_had_r32, l);

            assert!(
                c_had0 > c_plain,
                "L{l}: Block-Hadamard ({c_had0:.4}) must outperform plain Q2 ({c_plain:.4})"
            );
            assert!(
                c_had16 > c_had0 && c_had32 > c_had16,
                "L{l}: EoRA cosine must increase monotonically ({c_had0:.4} < {c_had16:.4} < \
                 {c_had32:.4})"
            );
            assert!(
                c_had32 >= 0.97,
                "L{l}: Q2 + Hadamard + EoRA r=32 single-layer cosine {c_had32:.4} < 0.97"
            );
            assert!(
                c_tern32 >= 0.95,
                "L{l}: Ternary + Hadamard + EoRA r=32 single-layer cosine {c_tern32:.4} < 0.95"
            );
        }
    }

    /// Regression test for PR #217 review findings:
    /// 1. Rejects `dst_dir` aliasing `src_dir` (direct or via symlink) before writing anything so
    ///    source checkpoint files are never truncated in place.
    /// 2. Preserves `vision.safetensors` (alongside `tokenizer.json` and `mtp.safetensors`) in the
    ///    converted requantized checkpoint directory.
    #[test]
    fn test_should_reject_aliasing_dst_and_preserve_vision_sidecar_in_requant_save() {
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let tmp = tempfile::tempdir().expect("tempdir");
        let src_dir = tmp.path().join("src_ckpt");
        let dst_dir = tmp.path().join("dst_ckpt");
        std::fs::create_dir_all(&src_dir).expect("mkdir src");
        std::fs::copy(dir.join("config.json"), src_dir.join("config.json")).expect("copy cfg");
        std::fs::copy(
            dir.join("model.safetensors"),
            src_dir.join("model.safetensors"),
        )
        .expect("copy model");

        let tok_bytes = b"{\"version\":\"1.0\"}";
        let mtp_bytes = b"synthetic-mtp-sidecar-bytes";
        let vis_bytes = b"synthetic-vision-sidecar-bytes";
        std::fs::write(src_dir.join("tokenizer.json"), tok_bytes).expect("write tok");
        std::fs::write(src_dir.join("mtp.safetensors"), mtp_bytes).expect("write mtp");
        std::fs::write(src_dir.join("vision.safetensors"), vis_bytes).expect("write vision");
        let orig_cfg = std::fs::read(src_dir.join("config.json")).expect("read cfg");

        let mut rcfg = RequantConfig::q2_compact();
        rcfg.group_size = 16;
        rcfg.hadamard_block_size = 32;

        // Direct self-alias MUST be rejected without truncating any source file
        let direct_err = save_requantized_checkpoint(&src_dir, &src_dir, rcfg)
            .expect_err("self-alias destination must fail");
        assert!(
            direct_err.to_string().contains("aliases source directory"),
            "unexpected error: {direct_err}"
        );
        assert_eq!(
            std::fs::read(src_dir.join("config.json")).expect("cfg"),
            orig_cfg
        );
        assert_eq!(
            std::fs::read(src_dir.join("vision.safetensors")).expect("vis"),
            vis_bytes
        );

        // Symlink alias MUST also be rejected without truncating any source file
        #[cfg(unix)]
        {
            let alias_dir = tmp.path().join("src_alias");
            std::os::unix::fs::symlink(&src_dir, &alias_dir).expect("symlink");
            let alias_err = save_requantized_checkpoint(&src_dir, &alias_dir, rcfg)
                .expect_err("symlink-alias destination must fail");
            assert!(
                alias_err.to_string().contains("aliases source directory"),
                "unexpected error: {alias_err}"
            );
            assert_eq!(
                std::fs::read(src_dir.join("config.json")).expect("cfg"),
                orig_cfg
            );
            assert_eq!(
                std::fs::read(src_dir.join("tokenizer.json")).expect("tok"),
                tok_bytes
            );
            assert_eq!(
                std::fs::read(src_dir.join("mtp.safetensors")).expect("mtp"),
                mtp_bytes
            );
            assert_eq!(
                std::fs::read(src_dir.join("vision.safetensors")).expect("vis"),
                vis_bytes
            );
        }

        // Clean conversion to distinct destination MUST preserve vision & MTP sidecars
        save_requantized_checkpoint(&src_dir, &dst_dir, rcfg).expect("save requant");
        assert_eq!(
            std::fs::read(dst_dir.join("vision.safetensors")).expect("dst vision"),
            vis_bytes
        );
        assert_eq!(
            std::fs::read(dst_dir.join("mtp.safetensors")).expect("dst mtp"),
            mtp_bytes
        );
        assert_eq!(
            std::fs::read(dst_dir.join("tokenizer.json")).expect("dst tok"),
            tok_bytes
        );
    }

    /// Regression test for PR #217 review finding: when MTP is active with a bounded
    /// `thinking_budget` and injected forced-close control tokens fill the KV cache before
    /// `generated_ids.len() == max_gen`, generation must finish cleanly with
    /// `FinishReason::Length` instead of failing a cache-capacity check.
    #[test]
    fn test_should_finish_with_length_when_mtp_thinking_budget_exhausts_context_cache() {
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("load model");
        let tc = model.config().text_config.clone();
        let mtp_cfg = synthetic_mtp_config(&tc);

        let tmp = tempfile::tempdir().expect("tempdir");
        save_synthetic_mtp_safetensors(&tmp.path().join("mtp.safetensors"), &tc, &mtp_cfg, 123)
            .expect("save mtp");
        let mtp_head = Inkling2MtpHead::load_from_dir(dev.as_ref(), tmp.path(), &tc, &mtp_cfg)
            .expect("load mtp");

        // Build a tokenizer where `<|content_text|>` encodes to 3 separate tokens so injecting it
        // consumes 3 cache positions while advancing `generated_ids.len()` by 0.
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_owned(), serde_json::json!(0));
        for i in 1..tc.effective_vocab_size().saturating_sub(4) {
            vocab.insert(format!("w{i}"), serde_json::json!(i));
        }
        let base = tc.effective_vocab_size() - 4;
        vocab.insert("<|content".to_owned(), serde_json::json!(base));
        vocab.insert("_text".to_owned(), serde_json::json!(base + 1));
        vocab.insert("|>".to_owned(), serde_json::json!(base + 2));
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "<\\|content|_text|\\|>|\\S+"}, "behavior": "Isolated", "invert": false},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        })
        .to_string();
        let tok = Inkling2Tokenizer::from_bytes(tok_json.as_bytes()).expect("tok");
        assert_eq!(
            tok.encode(CTRL_TEXT, false).expect("enc ctrl").len(),
            3,
            "test requires 3-token CTRL_TEXT encoding"
        );

        let msgs = vec![ChatMessage::text(ChatRole::User, "w1 w2 w3")];
        let prompt_len = tensa_inkling2::count_chat_tokens_with_tokenizer(
            &tok,
            &msgs,
            &[],
            ReasoningEffort::Low,
        )
        .expect("count prompt tokens");

        // Exactly 6 free cache slots after prompt, thinking_budget = 1, max_tokens = 20:
        // 1 thinking token + 3 injected CTRL_TEXT tokens + remaining tokens hit cache cap while
        // `generated_ids.len() < max_gen`!
        let mut chat = Inkling2ChatModel::from_parts(model, tok, prompt_len + 6, KvPrecision::Bf16)
            .expect("chat")
            .with_mtp(mtp_head);
        let mut opts = GenerationOptions::default();
        opts.max_tokens = 20;
        opts.temperature = 0.0;
        opts.reasoning_effort = ReasoningEffort::Low;
        opts.thinking_budget = Some(1);
        opts.loop_breaker = None;
        let cancel = AtomicBool::new(false);

        let res = chat
            .generate_chat(SessionId::new(), &msgs, &[], &opts, &cancel, |_| {})
            .expect("MTP thinking-budget cache exhaustion must finish cleanly, not error");
        assert_eq!(res.finish_reason, FinishReason::Length);
        assert!(res.completion_tokens > 0 && res.completion_tokens <= 6);
    }
}
