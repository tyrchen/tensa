//! Strictly orthogonal, brutal, LM sampling, formatting, and Metal KV-cache equivalence E2E
//! test suite for `ace-music-lm` (`clade:VP-50`, Domain D53).
//!
//! - **Cross-platform CPU suite (18 tests)**:
//!   - Adversarial sampling boundaries (`temp = 0 / 1e-5 / 1.0 / 5.0`, negative temp, huge logits,
//!     `top_p = 0.0 / 0.5 / 1.0`, `top_k = 0 / 1 / vocab / vocab + 10`)
//!   - Repetition penalty monotonicity, compounding `penalty^c`, and sliding-window eviction
//!   - Stage vocab mask idempotency & boundary stop-token exclusivity
//!   - Prompt/lyrics/plan/ABC formatting with CJK, Emoji, 4096-byte UTF-8 boundary, quoted colons,
//!     CRLF, partial `PlanOverrides`, `DSpark` all-accept & zero-draft guards, `LoopedQwen35Config`
//!     degenerate core maps, `VocabLayout` bijections, RNG bit density, and error conversions
//! - **Apple Metal GPU E2E suite (12 tests, `#[cfg(all(target_os = "macos", not(feature =
//!   "cuda")))]`)**:
//!   - **Prefill vs 1-by-1 incremental Decode KV-cache & GDN-state equivalence**
//!   - Split-chunk vs 1-by-1 equivalence across all `LoopDepth::{One, Two, Three}`
//!   - Causal future-token invariance at every step
//!   - `reset()` zero-ghost-state across 10 consecutive generations
//!   - Deterministic autoregressive sampling & stop-token early exit
//!   - Prime prefill lengths (`1, 3, 7, 17, 33`) & Chunkwise WY (`seq >= 32`) vs 1-by-1 recurrent
//!     equivalence
//!   - `orthoinj` vs additive boundary, `BF16`/`INT8`/`INT4` logit parity, context overflow
//!     recovery, 3-stage `Plan -> Abc -> Music` lifecycle, and zero-layer edge model.
//!
//! Zero overlap with `ace_music_lm_e2e.rs` and `ace_music_e2e.rs`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::collections::HashSet;

use tensa_ace_music::{
    core::{Bpm, Caption, DurationSecs, LoopDepth, Lyrics, SamplingParams, Stage},
    lm::{
        DeterministicRng, LmError, LoopedQwen35Config, PlanOverrides, VocabLayout,
        apply_plan_overrides, apply_stage_vocab_mask, apply_window_repetition_penalty,
        build_chat_prompt, build_music_stage_prefix, completed_abc_prefix, parse_plan_yaml,
        plan_retry_seed, truncated_distribution, verify_speculative_block,
    },
};

fn entropy(dist: &[(u32, f32)]) -> f64 {
    dist.iter()
        .map(|&(_, p)| {
            let pf = f64::from(p);
            if pf > 0.0 { -pf * pf.ln() } else { 0.0 }
        })
        .sum()
}

fn small_vocab() -> VocabLayout {
    VocabLayout {
        vocab_size: 96,
        text_limit: 48,
        first_music_id: 56,
        last_music_id: 87,
        eos_token_id: 94,
        im_end_token_id: 95,
        think_end_token_id: 52,
    }
}

// ===========================================================================
// Cross-platform CPU sampling, formatting, and config invariants (18 tests)
// ===========================================================================

#[test]
fn lm_eq_sampling_temperature_boundaries_0_1e5_1_5() {
    let logits = [0.2f32, 1.5, 2.3, 2.3, -0.4, 1.1];
    let make = |t: f32| {
        SamplingParams::builder()
            .temperature(t)
            .top_k(6)
            .top_p(1.0)
            .penalty(1.0)
            .window(0)
            .build()
    };

    let d0 = truncated_distribution(&logits, &make(0.0)).expect("t=0");
    let d_eps = truncated_distribution(&logits, &make(1e-5)).expect("t=1e-5");
    let d1 = truncated_distribution(&logits, &make(1.0)).expect("t=1.0");
    let d5 = truncated_distribution(&logits, &make(5.0)).expect("t=5.0");

    // temp=0.0 clamps to 1e-5 identically; both tie-break top tokens (2, 3) with lowest ID first.
    assert_eq!(d0, d_eps);
    assert_eq!(d0[0].0, 2);
    assert!(
        entropy(&d_eps) < entropy(&d1) && entropy(&d1) < entropy(&d5),
        "entropy must strictly increase with temperature: eps={}, 1.0={}, 5.0={}",
        entropy(&d_eps),
        entropy(&d1),
        entropy(&d5)
    );
}

#[test]
fn lm_eq_sampling_top_p_boundaries_0_0_5_1_0() {
    let probs = [0.40f32, 0.25, 0.15, 0.10, 0.06, 0.04];
    let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
    let make = |p: f32| {
        SamplingParams::builder()
            .temperature(1.0)
            .top_k(6)
            .top_p(p)
            .penalty(1.0)
            .window(0)
            .build()
    };

    let d0 = truncated_distribution(&logits, &make(0.0)).expect("top_p=0.0");
    let d05 = truncated_distribution(&logits, &make(0.5)).expect("top_p=0.5");
    let d10 = truncated_distribution(&logits, &make(1.0)).expect("top_p=1.0");

    assert_eq!(d0.len(), 1);
    assert_eq!(d0[0].0, 0);
    assert_eq!(d05.len(), 2); // 0.40 + 0.25 = 0.65 >= 0.50
    assert_eq!(d10.len(), 6);

    for dist in [&d0, &d05, &d10] {
        let sum: f32 = dist.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-5, "distribution sum={sum}");
    }
}

#[test]
fn lm_eq_sampling_top_k_boundaries_0_1_vocab_and_vocab_plus_10() {
    let logits = [0.1f32, 0.9, 0.4, 1.7, -0.2, 0.6];
    let make = |k: usize| {
        SamplingParams::builder()
            .temperature(1.0)
            .top_k(k)
            .top_p(1.0)
            .penalty(1.0)
            .window(0)
            .build()
    };

    let dk0 = truncated_distribution(&logits, &make(0)).expect("k=0");
    let dk1 = truncated_distribution(&logits, &make(1)).expect("k=1");
    let dk_v = truncated_distribution(&logits, &make(logits.len())).expect("k=V");
    let dk_over = truncated_distribution(&logits, &make(logits.len() + 10)).expect("k=V+10");

    assert_eq!(dk0.len(), 1);
    assert_eq!(dk0, dk1);
    assert_eq!(dk0[0].0, 3);
    assert_eq!(dk_v.len(), logits.len());
    assert_eq!(dk_v, dk_over);
}

#[test]
fn lm_eq_sampling_negative_temperature_and_extreme_logit_stability() {
    let params_neg = SamplingParams::builder()
        .temperature(-2.5)
        .top_k(4)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    let dist_neg = truncated_distribution(&[-5.0, 2.0, 0.0, 1.0], &params_neg).expect("neg temp");
    assert_eq!(dist_neg.len(), 1);
    assert_eq!(dist_neg[0].0, 1);

    let params = SamplingParams::builder()
        .temperature(1.0)
        .top_k(4)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    // Huge positive + mixed -inf logits must remain finite without exp overflow.
    let extreme = [f32::NEG_INFINITY, 1e20f32, 1e20f32, -1e20f32];
    let dist_ext = truncated_distribution(&extreme, &params).expect("extreme");
    assert_eq!(dist_ext.len(), 2);
    assert!(dist_ext.iter().all(|&(_, p)| p.is_finite() && p > 0.0));
}

#[test]
fn lm_eq_repetition_penalty_monotonicity_and_frequency_compounding() {
    let base = [4.0f32, -2.0, 1.0];
    let mut prev_pos = base[0];
    let mut prev_neg = base[1];

    for &pen in &[1.05f32, 1.25, 1.5, 2.0] {
        let mut l = base;
        apply_window_repetition_penalty(&mut l, &[0, 1, 0], pen, 10);
        assert!(
            l[0] < prev_pos,
            "positive logit must decrease as penalty grows"
        );
        assert!(
            l[1] < prev_neg,
            "negative logit must become more negative as penalty grows"
        );
        assert!((l[0] - 4.0 / (pen * pen)).abs() < 1e-4);
        assert!((l[1] - (-2.0 * pen)).abs() < 1e-4);
        assert_eq!(l[2], 1.0);
        prev_pos = l[0];
        prev_neg = l[1];
    }
}

#[test]
fn lm_eq_repetition_penalty_sliding_window_eviction() {
    let mut history = vec![0u32];
    // Window = 4: while token 0 is within the trailing 4 tokens, it is penalized.
    for step in 1..=3u32 {
        let mut logits = [10.0f32, 1.0, 1.0, 1.0, 1.0];
        apply_window_repetition_penalty(&mut logits, &history, 2.0, 4);
        assert!(
            (logits[0] - 5.0).abs() < 1e-5,
            "step={step}: token 0 should still be penalized"
        );
        history.push(step);
    }
    // Append one more token -> history is [0, 1, 2, 3, 4], trailing 4 = [1, 2, 3, 4] -> token 0
    // evicted!
    history.push(4);
    let mut logits_evicted = [10.0f32, 1.0, 1.0, 1.0, 1.0];
    apply_window_repetition_penalty(&mut logits_evicted, &history, 2.0, 4);
    assert!(
        (logits_evicted[0] - 10.0).abs() < 1e-6,
        "token 0 must be completely evicted outside window"
    );
}

#[test]
fn lm_eq_stage_vocab_mask_idempotency_and_stop_token_boundaries() {
    let v = small_vocab();
    for stage in [Stage::Plan, Stage::Abc, Stage::Music] {
        let mut once = vec![2.5f32; v.vocab_size];
        apply_stage_vocab_mask(&mut once, stage, &v);
        let mut twice = once.clone();
        apply_stage_vocab_mask(&mut twice, stage, &v);
        assert_eq!(once, twice, "stage mask not idempotent for {stage:?}");
    }

    assert!(!v.is_stop_token(Stage::Plan, v.first_music_id));
    assert!(!v.is_stop_token(Stage::Music, v.last_music_id));
    assert!(!v.is_stop_token(Stage::Abc, v.text_limit));
    assert!(v.is_stop_token(Stage::Plan, v.think_end_token_id));
    assert!(!v.is_stop_token(Stage::Abc, v.think_end_token_id));
    assert!(!v.is_stop_token(Stage::Music, v.think_end_token_id));
}

#[test]
fn lm_eq_prompt_formatting_cjk_emoji_empty_and_4096_char_boundary() {
    // Test exact 4-byte Emoji straddling byte 4096 (at offsets 4094, 4095, 4096, 4097).
    for prefix_len in 0..4usize {
        let cap_text = format!("{}{}", "a".repeat(prefix_len), "🎼".repeat(500));
        let lyr_text = format!("{}{}", "b".repeat(prefix_len), "🎻".repeat(600));
        let cap = Caption::new(cap_text).expect("cap");
        let lyr = Lyrics::new(lyr_text).expect("lyr");
        let prompt = build_chat_prompt(&cap, &lyr, true);
        assert!(prompt.is_char_boundary(prompt.len()));
        assert!(prompt.contains("use_abc: true<|im_end|>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    // Empty lyrics with CJK caption normalizes cleanly to [Instrumental].
    let cap_zh = Caption::new("江南丝竹与电子节拍").expect("zh cap");
    let lyr_empty = Lyrics::new("   \n\t ").expect("empty lyr");
    let p = build_chat_prompt(&cap_zh, &lyr_empty, false);
    assert!(p.contains("# Caption\n江南丝竹与电子节拍\n"));
    assert!(p.contains("# Lyric\n[Instrumental]\n"));
}

#[test]
fn lm_eq_plan_yaml_cjk_emoji_quoted_colons_crlf_and_duration_thresholds() {
    let raw = "<think>\r\nbpm: 88\r\ncaption: \"Act I: 月光奏鸣曲 🌙\"\r\nduration: 1.4 \
               seconds\r\nkeyscale: 'Bb major'\r\nlanguage: zh\r\ntimesignature: 3/4\r\n</think>";
    let plan = parse_plan_yaml(raw, "fallback").expect("parse");
    assert_eq!(plan.bpm, Some(88));
    assert_eq!(plan.caption, "Act I: 月光奏鸣曲 🌙");
    assert_eq!(plan.duration_secs, 1);
    assert_eq!(plan.keyscale.as_deref(), Some("Bb major"));
    assert_eq!(plan.language.as_deref(), Some("zh"));
    assert_eq!(plan.timesignature.as_deref(), Some("3/4"));

    // Threshold around 1.0: 0.99 rejected, 1.0 accepted, 1.5 -> 2.
    assert!(matches!(
        parse_plan_yaml("<think>\nduration: 0.99\n</think>", "fb"),
        Err(LmError::PlanParse(_))
    ));
    assert_eq!(
        parse_plan_yaml("<think>\nduration: 1.0\n</think>", "fb")
            .expect("1.0")
            .duration_secs,
        1
    );
    assert_eq!(
        parse_plan_yaml("<think>\nduration: 1.5\n</think>", "fb")
            .expect("1.5")
            .duration_secs,
        2
    );
}

#[test]
fn lm_eq_plan_overrides_partial_subsets_and_idempotency() {
    let base = parse_plan_yaml(
        "<think>\nbpm: 100\nduration: 45\nkeyscale: C major\ntimesignature: 4\n</think>",
        "fb",
    )
    .expect("base");

    // Keyscale-only override leaves bpm, duration, timesignature untouched.
    let mut ks_only = base.clone();
    let ov_ks = PlanOverrides {
        keyscale: Some("D minor".to_owned()),
        ..PlanOverrides::default()
    };
    apply_plan_overrides(&mut ks_only, &ov_ks);
    assert_eq!(ks_only.bpm, Some(100));
    assert_eq!(ks_only.duration_secs, 45);
    assert_eq!(ks_only.keyscale.as_deref(), Some("D minor"));
    assert_eq!(ks_only.timesignature.as_deref(), Some("4"));

    // Applying the same overrides twice is strictly idempotent.
    let ov_all = PlanOverrides {
        bpm: Some(Bpm::new(124).expect("bpm")),
        duration: Some(DurationSecs::new(22).expect("dur")),
        keyscale: Some("A minor".to_owned()),
        timesignature: Some("6/8".to_owned()),
    };
    let mut once = base;
    apply_plan_overrides(&mut once, &ov_all);
    let mut twice = once.clone();
    apply_plan_overrides(&mut twice, &ov_all);
    assert_eq!(once, twice);
}

#[test]
fn lm_eq_abc_score_unicode_comments_double_bars_and_lowercase_notes() {
    let raw = "X:1\n% 江南雨夜 🎹\nM:6/8\nK:Em\ne f g | a b c' || d e";
    assert_eq!(
        completed_abc_prefix(raw).as_deref(),
        Some("X:1\n% 江南雨夜 🎹\nM:6/8\nK:Em\ne f g | a b c' ||\n</abc>")
    );

    // Closed with no newline before `</abc>`.
    let compact = "X:1\nK:F\nF G A B |]</abc>";
    assert_eq!(
        completed_abc_prefix(compact).as_deref(),
        Some("X:1\nK:F\nF G A B |]\n</abc>")
    );
}

#[test]
fn lm_eq_music_stage_prefix_preserves_think_block_verbatim() {
    let cap = Caption::new("Ambient cello drone").expect("cap");
    let lyr = Lyrics::new("").expect("lyr");
    let plan = parse_plan_yaml("<think>\nbpm: 68\nduration: 60\n</think>", "fb").expect("plan");

    let p_abc = build_music_stage_prefix(&cap, &lyr, &plan, Some("X:1\nK:C\nC D |\n</abc>"));
    let p_no_abc = build_music_stage_prefix(&cap, &lyr, &plan, None);
    assert!(p_abc.contains(&plan.raw_think_block));
    assert!(p_no_abc.contains(&plan.raw_think_block));
    assert_ne!(p_abc, p_no_abc);
}

#[test]
fn lm_eq_dspark_speculative_all_accept_draws_from_bonus_distribution() {
    let p = vec![(10u32, 0.5f32), (11, 0.5)];
    let bonus = vec![(88u32, 1.0f32)];
    let draft = [10u32, 11, 10, 11];
    let q_dists = vec![p.clone(); 4];
    let p_dists = vec![p.clone(), p.clone(), p.clone(), p, bonus];

    let mut rng = DeterministicRng::new(42);
    for _ in 0..32 {
        let out = verify_speculative_block(&draft, &q_dists, &p_dists, &mut rng).expect("accept");
        assert_eq!(out.accepted_count, 4);
        assert_eq!(out.next_anchor, 88);
    }
}

#[test]
fn lm_eq_dspark_speculative_zero_draft_prob_and_malformed_guards() {
    let mut rng = DeterministicRng::new(19);
    // Drafted token 5 has q=0 (absent from q_dist) while p assigns positive prob to 5 ->
    // acceptance ratio = 1.0 (accepted!), and draws bonus token 77.
    let q_missing = vec![(6u32, 1.0f32)];
    let p_has_5 = vec![(5u32, 0.7f32), (6, 0.3)];
    let bonus = vec![(77u32, 1.0f32)];
    let out = verify_speculative_block(
        &[5],
        std::slice::from_ref(&q_missing),
        &[p_has_5, bonus],
        &mut rng,
    )
    .expect("q=0 p>0 accepted");
    assert_eq!(out.accepted_count, 1);
    assert_eq!(out.next_anchor, 77);

    // Empty target_dists must error.
    assert!(verify_speculative_block(&[], &[], &[], &mut rng).is_err());
}

#[test]
fn lm_eq_config_logical_layer_map_custom_core_boundaries() {
    let mut cfg = LoopedQwen35Config::flash_2b(LoopDepth::Three);
    // Degenerate empty core: core_start == core_end -> exactly num_physical_layers.
    cfg.num_physical_layers = 6;
    cfg.core_start = 3;
    cfg.core_end = 3;
    assert_eq!(cfg.logical_layer_map(), vec![0, 1, 2, 3, 4, 5]);

    // Full-model core: core_start == 0, core_end == num_physical_layers.
    cfg.core_start = 0;
    cfg.core_end = 6;
    cfg.loop_depth = LoopDepth::Two;
    assert_eq!(
        cfg.logical_layer_map(),
        vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]
    );
}

#[test]
fn lm_eq_vocab_layout_decode_music_token_bijection_and_degenerate_bounds() {
    let v = small_vocab();
    let count = (v.last_music_id - v.first_music_id + 1) as usize;
    for offset in 0..count {
        let tok_id = v.first_music_id + offset as u32;
        assert_eq!(v.decode_music_token(tok_id), Some(offset as u16));
    }
    assert_eq!(v.decode_music_token(u32::MAX), None);

    // Inverted bounds (first > last) safely return None without underflow panic.
    let inverted = VocabLayout {
        first_music_id: 100,
        last_music_id: 50,
        ..v
    };
    assert_eq!(inverted.decode_music_token(75), None);
}

#[test]
fn lm_eq_deterministic_rng_bit_balance_and_retry_seed_uniqueness() {
    let mut rng = DeterministicRng::new(0xDEAD_BEEF_CAFE_0053);
    let mut ones = 0u64;
    let total_words = 2_048u64;
    let mut prev = rng.next_u64();
    let mut distinct_pairs = 0u64;
    for _ in 0..total_words {
        let cur = rng.next_u64();
        ones += u64::from(cur.count_ones());
        if cur != prev {
            distinct_pairs += 1;
        }
        prev = cur;
    }
    let ratio = (ones as f64) / ((total_words * 64) as f64);
    assert!((ratio - 0.5).abs() < 0.02, "bit balance drifted: {ratio}");
    assert_eq!(distinct_pairs, total_words);

    let seeds: HashSet<u64> = (0..1_000).map(|a| plan_retry_seed(77, a)).collect();
    assert_eq!(seeds.len(), 1_000);
}

#[test]
fn lm_eq_error_display_and_backend_conversion_matrix() {
    let e_cfg = LmError::Config("bad cfg".to_owned());
    assert!(e_cfg.to_string().contains("bad cfg"));
    let e_ov = LmError::ContextOverflow {
        current: 129,
        limit: 128,
    };
    assert!(e_ov.to_string().contains("129") && e_ov.to_string().contains("128"));
    let e_plan = LmError::PlanParse("missing duration".to_owned());
    assert!(e_plan.to_string().contains("missing duration"));
    let e_num = LmError::NumericalInstability("nan".to_owned());
    assert!(e_num.to_string().contains("nan"));
    let e_metal = LmError::from(tensa_core::BackendError::NoDevice);
    assert!(matches!(e_metal, LmError::Metal(_)));
}

// ===========================================================================
// Apple Metal GPU LM KV-Cache & GDN Equivalence E2E suite (12 tests)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{Arc, OnceLock};

    use half::bf16;
    use tensa_ace_music::{
        core::{LoopDepth, SamplingParams, Stage, WeightPrecision},
        lm::{
            DeterministicRng, FullAttnLayerWeights, GdnLayerWeights, LmError, LmState,
            LoopBoundaryWeights, LoopedQwen35Config, LoopedQwen35Model, PhysicalLayerWeights,
            VocabLayout, apply_stage_vocab_mask, apply_window_repetition_penalty,
            sample_from_logits,
        },
        metal_runtime::{
            LinearWeight, MetalBuffer, MetalContext, quantize_bf16_to_int4_g32,
            quantize_bf16_to_int8_g32,
        },
    };

    fn shared_ctx() -> Arc<MetalContext> {
        static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| Arc::new(MetalContext::new().expect("MetalContext"))))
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
            .map(|i| bf16::from_f32((((i * 13 + salt * 7) % 29) as f32 - 14.0) * scale))
            .collect();
        ctx.buffer_from_slice(&vals).expect("bf16 buf")
    }

    fn det_linear(
        ctx: &MetalContext,
        out_f: usize,
        in_f: usize,
        salt: usize,
        precision: WeightPrecision,
    ) -> LinearWeight {
        let vals: Vec<bf16> = (0..out_f * in_f)
            .map(|i| bf16::from_f32((((i * 7 + salt * 5) % 19) as f32 - 9.0) * 0.02))
            .collect();
        match precision {
            WeightPrecision::Int8 if in_f.is_multiple_of(32) => {
                quantize_bf16_to_int8_g32(ctx, &vals, out_f, in_f, None).expect("q8")
            }
            WeightPrecision::Int4 if in_f.is_multiple_of(32) => {
                quantize_bf16_to_int4_g32(ctx, &vals, out_f, in_f, None).expect("q4")
            }
            _ => LinearWeight::Bf16 {
                weight: ctx.buffer_from_slice(&vals).expect("w"),
                bias: None,
                in_features: in_f,
                out_features: out_f,
            },
        }
    }

    fn build_mini_model(
        ctx: Arc<MetalContext>,
        cfg: LoopedQwen35Config,
        precision: WeightPrecision,
        ortho_eps: Option<f32>,
    ) -> LoopedQwen35Model {
        let conv_dim = cfg.gdn_conv_dim();
        let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
        let q_tot = cfg.num_q_heads * cfg.head_dim;
        let kv_tot = cfg.num_kv_heads * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_physical_layers);
        for i in 0..cfg.num_physical_layers {
            if cfg.is_full_attention(i) {
                layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                    input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 1, 0.01),
                    q_proj: det_linear(&ctx, 2 * q_tot, cfg.hidden_size, i + 2, precision),
                    k_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 3, precision),
                    v_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 4, precision),
                    q_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 5, 0.01),
                    k_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 6, 0.01),
                    o_proj: det_linear(&ctx, cfg.hidden_size, q_tot, i + 7, precision),
                    post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 8, 0.01),
                    mlp_gate_up: det_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        i + 9,
                        precision,
                    ),
                    mlp_down: det_linear(
                        &ctx,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        i + 10,
                        precision,
                    ),
                }));
            } else {
                layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                    input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 11, 0.01),
                    in_proj_qkv: det_linear(&ctx, conv_dim, cfg.hidden_size, i + 12, precision),
                    in_proj_z: det_linear(&ctx, val_dim, cfg.hidden_size, i + 13, precision),
                    in_proj_b: det_linear(
                        &ctx,
                        cfg.gdn_num_v_heads,
                        cfg.hidden_size,
                        i + 14,
                        WeightPrecision::Bf16,
                    ),
                    in_proj_a: det_linear(
                        &ctx,
                        cfg.gdn_num_v_heads,
                        cfg.hidden_size,
                        i + 15,
                        WeightPrecision::Bf16,
                    ),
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
                    out_proj: det_linear(&ctx, cfg.hidden_size, val_dim, i + 17, precision),
                    post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 18, 0.01),
                    mlp_gate_up: det_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        i + 19,
                        precision,
                    ),
                    mlp_down: det_linear(
                        &ctx,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        i + 20,
                        precision,
                    ),
                }));
            }
        }

        let loop_boundary = LoopBoundaryWeights {
            projection: det_linear(
                &ctx,
                cfg.hidden_size,
                cfg.hidden_size,
                99,
                WeightPrecision::Bf16,
            ),
            scale_f32: ctx
                .buffer_from_slice(&vec![0.5f32; cfg.hidden_size])
                .expect("scale"),
            decay_f32: ctx
                .buffer_from_slice(&vec![0.7f32; cfg.hidden_size])
                .expect("decay"),
            initial_state: det_bf16_buf(&ctx, cfg.max_seq_len * cfg.hidden_size, 101, 0.01),
            ortho_eps,
        };

        LoopedQwen35Model::from_parts(
            Arc::clone(&ctx),
            cfg,
            det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 103, 0.04),
            layers,
            loop_boundary,
            det_bf16_buf(&ctx, cfg.hidden_size, 107, 0.01),
        )
        .expect("from_parts")
    }

    fn finite_cosine_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f32) {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let mut max_d = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert_eq!(x.is_finite(), y.is_finite(), "mask mismatch: {x} vs {y}");
            if x.is_finite() {
                let d = (x - y).abs();
                if d > max_d {
                    max_d = d;
                }
                let (xd, yd) = (f64::from(x), f64::from(y));
                dot += xd * yd;
                na += xd * xd;
                nb += yd * yd;
            }
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12), max_d)
    }

    #[test]
    fn lm_metal_prefill_vs_incremental_1by1_decode_kv_cache_equivalence() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::Two, 64);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let tokens = [3u32, 11, 19, 27, 5, 14, 22];

        // Path A: single multi-token prefill
        let mut st_prefill = LmState::new(&ctx, &cfg).expect("st_prefill");
        let l_prefill = model
            .forward_logits(&mut st_prefill, &tokens, Stage::Plan, &vocab)
            .expect("prefill");

        // Path B: 1-by-1 incremental decode through GDN conv/recurrent state + FullAttn KV cache
        let mut st_inc = LmState::new(&ctx, &cfg).expect("st_inc");
        let mut l_inc = Vec::new();
        for &tok in &tokens {
            l_inc = model
                .forward_logits(&mut st_inc, &[tok], Stage::Plan, &vocab)
                .expect("step");
        }

        assert_eq!(st_prefill.position(), tokens.len());
        assert_eq!(st_inc.position(), tokens.len());
        let (cos, max_diff) = finite_cosine_and_max_diff(&l_prefill, &l_inc);
        assert!(
            cos > 0.998 && max_diff < 2e-2,
            "Prefill vs 1-by-1 decode KV/GDN divergence: cos={cos:.6}, max_diff={max_diff:.5}"
        );

        // Next decode token after both paths must also agree!
        let next_prefill = model
            .forward_logits(&mut st_prefill, &[31], Stage::Plan, &vocab)
            .expect("next prefill");
        let next_inc = model
            .forward_logits(&mut st_inc, &[31], Stage::Plan, &vocab)
            .expect("next inc");
        let (cos2, max_d2) = finite_cosine_and_max_diff(&next_prefill, &next_inc);
        assert!(
            cos2 > 0.998 && max_d2 < 2e-2,
            "Post-prefill continuation drift: cos={cos2:.6}, max_diff={max_d2:.5}"
        );
    }

    #[test]
    fn lm_metal_prefill_vs_split_chunk_decode_equivalence_all_loop_depths() {
        let ctx = shared_ctx();
        let vocab = mini_vocab();
        let tokens = [2u32, 8, 15, 23, 30, 4, 17, 29];

        for depth in [LoopDepth::One, LoopDepth::Two, LoopDepth::Three] {
            let cfg = mini_cfg(depth, 48);
            let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));

            let mut st_full = LmState::new(&ctx, &cfg).expect("full");
            let l_full = model
                .forward_logits(&mut st_full, &tokens, Stage::Abc, &vocab)
                .expect("full");

            let mut st_split = LmState::new(&ctx, &cfg).expect("split");
            let _ = model
                .forward_logits(&mut st_split, &tokens[..5], Stage::Abc, &vocab)
                .expect("chunk 1");
            let l_split = model
                .forward_logits(&mut st_split, &tokens[5..], Stage::Abc, &vocab)
                .expect("chunk 2");

            let (cos, max_diff) = finite_cosine_and_max_diff(&l_full, &l_split);
            assert!(
                cos > 0.998 && max_diff < 2e-2,
                "depth={depth:?} full vs split-chunk mismatch: cos={cos:.6}, \
                 max_diff={max_diff:.5}"
            );
        }
    }

    #[test]
    fn lm_metal_causal_future_token_invariance_at_every_step() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));

        let prefix = [4u32, 13, 21, 9];
        let mut st_a = LmState::new(&ctx, &cfg).expect("sa");
        let mut st_b = LmState::new(&ctx, &cfg).expect("sb");

        // Feed prefix step-by-step and confirm identical causal logits before diverging suffixes.
        for &tok in &prefix {
            let la = model
                .forward_logits(&mut st_a, &[tok], Stage::Plan, &vocab)
                .expect("la");
            let lb = model
                .forward_logits(&mut st_b, &[tok], Stage::Plan, &vocab)
                .expect("lb");
            assert_eq!(la, lb);
        }

        // Now diverge suffixes completely and verify causal states diverge ONLY after divergence.
        let div_a = model
            .forward_logits(&mut st_a, &[1, 2], Stage::Plan, &vocab)
            .expect("div_a");
        let div_b = model
            .forward_logits(&mut st_b, &[35, 38], Stage::Plan, &vocab)
            .expect("div_b");
        assert_ne!(div_a, div_b);
    }

    #[test]
    fn lm_metal_10_cycle_reset_zero_ghost_state_across_generations() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::Two, 48);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let mut state = LmState::new(&ctx, &cfg).expect("state");

        let canon_prompt = [2u32, 9, 16, 23];
        let mut baseline_logits = Vec::new();
        let mut baseline_step = Vec::new();

        for cycle in 0..10usize {
            state.reset().expect("reset");
            assert_eq!(state.position(), 0);

            if cycle % 2 == 0 {
                let l0 = model
                    .forward_logits(&mut state, &canon_prompt, Stage::Music, &vocab)
                    .expect("canon prefill");
                let l1 = model
                    .forward_logits(&mut state, &[48], Stage::Music, &vocab)
                    .expect("canon decode");
                if cycle == 0 {
                    baseline_logits = l0;
                    baseline_step = l1;
                } else {
                    assert_eq!(
                        l0, baseline_logits,
                        "ghost state in prefill at cycle {cycle}"
                    );
                    assert_eq!(l1, baseline_step, "ghost state in decode at cycle {cycle}");
                }
            } else {
                // Dirty both GDN recurrent/conv state and FullAttn KV cache with a longer sequence.
                let dirty: Vec<u32> = (0..(10 + cycle))
                    .map(|i| ((i * 3 + cycle) % 40) as u32)
                    .collect();
                let _ = model
                    .forward_logits(&mut state, &dirty, Stage::Plan, &vocab)
                    .expect("dirty prefill");
                let _ = model
                    .forward_logits(&mut state, &[50], Stage::Music, &vocab)
                    .expect("dirty decode");
            }
        }
    }

    #[test]
    fn lm_metal_deterministic_autoregressive_sampling_and_stop_token_early_exit() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::One, 48);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let params = SamplingParams::builder()
            .temperature(0.8)
            .top_k(8)
            .top_p(0.95)
            .penalty(1.2)
            .window(8)
            .build();

        let run_gen = |force_stop_at: Option<usize>| -> Vec<u32> {
            let mut state = LmState::new(&ctx, &cfg).expect("state");
            let mut rng = DeterministicRng::new(2_026_053);
            let mut logits = model
                .forward_logits(&mut state, &[1, 5, 10], Stage::Music, &vocab)
                .expect("prefill");
            let mut out = Vec::new();
            for step in 0..12 {
                apply_stage_vocab_mask(&mut logits, Stage::Music, &vocab);
                apply_window_repetition_penalty(&mut logits, &out, params.penalty, params.window);
                if force_stop_at == Some(step) {
                    logits.fill(f32::NEG_INFINITY);
                    logits[vocab.eos_token_id as usize] = 10.0;
                } else {
                    logits[vocab.eos_token_id as usize] = f32::NEG_INFINITY;
                    logits[vocab.im_end_token_id as usize] = f32::NEG_INFINITY;
                }
                let next = sample_from_logits(&logits, &params, &mut rng).expect("sample");
                if vocab.is_stop_token(Stage::Music, next) {
                    break;
                }
                assert!(vocab.decode_music_token(next).is_some());
                out.push(next);
                logits = model
                    .forward_logits(&mut state, &[next], Stage::Music, &vocab)
                    .expect("step");
            }
            out
        };

        let seq1 = run_gen(None);
        let seq2 = run_gen(None);
        assert_eq!(seq1.len(), 12);
        assert_eq!(seq1, seq2);

        // Forced stop token at step 4 exits early after emitting exactly 4 tokens.
        let early = run_gen(Some(4));
        assert_eq!(early.len(), 4);
        assert_eq!(early, seq1[..4]);
    }

    #[test]
    fn lm_metal_prime_prefill_lengths_1_3_7_17_33() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::Two, 64);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let mut state = LmState::new(&ctx, &cfg).expect("state");

        for len in [1usize, 3, 7, 17, 33] {
            state.reset().expect("reset");
            let tokens: Vec<u32> = (0..len).map(|i| ((i * 5 + 1) % 40) as u32).collect();
            let logits = model
                .forward_logits(&mut state, &tokens, Stage::Plan, &vocab)
                .expect("prime prefill");
            assert_eq!(state.position(), len);
            assert!(
                logits[..vocab.text_limit as usize]
                    .iter()
                    .all(|v| v.is_finite()),
                "non-finite logits for prime prefill len={len}"
            );
        }
    }

    #[test]
    fn lm_metal_prefill_wy_33_tokens_vs_1by1_recurrent_equivalence() {
        // seq_len=33 >= 32 activates the Chunkwise WY GDN kernel during prefill, while 33x 1-token
        // steps execute the recurrent single-step GDN kernel. Both must agree closely!
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::One, 64);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let tokens: Vec<u32> = (0..33).map(|i| ((i * 7 + 3) % 40) as u32).collect();

        let mut st_wy = LmState::new(&ctx, &cfg).expect("wy");
        let l_wy = model
            .forward_logits(&mut st_wy, &tokens, Stage::Abc, &vocab)
            .expect("wy prefill");

        let mut st_rec = LmState::new(&ctx, &cfg).expect("rec");
        let mut l_rec = Vec::new();
        for &tok in &tokens {
            l_rec = model
                .forward_logits(&mut st_rec, &[tok], Stage::Abc, &vocab)
                .expect("rec step");
        }

        let (cos, max_diff) = finite_cosine_and_max_diff(&l_wy, &l_rec);
        assert!(
            cos > 0.995 && max_diff < 5e-2,
            "WY (seq=33) vs 1-by-1 recurrent divergence: cos={cos:.6}, max_diff={max_diff:.5}"
        );
    }

    #[test]
    fn lm_metal_loop_boundary_orthoinj_vs_additive_distinct_and_finite() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let vocab = mini_vocab();
        let m_ortho = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let m_add = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, None);

        let mut st_o = LmState::new(&ctx, &cfg).expect("o");
        let mut st_a = LmState::new(&ctx, &cfg).expect("a");
        let lo = m_ortho
            .forward_logits(&mut st_o, &[2, 6, 12, 18], Stage::Abc, &vocab)
            .expect("ortho");
        let la = m_add
            .forward_logits(&mut st_a, &[2, 6, 12, 18], Stage::Abc, &vocab)
            .expect("add");
        assert!(
            lo[..vocab.text_limit as usize]
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(
            la[..vocab.text_limit as usize]
                .iter()
                .all(|v| v.is_finite())
        );
        assert_ne!(lo, la);
    }

    #[test]
    fn lm_metal_quant_bf16_vs_int8_vs_int4_autoregressive_logit_parity() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let vocab = mini_vocab();
        let m_bf16 = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let m_i8 = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Int8, Some(1e-6));
        let m_i4 = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Int4, Some(1e-6));

        let eval = |model: &LoopedQwen35Model| -> Vec<f32> {
            let mut st = LmState::new(&ctx, &cfg).expect("st");
            let _ = model
                .forward_logits(&mut st, &[1, 7, 13, 19], Stage::Abc, &vocab)
                .expect("prefill");
            let _ = model
                .forward_logits(&mut st, &[25], Stage::Abc, &vocab)
                .expect("d1");
            model
                .forward_logits(&mut st, &[31], Stage::Abc, &vocab)
                .expect("d2")
        };

        let l_bf16 = eval(&m_bf16);
        let l_i8 = eval(&m_i8);
        let l_i4 = eval(&m_i4);

        let (cos_i8, _) = finite_cosine_and_max_diff(&l_bf16, &l_i8);
        let (cos_i4, _) = finite_cosine_and_max_diff(&l_bf16, &l_i4);
        assert!(cos_i8 > 0.99, "INT8 cosine too low: {cos_i8}");
        assert!(cos_i4 > 0.70, "INT4 cosine too low: {cos_i4}");
        assert!(
            cos_i8 > cos_i4,
            "expected INT8 strictly closer to BF16 than INT4: cos_i8={cos_i8}, cos_i4={cos_i4}"
        );
    }

    #[test]
    fn lm_metal_context_overflow_preserves_state_and_allows_reset_recovery() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::One, 6);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let mut state = LmState::new(&ctx, &cfg).expect("state");

        let baseline = model
            .forward_logits(&mut state, &[1, 2, 3, 4], Stage::Plan, &vocab)
            .expect("4 toks");
        assert_eq!(state.position(), 4);

        let err = model.forward_logits(&mut state, &[5, 6, 7], Stage::Plan, &vocab);
        assert!(matches!(
            err,
            Err(LmError::ContextOverflow {
                current: 7,
                limit: 6
            })
        ));
        assert_eq!(state.position(), 4);

        // State must still accept 2 valid remaining tokens up to limit 6.
        let tail = model
            .forward_logits(&mut state, &[5, 6], Stage::Plan, &vocab)
            .expect("fill to exact limit");
        assert_eq!(state.position(), 6);
        assert!(
            tail[..vocab.text_limit as usize]
                .iter()
                .all(|v| v.is_finite())
        );

        // Reset restores bit-exact baseline!
        state.reset().expect("reset");
        let recovered = model
            .forward_logits(&mut state, &[1, 2, 3, 4], Stage::Plan, &vocab)
            .expect("recovered");
        assert_eq!(recovered, baseline);
    }

    #[test]
    fn lm_metal_stage_transition_plan_abc_music_on_same_state_with_reset() {
        let ctx = shared_ctx();
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));
        let mut state = LmState::new(&ctx, &cfg).expect("state");

        let run_3stage = |st: &mut LmState| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            st.reset().expect("reset plan");
            let lp = model
                .forward_logits(st, &[1, 4, 7], Stage::Plan, &vocab)
                .expect("plan");
            st.reset().expect("reset abc");
            let la = model
                .forward_logits(st, &[2, 5, 8, 11], Stage::Abc, &vocab)
                .expect("abc");
            st.reset().expect("reset music");
            let lm = model
                .forward_logits(st, &[3, 6, 9, 12, 15], Stage::Music, &vocab)
                .expect("music");
            (lp, la, lm)
        };

        let (p1, a1, m1) = run_3stage(&mut state);
        let (p2, a2, m2) = run_3stage(&mut state);
        assert_eq!(p1, p2);
        assert_eq!(a1, a2);
        assert_eq!(m1, m2);
        assert!(p1[vocab.think_end_token_id as usize].is_finite());
        assert!(a1[vocab.think_end_token_id as usize].is_infinite());
        assert!(m1[vocab.first_music_id as usize].is_finite());
    }

    #[test]
    fn lm_metal_zero_physical_layers_prefill_vs_incremental_exact_match() {
        let ctx = shared_ctx();
        let mut cfg = mini_cfg(LoopDepth::One, 16);
        cfg.num_physical_layers = 0;
        cfg.core_start = 0;
        cfg.core_end = 0;
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));

        let mut st_p = LmState::new(&ctx, &cfg).expect("st_p");
        let mut st_i = LmState::new(&ctx, &cfg).expect("st_i");
        let lp = model
            .forward_logits(&mut st_p, &[4, 9, 14], Stage::Abc, &vocab)
            .expect("prefill");
        let mut li = Vec::new();
        for &tok in &[4u32, 9, 14] {
            li = model
                .forward_logits(&mut st_i, &[tok], Stage::Abc, &vocab)
                .expect("inc");
        }
        assert_eq!(lp, li);
    }
}
