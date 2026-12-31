//! Orthogonal end-to-end test suite for `ace-music-lm` (`clade:VP-50`, Domain D34).
//!
//! Covers `LoopedQwen35Config` geometry, `VocabLayout` & stage masking, frequency-powered window
//! repetition penalty, exact FP32 `truncated_distribution` & `sample_from_logits`,
//! `DeterministicRng`, `<think>` YAML parsing/overrides/retry seeds, `<abc>` bar truncation,
//! `DSpark` lossless speculative verification, and (`macOS` Metal) synthetic `LoopedQwen35Model`
//! + `LmState` lifecycle, head slicing, chunked prefill, and safetensors error paths.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use tensa_ace_music::{
    core::{
        Bpm, Caption, DurationSecs, LoopDepth, Lyrics, MAX_DURATION_SECS, MUSIC_TOKEN_RATE_HZ,
        SamplingParams, Stage,
    },
    lm::{
        DSparkConfig, DeterministicRng, LmError, LoopedQwen35Config, MAX_ABC_TOKENS,
        MAX_PLAN_RETRIES, MAX_PLAN_TOKENS, MIN_AUTOMATIC_DURATION_SECS, PLAN_RETRY_SEED_STRIDE,
        PlanOverrides, SYSTEM_PROMPT, VocabLayout, apply_plan_overrides, apply_stage_vocab_mask,
        apply_window_repetition_penalty, build_chat_prompt, build_music_stage_prefix,
        build_plan_prefix, completed_abc_prefix, parse_plan_yaml, plan_retry_seed,
        sample_from_logits, truncated_distribution, verify_speculative_block,
    },
};

fn prod_vocab() -> VocabLayout {
    VocabLayout {
        vocab_size: 280_845,
        text_limit: 248_044,
        first_music_id: 248_077,
        last_music_id: 280_844,
        eos_token_id: 248_044,
        im_end_token_id: 248_046,
        think_end_token_id: 248_069,
    }
}

fn small_vocab() -> VocabLayout {
    VocabLayout {
        vocab_size: 128,
        text_limit: 80,
        first_music_id: 90,
        last_music_id: 121,
        eos_token_id: 125,
        im_end_token_id: 126,
        think_end_token_id: 85,
    }
}

#[test]
fn lm_e2e_config_flash_2b_geometry_and_full_attention_pattern() {
    for depth in [LoopDepth::One, LoopDepth::Two, LoopDepth::Three] {
        let cfg = LoopedQwen35Config::flash_2b(depth);
        assert_eq!(cfg.hidden_size, 2_048);
        assert_eq!(cfg.intermediate_size, 6_144);
        assert_eq!(cfg.num_physical_layers, 24);
        assert_eq!(cfg.gdn_conv_dim(), 6_144);
        assert_eq!(cfg.logical_layer_map(), depth.physical_layer_map());

        let full_attn: Vec<usize> = (0..cfg.num_physical_layers)
            .filter(|&i| cfg.is_full_attention(i))
            .collect();
        assert_eq!(full_attn, vec![3, 7, 11, 15, 19, 23]);
    }

    // Zero interval disables full attention cleanly without division-by-zero panic.
    let mut no_fa = LoopedQwen35Config::flash_2b(LoopDepth::Two);
    no_fa.full_attention_interval = 0;
    assert!((0..24).all(|i| !no_fa.is_full_attention(i)));
}

#[test]
fn lm_e2e_vocab_layout_stop_tokens_and_music_decoding() {
    let v = prod_vocab();
    assert_eq!(v.music_stage_rows(), 32_770);
    assert_eq!(v.decode_music_token(v.first_music_id), Some(0));
    assert_eq!(v.decode_music_token(v.last_music_id), Some(32_767));
    assert_eq!(v.decode_music_token(v.first_music_id - 1), None);
    assert_eq!(v.decode_music_token(v.last_music_id + 1), None);

    // Stop-token semantics per stage.
    for stage in [Stage::Plan, Stage::Abc, Stage::Music] {
        assert!(v.is_stop_token(stage, v.eos_token_id));
        assert!(v.is_stop_token(stage, v.im_end_token_id));
        assert!(!v.is_stop_token(stage, 0));
    }
    assert!(v.is_stop_token(Stage::Plan, v.think_end_token_id));
    assert!(!v.is_stop_token(Stage::Abc, v.think_end_token_id));
    assert!(!v.is_stop_token(Stage::Music, v.think_end_token_id));
}

#[test]
fn lm_e2e_stage_vocab_mask_plan_abc_music_exact_partitions() {
    let v = small_vocab();

    // Plan: allows everything except `[first_music_id..=last_music_id]`.
    let mut plan = vec![1.0f32; v.vocab_size];
    apply_stage_vocab_mask(&mut plan, Stage::Plan, &v);
    for (idx, &val) in plan.iter().enumerate() {
        let in_music = idx >= v.first_music_id as usize && idx <= v.last_music_id as usize;
        assert_eq!(val.is_finite(), !in_music, "Plan mask wrong at {idx}");
    }

    // Abc: allows strictly `< text_limit`.
    let mut abc = vec![1.0f32; v.vocab_size];
    apply_stage_vocab_mask(&mut abc, Stage::Abc, &v);
    for (idx, &val) in abc.iter().enumerate() {
        assert_eq!(
            val.is_finite(),
            idx < v.text_limit as usize,
            "Abc mask wrong at {idx}"
        );
    }

    // Music: allows strictly `[first_music_id..=last_music_id] ∪ {eos, im_end}`.
    let mut music = vec![1.0f32; v.vocab_size];
    apply_stage_vocab_mask(&mut music, Stage::Music, &v);
    for (idx, &val) in music.iter().enumerate() {
        let allowed = (idx >= v.first_music_id as usize && idx <= v.last_music_id as usize)
            || idx == v.eos_token_id as usize
            || idx == v.im_end_token_id as usize;
        assert_eq!(val.is_finite(), allowed, "Music mask wrong at {idx}");
    }

    // Short slice truncation safety (must not panic when `logits.len() < vocab_size`).
    let mut short = vec![1.0f32; 50];
    apply_stage_vocab_mask(&mut short, Stage::Plan, &v);
    assert!(short.iter().all(|x| x.is_finite()));
    apply_stage_vocab_mask(&mut short, Stage::Music, &v);
    assert!(
        short
            .iter()
            .all(|x| x.is_infinite() && x.is_sign_negative())
    );
}

#[test]
fn lm_e2e_repetition_penalty_frequency_sign_and_window_edges() {
    // Positive, negative, zero, and -inf logits with varying frequencies.
    let mut logits = vec![8.0f32, -3.0, 0.0, f32::NEG_INFINITY, 5.0];
    // Window=4 inspects `[0, 1, 0, 0]` (tok 0 x3, tok 1 x1; tok 4 outside window; tok 999 OOB).
    let history = [4u32, 999, 0, 1, 0, 0];
    apply_window_repetition_penalty(&mut logits, &history, 2.0, 4);
    assert!((logits[0] - 1.0).abs() < 1e-6); // 8.0 / 2^3
    assert!((logits[1] - (-6.0)).abs() < 1e-6); // -3.0 * 2^1
    assert_eq!(logits[2], 0.0); // 0.0 / factor == 0.0
    assert!(logits[3].is_infinite() && logits[3].is_sign_negative());
    assert!((logits[4] - 5.0).abs() < 1e-6); // outside trailing window

    // No-op guards: window == 0, penalty <= 1.0, empty history.
    let orig = vec![2.5f32, -1.5, 0.5];
    let mut a = orig.clone();
    apply_window_repetition_penalty(&mut a, &[0, 1], 1.5, 0);
    assert_eq!(a, orig);
    apply_window_repetition_penalty(&mut a, &[0, 1], 1.0, 10);
    assert_eq!(a, orig);
    apply_window_repetition_penalty(&mut a, &[0, 1], 0.5, 10);
    assert_eq!(a, orig);
    apply_window_repetition_penalty(&mut a, &[], 1.5, 10);
    assert_eq!(a, orig);
}

#[test]
fn lm_e2e_truncated_distribution_temperature_extremes_and_tie_break() {
    // Softmax shift invariance: adding +1e4 to all logits leaves distribution stable within the
    // f32 input quantization ULP at 1e4 (2^-10 ~= 9.77e-4, which introduces ~3e-5 prob drift on
    // non-dyadic values like 1.2 / -0.4 / 0.1 before softmax runs).
    let base = [0.5f32, 1.2, -0.4, 2.0, 2.0, 0.1];
    let shifted: Vec<f32> = base.iter().map(|&v| v + 10_000.0).collect();
    let params = SamplingParams::builder()
        .temperature(0.8)
        .top_k(6)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    let d1 = truncated_distribution(&base, &params).expect("base");
    let d2 = truncated_distribution(&shifted, &params).expect("shifted");
    assert_eq!(d1.len(), d2.len());
    for ((i1, p1), (i2, p2)) in d1.iter().zip(d2.iter()) {
        assert_eq!(i1, i2);
        assert!((p1 - p2).abs() < 1e-4);
    }

    // Exact softmax shift invariance on dyadic logits (exact in f32 at +1e4, zero input rounding).
    let dyadic_base = [0.5f32, 1.25, -0.5, 2.0, 2.0, 0.25];
    let dyadic_shifted: Vec<f32> = dyadic_base.iter().map(|&v| v + 10_000.0).collect();
    let dd1 = truncated_distribution(&dyadic_base, &params).expect("dyadic base");
    let dd2 = truncated_distribution(&dyadic_shifted, &params).expect("dyadic shifted");
    assert_eq!(dd1.len(), dd2.len());
    for ((i1, p1), (i2, p2)) in dd1.iter().zip(dd2.iter()) {
        assert_eq!(i1, i2);
        assert!((p1 - p2).abs() < 1e-6);
    }

    // Lowest-ID tie-break: indices 3 and 4 tie at 2.0, so top_k=1 MUST select index 3.
    let greedy_params = SamplingParams::builder()
        .temperature(0.05)
        .top_k(1)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    let d_greedy = truncated_distribution(&base, &greedy_params).expect("greedy");
    assert_eq!(d_greedy.len(), 1);
    assert_eq!(d_greedy[0].0, 3);
    assert!((d_greedy[0].1 - 1.0).abs() < 1e-6);

    // Higher temperature produces strictly higher entropy (flatter distribution).
    let cold = SamplingParams::builder()
        .temperature(0.2)
        .top_k(6)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    let hot = SamplingParams::builder()
        .temperature(2.0)
        .top_k(6)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    let p_cold = truncated_distribution(&base, &cold).expect("cold")[0].1;
    let p_hot = truncated_distribution(&base, &hot).expect("hot")[0].1;
    assert!(p_cold > p_hot);
}

#[test]
fn lm_e2e_truncated_distribution_top_p_crossing_token_inclusive() {
    // Logits chosen so softmax probabilities are [0.5, 0.3, 0.15, 0.05].
    let probs = [0.5f32, 0.3, 0.15, 0.05];
    let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();

    // top_p = 0.6 crosses on token 1 (0.5 + 0.3 = 0.8 >= 0.6), so keeps exactly 2 tokens.
    let params = SamplingParams::builder()
        .temperature(1.0)
        .top_k(4)
        .top_p(0.6)
        .penalty(1.0)
        .window(0)
        .build();
    let dist = truncated_distribution(&logits, &params).expect("dist");
    assert_eq!(dist.len(), 2);
    assert_eq!(dist[0].0, 0);
    assert_eq!(dist[1].0, 1);
    assert!((dist[0].1 - 0.5 / 0.8).abs() < 1e-5);
    assert!((dist[1].1 - 0.3 / 0.8).abs() < 1e-5);

    // Even when top-1 probability (0.5) exceeds top_p (0.01), at least 1 token is always kept.
    let tiny_p = SamplingParams::builder()
        .temperature(1.0)
        .top_k(4)
        .top_p(0.01)
        .penalty(1.0)
        .window(0)
        .build();
    let single = truncated_distribution(&logits, &tiny_p).expect("single");
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].0, 0);
    assert!((single[0].1 - 1.0).abs() < 1e-6);
}

#[test]
fn lm_e2e_truncated_distribution_error_guards() {
    let params = SamplingParams::music_default();
    assert!(matches!(
        truncated_distribution(&[], &params),
        Err(LmError::NumericalInstability(_))
    ));
    assert!(matches!(
        truncated_distribution(&[0.0, f32::NAN, 1.0], &params),
        Err(LmError::NumericalInstability(_))
    ));
    assert!(matches!(
        truncated_distribution(&[f32::NEG_INFINITY; 4], &params),
        Err(LmError::NumericalInstability(_))
    ));
    assert!(matches!(
        truncated_distribution(&[f32::INFINITY; 4], &params),
        Err(LmError::NumericalInstability(_))
    ));
}

#[test]
fn lm_e2e_deterministic_rng_sequence_range_and_seed_divergence() {
    let mut r1 = DeterministicRng::new(0);
    let mut r2 = DeterministicRng::new(0);
    let mut r3 = DeterministicRng::new(1);
    let mut r_max = DeterministicRng::new(u64::MAX);

    let mut sum = 0.0f64;
    let n = 4_096usize;
    let mut seq1 = Vec::with_capacity(n);
    let mut seq3 = Vec::with_capacity(n);
    for _ in 0..n {
        let a = r1.next_f32();
        let b = r2.next_f32();
        let c = r3.next_f32();
        let d = r_max.next_f32();
        assert_eq!(a.to_bits(), b.to_bits());
        assert!((0.0..1.0).contains(&a));
        assert!((0.0..1.0).contains(&c));
        assert!((0.0..1.0).contains(&d));
        sum += f64::from(a);
        seq1.push(a);
        seq3.push(c);
    }
    assert_ne!(seq1, seq3);
    let mean = sum / (n as f64);
    assert!((mean - 0.5).abs() < 0.03, "unexpected RNG mean {mean}");
}

#[test]
fn lm_e2e_sample_from_logits_greedy_and_categorical_convergence() {
    let logits = [0.0f32, 1.0f32, 2.0f32, 2.0f32];
    let greedy = SamplingParams::builder()
        .temperature(1.0)
        .top_k(1)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    for seed in [0u64, 1, 42, 9999] {
        let mut rng = DeterministicRng::new(seed);
        assert_eq!(
            sample_from_logits(&logits, &greedy, &mut rng).expect("s"),
            2
        );
    }

    // Empirical frequency over 10,000 draws converges to exact `truncated_distribution`.
    let full = SamplingParams::builder()
        .temperature(1.0)
        .top_k(4)
        .top_p(1.0)
        .penalty(1.0)
        .window(0)
        .build();
    let expected = truncated_distribution(&logits, &full).expect("dist");
    let mut counts = [0usize; 4];
    let trials = 10_000usize;
    let mut rng = DeterministicRng::new(2026);
    for _ in 0..trials {
        let id = sample_from_logits(&logits, &full, &mut rng).expect("sample");
        counts[id as usize] += 1;
    }
    for (id, prob) in expected {
        let emp = (counts[id as usize] as f64) / (trials as f64);
        assert!(
            (emp - f64::from(prob)).abs() < 0.02,
            "token {id}: emp={emp:.4}, expected={prob:.4}"
        );
    }
}

#[test]
fn lm_e2e_chat_prompt_format_and_utf8_truncation_boundary() {
    let cap = Caption::new("Neo-classical chamber strings").expect("cap");
    let lyr = Lyrics::new("[Intro]\n[Outro]").expect("lyr");
    let prompt_false = build_chat_prompt(&cap, &lyr, false);
    assert!(prompt_false.starts_with("<|im_start|>system\n"));
    assert!(prompt_false.contains(SYSTEM_PROMPT));
    assert!(prompt_false.contains("# Lyric\n[Instrumental]\n"));
    assert!(prompt_false.contains("use_abc: false<|im_end|>"));
    assert!(prompt_false.ends_with("<|im_start|>assistant\n"));

    // Multi-byte emoji (4 bytes each) forcing truncation mid-character near 4096 bytes.
    let emoji_cap = Caption::new("🎵".repeat(1_000)).expect("4000B emoji cap");
    let emoji_lyr = Lyrics::new("🎹".repeat(500)).expect("2000B emoji lyr");
    let prompt_trunc = build_chat_prompt(&emoji_cap, &emoji_lyr, true);
    assert!(prompt_trunc.contains("use_abc: true<|im_end|>"));
    assert!(prompt_trunc.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn lm_e2e_plan_prefix_and_yaml_parser_variants() {
    assert_eq!(build_plan_prefix(&PlanOverrides::default()), "<think>\n");
    assert_eq!(
        build_plan_prefix(&PlanOverrides {
            bpm: Some(Bpm::new(96).expect("bpm")),
            ..PlanOverrides::default()
        }),
        "<think>\nbpm: 96\n"
    );

    // Without opening `<think>`, with trailing text after `</think>`, fractional rounding,
    // clamping above 600s, unknown keys, and sentinel fallbacks.
    let raw = "# lead comment\nbpm: 112\ncaption: N/A\nduration: 999.4 seconds\nkeyscale: \"F# \
               minor\"\ntimesignature: '6/8'\nlanguage: null\nignored_key: foo\n</think>\nextra \
               ignored";
    let plan = parse_plan_yaml(raw, "Fallback caption").expect("parse");
    assert_eq!(plan.bpm, Some(112));
    assert_eq!(plan.caption, "Fallback caption");
    assert_eq!(plan.duration_secs, MAX_DURATION_SECS);
    assert_eq!(plan.keyscale.as_deref(), Some("F# minor"));
    assert_eq!(plan.timesignature.as_deref(), Some("6/8"));
    assert!(plan.language.is_none());
    assert!(plan.raw_think_block.starts_with("<think>\n"));
    assert!(plan.raw_think_block.ends_with("\n</think>"));
    assert!(!plan.raw_think_block.contains("extra ignored"));

    // Fractional rounding: 44.4 -> 44, 44.6 -> 45.
    assert_eq!(
        parse_plan_yaml("duration: 44.4\n", "fb")
            .expect("44.4")
            .duration_secs,
        44
    );
    assert_eq!(
        parse_plan_yaml("duration: 44.6\n", "fb")
            .expect("44.6")
            .duration_secs,
        45
    );
}

#[test]
fn lm_e2e_plan_yaml_rejections_and_retry_seed_wraparound() {
    for bad in [
        "",
        "<think>   \n\t </think>",
        "<think>\nduration: 0\n</think>",
        "<think>\nduration: -10\n</think>",
        "<think>\nduration: NaN\n</think>",
        "<think>\nduration: notanumber\n</think>",
    ] {
        assert!(
            matches!(parse_plan_yaml(bad, "fb"), Err(LmError::PlanParse(_))),
            "should reject plan: {bad:?}"
        );
    }

    assert_eq!(MAX_PLAN_TOKENS, 1_024);
    assert_eq!(MAX_ABC_TOKENS, 8_192);
    assert_eq!(MAX_PLAN_RETRIES, 5);
    assert_eq!(plan_retry_seed(100, 0), 100);
    assert_eq!(plan_retry_seed(100, 3), 100 + 3 * PLAN_RETRY_SEED_STRIDE);
    // Wrapping arithmetic near u64::MAX must never panic.
    let wrapped = plan_retry_seed(u64::MAX - 5, 1);
    assert_eq!(wrapped, PLAN_RETRY_SEED_STRIDE - 6);
}

#[test]
fn lm_e2e_plan_overrides_rewriting_and_auto_floor() {
    // Unpinned < 30s -> floored to MIN_AUTOMATIC_DURATION_SECS (30s).
    let mut auto_short = parse_plan_yaml("<think>\nduration: 8\n</think>", "fb").expect("parse");
    apply_plan_overrides(&mut auto_short, &PlanOverrides::default());
    assert_eq!(auto_short.duration_secs, MIN_AUTOMATIC_DURATION_SECS);
    assert_eq!(auto_short.max_music_tokens(), 30 * MUSIC_TOKEN_RATE_HZ);

    // Unpinned >= 30s -> preserved.
    let mut auto_long = parse_plan_yaml("<think>\nduration: 75\n</think>", "fb").expect("parse");
    apply_plan_overrides(&mut auto_long, &PlanOverrides::default());
    assert_eq!(auto_long.duration_secs, 75);

    // Explicitly pinned < 30s -> NOT clamped up to 30s, and `raw_think_block` rewritten.
    let mut pinned_short =
        parse_plan_yaml("<think>\nbpm: 90\nduration: 120\n</think>", "fb").expect("parse");
    apply_plan_overrides(
        &mut pinned_short,
        &PlanOverrides {
            bpm: Some(Bpm::new(135).expect("bpm")),
            duration: Some(DurationSecs::new(10).expect("10s")),
            keyscale: Some("E major".to_owned()),
            timesignature: Some("3".to_owned()),
        },
    );
    assert_eq!(pinned_short.duration_secs, 10);
    assert_eq!(pinned_short.bpm, Some(135));
    assert_eq!(pinned_short.keyscale.as_deref(), Some("E major"));
    assert_eq!(pinned_short.timesignature.as_deref(), Some("3"));
    assert!(pinned_short.raw_think_block.contains("duration: 10"));
    assert!(!pinned_short.raw_think_block.contains("duration: 120"));
}

#[test]
fn lm_e2e_abc_prefix_comments_rests_multiline_and_rejections() {
    // Unclosed score with `%` comment and rest `z` truncates cleanly to last complete bar.
    let raw_rest = "X:1\n% Generated score\nM:4/4\nK:Dm\nz2 d e | f g a b | c' d";
    assert_eq!(
        completed_abc_prefix(raw_rest).as_deref(),
        Some("X:1\n% Generated score\nM:4/4\nK:Dm\nz2 d e | f g a b |\n</abc>")
    );

    // Uppercase rest `Z` also satisfies note/rest presence.
    let raw_multi_rest = "X:1\nK:C\nZ4 |\n</abc>";
    assert_eq!(
        completed_abc_prefix(raw_multi_rest).as_deref(),
        Some("X:1\nK:C\nZ4 |\n</abc>")
    );

    // Rejections: missing K:, notes only before K:, comments after K:, no bars, empty.
    for invalid in [
        "",
        "   </abc>  ",
        "X:1\nC D E F |",
        "X:1\nC D E F |\nK:C\n% comment with A B |",
        "X:1\nK:C\n1 2 3 | 4 5 |",
        "X:1\nK:C\nC D E F",
    ] {
        assert!(
            completed_abc_prefix(invalid).is_none(),
            "should reject ABC: {invalid:?}"
        );
    }
}

#[test]
fn lm_e2e_music_stage_prefix_with_and_without_abc() {
    let cap = Caption::new("Lo-fi Rhodes chords").expect("cap");
    let lyr = Lyrics::new("Rain taps on the glass").expect("lyr");
    let plan = parse_plan_yaml("<think>\nbpm: 84\nduration: 60\n</think>", "fb").expect("plan");

    let with_abc = build_music_stage_prefix(&cap, &lyr, &plan, Some("X:1\nK:C\nC D E F |\n</abc>"));
    assert!(with_abc.contains("use_abc: true<|im_end|>"));
    assert!(with_abc.contains("<think>\nbpm: 84\nduration: 60\n</think>\n<abc>\nX:1"));
    assert!(with_abc.ends_with("</abc>\n\n"));

    let without_abc = build_music_stage_prefix(&cap, &lyr, &plan, None);
    assert!(without_abc.contains("use_abc: false<|im_end|>"));
    assert!(!without_abc.contains("<abc>"));
    assert!(without_abc.ends_with("</think>\n\n"));
}

#[test]
fn lm_e2e_dspark_config_and_speculative_zero_draft_bonus() {
    let cfg = DSparkConfig::flash_default();
    assert_eq!(cfg.num_layers, 5);
    assert_eq!(cfg.hidden_size, 2_048);
    assert_eq!(cfg.num_q_heads, 8);
    assert_eq!(cfg.num_kv_heads, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.block_size, 8);
    assert_eq!(cfg.markov_rank, 256);
    assert_eq!(cfg.target_taps, LoopDepth::Two.default_drafter_taps());

    // k = 0 draft tokens samples directly from bonus target_dists[0].
    let mut rng = DeterministicRng::new(11);
    let out =
        verify_speculative_block(&[], &[], &[vec![(77u32, 1.0f32)]], &mut rng).expect("k=0 bonus");
    assert_eq!(out.accepted_count, 0);
    assert_eq!(out.next_anchor, 77);

    // Empty bonus distribution rejected cleanly.
    assert!(matches!(
        verify_speculative_block(&[], &[], &[vec![]], &mut rng),
        Err(LmError::NumericalInstability(_))
    ));
}

#[test]
fn lm_e2e_dspark_speculative_multi_token_partial_accept_and_determinism() {
    let match_dist = vec![(1u32, 0.5f32), (2, 0.5)];
    let q_reject = vec![(3u32, 1.0f32)];
    let p_reject = vec![(4u32, 0.4f32), (5, 0.6)];
    let bonus = vec![(99u32, 1.0f32)];

    let draft_tokens = [1u32, 2, 3, 1];
    let draft_dists = vec![
        match_dist.clone(),
        match_dist.clone(),
        q_reject,
        match_dist.clone(),
    ];
    let target_dists = vec![
        match_dist.clone(),
        match_dist.clone(),
        p_reject,
        match_dist,
        bonus,
    ];

    let mut r1 = DeterministicRng::new(555);
    let mut r2 = DeterministicRng::new(555);
    let o1 =
        verify_speculative_block(&draft_tokens, &draft_dists, &target_dists, &mut r1).expect("o1");
    let o2 =
        verify_speculative_block(&draft_tokens, &draft_dists, &target_dists, &mut r2).expect("o2");
    assert_eq!(o1, o2);
    assert_eq!(o1.accepted_count, 2);
    assert!(o1.next_anchor == 4 || o1.next_anchor == 5);
}

#[test]
fn lm_e2e_dspark_speculative_empirical_distribution_multi_category() {
    // 4-category non-trivial (q, p) pair proving lossless rejection sampling preserves exact p.
    let q = vec![(0u32, 0.50f32), (1, 0.25), (2, 0.20), (3, 0.05)];
    let p = vec![(0u32, 0.15f32), (1, 0.35), (2, 0.20), (3, 0.30)];
    let bonus = vec![(99u32, 1.0f32)];

    let mut rng = DeterministicRng::new(2026_1226);
    let mut counts = [0usize; 4];
    let trials = 20_000usize;
    for _ in 0..trials {
        let u = rng.next_f32();
        let d0 = if u < 0.50 {
            0
        } else if u < 0.75 {
            1
        } else if u < 0.95 {
            2
        } else {
            3
        };
        let out = verify_speculative_block(
            &[d0],
            std::slice::from_ref(&q),
            &[p.clone(), bonus.clone()],
            &mut rng,
        )
        .expect("verify");
        let emitted = if out.accepted_count == 1 {
            d0
        } else {
            out.next_anchor
        };
        counts[emitted as usize] += 1;
    }

    for (cat, target_p) in p {
        let freq = (counts[cat as usize] as f64) / (trials as f64);
        assert!(
            (freq - f64::from(target_p)).abs() < 0.02,
            "category {cat}: empirical={freq:.4} vs target={target_p:.4}"
        );
    }
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{io::Write as _, sync::Arc};

    use half::bf16;
    use tempfile::NamedTempFile;
    use tensa_ace_music::{
        core::{LoopDepth, Stage, WeightPrecision},
        lm::{
            FullAttnLayerWeights, GdnLayerWeights, LmError, LmState, LoopBoundaryWeights,
            LoopedQwen35Config, LoopedQwen35Model, PhysicalLayerWeights, VocabLayout,
        },
        metal_runtime::{
            LinearWeight, MetalBuffer, MetalContext, SafetensorsReader, quantize_bf16_to_int4_g32,
        },
    };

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

    fn det_linear(
        ctx: &MetalContext,
        out_f: usize,
        in_f: usize,
        salt: usize,
        quant4: bool,
    ) -> LinearWeight {
        let vals: Vec<bf16> = (0..out_f * in_f)
            .map(|i| {
                let x = (((i * 7 + salt * 5) % 19) as f32 - 9.0) * 0.02;
                bf16::from_f32(x)
            })
            .collect();
        if quant4 && in_f.is_multiple_of(32) {
            quantize_bf16_to_int4_g32(ctx, &vals, out_f, in_f, None).expect("q4")
        } else {
            LinearWeight::Bf16 {
                weight: ctx.buffer_from_slice(&vals).expect("w"),
                bias: None,
                in_features: in_f,
                out_features: out_f,
            }
        }
    }

    fn build_mini_model(
        ctx: Arc<MetalContext>,
        cfg: LoopedQwen35Config,
        quant4: bool,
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
                    q_proj: det_linear(&ctx, 2 * q_tot, cfg.hidden_size, i + 2, quant4),
                    k_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 3, quant4),
                    v_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 4, quant4),
                    q_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 5, 0.01),
                    k_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 6, 0.01),
                    o_proj: det_linear(&ctx, cfg.hidden_size, q_tot, i + 7, quant4),
                    post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 8, 0.01),
                    mlp_gate_up: det_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        i + 9,
                        quant4,
                    ),
                    mlp_down: det_linear(
                        &ctx,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        i + 10,
                        quant4,
                    ),
                }));
            } else {
                layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                    input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 11, 0.01),
                    in_proj_qkv: det_linear(&ctx, conv_dim, cfg.hidden_size, i + 12, quant4),
                    in_proj_z: det_linear(&ctx, val_dim, cfg.hidden_size, i + 13, quant4),
                    in_proj_b: det_linear(
                        &ctx,
                        cfg.gdn_num_v_heads,
                        cfg.hidden_size,
                        i + 14,
                        false,
                    ),
                    in_proj_a: det_linear(
                        &ctx,
                        cfg.gdn_num_v_heads,
                        cfg.hidden_size,
                        i + 15,
                        false,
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
                    out_proj: det_linear(&ctx, cfg.hidden_size, val_dim, i + 17, quant4),
                    post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 18, 0.01),
                    mlp_gate_up: det_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        i + 19,
                        quant4,
                    ),
                    mlp_down: det_linear(
                        &ctx,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        i + 20,
                        quant4,
                    ),
                }));
            }
        }

        let loop_boundary = LoopBoundaryWeights {
            projection: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 99, false),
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

    fn write_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> NamedTempFile {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hb = serde_json::to_vec(&header).expect("ser header");
        let mut f = NamedTempFile::new().expect("tmp");
        f.write_all(&(hb.len() as u64).to_le_bytes()).expect("len");
        f.write_all(&hb).expect("hdr");
        f.write_all(&payload).expect("payload");
        f.flush().expect("flush");
        f
    }

    #[test]
    fn lm_e2e_metal_from_parts_layer_count_mismatch_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let loop_boundary = LoopBoundaryWeights {
            projection: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 1, false),
            scale_f32: ctx
                .buffer_from_slice(&vec![0.5f32; cfg.hidden_size])
                .expect("scale"),
            decay_f32: ctx
                .buffer_from_slice(&vec![0.7f32; cfg.hidden_size])
                .expect("decay"),
            initial_state: det_bf16_buf(&ctx, cfg.max_seq_len * cfg.hidden_size, 2, 0.01),
            ortho_eps: Some(1e-6),
        };
        let res = LoopedQwen35Model::from_parts(
            Arc::clone(&ctx),
            cfg,
            det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 3, 0.01),
            Vec::new(),
            loop_boundary,
            det_bf16_buf(&ctx, cfg.hidden_size, 4, 0.01),
        );
        assert!(matches!(res, Err(LmError::Config(_))));
    }

    #[test]
    fn lm_e2e_metal_state_reset_restores_bit_exact_logits() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, true);
        let mut state = LmState::new(&ctx, &cfg).expect("state");

        let prefill_a = model
            .forward_logits(&mut state, &[1, 5, 9], Stage::Plan, &vocab)
            .expect("prefill a");
        let step_a = model
            .forward_logits(&mut state, &[45], Stage::Music, &vocab)
            .expect("step a");
        assert_eq!(state.position(), 4);

        state.reset().expect("reset");
        assert_eq!(state.position(), 0);

        let prefill_b = model
            .forward_logits(&mut state, &[1, 5, 9], Stage::Plan, &vocab)
            .expect("prefill b");
        let step_b = model
            .forward_logits(&mut state, &[45], Stage::Music, &vocab)
            .expect("step b");
        assert_eq!(prefill_a, prefill_b);
        assert_eq!(step_a, step_b);
    }

    #[test]
    fn lm_e2e_metal_forward_empty_and_context_overflow_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let cfg = mini_cfg(LoopDepth::One, 8);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, false);
        let mut state = LmState::new(&ctx, &cfg).expect("state");

        assert!(matches!(
            model.forward_logits(&mut state, &[], Stage::Plan, &vocab),
            Err(LmError::Config(_))
        ));
        assert_eq!(state.position(), 0);

        model
            .forward_logits(&mut state, &[1, 2, 3, 4, 5], Stage::Plan, &vocab)
            .expect("5 tokens");
        assert_eq!(state.position(), 5);

        let err = model.forward_logits(&mut state, &[6, 7, 8, 9], Stage::Plan, &vocab);
        assert!(matches!(
            err,
            Err(LmError::ContextOverflow {
                current: 9,
                limit: 8
            })
        ));
        assert_eq!(state.position(), 5);
    }

    #[test]
    fn lm_e2e_metal_stage_head_slicing_plan_abc_music_invariants() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, false);

        let mut st_plan = LmState::new(&ctx, &cfg).expect("s1");
        let mut st_abc = LmState::new(&ctx, &cfg).expect("s2");
        let mut st_music = LmState::new(&ctx, &cfg).expect("s3");

        let l_plan = model
            .forward_logits(&mut st_plan, &[2, 7, 11], Stage::Plan, &vocab)
            .expect("plan");
        let l_abc = model
            .forward_logits(&mut st_abc, &[2, 7, 11], Stage::Abc, &vocab)
            .expect("abc");
        let l_music = model
            .forward_logits(&mut st_music, &[2, 7, 11], Stage::Music, &vocab)
            .expect("music");

        // Verify exact sliced head finite/masked partitions.
        assert!(
            l_plan[..vocab.first_music_id as usize]
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(
            l_plan[vocab.first_music_id as usize..=vocab.last_music_id as usize]
                .iter()
                .all(|v| v.is_infinite() && v.is_sign_negative())
        );
        assert!(
            l_abc[..vocab.text_limit as usize]
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(
            l_abc[vocab.text_limit as usize..]
                .iter()
                .all(|v| v.is_infinite() && v.is_sign_negative())
        );
        assert!(
            l_music[vocab.first_music_id as usize..=vocab.last_music_id as usize]
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(l_music[vocab.eos_token_id as usize].is_finite());
        assert!(l_music[vocab.im_end_token_id as usize].is_finite());
        assert!(l_music[0].is_infinite() && l_music[0].is_sign_negative());

        // Shared finite token rows must agree closely across sliced stage projections.
        for tok in 0..vocab.text_limit as usize {
            assert!(
                (l_plan[tok] - l_abc[tok]).abs() < 1e-3,
                "Plan vs Abc drift at tok {tok}: {} vs {}",
                l_plan[tok],
                l_abc[tok]
            );
        }
        assert!(
            (l_plan[vocab.eos_token_id as usize] - l_music[vocab.eos_token_id as usize]).abs()
                < 1e-3
        );
    }

    #[test]
    fn lm_e2e_metal_loop_depth_one_two_three_distinct_trajectories() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let vocab = mini_vocab();
        let mut outputs = Vec::new();
        for depth in [LoopDepth::One, LoopDepth::Two, LoopDepth::Three] {
            let cfg = mini_cfg(depth, 32);
            let model = build_mini_model(Arc::clone(&ctx), cfg, false);
            assert_eq!(model.config().loop_depth, depth);
            let mut state = LmState::new(&ctx, &cfg).expect("state");
            let logits = model
                .forward_logits(&mut state, &[3, 12, 19], Stage::Abc, &vocab)
                .expect("forward");
            assert!(
                logits[..vocab.text_limit as usize]
                    .iter()
                    .all(|v| v.is_finite())
            );
            outputs.push(logits);
        }
        assert_ne!(outputs[0], outputs[1]);
        assert_ne!(outputs[1], outputs[2]);
    }

    #[test]
    fn lm_e2e_metal_chunked_prefill_exceeding_256_tokens() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let cfg = mini_cfg(LoopDepth::One, 300);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, false);
        let mut state = LmState::new(&ctx, &cfg).expect("state");

        // 270 tokens crosses the 256-token internal prefill chunk boundary.
        let tokens: Vec<u32> = (0..270).map(|i| (i % 32) as u32).collect();
        let logits = model
            .forward_logits(&mut state, &tokens, Stage::Music, &vocab)
            .expect("chunked prefill");
        assert_eq!(state.position(), 270);
        assert!(
            logits[vocab.first_music_id as usize..=vocab.last_music_id as usize]
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn lm_e2e_metal_from_safetensors_missing_and_nonfinite_loop_weights_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let mut cfg = mini_cfg(LoopDepth::One, 16);
        cfg.num_physical_layers = 0; // Zero layers isolates embed/norm + loop boundary validation!

        let embed_bytes: Vec<u8> = vec![bf16::from_f32(0.1); cfg.vocab_size * cfg.hidden_size]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let norm_bytes: Vec<u8> = vec![bf16::ZERO; cfg.hidden_size]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let lm_file = write_safetensors(&[
            (
                "model.embed_tokens.weight",
                "BF16",
                &[cfg.vocab_size, cfg.hidden_size],
                &embed_bytes,
            ),
            ("model.norm.weight", "BF16", &[cfg.hidden_size], &norm_bytes),
        ]);
        let lm_reader = SafetensorsReader::open(lm_file.path()).expect("lm reader");

        let proj_bytes: Vec<u8> = vec![bf16::from_f32(0.05); cfg.hidden_size * cfg.hidden_size]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bad_len_f32: Vec<u8> = vec![0.0f32; cfg.hidden_size - 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let ok_f32: Vec<u8> = vec![0.1f32; cfg.hidden_size]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        // 1) Wrong log_a length rejected with LmError::Config.
        let loop_bad_len = write_safetensors(&[
            (
                "projection.weight",
                "BF16",
                &[cfg.hidden_size, cfg.hidden_size],
                &proj_bytes,
            ),
            ("log_a", "F32", &[cfg.hidden_size - 1], &bad_len_f32),
            ("dt_bias", "F32", &[cfg.hidden_size], &ok_f32),
        ]);
        let lr1 = SafetensorsReader::open(loop_bad_len.path()).expect("lr1");
        assert!(matches!(
            LoopedQwen35Model::from_safetensors(
                Arc::clone(&ctx),
                &lm_reader,
                &lr1,
                None,
                cfg,
                WeightPrecision::Bf16,
                Some(1e-6),
            ),
            Err(LmError::Config(_))
        ));

        // 2) Non-finite NaN in log_a rejected with LmError::Config.
        let mut nan_vec = vec![0.1f32; cfg.hidden_size];
        nan_vec[3] = f32::NAN;
        let nan_bytes: Vec<u8> = nan_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
        let loop_nan = write_safetensors(&[
            (
                "projection.weight",
                "BF16",
                &[cfg.hidden_size, cfg.hidden_size],
                &proj_bytes,
            ),
            ("log_a", "F32", &[cfg.hidden_size], &nan_bytes),
            ("dt_bias", "F32", &[cfg.hidden_size], &ok_f32),
        ]);
        let lr2 = SafetensorsReader::open(loop_nan.path()).expect("lr2");
        assert!(matches!(
            LoopedQwen35Model::from_safetensors(
                Arc::clone(&ctx),
                &lm_reader,
                &lr2,
                None,
                cfg,
                WeightPrecision::Bf16,
                Some(1e-6),
            ),
            Err(LmError::Config(_))
        ));

        // 3) Valid 0-layer load succeeds and synthesizes deterministic initial_state when None.
        let loop_ok = write_safetensors(&[
            (
                "projection.weight",
                "BF16",
                &[cfg.hidden_size, cfg.hidden_size],
                &proj_bytes,
            ),
            ("log_a", "F32", &[cfg.hidden_size], &ok_f32),
            ("dt_bias", "F32", &[cfg.hidden_size], &ok_f32),
        ]);
        let lr3 = SafetensorsReader::open(loop_ok.path()).expect("lr3");
        let loaded = LoopedQwen35Model::from_safetensors(
            Arc::clone(&ctx),
            &lm_reader,
            &lr3,
            None,
            cfg,
            WeightPrecision::Bf16,
            Some(1e-6),
        );
        assert!(loaded.is_ok());
    }

    #[test]
    fn lm_e2e_metal_devpos_devlen_kernels_and_16step_decode_parity() {
        use tensa_ace_music::metal_runtime::{gdn_attn, ops};

        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let (hq, hkv, hd, rotary_dim, max_seq) = (4usize, 2usize, 32usize, 16usize, 32usize);
        let q_dim = hq * hd;
        let kv_dim = hkv * hd;
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let rope_theta = 10_000_000.0_f32;

        // 1) Direct 16-step kernel parity: devpos/devlen vs scalar variants.
        let state_tbl = det_bf16_buf(&ctx, max_seq * hd, 501, 0.05);
        let decay_f32 = ctx.buffer_from_slice(&vec![0.75f32; hd]).expect("decay");
        let loop_ref = ctx.alloc_buffer(hd * 2).expect("loop_ref");
        let loop_dev = ctx.alloc_buffer(hd * 2).expect("loop_dev");

        let k_ref = ctx.alloc_buffer(max_seq * kv_dim * 2).expect("k_ref");
        let v_ref = ctx.alloc_buffer(max_seq * kv_dim * 2).expect("v_ref");
        let k_dev = ctx.alloc_buffer(max_seq * kv_dim * 2).expect("k_dev");
        let v_dev = ctx.alloc_buffer(max_seq * kv_dim * 2).expect("v_dev");
        let out_ref = ctx.alloc_buffer(q_dim * 2).expect("out_ref");
        let out_dev = ctx.alloc_buffer(q_dim * 2).expect("out_dev");
        let mut pos_dev = ctx.alloc_buffer(4).expect("pos_dev");
        let mut kv_len_dev = ctx.alloc_buffer(4).expect("kv_len_dev");

        for step in 0..16usize {
            let write_buf = det_bf16_buf(&ctx, hd, 600 + step, 0.04);
            let q_in = det_bf16_buf(&ctx, q_dim, 700 + step, 0.05);
            let q_in_dev = det_bf16_buf(&ctx, q_dim, 700 + step, 0.05);
            let k_in = det_bf16_buf(&ctx, kv_dim, 800 + step, 0.05);
            let k_in_dev = det_bf16_buf(&ctx, kv_dim, 800 + step, 0.05);
            let v_in = det_bf16_buf(&ctx, kv_dim, 900 + step, 0.05);
            let gate = det_bf16_buf(&ctx, q_dim, 1000 + step, 0.05);
            pos_dev.write_slice(0, &[step as u32]).expect("pos");
            kv_len_dev
                .write_slice(0, &[(step + 1) as u32])
                .expect("len");

            let batch = ctx.begin_batch().expect("batch");
            // Loop orthogonal inject: scalar slice vs devpos.
            ops::encode_loop_ortho_inject_bf16(
                &ctx,
                &batch,
                state_tbl.subslice(step * hd * 2, hd * 2).expect("sub"),
                write_buf.as_slice(),
                decay_f32.as_slice(),
                loop_ref.as_slice(),
                1,
                hd,
                Some(1e-6),
            )
            .expect("loop ref");
            ops::encode_loop_ortho_inject_devpos_bf16(
                &ctx,
                &batch,
                state_tbl.as_slice(),
                write_buf.as_slice(),
                decay_f32.as_slice(),
                loop_dev.as_slice(),
                pos_dev.as_slice(),
                1,
                hd,
                Some(1e-6),
            )
            .expect("loop dev");

            // Partial RoPE + KV write + gated GQA SDPA: scalar vs devpos/devlen.
            gdn_attn::encode_partial_rope_bf16(
                &ctx,
                &batch,
                q_in.as_slice(),
                1,
                hq,
                hd,
                rotary_dim,
                step,
                rope_theta,
            )
            .expect("rope q ref");
            gdn_attn::encode_partial_rope_bf16(
                &ctx,
                &batch,
                k_in.as_slice(),
                1,
                hkv,
                hd,
                rotary_dim,
                step,
                rope_theta,
            )
            .expect("rope k ref");
            gdn_attn::encode_kv_cache_write_bf16(
                &ctx,
                &batch,
                k_in.as_slice(),
                k_ref.as_slice(),
                1,
                kv_dim,
                step,
                max_seq,
            )
            .expect("kw ref");
            gdn_attn::encode_kv_cache_write_bf16(
                &ctx,
                &batch,
                v_in.as_slice(),
                v_ref.as_slice(),
                1,
                kv_dim,
                step,
                max_seq,
            )
            .expect("vw ref");
            gdn_attn::encode_sdpa_gqa_gated_bf16(
                &ctx,
                &batch,
                q_in.as_slice(),
                k_ref.as_slice(),
                v_ref.as_slice(),
                Some(gate.as_slice()),
                out_ref.as_slice(),
                gdn_attn::SdpaParams {
                    l_q: 1,
                    l_k: step + 1,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    head_dim: hd,
                    scale,
                    is_causal: true,
                    q_offset: step,
                },
            )
            .expect("sdpa ref");

            gdn_attn::encode_partial_rope_devpos_bf16(
                &ctx,
                &batch,
                q_in_dev.as_slice(),
                pos_dev.as_slice(),
                1,
                hq,
                hd,
                rotary_dim,
                rope_theta,
            )
            .expect("rope q dev");
            gdn_attn::encode_partial_rope_devpos_bf16(
                &ctx,
                &batch,
                k_in_dev.as_slice(),
                pos_dev.as_slice(),
                1,
                hkv,
                hd,
                rotary_dim,
                rope_theta,
            )
            .expect("rope k dev");
            gdn_attn::encode_kv_cache_write_devpos_bf16(
                &ctx,
                &batch,
                k_in_dev.as_slice(),
                k_dev.as_slice(),
                pos_dev.as_slice(),
                1,
                kv_dim,
                max_seq,
            )
            .expect("kw dev");
            gdn_attn::encode_kv_cache_write_devpos_bf16(
                &ctx,
                &batch,
                v_in.as_slice(),
                v_dev.as_slice(),
                pos_dev.as_slice(),
                1,
                kv_dim,
                max_seq,
            )
            .expect("vw dev");
            gdn_attn::encode_sdpa_gqa_gated_devlen_bf16(
                &ctx,
                &batch,
                q_in_dev.as_slice(),
                k_dev.as_slice(),
                v_dev.as_slice(),
                Some(gate.as_slice()),
                out_dev.as_slice(),
                kv_len_dev.as_slice(),
                pos_dev.as_slice(),
                1,
                hq,
                hkv,
                hd,
                scale,
                true,
            )
            .expect("sdpa dev");
            batch.commit_and_wait().expect("commit");

            let lr: Vec<bf16> = loop_ref.read_vec(0, hd).expect("lr");
            let ld: Vec<bf16> = loop_dev.read_vec(0, hd).expect("ld");
            assert_eq!(lr, ld, "loop_ortho_inject_devpos mismatch at step {step}");

            let or: Vec<bf16> = out_ref.read_vec(0, q_dim).expect("or");
            let od: Vec<bf16> = out_dev.read_vec(0, q_dim).expect("od");
            for (i, (a, b)) in or.iter().zip(od.iter()).enumerate() {
                assert!(
                    (a.to_f32() - b.to_f32()).abs() < 2e-3,
                    "step {step} idx {i}: scalar={} vs devlen={}",
                    a.to_f32(),
                    b.to_f32()
                );
            }
        }

        // 2) Full synthetic LoopedQwen35Model prefill + 16-step single-token decode replay parity.
        let cfg = mini_cfg(LoopDepth::Two, 32);
        let vocab = mini_vocab();
        let model = build_mini_model(Arc::clone(&ctx), cfg, false);
        let mut st = LmState::new(&ctx, &cfg).expect("st");
        let _ = model
            .forward_logits(&mut st, &[1, 4, 7, 10], Stage::Plan, &vocab)
            .expect("prefill");
        let mut run1 = Vec::with_capacity(16);
        for step in 0..16u32 {
            let logits = model
                .forward_logits(&mut st, &[44 + (step % 12)], Stage::Music, &vocab)
                .expect("decode 1");
            assert!(
                logits[vocab.first_music_id as usize..=vocab.last_music_id as usize]
                    .iter()
                    .all(|v| v.is_finite())
            );
            run1.push(logits);
        }
        assert_eq!(st.position(), 20);

        st.reset().expect("reset");
        let _ = model
            .forward_logits(&mut st, &[1, 4, 7, 10], Stage::Plan, &vocab)
            .expect("prefill 2");
        for step in 0..16u32 {
            let logits = model
                .forward_logits(&mut st, &[44 + (step % 12)], Stage::Music, &vocab)
                .expect("decode 2");
            assert_eq!(
                logits, run1[step as usize],
                "16-step replay drift at {step}"
            );
        }
    }
}
