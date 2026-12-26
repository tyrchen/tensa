//! Orthogonal end-to-end test suite for ACE-Music (`clade:VP-50`, Domain D20).
//!
//! Covers config/preset/domain validation, latent/frame geometry, shifted flow-matching schedules,
//! AB3 ODE integration with CFG guidance and overlap continuation, Threefry2x32 determinism,
//! three-stage LM masking/sampling/plan/ABC/DSpark invariants, centered iSTFT & `-16 LUFS` 24-bit
//! WAV mastering, streaming timeline & `MusicActor` lifecycle, `SongLibrary`, corrupt/traversal
//! checkpoint rejection, and Metal GPU kernel parity (`macOS`).
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{
    fs,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use tempfile::tempdir;
use tensa_ace_music::{
    core::{
        BUILTIN_PRESETS, Bpm, Caption, CoreError, DurationSecs, ExecutionMode, GenerationRequest,
        LoopDepth, Lyrics, MAX_CAPTION_BYTES, MAX_DURATION_SECS, MAX_LYRICS_BYTES,
        MAX_MUSIC_TOKENS, MUSIC_TOKEN_RATE_HZ, MUSIC_TOKEN_VOCAB, ModelManifest, MusicToken,
        PresetItem, RuntimeConfig, SAMPLE_RATE, SAMPLES_PER_FRAME, SamplingParams, SaveSongInput,
        Seed, SharedConfig, SongLibrary, Stage, WeightPrecision, find_preset,
        manifest::safe_join_canonical, validate_song_id,
    },
    decoder::{
        CenteredIstft, EAR_FFT_SIZE, EAR_HOP_SIZE, StereoPcm, TARGET_LUFS, compute_decoder_chunks,
        integrated_loudness_lufs, master_stereo_pcm, soft_clip_channel_4x, write_wav_24bit_stereo,
    },
    dit::{
        DEFAULT_AB3_STEPS, DIT_LATENT_CHANNELS, DitError, OverlapContinuation, erfinv_f64,
        format_dit_lyrics_text, format_dit_prompt_text, integrate_ab3, seeded_noise,
        shifted_time_grid, sinusoid_timestep_f32, solver::integrate_ab3_with_progress,
    },
    lm::{
        DeterministicRng, MAX_PLAN_RETRIES, MIN_AUTOMATIC_DURATION_SECS, PLAN_RETRY_SEED_STRIDE,
        PlanOverrides, VocabLayout, apply_plan_overrides, apply_stage_vocab_mask,
        apply_window_repetition_penalty, build_chat_prompt, build_music_stage_prefix,
        build_plan_prefix, completed_abc_prefix, parse_plan_yaml, plan_retry_seed,
        sample_from_logits, truncated_distribution, verify_speculative_block,
    },
    metal_runtime::SafetensorsReader,
    pipeline::{
        CODEC_TAIL_SAMPLES, GenerationBackend, MusicActor, PipelineError, SessionEvent,
        SessionStatus, SyntheticMusicBackend, Timeline,
    },
};
use validator::Validate as _;

fn sample_vocab() -> VocabLayout {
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

fn create_mock_model_tree(root: &Path) {
    fs::create_dir_all(root.join("lm/loop")).expect("mkdir lm/loop");
    fs::create_dir_all(root.join("dit/tokenizer")).expect("mkdir dit/tokenizer");
    fs::create_dir_all(root.join("decoder")).expect("mkdir decoder");

    fs::write(
        root.join("config.json"),
        r#"{"model":"ace-music-v1-flash"}"#,
    )
    .expect("write config");
    fs::write(root.join("lm/model.safetensors"), b"stub").expect("write lm");
    fs::write(root.join("lm/loop/weights.safetensors"), b"stub").expect("write loop");
    fs::write(
        root.join("lm/loop/config.json"),
        r#"{"injection":"orthoinj","ortho_eps":1e-6}"#,
    )
    .expect("write loop config");
    fs::write(root.join("dit/weights.safetensors"), b"stub").expect("write dit");
    fs::write(
        root.join("dit/config.json"),
        r#"{"patch_size":1,"sampler":{"num_steps":50,"cfg_scale":1.0,"shift":1.0}}"#,
    )
    .expect("write dit config");
    fs::write(root.join("decoder/weights.safetensors"), b"stub").expect("write dec");
    fs::write(
        root.join("decoder/config.json"),
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
    )
    .expect("write dec config");
}

#[test]
fn e2e_config_yaml_roundtrip_unknown_field_and_shared_swap_rejection() {
    let valid_yaml = r"
modelsDir: /tmp/ace-models
outputDir: /tmp/ace-out
port: 23800
mode: staged
lmPrecision: bf16
loopDepth: 3
enableDrafter: false
maxConcurrency: 4
requestTimeoutSecs: 3600
";
    let cfg = RuntimeConfig::from_yaml_str(valid_yaml).expect("valid yaml");
    assert_eq!(cfg.port, 23_800);
    assert_eq!(cfg.mode, ExecutionMode::Staged);
    assert_eq!(cfg.lm_precision, WeightPrecision::Bf16);
    assert_eq!(cfg.loop_depth, LoopDepth::Three);
    assert!(!cfg.enable_drafter);

    // Unknown field must be rejected (`deny_unknown_fields`).
    assert!(RuntimeConfig::from_yaml_str("unknownKnob: 1\n").is_err());

    // Boundary rejections for port, concurrency, and timeout.
    for bad in [
        "port: 0\n",
        "maxConcurrency: 0\n",
        "maxConcurrency: 5\n",
        "requestTimeoutSecs: 0\n",
        "requestTimeoutSecs: 3601\n",
    ] {
        assert!(
            matches!(
                RuntimeConfig::from_yaml_str(bad),
                Err(CoreError::Validation(_))
            ),
            "expected validation error for: {bad}"
        );
    }

    // SharedConfig rejects invalid swap without corrupting current snapshot.
    let shared = SharedConfig::new(cfg).expect("shared");
    let mut bad_next = (*shared.load()).clone();
    bad_next.port = 0;
    assert!(matches!(
        shared.replace(bad_next),
        Err(CoreError::Validation(_))
    ));
    assert_eq!(shared.load().port, 23_800);
}

#[test]
fn e2e_domain_primitives_boundary_and_rejection() {
    assert_eq!(DurationSecs::new(1).expect("min dur").get(), 1);
    assert_eq!(
        DurationSecs::new(MAX_DURATION_SECS).expect("max dur").get(),
        MAX_DURATION_SECS
    );
    assert!(DurationSecs::new(0).is_err());
    assert!(DurationSecs::new(MAX_DURATION_SECS + 1).is_err());

    assert_eq!(Bpm::new(20).expect("min bpm").get(), 20);
    assert_eq!(Bpm::new(300).expect("max bpm").get(), 300);
    assert!(Bpm::new(0).is_err());
    assert!(Bpm::new(19).is_err());
    assert!(Bpm::new(301).is_err());

    assert!(Caption::new("").is_err());
    assert!(Caption::new("   \t\n  ").is_err());
    assert!(Caption::new("bad\0caption").is_err());
    assert!(Caption::new("x".repeat(MAX_CAPTION_BYTES + 1)).is_err());
    assert_eq!(
        Caption::new("  warm cello  ").expect("trimmed").as_str(),
        "warm cello"
    );

    assert!(Lyrics::new("line\0nul").is_err());
    assert!(Lyrics::new("y".repeat(MAX_LYRICS_BYTES + 1)).is_err());

    let max_tok = u16::try_from(MUSIC_TOKEN_VOCAB - 1).expect("fits u16");
    assert_eq!(MusicToken::new(max_tok).expect("max tok").get(), max_tok);
    assert!(MusicToken::new(max_tok + 1).is_err());
    assert!(MusicToken::try_from(u32::MAX).is_err());
}

#[test]
fn e2e_lyrics_normalization_and_tag_only_detection() {
    let empty = Lyrics::new("  \r\n\t ").expect("empty");
    assert_eq!(empty.normalized(), "[Instrumental]");
    assert!(empty.is_instrumental());

    let tags_only = Lyrics::new("[00:00] [Intro]\r\n[Bridge]\r[Outro]").expect("tags");
    assert_eq!(tags_only.normalized(), "[Instrumental]");
    assert!(tags_only.is_instrumental());

    // Empty brackets `[]` or unclosed `[Verse` are not valid tag-only lines, so preserved.
    let malformed_tag = Lyrics::new("[]").expect("empty brackets");
    assert!(!malformed_tag.is_instrumental());

    let sung = Lyrics::new("[Verse 1]\r\nMoonlight on the strings\r\n[Chorus]").expect("sung");
    assert!(!sung.is_instrumental());
    assert_eq!(
        sung.normalized(),
        "[Verse 1]\nMoonlight on the strings\n[Chorus]"
    );
}

#[test]
fn e2e_builtin_presets_validity_and_request_construction() {
    assert!(!BUILTIN_PRESETS.is_empty());
    for preset in BUILTIN_PRESETS {
        let found = find_preset(&format!("  {}  ", preset.id.to_ascii_uppercase()))
            .expect("case-insensitive trimmed lookup");
        assert_eq!(found.id, preset.id);

        let item = PresetItem::from(preset);
        let json = serde_json::to_string(&item).expect("serialize preset");
        let rt: PresetItem = serde_json::from_str(&json).expect("deserialize preset");
        assert_eq!(rt, item);

        let req = GenerationRequest::builder()
            .caption(Caption::new(preset.caption).expect("valid preset caption"))
            .bpm(Some(
                Bpm::new(preset.default_bpm).expect("valid preset bpm"),
            ))
            .duration(Some(
                DurationSecs::new(preset.default_duration_secs).expect("valid preset dur"),
            ))
            .build();
        assert!(req.validate().is_ok());
    }
    assert!(find_preset("nonexistent-preset-id").is_none());
}

#[test]
fn e2e_sampling_params_boundary_and_non_finite_rejection() {
    let base = SamplingParams::music_default();
    assert!(base.validate().is_ok());

    let with_mod = |f: fn(&mut SamplingParams)| -> SamplingParams {
        let mut p = base;
        f(&mut p);
        p
    };
    let invalid_cases = [
        with_mod(|p| p.temperature = 0.04),
        with_mod(|p| p.temperature = 2.01),
        with_mod(|p| p.temperature = f32::NAN),
        with_mod(|p| p.temperature = f32::INFINITY),
        with_mod(|p| p.top_k = 0),
        with_mod(|p| p.top_k = 1_001),
        with_mod(|p| p.top_p = 0.005),
        with_mod(|p| p.top_p = 1.01),
        with_mod(|p| p.penalty = 0.99),
        with_mod(|p| p.penalty = 2.01),
        with_mod(|p| p.window = 101),
    ];
    for params in invalid_cases {
        assert!(params.validate().is_err(), "expected invalid: {params:?}");
        let req = GenerationRequest::builder()
            .caption(Caption::new("piano").expect("caption"))
            .music_sampling(params)
            .build();
        assert!(req.validate().is_err(), "nested validation must fail");
    }
}

#[test]
fn e2e_latent_frame_length_and_loop_depth_invariants() {
    assert_eq!(
        SAMPLES_PER_FRAME * MUSIC_TOKEN_RATE_HZ,
        SAMPLE_RATE as usize
    );
    assert_eq!(
        usize::from(MAX_DURATION_SECS) * MUSIC_TOKEN_RATE_HZ,
        MAX_MUSIC_TOKENS
    );

    for secs in [1u16, 15, 30, 90, 240, 600] {
        let d = DurationSecs::new(secs).expect("valid duration");
        assert_eq!(
            d.max_music_tokens(),
            usize::from(secs) * MUSIC_TOKEN_RATE_HZ
        );
    }

    for (depth, expected_layers) in [
        (LoopDepth::One, 24),
        (LoopDepth::Two, 32),
        (LoopDepth::Three, 40),
    ] {
        assert_eq!(depth.logical_layers(), expected_layers);
        let map = depth.physical_layer_map();
        assert_eq!(map.len(), expected_layers);
        assert!(map.iter().all(|&p| p < 24));
        let taps = depth.default_drafter_taps();
        assert!(taps.windows(2).all(|w| w[0] < w[1]));
        assert!(taps.iter().all(|&t| t < expected_layers));
    }
    assert!(LoopDepth::try_from(0).is_err());
    assert!(LoopDepth::try_from(4).is_err());
}

#[test]
fn e2e_flow_matching_time_grid_monotonicity_and_shift_curvature() {
    for bad_shift in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(shifted_time_grid(15, bad_shift).is_err());
    }
    assert!(shifted_time_grid(0, 1.0).is_err());

    let g_half = shifted_time_grid(DEFAULT_AB3_STEPS, 0.5).expect("shift 0.5");
    let g_one = shifted_time_grid(DEFAULT_AB3_STEPS, 1.0).expect("shift 1.0");
    let g_three = shifted_time_grid(DEFAULT_AB3_STEPS, 3.0).expect("shift 3.0");
    let g_five = shifted_time_grid(DEFAULT_AB3_STEPS, 5.0).expect("shift 5.0");

    for grid in [&g_half, &g_one, &g_three, &g_five] {
        assert_eq!(grid.len(), DEFAULT_AB3_STEPS + 1);
        assert!((grid[0] - 1.0).abs() < 1e-6);
        assert!(grid[DEFAULT_AB3_STEPS].abs() < 1e-6);
        assert!(grid.windows(2).all(|w| w[0] > w[1]));
    }
    // Larger shift pushes all interior timesteps closer to 1.0.
    for k in 1..DEFAULT_AB3_STEPS {
        assert!(g_half[k] < g_one[k]);
        assert!(g_one[k] < g_three[k]);
        assert!(g_three[k] < g_five[k]);
    }
}

#[test]
fn e2e_ab3_solver_cfg_guidance_identity_divergence_and_error_guards() {
    let x_init = vec![0.5f32, -0.25, 1.25, -0.75];
    let v_uncond = [0.2f32, -0.4, 0.1, 0.3];
    let v_cond = [0.8f32, 0.2, -0.5, -0.1];

    let run_cfg = |cfg_scale: f32| -> (Vec<f32>, usize) {
        let mut nfe = 0usize;
        let out = integrate_ab3(&x_init, DEFAULT_AB3_STEPS, 1.0, None, |_x, t| {
            nfe += 1;
            let weight = 0.5 + t;
            let v: Vec<f32> = v_uncond
                .iter()
                .zip(v_cond.iter())
                .map(|(&vu, &vc)| (vu + cfg_scale * (vc - vu)) * weight)
                .collect();
            Ok(v)
        })
        .expect("ab3");
        (out, nfe)
    };

    let (out_cond_only, nfe_cond) = {
        let mut nfe = 0usize;
        let out = integrate_ab3(&x_init, DEFAULT_AB3_STEPS, 1.0, None, |_x, t| {
            nfe += 1;
            let weight = 0.5 + t;
            Ok(v_cond.iter().map(|&vc| vc * weight).collect())
        })
        .expect("cond only");
        (out, nfe)
    };
    let (out_cfg1, nfe1) = run_cfg(1.0);
    let (out_cfg2, _) = run_cfg(2.0);
    let (out_cfg4, _) = run_cfg(4.0);

    assert_eq!(nfe_cond, DEFAULT_AB3_STEPS + 1);
    assert_eq!(nfe1, DEFAULT_AB3_STEPS + 1);

    // CFG scale = 1.0 must match pure conditional trajectory identically.
    for (a, b) in out_cfg1.iter().zip(out_cond_only.iter()) {
        assert!((a - b).abs() < 1e-6, "cfg=1.0 identity drift: {a} vs {b}");
    }

    // CFG scale > 1.0 diverges monotonically away from the cfg=1.0 trajectory.
    let l2 = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    };
    let d12 = l2(&out_cfg2, &out_cfg1);
    let d14 = l2(&out_cfg4, &out_cfg1);
    assert!(d12 > 0.1, "expected CFG divergence, got {d12}");
    assert!(
        (d14 / d12 - 3.0).abs() < 1e-4,
        "linear ODE CFG extrapolation ratio should be 3.0, got {}",
        d14 / d12
    );

    // Rejects NaN velocity, wrong-length velocity, and cooperative cancellation.
    assert!(matches!(
        integrate_ab3(&x_init, 4, 1.0, None, |_, _| Ok(vec![f32::NAN; 4])),
        Err(DitError::NumericalInstability(_))
    ));
    assert!(matches!(
        integrate_ab3(&x_init, 4, 1.0, None, |_, _| Ok(vec![0.0; 2])),
        Err(DitError::Shape(_))
    ));
    let mut seen_steps = 0usize;
    let cancel_err = integrate_ab3_with_progress(
        &x_init,
        8,
        1.0,
        None,
        |_, _| Ok(vec![0.0; 4]),
        |step, _| {
            seen_steps = step;
            if step == 3 {
                Err(DitError::Shape("cancelled".to_owned()))
            } else {
                Ok(())
            }
        },
    );
    assert!(cancel_err.is_err());
    assert_eq!(seen_steps, 3);
}

#[test]
fn e2e_threefry_noise_determinism_high_seed_bits_and_erfinv_symmetry() {
    assert!(seeded_noise(0, 42).is_empty());

    let a1 = seeded_noise(16, 0x0001_0000_0000_002A);
    let a2 = seeded_noise(16, 0x0001_0000_0000_002A);
    let b = seeded_noise(16, 0x0002_0000_0000_002A);
    assert_eq!(a1.len(), 16 * DIT_LATENT_CHANNELS);
    assert_eq!(a1, a2);
    assert_ne!(a1, b);
    assert!(a1.iter().all(|v| v.is_finite()));

    assert_eq!(erfinv_f64(0.0), 0.0);
    for x in [0.001, 0.25, 0.75, 0.99, 0.9999] {
        let pos = erfinv_f64(x);
        let neg = erfinv_f64(-x);
        assert!((pos + neg).abs() < 1e-12, "odd symmetry failed at {x}");
        assert!(pos > 0.0);
    }
}

#[test]
fn e2e_overlap_continuation_prefix_clamping_and_redo_stitching() {
    let ch = 4usize;
    let overlap = 6usize;
    let redo = 3usize;
    let reference: Vec<f32> = (0..(overlap * ch)).map(|i| 10.0 + i as f32).collect();
    let noise: Vec<f32> = (0..(8 * ch)).map(|i| -(i as f32)).collect();
    let cont = OverlapContinuation {
        reference: &reference,
        overlap_frames: overlap,
        redo_frames: redo,
        latent_channels: ch,
    };
    assert_eq!(cont.locked_frames(), 3);

    let mut state = vec![99.0f32; 8 * ch];
    cont.clamp_locked_prefix(&mut state, &noise, 0.25);
    let locked_elems = 3 * ch;
    for i in 0..locked_elems {
        let want = 0.75 * reference[i] + 0.25 * noise[i];
        assert!((state[i] - want).abs() < 1e-5);
    }
    // Non-locked elements remain untouched by clamp.
    assert!(
        state[locked_elems..]
            .iter()
            .all(|&v| (v - 99.0).abs() < 1e-6)
    );

    // Stitching restores [0..3) exact and blends redo frames [3..6) with alpha in {0.0, 0.5, 1.0}.
    let mut result = vec![0.0f32; 8 * ch];
    cont.stitch_after_ode(&mut result);
    assert_eq!(&result[..locked_elems], &reference[..locked_elems]);
    // Redo frame 0 (alpha=0.0) == reference; redo frame 1 (alpha=0.5) == 0.5 * ref; redo frame 2
    // (alpha=1.0) == 0.0.
    assert_eq!(&result[3 * ch..4 * ch], &reference[3 * ch..4 * ch]);
    for c in 0..ch {
        assert!((result[4 * ch + c] - 0.5 * reference[4 * ch + c]).abs() < 1e-5);
        assert!(result[5 * ch + c].abs() < 1e-6);
    }
}

#[test]
fn e2e_lm_stage_vocab_masking_penalty_and_sampler_error_guards() {
    let vocab = sample_vocab();
    assert_eq!(vocab.music_stage_rows(), 34);
    assert_eq!(vocab.decode_music_token(90), Some(0));
    assert_eq!(vocab.decode_music_token(121), Some(31));
    assert_eq!(vocab.decode_music_token(89), None);
    assert_eq!(vocab.decode_music_token(122), None);
    assert!(vocab.is_stop_token(Stage::Plan, vocab.think_end_token_id));
    assert!(!vocab.is_stop_token(Stage::Music, vocab.think_end_token_id));
    assert!(vocab.is_stop_token(Stage::Music, vocab.eos_token_id));
    assert!(vocab.is_stop_token(Stage::Abc, vocab.im_end_token_id));

    // Abc stage masks everything >= text_limit.
    let mut abc_logits = vec![1.0f32; vocab.vocab_size];
    apply_stage_vocab_mask(&mut abc_logits, Stage::Abc, &vocab);
    assert!(
        abc_logits[..vocab.text_limit as usize]
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(
        abc_logits[vocab.text_limit as usize..]
            .iter()
            .all(|v| v.is_infinite() && v.is_sign_negative())
    );

    // Window repetition penalty ignores tokens outside window and leaves penalty=1.0 untouched.
    let mut logits = vec![4.0f32, -4.0, 2.0, 1.0];
    let hist = [3u32, 0, 1, 0];
    apply_window_repetition_penalty(&mut logits, &hist, 2.0, 3);
    assert!((logits[0] - 1.0).abs() < 1e-5); // 4.0 / 2^2
    assert!((logits[1] - (-8.0)).abs() < 1e-5); // -4.0 * 2^1
    assert!((logits[3] - 1.0).abs() < 1e-6); // outside trailing window of 3

    // Sampler rejects empty, NaN, and all-masked logits; deterministic under same RNG seed.
    let params = SamplingParams::music_default();
    assert!(truncated_distribution(&[], &params).is_err());
    assert!(truncated_distribution(&[f32::NAN, 1.0], &params).is_err());
    assert!(truncated_distribution(&[f32::NEG_INFINITY; 8], &params).is_err());

    let mut r1 = DeterministicRng::new(999);
    let mut r2 = DeterministicRng::new(999);
    let sample_logits = [0.2f32, 1.5, 1.5, -0.3, 0.9];
    let s1: Vec<u32> = (0..16)
        .map(|_| sample_from_logits(&sample_logits, &params, &mut r1).expect("s1"))
        .collect();
    let s2: Vec<u32> = (0..16)
        .map(|_| sample_from_logits(&sample_logits, &params, &mut r2).expect("s2"))
        .collect();
    assert_eq!(s1, s2);
}

#[test]
fn e2e_lm_plan_yaml_parsing_overrides_and_retry_seeds() {
    // Chat prompt truncates long multi-byte UTF-8 safely without panicking.
    let long_cap = Caption::new("音乐".repeat(500)).expect("utf8 cap");
    let lyr = Lyrics::new("月光".repeat(500)).expect("utf8 lyr");
    let prompt = build_chat_prompt(&long_cap, &lyr, true);
    assert!(prompt.contains("use_abc: true<|im_end|>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));

    let prefix = build_plan_prefix(&PlanOverrides {
        bpm: Some(Bpm::new(128).expect("bpm")),
        ..PlanOverrides::default()
    });
    assert_eq!(prefix, "<think>\nbpm: 128\n");

    // Rejects empty block and missing duration.
    assert!(parse_plan_yaml("<think>\n</think>", "fb").is_err());
    assert!(parse_plan_yaml("<think>\nbpm: 120\n</think>", "fb").is_err());

    // Parses quoted values, comments, floats, and applies overrides + automatic 30s floor.
    let raw = "<think>\n# comment\nbpm: 92\ncaption: \"Warm jazz\"\nduration: 14.6 \
               seconds\nkeyscale: 'D minor'\ntimesignature: 3\nlanguage: none\n</think>";
    let mut plan = parse_plan_yaml(raw, "fallback").expect("plan");
    assert_eq!(plan.bpm, Some(92));
    assert_eq!(plan.caption, "Warm jazz");
    assert_eq!(plan.duration_secs, 15);
    assert_eq!(plan.keyscale.as_deref(), Some("D minor"));
    assert!(plan.language.is_none());

    apply_plan_overrides(&mut plan, &PlanOverrides::default());
    assert_eq!(plan.duration_secs, MIN_AUTOMATIC_DURATION_SECS);

    apply_plan_overrides(
        &mut plan,
        &PlanOverrides {
            bpm: Some(Bpm::new(140).expect("bpm")),
            duration: Some(DurationSecs::new(45).expect("dur")),
            keyscale: Some("G major".to_owned()),
            timesignature: Some("4".to_owned()),
        },
    );
    assert_eq!(plan.bpm, Some(140));
    assert_eq!(plan.duration_secs, 45);
    assert_eq!(plan.max_music_tokens(), 45 * MUSIC_TOKEN_RATE_HZ);
    assert!(plan.raw_think_block.contains("duration: 45"));

    let seeds: Vec<u64> = (0..MAX_PLAN_RETRIES)
        .map(|a| plan_retry_seed(42, a))
        .collect();
    assert_eq!(seeds[1] - seeds[0], PLAN_RETRY_SEED_STRIDE);
    assert_eq!(seeds.len(), MAX_PLAN_RETRIES as usize);
}

#[test]
fn e2e_lm_abc_score_truncation_and_music_prefix_routing() {
    let closed = "X:1\nM:4/4\nK:G\nG A B c | d e f g |\n</abc>";
    assert_eq!(
        completed_abc_prefix(closed).as_deref(),
        Some("X:1\nM:4/4\nK:G\nG A B c | d e f g |\n</abc>")
    );
    assert!(completed_abc_prefix("X:1\n% comment only\nK:C\n| |").is_none());
    assert!(completed_abc_prefix("").is_none());

    let cap = Caption::new("ambient strings").expect("cap");
    let lyr = Lyrics::new("").expect("lyr");
    let plan = parse_plan_yaml("<think>\nduration: 30\n</think>", "ambient strings").expect("plan");

    let with_abc = build_music_stage_prefix(&cap, &lyr, &plan, Some("X:1\nK:C\nC D |\n</abc>"));
    assert!(with_abc.contains("use_abc: true"));
    assert!(with_abc.contains("<abc>\nX:1"));

    let without_abc = build_music_stage_prefix(&cap, &lyr, &plan, None);
    assert!(without_abc.contains("use_abc: false"));
    assert!(!without_abc.contains("<abc>"));
}

#[test]
fn e2e_dspark_speculative_verification_guards_and_residual_redraw() {
    let mut rng = DeterministicRng::new(7);
    let p_a = vec![(10u32, 0.5f32), (11, 0.5)];
    let bonus = vec![(99u32, 1.0f32)];

    // Length mismatch must return error.
    assert!(
        verify_speculative_block(
            &[10, 11],
            std::slice::from_ref(&p_a),
            &[p_a.clone(), bonus.clone()],
            &mut rng,
        )
        .is_err()
    );
    assert!(
        verify_speculative_block(
            &[10],
            std::slice::from_ref(&p_a),
            std::slice::from_ref(&p_a),
            &mut rng,
        )
        .is_err()
    );

    // When target assigns 0 probability to drafted token 10, rejection is guaranteed and residual
    // must draw token 11 (the only positive residual mass `p - q`).
    let q_bad = vec![(10u32, 1.0f32)];
    let p_target = vec![(11u32, 1.0f32)];
    for _ in 0..32 {
        let out = verify_speculative_block(
            &[10],
            std::slice::from_ref(&q_bad),
            &[p_target.clone(), bonus.clone()],
            &mut rng,
        )
        .expect("verify");
        assert_eq!(out.accepted_count, 0);
        assert_eq!(out.next_anchor, 11);
    }
}

#[test]
fn e2e_dit_text_conditioning_format_and_sinusoid_timestep() {
    let prompt_na = format_dit_prompt_text("Warm lo-fi", None, None, None, 60);
    assert!(prompt_na.contains("- bpm: N/A\n"));
    assert!(prompt_na.contains("- timesignature: N/A\n"));
    assert!(prompt_na.contains("- keyscale: N/A\n"));
    assert!(prompt_na.contains("- duration: 60 seconds\n"));

    let prompt_full = format_dit_prompt_text("Synthpop", Some(120), Some("4"), Some("C major"), 90);
    assert!(prompt_full.contains("- bpm: 120\n"));
    assert!(prompt_full.contains("- keyscale: C major\n"));

    assert!(format_dit_lyrics_text(None, "[Instrumental]").starts_with("# Languages\nzxx\n"));
    assert!(format_dit_lyrics_text(Some("en"), "Hello").contains("# Lyric\nHello<|endoftext|>\n"));

    let emb0 = sinusoid_timestep_f32(0.0, 256);
    assert_eq!(emb0.len(), 256);
    assert!(emb0[..128].iter().all(|v| (v.to_f32() - 1.0).abs() < 1e-2));
    assert!(emb0[128..].iter().all(|v| v.to_f32().abs() < 1e-2));

    let emb_mid = sinusoid_timestep_f32(0.75, 256);
    for i in 0..128 {
        let c = emb_mid[i].to_f32();
        let s = emb_mid[128 + i].to_f32();
        assert!(
            (c * c + s * s - 1.0).abs() < 3e-2,
            "unit norm violated at {i}"
        );
    }
}

#[test]
fn e2e_decoder_chunk_partition_and_istft_bounds_rejection() {
    assert!(compute_decoder_chunks(100, 0, 0).is_err());
    assert!(compute_decoder_chunks(100, 32, 32).is_err());
    assert!(
        compute_decoder_chunks(0, 128, 32)
            .expect("empty")
            .is_empty()
    );

    for total in [1usize, 64, 128, 129, 256, 350, 768] {
        let chunks = compute_decoder_chunks(total, 128, 32).expect("chunks");
        let mut covered = 0usize;
        for ch in &chunks {
            assert!(ch.start < ch.end && ch.end <= total);
            assert!(ch.keep_local_start <= ch.keep_local_end);
            let global_keep_start = ch.start + ch.keep_local_start;
            let global_keep_end = ch.start + ch.keep_local_end;
            assert_eq!(
                global_keep_start, covered,
                "non-contiguous chunk coverage for total={total}"
            );
            covered = global_keep_end;
        }
        assert_eq!(covered, total, "total coverage mismatch for total={total}");
    }

    // CenteredIstft validation & 2048-bin (Nyquist-omitted) synthesis path.
    assert!(CenteredIstft::new(14, 4).is_err());
    assert!(CenteredIstft::new(1023, 256).is_err());
    assert!(CenteredIstft::new(1024, 0).is_err());
    assert!(CenteredIstft::new(1024, 2048).is_err());

    let istft = CenteredIstft::new(EAR_FFT_SIZE, EAR_HOP_SIZE).expect("istft");
    assert_eq!(istft.hop_size(), EAR_HOP_SIZE);
    assert!(
        istft
            .inverse(&[], 0, EAR_FFT_SIZE / 2)
            .expect("zero frames")
            .is_empty()
    );
    assert!(istft.inverse(&[0.0; 10], 1, 100).is_err());
    assert!(istft.inverse(&[0.0; 10], 1, EAR_FFT_SIZE / 2).is_err());

    let half_bins = EAR_FFT_SIZE / 2;
    let spec_zero = vec![0.0f32; 4 * half_bins * 2];
    let pcm = istft
        .inverse(&spec_zero, 4, half_bins)
        .expect("nyquist zero-pad");
    assert_eq!(pcm.len(), 4 * EAR_HOP_SIZE);
    assert!(pcm.iter().all(|&s| s.abs() < 1e-7));
}

#[test]
fn e2e_audio_mastering_loudness_soft_clip_and_24bit_wav_framing() {
    // Pure silence has no gated loudness blocks.
    let silence = vec![0.0f32; 48_000];
    assert!(integrated_loudness_lufs(&silence, &silence).is_none());
    assert!(soft_clip_channel_4x(&[], 1.0).is_empty());

    // Hot clipping signal (+12 dB) must be softly bounded into [-1.0, 1.0] without NaN/Inf.
    let hot: Vec<f32> = (0..4_800)
        .map(|i| 4.0 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let clipped = soft_clip_channel_4x(&hot, 1.0);
    assert_eq!(clipped.len(), hot.len());
    assert!(
        clipped
            .iter()
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
    );

    // Quiet 1s stereo sine mastered close to -16 LUFS.
    let quiet: Vec<f32> = (0..48_000)
        .map(|i| 0.02 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let (ml, mr) = master_stereo_pcm(&quiet, &quiet);
    let lufs = integrated_loudness_lufs(&ml, &mr).expect("lufs");
    assert!((lufs - TARGET_LUFS).abs() < 0.3, "got {lufs} LUFS");

    // 24-bit WAV framing header verification + channel mismatch rejection.
    let mut bad_buf = Vec::new();
    assert!(write_wav_24bit_stereo(&mut bad_buf, &[0.0; 4], &[0.0; 3]).is_err());

    let mut wav = Vec::new();
    let frames = 128usize;
    write_wav_24bit_stereo(&mut wav, &ml[..frames], &mr[..frames]).expect("write wav");
    assert_eq!(wav.len(), 44 + frames * 6);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1); // PCM
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2); // Stereo
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        SAMPLE_RATE
    );
    assert_eq!(u16::from_le_bytes([wav[32], wav[33]]), 6); // block_align = 2 * 3
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 24); // 24-bit
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(
        u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize,
        frames * 6
    );
}

#[test]
fn e2e_timeline_fixed_window_and_error_guards() {
    assert!(Timeline::new(0, false).is_err());
    assert!(Timeline::new(15, false).is_err());
    assert!(Timeline::new(12, true).is_ok());
    assert!(Timeline::new(32, false).is_ok());

    // Fixed window waits until 768 tokens when stream is open.
    let fixed = Timeline::new(16, true).expect("fixed");
    assert!(fixed.next_window(256, false).is_none());
    let w_fixed = fixed.next_window(768, false).expect("768 ready");
    assert_eq!((w_fixed.start, w_fixed.end, w_fixed.overlap), (0, 768, 0));

    // Error guards: invalid latent length, invalid codec_tail, non-finite PCM.
    let mut tl = Timeline::streaming_default();
    let w0 = tl.next_window(64, true).expect("final short window");
    let good_lat = vec![0.25f32; w0.len() * DIT_LATENT_CHANNELS];
    let n_samples = w0.len() * SAMPLES_PER_FRAME;
    let good_pcm = StereoPcm {
        left: vec![0.1f32; n_samples],
        right: vec![-0.1f32; n_samples],
    };

    assert!(tl.accept(w0, &[0.0; 10], &good_pcm, 0, 0).is_err());
    assert!(tl.accept(w0, &good_lat, &good_pcm, 0, 123).is_err());

    let mut nan_pcm = good_pcm.clone();
    nan_pcm.left[0] = f32::NAN;
    assert!(tl.accept(w0, &good_lat, &nan_pcm, 0, 0).is_err());

    // Accept valid window with CODEC_TAIL_SAMPLES and verify committed + finish.
    let trimmed_len = n_samples - CODEC_TAIL_SAMPLES;
    let trimmed_pcm = StereoPcm {
        left: vec![0.2f32; trimmed_len],
        right: vec![-0.2f32; trimmed_len],
    };
    let (off, committed) = tl
        .accept(w0, &good_lat, &trimmed_pcm, 0, CODEC_TAIL_SAMPLES)
        .expect("accept");
    assert_eq!(off, 0);
    assert_eq!(committed.left.len(), trimmed_len);
    assert_eq!(tl.committed_samples(), trimmed_len);
    let (_, tail) = tl.finish();
    assert!(tail.left.is_empty());
}

#[test]
fn e2e_synthetic_backend_seed_reproducibility_and_cancellation() {
    let backend = SyntheticMusicBackend {
        window_delay_ms: 0,
        max_frames: 48,
    };
    let make_req = |seed: u64, use_abc: bool| {
        GenerationRequest::builder()
            .caption(Caption::new("Minimalist felt piano pulse").expect("cap"))
            .lyrics(Lyrics::new("").expect("lyr"))
            .duration(Some(DurationSecs::new(30).expect("dur")))
            .bpm(Some(Bpm::new(108).expect("bpm")))
            .use_abc(use_abc)
            .seed(Some(Seed(seed)))
            .build()
    };

    let cancel = AtomicBool::new(false);
    let mut events_a = Vec::new();
    let out_a1 = backend
        .generate("s1", &make_req(777, true), &cancel, &mut |ev| {
            events_a.push(ev)
        })
        .expect("gen a1");
    let out_a2 = backend
        .generate("s2", &make_req(777, true), &cancel, &mut |_| {})
        .expect("gen a2");
    let out_b = backend
        .generate("s3", &make_req(778, false), &cancel, &mut |_| {})
        .expect("gen b");

    assert_eq!(out_a1.music_tokens, out_a2.music_tokens);
    assert_eq!(out_a1.mastered_pcm.left, out_a2.mastered_pcm.left);
    assert_eq!(out_a1.wav_bytes, out_a2.wav_bytes);
    assert_ne!(out_a1.music_tokens, out_b.music_tokens);
    assert!(out_a1.abc.is_some());
    assert!(out_b.abc.is_none());
    assert!(
        events_a
            .iter()
            .any(|e| matches!(e, SessionEvent::AbcReady { .. }))
    );

    // Pre-cancelled token immediately returns Cancelled.
    let pre_cancel = AtomicBool::new(true);
    let err = backend.generate("s4", &make_req(777, false), &pre_cancel, &mut |_| {});
    assert!(matches!(err, Err(PipelineError::Cancelled)));
}

#[tokio::test]
async fn e2e_music_actor_session_lifecycle_errors_and_shutdown() {
    let backend = Arc::new(SyntheticMusicBackend {
        window_delay_ms: 0,
        max_frames: 20,
    });
    let actor = MusicActor::spawn(backend, 1);
    let handle = actor.handle();
    assert_eq!(handle.backend_name(), "synthetic-deterministic");
    assert!(handle.is_model_loaded());

    // Unknown session lookups fail cleanly.
    assert!(matches!(
        handle.cancel("song-999999").await,
        Err(PipelineError::SessionNotFound(_))
    ));
    assert!(matches!(
        handle.wav_bytes("song-999999"),
        Err(PipelineError::SessionNotFound(_))
    ));
    assert!(handle.snapshot("song-999999").is_none());

    let req = GenerationRequest::builder()
        .caption(Caption::new("Cinematic documentary strings").expect("cap"))
        .duration(Some(DurationSecs::new(30).expect("dur")))
        .seed(Some(Seed(101)))
        .build();
    let sid = handle.submit(req.clone()).await.expect("submit");
    let (replayed, mut rx) = handle.subscribe(&sid).expect("subscribe");

    let mut done = replayed
        .iter()
        .any(|e| matches!(e, SessionEvent::Completed { .. }));
    if !done {
        let deadline = tokio::time::sleep(Duration::from_secs(10));
        tokio::pin!(deadline);
        while !done {
            tokio::select! {
                ev = rx.recv() => {
                    if let Ok(SessionEvent::Completed { .. }) = ev {
                        done = true;
                    }
                }
                () = &mut deadline => break,
            }
        }
    }
    assert!(done, "session did not complete in time");
    let snap = handle.snapshot(&sid).expect("snapshot");
    assert_eq!(snap.status, SessionStatus::Completed);
    let wav = handle.wav_bytes(&sid).expect("wav");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");

    // Submit after shutdown returns ActorClosed.
    handle.shutdown().await;
    assert!(matches!(
        handle.submit(req).await,
        Err(PipelineError::ActorClosed)
    ));
    actor.stop().await;
}

#[test]
fn e2e_song_library_atomic_persistence_and_traversal_rejection() {
    let tmp = tempdir().expect("tempdir");
    let lib = SongLibrary::open(tmp.path()).expect("open lib");

    for bad_id in ["", "../escape", "dir/sub", "has space", &"a".repeat(65)] {
        assert!(
            validate_song_id(bad_id).is_err(),
            "should reject id '{bad_id}'"
        );
    }

    // Empty / NUL / oversized titles rejected.
    let base_input = SaveSongInput {
        id: None,
        title: "Midnight Piano".to_owned(),
        caption: "Felt piano".to_owned(),
        lyrics: "[Instrumental]".to_owned(),
        bpm: Some(76),
        keyscale: Some("A minor".to_owned()),
        timesignature: Some("4".to_owned()),
        language: Some("zxx".to_owned()),
        abc: None,
        preset: Some("motif-warm-piano".to_owned()),
        mode: ExecutionMode::Streamed,
        seed: Some(7),
        duration_secs: 10.0,
    };
    let mut bad_title = base_input.clone();
    bad_title.title = "   ".to_owned();
    assert!(lib.save(bad_title, b"RIFF").is_err());

    let mut nul_title = base_input.clone();
    nul_title.title = "a\0b".to_owned();
    assert!(lib.save(nul_title, b"RIFF").is_err());

    let saved = lib
        .save(base_input, b"RIFF\x24\x00\x00\x00WAVE")
        .expect("save");
    assert!(saved.id.starts_with("midnight-piano-"));
    assert_eq!(lib.list().expect("list").len(), 1);
    assert_eq!(lib.get_meta(&saved.id).expect("meta").bpm, Some(76));
    assert_eq!(
        lib.read_wav(&saved.id).expect("wav"),
        b"RIFF\x24\x00\x00\x00WAVE"
    );

    // Corrupt meta.json is cleanly rejected.
    fs::write(tmp.path().join(&saved.id).join("meta.json"), b"{corrupt").expect("corrupt");
    assert!(lib.get_meta(&saved.id).is_err());
    assert!(lib.delete(&saved.id).expect("delete"));
    assert!(!lib.delete(&saved.id).expect("second delete"));
}

#[test]
fn e2e_manifest_missing_corrupt_wrong_model_and_traversal_rejection() {
    let dir = tempdir().expect("tempdir");
    assert!(
        ModelManifest::load(
            &dir.path().join("does-not-exist"),
            WeightPrecision::Int4,
            LoopDepth::Two
        )
        .is_err()
    );

    // Valid tree succeeds.
    create_mock_model_tree(dir.path());
    let manifest = ModelManifest::load(dir.path(), WeightPrecision::Int8, LoopDepth::Three)
        .expect("valid manifest");
    assert_eq!(manifest.resolved_precision, WeightPrecision::Int8);
    assert_eq!(manifest.loop_depth, LoopDepth::Three);

    // Path traversal / absolute / NUL rejected.
    assert!(matches!(
        safe_join_canonical(dir.path(), Path::new("../outside")),
        Err(CoreError::InvalidPath { .. })
    ));
    assert!(matches!(
        safe_join_canonical(dir.path(), Path::new("/etc/hosts")),
        Err(CoreError::InvalidPath { .. })
    ));

    // Wrong model identifier rejected.
    fs::write(dir.path().join("config.json"), r#"{"model":"wrong-model"}"#).expect("write");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Manifest(_))
    ));
    fs::write(
        dir.path().join("config.json"),
        r#"{"model":"ace-music-v1-flash"}"#,
    )
    .expect("restore");

    // Invalid orthoinj ortho_eps rejected.
    fs::write(
        dir.path().join("lm/loop/config.json"),
        r#"{"injection":"orthoinj","ortho_eps":0.0}"#,
    )
    .expect("write");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Manifest(_))
    ));
    fs::write(
        dir.path().join("lm/loop/config.json"),
        r#"{"injection":"orthoinj","ortho_eps":1e-6}"#,
    )
    .expect("restore");

    // Invalid DiT patch_size rejected.
    fs::write(
        dir.path().join("dit/config.json"),
        r#"{"patch_size":2,"sampler":{"num_steps":15,"cfg_scale":1.0,"shift":1.0}}"#,
    )
    .expect("write");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Manifest(_))
    ));
    fs::write(
        dir.path().join("dit/config.json"),
        r#"{"patch_size":1,"sampler":{"num_steps":15,"cfg_scale":1.0,"shift":1.0}}"#,
    )
    .expect("restore");

    // Invalid decoder overlap >= chunk_frames rejected.
    fs::write(
        dir.path().join("decoder/config.json"),
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":64,"chunk_overlap":64}"#,
    )
    .expect("write");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Manifest(_))
    ));
}

#[test]
fn e2e_safetensors_corrupt_and_missing_checkpoint_rejection() {
    let dir = tempdir().expect("tempdir");
    assert!(SafetensorsReader::open(&dir.path().join("missing.safetensors")).is_err());

    let corrupt = dir.path().join("corrupt.safetensors");
    fs::write(&corrupt, b"not-a-safetensors-header").expect("write");
    assert!(SafetensorsReader::open(&corrupt).is_err());

    let empty = dir.path().join("empty.safetensors");
    fs::write(&empty, b"").expect("write");
    assert!(SafetensorsReader::open(&empty).is_err());
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_parity {
    use half::bf16;
    use tensa_ace_music::metal_runtime::{
        LinearWeight, MetalContext,
        dit_ops::encode_dit_reverse_rows_bf16,
        ops::{encode_linear, encode_rmsnorm_offset_bf16, encode_swiglu_split_bf16},
        quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32,
    };

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * scale
            })
            .collect()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xd, yd) = (f64::from(x), f64::from(y));
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn e2e_metal_bf16_int8_int4_linear_kernel_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let (k, n) = (64usize, 32usize);
        let w_f32 = det_vec(10, n * k, 0.5);
        let b_f32 = det_vec(11, n, 0.1);
        let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let b_bf16: Vec<bf16> = b_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        // Rejects non-multiple-of-32 in_features for group-32 quantization.
        assert!(quantize_bf16_to_int8_g32(&ctx, &[bf16::ZERO; 30], 1, 30, None).is_err());
        assert!(quantize_bf16_to_int4_g32(&ctx, &[bf16::ZERO; 30], 1, 30, None).is_err());

        let w_dense = LinearWeight::Bf16 {
            weight: ctx.buffer_from_slice(&w_bf16).expect("w"),
            bias: Some(ctx.buffer_from_slice(&b_bf16).expect("b")),
            in_features: k,
            out_features: n,
        };
        let w_i8 = quantize_bf16_to_int8_g32(
            &ctx,
            &w_bf16,
            n,
            k,
            Some(ctx.buffer_from_slice(&b_bf16).expect("b8")),
        )
        .expect("q8");
        let w_i4 = quantize_bf16_to_int4_g32(
            &ctx,
            &w_bf16,
            n,
            k,
            Some(ctx.buffer_from_slice(&b_bf16).expect("b4")),
        )
        .expect("q4");

        for rows in [1usize, 16usize] {
            let x_f32 = det_vec(20 + rows as u64, rows * k, 0.6);
            let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");

            let mut cpu_ref = vec![0.0f32; rows * n];
            for r in 0..rows {
                for j in 0..n {
                    let mut acc = b_f32[j];
                    for p in 0..k {
                        acc += x_f32[r * k + p] * w_f32[j * k + p];
                    }
                    cpu_ref[r * n + j] = acc;
                }
            }

            for (label, weight, min_cos) in [
                ("bf16", &w_dense, 0.999),
                ("int8_g32", &w_i8, 0.997),
                ("int4_g32", &w_i4, 0.97),
            ] {
                let out_buf = ctx.alloc_buffer(rows * n * 2).expect("out");
                let batch = ctx.begin_batch().expect("batch");
                encode_linear(
                    &ctx,
                    &batch,
                    x_buf.as_slice(),
                    weight,
                    out_buf.as_slice(),
                    rows,
                )
                .expect("encode_linear");
                batch.commit_and_wait().expect("commit");
                let got: Vec<f32> = out_buf
                    .read_vec::<bf16>(0, rows * n)
                    .expect("read")
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let cos = cosine_sim(&got, &cpu_ref);
                assert!(
                    cos >= min_cos,
                    "{label} rows={rows} cosine similarity too low: {cos:.6} < {min_cos}"
                );
            }
        }
    }

    #[test]
    fn e2e_metal_rmsnorm_swiglu_and_dit_reverse_rows_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let (rows, dim) = (8usize, 64usize);
        let x_f32 = det_vec(30, rows * dim, 1.0);
        let w_f32 = det_vec(31, dim, 0.25);
        let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        // 1) Zero-centered RMSNorm: (1 + w) * x / sqrt(mean(x^2) + eps)
        let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");
        let w_buf = ctx.buffer_from_slice(&w_bf16).expect("w");
        let y_buf = ctx.alloc_buffer(rows * dim * 2).expect("y");
        let rev_buf = ctx.alloc_buffer(rows * dim * 2).expect("rev");
        let batch = ctx.begin_batch().expect("batch");
        encode_rmsnorm_offset_bf16(
            &ctx,
            &batch,
            x_buf.as_slice(),
            w_buf.as_slice(),
            y_buf.as_slice(),
            rows,
            dim,
            1e-6,
        )
        .expect("rmsnorm");
        encode_dit_reverse_rows_bf16(
            &ctx,
            &batch,
            x_buf.as_slice(),
            rev_buf.as_slice(),
            rows,
            dim,
        )
        .expect("reverse_rows");
        batch.commit_and_wait().expect("commit");

        let y_gpu: Vec<f32> = y_buf
            .read_vec::<bf16>(0, rows * dim)
            .expect("read y")
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let mut y_cpu = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let ms = x_f32[r * dim..(r + 1) * dim]
                .iter()
                .map(|&v| v * v)
                .sum::<f32>()
                / (dim as f32);
            let inv = (ms + 1e-6).sqrt().recip();
            for d in 0..dim {
                y_cpu[r * dim + d] = x_f32[r * dim + d] * inv * (1.0 + w_f32[d]);
            }
        }
        assert!(cosine_sim(&y_gpu, &y_cpu) > 0.999);

        // Reverse rows must match row `rows - 1 - r` bit-for-bit.
        let rev_gpu = rev_buf.read_vec::<bf16>(0, rows * dim).expect("read rev");
        for r in 0..rows {
            let src_row = &x_bf16[(rows - 1 - r) * dim..(rows - r) * dim];
            let dst_row = &rev_gpu[r * dim..(r + 1) * dim];
            assert_eq!(dst_row, src_row, "reverse row mismatch at {r}");
        }

        // 2) Split SwiGLU: silu(gate) * up
        let inter = 32usize;
        let gu_f32 = det_vec(40, rows * 2 * inter, 1.0);
        let gu_bf16: Vec<bf16> = gu_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let gu_buf = ctx.buffer_from_slice(&gu_bf16).expect("gu");
        let sw_buf = ctx.alloc_buffer(rows * inter * 2).expect("sw");
        let batch2 = ctx.begin_batch().expect("batch2");
        encode_swiglu_split_bf16(
            &ctx,
            &batch2,
            gu_buf.as_slice(),
            sw_buf.as_slice(),
            rows,
            inter,
        )
        .expect("swiglu");
        batch2.commit_and_wait().expect("commit2");
        let sw_gpu: Vec<f32> = sw_buf
            .read_vec::<bf16>(0, rows * inter)
            .expect("read sw")
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let mut sw_cpu = vec![0.0f32; rows * inter];
        for r in 0..rows {
            for j in 0..inter {
                let g = gu_f32[r * 2 * inter + j];
                let u = gu_f32[r * 2 * inter + inter + j];
                sw_cpu[r * inter + j] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        assert!(cosine_sim(&sw_gpu, &sw_cpu) > 0.999);
    }
}
