//! Strictly orthogonal, brutal, lifecycle, security, and neural composition E2E test suite for
//! `ace-music-pipeline` (`clade:VP-50`, Domain D53).
//!
//! - **Cross-platform CPU suite (25 tests)**:
//!   - Adversarial request/preset/duration/seed/BPM/lyrics/tags validation (CJK, Emoji, ZWJ, RTL,
//!     exact UTF-8 byte-cap boundaries, control/NUL rejection, all `BUILTIN_PRESETS` E2E, `Seed`
//!     0/MAX, `Bpm` 20/300, `DurationSecs` 1/600, all 3 `ExecutionMode` variants)
//!   - `resolve_vocab_layout` exact ID mapping & per-token missing rejection
//!   - CWE-22 path traversal attacks on `safe_join_canonical`, `ModelManifest`, and `SongLibrary`,
//!     plus malformed config/manifest JSON & missing artifacts
//!   - `Timeline` multi-window crossfade continuity, `redo_frames` (12/16/32) locked-boundary
//!     exactness, fixed-window multi-hop/early-EOS, and stale/NaN/offset error guards
//!   - `master_and_encode_wav` silence/overload/mismatch invariants & scheduler CFG/sigma pipeline
//!     composition
//!   - `MusicActor` concurrent semaphore & FIFO eviction, failed-backend & panicking-backend
//!     isolation/recovery, queued-session cancellation, post-completion replay with >256 progress
//!     events, and `unload_models` lifecycle delegation
//! - **Apple Metal GPU E2E suite (15 tests, `#[cfg(all(target_os = "macos", not(feature =
//!   "cuda")))]`)**:
//!   - Full tiny synthetic neural `LM -> TextEncoder -> DiT -> EAR-VAE2 SpecDecoder ->
//!     Mastering/WAV` composition: bit-exact fixed-seed determinism, different-seed divergence,
//!     10-cycle reuse & reset zero-drift, mid-DiT/mid-VAE cancellation recovery, multi-preset
//!     conditioning distinctness, `BF16`/`INT8`/`INT4` parity on LM & DiT, ABC vs non-ABC 3-stage
//!     routing, 2-window `OverlapContinuation` to decoder, `LoopDepth::{One, Two, Three}` E2E,
//!     overflow/shape error recovery, `MetalMusicEngine::load` staged & missing-tokenizer guards,
//!     neural backend through async `MusicActor`, and single-chunk vs multi-chunk decoder WAV
//!     composition.
//!
//! Zero overlap with `ace_music_e2e.rs` and `ace_music_core_e2e.rs`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tempfile::tempdir;
use tensa_ace_music::{
    core::{
        BUILTIN_PRESETS, Bpm, Caption, CoreError, DurationSecs, ExecutionMode, GenerationRequest,
        LoopDepth, Lyrics, MAX_CAPTION_BYTES, MAX_DURATION_SECS, MAX_LYRICS_BYTES, ModelManifest,
        SAMPLE_RATE, SAMPLES_PER_FRAME, SaveSongInput, Seed, SongLibrary, Stage, WeightPrecision,
        manifest::safe_join_canonical, validate_song_id,
    },
    decoder::StereoPcm,
    dit::{DIT_LATENT_CHANNELS, integrate_ab3, shifted_time_grid},
    lm::parse_plan_yaml,
    pipeline::{
        CODEC_TAIL_SAMPLES, DEFAULT_MAX_RETAINED_SESSIONS, GenerationBackend, GenerationOutput,
        MusicActor, PipelineError, PipelineResult, SessionEvent, SessionStatus,
        SyntheticMusicBackend, Timeline, master_and_encode_wav, resolve_vocab_layout,
    },
};
use tokenizers::Tokenizer;
use validator::Validate as _;

fn decode_i24_le(b: [u8; 3]) -> i32 {
    let raw = i32::from(b[0]) | (i32::from(b[1]) << 8) | (i32::from(b[2]) << 16);
    if (raw & 0x0080_0000) != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
    }
}

fn build_wordlevel_tokenizer(entries: &[(&str, u32)], unk: &str) -> Tokenizer {
    let mut vocab = serde_json::Map::new();
    for &(tok, id) in entries {
        vocab.insert(tok.to_owned(), serde_json::json!(id));
    }
    let json = serde_json::json!({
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
            "unk_token": unk
        }
    });
    Tokenizer::from_bytes(serde_json::to_vec(&json).expect("tok json")).expect("tokenizer")
}

fn create_valid_mock_tree(root: &Path) {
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
    .expect("write loop cfg");
    fs::write(root.join("dit/weights.safetensors"), b"stub").expect("write dit");
    fs::write(
        root.join("dit/config.json"),
        r#"{"patch_size":1,"sampler":{"num_steps":15,"cfg_scale":1.0,"shift":1.0}}"#,
    )
    .expect("write dit cfg");
    fs::write(root.join("decoder/weights.safetensors"), b"stub").expect("write dec");
    fs::write(
        root.join("decoder/config.json"),
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
    )
    .expect("write dec cfg");
}

// ===========================================================================
// Cross-platform CPU lifecycle, security & composition invariants (25 tests)
// ===========================================================================

#[test]
fn pipeline_cpu_request_unicode_cjk_emoji_rtl_lyrics_and_caption_roundtrip() {
    let caption = Caption::new("霓虹雨夜 🌧️🎹 — ليل موسيقي & Café\u{0301}").expect("unicode cap");
    let lyrics =
        Lyrics::new("[主歌 1]\r\n星光落进黑白键 ✨👩‍🎤\r\nשלום עולם — مرحبا\r\n[副歌]\n夜风轻唱")
            .expect("unicode lyrics");

    let req = GenerationRequest::builder()
        .caption(caption)
        .lyrics(lyrics)
        .bpm(Some(Bpm::new(96).expect("bpm")))
        .duration(Some(DurationSecs::new(15).expect("dur")))
        .seed(Some(Seed(53)))
        .build();
    assert!(req.validate().is_ok());

    let json = serde_json::to_string(&req).expect("ser");
    let rt: GenerationRequest = serde_json::from_str(&json).expect("de");
    assert_eq!(rt.caption.as_str(), req.caption.as_str());
    assert_eq!(rt.lyrics.normalized(), req.lyrics.normalized());

    let backend = SyntheticMusicBackend {
        window_delay_ms: 0,
        max_frames: 16,
    };
    let cancel = AtomicBool::new(false);
    let out = backend
        .generate("unicode-1", &rt, &cancel, &mut |_| {})
        .expect("generate unicode");
    assert!(out.plan.caption.contains("霓虹雨夜"));
    assert_eq!(&out.wav_bytes[0..4], b"RIFF");
}

#[test]
fn pipeline_cpu_request_utf8_byte_cap_boundaries_and_nul_rejection() {
    // Exact MAX_CAPTION_BYTES using 3-byte CJK + ASCII padding fits; +1 byte rejected.
    let cjk_chunks = MAX_CAPTION_BYTES / 3;
    let rem = MAX_CAPTION_BYTES % 3;
    let exact_cap = format!("{}{}", "音".repeat(cjk_chunks), "a".repeat(rem));
    assert_eq!(exact_cap.len(), MAX_CAPTION_BYTES);
    assert!(Caption::new(exact_cap.clone()).is_ok());
    assert!(Caption::new(format!("{exact_cap}a")).is_err());
    assert!(Caption::new("valid\0tail").is_err());

    let exact_lyr = "a".repeat(MAX_LYRICS_BYTES);
    assert!(Lyrics::new(exact_lyr.clone()).is_ok());
    assert!(Lyrics::new(format!("{exact_lyr}b")).is_err());
    assert!(Lyrics::new("\0lead").is_err());
}

#[test]
fn pipeline_cpu_preset_catalog_full_pipeline_generation_parity() {
    let backend = SyntheticMusicBackend {
        window_delay_ms: 0,
        max_frames: 16,
    };
    let cancel = AtomicBool::new(false);

    // Validate every built-in preset's GenerationRequest; run full audio synthesis on 3
    // representative presets across the catalog so runtime stays well under 1s.
    assert!(BUILTIN_PRESETS.len() >= 3);
    for (idx, preset) in BUILTIN_PRESETS.iter().enumerate() {
        let req = GenerationRequest::builder()
            .caption(Caption::new(preset.caption).expect("preset caption"))
            .lyrics(Lyrics::new("").expect("instrumental"))
            .bpm(Some(Bpm::new(preset.default_bpm).expect("preset bpm")))
            .duration(Some(
                DurationSecs::new(preset.default_duration_secs).expect("preset dur"),
            ))
            .seed(Some(Seed(1000 + idx as u64)))
            .build();
        assert!(req.validate().is_ok());
        if idx < 3 {
            let out = backend
                .generate(preset.id, &req, &cancel, &mut |_| {})
                .expect("preset gen");
            assert_eq!(out.plan.bpm, Some(preset.default_bpm));
            assert_eq!(out.plan.duration_secs, preset.default_duration_secs);
            assert_eq!(&out.wav_bytes[0..4], b"RIFF");
            assert!(
                out.mastered_pcm
                    .left
                    .iter()
                    .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
            );
        }
    }
}

#[test]
fn pipeline_cpu_seed_u64_boundaries_zero_max_and_divergence() {
    let backend = SyntheticMusicBackend {
        window_delay_ms: 0,
        max_frames: 16,
    };
    let cancel = AtomicBool::new(false);
    let run = |seed: u64| {
        let req = GenerationRequest::builder()
            .caption(Caption::new("Synth arpeggio").expect("cap"))
            .duration(Some(DurationSecs::new(5).expect("dur")))
            .seed(Some(Seed(seed)))
            .build();
        backend
            .generate("s", &req, &cancel, &mut |_| {})
            .expect("gen")
    };

    let o0_a = run(0);
    let o0_b = run(0);
    let o1 = run(1);
    let o_max_a = run(u64::MAX);
    let o_max_b = run(u64::MAX);

    assert_eq!(o0_a.music_tokens, o0_b.music_tokens);
    assert_eq!(o_max_a.music_tokens, o_max_b.music_tokens);
    assert_ne!(o0_a.music_tokens, o1.music_tokens);
    assert_ne!(o0_a.music_tokens, o_max_a.music_tokens);
    assert!(o_max_a.wav_bytes.len() > 44);
}

#[test]
fn pipeline_cpu_bpm_and_duration_extremes_end_to_end() {
    let backend = SyntheticMusicBackend {
        window_delay_ms: 0,
        max_frames: 16,
    };
    let cancel = AtomicBool::new(false);

    for &(bpm, dur) in &[(20u16, 1u16), (300, MAX_DURATION_SECS)] {
        let req = GenerationRequest::builder()
            .caption(Caption::new("Extreme tempo test").expect("cap"))
            .bpm(Some(Bpm::new(bpm).expect("bpm")))
            .duration(Some(DurationSecs::new(dur).expect("dur")))
            .seed(Some(Seed(7)))
            .build();
        assert!(req.validate().is_ok());

        let mut plan_bpm = None;
        let mut plan_dur = None;
        let out = backend
            .generate("ext", &req, &cancel, &mut |ev| {
                if let SessionEvent::PlanReady {
                    bpm, duration_secs, ..
                } = ev
                {
                    plan_bpm = bpm;
                    plan_dur = Some(duration_secs);
                }
            })
            .expect("gen");
        assert_eq!(plan_bpm, Some(bpm));
        assert_eq!(plan_dur, Some(dur));
        assert_eq!(out.plan.bpm, Some(bpm));
        assert_eq!(out.plan.duration_secs, dur);
    }
}

#[test]
fn pipeline_cpu_execution_mode_streamed_wholesong_staged_event_invariants() {
    let backend = SyntheticMusicBackend {
        window_delay_ms: 0,
        max_frames: 16,
    };
    let cancel = AtomicBool::new(false);

    for mode in [
        ExecutionMode::Streamed,
        ExecutionMode::WholeSong,
        ExecutionMode::Staged,
    ] {
        let req = GenerationRequest::builder()
            .caption(Caption::new("Orchestral motif").expect("cap"))
            .duration(Some(DurationSecs::new(10).expect("dur")))
            .mode(mode)
            .use_abc(true)
            .seed(Some(Seed(99)))
            .build();

        let mut events = Vec::new();
        let out = backend
            .generate("mode-test", &req, &cancel, &mut |ev| events.push(ev))
            .expect("gen");

        assert!(matches!(
            events.first(),
            Some(SessionEvent::Started { mode: m, .. }) if *m == mode
        ));
        let stages: Vec<Stage> = events
            .iter()
            .filter_map(|e| match e {
                SessionEvent::StageChanged { stage } => Some(*stage),
                _ => None,
            })
            .collect();
        assert_eq!(stages, vec![Stage::Plan, Stage::Abc, Stage::Music]);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, SessionEvent::PlanReady { .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, SessionEvent::AbcReady { .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, SessionEvent::PcmChunk { .. }))
        );
        for ev in &events {
            if let SessionEvent::Progress { percent, .. } = ev {
                assert!(*percent <= 100);
            }
        }
        assert!(out.wav_bytes.len() > 44);
    }
}

#[test]
fn pipeline_cpu_resolve_vocab_layout_missing_each_special_token() {
    let full = [
        ("<|endoftext|>", 100u32),
        ("<|00000|>", 200),
        ("<|32767|>", 299),
        ("<|im_end|>", 101),
        ("</think>", 102),
        ("hello", 0),
    ];

    for drop_idx in 0..5usize {
        let subset: Vec<(&str, u32)> = full
            .iter()
            .enumerate()
            .filter_map(|(i, &pair)| if i == drop_idx { None } else { Some(pair) })
            .collect();
        let unk = if drop_idx == 0 {
            "hello"
        } else {
            "<|endoftext|>"
        };
        let tok = build_wordlevel_tokenizer(&subset, unk);
        let err = resolve_vocab_layout(&tok);
        assert!(
            matches!(err, Err(PipelineError::Tokenizer(_))),
            "missing token {} must fail resolve_vocab_layout",
            full[drop_idx].0
        );
    }
}

#[test]
fn pipeline_cpu_resolve_vocab_layout_exact_id_mapping() {
    let tok = build_wordlevel_tokenizer(
        &[
            ("a", 0),
            ("<|endoftext|>", 40),
            ("<|im_end|>", 41),
            ("</think>", 42),
            ("<|00000|>", 44),
            ("<|32767|>", 59),
        ],
        "<|endoftext|>",
    );
    let layout = resolve_vocab_layout(&tok).expect("valid layout");
    assert_eq!(layout.text_limit, 40);
    assert_eq!(layout.eos_token_id, 40);
    assert_eq!(layout.im_end_token_id, 41);
    assert_eq!(layout.think_end_token_id, 42);
    assert_eq!(layout.first_music_id, 44);
    assert_eq!(layout.last_music_id, 59);
    assert_eq!(layout.vocab_size, 6);
}

#[test]
fn pipeline_cpu_cwe22_manifest_path_traversal_nested_and_symlink_attacks() {
    let root = tempdir().expect("root");
    let outside = tempdir().expect("outside");
    fs::write(outside.path().join("secret.txt"), b"secret").expect("secret");
    create_valid_mock_tree(root.path());

    // Direct and nested traversal attacks rejected.
    for attack in [
        "../outside",
        "lm/../../outside",
        "lm/loop/../../../etc/passwd",
        "/etc/passwd",
        "lm/\0evil",
    ] {
        assert!(
            matches!(
                safe_join_canonical(root.path(), Path::new(attack)),
                Err(CoreError::InvalidPath { .. })
            ),
            "CWE-22 attack not blocked: {attack}"
        );
    }

    // Symlink inside model directory pointing outside allowed checkpoint roots must be rejected.
    #[cfg(unix)]
    {
        let link_path = root.path().join("lm/escaped_link");
        std::os::unix::fs::symlink(outside.path().join("secret.txt"), &link_path).expect("symlink");
        assert!(matches!(
            safe_join_canonical(root.path(), Path::new("lm/escaped_link")),
            Err(CoreError::InvalidPath { .. })
        ));
    }
}

#[test]
fn pipeline_cpu_malformed_manifest_json_and_missing_required_artifacts() {
    let required_files = [
        "config.json",
        "lm/model.safetensors",
        "lm/loop/weights.safetensors",
        "lm/loop/config.json",
        "dit/weights.safetensors",
        "dit/config.json",
        "decoder/weights.safetensors",
        "decoder/config.json",
    ];
    for missing in required_files {
        let dir = tempdir().expect("dir");
        create_valid_mock_tree(dir.path());
        fs::remove_file(dir.path().join(missing)).expect("rm");
        assert!(
            ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two).is_err(),
            "missing '{missing}' should fail manifest load"
        );
    }

    // Corrupt JSON & invalid structural parameters rejected.
    let dir = tempdir().expect("dir");
    create_valid_mock_tree(dir.path());
    fs::write(dir.path().join("dit/config.json"), "{not-json").expect("corrupt dit");
    assert!(ModelManifest::load(dir.path(), WeightPrecision::Bf16, LoopDepth::One).is_err());

    fs::write(
        dir.path().join("dit/config.json"),
        r#"{"patch_size":4,"sampler":{"num_steps":15,"cfg_scale":1.0,"shift":1.0}}"#,
    )
    .expect("bad patch_size");
    assert!(ModelManifest::load(dir.path(), WeightPrecision::Bf16, LoopDepth::One).is_err());

    // Restore dit config and test invalid decoder hop_size == 0.
    fs::write(
        dir.path().join("dit/config.json"),
        r#"{"patch_size":1,"sampler":{"num_steps":15,"cfg_scale":1.0,"shift":1.0}}"#,
    )
    .expect("restore dit");
    fs::write(
        dir.path().join("decoder/config.json"),
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":0,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
    )
    .expect("zero hop");
    assert!(ModelManifest::load(dir.path(), WeightPrecision::Bf16, LoopDepth::One).is_err());
}

#[test]
fn pipeline_cpu_song_library_cwe22_id_and_unicode_title_slug_safety() {
    let tmp = tempdir().expect("tmp");
    let lib = SongLibrary::open(tmp.path()).expect("lib");

    for bad_id in [
        "..",
        "./x",
        "a\\b",
        "foo\0bar",
        "%2e%2e",
        "UPPER/slash",
        "-bad/",
    ] {
        assert!(
            validate_song_id(bad_id).is_err(),
            "CWE-22 song_id not rejected: {bad_id}"
        );
    }

    // Pure CJK + Emoji title must still produce a valid filesystem-safe slug!
    let input = SaveSongInput {
        id: None,
        title: "月光奏鸣曲 🌙🎹".to_owned(),
        caption: "钢琴独奏".to_owned(),
        lyrics: "[Instrumental]".to_owned(),
        bpm: Some(72),
        keyscale: Some("C# minor".to_owned()),
        timesignature: Some("4".to_owned()),
        language: Some("zxx".to_owned()),
        abc: None,
        preset: None,
        mode: ExecutionMode::WholeSong,
        seed: Some(123),
        duration_secs: 8.5,
    };
    let saved = lib.save(input, b"RIFF\x24\x00\x00\x00WAVE").expect("save");
    assert!(validate_song_id(&saved.id).is_ok());
    assert_eq!(
        lib.get_meta(&saved.id).expect("meta").title,
        "月光奏鸣曲 🌙🎹"
    );
    assert_eq!(
        lib.read_wav(&saved.id).expect("wav"),
        b"RIFF\x24\x00\x00\x00WAVE"
    );
}

#[test]
fn pipeline_cpu_timeline_multi_window_sample_continuity_and_crossfade_monotonicity() {
    let mut tl = Timeline::streaming_default();
    let total_frames = 1_500usize;
    let levels = [0.1f32, 0.4, 0.7, 0.9];
    let mut committed_l = Vec::new();
    let mut committed_r = Vec::new();
    let mut expected_offset = 0usize;
    let mut win_idx = 0usize;

    while let Some(w) = tl.next_window(total_frames, true) {
        let lvl = levels[win_idx.min(levels.len() - 1)];
        let mut lat = vec![lvl; w.len() * DIT_LATENT_CHANNELS];
        let reference = tl.reference(w);
        let locked_elems = w.locked() * DIT_LATENT_CHANNELS;
        lat[..locked_elems].copy_from_slice(&reference[..locked_elems]);

        let n_samples = w.len() * SAMPLES_PER_FRAME;
        let pcm = StereoPcm {
            left: vec![lvl; n_samples],
            right: vec![-lvl; n_samples],
        };
        let (off, chunk) = tl.accept(w, &lat, &pcm, 0, 0).expect("accept");
        assert_eq!(off, expected_offset);
        expected_offset += chunk.left.len();
        committed_l.extend_from_slice(&chunk.left);
        committed_r.extend_from_slice(&chunk.right);
        win_idx += 1;
    }

    let (tail_off, tail) = tl.finish();
    assert_eq!(tail_off, expected_offset);
    committed_l.extend_from_slice(&tail.left);
    committed_r.extend_from_slice(&tail.right);

    assert_eq!(win_idx, 4); // [0..256), [0..768), [512..1280), [1024..1500)
    assert_eq!(committed_l.len(), total_frames * SAMPLES_PER_FRAME);
    assert_eq!(tl.committed_samples(), total_frames * SAMPLES_PER_FRAME);
    // Because window levels strictly increase (0.1 -> 0.4 -> 0.7 -> 0.9), crossfaded left
    // samples must be monotonically non-decreasing across the ENTIRE 1500-frame song!
    assert!(
        committed_l.windows(2).all(|w| w[1] >= w[0] - 1e-6),
        "crossfade seam had non-monotonic dip"
    );
}

#[test]
fn pipeline_cpu_timeline_redo_12_16_32_locked_boundary_exactness() {
    for redo in [12usize, 16, 32] {
        let mut tl = Timeline::new(redo, false).expect("tl");
        let w0 = tl.next_window(256, false).expect("w0");
        let lat0 = vec![1.0f32; w0.len() * DIT_LATENT_CHANNELS];
        let pcm0 = StereoPcm {
            left: vec![0.0; w0.len() * SAMPLES_PER_FRAME],
            right: vec![0.0; w0.len() * SAMPLES_PER_FRAME],
        };
        let _ = tl.accept(w0, &lat0, &pcm0, 0, 0).expect("accept w0");

        let w1 = tl.next_window(768, false).expect("w1");
        assert_eq!(w1.redo, redo);
        assert_eq!(w1.locked(), 256 - redo);
        let locked_elems = w1.locked() * DIT_LATENT_CHANNELS;

        let pcm1 = StereoPcm {
            left: vec![0.0; w1.len() * SAMPLES_PER_FRAME],
            right: vec![0.0; w1.len() * SAMPLES_PER_FRAME],
        };

        // Modifying the very last element of the locked prefix MUST fail!
        let mut bad_lat = vec![1.0f32; w1.len() * DIT_LATENT_CHANNELS];
        bad_lat[locked_elems - 1] = 1.001;
        assert!(matches!(
            tl.accept(w1, &bad_lat, &pcm1, 0, 0),
            Err(PipelineError::Timeline(_))
        ));

        // Modifying the very first element of the redo region MUST succeed!
        let mut ok_lat = vec![1.0f32; w1.len() * DIT_LATENT_CHANNELS];
        ok_lat[locked_elems] = 2.5;
        assert!(tl.accept(w1, &ok_lat, &pcm1, 0, 0).is_ok());
    }
}

#[test]
fn pipeline_cpu_timeline_stale_window_and_pcm_offset_boundary_guards() {
    let mut tl = Timeline::streaming_default();
    let w0 = tl.next_window(256, false).expect("w0");
    let lat0 = vec![0.5f32; w0.len() * DIT_LATENT_CHANNELS];
    let n0 = w0.len() * SAMPLES_PER_FRAME;
    let pcm0 = StereoPcm {
        left: vec![0.1; n0],
        right: vec![0.1; n0],
    };

    // pcm_start past expected_samples rejected.
    assert!(tl.accept(w0, &lat0, &pcm0, n0 + 1, 0).is_err());
    // Mismatched L/R lengths rejected.
    let mis_pcm = StereoPcm {
        left: vec![0.1; n0],
        right: vec![0.1; n0 - 1],
    };
    assert!(tl.accept(w0, &lat0, &mis_pcm, 0, 0).is_err());
    // NaN latent rejected.
    let mut nan_lat = lat0.clone();
    nan_lat[0] = f32::NAN;
    assert!(tl.accept(w0, &nan_lat, &pcm0, 0, 0).is_err());
    // +Inf in right PCM rejected.
    let mut inf_pcm = pcm0.clone();
    inf_pcm.right[0] = f32::INFINITY;
    assert!(tl.accept(w0, &lat0, &inf_pcm, 0, 0).is_err());

    // Accept w0 cleanly, then re-submitting w0 MUST fail as stale window.
    let _ = tl.accept(w0, &lat0, &pcm0, 0, 0).expect("valid w0");
    assert!(matches!(
        tl.accept(w0, &lat0, &pcm0, 0, 0),
        Err(PipelineError::Timeline(_))
    ));
}

#[test]
fn pipeline_cpu_timeline_fixed_window_multi_hop_and_early_eos() {
    // Early EOS at 100 frames on fixed window immediately schedules [0, 100) final.
    let tl_early = Timeline::new(16, true).expect("fixed");
    assert!(tl_early.next_window(100, false).is_none());
    let w_early = tl_early.next_window(100, true).expect("early eos");
    assert_eq!((w_early.start, w_early.end, w_early.overlap), (0, 100, 0));
    assert!(w_early.is_final);

    // Multi-hop fixed window for 1400 frames -> [0..768), [512..1280), [1024..1400).
    let mut tl = Timeline::new(16, true).expect("fixed");
    let mut spans = Vec::new();
    while let Some(w) = tl.next_window(1_400, true) {
        spans.push((w.start, w.end, w.overlap, w.is_final));
        let mut lat = vec![0.2f32; w.len() * DIT_LATENT_CHANNELS];
        let reference = tl.reference(w);
        let locked = w.locked() * DIT_LATENT_CHANNELS;
        lat[..locked].copy_from_slice(&reference[..locked]);
        let pcm = StereoPcm {
            left: vec![0.0; w.len() * SAMPLES_PER_FRAME],
            right: vec![0.0; w.len() * SAMPLES_PER_FRAME],
        };
        let _ = tl.accept(w, &lat, &pcm, 0, 0).expect("accept");
    }
    assert_eq!(
        spans,
        vec![
            (0, 768, 0, false),
            (512, 1280, 256, false),
            (1024, 1400, 256, true),
        ]
    );
}

#[test]
fn pipeline_cpu_master_and_encode_wav_silence_zero_dc_and_finite() {
    let raw = StereoPcm {
        left: vec![0.0f32; 2_048],
        right: vec![0.0f32; 2_048],
    };
    let (mastered, wav) = master_and_encode_wav(&raw).expect("silence wav");
    assert_eq!(mastered.left.len(), 2_048);
    assert!(mastered.left.iter().all(|&s| s == 0.0));
    assert!(mastered.right.iter().all(|&s| s == 0.0));
    assert_eq!(wav.len(), 44 + 2_048 * 6);
    assert!(wav[44..].iter().all(|&b| b == 0));
}

#[test]
fn pipeline_cpu_master_and_encode_wav_extreme_overload_clamping_and_header() {
    let n = 4_800usize;
    let left: Vec<f32> = (0..n)
        .map(|i| 50.0 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let right: Vec<f32> = (0..n)
        .map(|i| -50.0 * (2.0 * std::f32::consts::PI * 880.0 * (i as f32) / 48_000.0).cos())
        .collect();
    let (mastered, wav) = master_and_encode_wav(&StereoPcm { left, right }).expect("overload");
    assert!(
        mastered
            .left
            .iter()
            .chain(&mastered.right)
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
    );
    let data_bytes = (n * 6) as u32;
    assert_eq!(
        u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]),
        data_bytes + 36
    );
    assert_eq!(
        u32::from_le_bytes([wav[28], wav[29], wav[30], wav[31]]),
        SAMPLE_RATE * 6
    );
    // Spot-check 24-bit payload matches mastered PCM within 1 LSB.
    for i in [0usize, 100, 2000, n - 1] {
        let base = 44 + i * 6;
        let dec_l = decode_i24_le([wav[base], wav[base + 1], wav[base + 2]]) as f32 / 8_388_608.0;
        assert!((dec_l - mastered.left[i]).abs() < 2e-6);
    }
}

#[test]
fn pipeline_cpu_master_and_encode_wav_mismatched_channels_rejected() {
    let bad = StereoPcm {
        left: vec![0.0; 128],
        right: vec![0.0; 127],
    };
    assert!(matches!(
        master_and_encode_wav(&bad),
        Err(PipelineError::Decoder(_))
    ));
}

struct FastStubBackend;

impl GenerationBackend for FastStubBackend {
    fn backend_name(&self) -> &'static str {
        "fast-stub"
    }

    fn generate(
        &self,
        session_id: &str,
        request: &GenerationRequest,
        _cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<GenerationOutput> {
        on_event(SessionEvent::Started {
            session_id: session_id.to_owned(),
            mode: request.mode,
            target_frames: 4,
        });
        let plan = parse_plan_yaml("<think>\nbpm: 120\nduration: 1\n</think>", "cap")?;
        let raw = StereoPcm {
            left: vec![0.05; 64],
            right: vec![-0.05; 64],
        };
        let (mastered_pcm, wav_bytes) = master_and_encode_wav(&raw)?;
        Ok(GenerationOutput {
            plan,
            abc: None,
            music_tokens: vec![1, 2, 3, 4],
            mastered_pcm,
            wav_bytes,
            ttfa_ms: 0,
            elapsed_ms: 1,
        })
    }
}

#[tokio::test]
async fn pipeline_cpu_actor_concurrent_submissions_and_fifo_eviction() {
    let actor = MusicActor::spawn(Arc::new(FastStubBackend), 2);
    let handle = actor.handle();

    let total = DEFAULT_MAX_RETAINED_SESSIONS + 5;
    let mut ids = Vec::with_capacity(total);
    for i in 0..total {
        let req = GenerationRequest::builder()
            .caption(Caption::new(format!("Song {i}")).expect("cap"))
            .duration(Some(DurationSecs::new(1).expect("dur")))
            .seed(Some(Seed(i as u64)))
            .build();
        let sid = handle.submit(req).await.expect("submit");
        // Wait for each batch to finish so FIFO eviction runs cleanly.
        let (replayed, mut rx) = handle.subscribe(&sid).expect("sub");
        let mut done = replayed
            .iter()
            .any(|e| matches!(e, SessionEvent::Completed { .. }));
        while !done {
            if let Ok(Ok(SessionEvent::Completed { .. })) =
                tokio::time::timeout(Duration::from_secs(5), rx.recv()).await
            {
                done = true;
            }
        }
        ids.push(sid);
    }

    // Oldest session must have been evicted; newest session must remain retained with WAV ready!
    assert!(handle.snapshot(&ids[0]).is_none());
    let newest = ids.last().expect("newest");
    assert_eq!(
        handle.snapshot(newest).map(|s| s.status),
        Some(SessionStatus::Completed)
    );
    assert!(handle.wav_bytes(newest).is_ok());

    actor.stop().await;
}

struct FlakyBackend {
    calls: AtomicUsize,
    panic_first: bool,
    loaded: AtomicBool,
}

impl GenerationBackend for FlakyBackend {
    fn backend_name(&self) -> &'static str {
        "flaky-test"
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }

    fn unload_models(&self) -> bool {
        self.loaded.swap(false, Ordering::SeqCst)
    }

    fn generate(
        &self,
        session_id: &str,
        request: &GenerationRequest,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<GenerationOutput> {
        self.loaded.store(true, Ordering::SeqCst);
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            if self.panic_first {
                panic!("injected blocking worker panic");
            }
            return Err(PipelineError::Timeline("injected backend error".to_owned()));
        }
        let synth = SyntheticMusicBackend {
            window_delay_ms: 0,
            max_frames: 16,
        };
        synth.generate(session_id, request, cancel, on_event)
    }
}

#[tokio::test]
async fn pipeline_cpu_actor_failed_backend_error_propagation_and_recovery() {
    let backend = Arc::new(FlakyBackend {
        calls: AtomicUsize::new(0),
        panic_first: false,
        loaded: AtomicBool::new(true),
    });
    let actor = MusicActor::spawn(backend, 1);
    let handle = actor.handle();
    let req = GenerationRequest::builder()
        .caption(Caption::new("Recovery check").expect("cap"))
        .duration(Some(DurationSecs::new(1).expect("dur")))
        .seed(Some(Seed(1)))
        .build();

    let s1 = handle.submit(req.clone()).await.expect("s1");
    let (rep1, mut rx1) = handle.subscribe(&s1).expect("sub1");
    let mut failed = rep1
        .iter()
        .any(|e| matches!(e, SessionEvent::Failed { .. }));
    while !failed {
        if let Ok(Ok(SessionEvent::Failed { .. })) =
            tokio::time::timeout(Duration::from_secs(5), rx1.recv()).await
        {
            failed = true;
        }
    }
    let snap1 = handle.snapshot(&s1).expect("snap1");
    assert_eq!(snap1.status, SessionStatus::Failed);
    assert!(
        snap1
            .error
            .as_deref()
            .is_some_and(|m| m.contains("injected backend error"))
    );
    assert!(matches!(
        handle.wav_bytes(&s1),
        Err(PipelineError::SessionNotFound(_))
    ));

    // Session 2 immediately succeeds on the same actor!
    let s2 = handle.submit(req).await.expect("s2");
    let (rep2, mut rx2) = handle.subscribe(&s2).expect("sub2");
    let mut done = rep2
        .iter()
        .any(|e| matches!(e, SessionEvent::Completed { .. }));
    while !done {
        if let Ok(Ok(SessionEvent::Completed { .. })) =
            tokio::time::timeout(Duration::from_secs(5), rx2.recv()).await
        {
            done = true;
        }
    }
    assert_eq!(
        handle.snapshot(&s2).map(|s| s.status),
        Some(SessionStatus::Completed)
    );
    actor.stop().await;
}

#[tokio::test]
async fn pipeline_cpu_actor_panicking_backend_isolation_and_recovery() {
    let backend = Arc::new(FlakyBackend {
        calls: AtomicUsize::new(0),
        panic_first: true,
        loaded: AtomicBool::new(true),
    });
    let actor = MusicActor::spawn(backend, 1);
    let handle = actor.handle();
    let req = GenerationRequest::builder()
        .caption(Caption::new("Panic isolation").expect("cap"))
        .duration(Some(DurationSecs::new(1).expect("dur")))
        .seed(Some(Seed(2)))
        .build();

    let s1 = handle.submit(req.clone()).await.expect("s1");
    let (rep1, mut rx1) = handle.subscribe(&s1).expect("sub1");
    let mut failed = rep1
        .iter()
        .any(|e| matches!(e, SessionEvent::Failed { .. }));
    while !failed {
        if let Ok(Ok(SessionEvent::Failed { .. })) =
            tokio::time::timeout(Duration::from_secs(5), rx1.recv()).await
        {
            failed = true;
        }
    }
    let snap1 = handle.snapshot(&s1).expect("snap1");
    assert_eq!(snap1.status, SessionStatus::Failed);
    assert!(
        snap1
            .error
            .as_deref()
            .is_some_and(|m| m.contains("panicked"))
    );

    // Actor remains alive and completes session 2 cleanly!
    let s2 = handle.submit(req).await.expect("s2");
    let (rep2, mut rx2) = handle.subscribe(&s2).expect("sub2");
    let mut done = rep2
        .iter()
        .any(|e| matches!(e, SessionEvent::Completed { .. }));
    while !done {
        if let Ok(Ok(SessionEvent::Completed { .. })) =
            tokio::time::timeout(Duration::from_secs(5), rx2.recv()).await
        {
            done = true;
        }
    }
    assert_eq!(
        handle.snapshot(&s2).map(|s| s.status),
        Some(SessionStatus::Completed)
    );
    actor.stop().await;
}

struct GateBackend {
    executed: AtomicUsize,
}

impl GenerationBackend for GateBackend {
    fn backend_name(&self) -> &'static str {
        "gate-test"
    }

    fn generate(
        &self,
        session_id: &str,
        request: &GenerationRequest,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<GenerationOutput> {
        self.executed.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(80));
        if cancel.load(Ordering::Relaxed) {
            return Err(PipelineError::Cancelled);
        }
        let synth = SyntheticMusicBackend {
            window_delay_ms: 0,
            max_frames: 16,
        };
        synth.generate(session_id, request, cancel, on_event)
    }
}

#[tokio::test]
async fn pipeline_cpu_actor_cancel_queued_before_running() {
    let backend = Arc::new(GateBackend {
        executed: AtomicUsize::new(0),
    });
    let actor = MusicActor::spawn(Arc::clone(&backend) as Arc<dyn GenerationBackend>, 1);
    let handle = actor.handle();
    let req = GenerationRequest::builder()
        .caption(Caption::new("Queue cancel").expect("cap"))
        .duration(Some(DurationSecs::new(1).expect("dur")))
        .seed(Some(Seed(3)))
        .build();

    let s1 = handle.submit(req.clone()).await.expect("s1");
    let s2 = handle.submit(req).await.expect("s2");
    // Cancel queued s2 immediately while s1 holds the single concurrency permit.
    handle.cancel(&s2).await.expect("cancel s2");

    let (rep2, mut rx2) = handle.subscribe(&s2).expect("sub2");
    let mut cancelled = rep2.iter().any(|e| matches!(e, SessionEvent::Cancelled));
    while !cancelled {
        if let Ok(Ok(SessionEvent::Cancelled)) =
            tokio::time::timeout(Duration::from_secs(5), rx2.recv()).await
        {
            cancelled = true;
        }
    }
    assert_eq!(
        handle.snapshot(&s2).map(|s| s.status),
        Some(SessionStatus::Cancelled)
    );

    // Wait for s1 to finish; backend.generate must have executed ONLY ONCE (for s1)!
    let (rep1, mut rx1) = handle.subscribe(&s1).expect("sub1");
    let mut done1 = rep1
        .iter()
        .any(|e| matches!(e, SessionEvent::Completed { .. }));
    while !done1 {
        if let Ok(Ok(SessionEvent::Completed { .. })) =
            tokio::time::timeout(Duration::from_secs(5), rx1.recv()).await
        {
            done1 = true;
        }
    }
    assert_eq!(backend.executed.load(Ordering::SeqCst), 1);
    actor.stop().await;
}

struct FloodProgressBackend;

impl GenerationBackend for FloodProgressBackend {
    fn backend_name(&self) -> &'static str {
        "flood-progress"
    }

    fn generate(
        &self,
        session_id: &str,
        request: &GenerationRequest,
        _cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<GenerationOutput> {
        on_event(SessionEvent::Started {
            session_id: session_id.to_owned(),
            mode: request.mode,
            target_frames: 16,
        });
        let plan = parse_plan_yaml("<think>\nbpm: 120\nduration: 1\n</think>", "cap")?;
        on_event(SessionEvent::PlanReady {
            bpm: plan.bpm,
            caption: plan.caption.clone(),
            duration_secs: plan.duration_secs,
            keyscale: None,
            language: None,
            timesignature: None,
        });
        // Emit 300 Progress events (> EVENT_CHANNEL_CAPACITY = 256) to test bounded history
        // eviction preserving Started + PlanReady + Completed!
        for i in 0..300usize {
            on_event(SessionEvent::Progress {
                phase: "lm".to_owned(),
                detail: format!("step {i}"),
                percent: ((i * 90) / 300) as u8,
                generated_tokens: i,
                target_tokens: 300,
                decoded_frames: 0,
                window_index: 0,
            });
        }
        let raw = StereoPcm {
            left: vec![0.05; 128],
            right: vec![-0.05; 128],
        };
        let (mastered_pcm, wav_bytes) = master_and_encode_wav(&raw)?;
        Ok(GenerationOutput {
            plan,
            abc: None,
            music_tokens: vec![0; 16],
            mastered_pcm,
            wav_bytes,
            ttfa_ms: 1,
            elapsed_ms: 2,
        })
    }
}

#[tokio::test]
async fn pipeline_cpu_actor_subscribe_replay_preserves_lifecycle_under_progress_flood() {
    let actor = MusicActor::spawn(Arc::new(FloodProgressBackend), 1);
    let handle = actor.handle();
    let req = GenerationRequest::builder()
        .caption(Caption::new("Flood test").expect("cap"))
        .duration(Some(DurationSecs::new(1).expect("dur")))
        .build();

    let sid = handle.submit(req).await.expect("submit");
    let (rep, mut rx) = handle.subscribe(&sid).expect("sub");
    let mut done = rep
        .iter()
        .any(|e| matches!(e, SessionEvent::Completed { .. }));
    while !done {
        if let Ok(Ok(SessionEvent::Completed { .. })) =
            tokio::time::timeout(Duration::from_secs(5), rx.recv()).await
        {
            done = true;
        }
    }

    // Late subscriber AFTER completion must still see Started, PlanReady, and Completed!
    let (late_replay, _rx2) = handle.subscribe(&sid).expect("late sub");
    assert!(late_replay.len() <= 256);
    assert!(
        late_replay
            .iter()
            .any(|e| matches!(e, SessionEvent::Started { .. }))
    );
    assert!(
        late_replay
            .iter()
            .any(|e| matches!(e, SessionEvent::PlanReady { .. }))
    );
    assert!(
        late_replay
            .iter()
            .any(|e| matches!(e, SessionEvent::Completed { .. }))
    );
    actor.stop().await;
}

#[tokio::test]
async fn pipeline_cpu_actor_unload_models_delegation_and_reload_on_submit() {
    let backend = Arc::new(FlakyBackend {
        calls: AtomicUsize::new(1), // skip failure path
        panic_first: false,
        loaded: AtomicBool::new(true),
    });
    let actor = MusicActor::spawn(backend, 1);
    let handle = actor.handle();

    assert!(handle.is_model_loaded());
    assert!(handle.unload_models());
    assert!(!handle.is_model_loaded());
    assert!(!handle.unload_models());

    let req = GenerationRequest::builder()
        .caption(Caption::new("Auto reload").expect("cap"))
        .duration(Some(DurationSecs::new(1).expect("dur")))
        .build();
    let sid = handle.submit(req).await.expect("submit");
    let (rep, mut rx) = handle.subscribe(&sid).expect("sub");
    let mut done = rep
        .iter()
        .any(|e| matches!(e, SessionEvent::Completed { .. }));
    while !done {
        if let Ok(Ok(SessionEvent::Completed { .. })) =
            tokio::time::timeout(Duration::from_secs(5), rx.recv()).await
        {
            done = true;
        }
    }
    assert!(handle.is_model_loaded());
    actor.stop().await;
}

#[test]
fn pipeline_cpu_scheduler_steps_sigma_cfg_matrix_to_timeline_and_wav() {
    for &(steps, shift, cfg) in &[
        (1usize, 0.25f32, 1.0f32),
        (2, 1.0, 3.0),
        (15, 3.0, 7.0),
        (50, 5.0, 1.0),
    ] {
        let grid = shifted_time_grid(steps, shift).expect("grid");
        assert_eq!(grid.len(), steps + 1);
        let init = vec![0.4f32; 16 * DIT_LATENT_CHANNELS];
        let lat = integrate_ab3(&init, steps, shift, None, |_x, t| {
            let vu = 0.1 * t;
            let vc = 0.25 * t;
            Ok(vec![vu + cfg * (vc - vu); init.len()])
        })
        .expect("ode");
        assert!(lat.iter().all(|v| v.is_finite()));

        let mut tl = Timeline::streaming_default();
        let w = tl.next_window(16, true).expect("w");
        let n_samples = w.len() * SAMPLES_PER_FRAME - CODEC_TAIL_SAMPLES;
        let pcm = StereoPcm {
            left: (0..n_samples)
                .map(|i| (i as f32 * 0.01).sin() * 0.2)
                .collect(),
            right: (0..n_samples)
                .map(|i| (i as f32 * 0.01).cos() * 0.2)
                .collect(),
        };
        let (_, committed) = tl
            .accept(w, &lat, &pcm, 0, CODEC_TAIL_SAMPLES)
            .expect("accept");
        let (_, wav) = master_and_encode_wav(&committed).expect("wav");
        assert_eq!(wav.len(), 44 + n_samples * 6);
    }
}

// ===========================================================================
// Apple Metal GPU End-to-End Neural Composition Suite (15 tests)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        fs,
        sync::{
            Arc, OnceLock,
            atomic::{AtomicBool, Ordering},
        },
        time::Duration,
    };

    use half::{bf16, f16};
    use tempfile::tempdir;
    use tensa_ace_music::{
        core::{
            BUILTIN_PRESETS, Caption, DurationSecs, ExecutionMode, GenerationRequest, LoopDepth,
            ModelManifest, SamplingParams, Seed, Stage, WeightPrecision,
        },
        decoder::{
            Bottleneck1dWeights, DecoderBlockSpec, DecoderBlockWeights, DecoderError, SpecDecoder,
            StereoPcm,
        },
        dit::{
            AudioRefinerWeights, DitError, DitFullAttnLayer, DitGdnLayer, DitLayer, DitModel,
            DitProjections, DitTowerConfig, OverlapContinuation, TextAttnWeights, TextEncoder,
            TextEncoderConfig, TextEncoderLayer, TextGdnWeights, TextLayerMixer,
        },
        lm::{
            DeterministicRng, FullAttnLayerWeights, GdnLayerWeights, LmError, LmState,
            LoopBoundaryWeights, LoopedQwen35Config, LoopedQwen35Model, PhysicalLayerWeights,
            VocabLayout, apply_stage_vocab_mask, parse_plan_yaml, sample_from_logits,
        },
        metal_runtime::{
            LinearWeight, MetalBuffer, MetalContext, quantize_bf16_to_int4_g32,
            quantize_bf16_to_int8_g32,
        },
        pipeline::{
            GenerationBackend, GenerationOutput, MetalMusicEngine, MusicActor, PipelineError,
            PipelineResult, SessionEvent, SessionStatus, master_and_encode_wav,
        },
    };

    use super::{build_wordlevel_tokenizer, create_valid_mock_tree};

    fn shared_ctx() -> Arc<MetalContext> {
        static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| Arc::new(MetalContext::new().expect("MetalContext"))))
    }

    fn det_bf16_buf(ctx: &MetalContext, n: usize, salt: usize, scale: f32) -> MetalBuffer {
        let v: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((((i * 11 + salt * 7) % 23) as f32 - 11.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).expect("bf16 buf")
    }

    fn det_f32_buf(ctx: &MetalContext, n: usize, val: f32) -> MetalBuffer {
        ctx.buffer_from_slice(&vec![val; n]).expect("f32 buf")
    }

    fn det_f16_buf(ctx: &MetalContext, n: usize, salt: usize, scale: f32) -> MetalBuffer {
        let v: Vec<f16> = (0..n)
            .map(|i| f16::from_f32((((i * 5 + salt * 3) % 13) as f32 - 6.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).expect("f16 buf")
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

    fn mini_lm_cfg(depth: LoopDepth) -> LoopedQwen35Config {
        LoopedQwen35Config {
            hidden_size: 32,
            intermediate_size: 64,
            num_physical_layers: 4,
            core_start: 1,
            core_end: 3,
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
            max_seq_len: 48,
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

    fn build_mini_lm(
        ctx: Arc<MetalContext>,
        depth: LoopDepth,
        precision: WeightPrecision,
    ) -> LoopedQwen35Model {
        let cfg = mini_lm_cfg(depth);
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
                    a_log_f32: det_f32_buf(&ctx, cfg.gdn_num_v_heads, -1.0),
                    dt_bias_f32: det_f32_buf(&ctx, cfg.gdn_num_v_heads, 0.1),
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
            scale_f32: det_f32_buf(&ctx, cfg.hidden_size, 0.5),
            decay_f32: det_f32_buf(&ctx, cfg.hidden_size, 0.7),
            initial_state: det_bf16_buf(&ctx, cfg.max_seq_len * cfg.hidden_size, 101, 0.01),
            ortho_eps: Some(1e-6),
        };
        LoopedQwen35Model::from_parts(
            Arc::clone(&ctx),
            cfg,
            det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 103, 0.04),
            layers,
            loop_boundary,
            det_bf16_buf(&ctx, cfg.hidden_size, 107, 0.01),
        )
        .expect("mini lm")
    }

    fn build_mini_text_encoder(ctx: Arc<MetalContext>) -> TextEncoder {
        let cfg = TextEncoderConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            rope_dim: 8,
            rope_theta: 10_000.0,
            gdn_num_v_heads: 2,
            gdn_num_k_heads: 2,
            gdn_head_dim: 32,
            conv_kernel: 4,
            rms_norm_eps: 1e-6,
        };
        let qkv_dim = (2 * cfg.gdn_num_k_heads + cfg.gdn_num_v_heads) * cfg.gdn_head_dim;
        let v_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
        let gdn = TextEncoderLayer {
            input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 1, 0.01),
            post_attention_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 2, 0.01),
            mixer: TextLayerMixer::Gdn(TextGdnWeights {
                in_proj_qkv: det_linear(&ctx, qkv_dim, cfg.hidden_size, 3, WeightPrecision::Bf16),
                in_proj_z: det_linear(&ctx, v_dim, cfg.hidden_size, 4, WeightPrecision::Bf16),
                in_proj_a: det_linear(
                    &ctx,
                    cfg.gdn_num_v_heads,
                    cfg.hidden_size,
                    5,
                    WeightPrecision::Bf16,
                ),
                in_proj_b: det_linear(
                    &ctx,
                    cfg.gdn_num_v_heads,
                    cfg.hidden_size,
                    6,
                    WeightPrecision::Bf16,
                ),
                conv1d_weight: det_bf16_buf(&ctx, qkv_dim * cfg.conv_kernel, 7, 0.02),
                a_log: det_f32_buf(&ctx, cfg.gdn_num_v_heads, -0.5),
                dt_bias: det_f32_buf(&ctx, cfg.gdn_num_v_heads, 0.1),
                norm_weight: ctx
                    .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_dim])
                    .expect("norm"),
                out_proj: det_linear(&ctx, cfg.hidden_size, v_dim, 8, WeightPrecision::Bf16),
            }),
            gate_proj: det_linear(
                &ctx,
                cfg.intermediate_size,
                cfg.hidden_size,
                9,
                WeightPrecision::Bf16,
            ),
            up_proj: det_linear(
                &ctx,
                cfg.intermediate_size,
                cfg.hidden_size,
                10,
                WeightPrecision::Bf16,
            ),
            down_proj: det_linear(
                &ctx,
                cfg.hidden_size,
                cfg.intermediate_size,
                11,
                WeightPrecision::Bf16,
            ),
        };
        let attn = TextEncoderLayer {
            input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 12, 0.01),
            post_attention_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 13, 0.01),
            mixer: TextLayerMixer::FullAttn(TextAttnWeights {
                q_proj: det_linear(
                    &ctx,
                    cfg.num_heads * 2 * cfg.head_dim,
                    cfg.hidden_size,
                    14,
                    WeightPrecision::Bf16,
                ),
                k_proj: det_linear(
                    &ctx,
                    cfg.num_kv_heads * cfg.head_dim,
                    cfg.hidden_size,
                    15,
                    WeightPrecision::Bf16,
                ),
                v_proj: det_linear(
                    &ctx,
                    cfg.num_kv_heads * cfg.head_dim,
                    cfg.hidden_size,
                    16,
                    WeightPrecision::Bf16,
                ),
                o_proj: det_linear(
                    &ctx,
                    cfg.hidden_size,
                    cfg.num_heads * cfg.head_dim,
                    17,
                    WeightPrecision::Bf16,
                ),
                q_norm: det_bf16_buf(&ctx, cfg.head_dim, 18, 0.01),
                k_norm: det_bf16_buf(&ctx, cfg.head_dim, 19, 0.01),
            }),
            gate_proj: det_linear(
                &ctx,
                cfg.intermediate_size,
                cfg.hidden_size,
                20,
                WeightPrecision::Bf16,
            ),
            up_proj: det_linear(
                &ctx,
                cfg.intermediate_size,
                cfg.hidden_size,
                21,
                WeightPrecision::Bf16,
            ),
            down_proj: det_linear(
                &ctx,
                cfg.hidden_size,
                cfg.intermediate_size,
                22,
                WeightPrecision::Bf16,
            ),
        };
        TextEncoder::new(
            Arc::clone(&ctx),
            cfg.clone(),
            det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 23, 0.05),
            vec![gdn, attn],
            det_bf16_buf(&ctx, cfg.hidden_size, 24, 0.01),
        )
        .expect("text enc")
    }

    fn mini_dit_cfg() -> DitTowerConfig {
        DitTowerConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 4,
            full_attention_interval: 4,
            latent_channels: 8, // matches mini SpecDecoder bottleneck in_channels = 8!
            timestep_dim: 32,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000_000.0,
            gdn_num_k_heads: 1,
            gdn_num_v_heads: 1,
            gdn_head_k_dim: 32,
            gdn_head_v_dim: 32,
            gdn_conv_kernel: 4,
            refiner_slots: 4,
            rms_norm_eps: 1e-6,
        }
    }

    fn build_mini_dit(ctx: Arc<MetalContext>, precision: WeightPrecision) -> DitModel {
        let cfg = mini_dit_cfg();
        let conv_dim = cfg.gdn_conv_dim();
        let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
        let q_tot = cfg.num_q_heads * cfg.head_dim;
        let kv_tot = cfg.num_kv_heads * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let refiner = if i >= 2 {
                Some(AudioRefinerWeights {
                    key: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 50, 0.03),
                    value: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 60, 0.03),
                    scale: 0.25,
                })
            } else {
                None
            };
            if cfg.is_full_attention(i) {
                layers.push(DitLayer::FullAttn(DitFullAttnLayer {
                    input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 1, 0.01),
                    q_proj: det_linear(&ctx, 2 * q_tot, cfg.hidden_size, i + 2, precision),
                    k_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 3, precision),
                    v_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 4, precision),
                    q_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 5, 0.01),
                    k_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 6, 0.01),
                    o_proj: det_linear(&ctx, cfg.hidden_size, q_tot, i + 7, precision),
                    refiner,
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
                layers.push(DitLayer::Gdn(DitGdnLayer {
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
                    a_log_f32: det_f32_buf(&ctx, cfg.gdn_num_v_heads, -1.0),
                    dt_bias_f32: det_f32_buf(&ctx, cfg.gdn_num_v_heads, 0.2),
                    norm_weight: ctx
                        .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                        .expect("norm"),
                    out_proj: det_linear(&ctx, cfg.hidden_size, val_dim, i + 17, precision),
                    refiner,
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

        let proj = DitProjections {
            target_proj: det_linear(
                &ctx,
                cfg.hidden_size,
                cfg.latent_channels,
                70,
                WeightPrecision::Bf16,
            ),
            src_proj: det_linear(
                &ctx,
                cfg.hidden_size,
                cfg.latent_channels,
                71,
                WeightPrecision::Bf16,
            ),
            proj_in: det_linear(&ctx, cfg.hidden_size, 4 * cfg.hidden_size, 72, precision),
            music_token_embed: det_bf16_buf(&ctx, 16 * 16, 73, 0.05),
            music_vocab_size: 16,
            music_embed_dim: 16,
            music_token_proj: det_linear(&ctx, cfg.hidden_size, 16, 74, WeightPrecision::Bf16),
            mask_embed: det_bf16_buf(&ctx, 2 * cfg.hidden_size, 75, 0.02),
            time_embed: det_bf16_buf(&ctx, 16 * cfg.hidden_size, 76, 0.02),
            time_embed_rows: 16,
            silence_frame: vec![bf16::ZERO; cfg.latent_channels],
            t_mlp_0: det_linear(
                &ctx,
                cfg.hidden_size,
                cfg.timestep_dim,
                77,
                WeightPrecision::Bf16,
            ),
            t_mlp_2: det_linear(
                &ctx,
                cfg.hidden_size,
                cfg.hidden_size,
                78,
                WeightPrecision::Bf16,
            ),
            null_vocal_token: vec![bf16::from_f32(0.1); cfg.hidden_size],
            final_norm: det_bf16_buf(&ctx, cfg.hidden_size, 79, 0.01),
            proj_out: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 80, precision),
            flow_head: det_linear(
                &ctx,
                cfg.latent_channels,
                cfg.hidden_size,
                81,
                WeightPrecision::Bf16,
            ),
        };
        DitModel::from_parts(ctx, cfg, proj, layers).expect("mini dit")
    }

    fn mini_dec_block(
        ctx: &MetalContext,
        spec: DecoderBlockSpec,
        salt: usize,
    ) -> DecoderBlockWeights {
        DecoderBlockWeights {
            spec,
            act_alpha_f32: det_f32_buf(ctx, spec.in_freq, 1.0),
            act_inv_beta_f32: det_f32_buf(ctx, spec.in_freq, 0.5),
            conv1_weight_f16: det_f16_buf(ctx, spec.c_out * 9 * spec.c_in, salt + 1, 0.02),
            conv1_bias_f32: det_f32_buf(ctx, spec.c_out, 0.0),
            tconv_weight_f16: det_f16_buf(
                ctx,
                spec.c_out * spec.k_t * spec.k_f * spec.c_out,
                salt + 2,
                0.02,
            ),
            tconv_bias_f32: det_f32_buf(ctx, spec.c_out, 0.0),
            proj_weight_f16: det_f16_buf(ctx, spec.c_out * spec.c_in, salt + 3, 0.02),
            proj_bias_f32: det_f32_buf(ctx, spec.c_out, 0.0),
        }
    }

    fn build_mini_decoder(
        ctx: Arc<MetalContext>,
        chunk_frames: usize,
        chunk_overlap: usize,
    ) -> SpecDecoder {
        let bn = Bottleneck1dWeights {
            act1_alpha: det_f32_buf(&ctx, 8, 1.0),
            act1_inv_beta: det_f32_buf(&ctx, 8, 0.5),
            conv1_weight: det_f32_buf(&ctx, 32 * 8, 0.02),
            conv1_bias: det_f32_buf(&ctx, 32, 0.0),
            act2_alpha: det_f32_buf(&ctx, 32, 1.0),
            act2_inv_beta: det_f32_buf(&ctx, 32, 0.5),
            conv2_weight: det_f32_buf(&ctx, 32 * 32, 0.01),
            conv2_bias: det_f32_buf(&ctx, 32, 0.0),
            shortcut_weight: det_f32_buf(&ctx, 32 * 8, 0.02),
            shortcut_bias: det_f32_buf(&ctx, 32, 0.0),
            in_channels: 8,
            out_channels: 32,
        };
        let pre = mini_dec_block(
            &ctx,
            DecoderBlockSpec {
                c_in: 8,
                c_out: 16,
                in_freq: 4,
                stride_t: 1,
                stride_f: 1,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            },
            10,
        );
        let stream = vec![
            mini_dec_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 8,
                    in_freq: 4,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
                20,
            ),
            mini_dec_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 4,
                    in_freq: 8,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
                30,
            ),
        ];
        SpecDecoder::from_parts(
            Arc::clone(&ctx),
            bn,
            pre,
            stream,
            det_f16_buf(&ctx, 2 * 9 * 4, 40, 0.05),
            det_f32_buf(&ctx, 2, 0.0),
            3,
            32,
            8,
            chunk_frames,
            chunk_overlap,
        )
        .expect("mini dec")
    }

    struct MiniNeuralStack {
        lm: LoopedQwen35Model,
        text_enc: TextEncoder,
        dit: DitModel,
        decoder: SpecDecoder,
        vocab: VocabLayout,
    }

    impl MiniNeuralStack {
        fn new(ctx: Arc<MetalContext>, depth: LoopDepth) -> Self {
            Self {
                lm: build_mini_lm(Arc::clone(&ctx), depth, WeightPrecision::Bf16),
                text_enc: build_mini_text_encoder(Arc::clone(&ctx)),
                dit: build_mini_dit(Arc::clone(&ctx), WeightPrecision::Bf16),
                decoder: build_mini_decoder(ctx, 8, 2),
                vocab: mini_vocab(),
            }
        }

        fn compose(
            &self,
            lm_state: &mut LmState,
            prompt_ids: &[u32],
            cond_ids: &[u32],
            n_frames: usize,
            seed: u64,
        ) -> (Vec<u32>, Vec<f32>, StereoPcm, Vec<u8>) {
            lm_state.reset().expect("reset");
            let mut rng = DeterministicRng::new(seed);
            let params = SamplingParams::builder()
                .temperature(0.9)
                .top_k(16)
                .top_p(0.95)
                .penalty(1.0)
                .window(0)
                .build();
            let mut logits = self
                .lm
                .forward_logits(lm_state, prompt_ids, Stage::Music, &self.vocab)
                .expect("lm prefill");
            let mut codes = Vec::with_capacity(n_frames);
            for step in 0..n_frames {
                apply_stage_vocab_mask(&mut logits, Stage::Music, &self.vocab);
                // Keep stop tokens masked so synthetic tiny model emits exact n_frames codes.
                logits[self.vocab.eos_token_id as usize] = f32::NEG_INFINITY;
                logits[self.vocab.im_end_token_id as usize] = f32::NEG_INFINITY;
                let tok = sample_from_logits(&logits, &params, &mut rng).expect("sample");
                let code = self.vocab.decode_music_token(tok).expect("music code");
                codes.push(u32::from(code));
                if step + 1 < n_frames {
                    logits = self
                        .lm
                        .forward_logits(lm_state, &[tok], Stage::Music, &self.vocab)
                        .expect("lm decode");
                }
            }
            let prefix = self.text_enc.encode_tokens(cond_ids).expect("text enc");
            let latents = self
                .dit
                .generate_window(
                    &codes,
                    &prefix,
                    cond_ids.len(),
                    seed,
                    Some(2),
                    1.0,
                    true,
                    None,
                )
                .expect("dit");
            let raw_pcm = self
                .decoder
                .decode_latents(&latents, n_frames)
                .expect("decode");
            let (mastered, wav) = master_and_encode_wav(&raw_pcm).expect("wav");
            (codes, latents, mastered, wav)
        }
    }

    fn shared_stack() -> &'static MiniNeuralStack {
        static STACK: OnceLock<MiniNeuralStack> = OnceLock::new();
        STACK.get_or_init(|| MiniNeuralStack::new(shared_ctx(), LoopDepth::Two))
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            if x.is_finite() && y.is_finite() {
                let (xd, yd) = (f64::from(x), f64::from(y));
                dot += xd * yd;
                na += xd * xd;
                nb += yd * yd;
            }
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn pipeline_metal_e2e_full_lm_dit_decoder_wav_composition() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("state");
        let (codes, latents, pcm, wav) = stack.compose(&mut st, &[1, 4, 9], &[2, 6, 11], 8, 53);

        assert_eq!(codes.len(), 8);
        assert_eq!(latents.len(), 8 * 8);
        assert_eq!(pcm.left.len(), 8 * 32);
        assert_eq!(pcm.right.len(), 8 * 32);
        assert!(
            pcm.left
                .iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
        assert_eq!(wav.len(), 44 + 8 * 32 * 6);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    #[test]
    fn pipeline_metal_e2e_composition_fixed_seed_bit_exact_determinism() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("state");

        let (c1, l1, p1, w1) = stack.compose(&mut st, &[2, 7, 13], &[3, 8], 6, 777);
        let (c2, l2, p2, w2) = stack.compose(&mut st, &[2, 7, 13], &[3, 8], 6, 777);

        assert_eq!(c1, c2);
        assert_eq!(l1, l2);
        assert_eq!(p1.left, p2.left);
        assert_eq!(p1.right, p2.right);
        assert_eq!(w1, w2);
    }

    #[test]
    fn pipeline_metal_e2e_composition_different_seed_divergence() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("state");

        let (c1, l1, _p1, w1) = stack.compose(&mut st, &[2, 7, 13], &[3, 8], 8, 101);
        let (c2, l2, _p2, w2) = stack.compose(&mut st, &[2, 7, 13], &[3, 8], 8, 202);

        assert_ne!(c1, c2);
        assert_ne!(l1, l2);
        assert_ne!(w1, w2);
    }

    #[test]
    fn pipeline_metal_e2e_10_cycle_pipeline_reuse_reset_zero_drift() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("state");
        let (base_c, base_l, base_p, base_w) = stack.compose(&mut st, &[1, 5, 10], &[4, 9], 6, 42);

        for cycle in 1..10usize {
            if cycle % 2 == 0 {
                let (c, l, p, w) = stack.compose(&mut st, &[1, 5, 10], &[4, 9], 6, 42);
                assert_eq!(c, base_c, "LM token drift at cycle {cycle}");
                assert_eq!(l, base_l, "DiT latent drift at cycle {cycle}");
                assert_eq!(p.left, base_p.left, "PCM drift at cycle {cycle}");
                assert_eq!(w, base_w, "WAV drift at cycle {cycle}");
            } else {
                let p_ids = [(cycle as u32) % 30, ((cycle * 3) as u32) % 30, 12, 19];
                let (_, _, pcm, _) =
                    stack.compose(&mut st, &p_ids, &[1, 2, 3], 5, 1000 + cycle as u64);
                assert!(pcm.left.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn pipeline_metal_e2e_cancellation_mid_dit_and_mid_vae_recovery() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("state");
        let (_, base_lat, base_pcm, base_wav) = stack.compose(&mut st, &[3, 6, 9], &[2, 5], 8, 55);

        let prefix = stack.text_enc.encode_tokens(&[2, 5]).expect("pref");
        let codes = [1u32, 2, 3, 4, 5, 6, 7, 8];

        // 1) Cancel mid-DiT at step 2 of 4.
        let dit_cancel = stack.dit.generate_window_with_progress(
            &codes,
            &prefix,
            2,
            55,
            Some(4),
            1.0,
            true,
            None,
            |step, _| {
                if step == 2 {
                    Err(DitError::Shape("cancel mid-dit".to_owned()))
                } else {
                    Ok(())
                }
            },
        );
        assert!(dit_cancel.is_err());

        // 2) Cancel mid-VAE at first callback.
        let vae_cancel = stack
            .decoder
            .decode_latents_with_progress(&base_lat, 8, |_| {
                Err(DecoderError::Shape("cancel mid-vae".to_owned()))
            });
        assert!(vae_cancel.is_err());

        // 3) Immediate recovery produces bit-exact baseline!
        let (_, rec_lat, rec_pcm, rec_wav) = stack.compose(&mut st, &[3, 6, 9], &[2, 5], 8, 55);
        assert_eq!(rec_lat, base_lat);
        assert_eq!(rec_pcm.left, base_pcm.left);
        assert_eq!(rec_wav, base_wav);
    }

    #[test]
    fn pipeline_metal_e2e_multi_preset_conditioning_distinct_audio() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("state");

        // Map first 3 built-in presets deterministically (full caption bytes, not shared "motif-"
        // prefix) to distinct conditioning token slices.
        let mut latents_per_preset = Vec::new();
        for (idx, preset) in BUILTIN_PRESETS.iter().take(3).enumerate() {
            let cond_ids: Vec<u32> = preset
                .caption
                .bytes()
                .take(6)
                .enumerate()
                .map(|(j, b)| (u32::from(b) + (idx as u32) * 11 + j as u32) % 64)
                .collect();
            let (_, lat, pcm, wav) = stack.compose(&mut st, &[1, 2, 3], &cond_ids, 6, 88);
            assert!(pcm.left.iter().all(|v| v.is_finite()));
            assert!(wav.len() > 44);
            latents_per_preset.push(lat);
        }
        assert_ne!(latents_per_preset[0], latents_per_preset[1]);
        assert_ne!(latents_per_preset[1], latents_per_preset[2]);
    }

    #[test]
    fn pipeline_metal_e2e_quant_mode_bf16_int8_int4_lm_parity() {
        let ctx = shared_ctx();
        let vocab = mini_vocab();
        let m_bf16 = build_mini_lm(Arc::clone(&ctx), LoopDepth::Two, WeightPrecision::Bf16);
        let m_i8 = build_mini_lm(Arc::clone(&ctx), LoopDepth::Two, WeightPrecision::Int8);
        let m_i4 = build_mini_lm(Arc::clone(&ctx), LoopDepth::Two, WeightPrecision::Int4);

        let eval = |m: &LoopedQwen35Model| -> Vec<f32> {
            let mut st = LmState::new(&ctx, m.config()).expect("st");
            m.forward_logits(&mut st, &[2, 9, 15, 22], Stage::Abc, &vocab)
                .expect("fwd")
        };
        let l_bf16 = eval(&m_bf16);
        let l_i8 = eval(&m_i8);
        let l_i4 = eval(&m_i4);

        let c8 = cosine_sim(&l_bf16, &l_i8);
        let c4 = cosine_sim(&l_bf16, &l_i4);
        assert!(c8 > 0.99, "LM INT8 parity too low: {c8}");
        assert!(c4 > 0.80, "LM INT4 parity too low: {c4}");
        assert!(c8 > c4, "expected INT8 > INT4 parity: c8={c8}, c4={c4}");
    }

    #[test]
    fn pipeline_metal_e2e_quant_mode_bf16_int8_int4_dit_parity() {
        let ctx = shared_ctx();
        let d_bf16 = build_mini_dit(Arc::clone(&ctx), WeightPrecision::Bf16);
        let d_i8 = build_mini_dit(Arc::clone(&ctx), WeightPrecision::Int8);
        let d_i4 = build_mini_dit(Arc::clone(&ctx), WeightPrecision::Int4);

        let x: Vec<f32> = (0..6 * 8)
            .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let prefix = vec![bf16::from_f32(0.05); 2 * 32];
        let tokens = [1u32, 3, 5, 7, 9, 11];

        let v_bf16 = d_bf16
            .predict_velocity(&x, 0.5, &tokens, &prefix, 2)
            .expect("bf16");
        let v_i8 = d_i8
            .predict_velocity(&x, 0.5, &tokens, &prefix, 2)
            .expect("i8");
        let v_i4 = d_i4
            .predict_velocity(&x, 0.5, &tokens, &prefix, 2)
            .expect("i4");

        let c8 = cosine_sim(&v_bf16, &v_i8);
        let c4 = cosine_sim(&v_bf16, &v_i4);
        assert!(c8 > 0.99, "DiT INT8 parity too low: {c8}");
        assert!(c4 > 0.92, "DiT INT4 parity too low: {c4}");
    }

    #[test]
    fn pipeline_metal_e2e_three_stage_abc_vs_no_abc_routing() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("state");

        // With ABC: Plan -> reset -> Abc -> reset -> Music -> DiT -> Decoder
        st.reset().expect("r1");
        let l_plan = stack
            .lm
            .forward_logits(&mut st, &[1, 2, 3], Stage::Plan, &stack.vocab)
            .expect("plan");
        assert!(l_plan[stack.vocab.think_end_token_id as usize].is_finite());

        st.reset().expect("r2");
        let l_abc = stack
            .lm
            .forward_logits(&mut st, &[1, 2, 3, 4], Stage::Abc, &stack.vocab)
            .expect("abc");
        assert!(l_abc[stack.vocab.think_end_token_id as usize].is_infinite());

        let (_, _, pcm_abc, _) = stack.compose(&mut st, &[1, 2, 3, 4, 5], &[2, 4], 6, 33);
        let (_, _, pcm_no_abc, _) = stack.compose(&mut st, &[1, 2, 3], &[2, 4], 6, 33);
        assert!(pcm_abc.left.iter().all(|v| v.is_finite()));
        assert!(pcm_no_abc.left.iter().all(|v| v.is_finite()));
        assert_ne!(pcm_abc.left, pcm_no_abc.left);
    }

    #[test]
    fn pipeline_metal_e2e_streaming_two_window_overlap_continuation_to_decoder() {
        let stack = shared_stack();
        let prefix = stack.text_enc.encode_tokens(&[3, 7]).expect("pref");
        let tokens0 = [0u32, 1, 2, 3, 4, 5];
        let lat0 = stack
            .dit
            .generate_window(&tokens0, &prefix, 2, 60, Some(2), 1.0, true, None)
            .expect("win0");

        // Window 1 overlaps last 4 frames of lat0 (2 locked + 2 redo) + 2 new frames = 6 frames.
        let reference = &lat0[2 * 8..6 * 8];
        let cont = OverlapContinuation {
            reference,
            overlap_frames: 4,
            redo_frames: 2,
            latent_channels: 8,
        };
        let tokens1 = [2u32, 3, 4, 5, 6, 7];
        let lat1 = stack
            .dit
            .generate_window(&tokens1, &prefix, 2, 61, Some(2), 1.0, true, Some(cont))
            .expect("win1");

        // Locked prefix [0..2) in lat1 must equal reference [0..2) bit-for-bit!
        assert_eq!(&lat1[..2 * 8], &reference[..2 * 8]);

        let pcm0 = stack.decoder.decode_latents(&lat0, 6).expect("dec0");
        let pcm1 = stack.decoder.decode_latents(&lat1, 6).expect("dec1");
        assert!(pcm0.left.iter().all(|v| v.is_finite()));
        assert!(pcm1.left.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pipeline_metal_e2e_loop_depth_1_2_3_end_to_end_composition() {
        let ctx = shared_ctx();
        let mut wavs = Vec::new();
        for depth in [LoopDepth::One, LoopDepth::Two, LoopDepth::Three] {
            let stack = MiniNeuralStack::new(Arc::clone(&ctx), depth);
            let mut st = LmState::new(&ctx, stack.lm.config()).expect("st");
            let (_, _, pcm, wav) = stack.compose(&mut st, &[2, 5, 8], &[1, 3], 6, 99);
            assert!(pcm.left.iter().all(|v| v.is_finite()));
            assert_eq!(&wav[0..4], b"RIFF");
            wavs.push(wav);
        }
        assert_ne!(wavs[0], wavs[1]);
        assert_ne!(wavs[1], wavs[2]);
    }

    #[test]
    fn pipeline_metal_e2e_error_recovery_after_lm_dit_decoder_faults() {
        let stack = shared_stack();
        let mut st = LmState::new(&shared_ctx(), stack.lm.config()).expect("st");
        let (_, base_lat, _, base_wav) = stack.compose(&mut st, &[1, 3, 5], &[2, 4], 6, 123);

        // Fault 1: LM ContextOverflow
        let huge = vec![1u32; 64];
        assert!(matches!(
            stack
                .lm
                .forward_logits(&mut st, &huge, Stage::Plan, &stack.vocab),
            Err(LmError::ContextOverflow { .. })
        ));
        // Fault 2: DiT shape mismatch
        assert!(matches!(
            stack.dit.predict_velocity(&[0.0; 3], 0.5, &[1, 2], &[], 0),
            Err(DitError::Shape(_))
        ));
        // Fault 3: Decoder shape mismatch
        assert!(matches!(
            stack.decoder.decode_latents(&[0.0; 5], 2),
            Err(DecoderError::Shape(_))
        ));

        // Clean recovery matches baseline bit-for-bit!
        let (_, rec_lat, _, rec_wav) = stack.compose(&mut st, &[1, 3, 5], &[2, 4], 6, 123);
        assert_eq!(rec_lat, base_lat);
        assert_eq!(rec_wav, base_wav);
    }

    #[test]
    fn pipeline_metal_e2e_metal_music_engine_load_staged_and_missing_tokenizer_guards() {
        let ctx = shared_ctx();
        let dir = tempdir().expect("dir");
        create_valid_mock_tree(dir.path());
        let manifest =
            ModelManifest::load(dir.path(), WeightPrecision::Bf16, LoopDepth::One).expect("man");

        // Missing lm/tokenizer.json rejected cleanly.
        assert!(matches!(
            MetalMusicEngine::load(Arc::clone(&ctx), manifest.clone(), true),
            Err(PipelineError::Tokenizer(_))
        ));

        // Write valid tokenizers for LM and DiT -> staged_only=true succeeds without loading 2B
        // weights!
        let lm_tok = build_wordlevel_tokenizer(
            &[
                ("a", 0),
                ("<|endoftext|>", 40),
                ("<|im_end|>", 41),
                ("</think>", 42),
                ("<|00000|>", 44),
                ("<|32767|>", 59),
            ],
            "<|endoftext|>",
        );
        fs::write(
            dir.path().join("lm/tokenizer.json"),
            lm_tok.to_string(false).expect("lm tok json"),
        )
        .expect("write lm tok");

        // Still missing dit/tokenizer/tokenizer.json -> rejected!
        assert!(matches!(
            MetalMusicEngine::load(Arc::clone(&ctx), manifest.clone(), true),
            Err(PipelineError::Tokenizer(_))
        ));

        fs::write(
            dir.path().join("dit/tokenizer/tokenizer.json"),
            lm_tok.to_string(false).expect("dit tok json"),
        )
        .expect("write dit tok");

        let engine = MetalMusicEngine::load(ctx, manifest, true).expect("staged load");
        assert_eq!(engine.backend_name(), "metal-native");
        assert!(!engine.is_loaded());
        assert!(!engine.unload_models());
    }

    struct MiniNeuralBackend;

    impl GenerationBackend for MiniNeuralBackend {
        fn backend_name(&self) -> &'static str {
            "mini-neural-metal"
        }

        fn generate(
            &self,
            session_id: &str,
            request: &GenerationRequest,
            cancel: &AtomicBool,
            on_event: &mut dyn FnMut(SessionEvent),
        ) -> PipelineResult<GenerationOutput> {
            if cancel.load(Ordering::Relaxed) {
                return Err(PipelineError::Cancelled);
            }
            let stack = shared_stack();
            let mut st = LmState::new(&shared_ctx(), stack.lm.config())?;
            let seed = request.seed.map_or(42, |s| s.0);
            on_event(SessionEvent::Started {
                session_id: session_id.to_owned(),
                mode: request.mode,
                target_frames: 6,
            });
            let plan = parse_plan_yaml("<think>\nbpm: 110\nduration: 1\n</think>", "neural")?;
            let (codes, _, mastered_pcm, wav_bytes) =
                stack.compose(&mut st, &[1, 3, 5], &[2, 4], 6, seed);
            on_event(SessionEvent::PcmChunk {
                sample_offset: 0,
                sample_count: mastered_pcm.left.len(),
                sample_rate: 48_000,
                channels: 2,
            });
            Ok(GenerationOutput {
                plan,
                abc: None,
                music_tokens: codes.into_iter().map(|c| c as u16).collect(),
                mastered_pcm,
                wav_bytes,
                ttfa_ms: 1,
                elapsed_ms: 2,
            })
        }
    }

    #[test]
    fn pipeline_metal_e2e_music_actor_with_neural_metal_backend_determinism() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        rt.block_on(async {
            let actor = MusicActor::spawn(Arc::new(MiniNeuralBackend), 1);
            let handle = actor.handle();
            assert_eq!(handle.backend_name(), "mini-neural-metal");

            let req = GenerationRequest::builder()
                .caption(Caption::new("Neural actor test").expect("cap"))
                .duration(Some(DurationSecs::new(1).expect("dur")))
                .mode(ExecutionMode::WholeSong)
                .seed(Some(Seed(314)))
                .build();

            let mut wavs = Vec::new();
            for _ in 0..2 {
                let sid = handle.submit(req.clone()).await.expect("submit");
                let (rep, mut rx) = handle.subscribe(&sid).expect("sub");
                let mut done = rep
                    .iter()
                    .any(|e| matches!(e, SessionEvent::Completed { .. }));
                while !done {
                    if let Ok(Ok(SessionEvent::Completed { .. })) =
                        tokio::time::timeout(Duration::from_secs(10), rx.recv()).await
                    {
                        done = true;
                    }
                }
                assert_eq!(
                    handle.snapshot(&sid).map(|s| s.status),
                    Some(SessionStatus::Completed)
                );
                wavs.push(handle.wav_bytes(&sid).expect("wav"));
            }
            assert_eq!(wavs[0], wavs[1]);
            assert_eq!(&wavs[0][0..4], b"RIFF");
            actor.stop().await;
        });
    }

    #[test]
    fn pipeline_metal_e2e_single_chunk_vs_multi_chunk_decoder_wav_composition() {
        let ctx = shared_ctx();
        let stack = shared_stack();
        let dec_single = build_mini_decoder(Arc::clone(&ctx), 32, 0);
        let dec_chunked = build_mini_decoder(ctx, 6, 2);

        let prefix = stack.text_enc.encode_tokens(&[1, 4, 7]).expect("pref");
        let codes: Vec<u32> = (0..12).map(|i| i % 16).collect();
        let latents = stack
            .dit
            .generate_window(&codes, &prefix, 3, 5353, Some(2), 1.0, true, None)
            .expect("dit");

        let pcm_single = dec_single.decode_latents(&latents, 12).expect("single");
        let pcm_chunked = dec_chunked.decode_latents(&latents, 12).expect("chunked");
        let (ms, ws) = master_and_encode_wav(&pcm_single).expect("ws");
        let (mc, wc) = master_and_encode_wav(&pcm_chunked).expect("wc");

        assert_eq!(ms.left.len(), 12 * 32);
        assert_eq!(mc.left.len(), 12 * 32);
        assert_eq!(ws.len(), wc.len());
        assert_eq!(&ws[0..4], b"RIFF");
        assert_eq!(&wc[0..4], b"RIFF");
        assert!(
            ms.left
                .iter()
                .all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v))
        );
        assert!(
            mc.left
                .iter()
                .all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v))
        );
    }
}
