//! Orthogonal end-to-end test suite for `ace-music-rs-core` (`clade:VP-50`, Domain D34).
//!
//! Covers protocol constants, `RuntimeConfig` file/YAML/JSON/bounds contracts, `SharedConfig`
//! lock-free concurrent swaps, validated domain primitives (`DurationSecs`, `Bpm`, `LoopDepth`,
//! `MusicToken`, `Caption`, `Lyrics`, `Seed`, `Stage`, `ExecutionMode`, `WeightPrecision`),
//! `SamplingParams` and `GenerationRequest` validation/serde, `BUILTIN_PRESETS`, `SongLibrary`
//! atomic persistence & edge cases, and `ModelManifest` + `safe_join_canonical` security guards.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{
    collections::HashSet,
    fs,
    net::Ipv4Addr,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};

use tempfile::tempdir;
use tensa_ace_music::core::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, BUILTIN_PRESETS, Bpm, CONTEXT_FRAMES, Caption, CoreError,
    DEFAULT_MODEL_REPO, DEFAULT_PORT, DEFAULT_REDO_FRAMES, DurationSecs, ExecutionMode,
    GenerationRequest, HOP_FRAMES, LM_CONTEXT_LIMIT, LoopDepth, Lyrics, MAX_CAPTION_BYTES,
    MAX_DURATION_SECS, MAX_LYRICS_BYTES, MAX_MUSIC_TOKENS, MUSIC_TOKEN_RATE_HZ, MUSIC_TOKEN_VOCAB,
    ModelManifest, MusicToken, PresetItem, RuntimeConfig, SAMPLE_RATE, SAMPLES_PER_FRAME,
    SamplingParams, SaveSongInput, Seed, SharedConfig, SongLibrary, Stage, VERSION, WINDOW_FRAMES,
    WeightPrecision, acemusic_home, default_models_dir, find_preset,
    manifest::safe_join_canonical,
    types::{MAX_BPM, MIN_BPM},
    validate_song_id,
};
use validator::Validate as _;

fn build_mock_model_tree(root: &Path) {
    fs::create_dir_all(root.join("lm/loop")).expect("mkdir lm/loop");
    fs::create_dir_all(root.join("dit/tokenizer")).expect("mkdir dit/tokenizer");
    fs::create_dir_all(root.join("decoder")).expect("mkdir decoder");

    fs::write(
        root.join("config.json"),
        r#"{"model":"ace-music-v1-flash"}"#,
    )
    .expect("write root config");
    fs::write(root.join("lm/model.safetensors"), b"lm-stub").expect("write lm weights");
    fs::write(root.join("lm/loop/weights.safetensors"), b"loop-stub").expect("write loop weights");
    fs::write(
        root.join("lm/loop/config.json"),
        r#"{"injection":"orthoinj","ortho_eps":1e-6}"#,
    )
    .expect("write loop config");
    fs::write(root.join("dit/weights.safetensors"), b"dit-stub").expect("write dit weights");
    fs::write(
        root.join("dit/config.json"),
        r#"{"patch_size":1,"sampler":{"num_steps":50,"cfg_scale":1.0,"shift":1.0}}"#,
    )
    .expect("write dit config");
    fs::write(root.join("decoder/weights.safetensors"), b"dec-stub").expect("write dec weights");
    fs::write(
        root.join("decoder/config.json"),
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
    )
    .expect("write dec config");
}

fn sample_save_input(id: Option<&str>, title: &str) -> SaveSongInput {
    SaveSongInput {
        id: id.map(ToOwned::to_owned),
        title: title.to_owned(),
        caption: "Warm solo cello underscore".to_owned(),
        lyrics: "[Instrumental]".to_owned(),
        bpm: Some(88),
        keyscale: Some("D minor".to_owned()),
        timesignature: Some("4".to_owned()),
        language: Some("zxx".to_owned()),
        abc: None,
        preset: Some("motif-doc".to_owned()),
        mode: ExecutionMode::Streamed,
        seed: Some(42),
        duration_secs: 30.0,
    }
}

#[test]
fn core_e2e_protocol_constants_and_attribution_contract() {
    assert_eq!(SAMPLE_RATE, 48_000);
    assert_eq!(MUSIC_TOKEN_RATE_HZ, 25);
    assert_eq!(SAMPLES_PER_FRAME, 1_920);
    assert_eq!(
        SAMPLES_PER_FRAME * MUSIC_TOKEN_RATE_HZ,
        SAMPLE_RATE as usize
    );
    assert_eq!(MUSIC_TOKEN_VOCAB, 32_768);
    assert_eq!(MAX_DURATION_SECS, 600);
    assert_eq!(
        MAX_MUSIC_TOKENS,
        usize::from(MAX_DURATION_SECS) * MUSIC_TOKEN_RATE_HZ
    );
    assert_eq!(LM_CONTEXT_LIMIT, 24_576);
    assert_eq!(WINDOW_FRAMES, 768);
    assert_eq!(CONTEXT_FRAMES, 256);
    assert_eq!(HOP_FRAMES, WINDOW_FRAMES - CONTEXT_FRAMES);
    assert_eq!(DEFAULT_REDO_FRAMES, 16);
    const { assert!(DEFAULT_REDO_FRAMES < CONTEXT_FRAMES) };
    assert_eq!(DEFAULT_PORT, 23_765);
    assert_eq!(DEFAULT_MODEL_REPO, "ACE-Music/ACE-Music-V1-Flash");
    assert_eq!(ATTRIBUTION_TEXT, "ACE Music");
    assert_eq!(ATTRIBUTION_URL, "https://acemusic.ai");
    assert!(!VERSION.is_empty());
}

#[test]
fn core_e2e_runtime_config_default_and_bind_addr() {
    let cfg = RuntimeConfig::default();
    assert!(cfg.validate_bounds().is_ok());
    assert_eq!(cfg.bind_addr(), (Ipv4Addr::LOCALHOST, DEFAULT_PORT));
    assert_eq!(cfg.models_dir, default_models_dir());
    assert_eq!(cfg.output_dir, PathBuf::from("outputs"));
    assert_eq!(cfg.mode, ExecutionMode::Streamed);
    assert_eq!(cfg.lm_precision, WeightPrecision::Int4);
    assert_eq!(cfg.loop_depth, LoopDepth::Two);
    assert!(cfg.enable_drafter);
    assert_eq!(cfg.max_concurrency, 1);
    assert_eq!(cfg.request_timeout_secs, 600);
}

#[test]
fn core_e2e_runtime_config_from_yaml_file_and_partial_defaults() {
    let dir = tempdir().expect("tempdir");
    let yaml_path = dir.path().join("runtime.yaml");
    fs::write(&yaml_path, "port: 24100\nmode: whole-song\n").expect("write yaml");

    let cfg = RuntimeConfig::from_yaml_file(&yaml_path).expect("load yaml file");
    assert_eq!(cfg.port, 24_100);
    assert_eq!(cfg.mode, ExecutionMode::WholeSong);
    // Unspecified fields retain defaults.
    assert_eq!(cfg.lm_precision, WeightPrecision::Int4);
    assert_eq!(cfg.loop_depth, LoopDepth::Two);
    assert!(cfg.enable_drafter);
    assert_eq!(cfg.max_concurrency, 1);
    assert_eq!(cfg.request_timeout_secs, 600);

    let missing = RuntimeConfig::from_yaml_file(&dir.path().join("does-not-exist.yaml"));
    assert!(matches!(missing, Err(CoreError::Config(_))));
}

#[test]
fn core_e2e_runtime_config_serde_json_camel_case_roundtrip() {
    let mut cfg = RuntimeConfig::default();
    cfg.models_dir = PathBuf::from("/opt/models/ace");
    cfg.output_dir = PathBuf::from("/var/out");
    cfg.port = 25_001;
    cfg.mode = ExecutionMode::Staged;
    cfg.lm_precision = WeightPrecision::Int8;
    cfg.loop_depth = LoopDepth::Three;
    cfg.enable_drafter = false;
    cfg.max_concurrency = 3;
    cfg.request_timeout_secs = 900;

    let val = serde_json::to_value(&cfg).expect("to_value");
    assert_eq!(val["modelsDir"], "/opt/models/ace");
    assert_eq!(val["outputDir"], "/var/out");
    assert_eq!(val["port"], 25_001);
    assert_eq!(val["mode"], "staged");
    assert_eq!(val["lmPrecision"], "int8");
    assert_eq!(val["loopDepth"], 3);
    assert_eq!(val["enableDrafter"], false);
    assert_eq!(val["maxConcurrency"], 3);
    assert_eq!(val["requestTimeoutSecs"], 900);

    let rt: RuntimeConfig = serde_json::from_value(val).expect("from_value");
    assert_eq!(rt, cfg);

    // Unknown JSON key rejected via `deny_unknown_fields`.
    assert!(serde_json::from_str::<RuntimeConfig>(r#"{"bogusField":true}"#).is_err());
}

#[test]
fn core_e2e_shared_config_concurrent_readers_and_atomic_swap() {
    let mut invalid = RuntimeConfig::default();
    invalid.request_timeout_secs = 0;
    assert!(matches!(
        SharedConfig::new(invalid),
        Err(CoreError::Validation(_))
    ));

    let shared = SharedConfig::new(RuntimeConfig::default()).expect("shared");
    let stop = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for _ in 0..4 {
        let s = shared.clone();
        let flag = Arc::clone(&stop);
        readers.push(thread::spawn(move || {
            let mut reads = 0usize;
            while !flag.load(Ordering::Relaxed) || reads < 32 {
                let snap = s.load();
                assert!(snap.port >= DEFAULT_PORT);
                assert!((1..=4).contains(&snap.max_concurrency));
                reads += 1;
            }
        }));
    }

    for step in 1u16..=40 {
        let mut next = (*shared.load()).clone();
        next.port = DEFAULT_PORT + step;
        next.max_concurrency = usize::from(step % 4) + 1;
        shared.replace(next).expect("valid swap");
    }
    stop.store(true, Ordering::Relaxed);
    for handle in readers {
        handle.join().expect("reader thread");
    }
    assert_eq!(shared.load().port, DEFAULT_PORT + 40);
}

#[test]
fn core_e2e_duration_secs_serde_ordering_and_conversions() {
    let d1 = DurationSecs::try_from(1u16).expect("min");
    let d2 = DurationSecs::try_from(120u16).expect("mid");
    let d3 = DurationSecs::try_from(MAX_DURATION_SECS).expect("max");
    assert!(d1 < d2 && d2 < d3);
    assert_eq!(u16::from(d2), 120);
    assert_eq!(d2.max_music_tokens(), 120 * MUSIC_TOKEN_RATE_HZ);

    let json = serde_json::to_string(&d2).expect("ser");
    assert_eq!(json, "120");
    let rt: DurationSecs = serde_json::from_str(&json).expect("de");
    assert_eq!(rt, d2);

    for bad in ["0", "601", "-1", "\"120\""] {
        assert!(
            serde_json::from_str::<DurationSecs>(bad).is_err(),
            "should reject {bad}"
        );
    }
}

#[test]
fn core_e2e_bpm_serde_ordering_and_conversions() {
    let low = Bpm::try_from(MIN_BPM).expect("min bpm");
    let high = Bpm::try_from(MAX_BPM).expect("max bpm");
    assert!(low < high);
    assert_eq!(u16::from(low), 20);
    assert_eq!(u16::from(high), 300);

    let mut set = HashSet::new();
    set.insert(low);
    set.insert(high);
    assert_eq!(set.len(), 2);

    let json = serde_json::to_string(&Bpm::new(128).expect("bpm")).expect("ser");
    assert_eq!(json, "128");
    assert_eq!(serde_json::from_str::<Bpm>(&json).expect("de").get(), 128);
    for bad in ["0", "19", "301", "-5"] {
        assert!(serde_json::from_str::<Bpm>(bad).is_err());
    }
}

#[test]
fn core_e2e_loop_depth_all_variants_layer_maps_and_serde() {
    let cases = [
        (1u8, LoopDepth::One, 24usize, [1, 6, 11, 16, 21]),
        (2u8, LoopDepth::Two, 32usize, [1, 8, 15, 22, 29]),
        (3u8, LoopDepth::Three, 40usize, [1, 10, 19, 28, 37]),
    ];
    for (raw, depth, logical, taps) in cases {
        assert_eq!(LoopDepth::try_from(raw).expect("valid depth"), depth);
        assert_eq!(u8::from(depth), raw);
        assert_eq!(depth.logical_layers(), logical);
        assert_eq!(depth.default_drafter_taps(), taps);

        let map = depth.physical_layer_map();
        assert_eq!(map.len(), logical);
        assert_eq!(&map[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&map[logical - 8..], &[16, 17, 18, 19, 20, 21, 22, 23]);
        for pass in 0..usize::from(raw) {
            let start = 8 + pass * 8;
            assert_eq!(&map[start..start + 8], &[8, 9, 10, 11, 12, 13, 14, 15]);
        }

        let json = serde_json::to_string(&depth).expect("ser");
        assert_eq!(json, raw.to_string());
        assert_eq!(serde_json::from_str::<LoopDepth>(&json).expect("de"), depth);
    }

    for invalid in [0u8, 4, 255] {
        assert!(LoopDepth::try_from(invalid).is_err());
        assert!(serde_json::from_str::<LoopDepth>(&invalid.to_string()).is_err());
    }
}

#[test]
fn core_e2e_music_token_vocab_id_mapping_and_serde() {
    let first_vocab_id = 248_077u32;
    let t0 = MusicToken::try_from(0u16).expect("0");
    let t_mid = MusicToken::try_from(16_384u32).expect("mid");
    let t_last = MusicToken::try_from(32_767u16).expect("last");

    assert!(t0 < t_mid && t_mid < t_last);
    assert_eq!(t0.to_vocab_id(first_vocab_id), 248_077);
    assert_eq!(t_mid.to_vocab_id(first_vocab_id), 248_077 + 16_384);
    assert_eq!(t_last.to_vocab_id(first_vocab_id), 280_844);
    assert_eq!(u16::from(t_last), 32_767);

    let json = serde_json::to_string(&t_mid).expect("ser");
    assert_eq!(json, "16384");
    assert_eq!(
        serde_json::from_str::<MusicToken>(&json).expect("de"),
        t_mid
    );

    assert!(MusicToken::try_from(32_768u16).is_err());
    assert!(MusicToken::try_from(32_768u32).is_err());
    assert!(serde_json::from_str::<MusicToken>("32768").is_err());
}

#[test]
fn core_e2e_caption_utf8_byte_limit_trimming_and_serde() {
    // 3-byte UTF-8 CJK char repeated 1365 times = 4095 bytes (+ 'a' = exact 4096 bytes).
    let exact_max = format!("{}a", "音".repeat(1365));
    assert_eq!(exact_max.len(), MAX_CAPTION_BYTES);
    let cap_max = Caption::new(exact_max.clone()).expect("exact 4096 bytes");
    assert_eq!(cap_max.as_str(), exact_max);

    let over_max = format!("{exact_max}b");
    assert_eq!(over_max.len(), MAX_CAPTION_BYTES + 1);
    assert!(matches!(
        Caption::new(over_max),
        Err(CoreError::Validation(_))
    ));

    let trimmed = Caption::try_from("  \tJazz piano\n ".to_owned()).expect("trim");
    assert_eq!(String::from(trimmed.clone()), "Jazz piano");
    let json = serde_json::to_string(&trimmed).expect("ser");
    assert_eq!(serde_json::from_str::<Caption>(&json).expect("de"), trimmed);
    assert!(serde_json::from_str::<Caption>(r#""   ""#).is_err());
}

#[test]
fn core_e2e_lyrics_utf8_byte_limit_default_and_serde() {
    let def = Lyrics::default();
    assert_eq!(def.as_str(), "");
    assert!(def.is_instrumental());

    let exact_max = "a".repeat(MAX_LYRICS_BYTES);
    let ok = Lyrics::new(exact_max.clone()).expect("exact max lyrics");
    assert_eq!(ok.as_str().len(), MAX_LYRICS_BYTES);
    assert!(!ok.is_instrumental());

    let over_max = "a".repeat(MAX_LYRICS_BYTES + 1);
    assert!(matches!(
        Lyrics::new(over_max),
        Err(CoreError::Validation(_))
    ));

    let raw = Lyrics::try_from("line1\r\nline2\rline3".to_owned()).expect("valid");
    assert_eq!(raw.as_str(), "line1\r\nline2\rline3");
    assert_eq!(raw.normalized(), "line1\nline2\nline3");
    let json = serde_json::to_string(&raw).expect("ser");
    assert_eq!(serde_json::from_str::<Lyrics>(&json).expect("de"), raw);
    assert_eq!(String::from(raw), "line1\r\nline2\rline3");
}

#[test]
fn core_e2e_lyrics_tag_only_edge_cases() {
    for instrumental_raw in [
        "[Intro]",
        "  [00:00] [Intro] [Fade In]  \n\n [Outro] ",
        "[Instrumental]\r\n[Bridge]",
        "\r\n\t  \r",
    ] {
        let l = Lyrics::new(instrumental_raw).expect("valid");
        assert!(
            l.is_instrumental(),
            "expected instrumental for {instrumental_raw:?}"
        );
        assert_eq!(l.normalized(), "[Instrumental]");
    }

    for vocal_raw in [
        "[Verse] la la la",
        "oh [Chorus]",
        "[Unclosed",
        "[]",
        "[Intro]\nSing softly",
    ] {
        let l = Lyrics::new(vocal_raw).expect("valid");
        assert!(!l.is_instrumental(), "expected vocal for {vocal_raw:?}");
    }
}

#[test]
fn core_e2e_stage_display_and_enum_serde_roundtrips() {
    assert_eq!(Stage::Plan.to_string(), "plan");
    assert_eq!(Stage::Abc.to_string(), "abc");
    assert_eq!(Stage::Music.to_string(), "music");

    for stage in [Stage::Plan, Stage::Abc, Stage::Music] {
        let json = serde_json::to_string(&stage).expect("ser stage");
        assert_eq!(serde_json::from_str::<Stage>(&json).expect("de"), stage);
    }
    for (mode, expected_json) in [
        (ExecutionMode::Streamed, r#""streamed""#),
        (ExecutionMode::WholeSong, r#""whole-song""#),
        (ExecutionMode::Staged, r#""staged""#),
    ] {
        assert_eq!(serde_json::to_string(&mode).expect("ser"), expected_json);
        assert_eq!(
            serde_json::from_str::<ExecutionMode>(expected_json).expect("de"),
            mode
        );
    }
    for (prec, expected_json) in [
        (WeightPrecision::Int4, r#""int4""#),
        (WeightPrecision::Int8, r#""int8""#),
        (WeightPrecision::Bf16, r#""bf16""#),
    ] {
        assert_eq!(serde_json::to_string(&prec).expect("ser"), expected_json);
        assert_eq!(
            serde_json::from_str::<WeightPrecision>(expected_json).expect("de"),
            prec
        );
    }
    let seed = Seed(0xDEAD_BEEF_CAFE_BABE);
    let seed_json = serde_json::to_string(&seed).expect("ser seed");
    assert_eq!(serde_json::from_str::<Seed>(&seed_json).expect("de"), seed);
}

#[test]
fn core_e2e_sampling_params_stage_defaults_and_builder_bounds() {
    assert_eq!(
        SamplingParams::default_for(Stage::Plan),
        SamplingParams::plan_default()
    );
    assert_eq!(
        SamplingParams::default_for(Stage::Abc),
        SamplingParams::abc_default()
    );
    assert_eq!(
        SamplingParams::default_for(Stage::Music),
        SamplingParams::music_default()
    );

    // Exact inclusive min/max endpoints must all pass validation.
    let min_edge = SamplingParams::builder()
        .temperature(0.05)
        .top_k(1)
        .top_p(0.01)
        .penalty(1.0)
        .window(0)
        .build();
    let max_edge = SamplingParams::builder()
        .temperature(2.0)
        .top_k(1_000)
        .top_p(1.0)
        .penalty(2.0)
        .window(100)
        .build();
    assert!(min_edge.validate().is_ok());
    assert!(max_edge.validate().is_ok());

    let json = serde_json::to_string(&max_edge).expect("ser");
    assert_eq!(
        serde_json::from_str::<SamplingParams>(&json).expect("de"),
        max_edge
    );
    assert!(
        serde_json::from_str::<SamplingParams>(
            r#"{"temperature":1.0,"topK":10,"topP":0.9,"penalty":1.0,"window":0,"extra":1}"#
        )
        .is_err()
    );
}

#[test]
fn core_e2e_generation_request_json_defaults_and_skip_none() {
    let minimal: GenerationRequest =
        serde_json::from_str(r#"{"caption":"Minimalist felt piano"}"#).expect("minimal json");
    assert!(minimal.validate().is_ok());
    assert_eq!(minimal.caption.as_str(), "Minimalist felt piano");
    assert!(minimal.lyrics.is_instrumental());
    assert!(minimal.duration.is_none());
    assert!(minimal.bpm.is_none());
    assert!(minimal.seed.is_none());
    assert!(!minimal.use_abc);
    assert_eq!(minimal.mode, ExecutionMode::Streamed);
    assert_eq!(minimal.plan_sampling, SamplingParams::plan_default());
    assert_eq!(minimal.abc_sampling, SamplingParams::abc_default());
    assert_eq!(minimal.music_sampling, SamplingParams::music_default());

    let val = serde_json::to_value(&minimal).expect("to_value");
    let obj = val.as_object().expect("json object");
    assert!(!obj.contains_key("duration"));
    assert!(!obj.contains_key("bpm"));
    assert!(!obj.contains_key("seed"));

    // Reject unknown top-level field.
    assert!(
        serde_json::from_str::<GenerationRequest>(r#"{"caption":"piano","unknownFlag":1}"#)
            .is_err()
    );
    // Nested validation catches invalid `plan_sampling` and `abc_sampling` too.
    let mut bad_plan = minimal.clone();
    bad_plan.plan_sampling.top_k = 0;
    assert!(bad_plan.validate().is_err());

    let mut bad_abc = minimal;
    bad_abc.abc_sampling.top_p = f32::NAN;
    assert!(bad_abc.validate().is_err());
}

#[test]
fn core_e2e_presets_uniqueness_categories_and_lookup() {
    let allowed_categories = HashSet::from(["motif", "pop", "acoustic", "ambient"]);
    let mut seen_ids = HashSet::new();
    for preset in BUILTIN_PRESETS {
        assert!(seen_ids.insert(preset.id), "duplicate id {}", preset.id);
        assert!(validate_song_id(preset.id).is_ok());
        assert!(!preset.label.trim().is_empty());
        assert!(!preset.label_zh.trim().is_empty());
        assert!(
            allowed_categories.contains(preset.category),
            "unexpected category {}",
            preset.category
        );
        assert!(Caption::new(preset.caption).is_ok());
        assert!(Bpm::new(preset.default_bpm).is_ok());
        assert!(DurationSecs::new(preset.default_duration_secs).is_ok());

        let item = PresetItem::from(preset);
        assert_eq!(item.id, preset.id);
        assert_eq!(item.instrumental, preset.instrumental);
        assert_eq!(
            find_preset(&format!("  {}  ", preset.id.to_ascii_uppercase())).map(|p| p.id),
            Some(preset.id)
        );
    }
    assert!(seen_ids.len() >= 10);
    assert!(find_preset("").is_none());
    assert!(find_preset("unknown-preset").is_none());
}

#[test]
fn core_e2e_song_library_explicit_id_and_collision_suffixing() {
    let dir = tempdir().expect("tempdir");
    let lib = SongLibrary::open(dir.path()).expect("open");
    assert_eq!(lib.root(), fs::canonicalize(dir.path()).expect("canon"));

    // Explicit ID save & atomic overwrite leaves no `.tmp` files behind.
    let first = lib
        .save(sample_save_input(Some("custom_id-01"), "Take 1"), b"WAV1")
        .expect("save 1");
    assert_eq!(first.id, "custom_id-01");
    assert_eq!(first.wav_bytes, 4);

    let overwritten = lib
        .save(
            sample_save_input(Some("custom_id-01"), "Take 2"),
            b"WAV2-LONGER",
        )
        .expect("overwrite");
    assert_eq!(overwritten.title, "Take 2");
    assert_eq!(overwritten.wav_bytes, 11);
    assert_eq!(lib.read_wav("custom_id-01").expect("wav"), b"WAV2-LONGER");
    assert!(!lib.root().join("custom_id-01/audio.wav.tmp").exists());
    assert!(!lib.root().join("custom_id-01/meta.json.tmp").exists());

    // Non-ASCII punctuation-only title falls back to `"track-..."` slug and disambiguates
    // collisions.
    let s1 = lib
        .save(sample_save_input(None, "！！！夜曲！！！"), b"A")
        .expect("s1");
    let s2 = lib
        .save(sample_save_input(None, "！！！夜曲！！！"), b"B")
        .expect("s2");
    assert!(s1.id.starts_with("track-"), "got {}", s1.id);
    assert!(s2.id.starts_with("track-"), "got {}", s2.id);
    assert_ne!(s1.id, s2.id);
}

#[test]
fn core_e2e_song_library_list_ordering_and_ignores_invalid_entries() {
    let dir = tempdir().expect("tempdir");
    let lib = SongLibrary::open(dir.path()).expect("open");

    lib.save(sample_save_input(Some("song-b"), "Song B"), b"B")
        .expect("save b");
    lib.save(sample_save_input(Some("song-a"), "Song A"), b"A")
        .expect("save a");
    // Adjust created_at_unix so song-b is strictly older than song-a, plus add a third with same
    // timestamp to test tie-breaking by ID ascending.
    lib.save(sample_save_input(Some("song-c"), "Song C"), b"C")
        .expect("save c");

    for (id, ts) in [("song-a", 200u64), ("song-b", 100u64), ("song-c", 200u64)] {
        let mut meta = lib.get_meta(id).expect("meta");
        meta.created_at_unix = ts;
        let bytes = serde_json::to_vec(&meta).expect("ser");
        fs::write(lib.root().join(id).join("meta.json"), bytes).expect("rewrite meta");
    }

    // Stray file, invalid-ID directory, and corrupt song directory must be skipped cleanly by
    // list().
    fs::write(lib.root().join("README.txt"), b"ignore me").expect("stray file");
    fs::create_dir_all(lib.root().join("invalid dir name")).expect("invalid dir");
    fs::create_dir_all(lib.root().join("broken-song")).expect("broken dir");
    fs::write(lib.root().join("broken-song/meta.json"), b"not json").expect("broken meta");

    let listed = lib.list().expect("list");
    let ids: Vec<&str> = listed.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, vec!["song-a", "song-c", "song-b"]);
}

#[test]
fn core_e2e_song_library_oversized_meta_and_title_boundary_rejection() {
    let dir = tempdir().expect("tempdir");
    let lib = SongLibrary::open(dir.path()).expect("open");

    // Exact 64-char song ID accepted, 65-char rejected, dot/slash/unicode rejected.
    let id64 = "a".repeat(64);
    assert!(validate_song_id(&id64).is_ok());
    assert!(validate_song_id(&"a".repeat(65)).is_err());
    for bad in ["song.1", "a/b", "a\\b", "歌曲", "a b"] {
        assert!(validate_song_id(bad).is_err(), "should reject {bad}");
    }

    // Exact 160-byte title accepted; 161-byte title rejected.
    let ok_title = "t".repeat(160);
    lib.save(sample_save_input(Some(&id64), &ok_title), b"WAV")
        .expect("exact 160B title");
    let bad_title = "t".repeat(161);
    assert!(matches!(
        lib.save(sample_save_input(Some("too-long"), &bad_title), b"WAV"),
        Err(CoreError::Validation(_))
    ));

    // Missing song returns Io error on read_wav and get_meta.
    assert!(matches!(
        lib.read_wav("missing-id"),
        Err(CoreError::Io { .. })
    ));
    assert!(matches!(
        lib.get_meta("missing-id"),
        Err(CoreError::Io { .. })
    ));

    // Oversized meta.json (> 1 MiB) is rejected before parsing.
    let huge = vec![b' '; 1024 * 1024 + 8];
    fs::write(lib.root().join(&id64).join("meta.json"), huge).expect("write huge meta");
    assert!(matches!(lib.get_meta(&id64), Err(CoreError::Validation(_))));
}

#[test]
fn core_e2e_manifest_optional_assets_and_additive_loop_config() {
    let dir = tempdir().expect("tempdir");
    build_mock_model_tree(dir.path());

    // Without optional assets.
    let m1 = ModelManifest::load(dir.path(), WeightPrecision::Bf16, LoopDepth::One)
        .expect("manifest without optionals");
    assert!(m1.drafter_weights.is_none());
    assert!(m1.loop_initial_state.is_none());
    assert_eq!(m1.resolved_precision, WeightPrecision::Bf16);
    assert_eq!(m1.loop_depth, LoopDepth::One);

    // Add optional drafter, initial_state, and switch loop injection to additive (`ortho_eps:
    // null`).
    fs::create_dir_all(dir.path().join("drafter")).expect("mkdir drafter");
    fs::write(dir.path().join("drafter/model.safetensors"), b"drafter").expect("write drafter");
    fs::write(
        dir.path().join("lm/loop/initial_state.safetensors"),
        b"init",
    )
    .expect("write init");
    fs::write(
        dir.path().join("lm/loop/config.json"),
        r#"{"injection":"additive","ortho_eps":null}"#,
    )
    .expect("write additive loop config");

    let m2 = ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two)
        .expect("manifest with optionals");
    assert!(m2.drafter_weights.is_some());
    assert!(m2.loop_initial_state.is_some());
    assert_eq!(m2.loop_config.injection, "additive");
    assert!(m2.loop_config.ortho_eps.is_none());
}

#[test]
fn core_e2e_manifest_decoder_and_dit_invalid_field_rejections() {
    let dir = tempdir().expect("tempdir");
    build_mock_model_tree(dir.path());

    let bad_decoder_configs = [
        r#"{"width":128,"latent_channels":64,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
        r#"{"width":128,"latent_channels":128,"fft_size":2048,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":0,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":0,"chunk_overlap":0}"#,
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":32,"chunk_overlap":33}"#,
    ];
    for cfg_json in bad_decoder_configs {
        fs::write(dir.path().join("decoder/config.json"), cfg_json).expect("write bad dec");
        assert!(
            matches!(
                ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
                Err(CoreError::Manifest(_))
            ),
            "should reject decoder config: {cfg_json}"
        );
    }

    // Restore decoder config, replace `dit/tokenizer` directory with regular file.
    build_mock_model_tree(dir.path());
    fs::remove_dir_all(dir.path().join("dit/tokenizer")).expect("rm tokenizer dir");
    fs::write(dir.path().join("dit/tokenizer"), b"not-a-dir").expect("write file");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Manifest(_))
    ));

    // Restore tree, remove `lm/model.safetensors`.
    fs::remove_file(dir.path().join("dit/tokenizer")).expect("rm file");
    build_mock_model_tree(dir.path());
    fs::remove_file(dir.path().join("lm/model.safetensors")).expect("rm lm");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Manifest(_))
    ));
}

#[test]
fn core_e2e_manifest_oversized_and_malformed_json_rejection() {
    let dir = tempdir().expect("tempdir");
    build_mock_model_tree(dir.path());

    // Malformed JSON -> CoreError::Json.
    fs::write(dir.path().join("config.json"), b"{bad json").expect("write bad json");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Json { .. })
    ));

    // > 1 MiB JSON config -> CoreError::Manifest (DoS limit).
    let oversized = format!(
        r#"{{"model":"ace-music-v1-flash","pad":"{}"}}"#,
        "x".repeat(1024 * 1024 + 16)
    );
    fs::write(dir.path().join("config.json"), oversized).expect("write oversized json");
    assert!(matches!(
        ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two),
        Err(CoreError::Manifest(_))
    ));
}

#[test]
fn core_e2e_safe_join_canonical_nul_and_symlink_escape() {
    let root = tempdir().expect("root");
    let inside_file = root.path().join("sub/file.bin");
    fs::create_dir_all(root.path().join("sub")).expect("mkdir sub");
    fs::write(&inside_file, b"ok").expect("write file");

    let resolved = safe_join_canonical(root.path(), Path::new("sub/file.bin")).expect("valid join");
    assert_eq!(resolved, fs::canonicalize(&inside_file).expect("canon"));

    // NUL byte rejected.
    assert!(matches!(
        safe_join_canonical(root.path(), Path::new("sub/bad\0name")),
        Err(CoreError::InvalidPath { .. })
    ));
    // Missing target yields Io error.
    assert!(matches!(
        safe_join_canonical(root.path(), Path::new("sub/missing.bin")),
        Err(CoreError::Io { .. })
    ));

    #[cfg(unix)]
    {
        let outside = tempdir().expect("outside");
        let secret = outside.path().join("secret.bin");
        fs::write(&secret, b"secret").expect("write secret");

        let bad_link = root.path().join("sub/escape.bin");
        std::os::unix::fs::symlink(&secret, &bad_link).expect("symlink escape");
        assert!(matches!(
            safe_join_canonical(root.path(), Path::new("sub/escape.bin")),
            Err(CoreError::InvalidPath { .. })
        ));

        let good_link = root.path().join("sub/internal_link.bin");
        std::os::unix::fs::symlink(&inside_file, &good_link).expect("symlink internal");
        assert_eq!(
            safe_join_canonical(root.path(), Path::new("sub/internal_link.bin")).expect("internal"),
            fs::canonicalize(&inside_file).expect("canon")
        );

        std::os::unix::fs::symlink("missing", root.path().join("sub/dangling.bin"))
            .expect("symlink dangling");
        assert!(matches!(
            safe_join_canonical(root.path(), Path::new("sub/dangling.bin")),
            Err(CoreError::Io { .. })
        ));
    }
}

#[test]
fn core_e2e_manifest_hf_hub_snapshot_blobs_symlink_boundary() {
    #[cfg(unix)]
    {
        let hub = tempdir().expect("hub");
        let repo = hub.path().join("models--ACE-Music--ACE-Music-V1-Flash");
        let blobs = repo.join("blobs");
        let shared = hub.path().join("blobs/de");
        let evil = repo.join("evil");
        let snap = repo.join("snapshots/rev123");
        fs::create_dir_all(&blobs).expect("mkdir blobs");
        fs::create_dir_all(&shared).expect("mkdir shared");
        fs::create_dir_all(&evil).expect("mkdir evil");
        build_mock_model_tree(&snap);

        // Repo-local blobs directory is allowed.
        let blob_target = blobs.join("sha256_valid");
        fs::write(&blob_target, b"blob-data").expect("write blob");
        let lm_file = snap.join("lm/model.safetensors");
        fs::remove_file(&lm_file).expect("rm lm");
        std::os::unix::fs::symlink("../../../blobs/sha256_valid", &lm_file).expect("link blob");
        assert!(ModelManifest::load(&snap, WeightPrecision::Int4, LoopDepth::Two).is_ok());

        // Hub-wide shared blob store (`<hub>/blobs/<xx>/<hash>`) is also allowed.
        let shared_target = shared.join("adbeef");
        fs::rename(&blob_target, &shared_target).expect("move to shared");
        std::os::unix::fs::symlink("../../blobs/de/adbeef", &blob_target).expect("link shared");
        assert!(ModelManifest::load(&snap, WeightPrecision::Int4, LoopDepth::Two).is_ok());

        // Sibling directory other than `blobs/` MUST still be rejected.
        let evil_target = evil.join("not_a_blob");
        fs::write(&evil_target, b"evil").expect("write evil");
        fs::remove_file(&lm_file).expect("rm lm link");
        std::os::unix::fs::symlink("../../../evil/not_a_blob", &lm_file).expect("link evil");
        assert!(matches!(
            ModelManifest::load(&snap, WeightPrecision::Int4, LoopDepth::Two),
            Err(CoreError::InvalidPath { .. })
        ));
    }
}

#[test]
fn core_e2e_core_error_display_and_acemusic_home_default_paths() {
    let e_val = CoreError::Validation("bad field".to_owned());
    assert!(e_val.to_string().contains("bad field"));

    let e_path = CoreError::InvalidPath {
        path: PathBuf::from("../x"),
        reason: "traversal".to_owned(),
    };
    assert!(e_path.to_string().contains("traversal"));

    let e_man = CoreError::Manifest("missing dit".to_owned());
    assert!(e_man.to_string().contains("missing dit"));

    let home = acemusic_home();
    assert_eq!(SongLibrary::default_dir(), home.join("library"));
    assert_eq!(
        default_models_dir(),
        home.join("models").join("ACE-Music-V1-Flash")
    );
}
