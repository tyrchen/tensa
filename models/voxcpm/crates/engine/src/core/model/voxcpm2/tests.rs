#![allow(clippy::expect_used, clippy::unwrap_used)]

use super::{
    generate::compute_prefill_arena_bytes,
    lora::parse_lora_key,
    prompt_cache::{
        AudioFingerprint, CachedAudioLatents, PromptCache, PromptCacheKey,
        resolve_effective_voice_prompt,
    },
    *,
};

#[test]
fn test_should_size_prefill_arena_above_true_loc_enc_and_lm_peak() {
    let resolved = match crate::core::hub::resolve_model_files("mlx-community/VoxCPM2-8bit") {
        Ok(r) => r,
        Err(_) => return,
    };
    let cfg = VoxCpmConfig::from_file(&resolved.config_path).expect("config");
    // For seq_len = 512, Phase A alone needs ~80+ MiB, which would overflow a fixed 48 MiB
    // arena or a 96 KiB/tok heuristic (~48 MiB).
    let bytes = compute_prefill_arena_bytes(&cfg, 512);
    assert!(
        bytes > 80 * 1024 * 1024,
        "prefill arena for seq_len=512 too small: {bytes} bytes"
    );
}

#[test]
fn test_should_switch_to_controllable_ref_mode_when_instruct_applied_to_cloned_voice() {
    let ultimate = VoicePrompt {
        ref_audio: Some((vec![0.1, 0.2], 48_000)),
        prompt_audio: Some((vec![0.1, 0.2], 48_000)),
        prompt_text: Some("hello".into()),
        trim_silence_vad: true,
    };
    let eff_default = resolve_effective_voice_prompt(Some(&ultimate), None).expect("some");
    assert!(eff_default.ref_audio.is_some());
    assert!(eff_default.prompt_audio.is_some());
    assert_eq!(eff_default.prompt_text.as_deref(), Some("hello"));

    let eff_styled =
        resolve_effective_voice_prompt(Some(&ultimate), Some("calm studio podcast style"))
            .expect("some");
    assert!(eff_styled.ref_audio.is_some());
    assert!(eff_styled.prompt_audio.is_none());
    assert!(eff_styled.prompt_text.is_none());

    let legacy = VoicePrompt {
        ref_audio: None,
        prompt_audio: Some((vec![0.3, -0.3], 48_000)),
        prompt_text: Some("old sample".into()),
        trim_silence_vad: true,
    };
    let eff_legacy =
        resolve_effective_voice_prompt(Some(&legacy), Some("gentle whisper")).expect("some");
    assert_eq!(eff_legacy.ref_audio.as_ref().map(|(s, _)| s.len()), Some(2));
    assert!(eff_legacy.prompt_audio.is_none());
    assert!(eff_legacy.prompt_text.is_none());
}

#[test]
fn test_should_parse_openbmb_lora_keys() {
    assert_eq!(
        parse_lora_key("base_lm.layers.0._orig_mod.self_attn.q_proj.lora_A"),
        Some(("base_lm.layers.0.self_attn.q_proj".to_string(), true))
    );
    assert_eq!(
        parse_lora_key("base_lm.layers.0._orig_mod.self_attn.q_proj.lora_B.weight"),
        Some(("base_lm.layers.0.self_attn.q_proj".to_string(), false))
    );
    assert_eq!(parse_lora_key("base_lm.layers.0.norm.weight"), None);
}

#[test]
fn test_should_distinguish_prompt_fingerprints_and_evict_lru() {
    let a = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 48_000);
    let a_same = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 48_000);
    let a_diff_sample = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.31], 48_000);
    let a_diff_sr = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 16_000);
    assert_eq!(a, a_same);
    assert_ne!(a, a_diff_sample);
    assert_ne!(a, a_diff_sr);

    let mut cache = PromptCache::new(2);
    let k1 = PromptCacheKey {
        ref_sig: Some(a),
        prompt_sig: None,
        trim_silence_vad: true,
    };
    let k2 = PromptCacheKey {
        ref_sig: Some(a_diff_sample),
        prompt_sig: None,
        trim_silence_vad: true,
    };
    let k3 = PromptCacheKey {
        ref_sig: Some(a_diff_sr),
        prompt_sig: None,
        trim_silence_vad: false,
    };
    let empty = CachedAudioLatents {
        ref_feat: None,
        prompt_feat: None,
    };
    cache.insert(k1, empty.clone());
    cache.insert(k2, empty.clone());
    assert!(cache.get(&k1).is_some());
    cache.insert(k3, empty);
    assert!(cache.get(&k1).is_some());
    assert!(cache.get(&k3).is_some());
    assert!(cache.get(&k2).is_none());
}

#[test]
fn test_should_synthesize_batch_and_streaming_end_to_end_on_pure_metal() {
    let model = match VoxCpm2Model::from_pretrained("mlx-community/VoxCPM2-8bit") {
        Ok(m) => m,
        Err(_) => return,
    };

    let req = SynthesisRequest::builder()
        .text("你好，这是纯原生 Metal 引擎合成的测试语音。")
        .seed(42)
        .build();
    let (pcm_batch, stats_batch) = model.synthesize(&req).expect("batch synthesize");
    assert!(
        !pcm_batch.is_empty(),
        "batch synthesis produced empty audio"
    );
    assert!(stats_batch.audio_duration_secs > 0.5);
    assert!(pcm_batch.iter().all(|s| s.is_finite()));
    let rms = (pcm_batch
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / pcm_batch.len() as f64)
        .sqrt();
    assert!(rms > 0.01, "synthesized audio appears silent (rms={rms})");

    let mut streamed_samples = Vec::new();
    let mut chunk_count = 0usize;
    let stats_stream = model
        .synthesize_streaming(&req, |chunk| {
            chunk_count += 1;
            streamed_samples.extend_from_slice(&chunk.samples);
            true
        })
        .expect("streaming synthesize");
    assert!(chunk_count >= 2);
    assert!(!streamed_samples.is_empty());
    assert!(stats_stream.audio_duration_secs > 0.5);
}

#[test]
fn test_should_synthesize_ultimate_clone_cleanly_and_stop_on_time() {
    let model = match VoxCpm2Model::from_pretrained("mlx-community/VoxCPM2-8bit") {
        Ok(m) => m,
        Err(_) => return,
    };
    let voice_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
        .join(".voxcpm/voices/tyr_studio_podcast");
    if !voice_dir.exists() {
        return;
    }
    let (ref_pcm, ref_sr) =
        crate::core::audio::read_wav_mono(voice_dir.join("ref.wav")).expect("ref");
    let (prompt_pcm, prompt_sr) =
        crate::core::audio::read_wav_mono(voice_dir.join("prompt.wav")).expect("prompt");
    let vp = VoicePrompt {
        ref_audio: Some((ref_pcm, ref_sr)),
        prompt_audio: Some((prompt_pcm, prompt_sr)),
        prompt_text: Some("卡住的地方有两个：一个是 agent 开工时不知道的事，另一个是我。".into()),
        trim_silence_vad: true,
    };
    let req = SynthesisRequest::builder()
        .text("你好！欢迎使用本地语音合成工具。")
        .voice_prompt(vp)
        .max_tokens(120)
        .seed(42)
        .build();
    let (pcm, stats) = model.synthesize(&req).expect("ultimate clone synthesize");
    assert!(!pcm.is_empty());
    assert!(pcm.iter().all(|s| s.is_finite()));
    assert!(
        stats.audio_patches < 80,
        "ultimate clone failed to stop on time: patches={}",
        stats.audio_patches
    );
    let rms = (pcm
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / pcm.len() as f64)
        .sqrt();
    assert!(rms > 0.01, "ultimate clone produced silence: rms={rms}");
}
