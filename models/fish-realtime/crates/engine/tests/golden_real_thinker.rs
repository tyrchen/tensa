//! Real-checkpoint Metal 4 / CUDA verification for `pratikgx/realtime1-mini-thinker-mlx-4bit`
//! (`0.6B AudioEncoder + 40L 35B-A3B Hybrid GDN/GQA + 256E/Top-8 MoE`).
//!
//! Run serially (`--test-threads=1`):
//! ```bash
//! # Metal
//! cargo test --release -p fish-thinker --test golden_real_thinker -- --ignored --nocapture --test-threads=1
//! # CUDA
//! cargo test --release -p fish-thinker --features cuda --test golden_real_thinker -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use serde_json::json;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
use tensa_cuda::CudaContext as ActiveBackend;
use tensa_fish_realtime::thinker::{
    FishThinkerModel, GenerateOptions, ThinkerMessage, ThinkerStreamEvent, render_thinker_prompt,
};
#[cfg(target_os = "macos")]
use tensa_metal::MetalContext as ActiveBackend;

fn find_hf_snapshot(repo_slug: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let snaps = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(format!("models--{repo_slug}"))
        .join("snapshots");
    let entries = std::fs::read_dir(&snaps).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn load_wav_16k_mono(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000, "expected 16 kHz WAV");
    assert_eq!(spec.channels, 1, "expected mono WAV");
    match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.expect("i16 sample")) / 32_768.0)
            .collect(),
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.expect("f32")).collect(),
    }
}

#[test]
#[ignore = "loads real 20 GB Fish Thinker 4-bit checkpoint on Metal/CUDA; run with --ignored \
            --test-threads=1"]
fn test_should_verify_real_thinker_4bit_speech_in_on_gpu() {
    let thinker_dir = std::env::var("FISH_THINKER_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| find_hf_snapshot("pratikgx--realtime1-mini-thinker-mlx-4bit"))
        .expect("realtime1-mini-thinker-mlx-4bit not found in HF cache");

    let atd_dir = std::env::var("FISH_ATD_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| find_hf_snapshot("fishaudio--realtime1-mini-atd"))
        .expect(
            "fishaudio/realtime1-mini-atd not found in HF cache (needed for sample_speech.wav)",
        );
    let wav_path = atd_dir.join("examples/sample_speech.wav");
    assert!(
        wav_path.is_file(),
        "missing sample_speech.wav at {}",
        wav_path.display()
    );
    let pcm_16k = load_wav_16k_mono(&wav_path);
    let audio_secs = pcm_16k.len() as f64 / 16_000.0;

    #[cfg(target_os = "macos")]
    let dev = Arc::new(ActiveBackend::new().expect("MetalContext"));
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    let dev = Arc::new(ActiveBackend::with_ordinal(0).expect("CudaContext"));

    let t_load = Instant::now();
    let model = FishThinkerModel::load(dev.clone(), &thinker_dir).expect("load FishThinkerModel");
    let load_s = t_load.elapsed().as_secs_f64();
    let mem_gib = model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "\n[Thinker 4-bit Real] Loaded from {} in {:.2}s (GPU weights: {:.2} GiB, audio={:.2}s)",
        thinker_dir.display(),
        load_s,
        mem_gib,
        audio_secs,
    );

    let tok = model.tokenizer().expect("tokenizer.json must be loaded");
    let eos = model.config().eos_token_id;
    let im_end = tok.token_to_id("<|im_end|>").unwrap_or(eos);
    let mut cache = model.new_cache(2048).expect("alloc ThinkerCache");

    // -----------------------------------------------------------------------
    // Case 1: No-think verbatim speech transcription (matches `run_audio.py`)
    // -----------------------------------------------------------------------
    let messages_asr = vec![
        ThinkerMessage::System("You are a helpful voice assistant.".to_owned()),
        ThinkerMessage::UserAudio {
            pcm_16k: pcm_16k.clone(),
            text_suffix: Some("Transcribe the audio verbatim.".to_owned()),
        },
    ];
    let rendered_asr = render_thinker_prompt(
        tok,
        &messages_asr,
        &[],
        model.config().audio_pad_token_id,
        false,
    )
    .expect("render ASR prompt");
    let clip_refs_asr: Vec<&[f32]> = rendered_asr
        .audio_clips_16k
        .iter()
        .map(Vec::as_slice)
        .collect();

    let t_prefill = Instant::now();
    let first_tok = model
        .prefill_multimodal(&mut cache, &rendered_asr.token_ids, &clip_refs_asr)
        .expect("prefill ASR");
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let t_dec = Instant::now();
    let mut generated = vec![first_tok];
    while generated.len() < 128 {
        let last = *generated.last().unwrap();
        if last == eos || last == im_end {
            generated.pop();
            break;
        }
        let nxt = model.decode_step(&mut cache, last).expect("decode step");
        generated.push(nxt);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tok_s = generated.len().saturating_sub(1) as f64 / dec_s.max(1e-6);
    let transcript = tok.decode(&generated, true).expect("decode transcript");
    println!(
        "[Case 1: Verbatim ASR] prompt_toks={} (audio_clips={}), TTFT={:.1} ms, decode={} toks @ \
         {:.1} tok/s\n  Output: {:?}",
        rendered_asr.token_ids.len(),
        clip_refs_asr.len(),
        ttft_ms,
        generated.len(),
        dec_tok_s,
        transcript,
    );
    let lower = transcript.to_ascii_lowercase();
    assert!(
        lower.contains("rector") && lower.contains("paused") && lower.contains("hands"),
        "unexpected verbatim ASR transcript: {transcript:?}"
    );

    // -----------------------------------------------------------------------
    // Case 2: Speech-in conversational reply WITH `<think>` reasoning trace
    // -----------------------------------------------------------------------
    cache.reset(dev.as_ref()).expect("reset cache");
    let messages_chat = vec![
        ThinkerMessage::System(
            "You are a helpful voice assistant. Answer concisely in spoken English.".to_owned(),
        ),
        ThinkerMessage::UserAudio {
            pcm_16k,
            text_suffix: Some(
                "In one short sentence, who paused and what did they do with their hands?"
                    .to_owned(),
            ),
        },
    ];
    let rendered_chat = render_thinker_prompt(
        tok,
        &messages_chat,
        &[],
        model.config().audio_pad_token_id,
        true,
    )
    .expect("render chat prompt");
    let clip_refs_chat: Vec<&[f32]> = rendered_chat
        .audio_clips_16k
        .iter()
        .map(Vec::as_slice)
        .collect();
    let cancel = AtomicBool::new(false);
    let mut thinking = String::new();
    let mut spoken = String::new();

    let t_chat = Instant::now();
    let mut first_spoken_ms: Option<f64> = None;
    let chat_toks = model
        .generate_stream(
            &mut cache,
            &rendered_chat.token_ids,
            &clip_refs_chat,
            &GenerateOptions {
                max_new_tokens: 384,
                stop_token_ids: vec![im_end],
                starts_in_thinking: rendered_chat.starts_in_thinking,
            },
            &cancel,
            |ev| match ev {
                ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                ThinkerStreamEvent::SpeakDelta(s) => {
                    if first_spoken_ms.is_none() && !s.trim().is_empty() {
                        first_spoken_ms = Some(t_chat.elapsed().as_secs_f64() * 1000.0);
                    }
                    spoken.push_str(&s);
                }
                ThinkerStreamEvent::ToolCall(tc) => {
                    println!("  [ToolCall] {} {:?}", tc.name, tc.arguments);
                }
            },
        )
        .expect("generate_stream chat");
    let total_chat_s = t_chat.elapsed().as_secs_f64();
    println!(
        "[Case 2: Speech-in Thinking] toks={} in {:.2}s (first_spoken={:?} ms)\n  <think>: {:?}\n  Spoken : {:?}",
        chat_toks.len(),
        total_chat_s,
        first_spoken_ms.map(|v| format!("{v:.1}")),
        thinking.trim(),
        spoken.trim(),
    );
    assert!(
        !thinking.trim().is_empty(),
        "Thinker should emit <think> trace"
    );
    assert!(
        spoken.to_ascii_lowercase().contains("rector"),
        "Thinker spoken reply should answer about the rector: {spoken:?}"
    );

    // -----------------------------------------------------------------------
    // Case 3: Native Qwen3.5 XML tool-calling parse verification
    // -----------------------------------------------------------------------
    cache.reset(dev.as_ref()).expect("reset cache");
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": { "type": "string", "description": "City name" }
                },
                "required": ["city"]
            }
        }
    })];
    let messages_tool = vec![
        ThinkerMessage::System("You are a helpful assistant.".to_owned()),
        ThinkerMessage::UserText("What is the weather in Tokyo right now?".to_owned()),
    ];
    let rendered_tool = render_thinker_prompt(
        tok,
        &messages_tool,
        &tools,
        model.config().audio_pad_token_id,
        false,
    )
    .expect("render tool prompt");
    let mut tool_calls = Vec::new();
    let mut tool_spoken = String::new();
    let t_tool = Instant::now();
    let tool_toks = model
        .generate_stream(
            &mut cache,
            &rendered_tool.token_ids,
            &[],
            &GenerateOptions {
                max_new_tokens: 128,
                stop_token_ids: vec![im_end],
                starts_in_thinking: false,
            },
            &cancel,
            |ev| match ev {
                ThinkerStreamEvent::SpeakDelta(s) => tool_spoken.push_str(&s),
                ThinkerStreamEvent::ToolCall(tc) => tool_calls.push(tc),
                ThinkerStreamEvent::ThinkingDelta(_) => {}
            },
        )
        .expect("generate_stream tool");
    println!(
        "[Case 3: XML Tool Calling] toks={} in {:.2}s, calls={:?}, spoken={:?}",
        tool_toks.len(),
        t_tool.elapsed().as_secs_f64(),
        tool_calls,
        tool_spoken.trim(),
    );
    assert!(
        tool_calls
            .iter()
            .any(|c| c.name == "get_weather" && c.arguments["city"] == "Tokyo"),
        "expected get_weather(city=Tokyo) tool call, got {tool_calls:?} (spoken={tool_spoken:?})"
    );

    // -----------------------------------------------------------------------
    // Case 4: Warm steady-state speech-in TTFT + decode throughput (3 repeats)
    // -----------------------------------------------------------------------
    let mut warm_ttfts = Vec::with_capacity(3);
    let mut warm_tok_s = Vec::with_capacity(3);
    for _ in 0..3 {
        cache.reset(dev.as_ref()).expect("reset cache");
        let t_p = Instant::now();
        let first = model
            .prefill_multimodal(&mut cache, &rendered_asr.token_ids, &clip_refs_asr)
            .expect("warm prefill ASR");
        warm_ttfts.push(t_p.elapsed().as_secs_f64() * 1000.0);

        let t_d = Instant::now();
        let mut cur = first;
        let mut n_dec = 0_usize;
        while n_dec < 64 {
            if cur == eos || cur == im_end {
                break;
            }
            cur = model.decode_step(&mut cache, cur).expect("warm decode");
            n_dec += 1;
        }
        let d_s = t_d.elapsed().as_secs_f64();
        warm_tok_s.push(n_dec as f64 / d_s.max(1e-6));
    }
    let mean_ttft = warm_ttfts.iter().sum::<f64>() / warm_ttfts.len() as f64;
    let min_ttft = warm_ttfts.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_tps = warm_tok_s.iter().sum::<f64>() / warm_tok_s.len() as f64;
    let max_tps = warm_tok_s.iter().copied().fold(0.0_f64, f64::max);
    println!(
        "[Case 4: Warm Speech-in Steady-State (3x)] TTFT={mean_ttft:.1} ms (min={min_ttft:.1} \
         ms), decode={mean_tps:.1} tok/s (peak={max_tps:.1} tok/s)"
    );
}
