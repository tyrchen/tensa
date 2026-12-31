//! Full-scale canonical `inclusionAI/LLaDA3.0-Live` hardware benchmark on Apple Silicon Metal /
//! NVIDIA CUDA (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
//!
//! Benchmarks the exact full-size model dimensions:
//! - 0.6B AuT Left-8 Audio Encoder (32L `d=1280, h=20, ffn=5120`, 3x Conv2d 480)
//! - 7.9B-A1.3B Hybrid Thinker (24L: 18 KDA + 6 MLA, L0 Dense 4608, L1..23 128E Top-8 MoE 512)
//! - 2.4B Talker + 19L Temporal MTP + 12 Hz Code2Wav (28L `d=2048` + 19L `d=1024` + BigVGAN)
//!
//! Run with:
//! `cargo run --release -p tensa-llada3-live --example llada3_live_bench`
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::print_stdout)]

use std::{env, sync::Arc, time::Instant};

use tensa_llada3_live::{
    AuTLeft8State, AudioEncoder, AudioEncoderWeights, Code2WavDecoder, Code2WavWeights,
    DUPLEX_CHUNK_SAMPLES, DecodeMode, Llada3Backend, Llada3TalkerRootConfig,
    Llada3ThinkerRootConfig, TalkerEngine, TalkerFrameResult, TalkerSamplingConfig, TalkerWeights,
    ThinkerEngine, ThinkerWeights, WeightPrecision, make_talker_rng,
};

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn make_backend() -> Arc<tensa_metal::MetalContext> {
    Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"))
}

#[cfg(all(feature = "cuda", not(any(target_os = "macos", target_os = "ios"))))]
fn make_backend() -> Arc<tensa_cuda::CudaContext> {
    Arc::new(tensa_cuda::CudaContext::new(0).expect("CudaContext"))
}

fn parse_precision() -> WeightPrecision {
    match env::var("LLADA3_PRECISION")
        .unwrap_or_else(|_| "mixed_q4_q8".to_owned())
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" => WeightPrecision::Bf16,
        "full_q4" | "q4" => WeightPrecision::FullQ4,
        _ => WeightPrecision::MixedQ4Q8,
    }
}

fn main() {
    let precision = parse_precision();
    let dev = make_backend();
    let ops = Arc::new(dev.load_llada3_ops().expect("load_llada3_ops"));

    let thinker_root = Llada3ThinkerRootConfig::canonical_live_8b();
    let talker_root = Llada3TalkerRootConfig::canonical_live_talker();
    let pcm_400ms: Vec<f32> = (0..DUPLEX_CHUNK_SAMPLES)
        .map(|i| (i as f32 * 0.04).sin() * 0.25)
        .collect();

    println!("=== LLaDA3.0-Live Canonical Full-Scale Benchmark ({precision:?}) ===");

    // 1. AuT Left-8 Audio Encoder (0.6B, 32 layers)
    let aut_w = AudioEncoderWeights::synthetic(
        dev.as_ref(),
        thinker_root.thinker_config.audio_config.clone(),
        precision,
        101,
    )
    .expect("aut weights");
    let aut_mib = aut_w.memory_bytes() as f64 / (1024.0 * 1024.0);
    let mut aut = AudioEncoder::new(Arc::clone(&dev), Arc::clone(&ops), aut_w, 8).expect("aut");
    let mut aut_state = AuTLeft8State::new(8);
    // Warm up Left-8 ring buffer to full 9-chunk (45-token) steady-state window
    for _ in 0..9 {
        let _ = aut
            .encode_chunk_400ms(&pcm_400ms, &mut aut_state)
            .expect("aut warmup");
    }
    let aut_iters = 5;
    let t0 = Instant::now();
    let mut last_audio_embeds = Vec::new();
    for _ in 0..aut_iters {
        last_audio_embeds = aut
            .encode_chunk_400ms(&pcm_400ms, &mut aut_state)
            .expect("aut bench");
    }
    let aut_ms = t0.elapsed().as_secs_f64() * 1000.0 / aut_iters as f64;
    println!(
        "  [1/4] AuT Left-8 (0.6B, 45-tok window): {aut_ms:.2} ms / 400ms chunk | {aut_mib:.1} MiB"
    );

    // 2. Thinker 7.9B-A1.3B (24L: 18 KDA + 6 MLA, 128E Top-8 MoE)
    let thinker_w = ThinkerWeights::synthetic(
        dev.as_ref(),
        thinker_root.thinker_config.text_config.clone(),
        precision,
        202,
    )
    .expect("thinker weights");
    let thinker_mib = thinker_w.memory_bytes() as f64 / (1024.0 * 1024.0);
    let mut thinker =
        ThinkerEngine::new(Arc::clone(&dev), Arc::clone(&ops), thinker_w, 64).expect("thinker");
    let mut t_cache = thinker.new_cache(2048).expect("thinker cache");

    // Warmup prefill + AR decode
    let _ = thinker
        .generate_from_embeds(&mut t_cache, &last_audio_embeds, 5, 6, &[], DecodeMode::Ar)
        .expect("thinker warmup");

    let t_ar_iters = 5;
    let t0 = Instant::now();
    for _ in 0..t_ar_iters {
        let _ = thinker
            .generate_from_embeds(&mut t_cache, &last_audio_embeds, 5, 6, &[], DecodeMode::Ar)
            .expect("thinker ar");
    }
    let thinker_chunk_ms = t0.elapsed().as_secs_f64() * 1000.0 / t_ar_iters as f64;

    // Pure AR decode throughput (20 tokens)
    let t0 = Instant::now();
    let mut tok = 42u32;
    for _ in 0..20 {
        tok = thinker.decode_ar_step(&mut t_cache, tok).expect("ar step");
    }
    let ar_tok_s = 20.0 / t0.elapsed().as_secs_f64();
    println!(
        "  [2/4] Thinker (7.9B-A1.3B AR):          {thinker_chunk_ms:.2} ms / 400ms chunk (5 \
         prefill + 6 gen) | {ar_tok_s:.1} tok/s | {thinker_mib:.1} MiB"
    );

    // 3. Talker 28L Backbone + 19L Temporal MTP (2.4B)
    let talker_w = TalkerWeights::synthetic(dev.as_ref(), talker_root.clone(), precision, 303)
        .expect("talker weights");
    let talker_mib = talker_w.memory_bytes() as f64 / (1024.0 * 1024.0);
    let mut talker =
        TalkerEngine::new(Arc::clone(&dev), Arc::clone(&ops), talker_w, 32).expect("talker");
    let mut tk_cache = talker.create_cache(512).expect("talker cache");
    talker
        .prefill_prefix(&[1, 2, 3, 4], &mut tk_cache)
        .expect("talker prefill");
    let greedy = TalkerSamplingConfig::greedy();
    let mut rng = make_talker_rng(7);
    // Warmup 2 frames
    let mut sample_codes = vec![0u32; 16];
    for i in 0..2u32 {
        if let TalkerFrameResult::Codes(c) = talker
            .decode_frame(10 + i, false, false, &greedy, &mut rng, &mut tk_cache)
            .expect("talker warmup")
        {
            sample_codes = c;
        }
    }
    let tk_frames = 10;
    let t0 = Instant::now();
    for i in 0..tk_frames {
        let _ = talker
            .decode_frame(
                20 + i as u32,
                false,
                false,
                &greedy,
                &mut rng,
                &mut tk_cache,
            )
            .expect("talker bench");
    }
    let talker_frame_ms = t0.elapsed().as_secs_f64() * 1000.0 / tk_frames as f64;
    let talker_5f_ms = talker_frame_ms * 5.0;
    println!(
        "  [3/4] Talker + 19L MTP (2.4B):          {talker_frame_ms:.2} ms / 80ms frame \
         ({talker_5f_ms:.2} ms / 5 frames) | {talker_mib:.1} MiB"
    );

    // 4. Code2Wav 12 Hz -> 24 kHz Streaming Vocoder
    let c2w_w = Code2WavWeights::synthetic(dev.as_ref(), talker_root.decoder_config, 404)
        .expect("c2w weights");
    let c2w_mib = c2w_w.memory_bytes() as f64 / (1024.0 * 1024.0);
    let mut c2w = Code2WavDecoder::new(Arc::clone(&dev), Arc::clone(&ops), c2w_w, 4).expect("c2w");
    let mut c2w_state = c2w.create_state().expect("c2w state");
    // Warmup 2 frames
    for _ in 0..2 {
        let _ = c2w
            .decode_step(&sample_codes, 1, &mut c2w_state)
            .expect("c2w warmup");
    }
    let c2w_frames = 10;
    let t0 = Instant::now();
    for _ in 0..c2w_frames {
        let _ = c2w
            .decode_step(&sample_codes, 1, &mut c2w_state)
            .expect("c2w bench");
    }
    let c2w_frame_ms = t0.elapsed().as_secs_f64() * 1000.0 / c2w_frames as f64;
    let c2w_5f_ms = c2w_frame_ms * 5.0;
    println!(
        "  [4/4] Code2Wav (12 Hz -> 24 kHz FP32):  {c2w_frame_ms:.2} ms / 80ms frame \
         ({c2w_5f_ms:.2} ms / 5 frames) | {c2w_mib:.1} MiB"
    );

    let total_mib = aut_mib + thinker_mib + talker_mib + c2w_mib;
    let total_400ms_cycle_ms = aut_ms + thinker_chunk_ms + talker_5f_ms + c2w_5f_ms;
    let rtf = total_400ms_cycle_ms / 400.0;
    let ttfa_ms = aut_ms + thinker_chunk_ms + talker_frame_ms + c2w_frame_ms;
    println!("--------------------------------------------------------------------------------");
    println!(
        "  TOTAL VRAM:      {total_mib:.1} MiB ({:.2} GiB)",
        total_mib / 1024.0
    );
    println!("  FIRST-AUDIO TTFA (AuT + Thinker + 1st Talker/Code2Wav frame): {ttfa_ms:.2} ms");
    println!(
        "  FULL 400ms CYCLE (AuT + Thinker + 5x Talker + 5x Code2Wav):   \
         {total_400ms_cycle_ms:.2} ms (RTF = {rtf:.3}x, {:.1}x real-time)",
        1.0 / rtf
    );
}
