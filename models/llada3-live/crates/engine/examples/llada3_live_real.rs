//! Real-checkpoint end-to-end validation and Metal profiler for `inclusionAI/LLaDA3.0-Live`.
//!
//! Usage:
//!   cargo run --release -p tensa-llada3-live --example llada3_live_real -- \
//!     --model /path/to/LLaDA3.0-Live \
//!     [--input-wav /path/to/prompt_16k.wav] \
//!     [--output-wav /tmp/llada3_reply.wav] \
//!     [--precision mixed|q4|bf16] \
//!     [--mode ar|self-spec] \
//!     [--tail-chunks 12]
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::print_stdout
)]

use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, DecodeMode, DuplexTurnEvent, FullDuplexConfig, Llada3LiveBundle,
    OUTPUT_SAMPLE_RATE, TalkerSamplingConfig, WeightPrecision,
};

fn parse_args() -> (
    PathBuf,
    Option<PathBuf>,
    PathBuf,
    WeightPrecision,
    DecodeMode,
    usize,
) {
    let mut args = env::args().skip(1);
    let mut model = None;
    let mut input_wav = None;
    let mut output_wav = PathBuf::from("/tmp/llada3_live_out.wav");
    let mut precision = WeightPrecision::MixedQ4Q8;
    let mut mode = DecodeMode::Ar;
    let mut tail_chunks = 12usize;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = args.next().map(PathBuf::from),
            "--input-wav" => input_wav = args.next().map(PathBuf::from),
            "--output-wav" => {
                if let Some(p) = args.next() {
                    output_wav = PathBuf::from(p);
                }
            }
            "--precision" => {
                if let Some(v) = args.next() {
                    precision = match v.as_str() {
                        "bf16" => WeightPrecision::Bf16,
                        "q4" | "fullq4" => WeightPrecision::FullQ4,
                        _ => WeightPrecision::MixedQ4Q8,
                    };
                }
            }
            "--mode" => {
                if let Some(v) = args.next() {
                    mode = match v.as_str() {
                        "self-spec" | "selfspec" | "spec" => DecodeMode::SelfSpec,
                        _ => DecodeMode::Ar,
                    };
                }
            }
            "--tail-chunks" => {
                if let Some(v) = args.next() {
                    tail_chunks = v.parse().unwrap_or(12);
                }
            }
            _ => {}
        }
    }

    let model = model.expect("pass --model <path-to-LLaDA3.0-Live>");
    (model, input_wav, output_wav, precision, mode, tail_chunks)
}

fn read_wav_mono_16k(path: &Path) -> Vec<f32> {
    let raw = fs::read(path).expect("read input wav");
    assert!(raw.len() >= 44 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE");
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut sample_rate = 16_000u32;
    let mut bits_per_sample = 16u16;
    let mut audio_format = 1u16;
    let mut data_slice: &[u8] = &[];
    while pos + 8 <= raw.len() {
        let id = &raw[pos..pos + 4];
        let size = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = (body_start + size).min(raw.len());
        if id == b"fmt " && body_end - body_start >= 16 {
            audio_format = u16::from_le_bytes(raw[body_start..body_start + 2].try_into().unwrap());
            channels = u16::from_le_bytes(raw[body_start + 2..body_start + 4].try_into().unwrap());
            sample_rate =
                u32::from_le_bytes(raw[body_start + 4..body_start + 8].try_into().unwrap());
            bits_per_sample =
                u16::from_le_bytes(raw[body_start + 14..body_start + 16].try_into().unwrap());
        } else if id == b"data" {
            data_slice = &raw[body_start..body_end];
        }
        pos = body_end + (size & 1);
    }

    let ch = channels.max(1) as usize;
    let mut mono = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frames = data_slice.len() / (2 * ch);
            mono.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([data_slice[off], data_slice[off + 1]]);
                    acc += s as f32 / 32768.0;
                }
                mono.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            let frames = data_slice.len() / (4 * ch);
            mono.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    let s = f32::from_le_bytes(data_slice[off..off + 4].try_into().unwrap());
                    acc += s;
                }
                mono.push(acc / ch as f32);
            }
        }
        _ => panic!("unsupported wav format={audio_format} bits={bits_per_sample}"),
    }

    if sample_rate == 16_000 {
        return mono;
    }
    // Linear resample to 16 kHz
    let out_len = ((mono.len() as f64) * 16_000.0 / (sample_rate as f64)).round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    let ratio = (sample_rate as f64) / 16_000.0;
    for i in 0..out_len {
        let src = (i as f64) * ratio;
        let idx = src.floor() as usize;
        let frac = (src - idx as f64) as f32;
        let a = mono.get(idx).copied().unwrap_or(0.0);
        let b = mono.get(idx + 1).copied().unwrap_or(a);
        resampled.push(a + (b - a) * frac);
    }
    resampled
}

fn write_wav_mono_16(path: &Path, samples: &[f32], sample_rate: u32) {
    let data_bytes = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, buf).expect("write output wav");
}

fn main() {
    let (model_dir, input_wav, output_wav, precision, mode, tail_chunks) = parse_args();

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
    #[cfg(all(feature = "cuda", not(any(target_os = "macos", target_os = "ios"))))]
    let dev = Arc::new(tensa_cuda::CudaContext::new(0).expect("CudaContext"));

    println!(
        "Loading LLaDA3.0-Live from {} (precision={precision:?}, mode={mode:?})...",
        model_dir.display()
    );
    let t_load = Instant::now();
    let bundle =
        Llada3LiveBundle::load_from_dir(dev, &model_dir, precision).expect("load_from_dir");
    println!(
        "Loaded in {:.2}s | VRAM footprint: {:.2} GiB | tokenizer: {}",
        t_load.elapsed().as_secs_f64(),
        bundle.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        bundle.thinker_tokenizer().is_some(),
    );

    let mut cfg = FullDuplexConfig::default();
    cfg.decode_mode = mode;
    cfg.sampling = TalkerSamplingConfig::default();
    let t_sess = Instant::now();
    let mut session = bundle.create_session(cfg).expect("create_session");
    println!(
        "Session ready (with system prompt + Talker prefix prefill) in {:.1} ms",
        t_sess.elapsed().as_secs_f64() * 1000.0
    );

    let mut input_pcm = if let Some(wav) = input_wav {
        let p = read_wav_mono_16k(&wav);
        println!(
            "Input WAV: {} ({} samples = {:.2}s @ 16kHz)",
            wav.display(),
            p.len(),
            p.len() as f64 / 16000.0
        );
        p
    } else {
        vec![0.0_f32; DUPLEX_CHUNK_SAMPLES * 2]
    };
    // Pad trailing silence chunks so Thinker can finish speaking its response
    let rem = input_pcm.len() % DUPLEX_CHUNK_SAMPLES;
    if rem != 0 {
        input_pcm.resize(input_pcm.len() + (DUPLEX_CHUNK_SAMPLES - rem), 0.0);
    }
    input_pcm.resize(input_pcm.len() + tail_chunks * DUPLEX_CHUNK_SAMPLES, 0.0);

    let mut all_out_pcm: Vec<f32> = Vec::new();
    let mut full_text = String::new();
    let mut sum_aut = 0.0;
    let mut sum_thinker = 0.0;
    let mut sum_talker = 0.0;
    let mut sum_c2w = 0.0;
    let mut sum_cycle = 0.0;
    let mut active_chunks = 0usize;
    let mut speaking_chunks = 0usize;

    for (ci, chunk) in input_pcm
        .as_chunks::<DUPLEX_CHUNK_SAMPLES>()
        .0
        .iter()
        .enumerate()
    {
        let t_chunk_start = Instant::now();
        let mut first_audio_ms: Option<f64> = None;
        let mut chunk_text = String::new();
        let mut chunk_state = String::new();
        session
            .step_audio_chunk_400ms_stream(chunk, |ev| match ev {
                DuplexTurnEvent::StateChanged { from, to } => {
                    chunk_state = format!("{from:?}->{to:?}");
                }
                DuplexTurnEvent::TextDelta { spoken_text, .. } => {
                    chunk_text.push_str(&spoken_text);
                    full_text.push_str(&spoken_text);
                }
                DuplexTurnEvent::AudioFrame { pcm_24k, .. } => {
                    if first_audio_ms.is_none() {
                        first_audio_ms = Some(t_chunk_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    all_out_pcm.extend_from_slice(&pcm_24k);
                }
                DuplexTurnEvent::DelegationCall { payload } => {
                    println!("  [chunk {ci:02}] DELEGATION: {payload}");
                }
                DuplexTurnEvent::BargeInCancelled {
                    cancelled_epoch,
                    new_epoch,
                } => {
                    println!("  [chunk {ci:02}] BARGE-IN: {cancelled_epoch} -> {new_epoch}");
                }
                DuplexTurnEvent::Telemetry(t) => {
                    active_chunks += 1;
                    sum_aut += t.aut_ms;
                    sum_thinker += t.thinker_ms;
                    sum_talker += t.talker_ms;
                    sum_c2w += t.code2wav_ms;
                    sum_cycle += t.cycle_ms;
                    if t.frames_emitted > 0 {
                        speaking_chunks += 1;
                    }
                    let ttfa_str = first_audio_ms
                        .map_or_else(|| "    - ".to_owned(), |ms| format!("{ms:5.1}ms"));
                    println!(
                        "  [chunk {ci:02}] state={:<20} frames={} | AuT={:5.2}ms Thinker={:6.2}ms \
                         Talker={:5.2}ms C2W={:5.2}ms | TTFA={ttfa_str} Total={:6.2}ms \
                         (RTF={:.3}) | text={:?}",
                        if chunk_state.is_empty() {
                            "-".to_owned()
                        } else {
                            chunk_state.clone()
                        },
                        t.frames_emitted,
                        t.aut_ms,
                        t.thinker_ms,
                        t.talker_ms,
                        t.code2wav_ms,
                        t.cycle_ms,
                        t.rtf,
                        chunk_text
                    );
                }
                _ => {}
            })
            .expect("step chunk");
    }

    println!("\n=== SUMMARY ({active_chunks} chunks, {speaking_chunks} speaking) ===");
    if active_chunks > 0 {
        let n = active_chunks as f64;
        println!(
            "Avg per 400ms chunk: AuT={:.2}ms | Thinker={:.2}ms | Talker={:.2}ms | C2W={:.2}ms | \
             Total={:.2}ms (RTF={:.3})",
            sum_aut / n,
            sum_thinker / n,
            sum_talker / n,
            sum_c2w / n,
            sum_cycle / n,
            (sum_cycle / n) / 400.0
        );
    }
    println!("Full spoken text: {full_text}");
    if !all_out_pcm.is_empty() {
        let rms =
            (all_out_pcm.iter().map(|v| v * v).sum::<f32>() / all_out_pcm.len() as f32).sqrt();
        let peak = all_out_pcm.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        write_wav_mono_16(&output_wav, &all_out_pcm, OUTPUT_SAMPLE_RATE as u32);
        println!(
            "Saved {} ({:.2}s @ {}Hz, rms={:.4}, peak={:.4})",
            output_wav.display(),
            all_out_pcm.len() as f64 / OUTPUT_SAMPLE_RATE as f64,
            OUTPUT_SAMPLE_RATE,
            rms,
            peak
        );
    } else {
        println!("No output audio frames emitted.");
    }
}
