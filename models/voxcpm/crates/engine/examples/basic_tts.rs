//! Minimal example showing how external Rust applications call `voxcpm-rs-core`.
//!
//! Run with:
//! ```bash
//! cargo run --release -p voxcpm-rs-core --example basic_tts
//! ```

use std::io::Write;

use tensa_voxcpm::core::{
    DEFAULT_QUEUE_CAPACITY, InferenceEngine, SynthesisRequest, audio::write_wav_pcm16,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Spawn the pinned Metal worker thread using the recommended 8-bit model shorthand.
    let handle = InferenceEngine::spawn("8bit", DEFAULT_QUEUE_CAPACITY).await?;
    let engine = handle.engine();

    // Build a request with a built-in voice design preset and 1.2x Apple AUNewTimePitch speed.
    let req = SynthesisRequest::builder()
        .text("你好！这是直接通过 voxcpm-rs-core crate 调用的 Apple Silicon 原生 Metal 语音合成。")
        .speed(1.2)
        .preserve_pitch(true)
        .seed(42)
        .build()
        .with_preset("podcast-male")?;

    let (pcm, stats) = engine.synthesize(req).await?;
    write_wav_pcm16("basic_tts_output.wav", &pcm, stats.sample_rate)?;

    writeln!(
        std::io::stderr(),
        "Synthesized {:.2}s of {} Hz audio in {:.2}s (RTF={:.3})",
        stats.audio_duration_secs,
        stats.sample_rate,
        stats.elapsed.as_secs_f64(),
        stats.rtf,
    )?;

    handle.shutdown().await;
    Ok(())
}
