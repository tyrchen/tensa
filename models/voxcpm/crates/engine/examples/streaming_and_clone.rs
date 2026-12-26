//! Streaming TTS + reusable Voice Library (`VoiceStore`) example for `voxcpm-rs-core`.
//!
//! Run with a saved voice name (defaulting to a built-in preset if not provided):
//! ```bash
//! cargo run --release -p voxcpm-rs-core --example streaming_and_clone -- tyr
//! ```

use std::io::Write;

use tensa_voxcpm::core::{
    DEFAULT_QUEUE_CAPACITY, InferenceEngine, StreamEvent, SynthesisRequest, VoiceName, VoiceStore,
    audio::write_wav_pcm16,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let voice_arg = std::env::args().nth(1);
    let handle = InferenceEngine::spawn("8bit", DEFAULT_QUEUE_CAPACITY).await?;
    let engine = handle.engine();
    let sample_rate = engine.sample_rate();

    let mut req = SynthesisRequest::builder()
        .text(
            "你好！这是流式低延迟输出示例，实时接收 48kHz PCM 音频块，同时由 Apple 原生 \
             AUNewTimePitch 保持原音调。",
        )
        .speed(1.2)
        .preserve_pitch(true)
        .seed(42)
        .build();

    if let Some(name) = voice_arg {
        let store = VoiceStore::open(VoiceStore::default_dir())?;
        let parsed = VoiceName::parse(&name)?;
        req = req.with_saved_voice(&store, &parsed)?;
    } else {
        req = req.with_preset("news-anchor")?;
    }

    let mut rx = engine.synthesize_stream(req, 16).await?;
    let mut pcm = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            StreamEvent::Chunk(chunk) => {
                writeln!(
                    std::io::stderr(),
                    "chunk #{:02}: {} samples ({:.0} ms)",
                    chunk.chunk_index,
                    chunk.samples.len(),
                    (chunk.samples.len() as f64 / f64::from(chunk.sample_rate)) * 1000.0
                )?;
                pcm.extend_from_slice(&chunk.samples);
            }
            StreamEvent::Done(stats) => {
                writeln!(
                    std::io::stderr(),
                    "Done | {:.2}s audio | TTFA={}ms | RTF={:.3}",
                    stats.audio_duration_secs,
                    stats.ttfa.as_millis(),
                    stats.rtf,
                )?;
            }
            StreamEvent::Error(err) => return Err(err.into()),
        }
    }

    write_wav_pcm16("streaming_output.wav", &pcm, sample_rate)?;
    handle.shutdown().await;
    Ok(())
}
