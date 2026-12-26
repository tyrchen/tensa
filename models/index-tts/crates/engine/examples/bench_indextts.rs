//! Local IndexTTS-2.5 per-stage throughput & parity benchmark example.
//!
//! Run with:
//! ```bash
//! cargo run --release -p index-tts-rs-core --example bench_indextts
//! ```
#![allow(clippy::print_stderr)]

use std::time::Instant;

use tensa_index_tts::core::{
    CfmParams, EngineConfig, IndexTtsEngine, Language, SamplingParams, SpeakerSource,
    SynthesisRequest, SynthesisText, VoiceId,
};

const PROMPT_TTS: &str =
    "Native CUDA Tensor Cores and unified on-demand memory make multimodal inference effortless.";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t_load = Instant::now();
    let engine = IndexTtsEngine::start(EngineConfig::builder().build())?;
    let tele = engine.telemetry();
    eprintln!(
        "Loaded IndexTTS-2.5 in {:.2}s (active {:.2} GiB)",
        t_load.elapsed().as_secs_f64(),
        (tele.active_memory_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
    );

    let voices = engine.voice_store().list()?;
    let voice_name = voices
        .iter()
        .find(|v| v.voice_id == "demo_voice")
        .or_else(|| voices.first())
        .map(|v| v.voice_id.clone())
        .ok_or("no saved .itts_voice found in default voice store")?;
    eprintln!("Using saved voice: {voice_name}");

    let make_req = |text: &str| -> Result<SynthesisRequest, Box<dyn std::error::Error>> {
        let mut sampling = SamplingParams::default();
        sampling.greedy = true;
        sampling.seed = Some(42);
        Ok(SynthesisRequest::builder()
            .text(SynthesisText::new(text)?)
            .speaker(SpeakerSource::VoiceId(VoiceId::new(voice_name.clone())?))
            .language(Language::En)
            .sampling(sampling)
            .cfm(CfmParams::builder().build())
            .build())
    };

    // Warmup
    let warm = engine.synthesize(make_req("Warmup utterance.")?).await?;
    eprintln!(
        "Warmup: {:.2}s audio in {:.3}s ({:.2}x RT) [gpt={:.0}ms cfm={:.0}ms bigvgan={:.0}ms]",
        warm.duration_secs,
        warm.timings.total_ms / 1000.0,
        f64::from(warm.duration_secs) / (warm.timings.total_ms / 1000.0),
        warm.timings.gpt_ms,
        warm.timings.cfm_ms,
        warm.timings.bigvgan_ms,
    );

    // 3 timed deterministic runs
    for run in 1..=3 {
        let res = engine.synthesize(make_req(PROMPT_TTS)?).await?;
        let pcm = &res.pcm_i16;
        let rms = (pcm
            .iter()
            .map(|&s| {
                let v = f64::from(s) / 32768.0;
                v * v
            })
            .sum::<f64>()
            / (pcm.len().max(1) as f64))
            .sqrt();
        let dur_s = f64::from(res.duration_secs);
        let wall_s = res.timings.total_ms / 1000.0;
        let rtf = dur_s / wall_s;
        eprintln!(
            "Run {run}: {:.2}s audio in {:.3}s => {:.2}x RT | gpt={:.1}ms codec={:.1}ms \
             reg={:.1}ms cfm={:.1}ms bigvgan={:.1}ms (samples={}, rms={:.5})",
            dur_s,
            wall_s,
            rtf,
            res.timings.gpt_ms,
            res.timings.codec_ms,
            res.timings.regulator_ms,
            res.timings.cfm_ms,
            res.timings.bigvgan_ms,
            pcm.len(),
            rms,
        );
    }

    let tele_after = engine.telemetry();
    eprintln!(
        "After runs: active {:.2} GiB, peak {:.2} GiB",
        (tele_after.active_memory_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        (tele_after.peak_memory_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
    );
    let _ = engine.stop();
    Ok(())
}
