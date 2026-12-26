//! Local VoxCPM2 throughput & parity benchmark example.
//!
//! Run with:
//! ```bash
//! cargo run --release -p voxcpm-rs-core --example bench_voxcpm
//! ```
#![allow(clippy::print_stderr)]

use std::time::Instant;

use tensa_voxcpm::core::{SynthesisRequest, VoxCpm2Model};

const PROMPT_TTS: &str =
    "Native CUDA Tensor Cores and unified on-demand memory make multimodal inference effortless.";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t_load = Instant::now();
    let model = VoxCpm2Model::from_pretrained("mlx-community/VoxCPM2-8bit")?;
    eprintln!(
        "Loaded VoxCPM2-8bit in {:.2}s (resident {:.2} GiB)",
        t_load.elapsed().as_secs_f64(),
        (model.residency_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
    );

    // Warmup
    let warm_req = SynthesisRequest::builder()
        .text("Warmup utterance.")
        .seed(42)
        .build();
    let (_, warm_stats) = model.synthesize(&warm_req)?;
    eprintln!(
        "Warmup: {:.2}s audio in {:.3}s ({:.2}x RT, {} patches)",
        warm_stats.audio_duration_secs,
        warm_stats.elapsed.as_secs_f64(),
        warm_stats.audio_duration_secs / warm_stats.elapsed.as_secs_f64(),
        warm_stats.audio_patches,
    );

    // 3 timed runs on exact shootout prompt with deterministic seed
    for run in 1..=3 {
        let req = SynthesisRequest::builder()
            .text(PROMPT_TTS)
            .seed(42)
            .build();
        let (pcm, stats) = model.synthesize(&req)?;
        let rms = (pcm
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            / (pcm.len().max(1) as f64))
            .sqrt();
        let rt = stats.audio_duration_secs / stats.elapsed.as_secs_f64();
        let ms_per_patch =
            stats.elapsed.as_secs_f64() * 1000.0 / (stats.audio_patches.max(1) as f64);
        eprintln!(
            "Run {run}: {:.2}s audio in {:.3}s => {:.2}x RT ({:.2} ms/patch, {} patches, \
             rms={:.5})",
            stats.audio_duration_secs,
            stats.elapsed.as_secs_f64(),
            rt,
            ms_per_patch,
            stats.audio_patches,
            rms,
        );
    }

    Ok(())
}
