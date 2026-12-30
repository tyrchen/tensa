//! Real-checkpoint stage-by-stage timing profiler for `ACE-Music-V1-Flash`.
//!
//! Run:
//! ```bash
//! ACEMUSIC_MODELS_DIR=... cargo run --release -p tensa-ace-music --example ace_music_bench
//! ```
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::cast_precision_loss
)]

use std::{
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use tensa_ace_music::{
    core::{
        Caption, DurationSecs, ExecutionMode, GenerationRequest, LoopDepth, Lyrics, ModelManifest,
        Seed, WeightPrecision,
    },
    decoder::SpecDecoder,
    dit::{DitConditionProjector, DitModel, DitTowerConfig, TextEncoderConfig},
    lm::{LmState, LoopedQwen35Config, LoopedQwen35Model},
    metal_runtime::{MetalContext, SafetensorsReader},
    pipeline::{GenerationBackend, MetalMusicEngine, PipelineResult, SessionEvent},
};

fn init_bench_trace() {
    if std::env::var("ACE_BENCH_TRACE").as_deref() != Ok("1") {
        return;
    }
    struct BenchSub;
    struct BenchVisitor(String);
    impl tracing::field::Visit for BenchVisitor {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if !self.0.is_empty() {
                self.0.push(' ');
            }
            self.0.push_str(&format!("{}={:?}", field.name(), value));
        }
    }
    impl tracing::Subscriber for BenchSub {
        fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
            *meta.level() <= tracing::Level::INFO
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut v = BenchVisitor(String::new());
            event.record(&mut v);
            eprintln!("[{}] {}", event.metadata().level(), v.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }
    let _ = tracing::subscriber::set_global_default(BenchSub);
}

fn main() -> PipelineResult<()> {
    init_bench_trace();
    let dir = std::env::var_os("ACEMUSIC_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join(
                ".cache/huggingface/hub/models--ACE-Music--ACE-Music-V1-Flash/snapshots/local",
            )
        });
    let duration_s: u16 = std::env::var("ACE_BENCH_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let mode = match std::env::var("ACE_BENCH_MODE").as_deref() {
        Ok("whole") => ExecutionMode::WholeSong,
        _ => ExecutionMode::Streamed,
    };

    println!("=== ACE-Music Benchmark ===");
    println!("dir={}", dir.display());
    println!("duration_s={duration_s} mode={mode:?}");

    let t0 = Instant::now();
    let ctx = Arc::new(MetalContext::new()?);
    let t_ctx = t0.elapsed();
    let manifest = ModelManifest::load(&dir, WeightPrecision::Int4, LoopDepth::Two)?;
    println!(
        "MetalContext: {:.1} ms ({}, NAX={})",
        t_ctx.as_secs_f64() * 1000.0,
        ctx.device_name(),
        ctx.supports_nax()
    );

    // 1. Measure individual model load times
    let t_lm0 = Instant::now();
    {
        let lm_reader = SafetensorsReader::open(&manifest.lm_weights)?;
        let loop_reader = SafetensorsReader::open(&manifest.loop_weights)?;
        let init_reader = match manifest.loop_initial_state.as_deref() {
            Some(p) => Some(SafetensorsReader::open(p)?),
            None => None,
        };
        let cfg = LoopedQwen35Config::flash_2b(manifest.loop_depth);
        let ortho_eps = if manifest.loop_config.injection == "orthoinj" {
            manifest.loop_config.ortho_eps.or(Some(1e-6))
        } else {
            None
        };
        let _lm = LoopedQwen35Model::from_safetensors(
            Arc::clone(&ctx),
            &lm_reader,
            &loop_reader,
            init_reader.as_ref(),
            cfg,
            manifest.resolved_precision,
            ortho_eps,
        )?;
        let _st = LmState::new(&ctx, &cfg)?;
    }
    let t_lm_load = t_lm0.elapsed();

    let t_dit0 = Instant::now();
    {
        let dit_reader = SafetensorsReader::open(&manifest.dit_weights)?;
        let t_cond0 = Instant::now();
        let _cond = DitConditionProjector::from_safetensors(
            Arc::clone(&ctx),
            &dit_reader,
            &TextEncoderConfig::default(),
            WeightPrecision::Int4,
        )?;
        let t_cond = t_cond0.elapsed();
        let t_tower0 = Instant::now();
        let _dit = DitModel::from_safetensors(
            Arc::clone(&ctx),
            &dit_reader,
            DitTowerConfig::flash_2b(),
            WeightPrecision::Bf16,
        )?;
        let t_tower = t_tower0.elapsed();
        println!(
            "  load_dit breakdown: conditioner={:.1} ms, tower={:.1} ms",
            t_cond.as_secs_f64() * 1000.0,
            t_tower.as_secs_f64() * 1000.0
        );
    }
    let t_dit_load = t_dit0.elapsed();

    let t_dec0 = Instant::now();
    {
        let dec_reader = SafetensorsReader::open(&manifest.decoder_weights)?;
        let dc = &manifest.decoder_config;
        let _dec = SpecDecoder::from_safetensors(
            Arc::clone(&ctx),
            &dec_reader,
            dc.fft_size,
            dc.hop_size,
            dc.chunk_frames,
            dc.chunk_overlap,
        )?;
    }
    let t_dec_load = t_dec0.elapsed();

    println!(
        "LOAD BREAKDOWN: lm={:.1} ms | dit={:.1} ms | decoder={:.1} ms | sum={:.1} ms",
        t_lm_load.as_secs_f64() * 1000.0,
        t_dit_load.as_secs_f64() * 1000.0,
        t_dec_load.as_secs_f64() * 1000.0,
        (t_lm_load + t_dit_load + t_dec_load).as_secs_f64() * 1000.0
    );

    // 2. Load full engine and profile end-to-end generation phases
    let t_eng0 = Instant::now();
    let engine = MetalMusicEngine::load(ctx, manifest, false)?;
    println!(
        "MetalMusicEngine::load: {:.1} ms",
        t_eng0.elapsed().as_secs_f64() * 1000.0
    );

    let req = GenerationRequest::builder()
        .caption(Caption::new(
            "Warm analog synthpop track with crisp drums and bright arpeggios",
        )?)
        .lyrics(Lyrics::new("[Instrumental]")?)
        .duration(Some(DurationSecs::new(duration_s)?))
        .mode(mode)
        .seed(Some(Seed(42)))
        .build();

    let cancel = AtomicBool::new(false);
    let gen_start = Instant::now();
    let mut last_phase = String::from("start");
    let mut last_t = gen_start;
    let mut phase_totals = std::collections::BTreeMap::<String, f64>::new();

    let out = engine.generate("bench-001", &req, &cancel, &mut |ev| {
        let now = Instant::now();
        let dt_ms = now.duration_since(last_t).as_secs_f64() * 1000.0;
        match ev {
            SessionEvent::StageChanged { stage } => {
                *phase_totals.entry(last_phase.clone()).or_default() += dt_ms;
                last_phase = format!("stage:{stage}");
                last_t = now;
            }
            SessionEvent::Progress { phase, detail, .. } => {
                if phase != last_phase {
                    *phase_totals.entry(last_phase.clone()).or_default() += dt_ms;
                    last_phase = phase;
                    last_t = now;
                } else {
                    let _ = detail;
                }
            }
            _ => {}
        }
    })?;
    let total_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
    *phase_totals.entry(last_phase).or_default() += last_t.elapsed().as_secs_f64() * 1000.0;

    let audio_s = out.mastered_pcm.left.len() as f64 / 48_000.0;
    let rtf = audio_s / (total_ms / 1000.0);
    let rms_l: f64 = (out
        .mastered_pcm
        .left
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / out.mastered_pcm.left.len().max(1) as f64)
        .sqrt();
    println!(
        "GEN TOTAL: {:.1} ms (ttfa={} ms, tokens={}, audio={:.2}s, speed={:.2}x RT, rms_l={:.4})",
        total_ms,
        out.ttfa_ms,
        out.music_tokens.len(),
        audio_s,
        rtf,
        rms_l
    );
    for (k, v) in &phase_totals {
        println!(
            "  phase {:18}: {:8.1} ms ({:5.1}%)",
            k,
            v,
            v * 100.0 / total_ms
        );
    }
    Ok(())
}
