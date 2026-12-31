//! End-to-end real-checkpoint MovieRoll GPU inference & benchmark CLI (`clade:RFC-170`,
//! `clade:DES-578`, `clade:PLAN-143`).
//!
//! Works natively on Apple Silicon Metal (default) and NVIDIA CUDA (`--features cuda`).
//!
//! Example:
//! ```bash
//! cargo run --release -p tensa-movieroll --example movieroll_infer -- \
//!   --model-dir /content/ckpts/distilled/t2v-int8 \
//!   --shared-root /content/ckpts \
//!   --prompt "A cinematic drone shot glides over misty mountain peaks at sunrise." \
//!   --width 864 --height 480 --frames 33 --out /tmp/movieroll.mp4
//! ```
#![allow(clippy::print_stdout, clippy::print_stderr, clippy::disallowed_methods)]

#[cfg(not(any(target_os = "macos", feature = "cuda")))]
fn main() {
    eprintln!("movieroll_infer requires Apple Silicon Metal (macOS) or `--features cuda`");
    std::process::exit(1);
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{path::PathBuf, sync::Arc, time::Instant};

    use tensa_core::Backend;
    use tensa_movieroll::{
        AttentionPolicy, DEFAULT_PROMPT_CACHE_CAPACITY, DEFAULT_QWEN_HIDDEN_STATE_SKIP,
        DeviceMemorySnapshot, DualTextEncoder, EventPrompt, GpuMovieRollDit,
        GpuStreamingCausalVae3d, LazyByT5GlyphEncoder, MovieRollArchConfig, MovieRollDitEngine,
        MovieRollGpu, MovieRollModelRegistry, MovieRollPipeline, MovieRollRequest, MuxMode,
        Qwen25VlTextEncoder, StreamingMp4Muxer, TaskMode, VramTier, VramTierPlanner,
        gpu::ActiveBackend,
    };

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut shared_root: Option<PathBuf> = None;
    let mut events: Vec<String> = Vec::new();
    let mut width: usize = 864;
    let mut height: usize = 480;
    let mut num_frames: usize = 33;
    let mut fps: f32 = 24.0;
    let mut seed: u64 = 42;
    let mut out_path = PathBuf::from("movieroll_out.mp4");
    let mut stream_fmp4 = false;
    let mut attention_mode = "dense".to_owned();
    let mut sparge_topk: f32 = 0.25;
    let mut dense_transition: Option<usize> = None;
    let mut steps_override: Option<usize> = None;
    let mut async_vae = true;

    let mut i = 0;
    while i < args.len() {
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match args[i].as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model-dir")?)),
            "--shared-root" => {
                shared_root = Some(PathBuf::from(next_val(&mut i, "--shared-root")?));
            }
            "--prompt" | "--event" => events.push(next_val(&mut i, "--prompt")?),
            "--width" => width = next_val(&mut i, "--width")?.parse()?,
            "--height" => height = next_val(&mut i, "--height")?.parse()?,
            "--frames" => num_frames = next_val(&mut i, "--frames")?.parse()?,
            "--fps" => fps = next_val(&mut i, "--fps")?.parse()?,
            "--seed" => seed = next_val(&mut i, "--seed")?.parse()?,
            "--out" => out_path = PathBuf::from(next_val(&mut i, "--out")?),
            "--stream-fmp4" => stream_fmp4 = true,
            "--attention" => attention_mode = next_val(&mut i, "--attention")?,
            "--sparge-topk" => sparge_topk = next_val(&mut i, "--sparge-topk")?.parse()?,
            "--dense-transition" => {
                dense_transition = Some(next_val(&mut i, "--dense-transition")?.parse()?);
            }
            "--steps" => steps_override = Some(next_val(&mut i, "--steps")?.parse()?),
            "--no-async-vae" => async_vae = false,
            other => return Err(format!("unknown argument `{other}`").into()),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or("missing required --model-dir")?;
    if events.is_empty() {
        events.push(
            "A cinematic wide tracking shot of a red fox running across sunlit snow.".to_owned(),
        );
    }

    let t0 = Instant::now();
    let mut reg = MovieRollModelRegistry::new(model_dir);
    if let Some(root) = shared_root {
        reg = reg.with_shared_root(root);
    }
    let paths = reg.discover()?;
    let cfg_raw = std::fs::read_to_string(&paths.config_path)?;
    let arch: MovieRollArchConfig = serde_json::from_str(&cfg_raw)?;
    arch.validate()?;

    let backend = Arc::new(ActiveBackend::open()?);
    let total_bytes = backend.recommended_max_working_set_bytes();
    let alloc_before = backend.current_allocated_bytes() as u64;
    let snapshot = DeviceMemorySnapshot {
        total_bytes,
        available_bytes: total_bytes.saturating_sub(alloc_before),
        unified_memory: cfg!(target_os = "macos"),
    };
    let vram_plan = VramTierPlanner::plan(
        snapshot,
        VramTier::Auto,
        paths.metadata.quant_format,
        paths.config.sampling_mode,
        arch.mm_double_blocks_depth,
        stream_fmp4,
    )?;

    println!(
        "@@colt-metric {}",
        serde_json::json!({
            "stage": "load",
            "device": backend.device_name(),
            "quant": format!("{:?}", paths.metadata.quant_format),
            "resident_blocks": vram_plan.resident_blocks,
            "total_vram_gib": ((total_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0,
        })
    );

    let gpu = Arc::new(MovieRollGpu::from_shared(Arc::clone(&backend))?);
    let dit = Arc::new(GpuMovieRollDit::from_safetensors_file(
        Arc::clone(&gpu),
        &paths.dit_weights_path,
        arch,
        paths.config.full_history_block_num,
        vram_plan.resident_blocks,
    )?);
    let qwen = Qwen25VlTextEncoder::open(
        Arc::clone(&gpu),
        &paths.text_encoder_dir,
        DEFAULT_QWEN_HIDDEN_STATE_SKIP,
        !vram_plan.stage_text_encoder_release,
    )?;
    let byt5 = match paths.byt5_dir.as_deref() {
        Some(dir) => Some(LazyByT5GlyphEncoder::new(
            Arc::clone(&gpu),
            dir,
            paths.config.byt5_max_length,
        )?),
        None => None,
    };
    let text = Arc::new(DualTextEncoder::new(
        qwen,
        byt5,
        DEFAULT_PROMPT_CACHE_CAPACITY,
    ));
    // On full-residency GPUs (CUDA >= 36 GiB or Apple Silicon unified >= 32 GiB), bind the 3D
    // Causal VAE onto its own dedicated CUDA stream / Metal command queue so VAE decoding overlaps
    // concurrently with the next round's DiT denoising (`clade:DES-592` Round 3).
    #[cfg(feature = "cuda")]
    let vae_gpu = if async_vae
        && vram_plan.resident_blocks == dit.num_blocks()
        && total_bytes >= 36 * 1024 * 1024 * 1024
    {
        let vae_backend = Arc::new(ActiveBackend::open()?);
        Arc::new(MovieRollGpu::from_shared(vae_backend)?)
    } else {
        Arc::clone(&gpu)
    };
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let vae_gpu = if async_vae
        && vram_plan.resident_blocks == dit.num_blocks()
        && total_bytes >= 32 * 1024 * 1024 * 1024
    {
        let vae_backend = Arc::new(ActiveBackend::new()?);
        Arc::new(MovieRollGpu::from_shared(vae_backend)?)
    } else {
        Arc::clone(&gpu)
    };
    #[cfg(not(any(feature = "cuda", target_os = "macos")))]
    let vae_gpu = Arc::clone(&gpu);
    let vae = Arc::new(GpuStreamingCausalVae3d::load(vae_gpu, &paths.vae_dir)?);

    let load_ms = t0.elapsed().as_millis();
    let alloc_loaded = backend.current_allocated_bytes() as u64;
    let dit_vram = dit.resident_vram_bytes() as u64;
    println!(
        "@@colt-metric {}",
        serde_json::json!({
            "stage": "loaded",
            "load_ms": load_ms,
            "allocated_mib": alloc_loaded / (1024 * 1024),
            "dit_mib": dit_vram / (1024 * 1024),
        })
    );

    let mut mr_cfg = paths.config;
    if let Some(steps) = steps_override {
        mr_cfg.window_size = steps;
        if steps == 4 {
            mr_cfg.denoising_step_list = Some(vec![1000, 750, 500, 250]);
        } else if steps == 5 {
            mr_cfg.denoising_step_list = Some(vec![1000, 800, 600, 400, 200]);
        } else if let Some(step_sz) = 1000usize.checked_div(steps) {
            mr_cfg.denoising_step_list = Some((0..steps).map(|k| 1000 - k * step_sz).collect());
        }
    }
    let attn_policy = match attention_mode.as_str() {
        "dense" => AttentionPolicy::Dense,
        "sage" => AttentionPolicy::ProtectedBlockSparse {
            topk_ratio: 1.0,
            dense_transition_windows: 0,
        },
        "sparge" => AttentionPolicy::ProtectedBlockSparse {
            topk_ratio: sparge_topk.clamp(0.05, 1.0),
            dense_transition_windows: dense_transition.unwrap_or(1),
        },
        other => {
            return Err(
                format!("unknown --attention `{other}` (expected dense|sage|sparge)").into(),
            );
        }
    };
    let pipeline =
        MovieRollPipeline::from_engine(mr_cfg, paths.metadata.quant_format, dit, text, vae)
            .with_attention_policy(attn_policy)
            .with_async_vae(async_vae);
    let ev_prompts: Vec<EventPrompt> = events
        .into_iter()
        .map(EventPrompt::new)
        .collect::<Result<_, _>>()?;
    let req = MovieRollRequest::new(
        ev_prompts,
        TaskMode::T2v,
        width,
        height,
        num_frames,
        fps,
        seed,
    )
    .with_stream_playback(stream_fmp4);

    let mux_mode = if stream_fmp4 {
        MuxMode::FragmentedMp4
    } else {
        MuxMode::FastStartMp4
    };
    let mut muxer = StreamingMp4Muxer::start(&out_path, width, height, fps, mux_mode)?;
    let t_gen = Instant::now();
    let mut last_round_t = t_gen;
    let mut first_chunk_ms: Option<u128> = None;

    let stats = pipeline.generate(
        &req,
        None,
        snapshot,
        VramTier::Auto,
        None,
        |chunk| {
            if first_chunk_ms.is_none() {
                first_chunk_ms = Some(t_gen.elapsed().as_millis());
            }
            muxer.push_frames_owned(chunk.frames)
        },
        |prog| {
            let now = Instant::now();
            let round_ms = now.duration_since(last_round_t).as_millis();
            last_round_t = now;
            println!(
                "@@colt-metric {}",
                serde_json::json!({
                    "stage": prog.stage,
                    "round": prog.round,
                    "total_rounds": prog.total_rounds,
                    "frames": prog.frames_emitted,
                    "progress": prog.fraction,
                    "round_ms": round_ms,
                    "dit_ms": prog.dit_ms,
                    "kv_ms": prog.kv_ms,
                    "vae_ms": prog.vae_ms,
                    "mux_ms": prog.chunk_cb_ms,
                    "elapsed_ms": now.duration_since(t_gen).as_millis(),
                })
            );
        },
    )?;
    let written = muxer.finish()?;
    let peak_mib = backend.current_allocated_bytes() / (1024 * 1024);
    println!(
        "@@colt-metric {}",
        serde_json::json!({
            "stage": "done",
            "out": out_path.display().to_string(),
            "frames": written,
            "chunks": stats.chunks_emitted,
            "ttfv_ms": first_chunk_ms.unwrap_or(0),
            "text_ms": stats.text_encode_ms,
            "rollout_ms": stats.rollout_ms,
            "total_ms": stats.total_ms,
            "vram_mib": peak_mib,
        })
    );
    Ok(())
}
