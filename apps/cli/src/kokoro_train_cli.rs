//! Pure-Rust GPU `Kokoro-82M-v1.1-zh` two-stage fine-tuning CLI (`tensa kokoro-train`).
//!
//! Runs Stage 1 (`ProsodyPredictor` duration/F0/energy adaptation) + Stage 2 (`Decoder` +
//! `ISTFTNet` Mel/MultiRes-STFT/MPD+MRD LSGAN waveform reconstruction) with zero Python and
//! optionally renders an evaluation JSON manifest after training (and at every checkpoint) for
//! independent `tensa audio-verify` gating.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::print_stdout, clippy::print_stderr)]

use std::path::PathBuf;

#[cfg(any(target_os = "macos", feature = "cuda"))]
use anyhow::Context;
use anyhow::Result;
#[cfg(not(any(target_os = "macos", feature = "cuda")))]
use anyhow::bail;
use clap::Args;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use serde::Deserialize;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa_audio_train::{
    kokoro::{VoicepackBank, load_kokoro_default},
    kokoro_train::{KokoroTrainConfig, pack_kdat_from_wavs_default, run_kokoro_training_default},
    write_wav_24k,
};

/// CLI arguments for `tensa kokoro-train`.
#[derive(Debug, Args)]
pub struct KokoroTrainArgs {
    /// One or more `KDAT001` datasets formatted as `PATH` or `PATH:WEIGHT` (repeatable).
    #[arg(long = "dataset")]
    pub datasets: Vec<String>,

    /// Optional JSON manifest `[{"ids":[...], "wav":"path/to/file.wav"}]` to align & pack into a
    /// `KDAT001` dataset using pure-Rust GPU Mel-DTW + YIN F0 (exits after packing if `--dataset`
    /// is empty).
    #[arg(long)]
    pub pack_json: Option<PathBuf>,

    /// Output `.kdat` path when `--pack-json` is set.
    #[arg(long)]
    pub pack_out: Option<PathBuf>,

    /// Minimum speaker-invariant Mel-DTW cosine similarity to retain an aligned clip
    /// (`0.0..=1.0`).
    #[arg(long, default_value_t = 0.45)]
    pub min_dtw_sim: f32,

    /// Output directory for trained `model_finetuned.safetensors`, checkpoints, and eval samples.
    #[arg(long, default_value = ".")]
    pub out_dir: PathBuf,

    /// Base pretrained `kokoro-v1_1-zh/model.safetensors` (auto-detected if omitted).
    #[arg(long)]
    pub base_model: Option<PathBuf>,

    /// Packed male voicepacks `voices_zm.safetensors` used to select the fixed on-manifold anchor.
    #[arg(long)]
    pub voices: Option<PathBuf>,

    /// Built-in anchor speaker name inside `--voices` whose mid-length style vector stays frozen
    /// throughout training (default `zm_056`).
    #[arg(long, default_value = "zm_056")]
    pub anchor_voice: String,

    /// Optional evaluation sentence JSON (`[{"name","text","ids"}]`) rendered after training.
    #[arg(long)]
    pub eval_json: Option<PathBuf>,

    /// Stage 1 steps (`ProsodyPredictor` duration + F0 + N adaptation).
    #[arg(long, default_value_t = 400)]
    pub s1_steps: usize,

    /// Stage 1 learning rate.
    #[arg(long, default_value_t = 1.5e-4)]
    pub s1_lr: f32,

    /// Stage 2 steps (`Decoder` + `ISTFTNet` Mel/STFT/LSGAN reconstruction).
    #[arg(long, default_value_t = 800)]
    pub s2_steps: usize,

    /// Stage 2 decoder/generator learning rate.
    #[arg(long, default_value_t = 8.0e-5)]
    pub s2_lr: f32,

    /// Stage 2 discriminator learning rate.
    #[arg(long, default_value_t = 1.5e-4)]
    pub disc_lr: f32,

    /// Stage 2 warmup steps before enabling MPD/MRD adversarial loss.
    #[arg(long, default_value_t = 150)]
    pub gan_warmup_steps: usize,

    /// Peak MPD/MRD LSGAN weight in Stage 2 (`0.0` disables GAN for pure Mel+STFT reconstruction).
    #[arg(long, default_value_t = 1.0)]
    pub gan_weight: f32,

    /// Gradient accumulation micro-steps per optimizer step in Stage 2 (effective batch size).
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,

    /// Freeze all 82M convolutional weights in Stage 2 and adapt only the shared 128-dim acoustic
    /// style vector `s_ac` + all 34 `AdaIN` style layers (zero conv overfitting, zero buzz).
    #[arg(long)]
    pub adain_only: bool,

    /// Also fine-tune `generator` stage-0 (`noise_res.0` + `resblocks.0..2`, 800 Hz) conv weights
    /// while keeping stage-1 (4800 Hz) convs frozen to prevent 9.6 kHz aliasing spikes.
    #[arg(long)]
    pub train_gen_stage0: bool,

    /// Also fine-tune ALL `generator` resblock conv weights (off by default to protect harmonic
    /// purity).
    #[arg(long)]
    pub train_gen_convs: bool,

    /// Peak EMA decay applied per Stage 2 optimizer step (`0.0` disables EMA; `0.995` default).
    #[arg(long, default_value_t = 0.995)]
    pub ema_decay: f32,

    /// Logging interval in steps.
    #[arg(long, default_value_t = 25)]
    pub log_every: usize,

    /// Intermediate Stage 2 checkpoint save interval (0 disables intermediate checkpoints).
    #[arg(long, default_value_t = 200)]
    pub save_every: usize,

    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[derive(Debug, Deserialize)]
struct EvalItem {
    name: String,
    ids: Vec<i32>,
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[derive(Debug, Deserialize)]
struct PackItem {
    ids: Vec<i32>,
    wav: PathBuf,
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn default_path(rel: &str) -> Option<PathBuf> {
    let p = dirs::home_dir()?.join(rel);
    p.exists().then_some(p)
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn parse_dataset_spec(s: &str) -> Result<(PathBuf, f32)> {
    if let Some((p, w)) = s.rsplit_once(':')
        && let Ok(wf) = w.parse::<f32>()
    {
        return Ok((PathBuf::from(p), wf));
    }
    Ok((PathBuf::from(s), 1.0))
}

/// Runs pure-Rust GPU two-stage Kokoro fine-tuning (`tensa kokoro-train`).
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn run_kokoro_train_cli(args: KokoroTrainArgs) -> Result<()> {
    let base_model = args
        .base_model
        .or_else(|| default_path(".cache/tensa/models/kokoro-v1_1-zh/model.safetensors"))
        .context("missing Kokoro model.safetensors")?;
    let voices_path = args
        .voices
        .or_else(|| default_path(".cache/tensa/models/kokoro-v1_1-zh/voices_zm.safetensors"))
        .context("missing Kokoro voices_zm.safetensors")?;

    let bank = VoicepackBank::load(&voices_path)?;
    let anchor_idx = bank
        .names
        .iter()
        .position(|n| n == &args.anchor_voice)
        .unwrap_or(0);
    // Use row 80 (~average sentence length) as a rock-solid constant on-manifold style vector
    let fixed_style_256 = bank.style_for(anchor_idx, 82).to_vec();
    eprintln!(
        "[kokoro-train] fixed on-manifold anchor voice={} (idx={anchor_idx})",
        bank.names[anchor_idx]
    );

    // Optional pure-Rust GPU Mel-DTW + YIN F0 dataset packing
    if let Some(pack_json) = &args.pack_json {
        let pack_out = args
            .pack_out
            .as_ref()
            .context("--pack-out is required when --pack-json is provided")?;
        let items: Vec<PackItem> = serde_json::from_str(&std::fs::read_to_string(pack_json)?)?;
        let pairs: Vec<(Vec<i32>, PathBuf)> =
            items.into_iter().map(|it| (it.ids, it.wav)).collect();
        pack_kdat_from_wavs_default(
            &base_model,
            &fixed_style_256,
            &pairs,
            pack_out,
            args.min_dtw_sim,
            &mut |line| println!("{line}"),
        )?;
        if args.datasets.is_empty() {
            return Ok(());
        }
    }

    let mut datasets = Vec::with_capacity(args.datasets.len());
    for spec in &args.datasets {
        datasets.push(parse_dataset_spec(spec)?);
    }

    let cfg = KokoroTrainConfig {
        base_model,
        fixed_style_256: fixed_style_256.clone(),
        datasets,
        out_dir: args.out_dir.clone(),
        s1_steps: args.s1_steps,
        s1_lr: args.s1_lr,
        s2_steps: args.s2_steps,
        s2_lr: args.s2_lr,
        disc_lr: args.disc_lr,
        gan_warmup_steps: args.gan_warmup_steps,
        gan_weight: args.gan_weight,
        grad_accum: args.grad_accum,
        adain_only: args.adain_only,
        train_gen_stage0: args.train_gen_stage0,
        train_gen_convs: args.train_gen_convs,
        ema_decay: args.ema_decay,
        log_every: args.log_every,
        save_every: args.save_every,
        seed: args.seed,
    };

    let final_model = run_kokoro_training_default(&cfg, &mut |line| println!("{line}"))?;

    // Render eval sentences for the final model and every saved Stage 2 checkpoint
    if let Some(eval_path) = &args.eval_json {
        let items: Vec<EvalItem> = serde_json::from_str(&std::fs::read_to_string(eval_path)?)?;
        let mut to_render = vec![("final".to_string(), final_model)];
        let s1_p = args.out_dir.join("kokoro_s1.safetensors");
        if s1_p.exists() && args.s2_steps > 0 {
            to_render.push(("s1".to_string(), s1_p));
        }
        if args.save_every > 0 {
            let mut step = args.save_every;
            while step < args.s2_steps {
                let p = args
                    .out_dir
                    .join(format!("kokoro_s2_step{step:04}.safetensors"));
                if p.exists() {
                    to_render.push((format!("step{step:04}"), p));
                }
                step += args.save_every;
            }
        }
        for (tag, model_p) in to_render {
            let out_s = args.out_dir.join(format!("samples_{tag}"));
            std::fs::create_dir_all(&out_s)?;
            let model = load_kokoro_default(&model_p)?;
            for it in &items {
                let (wav, _) = model.synthesize_tokens(&it.ids, &fixed_style_256, 1.0, Some(0))?;
                write_wav_24k(&out_s.join(format!("{}.wav", it.name)), &wav)?;
            }
            println!(
                "[kokoro-train] rendered {} eval clips -> {}",
                items.len(),
                out_s.display()
            );
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", feature = "cuda")))]
pub fn run_kokoro_train_cli(_args: KokoroTrainArgs) -> Result<()> {
    bail!("kokoro-train CLI requires Apple Metal or CUDA (--features cuda)")
}
