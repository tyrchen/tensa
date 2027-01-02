//! CLI argument definitions, validation, and subcommand dispatch for `tensa-f5-tts`.

mod infer;
mod io;
mod train;

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use tensa_audio_train::{AudioTrainError, Result};

pub(crate) fn invalid_arg(msg: impl Into<String>) -> AudioTrainError {
    AudioTrainError::InvalidArg(msg.into())
}

pub(crate) fn ensure(cond: bool, msg: impl Into<String>) -> Result<()> {
    if cond { Ok(()) } else { Err(invalid_arg(msg)) }
}

fn check_nonzero(name: &str, v: usize) -> Result<()> {
    ensure(v > 0, format!("{name} must be >= 1"))
}

fn check_pos(name: &str, v: f32) -> Result<()> {
    ensure(
        v.is_finite() && v > 0.0,
        format!("{name} must be finite and > 0.0, got {v}"),
    )
}

fn check_nonneg(name: &str, v: f32) -> Result<()> {
    ensure(
        v.is_finite() && v >= 0.0,
        format!("{name} must be finite and >= 0.0, got {v}"),
    )
}

fn parse_nonzero_usize(s: &str) -> std::result::Result<usize, String> {
    let v: usize = s
        .parse()
        .map_err(|e| format!("invalid positive integer {s:?}: {e}"))?;
    if v == 0 {
        return Err("value must be >= 1".to_owned());
    }
    Ok(v)
}

#[derive(Debug, Parser)]
#[command(
    name = "tensa-f5-tts",
    about = "Pure-Rust GPU F5-TTS v1 inference and LoRA fine-tuning"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

impl Cli {
    pub(crate) fn run(self) -> Result<()> {
        match self.cmd {
            Command::SmokeTest { bench_seq } => infer::run_smoke_test(bench_seq),
            Command::PackLance(args) => io::run_pack_lance(&args),
            Command::Infer(args) => infer::run_infer(*args),
            Command::TrainLora(args) => train::run_train_lora(*args),
            Command::DistillLora(args) => train::run_distill_lora(*args),
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Runs a fast end-to-end GPU smoke test verifying LoRA gradient flow, frozen base weights,
    /// save/load round-trip, and ODE sampling. Pass `--bench-seq <N>` to profile a full 335M
    /// F5-TTS v1 Base step across every sub-stage.
    SmokeTest {
        /// Optional sequence length to profile full 335M F5-TTS v1 Base per-stage latency.
        #[arg(long, value_parser = parse_nonzero_usize)]
        bench_seq: Option<usize>,
    },

    /// Packs one or more JSON/JSONL audio-text manifests (`[{"name"/"id","text","wav"}]`) into a
    /// canonical 24 kHz `LanceAudioDataset`.
    PackLance(PackLanceArgs),

    /// Synthesizes 24 kHz audio using pretrained F5-TTS v1 Base (zero-shot or + LoRA adapter).
    Infer(Box<InferArgs>),

    /// Fine-tunes LoRA adapters on a Lance multimodal audio dataset using pure-Rust GPU OT-CFM.
    TrainLora(Box<TrainLoraArgs>),

    /// Distills a CFG-baked few-step student LoRA (`student_steps` steps at `cfg=0.0`, `B=1`) from
    /// a frozen BF16 teacher (`base + optional --teacher-lora`) over a Lance multimodal audio
    /// dataset using multi-substep CFG trajectory matching.
    DistillLora(Box<DistillLoraArgs>),
}

#[derive(Debug, Args)]
pub(crate) struct ModelPaths {
    /// Path to `F5TTS_v1_Base/model_1250000.safetensors`.
    #[arg(long)]
    pub(crate) model: PathBuf,
    /// Path to `F5TTS_v1_Base/vocab.txt`.
    #[arg(long)]
    pub(crate) vocab: PathBuf,
    /// Path to `charactr/vocos-mel-24khz/model.safetensors`.
    #[arg(long)]
    pub(crate) vocos: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct PackLanceArgs {
    /// One or more JSON array or JSONL manifest files.
    #[arg(long, required = true)]
    pub(crate) manifest: Vec<PathBuf>,
    /// Optional extra individual clips formatted as `id|wav_path|text`.
    #[arg(long)]
    pub(crate) extra_clip: Vec<String>,
    /// Speaker label written to the Lance `speaker` column.
    #[arg(long, default_value = "speaker0")]
    pub(crate) speaker: String,
    /// Output Lance dataset directory (`*.lance`).
    #[arg(long)]
    pub(crate) out_lance: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct InferArgs {
    #[command(flatten)]
    pub(crate) paths: ModelPaths,
    /// Optional LoRA adapter safetensors file.
    #[arg(long)]
    pub(crate) lora: Option<PathBuf>,
    /// LoRA rank (required when `--lora` is passed).
    #[arg(long, default_value_t = 16, value_parser = parse_nonzero_usize)]
    pub(crate) lora_rank: usize,
    /// LoRA alpha scaling.
    #[arg(long, default_value_t = 32.0)]
    pub(crate) lora_alpha: f32,
    /// Reference prompt WAV path (resampled to 24 kHz mono if needed).
    #[arg(long)]
    pub(crate) ref_wav: PathBuf,
    /// Exact transcript of `--ref-wav`.
    #[arg(long)]
    pub(crate) ref_text: String,
    /// Single target text to synthesize (mutually exclusive with `--eval-json`).
    #[arg(long)]
    pub(crate) text: Option<String>,
    /// Optional JSON array of `{"id": "...", "text": "..."}` prompts for batch synthesis.
    #[arg(long)]
    pub(crate) eval_json: Option<PathBuf>,
    /// Output directory for generated 24 kHz WAVs.
    #[arg(long)]
    pub(crate) out_dir: PathBuf,
    /// Euler ODE NFE steps (`16` with `--epss` is fast and near-lossless; `32` is max quality).
    #[arg(long, default_value_t = 16, value_parser = parse_nonzero_usize)]
    pub(crate) steps: usize,
    /// Use official F5-TTS Empirically Pruned Step Sampling (EPSS) schedule.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub(crate) epss: bool,
    /// Classifier-Free Guidance strength.
    #[arg(long, default_value_t = 2.0)]
    pub(crate) cfg: f32,
    /// Number of final ODE steps to skip CFG (`B=1` conditional-only, `0` disables).
    #[arg(long, default_value_t = 0)]
    pub(crate) cfg_skip_tail: usize,
    /// TeaCache relative-L1 threshold (`0.0` disables; typical fast range `0.08..=0.16`).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) tea_cache_thresh: f32,
    /// Sway sampling coefficient (`-1.0` matches official F5-TTS default).
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    pub(crate) sway: f32,
    /// Speaking speed multiplier (`1.0` = match reference pace).
    #[arg(long, default_value_t = 1.0)]
    pub(crate) speed: f32,
    /// Keep linear inference weights in FP32 instead of mixed BF16 weights + FP32 accumulation.
    #[arg(long, default_value_t = false)]
    pub(crate) fp32: bool,
    /// Base RNG seed.
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,
    /// Optional UTMOS22 checkpoint for inline speech quality scoring.
    #[arg(long)]
    pub(crate) utmos: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct CommonTrainArgs {
    #[command(flatten)]
    pub(crate) paths: ModelPaths,
    /// Path to Lance audio dataset directory (`*.lance`).
    #[arg(long)]
    pub(crate) lance: PathBuf,
    /// Output directory for LoRA checkpoints and periodic eval audio.
    #[arg(long)]
    pub(crate) out_dir: PathBuf,
    /// Optional comma-separated record ID prefixes to include (empty = all records).
    #[arg(long, default_value = "")]
    pub(crate) id_prefixes: String,
    /// Minimum clip duration in seconds.
    #[arg(long, default_value_t = 1.0)]
    pub(crate) min_sec: f32,
    /// LoRA rank.
    #[arg(long, default_value_t = 16, value_parser = parse_nonzero_usize)]
    pub(crate) rank: usize,
    /// LoRA alpha.
    #[arg(long, default_value_t = 32.0)]
    pub(crate) alpha: f32,
    /// Micro-batch size.
    #[arg(long, default_value_t = 2, value_parser = parse_nonzero_usize)]
    pub(crate) batch_size: usize,
    /// Gradient accumulation steps.
    #[arg(long, default_value_t = 4, value_parser = parse_nonzero_usize)]
    pub(crate) grad_accum: usize,
    /// Peak learning rate.
    #[arg(long, default_value_t = 1e-4)]
    pub(crate) lr: f32,
    /// AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub(crate) weight_decay: f32,
    /// Max global gradient norm.
    #[arg(long, default_value_t = 1.0)]
    pub(crate) grad_clip: f32,
    /// Optional EMA decay for LoRA weights (`0.0` disables EMA).
    #[arg(long, default_value_t = 0.995)]
    pub(crate) ema_decay: f32,
    /// Optional reference prompt WAV for periodic eval rendering.
    #[arg(long)]
    pub(crate) ref_wav: Option<PathBuf>,
    /// Transcript of `--ref-wav`.
    #[arg(long, default_value = "")]
    pub(crate) ref_text: String,
    /// Optional eval JSON prompt manifest.
    #[arg(long)]
    pub(crate) eval_json: Option<PathBuf>,
    /// Optional UTMOS22 checkpoint for periodic eval scoring.
    #[arg(long)]
    pub(crate) utmos: Option<PathBuf>,
    /// Optional initial LoRA weights to resume from.
    #[arg(long)]
    pub(crate) resume_lora: Option<PathBuf>,
    /// RNG seed.
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,
}

#[derive(Debug, Args)]
pub(crate) struct TrainLoraArgs {
    #[command(flatten)]
    pub(crate) common: CommonTrainArgs,
    /// Maximum clip duration in seconds.
    #[arg(long, default_value_t = 12.0)]
    pub(crate) max_sec: f32,
    /// Total optimizer steps.
    #[arg(long, default_value_t = 1000, value_parser = parse_nonzero_usize)]
    pub(crate) steps: usize,
    /// Warmup steps.
    #[arg(long, default_value_t = 50)]
    pub(crate) warmup: usize,
    /// Checkpoint & evaluation interval in optimizer steps.
    #[arg(long, default_value_t = 200)]
    pub(crate) eval_every: usize,
}

#[derive(Debug, Args)]
pub(crate) struct DistillLoraArgs {
    #[command(flatten)]
    pub(crate) common: CommonTrainArgs,
    /// Optional teacher LoRA adapter (also used to initialize student LoRA when
    /// `--resume-lora` is omitted).
    #[arg(long)]
    pub(crate) teacher_lora: Option<PathBuf>,
    /// Maximum clip duration in seconds.
    #[arg(long, default_value_t = 10.0)]
    pub(crate) max_sec: f32,
    /// Target student inference step count (`6` or `8` with `--epss`).
    #[arg(long, default_value_t = 6, value_parser = parse_nonzero_usize)]
    pub(crate) student_steps: usize,
    /// Frozen teacher CFG Euler sub-steps executed per student interval (`2` or `3`).
    #[arg(long, default_value_t = 3, value_parser = parse_nonzero_usize)]
    pub(crate) teacher_substeps: usize,
    /// Teacher CFG guidance strength baked into the student (`2.0` matches default F5-TTS).
    #[arg(long, default_value_t = 2.0)]
    pub(crate) teacher_cfg: f32,
    /// Sway sampling coefficient matching inference (`-1.0`).
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    pub(crate) sway: f32,
    /// Use official F5-TTS EPSS schedule.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub(crate) epss: bool,
    /// Total optimizer steps.
    #[arg(long, default_value_t = 400, value_parser = parse_nonzero_usize)]
    pub(crate) steps: usize,
    /// Warmup steps.
    #[arg(long, default_value_t = 30)]
    pub(crate) warmup: usize,
    /// Checkpoint & evaluation interval in optimizer steps.
    #[arg(long, default_value_t = 100)]
    pub(crate) eval_every: usize,
}

pub(crate) fn validate_infer_args(args: &InferArgs) -> Result<()> {
    check_nonzero("steps", args.steps)?;
    check_nonneg("cfg", args.cfg)?;
    ensure(
        args.sway.is_finite(),
        format!("sway must be finite, got {}", args.sway),
    )?;
    check_pos("speed", args.speed)?;
    if args.lora.is_some() {
        check_nonzero("lora_rank", args.lora_rank)?;
        check_pos("lora_alpha", args.lora_alpha)?;
    }
    Ok(())
}

pub(crate) fn validate_train_args(c: &CommonTrainArgs, max_sec: f32, steps: usize) -> Result<()> {
    check_nonzero("batch_size", c.batch_size)?;
    check_nonzero("grad_accum", c.grad_accum)?;
    check_nonzero("steps", steps)?;
    check_nonzero("rank", c.rank)?;
    check_pos("alpha", c.alpha)?;
    check_nonneg("min_sec", c.min_sec)?;
    ensure(
        max_sec.is_finite() && max_sec > c.min_sec,
        format!(
            "invalid duration bounds: min_sec={}, max_sec={max_sec}",
            c.min_sec
        ),
    )?;
    check_pos("lr", c.lr)?;
    check_nonneg("weight_decay", c.weight_decay)?;
    check_pos("grad_clip", c.grad_clip)?;
    ensure(
        c.ema_decay.is_finite() && (0.0..1.0).contains(&c.ema_decay),
        format!(
            "ema_decay must be finite and in [0.0, 1.0), got {}",
            c.ema_decay
        ),
    )
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{io::*, *};

    #[test]
    fn test_validate_prompt_id_and_safe_eval_wav_path() -> Result<()> {
        let dir = tempfile::tempdir()?;
        assert!(safe_eval_wav_path(dir.path(), "01_cpu_en-zh")?.ends_with("01_cpu_en-zh.wav"));

        for bad in [
            "",
            "../escape",
            "..\\escape",
            "/etc/passwd",
            "sub/clip",
            "clip.wav",
            "bad\0id",
            &"a".repeat(MAX_PROMPT_ID_BYTES + 1),
        ] {
            assert!(validate_prompt_id(bad).is_err(), "reject id: {bad:?}");
            assert!(
                safe_eval_wav_path(dir.path(), bad).is_err(),
                "reject path: {bad:?}"
            );
        }

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir()?;
            let target = outside.path().join("outside.wav");
            fs::write(&target, b"keep")?;
            let link = dir.path().join("linked.wav");
            std::os::unix::fs::symlink(&target, &link)?;
            assert!(safe_eval_wav_path(dir.path(), "linked").is_err());
        }
        Ok(())
    }

    #[test]
    fn test_cli_and_train_args_reject_zero_and_invalid_ranges() {
        let base_train = [
            "tensa-f5-tts",
            "train-lora",
            "--model",
            "m.safetensors",
            "--vocab",
            "v.txt",
            "--vocos",
            "voc.safetensors",
            "--lance",
            "ds.lance",
            "--out-dir",
            "out",
        ];
        let Command::TrainLora(mut train) = Cli::try_parse_from(base_train).expect("train").cmd
        else {
            panic!("expected TrainLora");
        };
        assert!((train.max_sec - 12.0).abs() < 1e-6 && train.steps == 1000 && train.warmup == 50);
        assert!(validate_train_args(&train.common, train.max_sec, train.steps).is_ok());

        for flag in ["--batch-size", "--grad-accum", "--steps", "--rank"] {
            let mut args = base_train.to_vec();
            args.extend([flag, "0"]);
            assert!(Cli::try_parse_from(args).is_err(), "reject {flag} 0");
        }

        let mut base_distill = base_train;
        base_distill[1] = "distill-lora";
        let Command::DistillLora(d) = Cli::try_parse_from(base_distill).expect("distill").cmd
        else {
            panic!("expected DistillLora");
        };
        assert!(
            (d.max_sec - 10.0).abs() < 1e-6
                && d.steps == 400
                && d.warmup == 30
                && d.eval_every == 100
                && d.student_steps == 6
                && d.teacher_substeps == 3
        );

        train.common.batch_size = 0;
        assert!(validate_train_args(&train.common, 12.0, 100).is_err());
        train.common.batch_size = 2;
        train.common.grad_accum = 0;
        assert!(validate_train_args(&train.common, 12.0, 100).is_err());
        train.common.grad_accum = 4;
        assert!(validate_train_args(&train.common, 12.0, 0).is_err());
        train.common.ema_decay = 1.0;
        assert!(validate_train_args(&train.common, 12.0, 100).is_err());

        let Command::Infer(mut inf) = Cli::try_parse_from([
            "tensa-f5-tts",
            "infer",
            "--model",
            "m.safetensors",
            "--vocab",
            "v.txt",
            "--vocos",
            "voc.safetensors",
            "--ref-wav",
            "r.wav",
            "--ref-text",
            "hi",
            "--out-dir",
            "out",
        ])
        .expect("infer")
        .cmd
        else {
            panic!("expected Infer");
        };
        assert!(validate_infer_args(&inf).is_ok());
        inf.steps = 0;
        assert!(validate_infer_args(&inf).is_err());
        inf.steps = 16;
        inf.speed = 0.0;
        assert!(validate_infer_args(&inf).is_err());
        inf.speed = 1.0;
        inf.lora = Some(PathBuf::from("a.safetensors"));
        inf.lora_rank = 0;
        assert!(validate_infer_args(&inf).is_err());
        inf.lora_rank = 16;
        assert!(validate_infer_args(&inf).is_ok());
    }
}
