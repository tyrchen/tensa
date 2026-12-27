//! Pure-Rust GPU `F5-TTS` v1 CLI: `smoke-test`, zero-shot / LoRA `infer`, and `train-lora`
//! over Lance multimodal audio datasets.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::{
    f32::consts::PI,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use clap::{Parser, Subcommand};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use tensa_audio_train::{
    AudioTrainError, DefaultAudioBackend, Result, VOCOS_HOP, VOCOS_NMELS, Vocos24k,
    default_audio_device, utmos::Utmos22, verify, write_wav_24k,
};
use tensa_data::{Dataset, LanceAudioDataset, LanceWriteMode, MultimodalAudioRecord};
use tensa_f5_tts::{
    F5Config, F5DiT, F5Tokenizer, LoraConfig, MEL_LOG_FLOOR, SampleOptions, TARGET_RMS, TARGET_SR,
    linear_resample, load_wav_24k_normalized, normalize_ref_text, synthesize_f5_clip,
    synthesize_f5_clip_with_options, vocos_mel_f5,
};
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, Tensor};
use tracing::info;

fn parse_nonzero_usize(s: &str) -> std::result::Result<usize, String> {
    let v: usize = s
        .parse()
        .map_err(|e| format!("invalid positive integer {s:?}: {e}"))?;
    if v == 0 {
        return Err("value must be >= 1".to_owned());
    }
    Ok(v)
}

#[derive(Parser)]
#[command(
    name = "tensa-f5-tts",
    about = "Pure-Rust GPU F5-TTS v1 inference and LoRA fine-tuning"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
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
    PackLance {
        /// One or more JSON array or JSONL manifest files.
        #[arg(long, required = true)]
        manifest: Vec<PathBuf>,
        /// Optional extra individual clips formatted as `id|wav_path|text`.
        #[arg(long)]
        extra_clip: Vec<String>,
        /// Speaker label written to the Lance `speaker` column.
        #[arg(long, default_value = "speaker0")]
        speaker: String,
        /// Output Lance dataset directory (`*.lance`).
        #[arg(long)]
        out_lance: PathBuf,
    },

    /// Synthesizes 24 kHz audio using pretrained F5-TTS v1 Base (zero-shot or + LoRA adapter).
    Infer {
        /// Path to `F5TTS_v1_Base/model_1250000.safetensors`.
        #[arg(long)]
        model: PathBuf,
        /// Path to `F5TTS_v1_Base/vocab.txt`.
        #[arg(long)]
        vocab: PathBuf,
        /// Path to `charactr/vocos-mel-24khz/model.safetensors`.
        #[arg(long)]
        vocos: PathBuf,
        /// Optional LoRA adapter safetensors file.
        #[arg(long)]
        lora: Option<PathBuf>,
        /// LoRA rank (required when `--lora` is passed).
        #[arg(long, default_value_t = 16, value_parser = parse_nonzero_usize)]
        lora_rank: usize,
        /// LoRA alpha scaling.
        #[arg(long, default_value_t = 32.0)]
        lora_alpha: f32,
        /// Reference prompt WAV path (resampled to 24 kHz mono if needed).
        #[arg(long)]
        ref_wav: PathBuf,
        /// Exact transcript of `--ref-wav`.
        #[arg(long)]
        ref_text: String,
        /// Single target text to synthesize (mutually exclusive with `--eval-json`).
        #[arg(long)]
        text: Option<String>,
        /// Optional JSON array of `{"id": "...", "text": "..."}` prompts for batch synthesis.
        #[arg(long)]
        eval_json: Option<PathBuf>,
        /// Output directory for generated 24 kHz WAVs.
        #[arg(long)]
        out_dir: PathBuf,
        /// Euler ODE NFE steps (`16` with `--epss` is fast and near-lossless; `32` is max
        /// quality).
        #[arg(long, default_value_t = 16, value_parser = parse_nonzero_usize)]
        steps: usize,
        /// Use official F5-TTS Empirically Pruned Step Sampling (EPSS) schedule.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        epss: bool,
        /// Classifier-Free Guidance strength.
        #[arg(long, default_value_t = 2.0)]
        cfg: f32,
        /// Number of final ODE steps to skip CFG (`B=1` conditional-only, `0` disables).
        #[arg(long, default_value_t = 0)]
        cfg_skip_tail: usize,
        /// TeaCache relative-L1 threshold (`0.0` disables; typical fast range `0.08..=0.16`).
        #[arg(long, default_value_t = 0.0)]
        tea_cache_thresh: f32,
        /// Sway sampling coefficient (`-1.0` matches official F5-TTS default).
        #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
        sway: f32,
        /// Speaking speed multiplier (`1.0` = match reference pace).
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        /// Keep linear inference weights in FP32 instead of mixed BF16 weights + FP32
        /// accumulation.
        #[arg(long, default_value_t = false)]
        fp32: bool,
        /// Base RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional UTMOS22 checkpoint for inline speech quality scoring.
        #[arg(long)]
        utmos: Option<PathBuf>,
    },

    /// Fine-tunes LoRA adapters on a Lance multimodal audio dataset using pure-Rust GPU OT-CFM.
    TrainLora {
        /// Path to `F5TTS_v1_Base/model_1250000.safetensors`.
        #[arg(long)]
        model: PathBuf,
        /// Path to `F5TTS_v1_Base/vocab.txt`.
        #[arg(long)]
        vocab: PathBuf,
        /// Path to `charactr/vocos-mel-24khz/model.safetensors`.
        #[arg(long)]
        vocos: PathBuf,
        /// Path to Lance audio dataset directory (`*.lance`).
        #[arg(long)]
        lance: PathBuf,
        /// Output directory for LoRA checkpoints and periodic eval audio.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional comma-separated record ID prefixes to include (empty = all records).
        #[arg(long, default_value = "")]
        id_prefixes: String,
        /// Minimum clip duration in seconds.
        #[arg(long, default_value_t = 1.0)]
        min_sec: f32,
        /// Maximum clip duration in seconds.
        #[arg(long, default_value_t = 12.0)]
        max_sec: f32,
        /// LoRA rank.
        #[arg(long, default_value_t = 16, value_parser = parse_nonzero_usize)]
        rank: usize,
        /// LoRA alpha.
        #[arg(long, default_value_t = 32.0)]
        alpha: f32,
        /// Total optimizer steps.
        #[arg(long, default_value_t = 1000, value_parser = parse_nonzero_usize)]
        steps: usize,
        /// Micro-batch size.
        #[arg(long, default_value_t = 2, value_parser = parse_nonzero_usize)]
        batch_size: usize,
        /// Gradient accumulation steps.
        #[arg(long, default_value_t = 4, value_parser = parse_nonzero_usize)]
        grad_accum: usize,
        /// Peak learning rate.
        #[arg(long, default_value_t = 1e-4)]
        lr: f32,
        /// Warmup steps.
        #[arg(long, default_value_t = 50)]
        warmup: usize,
        /// AdamW weight decay.
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        /// Max global gradient norm.
        #[arg(long, default_value_t = 1.0)]
        grad_clip: f32,
        /// Optional EMA decay for LoRA weights (`0.0` disables EMA).
        #[arg(long, default_value_t = 0.995)]
        ema_decay: f32,
        /// Checkpoint & evaluation interval in optimizer steps.
        #[arg(long, default_value_t = 200)]
        eval_every: usize,
        /// Optional reference prompt WAV for periodic eval rendering.
        #[arg(long)]
        ref_wav: Option<PathBuf>,
        /// Transcript of `--ref-wav`.
        #[arg(long, default_value = "")]
        ref_text: String,
        /// Optional eval JSON prompt manifest.
        #[arg(long)]
        eval_json: Option<PathBuf>,
        /// Optional UTMOS22 checkpoint for periodic eval scoring.
        #[arg(long)]
        utmos: Option<PathBuf>,
        /// Optional initial LoRA weights to resume from.
        #[arg(long)]
        resume_lora: Option<PathBuf>,
        /// RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Distills a CFG-baked few-step student LoRA (`student_steps` steps at `cfg=0.0`, `B=1`) from
    /// a frozen BF16 teacher (`base + optional --teacher-lora`) over a Lance multimodal audio
    /// dataset using multi-substep CFG trajectory matching.
    DistillLora {
        /// Path to `F5TTS_v1_Base/model_1250000.safetensors`.
        #[arg(long)]
        model: PathBuf,
        /// Path to `F5TTS_v1_Base/vocab.txt`.
        #[arg(long)]
        vocab: PathBuf,
        /// Path to `charactr/vocos-mel-24khz/model.safetensors`.
        #[arg(long)]
        vocos: PathBuf,
        /// Optional teacher LoRA adapter (also used to initialize student LoRA when
        /// `--resume-lora` is omitted).
        #[arg(long)]
        teacher_lora: Option<PathBuf>,
        /// Path to Lance audio dataset directory (`*.lance`).
        #[arg(long)]
        lance: PathBuf,
        /// Output directory for distilled student LoRA checkpoints and periodic eval audio.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional comma-separated record ID prefixes to include (empty = all records).
        #[arg(long, default_value = "")]
        id_prefixes: String,
        /// Minimum clip duration in seconds.
        #[arg(long, default_value_t = 1.0)]
        min_sec: f32,
        /// Maximum clip duration in seconds.
        #[arg(long, default_value_t = 10.0)]
        max_sec: f32,
        /// LoRA rank (must match `--teacher-lora` if initializing student from teacher).
        #[arg(long, default_value_t = 16, value_parser = parse_nonzero_usize)]
        rank: usize,
        /// LoRA alpha.
        #[arg(long, default_value_t = 32.0)]
        alpha: f32,
        /// Target student inference step count (`6` or `8` with `--epss`).
        #[arg(long, default_value_t = 6, value_parser = parse_nonzero_usize)]
        student_steps: usize,
        /// Frozen teacher CFG Euler sub-steps executed per student interval (`2` or `3`).
        #[arg(long, default_value_t = 3, value_parser = parse_nonzero_usize)]
        teacher_substeps: usize,
        /// Teacher CFG guidance strength baked into the student (`2.0` matches default F5-TTS).
        #[arg(long, default_value_t = 2.0)]
        teacher_cfg: f32,
        /// Sway sampling coefficient matching inference (`-1.0`).
        #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
        sway: f32,
        /// Use official F5-TTS EPSS schedule.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        epss: bool,
        /// Total optimizer steps.
        #[arg(long, default_value_t = 400, value_parser = parse_nonzero_usize)]
        steps: usize,
        /// Micro-batch size.
        #[arg(long, default_value_t = 2, value_parser = parse_nonzero_usize)]
        batch_size: usize,
        /// Gradient accumulation steps.
        #[arg(long, default_value_t = 4, value_parser = parse_nonzero_usize)]
        grad_accum: usize,
        /// Peak learning rate.
        #[arg(long, default_value_t = 1e-4)]
        lr: f32,
        /// Warmup steps.
        #[arg(long, default_value_t = 30)]
        warmup: usize,
        /// AdamW weight decay.
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        /// Max global gradient norm.
        #[arg(long, default_value_t = 1.0)]
        grad_clip: f32,
        /// Optional EMA decay for student LoRA weights (`0.0` disables EMA).
        #[arg(long, default_value_t = 0.995)]
        ema_decay: f32,
        /// Checkpoint & evaluation interval in optimizer steps.
        #[arg(long, default_value_t = 100)]
        eval_every: usize,
        /// Optional reference prompt WAV for periodic student eval rendering.
        #[arg(long)]
        ref_wav: Option<PathBuf>,
        /// Transcript of `--ref-wav`.
        #[arg(long, default_value = "")]
        ref_text: String,
        /// Optional eval JSON prompt manifest.
        #[arg(long)]
        eval_json: Option<PathBuf>,
        /// Optional UTMOS22 checkpoint for periodic eval scoring.
        #[arg(long)]
        utmos: Option<PathBuf>,
        /// Optional existing student LoRA checkpoint to resume from.
        #[arg(long)]
        resume_lora: Option<PathBuf>,
        /// RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

#[derive(Debug, Deserialize)]
struct EvalPrompt {
    #[serde(alias = "name")]
    id: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    #[serde(alias = "name")]
    id: String,
    text: String,
    #[serde(alias = "audio_path")]
    wav: PathBuf,
}

fn detect_lang(text: &str) -> &'static str {
    let has_cjk = text.chars().any(|c| ('\u{3100}'..='\u{9fff}').contains(&c));
    let has_lat = text.chars().any(|c| c.is_ascii_alphabetic());
    match (has_cjk, has_lat) {
        (true, true) => "mix",
        (true, false) => "zh",
        _ => "en",
    }
}

fn run_pack_lance(
    manifests: &[PathBuf],
    extra_clips: &[String],
    speaker: &str,
    out_lance: &Path,
) -> Result<()> {
    let mut entries: Vec<(String, PathBuf, String, u32)> = Vec::new();
    for (mi, mp) in manifests.iter().enumerate() {
        let raw = fs::read_to_string(mp)?;
        let trimmed = raw.trim();
        let parsed: Vec<ManifestEntry> = if trimmed.starts_with('[') {
            serde_json::from_str(trimmed)
                .map_err(|e| AudioTrainError::InvalidArg(format!("parse {}: {e}", mp.display())))?
        } else {
            trimmed
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    serde_json::from_str::<ManifestEntry>(l).map_err(|e| {
                        AudioTrainError::InvalidArg(format!("parse line in {}: {e}", mp.display()))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        let tag = mp
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("m");
        for e in parsed {
            let txt = e.text.trim().to_owned();
            if txt.is_empty() || !e.wav.exists() {
                continue;
            }
            entries.push((format!("{tag}_{mi}_{}", e.id), e.wav, txt, 0));
        }
    }
    for spec in extra_clips {
        let parts: Vec<&str> = spec.splitn(3, '|').collect();
        if parts.len() != 3 {
            return Err(AudioTrainError::InvalidArg(format!(
                "invalid --extra-clip '{spec}' (expected id|wav_path|text)"
            )));
        }
        entries.push((
            parts[0].trim().to_owned(),
            PathBuf::from(parts[1].trim()),
            parts[2].trim().to_owned(),
            1,
        ));
    }

    let mut records = Vec::with_capacity(entries.len());
    for (id, wav_path, text, domain) in entries {
        let (raw, sr) = verify::load_wav_mono(&wav_path)?;
        let wav_24k = linear_resample(&raw, sr, TARGET_SR);
        if wav_24k.len() <= 512 {
            continue;
        }
        let lang = detect_lang(&text).to_owned();
        records.push(MultimodalAudioRecord {
            id,
            text,
            lang,
            speaker: speaker.to_owned(),
            sample_rate: TARGET_SR,
            wav_pcm16: MultimodalAudioRecord::wav_from_f32_normalized(&wav_24k),
            f0_hz: Vec::new(),
            phoneme_ids: Vec::new(),
            durations: Vec::new(),
            domain,
        });
    }
    if records.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "no valid audio-text records found to pack into Lance".into(),
        ));
    }
    if let Some(parent) = out_lance.parent() {
        fs::create_dir_all(parent)?;
    }
    let uri = out_lance.to_string_lossy();
    LanceAudioDataset::write_records(uri.as_ref(), &records, LanceWriteMode::Overwrite).map_err(
        |e| AudioTrainError::InvalidArg(format!("write Lance {}: {e}", out_lance.display())),
    )?;
    let n_zh = records.iter().filter(|r| r.lang == "zh").count();
    let n_en = records.iter().filter(|r| r.lang == "en").count();
    let n_mix = records.iter().filter(|r| r.lang == "mix").count();
    info!(
        total = records.len(),
        zh = n_zh,
        en = n_en,
        mix = n_mix,
        out = %out_lance.display(),
        "Packed canonical 24 kHz Lance audio dataset"
    );
    Ok(())
}

fn run_smoke_test(bench_seq: Option<usize>) -> Result<()> {
    let backend = default_audio_device()?;
    let dev = Device::new(backend)?;
    let cfg = F5Config {
        dim: 128,
        depth: 2,
        heads: 4,
        dim_head: 32,
        ff_mult: 2,
        mel_dim: VOCOS_NMELS,
        text_num_embeds: 64,
        text_dim: 64,
        conv_layers: 2,
    };
    let lora_cfg = LoraConfig {
        rank: 4,
        alpha: 8.0,
    };
    let model = F5DiT::new(&dev, cfg.clone(), lora_cfg)?;
    let trainable = model.freeze_base_for_lora();
    info!(
        lora_tensors = trainable.len(),
        "F5-TTS smoke-test: base frozen, running OT-CFM forward+backward"
    );

    let mut rng = StdRng::seed_from_u64(7);
    let target = Tensor::rand_range(&dev, [2, 32, VOCOS_NMELS], -6.0, 0.0)?;
    let text_ids = vec![vec![1, 2, 3, 4, 5, 6], vec![2, 4, 6, 8]];
    let valid_lens = vec![32, 24];

    let loss = model.cfm_infill_loss(&target, &text_ids, &valid_lens, &mut rng)?;
    let loss_val = loss.data().item_f32()?;
    if !loss_val.is_finite() {
        return Err(AudioTrainError::InvalidArg(format!(
            "non-finite smoke loss: {loss_val}"
        )));
    }
    loss.backward()?;

    let mut nonzero_lora = 0usize;
    for p in &trainable {
        let g = p.grad().ok_or_else(|| {
            AudioTrainError::InvalidArg("missing gradient on trainable LoRA parameter".into())
        })?;
        let norm_sq = g.square()?.sum_all()?.item_f32()?;
        if !norm_sq.is_finite() {
            return Err(AudioTrainError::InvalidArg(
                "non-finite gradient on LoRA parameter".into(),
            ));
        }
        if norm_sq > 0.0 {
            nonzero_lora += 1;
        }
    }
    if nonzero_lora == 0 {
        return Err(AudioTrainError::InvalidArg(
            "all LoRA gradients are zero".into(),
        ));
    }

    let mut opt = AdamW::new(vec![ParamGroup::new(trainable.clone(), 1e-3, 0.01)]);
    let gnorm =
        clip_grad_norm(&trainable, 1.0).map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;
    opt.step()
        .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;
    opt.zero_grad();

    let tmp_dir = std::env::temp_dir();
    let lora_path = tmp_dir.join("tensa_f5_smoke_lora.safetensors");
    model.save_lora(&lora_path)?;
    let mut model2 = F5DiT::new(&dev, cfg, lora_cfg)?;
    model2.load_lora(&dev, &lora_path)?;
    let _ = fs::remove_file(&lora_path);

    let ref_mel = Tensor::rand_range(&dev, [1, 16, VOCOS_NMELS], -6.0, 0.0)?;
    let gen_unmerged = model2.sample_mel(&ref_mel, &[1, 2, 3, 4], 32, 4, 2.0, -1.0, 42)?;
    let unmerged_v = gen_unmerged.data().to_vec_f32()?;
    model2.prepare_for_inference(false)?;
    let gen_mel = model2.sample_mel(&ref_mel, &[1, 2, 3, 4], 32, 4, 2.0, -1.0, 42)?;
    let mel_vals = gen_mel.data().to_vec_f32()?;
    if mel_vals.iter().any(|v| !v.is_finite()) {
        return Err(AudioTrainError::InvalidArg(
            "non-finite mel values from sample_mel".into(),
        ));
    }
    let max_merge_diff = unmerged_v
        .iter()
        .zip(mel_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    if max_merge_diff > 5e-3 {
        return Err(AudioTrainError::InvalidArg(format!(
            "fused inference merge drift too high: {max_merge_diff}"
        )));
    }
    model2.unmerge_for_training()?;

    info!(
        loss = format_args!("{loss_val:.4}"),
        gnorm = format_args!("{gnorm:.4}"),
        nonzero_lora,
        gen_shape = ?gen_mel.dims(),
        "F5-TTS GPU smoke-test PASSED"
    );
    if let Some(seq_len) = bench_seq {
        for (label, use_bf16) in [("FP32", false), ("BF16-weights", true)] {
            let mut full = F5DiT::new(&dev, F5Config::default(), LoraConfig::default())?;
            full.prepare_for_inference(use_bf16)?;
            let _ = full.profile_one_step(&dev, seq_len)?;
            let (mut c, mut a, mut q, mut r, mut s, mut o, mut m) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for _ in 0..3 {
                let (c1, a1, q1, r1, s1, o1, m1) = full.profile_one_step(&dev, seq_len)?;
                c += c1 / 3.0;
                a += a1 / 3.0;
                q += q1 / 3.0;
                r += r1 / 3.0;
                s += s1 / 3.0;
                o += o1 / 3.0;
                m += m1 / 3.0;
            }
            let tot = c + a + q + r + s + o + m;
            info!(
                mode = label,
                seq_len,
                total_ms = format_args!("{tot:.1}"),
                conv_pos_ms = format_args!("{c:.1}"),
                adaln_ln_ms = format_args!("{a:.1}"),
                qkv_ms = format_args!("{q:.1}"),
                rope_ms = format_args!("{r:.1}"),
                sdpa_ms = format_args!("{s:.1}"),
                out_ms = format_args!("{o:.1}"),
                mlp_ms = format_args!("{m:.1}"),
                "F5-TTS v1 Base (335M, B=2) per-step stage profile"
            );
        }
    }
    Ok(())
}

const MAX_PROMPT_ID_BYTES: usize = 128;

fn validate_prompt_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > MAX_PROMPT_ID_BYTES {
        return Err(AudioTrainError::InvalidArg(format!(
            "eval prompt id must be 1..={MAX_PROMPT_ID_BYTES} ASCII bytes, got len {}",
            id.len()
        )));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(AudioTrainError::InvalidArg(format!(
            "eval prompt id contains disallowed characters (allowed: [A-Za-z0-9_-]): {id:?}"
        )));
    }
    Ok(())
}

fn safe_eval_wav_path(out_dir: &Path, id: &str) -> Result<PathBuf> {
    validate_prompt_id(id)?;
    let canon_dir = fs::canonicalize(out_dir)?;
    let target = canon_dir.join(format!("{id}.wav"));
    if target.parent() != Some(canon_dir.as_path()) {
        return Err(AudioTrainError::InvalidArg(format!(
            "eval output path escapes target directory: {}",
            target.display()
        )));
    }
    if let Ok(meta) = fs::symlink_metadata(&target) {
        if meta.file_type().is_symlink() {
            return Err(AudioTrainError::InvalidArg(format!(
                "refusing to write eval audio through symlink: {}",
                target.display()
            )));
        }
        let canon_target = fs::canonicalize(&target)?;
        if !canon_target.starts_with(&canon_dir) {
            return Err(AudioTrainError::InvalidArg(format!(
                "eval output path escapes target directory: {}",
                canon_target.display()
            )));
        }
    }
    Ok(target)
}

fn load_prompts(text: Option<String>, eval_json: Option<PathBuf>) -> Result<Vec<EvalPrompt>> {
    if let Some(t) = text {
        return Ok(vec![EvalPrompt {
            id: "00_sample".to_owned(),
            text: t,
        }]);
    }
    let path = eval_json.ok_or_else(|| {
        AudioTrainError::InvalidArg("must provide either --text or --eval-json".into())
    })?;
    let raw = fs::read_to_string(&path)?;
    let prompts: Vec<EvalPrompt> = serde_json::from_str(&raw)
        .map_err(|e| AudioTrainError::InvalidArg(format!("parse {}: {e}", path.display())))?;
    for p in &prompts {
        validate_prompt_id(&p.id)?;
    }
    Ok(prompts)
}

fn validate_infer_args(
    steps: usize,
    cfg: f32,
    sway: f32,
    speed: f32,
    has_lora: bool,
    lora_rank: usize,
    lora_alpha: f32,
) -> Result<()> {
    if steps == 0 {
        return Err(AudioTrainError::InvalidArg("steps must be >= 1".into()));
    }
    if !cfg.is_finite() || cfg < 0.0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "cfg must be finite and >= 0.0, got {cfg}"
        )));
    }
    if !sway.is_finite() {
        return Err(AudioTrainError::InvalidArg(format!(
            "sway must be finite, got {sway}"
        )));
    }
    if !speed.is_finite() || speed <= 0.0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "speed must be finite and > 0.0, got {speed}"
        )));
    }
    if has_lora && (lora_rank == 0 || !lora_alpha.is_finite() || lora_alpha <= 0.0) {
        return Err(AudioTrainError::InvalidArg(format!(
            "lora_rank must be >= 1 and lora_alpha > 0.0, got rank={lora_rank}, alpha={lora_alpha}"
        )));
    }
    Ok(())
}

fn validate_train_args(
    min_sec: f32,
    max_sec: f32,
    rank: usize,
    alpha: f32,
    steps: usize,
    batch_size: usize,
    grad_accum: usize,
    peak_lr: f32,
    weight_decay: f32,
    grad_clip: f32,
    ema_decay: f32,
) -> Result<()> {
    if batch_size == 0 {
        return Err(AudioTrainError::InvalidArg(
            "batch_size must be >= 1".into(),
        ));
    }
    if grad_accum == 0 {
        return Err(AudioTrainError::InvalidArg(
            "grad_accum must be >= 1".into(),
        ));
    }
    if steps == 0 {
        return Err(AudioTrainError::InvalidArg("steps must be >= 1".into()));
    }
    if rank == 0 || !alpha.is_finite() || alpha <= 0.0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "rank must be >= 1 and alpha > 0.0, got rank={rank}, alpha={alpha}"
        )));
    }
    if !min_sec.is_finite() || min_sec < 0.0 || !max_sec.is_finite() || max_sec <= min_sec {
        return Err(AudioTrainError::InvalidArg(format!(
            "invalid duration bounds: min_sec={min_sec}, max_sec={max_sec}"
        )));
    }
    if !peak_lr.is_finite() || peak_lr <= 0.0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "lr must be finite and > 0.0, got {peak_lr}"
        )));
    }
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "weight_decay must be finite and >= 0.0, got {weight_decay}"
        )));
    }
    if !grad_clip.is_finite() || grad_clip <= 0.0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "grad_clip must be finite and > 0.0, got {grad_clip}"
        )));
    }
    if !ema_decay.is_finite() || !(0.0..1.0).contains(&ema_decay) {
        return Err(AudioTrainError::InvalidArg(format!(
            "ema_decay must be finite and in [0.0, 1.0), got {ema_decay}"
        )));
    }
    Ok(())
}

fn run_infer(
    model_path: &Path,
    vocab_path: &Path,
    vocos_path: &Path,
    lora_path: Option<&Path>,
    lora_rank: usize,
    lora_alpha: f32,
    ref_wav_path: &Path,
    ref_text: &str,
    prompts: &[EvalPrompt],
    out_dir: &Path,
    steps: usize,
    use_epss: bool,
    cfg: f32,
    cfg_skip_tail: usize,
    tea_cache_thresh: f32,
    sway: f32,
    speed: f32,
    use_bf16: bool,
    seed: u64,
    utmos_path: Option<&Path>,
) -> Result<()> {
    validate_infer_args(
        steps,
        cfg,
        sway,
        speed,
        lora_path.is_some(),
        lora_rank,
        lora_alpha,
    )?;
    fs::create_dir_all(out_dir)?;
    let t0 = Instant::now();
    let backend = default_audio_device()?;
    let dev = Device::new(backend.clone())?;
    let tok = F5Tokenizer::load(vocab_path)?;
    let f5_cfg = F5Config {
        text_num_embeds: tok.vocab_size(),
        ..F5Config::default()
    };
    let lora_cfg = if lora_path.is_some() {
        LoraConfig {
            rank: lora_rank,
            alpha: lora_alpha,
        }
    } else {
        LoraConfig::default()
    };
    info!(
        model = %model_path.display(),
        vocab_size = tok.vocab_size(),
        steps,
        epss = use_epss,
        "Loading F5-TTS v1 Base + Vocos24k"
    );
    let mut model = F5DiT::load_hf(&dev, model_path, f5_cfg, lora_cfg)?;
    if let Some(lp) = lora_path {
        model.load_lora(&dev, lp)?;
        info!(lora = %lp.display(), "Loaded LoRA adapter");
    }
    model.prepare_for_inference(use_bf16)?;
    info!(
        bf16_weights = use_bf16,
        "Folded LoRA + fused 3-in-1 QKV weights for zero-overhead inference"
    );
    let vocos = Vocos24k::load_auto(&dev, vocos_path)?;
    let utmos = match utmos_path {
        Some(p) => Some(Utmos22::<DefaultAudioBackend>::load(backend.clone(), p)?),
        None => None,
    };

    let (ref_wav, orig_rms) = load_wav_24k_normalized(ref_wav_path)?;
    let ref_t = Tensor::from_slice_f32(&dev, &ref_wav, [1, ref_wav.len()])?;
    let ref_mel = vocos_mel_f5(&vocos, &ref_t)?;
    let ref_text_clean = normalize_ref_text(ref_text);
    info!(
        load_s = format_args!("{:.2}", t0.elapsed().as_secs_f32()),
        ref_sec = format_args!("{:.2}", ref_wav.len() as f32 / TARGET_SR as f32),
        ref_frames = ref_mel.dims()[1],
        orig_rms = format_args!("{orig_rms:.4}"),
        "Reference prompt encoded"
    );

    let mut utmos_scores = Vec::new();
    let mut spikes = Vec::new();
    let mut iqrs = Vec::new();
    let mut total_gen_s = 0.0_f32;
    let mut total_wall_s = 0.0_f32;
    let sample_opts = SampleOptions {
        use_epss,
        cfg_skip_tail,
        tea_cache_thresh,
    };
    for (idx, p) in prompts.iter().enumerate() {
        let ct = Instant::now();
        let (wav, gen_frames, prof, vocos_ms) = synthesize_f5_clip_with_options(
            &dev,
            &model,
            &vocos,
            &tok,
            &ref_mel,
            &ref_text_clean,
            &p.text,
            steps,
            cfg,
            sway,
            speed,
            sample_opts,
            seed + idx as u64,
        )?;
        let wall_s = ct.elapsed().as_secs_f32();
        let gen_s = wav.len() as f32 / TARGET_SR as f32;
        total_gen_s += gen_s;
        total_wall_s += wall_s;
        let wav_path = safe_eval_wav_path(out_dir, &p.id)?;
        write_wav_24k(&wav_path, &wav)?;
        let spec = verify::spectral_audit(&wav, TARGET_SR);
        let w16 = verify::resample_to_16k(&wav, TARGET_SR)?;
        let pros = verify::prosody_audit_16k(&w16, Some(p.text.chars().count()));
        let u = match &utmos {
            Some(m) => Some(m.score_16k(&w16)?),
            None => None,
        };
        if let Some(us) = u {
            utmos_scores.push(us);
        }
        spikes.push(spec.max_spike_db);
        iqrs.push(pros.f0_iqr_hz);
        let ms_per_step = prof.ode_ms / prof.steps.max(1) as f32;
        info!(
            id = %p.id,
            gen_s = format_args!("{gen_s:.2}"),
            frames = gen_frames,
            wall_s = format_args!("{wall_s:.2}"),
            rtf = format_args!("{:.2}x", wall_s / gen_s.max(1e-3)),
            prep_ms = format_args!("{:.0}", prof.prep_ms),
            ode_ms = format_args!("{:.0}", prof.ode_ms),
            ms_step = format_args!("{ms_per_step:.1}"),
            vocos_ms = format_args!("{vocos_ms:.0}"),
            utmos = format_args!("{:.3}", u.unwrap_or(0.0)),
            f0 = format_args!("{:.1}", pros.f0_med_hz),
            iqr = format_args!("{:.1}", pros.f0_iqr_hz),
            spike_db = format_args!("{:.2}", spec.max_spike_db),
            "Synthesized"
        );
    }

    if !utmos_scores.is_empty() {
        let mean_u = utmos_scores.iter().sum::<f32>() / utmos_scores.len() as f32;
        let min_u = utmos_scores.iter().copied().fold(f32::MAX, f32::min);
        let mean_sp = spikes.iter().sum::<f32>() / spikes.len().max(1) as f32;
        let mean_iqr = iqrs.iter().sum::<f32>() / iqrs.len().max(1) as f32;
        info!(
            clips = utmos_scores.len(),
            total_gen_s = format_args!("{total_gen_s:.2}"),
            total_wall_s = format_args!("{total_wall_s:.2}"),
            mean_rtf = format_args!("{:.2}x", total_wall_s / total_gen_s.max(1e-3)),
            utmos_mean = format_args!("{mean_u:.3}"),
            utmos_min = format_args!("{min_u:.3}"),
            spike_mean = format_args!("{mean_sp:.2}"),
            iqr_mean = format_args!("{mean_iqr:.1}"),
            "Batch summary"
        );
    }
    Ok(())
}

struct CachedItem {
    mel: Vec<f32>, // [T * 100]
    frames: usize,
    text_ids: Vec<i32>,
}

fn cosine_lr(step: usize, total: usize, warmup: usize, peak: f32) -> f32 {
    if step < warmup {
        peak * ((step + 1) as f32 / warmup.max(1) as f32)
    } else {
        let p =
            ((step - warmup) as f32 / (total.saturating_sub(warmup).max(1)) as f32).clamp(0.0, 1.0);
        peak * (0.05 + 0.95 * 0.5 * (1.0 + (PI * p).cos()))
    }
}

fn run_train_lora(
    model_path: &Path,
    vocab_path: &Path,
    vocos_path: &Path,
    lance_path: &Path,
    out_dir: &Path,
    id_prefixes: &str,
    min_sec: f32,
    max_sec: f32,
    rank: usize,
    alpha: f32,
    steps: usize,
    batch_size: usize,
    grad_accum: usize,
    peak_lr: f32,
    warmup: usize,
    weight_decay: f32,
    grad_clip: f32,
    ema_decay: f32,
    eval_every: usize,
    ref_wav_path: Option<&Path>,
    ref_text: &str,
    eval_json: Option<&Path>,
    utmos_path: Option<&Path>,
    resume_lora: Option<&Path>,
    seed: u64,
) -> Result<()> {
    validate_train_args(
        min_sec,
        max_sec,
        rank,
        alpha,
        steps,
        batch_size,
        grad_accum,
        peak_lr,
        weight_decay,
        grad_clip,
        ema_decay,
    )?;
    fs::create_dir_all(out_dir)?;
    let backend = default_audio_device()?;
    let dev = Device::new(backend.clone())?;
    let tok = F5Tokenizer::load(vocab_path)?;
    let f5_cfg = F5Config {
        text_num_embeds: tok.vocab_size(),
        ..F5Config::default()
    };
    let lora_cfg = LoraConfig { rank, alpha };

    let mut model = F5DiT::load_hf(&dev, model_path, f5_cfg, lora_cfg)?;
    if let Some(rp) = resume_lora {
        model.load_lora(&dev, rp)?;
        info!(resume = %rp.display(), "Resumed LoRA adapter");
    }
    let vocos = Vocos24k::load_auto(&dev, vocos_path)?;
    let utmos = match utmos_path {
        Some(p) => Some(Utmos22::<DefaultAudioBackend>::load(backend.clone(), p)?),
        None => None,
    };

    let lance_uri = lance_path.to_string_lossy();
    let ds = LanceAudioDataset::open(lance_uri.as_ref()).map_err(|e| {
        AudioTrainError::InvalidArg(format!("open Lance {}: {e}", lance_path.display()))
    })?;
    let prefixes: Vec<&str> = id_prefixes
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let min_frames = ((min_sec * TARGET_SR as f32) as usize) / VOCOS_HOP;
    let max_frames = ((max_sec * TARGET_SR as f32) as usize) / VOCOS_HOP;

    let mut items = Vec::new();
    let mut skip_prefix = 0usize;
    let mut skip_text = 0usize;
    let mut skip_dur = 0usize;
    let mut skip_tok = 0usize;
    let total_rows = ds.len();
    for i in 0..total_rows {
        let rec = ds
            .get(i)
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance row {i}: {e}")))?;
        if i < 5 {
            info!(
                row = i,
                id = %rec.id,
                lang = %rec.lang,
                domain = rec.domain,
                sr = rec.sample_rate,
                wav_len = rec.wav_pcm16.len(),
                text_chars = rec.text.chars().count(),
                text = %rec.text.chars().take(32).collect::<String>(),
                "Lance sample preview"
            );
        }
        if !prefixes.is_empty() && !prefixes.iter().any(|p| rec.id.starts_with(p)) {
            skip_prefix += 1;
            continue;
        }
        let text = rec.text.trim();
        if text.is_empty() {
            skip_text += 1;
            continue;
        }
        let sr = if rec.sample_rate == 0 {
            TARGET_SR
        } else {
            rec.sample_rate
        };
        let wav_raw = rec.wav_to_f32();
        let wav = linear_resample(&wav_raw, sr, TARGET_SR);
        let est_frames = wav.len() / VOCOS_HOP + 1;
        if est_frames < min_frames || est_frames > max_frames || wav.len() <= 512 {
            skip_dur += 1;
            continue;
        }
        let rms = (wav.iter().map(|&v| v * v).sum::<f32>() / wav.len() as f32).sqrt();
        let wav_norm: Vec<f32> = if rms > 1e-6 && rms < TARGET_RMS {
            let g = TARGET_RMS / rms;
            wav.into_iter()
                .map(|v| (v * g).clamp(-0.99, 0.99))
                .collect()
        } else {
            wav
        };
        let wav_t = Tensor::from_slice_f32(&dev, &wav_norm, [1, wav_norm.len()])?;
        let mel_t = vocos_mel_f5(&vocos, &wav_t)?;
        let frames = mel_t.dims()[1];
        let mel = mel_t.to_vec_f32()?;
        let text_ids = tok.encode(text);
        if text_ids.is_empty() || text_ids.len() + 2 >= frames {
            skip_tok += 1;
            continue;
        }
        items.push(CachedItem {
            mel,
            frames,
            text_ids,
        });
    }
    info!(
        total_rows,
        kept = items.len(),
        skip_prefix,
        skip_text,
        skip_dur,
        skip_tok,
        "Lance dataset scan summary"
    );
    if items.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "no valid training clips after filtering Lance dataset".into(),
        ));
    }
    info!(
        clips = items.len(),
        rank,
        alpha,
        steps,
        batch_size,
        grad_accum,
        "Cached Lance dataset Log-Mels for pure-Rust F5-TTS LoRA training"
    );

    let trainable = model.freeze_base_for_lora();
    let total_lora_params: usize = trainable.iter().map(|p| p.data().numel()).sum();
    info!(
        lora_tensors = trainable.len(),
        lora_params = total_lora_params,
        "Froze base F5-TTS weights"
    );
    let mut opt = AdamW::new(vec![ParamGroup::new(
        trainable.clone(),
        peak_lr,
        weight_decay,
    )]);

    // Optional shadow EMA parameters stored on device
    let mut ema_shadow: Vec<Tensor<DefaultAudioBackend>> = if ema_decay > 0.0 {
        trainable.iter().map(|p| p.data().clone()).collect()
    } else {
        Vec::new()
    };

    let eval_ctx = match (ref_wav_path, eval_json) {
        (Some(rp), Some(ep)) => {
            let (rw, _) = load_wav_24k_normalized(rp)?;
            let rt = Tensor::from_slice_f32(&dev, &rw, [1, rw.len()])?;
            let rmel = vocos_mel_f5(&vocos, &rt)?;
            let prompts = load_prompts(None, Some(ep.to_path_buf()))?;
            Some((rmel, normalize_ref_text(ref_text), prompts))
        }
        _ => None,
    };

    // Sort by frame length so micro-batches sample length-matched neighbors (minimizes padding)
    items.sort_by_key(|it| it.frames);

    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let t_start = Instant::now();
    let mut ema_loss = 0.0_f32;

    for step in 1..=steps {
        let lr = cosine_lr(step - 1, steps, warmup, peak_lr);
        opt.set_lr(lr);
        opt.zero_grad();

        let mut step_loss = 0.0_f32;
        for _ in 0..grad_accum {
            if cursor >= order.len() {
                order.shuffle(&mut rng);
                cursor = 0;
            }
            let anchor = order[cursor];
            cursor += 1;
            let mut batch_idx = Vec::with_capacity(batch_size);
            batch_idx.push(anchor);
            let lo = anchor.saturating_sub(12);
            let hi = (anchor + 12).min(items.len() - 1);
            for _ in 1..batch_size {
                let pick = if hi > lo {
                    let span = hi - lo + 1;
                    let mut cand = lo + (cursor + batch_idx.len() * 7) % span;
                    if cand == anchor && span > 1 {
                        cand = lo + (cand - lo + 1) % span;
                    }
                    cand
                } else {
                    anchor
                };
                batch_idx.push(pick);
            }
            let max_t = batch_idx
                .iter()
                .map(|&i| items[i].frames)
                .max()
                .unwrap_or(16);
            let mut mel_buf = vec![MEL_LOG_FLOOR; batch_size * max_t * VOCOS_NMELS];
            let mut text_batch = Vec::with_capacity(batch_size);
            let mut valid_lens = Vec::with_capacity(batch_size);
            for (bi, &idx) in batch_idx.iter().enumerate() {
                let it = &items[idx];
                let dst = &mut mel_buf
                    [bi * max_t * VOCOS_NMELS..bi * max_t * VOCOS_NMELS + it.frames * VOCOS_NMELS];
                dst.copy_from_slice(&it.mel);
                text_batch.push(it.text_ids.clone());
                valid_lens.push(it.frames);
            }
            let target_mel =
                Tensor::from_slice_f32(&dev, &mel_buf, [batch_size, max_t, VOCOS_NMELS])?;
            let raw_loss =
                model.cfm_infill_loss(&target_mel, &text_batch, &valid_lens, &mut rng)?;
            let scaled_loss = if grad_accum > 1 {
                raw_loss.mul_scalar(1.0 / grad_accum as f32)?
            } else {
                raw_loss
            };
            step_loss += scaled_loss.data().item_f32()?;
            scaled_loss.backward()?;
        }

        let gnorm = clip_grad_norm(&trainable, grad_clip)
            .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;
        opt.step()
            .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;

        if ema_decay > 0.0 {
            let one_minus = 1.0 - ema_decay;
            for (sh, p) in ema_shadow.iter_mut().zip(trainable.iter()) {
                let updated = sh
                    .mul_scalar(ema_decay)?
                    .add(&p.data().mul_scalar(one_minus)?)?;
                *sh = updated;
            }
        }

        ema_loss = if step == 1 {
            step_loss
        } else {
            0.95 * ema_loss + 0.05 * step_loss
        };

        if step == 1 || step % 10 == 0 || step == steps {
            let ms = t_start.elapsed().as_secs_f32() * 1000.0 / step as f32;
            info!(
                step,
                steps,
                loss = format_args!("{step_loss:.4}"),
                ema = format_args!("{ema_loss:.4}"),
                gnorm = format_args!("{gnorm:.3}"),
                lr = format_args!("{lr:.2e}"),
                ms_per_step = format_args!("{ms:.0}"),
                "F5-TTS LoRA step"
            );
        }

        let is_final = step == steps;
        let run_periodic = eval_every > 0 && step.is_multiple_of(eval_every);
        let run_eval = eval_every > 0 && (run_periodic || is_final);
        if run_periodic || is_final {
            // Temporarily swap in EMA shadow weights for checkpointing + eval
            let backup: Vec<Tensor<DefaultAudioBackend>> = if !ema_shadow.is_empty() {
                let prev = trainable.iter().map(|p| p.data().clone()).collect();
                for (p, sh) in trainable.iter().zip(ema_shadow.iter()) {
                    p.set_data(sh.clone());
                }
                prev
            } else {
                Vec::new()
            };

            let ckpt_path = out_dir.join(format!("lora_step_{step:05}.safetensors"));
            model.save_lora(&ckpt_path)?;
            let latest_path = out_dir.join("lora_latest.safetensors");
            fs::copy(&ckpt_path, &latest_path)?;

            if run_eval && let Some((ref rmel, ref rtxt, ref prompts)) = eval_ctx {
                model.prepare_for_eval(true)?;
                let eval_dir = out_dir.join(format!("eval_step_{step:05}"));
                fs::create_dir_all(&eval_dir)?;
                let mut us = Vec::new();
                for (pi, pr) in prompts.iter().enumerate() {
                    let (wav, _, _, _) = synthesize_f5_clip(
                        &dev,
                        &model,
                        &vocos,
                        &tok,
                        rmel,
                        rtxt,
                        &pr.text,
                        16,
                        true,
                        2.0,
                        -1.0,
                        1.0,
                        42 + pi as u64,
                    )?;
                    let wav_path = safe_eval_wav_path(&eval_dir, &pr.id)?;
                    write_wav_24k(&wav_path, &wav)?;
                    if let Some(ref m) = utmos {
                        let w16 = verify::resample_to_16k(&wav, TARGET_SR)?;
                        us.push(m.score_16k(&w16)?);
                    }
                }
                model.unmerge_for_training()?;
                if !us.is_empty() {
                    let mu = us.iter().sum::<f32>() / us.len() as f32;
                    let mn = us.iter().copied().fold(f32::MAX, f32::min);
                    info!(
                        step,
                        utmos_mean = format_args!("{mu:.3}"),
                        utmos_min = format_args!("{mn:.3}"),
                        dir = %eval_dir.display(),
                        "Saved LoRA eval samples"
                    );
                }
            }

            if !backup.is_empty() {
                for (p, b) in trainable.iter().zip(backup) {
                    p.set_data(b);
                }
            }
        }
    }
    Ok(())
}

fn run_distill_lora(
    model_path: &Path,
    vocab_path: &Path,
    vocos_path: &Path,
    teacher_lora: Option<&Path>,
    lance_path: &Path,
    out_dir: &Path,
    id_prefixes: &str,
    min_sec: f32,
    max_sec: f32,
    rank: usize,
    alpha: f32,
    student_steps: usize,
    teacher_substeps: usize,
    teacher_cfg: f32,
    sway: f32,
    use_epss: bool,
    steps: usize,
    batch_size: usize,
    grad_accum: usize,
    peak_lr: f32,
    warmup: usize,
    weight_decay: f32,
    grad_clip: f32,
    ema_decay: f32,
    eval_every: usize,
    ref_wav_path: Option<&Path>,
    ref_text: &str,
    eval_json: Option<&Path>,
    utmos_path: Option<&Path>,
    resume_lora: Option<&Path>,
    seed: u64,
) -> Result<()> {
    validate_train_args(
        min_sec,
        max_sec,
        rank,
        alpha,
        steps,
        batch_size,
        grad_accum,
        peak_lr,
        weight_decay,
        grad_clip,
        ema_decay,
    )?;
    if student_steps == 0 || teacher_substeps == 0 || !teacher_cfg.is_finite() || teacher_cfg < 0.0
    {
        return Err(AudioTrainError::InvalidArg(format!(
            "invalid distillation params: student_steps={student_steps}, \
             teacher_substeps={teacher_substeps}, teacher_cfg={teacher_cfg}"
        )));
    }
    fs::create_dir_all(out_dir)?;
    let backend = default_audio_device()?;
    let dev = Device::new(backend.clone())?;
    let tok = F5Tokenizer::load(vocab_path)?;
    let f5_cfg = F5Config {
        text_num_embeds: tok.vocab_size(),
        ..F5Config::default()
    };
    let lora_cfg = LoraConfig { rank, alpha };

    // 1. Frozen BF16 NAX Teacher (~680 MB VRAM)
    let mut teacher = F5DiT::load_hf(&dev, model_path, f5_cfg.clone(), lora_cfg)?;
    if let Some(tl) = teacher_lora {
        teacher.load_lora(&dev, tl)?;
        info!(teacher_lora = %tl.display(), "Loaded teacher LoRA");
    }
    teacher.prepare_for_inference(true)?;
    info!(
        student_steps,
        teacher_substeps, teacher_cfg, "Prepared frozen BF16 NAX teacher"
    );

    // 2. Trainable FP32 Student LoRA (warm-started from resume_lora or teacher_lora)
    let mut student = F5DiT::load_hf(&dev, model_path, f5_cfg, lora_cfg)?;
    if let Some(rp) = resume_lora {
        student.load_lora(&dev, rp)?;
        info!(resume = %rp.display(), "Resumed student LoRA");
    } else if let Some(tl) = teacher_lora {
        student.load_lora(&dev, tl)?;
        info!(init = %tl.display(), "Warm-started student LoRA from teacher LoRA");
    }

    let vocos = Vocos24k::load_auto(&dev, vocos_path)?;
    let utmos = match utmos_path {
        Some(p) => Some(Utmos22::<DefaultAudioBackend>::load(backend.clone(), p)?),
        None => None,
    };

    let lance_uri = lance_path.to_string_lossy();
    let ds = LanceAudioDataset::open(lance_uri.as_ref()).map_err(|e| {
        AudioTrainError::InvalidArg(format!("open Lance {}: {e}", lance_path.display()))
    })?;
    let prefixes: Vec<&str> = id_prefixes
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let min_frames = ((min_sec * TARGET_SR as f32) as usize) / VOCOS_HOP;
    let max_frames = ((max_sec * TARGET_SR as f32) as usize) / VOCOS_HOP;

    let mut items = Vec::new();
    for i in 0..ds.len() {
        let rec = ds
            .get(i)
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance row {i}: {e}")))?;
        if !prefixes.is_empty() && !prefixes.iter().any(|p| rec.id.starts_with(p)) {
            continue;
        }
        let text = rec.text.trim();
        if text.is_empty() {
            continue;
        }
        let sr = if rec.sample_rate == 0 {
            TARGET_SR
        } else {
            rec.sample_rate
        };
        let wav = linear_resample(&rec.wav_to_f32(), sr, TARGET_SR);
        let est_frames = wav.len() / VOCOS_HOP + 1;
        if est_frames < min_frames || est_frames > max_frames || wav.len() <= 512 {
            continue;
        }
        let rms = (wav.iter().map(|&v| v * v).sum::<f32>() / wav.len() as f32).sqrt();
        let wav_norm: Vec<f32> = if rms > 1e-6 && rms < TARGET_RMS {
            let g = TARGET_RMS / rms;
            wav.into_iter()
                .map(|v| (v * g).clamp(-0.99, 0.99))
                .collect()
        } else {
            wav
        };
        let wav_t = Tensor::from_slice_f32(&dev, &wav_norm, [1, wav_norm.len()])?;
        let mel_t = vocos_mel_f5(&vocos, &wav_t)?;
        let frames = mel_t.dims()[1];
        let mel = mel_t.to_vec_f32()?;
        let text_ids = tok.encode(text);
        if text_ids.is_empty() || text_ids.len() + 2 >= frames {
            continue;
        }
        items.push(CachedItem {
            mel,
            frames,
            text_ids,
        });
    }
    if items.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "no valid clips after filtering Lance dataset for distillation".into(),
        ));
    }
    info!(
        clips = items.len(),
        student_steps,
        teacher_substeps,
        teacher_cfg,
        steps,
        batch_size,
        grad_accum,
        "Cached Lance dataset for CFG-baked few-step F5-TTS LoRA distillation"
    );

    let trainable = student.freeze_base_for_lora();
    let mut opt = AdamW::new(vec![ParamGroup::new(
        trainable.clone(),
        peak_lr,
        weight_decay,
    )]);
    let mut ema_shadow: Vec<Tensor<DefaultAudioBackend>> = if ema_decay > 0.0 {
        trainable.iter().map(|p| p.data().clone()).collect()
    } else {
        Vec::new()
    };

    let eval_ctx = match (ref_wav_path, eval_json) {
        (Some(rp), Some(ep)) => {
            let (rw, _) = load_wav_24k_normalized(rp)?;
            let rt = Tensor::from_slice_f32(&dev, &rw, [1, rw.len()])?;
            let rmel = vocos_mel_f5(&vocos, &rt)?;
            let prompts = load_prompts(None, Some(ep.to_path_buf()))?;
            Some((rmel, normalize_ref_text(ref_text), prompts))
        }
        _ => None,
    };

    items.sort_by_key(|it| it.frames);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let t_start = Instant::now();
    let mut ema_loss = 0.0_f32;

    for step in 1..=steps {
        let lr = cosine_lr(step - 1, steps, warmup, peak_lr);
        opt.set_lr(lr);
        opt.zero_grad();

        let mut step_loss = 0.0_f32;
        for _ in 0..grad_accum {
            if cursor >= order.len() {
                order.shuffle(&mut rng);
                cursor = 0;
            }
            let anchor = order[cursor];
            cursor += 1;
            let mut batch_idx = Vec::with_capacity(batch_size);
            batch_idx.push(anchor);
            let lo = anchor.saturating_sub(12);
            let hi = (anchor + 12).min(items.len() - 1);
            for _ in 1..batch_size {
                let pick = if hi > lo {
                    let span = hi - lo + 1;
                    let mut cand = lo + (cursor + batch_idx.len() * 7) % span;
                    if cand == anchor && span > 1 {
                        cand = lo + (cand - lo + 1) % span;
                    }
                    cand
                } else {
                    anchor
                };
                batch_idx.push(pick);
            }
            let max_t = batch_idx
                .iter()
                .map(|&i| items[i].frames)
                .max()
                .unwrap_or(16);
            let mut mel_buf = vec![MEL_LOG_FLOOR; batch_size * max_t * VOCOS_NMELS];
            let mut text_batch = Vec::with_capacity(batch_size);
            let mut valid_lens = Vec::with_capacity(batch_size);
            for (bi, &idx) in batch_idx.iter().enumerate() {
                let it = &items[idx];
                let dst = &mut mel_buf
                    [bi * max_t * VOCOS_NMELS..bi * max_t * VOCOS_NMELS + it.frames * VOCOS_NMELS];
                dst.copy_from_slice(&it.mel);
                text_batch.push(it.text_ids.clone());
                valid_lens.push(it.frames);
            }
            let target_mel =
                Tensor::from_slice_f32(&dev, &mel_buf, [batch_size, max_t, VOCOS_NMELS])?;
            let raw_loss = student.cfm_distill_loss(
                &teacher,
                &target_mel,
                &text_batch,
                &valid_lens,
                student_steps,
                teacher_substeps,
                teacher_cfg,
                sway,
                use_epss,
                &mut rng,
            )?;
            let scaled_loss = if grad_accum > 1 {
                raw_loss.mul_scalar(1.0 / grad_accum as f32)?
            } else {
                raw_loss
            };
            step_loss += scaled_loss.data().item_f32()?;
            scaled_loss.backward()?;
        }

        let gnorm = clip_grad_norm(&trainable, grad_clip)
            .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;
        opt.step()
            .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;

        if ema_decay > 0.0 {
            let one_minus = 1.0 - ema_decay;
            for (sh, p) in ema_shadow.iter_mut().zip(trainable.iter()) {
                let updated = sh
                    .mul_scalar(ema_decay)?
                    .add(&p.data().mul_scalar(one_minus)?)?;
                *sh = updated;
            }
        }
        ema_loss = if step == 1 {
            step_loss
        } else {
            0.95 * ema_loss + 0.05 * step_loss
        };

        if step == 1 || step % 10 == 0 || step == steps {
            let ms = t_start.elapsed().as_secs_f32() * 1000.0 / step as f32;
            info!(
                step,
                steps,
                loss = format_args!("{step_loss:.4}"),
                ema = format_args!("{ema_loss:.4}"),
                gnorm = format_args!("{gnorm:.3}"),
                lr = format_args!("{lr:.2e}"),
                ms_per_step = format_args!("{ms:.0}"),
                "F5-TTS Distill-LoRA step"
            );
        }

        let is_final = step == steps;
        let run_periodic = eval_every > 0 && step.is_multiple_of(eval_every);
        let run_eval = eval_every > 0 && (run_periodic || is_final);
        if run_periodic || is_final {
            let backup: Vec<Tensor<DefaultAudioBackend>> = if !ema_shadow.is_empty() {
                let prev = trainable.iter().map(|p| p.data().clone()).collect();
                for (p, sh) in trainable.iter().zip(ema_shadow.iter()) {
                    p.set_data(sh.clone());
                }
                prev
            } else {
                Vec::new()
            };

            let ckpt_path = out_dir.join(format!("distill_lora_step_{step:05}.safetensors"));
            student.save_lora(&ckpt_path)?;
            let latest_path = out_dir.join("distill_lora_latest.safetensors");
            fs::copy(&ckpt_path, &latest_path)?;

            if run_eval && let Some((ref rmel, ref rtxt, ref prompts)) = eval_ctx {
                student.prepare_for_eval(true)?;
                let eval_dir = out_dir.join(format!("eval_step_{step:05}"));
                fs::create_dir_all(&eval_dir)?;
                let mut us = Vec::new();
                for (pi, pr) in prompts.iter().enumerate() {
                    let (wav, _, _, _) = synthesize_f5_clip(
                        &dev,
                        &student,
                        &vocos,
                        &tok,
                        rmel,
                        rtxt,
                        &pr.text,
                        student_steps,
                        use_epss,
                        0.0, // CFG-baked B=1 fast student!
                        sway,
                        1.0,
                        42 + pi as u64,
                    )?;
                    let wav_path = safe_eval_wav_path(&eval_dir, &pr.id)?;
                    write_wav_24k(&wav_path, &wav)?;
                    if let Some(ref m) = utmos {
                        let w16 = verify::resample_to_16k(&wav, TARGET_SR)?;
                        us.push(m.score_16k(&w16)?);
                    }
                }
                student.unmerge_for_training()?;
                if !us.is_empty() {
                    let mu = us.iter().sum::<f32>() / us.len() as f32;
                    let mn = us.iter().copied().fold(f32::MAX, f32::min);
                    info!(
                        step,
                        student_steps,
                        utmos_mean = format_args!("{mu:.3}"),
                        utmos_min = format_args!("{mn:.3}"),
                        dir = %eval_dir.display(),
                        "Saved distilled few-step eval samples (cfg=0.0, B=1)"
                    );
                }
            }

            if !backup.is_empty() {
                for (p, b) in trainable.iter().zip(backup) {
                    p.set_data(b);
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Command::SmokeTest { bench_seq } => run_smoke_test(bench_seq),
        Command::PackLance {
            manifest,
            extra_clip,
            speaker,
            out_lance,
        } => run_pack_lance(&manifest, &extra_clip, &speaker, &out_lance),
        Command::Infer {
            model,
            vocab,
            vocos,
            lora,
            lora_rank,
            lora_alpha,
            ref_wav,
            ref_text,
            text,
            eval_json,
            out_dir,
            steps,
            epss,
            cfg,
            cfg_skip_tail,
            tea_cache_thresh,
            sway,
            speed,
            fp32,
            seed,
            utmos,
        } => {
            let prompts = load_prompts(text, eval_json)?;
            run_infer(
                &model,
                &vocab,
                &vocos,
                lora.as_deref(),
                lora_rank,
                lora_alpha,
                &ref_wav,
                &ref_text,
                &prompts,
                &out_dir,
                steps,
                epss,
                cfg,
                cfg_skip_tail,
                tea_cache_thresh,
                sway,
                speed,
                !fp32,
                seed,
                utmos.as_deref(),
            )
        }
        Command::TrainLora {
            model,
            vocab,
            vocos,
            lance,
            out_dir,
            id_prefixes,
            min_sec,
            max_sec,
            rank,
            alpha,
            steps,
            batch_size,
            grad_accum,
            lr,
            warmup,
            weight_decay,
            grad_clip,
            ema_decay,
            eval_every,
            ref_wav,
            ref_text,
            eval_json,
            utmos,
            resume_lora,
            seed,
        } => run_train_lora(
            &model,
            &vocab,
            &vocos,
            &lance,
            &out_dir,
            &id_prefixes,
            min_sec,
            max_sec,
            rank,
            alpha,
            steps,
            batch_size,
            grad_accum,
            lr,
            warmup,
            weight_decay,
            grad_clip,
            ema_decay,
            eval_every,
            ref_wav.as_deref(),
            &ref_text,
            eval_json.as_deref(),
            utmos.as_deref(),
            resume_lora.as_deref(),
            seed,
        ),
        Command::DistillLora {
            model,
            vocab,
            vocos,
            teacher_lora,
            lance,
            out_dir,
            id_prefixes,
            min_sec,
            max_sec,
            rank,
            alpha,
            student_steps,
            teacher_substeps,
            teacher_cfg,
            sway,
            epss,
            steps,
            batch_size,
            grad_accum,
            lr,
            warmup,
            weight_decay,
            grad_clip,
            ema_decay,
            eval_every,
            ref_wav,
            ref_text,
            eval_json,
            utmos,
            resume_lora,
            seed,
        } => run_distill_lora(
            &model,
            &vocab,
            &vocos,
            teacher_lora.as_deref(),
            &lance,
            &out_dir,
            &id_prefixes,
            min_sec,
            max_sec,
            rank,
            alpha,
            student_steps,
            teacher_substeps,
            teacher_cfg,
            sway,
            epss,
            steps,
            batch_size,
            grad_accum,
            lr,
            warmup,
            weight_decay,
            grad_clip,
            ema_decay,
            eval_every,
            ref_wav.as_deref(),
            &ref_text,
            eval_json.as_deref(),
            utmos.as_deref(),
            resume_lora.as_deref(),
            seed,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_prompt_id_and_safe_eval_wav_path() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let ok = safe_eval_wav_path(dir.path(), "01_cpu_en-zh")?;
        assert!(ok.ends_with("01_cpu_en-zh.wav"));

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
            assert!(
                validate_prompt_id(bad).is_err(),
                "expected invalid prompt id to be rejected: {bad:?}"
            );
            assert!(
                safe_eval_wav_path(dir.path(), bad).is_err(),
                "expected invalid path to be rejected: {bad:?}"
            );
        }

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir()?;
            let target = outside.path().join("outside.wav");
            fs::write(&target, b"keep")?;
            let link = dir.path().join("linked.wav");
            std::os::unix::fs::symlink(&target, &link)?;
            assert!(
                safe_eval_wav_path(dir.path(), "linked").is_err(),
                "symlink target inside out_dir must be rejected"
            );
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
        assert!(Cli::try_parse_from(base_train).is_ok());

        for flag in ["--batch-size", "--grad-accum", "--steps", "--rank"] {
            let mut args = base_train.to_vec();
            args.push(flag);
            args.push("0");
            assert!(
                Cli::try_parse_from(args).is_err(),
                "CLI must reject {flag} 0"
            );
        }

        assert!(
            validate_train_args(1.0, 12.0, 16, 32.0, 100, 0, 4, 1e-4, 0.01, 1.0, 0.995).is_err()
        );
        assert!(
            validate_train_args(1.0, 12.0, 16, 32.0, 100, 2, 0, 1e-4, 0.01, 1.0, 0.995).is_err()
        );
        assert!(validate_train_args(1.0, 12.0, 16, 32.0, 0, 2, 4, 1e-4, 0.01, 1.0, 0.995).is_err());
        assert!(validate_train_args(1.0, 12.0, 16, 32.0, 100, 2, 4, 1e-4, 0.01, 1.0, 1.0).is_err());
        assert!(
            validate_train_args(1.0, 12.0, 16, 32.0, 100, 2, 4, 1e-4, 0.01, 1.0, 0.995).is_ok()
        );

        assert!(validate_infer_args(0, 2.0, -1.0, 1.0, false, 16, 32.0).is_err());
        assert!(validate_infer_args(16, 2.0, -1.0, 0.0, false, 16, 32.0).is_err());
        assert!(validate_infer_args(16, 2.0, -1.0, 1.0, true, 0, 32.0).is_err());
        assert!(validate_infer_args(16, 2.0, -1.0, 1.0, true, 16, 32.0).is_ok());
    }
}
