//! Pure-Rust GPU `Chotu-TTS v0.3` CLI: `smoke-test`, `parity`, `infer`, `pack-lance`, `train`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{fs, path::PathBuf};

use clap::{Parser, Subcommand};
use safetensors::SafeTensors;
use serde::Deserialize;
use tensa_audio_train::{AudioTrainError, Result, default_audio_device, write_wav_24k};
use tensa_autograd::GradModeGuard;
use tensa_chotu_tts::{
    ChotuSample, ChotuTrainConfig, ChotuV03Predictor, ChotuV03Vocoder, FeatureExtractor80Hz,
    PredictorConfig, VocoderConfig, read_chotu_lance, run_smoke_test, train_chotu,
    write_chotu_lance,
};
use tensa_tensor::Device;
use tracing::info;

#[derive(Parser)]
#[command(
    name = "tensa-chotu-tts",
    about = "Pure-Rust GPU Chotu-TTS v0.3 inference, parity check, Lance packing, and 3-stage \
             training"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Runs Gate-3 smoke test (data hygiene, Stage 1/3 forward+backward, safetensors round-trip).
    SmokeTest,

    /// Checks numerical forward parity against a PyTorch reference JSON dump.
    Parity {
        /// Official or trained `chotu_tts_v0_3.safetensors` (`pred.*` + `voc.*`).
        #[arg(long)]
        weights: PathBuf,
        /// Reference JSON containing `ids`, `spk_id`, `durs`, `lf0`, `wav`.
        #[arg(long)]
        golden: PathBuf,
        /// Maximum allowed waveform abs diff (`1e-3`).
        #[arg(long, default_value_t = 1e-3)]
        max_wav_diff: f32,
    },

    /// Synthesizes 24 kHz mono audio from comma-separated phoneme IDs.
    Infer {
        /// Checkpoint `.safetensors` (`pred.*` + `voc.*`).
        #[arg(long)]
        weights: PathBuf,
        /// Optional JSON config file (`predictor_config` / `vocoder_config`).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Comma-separated phoneme IDs (e.g. `0,53,51,0`).
        #[arg(long)]
        ids: String,
        /// Speaker index (`0..num_speakers`).
        #[arg(long, default_value_t = 0)]
        spk: i32,
        /// Output 24 kHz WAV file path.
        #[arg(long)]
        out: PathBuf,
    },

    /// Extracts 80 Hz acoustic features from a JSONL manifest and packs a columnar Lance dataset.
    PackLance {
        /// Input JSONL manifest (`id, text, lang, speaker, spk_id, audio_path, ids, durs`, plus
        /// optional `teacher_features` `.safetensors` path for exact teacher feature
        /// distillation).
        #[arg(long)]
        manifest: PathBuf,
        /// Output Lance dataset directory (`*.lance`).
        #[arg(long)]
        out_lance: PathBuf,
        /// Apply conservative spectral-ratio voicing gate on top of YIN F0 (default `false`).
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        spectral_voicing_gate: bool,
        /// Optional fixed log-RMS energy mean for non-teacher rows (matches reference corpus
        /// scale without shifting teacher-distilled rows).
        #[arg(long)]
        energy_mean: Option<f32>,
        /// Optional fixed log-RMS energy std for non-teacher rows.
        #[arg(long)]
        energy_std: Option<f32>,
    },

    /// Runs Stage 1, 2, or 3 training over a Lance dataset.
    Train {
        /// Input Lance dataset path or URI.
        #[arg(long)]
        lance: String,
        /// Training stage (`1` = duration, `2` = decoder, `3` = end-to-end).
        #[arg(long)]
        stage: u8,
        /// Output directory for checkpoints and logs.
        #[arg(long)]
        out_dir: PathBuf,
        /// Total optimization steps.
        #[arg(long, default_value_t = 2000)]
        steps: usize,
        /// Batch size.
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        /// 80 Hz crop frames (`96` for Stage 1/2, `64` for Stage 3).
        #[arg(long, default_value_t = 64)]
        crop_frames: usize,
        /// Number of speakers in `voice_table`.
        #[arg(long, default_value_t = 16)]
        num_speakers: usize,
        /// Base learning rate.
        #[arg(long, default_value_t = 1e-4)]
        lr: f32,
        /// Stage 3 vocoder LR multiplier.
        #[arg(long, default_value_t = 0.25)]
        lr_voc_mult: f32,
        /// Stage 3 discriminator LR.
        #[arg(long, default_value_t = 2e-4)]
        lr_d: f32,
        /// Detach `log_f0` entering vocoder in Stage 3.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        detach_lf0: bool,
        /// Detach `bap` entering vocoder in Stage 3 to protect harmonic voicing from noise hijack.
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        detach_bap: bool,
        /// Unfreeze `emb` + `encoder` + `voice_table` in Stage 2 (required for new languages /
        /// speakers) and `voice_table` in Stage 3.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        unfreeze_all: bool,
        /// Warm-start checkpoint `.safetensors`.
        #[arg(long)]
        init_weights: Option<PathBuf>,
        /// Optional WeSpeaker ResNet34 safetensors for Stage 3 WSS loss.
        #[arg(long)]
        wespeaker: Option<PathBuf>,
        /// Stage 3 WeSpeaker WSS weight.
        #[arg(long, default_value_t = 2.0)]
        w_wss: f32,
        /// Stage 3 predictor feature loss weight.
        #[arg(long, default_value_t = 1.0)]
        w_pred: f32,
        /// Stage 3 Log-Mel L1 loss weight.
        #[arg(long, default_value_t = 15.0)]
        w_mel: f32,
        /// Stage 3 Multi-Resolution STFT L1 loss weight.
        #[arg(long, default_value_t = 1.0)]
        w_spec: f32,
        /// Stage 3 adversarial loss weight.
        #[arg(long, default_value_t = 1.0)]
        w_adv: f32,
        /// Stage 3 discriminator feature-matching loss weight.
        #[arg(long, default_value_t = 2.0)]
        w_fm: f32,
        /// Equal-weight language bucket sampling across `sample.lang`.
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        balanced_lang: bool,
        /// Freeze vocoder weights in Stage 3 while backpropagating gradients into predictor.
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        freeze_vocoder: bool,
        /// Direct log spectral envelope L1 weight (`mcep @ phi_syn`).
        #[arg(long, default_value_t = 1.5)]
        w_env: f32,
        /// Temporal-delta log spectral envelope L1 weight.
        #[arg(long, default_value_t = 0.75)]
        w_denv: f32,
        /// Dedicated `delta_std_loss` weight on low-order cepstra `c0..c5`.
        #[arg(long, default_value_t = 2.5)]
        w_low_mcep: f32,
        /// Full 48-dim standardized `mcep` temporal-delta + std sharpening weight.
        #[arg(long, default_value_t = 0.75)]
        w_mcep_delta: f32,
        /// Bounded latent L2 regularizer weight on non-teacher samples (`latent_mask == 0`).
        #[arg(long, default_value_t = 0.02)]
        w_latent_non_teacher: f32,
        /// Temporal-delta smoothness regularizer on non-teacher latents (`latent_mask == 0`).
        #[arg(long, default_value_t = 0.0)]
        w_latent_delta: f32,
        /// Voiced log-F0 delta+std loss weight.
        #[arg(long, default_value_t = 1.0)]
        w_lf0: f32,
        /// Energy delta+std loss weight.
        #[arg(long, default_value_t = 0.5)]
        w_energy: f32,
        /// Band aperiodicity (BAP) L1 loss weight.
        #[arg(long, default_value_t = 0.75)]
        w_bap: f32,
        /// Apply WSS every N steps.
        #[arg(long, default_value_t = 4)]
        wss_every: usize,
        /// Optional UTMOS22 safetensors for held-out MOS eval.
        #[arg(long)]
        utmos: Option<PathBuf>,
        /// Comma-separated speaker names list.
        #[arg(long, default_value = "")]
        voices: String,
        /// Logging interval.
        #[arg(long, default_value_t = 25)]
        log_every: usize,
        /// Eval interval.
        #[arg(long, default_value_t = 250)]
        eval_every: usize,
        /// Checkpoint save interval.
        #[arg(long, default_value_t = 250)]
        save_every: usize,
        /// RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

#[derive(Deserialize)]
struct GoldenRef {
    predictor_config: PredictorConfig,
    vocoder_config: VocoderConfig,
    ids: Vec<i32>,
    spk_id: i32,
    durs: Vec<usize>,
    lf0: Vec<f32>,
    wav: Vec<f32>,
}

#[derive(Deserialize)]
struct ManifestRow {
    id: String,
    text: String,
    lang: String,
    speaker: String,
    spk_id: u32,
    audio_path: PathBuf,
    ids: Vec<i32>,
    durs: Vec<i32>,
    #[serde(default)]
    teacher_features: Option<PathBuf>,
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .map_err(|_| AudioTrainError::InvalidArg(format!("missing teacher tensor `{name}`")))?;
    let raw = view.data();
    if !raw.len().is_multiple_of(4) {
        return Err(AudioTrainError::InvalidArg(format!(
            "teacher tensor `{name}` byte length not divisible by 4"
        )));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

fn read_wav_mono_24k(path: &PathBuf) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| AudioTrainError::InvalidArg(format!("wav open {}: {e}", path.display())))?;
    let spec = reader.spec();
    if spec.sample_rate != 24_000 {
        return Err(AudioTrainError::InvalidArg(format!(
            "{}: expected 24000 Hz, got {}",
            path.display(),
            spec.sample_rate
        )));
    }
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| AudioTrainError::InvalidArg(format!("wav read: {e}")))?,
        hound::SampleFormat::Int => {
            let max_v = ((1_i64 << (spec.bits_per_sample - 1)) - 1) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_v))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| AudioTrainError::InvalidArg(format!("wav read: {e}")))?
        }
    };
    if ch == 1 {
        return Ok(raw);
    }
    Ok(raw
        .chunks_exact(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect())
}

fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let backend = default_audio_device()?;
    let dev = Device::new(backend)?;

    match cli.cmd {
        Command::SmokeTest => run_smoke_test(&dev),
        Command::Parity {
            weights,
            golden,
            max_wav_diff,
        } => {
            let g: GoldenRef = serde_json::from_str(&fs::read_to_string(&golden)?)
                .map_err(|e| AudioTrainError::InvalidArg(format!("golden parse: {e}")))?;
            let bytes = fs::read(&weights)?;
            let st = SafeTensors::deserialize(&bytes)
                .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors: {e}")))?;
            let pred = ChotuV03Predictor::new(&dev, g.predictor_config)?;
            let voc = ChotuV03Vocoder::new(&dev, g.vocoder_config)?;
            pred.load_safetensors(&dev, &st, "pred", false)?;
            voc.load_safetensors(&dev, &st, "voc")?;

            let _ng = GradModeGuard::no_grad();
            let (durs, out) = pred.infer_single(&dev, &g.ids, g.spk_id)?;
            if durs != g.durs {
                return Err(AudioTrainError::InvalidArg(format!(
                    "duration mismatch: got {durs:?} vs ref {:?}",
                    g.durs
                )));
            }
            let lf0 = out.lf0.data().to_vec_f32()?;
            let max_lf0 = lf0
                .iter()
                .zip(g.lf0.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let wav = voc
                .forward(
                    &out.lf0,
                    &out.voi,
                    &out.mcep,
                    &out.bap,
                    &out.latent,
                    &out.energy,
                    &out.dec_spk,
                    true,
                )?
                .data()
                .to_vec_f32()?;
            let n = wav.len().min(g.wav.len());
            let mut max_w = 0.0_f32;
            let mut sum_ab = 0.0_f64;
            let mut sum_a2 = 0.0_f64;
            let mut sum_b2 = 0.0_f64;
            for i in 0..n {
                max_w = max_w.max((wav[i] - g.wav[i]).abs());
                let a = f64::from(wav[i]);
                let b = f64::from(g.wav[i]);
                sum_ab += a * b;
                sum_a2 += a * a;
                sum_b2 += b * b;
            }
            let corr = sum_ab / (sum_a2.sqrt() * sum_b2.sqrt()).max(1e-12);
            info!(
                durs_exact = true,
                max_lf0_diff = max_lf0,
                max_wav_diff = max_w,
                wav_corr = corr,
                samples = n,
                "Chotu-TTS v0.3 PyTorch parity result"
            );
            if max_w > max_wav_diff || corr < 0.9999 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "parity failed: max_wav_diff={max_w:.6} (limit {max_wav_diff}), corr={corr:.6}"
                )));
            }
            Ok(())
        }
        Command::Infer {
            weights,
            config,
            ids,
            spk,
            out,
        } => {
            let (pred_cfg, voc_cfg) = if let Some(cpath) = config {
                let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&cpath)?)
                    .map_err(|e| AudioTrainError::InvalidArg(format!("config parse: {e}")))?;
                let pc: PredictorConfig =
                    serde_json::from_value(v["predictor_config"].clone()).unwrap_or_default();
                let vc: VocoderConfig =
                    serde_json::from_value(v["vocoder_config"].clone()).unwrap_or_default();
                (pc, vc)
            } else {
                (PredictorConfig::default(), VocoderConfig::default())
            };
            let bytes = fs::read(&weights)?;
            let st = SafeTensors::deserialize(&bytes)
                .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors: {e}")))?;
            let pred = ChotuV03Predictor::new(&dev, pred_cfg)?;
            let voc = ChotuV03Vocoder::new(&dev, voc_cfg)?;
            pred.load_safetensors(&dev, &st, "pred", false)?;
            voc.load_safetensors(&dev, &st, "voc")?;
            let id_vec: Vec<i32> = ids
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<i32>()
                        .map_err(|e| AudioTrainError::InvalidArg(format!("bad id `{s}`: {e}")))
                })
                .collect::<Result<_>>()?;
            let _ng = GradModeGuard::no_grad();
            let (durs, out_p) = pred.infer_single(&dev, &id_vec, spk)?;
            let wav = voc
                .forward(
                    &out_p.lf0,
                    &out_p.voi,
                    &out_p.mcep,
                    &out_p.bap,
                    &out_p.latent,
                    &out_p.energy,
                    &out_p.dec_spk,
                    true,
                )?
                .data()
                .to_vec_f32()?;
            write_wav_24k(&out, &wav)?;
            info!(
                frames = durs.iter().sum::<usize>(),
                samples = wav.len(),
                out = %out.display(),
                "Synthesized 24 kHz audio"
            );
            Ok(())
        }
        Command::PackLance {
            manifest,
            out_lance,
            spectral_voicing_gate,
            energy_mean,
            energy_std,
        } => {
            let content = fs::read_to_string(&manifest)?;
            let ext = FeatureExtractor80Hz::new();
            let mut raw_samples = Vec::new();
            let mut is_teacher_row = Vec::new();
            let mut non_teacher_eng = Vec::new();
            for line in content.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let row: ManifestRow = serde_json::from_str(line)
                    .map_err(|e| AudioTrainError::InvalidArg(format!("manifest json: {e}")))?;
                let wav = read_wav_mono_24k(&row.audio_path)?;
                if let Some(ref tf_path) = row.teacher_features {
                    let bytes = fs::read(tf_path)?;
                    let st = SafeTensors::deserialize(&bytes).map_err(|e| {
                        AudioTrainError::InvalidArg(format!(
                            "teacher_features {}: {e}",
                            tf_path.display()
                        ))
                    })?;
                    raw_samples.push(ChotuSample {
                        id: row.id,
                        text: row.text,
                        lang: row.lang,
                        speaker: row.speaker,
                        spk_id: row.spk_id,
                        wav_pcm16: ChotuSample::pcm16_from_f32(&wav),
                        ids: row.ids,
                        durs: row.durs,
                        mcep: read_st_f32(&st, "mcep")?,
                        bap: read_st_f32(&st, "bap")?,
                        log_f0: read_st_f32(&st, "log_f0")?,
                        voicing: read_st_f32(&st, "voicing")?,
                        energy: read_st_f32(&st, "energy")?,
                        latent: read_st_f32(&st, "latent")?,
                    });
                    is_teacher_row.push(true);
                } else {
                    let feat = ext.extract(&wav, spectral_voicing_gate);
                    non_teacher_eng.extend_from_slice(&feat.energy);
                    raw_samples.push(ChotuSample {
                        id: row.id,
                        text: row.text,
                        lang: row.lang,
                        speaker: row.speaker,
                        spk_id: row.spk_id,
                        wav_pcm16: ChotuSample::pcm16_from_f32(&wav),
                        ids: row.ids,
                        durs: row.durs,
                        mcep: feat.mcep,
                        bap: feat.bap,
                        log_f0: feat.log_f0,
                        voicing: feat.voicing,
                        energy: feat.energy,
                        latent: Vec::new(),
                    });
                    is_teacher_row.push(false);
                }
            }
            // Z-score log-RMS energy only on non-teacher rows (teacher rows already carry exact
            // upstream energy calibration).
            let (mu_f, sd_f) = match (energy_mean, energy_std) {
                (Some(m), Some(s)) => (m, s.max(1e-3)),
                _ => {
                    let n = non_teacher_eng.len().max(1) as f64;
                    let mu = non_teacher_eng.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
                    let var = non_teacher_eng
                        .iter()
                        .map(|&v| (f64::from(v) - mu).powi(2))
                        .sum::<f64>()
                        / n;
                    (mu as f32, var.sqrt().max(1e-3) as f32)
                }
            };
            for (s, &is_t) in raw_samples.iter_mut().zip(is_teacher_row.iter()) {
                if !is_t {
                    for e in &mut s.energy {
                        *e = (*e - mu_f) / sd_f;
                    }
                }
            }
            let n_teacher = is_teacher_row.iter().filter(|&&b| b).count();
            write_chotu_lance(&out_lance, &raw_samples)?;
            info!(
                clips = raw_samples.len(),
                teacher_clips = n_teacher,
                energy_mean = mu_f,
                energy_std = sd_f,
                out = %out_lance.display(),
                "Packed Chotu-TTS v0.3 Lance dataset"
            );
            Ok(())
        }
        Command::Train {
            lance,
            stage,
            out_dir,
            steps,
            batch_size,
            crop_frames,
            num_speakers,
            lr,
            lr_voc_mult,
            lr_d,
            detach_lf0,
            detach_bap,
            unfreeze_all,
            init_weights,
            wespeaker,
            w_wss,
            w_pred,
            w_mel,
            w_spec,
            w_adv,
            w_fm,
            balanced_lang,
            freeze_vocoder,
            w_env,
            w_denv,
            w_low_mcep,
            w_mcep_delta,
            w_latent_non_teacher,
            w_latent_delta,
            w_lf0,
            w_energy,
            w_bap,
            wss_every,
            utmos,
            voices,
            log_every,
            eval_every,
            save_every,
            seed,
        } => {
            let samples = read_chotu_lance(&lance)?;
            let pred_cfg = PredictorConfig {
                num_speakers,
                ..Default::default()
            };
            let voc_cfg = VocoderConfig::default();
            let voice_list: Vec<String> = voices
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().to_owned())
                .collect();
            let tcfg = ChotuTrainConfig {
                stage,
                steps,
                batch_size,
                crop_frames,
                lr,
                lr_voc_mult,
                lr_d,
                weight_decay: 0.01,
                warmup_steps: (steps / 20).min(200),
                min_lr_ratio: 0.1,
                grad_clip: 1.0,
                detach_lf0,
                detach_bap,
                train_voice_table_s3: unfreeze_all,
                w_adv,
                w_fm,
                w_mel,
                w_spec,
                w_pred,
                w_wss,
                wss_every,
                log_every,
                eval_every,
                save_every,
                val_fraction: 0.05,
                seed,
                out_dir,
                init_weights,
                wespeaker_weights: wespeaker,
                utmos_weights: utmos,
                voices: voice_list,
                balanced_lang,
                freeze_vocoder,
                w_env,
                w_denv,
                w_low_mcep,
                w_mcep_delta,
                w_latent_non_teacher,
                w_latent_delta,
                w_lf0,
                w_energy,
                w_bap,
            };
            train_chotu(&dev, pred_cfg, voc_cfg, &samples, &tcfg)
        }
    }
}

fn main() {
    if let Err(e) = run() {
        tracing::error!(error = %e, "tensa-chotu-tts failed");
        std::process::exit(1);
    }
}
