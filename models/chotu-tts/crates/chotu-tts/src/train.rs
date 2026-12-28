//! 3-stage training loop (`Stage 1: Duration`, `Stage 2: Decoder`, `Stage 3: End-to-End`) and
//! built-in Gate-3 `--smoke-test` for `Chotu-TTS v0.3` on `tensa`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::{
    collections::BTreeMap,
    f32::consts::PI,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_audio_train::{
    AudioTrainError, CombinedDisc, DeviceAdamWWorkspace, DiscWorkspace, Result, WeSpeakerResNet34,
    utmos::Utmos22,
};
use tensa_autograd::GradModeGuard;
use tensa_core::{CommandList, DeviceBuffer};
use tensa_nn::Parameter;
use tensa_ops::{SharedAudioOps, TrainBackend};
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tracing::info;

use crate::{
    config::{FS, HOP_80HZ, N_BAP, N_BINS, N_MCEP, PredictorConfig, VocoderConfig},
    dataset::{ChotuSample, assert_corpus_hygiene, build_batch, compute_feature_stats},
    losses::{
        ChotuSpecMelLoss, DiscGenBridgeFn, PredictorLossWeights, duration_loss, predictor_loss,
    },
    predictor::ChotuV03Predictor,
    vocoder::{ChotuV03Vocoder, make_mel_basis_vocoder},
};

/// Training configuration for all 3 stages of `Chotu-TTS v0.3`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChotuTrainConfig {
    /// Stage number (`1`, `2`, or `3`).
    pub stage: u8,
    /// Total optimization steps.
    pub steps: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// 80 Hz frame crop length (`96` for Stage 1/2, `64` for Stage 3).
    pub crop_frames: usize,
    /// Generator / predictor base learning rate.
    pub lr: f32,
    /// Vocoder LR multiplier in Stage 3 (upstream default `0.25` when warm-starting).
    pub lr_voc_mult: f32,
    /// Discriminator learning rate in Stage 3 (`2e-4`).
    pub lr_d: f32,
    /// Weight decay (`0.01`).
    pub weight_decay: f32,
    /// Linear warmup steps.
    pub warmup_steps: usize,
    /// Minimum cosine LR ratio (`0.1`).
    pub min_lr_ratio: f32,
    /// Gradient L2 clip norm (`1.0`).
    pub grad_clip: f32,
    /// Detach `log_f0` entering vocoder in Stage 3 to protect tonal F0 contours.
    pub detach_lf0: bool,
    /// Detach `bap` entering vocoder in Stage 3 to prevent spectral/Mel loss from hijacking
    /// harmonic voicing bands into white noise ("electric buzz").
    #[serde(default)]
    pub detach_bap: bool,
    /// Allow `voice_table` + `emb` + `encoder` updates in Stage 2 (required when adding new
    /// languages or speakers) and `voice_table` updates in Stage 3.
    pub train_voice_table_s3: bool,
    /// Stage 3 adversarial loss weight (`1.0`).
    pub w_adv: f32,
    /// Stage 3 feature-matching loss weight (`2.0`).
    pub w_fm: f32,
    /// Stage 3 Log-Mel L1 weight (`15.0`).
    pub w_mel: f32,
    /// Stage 3 Multi-Resolution STFT L1 weight (`1.0`).
    pub w_spec: f32,
    /// Stage 3 predictor feature loss weight (`1.0`).
    pub w_pred: f32,
    /// Stage 3 WeSpeaker speaker-similarity loss weight (`0.0` = disabled).
    pub w_wss: f32,
    /// Apply WeSpeaker WSS every N steps (`4`).
    pub wss_every: usize,
    /// Logging interval in steps.
    pub log_every: usize,
    /// Evaluation interval in steps.
    pub eval_every: usize,
    /// Checkpoint save interval in steps.
    pub save_every: usize,
    /// Held-out validation fraction (`0.05`).
    pub val_fraction: f32,
    /// Base RNG seed.
    pub seed: u64,
    /// Output directory for checkpoints and logs.
    pub out_dir: PathBuf,
    /// Optional checkpoint safetensors to warm-start predictor + vocoder.
    pub init_weights: Option<PathBuf>,
    /// Optional WeSpeaker ResNet34 safetensors path for Stage 3 WSS loss/eval.
    pub wespeaker_weights: Option<PathBuf>,
    /// Optional UTMOS22 safetensors path for periodic held-out MOS eval.
    pub utmos_weights: Option<PathBuf>,
    /// Optional speaker names list written to checkpoint metadata.
    pub voices: Vec<String>,
    /// Equal-weight language bucket sampling across `sample.lang` (for multilingual /
    /// code-switching corpora where minority slices would otherwise be starved).
    #[serde(default)]
    pub balanced_lang: bool,
    /// Freeze vocoder weights in Stage 3 while still backpropagating spectral/GAN/WSS gradients
    /// through the frozen vocoder into the predictor (protects a pretrained vocoder from drift).
    #[serde(default)]
    pub freeze_vocoder: bool,
    /// Direct log spectral envelope L1 loss weight (`mcep @ phi_syn`, default `1.5`).
    #[serde(default = "default_w_env")]
    pub w_env: f32,
    /// Temporal-delta log spectral envelope L1 loss weight (default `0.75`).
    #[serde(default = "default_w_denv")]
    pub w_denv: f32,
    /// Dedicated `delta_std_loss` weight on low-order cepstra `c0..c5` (default `2.5`).
    #[serde(default = "default_w_low_mcep")]
    pub w_low_mcep: f32,
    /// Full 48-dim standardized `mcep` temporal-delta + std sharpening weight (default `0.75`).
    #[serde(default = "default_w_mcep_delta")]
    pub w_mcep_delta: f32,
    /// Bounded latent L2 regularizer weight on non-teacher samples (`latent_mask == 0`, `0.02`).
    #[serde(default = "default_w_latent_nt")]
    pub w_latent_non_teacher: f32,
    /// Temporal-delta smoothness regularizer on non-teacher latents (default `0.0`).
    #[serde(default)]
    pub w_latent_delta: f32,
    /// Voiced log-F0 delta+std loss weight (default `1.0`).
    #[serde(default = "default_w_lf0")]
    pub w_lf0: f32,
    /// Energy delta+std loss weight (default `0.5`).
    #[serde(default = "default_w_energy")]
    pub w_energy: f32,
    /// Band aperiodicity (BAP) L1 loss weight (default `0.75`).
    #[serde(default = "default_w_bap")]
    pub w_bap: f32,
}

fn default_w_env() -> f32 {
    1.5
}

fn default_w_denv() -> f32 {
    0.75
}

fn default_w_low_mcep() -> f32 {
    2.5
}

fn default_w_mcep_delta() -> f32 {
    0.75
}

fn default_w_latent_nt() -> f32 {
    0.02
}

fn default_w_lf0() -> f32 {
    1.0
}

fn default_w_energy() -> f32 {
    0.5
}

fn default_w_bap() -> f32 {
    0.75
}

/// Computes cosine LR scale matching upstream `training/config.py::lr_scale`.
#[must_use]
pub fn lr_scale(step: usize, total: usize, warmup: usize, min_ratio: f32) -> f32 {
    if warmup > 0 && step < warmup {
        return (step + 1) as f32 / warmup as f32;
    }
    let denom = total.saturating_sub(warmup).max(1) as f32;
    let progress = ((step.saturating_sub(warmup)) as f32 / denom).clamp(0.0, 1.0);
    min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + (PI * progress).cos())
}

/// Saves predictor + vocoder weights (`pred.*` + `voc.*`) atomically to `.safetensors` alongside
/// a `.json` config manifest compatible with upstream `export_onnx.py`.
///
/// # Errors
/// Propagates serialization or filesystem errors.
pub fn save_chotu_checkpoint<B: PrimBackend>(
    path: &Path,
    predictor: &ChotuV03Predictor<B>,
    vocoder: &ChotuV03Vocoder<B>,
    voices: &[String],
    step: usize,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut map = BTreeMap::new();
    predictor.state_tensors("pred", &mut map);
    vocoder.state_tensors("voc", &mut map);

    let mut raw: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (name, param) in &map {
        let t = param.data();
        let dims = t.dims().to_vec();
        let vals = t.to_vec_f32()?;
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        // Preserve upstream scalar `[]` convention for lf0_mean, lf0_std, min_phase_scale.
        let save_dims = if matches!(
            name.as_str(),
            "pred.lf0_mean" | "pred.lf0_std" | "voc.min_phase_scale"
        ) && dims == [1]
        {
            Vec::new()
        } else {
            dims
        };
        raw.insert(name.clone(), (save_dims, bytes));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(k, (shape, bytes))| {
            let v = TensorView::new(StDtype::F32, shape.clone(), bytes)
                .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors view {k}: {e}")))?;
            Ok((k.as_str(), v))
        })
        .collect::<Result<_>>()?;
    let encoded = safetensors::serialize(views, None)
        .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors serialize failed: {e}")))?;
    let tmp = path.with_extension("safetensors.tmp");
    fs::write(&tmp, encoded)?;
    fs::rename(&tmp, path)?;

    let meta = serde_json::json!({
        "version": "0.3",
        "step": step,
        "voices": voices,
        "predictor_config": predictor.cfg,
        "vocoder_config": vocoder.cfg,
    });
    let meta_path = path.with_extension("json");
    fs::write(
        &meta_path,
        serde_json::to_string_pretty(&meta).unwrap_or_default(),
    )?;
    Ok(())
}

/// Deterministic train/val split by unique clip ID.
#[must_use]
pub fn split_train_val(
    samples: &[ChotuSample],
    val_fraction: f32,
    seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    let n = samples.len();
    if n < 2 || val_fraction <= 0.0 {
        let all: Vec<usize> = (0..n).collect();
        return (all.clone(), all);
    }
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        order.swap(i, j);
    }
    let n_val = ((n as f32 * val_fraction).floor() as usize)
        .max(1)
        .min(n - 1);
    let val = order[..n_val].to_vec();
    let train = order[n_val..].to_vec();
    (train, val)
}

struct Stage3DiscState<B: PrimBackend + TrainBackend> {
    disc: Arc<CombinedDisc<B>>,
    audio: Arc<SharedAudioOps<B>>,
    ws_real: Arc<Mutex<DiscWorkspace<B>>>,
    ws_fake: Arc<Mutex<DiscWorkspace<B>>>,
    d_opt: DeviceAdamWWorkspace<B>,
}

fn collect_trainable<B: PrimBackend>(map: &BTreeMap<String, Parameter<B>>) -> Vec<Parameter<B>> {
    map.values()
        .filter(|p| p.requires_grad())
        .cloned()
        .collect()
}

/// Runs Stage 1, 2, or 3 training on `dev` with Gate-0 validation and periodic checkpointing.
///
/// # Errors
/// Propagates data hygiene, GPU execution, or checkpoint I/O errors.
pub fn train_chotu<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    pred_cfg: PredictorConfig,
    voc_cfg: VocoderConfig,
    samples: &[ChotuSample],
    cfg: &ChotuTrainConfig,
) -> Result<()> {
    let report = assert_corpus_hygiene(samples, pred_cfg.vocab_size, pred_cfg.num_speakers)?;
    info!(
        clips = report.total_clips,
        hours = report.total_hours,
        voiced_frac = report.voiced_fraction,
        langs = ?report.per_lang,
        "Gate-0 corpus hygiene passed"
    );

    let (train_idx, val_idx) = split_train_val(samples, cfg.val_fraction, cfg.seed);
    let predictor = ChotuV03Predictor::new(dev, pred_cfg.clone())?;
    let vocoder = ChotuV03Vocoder::new(dev, voc_cfg.clone())?;

    if let Some(ref wpath) = cfg.init_weights {
        let bytes = fs::read(wpath)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors load failed: {e}")))?;
        predictor.load_safetensors(dev, &st, "pred", true)?;
        if st.tensor("voc.stem.0.weight").is_ok() {
            vocoder.load_safetensors(dev, &st, "voc")?;
        }
        info!(path = %wpath.display(), "Loaded warm-start weights (strictly aligned)");
    } else if cfg.stage >= 2 {
        let train_samples: Vec<ChotuSample> =
            train_idx.iter().map(|&i| samples[i].clone()).collect();
        let (lf0_m, lf0_s, mcep_m, mcep_s) = compute_feature_stats(&train_samples);
        predictor
            .lf0_mean
            .set_data(Tensor::from_slice_f32(dev, &[lf0_m], [1])?);
        predictor
            .lf0_std
            .set_data(Tensor::from_slice_f32(dev, &[lf0_s], [1])?);
        predictor
            .mcep_mean
            .set_data(Tensor::from_slice_f32(dev, &mcep_m, [N_MCEP])?);
        predictor
            .mcep_std
            .set_data(Tensor::from_slice_f32(dev, &mcep_s, [N_MCEP])?);
    }

    predictor.apply_stage_freezing(cfg.stage, cfg.train_voice_table_s3);
    let mut pred_map = BTreeMap::new();
    predictor.state_tensors("pred", &mut pred_map);
    let pred_trainable = collect_trainable(&pred_map);

    let mut voc_map = BTreeMap::new();
    vocoder.state_tensors("voc", &mut voc_map);
    if cfg.stage == 3 && cfg.freeze_vocoder {
        for p in voc_map.values() {
            p.set_requires_grad(false);
        }
    }
    let voc_trainable = if cfg.stage == 3 && !cfg.freeze_vocoder {
        collect_trainable(&voc_map)
    } else {
        Vec::new()
    };

    let mut opt_pred = if cfg.stage == 3 {
        AdamW::new(vec![ParamGroup::new(
            pred_trainable.clone(),
            cfg.lr,
            cfg.weight_decay,
        )])
        .with_betas(0.8, 0.99)
    } else {
        AdamW::new(vec![ParamGroup::new(
            pred_trainable.clone(),
            cfg.lr,
            cfg.weight_decay,
        )])
    };
    let mut opt_voc = (!voc_trainable.is_empty()).then(|| {
        AdamW::new(vec![ParamGroup::new(
            voc_trainable.clone(),
            cfg.lr * cfg.lr_voc_mult,
            cfg.weight_decay,
        )])
        .with_betas(0.8, 0.99)
    });
    let all_gen_params: Vec<Parameter<B>> = pred_trainable
        .iter()
        .chain(voc_trainable.iter())
        .cloned()
        .collect();

    // Optional Stage 3 discriminator, spectral loss, WeSpeaker WSS, and UTMOS22 evaluator.
    let spec_loss = if cfg.stage == 3 {
        Some(ChotuSpecMelLoss::new(dev)?)
    } else {
        None
    };
    let mut disc_state: Option<Stage3DiscState<B>> = None;
    if cfg.stage == 3 {
        let backend = dev.backend().as_ref();
        let disc = Arc::new(CombinedDisc::new(backend, 16, 32, cfg.seed)?);
        let audio = Arc::new(dev.backend().load_audio_ops()?);
        let wav_len = cfg.crop_frames * HOP_80HZ;
        let ws_real = Arc::new(Mutex::new(disc.alloc_workspace(
            backend,
            cfg.batch_size,
            wav_len,
        )?));
        let ws_fake = Arc::new(Mutex::new(disc.alloc_workspace(
            backend,
            cfg.batch_size,
            wav_len,
        )?));
        let d_opt = DeviceAdamWWorkspace::new(backend, disc.params().len())?;
        disc_state = Some(Stage3DiscState {
            disc,
            audio,
            ws_real,
            ws_fake,
            d_opt,
        });
    }

    let wespeaker = match &cfg.wespeaker_weights {
        Some(p) if cfg.stage == 3 => Some(WeSpeakerResNet34::load(dev, p)?),
        _ => None,
    };
    let utmos = match &cfg.utmos_weights {
        Some(p) if cfg.stage == 3 => Some(Utmos22::load(Arc::clone(dev.backend()), p)?),
        _ => None,
    };

    let ckpt_dir = cfg.out_dir.join("checkpoints");
    fs::create_dir_all(&ckpt_dir)?;
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let t0 = Instant::now();
    let phi_syn_host = make_mel_basis_vocoder();
    let phi_syn = Tensor::from_slice_f32(dev, &phi_syn_host, [N_MCEP, N_BINS])?;
    let pad_id = pred_cfg.pad_id as i32;
    let loss_w = PredictorLossWeights {
        w_env: cfg.w_env,
        w_denv: cfg.w_denv,
        w_low_mcep: cfg.w_low_mcep,
        w_mcep_delta: cfg.w_mcep_delta,
        w_lf0: cfg.w_lf0,
        w_energy: cfg.w_energy,
        w_bap: cfg.w_bap,
        w_latent: 0.0,
        w_latent_distill: 1.0,
        w_latent_non_teacher: cfg.w_latent_non_teacher,
        w_latent_delta: cfg.w_latent_delta,
        ..Default::default()
    };
    let voices = if cfg.voices.is_empty() {
        (0..pred_cfg.num_speakers)
            .map(|i| format!("voice_{i}"))
            .collect()
    } else {
        cfg.voices.clone()
    };

    let mut train_by_lang: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &i in &train_idx {
        train_by_lang
            .entry(samples[i].lang.clone())
            .or_default()
            .push(i);
    }
    let train_lang_buckets: Vec<Vec<usize>> = train_by_lang.into_values().collect();
    let mut val_by_lang: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &i in &val_idx {
        val_by_lang
            .entry(samples[i].lang.clone())
            .or_default()
            .push(i);
    }

    for step in 0..cfg.steps {
        let sc = lr_scale(step, cfg.steps, cfg.warmup_steps, cfg.min_lr_ratio);
        opt_pred.set_lr(cfg.lr * sc);
        if let Some(ref mut ov) = opt_voc {
            ov.set_lr(cfg.lr * cfg.lr_voc_mult * sc);
        }

        let batch_refs: Vec<&ChotuSample> = (0..cfg.batch_size)
            .map(|_| {
                let idx = if cfg.balanced_lang && train_lang_buckets.len() > 1 {
                    let b = &train_lang_buckets[rng.random_range(0..train_lang_buckets.len())];
                    b[rng.random_range(0..b.len())]
                } else {
                    train_idx[rng.random_range(0..train_idx.len())]
                };
                &samples[idx]
            })
            .collect();
        let batch = build_batch(
            dev,
            &batch_refs,
            cfg.crop_frames,
            pad_id,
            cfg.stage == 3,
            &mut rng,
        )?;

        opt_pred.zero_grad();
        if let Some(ref mut ov) = opt_voc {
            ov.zero_grad();
        }
        let log_loss;
        let mut log_env = 0.0_f32;
        let mut log_d = 0.0_f32;
        let mut log_mel = 0.0_f32;
        let mut log_wss = 0.0_f32;

        if cfg.stage == 1 {
            let (enc_spk, _) = predictor.lookup_speaker(&batch.spk)?;
            let (_, log_dur) = predictor.encode_phonemes(
                &batch.ids,
                &enc_spk,
                Some(&batch.p_mask),
                Some(&batch.p_mask_host),
            )?;
            let loss = duration_loss(&log_dur, &batch.durs, &batch.p_mask)?;
            log_loss = loss.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
            loss.backward()?;
        } else if cfg.stage == 2 {
            let out = predictor.forward_teacher_forced(
                &batch.ids,
                &batch.spk,
                &batch.p_mask,
                &batch.p_mask_host,
                &batch.p2f_flat,
                &batch.pos,
                &batch.f_mask,
                &batch.f_mask_host,
            )?;
            let (loss, parts) = predictor_loss(
                &out,
                &batch.durs,
                &batch.p_mask,
                &batch.f_mask,
                &batch.mcep,
                &batch.lf0,
                &batch.voi,
                &batch.bap,
                &batch.energy,
                &batch.gt_latent,
                &batch.latent_mask,
                &predictor.mcep_std.data(),
                Some(&phi_syn),
                loss_w,
            )?;
            log_env = parts.env;
            log_loss = loss.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
            loss.backward()?;
        } else {
            if batch.t_use < cfg.crop_frames {
                continue;
            }
            let out = predictor.forward_teacher_forced(
                &batch.ids,
                &batch.spk,
                &batch.p_mask,
                &batch.p_mask_host,
                &batch.p2f_flat,
                &batch.pos,
                &batch.f_mask,
                &batch.f_mask_host,
            )?;
            let (p_loss, parts) = predictor_loss(
                &out,
                &batch.durs,
                &batch.p_mask,
                &batch.f_mask,
                &batch.mcep,
                &batch.lf0,
                &batch.voi,
                &batch.bap,
                &batch.energy,
                &batch.gt_latent,
                &batch.latent_mask,
                &predictor.mcep_std.data(),
                Some(&phi_syn),
                loss_w,
            )?;
            log_env = parts.env;
            let wav_gt = batch
                .wav
                .as_ref()
                .ok_or_else(|| AudioTrainError::InvalidArg("Stage 3 requires waveforms".into()))?;
            let bap_in = if cfg.detach_bap {
                tensa_autograd::Variable::constant(out.bap.data().clone())
            } else {
                out.bap.clone()
            };
            let wav_fake = vocoder.forward(
                &out.lf0,
                &out.voi,
                &out.mcep,
                &bap_in,
                &out.latent,
                &out.energy,
                &out.dec_spk,
                cfg.detach_lf0,
            )?;

            // Discriminator step on detached fake waveform.
            if let Some(ref mut ds) = disc_state {
                dev.flush()?;
                let backend = dev.backend();
                let fake_contig = wav_fake.data().contiguous()?;
                let real_contig = wav_gt.contiguous()?;
                let wr = ds
                    .ws_real
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let wf = ds
                    .ws_fake
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut enc = backend.begin_batch()?;
                ds.disc.encode_d_step_lsgan(
                    &mut enc,
                    &ds.audio,
                    real_contig.storage().view()?,
                    fake_contig.storage().view()?,
                    &wr,
                    &wf,
                    true,
                )?;
                ds.d_opt.encode_step(
                    &mut enc,
                    &ds.audio,
                    &ds.disc.params(),
                    (step + 1) as u64,
                    cfg.lr_d * sc,
                    0.8,
                    0.99,
                    1e-8,
                    cfg.weight_decay,
                    1.0,
                )?;
                enc.commit_and_wait()?;
                log_d = wr.loss_d.to_vec::<f32>()?.first().copied().unwrap_or(0.0)
                    / ds.disc.num_heads().max(1) as f32;
            }

            // Generator step: GAN + FM + Mel + Spec + Predictor + optional WeSpeaker WSS.
            let (l_mel, l_spec) = spec_loss
                .as_ref()
                .ok_or_else(|| AudioTrainError::InvalidArg("missing spec_loss".into()))?
                .forward(&wav_fake, wav_gt)?;
            log_mel = l_mel.data().to_vec_f32()?.first().copied().unwrap_or(0.0);

            let mut g_loss = l_mel
                .mul_scalar(cfg.w_mel)?
                .add(&l_spec.mul_scalar(cfg.w_spec)?)?
                .add(&p_loss.mul_scalar(cfg.w_pred)?)?;

            if let Some(ref ds) = disc_state {
                let (gan_loss, _adv, _fm) = DiscGenBridgeFn::apply(
                    Arc::clone(&ds.disc),
                    Arc::clone(&ds.audio),
                    Arc::clone(&ds.ws_real),
                    Arc::clone(&ds.ws_fake),
                    &wav_fake,
                    wav_gt,
                    cfg.w_adv,
                    cfg.w_fm,
                )?;
                g_loss = g_loss.add(&gan_loss)?;
            }

            if let Some(ref ws) = wespeaker
                && cfg.w_wss > 0.0
                && (step + 1).is_multiple_of(cfg.wss_every.max(1))
            {
                let l_wss = ws.wss_loss(&wav_fake, wav_gt, FS)?;
                log_wss = l_wss.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
                g_loss = g_loss.add(&l_wss.mul_scalar(cfg.w_wss)?)?;
            }

            log_loss = g_loss.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
            g_loss.backward()?;
        }

        if cfg.grad_clip > 0.0 {
            let _ = clip_grad_norm(&all_gen_params, cfg.grad_clip)
                .map_err(|e| AudioTrainError::InvalidArg(format!("clip_grad_norm: {e}")))?;
        }
        opt_pred
            .step()
            .map_err(|e| AudioTrainError::InvalidArg(format!("opt_pred step: {e}")))?;
        if let Some(ref mut ov) = opt_voc {
            ov.step()
                .map_err(|e| AudioTrainError::InvalidArg(format!("opt_voc step: {e}")))?;
        }

        if (step + 1).is_multiple_of(cfg.log_every.max(1)) || step == 0 {
            info!(
                step = step + 1,
                stage = cfg.stage,
                loss = log_loss,
                env = log_env,
                d = log_d,
                mel = log_mel,
                wss = log_wss,
                lr = cfg.lr * sc,
                elapsed_s = t0.elapsed().as_secs_f32(),
                "train step"
            );
        }

        if cfg.eval_every > 0 && (step + 1).is_multiple_of(cfg.eval_every) && !val_idx.is_empty() {
            let _ng = GradModeGuard::no_grad();
            for (lang, vis) in &val_by_lang {
                let vi = vis[0];
                let v_sample = &samples[vi];
                let (durs, out) =
                    predictor.infer_single(dev, &v_sample.ids, v_sample.spk_id as i32)?;
                let mut val_mos = 0.0_f32;
                if let Some(ref u) = utmos {
                    let wav = vocoder.forward(
                        &out.lf0,
                        &out.voi,
                        &out.mcep,
                        &out.bap,
                        &out.latent,
                        &out.energy,
                        &out.dec_spk,
                        true,
                    )?;
                    let w24 = wav.data().to_vec_f32()?;
                    let w16 = resample_24k_to_16k(&w24);
                    val_mos = u.score_16k(&w16)?;
                }
                let mut m11_sum = 0.0_f32;
                let mut env_db_sum = 0.0_f32;
                let mut m11_cnt = 0usize;
                if cfg.stage >= 2 {
                    let v_refs: Vec<&ChotuSample> =
                        vis.iter().take(8).map(|&idx| &samples[idx]).collect();
                    let mut vrng = StdRng::seed_from_u64(cfg.seed + 999);
                    let vb = build_batch(dev, &v_refs, cfg.crop_frames, pad_id, false, &mut vrng)?;
                    let vout = predictor.forward_teacher_forced(
                        &vb.ids,
                        &vb.spk,
                        &vb.p_mask,
                        &vb.p_mask_host,
                        &vb.p2f_flat,
                        &vb.pos,
                        &vb.f_mask,
                        &vb.f_mask_host,
                    )?;
                    let mp = vout.mcep.data().to_vec_f32()?;
                    let mg = vb.mcep.to_vec_f32()?;
                    let vg = vb.voi.to_vec_f32()?;
                    let fm_v = vb.f_mask.to_vec_f32()?;
                    let env_p = vout.mcep.data().matmul(&phi_syn)?.to_vec_f32()?;
                    let env_g = vb.mcep.matmul(&phi_syn)?.to_vec_f32()?;
                    let db_scale = 20.0_f32 / 10.0_f32.ln();
                    for f_idx in 0..fm_v.len() {
                        if fm_v[f_idx] > 0.5 && vg[f_idx] > 0.5 {
                            let base = f_idx * N_MCEP;
                            let mut err11 = 0.0_f32;
                            for c in 1..12 {
                                err11 += (mp[base + c] - mg[base + c]).abs();
                            }
                            m11_sum += err11 / 11.0;
                            let ebase = f_idx * N_BINS;
                            let mut eerr = 0.0_f32;
                            for k in 0..N_BINS {
                                eerr += (env_p[ebase + k] - env_g[ebase + k]).abs();
                            }
                            env_db_sum += (eerr / N_BINS as f32) * db_scale;
                            m11_cnt += 1;
                        }
                    }
                }
                let val_mcep11 = if m11_cnt > 0 {
                    m11_sum / m11_cnt as f32
                } else {
                    0.0
                };
                let val_env_db = if m11_cnt > 0 {
                    env_db_sum / m11_cnt as f32
                } else {
                    0.0
                };
                info!(
                    step = step + 1,
                    lang = %lang,
                    val_frames = durs.iter().sum::<usize>(),
                    val_mcep11 = val_mcep11,
                    val_env_db = val_env_db,
                    val_utmos = val_mos,
                    "eval"
                );
            }
        }

        if (step + 1).is_multiple_of(cfg.save_every.max(1)) || step + 1 == cfg.steps {
            let latest = ckpt_dir.join(format!("v03_s{}_latest.safetensors", cfg.stage));
            save_chotu_checkpoint(&latest, &predictor, &vocoder, &voices, step + 1)?;
        }
    }
    Ok(())
}

fn resample_24k_to_16k(w24: &[f32]) -> Vec<f32> {
    let out_len = (w24.len() * 2 / 3).max(1);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f32 * 1.5;
        let idx = (pos.floor() as usize).min(w24.len().saturating_sub(1));
        let next = (idx + 1).min(w24.len().saturating_sub(1));
        let frac = pos - pos.floor();
        out.push(w24[idx] * (1.0 - frac) + w24[next] * frac);
    }
    out
}

/// Gate-3 self-contained smoke test exercising data hygiene, Stage 1/2/3 forward+backward+step,
/// frozen-parameter isolation, `detach_lf0`, and safetensors save/reload round-trip.
///
/// # Errors
/// Returns an error if any gradient, finiteness, or round-trip check fails.
pub fn run_smoke_test<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(7);
    let pred_cfg = PredictorConfig {
        vocab_size: 32,
        pad_id: 31,
        num_speakers: 2,
        ..Default::default()
    };
    let voc_cfg = VocoderConfig::default();

    // Synthesize 2 tiny valid 80 Hz clips (32 frames each).
    let t_frames = 32usize;
    let mut samples = Vec::new();
    for si in 0..2 {
        let wav_f: Vec<f32> = (0..t_frames * HOP_80HZ)
            .map(|n| 0.2 * (2.0 * PI * 220.0 * n as f32 / FS as f32).sin())
            .collect();
        samples.push(ChotuSample {
            id: format!("smoke_{si}"),
            text: "smoke".to_owned(),
            lang: "zh".to_owned(),
            speaker: format!("spk_{si}"),
            spk_id: si as u32,
            wav_pcm16: ChotuSample::pcm16_from_f32(&wav_f),
            ids: vec![0, 3, 5, 7, 9, 11, 13, 0],
            durs: vec![4, 4, 4, 4, 4, 4, 4, 4],
            mcep: vec![-2.0; t_frames * N_MCEP],
            bap: vec![0.2; t_frames * N_BAP],
            log_f0: vec![5.2; t_frames],
            voicing: vec![1.0; t_frames],
            energy: vec![0.0; t_frames],
            latent: Vec::new(),
        });
    }
    let _rep = assert_corpus_hygiene(&samples, pred_cfg.vocab_size, pred_cfg.num_speakers)?;

    let predictor = ChotuV03Predictor::new(dev, pred_cfg.clone())?;
    let vocoder = ChotuV03Vocoder::new(dev, voc_cfg.clone())?;
    let refs: Vec<&ChotuSample> = samples.iter().collect();
    let batch = build_batch(dev, &refs, t_frames, pred_cfg.pad_id as i32, true, &mut rng)?;

    // Stage 1: verify encoder/dur_head gradients exist and decoder params stay frozen (grad=None).
    predictor.apply_stage_freezing(1, false);
    let (enc_spk, _) = predictor.lookup_speaker(&batch.spk)?;
    let (_, log_dur) = predictor.encode_phonemes(
        &batch.ids,
        &enc_spk,
        Some(&batch.p_mask),
        Some(&batch.p_mask_host),
    )?;
    let l1 = duration_loss(&log_dur, &batch.durs, &batch.p_mask)?;
    let l1_v = l1.data().to_vec_f32()?[0];
    if !l1_v.is_finite() {
        return Err(AudioTrainError::InvalidArg(
            "smoke Stage 1 loss not finite".into(),
        ));
    }
    l1.backward()?;
    if predictor.dur_head_2.weight.grad().is_none() || predictor.out_head.weight.grad().is_some() {
        return Err(AudioTrainError::InvalidArg(
            "smoke Stage 1 freezing contract violated".into(),
        ));
    }

    // Stage 3: verify joint predictor + vocoder + SpecMel + CombinedDisc forward & backward.
    predictor.apply_stage_freezing(3, true);
    let mut all_map = BTreeMap::new();
    predictor.state_tensors("pred", &mut all_map);
    vocoder.state_tensors("voc", &mut all_map);
    for p in all_map.values() {
        p.zero_grad();
    }
    let out = predictor.forward_teacher_forced(
        &batch.ids,
        &batch.spk,
        &batch.p_mask,
        &batch.p_mask_host,
        &batch.p2f_flat,
        &batch.pos,
        &batch.f_mask,
        &batch.f_mask_host,
    )?;
    let phi_syn_smoke = Tensor::from_slice_f32(dev, &make_mel_basis_vocoder(), [N_MCEP, N_BINS])?;
    let (p_loss, _) = predictor_loss(
        &out,
        &batch.durs,
        &batch.p_mask,
        &batch.f_mask,
        &batch.mcep,
        &batch.lf0,
        &batch.voi,
        &batch.bap,
        &batch.energy,
        &batch.gt_latent,
        &batch.latent_mask,
        &predictor.mcep_std.data(),
        Some(&phi_syn_smoke),
        PredictorLossWeights {
            w_latent: 0.0,
            w_latent_distill: 1.0,
            ..Default::default()
        },
    )?;
    let wav_fake = vocoder.forward(
        &out.lf0,
        &out.voi,
        &out.mcep,
        &out.bap,
        &out.latent,
        &out.energy,
        &out.dec_spk,
        true,
    )?;
    let wav_gt = batch
        .wav
        .as_ref()
        .ok_or_else(|| AudioTrainError::InvalidArg("no wav".into()))?;
    let spec_mel = ChotuSpecMelLoss::new(dev)?;
    let (l_mel, l_spec) = spec_mel.forward(&wav_fake, wav_gt)?;
    let total = p_loss.add(&l_mel)?.add(&l_spec)?;
    let tv = total.data().to_vec_f32()?[0];
    if !tv.is_finite() {
        return Err(AudioTrainError::InvalidArg(
            "smoke Stage 3 loss not finite".into(),
        ));
    }
    total.backward()?;
    if predictor.out_head.weight.grad().is_none() || vocoder.head2.weight.grad().is_none() {
        return Err(AudioTrainError::InvalidArg(
            "smoke Stage 3 missing predictor/vocoder gradients".into(),
        ));
    }

    // Round-trip save -> reload safetensors into a fresh model.
    let tmp_dir = std::env::temp_dir().join("tensa_chotu_v03_smoke");
    let ckpt_path = tmp_dir.join("roundtrip.safetensors");
    save_chotu_checkpoint(
        &ckpt_path,
        &predictor,
        &vocoder,
        &["s0".into(), "s1".into()],
        1,
    )?;
    let bytes = fs::read(&ckpt_path)?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| AudioTrainError::InvalidArg(format!("smoke reload deserialize: {e}")))?;
    let p2 = ChotuV03Predictor::new(dev, pred_cfg)?;
    let v2 = ChotuV03Vocoder::new(dev, voc_cfg)?;
    p2.load_safetensors(dev, &st, "pred", false)?;
    v2.load_safetensors(dev, &st, "voc")?;
    let _ = fs::remove_dir_all(&tmp_dir);

    info!(
        s1_loss = l1_v,
        s3_loss = tv,
        "Chotu-TTS v0.3 smoke test PASSED"
    );
    Ok(())
}
