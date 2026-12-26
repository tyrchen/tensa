//! Complete 4-stage pure-Rust GPU training runner for Chotu-TTS v0.3 / Pro on `tensa`:
//! - Stage 0: Vocoder Oracle pretraining (GT 80 Hz features -> `ChotuV03Vocoder` + `CombinedDisc`
//!   + `GpuMultiResSpecLoss`)
//! - Stage 1: Predictor duration path (`emb`, `voice_table`, `encoder`, `dur_head`)
//! - Stage 2: Predictor acoustic decoder path (`delta_std_loss` on `lf0`/`energy`, normalized MCEP)
//! - Stage 3: End-to-End joint Predictor + Vocoder + `CombinedDisc` + `GpuMultiResSpecLoss` +
//!   optional differentiable `WeSpeakerResNet34` speaker-similarity (`wss_loss`)
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs::OpenOptions,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Serialize;
use tensa_autograd::Variable;
use tensa_nn::{Module, init};
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend};

use crate::{
    config::{PredictorConfig, VocoderConfig, lr_scale},
    data::{ChotuDataset, build_batch},
    error::{ChotuError, Result},
    eval::{eval_duration_alignment, eval_e2e_manifest, eval_oracle, maybe_load_utmos},
    losses::{GpuVocoderLossEngine, duration_loss, predictor_loss},
    predictor::ChotuV03Predictor,
    vocoder::ChotuV03Vocoder,
    wespeaker::WeSpeakerResNet34,
};

/// Training hyperparameters for a single Chotu-TTS stage.
#[derive(Debug, Clone)]
pub struct StageRunArgs {
    /// Stage index (`0 = vocoder oracle`, `1 = duration`, `2 = decoder`, `3 = joint E2E`).
    pub stage: u8,
    /// Lance dataset URI (local `.lance` directory, `s3://...`, or `hf://datasets/...`).
    pub dataset: String,
    /// Output directory for checkpoints and logs.
    pub out_dir: PathBuf,
    /// Optional predictor architecture config JSON.
    pub pred_cfg: PredictorConfig,
    /// Optional vocoder architecture config JSON.
    pub voc_cfg: VocoderConfig,
    /// Optional initial predictor safetensors checkpoint.
    pub init_predictor: Option<PathBuf>,
    /// Optional initial vocoder safetensors checkpoint.
    pub init_vocoder: Option<PathBuf>,
    /// Optional `WeSpeakerResNet34` safetensors path (Stage 3 WSS loss).
    pub wespeaker_ckpt: Option<PathBuf>,
    /// Optional `Utmos22` safetensors path for periodic GPU MOS validation.
    pub utmos_ckpt: Option<PathBuf>,
    /// Optional E2E evaluation manifest JSON (`eval_kokoro_v11zh.json`).
    pub eval_manifest: Option<PathBuf>,
    /// Total optimization steps.
    pub steps: usize,
    /// Batch size.
    pub batch_size: usize,
    /// Cropped 80 Hz frames per sample (`96` for vocoder/E2E, `128` for predictor).
    pub crop_frames: usize,
    /// Base generator/predictor learning rate.
    pub lr_g: f32,
    /// Vocoder LR multiplier in Stage 3 (default `0.3`).
    pub lr_voc_mult: f32,
    /// Discriminator learning rate (Stages 0 & 3).
    pub lr_d: f32,
    /// Warmup steps before cosine decay.
    pub warmup_steps: usize,
    /// Minimum LR ratio at end of cosine decay.
    pub min_lr_ratio: f32,
    /// Weight decay.
    pub weight_decay: f32,
    /// MultiRes spectral loss weight.
    pub w_spec: f32,
    /// Adversarial Hinge loss weight.
    pub w_adv: f32,
    /// Discriminator 37-layer feature matching loss weight.
    pub w_fm: f32,
    /// Predictor feature loss weight in Stage 3.
    pub w_pred: f32,
    /// WeSpeaker speaker-similarity loss weight in Stage 3 (`0` = off).
    pub w_wss: f32,
    /// Apply WeSpeaker WSS every N steps in Stage 3.
    pub wss_every: usize,
    /// Step at which discriminator training & GAN loss starts (allows initial spectral warmup).
    pub disc_start_step: usize,
    /// Held-out clip fraction for `id`-grouped validation split.
    pub val_fraction: f32,
    /// Logging interval in steps.
    pub log_every: usize,
    /// Checkpoint & eval interval in steps.
    pub save_every: usize,
    /// RNG seed.
    pub seed: u64,
}

#[derive(Debug, Serialize)]
struct CheckpointMeta {
    stage: u8,
    step: usize,
    pred_cfg: PredictorConfig,
    voc_cfg: VocoderConfig,
}

fn save_checkpoint<B: PrimBackend>(
    out_dir: &Path,
    stage: u8,
    step: usize,
    pred: &ChotuV03Predictor<B>,
    voc: &ChotuV03Vocoder<B>,
) -> Result<()> {
    let ckpt_dir = out_dir.join("checkpoints");
    std::fs::create_dir_all(&ckpt_dir)?;
    pred.save_safetensors(ckpt_dir.join(format!("s{stage}_step{step}_pred.safetensors")))?;
    pred.save_safetensors(ckpt_dir.join("pred_latest.safetensors"))?;
    if stage == 0 || stage == 3 {
        voc.save_safetensors(ckpt_dir.join(format!("s{stage}_step{step}_voc.safetensors")))?;
        voc.save_safetensors(ckpt_dir.join("voc_latest.safetensors"))?;
    }
    let meta = CheckpointMeta {
        stage,
        step,
        pred_cfg: pred.cfg.clone(),
        voc_cfg: voc.cfg.clone(),
    };
    std::fs::write(
        ckpt_dir.join("meta.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;
    Ok(())
}

/// Runs the requested Chotu-TTS training stage natively on `dev` (Metal or CUDA).
///
/// # Errors
/// Propagates dataset, model, GPU kernel, or I/O errors.
pub fn run_stage<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    args: &StageRunArgs,
) -> Result<()> {
    std::fs::create_dir_all(&args.out_dir)?;
    let ds = ChotuDataset::load_lance(&args.dataset)?;
    let (train_pool, val_indices) = ds.split_by_id(args.val_fraction, args.seed);
    if train_pool.is_empty() {
        return Err(ChotuError::Invalid("empty training pool".to_owned()));
    }

    // Filter eligible clips for vocoder/E2E crops (>= crop_frames aligned with WAV)
    let active_pool: Vec<usize> = if args.stage == 0 || args.stage == 3 {
        let filtered: Vec<usize> = train_pool
            .iter()
            .copied()
            .filter(|&i| {
                let c = &ds.clips[i];
                c.frames >= args.crop_frames && c.wav_i16.len() >= args.crop_frames * 300
            })
            .collect();
        if filtered.is_empty() {
            train_pool.clone()
        } else {
            filtered
        }
    } else {
        train_pool.clone()
    };

    let pred = ChotuV03Predictor::new(dev, args.pred_cfg.clone())?;
    let voc = ChotuV03Vocoder::new(dev, args.voc_cfg.clone())?;

    if let Some(ref p) = args.init_predictor {
        pred.load_safetensors(dev, p, true)?;
        tracing::info!("loaded predictor checkpoint from {}", p.display());
    } else {
        let stats = ds.compute_stats(&train_pool);
        pred.set_feature_stats(dev, &stats)?;
        tracing::info!(
            "initialized feature stats: lf0_mean={:.4} lf0_std={:.4}",
            stats.lf0_mean,
            stats.lf0_std
        );
    }
    if let Some(ref p) = args.init_vocoder {
        voc.load_safetensors(dev, p, true)?;
        tracing::info!("loaded vocoder checkpoint from {}", p.display());
    }

    pred.set_stage_trainable(args.stage);
    for p in voc.parameters() {
        p.set_requires_grad(args.stage == 0 || args.stage == 3);
    }

    let mut groups = Vec::new();
    let pred_trainable: Vec<_> = pred
        .parameters()
        .into_iter()
        .filter(tensa_nn::Parameter::requires_grad)
        .collect();
    if !pred_trainable.is_empty() {
        groups.push(ParamGroup::new(pred_trainable, args.lr_g, args.weight_decay));
    }
    let voc_trainable: Vec<_> = voc
        .parameters()
        .into_iter()
        .filter(tensa_nn::Parameter::requires_grad)
        .collect();
    let voc_lr_base = if args.stage == 3 {
        args.lr_g * args.lr_voc_mult
    } else {
        args.lr_g
    };
    if !voc_trainable.is_empty() {
        groups.push(ParamGroup::new(voc_trainable, voc_lr_base, args.weight_decay));
    }
    let mut opt_g = AdamW::new(groups).with_betas(0.8, 0.99);
    let all_gen_params: Vec<_> = pred
        .parameters()
        .into_iter()
        .chain(voc.parameters())
        .filter(tensa_nn::Parameter::requires_grad)
        .collect();
    let n_trainable: usize = all_gen_params.iter().map(tensa_nn::Parameter::numel).sum();

    let mut loss_engine = if args.stage == 0 || args.stage == 3 {
        Some(GpuVocoderLossEngine::new(dev, 32, 32, args.seed)?)
    } else {
        None
    };
    let wespeaker = if args.stage == 3 && args.w_wss > 0.0 {
        match &args.wespeaker_ckpt {
            Some(p) => {
                let ws = WeSpeakerResNet34::load(dev, p)?;
                tracing::info!("loaded WeSpeakerResNet34 from {}", p.display());
                Some(ws)
            }
            None => {
                tracing::warn!("w_wss > 0 but --wespeaker-ckpt not set; WSS disabled");
                None
            }
        }
    } else {
        None
    };
    let utmos = maybe_load_utmos(dev, args.utmos_ckpt.as_deref())?;

    tracing::info!(
        "[stage {}] clips={} train_pool={} val={} trainable_params={} steps={} bs={} crop={}",
        args.stage,
        ds.clips.len(),
        active_pool.len(),
        val_indices.len(),
        n_trainable,
        args.steps,
        args.batch_size,
        args.crop_frames
    );

    let log_path = args.out_dir.join(format!("train_s{}_log.jsonl", args.stage));
    let mut rng = StdRng::seed_from_u64(args.seed);
    let t0 = Instant::now();

    for step in 0..args.steps {
        let scale = lr_scale(step, args.steps, args.warmup_steps, args.min_lr_ratio);
        opt_g.set_lr(args.lr_g * scale);
        // Preserve distinct vocoder LR multiplier in Stage 3 by scaling via primary LR ratio
        // (note: Stage 3 creates [pred_group, voc_group]; keep base_lr scaling accurate).
        if args.stage == 0 {
            opt_g.set_lr(voc_lr_base * scale);
        }

        let batch_indices: Vec<usize> = (0..args.batch_size)
            .map(|_| active_pool[rng.random_range(0..active_pool.len())])
            .collect();
        let need_wav = args.stage == 0 || args.stage == 3;
        let batch = build_batch(
            dev,
            &ds,
            &batch_indices,
            args.crop_frames,
            pred.cfg.pad_id as u32,
            need_wav,
            &mut rng,
        )?;
        let do_log = (step + 1) % args.log_every == 0 || step == 0 || step + 1 == args.steps;

        opt_g.zero_grad();

        match args.stage {
            0 => {
                // Stage 0: Vocoder Oracle (GT 80 Hz features -> ChotuV03Vocoder -> GPU Spec + GAN)
                let wav_gt = batch.wav.as_ref().ok_or_else(|| {
                    ChotuError::Invalid("missing wav in stage 0 batch".to_owned())
                })?;
                let lf0 = Variable::constant(batch.lf0.clone());
                let voi = Variable::constant(batch.voi.clone());
                let mcep = Variable::constant(batch.mcep.clone());
                let bap = Variable::constant(batch.bap.clone());
                let eng = Variable::constant(batch.energy.clone());
                let lat = Variable::constant(init::zeros(
                    dev,
                    [batch.batch_size, batch.t_use, voc.cfg.latent_dim],
                )?);
                let dec_spk = tensa_autograd::no_grad(|| {
                    Ok::<_, ChotuError>(Variable::constant(pred.get_dec_spk(&batch.spk)?.data().clone()))
                })?;
                let wav_fake = voc.forward(&lf0, &voi, &mcep, &bap, &lat, &eng, &dec_spk)?;
                let use_disc = step >= args.disc_start_step;
                let engine = loss_engine.as_mut().ok_or_else(|| {
                    ChotuError::Invalid("loss_engine missing in stage 0".to_owned())
                })?;
                let (d_wav, sc) = engine.step_and_grad(
                    wav_gt,
                    wav_fake.data(),
                    args.lr_d * scale,
                    args.w_spec,
                    if use_disc { args.w_adv } else { 0.0 },
                    if use_disc { args.w_fm } else { 0.0 },
                    use_disc,
                    do_log,
                )?;
                wav_fake.backward_with_grad(d_wav)?;
                let _ = clip_grad_norm(&all_gen_params, 1.0)?;
                opt_g.step()?;
                if do_log {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms_step = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"stage\":0,\"spec\":{:.4},\"d\":{:.4},\"adv\":{:.4},\"fm\":{:.4},\"ms_step\":{:.1},\"elapsed_s\":{:.1}}}",
                        step + 1,
                        sc.spec_loss,
                        sc.d_loss,
                        sc.adv_loss,
                        sc.fm_loss,
                        ms_step,
                        elapsed
                    );
                    append_line(&log_path, &line)?;
                    tracing::info!(
                        "[s0 step {:5}] spec={:.4} d={:.4} adv={:.4} fm={:.4} ({:.1} ms/step)",
                        step + 1,
                        sc.spec_loss,
                        sc.d_loss,
                        sc.adv_loss,
                        sc.fm_loss,
                        ms_step
                    );
                }
            }
            1 => {
                // Stage 1: Duration path
                let p_mask_host = batch.p_mask.to_vec_f32()?;
                let p_mask_v = Variable::constant(batch.p_mask.clone());
                let (_enc, log_dur) = pred.encode_phonemes(
                    &batch.ids,
                    &batch.spk,
                    Some(&p_mask_v),
                    Some(&p_mask_host),
                )?;
                let l_dur = duration_loss(&log_dur, &batch.durs, &batch.p_mask)?;
                let val_dur = l_dur.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
                l_dur.backward()?;
                let _ = clip_grad_norm(&all_gen_params, 1.0)?;
                opt_g.step()?;
                if do_log {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms_step = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"stage\":1,\"dur\":{:.4},\"ms_step\":{:.1},\"elapsed_s\":{:.1}}}",
                        step + 1,
                        val_dur,
                        ms_step,
                        elapsed
                    );
                    append_line(&log_path, &line)?;
                    tracing::info!(
                        "[s1 step {:5}] dur_mse={:.4} ({:.1} ms/step)",
                        step + 1,
                        val_dur,
                        ms_step
                    );
                }
            }
            2 => {
                // Stage 2: Predictor acoustic decoder path
                let out = pred.forward_batch(&batch)?;
                let mcep_std = pred.mcep_std_tensor();
                let (loss, parts) = predictor_loss(&out, &batch, &mcep_std, 0.01)?;
                loss.backward()?;
                let _ = clip_grad_norm(&all_gen_params, 1.0)?;
                opt_g.step()?;
                if do_log {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms_step = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"stage\":2,\"loss\":{:.4},\"dur\":{:.4},\"mcep\":{:.4},\"lf0\":{:.4},\"eng\":{:.4},\"bap\":{:.4},\"voi\":{:.4},\"ms_step\":{:.1}}}",
                        step + 1,
                        parts.total,
                        parts.dur,
                        parts.mcep,
                        parts.lf0,
                        parts.energy,
                        parts.bap,
                        parts.voi,
                        ms_step
                    );
                    append_line(&log_path, &line)?;
                    tracing::info!(
                        "[s2 step {:5}] loss={:.4} mcep={:.4} lf0={:.4} eng={:.4} bap={:.4} voi={:.4} ({:.1} ms/step)",
                        step + 1,
                        parts.total,
                        parts.mcep,
                        parts.lf0,
                        parts.energy,
                        parts.bap,
                        parts.voi,
                        ms_step
                    );
                }
            }
            3 => {
                // Stage 3: End-to-End joint Predictor + Vocoder + CombinedDisc + MultiResSpec + WeSpeaker WSS
                let wav_gt = batch.wav.as_ref().ok_or_else(|| {
                    ChotuError::Invalid("missing wav in stage 3 batch".to_owned())
                })?;
                let out = pred.forward_batch(&batch)?;
                let mcep_std = pred.mcep_std_tensor();
                let (p_loss, p_parts) = predictor_loss(&out, &batch, &mcep_std, 0.0)?;
                let wav_fake = voc.forward(
                    &out.lf0,
                    &out.voi,
                    &out.mcep,
                    &out.bap,
                    &out.latent,
                    &out.energy,
                    &out.dec_spk,
                )?;
                let use_disc = step >= args.disc_start_step;
                let engine = loss_engine.as_mut().ok_or_else(|| {
                    ChotuError::Invalid("loss_engine missing in stage 3".to_owned())
                })?;
                let (d_wav, sc) = engine.step_and_grad(
                    wav_gt,
                    wav_fake.data(),
                    args.lr_d * scale,
                    args.w_spec,
                    if use_disc { args.w_adv } else { 0.0 },
                    if use_disc { args.w_fm } else { 0.0 },
                    use_disc,
                    do_log,
                )?;

                // Combine differentiable scalar losses (predictor + optional WeSpeaker WSS)
                let mut aux_loss = p_loss.mul_scalar(args.w_pred)?;
                let mut wss_val = 0.0_f32;
                if let Some(ref ws) = wespeaker
                    && (step + 1) % args.wss_every.max(1) == 0
                {
                    let l_wss = ws.wss_loss(&wav_fake, wav_gt, 24_000)?;
                    wss_val = l_wss.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
                    aux_loss = aux_loss.add(&l_wss.mul_scalar(args.w_wss)?)?;
                }
                // Backprop both GPU waveform gradient d_wav and auxiliary scalar losses into shared params
                wav_fake.backward_with_grad(d_wav)?;
                aux_loss.backward()?;
                let _ = clip_grad_norm(&all_gen_params, 1.0)?;
                opt_g.step()?;

                if do_log {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms_step = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"stage\":3,\"spec\":{:.4},\"d\":{:.4},\"adv\":{:.4},\"fm\":{:.4},\"pred\":{:.4},\"lf0\":{:.4},\"wss\":{:.4},\"ms_step\":{:.1},\"elapsed_s\":{:.1}}}",
                        step + 1,
                        sc.spec_loss,
                        sc.d_loss,
                        sc.adv_loss,
                        sc.fm_loss,
                        p_parts.total,
                        p_parts.lf0,
                        wss_val,
                        ms_step,
                        elapsed
                    );
                    append_line(&log_path, &line)?;
                    tracing::info!(
                        "[s3 step {:5}] spec={:.4} d={:.4} adv={:.4} fm={:.4} pred={:.4} lf0={:.4} wss={:.4} ({:.1} ms/step)",
                        step + 1,
                        sc.spec_loss,
                        sc.d_loss,
                        sc.adv_loss,
                        sc.fm_loss,
                        p_parts.total,
                        p_parts.lf0,
                        wss_val,
                        ms_step
                    );
                }
            }
            other => {
                return Err(ChotuError::Invalid(format!(
                    "invalid stage {other}; expected 0, 1, 2, or 3"
                )));
            }
        }

        if (step + 1) % args.save_every == 0 || step + 1 == args.steps {
            save_checkpoint(&args.out_dir, args.stage, step + 1, &pred, &voc)?;
            let eval_dir = args.out_dir.join(format!("eval_s{}_step{}", args.stage, step + 1));
            if args.stage == 0 {
                let sum = eval_oracle(
                    dev,
                    &pred,
                    &voc,
                    &ds,
                    &val_indices,
                    12,
                    &eval_dir,
                    utmos.as_ref(),
                )?;
                tracing::info!(
                    "[eval s0 step {}] oracle n={} utmos={:.3}/{:.3} spike={:.2}dB f0={:.1}Hz iqr={:.1}Hz",
                    step + 1,
                    sum.count,
                    sum.utmos_mean,
                    sum.utmos_min,
                    sum.spike_mean_db,
                    sum.f0_mean_hz,
                    sum.f0_iqr_hz
                );
            } else if args.stage == 1 {
                let (mae, r, ratio) = eval_duration_alignment(dev, &pred, &ds, &val_indices, 64)?;
                tracing::info!(
                    "[eval s1 step {}] dur_mae={:.3} dur_r={:.4} dur_ratio={:.4}",
                    step + 1,
                    mae,
                    r,
                    ratio
                );
            } else if let Some(ref em) = args.eval_manifest
                && (args.stage == 3 || args.init_vocoder.is_some())
            {
                let sum = eval_e2e_manifest(dev, &pred, &voc, em, &eval_dir, utmos.as_ref())?;
                tracing::info!(
                    "[eval s{} step {}] e2e n={} utmos={:.3}/{:.3} spike={:.2}dB f0={:.1}Hz iqr={:.1}Hz insil={:.1}% pau={:.2}",
                    args.stage,
                    step + 1,
                    sum.count,
                    sum.utmos_mean,
                    sum.utmos_min,
                    sum.spike_mean_db,
                    sum.f0_mean_hz,
                    sum.f0_iqr_hz,
                    sum.insil_pct,
                    sum.pauses_mean
                );
            }
        }
    }

    tracing::info!(
        "[done stage {}] steps={} elapsed={:.1}s out={}",
        args.stage,
        args.steps,
        t0.elapsed().as_secs_f32(),
        args.out_dir.display()
    );
    Ok(())
}

fn append_line(path: &Path, line: &str) -> Result<()> {
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{line}")?;
    Ok(())
}
