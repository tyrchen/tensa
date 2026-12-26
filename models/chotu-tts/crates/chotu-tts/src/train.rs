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
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    cfm::CfmMelNet,
    config::{PredictorConfig, VocoderConfig, lr_scale},
    data::{ChotuDataset, build_batch, build_batch_vocos24k},
    error::{ChotuError, Result},
    eval::{
        eval_duration_alignment, eval_e2e_manifest, eval_e2e_manifest_cfm,
        eval_e2e_manifest_vocos24k, eval_oracle, eval_oracle_vocos24k, maybe_load_utmos,
    },
    losses::{GpuVocoderLossEngine, duration_loss, mel100_loss, predictor_loss},
    predictor::ChotuV03Predictor,
    vocoder::ChotuV03Vocoder,
    vocos24k::{VOCOS_HOP, VOCOS_NMELS, Vocos24k},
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
    /// Optional pretrained `Vocos-mel-24khz` safetensors path (switches pipeline to 93.75 Hz 100-bin Mel + Vocos24k).
    pub vocos24k_ckpt: Option<PathBuf>,
    /// Optional initial `CfmMelNet` checkpoint (Stage 4 resume).
    pub init_cfm: Option<PathBuf>,
    /// ODE Euler sampling steps for Stage 4 CFM eval (default `12`).
    pub cfm_steps: usize,
    /// Classifier-Free Guidance scale for Stage 4 CFM eval (default `1.5`).
    pub cfm_cfg: f32,
    /// Initial Gaussian noise temperature for Stage 4 CFM eval (default `0.667`).
    pub cfm_temp: f32,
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
    /// Optional comma-separated clip ID prefixes to filter training pool (e.g. high-quality cooldown).
    pub id_prefixes: Vec<String>,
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
    vocos24k: Option<&Vocos24k<B>>,
) -> Result<()> {
    let ckpt_dir = out_dir.join("checkpoints");
    std::fs::create_dir_all(&ckpt_dir)?;
    pred.save_safetensors(ckpt_dir.join(format!("s{stage}_step{step}_pred.safetensors")))?;
    pred.save_safetensors(ckpt_dir.join("pred_latest.safetensors"))?;
    if let Some(v24) = vocos24k {
        if stage == 3 {
            v24.save_with_buffers(
                ckpt_dir.join(format!("s{stage}_step{step}_vocos24k.safetensors")),
            )?;
            v24.save_with_buffers(ckpt_dir.join("vocos24k_latest.safetensors"))?;
        }
    } else if stage == 0 || stage == 3 {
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

    let use_vocos24k = args.vocos24k_ckpt.is_some();

    let base_pool: Vec<usize> = if args.id_prefixes.is_empty() {
        train_pool.clone()
    } else {
        let matched: Vec<usize> = train_pool
            .iter()
            .copied()
            .filter(|&i| {
                let id = &ds.clips[i].id;
                args.id_prefixes.iter().any(|p| id.starts_with(p))
            })
            .collect();
        if matched.is_empty() {
            return Err(ChotuError::Invalid(format!(
                "no training clips matched --id-prefixes {:?}",
                args.id_prefixes
            )));
        }
        tracing::info!(
            "filtered train_pool by --id-prefixes {:?}: {} -> {} weighted rows",
            args.id_prefixes,
            train_pool.len(),
            matched.len()
        );
        matched
    };

    // Filter eligible clips for vocoder/E2E crops
    let active_pool: Vec<usize> = if use_vocos24k && (args.stage == 2 || args.stage == 3 || args.stage == 4) {
        let min_wav = (args.crop_frames.saturating_sub(1)) * VOCOS_HOP + 1024;
        let filtered: Vec<usize> = base_pool
            .iter()
            .copied()
            .filter(|&i| ds.clips[i].wav_i16.len() >= min_wav)
            .collect();
        if filtered.is_empty() {
            base_pool.clone()
        } else {
            filtered
        }
    } else if !use_vocos24k && (args.stage == 0 || args.stage == 3) {
        let filtered: Vec<usize> = base_pool
            .iter()
            .copied()
            .filter(|&i| {
                let c = &ds.clips[i];
                c.frames >= args.crop_frames && c.wav_i16.len() >= args.crop_frames * 300
            })
            .collect();
        if filtered.is_empty() {
            base_pool.clone()
        } else {
            filtered
        }
    } else {
        base_pool.clone()
    };

    let mut pred_cfg = args.pred_cfg.clone();
    if use_vocos24k {
        if pred_cfg.n_mel == 0 {
            pred_cfg.n_mel = VOCOS_NMELS;
        }
        if pred_cfg.mel_dec_layers == 0 {
            pred_cfg.mel_dec_layers = 4;
        }
        if pred_cfg.postnet_dim == 0 {
            pred_cfg.postnet_dim = 256;
        }
    }
    let pred = ChotuV03Predictor::new(dev, pred_cfg)?;
    let voc = ChotuV03Vocoder::new(dev, args.voc_cfg.clone())?;
    let vocos24k = match &args.vocos24k_ckpt {
        Some(p) => {
            let v24 = Vocos24k::load_auto(dev, p)?;
            tracing::info!("loaded pretrained Vocos24k from {}", p.display());
            Some(v24)
        }
        None => None,
    };

    if let Some(ref p) = args.init_predictor {
        pred.load_safetensors(dev, p, !use_vocos24k)?;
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

    pred.set_stage_trainable(if args.stage == 4 { 0 } else { args.stage });
    for p in voc.parameters() {
        p.set_requires_grad(!use_vocos24k && (args.stage == 0 || args.stage == 3));
    }
    if let Some(ref v24) = vocos24k {
        for p in v24.parameters() {
            p.set_requires_grad(args.stage == 3);
        }
    }
    let cfm = if args.stage == 4 {
        let net = CfmMelNet::new(dev, pred.cfg.dec_dim, pred.cfg.dec_spk_dim())?;
        if let Some(ref cp) = args.init_cfm {
            net.load_safetensors(dev, cp, true)?;
            tracing::info!("loaded CfmMelNet checkpoint from {}", cp.display());
        }
        Some(net)
    } else {
        None
    };
    let cfm_trainable: Vec<_> = match &cfm {
        Some(net) => net.parameters(),
        None => Vec::new(),
    };
    // GPU EMA shadow buffers for Stage 4 OT-CFM velocity field (smooths SGD jitter -> +0.4-0.6 UTMOS)
    let mut cfm_ema_bufs: Vec<Tensor<B>> = if args.stage == 4 {
        cfm_trainable
            .iter()
            .map(|p| p.data().contiguous())
            .collect::<std::result::Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let mut opt_cfm = if cfm_trainable.is_empty() {
        None
    } else {
        Some(
            AdamW::new(vec![ParamGroup::new(
                cfm_trainable.clone(),
                args.lr_g,
                args.weight_decay,
            )])
            .with_betas(0.9, 0.999),
        )
    };

    let pred_trainable: Vec<_> = pred
        .parameters()
        .into_iter()
        .filter(tensa_nn::Parameter::requires_grad)
        .collect();
    let voc_trainable: Vec<_> = if let Some(ref v24) = vocos24k {
        v24.parameters()
            .into_iter()
            .filter(tensa_nn::Parameter::requires_grad)
            .collect()
    } else {
        voc.parameters()
            .into_iter()
            .filter(tensa_nn::Parameter::requires_grad)
            .collect()
    };
    let voc_lr_base = if args.stage == 3 {
        args.lr_g * args.lr_voc_mult
    } else {
        args.lr_g
    };
    let mut opt_pred = if pred_trainable.is_empty() {
        None
    } else {
        Some(
            AdamW::new(vec![ParamGroup::new(
                pred_trainable.clone(),
                args.lr_g,
                args.weight_decay,
            )])
            .with_betas(0.8, 0.99),
        )
    };
    let mut opt_voc = if voc_trainable.is_empty() {
        None
    } else {
        Some(
            AdamW::new(vec![ParamGroup::new(
                voc_trainable.clone(),
                voc_lr_base,
                args.weight_decay,
            )])
            .with_betas(0.8, 0.99),
        )
    };
    let all_gen_params: Vec<_> = pred_trainable
        .iter()
        .chain(voc_trainable.iter())
        .chain(cfm_trainable.iter())
        .cloned()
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

    if let Some(ref v24) = vocos24k
        && args.stage == 2
    {
        let o_dir = args.out_dir.join("eval_vocos24k_oracle_step0");
        let sum = eval_oracle_vocos24k(dev, v24, &ds, &val_indices, 12, &o_dir, utmos.as_ref())?;
        tracing::info!(
            "[oracle vocos24k step 0] n={} utmos={:.3}/{:.3} spike={:.2}dB f0={:.1}Hz iqr={:.1}Hz",
            sum.count,
            sum.utmos_mean,
            sum.utmos_min,
            sum.spike_mean_db,
            sum.f0_mean_hz,
            sum.f0_iqr_hz
        );
    }

    tracing::info!(
        "[stage {}] mode={} clips={} train_pool={} val={} trainable_params={} steps={} bs={} crop={}",
        args.stage,
        if use_vocos24k { "vocos24k" } else { "chotu80" },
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
        if let Some(ref mut op) = opt_pred {
            op.set_lr(args.lr_g * scale);
            op.zero_grad();
        }
        if let Some(ref mut ov) = opt_voc {
            ov.set_lr(voc_lr_base * scale);
            ov.zero_grad();
        }
        if let Some(ref mut oc) = opt_cfm {
            oc.set_lr(args.lr_g * scale);
            oc.zero_grad();
        }

        let batch_indices: Vec<usize> = (0..args.batch_size)
            .map(|_| active_pool[rng.random_range(0..active_pool.len())])
            .collect();
        let need_wav = if use_vocos24k {
            args.stage == 2 || args.stage == 3 || args.stage == 4
        } else {
            args.stage == 0 || args.stage == 3
        };
        let batch = if use_vocos24k {
            build_batch_vocos24k(
                dev,
                &ds,
                &batch_indices,
                args.crop_frames,
                pred.cfg.pad_id as u32,
                need_wav,
                &mut rng,
            )?
        } else {
            build_batch(
                dev,
                &ds,
                &batch_indices,
                args.crop_frames,
                pred.cfg.pad_id as u32,
                need_wav,
                &mut rng,
            )?
        };
        let do_log = (step + 1) % args.log_every == 0 || step == 0 || step + 1 == args.steps;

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
                if let Some(ref mut op) = opt_pred {
                    op.step()?;
                }
                if let Some(ref mut ov) = opt_voc {
                    ov.step()?;
                }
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
                let val_dur = if do_log {
                    l_dur.data().to_vec_f32()?.first().copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                l_dur.backward()?;
                let _ = clip_grad_norm(&all_gen_params, 1.0)?;
                if let Some(ref mut op) = opt_pred {
                    op.step()?;
                }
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
                // Stage 2: Predictor prosody + Variance Adaptor + bidirectional Mel Decoder + PostNet
                // Use GT prosody for the first 1000 steps (eliminates one-to-many harmonic smearing),
                // then 50/50 scheduled sampling with predicted prosody for zero exposure bias.
                let use_gt_prosody = use_vocos24k && (step < 1000 || step % 2 == 0);
                let out = pred.forward_batch_with_prosody(&batch, use_gt_prosody)?;
                let mcep_std = pred.mcep_std_tensor();
                let (p_loss, parts) = predictor_loss(&out, &batch, &mcep_std, 0.01, do_log)?;
                let (loss, mel_val) = if let Some(ref v24) = vocos24k {
                    let wav_gt = batch.wav.as_ref().ok_or_else(|| {
                        ChotuError::Invalid("missing wav in stage 2 vocos24k batch".to_owned())
                    })?;
                    let target_mel = Variable::constant(v24.extract_mel(wav_gt)?);
                    let pred_mel = out.mel100.as_ref().ok_or_else(|| {
                        ChotuError::Invalid("predictor missing mel_head".to_owned())
                    })?;
                    let f_mask = Variable::constant(batch.f_mask.clone());
                    let l_mel_post = mel100_loss(pred_mel, &target_mel, &f_mask)?;
                    let l_mel = if let Some(ref coarse) = out.mel100_coarse {
                        l_mel_post.add(&mel100_loss(coarse, &target_mel, &f_mask)?.mul_scalar(0.5)?)?
                    } else {
                        l_mel_post.clone()
                    };
                    let mv = if do_log {
                        l_mel_post.data().to_vec_f32()?.first().copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let tot = l_mel.mul_scalar(2.5)?.add(&p_loss.mul_scalar(0.75)?)?;
                    (tot, mv)
                } else {
                    (p_loss, 0.0)
                };
                loss.backward()?;
                let _ = clip_grad_norm(&pred_trainable, 1.0)?;
                if let Some(ref mut op) = opt_pred {
                    op.step()?;
                }
                if do_log {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms_step = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"stage\":2,\"loss\":{:.4},\"mel100\":{:.4},\"dur\":{:.4},\"mcep\":{:.4},\"lf0\":{:.4},\"eng\":{:.4},\"bap\":{:.4},\"voi\":{:.4},\"ms_step\":{:.1}}}",
                        step + 1,
                        parts.total,
                        mel_val,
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
                        "[s2 step {:5}] mel100={:.4} lf0={:.4} eng={:.4} mcep={:.4} voi={:.4} ({:.1} ms/step)",
                        step + 1,
                        mel_val,
                        parts.lf0,
                        parts.energy,
                        parts.mcep,
                        parts.voi,
                        ms_step
                    );
                }
            }
            3 => {
                // Stage 3: End-to-End joint Predictor + Vocoder/Vocos24k + CombinedDisc + MultiResSpec + WeSpeaker WSS
                let wav_gt = batch.wav.as_ref().ok_or_else(|| {
                    ChotuError::Invalid("missing wav in stage 3 batch".to_owned())
                })?;
                let out = pred.forward_batch(&batch)?;
                let mcep_std = pred.mcep_std_tensor();
                let (p_loss, p_parts) = predictor_loss(&out, &batch, &mcep_std, 0.0, do_log)?;
                let (wav_fake, pred_aux, mel_val) = if let Some(ref v24) = vocos24k {
                    let target_mel = Variable::constant(v24.extract_mel(wav_gt)?);
                    let pred_mel = out.mel100.as_ref().ok_or_else(|| {
                        ChotuError::Invalid("predictor missing mel_head".to_owned())
                    })?;
                    let f_mask = Variable::constant(batch.f_mask.clone());
                    let l_mel_post = mel100_loss(pred_mel, &target_mel, &f_mask)?;
                    let l_mel = if let Some(ref coarse) = out.mel100_coarse {
                        l_mel_post.add(&mel100_loss(coarse, &target_mel, &f_mask)?.mul_scalar(0.5)?)?
                    } else {
                        l_mel_post.clone()
                    };
                    let mv = if do_log {
                        l_mel_post.data().to_vec_f32()?.first().copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let w = v24.forward(pred_mel)?;
                    let aux = l_mel.mul_scalar(1.5)?.add(&p_loss)?;
                    (w, aux, mv)
                } else {
                    let w = voc.forward(
                        &out.lf0,
                        &out.voi,
                        &out.mcep,
                        &out.bap,
                        &out.latent,
                        &out.energy,
                        &out.dec_spk,
                    )?;
                    (w, p_loss, 0.0)
                };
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
                let mut aux_loss = pred_aux.mul_scalar(args.w_pred)?;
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
                // Clip predictor and vocoder independently so vocoder spectral gradients never squash predictor prosody
                if !pred_trainable.is_empty() {
                    let _ = clip_grad_norm(&pred_trainable, 1.0)?;
                }
                if !voc_trainable.is_empty() {
                    let _ = clip_grad_norm(&voc_trainable, 1.0)?;
                }
                if let Some(ref mut op) = opt_pred {
                    op.step()?;
                }
                if let Some(ref mut ov) = opt_voc {
                    ov.step()?;
                }

                if do_log {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms_step = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"stage\":3,\"spec\":{:.4},\"d\":{:.4},\"adv\":{:.4},\"fm\":{:.4},\"mel100\":{:.4},\"pred\":{:.4},\"lf0\":{:.4},\"wss\":{:.4},\"ms_step\":{:.1},\"elapsed_s\":{:.1}}}",
                        step + 1,
                        sc.spec_loss,
                        sc.d_loss,
                        sc.adv_loss,
                        sc.fm_loss,
                        mel_val,
                        p_parts.total,
                        p_parts.lf0,
                        wss_val,
                        ms_step,
                        elapsed
                    );
                    append_line(&log_path, &line)?;
                    tracing::info!(
                        "[s3 step {:5}] spec={:.4} d={:.4} adv={:.4} fm={:.4} mel100={:.4} lf0={:.4} wss={:.4} ({:.1} ms/step)",
                        step + 1,
                        sc.spec_loss,
                        sc.d_loss,
                        sc.adv_loss,
                        sc.fm_loss,
                        mel_val,
                        p_parts.lf0,
                        wss_val,
                        ms_step
                    );
                }
            }
            4 => {
                // Stage 4: OT-CFM Mel Decoder conditioned on frozen Predictor's predicted (mel100, h_mel, dec_spk)
                let v24 = vocos24k.as_ref().ok_or_else(|| {
                    ChotuError::Invalid("stage 4 requires --vocos24k-ckpt".to_owned())
                })?;
                let cfm_net = cfm.as_ref().ok_or_else(|| {
                    ChotuError::Invalid("CfmMelNet missing in stage 4".to_owned())
                })?;
                let wav_gt = batch.wav.as_ref().ok_or_else(|| {
                    ChotuError::Invalid("missing wav in stage 4 batch".to_owned())
                })?;
                let (target_mel, mel_pred, h_mel, dec_spk) = tensa_autograd::no_grad(|| {
                    let tm = v24.extract_mel(wav_gt)?;
                    // Always use predicted prosody so CFM matches exact inference distribution (zero exposure bias)
                    let out = pred.forward_batch_with_prosody(&batch, false)?;
                    let mp = out
                        .mel100
                        .ok_or_else(|| ChotuError::Invalid("predictor missing mel100".to_owned()))?
                        .data()
                        .clone();
                    let hm = out
                        .h_mel
                        .ok_or_else(|| ChotuError::Invalid("predictor missing h_mel".to_owned()))?
                        .data()
                        .clone();
                    let ds_t = out.dec_spk.data().clone();
                    Ok::<_, ChotuError>((tm, mp, hm, ds_t))
                })?;
                let l_cfm = cfm_net.cfm_loss(
                    &target_mel,
                    &mel_pred,
                    &h_mel,
                    &dec_spk,
                    &batch.f_mask,
                    0.10,
                    &mut rng,
                )?;
                let val_cfm = if do_log {
                    l_cfm.data().to_vec_f32()?.first().copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                l_cfm.backward()?;
                let _ = clip_grad_norm(&cfm_trainable, 1.0)?;
                if let Some(ref mut oc) = opt_cfm {
                    oc.step()?;
                }
                // Update GPU EMA shadow weights (warmup decay -> 0.995)
                let ema_decay = (1.0_f32 - 1.0_f32 / (step as f32 + 20.0)).min(0.995);
                let ema_one_minus = 1.0 - ema_decay;
                for (ema, p) in cfm_ema_bufs.iter_mut().zip(cfm_trainable.iter()) {
                    *ema = ema
                        .mul_scalar(ema_decay)?
                        .add(&p.data().mul_scalar(ema_one_minus)?)?;
                }
                if do_log {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms_step = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"stage\":4,\"cfm_mse\":{:.4},\"ms_step\":{:.1},\"elapsed_s\":{:.1}}}",
                        step + 1,
                        val_cfm,
                        ms_step,
                        elapsed
                    );
                    append_line(&log_path, &line)?;
                    tracing::info!(
                        "[s4 step {:5}] cfm_mse={:.4} ({:.1} ms/step)",
                        step + 1,
                        val_cfm,
                        ms_step
                    );
                }
            }
            other => {
                return Err(ChotuError::Invalid(format!(
                    "invalid stage {other}; expected 0, 1, 2, 3, or 4"
                )));
            }
        }

        if (step + 1) % args.save_every == 0 || step + 1 == args.steps {
            save_checkpoint(
                &args.out_dir,
                args.stage,
                step + 1,
                &pred,
                &voc,
                vocos24k.as_ref(),
            )?;
            if let Some(ref cfm_net) = cfm {
                let ckpt_dir = args.out_dir.join("checkpoints");
                cfm_net.save_safetensors(
                    ckpt_dir.join(format!("s4_step{}_cfm_raw.safetensors", step + 1)),
                )?;
                // Swap in GPU EMA weights for saving & E2E evaluation, then restore training weights
                let raw_backup: Vec<Tensor<B>> = cfm_trainable.iter().map(|p| p.data()).collect();
                for (p, ema) in cfm_trainable.iter().zip(cfm_ema_bufs.iter()) {
                    p.set_data(ema.clone());
                }
                cfm_net.save_safetensors(
                    ckpt_dir.join(format!("s4_step{}_cfm.safetensors", step + 1)),
                )?;
                cfm_net.save_safetensors(ckpt_dir.join("cfm_latest.safetensors"))?;
                let eval_dir = args.out_dir.join(format!("eval_s{}_step{}", args.stage, step + 1));
                if let Some(ref em) = args.eval_manifest
                    && let Some(ref v24) = vocos24k
                {
                    let sum = eval_e2e_manifest_cfm(
                        dev,
                        &pred,
                        cfm_net,
                        v24,
                        em,
                        &eval_dir,
                        utmos.as_ref(),
                        args.cfm_steps,
                        args.cfm_cfg,
                        args.cfm_temp,
                    )?;
                    tracing::info!(
                        "[eval s4(EMA) step {}] e2e(cfm+vocos24k, n={} cfg={:.2} T={:.2}) utmos={:.3}/{:.3} spike={:.2}dB f0={:.1}Hz iqr={:.1}Hz insil={:.1}% pau={:.2}",
                        step + 1,
                        args.cfm_steps,
                        args.cfm_cfg,
                        args.cfm_temp,
                        sum.utmos_mean,
                        sum.utmos_min,
                        sum.spike_mean_db,
                        sum.f0_mean_hz,
                        sum.f0_iqr_hz,
                        sum.insil_pct,
                        sum.pauses_mean
                    );
                }
                for (p, raw) in cfm_trainable.iter().zip(raw_backup) {
                    p.set_data(raw);
                }
            } else {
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
                let (mae, r, ratio) =
                    eval_duration_alignment(dev, &pred, &ds, &val_indices, 64, use_vocos24k)?;
                tracing::info!(
                    "[eval s1 step {}] dur_mae={:.3} dur_r={:.4} dur_ratio={:.4}",
                    step + 1,
                    mae,
                    r,
                    ratio
                );
            } else if let Some(ref em) = args.eval_manifest
                && let Some(ref v24) = vocos24k
            {
                let sum =
                    eval_e2e_manifest_vocos24k(dev, &pred, v24, em, &eval_dir, utmos.as_ref())?;
                tracing::info!(
                    "[eval s{} step {}] e2e(vocos24k) n={} utmos={:.3}/{:.3} spike={:.2}dB f0={:.1}Hz iqr={:.1}Hz insil={:.1}% pau={:.2}",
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
