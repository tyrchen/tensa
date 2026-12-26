//! Built-in evaluation for Chotu-TTS (oracle vocoder & end-to-end TTS rendering + pure-Rust
//! `Utmos22`, Welch PSD spectral spike, and YIN F0/IQR cadence audit).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use tensa_audio_train::{
    utmos::Utmos22,
    verify::{prosody_audit_16k, resample_to_16k, spectral_audit},
    write_wav_24k,
};
use tensa_autograd::Variable;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    cfm::CfmMelNet,
    config::{FS, HOP_80HZ},
    data::{ChotuDataset, rescale_durs_to_hop256},
    error::{ChotuError, Result},
    predictor::ChotuV03Predictor,
    vocoder::ChotuV03Vocoder,
    vocos24k::Vocos24k,
};

/// One evaluation sentence in `eval_kokoro_v11zh.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct EvalSentence {
    /// Utterance identifier (supports both `"id"` and `"name"` manifest keys).
    #[serde(alias = "name")]
    pub id: String,
    /// Optional reference text.
    #[serde(default)]
    pub text: String,
    /// Phoneme token IDs.
    pub ids: Vec<u32>,
}

/// Aggregated objective acoustic audit summary.
#[derive(Debug, Clone, Serialize)]
pub struct EvalSummary {
    /// Number of rendered utterances.
    pub count: usize,
    /// Mean UTMOS22 score (0.0 if UTMOS weights were not provided).
    pub utmos_mean: f32,
    /// Minimum UTMOS22 score across utterances.
    pub utmos_min: f32,
    /// Mean Welch PSD narrowband metallic spike excess (dB).
    pub spike_mean_db: f32,
    /// Mean voiced YIN F0 (Hz).
    pub f0_mean_hz: f32,
    /// Mean F0 interquartile range (Hz).
    pub f0_iqr_hz: f32,
    /// Mean internal silence fraction (%).
    pub insil_pct: f32,
    /// Mean internal pause count.
    pub pauses_mean: f32,
    /// Directory where rendered WAVs were saved.
    pub out_dir: String,
}

/// Renders held-out oracle WAVs using ground-truth 80 Hz features + trained [`ChotuV03Vocoder`].
///
/// # Errors
/// Propagates inference, WAV I/O, or audit errors.
#[allow(clippy::too_many_arguments)]
pub fn eval_oracle<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    predictor: &ChotuV03Predictor<B>,
    vocoder: &ChotuV03Vocoder<B>,
    ds: &ChotuDataset,
    val_indices: &[usize],
    max_clips: usize,
    out_dir: &Path,
    utmos: Option<&Utmos22<B>>,
) -> Result<EvalSummary> {
    std::fs::create_dir_all(out_dir)?;
    let rendered = tensa_autograd::no_grad(|| -> Result<Vec<(PathBuf, Vec<f32>)>> {
        let mut rendered: Vec<(PathBuf, Vec<f32>)> = Vec::new();
        let spk_zero = Tensor::from_slice_i32(dev, &[0], [1])?;
        let dec_spk = predictor.get_dec_spk(&spk_zero)?;

        for &idx in val_indices.iter().take(max_clips) {
            let c = &ds.clips[idx];
            let t = c.frames.min(400);
            if t < 8 {
                continue;
            }
            let lf0 = Variable::constant(Tensor::from_slice_f32(dev, &c.log_f0[..t], [1, t])?);
            let voi = Variable::constant(Tensor::from_slice_f32(dev, &c.voicing[..t], [1, t])?);
            let mcep = Variable::constant(Tensor::from_slice_f32(
                dev,
                &c.mcep[..t * ds.n_mcep],
                [1, t, ds.n_mcep],
            )?);
            let bap = Variable::constant(Tensor::from_slice_f32(
                dev,
                &c.bap[..t * ds.n_bap],
                [1, t, ds.n_bap],
            )?);
            let lat = Variable::constant(Tensor::from_slice_f32(
                dev,
                &vec![0.0_f32; t * vocoder.cfg.latent_dim],
                [1, t, vocoder.cfg.latent_dim],
            )?);
            let eng = Variable::constant(Tensor::from_slice_f32(dev, &c.energy[..t], [1, t])?);
            let wav = vocoder.forward(&lf0, &voi, &mcep, &bap, &lat, &eng, &dec_spk)?;
            let wav_vec = wav.data().to_vec_f32()?;
            let p = out_dir.join(format!("oracle_{}.wav", c.id));
            write_wav_24k(&p, &wav_vec)?;
            rendered.push((p, wav_vec));
        }
        Ok(rendered)
    })?;
    audit_rendered(out_dir, &rendered, utmos)
}

/// Renders end-to-end TTS WAVs on an evaluation manifest (`eval_kokoro_v11zh.json`).
///
/// # Errors
/// Propagates JSON, inference, WAV I/O, or audit errors.
pub fn eval_e2e_manifest<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    predictor: &ChotuV03Predictor<B>,
    vocoder: &ChotuV03Vocoder<B>,
    manifest_path: &Path,
    out_dir: &Path,
    utmos: Option<&Utmos22<B>>,
) -> Result<EvalSummary> {
    std::fs::create_dir_all(out_dir)?;
    let txt = std::fs::read_to_string(manifest_path)?;
    let items: Vec<EvalSentence> = serde_json::from_str(&txt)?;
    let rendered = tensa_autograd::no_grad(|| -> Result<Vec<(PathBuf, Vec<f32>)>> {
        let mut rendered: Vec<(PathBuf, Vec<f32>)> = Vec::new();
        for item in &items {
            let (_durs, pred_out) = predictor.infer_single(dev, &item.ids, 0)?;
            let wav = vocoder.forward(
                &pred_out.lf0,
                &pred_out.voi,
                &pred_out.mcep,
                &pred_out.bap,
                &pred_out.latent,
                &pred_out.energy,
                &pred_out.dec_spk,
            )?;
            let wav_vec = wav.data().to_vec_f32()?;
            let p = out_dir.join(format!("{}.wav", item.id));
            write_wav_24k(&p, &wav_vec)?;
            rendered.push((p, wav_vec));
        }
        Ok(rendered)
    })?;
    audit_rendered(out_dir, &rendered, utmos)
}

/// Renders held-out oracle WAVs using ground-truth 24 kHz audio -> `Vocos24k::extract_mel` -> `Vocos24k::forward`.
///
/// # Errors
/// Propagates inference, WAV I/O, or audit errors.
pub fn eval_oracle_vocos24k<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    vocos: &Vocos24k<B>,
    ds: &ChotuDataset,
    val_indices: &[usize],
    max_clips: usize,
    out_dir: &Path,
    utmos: Option<&Utmos22<B>>,
) -> Result<EvalSummary> {
    std::fs::create_dir_all(out_dir)?;
    let rendered = tensa_autograd::no_grad(|| -> Result<Vec<(PathBuf, Vec<f32>)>> {
        let mut rendered = Vec::new();
        for &idx in val_indices.iter().take(max_clips) {
            let c = &ds.clips[idx];
            let max_s = c.wav_i16.len().min(120_000);
            if max_s < 2048 {
                continue;
            }
            let wav_f32: Vec<f32> = c.wav_i16[..max_s]
                .iter()
                .map(|&s| f32::from(s) / 32768.0)
                .collect();
            let wav_t = Tensor::from_slice_f32(dev, &wav_f32, [1, max_s])?;
            let mel = vocos.extract_mel(&wav_t)?;
            let wav_rec = vocos.forward(&Variable::constant(mel))?;
            let wav_vec = wav_rec.data().to_vec_f32()?;
            let p = out_dir.join(format!("oracle_vocos_{}.wav", c.id));
            write_wav_24k(&p, &wav_vec)?;
            rendered.push((p, wav_vec));
        }
        Ok(rendered)
    })?;
    audit_rendered(out_dir, &rendered, utmos)
}

/// Renders end-to-end TTS WAVs on an evaluation manifest using `ChotuV03Predictor` (`mel100`) + `Vocos24k`.
///
/// # Errors
/// Propagates JSON, inference, WAV I/O, or audit errors.
pub fn eval_e2e_manifest_vocos24k<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    predictor: &ChotuV03Predictor<B>,
    vocos: &Vocos24k<B>,
    manifest_path: &Path,
    out_dir: &Path,
    utmos: Option<&Utmos22<B>>,
) -> Result<EvalSummary> {
    std::fs::create_dir_all(out_dir)?;
    let txt = std::fs::read_to_string(manifest_path)?;
    let items: Vec<EvalSentence> = serde_json::from_str(&txt)?;
    let rendered = tensa_autograd::no_grad(|| -> Result<Vec<(PathBuf, Vec<f32>)>> {
        let mut rendered = Vec::new();
        for item in &items {
            let (_durs, pred_out) = predictor.infer_single(dev, &item.ids, 0)?;
            let mel100 = pred_out.mel100.as_ref().ok_or_else(|| {
                ChotuError::Invalid("predictor missing mel_head (set n_mel=100)".to_owned())
            })?;
            let wav = vocos.forward(mel100)?;
            let wav_vec = wav.data().to_vec_f32()?;
            let p = out_dir.join(format!("{}.wav", item.id));
            write_wav_24k(&p, &wav_vec)?;
            rendered.push((p, wav_vec));
        }
        Ok(rendered)
    })?;
    audit_rendered(out_dir, &rendered, utmos)
}

/// Renders end-to-end TTS WAVs using `ChotuV03Predictor` -> `CfmMelNet` (OT-CFM + CFG) -> `Vocos24k`.
///
/// # Errors
/// Propagates JSON, inference, WAV I/O, or audit errors.
#[allow(clippy::too_many_arguments)]
pub fn eval_e2e_manifest_cfm<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    predictor: &ChotuV03Predictor<B>,
    cfm: &CfmMelNet<B>,
    vocos: &Vocos24k<B>,
    manifest_path: &Path,
    out_dir: &Path,
    utmos: Option<&Utmos22<B>>,
    n_steps: usize,
    cfg_scale: f32,
    temperature: f32,
) -> Result<EvalSummary> {
    std::fs::create_dir_all(out_dir)?;
    let txt = std::fs::read_to_string(manifest_path)?;
    let items: Vec<EvalSentence> = serde_json::from_str(&txt)?;
    let rendered = tensa_autograd::no_grad(|| -> Result<Vec<(PathBuf, Vec<f32>)>> {
        let mut rendered = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let (_durs, pred_out) = predictor.infer_single(dev, &item.ids, 0)?;
            let mel_pred = pred_out.mel100.as_ref().ok_or_else(|| {
                ChotuError::Invalid("predictor missing mel_head (set n_mel=100)".to_owned())
            })?;
            let h_mel = pred_out.h_mel.as_ref().ok_or_else(|| {
                ChotuError::Invalid("predictor missing h_mel".to_owned())
            })?;
            let mel_sharp = cfm.sample_mel(
                mel_pred.data(),
                h_mel.data(),
                pred_out.dec_spk.data(),
                n_steps,
                cfg_scale,
                temperature,
                42 + i as u64,
            )?;
            let wav = vocos.forward(&mel_sharp)?;
            let wav_vec = wav.data().to_vec_f32()?;
            let p = out_dir.join(format!("{}.wav", item.id));
            write_wav_24k(&p, &wav_vec)?;
            rendered.push((p, wav_vec));
        }
        Ok(rendered)
    })?;
    audit_rendered(out_dir, &rendered, utmos)
}

/// Computes held-out duration alignment metrics (`mae`, `pearson_r`, `total_ratio`).
///
/// # Errors
/// Propagates inference errors.
pub fn eval_duration_alignment<B: PrimBackend>(
    dev: &Device<B>,
    predictor: &ChotuV03Predictor<B>,
    ds: &ChotuDataset,
    val_indices: &[usize],
    max_clips: usize,
    hop_256: bool,
) -> Result<(f32, f32, f32)> {
    let (pred_all, gt_all) = tensa_autograd::no_grad(|| -> Result<(Vec<f32>, Vec<f32>)> {
        let mut pred_all = Vec::new();
        let mut gt_all = Vec::new();
        for &idx in val_indices.iter().take(max_clips) {
            let c = &ds.clips[idx];
            let ids_i32: Vec<i32> = c.ids.iter().map(|&x| x as i32).collect();
            let ids_t = Tensor::from_slice_i32(dev, &ids_i32, [1, ids_i32.len()])?;
            let spk_t = Tensor::from_slice_i32(dev, &[c.spk_id as i32], [1])?;
            let (_enc, log_dur) = predictor.encode_phonemes(&ids_t, &spk_t, None, None)?;
            let ld = log_dur.data().to_vec_f32()?;
            let gt_durs = if hop_256 {
                rescale_durs_to_hop256(&c.durs, c.wav_i16.len())
            } else {
                c.durs.clone()
            };
            for (&p_ld, &gt_d) in ld.iter().zip(gt_durs.iter()) {
                pred_all.push(p_ld.clamp(-2.0, 5.0).exp());
                gt_all.push(gt_d.max(1) as f32);
            }
        }
        Ok((pred_all, gt_all))
    })?;
    if pred_all.is_empty() {
        return Ok((0.0, 0.0, 1.0));
    }
    let n = pred_all.len() as f64;
    let mae = pred_all
        .iter()
        .zip(gt_all.iter())
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .sum::<f64>()
        / n;
    let sum_p: f64 = pred_all.iter().map(|&x| f64::from(x)).sum();
    let sum_g: f64 = gt_all.iter().map(|&x| f64::from(x)).sum();
    let ratio = (sum_p / sum_g.max(1.0)) as f32;
    let mp = sum_p / n;
    let mg = sum_g / n;
    let mut cov = 0.0_f64;
    let mut vp = 0.0_f64;
    let mut vg = 0.0_f64;
    for (&a, &b) in pred_all.iter().zip(gt_all.iter()) {
        let da = f64::from(a) - mp;
        let db = f64::from(b) - mg;
        cov += da * db;
        vp += da * da;
        vg += db * db;
    }
    let r = if vp > 1e-12 && vg > 1e-12 {
        (cov / (vp * vg).sqrt()) as f32
    } else {
        0.0
    };
    Ok((mae as f32, r, ratio))
}

fn audit_rendered<B: PrimBackend + TrainBackend>(
    out_dir: &Path,
    rendered: &[(PathBuf, Vec<f32>)],
    utmos: Option<&Utmos22<B>>,
) -> Result<EvalSummary> {
    if rendered.is_empty() {
        return Ok(EvalSummary {
            count: 0,
            utmos_mean: 0.0,
            utmos_min: 0.0,
            spike_mean_db: 0.0,
            f0_mean_hz: 0.0,
            f0_iqr_hz: 0.0,
            insil_pct: 0.0,
            pauses_mean: 0.0,
            out_dir: out_dir.display().to_string(),
        });
    }
    let mut utmos_scores = Vec::new();
    let mut spikes = Vec::new();
    let mut f0s = Vec::new();
    let mut iqrs = Vec::new();
    let mut insils = Vec::new();
    let mut pauses = Vec::new();

    for (_p, wav) in rendered {
        if wav.len() < HOP_80HZ * 4 {
            continue;
        }
        let spec = spectral_audit(wav, FS as u32);
        spikes.push(spec.max_spike_db);
        let wav16 = resample_to_16k(wav, FS as u32)?;
        let pros = prosody_audit_16k(&wav16, None);
        if pros.f0_med_hz > 10.0 {
            f0s.push(pros.f0_med_hz);
            iqrs.push(pros.f0_iqr_hz);
        }
        insils.push(pros.inner_sil_ratio * 100.0);
        pauses.push(pros.inner_pauses as f32);
        if let Some(u) = utmos {
            utmos_scores.push(u.score_16k(&wav16)?);
        }
    }

    let mean = |xs: &[f32]| -> f32 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f32>() / xs.len() as f32
        }
    };
    let utmos_min = utmos_scores
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);

    Ok(EvalSummary {
        count: rendered.len(),
        utmos_mean: mean(&utmos_scores),
        utmos_min: if utmos_scores.is_empty() {
            0.0
        } else {
            utmos_min
        },
        spike_mean_db: mean(&spikes),
        f0_mean_hz: mean(&f0s),
        f0_iqr_hz: mean(&iqrs),
        insil_pct: mean(&insils),
        pauses_mean: mean(&pauses),
        out_dir: out_dir.display().to_string(),
    })
}

/// Optionally loads `Utmos22` from an explicit safetensors path onto the active backend.
///
/// # Errors
/// Propagates model load errors when a path is specified.
pub fn maybe_load_utmos<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    path: Option<&Path>,
) -> Result<Option<Utmos22<B>>> {
    let Some(p) = path else {
        return Ok(None);
    };
    Ok(Some(Utmos22::load(Arc::clone(dev.backend()), p)?))
}
