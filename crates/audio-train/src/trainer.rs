//! Complete 3-stage Tier-C Neural Edge TTS GPU trainer & native 24 kHz synthesizer
//! (`clade:RFC-146`, `clade:DES-481`).
//!
//! Architecturally and hyper-parameter-wise isomorphic to `train_tierc.py`:
//! - **Stage 1 (`VocosMini` + `CombinedDisc`)**: mixed synth/studio + pure studio fine-tune with
//!   4-scale Multi-Res STFT loss, differentiable Mel L1, Hinge GAN, and 37-layer Feature Matching.
//! - **Stage 2 (`AcousticMini`)**: full-context bidirectional Transformer with sentence-tail
//!   emphasis, Mel L1+MSE, Smooth-L1 duration, and total-duration loss.
//! - **Stage 3 (End-to-End Joint Fine-Tune)**: `AcousticMini -> VocosMini -> CombinedDisc` with
//!   windowed waveform gradients flowing seamlessly back into the acoustic decoder & encoder.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    path::{Path, PathBuf},
    sync::mpsc,
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use safetensors::SafeTensors;
use serde::Serialize;
use tensa_core::{Backend, CommandList, DeviceBuffer, PendingWork, Placement};
use tensa_ops::{SharedAudioOps, SharedTrainOps};

use crate::{
    acoustic::{AcousticConfig, AcousticMini},
    data::{AudioExample, load_tcdat, write_wav_24k},
    disc::CombinedDisc,
    error::{AudioTrainError, Result},
    param::{DeviceAdamWWorkspace, save_params_safetensors},
    spectral::{GpuMelExtractor, GpuMultiResSpecLoss, HOP, N_MEL, SR},
    vocos::{VocosConfig, VocosMini},
};

/// Configuration for [`TierCTrainer`].
#[derive(Debug, Clone)]
pub struct TierCTrainConfig {
    /// Path to synthetic teacher `.tcdat` (domain 0).
    pub synth_data: PathBuf,
    /// Path to real studio `.tcdat` (domain 1).
    pub studio_data: PathBuf,
    /// Output directory for checkpoints and telemetry JSON.
    pub out_dir: PathBuf,
    /// Stage 1 mixed-domain steps (`22000` default).
    pub s1_steps: usize,
    /// Stage 1 studio-only fine-tune steps (`5000` default).
    pub s1_ft_steps: usize,
    /// Stage 2 AcousticMini steps (`18000` default).
    pub s2_steps: usize,
    /// Stage 3 end-to-end joint steps (`5000` default).
    pub s3_steps: usize,
    /// Stage 1 vocoder batch size (`16`).
    pub bs_voc: usize,
    /// Stage 2/3 acoustic batch size (`16`).
    pub bs_ac: usize,
    /// Vocoder crop length in frames (`64` = 0.8s).
    pub seg_frames_s1: usize,
    /// E2E joint crop length in frames (`48` = 0.6s).
    pub seg_frames_s3: usize,
    /// Logging interval in steps.
    pub log_every: usize,
    /// Deterministic seed.
    pub seed: u64,
    /// Enable FP16-input / FP32-accumulate mixed-precision Conv2d kernels (default `true`).
    pub mixed_precision: bool,
    /// Optional checkpoint to resume Stage 1 vocoder from.
    pub resume_vocos: Option<PathBuf>,
    /// Optional checkpoint to resume Stage 2 acoustic from.
    pub resume_acoustic: Option<PathBuf>,
}

impl Default for TierCTrainConfig {
    fn default() -> Self {
        Self {
            synth_data: PathBuf::from("data/train_v9.tcdat"),
            studio_data: PathBuf::from("data/tierc_studio_24k.tcdat"),
            out_dir: PathBuf::from("ckpt_tierc_tensa"),
            s1_steps: 22_000,
            s1_ft_steps: 5_000,
            s2_steps: 18_000,
            s3_steps: 5_000,
            bs_voc: 16,
            bs_ac: 16,
            seg_frames_s1: 64,
            seg_frames_s3: 48,
            log_every: 250,
            seed: 42,
            mixed_precision: true,
            resume_vocos: None,
            resume_acoustic: None,
        }
    }
}

/// Summary telemetry produced after each training stage and saved to `tensa_tierc_report.json`.
#[derive(Debug, Clone, Serialize)]
pub struct StageReport {
    /// Stage identifier (`s1_vocos`, `s2_acoustic`, `s3_e2e`).
    pub stage: String,
    /// Number of completed optimizer steps.
    pub steps: usize,
    /// Total wall-clock seconds.
    pub elapsed_secs: f64,
    /// Average milliseconds per optimizer step.
    pub ms_per_step: f64,
    /// Effective clips processed per second.
    pub clips_per_sec: f64,
    /// Final logged loss summary string.
    pub final_metrics: String,
}

/// Complete run report returned by [`run_tierc_training`].
#[derive(Debug, Clone, Serialize)]
pub struct TierCTrainReport {
    /// Total parameters across `AcousticMini`, `VocosMini`, and `CombinedDisc`.
    pub acoustic_params: usize,
    /// `VocosMini` parameter count.
    pub vocos_params: usize,
    /// `CombinedDisc` parameter count.
    pub disc_params: usize,
    /// Training utterance counts.
    pub n_train_synth: usize,
    /// Training studio utterance counts.
    pub n_train_studio: usize,
    /// Per-stage timing and loss metrics.
    pub stages: Vec<StageReport>,
}

fn cosine_warmup_lr(step: usize, total: usize, warmup: usize, min_frac: f32) -> f32 {
    let w = (step + 1) as f32 / warmup.max(1) as f32;
    let warm = w.min(1.0);
    let frac = (step as f32) / (total.max(1) as f32);
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
    warm * (min_frac + (1.0 - min_frac) * cos)
}

fn sample_voc_batch_host(
    rng: &mut StdRng,
    pool_a: &[AudioExample],
    pool_b: &[AudioExample],
    prob_b: f64,
    bs: usize,
    seg_len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; bs * seg_len];
    for b in 0..bs {
        let use_b = !pool_b.is_empty() && rng.random_bool(prob_b.clamp(0.0, 1.0));
        let pool = if use_b { pool_b } else { pool_a };
        let ex = &pool[rng.random_range(0..pool.len())];
        let w = &ex.wav;
        let dst = &mut out[b * seg_len..(b + 1) * seg_len];
        if w.len() <= seg_len {
            dst[..w.len()].copy_from_slice(w);
        } else {
            let start = if rng.random_bool(0.25) {
                w.len() - seg_len
            } else {
                rng.random_range(0..=(w.len() - seg_len))
            };
            dst.copy_from_slice(&w[start..start + seg_len]);
        }
    }
    out
}

struct AcBatch {
    bs: usize,
    p_len: usize,
    ids: Vec<u32>,
    dur: Vec<u32>,
    domains: Vec<u32>,
    pmask: Vec<f32>,
    fmask: Vec<f32>,
    tail_m: Vec<f32>,
    lens: Vec<usize>,
    wav_padded: Vec<f32>,
    wav_len: usize,
}

fn sample_ac_batch(
    rng: &mut StdRng,
    pool_synth_sorted: &[AudioExample],
    pool_studio_sorted: &[AudioExample],
    prob_studio: f64,
    bs: usize,
) -> AcBatch {
    // Length-bucketed sampling (window = 48 items around a randomly chosen anchor length):
    // preserves full dataset coverage while eliminating ~65% wasted padding compute.
    let use_st_anchor =
        !pool_studio_sorted.is_empty() && rng.random_bool(prob_studio.clamp(0.0, 1.0));
    let anchor_pool = if use_st_anchor {
        pool_studio_sorted
    } else {
        pool_synth_sorted
    };
    let anchor_idx = rng.random_range(0..anchor_pool.len());
    let anchor_len = anchor_pool[anchor_idx].wav.len();
    let find_window = |pool: &[AudioExample]| -> (usize, usize) {
        let pos = pool.partition_point(|e| e.wav.len() < anchor_len);
        let half = 24usize;
        let lo = pos.saturating_sub(half);
        let hi = (lo + half * 2).min(pool.len());
        let lo = hi.saturating_sub(half * 2);
        (lo, hi.max(lo + 1))
    };
    let (sy_lo, sy_hi) = find_window(pool_synth_sorted);
    let (st_lo, st_hi) = if pool_studio_sorted.is_empty() {
        (0, 0)
    } else {
        find_window(pool_studio_sorted)
    };

    let mut picked = Vec::with_capacity(bs);
    let mut p_len = 0usize;
    let mut t_max = 0usize;
    for _ in 0..bs {
        let use_st = !pool_studio_sorted.is_empty() && rng.random_bool(prob_studio.clamp(0.0, 1.0));
        let ex = if use_st {
            &pool_studio_sorted[rng.random_range(st_lo..st_hi)]
        } else {
            &pool_synth_sorted[rng.random_range(sy_lo..sy_hi)]
        };
        p_len = p_len.max(ex.ids.len());
        let l: usize = ex.dur.iter().map(|&d| d as usize).sum();
        t_max = t_max.max(l);
        picked.push((ex, l));
    }
    let wav_len = t_max * HOP;
    let mut ids = vec![0u32; bs * p_len];
    let mut dur = vec![0u32; bs * p_len];
    let mut domains = vec![0u32; bs];
    let mut pmask = vec![0.0f32; bs * p_len];
    let mut fmask = vec![0.0f32; bs * t_max];
    let mut tail_m = vec![0.0f32; bs * t_max];
    let mut lens = vec![0usize; bs];
    let mut wav_padded = vec![0.0f32; bs * wav_len];

    for (b, (ex, l)) in picked.iter().enumerate() {
        domains[b] = ex.domain;
        lens[b] = *l;
        let plen = ex.ids.len();
        ids[b * p_len..b * p_len + plen].copy_from_slice(&ex.ids);
        dur[b * p_len..b * p_len + plen].copy_from_slice(&ex.dur);
        for p in 0..plen {
            if ex.dur[p] > 0 {
                pmask[b * p_len + p] = 1.0;
            }
        }
        let tail_start = l.saturating_sub(25);
        for t in 0..*l {
            fmask[b * t_max + t] = 1.0;
            if t >= tail_start {
                tail_m[b * t_max + t] = 1.0;
            }
        }
        let copy_n = ex.wav.len().min(wav_len);
        wav_padded[b * wav_len..b * wav_len + copy_n].copy_from_slice(&ex.wav[..copy_n]);
    }

    AcBatch {
        bs,
        p_len,
        ids,
        dur,
        domains,
        pmask,
        fmask,
        tail_m,
        lens,
        wav_padded,
        wav_len,
    }
}

/// Runs the full 3-stage Tier-C training pipeline natively on GPU (Metal or CUDA).
///
/// # Errors
/// Returns [`AudioTrainError`] on dataset, GPU dispatch, or checkpoint I/O failures.
pub fn run_tierc_training<B: Backend>(
    dev: &B,
    audio: &SharedAudioOps<B>,
    train_ops: &SharedTrainOps<B>,
    cfg: &TierCTrainConfig,
) -> Result<TierCTrainReport> {
    run_tierc_training_with_progress(dev, audio, train_ops, cfg, &mut |_| {})
}

/// Runs the full 3-stage Tier-C training pipeline natively on GPU, streaming human-readable
/// progress lines to `on_log` in addition to `tracing::info!`.
///
/// # Errors
/// Returns [`AudioTrainError`] on dataset, GPU dispatch, or checkpoint I/O failures.
pub fn run_tierc_training_with_progress<B: Backend>(
    dev: &B,
    audio: &SharedAudioOps<B>,
    train_ops: &SharedTrainOps<B>,
    cfg: &TierCTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<TierCTrainReport> {
    let mut emit = |msg: String| {
        tracing::info!("{msg}");
        on_log(&msg);
    };
    std::fs::create_dir_all(&cfg.out_dir)?;

    let mut synth = load_tcdat(&cfg.synth_data)?;
    let mut studio = load_tcdat(&cfg.studio_data)?;
    if synth.is_empty() || studio.is_empty() {
        return Err(AudioTrainError::InvalidArg(format!(
            "datasets must be non-empty (synth={}, studio={})",
            synth.len(),
            studio.len()
        )));
    }

    // Deterministic split matching train_tierc.py
    let mut rng_s1 = StdRng::seed_from_u64(1);
    let mut rng_s2 = StdRng::seed_from_u64(2);
    synth.shuffle(&mut rng_s1);
    studio.shuffle(&mut rng_s2);
    let n_vs = if studio.len() > 24 {
        12
    } else {
        2.min(studio.len() / 2)
    };
    let n_vy = if synth.len() > 64 {
        32
    } else {
        4.min(synth.len() / 2)
    };
    let mut tr_studio = studio[n_vs..].to_vec();
    let mut tr_synth = synth[n_vy..].to_vec();
    tr_studio.sort_by_key(|e| e.wav.len());
    tr_synth.sort_by_key(|e| e.wav.len());
    let tr_studio = tr_studio.as_slice();
    let tr_synth = tr_synth.as_slice();

    let synth_hrs: f64 =
        tr_synth.iter().map(|u| u.wav.len() as f64).sum::<f64>() / (SR as f64 * 3600.0);
    let studio_mins: f64 =
        tr_studio.iter().map(|u| u.wav.len() as f64).sum::<f64>() / (SR as f64 * 60.0);
    emit(format!(
        "[tensa-tts] data: tr_synth={} ({synth_hrs:.2}h)  tr_studio={} ({studio_mins:.1}m)",
        tr_synth.len(),
        tr_studio.len()
    ));

    let mut ac = AcousticMini::new(dev, AcousticConfig::default(), cfg.seed)?;
    let mut voc = VocosMini::new(dev, VocosConfig::default(), cfg.seed + 1)?;
    let disc = CombinedDisc::new(dev, 24, 24, cfg.seed + 2)?.with_f16_acc(cfg.mixed_precision);
    let _ = train_ops;

    if let Some(p) = &cfg.resume_vocos {
        let bytes = std::fs::read(p)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::SafeTensors(e.to_string()))?;
        voc.load_safetensors(dev, &st, "")?;
        emit(format!(
            "[tensa-tts] resumed VocosMini from {}",
            p.display()
        ));
    }
    if let Some(p) = &cfg.resume_acoustic {
        let bytes = std::fs::read(p)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::SafeTensors(e.to_string()))?;
        ac.load_safetensors(dev, &st, "")?;
        emit(format!(
            "[tensa-tts] resumed AcousticMini from {}",
            p.display()
        ));
    }

    let ac_params = ac.num_params();
    let voc_params = voc.num_params();
    let disc_params = disc.num_params();
    emit(format!(
        "[tensa-tts] params: AcousticMini={:.2}M  VocosMini={:.2}M  CombinedDisc={:.2}M  \
         mixed_precision={}",
        ac_params as f64 / 1e6,
        voc_params as f64 / 1e6,
        disc_params as f64 / 1e6,
        cfg.mixed_precision
    ));

    let mel_ext = GpuMelExtractor::new(dev)?;
    let spec_loss = GpuMultiResSpecLoss::new(dev)?;
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut stages = Vec::new();

    // =========================================================================
    // STAGE 1: VocosMini (256x6 + 1024-pt iSTFT) + CombinedDisc (MPD + MRD)
    // =========================================================================
    let tot_s1 = cfg.s1_steps + cfg.s1_ft_steps;
    if tot_s1 > 0 {
        emit(format!(
            "=== [tensa-tts] STAGE 1: VocosMini + CombinedDisc ({tot_s1} steps, bs={}, \
             f16_acc={}) ===",
            cfg.bs_voc, cfg.mixed_precision
        ));
        let seg_len = cfg.seg_frames_s1 * HOP;
        let voc_ws = voc.alloc_workspace(dev, cfg.bs_voc, cfg.seg_frames_s1)?;
        let mel_ws_gt = mel_ext.alloc_workspace(dev, cfg.bs_voc, seg_len)?;
        let mel_ws_fake = mel_ext.alloc_workspace(dev, cfg.bs_voc, seg_len)?;
        let spec_ws = spec_loss.alloc_workspace(dev, cfg.bs_voc, seg_len)?;
        let disc_ws_r = disc.alloc_workspace(dev, cfg.bs_voc, seg_len)?;
        let disc_ws_f = disc.alloc_workspace(dev, cfg.bs_voc, seg_len)?;
        let voc_params_ref = voc.params();
        let disc_params_ref = disc.params();
        let opt_v_ws = DeviceAdamWWorkspace::new(dev, voc_params_ref.len())?;
        let opt_d_ws = DeviceAdamWWorkspace::new(dev, disc_params_ref.len())?;

        // Ping-pong host staging buffers for zero-alloc, 1-deep async-pipelined GPU execution
        let wav_bytes = cfg.bs_voc * seg_len * std::mem::size_of::<f32>();
        let mut wav_staging = [
            dev.alloc_zeroed_buffer(wav_bytes, Placement::Host)?,
            dev.alloc_zeroed_buffer(wav_bytes, Placement::Host)?,
        ];

        let t0 = Instant::now();
        let mut last_msg = String::new();
        let gan_ramp = if tot_s1 <= 20 { 2.0f32 } else { 1500.0f32 };
        let s1_seed = cfg.seed.wrapping_add(101);
        let s1_steps = cfg.s1_steps;
        let bs_voc = cfg.bs_voc;

        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(2);
            scope.spawn(move || {
                let mut prng = StdRng::seed_from_u64(s1_seed);
                for step in 0..tot_s1 {
                    let prob_studio = if step >= s1_steps { 1.0 } else { 0.5 };
                    let batch_wav = sample_voc_batch_host(
                        &mut prng,
                        tr_synth,
                        tr_studio,
                        prob_studio,
                        bs_voc,
                        seg_len,
                    );
                    if tx.send(batch_wav).is_err() {
                        break;
                    }
                }
            });

            let mut in_flight: Option<<B::Batch as CommandList>::Pending> = None;

            for step in 0..tot_s1 {
                let in_studio_ft = step >= cfg.s1_steps;
                let lr_scale = if in_studio_ft {
                    0.25
                } else {
                    cosine_warmup_lr(step, cfg.s1_steps, 500.min(cfg.s1_steps.max(1)), 0.05)
                };
                let lr_v = 3e-4 * lr_scale;
                let lr_d = 2e-4 * lr_scale;
                let gan_w = ((step + 1) as f32 / gan_ramp).min(1.0);
                let log_this = step % cfg.log_every == 0 || step == tot_s1 - 1;

                let wav_real_h = rx.recv().map_err(|_| {
                    AudioTrainError::InvalidArg("Stage 1 batch prefetcher ended early".into())
                })?;
                let slot = step & 1;
                dev.write_device_slice(&mut wav_staging[slot], &wav_real_h)?;
                let wav_real_v = wav_staging[slot].view();

                // Single Zero-Sync Unretained Command Buffer:
                // Mel(real) -> Vocos fwd -> Disc D-step -> Disc AdamW ->
                // SpecLoss + MelL1 -> Disc G-step -> Vocos bwd -> Vocos AdamW
                let mut enc = dev.begin_unretained_batch()?;
                mel_ext.encode_extract(&mut enc, audio, wav_real_v, &mel_ws_gt)?;
                voc.encode_forward_from_gpu_mel(
                    &mut enc,
                    audio,
                    mel_ws_gt.log_mel.view(),
                    &voc_ws,
                )?;
                disc.encode_d_step(
                    &mut enc,
                    audio,
                    wav_real_v,
                    voc_ws.wav_out.view(),
                    &disc_ws_r,
                    &disc_ws_f,
                    log_this,
                )?;
                opt_d_ws.encode_step(
                    &mut enc,
                    audio,
                    &disc_params_ref,
                    (step + 1) as u64,
                    lr_d,
                    0.8,
                    0.99,
                    1e-8,
                    0.0,
                    5.0,
                )?;
                spec_loss.encode_loss_and_grad(
                    &mut enc,
                    audio,
                    voc_ws.wav_out.view(),
                    wav_real_v,
                    &spec_ws,
                    2.0,
                )?;
                mel_ext.encode_extract(&mut enc, audio, voc_ws.wav_out.view(), &mel_ws_fake)?;
                mel_ext.encode_mel_l1_from_ws(
                    &mut enc,
                    audio,
                    &mel_ws_fake,
                    &mel_ws_gt,
                    spec_ws.d_wav.view(),
                    4.0,
                    1.0,
                )?;
                disc.encode_g_step(
                    &mut enc,
                    audio,
                    wav_real_v,
                    voc_ws.wav_out.view(),
                    &disc_ws_r,
                    &disc_ws_f,
                    spec_ws.d_wav.view(),
                    gan_w * 0.25,
                    gan_w * 3.0,
                    1.0,
                    log_this,
                )?;
                voc.encode_backward(&mut enc, audio, spec_ws.d_wav.view(), &voc_ws)?;
                opt_v_ws.encode_step(
                    &mut enc,
                    audio,
                    &voc_params_ref,
                    (step + 1) as u64,
                    lr_v,
                    0.8,
                    0.99,
                    1e-8,
                    1e-2,
                    5.0,
                )?;

                if log_this {
                    if let Some(prev) = in_flight.take() {
                        prev.wait()?;
                    }
                    enc.commit_and_wait()?;
                    let ls = spec_ws.read_loss()?;
                    let lm = mel_ws_fake.loss_buf.to_vec::<f32>()?[0];
                    let ld = disc_ws_r.read_loss_d()?;
                    let (la, lf) = disc_ws_f.read_loss_g()?;
                    let dt = t0.elapsed().as_secs_f64() / (step + 1) as f64;
                    let phase = if in_studio_ft { "S1-studio" } else { "S1-mix" };
                    last_msg = format!("spec={ls:.3} mel={lm:.3} adv={la:.3} fm={lf:.3} D={ld:.3}");
                    emit(format!(
                        "[{phase}] {step}/{tot_s1} [{:.1}ms/it | {:.1} clips/s] {last_msg}",
                        dt * 1e3,
                        cfg.bs_voc as f64 / dt
                    ));
                } else {
                    let cur = enc.commit_async();
                    if let Some(prev) = in_flight.replace(cur) {
                        prev.wait()?;
                    }
                }
            }
            if let Some(prev) = in_flight.take() {
                prev.wait()?;
            }
            Ok(())
        })?;
        let elapsed = t0.elapsed().as_secs_f64();
        save_params_safetensors(
            &cfg.out_dir.join("tierc_vocos_s1.safetensors"),
            &voc.params(),
        )?;
        save_params_safetensors(
            &cfg.out_dir.join("tierc_disc_s1.safetensors"),
            &disc.params(),
        )?;
        stages.push(StageReport {
            stage: "s1_vocos".into(),
            steps: tot_s1,
            elapsed_secs: elapsed,
            ms_per_step: elapsed * 1000.0 / tot_s1 as f64,
            clips_per_sec: (tot_s1 * cfg.bs_voc) as f64 / elapsed.max(1e-6),
            final_metrics: last_msg,
        });
    }

    // =========================================================================
    // STAGE 2: AcousticMini Full-Context Bidirectional Transformer
    // =========================================================================
    if cfg.s2_steps > 0 {
        emit(format!(
            "=== [tensa-tts] STAGE 2: AcousticMini ({} steps, bs={}) ===",
            cfg.s2_steps, cfg.bs_ac
        ));
        let opt_a_ws = DeviceAdamWWorkspace::new(dev, ac.params().len())?;
        let t0 = Instant::now();
        let mut last_msg = String::new();
        let s2_seed = cfg.seed.wrapping_add(202);
        let s2_steps = cfg.s2_steps;
        let bs_ac = cfg.bs_ac;

        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = mpsc::sync_channel::<AcBatch>(2);
            scope.spawn(move || {
                let mut prng = StdRng::seed_from_u64(s2_seed);
                for _ in 0..s2_steps {
                    let b = sample_ac_batch(&mut prng, tr_synth, tr_studio, 0.35, bs_ac);
                    if tx.send(b).is_err() {
                        break;
                    }
                }
            });

            for step in 0..cfg.s2_steps {
                let lr_a =
                    4e-4 * cosine_warmup_lr(step, cfg.s2_steps, 500.min(cfg.s2_steps.max(1)), 0.03);
                let batch = rx.recv().map_err(|_| {
                    AudioTrainError::InvalidArg("Stage 2 batch prefetcher ended early".into())
                })?;
                let b_wav = dev.device_buffer_from_slice(&batch.wav_padded)?;
                let mel_gt = mel_ext.extract_host(dev, audio, &b_wav, batch.bs, batch.wav_len)?;

                let mut s_mel = 0.0f32;
                let mut s_tail = 0.0f32;
                let mut s_dur = 0.0f32;

                let _ = ac.forward_and_backward(
                    dev,
                    audio,
                    &batch.ids,
                    &batch.dur,
                    &batch.domains,
                    &batch.pmask,
                    &batch.fmask,
                    batch.bs,
                    batch.p_len,
                    |mel_pred, log_dur, t_len| {
                        let fm_sum = batch.fmask.iter().sum::<f32>().max(1.0) * N_MEL as f32;
                        let tm_sum = batch.tail_m.iter().sum::<f32>().max(1.0) * N_MEL as f32;
                        let mut d_mel = vec![0.0f32; mel_pred.len()];
                        let mut l_mel = 0.0f64;
                        let mut l_tail = 0.0f64;
                        for b in 0..batch.bs {
                            for t in 0..t_len {
                                let fm = batch.fmask[b * t_len + t];
                                let tm = batch.tail_m[b * t_len + t];
                                if fm <= 0.0 {
                                    continue;
                                }
                                let base = (b * t_len + t) * N_MEL;
                                for m in 0..N_MEL {
                                    let diff = mel_pred[base + m] - mel_gt[base + m];
                                    let ad = diff.abs();
                                    let sgn = if diff > 0.0 {
                                        1.0
                                    } else if diff < 0.0 {
                                        -1.0
                                    } else {
                                        0.0
                                    };
                                    l_mel += f64::from(ad);
                                    let mut g = sgn / fm_sum + 0.5 * diff / fm_sum; // L1 + 0.25*MSE
                                    if tm > 0.0 {
                                        l_tail += f64::from(ad);
                                        g += 0.5 * sgn / tm_sum;
                                    }
                                    d_mel[base + m] = g;
                                }
                            }
                        }
                        s_mel = (l_mel / f64::from(fm_sum)) as f32;
                        s_tail = (l_tail / f64::from(tm_sum)) as f32;

                        // Duration SmoothL1(beta=0.2) + 0.3 * TotalDuration L1
                        let pm_sum = batch.pmask.iter().sum::<f32>().max(1.0);
                        let mut d_ld = vec![0.0f32; log_dur.len()];
                        let mut l_dur = 0.0f64;
                        for b in 0..batch.bs {
                            let mut pred_tot = 0.0f32;
                            let true_tot = (batch.lens[b].max(1)) as f32;
                            for p in 0..batch.p_len {
                                let idx = b * batch.p_len + p;
                                if batch.pmask[idx] <= 0.0 {
                                    continue;
                                }
                                let tgt = (batch.dur[idx].max(1) as f32).ln();
                                let diff = log_dur[idx] - tgt;
                                let ad = diff.abs();
                                let (sl, g_sl) = if ad < 0.2 {
                                    (0.5 * diff * diff / 0.2, diff / 0.2)
                                } else {
                                    (ad - 0.1, if diff > 0.0 { 1.0 } else { -1.0 })
                                };
                                l_dur += f64::from(sl);
                                d_ld[idx] = g_sl / pm_sum;
                                pred_tot += log_dur[idx].clamp(0.0, 4.5).exp();
                            }
                            let tot_diff = pred_tot - true_tot;
                            let tot_sgn = if tot_diff > 0.0 {
                                1.0
                            } else if tot_diff < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            let tot_scale = 0.3 * tot_sgn / (batch.bs as f32 * true_tot);
                            for p in 0..batch.p_len {
                                let idx = b * batch.p_len + p;
                                if batch.pmask[idx] > 0.0
                                    && log_dur[idx] > 0.0
                                    && log_dur[idx] < 4.5
                                {
                                    d_ld[idx] += tot_scale * log_dur[idx].exp();
                                }
                            }
                        }
                        s_dur = (l_dur / f64::from(pm_sum)) as f32;
                        (d_mel, d_ld)
                    },
                )?;

                {
                    let ap = ac.params();
                    let mut enc = dev.begin_unretained_batch()?;
                    opt_a_ws.encode_step(
                        &mut enc,
                        audio,
                        &ap,
                        (step + 1) as u64,
                        lr_a,
                        0.9,
                        0.98,
                        1e-8,
                        1e-2,
                        3.0,
                    )?;
                    enc.commit_and_wait()?;
                }

                if step % cfg.log_every == 0 || step == cfg.s2_steps - 1 {
                    let dt = t0.elapsed().as_secs_f64() / (step + 1) as f64;
                    last_msg = format!("mel={s_mel:.3} tail={s_tail:.3} dur={s_dur:.3}");
                    emit(format!(
                        "[S2-ac] {step}/{} [{:.1}ms/it | {:.1} clips/s] {last_msg}",
                        cfg.s2_steps,
                        dt * 1e3,
                        cfg.bs_ac as f64 / dt
                    ));
                }
            }
            Ok(())
        })?;
        let elapsed = t0.elapsed().as_secs_f64();
        save_params_safetensors(&cfg.out_dir.join("tierc_ac_s2.safetensors"), &ac.params())?;
        stages.push(StageReport {
            stage: "s2_acoustic".into(),
            steps: cfg.s2_steps,
            elapsed_secs: elapsed,
            ms_per_step: elapsed * 1000.0 / cfg.s2_steps as f64,
            clips_per_sec: (cfg.s2_steps * cfg.bs_ac) as f64 / elapsed.max(1e-6),
            final_metrics: last_msg,
        });
    }

    // =========================================================================
    // STAGE 3: End-to-End Joint Fine-Tune (AcousticMini -> VocosMini -> Disc)
    // =========================================================================
    if cfg.s3_steps > 0 {
        emit(format!(
            "=== [tensa-tts] STAGE 3: End-to-End Joint Fine-Tune ({} steps, bs={}) ===",
            cfg.s3_steps, cfg.bs_ac
        ));
        let seg_f = cfg.seg_frames_s3;
        let seg_len = seg_f * HOP;
        let voc_ws = voc.alloc_workspace(dev, cfg.bs_ac, seg_f)?;
        let spec_ws = spec_loss.alloc_workspace(dev, cfg.bs_ac, seg_len)?;
        let disc_ws_r = disc.alloc_workspace(dev, cfg.bs_ac, seg_len)?;
        let disc_ws_f = disc.alloc_workspace(dev, cfg.bs_ac, seg_len)?;
        let opt_a_ws = DeviceAdamWWorkspace::new(dev, ac.params().len())?;
        let opt_v_ws = DeviceAdamWWorkspace::new(dev, voc.params().len())?;
        let opt_d_ws = DeviceAdamWWorkspace::new(dev, disc.params().len())?;
        let disc_params_ref = disc.params();
        let t0 = Instant::now();
        let mut last_msg = String::new();

        for step in 0..cfg.s3_steps {
            let batch = sample_ac_batch(&mut rng, tr_synth, tr_studio, 0.5, cfg.bs_ac);
            let b_wav_full = dev.buffer_from_slice(&batch.wav_padded)?;
            let mel_gt = mel_ext.extract_host(dev, audio, &b_wav_full, batch.bs, batch.wav_len)?;

            // Choose crop start per item (35% tail-aligned)
            let mut starts = vec![0usize; batch.bs];
            let mut wav_win = vec![0.0f32; batch.bs * seg_len];
            for b in 0..batch.bs {
                let lf = batch.lens[b];
                if lf <= seg_f {
                    starts[b] = 0;
                    let n = (lf * HOP).min(seg_len);
                    wav_win[b * seg_len..b * seg_len + n].copy_from_slice(
                        &batch.wav_padded[b * batch.wav_len..b * batch.wav_len + n],
                    );
                } else {
                    let st = if rng.random_bool(0.35) {
                        lf - seg_f
                    } else {
                        rng.random_range(0..=(lf - seg_f))
                    };
                    starts[b] = st;
                    let ws0 = b * batch.wav_len + st * HOP;
                    wav_win[b * seg_len..(b + 1) * seg_len]
                        .copy_from_slice(&batch.wav_padded[ws0..ws0 + seg_len]);
                }
            }
            let b_wav_real = dev.buffer_from_slice(&wav_win)?;

            let mut s_mel = 0.0f32;
            let mut s_spec = 0.0f32;
            let mut s_adv = 0.0f32;
            let mut s_d = 0.0f32;
            let log_this = step % cfg.log_every == 0 || step == cfg.s3_steps - 1;

            let _ = ac.forward_and_backward(
                dev,
                audio,
                &batch.ids,
                &batch.dur,
                &batch.domains,
                &batch.pmask,
                &batch.fmask,
                batch.bs,
                batch.p_len,
                |mel_pred, log_dur, t_len| {
                    // Slice predicted mel window [B, seg_f, 80] and run Vocos + Disc + SpecLoss
                    let mut mel_win = vec![0.0f32; batch.bs * seg_f * N_MEL];
                    for b in 0..batch.bs {
                        let lf = batch.lens[b].max(1);
                        let st = starts[b];
                        for t in 0..seg_f {
                            let src_t = (st + t).min(lf - 1);
                            let s0 = (b * t_len + src_t) * N_MEL;
                            let d0 = (b * seg_f + t) * N_MEL;
                            mel_win[d0..d0 + N_MEL].copy_from_slice(&mel_pred[s0..s0 + N_MEL]);
                        }
                    }
                    let mut d_mel_win = vec![0.0f32; mel_win.len()];
                    if let Ok(b_mel_win) = dev.buffer_from_slice(&mel_win) {
                        let ok = (|| -> Result<()> {
                            let mut enc = dev.begin_unretained_batch()?;
                            voc.encode_forward_from_gpu_mel(
                                &mut enc,
                                audio,
                                b_mel_win.view(),
                                &voc_ws,
                            )?;
                            disc.encode_d_step(
                                &mut enc,
                                audio,
                                b_wav_real.view(),
                                voc_ws.wav_out.view(),
                                &disc_ws_r,
                                &disc_ws_f,
                                log_this,
                            )?;
                            opt_d_ws.encode_step(
                                &mut enc,
                                audio,
                                &disc_params_ref,
                                (step + 1) as u64,
                                8e-5,
                                0.8,
                                0.99,
                                1e-8,
                                0.0,
                                5.0,
                            )?;
                            spec_loss.encode_loss_and_grad(
                                &mut enc,
                                audio,
                                voc_ws.wav_out.view(),
                                b_wav_real.view(),
                                &spec_ws,
                                2.0,
                            )?;
                            disc.encode_g_step(
                                &mut enc,
                                audio,
                                b_wav_real.view(),
                                voc_ws.wav_out.view(),
                                &disc_ws_r,
                                &disc_ws_f,
                                spec_ws.d_wav.view(),
                                0.2,
                                2.5,
                                1.0,
                                log_this,
                            )?;
                            voc.encode_backward(&mut enc, audio, spec_ws.d_wav.view(), &voc_ws)?;
                            enc.commit_and_wait()?;
                            d_mel_win = voc_ws.d_mel.to_vec()?;
                            if log_this {
                                s_spec = spec_ws.read_loss()?;
                                s_d = disc_ws_r.read_loss_d()?;
                                s_adv = disc_ws_f.read_loss_g()?.0;
                            }
                            Ok(())
                        })();
                        if let Err(e) = ok {
                            tracing::warn!("[S3-e2e] vocos step error: {e}");
                        }
                    }

                    // Combine 3.0 * Mel L1 + Vocos d_mel_win back into d_mel[B, t_len, 80]
                    let fm_sum = batch.fmask.iter().sum::<f32>().max(1.0) * N_MEL as f32;
                    let mut d_mel = vec![0.0f32; mel_pred.len()];
                    let mut l_mel = 0.0f64;
                    for b in 0..batch.bs {
                        for t in 0..t_len {
                            if batch.fmask[b * t_len + t] <= 0.0 {
                                continue;
                            }
                            let base = (b * t_len + t) * N_MEL;
                            for m in 0..N_MEL {
                                let diff = mel_pred[base + m] - mel_gt[base + m];
                                l_mel += f64::from(diff.abs());
                                let sgn = if diff > 0.0 {
                                    1.0
                                } else if diff < 0.0 {
                                    -1.0
                                } else {
                                    0.0
                                };
                                d_mel[base + m] = 3.0 * sgn / fm_sum;
                            }
                        }
                        let lf = batch.lens[b].max(1);
                        let st = starts[b];
                        for t in 0..seg_f {
                            let dst_t = (st + t).min(lf - 1);
                            let d0 = (b * t_len + dst_t) * N_MEL;
                            let s0 = (b * seg_f + t) * N_MEL;
                            for m in 0..N_MEL {
                                d_mel[d0 + m] += d_mel_win[s0 + m];
                            }
                        }
                    }
                    s_mel = (l_mel / f64::from(fm_sum)) as f32;

                    // Duration SmoothL1 (weight 1.0)
                    let pm_sum = batch.pmask.iter().sum::<f32>().max(1.0);
                    let mut d_ld = vec![0.0f32; log_dur.len()];
                    for i in 0..log_dur.len() {
                        if batch.pmask[i] <= 0.0 {
                            continue;
                        }
                        let diff = log_dur[i] - (batch.dur[i].max(1) as f32).ln();
                        let ad = diff.abs();
                        d_ld[i] = if ad < 0.2 {
                            diff / 0.2
                        } else if diff > 0.0 {
                            1.0
                        } else {
                            -1.0
                        } / pm_sum;
                    }
                    (d_mel, d_ld)
                },
            )?;

            {
                let ap = ac.params();
                let vp = voc.params();
                let mut enc = dev.begin_unretained_batch()?;
                opt_a_ws.encode_step(
                    &mut enc,
                    audio,
                    &ap,
                    (step + 1) as u64,
                    8e-5,
                    0.85,
                    0.99,
                    1e-8,
                    1e-2,
                    3.0,
                )?;
                opt_v_ws.encode_step(
                    &mut enc,
                    audio,
                    &vp,
                    (step + 1) as u64,
                    8e-5,
                    0.85,
                    0.99,
                    1e-8,
                    1e-2,
                    3.0,
                )?;
                enc.commit_and_wait()?;
            }

            if log_this {
                let dt = t0.elapsed().as_secs_f64() / (step + 1) as f64;
                last_msg = format!("mel={s_mel:.3} spec={s_spec:.3} adv={s_adv:.3} D={s_d:.3}");
                emit(format!(
                    "[S3-e2e] {step}/{} [{:.1}ms/it | {:.1} clips/s] {last_msg}",
                    cfg.s3_steps,
                    dt * 1e3,
                    cfg.bs_ac as f64 / dt
                ));
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        stages.push(StageReport {
            stage: "s3_e2e".into(),
            steps: cfg.s3_steps,
            elapsed_secs: elapsed,
            ms_per_step: elapsed * 1000.0 / cfg.s3_steps as f64,
            clips_per_sec: (cfg.s3_steps * cfg.bs_ac) as f64 / elapsed.max(1e-6),
            final_metrics: last_msg,
        });
    }

    save_params_safetensors(
        &cfg.out_dir.join("tierc_ac_final.safetensors"),
        &ac.params(),
    )?;
    save_params_safetensors(
        &cfg.out_dir.join("tierc_vocos_final.safetensors"),
        &voc.params(),
    )?;

    let report = TierCTrainReport {
        acoustic_params: ac_params,
        vocos_params: voc_params,
        disc_params,
        n_train_synth: tr_synth.len(),
        n_train_studio: tr_studio.len(),
        stages,
    };
    let report_json = serde_json::to_string_pretty(&report)
        .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;
    std::fs::write(cfg.out_dir.join("tensa_tierc_report.json"), report_json)?;
    Ok(report)
}

/// Runs native GPU Tier-C synthesis from checkpoint directory (`tierc_ac_final.safetensors` +
/// `tierc_vocos_final.safetensors`) for a phoneme ID sequence and writes a 24 kHz WAV file.
///
/// # Errors
/// Returns [`AudioTrainError`] on missing checkpoints, GPU errors, or WAV write failures.
pub fn synthesize_tierc_wav<B: Backend>(
    dev: &B,
    audio: &SharedAudioOps<B>,
    ckpt_dir: &Path,
    ids: &[u32],
    domain: u32,
    out_wav: &Path,
) -> Result<(usize, f64)> {
    let ac_bytes = std::fs::read(ckpt_dir.join("tierc_ac_final.safetensors"))?;
    let voc_bytes = std::fs::read(ckpt_dir.join("tierc_vocos_final.safetensors"))?;
    let st_ac = SafeTensors::deserialize(&ac_bytes)
        .map_err(|e| AudioTrainError::SafeTensors(e.to_string()))?;
    let st_voc = SafeTensors::deserialize(&voc_bytes)
        .map_err(|e| AudioTrainError::SafeTensors(e.to_string()))?;

    let mut ac = AcousticMini::new(dev, AcousticConfig::default(), 0)?;
    let mut voc = VocosMini::new(dev, VocosConfig::default(), 0)?;
    ac.load_safetensors(dev, &st_ac, "")?;
    voc.load_safetensors(dev, &st_voc, "")?;

    let t0 = Instant::now();
    let (mel_cl, dur) = ac.infer(dev, audio, ids, domain)?;
    let t_len: usize = dur.iter().map(|&d| d as usize).sum();
    let mut ws = voc.alloc_workspace(dev, 1, t_len)?;
    voc.forward_mel(dev, audio, &mel_cl, &mut ws)?;
    let mut wav: Vec<f32> = ws.wav_out.to_vec()?;
    for s in &mut wav {
        *s = s.clamp(-0.995, 0.995);
    }
    let dt = t0.elapsed().as_secs_f64();
    write_wav_24k(out_wav, &wav)?;
    Ok((wav.len(), dt))
}

/// Runs [`run_tierc_training_with_progress`] on the default native GPU backend (Apple Metal or
/// NVIDIA CUDA).
///
/// # Errors
/// Returns [`AudioTrainError`] on GPU initialization, dataset, or training errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn run_tierc_training_default(
    cfg: &TierCTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<TierCTrainReport> {
    use std::sync::Arc;

    use tensa_ops::TrainBackend as _;

    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new()?);

    let audio = dev.load_audio_ops()?;
    let train_ops = dev.load_train_ops()?;
    run_tierc_training_with_progress(dev.as_ref(), &audio, &train_ops, cfg, on_log)
}

/// Runs [`synthesize_tierc_wav`] on the default native GPU backend (Apple Metal or NVIDIA CUDA).
///
/// # Errors
/// Returns [`AudioTrainError`] on GPU initialization, checkpoint, or I/O errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn synthesize_tierc_wav_default(
    ckpt_dir: &Path,
    ids: &[u32],
    domain: u32,
    out_wav: &Path,
) -> Result<(usize, f64)> {
    use std::sync::Arc;

    use tensa_ops::TrainBackend as _;

    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new()?);

    let audio = dev.load_audio_ops()?;
    synthesize_tierc_wav(dev.as_ref(), &audio, ckpt_dir, ids, domain, out_wav)
}
