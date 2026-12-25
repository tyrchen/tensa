//! Tier-C v2 native GPU trainer for `NSF-ISTFTNet-Mini` (Stage 1 harmonic-source vocoder with
//! un-diluted BigVGAN/HiFi-GAN LSGAN, double-buffered async prefetching, and automatic Gate-1
//! GT-Mel+F0 Oracle WAV checkpoints).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, PendingWork};
use tensa_ops::SharedAudioOps;

use crate::{
    acoustic_cfm::{AcousticCfm, AcousticCfmConfig, AcousticCfmLosses, interpolate_f0_host},
    data::{AudioExample, Mel256Example, load_mel256, load_tcdat, write_wav_24k},
    disc::CombinedDisc,
    error::{AudioTrainError, Result},
    nsf_vocoder::{NsfIstftNetMini, compute_har_spec_host},
    param::{AdamWWorkspace, DeviceAdamWWorkspace, save_params_safetensors},
    spectral::{GpuMelExtractor, GpuMultiResSpecLoss, HOP, N_MEL},
};

/// Configuration for Stage 1 `NSF-ISTFTNet-Mini` native GPU training.
#[derive(Debug, Clone)]
pub struct NsfVocTrainConfig {
    /// Synthetic teacher dataset (`TCDAT002` with F0, domain 0).
    pub synth_data: PathBuf,
    /// Real studio dataset (`TCDAT002` with F0, domain 1).
    pub studio_data: PathBuf,
    /// Output directory for checkpoints and Gate-1 Oracle WAVs.
    pub out_dir: PathBuf,
    /// Mixed-domain steps (`8000` default).
    pub s1_steps: usize,
    /// Pure-studio fine-tune steps (`2000` default).
    pub s1_ft_steps: usize,
    /// Batch size (`16`).
    pub bs_voc: usize,
    /// Segment length in frames (`48` = 0.6s).
    pub seg_frames: usize,
    /// Step logging interval (`250`).
    pub log_every: usize,
    /// Gate-1 Oracle WAV & checkpoint interval (`2000`).
    pub eval_every: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Enable BF16-Acc implicit Conv2d in `CombinedDisc`.
    pub mixed_precision: bool,
    /// Optional checkpoint to resume `NSF-ISTFTNet-Mini`.
    pub resume_voc: Option<PathBuf>,
}

fn cosine_warmup_lr(step: usize, total: usize, warmup: usize, min_frac: f32) -> f32 {
    let w = ((step + 1) as f32 / warmup.max(1) as f32).min(1.0);
    let frac = step as f32 / total.max(1) as f32;
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
    w * (min_frac + (1.0 - min_frac) * cos)
}

fn sample_voc_v2_batch(
    rng: &mut StdRng,
    pool_a: &[AudioExample],
    pool_b: &[AudioExample],
    prob_b: f64,
    bs: usize,
    seg_frames: usize,
) -> (Vec<f32>, Vec<f32>) {
    let seg_len = seg_frames * HOP;
    let mut wavs = vec![0.0f32; bs * seg_len];
    let mut f0s = vec![0.0f32; bs * seg_frames];
    for b in 0..bs {
        let use_b = !pool_b.is_empty() && rng.random_bool(prob_b.clamp(0.0, 1.0));
        let pool = if use_b { pool_b } else { pool_a };
        let ex = &pool[rng.random_range(0..pool.len())];
        let t_u = ex.f0.len();
        let w_dst = &mut wavs[b * seg_len..(b + 1) * seg_len];
        let f_dst = &mut f0s[b * seg_frames..(b + 1) * seg_frames];
        if t_u <= seg_frames {
            let wn = ex.wav.len().min(seg_len);
            w_dst[..wn].copy_from_slice(&ex.wav[..wn]);
            f_dst[..t_u].copy_from_slice(&ex.f0);
        } else {
            let st = if rng.random_bool(0.25) {
                t_u - seg_frames
            } else {
                rng.random_range(0..=(t_u - seg_frames))
            };
            w_dst.copy_from_slice(&ex.wav[st * HOP..(st + seg_frames) * HOP]);
            f_dst.copy_from_slice(&ex.f0[st..st + seg_frames]);
        }
    }
    (wavs, f0s)
}

fn mel_df_sharp(mel_cl: &[f32], t_len: usize) -> f32 {
    if t_len == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for t in 0..t_len {
        let row = &mel_cl[t * N_MEL..(t + 1) * N_MEL];
        for m in 1..N_MEL {
            sum += f64::from((row[m] - row[m - 1]).abs());
            cnt += 1;
        }
    }
    (sum / cnt.max(1) as f64) as f32
}

fn eval_gate1_oracle<B: Backend>(
    dev: &B,
    audio: &SharedAudioOps<B>,
    voc: &NsfIstftNetMini<B>,
    mel_ext: &GpuMelExtractor<B>,
    val_ex: &AudioExample,
    out_dir: &Path,
    tag: &str,
) -> Result<(f32, f32, f32, PathBuf)> {
    let t_len = val_ex.f0.len();
    let wav_len = t_len * HOP;
    let wav_gt = &val_ex.wav[..wav_len];
    let b_gt = dev.buffer_from_slice(wav_gt)?;
    let mel_gt = mel_ext.extract_host(dev, audio, &b_gt, 1, wav_len)?;
    let wav_rec = voc.infer_single(dev, audio, &mel_gt, &val_ex.f0)?;
    let b_rec = dev.buffer_from_slice(&wav_rec)?;
    let mel_rec = mel_ext.extract_host(dev, audio, &b_rec, 1, wav_len)?;
    let l1 = mel_gt
        .iter()
        .zip(mel_rec.iter())
        .map(|(&a, &b)| (a - b).abs())
        .sum::<f32>()
        / mel_gt.len().max(1) as f32;
    let df_gt = mel_df_sharp(&mel_gt, t_len);
    let df_rec = mel_df_sharp(&mel_rec, t_len);
    let wav_path = out_dir.join(format!("val_voc_oracle_{tag}.wav"));
    write_wav_24k(&wav_path, &wav_rec)?;
    Ok((l1, df_rec, df_gt, wav_path))
}

/// Runs native GPU Stage 1 training for `NSF-ISTFTNet-Mini` + `CombinedDisc` (LSGAN).
///
/// # Errors
/// Propagates dataset, GPU, or I/O errors.
pub fn run_nsf_voc_training<B: Backend>(
    dev: &B,
    audio: &SharedAudioOps<B>,
    cfg: &NsfVocTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    let mut synth = load_tcdat(&cfg.synth_data)?;
    let mut studio = load_tcdat(&cfg.studio_data)?;
    if synth.is_empty() || studio.is_empty() {
        return Err(AudioTrainError::InvalidArg("empty TCDAT002 dataset".into()));
    }
    if synth[0].f0.is_empty() || studio[0].f0.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "expected TCDAT002 dataset with F0 (run prepare_v2_f0.py)".into(),
        ));
    }

    let mut rng_s = StdRng::seed_from_u64(1);
    synth.shuffle(&mut rng_s);
    let mut rng_st = StdRng::seed_from_u64(2);
    studio.shuffle(&mut rng_st);
    let n_vs = studio.len().min(12);
    let n_vy = synth.len().min(32);
    let val_studio = studio[..n_vs].to_vec();
    let tr_studio = studio[n_vs..].to_vec();
    let tr_synth = synth[n_vy..].to_vec();
    on_log(&format!(
        "Tier-C v2 NSF-ISTFTNet-Mini data: tr_synth={} tr_studio={} val_studio={}",
        tr_synth.len(),
        tr_studio.len(),
        val_studio.len()
    ));

    let mut voc = NsfIstftNetMini::new(dev, 256, cfg.seed)?;
    if let Some(ref p) = cfg.resume_voc {
        let bytes = std::fs::read(p)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors: {e}")))?;
        voc.load_safetensors(&st, "")?;
        on_log(&format!("Resumed NSF-ISTFTNet-Mini from {}", p.display()));
    }
    let mut disc = CombinedDisc::new(dev, 24, 24, cfg.seed + 2)?;
    disc.set_f16_acc(cfg.mixed_precision);
    on_log(&format!(
        "Params: NSF-ISTFTNet-Mini={:.2}M  CombinedDisc={:.2}M  (f16_acc={})",
        voc.num_params() as f64 / 1e6,
        disc.num_params() as f64 / 1e6,
        cfg.mixed_precision
    ));

    let mel_ext = GpuMelExtractor::new(dev)?;
    let spec_loss = GpuMultiResSpecLoss::new(dev)?;
    let bs = cfg.bs_voc;
    let seg_f = cfg.seg_frames;
    let seg_l = seg_f * HOP;
    let tot_s1 = cfg.s1_steps + cfg.s1_ft_steps;

    let voc_ws = voc.alloc_workspace(dev, bs, seg_f)?;
    let dws_r = disc.alloc_workspace(dev, bs, seg_l)?;
    let dws_f = disc.alloc_workspace(dev, bs, seg_l)?;
    let mws_r = mel_ext.alloc_workspace(dev, bs, seg_l)?;
    let mws_f = mel_ext.alloc_workspace(dev, bs, seg_l)?;
    let sws = spec_loss.alloc_workspace(dev, bs, seg_l)?;
    let d_wav_buf = dev.buffer_from_slice(&vec![0.0f32; bs * seg_l])?;
    let mut wav_staging = [
        dev.buffer_from_slice(&vec![0.0f32; bs * seg_l])?,
        dev.buffer_from_slice(&vec![0.0f32; bs * seg_l])?,
    ];
    let mut har_staging = [
        dev.buffer_from_slice(&vec![0.0f32; bs * seg_f * 60 * 34])?,
        dev.buffer_from_slice(&vec![0.0f32; bs * seg_f * 60 * 34])?,
    ];

    let mut opt_v = DeviceAdamWWorkspace::new(dev, voc.params().len())?;
    let mut opt_d = DeviceAdamWWorkspace::new(dev, disc.params().len())?;
    let merge_w = voc.host_merge_w;
    let merge_b = voc.host_merge_b;

    let t0 = Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel::<(Vec<f32>, Vec<f32>)>(2);
        let tr_sy = &tr_synth;
        let tr_st = &tr_studio;
        let s1_mix = cfg.s1_steps;
        let seed_pf = cfg.seed + 101;
        let _pf = scope.spawn(move || {
            let mut rng = StdRng::seed_from_u64(seed_pf);
            for step in 0..tot_s1 {
                let prob_st = if step >= s1_mix { 1.0 } else { 0.45 };
                let (wavs, f0s) = sample_voc_v2_batch(&mut rng, tr_sy, tr_st, prob_st, bs, seg_f);
                let har = compute_har_spec_host(&f0s, bs, seg_f, &merge_w, merge_b, true, &mut rng);
                if tx.send((wavs, har)).is_err() {
                    break;
                }
            }
        });

        let mut in_flight: Option<<B::Batch as CommandList>::Pending> = None;
        for step in 0..tot_s1 {
            let in_ft = step >= cfg.s1_steps;
            let lr_scale = if in_ft {
                0.25
            } else {
                cosine_warmup_lr(step, cfg.s1_steps, cfg.s1_steps.min(300), 0.05)
            };
            let gan_w = ((step + 1) as f32 / 200.0).min(1.0);
            let is_log = step % cfg.log_every == 0 || step + 1 == tot_s1;
            let is_eval = ((step + 1) % cfg.eval_every == 0) || step + 1 == tot_s1;
            let slot = step & 1;

            let (wav_batch, har_batch) = rx
                .recv()
                .map_err(|_| AudioTrainError::InvalidArg("prefetch channel closed".into()))?;
            if let Some(prev) = in_flight.take() {
                prev.wait()?;
            }
            wav_staging[slot].write_slice(&wav_batch)?;
            har_staging[slot].write_slice(&har_batch)?;

            let mut enc = dev.begin_batch()?;
            // Copy har_spec from staging slot into workspace via axpby (100% GPU-side!)
            audio.axpby(
                &mut enc,
                har_staging[slot].view(),
                har_staging[slot].view(),
                voc_ws.har_spec.view(),
                bs * seg_f * 60 * 34,
                1.0,
                0.0,
            )?;
            mel_ext.encode_extract(&mut enc, audio, wav_staging[slot].view(), &mws_r)?;
            voc.encode_forward_from_mel(&mut enc, audio, mws_r.log_mel.view(), &voc_ws)?;

            // Discriminator step (UN-DILUTED LSGAN!)
            disc.encode_d_step_lsgan(
                &mut enc,
                audio,
                wav_staging[slot].view(),
                voc_ws.wav_out.view(),
                &dws_r,
                &dws_f,
                is_log,
            )?;
            let dp = disc.params();
            opt_d.encode_step(
                &mut enc,
                audio,
                &dp,
                (step + 1) as u64,
                2.0e-4 * lr_scale,
                0.8,
                0.99,
                1e-8,
                0.0,
                10.0,
            )?;

            // Generator step: 45*mel + 15*spec + gan_w*(1.0*adv + 2.0*fm)
            disc.encode_g_step_lsgan(
                &mut enc,
                audio,
                wav_staging[slot].view(),
                voc_ws.wav_out.view(),
                &dws_r,
                &dws_f,
                d_wav_buf.view(),
                gan_w * 1.0,
                gan_w * 2.0,
                0.0,
                is_log,
            )?;
            mel_ext.encode_extract(&mut enc, audio, voc_ws.wav_out.view(), &mws_f)?;
            mel_ext.encode_mel_l1_from_ws(
                &mut enc,
                audio,
                &mws_f,
                &mws_r,
                d_wav_buf.view(),
                45.0,
                1.0,
            )?;
            spec_loss.encode_loss_and_grad(
                &mut enc,
                audio,
                voc_ws.wav_out.view(),
                wav_staging[slot].view(),
                &sws,
                15.0,
            )?;
            audio.axpby(
                &mut enc,
                d_wav_buf.view(),
                sws.d_wav.view(),
                d_wav_buf.view(),
                bs * seg_l,
                1.0,
                1.0,
            )?;
            voc.encode_backward(&mut enc, audio, d_wav_buf.view(), &voc_ws)?;
            let vp = voc.params();
            opt_v.encode_step(
                &mut enc,
                audio,
                &vp,
                (step + 1) as u64,
                2.5e-4 * lr_scale,
                0.8,
                0.99,
                1e-8,
                1e-2,
                10.0,
            )?;

            if is_log || is_eval {
                enc.commit_and_wait()?;
            } else {
                in_flight = Some(enc.commit_async());
            }

            if is_log {
                let dt = t0.elapsed().as_secs_f64() / (step + 1) as f64;
                let l_mel = mws_f.loss_buf.to_vec::<f32>()?[0];
                let l_spec = sws.read_loss()?;
                let (l_adv, l_fm) = dws_f.read_loss_g()?;
                let l_d = dws_r.read_loss_d()?;
                let tag = if in_ft { "S1-studio" } else { "S1-mix" };
                on_log(&format!(
                    "[{tag}] {step}/{tot_s1} [{dt:.3}s/it] mel={l_mel:.3} spec={l_spec:.3} \
                     adv={l_adv:.2} fm={l_fm:.2} D={l_d:.2}"
                ));
            }
            if is_eval {
                let tag = if step + 1 == tot_s1 {
                    "final".to_string()
                } else {
                    format!("s{}", step + 1)
                };
                let (l1, df_rec, df_gt, wav_p) = eval_gate1_oracle(
                    dev,
                    audio,
                    &voc,
                    &mel_ext,
                    &val_studio[0],
                    &cfg.out_dir,
                    &tag,
                )?;
                let ck_p = cfg.out_dir.join(format!("tierc_v2_voc_{tag}.safetensors"));
                save_params_safetensors(&ck_p, &voc.all_checkpoint_params())?;
                on_log(&format!(
                    "  [GATE-1 ORACLE {tag}] mel_L1={l1:.4} df_sharp={df_rec:.3} (GT={df_gt:.3}) \
                     -> {} (ckpt saved)",
                    wav_p.display()
                ));
            }
        }
        if let Some(prev) = in_flight.take() {
            prev.wait()?;
        }
        Ok(())
    })?;
    let _ = (&mut opt_v, &mut opt_d);
    Ok(())
}

/// Runs Stage 1 `NSF-ISTFTNet-Mini` training on the default Metal/CUDA device.
///
/// # Errors
/// Propagates backend initialization or training errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn run_nsf_voc_training_default(
    cfg: &NsfVocTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    use tensa_ops::TrainBackend;
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new()?);
    let audio = dev.load_audio_ops()?;
    run_nsf_voc_training(dev.as_ref(), &audio, cfg, on_log)
}

/// Configuration for Stage 2 `AcousticCfm` (F0/VUV + 6-block AdaConvNeXt CFM) native GPU training.
#[derive(Debug, Clone)]
pub struct AcousticCfmTrainConfig {
    /// Synthetic teacher dataset (`TCDAT002` with F0, domain 0).
    pub synth_data: PathBuf,
    /// Real studio dataset (`TCDAT002` with F0, domain 1).
    pub studio_data: PathBuf,
    /// Output directory for checkpoints and Gate-2 validation WAVs.
    pub out_dir: PathBuf,
    /// Optional trained `NSF-ISTFTNet-Mini` `.safetensors` path to synthesize Gate-2 E2E WAVs!
    pub voc_ckpt: Option<PathBuf>,
    /// Training steps (`12000` default).
    pub s2_steps: usize,
    /// Batch size (`16`).
    pub bs_ac: usize,
    /// Step logging interval (`250`).
    pub log_every: usize,
    /// Gate-2 eval & checkpoint save interval (`2000`).
    pub eval_every: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional checkpoint to resume `AcousticCfm`.
    pub resume_ac: Option<PathBuf>,
}

/// Runs native GPU Stage 2 training for `AcousticCfm` with Gate-2 CFM sharpness telemetry.
///
/// # Errors
/// Propagates dataset, GPU, or I/O errors.
pub fn run_acoustic_cfm_training<B: Backend>(
    dev: &B,
    audio: &SharedAudioOps<B>,
    train: &tensa_ops::SharedTrainOps<B>,
    cfg: &AcousticCfmTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    let mut synth = load_tcdat(&cfg.synth_data)?;
    let mut studio = load_tcdat(&cfg.studio_data)?;
    if synth.is_empty() || studio.is_empty() || synth[0].f0.is_empty() || studio[0].f0.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "expected non-empty TCDAT002 datasets with F0".into(),
        ));
    }
    let mut rng_s = StdRng::seed_from_u64(1);
    synth.shuffle(&mut rng_s);
    let mut rng_st = StdRng::seed_from_u64(2);
    studio.shuffle(&mut rng_st);
    let n_vs = studio.len().min(12);
    let n_vy = synth.len().min(32);
    let val_studio = studio[..n_vs].to_vec();
    let tr_studio = studio[n_vs..].to_vec();
    let tr_synth = synth[n_vy..].to_vec();

    // Precompute (log_f0, vuv) for all training items once (~50ms!)
    let prep_f0 = |pool: &[AudioExample]| -> Vec<(Vec<f32>, Vec<f32>)> {
        pool.iter().map(|ex| interpolate_f0_host(&ex.f0)).collect()
    };
    let f0_synth = prep_f0(&tr_synth);
    let f0_studio = prep_f0(&tr_studio);

    let mut ac = AcousticCfm::new(dev, AcousticCfmConfig::default(), cfg.seed)?;
    if let Some(ref p) = cfg.resume_ac {
        let bytes = std::fs::read(p)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors: {e}")))?;
        ac.load_safetensors(&st, "")?;
        on_log(&format!("Resumed AcousticCfm from {}", p.display()));
    }
    let voc_opt = if let Some(ref vp) = cfg.voc_ckpt {
        let mut v = NsfIstftNetMini::new(dev, 256, 0)?;
        let bytes = std::fs::read(vp)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors: {e}")))?;
        v.load_safetensors(&st, "")?;
        on_log(&format!("Loaded Gate-2 vocoder {}", vp.display()));
        Some(v)
    } else {
        None
    };

    on_log(&format!(
        "Tier-C v2 AcousticCfm: params={:.2}M  tr_synth={} tr_studio={} steps={}",
        ac.num_params() as f64 / 1e6,
        tr_synth.len(),
        tr_studio.len(),
        cfg.s2_steps
    ));

    let mel_ext = GpuMelExtractor::new(dev)?;
    let opt = AdamWWorkspace::new(dev, &ac.params())?;
    let mut rng = StdRng::seed_from_u64(cfg.seed + 202);
    let t0 = Instant::now();
    let bs = cfg.bs_ac;

    for step in 0..cfg.s2_steps {
        let lr_scale = cosine_warmup_lr(step, cfg.s2_steps, cfg.s2_steps.min(500), 0.03);
        let lr = 4.0e-4 * lr_scale;

        // Sample padded batch
        type F0Pair = (Vec<f32>, Vec<f32>);
        let mut picks: Vec<(&AudioExample, &F0Pair)> = Vec::with_capacity(bs);
        for _ in 0..bs {
            if rng.random_bool(0.40) {
                let i = rng.random_range(0..tr_studio.len());
                picks.push((&tr_studio[i], &f0_studio[i]));
            } else {
                let i = rng.random_range(0..tr_synth.len());
                picks.push((&tr_synth[i], &f0_synth[i]));
            }
        }
        let p_max = picks.iter().map(|(e, _)| e.ids.len()).max().unwrap_or(1);
        let t_max = picks
            .iter()
            .map(|(e, _)| e.dur.iter().sum::<u32>() as usize)
            .max()
            .unwrap_or(1);
        let wav_max = t_max * HOP;

        let mut ids = vec![0u32; bs * p_max];
        let mut dur = vec![0u32; bs * p_max];
        let mut dom = vec![0u32; bs];
        let mut pmask = vec![0.0f32; bs * p_max];
        let mut fmask = vec![0.0f32; bs * t_max];
        let mut tail_m = vec![0.0f32; bs * t_max];
        let mut log_f0_gt = vec![0.0f32; bs * t_max];
        let mut vuv_gt = vec![0.0f32; bs * t_max];
        let mut wav_pad = vec![0.0f32; bs * wav_max];

        for (b, &(ex, (lf0, vuv))) in picks.iter().enumerate() {
            dom[b] = ex.domain;
            let pl = ex.ids.len();
            ids[b * p_max..b * p_max + pl].copy_from_slice(&ex.ids);
            dur[b * p_max..b * p_max + pl].copy_from_slice(&ex.dur);
            for p in 0..pl {
                if ex.dur[p] > 0 {
                    pmask[b * p_max + p] = 1.0;
                }
            }
            let tl = ex.f0.len().min(t_max);
            log_f0_gt[b * t_max..b * t_max + tl].copy_from_slice(&lf0[..tl]);
            vuv_gt[b * t_max..b * t_max + tl].copy_from_slice(&vuv[..tl]);
            let tail_st = tl.saturating_sub(25);
            for t in 0..tl {
                fmask[b * t_max + t] = 1.0;
                if t >= tail_st {
                    tail_m[b * t_max + t] = 1.0;
                }
            }
            let wl = ex.wav.len().min(wav_max);
            wav_pad[b * wav_max..b * wav_max + wl].copy_from_slice(&ex.wav[..wl]);
        }

        let b_wav = dev.buffer_from_slice(&wav_pad)?;
        let mel_gt = mel_ext.extract_host(dev, audio, &b_wav, bs, wav_max)?;
        let t_cfm: Vec<f32> = (0..bs).map(|_| rng.random_range(0.0f32..1.0f32)).collect();
        let mut eps = vec![0.0f32; bs * t_max * N_MEL];
        for v in &mut eps {
            let u1: f32 = rng.random_range(1e-6f32..1.0f32);
            let u2: f32 = rng.random_range(0.0f32..1.0f32);
            *v = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        }
        let use_pred_f0 = step > 500 && rng.random_bool(0.30);
        let drop_cond = rng.random_bool(0.15);

        let losses: AcousticCfmLosses = ac.train_step(
            dev,
            audio,
            &ids,
            &dur,
            &dom,
            &mel_gt,
            &log_f0_gt,
            &vuv_gt,
            &pmask,
            &fmask,
            &tail_m,
            bs,
            p_max,
            &t_cfm,
            &eps,
            use_pred_f0,
            drop_cond,
        )?;
        let mut ap = ac.params_mut();
        let _ = opt.step(
            dev,
            train,
            &mut ap,
            (step + 1) as u64,
            lr,
            0.9,
            0.98,
            1e-8,
            1e-2,
            3.0,
        )?;

        let is_log = step % cfg.log_every == 0 || step + 1 == cfg.s2_steps;
        let is_eval = ((step + 1) % cfg.eval_every == 0) || step + 1 == cfg.s2_steps;
        if is_log {
            let dt = t0.elapsed().as_secs_f64() / (step + 1) as f64;
            on_log(&format!(
                "[S2-cfm] {step}/{} [{dt:.3}s/it] mu={:.3} cfm={:.3} f0={:.3} vuv={:.3} dur={:.3}",
                cfg.s2_steps, losses.mu, losses.cfm, losses.f0, losses.vuv, losses.dur
            ));
        }
        if is_eval {
            let tag = if step + 1 == cfg.s2_steps {
                "final".to_string()
            } else {
                format!("s{}", step + 1)
            };
            let u = &val_studio[0];
            let t_u = u.f0.len();
            let b_gt = dev.buffer_from_slice(&u.wav[..t_u * HOP])?;
            let mel_u_gt = mel_ext.extract_host(dev, audio, &b_gt, 1, t_u * HOP)?;
            let (mel_cfm, f0_pred, _) =
                ac.infer_single(dev, audio, &u.ids, 1, Some(&u.dur), 8, 0.5, 0.7, 1.25, 7)?;
            let l1_cfm = mel_cfm
                .iter()
                .zip(mel_u_gt.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum::<f32>()
                / mel_u_gt.len().max(1) as f32;
            let df_gt = mel_df_sharp(&mel_u_gt, t_u);
            let df_cfm = mel_df_sharp(&mel_cfm, t_u);
            let (mut f0_err, mut f0_cnt) = (0.0f64, 0usize);
            for (&fp, &fg) in f0_pred.iter().zip(u.f0.iter()) {
                if fg >= 50.0 && fp >= 50.0 {
                    f0_err += f64::from((fp - fg).abs());
                    f0_cnt += 1;
                }
            }
            let f0_mae = if f0_cnt > 0 {
                f0_err / f0_cnt as f64
            } else {
                0.0
            };
            let ck_p = cfg.out_dir.join(format!("tierc_v2_ac_{tag}.safetensors"));
            save_params_safetensors(&ck_p, &ac.params())?;
            if let Some(ref voc) = voc_opt {
                let wav_e2e = voc.infer_single(dev, audio, &mel_cfm, &f0_pred)?;
                let wav_p = cfg.out_dir.join(format!("val_e2e_v2_{tag}.wav"));
                write_wav_24k(&wav_p, &wav_e2e)?;
                on_log(&format!(
                    "  [GATE-2 AC+E2E {tag}] CFM_L1={l1_cfm:.3} df_sharp={df_cfm:.3} \
                     (GT={df_gt:.3}) F0_MAE={f0_mae:.1}Hz -> {}",
                    wav_p.display()
                ));
            } else {
                on_log(&format!(
                    "  [GATE-2 AC {tag}] CFM_L1={l1_cfm:.3} df_sharp={df_cfm:.3} (GT={df_gt:.3}) \
                     F0_MAE={f0_mae:.1}Hz (ckpt saved)"
                ));
            }
        }
    }
    Ok(())
}

/// Runs Stage 2 `AcousticCfm` training on precomputed `TCMEL256` (100-bin
/// `charactr/vocos-mel-24khz` Mels at `hop=256`) with zero-mean unit-variance Mel normalization and
/// Gate-2 sharpness telemetry.
///
/// # Errors
/// Propagates dataset, GPU, or I/O errors.
pub fn run_acoustic_cfm_mel256_training<B: Backend>(
    dev: &B,
    audio: &SharedAudioOps<B>,
    train: &tensa_ops::SharedTrainOps<B>,
    cfg: &AcousticCfmTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    let mut synth_ds = load_mel256(&cfg.synth_data)?;
    let mut studio_ds = load_mel256(&cfg.studio_data)?;
    if synth_ds.items.is_empty() || studio_ds.items.is_empty() {
        return Err(AudioTrainError::InvalidArg("empty TCMEL256 dataset".into()));
    }
    let n_mel = studio_ds.n_mel;
    let mel_mean = studio_ds.mel_mean;
    let mel_std = studio_ds.mel_std.max(1e-5);
    let inv_std = 1.0 / mel_std;
    let _ = std::fs::write(
        cfg.out_dir.join("mel_stats.json"),
        format!("{{\"mel_mean\": {mel_mean}, \"mel_std\": {mel_std}, \"n_mel\": {n_mel}}}\n"),
    );

    let mut rng_s = StdRng::seed_from_u64(1);
    synth_ds.items.shuffle(&mut rng_s);
    let mut rng_st = StdRng::seed_from_u64(2);
    studio_ds.items.shuffle(&mut rng_st);
    let n_vs = studio_ds.items.len().min(12);
    let n_vy = synth_ds.items.len().min(32);
    let val_studio = studio_ds.items[..n_vs].to_vec();
    let mut tr_studio = studio_ds.items[n_vs..].to_vec();
    let mut tr_synth = synth_ds.items[n_vy..].to_vec();
    // Sort training pools by frame length for unbiased quantile-bucketed batching (2-3x less
    // padding!)
    tr_studio.sort_by_key(|ex| ex.f0.len());
    tr_synth.sort_by_key(|ex| ex.f0.len());
    let n_buckets: usize = 6
        .min(tr_studio.len().max(1))
        .min(tr_synth.len().max(1))
        .max(1);

    let prep_f0 = |pool: &[Mel256Example]| -> Vec<(Vec<f32>, Vec<f32>)> {
        pool.iter().map(|ex| interpolate_f0_host(&ex.f0)).collect()
    };
    let f0_synth = prep_f0(&tr_synth);
    let f0_studio = prep_f0(&tr_studio);

    let mut ac_cfg = AcousticCfmConfig::default();
    ac_cfg.base.n_mel = n_mel;
    let mut ac = AcousticCfm::new(dev, ac_cfg, cfg.seed)?;
    if let Some(ref p) = cfg.resume_ac {
        let bytes = std::fs::read(p)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::InvalidArg(format!("safetensors: {e}")))?;
        ac.load_safetensors(&st, "")?;
        on_log(&format!("Resumed AcousticCfm-{n_mel} from {}", p.display()));
    }
    on_log(&format!(
        "Tier-C v3 AcousticCfm-{n_mel} (Vocos-24kHz hop=256): params={:.2}M  tr_synth={} \
         tr_studio={} steps={}  mel_norm=({mel_mean:.3}, {mel_std:.3})",
        ac.num_params() as f64 / 1e6,
        tr_synth.len(),
        tr_studio.len(),
        cfg.s2_steps
    ));

    let opt = AdamWWorkspace::new(dev, &ac.params())?;
    let mut rng = StdRng::seed_from_u64(cfg.seed + 303);
    let t0 = Instant::now();
    let bs = cfg.bs_ac;

    let df_sharp_n = |mel_cl: &[f32], t_len: usize| -> f32 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for t in 0..t_len {
            let row = &mel_cl[t * n_mel..(t + 1) * n_mel];
            for m in 1..n_mel {
                sum += f64::from((row[m] - row[m - 1]).abs());
                cnt += 1;
            }
        }
        (sum / cnt.max(1) as f64) as f32
    };

    for step in 0..cfg.s2_steps {
        let lr_scale = cosine_warmup_lr(step, cfg.s2_steps, cfg.s2_steps.min(500), 0.03);
        let lr = 4.0e-4 * lr_scale;

        type F0Pair = (Vec<f32>, Vec<f32>);
        let mut picks: Vec<(&Mel256Example, &F0Pair)> = Vec::with_capacity(bs);
        let bkt = rng.random_range(0..n_buckets);
        let st_lo = bkt * tr_studio.len() / n_buckets;
        let st_hi = ((bkt + 1) * tr_studio.len() / n_buckets)
            .max(st_lo + 1)
            .min(tr_studio.len());
        let sy_lo = bkt * tr_synth.len() / n_buckets;
        let sy_hi = ((bkt + 1) * tr_synth.len() / n_buckets)
            .max(sy_lo + 1)
            .min(tr_synth.len());
        for _ in 0..bs {
            if rng.random_bool(0.45) {
                let i = rng.random_range(st_lo..st_hi);
                picks.push((&tr_studio[i], &f0_studio[i]));
            } else {
                let i = rng.random_range(sy_lo..sy_hi);
                picks.push((&tr_synth[i], &f0_synth[i]));
            }
        }
        let p_max = picks.iter().map(|(e, _)| e.ids.len()).max().unwrap_or(1);
        let t_max = picks
            .iter()
            .map(|(e, _)| e.dur.iter().sum::<u32>() as usize)
            .max()
            .unwrap_or(1);

        let mut ids = vec![0u32; bs * p_max];
        let mut dur = vec![0u32; bs * p_max];
        let mut dom = vec![0u32; bs];
        let mut pmask = vec![0.0f32; bs * p_max];
        let mut fmask = vec![0.0f32; bs * t_max];
        let mut tail_m = vec![0.0f32; bs * t_max];
        let mut log_f0_gt = vec![0.0f32; bs * t_max];
        let mut vuv_gt = vec![0.0f32; bs * t_max];
        let mut mel_gt = vec![0.0f32; bs * t_max * n_mel];

        for (b, &(ex, (lf0, vuv))) in picks.iter().enumerate() {
            dom[b] = ex.domain;
            let pl = ex.ids.len();
            ids[b * p_max..b * p_max + pl].copy_from_slice(&ex.ids);
            dur[b * p_max..b * p_max + pl].copy_from_slice(&ex.dur);
            for p in 0..pl {
                if ex.dur[p] > 0 {
                    pmask[b * p_max + p] = 1.0;
                }
            }
            let tl = ex.f0.len().min(t_max);
            log_f0_gt[b * t_max..b * t_max + tl].copy_from_slice(&lf0[..tl]);
            vuv_gt[b * t_max..b * t_max + tl].copy_from_slice(&vuv[..tl]);
            let tail_st = tl.saturating_sub(28);
            for t in 0..tl {
                fmask[b * t_max + t] = 1.0;
                if t >= tail_st {
                    tail_m[b * t_max + t] = 1.0;
                }
                let src = &ex.mel_q[t * n_mel..(t + 1) * n_mel];
                let dst = &mut mel_gt[(b * t_max + t) * n_mel..(b * t_max + t + 1) * n_mel];
                for m in 0..n_mel {
                    dst[m] = (f32::from(src[m]) * 1e-3 - mel_mean) * inv_std;
                }
            }
        }

        let t_cfm: Vec<f32> = (0..bs).map(|_| rng.random_range(0.0f32..1.0f32)).collect();
        let mut eps = vec![0.0f32; bs * t_max * n_mel];
        for v in &mut eps {
            let u1: f32 = rng.random_range(1e-6f32..1.0f32);
            let u2: f32 = rng.random_range(0.0f32..1.0f32);
            *v = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        }
        let use_pred_f0 = step > 500 && rng.random_bool(0.30);
        let drop_cond = rng.random_bool(0.15);

        let losses = ac.train_step(
            dev,
            audio,
            &ids,
            &dur,
            &dom,
            &mel_gt,
            &log_f0_gt,
            &vuv_gt,
            &pmask,
            &fmask,
            &tail_m,
            bs,
            p_max,
            &t_cfm,
            &eps,
            use_pred_f0,
            drop_cond,
        )?;
        let mut ap = ac.params_mut();
        let _ = opt.step(
            dev,
            train,
            &mut ap,
            (step + 1) as u64,
            lr,
            0.9,
            0.98,
            1e-8,
            1e-2,
            3.0,
        )?;

        let is_log = step % cfg.log_every == 0 || step + 1 == cfg.s2_steps;
        let is_eval = ((step + 1) % cfg.eval_every == 0) || step + 1 == cfg.s2_steps;
        if is_log {
            let dt = t0.elapsed().as_secs_f64() / (step + 1) as f64;
            on_log(&format!(
                "[S2-cfm100] {step}/{} [{dt:.3}s/it] mu={:.3} cfm={:.3} f0={:.3} vuv={:.3} \
                 dur={:.3}",
                cfg.s2_steps, losses.mu, losses.cfm, losses.f0, losses.vuv, losses.dur
            ));
        }
        if is_eval {
            let tag = if step + 1 == cfg.s2_steps {
                "final".to_string()
            } else {
                format!("s{}", step + 1)
            };
            let u = &val_studio[0];
            let t_u = u.f0.len();
            let mel_u_gt: Vec<f32> = u.mel_q.iter().map(|&q| f32::from(q) * 1e-3).collect();
            let (mel_cfm_norm, f0_pred, _) =
                ac.infer_single(dev, audio, &u.ids, 1, Some(&u.dur), 8, 0.5, 0.7, 1.25, 7)?;
            let mel_cfm: Vec<f32> = mel_cfm_norm
                .iter()
                .map(|&v| v * mel_std + mel_mean)
                .collect();
            let l1_cfm = mel_cfm
                .iter()
                .zip(mel_u_gt.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum::<f32>()
                / mel_u_gt.len().max(1) as f32;
            let df_gt = df_sharp_n(&mel_u_gt, t_u);
            let df_cfm = df_sharp_n(&mel_cfm, t_u);
            let (mut f0_err, mut f0_cnt) = (0.0f64, 0usize);
            for (&fp, &fg) in f0_pred.iter().zip(u.f0.iter()) {
                if fg >= 50.0 && fp >= 50.0 {
                    f0_err += f64::from((fp - fg).abs());
                    f0_cnt += 1;
                }
            }
            let f0_mae = if f0_cnt > 0 {
                f0_err / f0_cnt as f64
            } else {
                0.0
            };
            let ck_p = cfg
                .out_dir
                .join(format!("tierc_v3_ac100_{tag}.safetensors"));
            save_params_safetensors(&ck_p, &ac.params())?;
            // Save denormalized val Mel [T, 100] f32 for immediate Vocos-24kHz decode & spectral
            // gate
            let mel_bin_p = cfg.out_dir.join(format!("val_mel100_{tag}.f32"));
            let mut raw = Vec::with_capacity(mel_cfm.len() * 4);
            for &v in &mel_cfm {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(&mel_bin_p, raw)?;
            on_log(&format!(
                "  [GATE-2 CFM100 {tag}] mel_L1={l1_cfm:.3} df_sharp={df_cfm:.3} (GT={df_gt:.3}) \
                 F0_MAE={f0_mae:.1}Hz -> {}",
                ck_p.display()
            ));
        }
    }
    Ok(())
}

/// Runs Stage 2 `AcousticCfm` training on precomputed `TCMEL256` on the default Metal/CUDA device.
///
/// # Errors
/// Propagates backend initialization or training errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn run_acoustic_cfm_mel256_training_default(
    cfg: &AcousticCfmTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    use tensa_ops::TrainBackend;
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new()?);
    let audio = dev.load_audio_ops()?;
    let train = dev.load_train_ops()?;
    run_acoustic_cfm_mel256_training(dev.as_ref(), &audio, &train, cfg, on_log)
}

/// Runs Stage 2 `AcousticCfm` training on the default Metal/CUDA device.
///
/// # Errors
/// Propagates backend initialization or training errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn run_acoustic_cfm_training_default(
    cfg: &AcousticCfmTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    use tensa_ops::TrainBackend;
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new()?);
    let audio = dev.load_audio_ops()?;
    let train = dev.load_train_ops()?;
    run_acoustic_cfm_training(dev.as_ref(), &audio, &train, cfg, on_log)
}

/// Synthesizes a 24 kHz WAV using trained Tier-C v2 (`AcousticCfm` + `NsfIstftNetMini`)
/// checkpoints.
///
/// # Errors
/// Propagates checkpoint loading, GPU, or WAV I/O errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn synthesize_v2_wav_default(
    ac_ckpt: &Path,
    voc_ckpt: &Path,
    ids: &[u32],
    domain: u32,
    out_wav: &Path,
) -> Result<(usize, f64)> {
    use tensa_ops::TrainBackend;
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new()?);
    let audio = dev.load_audio_ops()?;

    let mut ac = AcousticCfm::new(dev.as_ref(), AcousticCfmConfig::default(), 0)?;
    let ac_bytes = std::fs::read(ac_ckpt)?;
    let ac_st = SafeTensors::deserialize(&ac_bytes)
        .map_err(|e| AudioTrainError::InvalidArg(format!("ac safetensors: {e}")))?;
    ac.load_safetensors(&ac_st, "")?;

    let mut voc = NsfIstftNetMini::new(dev.as_ref(), 256, 0)?;
    let voc_bytes = std::fs::read(voc_ckpt)?;
    let voc_st = SafeTensors::deserialize(&voc_bytes)
        .map_err(|e| AudioTrainError::InvalidArg(format!("voc safetensors: {e}")))?;
    voc.load_safetensors(&voc_st, "")?;

    let t0 = Instant::now();
    let (mel_cfm, f0_hz, _) = ac.infer_single(
        dev.as_ref(),
        &audio,
        ids,
        domain,
        None,
        8,
        0.5,
        0.7,
        1.25,
        7,
    )?;
    let wav = voc.infer_single(dev.as_ref(), &audio, &mel_cfm, &f0_hz)?;
    let dt = t0.elapsed().as_secs_f64();
    write_wav_24k(out_wav, &wav)?;
    Ok((wav.len(), dt))
}
