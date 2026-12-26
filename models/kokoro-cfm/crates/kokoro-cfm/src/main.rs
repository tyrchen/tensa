//! Pure-Rust GPU CLI for `Kokoro-CFM-Vocos24k` (Metal & CUDA).
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_arguments
)]

use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use clap::{Parser, Subcommand};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use tensa_audio_train::{
    AudioTrainError, DefaultAudioBackend, Result, Vocos24k, default_audio_device, ema_update,
    utmos::Utmos22,
    verify::{prosody_audit_16k, resample_to_16k, spectral_audit},
    write_wav_24k,
};
use tensa_autograd::no_grad;
use tensa_kokoro_cfm::{
    IN_FEAT_DIM, KokoroCfmConfig, KokoroCfmDataset, KokoroCfmModel, KokoroFeatureCache,
    KokoroFrontend, ProsodyStats, VoicepackBank, build_batch, build_inference_features,
};
use tensa_nn::Module;
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};

#[derive(Debug, Parser)]
#[command(
    name = "tensa-kokoro-cfm",
    about = "Pure-Rust GPU Kokoro-CFM-Vocos24k trainer & evaluator"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Verifies KokoroFrontend against golden_zm057.safetensors and audits eval manifest F0/N
    /// stats.
    VerifyFrontend {
        #[arg(long)]
        kokoro_ckpt: PathBuf,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long)]
        voices: Option<PathBuf>,
        #[arg(long, default_value = "zm_010")]
        speaker: String,
        #[arg(long)]
        eval_manifest: Option<PathBuf>,
    },
    /// Runs Gate-3 local forward/backward/export/reload smoke test on active GPU.
    SmokeTest,
    /// Precomputes and caches frozen Kokoro (d_en, t_en) FP16 features for a Lance dataset.
    CacheFeatures {
        #[arg(long)]
        dataset: String,
        #[arg(long)]
        kokoro_ckpt: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Trains KokoroCfmModel (PriorNet + CfmMelNet) end-to-end with GPU EMA and periodic E2E eval.
    Train {
        #[arg(long)]
        dataset: String,
        #[arg(long)]
        feature_cache: PathBuf,
        #[arg(long)]
        kokoro_ckpt: PathBuf,
        #[arg(long)]
        voices: PathBuf,
        #[arg(long, default_value = "zm_010")]
        speaker: String,
        #[arg(long)]
        vocos24k_ckpt: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        init_ckpt: Option<PathBuf>,
        #[arg(long)]
        utmos_ckpt: Option<PathBuf>,
        #[arg(long)]
        eval_manifest: Option<PathBuf>,
        #[arg(long, default_value_t = 15_000)]
        steps: usize,
        #[arg(long, default_value_t = 12)]
        batch_size: usize,
        #[arg(long, default_value_t = 192)]
        crop_frames: usize,
        #[arg(long, default_value_t = 2e-4)]
        lr: f32,
        #[arg(long, default_value_t = 400)]
        warmup_steps: usize,
        #[arg(long, default_value_t = 0.05)]
        min_lr_ratio: f32,
        #[arg(long, default_value_t = 0.5)]
        w_prior: f32,
        #[arg(long, default_value_t = 0.15)]
        prosody_drop: f32,
        #[arg(long, default_value_t = 1.08)]
        eval_speed: f32,
        #[arg(long, default_value_t = 130.4)]
        target_f0_hz: f32,
        #[arg(long, default_value_t = 24)]
        cfm_steps: usize,
        #[arg(long, default_value_t = 1.4)]
        cfm_cfg: f32,
        #[arg(long, default_value_t = 0.25)]
        cfm_temp: f32,
        #[arg(long, default_value_t = 0.05)]
        val_fraction: f32,
        #[arg(long, default_value_t = 100)]
        log_every: usize,
        #[arg(long, default_value_t = 2000)]
        save_every: usize,
        #[arg(long)]
        id_prefixes: Option<String>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Renders evaluation manifest WAVs from a trained KokoroCfmModel checkpoint.
    Eval {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        meta: PathBuf,
        #[arg(long)]
        kokoro_ckpt: PathBuf,
        #[arg(long)]
        voices: PathBuf,
        #[arg(long, default_value = "zm_010")]
        speaker: String,
        #[arg(long)]
        vocos24k_ckpt: PathBuf,
        #[arg(long)]
        eval_manifest: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        utmos_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        domain_id: u32,
        #[arg(long, default_value_t = 1.08)]
        speed: f32,
        #[arg(long, default_value_t = 1.0)]
        f0_scale: f32,
        #[arg(long)]
        target_f0_hz: Option<f32>,
        #[arg(long, default_value_t = 32)]
        cfm_steps: usize,
        #[arg(long, default_value_t = 1.4)]
        cfm_cfg: f32,
        #[arg(long, default_value_t = 0.25)]
        cfm_temp: f32,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct EvalSentence {
    #[serde(alias = "name")]
    id: String,
    ids: Vec<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointMeta {
    step: usize,
    cfg: KokoroCfmConfig,
    prosody_stats: ProsodyStats,
}

fn lr_scale(step: usize, total: usize, warmup: usize, min_ratio: f32) -> f32 {
    if warmup > 0 && step < warmup {
        return (step + 1) as f32 / warmup as f32;
    }
    let denom = total.saturating_sub(warmup).max(1);
    let prog = ((step.saturating_sub(warmup)) as f32 / denom as f32).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
    min_ratio + (1.0 - min_ratio) * cos
}

fn calibrate_kokoro_prosody<B: TrainBackend>(
    frontend: &KokoroFrontend<B>,
    voices: &VoicepackBank,
    speaker: &str,
    sentences: &[EvalSentence],
    speed: f32,
) -> Result<(f32, f32, f32)> {
    let mut f0_vals = Vec::new();
    let mut n_vals = Vec::new();
    for s in sentences {
        let s_pr = voices.prosody_style(speaker, s.ids.len())?;
        let pr = frontend.predict_prosody(&s.ids, s_pr, speed)?;
        for &f in &pr.f0 {
            if f > 40.0 && f.is_finite() {
                f0_vals.push(f);
            }
        }
        for &n in &pr.n {
            if n.is_finite() {
                n_vals.push(n);
            }
        }
    }
    f0_vals.sort_by(|a, b| a.total_cmp(b));
    let f0_med = if f0_vals.is_empty() {
        126.9
    } else {
        f0_vals[f0_vals.len() / 2]
    };
    let n_mean = if n_vals.is_empty() {
        -2.0
    } else {
        (n_vals.iter().map(|&v| f64::from(v)).sum::<f64>() / n_vals.len() as f64) as f32
    };
    let n_std = if n_vals.len() > 1 {
        let var = n_vals
            .iter()
            .map(|&v| (f64::from(v) - f64::from(n_mean)).powi(2))
            .sum::<f64>()
            / n_vals.len() as f64;
        (var.sqrt() as f32).max(0.1)
    } else {
        1.5
    };
    Ok((f0_med, n_mean, n_std))
}

fn render_and_audit<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    frontend: &KokoroFrontend<B>,
    voices: &VoicepackBank,
    speaker: &str,
    model: &KokoroCfmModel<B>,
    vocos: &Vocos24k<B>,
    stats: &ProsodyStats,
    sentences: &[EvalSentence],
    out_dir: &Path,
    utmos: Option<&Utmos22<B>>,
    domain_id: u32,
    speed: f32,
    f0_scale: f32,
    cfm_steps: usize,
    cfm_cfg: f32,
    cfm_temp: f32,
) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let mut utmos_scores = Vec::new();
    let mut spikes = Vec::new();
    let mut f0s = Vec::new();
    let mut iqrs = Vec::new();
    let mut insils = Vec::new();
    let mut pauses = Vec::new();

    for (i, s) in sentences.iter().enumerate() {
        let s_pr = voices.prosody_style(speaker, s.ids.len())?;
        let pr = frontend.predict_prosody(&s.ids, s_pr, speed)?;
        let feat = build_inference_features(dev, &pr, stats, f0_scale)?;
        let wav_vec = no_grad(|| -> Result<Vec<f32>> {
            let mel = model.sample_mel(
                &feat,
                domain_id,
                cfm_steps,
                cfm_cfg,
                cfm_temp,
                42 + i as u64,
            )?;
            let wav = vocos.forward(&mel)?;
            Ok(wav.data().to_vec_f32()?)
        })?;
        let p = out_dir.join(format!("{}.wav", s.id));
        write_wav_24k(&p, &wav_vec)?;

        let spec = spectral_audit(&wav_vec, 24_000);
        spikes.push(spec.max_spike_db);
        let wav16 = resample_to_16k(&wav_vec, 24_000)?;
        let pros = prosody_audit_16k(&wav16, None);
        if pros.f0_med_hz > 1.0 {
            f0s.push(pros.f0_med_hz);
        }
        iqrs.push(pros.f0_iqr_hz);
        insils.push(pros.inner_sil_ratio * 100.0);
        pauses.push(pros.inner_pauses as f32);
        if let Some(u) = utmos {
            utmos_scores.push(u.score_16k(&wav16)?);
        }
    }

    let mean = |v: &[f32]| -> f32 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f32>() / v.len() as f32
        }
    };
    let utmos_min = utmos_scores.iter().copied().fold(f32::INFINITY, f32::min);
    let utmos_min = if utmos_min.is_finite() {
        utmos_min
    } else {
        0.0
    };
    tracing::info!(
        "[eval {}] n={} utmos={:.3}/{:.3} spike={:.2}dB f0={:.1}Hz iqr={:.1}Hz insil={:.1}% \
         pau={:.2}",
        out_dir.display(),
        sentences.len(),
        mean(&utmos_scores),
        utmos_min,
        mean(&spikes),
        mean(&f0s),
        mean(&iqrs),
        mean(&insils),
        mean(&pauses)
    );
    Ok(())
}

fn run_smoke_test<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let cfg = KokoroCfmConfig::default();
    let model = KokoroCfmModel::new(dev, cfg.clone())?;
    let feat = Tensor::randn_scaled(dev, [2, 16, IN_FEAT_DIM], 0.0, 0.5)?;
    let dom = Tensor::from_slice_i32(dev, &[0, 2], [2])?;
    let mel = Tensor::randn_scaled(dev, [2, 16, cfg.n_mel], -5.0, 1.0)?;
    let mask = Tensor::ones(dev, [2, 16], tensa_core::DType::F32)?;
    let mut rng = StdRng::seed_from_u64(123);

    let params = model.parameters();
    let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 1e-4, 1e-2)]);
    opt.zero_grad();
    let (loss, cfm_v, prior_v) = model.joint_loss(&feat, &dom, &mel, &mask, 0.1, 0.5, &mut rng)?;
    loss.backward()?;

    let mut grads_ok = 0usize;
    for p in &params {
        if let Some(g) = p.var().grad() {
            let gv = g.to_vec_f32()?;
            if !gv.iter().all(|v| v.is_finite()) {
                return Err(AudioTrainError::InvalidArg(
                    "non-finite gradient in KokoroCfmModel smoke test".to_owned(),
                ));
            }
            grads_ok += 1;
        }
    }
    if grads_ok != params.len() {
        return Err(AudioTrainError::InvalidArg(format!(
            "missing gradients: {grads_ok}/{}",
            params.len()
        )));
    }
    let _ = clip_grad_norm(&params, 1.0).map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;
    opt.step()
        .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;

    // Export -> clean reload round-trip
    let tmp = std::env::temp_dir().join("kokoro_cfm_smoke_ckpt.safetensors");
    model.save_safetensors(&tmp)?;
    let reloaded = KokoroCfmModel::new(dev, cfg)?;
    reloaded.load_safetensors(dev, &tmp, true)?;
    let _ = fs::remove_file(&tmp);

    let f1 = feat.narrow(0, 0, 1)?.contiguous()?;
    let sampled = no_grad(|| reloaded.sample_mel(&f1, 0, 4, 1.4, 0.25, 42))?;
    let sv = sampled.data().to_vec_f32()?;
    if !sv.iter().all(|v| v.is_finite()) {
        return Err(AudioTrainError::InvalidArg(
            "non-finite sampled mel in smoke test".to_owned(),
        ));
    }
    tracing::info!(
        "[KOKORO-CFM SMOKE PASS] params={} grads={}/{} cfm={:.4} prior={:.4} out_shape={:?}",
        params.len(),
        grads_ok,
        params.len(),
        cfm_v,
        prior_v,
        sampled.dims()
    );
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
    let backend: Arc<DefaultAudioBackend> = default_audio_device()?;
    let dev = Device::new(Arc::clone(&backend))?;

    match cli.cmd {
        Cmd::VerifyFrontend {
            kokoro_ckpt,
            golden,
            voices,
            speaker,
            eval_manifest,
        } => {
            let frontend = KokoroFrontend::load(Arc::clone(&backend), &kokoro_ckpt)?;
            let (t_en_mae, f0_mae, n_mae) = frontend.verify_golden(&golden)?;
            tracing::info!(
                "[KOKORO FRONTEND GOLDEN PASS] t_en_mae={t_en_mae:.5e} f0_mae={f0_mae:.5e} \
                 n_mae={n_mae:.5e}"
            );
            if let (Some(vp), Some(em)) = (voices, eval_manifest) {
                let bank = VoicepackBank::load(&vp)?;
                let txt = fs::read_to_string(&em)?;
                let sents: Vec<EvalSentence> = serde_json::from_str(&txt)
                    .map_err(|e| AudioTrainError::InvalidArg(format!("eval manifest: {e}")))?;
                for spd in [1.0_f32, 1.08_f32] {
                    let (f0_med, n_mean, n_std) =
                        calibrate_kokoro_prosody(&frontend, &bank, &speaker, &sents, spd)?;
                    tracing::info!(
                        "[eval calibration speaker={speaker} speed={spd:.2}] f0_med={f0_med:.2}Hz \
                         n_mean={n_mean:.3} n_std={n_std:.3}"
                    );
                }
            }
        }
        Cmd::SmokeTest => {
            run_smoke_test(&dev)?;
        }
        Cmd::CacheFeatures {
            dataset,
            kokoro_ckpt,
            out,
        } => {
            let ds = KokoroCfmDataset::load_lance(&dataset)?;
            let frontend = KokoroFrontend::load(Arc::clone(&backend), &kokoro_ckpt)?;
            let cache = KokoroFeatureCache::build_and_save(&frontend, &ds, &out)?;
            tracing::info!(
                "[CACHE DONE] clips={} saved={}",
                cache.by_id.len(),
                out.display()
            );
        }
        Cmd::Train {
            dataset,
            feature_cache,
            kokoro_ckpt,
            voices,
            speaker,
            vocos24k_ckpt,
            out_dir,
            init_ckpt,
            utmos_ckpt,
            eval_manifest,
            steps,
            batch_size,
            crop_frames,
            lr,
            warmup_steps,
            min_lr_ratio,
            w_prior,
            prosody_drop,
            eval_speed,
            target_f0_hz,
            cfm_steps,
            cfm_cfg,
            cfm_temp,
            val_fraction,
            log_every,
            save_every,
            id_prefixes,
            seed,
        } => {
            fs::create_dir_all(&out_dir)?;
            let ds = KokoroCfmDataset::load_lance(&dataset)?;
            let cache = KokoroFeatureCache::load(&feature_cache)?;
            let (train_pool, val_indices) = ds.split_by_id(val_fraction, seed);
            let mut stats = ds.compute_prosody_stats(&train_pool);
            stats.target_f0_med_hz = target_f0_hz;

            let frontend = KokoroFrontend::load(Arc::clone(&backend), &kokoro_ckpt)?;
            let bank = VoicepackBank::load(&voices)?;
            let sents: Vec<EvalSentence> = match &eval_manifest {
                Some(p) => serde_json::from_str(&fs::read_to_string(p)?)
                    .map_err(|e| AudioTrainError::InvalidArg(format!("eval manifest: {e}")))?,
                None => Vec::new(),
            };
            if !sents.is_empty() {
                let (k_f0, k_nm, k_ns) =
                    calibrate_kokoro_prosody(&frontend, &bank, &speaker, &sents, eval_speed)?;
                stats.kokoro_f0_med_hz = k_f0;
                stats.kokoro_n_mean = k_nm;
                stats.kokoro_n_std = k_ns;
                tracing::info!(
                    "calibrated prosody stats: lf0={:.3}+/-{:.3} eng={:.3}+/-{:.3} \
                     kokoro_f0={:.1}Hz -> target={:.1}Hz kokoro_n={:.3}+/-{:.3}",
                    stats.lf0_mean,
                    stats.lf0_std,
                    stats.energy_mean,
                    stats.energy_std,
                    stats.kokoro_f0_med_hz,
                    stats.target_f0_med_hz,
                    stats.kokoro_n_mean,
                    stats.kokoro_n_std
                );
            }

            let prefixes: Vec<String> = id_prefixes
                .unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            let base_pool: Vec<usize> = if prefixes.is_empty() {
                train_pool
            } else {
                let m: Vec<usize> = train_pool
                    .into_iter()
                    .filter(|&i| prefixes.iter().any(|p| ds.clips[i].id.starts_with(p)))
                    .collect();
                if m.is_empty() {
                    return Err(AudioTrainError::InvalidArg(format!(
                        "no clips matched --id-prefixes {prefixes:?}"
                    )));
                }
                tracing::info!(
                    "filtered train_pool by {prefixes:?}: {} weighted rows",
                    m.len()
                );
                m
            };
            let min_wav = crop_frames.saturating_sub(1) * 256 + 1024;
            let active_pool: Vec<usize> = {
                let f: Vec<usize> = base_pool
                    .iter()
                    .copied()
                    .filter(|&i| {
                        ds.clips[i].wav_i16.len() >= min_wav
                            && cache.by_id.contains_key(&ds.clips[i].id)
                    })
                    .collect();
                if f.is_empty() { base_pool } else { f }
            };
            if active_pool.is_empty() {
                return Err(AudioTrainError::InvalidArg(
                    "empty active training pool".to_owned(),
                ));
            }

            let vocos = Vocos24k::load_auto(&dev, &vocos24k_ckpt)?;
            let utmos = match &utmos_ckpt {
                Some(p) => Some(Utmos22::load(Arc::clone(&backend), p)?),
                None => None,
            };

            let cfg = KokoroCfmConfig::default();
            let model = KokoroCfmModel::new(&dev, cfg.clone())?;
            if let Some(ref cp) = init_ckpt {
                model.load_safetensors(&dev, cp, true)?;
                tracing::info!("loaded initial KokoroCfmModel from {}", cp.display());
            }
            let params = model.parameters();
            let n_params: usize = params.iter().map(tensa_nn::Parameter::numel).sum();
            let mut ema_bufs: Vec<Tensor<DefaultAudioBackend>> = params
                .iter()
                .map(|p| p.data().contiguous())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut opt =
                AdamW::new(vec![ParamGroup::new(params.clone(), lr, 1e-2)]).with_betas(0.9, 0.999);

            tracing::info!(
                "[train] clips={} active_pool={} val={} trainable_params={} steps={} bs={} crop={}",
                ds.clips.len(),
                active_pool.len(),
                val_indices.len(),
                n_params,
                steps,
                batch_size,
                crop_frames
            );

            let log_path = out_dir.join("train_log.jsonl");
            let mut rng = StdRng::seed_from_u64(seed);
            let t0 = Instant::now();

            for step in 0..steps {
                let sc = lr_scale(step, steps, warmup_steps, min_lr_ratio);
                opt.set_lr(lr * sc);
                opt.zero_grad();

                let batch_idx: Vec<usize> = (0..batch_size)
                    .map(|_| active_pool[rng.random_range(0..active_pool.len())])
                    .collect();
                let batch = build_batch(
                    &dev,
                    &ds,
                    &cache,
                    &stats,
                    &batch_idx,
                    crop_frames,
                    prosody_drop,
                    &mut rng,
                )?;
                let target_mel = vocos.extract_mel(&batch.wav)?;
                let (loss, cfm_v, prior_v) = model.joint_loss(
                    &batch.feat,
                    &batch.domain_ids,
                    &target_mel,
                    &batch.f_mask,
                    0.10,
                    w_prior,
                    &mut rng,
                )?;
                loss.backward()?;
                let _ = clip_grad_norm(&params, 1.0)
                    .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;
                opt.step()
                    .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?;

                let ema_decay = (1.0_f32 - 1.0_f32 / (step as f32 + 20.0)).min(0.995);
                ema_update(&mut ema_bufs, &params, ema_decay)?;

                if (step + 1) % log_every == 0 || step == 0 || step + 1 == steps {
                    let elapsed = t0.elapsed().as_secs_f32();
                    let ms = elapsed * 1000.0 / (step + 1) as f32;
                    let line = format!(
                        "{{\"step\":{},\"cfm\":{:.4},\"prior\":{:.4},\"lr\":{:.6e},\"ms_step\":{:.\
                         1},\"elapsed_s\":{:.1}}}",
                        step + 1,
                        cfm_v,
                        prior_v,
                        lr * sc,
                        ms,
                        elapsed
                    );
                    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path)
                    {
                        let _ = writeln!(f, "{line}");
                    }
                    tracing::info!(
                        "[step {:5}] cfm={:.4} prior={:.4} lr={:.2e} ({:.1} ms/step)",
                        step + 1,
                        cfm_v,
                        prior_v,
                        lr * sc,
                        ms
                    );
                }

                if (step + 1) % save_every == 0 || step + 1 == steps {
                    let ckpt_dir = out_dir.join("checkpoints");
                    fs::create_dir_all(&ckpt_dir)?;
                    model.save_safetensors(
                        ckpt_dir.join(format!("step{}_raw.safetensors", step + 1)),
                    )?;
                    let raw_backup: Vec<_> = params.iter().map(tensa_nn::Parameter::data).collect();
                    for (p, ema) in params.iter().zip(ema_bufs.iter()) {
                        p.set_data(ema.clone());
                    }
                    model.save_safetensors(
                        ckpt_dir.join(format!("step{}_ema.safetensors", step + 1)),
                    )?;
                    model.save_safetensors(ckpt_dir.join("latest_ema.safetensors"))?;
                    let meta = CheckpointMeta {
                        step: step + 1,
                        cfg: cfg.clone(),
                        prosody_stats: stats.clone(),
                    };
                    fs::write(
                        ckpt_dir.join("meta.json"),
                        serde_json::to_string_pretty(&meta)
                            .map_err(|e| AudioTrainError::InvalidArg(e.to_string()))?,
                    )?;

                    if !sents.is_empty() {
                        let eval_dir = out_dir.join(format!("eval_step{}", step + 1));
                        render_and_audit(
                            &dev,
                            &frontend,
                            &bank,
                            &speaker,
                            &model,
                            &vocos,
                            &stats,
                            &sents,
                            &eval_dir,
                            utmos.as_ref(),
                            0,
                            eval_speed,
                            1.0,
                            cfm_steps,
                            cfm_cfg,
                            cfm_temp,
                        )?;
                    }
                    for (p, raw) in params.iter().zip(raw_backup) {
                        p.set_data(raw);
                    }
                }
            }
        }
        Cmd::Eval {
            ckpt,
            meta,
            kokoro_ckpt,
            voices,
            speaker,
            vocos24k_ckpt,
            eval_manifest,
            out_dir,
            utmos_ckpt,
            domain_id,
            speed,
            f0_scale,
            target_f0_hz,
            cfm_steps,
            cfm_cfg,
            cfm_temp,
        } => {
            let meta_data: CheckpointMeta = serde_json::from_str(&fs::read_to_string(&meta)?)
                .map_err(|e| AudioTrainError::InvalidArg(format!("meta json: {e}")))?;
            let mut stats = meta_data.prosody_stats;
            if let Some(tf0) = target_f0_hz {
                stats.target_f0_med_hz = tf0;
            }
            let frontend = KokoroFrontend::load(Arc::clone(&backend), &kokoro_ckpt)?;
            let bank = VoicepackBank::load(&voices)?;
            let sents: Vec<EvalSentence> =
                serde_json::from_str(&fs::read_to_string(&eval_manifest)?)
                    .map_err(|e| AudioTrainError::InvalidArg(format!("eval manifest: {e}")))?;
            let (k_f0, k_nm, k_ns) =
                calibrate_kokoro_prosody(&frontend, &bank, &speaker, &sents, speed)?;
            stats.kokoro_f0_med_hz = k_f0;
            stats.kokoro_n_mean = k_nm;
            stats.kokoro_n_std = k_ns;

            let vocos = Vocos24k::load_auto(&dev, &vocos24k_ckpt)?;
            let utmos = match &utmos_ckpt {
                Some(p) => Some(Utmos22::load(Arc::clone(&backend), p)?),
                None => None,
            };
            let model = KokoroCfmModel::new(&dev, meta_data.cfg)?;
            model.load_safetensors(&dev, &ckpt, true)?;
            render_and_audit(
                &dev,
                &frontend,
                &bank,
                &speaker,
                &model,
                &vocos,
                &stats,
                &sents,
                &out_dir,
                utmos.as_ref(),
                domain_id,
                speed,
                f0_scale,
                cfm_steps,
                cfm_cfg,
                cfm_temp,
            )?;
        }
    }
    Ok(())
}
