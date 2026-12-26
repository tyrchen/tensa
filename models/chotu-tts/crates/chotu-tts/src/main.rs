//! CLI entrypoint for pure-Rust `tensa` Chotu-TTS dataset packing, Gate-3 smoke tests, 4-stage
//! Metal/CUDA training, and evaluation.
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::disallowed_methods)]

use std::{path::PathBuf, sync::Arc};

use clap::{Parser, Subcommand};
use tensa_autograd::Variable;
use tensa_chotu_tts::{
    CfmMelNet, ChotuDataset, ChotuV03Predictor, ChotuV03Vocoder, PredictorConfig, VocoderConfig,
    Vocos24k,
    data::{ChotuClip, build_batch},
    eval::{
        eval_e2e_manifest, eval_e2e_manifest_cfm, eval_e2e_manifest_vocos24k, eval_oracle,
        eval_oracle_vocos24k, maybe_load_utmos,
    },
    losses::{GpuVocoderLossEngine, predictor_loss},
    pack_manifest_to_lance,
    train::{StageRunArgs, run_stage},
    vocos24k::{VOCOS_NMELS, verify_vocos_golden},
};
use tensa_nn::{Module, init};
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend};

#[derive(Debug, Parser)]
#[command(name = "chotu-tts", about = "Pure-Rust tensa Chotu-TTS v0.3/Pro trainer & evaluator")]
struct Cli {
    /// Target compute backend (`auto`, `metal`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto", global = true)]
    device: String,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Pack a JSONL manifest of uncompressed `.npz` features + 24 kHz WAVs into a Lance dataset.
    Pack {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        out: String,
    },
    /// Run Gate-3 local smoke test: forward + backward + GPU disc/spec grad + safetensors round-trip.
    Smoke,
    /// Verify pure-Rust GPU Vocos24k Mel extraction and iSTFT synthesis against PyTorch golden.safetensors.
    VerifyVocos {
        #[arg(long)]
        vocos_ckpt: PathBuf,
        #[arg(long)]
        golden: PathBuf,
    },
    /// Train Stage 0 (vocoder oracle), Stage 1 (duration), Stage 2 (decoder), or Stage 3 (joint E2E).
    Train {
        #[arg(long)]
        stage: u8,
        #[arg(long)]
        dataset: String,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        pred_cfg: Option<PathBuf>,
        #[arg(long)]
        voc_cfg: Option<PathBuf>,
        #[arg(long)]
        init_predictor: Option<PathBuf>,
        #[arg(long)]
        init_vocoder: Option<PathBuf>,
        #[arg(long)]
        vocos24k_ckpt: Option<PathBuf>,
        #[arg(long)]
        init_cfm: Option<PathBuf>,
        #[arg(long, default_value_t = 12)]
        cfm_steps: usize,
        #[arg(long, default_value_t = 1.5)]
        cfm_cfg: f32,
        #[arg(long, default_value_t = 0.667)]
        cfm_temp: f32,
        #[arg(long)]
        wespeaker_ckpt: Option<PathBuf>,
        #[arg(long)]
        utmos_ckpt: Option<PathBuf>,
        #[arg(long)]
        eval_manifest: Option<PathBuf>,
        #[arg(long, default_value_t = 3000)]
        steps: usize,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 96)]
        crop_frames: usize,
        #[arg(long, default_value_t = 2e-4)]
        lr_g: f32,
        #[arg(long, default_value_t = 0.3)]
        lr_voc_mult: f32,
        #[arg(long, default_value_t = 2e-4)]
        lr_d: f32,
        #[arg(long, default_value_t = 200)]
        warmup_steps: usize,
        #[arg(long, default_value_t = 0.1)]
        min_lr_ratio: f32,
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        #[arg(long, default_value_t = 15.0)]
        w_spec: f32,
        #[arg(long, default_value_t = 1.0)]
        w_adv: f32,
        #[arg(long, default_value_t = 2.0)]
        w_fm: f32,
        #[arg(long, default_value_t = 1.0)]
        w_pred: f32,
        #[arg(long, default_value_t = 2.5)]
        w_wss: f32,
        #[arg(long, default_value_t = 2)]
        wss_every: usize,
        #[arg(long, default_value_t = 0)]
        disc_start_step: usize,
        #[arg(long, default_value_t = 0.05)]
        val_fraction: f32,
        #[arg(long, default_value_t = 25)]
        log_every: usize,
        #[arg(long, default_value_t = 1000)]
        save_every: usize,
        #[arg(long)]
        id_prefixes: Option<String>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Evaluate oracle vocoder or end-to-end TTS synthesis + built-in UTMOS/Spike/F0 audit.
    Eval {
        #[arg(long, default_value = "e2e")]
        mode: String,
        #[arg(long)]
        pred_ckpt: PathBuf,
        #[arg(long)]
        voc_ckpt: Option<PathBuf>,
        #[arg(long)]
        vocos24k_ckpt: Option<PathBuf>,
        #[arg(long)]
        cfm_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 12)]
        cfm_steps: usize,
        #[arg(long, default_value_t = 1.5)]
        cfm_cfg: f32,
        #[arg(long, default_value_t = 0.667)]
        cfm_temp: f32,
        #[arg(long)]
        pred_cfg: Option<PathBuf>,
        #[arg(long)]
        voc_cfg: Option<PathBuf>,
        #[arg(long)]
        dataset: Option<String>,
        #[arg(long)]
        eval_manifest: Option<PathBuf>,
        #[arg(long)]
        utmos_ckpt: Option<PathBuf>,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 12)]
        max_clips: usize,
    },
}

fn run_smoke_on<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> anyhow::Result<()> {
    let pred_cfg = PredictorConfig {
        vocab_size: 32,
        pad_id: 31,
        num_speakers: 1,
        voice_dim: 64,
        enc_dim: 32,
        enc_heads: 4,
        enc_loops: 2,
        dec_dim: 48,
        dec_heads: 4,
        dec_loops: 2,
        film_hidden: 16,
        n_mcep: 48,
        n_bap: 5,
        n_latent: 16,
        ..PredictorConfig::default()
    };
    let voc_cfg = VocoderConfig {
        dim: 48,
        mid_dim: 96,
        head_mid: 32,
        spk_dim: 32,
        film_hidden: 16,
        latent_dim: 16,
        noise_frames: 32,
        dilations: vec![1, 2],
        ..VocoderConfig::default()
    };

    let pred = ChotuV03Predictor::new(dev, pred_cfg.clone())?;
    let voc = ChotuV03Vocoder::new(dev, voc_cfg.clone())?;

    // Synthetic 2-clip dataset
    let make_clip = |id: &str| ChotuClip {
        id: id.to_owned(),
        text: String::new(),
        weight: 1,
        spk_id: 0,
        ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
        durs: vec![4; 8],
        frames: 32,
        mcep: vec![-2.0; 32 * 48],
        bap: vec![0.2; 32 * 5],
        log_f0: vec![4.9; 32],
        voicing: vec![1.0; 32],
        energy: vec![0.1; 32],
        wav_i16: (0..32 * 300)
            .map(|i| ((i as f32 * 0.03).sin() * 8000.0) as i16)
            .collect(),
    };
    let ds = ChotuDataset {
        n_mcep: 48,
        n_bap: 5,
        clips: vec![make_clip("c0"), make_clip("c1")],
    };
    let mut rng = rand::SeedableRng::seed_from_u64(0);
    let batch = build_batch(dev, &ds, &[0, 1], 16, 31, true, &mut rng)?;
    let wav_gt = batch.wav.as_ref().ok_or_else(|| anyhow::anyhow!("no wav"))?;

    let mut engine = GpuVocoderLossEngine::new(dev, 16, 16, 0)?;
    let gen_params: Vec<_> = pred
        .parameters()
        .into_iter()
        .chain(voc.parameters())
        .collect();
    let mut opt = AdamW::new(vec![ParamGroup::new(gen_params.clone(), 1e-3, 0.01)]);

    let out = pred.forward_batch(&batch)?;
    let (p_loss, p_parts) = predictor_loss(&out, &batch, &pred.mcep_std_tensor(), 0.0, true)?;
    let wav_fake = voc.forward(
        &out.lf0,
        &out.voi,
        &out.mcep,
        &out.bap,
        &out.latent,
        &out.energy,
        &out.dec_spk,
    )?;
    let (d_wav, sc) = engine.step_and_grad(wav_gt, wav_fake.data(), 1e-4, 15.0, 1.0, 2.0, true, true)?;
    anyhow::ensure!(sc.spec_loss.is_finite() && sc.d_loss.is_finite(), "non-finite GPU loss");

    wav_fake.backward_with_grad(d_wav)?;
    p_loss.backward()?;
    let grad_count = gen_params.iter().filter(|p| p.grad().is_some()).count();
    anyhow::ensure!(
        grad_count == gen_params.len(),
        "missing grads: {grad_count}/{}",
        gen_params.len()
    );
    let norm = clip_grad_norm(&gen_params, 1.0)?;
    anyhow::ensure!(norm.is_finite() && norm > 0.0, "invalid grad norm {norm}");
    opt.step()?;

    // Verify safetensors export -> strict reload round-trip
    let tmp = std::env::temp_dir().join("chotu_tts_smoke_rt");
    std::fs::create_dir_all(&tmp)?;
    let p_path = tmp.join("pred.safetensors");
    let v_path = tmp.join("voc.safetensors");
    pred.save_safetensors(&p_path)?;
    voc.save_safetensors(&v_path)?;
    let pred2 = ChotuV03Predictor::new(dev, pred_cfg.clone())?;
    let voc2 = ChotuV03Vocoder::new(dev, voc_cfg)?;
    pred2.load_safetensors(dev, &p_path, true)?;
    voc2.load_safetensors(dev, &v_path, true)?;
    let _ = std::fs::remove_dir_all(&tmp);

    // Also verify single-utterance inference
    let (durs, inf_wav_len) = tensa_autograd::no_grad(|| -> anyhow::Result<(Vec<u32>, usize)> {
        let (durs, inf_out) = pred2.infer_single(dev, &[1, 2, 3, 4], 0)?;
        let inf_wav = voc2.forward(
            &inf_out.lf0,
            &inf_out.voi,
            &inf_out.mcep,
            &inf_out.bap,
            &inf_out.latent,
            &inf_out.energy,
            &inf_out.dec_spk,
        )?;
        Ok((durs, inf_wav.dims()[1]))
    })?;
    let _ = Variable::constant(init::zeros(dev, [1])?);
    println!(
        "[SMOKE PASS] pred_loss={:.4} spec={:.4} d={:.4} adv={:.4} fm={:.4} grad_norm={:.4} grads={}/{} inf_durs={:?} inf_wav_len={}",
        p_parts.total,
        sc.spec_loss,
        sc.d_loss,
        sc.adv_loss,
        sc.fm_loss,
        norm,
        grad_count,
        gen_params.len(),
        durs,
        inf_wav_len
    );

    // Also smoke-test FastSpeech2 Variance Adaptor + untied bidirectional Mel decoder + PostNet
    let fs2_cfg = PredictorConfig {
        n_mel: 100,
        mel_dec_layers: 2,
        postnet_dim: 32,
        ..pred_cfg
    };
    let fs2 = ChotuV03Predictor::new(dev, fs2_cfg)?;
    let fs2_out = fs2.forward_batch_with_prosody(&batch, true)?;
    let mel = fs2_out.mel100.as_ref().ok_or_else(|| anyhow::anyhow!("missing mel100"))?;
    let coarse = fs2_out
        .mel100_coarse
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing mel100_coarse"))?;
    let (fs2_pl, _) = predictor_loss(&fs2_out, &batch, &fs2.mcep_std_tensor(), 0.0, false)?;
    let fs2_loss = fs2_pl
        .add(&mel.square()?.mean_all()?)?
        .add(&coarse.square()?.mean_all()?)?;
    fs2_loss.backward()?;
    let fs2_params = fs2.parameters();
    let fs2_gc = fs2_params.iter().filter(|p| p.grad().is_some()).count();
    anyhow::ensure!(
        fs2_gc == fs2_params.len(),
        "FS2 missing grads: {fs2_gc}/{}",
        fs2_params.len()
    );
    println!("[FS2 SMOKE PASS] grads={fs2_gc}/{} mel_dims={:?}", fs2_params.len(), mel.dims());

    // Also smoke-test OT-CFM Mel Decoder forward + backward + 2-step CFG Euler sampling
    let h_mel = fs2_out
        .h_mel
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing h_mel"))?;
    let cfm = CfmMelNet::new(dev, fs2.cfg.dec_dim, fs2.cfg.dec_spk_dim())?;
    let cfm_loss = cfm.cfm_loss(
        mel.data(),
        mel.data(),
        h_mel.data(),
        fs2_out.dec_spk.data(),
        &batch.f_mask,
        0.1,
        &mut rng,
    )?;
    cfm_loss.backward()?;
    let cfm_params = cfm.parameters();
    let cfm_gc = cfm_params.iter().filter(|p| p.grad().is_some()).count();
    anyhow::ensure!(
        cfm_gc == cfm_params.len(),
        "CFM missing grads: {cfm_gc}/{}",
        cfm_params.len()
    );
    let sampled = tensa_autograd::no_grad(|| {
        cfm.sample_mel(
            mel.data(),
            h_mel.data(),
            fs2_out.dec_spk.data(),
            2,
            1.5,
            0.667,
            42,
        )
    })?;
    println!(
        "[CFM SMOKE PASS] grads={cfm_gc}/{} sampled_dims={:?}",
        cfm_params.len(),
        sampled.dims()
    );
    Ok(())
}

fn dispatch_on<B: PrimBackend + TrainBackend>(dev: &Device<B>, cmd: Cmd) -> anyhow::Result<()> {
    match cmd {
        Cmd::Pack { manifest, out } => {
            let t0 = std::time::Instant::now();
            let (ds, ver) = pack_manifest_to_lance(&manifest, &out)?;
            let total_w: u64 = ds.clips.iter().map(|c| u64::from(c.weight)).sum();
            println!(
                "[PACK LANCE DONE] unique_clips={} weighted_rows={} version={} out={} elapsed={:.2}s",
                ds.clips.len(),
                total_w,
                ver,
                out,
                t0.elapsed().as_secs_f32()
            );
            Ok(())
        }
        Cmd::Smoke => run_smoke_on(dev),
        Cmd::VerifyVocos { vocos_ckpt, golden } => {
            let (mel_diff, wav_diff) = verify_vocos_golden(dev, &vocos_ckpt, &golden)?;
            println!(
                "[VOCOS24K GOLDEN PASS] mel_max_diff={mel_diff:.6e} wav_max_diff={wav_diff:.6e}"
            );
            Ok(())
        }
        Cmd::Train {
            stage,
            dataset,
            out_dir,
            pred_cfg,
            voc_cfg,
            init_predictor,
            init_vocoder,
            vocos24k_ckpt,
            init_cfm,
            cfm_steps,
            cfm_cfg,
            cfm_temp,
            wespeaker_ckpt,
            utmos_ckpt,
            eval_manifest,
            steps,
            batch_size,
            crop_frames,
            lr_g,
            lr_voc_mult,
            lr_d,
            warmup_steps,
            min_lr_ratio,
            weight_decay,
            w_spec,
            w_adv,
            w_fm,
            w_pred,
            w_wss,
            wss_every,
            disc_start_step,
            val_fraction,
            log_every,
            save_every,
            id_prefixes,
            seed,
        } => {
            let p_cfg = match pred_cfg {
                Some(p) => PredictorConfig::from_json_file(&p)?,
                None => PredictorConfig::default(),
            };
            let v_cfg = match voc_cfg {
                Some(p) => VocoderConfig::from_json_file(&p)?,
                None => VocoderConfig::default(),
            };
            let prefixes: Vec<String> = id_prefixes
                .map(|s| {
                    s.split(',')
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            run_stage(
                dev,
                &StageRunArgs {
                    stage,
                    dataset,
                    out_dir,
                    pred_cfg: p_cfg,
                    voc_cfg: v_cfg,
                    init_predictor,
                    init_vocoder,
                    vocos24k_ckpt,
                    init_cfm,
                    cfm_steps,
                    cfm_cfg,
                    cfm_temp,
                    wespeaker_ckpt,
                    utmos_ckpt,
                    eval_manifest,
                    steps,
                    batch_size,
                    crop_frames,
                    lr_g,
                    lr_voc_mult,
                    lr_d,
                    warmup_steps,
                    min_lr_ratio,
                    weight_decay,
                    w_spec,
                    w_adv,
                    w_fm,
                    w_pred,
                    w_wss,
                    wss_every,
                    disc_start_step,
                    val_fraction,
                    log_every,
                    save_every,
                    id_prefixes: prefixes,
                    seed,
                },
            )?;
            Ok(())
        }
        Cmd::Eval {
            mode,
            pred_ckpt,
            voc_ckpt,
            vocos24k_ckpt,
            cfm_ckpt,
            cfm_steps,
            cfm_cfg,
            cfm_temp,
            pred_cfg,
            voc_cfg,
            dataset,
            eval_manifest,
            utmos_ckpt,
            out_dir,
            max_clips,
        } => {
            let mut p_cfg = match pred_cfg {
                Some(p) => PredictorConfig::from_json_file(&p)?,
                None => PredictorConfig::default(),
            };
            let utmos = maybe_load_utmos(dev, utmos_ckpt.as_deref())?;
            let sum = if let Some(ref v24_path) = vocos24k_ckpt {
                if p_cfg.n_mel == 0 {
                    p_cfg.n_mel = VOCOS_NMELS;
                }
                if p_cfg.mel_dec_layers == 0 {
                    p_cfg.mel_dec_layers = 4;
                }
                if p_cfg.postnet_dim == 0 {
                    p_cfg.postnet_dim = 256;
                }
                let v24 = Vocos24k::load_auto(dev, v24_path)?;
                if mode == "oracle" {
                    let ds_uri = dataset
                        .ok_or_else(|| anyhow::anyhow!("--dataset required for oracle eval"))?;
                    let ds = ChotuDataset::load_lance(&ds_uri)?;
                    let (_tr, val) = ds.split_by_id(0.05, 42);
                    eval_oracle_vocos24k(dev, &v24, &ds, &val, max_clips, &out_dir, utmos.as_ref())?
                } else {
                    let pred = ChotuV03Predictor::new(dev, p_cfg)?;
                    pred.load_safetensors(dev, &pred_ckpt, true)?;
                    let em = eval_manifest
                        .ok_or_else(|| anyhow::anyhow!("--eval-manifest required for e2e eval"))?;
                    if let Some(ref cp) = cfm_ckpt {
                        let cfm = CfmMelNet::new(dev, pred.cfg.dec_dim, pred.cfg.dec_spk_dim())?;
                        cfm.load_safetensors(dev, cp, true)?;
                        eval_e2e_manifest_cfm(
                            dev,
                            &pred,
                            &cfm,
                            &v24,
                            &em,
                            &out_dir,
                            utmos.as_ref(),
                            cfm_steps,
                            cfm_cfg,
                            cfm_temp,
                        )?
                    } else {
                        eval_e2e_manifest_vocos24k(dev, &pred, &v24, &em, &out_dir, utmos.as_ref())?
                    }
                }
            } else {
                let v_cfg = match voc_cfg {
                    Some(p) => VocoderConfig::from_json_file(&p)?,
                    None => VocoderConfig::default(),
                };
                let pred = ChotuV03Predictor::new(dev, p_cfg)?;
                let voc = ChotuV03Vocoder::new(dev, v_cfg)?;
                pred.load_safetensors(dev, &pred_ckpt, true)?;
                let vc = voc_ckpt
                    .ok_or_else(|| anyhow::anyhow!("--voc-ckpt or --vocos24k-ckpt required"))?;
                voc.load_safetensors(dev, &vc, true)?;
                if mode == "oracle" {
                    let ds_uri = dataset
                        .ok_or_else(|| anyhow::anyhow!("--dataset required for oracle eval"))?;
                    let ds = ChotuDataset::load_lance(&ds_uri)?;
                    let (_tr, val) = ds.split_by_id(0.05, 42);
                    eval_oracle(dev, &pred, &voc, &ds, &val, max_clips, &out_dir, utmos.as_ref())?
                } else {
                    let em = eval_manifest
                        .ok_or_else(|| anyhow::anyhow!("--eval-manifest required for e2e eval"))?;
                    eval_e2e_manifest(dev, &pred, &voc, &em, &out_dir, utmos.as_ref())?
                }
            };
            println!("{}", serde_json::to_string_pretty(&sum)?);
            Ok(())
        }
    }
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let cli = Cli::parse();

    if let Cmd::Pack { manifest, out } = &cli.cmd {
        let t0 = std::time::Instant::now();
        let (ds, ver) = pack_manifest_to_lance(manifest, out)?;
        let total_w: u64 = ds.clips.iter().map(|c| u64::from(c.weight)).sum();
        println!(
            "[PACK LANCE DONE] unique_clips={} weighted_rows={} version={} out={} elapsed={:.2}s",
            ds.clips.len(),
            total_w,
            ver,
            out,
            t0.elapsed().as_secs_f32()
        );
        return Ok(());
    }

    #[cfg(feature = "cuda")]
    if cli.device == "auto" || cli.device == "cuda" {
        let ctx = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
        let dev = Device::new(ctx)?;
        return dispatch_on(&dev, cli.cmd);
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    if cli.device == "auto" || cli.device == "metal" {
        let ctx = Arc::new(tensa_metal::MetalContext::new()?);
        let dev = Device::new(ctx)?;
        return dispatch_on(&dev, cli.cmd);
    }

    anyhow::bail!(
        "unsupported device '{}' for current build features (enable --features cuda on Linux/NVIDIA or run on macOS Metal)",
        cli.device
    );
}
