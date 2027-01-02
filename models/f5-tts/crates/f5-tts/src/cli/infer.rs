//! GPU smoke test, per-stage profiler, and zero-shot / LoRA inference subcommand.

use std::{fs, time::Instant};

use rand::{SeedableRng, rngs::StdRng};
use tensa_audio_train::{Result, VOCOS_NMELS, default_audio_device, verify, write_wav_24k};
use tensa_f5_tts::{
    F5Config, F5DiT, LoraConfig, SampleOptions, TARGET_SR, synthesize_f5_clip_with_options,
};
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, Tensor};
use tracing::info;

use super::{
    InferArgs, ensure, invalid_arg,
    io::{AudioRuntime, load_prompts, mean_and_min, safe_eval_wav_path},
    validate_infer_args,
};

pub(crate) fn run_smoke_test(bench_seq: Option<usize>) -> Result<()> {
    let dev = Device::new(default_audio_device()?)?;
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
    let loss = model.cfm_infill_loss(
        &target,
        &[vec![1, 2, 3, 4, 5, 6], vec![2, 4, 6, 8]],
        &[32, 24],
        &mut rng,
    )?;
    let loss_val = loss.data().item_f32()?;
    ensure(
        loss_val.is_finite(),
        format!("non-finite smoke loss: {loss_val}"),
    )?;
    loss.backward()?;

    let mut nonzero_lora = 0usize;
    for p in &trainable {
        let g = p
            .grad()
            .ok_or_else(|| invalid_arg("missing gradient on trainable LoRA parameter"))?;
        let norm_sq = g.square()?.sum_all()?.item_f32()?;
        ensure(norm_sq.is_finite(), "non-finite gradient on LoRA parameter")?;
        nonzero_lora += usize::from(norm_sq > 0.0);
    }
    ensure(nonzero_lora > 0, "all LoRA gradients are zero")?;

    let mut opt = AdamW::new(vec![ParamGroup::new(trainable.clone(), 1e-3, 0.01)]);
    let gnorm = clip_grad_norm(&trainable, 1.0).map_err(|e| invalid_arg(e.to_string()))?;
    opt.step().map_err(|e| invalid_arg(e.to_string()))?;
    opt.zero_grad();

    let lora_path = std::env::temp_dir().join("tensa_f5_smoke_lora.safetensors");
    model.save_lora(&lora_path)?;
    let mut model2 = F5DiT::new(&dev, cfg, lora_cfg)?;
    model2.load_lora(&dev, &lora_path)?;
    let _ = fs::remove_file(&lora_path);

    let ref_mel = Tensor::rand_range(&dev, [1, 16, VOCOS_NMELS], -6.0, 0.0)?;
    let unmerged_v = model2
        .sample_mel(&ref_mel, &[1, 2, 3, 4], 32, 4, 2.0, -1.0, 42)?
        .data()
        .to_vec_f32()?;
    model2.prepare_for_inference(false)?;
    let gen_mel = model2.sample_mel(&ref_mel, &[1, 2, 3, 4], 32, 4, 2.0, -1.0, 42)?;
    let mel_vals = gen_mel.data().to_vec_f32()?;
    ensure(
        mel_vals.iter().all(|v| v.is_finite()),
        "non-finite mel values from sample_mel",
    )?;
    let max_merge_diff = unmerged_v
        .iter()
        .zip(&mel_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    ensure(
        max_merge_diff <= 5e-3,
        format!("fused inference merge drift too high: {max_merge_diff}"),
    )?;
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
            let mut acc = [0.0_f32; 7];
            for _ in 0..3 {
                let (c1, a1, q1, r1, s1, o1, m1) = full.profile_one_step(&dev, seq_len)?;
                for (dst, v) in acc.iter_mut().zip([c1, a1, q1, r1, s1, o1, m1]) {
                    *dst += v / 3.0;
                }
            }
            let tot: f32 = acc.iter().sum();
            info!(
                mode = label,
                seq_len,
                total_ms = format_args!("{tot:.1}"),
                conv_pos_ms = format_args!("{:.1}", acc[0]),
                adaln_ln_ms = format_args!("{:.1}", acc[1]),
                qkv_ms = format_args!("{:.1}", acc[2]),
                rope_ms = format_args!("{:.1}", acc[3]),
                sdpa_ms = format_args!("{:.1}", acc[4]),
                out_ms = format_args!("{:.1}", acc[5]),
                mlp_ms = format_args!("{:.1}", acc[6]),
                "F5-TTS v1 Base (335M, B=2) per-step stage profile"
            );
        }
    }
    Ok(())
}

pub(crate) fn run_infer(args: InferArgs) -> Result<()> {
    let prompts = load_prompts(args.text.clone(), args.eval_json.as_deref())?;
    validate_infer_args(&args)?;
    fs::create_dir_all(&args.out_dir)?;

    let t0 = Instant::now();
    let rt = AudioRuntime::load(&args.paths, args.utmos.as_deref())?;
    let lora_cfg = if args.lora.is_some() {
        LoraConfig {
            rank: args.lora_rank,
            alpha: args.lora_alpha,
        }
    } else {
        LoraConfig::default()
    };
    info!(
        model = %args.paths.model.display(),
        vocab_size = rt.tok.vocab_size(),
        steps = args.steps,
        epss = args.epss,
        "Loading F5-TTS v1 Base + Vocos24k"
    );
    let mut model = rt.load_f5(
        &args.paths.model,
        lora_cfg,
        args.lora.as_deref(),
        "Loaded LoRA adapter",
    )?;
    let use_bf16 = !args.fp32;
    model.prepare_for_inference(use_bf16)?;
    info!(
        bf16_weights = use_bf16,
        "Folded LoRA + fused 3-in-1 QKV weights for zero-overhead inference"
    );

    let encoded_ref = rt.encode_ref(&args.ref_wav, &args.ref_text)?;
    info!(
        load_s = format_args!("{:.2}", t0.elapsed().as_secs_f32()),
        ref_sec = format_args!("{:.2}", encoded_ref.duration_s),
        ref_frames = encoded_ref.mel.dims()[1],
        orig_rms = format_args!("{:.4}", encoded_ref.orig_rms),
        "Reference prompt encoded"
    );

    let (mut utmos_scores, mut spikes, mut iqrs) = (Vec::new(), Vec::new(), Vec::new());
    let (mut total_gen_s, mut total_wall_s) = (0.0_f32, 0.0_f32);
    let sample_opts = SampleOptions {
        use_epss: args.epss,
        cfg_skip_tail: args.cfg_skip_tail,
        tea_cache_thresh: args.tea_cache_thresh,
    };

    for (idx, p) in prompts.iter().enumerate() {
        let ct = Instant::now();
        let (wav, gen_frames, prof, vocos_ms) = synthesize_f5_clip_with_options(
            &rt.dev,
            &model,
            &rt.vocos,
            &rt.tok,
            &encoded_ref.mel,
            &encoded_ref.text,
            &p.text,
            args.steps,
            args.cfg,
            args.sway,
            args.speed,
            sample_opts,
            args.seed + idx as u64,
        )?;
        let wall_s = ct.elapsed().as_secs_f32();
        let gen_s = wav.len() as f32 / TARGET_SR as f32;
        total_gen_s += gen_s;
        total_wall_s += wall_s;
        write_wav_24k(&safe_eval_wav_path(&args.out_dir, &p.id)?, &wav)?;

        let spec = verify::spectral_audit(&wav, TARGET_SR);
        let w16 = verify::resample_to_16k(&wav, TARGET_SR)?;
        let pros = verify::prosody_audit_16k(&w16, Some(p.text.chars().count()));
        let u = rt.score_utmos_16k(&w16)?;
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
        let (mean_u, min_u) = mean_and_min(&utmos_scores);
        let (mean_sp, _) = mean_and_min(&spikes);
        let (mean_iqr, _) = mean_and_min(&iqrs);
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
