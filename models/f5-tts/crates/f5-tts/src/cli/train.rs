//! Shared Lance dataset caching, EMA tracking, and LoRA training / distillation engine.

use std::{f32::consts::PI, fs, path::Path, time::Instant};

use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use tensa_audio_train::{
    DefaultAudioBackend, Result, VOCOS_HOP, VOCOS_NMELS, verify, write_wav_24k,
};
use tensa_data::{Dataset, LanceAudioDataset};
use tensa_f5_tts::{
    F5DiT, LoraConfig, MEL_LOG_FLOOR, TARGET_SR, linear_resample, normalize_rms_24k,
    synthesize_f5_clip, vocos_mel_f5,
};
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::Tensor;
use tracing::info;

use super::{
    CommonTrainArgs, DistillLoraArgs, TrainLoraArgs, ensure, invalid_arg,
    io::{AudioRuntime, EvalPrompt, load_prompts, mean_and_min, safe_eval_wav_path},
    validate_train_args,
};

struct CachedItem {
    mel: Vec<f32>, // [T * 100]
    frames: usize,
    text_ids: Vec<i32>,
}

struct TrainSpec<'a> {
    common: &'a CommonTrainArgs,
    max_sec: f32,
    steps: usize,
    warmup: usize,
    eval_every: usize,
    ckpt_prefix: &'static str,
    step_label: &'static str,
    eval_label: &'static str,
    eval_steps: usize,
    use_epss: bool,
    eval_cfg: f32,
    sway: f32,
    log_preview: bool,
    empty_err: &'static str,
}

enum TrainObjective {
    Cfm,
    Distill {
        teacher: Box<F5DiT<DefaultAudioBackend>>,
        student_steps: usize,
        teacher_substeps: usize,
        teacher_cfg: f32,
        sway: f32,
        use_epss: bool,
    },
}

fn cosine_lr(step: usize, total: usize, warmup: usize, peak: f32) -> f32 {
    if step < warmup {
        peak * ((step + 1) as f32 / warmup.max(1) as f32)
    } else {
        let p =
            ((step - warmup) as f32 / (total.saturating_sub(warmup).max(1)) as f32).clamp(0.0, 1.0);
        peak * (0.05 + 0.95 * 0.5 * (1.0 + (PI * p).cos()))
    }
}

fn load_cached_lance_items(rt: &AudioRuntime, spec: &TrainSpec<'_>) -> Result<Vec<CachedItem>> {
    let c = spec.common;
    let ds = LanceAudioDataset::open(c.lance.to_string_lossy().as_ref())
        .map_err(|e| invalid_arg(format!("open Lance {}: {e}", c.lance.display())))?;
    let prefixes: Vec<&str> = c
        .id_prefixes
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let min_frames = ((c.min_sec * TARGET_SR as f32) as usize) / VOCOS_HOP;
    let max_frames = ((spec.max_sec * TARGET_SR as f32) as usize) / VOCOS_HOP;

    let mut items = Vec::new();
    let (mut skip_prefix, mut skip_text, mut skip_dur, mut skip_tok) = (0usize, 0, 0, 0);
    let total_rows = ds.len();
    for i in 0..total_rows {
        let rec = ds
            .get(i)
            .map_err(|e| invalid_arg(format!("lance row {i}: {e}")))?;
        if spec.log_preview && i < 5 {
            info!(
                row = i,
                id = %rec.id,
                lang = %rec.lang,
                domain = rec.domain,
                sr = rec.sample_rate,
                wav_len = rec.wav_pcm16.len(),
                text_chars = rec.text.chars().count(),
                text = %rec.text.chars().take(32).collect::<String>(),
                "Lance sample preview"
            );
        }
        if !prefixes.is_empty() && !prefixes.iter().any(|p| rec.id.starts_with(p)) {
            skip_prefix += 1;
            continue;
        }
        let text = rec.text.trim();
        if text.is_empty() {
            skip_text += 1;
            continue;
        }
        let sr = if rec.sample_rate == 0 {
            TARGET_SR
        } else {
            rec.sample_rate
        };
        let wav = linear_resample(&rec.wav_to_f32(), sr, TARGET_SR);
        let est_frames = wav.len() / VOCOS_HOP + 1;
        if est_frames < min_frames || est_frames > max_frames || wav.len() <= 512 {
            skip_dur += 1;
            continue;
        }
        let (wav_norm, _) = normalize_rms_24k(wav);
        let wav_t = Tensor::from_slice_f32(&rt.dev, &wav_norm, [1, wav_norm.len()])?;
        let mel_t = vocos_mel_f5(&rt.vocos, &wav_t)?;
        let frames = mel_t.dims()[1];
        let mel = mel_t.to_vec_f32()?;
        let text_ids = rt.tok.encode(text);
        if text_ids.is_empty() || text_ids.len() + 2 >= frames {
            skip_tok += 1;
            continue;
        }
        items.push(CachedItem {
            mel,
            frames,
            text_ids,
        });
    }
    if spec.log_preview {
        info!(
            total_rows,
            kept = items.len(),
            skip_prefix,
            skip_text,
            skip_dur,
            skip_tok,
            "Lance dataset scan summary"
        );
    }
    ensure(!items.is_empty(), spec.empty_err)?;
    // Sort by frame length so micro-batches sample length-matched neighbors (minimizes padding).
    items.sort_by_key(|it| it.frames);
    Ok(items)
}

struct MicroBatch {
    mel: Tensor<DefaultAudioBackend>,
    text_ids: Vec<Vec<i32>>,
    valid_lens: Vec<usize>,
}

fn build_micro_batch(
    rt: &AudioRuntime,
    items: &[CachedItem],
    order: &mut [usize],
    cursor: &mut usize,
    batch_size: usize,
    rng: &mut StdRng,
) -> Result<MicroBatch> {
    if *cursor >= order.len() {
        order.shuffle(rng);
        *cursor = 0;
    }
    let anchor = order[*cursor];
    *cursor += 1;
    let mut batch_idx = Vec::with_capacity(batch_size);
    batch_idx.push(anchor);
    let (lo, hi) = (
        anchor.saturating_sub(12),
        (anchor + 12).min(items.len() - 1),
    );
    for _ in 1..batch_size {
        let pick = if hi > lo {
            let span = hi - lo + 1;
            let mut cand = lo + (*cursor + batch_idx.len() * 7) % span;
            if cand == anchor && span > 1 {
                cand = lo + (cand - lo + 1) % span;
            }
            cand
        } else {
            anchor
        };
        batch_idx.push(pick);
    }

    let max_t = batch_idx
        .iter()
        .map(|&i| items[i].frames)
        .max()
        .unwrap_or(16);
    let mut mel_buf = vec![MEL_LOG_FLOOR; batch_size * max_t * VOCOS_NMELS];
    let mut text_batch = Vec::with_capacity(batch_size);
    let mut valid_lens = Vec::with_capacity(batch_size);
    for (bi, &idx) in batch_idx.iter().enumerate() {
        let it = &items[idx];
        let start = bi * max_t * VOCOS_NMELS;
        mel_buf[start..start + it.frames * VOCOS_NMELS].copy_from_slice(&it.mel);
        text_batch.push(it.text_ids.clone());
        valid_lens.push(it.frames);
    }
    Ok(MicroBatch {
        mel: Tensor::from_slice_f32(&rt.dev, &mel_buf, [batch_size, max_t, VOCOS_NMELS])?,
        text_ids: text_batch,
        valid_lens,
    })
}

fn render_eval_samples(
    rt: &AudioRuntime,
    model: &mut F5DiT<DefaultAudioBackend>,
    eval_ctx: &(Tensor<DefaultAudioBackend>, String, Vec<EvalPrompt>),
    spec: &TrainSpec<'_>,
    step: usize,
) -> Result<()> {
    let (ref_mel, ref_text, prompts) = eval_ctx;
    model.prepare_for_eval(true)?;
    let eval_dir = spec.common.out_dir.join(format!("eval_step_{step:05}"));
    fs::create_dir_all(&eval_dir)?;
    let mut scores = Vec::new();
    let res = (|| -> Result<()> {
        for (pi, pr) in prompts.iter().enumerate() {
            let (wav, _, _, _) = synthesize_f5_clip(
                &rt.dev,
                model,
                &rt.vocos,
                &rt.tok,
                ref_mel,
                ref_text,
                &pr.text,
                spec.eval_steps,
                spec.use_epss,
                spec.eval_cfg,
                spec.sway,
                1.0,
                42 + pi as u64,
            )?;
            write_wav_24k(&safe_eval_wav_path(&eval_dir, &pr.id)?, &wav)?;
            if let Some(s) = rt.score_utmos_16k(&verify::resample_to_16k(&wav, TARGET_SR)?)? {
                scores.push(s);
            }
        }
        Ok(())
    })();
    model.unmerge_for_training()?;
    res?;

    if !scores.is_empty() {
        let (mu, mn) = mean_and_min(&scores);
        info!(
            step,
            eval_steps = spec.eval_steps,
            utmos_mean = format_args!("{mu:.3}"),
            utmos_min = format_args!("{mn:.3}"),
            dir = %eval_dir.display(),
            "{}",
            spec.eval_label
        );
    }
    Ok(())
}

fn execute_lora_training(
    rt: &AudioRuntime,
    model: &mut F5DiT<DefaultAudioBackend>,
    spec: &TrainSpec<'_>,
    objective: &TrainObjective,
) -> Result<()> {
    let c = spec.common;
    let items = load_cached_lance_items(rt, spec)?;
    let trainable = model.freeze_base_for_lora();
    let lora_params: usize = trainable.iter().map(|p| p.data().numel()).sum();
    info!(
        clips = items.len(),
        rank = c.rank,
        alpha = c.alpha,
        steps = spec.steps,
        batch_size = c.batch_size,
        grad_accum = c.grad_accum,
        lora_tensors = trainable.len(),
        lora_params,
        "Prepared Lance Log-Mels and frozen base weights"
    );

    let mut opt = AdamW::new(vec![ParamGroup::new(
        trainable.clone(),
        c.lr,
        c.weight_decay,
    )]);
    let mut ema_shadow: Vec<Tensor<DefaultAudioBackend>> = if c.ema_decay > 0.0 {
        trainable.iter().map(|p| p.data().clone()).collect()
    } else {
        Vec::new()
    };
    let eval_ctx = match (c.ref_wav.as_deref(), c.eval_json.as_deref()) {
        (Some(rp), Some(ep)) => {
            let encoded = rt.encode_ref(rp, &c.ref_text)?;
            Some((encoded.mel, encoded.text, load_prompts(None, Some(ep))?))
        }
        _ => None,
    };

    let mut rng = StdRng::seed_from_u64(c.seed);
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let t_start = Instant::now();
    let mut ema_loss = 0.0_f32;

    for step in 1..=spec.steps {
        let lr = cosine_lr(step - 1, spec.steps, spec.warmup, c.lr);
        opt.set_lr(lr);
        opt.zero_grad();

        let mut step_loss = 0.0_f32;
        for _ in 0..c.grad_accum {
            let batch =
                build_micro_batch(rt, &items, &mut order, &mut cursor, c.batch_size, &mut rng)?;
            let raw_loss = match objective {
                TrainObjective::Cfm => model.cfm_infill_loss(
                    &batch.mel,
                    &batch.text_ids,
                    &batch.valid_lens,
                    &mut rng,
                )?,
                TrainObjective::Distill {
                    teacher,
                    student_steps,
                    teacher_substeps,
                    teacher_cfg,
                    sway,
                    use_epss,
                } => model.cfm_distill_loss(
                    teacher,
                    &batch.mel,
                    &batch.text_ids,
                    &batch.valid_lens,
                    *student_steps,
                    *teacher_substeps,
                    *teacher_cfg,
                    *sway,
                    *use_epss,
                    &mut rng,
                )?,
            };
            let scaled_loss = if c.grad_accum > 1 {
                raw_loss.mul_scalar(1.0 / c.grad_accum as f32)?
            } else {
                raw_loss
            };
            step_loss += scaled_loss.data().item_f32()?;
            scaled_loss.backward()?;
        }

        let gnorm =
            clip_grad_norm(&trainable, c.grad_clip).map_err(|e| invalid_arg(e.to_string()))?;
        opt.step().map_err(|e| invalid_arg(e.to_string()))?;

        if c.ema_decay > 0.0 {
            let one_minus = 1.0 - c.ema_decay;
            for (sh, p) in ema_shadow.iter_mut().zip(&trainable) {
                *sh = sh
                    .mul_scalar(c.ema_decay)?
                    .add(&p.data().mul_scalar(one_minus)?)?;
            }
        }
        ema_loss = if step == 1 {
            step_loss
        } else {
            0.95 * ema_loss + 0.05 * step_loss
        };

        if step == 1 || step % 10 == 0 || step == spec.steps {
            let ms = t_start.elapsed().as_secs_f32() * 1000.0 / step as f32;
            info!(
                step,
                steps = spec.steps,
                loss = format_args!("{step_loss:.4}"),
                ema = format_args!("{ema_loss:.4}"),
                gnorm = format_args!("{gnorm:.3}"),
                lr = format_args!("{lr:.2e}"),
                ms_per_step = format_args!("{ms:.0}"),
                "{}",
                spec.step_label
            );
        }

        let is_final = step == spec.steps;
        let run_periodic = spec.eval_every > 0 && step.is_multiple_of(spec.eval_every);
        let run_eval = spec.eval_every > 0 && (run_periodic || is_final);
        if run_periodic || is_final {
            let backup: Vec<Tensor<DefaultAudioBackend>> = if !ema_shadow.is_empty() {
                let prev = trainable.iter().map(|p| p.data().clone()).collect();
                for (p, sh) in trainable.iter().zip(&ema_shadow) {
                    p.set_data(sh.clone());
                }
                prev
            } else {
                Vec::new()
            };
            let ckpt_res = (|| -> Result<()> {
                let ckpt_path = c
                    .out_dir
                    .join(format!("{}_step_{step:05}.safetensors", spec.ckpt_prefix));
                model.save_lora(&ckpt_path)?;
                fs::copy(
                    &ckpt_path,
                    c.out_dir
                        .join(format!("{}_latest.safetensors", spec.ckpt_prefix)),
                )?;
                if run_eval && let Some(ref ctx) = eval_ctx {
                    render_eval_samples(rt, model, ctx, spec, step)?;
                }
                Ok(())
            })();
            for (p, b) in trainable.iter().zip(backup) {
                p.set_data(b);
            }
            ckpt_res?;
        }
    }
    Ok(())
}

fn prepare_runtime_and_lora(
    c: &CommonTrainArgs,
    max_sec: f32,
    steps: usize,
) -> Result<(AudioRuntime, LoraConfig)> {
    validate_train_args(c, max_sec, steps)?;
    fs::create_dir_all(&c.out_dir)?;
    let rt = AudioRuntime::load(&c.paths, c.utmos.as_deref())?;
    Ok((
        rt,
        LoraConfig {
            rank: c.rank,
            alpha: c.alpha,
        },
    ))
}

pub(crate) fn run_train_lora(args: TrainLoraArgs) -> Result<()> {
    let c = &args.common;
    let (rt, lora_cfg) = prepare_runtime_and_lora(c, args.max_sec, args.steps)?;
    let mut model = rt.load_f5(
        &c.paths.model,
        lora_cfg,
        c.resume_lora.as_deref(),
        "Resumed LoRA adapter",
    )?;
    let spec = TrainSpec {
        common: c,
        max_sec: args.max_sec,
        steps: args.steps,
        warmup: args.warmup,
        eval_every: args.eval_every,
        ckpt_prefix: "lora",
        step_label: "F5-TTS LoRA step",
        eval_label: "Saved LoRA eval samples",
        eval_steps: 16,
        use_epss: true,
        eval_cfg: 2.0,
        sway: -1.0,
        log_preview: true,
        empty_err: "no valid training clips after filtering Lance dataset",
    };
    execute_lora_training(&rt, &mut model, &spec, &TrainObjective::Cfm)
}

pub(crate) fn run_distill_lora(args: DistillLoraArgs) -> Result<()> {
    let c = &args.common;
    ensure(
        args.student_steps > 0
            && args.teacher_substeps > 0
            && args.teacher_cfg.is_finite()
            && args.teacher_cfg >= 0.0,
        format!(
            "invalid distillation params: student_steps={}, teacher_substeps={}, teacher_cfg={}",
            args.student_steps, args.teacher_substeps, args.teacher_cfg
        ),
    )?;
    let (rt, lora_cfg) = prepare_runtime_and_lora(c, args.max_sec, args.steps)?;

    // 1. Frozen BF16 NAX teacher (~680 MB VRAM).
    let mut teacher = rt.load_f5(
        &c.paths.model,
        lora_cfg,
        args.teacher_lora.as_deref(),
        "Loaded teacher LoRA",
    )?;
    teacher.prepare_for_inference(true)?;
    info!(
        student_steps = args.student_steps,
        teacher_substeps = args.teacher_substeps,
        teacher_cfg = args.teacher_cfg,
        "Prepared frozen BF16 NAX teacher"
    );

    // 2. Trainable FP32 student LoRA (warm-started from resume_lora or teacher_lora).
    let (init_path, init_msg): (Option<&Path>, &str) = match (&c.resume_lora, &args.teacher_lora) {
        (Some(rp), _) => (Some(rp), "Resumed student LoRA"),
        (None, Some(tl)) => (Some(tl), "Warm-started student LoRA from teacher LoRA"),
        (None, None) => (None, ""),
    };
    let mut student = rt.load_f5(&c.paths.model, lora_cfg, init_path, init_msg)?;

    let spec = TrainSpec {
        common: c,
        max_sec: args.max_sec,
        steps: args.steps,
        warmup: args.warmup,
        eval_every: args.eval_every,
        ckpt_prefix: "distill_lora",
        step_label: "F5-TTS Distill-LoRA step",
        eval_label: "Saved distilled few-step eval samples (cfg=0.0, B=1)",
        eval_steps: args.student_steps,
        use_epss: args.epss,
        eval_cfg: 0.0, // CFG-baked B=1 fast student
        sway: args.sway,
        log_preview: false,
        empty_err: "no valid clips after filtering Lance dataset for distillation",
    };
    let objective = TrainObjective::Distill {
        teacher: Box::new(teacher),
        student_steps: args.student_steps,
        teacher_substeps: args.teacher_substeps,
        teacher_cfg: args.teacher_cfg,
        sway: args.sway,
        use_epss: args.epss,
    };
    execute_lora_training(&rt, &mut student, &spec, &objective)
}
