//! Multimodal ASR (`AuT` / `Qwen3-ASR` + `Cohere`) and Bidirectional Cross-Encoder Listwise
//! Reranker CLI training runners (`tensa train asr`, `tensa train reranker`).
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    str::FromStr as _,
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use tensa::tensor::Device;
use tensa_core::Backend;
use tensa_lm_train::{
    AsrArchKind, AutAsrExportDtype, AutAsrModelSpec, AutAsrTrainConfig, AutAsrTrainer,
    BaseQuantMode as LmQuantMode, BidirectionalRerankerModel, CausalLmConfig, CausalLmFamily,
    MultimodalWrapperConfig, RerankerConfig, RerankerTrainConfig, RerankerTrainer,
    TeacherScoreConfig, TrainPlanMode, TrainPlanRequest, count_jsonl_examples, detect_asr_arch,
    estimate_aut_asr_plan, estimate_training_plan, format_asr_colt_metric_line,
    format_colt_metric_line, load_asr_pairs_jsonl, load_asr_samples_for_model_dir,
    load_reranker_jsonl_with_model_dir, load_reranker_records_jsonl, parse_submodule_policy,
    save_reranker_records_jsonl, score_reranker_records_with_teacher,
};

use super::{TrainAsrArgs, TrainRerankerArgs, parse_lm_quant, resolve_causal_lm_dir};
use crate::train_ops::{TrainRunGuard, TrainRunStore, probe_local_vram_budget_bytes};

/// Executes `tensa train asr`, auto-detecting `AuT` (`Qwen3-ASR` style) vs `Cohere` ASR
/// architectures from `config.json` / `voice_config.json` or honoring `--arch`.
#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
pub(super) fn run_train_asr(args: TrainAsrArgs) -> Result<()> {
    let requested_arch = AsrArchKind::from_str(&args.arch)?;
    let arch = match requested_arch {
        AsrArchKind::Auto => detect_asr_arch(&args.model),
        other => other,
    };
    match arch {
        AsrArchKind::AutAsr => run_train_aut_asr(args),
        AsrArchKind::Cohere | AsrArchKind::Auto => run_train_cohere_asr(args),
    }
}

#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
fn run_train_aut_asr(args: TrainAsrArgs) -> Result<()> {
    let enc_pol = parse_submodule_policy(&args.encoder_policy)?;
    let proj_pol = parse_submodule_policy(&args.projector_policy)?;
    let llm_pol = parse_submodule_policy(&args.llm_policy)?;
    let export_dtype = match args.export_dtype.trim().to_ascii_lowercase().as_str() {
        "f16" | "fp16" => AutAsrExportDtype::F16,
        "bf16" => AutAsrExportDtype::Bf16,
        "f32" | "fp32" => AutAsrExportDtype::F32,
        other => bail!("invalid --export-dtype `{other}` (expected `f16`, `bf16`, or `f32`)"),
    };
    let spec = AutAsrModelSpec::from_model_spec(&args.model)?;
    let rank = args.rank.max(1);
    let alpha = args.alpha.unwrap_or((rank * 2) as f32);
    let wrapper_cfg = MultimodalWrapperConfig {
        encoder_policy: enc_pol,
        projector_policy: proj_pol,
        llm_policy: llm_pol,
        encoder_lr_scale: args.encoder_lr_scale,
        projector_lr_scale: args.projector_lr_scale,
        llm_lr_scale: args.llm_lr_scale,
        adapter_rank: rank,
        adapter_alpha: alpha,
        qat_bits: args.qat_bits,
        encoder_qat_bits: args.encoder_qat_bits,
        embed_qat_bits: args.embed_qat_bits,
        llm_qat_bits: args.llm_qat_bits,
        qat_group_size: args.qat_group_size,
        qat_start_step: args.qat_start_step,
    };

    let num_examples = count_jsonl_examples(&args.data).unwrap_or(1).max(1);
    let batch_size = args.batch_size.max(1);
    let grad_accum = args.grad_accum.max(1);
    let grad_checkpoint = args.grad_checkpoint && !args.no_grad_checkpoint;
    let adamw_8bit = args.adamw_8bit && !args.no_adamw_8bit;
    if args.plan || args.plan_json || args.dry_run {
        let teacher_spec = args
            .teacher_model
            .as_ref()
            .and_then(|p| AutAsrModelSpec::from_model_spec(&p.to_string_lossy()).ok());
        let plan =
            estimate_aut_asr_plan(&spec, &wrapper_cfg, num_examples, args.epochs, batch_size)
                .with_kd_plan(
                    args.teacher_model.as_ref().map(|p| p.display().to_string()),
                    args.teacher_lora.as_ref().map(|p| p.display().to_string()),
                    args.kd_kl_coef,
                    args.kd_topk,
                    args.kd_temp,
                )
                .with_teacher_spec(&spec, teacher_spec.as_ref())
                .with_batch_and_checkpoint(&spec, batch_size, grad_accum, grad_checkpoint)
                .with_adamw_8bit(&spec, adamw_8bit)
                .with_max_steps(args.max_steps);
        let mut out = io::stdout().lock();
        if args.plan_json {
            writeln!(out, "{}", serde_json::to_string_pretty(&plan)?)?;
        } else {
            write!(out, "{}", plan.format_table())?;
        }
        return Ok(());
    }

    let pairs = load_asr_pairs_jsonl(&args.data)?;
    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "aut_asr",
                "local",
                &args.model,
                &args.precision,
                rank,
                &args.out,
                &serde_json::json!({
                    "arch": "aut-asr",
                    "encoderPolicy": args.encoder_policy,
                    "projectorPolicy": args.projector_policy,
                    "llmPolicy": args.llm_policy,
                    "encoderQatBits": wrapper_cfg.effective_encoder_qat_bits(),
                    "embedQatBits": wrapper_cfg.effective_embed_qat_bits(),
                    "llmQatBits": wrapper_cfg.effective_llm_qat_bits(),
                    "qatGroupSize": wrapper_cfg.qat_group_size,
                    "qatStartStep": wrapper_cfg.qat_start_step,
                    "teacherModel": args.teacher_model,
                    "teacherLora": args.teacher_lora,
                    "kdKlCoef": args.kd_kl_coef,
                    "kdTopk": args.kd_topk,
                    "kdTemp": args.kd_temp,
                    "klCoef": args.kl_coef,
                    "epochs": args.epochs,
                    "batchSize": batch_size,
                    "gradAccum": grad_accum,
                    "gradCheckpoint": grad_checkpoint,
                    "adamw8bit": adamw_8bit,
                    "maxSteps": args.max_steps,
                    "warmupSteps": args.warmup_steps,
                    "logEvery": args.log_every,
                }),
            )
        },
    );

    let t0 = Instant::now();
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize compute backend for ASR")?,
    );
    let dev =
        Device::new(Arc::clone(&backend)).map_err(|e| anyhow::anyhow!("device init error: {e}"))?;

    let model_dir = PathBuf::from(&args.model);
    let model_dir_opt = model_dir.is_dir().then_some(model_dir.as_path());
    let (samples, total_tokens) =
        load_asr_samples_for_model_dir(&dev, &pairs, &spec, model_dir_opt)?;
    let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let train_cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg,
        lr: args.lr,
        weight_decay: args.weight_decay,
        kl_coef: args.kl_coef,
        epochs: args.epochs,
        batch_size,
        grad_accum,
        grad_checkpoint,
        adamw_8bit,
        seed: args.seed,
        max_steps: args.max_steps,
        warmup_steps: args.warmup_steps,
        log_every: args.log_every.max(1),
        max_grad_norm: args.grad_clip,
        init_adapter: args.init_adapter.clone(),
        teacher_model: args.teacher_model.clone(),
        teacher_lora: args.teacher_lora.clone(),
        kd_kl_coef: args.kd_kl_coef,
        kd_topk: args.kd_topk,
        kd_temp: args.kd_temp,
        export_dtype,
    };
    let trainer = AutAsrTrainer::new(&dev, spec, train_cfg)?;
    if model_dir.is_dir() && dir_has_safetensors(&model_dir) {
        let _ = trainer.load_safetensors_dir(&model_dir, true)?;
    }

    let t_fit = Instant::now();
    let history = trainer.fit_with_callbacks(
        &samples,
        |s| {
            let mut out = io::stdout().lock();
            let _ = writeln!(
                out,
                "{}",
                format_asr_colt_metric_line(
                    "asr_train",
                    s.step,
                    s.total_steps,
                    s.total_loss,
                    s.ce_loss,
                    s.kl_loss,
                    s.lr,
                )
            );
            let _ = out.flush();
        },
        |_| {},
    )?;
    let fit_ms = t_fit.elapsed().as_secs_f64() * 1000.0;
    let export = trainer.export_safetensors(&args.out)?;

    let first = history.first();
    let last = history.last();
    run_guard.succeed(&serde_json::json!({
        "arch": "aut-asr",
        "samples": samples.len(),
        "tokens": total_tokens,
        "finalCeLoss": last.map(|m| m.ce_loss),
        "finalKlLoss": last.map(|m| m.kl_loss),
        "finalTokenAccuracy": last.map(|m| m.token_accuracy),
        "weightsFile": export.weights_file,
        "blake3": export.blake3_hex,
    }));

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "AuT ASR trained: {} samples ({total_tokens} tokens), prep={prep_ms:.1} ms, \
         train={fit_ms:.1} ms, encoder={}, projector={}, llm={}, r={rank}, kl_coef={:.3}",
        samples.len(),
        args.encoder_policy,
        args.projector_policy,
        args.llm_policy,
        args.kl_coef,
    )?;
    if let (Some(f), Some(l)) = (first, last) {
        writeln!(
            out,
            "  ce_loss: {:.4} -> {:.4} | kl_loss: {:.4} -> {:.4} | token_acc: {:.1}% -> {:.1}%",
            f.ce_loss,
            l.ce_loss,
            f.kl_loss,
            l.kl_loss,
            f.token_accuracy * 100.0,
            l.token_accuracy * 100.0,
        )?;
    }
    writeln!(
        out,
        "Exported {} ({} tensors, {} params, blake3={}) to {}",
        export.weights_file,
        export.tensor_count,
        export.total_params,
        &export.blake3_hex[..16],
        args.out.display(),
    )?;
    Ok(())
}

#[allow(clippy::disallowed_methods)]
fn dir_has_safetensors(dir: &Path) -> bool {
    std::fs::read_dir(dir).ok().is_some_and(|entries| {
        entries.flatten().any(|e| {
            let p = e.path();
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        })
    })
}

#[cfg(feature = "asr")]
#[derive(Debug, serde::Deserialize)]
struct AsrPairRecord {
    audio: String,
    text: String,
}

#[cfg(feature = "asr")]
#[allow(clippy::disallowed_methods)]
fn run_train_cohere_asr(args: TrainAsrArgs) -> Result<()> {
    use tensa_cohere_asr::engine::{
        AsrLoraConfig, AsrLoraTrainer, EngineConfig, Language, Precision, TranscribeEngine,
        TranscriptMode,
    };

    let lang = Language::from_str(&args.language)
        .map_err(|e| anyhow::anyhow!("invalid --language `{}`: {e}", args.language))?;
    let mode = match args.mode.trim().to_ascii_lowercase().as_str() {
        "verbatim" => TranscriptMode::Verbatim,
        "clean" => TranscriptMode::Clean,
        other => bail!("invalid --mode `{other}` (expected `verbatim` or `clean`)"),
    };
    let precision = match args.precision.trim().to_ascii_lowercase().as_str() {
        "bf16" => Precision::Bf16,
        "q8" => Precision::Q8,
        "q4" => Precision::Q4,
        other => bail!("invalid --precision `{other}` (expected `bf16`, `q8`, or `q4`)"),
    };

    if args.plan || args.plan_json || args.dry_run {
        let num_examples = count_jsonl_examples(&args.data).unwrap_or(1);
        let summary = serde_json::json!({
            "arch": "cohere",
            "model": args.model,
            "precision": args.precision,
            "language": args.language,
            "mode": args.mode,
            "rank": args.rank,
            "alpha": args.alpha.unwrap_or((args.rank * 2) as f32),
            "klCoef": args.kl_coef,
            "epochs": args.epochs,
            "numExamples": num_examples,
            "out": args.out,
        });
        let mut out = io::stdout().lock();
        if args.plan_json {
            writeln!(out, "{}", serde_json::to_string_pretty(&summary)?)?;
        } else {
            writeln!(
                out,
                "tensa train asr plan | arch=cohere | model={} | precision={} | r={} | epochs={} \
                 | examples={} | out={}",
                args.model,
                args.precision,
                args.rank,
                args.epochs,
                num_examples,
                args.out.display(),
            )?;
        }
        return Ok(());
    }

    let raw = std::fs::read_to_string(&args.data)
        .with_context(|| format!("failed to read `{}`", args.data.display()))?;
    let base_dir = args.data.parent().unwrap_or_else(|| Path::new("."));
    let mut pairs = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: AsrPairRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at line {}", idx + 1))?;
        let audio_path = {
            let p = PathBuf::from(&rec.audio);
            if p.is_absolute() { p } else { base_dir.join(p) }
        };
        pairs.push((audio_path, rec.text));
    }
    if pairs.is_empty() {
        bail!(
            "ASR training JSONL `{}` contains 0 rows",
            args.data.display()
        );
    }

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "asr",
                "local",
                &args.model,
                &args.precision,
                args.rank,
                &args.out,
                &serde_json::json!({
                    "arch": "cohere",
                    "language": args.language,
                    "mode": args.mode,
                    "kl_coef": args.kl_coef,
                    "epochs": args.epochs,
                }),
            )
        },
    );

    let t0 = Instant::now();
    let cfg = EngineConfig::default()
        .with_model(args.model.clone())
        .with_precision(precision)
        .with_progress(true);
    let direct = PathBuf::from(&args.model);
    let mut engine = if direct.is_dir() && direct.join("config.json").is_file() {
        TranscribeEngine::from_local(&direct, cfg)?
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed to start async runtime for ASR model resolution")?;
        rt.block_on(TranscribeEngine::from_pretrained(cfg))?
    };

    let mut samples = Vec::with_capacity(pairs.len());
    let mut total_tokens = 0_usize;
    for (audio_path, text) in &pairs {
        let sample = engine.extract_training_sample(audio_path, text, lang, mode)?;
        total_tokens += sample.num_tokens();
        samples.push(sample);
    }
    let cache_ms = t0.elapsed().as_secs_f64() * 1000.0;

    #[allow(clippy::cast_precision_loss)]
    let lora_cfg = AsrLoraConfig {
        rank: args.rank,
        alpha: args.alpha.unwrap_or((args.rank * 2) as f32),
        lr: args.lr,
        weight_decay: args.weight_decay,
        kl_coef: args.kl_coef,
        epochs: args.epochs,
        max_grad_norm: 1.0,
        seed: args.seed,
    };
    let (hidden_size, vocab_size) = engine.decoder_dims();
    let mut trainer = AsrLoraTrainer::new(hidden_size, vocab_size, lora_cfg)?;
    let t_fit = Instant::now();
    let history = trainer.fit(&samples)?;
    let fit_ms = t_fit.elapsed().as_secs_f64() * 1000.0;
    let info = trainer.export_adapter(&args.out, engine.model_id())?;
    let first = history.first();
    let last = history.last();
    run_guard.succeed(&serde_json::json!({
        "samples": samples.len(),
        "tokens": total_tokens,
        "final_ce_loss": last.map(|m| m.ce_loss),
        "final_kl_loss": last.map(|m| m.kl_loss),
        "final_token_accuracy": last.map(|m| m.token_accuracy),
        "adapter_blake3": info.adapter_blake3,
    }));

    let mut out = io::stdout().lock();
    if let Some(l) = last {
        writeln!(
            out,
            "{}",
            format_colt_metric_line(
                "asr_train",
                args.epochs,
                args.epochs,
                Some(l.ce_loss as f32),
                Some(args.lr),
                None,
            )
        )?;
    }
    writeln!(
        out,
        "ASR LoRA trained: {} samples ({total_tokens} tokens), cache={cache_ms:.1} ms, \
         train={fit_ms:.1} ms, r={}, alpha={:.1}, kl_coef={:.3}",
        samples.len(),
        info.rank,
        info.alpha,
        args.kl_coef,
    )?;
    if let (Some(f), Some(l)) = (first, last) {
        writeln!(
            out,
            "  ce_loss: {:.4} -> {:.4} | kl_loss: {:.4} -> {:.4} | token_acc: {:.1}% -> {:.1}%",
            f.ce_loss,
            l.ce_loss,
            f.kl_loss,
            l.kl_loss,
            f.token_accuracy * 100.0,
            l.token_accuracy * 100.0,
        )?;
    }
    writeln!(
        out,
        "Exported BLAKE3-verified ASR LoRA ({}) to {} — deploy with `tensa serve --asr-lora {}`",
        &info.adapter_blake3[..16],
        args.out.display(),
        args.out.display(),
    )?;
    Ok(())
}

#[cfg(not(feature = "asr"))]
fn run_train_cohere_asr(_args: TrainAsrArgs) -> Result<()> {
    bail!("Cohere ASR training requires the `asr` Cargo feature (or pass `--arch aut-asr`)")
}

fn fallback_reranker_lm_config(spec: &str) -> CausalLmConfig {
    let lower = spec.to_ascii_lowercase();
    let (hidden, inter, layers, hq, hkv) = if lower.contains("1.7b") || lower.contains("1.5b") {
        (2048, 6144, 28, 16, 8)
    } else {
        (1024, 3072, 28, 16, 8)
    };
    CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: hidden,
        intermediate_size: inter,
        num_hidden_layers: layers,
        num_attention_heads: hq,
        num_key_value_heads: hkv,
        head_dim: 128,
        vocab_size: 151_936,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        max_position_embeddings: 32_768,
        tie_word_embeddings: true,
        attention_bias: false,
        has_qk_norm: true,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(151_643),
        eos_token_ids: vec![151_645],
    }
}

/// Executes `tensa train reranker` (generic bidirectional cross-encoder listwise reranker with
/// optional teacher KL distillation and Group-STE QAT).
#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
pub(super) fn run_train_reranker(args: TrainRerankerArgs) -> Result<()> {
    let direct_dir = PathBuf::from(&args.model);
    let is_local_dir = direct_dir.is_dir() && direct_dir.join("config.json").is_file();

    if args.plan || args.plan_json || args.dry_run {
        let cfg_static = if is_local_dir {
            CausalLmConfig::from_file(&direct_dir.join("config.json"))?
        } else {
            fallback_reranker_lm_config(&args.model)
        };
        let eff_layers = args
            .num_layers
            .filter(|&n| n > 0)
            .map_or(cfg_static.num_hidden_layers, |n| {
                n.min(cfg_static.num_hidden_layers)
            });
        // Validate RerankerConfig invariants during dry-run/plan as well.
        let rr_cfg = RerankerConfig::from_causal_lm_config(
            &cfg_static,
            Some(eff_layers),
            args.max_seq_len,
            args.qat_bits,
            args.qat_group_size,
        );
        rr_cfg.validate()?;
        let plan = estimate_training_plan(
            &cfg_static,
            &TrainPlanRequest {
                mode: TrainPlanMode::Reranker,
                quant: LmQuantMode::Bf16,
                rank: 0,
                targets: Vec::new(),
                layer_range: None,
                optim_8bit: false,
                num_examples: count_jsonl_examples(&args.data).unwrap_or(1),
                epochs: args.epochs,
                batch_size: args.batch,
                micro_batch: 1,
                max_seq_len: args.max_seq_len,
                group_size: 1,
                cartridge_slots: 0,
                router_layers: eff_layers,
                local_vram_budget_bytes: probe_local_vram_budget_bytes(),
            },
        )?;
        let mut out = io::stdout().lock();
        if args.plan_json {
            writeln!(out, "{}", serde_json::to_string_pretty(&plan)?)?;
        } else {
            write!(out, "{}", plan.format_table())?;
        }
        return Ok(());
    }

    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let cfg_static = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let rr_cfg = RerankerConfig::from_causal_lm_config(
        &cfg_static,
        args.num_layers,
        args.max_seq_len,
        args.qat_bits,
        args.qat_group_size,
    );
    rr_cfg.validate()?;

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "reranker",
                "local",
                &args.model,
                args.qat_bits
                    .map_or("bf16", |b| if b == 8 { "qat8" } else { "qat4" }),
                rr_cfg.num_layers,
                &args.out,
                &serde_json::json!({
                    "numLayers": rr_cfg.num_layers,
                    "qatBits": args.qat_bits,
                    "teacherKlCoef": args.teacher_kl_coef,
                    "baseScoreWeight": args.base_score_weight,
                    "epochs": args.epochs,
                }),
            )
        },
    );

    let t0 = Instant::now();
    let backend = Arc::new(
        tensa::DefaultBackend::open()
            .context("failed to initialize compute backend for reranker")?,
    );
    let train_data_path = if let Some(ref teacher_spec) = args.teacher {
        if let Some(ref cache_path) = args.teacher_cache
            && cache_path.is_file()
        {
            cache_path.clone()
        } else {
            let teacher_dir = resolve_causal_lm_dir(teacher_spec)?;
            let teacher_quant = parse_lm_quant(&args.teacher_quant, 64)?;
            let mut records = load_reranker_records_jsonl(&args.data)?;
            let mut last_log = Instant::now();
            let t_cfg = TeacherScoreConfig {
                base_blend: args.teacher_base_blend,
                ..TeacherScoreConfig::default()
            };
            let scored = score_reranker_records_with_teacher(
                Arc::clone(&backend),
                &teacher_dir,
                teacher_quant,
                &mut records,
                &t_cfg,
                |done, total| {
                    if done == total || last_log.elapsed().as_secs_f64() >= 5.0 {
                        last_log = Instant::now();
                        let mut out = io::stdout().lock();
                        let _ = writeln!(
                            out,
                            "{}",
                            format_colt_metric_line("teacher_score", done, total, None, None, None)
                        );
                        let _ = out.flush();
                    }
                },
            )?;
            let out_cache = args
                .teacher_cache
                .clone()
                .unwrap_or_else(|| args.out.join("teacher_scored_train.jsonl"));
            save_reranker_records_jsonl(&out_cache, &records)?;
            let mut out = io::stdout().lock();
            let _ = writeln!(
                out,
                "tensa train reranker | teacher={} ({}) | scored_groups={scored}/{} -> {}",
                teacher_spec,
                args.teacher_quant,
                records.len(),
                out_cache.display()
            );
            let _ = out.flush();
            out_cache
        }
    } else {
        args.data.clone()
    };

    let dev =
        Device::new(Arc::clone(&backend)).map_err(|e| anyhow::anyhow!("device init error: {e}"))?;

    let train_groups =
        load_reranker_jsonl_with_model_dir(&train_data_path, Some(&model_dir), &rr_cfg)?;
    let eval_groups = match &args.eval_data {
        Some(p) => Some(load_reranker_jsonl_with_model_dir(
            p,
            Some(&model_dir),
            &rr_cfg,
        )?),
        None => None,
    };

    let model = BidirectionalRerankerModel::new(&dev, rr_cfg.clone())?;
    let loaded_backbone = model.load_pretrained_backbone(&model_dir)?;
    let trainer = RerankerTrainer::new(
        model,
        RerankerTrainConfig {
            epochs: args.epochs,
            batch_size: args.batch,
            lr: args.lr,
            weight_decay: args.weight_decay,
            max_grad_norm: args.grad_clip,
            ce_weight: args.ce_weight,
            teacher_kl_weight: args.teacher_kl_coef,
            teacher_temperature: args.teacher_temperature,
            base_score_weight: args.base_score_weight,
            head_lr_mult: args.head_lr_mult,
            qat_start_frac: args.qat_start_frac,
            warmup_frac: args.warmup_frac,
        },
    )?;

    let history = trainer.fit(&train_groups, eval_groups.as_deref(), |m| {
        let mut out = io::stdout().lock();
        let _ = writeln!(
            out,
            "{}",
            format_colt_metric_line(
                "reranker_train",
                m.epoch,
                m.total_epochs,
                Some(m.train_loss),
                Some(m.lr),
                m.val_loss.map(f64::from),
            )
        );
        let _ = out.flush();
    })?;
    let export = trainer.model().export_safetensors(&args.out)?;
    let elapsed_s = t0.elapsed().as_secs_f64();

    let first = history.first();
    let last = history.last();
    run_guard.succeed(&serde_json::json!({
        "trainGroups": train_groups.len(),
        "evalGroups": eval_groups.as_ref().map_or(0, Vec::len),
        "loadedBackboneTensors": loaded_backbone,
        "finalTrainLoss": last.map(|m| m.train_loss),
        "finalTrainTop1": last.map(|m| m.train_top1),
        "finalTrainMrr": last.map(|m| m.train_mrr),
        "finalValTop1": last.and_then(|m| m.val_top1),
        "finalValMrr": last.and_then(|m| m.val_mrr),
        "blake3": export.blake3_hex,
        "elapsedSec": elapsed_s,
    }));

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "tensa train reranker | layers={}/{} | groups={} | qat={:?} | backbone_loaded={} | \
         {elapsed_s:.2}s",
        rr_cfg.num_layers,
        cfg_static.num_hidden_layers,
        train_groups.len(),
        args.qat_bits,
        loaded_backbone,
    )?;
    if let (Some(f), Some(l)) = (first, last) {
        writeln!(
            out,
            "  train: loss {:.4} -> {:.4} | top1 {:.1}% -> {:.1}% | mrr {:.4} -> {:.4}",
            f.train_loss,
            l.train_loss,
            f.train_top1 * 100.0,
            l.train_top1 * 100.0,
            f.train_mrr,
            l.train_mrr,
        )?;
        if let (Some(vt1), Some(vmrr)) = (l.val_top1, l.val_mrr) {
            writeln!(out, "  eval : top1 {:.1}% | mrr {:.4}", vt1 * 100.0, vmrr)?;
        }
    }
    writeln!(
        out,
        "Exported bidirectional reranker ({} tensors, blake3={}) to {}",
        export.tensor_count,
        &export.blake3_hex[..16],
        args.out.display(),
    )?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_should_run_aut_asr_and_reranker_dry_run_without_gpu() {
        let tmp = tempfile::tempdir().expect("tmp");
        let asr_data = tmp.path().join("asr.jsonl");
        std::fs::write(
            &asr_data,
            "{\"audio\":\"a.wav\",\"text\":\"hello world\"}\n",
        )
        .expect("write asr");
        let model_dir = tmp.path().join("qwen3_asr_cfg");
        std::fs::create_dir_all(&model_dir).expect("mkdir");
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"model_type":"qwen3_asr","thinker_config":{"audio_config":{"num_mel_bins":16,"downsample_hidden_size":8,"d_model":16,"encoder_attention_heads":4,"encoder_ffn_dim":32,"encoder_layers":1},"text_config":{"hidden_size":16,"vocab_size":32}}}"#,
        )
        .expect("write cfg");

        run_train_asr(TrainAsrArgs {
            model: model_dir.to_string_lossy().into_owned(),
            arch: "auto".to_owned(),
            data: asr_data,
            out: tmp.path().join("asr_out"),
            language: "auto".to_owned(),
            mode: "verbatim".to_owned(),
            precision: "bf16".to_owned(),
            encoder_policy: "lora".to_owned(),
            projector_policy: "full".to_owned(),
            llm_policy: "dora".to_owned(),
            qat_bits: 4,
            encoder_qat_bits: Some(8),
            embed_qat_bits: Some(8),
            llm_qat_bits: Some(4),
            qat_group_size: 64,
            qat_start_step: 2,
            encoder_lr_scale: 1.0,
            projector_lr_scale: 2.0,
            llm_lr_scale: 1.0,
            teacher_model: None,
            teacher_lora: None,
            kd_kl_coef: 0.0,
            kd_topk: 64,
            kd_temp: 2.0,
            init_adapter: None,
            rank: 4,
            alpha: Some(8.0),
            kl_coef: 0.1,
            export_dtype: "f16".to_owned(),
            epochs: 2,
            batch_size: 2,
            grad_accum: 1,
            grad_checkpoint: true,
            no_grad_checkpoint: false,
            adamw_8bit: true,
            no_adamw_8bit: false,
            max_steps: None,
            warmup_steps: 0,
            log_every: 10,
            lr: 1e-3,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seed: 42,
            plan: false,
            plan_json: true,
            dry_run: true,
        })
        .expect("aut asr dry run");

        let rr_data = tmp.path().join("rerank.jsonl");
        std::fs::write(
            &rr_data,
            "{\"context\":\"ctx\",\"query\":\"q\",\"candidates\":[\"a\",\"b\"],\"gold_idx\":0}\n",
        )
        .expect("write rr");
        run_train_reranker(TrainRerankerArgs {
            model: "qwen3-0.6b".to_owned(),
            data: rr_data,
            eval_data: None,
            out: tmp.path().join("rr_out"),
            num_layers: Some(4),
            max_seq_len: 128,
            epochs: 2,
            batch: 2,
            lr: 1e-4,
            weight_decay: 0.01,
            grad_clip: 1.0,
            ce_weight: 1.0,
            teacher_kl_coef: 0.2,
            teacher_temperature: 1.5,
            teacher: None,
            teacher_quant: "q4".to_owned(),
            teacher_cache: None,
            teacher_base_blend: 0.0,
            base_score_weight: 0.1,
            head_lr_mult: 5.0,
            qat_start_frac: 0.5,
            warmup_frac: 0.05,
            qat_bits: Some(4),
            qat_group_size: 64,
            seed: 42,
            plan: false,
            plan_json: true,
            dry_run: true,
        })
        .expect("reranker dry run");
    }
}
