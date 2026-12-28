//! Router, Context Cartridge, local chat/route, and ASR training CLI runners.
#![forbid(unsafe_code)]
#[allow(unused_imports)]
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

#[allow(unused_imports)]
use anyhow::{Context, Result, bail};
#[allow(unused_imports)]
use clap::{Args, Subcommand};
#[allow(unused_imports)]
use tensa_core::Backend;
#[allow(unused_imports)]
use tensa_lm_train::{
    self, AdvantageMode as LmAdvantageMode, BaseQuantMode as LmQuantMode,
    LoraTarget as LmLoraTarget, *,
};

#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::{
    hf_hub_io::{PushHubOptions, push_to_hf_hub_blocking, require_hf_token, resolve_dataset_input},
    hub::DEFAULT_HF_ENDPOINT,
    train_ops::{TrainRunGuard, TrainRunStore, probe_local_vram_budget_bytes},
};

fn parse_router_candidates(raw: &[String]) -> Result<Vec<RouterSpec>> {
    if raw.len() < 2 {
        bail!("`tensa train router` requires at least 2 `--candidate name=cost` entries");
    }
    let mut specs = Vec::with_capacity(raw.len());
    for item in raw {
        let Some((name, cost_str)) = item.split_once('=') else {
            bail!("invalid --candidate `{item}`: expected `name=cost` (e.g. `fast-1.5b=0.1`)");
        };
        let name = name.trim();
        if name.is_empty() {
            bail!("candidate model name must not be empty");
        }
        let cost: f32 = cost_str
            .trim()
            .parse()
            .with_context(|| format!("invalid cost in --candidate `{item}`"))?;
        if !cost.is_finite() || cost < 0.0 {
            bail!("candidate cost must be finite and >= 0, got {cost}");
        }
        specs.push(RouterSpec {
            name: name.to_owned(),
            cost,
        });
    }
    Ok(specs)
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn run_train_router(args: TrainRouterArgs) -> Result<()> {
    let candidates = parse_router_candidates(&args.candidates)?;
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let cfg_static = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let trunc = if args.truncate_layers == 0 {
        (cfg_static.num_hidden_layers / 2).max(1)
    } else {
        args.truncate_layers.min(cfg_static.num_hidden_layers)
    };

    if args.plan || args.plan_json {
        let plan = estimate_training_plan(
            &cfg_static,
            &TrainPlanRequest {
                mode: TrainPlanMode::Router,
                quant: quant_mode,
                rank: trunc,
                targets: Vec::new(),
                layer_range: None,
                optim_8bit: false,
                num_examples: count_jsonl_examples(&args.data).unwrap_or(1),
                epochs: args.epochs,
                batch_size: 1,
                micro_batch: 1,
                max_seq_len: args.max_seq_len,
                group_size: 1,
                cartridge_slots: 0,
                router_layers: trunc,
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

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "router",
                "local",
                &args.model,
                &args.quant,
                trunc,
                &args.out,
                &serde_json::json!({ "candidates": candidates.len(), "truncateLayers": trunc }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for router")?,
    );
    let mut out = io::stdout().lock();
    let t0 = Instant::now();
    let model = CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?;
    let train_rows = load_router_jsonl(
        &args.data,
        model.tokenizer(),
        candidates.len(),
        args.max_seq_len,
    )?;
    let eval_rows = match &args.eval_data {
        Some(p) => Some(load_router_jsonl(
            p,
            model.tokenizer(),
            candidates.len(),
            args.max_seq_len,
        )?),
        None => None,
    };

    let train_slices: Vec<&[u32]> = train_rows.iter().map(|r| r.token_ids.as_slice()).collect();
    let train_feats = extract_truncated_hidden(&model, &train_slices, trunc)?;
    let train_scores: Vec<Vec<f32>> = train_rows.iter().map(|r| r.scores.clone()).collect();

    let (val_feats, val_scores) = match &eval_rows {
        Some(rows) => {
            let sl: Vec<&[u32]> = rows.iter().map(|r| r.token_ids.as_slice()).collect();
            let f = extract_truncated_hidden(&model, &sl, trunc)?;
            let sc: Vec<Vec<f32>> = rows.iter().map(|r| r.scores.clone()).collect();
            (Some(f), Some(sc))
        }
        None => (None, None),
    };

    let router = ModelRouter::fit(
        candidates,
        &train_feats,
        &train_scores,
        val_feats.as_deref(),
        val_scores.as_deref(),
        &ModelRouterConfig {
            truncate_layers: trunc,
            mlp_hidden: args.mlp_hidden,
            epochs: args.epochs,
            lr: args.lr,
            weight_decay: 1e-2,
            seed: args.seed,
        },
    )?;

    let eval_f = val_feats.as_deref().unwrap_or(&train_feats);
    let eval_s = val_scores.as_deref().unwrap_or(&train_scores);
    let metrics = router.evaluate(eval_f, eval_s, args.lambda)?;
    router.save(&args.out)?;
    let elapsed_s = t0.elapsed().as_secs_f64();

    run_guard.succeed(&serde_json::json!({
        "bceLoss": metrics.bce_loss,
        "ece": metrics.ece,
        "utilityTop1Acc": metrics.utility_top1_accuracy,
        "meanQuality": metrics.mean_quality,
        "meanCost": metrics.mean_cost,
        "elapsedSec": elapsed_s,
    }));

    writeln!(
        out,
        "tensa train router | device={} | depth={trunc}/{} | examples={} | temp={:.3}",
        backend.device_name(),
        model.config().num_hidden_layers,
        train_rows.len(),
        router.temperature,
    )?;
    writeln!(
        out,
        "  eval (lambda={:.2}): top1_utility_acc={:.2}% quality={:.4} (oracle={:.4}) cost={:.3} \
         bce={:.4} ece={:.4}",
        args.lambda,
        metrics.utility_top1_accuracy * 100.0,
        metrics.mean_quality,
        metrics.oracle_quality,
        metrics.mean_cost,
        metrics.bce_loss,
        metrics.ece,
    )?;
    writeln!(
        out,
        "\nExported calibrated Model Router to `{}` in {elapsed_s:.2}s.",
        args.out.display(),
    )?;
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn run_train_cartridge(args: TrainCartridgeArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 || args.slots == 0 {
        bail!("--epochs, --batch, and --slots must be >= 1");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;

    if args.plan || args.plan_json {
        let cfg_static = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
        let plan = estimate_training_plan(
            &cfg_static,
            &TrainPlanRequest {
                mode: TrainPlanMode::Cartridge,
                quant: quant_mode,
                rank: args.slots,
                targets: Vec::new(),
                layer_range: None,
                optim_8bit: false,
                num_examples: count_jsonl_examples(&data_path).unwrap_or(1),
                epochs: args.epochs,
                batch_size: args.batch,
                micro_batch: 1,
                max_seq_len: args.max_seq_len,
                group_size: 1,
                cartridge_slots: args.slots,
                router_layers: 0,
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

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "cartridge",
                "local",
                &args.model,
                &args.quant,
                args.slots,
                &args.out,
                &serde_json::json!({ "slots": args.slots }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for cartridge")?,
    );
    let mut out = io::stdout().lock();
    let t0 = Instant::now();
    let model = Arc::new(CausalLmModel::load_with_quant(
        Arc::clone(&backend),
        &model_dir,
        quant_mode,
    )?);
    let eos = model.config().eos_token_ids.first().copied();
    let examples = load_sft_jsonl_with_template(
        &data_path,
        model.tokenizer(),
        model.chat_template(),
        eos,
        args.max_seq_len,
    )?;

    let mut trainer = CartridgeTrainer::new(
        Arc::clone(&model),
        CartridgeConfig {
            num_slots: args.slots,
            seed: args.seed,
            ..CartridgeConfig::default()
        },
    )?;
    writeln!(
        out,
        "tensa train cartridge | device={} | slots={} | artifact={:.1} KiB | examples={}",
        backend.device_name(),
        args.slots,
        trainer.artifact_bytes() as f64 / 1024.0,
        examples.len(),
    )?;

    let steps_per_epoch = examples.len().div_ceil(args.batch);
    let total_steps = steps_per_epoch * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..examples.len()).collect();
    let mut last_nll = 0.0_f64;

    for epoch in 0..args.epochs {
        let mut rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        let mut ep_nll = 0.0_f64;
        let mut ep_sup = 0_usize;
        for chunk in order.chunks(args.batch) {
            let total_sup: usize = chunk
                .iter()
                .filter_map(|&i| examples.get(i))
                .map(|e| e.supervised_tokens())
                .sum();
            let inv_sup = 1.0_f32 / (total_sup.max(1) as f32);
            trainer.zero_grad();
            for &i in chunk {
                if let Some(ex) = examples.get(i) {
                    let st = trainer.forward_backward_sft(ex, inv_sup)?;
                    ep_nll += st.mean_loss * (st.supervised_tokens as f64);
                    ep_sup += st.supervised_tokens;
                }
            }
            let step_idx = usize::try_from(trainer.step()).unwrap_or(usize::MAX);
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);
            let (step, gnorm) = trainer.optim_step(lr)?;
            last_nll = ep_nll / (ep_sup.max(1) as f64);
            if step == 1 || step.is_multiple_of(5) || step as usize == total_steps {
                writeln!(
                    out,
                    "  [epoch {}/{} step {step}] lr={lr:.2e} nll={last_nll:.4} ppl={:.2} \
                     gnorm={gnorm:.3}",
                    epoch + 1,
                    args.epochs,
                    last_nll.exp(),
                )?;
                out.flush()?;
            }
        }
    }

    let digest = blake3::hash(args.data.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();
    trainer.export(&args.out, &digest)?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    run_guard.succeed(&serde_json::json!({
        "finalNll": last_nll,
        "artifactBytes": trainer.artifact_bytes(),
        "elapsedSec": elapsed_s,
    }));
    writeln!(
        out,
        "\nExported Context Cartridge ({:.1} KiB) to `{}` in {elapsed_s:.2}s.",
        trainer.artifact_bytes() as f64 / 1024.0,
        args.out.display(),
    )?;
    Ok(())
}

/// Options for local Causal LM chat (`tensa chat --lm-model ...`).
#[derive(Debug)]
pub struct LocalLmChatOptions {
    /// Local HF model directory or preset (`deepseek-r1-1.5b`, `qwen3-0.6b`, etc.).
    pub model: String,
    /// Base quantization (`q4`, `q8`, or `bf16`).
    pub quant: String,
    /// Optional PEFT LoRA adapter directory.
    pub adapter: Option<PathBuf>,
    /// Optional Context Cartridge directory.
    pub cartridge: Option<PathBuf>,
    /// Optional system prompt.
    pub system: Option<String>,
    /// Maximum newly generated tokens per turn.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Optional one-shot prompt (enters interactive REPL when `None`).
    pub prompt: Option<String>,
}

/// Runs local Causal LM inference directly on the GPU with optional PEFT LoRA adapter and
/// Context Cartridge soft prefix (zero server required).
#[allow(clippy::disallowed_methods)]
pub fn run_local_lm_chat(opts: LocalLmChatOptions) -> Result<()> {
    let model_dir = resolve_causal_lm_dir(&opts.model)?;
    let quant_mode = parse_lm_quant(&opts.quant, 64)?;
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for local chat")?,
    );
    let model = Arc::new(CausalLmModel::load_with_quant(
        backend, &model_dir, quant_mode,
    )?);
    let mut engine = CausalLmInferenceEngine::new(model, 512)?;
    let mut stderr = io::stderr();
    let adapter_name = if let Some(ref dir) = opts.adapter {
        let info = engine.register_adapter("cli", dir)?;
        writeln!(
            stderr,
            "[tensa] loaded PEFT adapter (rank={}, alpha={}, {} projections, {:.2} MiB)",
            info.rank,
            info.alpha,
            info.num_projections,
            info.memory_bytes as f64 / MIB_F64
        )?;
        Some("cli")
    } else {
        None
    };
    let cartridge_name = if let Some(ref dir) = opts.cartridge {
        let info = engine.register_cartridge("cli", dir)?;
        writeln!(
            stderr,
            "[tensa] loaded Context Cartridge ({} slots x {}, {:.1} KiB)",
            info.num_slots,
            info.hidden_size,
            info.memory_bytes as f64 / 1024.0
        )?;
        Some("cli")
    } else {
        None
    };

    let params = SamplingParams {
        max_new_tokens: opts.max_tokens.clamp(1, 4096),
        temperature: opts.temperature,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: engine.model().config().eos_token_ids.clone(),
    };

    let mut history: Vec<ChatMessage> = Vec::new();
    let effective_system = opts.system.or_else(|| {
        opts.adapter.as_deref().and_then(|dir| {
            let (_, sys) = read_peft_adapter_metadata(dir);
            if let Some(ref s) = sys {
                let _ = writeln!(
                    stderr,
                    "[tensa] using adapter system prompt ({} chars)",
                    s.chars().count()
                );
            }
            sys
        })
    });
    if let Some(sys) = effective_system {
        history.push(ChatMessage {
            role: "system".to_owned(),
            content: sys,
        });
    }

    if let Some(prompt) = opts.prompt {
        history.push(ChatMessage {
            role: "user".to_owned(),
            content: prompt,
        });
        let prompt_ids = engine.encode_chat_prompt(&history)?;
        let mut stdout = io::stdout().lock();
        let _ = engine.generate_stream(
            &prompt_ids,
            &params,
            adapter_name,
            cartridge_name,
            42,
            |_tid, delta| {
                let _ = write!(stdout, "{delta}");
                let _ = stdout.flush();
                true
            },
        )?;
        writeln!(stdout)?;
        return Ok(());
    }

    writeln!(
        stderr,
        "[tensa] interactive local chat on `{}` (quant={:?}); type `/quit` to exit.",
        opts.model, quant_mode
    )?;
    let stdin = io::stdin();
    let mut turn_seed = 42_u64;
    loop {
        {
            let mut stdout = io::stdout().lock();
            write!(stdout, "\n> ")?;
            stdout.flush()?;
        }
        let mut line = String::new();
        let n = stdin.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/quit" | "/exit") {
            break;
        }
        history.push(ChatMessage {
            role: "user".to_owned(),
            content: trimmed.to_owned(),
        });
        let prompt_ids = engine.encode_chat_prompt(&history)?;
        let mut reply = String::new();
        {
            let mut stdout = io::stdout().lock();
            let _ = engine.generate_stream(
                &prompt_ids,
                &params,
                adapter_name,
                cartridge_name,
                turn_seed,
                |_tid, delta| {
                    reply.push_str(delta);
                    let _ = write!(stdout, "{delta}");
                    let _ = stdout.flush();
                    true
                },
            )?;
            writeln!(stdout)?;
        }
        history.push(ChatMessage {
            role: "assistant".to_owned(),
            content: reply,
        });
        turn_seed = turn_seed.wrapping_add(1);
    }
    Ok(())
}

/// Runs a trained truncated-depth [`ModelRouter`] directly from the CLI (`tensa route`).
pub fn run_route(
    model_spec: &str,
    router_dir: &Path,
    quant: &str,
    lambda: f32,
    json_output: bool,
    prompt: &str,
) -> Result<()> {
    if !lambda.is_finite() || lambda < 0.0 {
        bail!("--lambda must be finite and >= 0.0");
    }
    let model_dir = resolve_causal_lm_dir(model_spec)?;
    let quant_mode = parse_lm_quant(quant, 64)?;
    let router = ModelRouter::load(router_dir)?;
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for routing")?,
    );
    let model = Arc::new(CausalLmModel::load_with_quant(
        backend, &model_dir, quant_mode,
    )?);
    let t0 = Instant::now();
    let enc = model
        .tokenizer()
        .encode(prompt, true)
        .map_err(|e| anyhow::anyhow!("tokenizer error: {e}"))?;
    let ids = enc.get_ids();
    if ids.is_empty() {
        bail!("prompt tokenized to 0 tokens");
    }
    let feats = extract_truncated_hidden(&model, &[ids], router.truncate_layers)?;
    let feat = feats
        .first()
        .context("router hidden extractor returned empty output")?;
    let pred = router.route(feat, lambda)?;
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut out = io::stdout().lock();
    if json_output {
        writeln!(
            out,
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "selectedModel": pred.selected_model,
                "selectedIndex": pred.selected_index,
                "probabilities": pred.probabilities,
                "utilities": pred.utilities,
                "truncateLayers": router.truncate_layers,
                "lambda": lambda,
                "latencyMs": latency_ms,
            }))?
        )?;
        return Ok(());
    }
    writeln!(
        out,
        "Selected: {} (truncate={} layers, lambda={:.3}, {:.2} ms)",
        pred.selected_model, router.truncate_layers, lambda, latency_ms
    )?;
    for (i, spec) in router.models.iter().enumerate() {
        let marker = if i == pred.selected_index { "*" } else { " " };
        writeln!(
            out,
            "  {marker} {:<24} prob={:.4}  cost={:.3}  utility={:+.4}",
            spec.name,
            pred.probabilities.get(i).copied().unwrap_or(0.0),
            spec.cost,
            pred.utilities.get(i).copied().unwrap_or(0.0),
        )?;
    }
    Ok(())
}

#[cfg(feature = "asr")]
#[derive(Debug, serde::Deserialize)]
struct AsrPairRecord {
    audio: String,
    text: String,
}

#[cfg(feature = "asr")]
#[allow(clippy::disallowed_methods)]
pub(super) fn run_train_asr(args: TrainAsrArgs) -> Result<()> {
    use std::str::FromStr as _;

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
pub(super) fn run_train_asr(_args: TrainAsrArgs) -> Result<()> {
    bail!("`tensa train asr` requires the `asr` Cargo feature")
}
