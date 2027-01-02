//! High-concurrency offline JSONL batch inference CLI (`tensa batch-infer`) backed by
//! [`tensa_lm_train::ContinuousBatchEngine`] (`clade:RFC-172`, `clade:DES-581`).
//!
//! Supports:
//! - Generic dense Causal LMs (`mistral`, `llama`, `qwen2`, `qwen3`, `gemma*`, `hunyuan`) across
//!   BF16 / Q8 / Q4 / DynamicQ4 weights and BF16 / FP8 E4M3 paged KV cache.
//! - Automatic Hugging Face Hub download (`owner/repo`) or local checkpoint directory.
//! - Resumable JSONL streaming output (`--resume` truncates partial crash tails and deduplicates
//!   exact record IDs).
//! - CTTP v1 `@@colt-metric` real-time progress reporting (`--metric-colt`) and periodic durable
//!   checkpointing (`--checkpoint-every`) with optional Hugging Face Hub dataset upload
//!   (`--push-to-hub`).
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    io::{self, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use clap::Args;
use tensa::ops::{PagedInferBackend, TrainBackend};
use tensa_core::Backend;
use tensa_lm_train::{
    BatchInferColtMetric, BatchJsonlOutputRecord, BatchRequest, CausalLmModel,
    ContinuousBatchConfig, ContinuousBatchEngine, KvCacheDType, ResumableJsonlWriter,
    SamplingParams, format_batch_infer_colt_metric, load_batch_jsonl_inputs,
    prepare_resumable_jsonl_output,
};

use crate::{
    hf_hub_io::{PushHubOptions, push_to_hf_hub_blocking, require_hf_token},
    hub::DEFAULT_HF_ENDPOINT,
    train::{parse_lm_quant, resolve_causal_lm_dir},
};

const COLT_METRIC_INTERVAL_SECS: f64 = 5.0;

/// CLI arguments for `tensa batch-infer`.
#[derive(Debug, Args)]
pub struct BatchInferArgs {
    /// Local Hugging Face checkpoint directory, preset, or Hub `owner/repo` ID.
    #[arg(long)]
    pub model: String,
    /// Input JSONL dataset path.
    #[arg(long)]
    pub input: PathBuf,
    /// Input JSON field containing the prompt string (ignored when `--messages-field` is set).
    #[arg(long, default_value = "prompt")]
    pub prompt_field: String,
    /// Optional input JSON field containing OpenAI-style `[{role, content}]` chat messages
    /// formatted through the checkpoint's native `chat_template`.
    #[arg(long)]
    pub messages_field: Option<String>,
    /// Input & output JSON field used as the unique record identifier for deduplication/resume.
    #[arg(long, default_value = "id")]
    pub id_field: String,
    /// Output JSON field name storing generated text.
    #[arg(long, default_value = "output")]
    pub output_field: String,
    /// Output JSONL file path.
    #[arg(long)]
    pub output: PathBuf,
    /// Resume from an existing output JSONL (truncates corrupted partial tail and skips completed
    /// record IDs).
    #[arg(long)]
    pub resume: bool,
    /// Model weight precision (`bf16`, `q8`, `q4`, or `dynamic_q4`).
    #[arg(long, default_value = "bf16")]
    pub dtype: String,
    /// Quantization group size when `--dtype` is `q8`, `q4`, or `dynamic_q4`.
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Physical paged KV-cache precision (`bf16` or `fp8`).
    #[arg(long, default_value = "bf16")]
    pub kv_dtype: String,
    /// Maximum newly generated tokens per prompt.
    #[arg(long, default_value_t = 256)]
    pub max_tokens: usize,
    /// Maximum total context length (`prompt + completion`) supported per sequence.
    #[arg(long)]
    pub max_model_len: Option<usize>,
    /// Sampling temperature (`0.0` = greedy GPU argmax with zero full-vocab D2H copy).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,
    /// Nucleus sampling cumulative probability cutoff (`1.0` disables top-p).
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,
    /// Top-k sampling cutoff (`0` disables top-k).
    #[arg(long, default_value_t = 0)]
    pub top_k: usize,
    /// Base RNG seed for stochastic sampling.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Additional stop token IDs (repeatable; defaults to `config.json` `eos_token_id` when
    /// omitted).
    #[arg(long = "stop-token-id")]
    pub stop_token_ids: Vec<u32>,
    /// Fraction of GPU memory allocated to model + paged KV pool (`0.05..=0.98`).
    #[arg(long, default_value_t = 0.88)]
    pub gpu_memory_utilization: f32,
    /// Maximum concurrent sequences in continuous batching (`1..=1024`; auto-selects `512` on
    /// `>= 64 GiB` GPUs, `256` on `>= 28 GiB` GPUs, and `128` otherwise when omitted).
    #[arg(long)]
    pub max_num_seqs: Option<usize>,
    /// Maximum packed tokens per Chunked Prefill step.
    #[arg(long, default_value_t = 4096)]
    pub max_num_batched_tokens: usize,
    /// Disable BLAKE3 Radix Prefix Cache sharing across prompts.
    #[arg(long)]
    pub no_prefix_cache: bool,
    /// Compute device (`auto`, `cpu`, `metal`, or `cuda`).
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Emit CTTP v1 `@@colt-metric` JSON progress lines to stdout (flushed every 5s & checkpoint).
    #[arg(long)]
    pub metric_colt: bool,
    /// Flush + `sync_data()` output JSONL (and optionally push to Hub) every N completed records.
    #[arg(long, default_value_t = 5000)]
    pub checkpoint_every: usize,
    /// Optional Hugging Face dataset repository (`owner/name`) to upload output JSONL to on
    /// checkpoints and completion (uses `HF_TOKEN`).
    #[arg(long)]
    pub push_to_hub: Option<String>,
    /// Create the Hugging Face dataset repository as private when `--push-to-hub` is set.
    #[arg(long)]
    pub private: bool,
}

fn parse_kv_dtype(raw: &str) -> Result<KvCacheDType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(KvCacheDType::Bf16),
        "fp8" | "fp8_e4m3" | "e4m3" => Ok(KvCacheDType::Fp8E4M3),
        other => bail!("invalid --kv-dtype `{other}`: expected `bf16` or `fp8`"),
    }
}

/// Runs `tensa batch-infer` on the selected backend (`auto`, `cpu`, `metal`, or `cuda`).
pub fn run_batch_infer(args: BatchInferArgs) -> Result<()> {
    let device = args.device.trim().to_ascii_lowercase();
    match device.as_str() {
        "cpu" => {
            let dev = Arc::new(tensa::cpu::CpuContext::new());
            run_batch_infer_on_backend(dev, &args)
        }
        "auto" => {
            let dev = Arc::new(
                tensa::DefaultBackend::open()
                    .context("failed to initialize default GPU backend for batch-infer")?,
            );
            run_batch_infer_on_backend(dev, &args)
        }
        #[cfg(target_os = "macos")]
        "metal" => {
            let dev = Arc::new(
                tensa::metal::MetalContext::new()
                    .context("failed to initialize Metal backend for batch-infer")?,
            );
            run_batch_infer_on_backend(dev, &args)
        }
        #[cfg(feature = "cuda")]
        "cuda" => {
            let dev = Arc::new(
                tensa::cuda::CudaContext::with_ordinal(0)
                    .context("failed to initialize CUDA backend for batch-infer")?,
            );
            run_batch_infer_on_backend(dev, &args)
        }
        other => {
            bail!("unsupported --device `{other}` on this build (expected auto|cpu|metal|cuda)")
        }
    }
}

fn emit_colt_metric(enabled: bool, metric: &BatchInferColtMetric<'_>) {
    if !enabled {
        return;
    }
    let line = format_batch_infer_colt_metric(metric);
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn maybe_push_output_to_hub(args: &BatchInferArgs, completed: usize, total: usize) -> Result<()> {
    let Some(ref repo_id) = args.push_to_hub else {
        return Ok(());
    };
    let token = require_hf_token("HF_TOKEN")?;
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
    let report = push_to_hf_hub_blocking(&PushHubOptions {
        source_path: args.output.clone(),
        repo_id: repo_id.clone(),
        is_dataset: true,
        private: args.private,
        commit_message: format!("tensa batch-infer checkpoint ({completed}/{total})"),
        endpoint,
        token,
    })?;
    let mut stderr = io::stderr().lock();
    let _ = writeln!(
        stderr,
        "[tensa batch-infer] pushed checkpoint ({completed}/{total}) -> {}",
        report.repo_url
    );
    Ok(())
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_batch_infer_on_backend<B: TrainBackend + PagedInferBackend>(
    dev: Arc<B>,
    args: &BatchInferArgs,
) -> Result<()> {
    if args.max_tokens == 0 {
        bail!("--max-tokens must be >= 1");
    }
    if !args.temperature.is_finite() || args.temperature < 0.0 {
        bail!("--temperature must be finite and >= 0.0");
    }
    if !args.top_p.is_finite() || !(0.0..=1.0).contains(&args.top_p) || args.top_p == 0.0 {
        bail!("--top-p must be in (0.0, 1.0]");
    }

    let quant_mode = parse_lm_quant(&args.dtype, args.group_size)?;
    let kv_dtype = parse_kv_dtype(&args.kv_dtype)?;

    // 1. Resume recovery (truncates partial tail & collects completed IDs)
    let recovery = if args.resume {
        prepare_resumable_jsonl_output(&args.output, &args.id_field)?
    } else {
        Default::default()
    };
    let resumed_count = recovery.completed_ids.len();
    if args.resume && (resumed_count > 0 || recovery.truncated_tail_bytes > 0) {
        let mut stderr = io::stderr().lock();
        writeln!(
            stderr,
            "[tensa batch-infer] resumed {}: {} completed records kept, {} corrupted tail bytes \
             truncated",
            args.output.display(),
            resumed_count,
            recovery.truncated_tail_bytes
        )?;
    }

    let (pending_records, total_records) = load_batch_jsonl_inputs(
        &args.input,
        &args.prompt_field,
        args.messages_field.as_deref(),
        &args.id_field,
        &recovery.completed_ids,
    )?;

    if pending_records.is_empty() {
        emit_colt_metric(
            args.metric_colt,
            &BatchInferColtMetric {
                phase: "done",
                completed: total_records,
                total: total_records,
                tok_per_sec: 0.0,
                req_per_sec: 0.0,
                eta_s: Some(0.0),
                prefix_hit_rate: 0.0,
                active_blocks: 0,
                free_blocks: 0,
            },
        );
        let mut stderr = io::stderr().lock();
        writeln!(
            stderr,
            "[tensa batch-infer] all {total_records} records already completed in {}",
            args.output.display()
        )?;
        return Ok(());
    }

    emit_colt_metric(
        args.metric_colt,
        &BatchInferColtMetric {
            phase: "load",
            completed: resumed_count,
            total: total_records,
            tok_per_sec: 0.0,
            req_per_sec: 0.0,
            eta_s: None,
            prefix_hit_rate: 0.0,
            active_blocks: 0,
            free_blocks: 0,
        },
    );

    // 2. Load model & allocate ContinuousBatchEngine
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let max_num_seqs = args.max_num_seqs.unwrap_or_else(|| {
        let ws_gib = dev.recommended_max_working_set_bytes() / (1024 * 1024 * 1024);
        if ws_gib >= 64 {
            512
        } else if ws_gib >= 28 {
            256
        } else {
            128
        }
    });
    let max_num_batched_tokens = args
        .max_num_batched_tokens
        .max(max_num_seqs.saturating_mul(8));
    let model = Arc::new(CausalLmModel::load_with_quant(dev, &model_dir, quant_mode)?);
    let max_model_len = args
        .max_model_len
        .unwrap_or_else(|| model.config.max_position_embeddings.min(8192));

    let mut engine = ContinuousBatchEngine::new(
        Arc::clone(&model),
        ContinuousBatchConfig {
            max_num_seqs,
            max_num_batched_tokens,
            max_model_len,
            gpu_memory_utilization: args.gpu_memory_utilization,
            kv_dtype,
            enable_prefix_cache: !args.no_prefix_cache,
            enable_cuda_graph_buckets: true,
            explicit_num_blocks: None,
            ..ContinuousBatchConfig::default()
        },
    )?;

    let mut writer = ResumableJsonlWriter::open(
        &args.output,
        args.id_field.clone(),
        args.output_field.clone(),
        args.resume && args.output.exists(),
        args.checkpoint_every,
    )?;

    let stop_ids = if args.stop_token_ids.is_empty() {
        model.config.eos_token_ids.clone()
    } else {
        args.stop_token_ids.clone()
    };

    // 3. Stream submissions in bounded chunks so 300K+ prompt datasets stay low-RAM on CPU while
    //    keeping the GPU scheduler 100% saturated (`2 * max_num_seqs` in-flight horizon).
    let submit_horizon = max_num_seqs.saturating_mul(2).max(16);
    let mut record_iter = pending_records.into_iter().enumerate();
    let mut id_map: HashMap<u64, String> = HashMap::with_capacity(submit_horizon);

    let t_start = Instant::now();
    let mut last_metric_t = Instant::now();
    let mut newly_completed = 0_usize;
    let mut generated_tokens = 0_u64;

    let mut submit_next =
        |eng: &mut ContinuousBatchEngine<B>, map: &mut HashMap<u64, String>| -> Result<bool> {
            let Some((idx, rec)) = record_iter.next() else {
                return Ok(false);
            };
            let prompt_ids = if let Some(msgs) = rec.messages {
                model
                    .chat_template()
                    .encode_generation_prompt(model.tokenizer(), &msgs)?
            } else {
                let prompt = rec.prompt.as_deref().unwrap_or_default();
                let enc = model.tokenizer().encode(prompt, true).map_err(|e| {
                    anyhow::anyhow!("tokenizer encode failed for `{}`: {e}", rec.id)
                })?;
                enc.get_ids().to_vec()
            };
            if prompt_ids.is_empty() {
                bail!("record `{}` tokenized to 0 tokens", rec.id);
            }
            let max_room = max_model_len.saturating_sub(prompt_ids.len());
            if max_room == 0 {
                bail!(
                    "record `{}` prompt length ({}) >= max_model_len ({max_model_len})",
                    rec.id,
                    prompt_ids.len()
                );
            }
            let req_id = eng.submit(BatchRequest {
                prompt_ids,
                params: SamplingParams {
                    max_new_tokens: args.max_tokens.min(max_room),
                    temperature: args.temperature,
                    top_k: args.top_k,
                    top_p: args.top_p,
                    stop_token_ids: stop_ids.clone(),
                },
                seed: args.seed.wrapping_add(idx as u64),
            })?;
            map.insert(req_id, rec.id);
            Ok(true)
        };

    // Prime initial submission horizon
    while id_map.len() < submit_horizon {
        if !submit_next(&mut engine, &mut id_map)? {
            break;
        }
    }

    while engine.has_pending() {
        let finished = engine.step_with_callback(|_, _| true)?;
        for item in finished {
            let rec_id = id_map
                .remove(&item.request_id)
                .unwrap_or_else(|| item.request_id.to_string());
            let decoded = model
                .tokenizer()
                .decode(&item.completion_ids, true)
                .map_err(|e| anyhow::anyhow!("tokenizer decode failed for `{rec_id}`: {e}"))?;
            generated_tokens = generated_tokens.saturating_add(item.completion_ids.len() as u64);
            newly_completed += 1;

            let synced = writer.write_record(&BatchJsonlOutputRecord {
                id: rec_id,
                output: decoded,
                prompt_tokens: item.prompt_ids.len(),
                completion_tokens: item.completion_ids.len(),
                finish_reason: item.finish_reason.as_str().to_owned(),
            })?;

            if synced {
                let done_total = resumed_count + newly_completed;
                let st = engine.stats();
                let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
                let req_s = newly_completed as f64 / elapsed;
                let remaining = total_records.saturating_sub(done_total);
                let eta = (req_s > 0.0).then(|| remaining as f64 / req_s);
                emit_colt_metric(
                    args.metric_colt,
                    &BatchInferColtMetric {
                        phase: "checkpoint",
                        completed: done_total,
                        total: total_records,
                        tok_per_sec: generated_tokens as f64 / elapsed,
                        req_per_sec: req_s,
                        eta_s: eta,
                        prefix_hit_rate: st.kv.prefix_hit_rate(),
                        active_blocks: st.kv.active_blocks,
                        free_blocks: st.kv.free_blocks,
                    },
                );
                maybe_push_output_to_hub(args, done_total, total_records)?;
                last_metric_t = Instant::now();
            }
        }

        // Refill waiting horizon
        while id_map.len() < submit_horizon {
            if !submit_next(&mut engine, &mut id_map)? {
                break;
            }
        }

        if args.metric_colt && last_metric_t.elapsed().as_secs_f64() >= COLT_METRIC_INTERVAL_SECS {
            let done_total = resumed_count + newly_completed;
            let st = engine.stats();
            let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
            let req_s = newly_completed as f64 / elapsed;
            let remaining = total_records.saturating_sub(done_total);
            let eta = (req_s > 0.0).then(|| remaining as f64 / req_s);
            emit_colt_metric(
                true,
                &BatchInferColtMetric {
                    phase: "infer",
                    completed: done_total,
                    total: total_records,
                    tok_per_sec: generated_tokens as f64 / elapsed,
                    req_per_sec: req_s,
                    eta_s: eta,
                    prefix_hit_rate: st.kv.prefix_hit_rate(),
                    active_blocks: st.kv.active_blocks,
                    free_blocks: st.kv.free_blocks,
                },
            );
            last_metric_t = Instant::now();
        }
    }

    writer.sync_checkpoint()?;
    engine.kv_cache().assert_invariants()?;

    let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
    let done_total = resumed_count + newly_completed;
    let tok_s = generated_tokens as f64 / elapsed;
    let req_s = newly_completed as f64 / elapsed;
    let st = engine.stats();

    maybe_push_output_to_hub(args, done_total, total_records)?;
    emit_colt_metric(
        args.metric_colt,
        &BatchInferColtMetric {
            phase: "done",
            completed: done_total,
            total: total_records,
            tok_per_sec: tok_s,
            req_per_sec: req_s,
            eta_s: Some(0.0),
            prefix_hit_rate: st.kv.prefix_hit_rate(),
            active_blocks: st.kv.active_blocks,
            free_blocks: st.kv.free_blocks,
        },
    );

    let mut stderr = io::stderr().lock();
    writeln!(
        stderr,
        "[tensa batch-infer] completed {newly_completed} new ({done_total}/{total_records} total) \
         in {elapsed:.2}s | {tok_s:.1} tok/s | {req_s:.2} req/s | prefix hit rate {:.1}% | \
         output: {}",
        st.kv.prefix_hit_rate() * 100.0,
        args.output.display()
    )?;
    Ok(())
}
