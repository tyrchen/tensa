//! Offline high-concurrency `ContinuousBatchEngine` benchmark runner (`tensa bench batch`).
#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufWriter, Write as _},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use serde_json::json;
use tensa::ops::{PagedInferBackend, TrainBackend};
use tensa_core::Backend;
use tensa_lm_train::{
    BatchRequest, CausalLmModel, ContinuousBatchConfig, ContinuousBatchEngine, KvCacheDType,
    SamplingParams, load_batch_jsonl_inputs,
};

use super::{BenchBatchArgs, report::BatchBenchMetrics};
use crate::train::{parse_lm_quant, resolve_causal_lm_dir};

const BATCH_TOPICS: &[&str] = &[
    "block-paged KV cache allocation with RAII leases",
    "SM80 Tensor Core FlashAttention-2 tiling and SRAM swizzling",
    "FP8 E4M3 per-token-head quantization error bounds",
    "copy-on-write BLAKE3 radix prefix trees for shared system prompts",
    "1-step asynchronous double-buffered GPU decode pipelines",
    "CUDA Graph bucket alignment and zero-side-effect slot padding",
    "Split-KV FlashDecoding occupancy on wide multi-SM GPUs",
    "chunked prefill scheduling and memory-guard backpressure",
];

/// RAII temporary directory removed automatically on drop (used exclusively inside
/// `tokio::task::spawn_blocking`).
struct TempBenchDir(PathBuf);

impl TempBenchDir {
    #[allow(clippy::disallowed_methods)]
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("tensa-bench-batch-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create temp bench dir `{}`", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for TempBenchDir {
    #[allow(clippy::disallowed_methods)]
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn parse_kv_dtype(raw: &str) -> Result<KvCacheDType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(KvCacheDType::Bf16),
        "fp8" | "fp8_e4m3" | "e4m3" => Ok(KvCacheDType::Fp8E4M3),
        other => bail!("invalid --kv-dtype `{other}`: expected `bf16` or `fp8`"),
    }
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn write_deterministic_prompts_jsonl(path: &PathBuf, num_prompts: usize) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("failed to create temp prompts file `{}`", path.display()))?;
    let mut writer = BufWriter::new(file);
    for i in 0..num_prompts {
        let topic = BATCH_TOPICS[i % BATCH_TOPICS.len()];
        let prompt = format!(
            "Task #{i:04} (case {}): Give a precise, technical explanation of {topic} and list \
             three concrete engineering invariants.",
            i.wrapping_mul(17).wrapping_add(3)
        );
        let rec = json!({ "id": format!("bench-{i:05}"), "prompt": prompt });
        writeln!(writer, "{rec}")?;
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn run_bench_batch(args: BenchBatchArgs) -> Result<BatchBenchMetrics> {
    let device = args.device.trim().to_ascii_lowercase();
    match device.as_str() {
        "cpu" => {
            let dev = Arc::new(tensa::cpu::CpuContext::new());
            run_bench_batch_on_backend(dev, &args)
        }
        "auto" => {
            let dev = Arc::new(
                tensa::DefaultBackend::open()
                    .context("failed to initialize default GPU backend for bench batch")?,
            );
            run_bench_batch_on_backend(dev, &args)
        }
        #[cfg(target_os = "macos")]
        "metal" => {
            let dev = Arc::new(
                tensa::metal::MetalContext::new()
                    .context("failed to initialize Metal backend for bench batch")?,
            );
            run_bench_batch_on_backend(dev, &args)
        }
        #[cfg(feature = "cuda")]
        "cuda" => {
            let dev = Arc::new(
                tensa::cuda::CudaContext::with_ordinal(0)
                    .context("failed to initialize CUDA backend for bench batch")?,
            );
            run_bench_batch_on_backend(dev, &args)
        }
        other => {
            bail!("unsupported --device `{other}` on this build (expected auto|cpu|metal|cuda)")
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_bench_batch_on_backend<B: TrainBackend + PagedInferBackend>(
    dev: Arc<B>,
    args: &BenchBatchArgs,
) -> Result<BatchBenchMetrics> {
    if args.num_prompts == 0 {
        bail!("--num-prompts must be >= 1");
    }
    if args.max_tokens == 0 {
        bail!("--max-tokens must be >= 1");
    }

    let quant_mode = parse_lm_quant(&args.dtype, args.group_size)?;
    let kv_dtype = parse_kv_dtype(&args.kv_dtype)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;

    let tmp_dir = TempBenchDir::create()?;
    let prompts_path = tmp_dir.0.join("prompts.jsonl");
    write_deterministic_prompts_jsonl(&prompts_path, args.num_prompts)?;
    let (records, _) =
        load_batch_jsonl_inputs(&prompts_path, "prompt", None, "id", &HashSet::new())?;

    let device_label = format!("{} ({})", B::NAME, dev.device_name());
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
    let max_num_batched_tokens = 4096_usize.max(max_num_seqs.saturating_mul(8));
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
            enable_prefix_cache: true,
            enable_cuda_graph_buckets: true,
            explicit_num_blocks: None,
            ..ContinuousBatchConfig::default()
        },
    )?;

    let stop_ids = model.config.eos_token_ids.clone();
    let mut requests = Vec::with_capacity(records.len());
    for (idx, rec) in records.into_iter().enumerate() {
        let prompt = rec.prompt.unwrap_or_default();
        let enc = model
            .tokenizer()
            .encode(prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed for `{}`: {e}", rec.id))?;
        let prompt_ids = enc.get_ids().to_vec();
        let max_room = max_model_len.saturating_sub(prompt_ids.len());
        if prompt_ids.is_empty() || max_room == 0 {
            bail!("generated prompt `{}` has invalid token length", rec.id);
        }
        requests.push(BatchRequest {
            prompt_ids,
            params: SamplingParams {
                max_new_tokens: args.max_tokens.min(max_room),
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: stop_ids.clone(),
            },
            seed: 42 + idx as u64,
        });
    }

    // One tiny warmup pass to compile pipelines before timing.
    if let Some(first) = requests.first() {
        let mut warm_req = first.clone();
        warm_req.params.max_new_tokens = warm_req.params.max_new_tokens.min(4);
        let _ = engine.run_all(vec![warm_req])?;
        engine.kv_cache().clear_prefix_cache();
    }

    let t0 = Instant::now();
    let completed = engine.run_all(requests)?;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);

    let total_prompt_tokens: u64 = completed.iter().map(|c| c.prompt_ids.len() as u64).sum();
    let total_completion_tokens: u64 = completed
        .iter()
        .map(|c| c.completion_ids.len() as u64)
        .sum();
    let st = engine.stats();
    let metrics = BatchBenchMetrics {
        model: args.model.clone(),
        device: device_label,
        dtype: args.dtype.clone(),
        kv_dtype: args.kv_dtype.clone(),
        num_prompts: completed.len(),
        max_tokens: args.max_tokens,
        max_num_seqs: engine.config().max_num_seqs,
        kv_blocks_total: st.kv.total_blocks,
        total_prompt_tokens,
        total_completion_tokens,
        elapsed_s,
        agg_tok_s: total_completion_tokens as f64 / elapsed_s,
        req_per_sec: completed.len() as f64 / elapsed_s,
        prefix_hit_rate: st.kv.prefix_hit_rate(),
    };
    Ok(metrics)
}
