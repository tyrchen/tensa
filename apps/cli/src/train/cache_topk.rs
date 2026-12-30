//! Generic offline Top-K teacher log-probability cache extractor (`tensa train cache-topk`).
//!
//! Loads any supported teacher checkpoint (`CausalLmModel`, `Qwen4` MoE, or `Gemma4`), runs
//! causal forward over every example in `--data`, and streams one [`OfflineTopkRecord`] JSONL
//! line per sequence containing exact temperature-scaled `log_softmax(logits / T)` top-K entries.
//!
//! Supports optional `--student-tokenizer` (so `inputIds` keys match `run_train_distill_v2`
//! byte-for-byte) and optional `--vocab-map` (for cross-vocabulary teacher-to-student mapping).
#![forbid(unsafe_code)]

use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use clap::Args;
use tensa_core::Backend;
use tensa_lm_train::{
    BaseQuantMode as LmQuantMode, CausalExample, CausalLmConfig, CausalLmModel, ChatTemplate,
    OfflineTopkRecord, TeacherForwardScratch, VocabIndexMap,
    extract_teacher_topk_with_scratch_1mib, format_colt_metric_line, load_sft_dataset,
};
use tokenizers::Tokenizer;

use super::{parse_lm_quant, resolve_causal_lm_dir};
use crate::hf_hub_io::resolve_dataset_input;

/// Arguments for `tensa train cache-topk` (offline Top-K teacher logprobs extractor).
#[derive(Debug, Args)]
pub struct TrainCacheTopkArgs {
    /// Teacher checkpoint directory, preset (`qwen3-1.7b`, `qwen4-35b-a3b`, `gemma4-e2b-4bit`,
    /// ...), or HF `owner/repo`. Auto-detects `model_type` from `config.json`.
    #[arg(long)]
    pub model: String,
    /// Input dataset JSONL (`{"text": ...}`, `{"messages": ...}`, or `{"prompt": ...,
    /// "completion": ...}`).
    #[arg(long)]
    pub data: PathBuf,
    /// Optional student checkpoint directory or `tokenizer.json` path. When provided, tokenizes
    /// `--data` with the student tokenizer/chat-template so `inputIds` keys match
    /// `tensa train run` / `tensa train distill` exactly.
    #[arg(long)]
    pub student_tokenizer: Option<PathBuf>,
    /// Optional path to a generic JSON `VocabIndexMap` (`student_id -> teacher_id`). Maps
    /// student `inputIds` to teacher IDs before forward and maps extracted Top-K IDs back into
    /// student vocabulary space (`topkIdsInStudentVocab: true`) so downstream offline
    /// distillation works seamlessly with or without `vocabMapPath`.
    #[arg(long)]
    pub vocab_map: Option<PathBuf>,
    /// Output JSONL file receiving one `OfflineTopkRecord` per sequence.
    #[arg(long, short)]
    pub out: PathBuf,
    /// Number of Top-K teacher entries retained per token position (`1..=128`).
    #[arg(long, default_value_t = 64)]
    pub top_k: usize,
    /// Softmax temperature `T > 0` applied before `log_softmax(logits / T)`.
    #[arg(long, default_value_t = 1.5)]
    pub temperature: f32,
    /// Maximum sequence length in tokens (must match student training `max_seq_len`).
    #[arg(long, default_value_t = 128)]
    pub max_seq_len: usize,
    /// Teacher weight quantization (`bf16`, `q8`, `q4`, or `dynamic_q4`).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Optional cap on number of examples extracted.
    #[arg(long)]
    pub max_examples: Option<usize>,
    /// Optional system prompt prepended consistently during dataset tokenization.
    #[arg(long)]
    pub system: Option<String>,
}

/// Auto-detected teacher engine family based on `config.json` `model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TeacherModelFamily {
    /// Standard dense Causal LM (`qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`,
    /// `gemma3`).
    CausalLm,
    /// Native Qwen4 MoE inference engine (`qwen4`, `qwen4_moe`, `qwen3_5_moe`, `qwen3_5`).
    Qwen4,
    /// Native Gemma4 Dense/Multimodal backbone (`gemma4`, `gemma4_text`).
    Gemma4,
}

/// Detects the concrete [`TeacherModelFamily`] from `model_dir/config.json`.
#[allow(clippy::disallowed_methods)]
pub(crate) fn detect_teacher_model_family(model_dir: &Path) -> Result<TeacherModelFamily> {
    let cfg_path = model_dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read `{}`", cfg_path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in `{}`", cfg_path.display()))?;
    let raw_type = val
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            val.get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .and_then(serde_json::Value::as_str)
        })
        .unwrap_or("");
    Ok(classify_model_type(raw_type))
}

pub(crate) fn classify_model_type(raw_type: &str) -> TeacherModelFamily {
    match raw_type.trim().to_ascii_lowercase().as_str() {
        "qwen4" | "qwen4_moe" | "qwen3_5_moe" | "qwen3_5" => TeacherModelFamily::Qwen4,
        "gemma4" | "gemma4_text" => TeacherModelFamily::Gemma4,
        _ => TeacherModelFamily::CausalLm,
    }
}

#[allow(clippy::disallowed_methods)]
fn resolve_teacher_model_dir(spec: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_dir() && direct.join("config.json").is_file() {
        return Ok(direct);
    }
    if let Ok(resolved) = resolve_causal_lm_dir(spec) {
        return Ok(resolved);
    }
    let opts = crate::hub::HubOptions::from_env(None, false);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to initialize async runtime for model resolution")?;
    let resolved = rt
        .block_on(crate::hub::resolve_or_download_model(
            spec, None, None, &opts,
        ))
        .with_context(|| format!("failed to resolve teacher model `{spec}`"))?;
    Ok(resolved.model_dir)
}

#[allow(clippy::disallowed_methods)]
fn parse_first_eos_id(dir: &Path) -> Option<u32> {
    let cfg_path = dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let eos = val
        .get("eos_token_id")
        .or_else(|| val.get("text_config").and_then(|tc| tc.get("eos_token_id")))?;
    if let Some(id) = eos.as_u64() {
        return u32::try_from(id).ok();
    }
    eos.as_array()?
        .first()?
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
}

#[allow(clippy::disallowed_methods)]
fn load_tokenizer_and_template(
    student_tokenizer_opt: Option<&Path>,
    teacher_dir: &Path,
    system: Option<&str>,
) -> Result<(Tokenizer, ChatTemplate, Option<u32>)> {
    let (tok_path, base_dir) = match student_tokenizer_opt {
        Some(p) if p.is_dir() => (p.join("tokenizer.json"), p.to_path_buf()),
        Some(p) if p.is_file() => (
            p.to_path_buf(),
            p.parent().unwrap_or(teacher_dir).to_path_buf(),
        ),
        Some(p) => bail!(
            "--student-tokenizer `{}` does not exist as a directory or tokenizer.json file",
            p.display()
        ),
        None => (
            teacher_dir.join("tokenizer.json"),
            teacher_dir.to_path_buf(),
        ),
    };

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer `{}`: {e}", tok_path.display()))?;
    let template = ChatTemplate::load_from_dir(&base_dir).with_system_prompt(system);
    let eos = parse_first_eos_id(&base_dir).or_else(|| {
        CausalLmConfig::from_file(&base_dir.join("config.json"))
            .ok()
            .and_then(|c| c.eos_token_ids.first().copied())
    });
    Ok((tokenizer, template, eos))
}

fn map_student_ids_to_teacher(
    student_ids: &[u32],
    vocab_map: Option<&VocabIndexMap>,
    teacher_vocab_size: usize,
) -> Vec<u32> {
    let max_tid = teacher_vocab_size.saturating_sub(1) as u32;
    match vocab_map {
        Some(vm) => student_ids
            .iter()
            .map(|&sid| {
                vm.student_to_teacher
                    .get(sid as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0)
                    .min(max_tid)
            })
            .collect(),
        None => student_ids.iter().map(|&id| id.min(max_tid)).collect(),
    }
}

fn remap_teacher_topk_to_student(
    raw_ids: Vec<u32>,
    raw_lps: Vec<f32>,
    vocab_map: Option<&VocabIndexMap>,
) -> (Vec<u32>, Vec<f32>, bool) {
    let Some(vm) = vocab_map else {
        return (raw_ids, raw_lps, false);
    };
    let t2s = vm.to_teacher_to_student_u32();
    let mut mapped_ids = Vec::with_capacity(raw_ids.len());
    let mut mapped_lps = Vec::with_capacity(raw_lps.len());
    for (tid, lp) in raw_ids.into_iter().zip(raw_lps) {
        let sid = if tid == u32::MAX {
            u32::MAX
        } else {
            t2s.get(tid as usize).copied().unwrap_or(u32::MAX)
        };
        mapped_ids.push(sid);
        mapped_lps.push(if sid == u32::MAX { -1e9_f32 } else { lp });
    }
    (mapped_ids, mapped_lps, true)
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn create_jsonl_writer(out_path: &Path) -> Result<BufWriter<File>> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent directory `{}`", parent.display()))?;
    }
    let file = File::create(out_path)
        .with_context(|| format!("failed to create output file `{}`", out_path.display()))?;
    Ok(BufWriter::new(file))
}

fn emit_progress(done: usize, total: usize) {
    if done == 1 || done == total || done.is_multiple_of(50) {
        let mut out = io::stdout().lock();
        let _ = writeln!(
            out,
            "{}",
            format_colt_metric_line("cache_topk", done, total, None, None, None)
        );
        let _ = out.flush();
    }
}

/// Extracts an offline Top-K JSONL cache from a [`CausalLmModel`] on any
/// [`tensa::ops::TrainBackend`] using the 1 MiB chunked teacher Top-K extraction path
/// (`renormalize_topk = false` so stored `topkLogprobs` are exact temperature-scaled
/// `log_softmax(logits / T)` values summing `<= 1.0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_causal_lm_topk_cache_to_jsonl<B: tensa::ops::TrainBackend>(
    dev: Arc<B>,
    teacher_dir: &Path,
    teacher_quant: LmQuantMode,
    examples: &[CausalExample],
    vocab_map: Option<&VocabIndexMap>,
    top_k: usize,
    temperature: f32,
    out_path: &Path,
) -> Result<usize> {
    let teacher = CausalLmModel::load_with_quant(Arc::clone(&dev), teacher_dir, teacher_quant)?;
    let distill_ops = dev.load_distill_ops()?;
    let softcap = teacher.config().final_logit_softcapping.unwrap_or(0.0);
    let max_s = examples
        .iter()
        .map(CausalExample::seq_len)
        .max()
        .unwrap_or(1)
        .max(16);
    let mut scratch = TeacherForwardScratch::allocate(dev.as_ref(), teacher.config(), max_s)?;
    let mut writer = create_jsonl_writer(out_path)?;
    let total = examples.len();
    let mut total_tokens = 0_usize;

    for (idx, ex) in examples.iter().enumerate() {
        let extracted = extract_teacher_topk_with_scratch_1mib(
            &teacher,
            &distill_ops,
            &mut scratch,
            &[ex],
            top_k,
            temperature,
            softcap,
            false,
            vocab_map,
        )?;
        let s = extracted.seq_len;
        let k = extracted.top_k;
        let mut raw_ids = vec![0_u8; s * k * 4];
        let mut raw_probs = vec![0_u8; s * k * 4];
        dev.read_device_bytes_at(&extracted.topk_ids, 0, &mut raw_ids)?;
        dev.read_device_bytes_at(&extracted.topk_probs, 0, &mut raw_probs)?;

        let mut topk_ids = Vec::with_capacity(s * k);
        let mut topk_logprobs = Vec::with_capacity(s * k);
        for (&id_bytes, &p_bytes) in raw_ids
            .as_chunks::<4>()
            .0
            .iter()
            .zip(raw_probs.as_chunks::<4>().0.iter())
        {
            let id = u32::from_le_bytes(id_bytes);
            let p = f32::from_le_bytes(p_bytes);
            topk_ids.push(id);
            let lp = if id == u32::MAX || !p.is_finite() || p <= 0.0 {
                -1e9_f32
            } else {
                p.clamp(1e-30, 1.0).ln().min(0.0)
            };
            topk_logprobs.push(lp);
        }

        let rec = OfflineTopkRecord {
            input_ids: ex.input_ids.clone(),
            topk_ids,
            topk_logprobs,
            top_k: k,
            temperature,
            topk_ids_in_student_vocab: vocab_map.is_some(),
        };
        serde_json::to_writer(&mut writer, &rec)?;
        writer.write_all(b"\n")?;
        total_tokens += s;
        emit_progress(idx + 1, total);
    }
    writer.flush()?;
    Ok(total_tokens)
}

#[cfg(feature = "qwen4")]
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn extract_qwen4_topk_cache_to_jsonl(
    teacher_dir: &Path,
    quant: &str,
    examples: &[CausalExample],
    vocab_map: Option<&VocabIndexMap>,
    top_k: usize,
    temperature: f32,
    out_path: &Path,
) -> Result<usize> {
    use tensa_qwen4::{
        core::{DenseBits, LmHeadBits},
        engine::{DefaultBackend as Qwen4DefaultBackend, ModelLoadOptions, Qwen4Model},
    };

    let (dense_bits, lm_head_bits) = match quant.trim().to_ascii_lowercase().as_str() {
        "bf16" | "q8" => (DenseBits::Native, LmHeadBits::Native),
        "q4" | "dynamic_q4" | "dq4" => (DenseBits::Bits4, LmHeadBits::Bits4),
        other => bail!(
            "invalid --quant `{other}` for Qwen4 teacher (expected `bf16`, `q8`, `q4`, or \
             `dynamic_q4`)"
        ),
    };
    let opts = ModelLoadOptions {
        dense_bits,
        lm_head_bits,
        include_mtp: false,
        ..ModelLoadOptions::default()
    };
    let model =
        Qwen4Model::<Qwen4DefaultBackend>::from_dir_with_load_options(teacher_dir, &opts)
            .with_context(|| format!("failed to load Qwen4 teacher `{}`", teacher_dir.display()))?;

    let teacher_vocab = model.vocab_size() as usize;
    let max_s = examples
        .iter()
        .map(CausalExample::seq_len)
        .max()
        .unwrap_or(1);
    let max_ctx = u32::try_from(max_s.saturating_add(16)).unwrap_or(4096);
    const QWEN4_LOGITS_CHUNK: usize = 16;
    let chunk_s = u32::try_from(max_s.clamp(1, QWEN4_LOGITS_CHUNK)).unwrap_or(1);
    let mut cache = model.new_cache(max_ctx)?;
    let scratch = model.new_logits_scratch(chunk_s, max_ctx)?;

    let mut writer = create_jsonl_writer(out_path)?;
    let total = examples.len();
    let mut total_tokens = 0_usize;

    for (idx, ex) in examples.iter().enumerate() {
        let teacher_ids = map_student_ids_to_teacher(&ex.input_ids, vocab_map, teacher_vocab);
        let (raw_ids, raw_lps) = model.prefill_topk_logprobs_with_cache(
            &teacher_ids,
            top_k,
            temperature,
            &mut cache,
            &scratch,
            QWEN4_LOGITS_CHUNK,
        )?;
        let (topk_ids, topk_logprobs, in_student_vocab) =
            remap_teacher_topk_to_student(raw_ids, raw_lps, vocab_map);
        let rec = OfflineTopkRecord {
            input_ids: ex.input_ids.clone(),
            topk_ids,
            topk_logprobs,
            top_k,
            temperature,
            topk_ids_in_student_vocab: in_student_vocab,
        };
        serde_json::to_writer(&mut writer, &rec)?;
        writer.write_all(b"\n")?;
        total_tokens += ex.seq_len();
        emit_progress(idx + 1, total);
    }
    writer.flush()?;
    Ok(total_tokens)
}

#[cfg(all(feature = "gemma4", any(target_os = "macos", feature = "cuda")))]
#[allow(clippy::too_many_arguments)]
fn extract_gemma4_topk_cache_to_jsonl(
    teacher_dir: &Path,
    quant: &str,
    group_size: u32,
    examples: &[CausalExample],
    vocab_map: Option<&VocabIndexMap>,
    top_k: usize,
    temperature: f32,
    out_path: &Path,
) -> Result<usize> {
    use tensa_gemma4_backbone::{BaseQuantMode as G4Quant, Gemma4Backbone, LoadOptions};

    let quant_mode = match quant.trim().to_ascii_lowercase().as_str() {
        "bf16" => G4Quant::Bf16,
        "q8" => G4Quant::Q8 { group_size },
        "q4" | "dynamic_q4" | "dq4" => G4Quant::Q4 { group_size },
        other => bail!(
            "invalid --quant `{other}` for Gemma4 teacher (expected `bf16`, `q8`, `q4`, or \
             `dynamic_q4`)"
        ),
    };
    let dev = Arc::new(
        tensa::DefaultBackend::open()
            .context("failed to initialize default GPU backend for Gemma4 teacher")?,
    );
    let mut load_opts = LoadOptions::default();
    load_opts.quant_mode = quant_mode;
    load_opts.load_vision = false;
    let backbone = Gemma4Backbone::load(dev, teacher_dir, load_opts)
        .with_context(|| format!("failed to load Gemma4 teacher `{}`", teacher_dir.display()))?;

    let teacher_vocab = backbone.config().text.vocab_size;
    let max_s = examples
        .iter()
        .map(CausalExample::seq_len)
        .max()
        .unwrap_or(1)
        .saturating_add(16);
    let mut kv = backbone.allocate_kv_cache(max_s.max(64), max_s.max(64))?;

    let mut writer = create_jsonl_writer(out_path)?;
    let total = examples.len();
    let mut total_tokens = 0_usize;

    for (idx, ex) in examples.iter().enumerate() {
        let teacher_ids = map_student_ids_to_teacher(&ex.input_ids, vocab_map, teacher_vocab);
        let (raw_ids, raw_lps) =
            backbone.prefill_topk_logprobs(&mut kv, &teacher_ids, top_k, temperature)?;
        let (topk_ids, topk_logprobs, in_student_vocab) =
            remap_teacher_topk_to_student(raw_ids, raw_lps, vocab_map);
        let rec = OfflineTopkRecord {
            input_ids: ex.input_ids.clone(),
            topk_ids,
            topk_logprobs,
            top_k,
            temperature,
            topk_ids_in_student_vocab: in_student_vocab,
        };
        serde_json::to_writer(&mut writer, &rec)?;
        writer.write_all(b"\n")?;
        total_tokens += ex.seq_len();
        emit_progress(idx + 1, total);
    }
    writer.flush()?;
    Ok(total_tokens)
}

/// Entrypoint for `tensa train cache-topk`.
#[allow(clippy::cast_precision_loss)]
pub(super) fn run_train_cache_topk(args: TrainCacheTopkArgs) -> Result<()> {
    if args.top_k == 0 || args.top_k > tensa::ops::DISTILL_MAX_TOP_K {
        bail!(
            "--top-k {} out of supported range 1..={}",
            args.top_k,
            tensa::ops::DISTILL_MAX_TOP_K
        );
    }
    if !args.temperature.is_finite() || args.temperature <= 0.0 {
        bail!("--temperature must be finite > 0, got {}", args.temperature);
    }
    let teacher_quant = parse_lm_quant(&args.quant, args.group_size)?;
    let teacher_dir = resolve_teacher_model_dir(&args.model)?;
    let family = detect_teacher_model_family(&teacher_dir)?;
    let data_path = resolve_dataset_input(&args.data.display().to_string())?;
    let vocab_map = args
        .vocab_map
        .as_deref()
        .map(VocabIndexMap::load_json)
        .transpose()?;

    let (tokenizer, template, eos) = load_tokenizer_and_template(
        args.student_tokenizer.as_deref(),
        &teacher_dir,
        args.system.as_deref(),
    )?;
    let mut examples = load_sft_dataset(&data_path, &tokenizer, &template, eos, args.max_seq_len)?;
    if let Some(limit) = args.max_examples
        && limit > 0
        && examples.len() > limit
    {
        examples.truncate(limit);
    }
    if examples.is_empty() {
        bail!(
            "dataset `{}` produced 0 examples for cache-topk",
            data_path.display()
        );
    }

    let t0 = Instant::now();
    let total_tokens = match family {
        TeacherModelFamily::Qwen4 => {
            #[cfg(feature = "qwen4")]
            {
                extract_qwen4_topk_cache_to_jsonl(
                    &teacher_dir,
                    &args.quant,
                    &examples,
                    vocab_map.as_ref(),
                    args.top_k,
                    args.temperature,
                    &args.out,
                )?
            }
            #[cfg(not(feature = "qwen4"))]
            {
                bail!(
                    "Qwen4 teacher cache extraction requires the `qwen4` Cargo feature (rebuild \
                     with `--features qwen4`)"
                );
            }
        }
        TeacherModelFamily::Gemma4 => {
            #[cfg(all(feature = "gemma4", any(target_os = "macos", feature = "cuda")))]
            {
                extract_gemma4_topk_cache_to_jsonl(
                    &teacher_dir,
                    &args.quant,
                    args.group_size,
                    &examples,
                    vocab_map.as_ref(),
                    args.top_k,
                    args.temperature,
                    &args.out,
                )?
            }
            #[cfg(not(all(feature = "gemma4", any(target_os = "macos", feature = "cuda"))))]
            {
                let dev = Arc::new(
                    tensa::DefaultBackend::open()
                        .context("failed to initialize compute backend for Gemma4 teacher")?,
                );
                extract_causal_lm_topk_cache_to_jsonl(
                    dev,
                    &teacher_dir,
                    teacher_quant,
                    &examples,
                    vocab_map.as_ref(),
                    args.top_k,
                    args.temperature,
                    &args.out,
                )?
            }
        }
        TeacherModelFamily::CausalLm => {
            let dev = Arc::new(
                tensa::DefaultBackend::open()
                    .context("failed to initialize compute backend for teacher cache-topk")?,
            );
            extract_causal_lm_topk_cache_to_jsonl(
                dev,
                &teacher_dir,
                teacher_quant,
                &examples,
                vocab_map.as_ref(),
                args.top_k,
                args.temperature,
                &args.out,
            )?
        }
    };

    let elapsed_s = t0.elapsed().as_secs_f64();
    let tok_s = (total_tokens as f64) / elapsed_s.max(1e-6);
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "tensa train cache-topk | family={family:?} | quant={}(g={}) | examples={} | \
         tokens={total_tokens} | top_k={} | T={} | vocab_map={} | {elapsed_s:.2}s ({tok_s:.1} \
         tok/s) -> {}",
        args.quant,
        args.group_size,
        examples.len(),
        args.top_k,
        args.temperature,
        vocab_map.is_some(),
        args.out.display(),
    )?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use half::bf16;
    use safetensors::{Dtype as StDtype, tensor::TensorView};
    use tensa::{cpu::CpuContext, tensor::Device};
    use tensa_lm_train::{
        CausalFullConfig, CausalFullTrainer, ChunkedDistillConfig, OfflineTopkCacheTeacher,
        TeacherProvider,
    };

    use super::*;
    use crate::train::distill::{load_offline_topk_map, pack_offline_teacher_batch};

    fn write_tiny_causal_lm_dir(dir: &Path, vocab_size: usize, hidden: usize, seed: u64) {
        std::fs::create_dir_all(dir).expect("mkdir");
        let cfg = serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": hidden * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": hidden / 2,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "bos_token_id": 1,
            "eos_token_id": 2
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).expect("cfg json"),
        )
        .expect("write cfg");

        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<pad>".to_owned(), serde_json::json!(0));
        vocab_map.insert("<bos>".to_owned(), serde_json::json!(1));
        vocab_map.insert("<eos>".to_owned(), serde_json::json!(2));
        for i in 3..vocab_size {
            vocab_map.insert(format!("t{i}"), serde_json::json!(i));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": vocab_map,
                "unk_token": "<pad>"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec_pretty(&tok_json).expect("tok json"),
        )
        .expect("write tok");

        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_bf16 = || -> [u8; 2] {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1_u32 << 24) as f32;
            bf16::from_f32((u - 0.5) * 0.25).to_le_bytes()
        };
        let mut make_mat = |rows: usize, cols: usize| -> Vec<u8> {
            let mut buf = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                buf.extend_from_slice(&next_bf16());
            }
            buf
        };
        let ones = |n: usize| -> Vec<u8> {
            let b = bf16::from_f32(1.0).to_le_bytes();
            let mut buf = Vec::with_capacity(n * 2);
            for _ in 0..n {
                buf.extend_from_slice(&b);
            }
            buf
        };

        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_owned(),
            (vec![vocab_size, hidden], make_mat(vocab_size, hidden)),
        );
        tensors.insert("model.norm.weight".to_owned(), (vec![hidden], ones(hidden)));
        let p = "model.layers.0";
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            (vec![hidden], ones(hidden)),
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            (vec![hidden], ones(hidden)),
        );
        tensors.insert(
            format!("{p}.self_attn.q_proj.weight"),
            (vec![hidden, hidden], make_mat(hidden, hidden)),
        );
        tensors.insert(
            format!("{p}.self_attn.k_proj.weight"),
            (vec![hidden, hidden], make_mat(hidden, hidden)),
        );
        tensors.insert(
            format!("{p}.self_attn.v_proj.weight"),
            (vec![hidden, hidden], make_mat(hidden, hidden)),
        );
        tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            (vec![hidden, hidden], make_mat(hidden, hidden)),
        );
        tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            (vec![hidden / 2], ones(hidden / 2)),
        );
        tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            (vec![hidden / 2], ones(hidden / 2)),
        );
        tensors.insert(
            format!("{p}.mlp.gate_proj.weight"),
            (vec![hidden * 2, hidden], make_mat(hidden * 2, hidden)),
        );
        tensors.insert(
            format!("{p}.mlp.up_proj.weight"),
            (vec![hidden * 2, hidden], make_mat(hidden * 2, hidden)),
        );
        tensors.insert(
            format!("{p}.mlp.down_proj.weight"),
            (vec![hidden, hidden * 2], make_mat(hidden, hidden * 2)),
        );

        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .map(|(k, (shape, data))| {
                (
                    k.as_str(),
                    TensorView::new(StDtype::BF16, shape.clone(), data).expect("tv"),
                )
            })
            .collect();
        let bytes = safetensors::serialize(views, None).expect("serialize");
        std::fs::write(dir.join("model.safetensors"), bytes).expect("write st");
    }

    #[test]
    fn test_should_classify_teacher_model_families_from_model_type() {
        assert_eq!(classify_model_type("qwen3"), TeacherModelFamily::CausalLm);
        assert_eq!(classify_model_type("llama"), TeacherModelFamily::CausalLm);
        assert_eq!(classify_model_type("gemma3"), TeacherModelFamily::CausalLm);
        assert_eq!(classify_model_type("qwen4_moe"), TeacherModelFamily::Qwen4);
        assert_eq!(
            classify_model_type("qwen3_5_moe"),
            TeacherModelFamily::Qwen4
        );
        assert_eq!(classify_model_type("gemma4"), TeacherModelFamily::Gemma4);
        assert_eq!(
            classify_model_type("gemma4_text"),
            TeacherModelFamily::Gemma4
        );
    }

    #[test]
    fn test_should_extract_cache_topk_and_distill_with_100_percent_hit_and_cross_vocab_map() {
        let tmp = tempfile::tempdir().expect("tmp");
        let teacher_dir = tmp.path().join("teacher_v48");
        let student_dir = tmp.path().join("student_v32");
        write_tiny_causal_lm_dir(&teacher_dir, 48, 32, 101);
        write_tiny_causal_lm_dir(&student_dir, 32, 32, 202);

        // Cross-vocab map: student_vocab=32 -> teacher_vocab=48 (last 4 student IDs unmapped).
        let student_to_teacher: Vec<Option<u32>> = (0..32)
            .map(|sid| (sid < 28).then_some((sid + 4) as u32))
            .collect();
        let vocab_map = VocabIndexMap {
            student_vocab_size: 32,
            teacher_vocab_size: 48,
            student_to_teacher,
        };
        vocab_map.validate().expect("valid vocab map");

        // Build deterministic SFT JSONL tokenized with the student tokenizer.
        let data_path = tmp.path().join("train.jsonl");
        std::fs::write(
            &data_path,
            "{\"text\":\"t3 t4 t5 t6 t7 t8\"}\n{\"text\":\"t9 t10 t11 t12 t13 t14\"}\n",
        )
        .expect("write data");
        let (student_tok, student_tmpl, student_eos) =
            load_tokenizer_and_template(Some(&student_dir), &teacher_dir, None)
                .expect("load student tok");
        let examples = load_sft_dataset(&data_path, &student_tok, &student_tmpl, student_eos, 64)
            .expect("load sft");
        assert_eq!(examples.len(), 2);

        let cpu = Arc::new(CpuContext::new());
        let cache_path = tmp.path().join("teacher_topk.jsonl");
        let top_k = 8_usize;
        let temperature = 1.5_f32;
        let tokens = extract_causal_lm_topk_cache_to_jsonl(
            Arc::clone(&cpu),
            &teacher_dir,
            LmQuantMode::Bf16,
            &examples,
            Some(&vocab_map),
            top_k,
            temperature,
            &cache_path,
        )
        .expect("extract cache-topk");
        assert!(tokens > 0);

        // 1. Validate serialized logprob invariants (`<= 0.0`, sum(exp) <= 1.0) & 100% cache hit.
        let cache_map = load_offline_topk_map(&cache_path).expect("load offline map");
        assert_eq!(cache_map.len(), examples.len());
        for ex in &examples {
            let rec = cache_map
                .get(&ex.input_ids)
                .expect("100% cache hit on exact student input_ids");
            assert!(rec.topk_ids_in_student_vocab);
            assert_eq!(rec.top_k, top_k);
            let s = ex.seq_len();
            assert_eq!(rec.topk_ids.len(), s * top_k);
            assert_eq!(rec.topk_logprobs.len(), s * top_k);
            for r in 0..s {
                let mut prob_sum = 0.0_f64;
                for m in 0..top_k {
                    let id = rec.topk_ids[r * top_k + m];
                    let lp = rec.topk_logprobs[r * top_k + m];
                    assert!(lp.is_finite() && lp <= 1e-5, "non-logprob value {lp}");
                    if id != u32::MAX {
                        assert!((id as usize) < 32, "student ID out of bounds: {id}");
                        prob_sum += f64::from(lp.exp());
                    }
                }
                assert!(
                    prob_sum <= 1.0 + 1e-4,
                    "top-K exp(logprob) sum must be <= 1.0, got {prob_sum}"
                );
            }
        }

        // 2. Verify OfflineTopkCacheTeacher achieves 100% hit BOTH with and without vocab_map (no
        //    double-mapping!).
        let dev = Device::new(Arc::clone(&cpu)).expect("cpu device");
        let mut cache_teacher =
            OfflineTopkCacheTeacher::load_jsonl(dev, &cache_path).expect("load cache teacher");
        let ex0 = &examples[0];
        let b_no_vm = cache_teacher
            .topk_logprobs(
                &ex0.input_ids,
                &[0, ex0.seq_len() as u32],
                top_k,
                temperature,
                None,
            )
            .expect("topk without vocab_map");
        let b_with_vm = cache_teacher
            .topk_logprobs(
                &ex0.input_ids,
                &[0, ex0.seq_len() as u32],
                top_k,
                temperature,
                Some(&vocab_map),
            )
            .expect("topk with vocab_map");
        assert_eq!(
            b_no_vm.topk_ids.to_vec_i32().expect("ids0"),
            b_with_vm.topk_ids.to_vec_i32().expect("ids1"),
            "cache with topkIdsInStudentVocab=true must not double-map when vocabMapPath is set"
        );

        // 3. Verify end-to-end CausalFullTrainer offline distillation loss is finite and decreases!
        let student_model =
            CausalLmModel::load(Arc::clone(&cpu), &student_dir).expect("load student");
        let mut trainer =
            CausalFullTrainer::new(student_model, CausalFullConfig::default()).expect("trainer");
        trainer.ensure_distill_ops().expect("distill ops");
        let cfg_d = ChunkedDistillConfig {
            top_k,
            temperature,
            kl_weight: 0.7,
            sft_weight: 0.3,
            ..ChunkedDistillConfig::default()
        };
        let ex_refs: Vec<&CausalExample> = examples.iter().collect();
        let mut losses = Vec::new();
        for _ in 0..8 {
            trainer.zero_grad().expect("zero grad");
            let teacher_topk = pack_offline_teacher_batch(
                cpu.as_ref(),
                &cache_map,
                &ex_refs,
                top_k,
                Some(&vocab_map),
            )
            .expect("pack offline batch");
            let stats = trainer
                .forward_backward_distill_batch(
                    &ex_refs,
                    &teacher_topk,
                    None,
                    None,
                    &cfg_d,
                    1.0,
                    true,
                )
                .expect("distill step");
            assert!(
                stats.total_loss.is_finite() && stats.total_loss > 0.0,
                "loss must be positive finite, got {}",
                stats.total_loss
            );
            losses.push(stats.total_loss);
            let _ = trainer.optim_step(2e-2).expect("optim step");
        }
        assert!(
            losses.last().expect("last") < losses.first().expect("first"),
            "offline distillation loss must decrease: first={} last={}",
            losses[0],
            losses[losses.len() - 1]
        );
    }

    #[test]
    fn test_should_online_distill_bf16_student_from_q4_and_q8_quantized_teachers() {
        let tmp = tempfile::tempdir().expect("tmp");
        let teacher_dir = tmp.path().join("teacher_q");
        let student_dir = tmp.path().join("student_bf16");
        // hidden_size=64 ensures group_size=32 divides every linear weight cleanly.
        write_tiny_causal_lm_dir(&teacher_dir, 32, 64, 303);
        write_tiny_causal_lm_dir(&student_dir, 32, 64, 404);

        let data_path = tmp.path().join("train.jsonl");
        std::fs::write(
            &data_path,
            "{\"text\":\"t3 t4 t5 t6 t7 t8\"}\n{\"text\":\"t9 t10 t11 t12 t13 t14\"}\n",
        )
        .expect("write data");
        let (tok, tmpl, eos) =
            load_tokenizer_and_template(Some(&student_dir), &teacher_dir, None).expect("tok");
        let examples = load_sft_dataset(&data_path, &tok, &tmpl, eos, 64).expect("sft");
        let ex_refs: Vec<&CausalExample> = examples.iter().collect();

        let cpu = Arc::new(CpuContext::new());
        for teacher_quant in [
            LmQuantMode::Q4 { group_size: 32 },
            LmQuantMode::Q8 { group_size: 32 },
        ] {
            let teacher =
                CausalLmModel::load_with_quant(Arc::clone(&cpu), &teacher_dir, teacher_quant)
                    .expect("load quantized teacher");
            let mut t_scratch = TeacherForwardScratch::allocate(cpu.as_ref(), teacher.config(), 64)
                .expect("teacher scratch");
            let student =
                CausalLmModel::load_with_quant(Arc::clone(&cpu), &student_dir, LmQuantMode::Bf16)
                    .expect("load bf16 student");
            let mut trainer =
                CausalFullTrainer::new(student, CausalFullConfig::default()).expect("trainer");
            trainer.ensure_distill_ops().expect("distill ops");
            let cfg_d = ChunkedDistillConfig {
                top_k: 8,
                temperature: 1.5,
                kl_weight: 0.7,
                sft_weight: 0.3,
                ..ChunkedDistillConfig::default()
            };
            let mut losses = Vec::new();
            for _ in 0..5 {
                trainer.zero_grad().expect("zero grad");
                let topk = trainer
                    .extract_teacher_topk_with_scratch_1mib(
                        &teacher,
                        &mut t_scratch,
                        &ex_refs,
                        cfg_d.top_k,
                        cfg_d.temperature,
                        0.0,
                        true,
                        None,
                    )
                    .expect("extract quantized teacher topk");
                let stats = trainer
                    .forward_backward_distill_batch(&ex_refs, &topk, None, None, &cfg_d, 1.0, true)
                    .expect("distill step");
                assert!(stats.total_loss.is_finite() && stats.total_loss > 0.0);
                losses.push(stats.total_loss);
                let _ = trainer.optim_step(2e-2).expect("optim step");
            }
            assert!(
                losses.last().expect("last") < losses.first().expect("first"),
                "BF16 student distilling from {teacher_quant:?} teacher must decrease loss: \
                 {losses:?}"
            );
        }
    }
}
