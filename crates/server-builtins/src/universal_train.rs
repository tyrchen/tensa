//! Universal Single-Device Training & PyTorch `torch.export` Import Control Plane
//! (`/v1/train/universal/*`, `clade:DES-497`, M5-PR1).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::PathBuf, sync::Arc, time::Instant};

use axum::{Json, http::StatusCode, response::IntoResponse};
use serde::{Deserialize, Serialize};
use tensa::{
    autograd::Variable,
    cpu::CpuContext,
    data::{
        DataLoaderCheckpoint, DataLoaderConfig, Dataset, DeterministicShuffleSampler, JsonlDataset,
        Sampler, StatefulDataLoader,
    },
    import::{
        ExportedProgram, ImportVerifyReport, ImportedModule, SUPPORTED_ATEN_OPS,
        verify_program_against_reference,
    },
    nn::Module,
    optim::{AdamW, Lion, Muon, Optimizer, ParamGroup, Sgd},
    tensor::{Device, PrimBackend, Tensor},
};

/// Single-device compute backend selector for universal training jobs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputeDeviceKind {
    /// Automatically selects Apple Metal (on macOS) or CUDA (when compiled with `cuda`), falling
    /// back to multi-core CPU (Accelerate AMX / `faer` 0.24).
    #[default]
    Auto,
    /// Multi-core CPU (`faer` 0.24 + Apple Accelerate AMX + SIMD).
    Cpu,
    /// Apple Metal 2/3/4 GPU.
    Metal,
    /// NVIDIA CUDA GPU (`cuBLASLt` + NVRTC).
    Cuda,
}

/// Supported optimizer choices for universal imported-model training runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UniversalOptimizerKind {
    /// Decoupled weight-decay AdamW.
    #[default]
    AdamW,
    /// Momentum SGD.
    Sgd,
    /// 5-step Newton-Schulz orthogonalized Muon.
    Muon,
    /// Sign-momentum Lion.
    Lion,
}

/// Capability matrix returned by `GET /v1/train/universal/capabilities`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UniversalTrainCapabilities {
    /// Available single-device compute backends in this build.
    pub backends: Vec<&'static str>,
    /// Supported cross-modal & higher-order training recipes.
    pub recipes: Vec<&'static str>,
    /// Supported PyTorch-compatible optimizers.
    pub optimizers: Vec<&'static str>,
    /// Supported learning-rate schedulers.
    pub schedulers: Vec<&'static str>,
    /// Supported PyTorch `torch.export` ATen Core IR operators.
    pub supported_aten_ops: Vec<&'static str>,
}

/// Request payload for `POST /v1/train/universal/import/run`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UniversalImportTrainRequest {
    /// Inline exported ATen Core IR program (mutually exclusive with `ir_path`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<ExportedProgram>,
    /// Path to a `.tensa_ir.json` file on disk (used when `program` is `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir_path: Option<PathBuf>,
    /// Optional path to initial `.safetensors` weights (random-initialized when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_path: Option<PathBuf>,
    /// Optional path to write updated `.safetensors` weights after training completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_weights_path: Option<PathBuf>,
    /// Optional path to a JSONL dataset file (`tensa-data` `JsonlDataset` + `StatefulDataLoader`).
    /// When omitted, deterministic synthetic batches are used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_path: Option<PathBuf>,
    /// Optional mini-batch size when `--dataset` is provided (defaults to input dim 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    /// Target single-device backend (`auto`, `cpu`, `metal`, `cuda`).
    #[serde(default)]
    pub device: ComputeDeviceKind,
    /// Optimizer algorithm (`adamw`, `sgd`, `muon`, `lion`).
    #[serde(default)]
    pub optimizer: UniversalOptimizerKind,
    /// Number of training steps (`1..=10_000`).
    #[serde(default = "default_steps")]
    pub steps: usize,
    /// Learning rate.
    #[serde(default = "default_lr")]
    pub lr: f32,
    /// Weight decay coefficient.
    #[serde(default)]
    pub weight_decay: f32,
    /// Deterministic Philox PRNG seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional path to export a Perfetto / Chrome Trace JSON file (`--profile`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_path: Option<PathBuf>,
    /// Enable autograd `--detect-anomaly` to abort on the first `NaN`/`Inf` op.
    #[serde(default)]
    pub detect_anomaly: bool,
}

const fn default_steps() -> usize {
    10
}

const fn default_lr() -> f32 {
    1e-2
}

const fn default_seed() -> u64 {
    42
}

/// Summary report returned after executing an imported PyTorch model training run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UniversalTrainReport {
    /// Model name from the exported ATen Core IR program.
    pub model_name: String,
    /// Actual backend executed (`"cpu"`, `"metal"`, or `"cuda"`).
    pub backend: String,
    /// Number of trainable parameter tensors.
    pub num_parameter_tensors: usize,
    /// Total trainable scalar parameters.
    pub total_parameters: usize,
    /// Number of completed steps.
    pub steps: usize,
    /// Loss recorded on step 0.
    pub initial_loss: f32,
    /// Loss recorded on the final step.
    pub final_loss: f32,
    /// Mean step latency in milliseconds.
    pub mean_step_ms: f64,
    /// `CachingAllocator` buffer pool reuse percentage (`0..=100`).
    pub allocator_hit_rate_pct: f64,
    /// Peak live bytes allocated on device.
    pub peak_live_bytes: usize,
    /// Path where trained Safetensors weights were exported (if requested).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_weights_path: Option<String>,
}

/// Builds the static single-device training capability matrix for this binary.
#[must_use]
pub fn universal_capabilities() -> UniversalTrainCapabilities {
    let mut backends = vec!["cpu"];
    #[cfg(target_os = "macos")]
    backends.push("metal");
    #[cfg(feature = "cuda")]
    backends.push("cuda");

    UniversalTrainCapabilities {
        backends,
        recipes: vec![
            "llm_full_sft",
            "llm_qlora_lora",
            "llm_dora",
            "llm_moe_pretrain",
            "alignment_dpo_grpo_simpo_orpo_kto",
            "rlhf_reward_ppo",
            "knowledge_distillation",
            "diffusion_dit_flow_matching",
            "diffusion_unet_ddpm",
            "vision_vae_gan",
            "vision_resnet_clip",
            "vlm_joint_sft",
            "audio_ctc_asr",
            "audio_vocoder_stft_gan",
            "higher_order_wgan_gp_pinn_maml",
            "pytorch_torch_export_import",
        ],
        optimizers: vec![
            "adamw",
            "adamw_8bit",
            "sgd",
            "muon",
            "adafactor",
            "lion",
            "rmsprop",
            "lbfgs",
            "ema",
        ],
        schedulers: vec![
            "constant",
            "linear",
            "cosine_annealing",
            "wsd",
            "one_cycle",
            "reduce_lr_on_plateau",
        ],
        supported_aten_ops: SUPPORTED_ATEN_OPS.to_vec(),
    }
}

/// Dispatches an operation onto the requested [`ComputeDeviceKind`] (DRY shared helper for
/// `run_imported_training` and `run_imported_verify`).
macro_rules! dispatch_compute_device {
    ($device:expr, |$dev:ident, $name:ident| $body:expr) => {{
        match $device {
            ComputeDeviceKind::Cpu => {
                let $dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
                let $name = "cpu";
                $body
            }
            ComputeDeviceKind::Metal => {
                #[cfg(target_os = "macos")]
                {
                    let ctx = tensa::metal::MetalContext::new().map_err(|e| e.to_string())?;
                    let $dev = Device::new(Arc::new(ctx)).map_err(|e| e.to_string())?;
                    let $name = "metal";
                    $body
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Err("Metal backend is only available on macOS".to_owned())
                }
            }
            ComputeDeviceKind::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    let ctx =
                        tensa::cuda::CudaContext::with_ordinal(0).map_err(|e| e.to_string())?;
                    let $dev = Device::new(Arc::new(ctx)).map_err(|e| e.to_string())?;
                    let $name = "cuda";
                    $body
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err("CUDA backend requires building with `--features cuda`".to_owned())
                }
            }
            ComputeDeviceKind::Auto => {
                #[cfg(feature = "cuda")]
                if let Ok(ctx) = tensa::cuda::CudaContext::with_ordinal(0)
                    && let Ok($dev) = Device::new(Arc::new(ctx))
                {
                    let $name = "cuda";
                    return $body;
                }
                #[cfg(target_os = "macos")]
                if let Ok(ctx) = tensa::metal::MetalContext::new()
                    && let Ok($dev) = Device::new(Arc::new(ctx))
                {
                    let $name = "metal";
                    return $body;
                }
                let $dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
                let $name = "cpu";
                $body
            }
        }
    }};
}

/// Executes a PyTorch `torch.export` imported training run on the requested single device.
///
/// # Errors
/// Returns a descriptive error string on validation, device initialization, or execution failure.
pub fn run_imported_training(
    req: &UniversalImportTrainRequest,
) -> Result<UniversalTrainReport, String> {
    if req.steps == 0 || req.steps > 10_000 {
        return Err(format!("steps={} must be in 1..=10000", req.steps));
    }
    if !(req.lr.is_finite() && req.lr > 0.0) {
        return Err(format!("lr={} must be positive and finite", req.lr));
    }
    let program = match (&req.program, &req.ir_path) {
        (Some(p), _) => {
            p.validate().map_err(|e| e.to_string())?;
            p.clone()
        }
        (None, Some(path)) => ExportedProgram::from_json_file(path).map_err(|e| e.to_string())?,
        (None, None) => {
            return Err("either `program` or `irPath` must be provided".to_owned());
        }
    };
    dispatch_compute_device!(req.device, |dev, backend_name| {
        execute_on_device(&dev, backend_name, program, req)
    })
}

/// Request payload for `tensa import-verify` (`clade:PLAN-125` PR-7.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UniversalImportVerifyRequest {
    /// Path to exported `.tensa_ir.json` graph file.
    pub ir_path: PathBuf,
    /// Path to model `.safetensors` weights file.
    pub weights_path: PathBuf,
    /// Path to PyTorch golden reference `.safetensors` file (inputs, node outputs, optional
    /// grads).
    pub ref_path: PathBuf,
    /// Maximum allowed absolute error per element.
    #[serde(default = "default_verify_tol")]
    pub tol: f64,
    /// Target compute device (`auto`, `cpu`, `metal`, `cuda`).
    #[serde(default)]
    pub device: ComputeDeviceKind,
}

const fn default_verify_tol() -> f64 {
    1e-3
}

/// Runs layer-by-layer forward & gradient parity verification of an imported PyTorch model
/// against a `.safetensors` reference file (`clade:PLAN-125` PR-7.2).
///
/// # Errors
/// Returns a descriptive error string on I/O, validation, device, or execution failure.
pub fn run_imported_verify(
    req: &UniversalImportVerifyRequest,
) -> Result<ImportVerifyReport, String> {
    let program = ExportedProgram::from_json_file(&req.ir_path).map_err(|e| e.to_string())?;
    dispatch_compute_device!(req.device, |dev, _backend_name| {
        execute_verify_on_device(&dev, program, req)
    })
}

fn execute_verify_on_device<B: PrimBackend>(
    dev: &Device<B>,
    program: ExportedProgram,
    req: &UniversalImportVerifyRequest,
) -> Result<ImportVerifyReport, String> {
    let weights = Tensor::load_safetensors(dev, &req.weights_path).map_err(|e| e.to_string())?;
    let ref_tensors = Tensor::load_safetensors(dev, &req.ref_path).map_err(|e| e.to_string())?;
    let module =
        ImportedModule::from_program_and_weights(program, &weights).map_err(|e| e.to_string())?;
    module.set_training(false);

    let mut float_inputs = BTreeMap::new();
    let mut int_inputs = BTreeMap::new();
    for inp in &module.program().inputs {
        let found = ref_tensors
            .get(&format!("input.{}", inp.name))
            .or_else(|| ref_tensors.get(&inp.name));
        let t = match found {
            Some(t) => t.clone(),
            None => {
                return Err(format!(
                    "reference safetensors missing input '{}' (expected key 'input.{}' or '{}')",
                    inp.name, inp.name, inp.name
                ));
            }
        };
        if inp.dtype == "i32" || inp.dtype == "i64" || inp.dtype == "int64" {
            int_inputs.insert(inp.name.clone(), t);
        } else {
            float_inputs.insert(inp.name.clone(), Variable::constant(t));
        }
    }

    verify_program_against_reference(&module, &float_inputs, &int_inputs, &ref_tensors, req.tol)
        .map_err(|e| e.to_string())
}

fn flatten_f32_json(v: &serde_json::Value, out: &mut Vec<f32>) -> bool {
    if let Some(n) = v.as_f64() {
        out.push(n as f32);
        return true;
    }
    let Some(arr) = v.as_array() else {
        return false;
    };
    for item in arr {
        if !flatten_f32_json(item, out) {
            return false;
        }
    }
    true
}

fn flatten_i32_json(v: &serde_json::Value, out: &mut Vec<i32>) -> bool {
    if let Some(n) = v.as_i64() {
        out.push(n as i32);
        return true;
    }
    let Some(arr) = v.as_array() else {
        return false;
    };
    for item in arr {
        if !flatten_i32_json(item, out) {
            return false;
        }
    }
    true
}

fn extract_f32_array(v: &serde_json::Value) -> Option<Vec<f32>> {
    let mut out = Vec::new();
    flatten_f32_json(v, &mut out).then_some(out)
}

fn extract_i32_array(v: &serde_json::Value) -> Option<Vec<i32>> {
    let mut out = Vec::new();
    flatten_i32_json(v, &mut out).then_some(out)
}

type JsonlStepBatch<B> = (
    BTreeMap<String, Variable<B>>,
    BTreeMap<String, Tensor<B>>,
    Option<Vec<f32>>,
);

fn build_batch_from_jsonl<B: PrimBackend>(
    dev: &Device<B>,
    program: &ExportedProgram,
    records: &[serde_json::Value],
) -> Result<JsonlStepBatch<B>, String> {
    let bsz = records.len();
    let mut float_inputs = BTreeMap::new();
    let mut int_inputs = BTreeMap::new();

    for inp in &program.inputs {
        let mut shape = inp.shape.clone();
        if !shape.is_empty() {
            shape[0] = bsz;
        }
        let per_sample: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().skip(1).product::<usize>().max(1)
        };
        if inp.dtype == "i32" || inp.dtype == "i64" || inp.dtype == "int64" {
            let mut buf = Vec::with_capacity(bsz * per_sample);
            for rec in records {
                let raw = rec
                    .get("inputs")
                    .and_then(|m| m.get(&inp.name))
                    .or_else(|| rec.get(&inp.name))
                    .ok_or_else(|| format!("JSONL record missing int input '{}'", inp.name))?;
                let vals = extract_i32_array(raw).ok_or_else(|| {
                    format!("JSONL input '{}' must be integer scalar/array", inp.name)
                })?;
                if vals.len() != per_sample {
                    return Err(format!(
                        "JSONL input '{}' len {} != expected {}",
                        inp.name,
                        vals.len(),
                        per_sample
                    ));
                }
                buf.extend_from_slice(&vals);
            }
            let t = Tensor::from_slice_i32(dev, &buf, shape).map_err(|e| e.to_string())?;
            int_inputs.insert(inp.name.clone(), t);
        } else {
            let mut buf = Vec::with_capacity(bsz * per_sample);
            for rec in records {
                let raw = rec
                    .get("inputs")
                    .and_then(|m| m.get(&inp.name))
                    .or_else(|| rec.get(&inp.name))
                    .ok_or_else(|| format!("JSONL record missing float input '{}'", inp.name))?;
                let vals = extract_f32_array(raw).ok_or_else(|| {
                    format!("JSONL input '{}' must be float scalar/array", inp.name)
                })?;
                if vals.len() != per_sample {
                    return Err(format!(
                        "JSONL input '{}' len {} != expected {}",
                        inp.name,
                        vals.len(),
                        per_sample
                    ));
                }
                buf.extend_from_slice(&vals);
            }
            let t = Tensor::from_slice_f32(dev, &buf, shape).map_err(|e| e.to_string())?;
            float_inputs.insert(inp.name.clone(), Variable::constant(t));
        }
    }

    // Require consistent target presence across all records in a batch (never silently drop targets
    // for the whole batch if one record is missing `"target"`).
    let mut target_buf = Vec::new();
    let mut seen_target: Option<bool> = None;
    for (idx, rec) in records.iter().enumerate() {
        let raw_opt = rec.get("target").or_else(|| rec.get("y"));
        match (seen_target, raw_opt) {
            (None, Some(raw)) => {
                seen_target = Some(true);
                let vals = extract_f32_array(raw)
                    .ok_or_else(|| "JSONL 'target' must be float scalar/array".to_owned())?;
                target_buf.extend_from_slice(&vals);
            }
            (None, None) => {
                seen_target = Some(false);
            }
            (Some(true), Some(raw)) => {
                let vals = extract_f32_array(raw)
                    .ok_or_else(|| "JSONL 'target' must be float scalar/array".to_owned())?;
                target_buf.extend_from_slice(&vals);
            }
            (Some(false), None) => {}
            (Some(expected), _) => {
                return Err(format!(
                    "JSONL batch has inconsistent target presence at record {idx} (expected \
                     has_target={expected})"
                ));
            }
        }
    }
    let target = if seen_target == Some(true) {
        Some(target_buf)
    } else {
        None
    };

    Ok((float_inputs, int_inputs, target))
}

fn execute_on_device<B: PrimBackend>(
    dev: &Device<B>,
    backend_name: &str,
    program: ExportedProgram,
    req: &UniversalImportTrainRequest,
) -> Result<UniversalTrainReport, String> {
    dev.manual_seed(req.seed);
    let model_name = program.model_name.clone();
    let module = match &req.weights_path {
        Some(w_path) => {
            let loaded = Tensor::load_safetensors(dev, w_path).map_err(|e| e.to_string())?;
            ImportedModule::from_program_and_weights(program, &loaded).map_err(|e| e.to_string())?
        }
        None => {
            ImportedModule::from_program_random_init(dev, program).map_err(|e| e.to_string())?
        }
    };

    let params = module.parameters();
    let total_parameters: usize = params.iter().map(tensa::nn::Parameter::numel).sum();
    let num_parameter_tensors = params.len();

    let group = ParamGroup::new(params, req.lr, req.weight_decay);
    let mut opt: Box<dyn Optimizer<B>> = match req.optimizer {
        UniversalOptimizerKind::AdamW => Box::new(AdamW::new(vec![group])),
        UniversalOptimizerKind::Sgd => Box::new(Sgd::new(vec![group], 0.9, false)),
        UniversalOptimizerKind::Muon => Box::new(Muon::new(vec![group])),
        UniversalOptimizerKind::Lion => Box::new(Lion::new(vec![group])),
    };

    let _anomaly_guard = req.detect_anomaly.then(tensa::autograd::detect_anomaly);
    // Panic- and early-return-safe RAII session guard so `PROFILER_ENABLED` never leaks on error.
    let prof_guard = req
        .profile_path
        .as_ref()
        .map(|_| tensa::ProfilerSessionGuard::start());
    let _step_root = tensa::trace_span(tensa::TraceTrack::Cpu, "import_train");
    let mut initial_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    let t0 = Instant::now();

    if let Some(ref ds_path) = req.dataset_path {
        let dataset =
            Arc::new(JsonlDataset::<serde_json::Value>::open(ds_path).map_err(|e| e.to_string())?);
        if dataset.is_empty() {
            return Err("dataset JSONL file contains zero records".to_owned());
        }
        let default_bs = module
            .program()
            .inputs
            .first()
            .and_then(|i| i.shape.first().copied())
            .unwrap_or(1)
            .max(1);
        let batch_size = req.batch_size.unwrap_or(default_bs).max(1);
        let cfg = DataLoaderConfig {
            batch_size,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        };
        let make_epoch_loader = |epoch: u64| {
            let indices = DeterministicShuffleSampler::new(
                dataset.len(),
                req.seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            )
            .indices();
            let batches: Vec<Vec<usize>> =
                indices.chunks(batch_size).map(<[usize]>::to_vec).collect();
            let ckpt = DataLoaderCheckpoint {
                seed: req.seed,
                epoch,
                batches_consumed: 0,
                samples_consumed: 0,
            };
            StatefulDataLoader::from_batch_list(Arc::clone(&dataset), batches, cfg, ckpt, Ok)
        };
        let mut epoch = 0_u64;
        let mut loader = make_epoch_loader(epoch);

        for step in 0..req.steps {
            let records = match loader.next() {
                Some(Ok(b)) => b,
                Some(Err(e)) => return Err(e.to_string()),
                None => {
                    epoch += 1;
                    loader = make_epoch_loader(epoch);
                    match loader.next() {
                        Some(Ok(b)) => b,
                        Some(Err(e)) => return Err(e.to_string()),
                        None => return Err("dataset yielded zero batches".to_owned()),
                    }
                }
            };
            let (step_fi, step_ii, step_tgt_vals) =
                build_batch_from_jsonl(dev, module.program(), &records)?;
            let _sp = tensa::trace_span(tensa::TraceTrack::Compute, "train_step");
            opt.zero_grad();
            let outs = module
                .forward(&step_fi, &step_ii)
                .map_err(|e| e.to_string())?;
            let loss = if let Some(tgt_vals) = step_tgt_vals {
                let expected = outs[0].numel();
                if tgt_vals.len() != expected {
                    return Err(format!(
                        "JSONL batch target total elements {} != output numel {expected} (shape \
                         {:?})",
                        tgt_vals.len(),
                        outs[0].dims()
                    ));
                }
                let tgt = Variable::constant(
                    Tensor::from_slice_f32(dev, &tgt_vals, outs[0].shape().clone())
                        .map_err(|e| e.to_string())?,
                );
                outs[0].mse_loss(&tgt).map_err(|e| e.to_string())?
            } else {
                outs[0]
                    .square()
                    .and_then(|s| s.mean_all())
                    .map_err(|e| e.to_string())?
            };
            let lv = loss.data().item_f32().map_err(|e| e.to_string())?;
            if step == 0 {
                initial_loss = lv;
            }
            final_loss = lv;
            loss.backward().map_err(|e| e.to_string())?;
            opt.step().map_err(|e| e.to_string())?;
            let st_now = dev.allocator_stats();
            tensa::profiler_record_counter(
                "allocator_memory",
                "live_bytes",
                st_now.live_bytes as f64,
            );
        }
    } else {
        // Synthesize deterministic input batch matching declared input shapes for benchmark/smoke
        // run
        let mut float_inputs = BTreeMap::new();
        let mut int_inputs = BTreeMap::new();
        for inp in &module.program().inputs {
            if inp.dtype == "i32" || inp.dtype == "i64" || inp.dtype == "int64" {
                let n: usize = inp.shape.iter().product();
                let vals: Vec<i32> = (0..n).map(|i| (i % 8) as i32).collect();
                let t = Tensor::from_slice_i32(dev, &vals, inp.shape.clone())
                    .map_err(|e| e.to_string())?;
                int_inputs.insert(inp.name.clone(), t);
            } else {
                let t = Tensor::randn(dev, inp.shape.clone()).map_err(|e| e.to_string())?;
                float_inputs.insert(inp.name.clone(), Variable::constant(t));
            }
        }
        let probe = module
            .forward(&float_inputs, &int_inputs)
            .map_err(|e| e.to_string())?;
        let target = Variable::constant(
            Tensor::randn(dev, probe[0].shape().clone()).map_err(|e| e.to_string())?,
        );

        for step in 0..req.steps {
            let _sp = tensa::trace_span(tensa::TraceTrack::Compute, "train_step");
            opt.zero_grad();
            let outs = module
                .forward(&float_inputs, &int_inputs)
                .map_err(|e| e.to_string())?;
            let loss = outs[0].mse_loss(&target).map_err(|e| e.to_string())?;
            let lv = loss.data().item_f32().map_err(|e| e.to_string())?;
            if step == 0 {
                initial_loss = lv;
            }
            final_loss = lv;
            loss.backward().map_err(|e| e.to_string())?;
            opt.step().map_err(|e| e.to_string())?;
            let st_now = dev.allocator_stats();
            tensa::profiler_record_counter(
                "allocator_memory",
                "live_bytes",
                st_now.live_bytes as f64,
            );
        }
    }
    dev.flush().map_err(|e| e.to_string())?;
    drop(_step_root);
    if let (Some(guard), Some(prof_p)) = (prof_guard, req.profile_path.as_ref()) {
        guard.finish_and_export(prof_p).map_err(|e| e.to_string())?;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let out_weights_path = if let Some(ref out_p) = req.out_weights_path {
        module.save_weights(out_p).map_err(|e| e.to_string())?;
        Some(out_p.display().to_string())
    } else {
        None
    };

    let stats = dev.allocator_stats();
    let total_allocs = stats.cache_hits + stats.cache_misses;
    let allocator_hit_rate_pct = if total_allocs > 0 {
        100.0 * (stats.cache_hits as f64) / (total_allocs as f64)
    } else {
        0.0
    };

    Ok(UniversalTrainReport {
        model_name,
        backend: backend_name.to_owned(),
        num_parameter_tensors,
        total_parameters,
        steps: req.steps,
        initial_loss,
        final_loss,
        mean_step_ms: elapsed_ms / (req.steps as f64),
        allocator_hit_rate_pct,
        peak_live_bytes: stats.peak_live_bytes,
        out_weights_path,
    })
}

/// `GET /v1/train/universal/capabilities`
pub async fn get_universal_capabilities() -> impl IntoResponse {
    Json(universal_capabilities())
}

#[allow(clippy::disallowed_methods)]
fn validate_http_local_path(
    path: &std::path::Path,
    field: &str,
    must_exist: bool,
) -> Result<(), String> {
    let raw_root = std::env::var("TENSA_UNIVERSAL_TRAIN_ROOT").map_err(|_| {
        format!(
            "HTTP request field '{field}' referencing local filesystem path is disabled unless \
             TENSA_UNIVERSAL_TRAIN_ROOT is configured"
        )
    })?;
    let root = std::fs::canonicalize(raw_root.trim())
        .map_err(|e| format!("invalid TENSA_UNIVERSAL_TRAIN_ROOT: {e}"))?;
    for comp in path.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err(format!("path traversal '..' rejected in '{field}'"));
        }
    }
    let resolved = if must_exist {
        std::fs::canonicalize(path).map_err(|e| format!("invalid '{field}': {e}"))?
    } else {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| format!("'{field}' must have a parent directory"))?;
        let fname = path
            .file_name()
            .ok_or_else(|| format!("'{field}' must have a file name"))?;
        std::fs::canonicalize(parent)
            .map_err(|e| format!("invalid parent for '{field}': {e}"))?
            .join(fname)
    };
    if !resolved.starts_with(&root) {
        return Err(format!(
            "'{field}' escapes allowed TENSA_UNIVERSAL_TRAIN_ROOT"
        ));
    }
    Ok(())
}

/// `POST /v1/train/universal/import/run`
pub async fn post_universal_import_run(
    Json(req): Json<UniversalImportTrainRequest>,
) -> impl IntoResponse {
    if let Some(ref p) = req.ir_path
        && let Err(msg) = validate_http_local_path(p, "irPath", true)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": msg, "code": "invalid_path" })),
        )
            .into_response();
    }
    if let Some(ref p) = req.weights_path
        && let Err(msg) = validate_http_local_path(p, "weightsPath", true)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": msg, "code": "invalid_path" })),
        )
            .into_response();
    }
    if let Some(ref p) = req.dataset_path
        && let Err(msg) = validate_http_local_path(p, "datasetPath", true)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": msg, "code": "invalid_path" })),
        )
            .into_response();
    }
    if let Some(ref p) = req.out_weights_path
        && let Err(msg) = validate_http_local_path(p, "outWeightsPath", false)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": msg, "code": "invalid_path" })),
        )
            .into_response();
    }
    if let Some(ref p) = req.profile_path
        && let Err(msg) = validate_http_local_path(p, "profilePath", false)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": msg, "code": "invalid_path" })),
        )
            .into_response();
    }
    let res = tokio::task::spawn_blocking(move || run_imported_training(&req)).await;
    match res {
        Ok(Ok(report)) => (StatusCode::OK, Json(serde_json::json!(report))).into_response(),
        Ok(Err(msg)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": msg, "code": "invalid_request" })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "error": format!("universal training worker failed: {join_err}"),
                "code": "internal_error"
            })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tensa::import::{ExportedInput, ExportedNode, ExportedParam, ExportedProgram, NodeArg};

    use super::*;

    #[test]
    fn test_should_report_universal_capabilities_and_train_imported_program() {
        let caps = universal_capabilities();
        assert!(caps.backends.contains(&"cpu"));
        assert!(caps.supported_aten_ops.len() >= 38);
        assert!(caps.recipes.contains(&"pytorch_torch_export_import"));

        let prog = ExportedProgram {
            format_version: 1,
            model_name: "server_smoke_mlp".to_owned(),
            inputs: vec![ExportedInput {
                name: "x".to_owned(),
                shape: vec![4, 8],
                dtype: "f32".to_owned(),
            }],
            params: vec![
                ExportedParam {
                    name: "w".to_owned(),
                    safetensors_key: None,
                    shape: vec![4, 8],
                    requires_grad: true,
                },
                ExportedParam {
                    name: "b".to_owned(),
                    safetensors_key: None,
                    shape: vec![4],
                    requires_grad: true,
                },
            ],
            buffers: vec![],
            nodes: vec![ExportedNode {
                name: "y".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("x".to_owned()),
                    NodeArg::Node("w".to_owned()),
                    NodeArg::Node("b".to_owned()),
                ],
                attrs: BTreeMap::new(),
            }],
            outputs: vec!["y".to_owned()],
        };
        let req = UniversalImportTrainRequest {
            program: Some(prog),
            ir_path: None,
            weights_path: None,
            out_weights_path: None,
            dataset_path: None,
            batch_size: None,
            device: ComputeDeviceKind::Cpu,
            optimizer: UniversalOptimizerKind::AdamW,
            steps: 12,
            lr: 5e-2,
            weight_decay: 0.0,
            seed: 42,
            profile_path: None,
            detect_anomaly: false,
        };
        let report = run_imported_training(&req).expect("imported training must succeed");
        assert!(
            report.final_loss < report.initial_loss * 0.5,
            "expected convergence: {} -> {}",
            report.initial_loss,
            report.final_loss
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_imported_training_with_jsonl_dataset_and_import_verify() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ir_path = dir.path().join("lin.tensa_ir.json");
        let w_path = dir.path().join("weights.safetensors");
        let ref_path = dir.path().join("ref.safetensors");
        let ds_path = dir.path().join("train.jsonl");

        let prog = ExportedProgram {
            format_version: 1,
            model_name: "dataset_lin".to_owned(),
            inputs: vec![ExportedInput {
                name: "x".to_owned(),
                shape: vec![2, 4],
                dtype: "f32".to_owned(),
            }],
            params: vec![
                ExportedParam {
                    name: "w".to_owned(),
                    safetensors_key: None,
                    shape: vec![2, 4],
                    requires_grad: true,
                },
                ExportedParam {
                    name: "b".to_owned(),
                    safetensors_key: None,
                    shape: vec![2],
                    requires_grad: true,
                },
            ],
            buffers: vec![],
            nodes: vec![ExportedNode {
                name: "y".to_owned(),
                op: "aten.linear.default".to_owned(),
                args: vec![
                    NodeArg::Node("x".to_owned()),
                    NodeArg::Node("w".to_owned()),
                    NodeArg::Node("b".to_owned()),
                ],
                attrs: BTreeMap::new(),
            }],
            outputs: vec!["y".to_owned()],
        };
        std::fs::write(&ir_path, prog.to_json_pretty().expect("json")).expect("write ir");

        // Write real JSONL records with linear ground-truth mapping.
        let mut lines = String::new();
        for i in 0..8 {
            let v = (i as f32) * 0.25 - 0.8;
            let x = [v, -v, 0.5 * v, 1.0];
            let target = [2.0 * x[0] - x[1] + 0.5, -0.5 * x[2] + 0.3 * x[3]];
            lines.push_str(&format!(
                "{{\"inputs\":{{\"x\":[{},{},{},{}]}},\"target\":[{},{}]}}\n",
                x[0], x[1], x[2], x[3], target[0], target[1]
            ));
        }
        std::fs::write(&ds_path, lines).expect("write jsonl");

        let train_req = UniversalImportTrainRequest {
            program: None,
            ir_path: Some(ir_path.clone()),
            weights_path: None,
            out_weights_path: Some(w_path.clone()),
            dataset_path: Some(ds_path),
            batch_size: Some(2),
            device: ComputeDeviceKind::Cpu,
            optimizer: UniversalOptimizerKind::AdamW,
            steps: 30,
            lr: 1e-1,
            weight_decay: 0.0,
            seed: 99,
            profile_path: None,
            detect_anomaly: false,
        };
        let train_rep = run_imported_training(&train_req).expect("dataset training");
        assert!(
            train_rep.final_loss < train_rep.initial_loss * 0.5,
            "expected convergence on real JSONL dataset: {} -> {}",
            train_rep.initial_loss,
            train_rep.final_loss
        );

        // Save golden reference tensors from the trained weights and verify via
        // `run_imported_verify`.
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
        let module = ImportedModule::load_from_files(&dev, &ir_path, &w_path).expect("load");
        let x_t =
            Tensor::from_slice_f32(&dev, &[0.5, -0.5, 0.25, 1.0, -0.2, 0.4, 0.1, -0.3], [2, 4])
                .expect("x");
        let mut fi = BTreeMap::new();
        fi.insert("x".to_owned(), Variable::constant(x_t.clone()));
        let (outs, trace) = module
            .forward_with_trace(&fi, &BTreeMap::new())
            .expect("trace");
        outs[0].sum_all().expect("sum").backward().expect("bwd");
        let mut ref_map: BTreeMap<String, Tensor<CpuContext>> = BTreeMap::new();
        ref_map.insert("input.x".to_owned(), x_t);
        ref_map.insert("node.y".to_owned(), trace["y"].data().clone());
        ref_map.insert(
            "grad.w".to_owned(),
            module.params_map()["w"].grad().expect("gw"),
        );
        ref_map.insert(
            "grad.b".to_owned(),
            module.params_map()["b"].grad().expect("gb"),
        );
        let pairs: Vec<(&str, &Tensor<CpuContext>)> =
            ref_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_safetensors(&ref_path, &pairs).expect("save ref");

        let vreq = UniversalImportVerifyRequest {
            ir_path,
            weights_path: w_path,
            ref_path,
            tol: 1e-4,
            device: ComputeDeviceKind::Cpu,
        };
        let vrep = run_imported_verify(&vreq).expect("import verify");
        assert!(vrep.all_passed, "expected import-verify pass: {vrep:?}");
        assert_eq!(vrep.forward_checked, 1);
        assert_eq!(vrep.grad_checked, 2);
    }
}
