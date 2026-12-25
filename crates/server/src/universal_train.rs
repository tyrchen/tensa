//! Universal Single-Device Training & PyTorch `torch.export` Import Control Plane
//! (`/v1/train/universal/*`, `clade:DES-497`, M5-PR1).
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc, time::Instant};

use axum::{Json, http::StatusCode, response::IntoResponse};
use serde::{Deserialize, Serialize};
use tensa::{
    autograd::Variable,
    cpu::CpuContext,
    import::{ExportedProgram, ImportedModule, SUPPORTED_ATEN_OPS},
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

    match req.device {
        ComputeDeviceKind::Cpu => {
            let dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
            execute_on_device(&dev, "cpu", program, req)
        }
        ComputeDeviceKind::Metal => {
            #[cfg(target_os = "macos")]
            {
                let ctx = tensa::metal::MetalContext::new().map_err(|e| e.to_string())?;
                let dev = Device::new(Arc::new(ctx)).map_err(|e| e.to_string())?;
                execute_on_device(&dev, "metal", program, req)
            }
            #[cfg(not(target_os = "macos"))]
            {
                Err("Metal backend is only available on macOS".to_owned())
            }
        }
        ComputeDeviceKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let ctx = tensa::cuda::CudaContext::with_ordinal(0).map_err(|e| e.to_string())?;
                let dev = Device::new(Arc::new(ctx)).map_err(|e| e.to_string())?;
                execute_on_device(&dev, "cuda", program, req)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("CUDA backend requires building with `--features cuda`".to_owned())
            }
        }
        ComputeDeviceKind::Auto => {
            #[cfg(feature = "cuda")]
            if let Ok(ctx) = tensa::cuda::CudaContext::with_ordinal(0)
                && let Ok(dev) = Device::new(Arc::new(ctx))
            {
                return execute_on_device(&dev, "cuda", program, req);
            }
            #[cfg(target_os = "macos")]
            if let Ok(ctx) = tensa::metal::MetalContext::new()
                && let Ok(dev) = Device::new(Arc::new(ctx))
            {
                return execute_on_device(&dev, "metal", program, req);
            }
            let dev = Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())?;
            execute_on_device(&dev, "cpu", program, req)
        }
    }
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

    // Synthesize deterministic input batch matching declared input shapes for benchmark/smoke run
    let mut float_inputs = std::collections::BTreeMap::new();
    let mut int_inputs = std::collections::BTreeMap::new();
    for inp in &module.program().inputs {
        if inp.dtype == "i32" || inp.dtype == "i64" || inp.dtype == "int64" {
            let n: usize = inp.shape.iter().product();
            let vals: Vec<i32> = (0..n).map(|i| (i % 8) as i32).collect();
            let t =
                Tensor::from_slice_i32(dev, &vals, inp.shape.clone()).map_err(|e| e.to_string())?;
            int_inputs.insert(inp.name.clone(), t);
        } else {
            let t = Tensor::randn(dev, inp.shape.clone()).map_err(|e| e.to_string())?;
            float_inputs.insert(inp.name.clone(), Variable::constant(t));
        }
    }

    // Dry-run one forward to capture output shape for target tensor
    let probe = module
        .forward(&float_inputs, &int_inputs)
        .map_err(|e| e.to_string())?;
    let target = Variable::constant(
        Tensor::randn(dev, probe[0].shape().clone()).map_err(|e| e.to_string())?,
    );

    let group = ParamGroup::new(params, req.lr, req.weight_decay);
    let mut opt: Box<dyn Optimizer<B>> = match req.optimizer {
        UniversalOptimizerKind::AdamW => Box::new(AdamW::new(vec![group])),
        UniversalOptimizerKind::Sgd => Box::new(Sgd::new(vec![group], 0.9, false)),
        UniversalOptimizerKind::Muon => Box::new(Muon::new(vec![group])),
        UniversalOptimizerKind::Lion => Box::new(Lion::new(vec![group])),
    };

    let mut initial_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    let t0 = Instant::now();
    for step in 0..req.steps {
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
    }
    dev.flush().map_err(|e| e.to_string())?;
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

/// `POST /v1/train/universal/import/run`
pub async fn post_universal_import_run(
    Json(req): Json<UniversalImportTrainRequest>,
) -> impl IntoResponse {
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
            device: ComputeDeviceKind::Cpu,
            optimizer: UniversalOptimizerKind::AdamW,
            steps: 12,
            lr: 5e-2,
            weight_decay: 0.0,
            seed: 42,
        };
        let report = run_imported_training(&req).expect("imported training must succeed");
        assert!(
            report.final_loss < report.initial_loss * 0.5,
            "expected convergence: {} -> {}",
            report.initial_loss,
            report.final_loss
        );
    }
}
