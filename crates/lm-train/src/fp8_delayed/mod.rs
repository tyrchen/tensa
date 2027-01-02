//! Native Delayed-Scaling FP8 Tensor Core training (`F8E4M3` forward × `F8E5M2 × F8E4M3`
//! backward) with zero-D2H device-side amax history updates and automatic graceful fallback for
//! `tensa-lm-train` (`CausalFullTrainer` and `CausalLoraTrainer`).
//!
//! Strict precision whitelist matching NVIDIA Transformer Engine best practices:
//! - **FP8 Delayed Scaling**: only the 7 transformer decoder linear projections per layer
//!   (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
//! - **BF16 / FP32 Always**: `embed_tokens`, `lm_head` (`first_last_bf16` guard), RMSNorm, RoPE,
//!   Softmax / Flash-SDPA, SwiGLU / GeGLU, and 1 MiB Apple Cut Cross-Entropy loss.
//!
//! Hardware execution contract:
//! - **CUDA SM89+ (Ada / Hopper SM90 / Blackwell SM100/SM120)**: dispatches native FP8 Tensor Core
//!   GEMMs via `KernelEncoder::try_encode_fp8_gemm_ex` (`E4M3 × E4M3` forward with fused BF16 bias
//!   epilogue, `E5M2 × E4M3` backward `dX` and FP32-accumulated `dW`) inside the same single-step
//!   command batch (100% compatible with whole-step CUDA Graph capture/replay) with zero D2H host
//!   synchronizations on the hot path.
//! - **CUDA SM80 (A100) / Apple Metal / CPU**: executes the exact same device-side FP8 quantization
//!   (`quant_amax_bf16`) and delayed scale updates (`update_delayed_scale_f32`), then dequantizes
//!   the exact FP8 operands (`dequant_to_bf16`) into native BF16 GEMMs so delayed scaling state,
//!   numerical convergence, and circuit-breaker behavior remain 100% faithful across every backend
//!   with zero NaNs or VRAM leaks.
#![forbid(unsafe_code)]

mod encode;
pub mod precision;

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Serialize};
use tensa_autograd::{Fp8ExecutionPath, Fp8LinearConfig, Fp8ScaleSnapshot};
use tensa_core::{Backend, DeviceBuffer, DeviceKind, Placement};
use tensa_ops::{Fp8DelayedUpdateParams, Fp8Format, SharedFp8TrainOps, TrainBackend};

pub use self::precision::{Fp8StepTelemetry, TrainPrecision};
use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
    step_graph::StepGraphKey,
};

/// Maximum per-weight element count (`2M` elems = 4 MiB) for which SM89+ still allocates
/// emulated FP8 dequant scratch so small synthetic models below `CUBLASLT_FP8_MIN_MACS` retain
/// exact FP8 simulation while 1B–70B models pay zero extra dequant VRAM.
const MAX_HW_SMALL_DEQUANT_ELEMS: usize = 2 * 1024 * 1024;

const fn default_amax_history_len() -> usize {
    16
}

const fn default_max_nan_strikes() -> u32 {
    3
}

const fn default_true() -> bool {
    true
}

/// First-class configuration for native Delayed-Scaling FP8 Tensor Core training in
/// `tensa-lm-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Fp8TrainConfig {
    /// Enable Delayed-Scaling FP8 training for transformer block linear projections. Defaults to
    /// `false` so existing BF16 configurations and YAML recipes remain 100% unchanged.
    pub enabled: bool,
    /// Circular amax history window length (`>= 1`, default `16`).
    #[serde(default = "default_amax_history_len", alias = "amax_history_len")]
    pub amax_history_len: usize,
    /// Power-of-two safety margin (`scale = fp8_max / (amax * 2^margin)`, default `0`, valid
    /// `-8..=8`).
    #[serde(default)]
    pub margin: i32,
    /// Consecutive non-finite (`NaN`/`Inf`) amax strikes before circuit-breaking a projection
    /// cleanly to BF16 (`0` disables circuit-breaker fallback, default `3`).
    #[serde(default = "default_max_nan_strikes", alias = "max_nan_strikes")]
    pub max_nan_strikes: u32,
    /// Enable `CUBLASLT_MATMUL_DESC_FAST_ACCUM` on SM89+ hardware FP8 Tensor Cores (default
    /// `true`).
    #[serde(default = "default_true", alias = "fast_accum")]
    pub fast_accum: bool,
    /// Guard keeping `embed_tokens` and `lm_head` in BF16/FP32 for numerical stability and 1 MiB
    /// Apple CCE compatibility (default `true`; must remain `true` whenever `enabled == true`).
    #[serde(default = "default_true", alias = "first_last_bf16")]
    pub first_last_bf16: bool,
}

impl Default for Fp8TrainConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            amax_history_len: default_amax_history_len(),
            margin: 0,
            max_nan_strikes: default_max_nan_strikes(),
            fast_accum: true,
            first_last_bf16: true,
        }
    }
}

impl Fp8TrainConfig {
    /// Returns an enabled [`Fp8TrainConfig`] with Transformer Engine defaults (`amax_history_len
    /// = 16`, `margin = 0`, `max_nan_strikes = 3`, `fast_accum = true`, `first_last_bf16 = true`).
    #[must_use]
    pub const fn enabled_default() -> Self {
        Self {
            enabled: true,
            amax_history_len: default_amax_history_len(),
            margin: 0,
            max_nan_strikes: default_max_nan_strikes(),
            fast_accum: true,
            first_last_bf16: true,
        }
    }

    /// Validates delayed-scaling hyperparameters and the `first_last_bf16` stability guard.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if `amax_history_len == 0`, `margin` is outside `-8..=8`,
    /// or `enabled == true` with `first_last_bf16 == false`.
    pub fn validate(&self) -> Result<()> {
        if self.amax_history_len == 0 {
            return Err(LmTrainError::Config(
                "fp8.amax_history_len must be >= 1, got 0".to_owned(),
            ));
        }
        if !(-8..=8).contains(&self.margin) {
            return Err(LmTrainError::Config(format!(
                "fp8.margin must be in -8..=8, got {}",
                self.margin
            )));
        }
        if self.enabled && !self.first_last_bf16 {
            return Err(LmTrainError::Config(
                "fp8.first_last_bf16 must remain true when FP8 training is enabled: embed_tokens \
                 and lm_head stay in BF16/FP32 for numerical stability and 1 MiB CCE"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Converts this configuration into the matching [`Fp8LinearConfig`] used by `tensa-autograd`.
    #[must_use]
    pub const fn to_linear_config(&self) -> Fp8LinearConfig {
        Fp8LinearConfig {
            history_len: self.amax_history_len,
            margin: self.margin,
            max_nan_strikes: self.max_nan_strikes,
            fast_accum: self.fast_accum,
        }
    }

    /// Returns `true` iff `tensor_name` is an eligible transformer block linear weight that runs
    /// in Delayed-Scaling FP8 under this configuration.
    ///
    /// Strictly returns `false` for `embed_tokens`, `lm_head`, RMSNorm weights, and bias vectors.
    #[must_use]
    pub fn should_use_fp8_for_tensor(&self, tensor_name: &str) -> bool {
        if !self.enabled {
            return false;
        }
        if tensor_name.contains("embed_tokens")
            || tensor_name.contains("lm_head")
            || tensor_name.contains("norm")
            || tensor_name.ends_with(".bias")
        {
            return false;
        }
        const FP8_PROJS: [&str; 7] = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ];
        FP8_PROJS.iter().any(|p| tensor_name.contains(p))
    }
}

/// Validates and resolves [`Fp8TrainConfig`] from `PrecisionSpecV2` fields.
pub(crate) fn resolve_precision_spec_fp8(
    dtype: &str,
    fp8_amax_history: usize,
    fp8: Option<Fp8TrainConfig>,
    has_qat: bool,
) -> Result<Fp8TrainConfig> {
    let dt = dtype.trim().to_ascii_lowercase();
    if !matches!(
        dt.as_str(),
        "bf16" | "fp16" | "fp8" | "fp8_e4m3" | "mxfp8" | "nvfp4" | "f32"
    ) {
        return Err(LmTrainError::Config(format!(
            "unsupported precision.dtype `{dtype}` (expected bf16, fp16, fp8, fp8_e4m3, mxfp8, \
             nvfp4, or f32)"
        )));
    }
    if fp8_amax_history == 0 {
        return Err(LmTrainError::Config(
            "precision.fp8AmaxHistory must be >= 1, got 0".to_owned(),
        ));
    }
    let dtype_is_fp8 = matches!(dt.as_str(), "fp8" | "fp8_e4m3");
    let mut cfg = match fp8 {
        Some(c) => c,
        None => Fp8TrainConfig {
            enabled: dtype_is_fp8,
            amax_history_len: fp8_amax_history,
            ..Fp8TrainConfig::default()
        },
    };
    if dtype_is_fp8 {
        cfg.enabled = true;
    }
    cfg.validate()?;
    if cfg.enabled && has_qat {
        return Err(LmTrainError::Config(
            "precision.fp8 and precision.qat cannot both be enabled simultaneously".to_owned(),
        ));
    }
    Ok(cfg)
}

/// Identifies one of the 7 linear projections inside a transformer decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum Fp8ProjKind {
    /// `self_attn.q_proj`
    Q = 0,
    /// `self_attn.k_proj`
    K = 1,
    /// `self_attn.v_proj`
    V = 2,
    /// `self_attn.o_proj`
    O = 3,
    /// `mlp.gate_proj`
    Gate = 4,
    /// `mlp.up_proj`
    Up = 5,
    /// `mlp.down_proj`
    Down = 6,
}

impl Fp8ProjKind {
    /// Number of linear projections tracked per transformer decoder layer.
    pub const COUNT: usize = 7;

    /// All 7 projection variants in canonical index order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Q,
        Self::K,
        Self::V,
        Self::O,
        Self::Gate,
        Self::Up,
        Self::Down,
    ];

    /// Short HuggingFace projection name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q => "q_proj",
            Self::K => "k_proj",
            Self::V => "v_proj",
            Self::O => "o_proj",
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }
}

/// Active FP8 execution path reported by [`Fp8TrainStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8TrainPath {
    /// FP8 training is disabled (native BF16).
    #[default]
    Disabled,
    /// Native CUDA `sm_89+` / Hopper / Blackwell FP8 Tensor Core (`cuBLASLt` `F8E4M3`/`F8E5M2`).
    HardwareTensorCore,
    /// Numerically faithful FP8 quantize/dequantize simulation (`sm_80` / Metal / CPU).
    EmulatedDequant,
    /// Circuit-breaker tripped (or manually forced) to native BF16.
    Bf16CircuitBreaker,
}

impl From<Fp8ExecutionPath> for Fp8TrainPath {
    fn from(path: Fp8ExecutionPath) -> Self {
        match path {
            Fp8ExecutionPath::HardwareTensorCore => Self::HardwareTensorCore,
            Fp8ExecutionPath::EmulatedDequant => Self::EmulatedDequant,
            Fp8ExecutionPath::Bf16CircuitBreaker => Self::Bf16CircuitBreaker,
        }
    }
}

/// Runtime telemetry snapshot for Delayed-Scaling FP8 training inside `tensa-lm-train`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fp8TrainStats {
    /// Whether Delayed-Scaling FP8 training is enabled on this trainer.
    pub enabled: bool,
    /// Whether the attached device supports native CUDA `sm_89+` hardware FP8 Tensor Cores.
    pub hardware_fp8_supported: bool,
    /// Active execution path selected for FP8 projections.
    pub active_path: Fp8TrainPath,
    /// Total transformer linear projections tracked (`num_layers * 7` when enabled, `0` when
    /// disabled; excludes `embed_tokens` and `lm_head`).
    pub tracked_projections: usize,
    /// Number of GEMM launches executed via native SM89+ hardware FP8 Tensor Cores.
    pub hw_fp8_gemms: u64,
    /// Number of GEMM launches executed via faithful FP8 quantize/dequantize simulation.
    pub emulated_fp8_gemms: u64,
    /// Number of GEMM launches routed through BF16 fallback (circuit breaker or unaligned shape).
    pub bf16_fallback_calls: u64,
    /// Number of projections currently tripped into BF16 circuit-breaker fallback.
    pub fallen_back_projections: usize,
}

/// Host-readable delayed-scaling snapshot for a single transformer projection (read only on
/// periodic audit or test checkpoints, never on the hot training path).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fp8ProjScaleSnapshot {
    /// 0-based transformer decoder layer index.
    pub layer: usize,
    /// Linear projection kind inside the layer.
    pub proj: Fp8ProjKind,
    /// Input activation `X` (`E4M3`) delayed scale snapshot.
    pub x: Fp8ScaleSnapshot,
    /// Weight `W` (`E4M3`) delayed scale snapshot.
    pub w: Fp8ScaleSnapshot,
    /// Upstream gradient `dY` (`E5M2`) delayed scale snapshot.
    pub dy: Fp8ScaleSnapshot,
}

/// Device-resident delayed scaling buffers for one operand (`X`, `W`, or `dY`), updated purely on
/// device via [`SharedFp8TrainOps::update_delayed_scale_f32`] with zero D2H syncs.
pub(super) struct Fp8DeviceSlot<B: Backend> {
    pub(super) format: Fp8Format,
    pub(super) history_len: usize,
    pub(super) margin: i32,
    pub(super) max_nan_strikes: u32,
    /// 4-byte `u32` atomic amax accumulator (IEEE-754 non-negative float bits).
    pub(super) amax_cur_bits: B::Buffer,
    /// `history_len * 4` bytes circular history of `f32` amax values.
    pub(super) amax_history: B::Buffer,
    /// 8 bytes: `[scale: f32, inv_scale: f32]`.
    pub(super) scale_buf: B::Buffer,
    /// 16 bytes: `[cursor: u32, nan_strikes: u32, skip_step: u32, fallen_back_bf16: u32]`.
    pub(super) state_u32: B::Buffer,
}

impl<B: Backend> Fp8DeviceSlot<B> {
    fn new(dev: &B, format: Fp8Format, cfg: Fp8TrainConfig) -> Result<Self> {
        let hlen = cfg.amax_history_len.max(1);
        let amax_cur_bits = dev.alloc_zeroed_buffer(4, Placement::Device)?;
        let amax_history = dev.alloc_zeroed_buffer(hlen * 4, Placement::Device)?;
        let scale_buf = dev.device_buffer_from_slice(&[1.0_f32, 1.0_f32])?;
        let state_u32 = dev.alloc_zeroed_buffer(16, Placement::Device)?;
        Ok(Self {
            format,
            history_len: hlen,
            margin: cfg.margin,
            max_nan_strikes: cfg.max_nan_strikes,
            amax_cur_bits,
            amax_history,
            scale_buf,
            state_u32,
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(super) const fn update_params(&self) -> Fp8DelayedUpdateParams {
        Fp8DelayedUpdateParams {
            fp8_max: self.format.max_finite(),
            margin: self.margin,
            history_len: self.history_len as u32,
            max_nan_strikes: self.max_nan_strikes,
        }
    }

    fn reset(&mut self, dev: &B) -> Result<()> {
        let zero_u32 = [0_u32; 4];
        let zero_hist = vec![0.0_f32; self.history_len];
        dev.write_device_slice(&mut self.amax_cur_bits, &zero_u32[..1])?;
        dev.write_device_slice(&mut self.amax_history, &zero_hist)?;
        dev.write_device_slice(&mut self.scale_buf, &[1.0_f32, 1.0_f32])?;
        dev.write_device_slice(&mut self.state_u32, &zero_u32)?;
        Ok(())
    }

    fn read_snapshot(&self, dev: &B) -> Result<Fp8ScaleSnapshot> {
        let mut sc_bytes = [0_u8; 8];
        dev.read_device_bytes_at(&self.scale_buf, 0, &mut sc_bytes)?;
        let scale = f32::from_ne_bytes([sc_bytes[0], sc_bytes[1], sc_bytes[2], sc_bytes[3]]);
        let inv_scale = f32::from_ne_bytes([sc_bytes[4], sc_bytes[5], sc_bytes[6], sc_bytes[7]]);
        let mut st_bytes = [0_u8; 16];
        dev.read_device_bytes_at(&self.state_u32, 0, &mut st_bytes)?;
        let nan_strikes = u32::from_ne_bytes([st_bytes[4], st_bytes[5], st_bytes[6], st_bytes[7]]);
        let skip_step = u32::from_ne_bytes([st_bytes[8], st_bytes[9], st_bytes[10], st_bytes[11]]);
        let fallen = u32::from_ne_bytes([st_bytes[12], st_bytes[13], st_bytes[14], st_bytes[15]]);
        Ok(Fp8ScaleSnapshot {
            scale,
            inv_scale,
            nan_strikes,
            last_step_skipped: skip_step != 0,
            fallen_back_to_bf16: fallen != 0,
        })
    }

    fn read_max_amax(&self, dev: &B) -> Result<f32> {
        let mut bytes = vec![0_u8; self.history_len * 4];
        dev.read_device_bytes_at(&self.amax_history, 0, &mut bytes)?;
        let mut max_v = 0.0_f32;
        for &chunk in bytes.as_chunks::<4>().0 {
            let v = f32::from_ne_bytes(chunk);
            if v.is_finite() && v > max_v {
                max_v = v;
            }
        }
        Ok(max_v)
    }

    fn memory_bytes(&self) -> usize {
        self.amax_cur_bits.len_bytes()
            + self.amax_history.len_bytes()
            + self.scale_buf.len_bytes()
            + self.state_u32.len_bytes()
    }
}

pub(super) struct Fp8ProjSlots<B: Backend> {
    pub(super) x_slot: Fp8DeviceSlot<B>,
    pub(super) w_slot: Fp8DeviceSlot<B>,
    pub(super) dy_slot: Fp8DeviceSlot<B>,
    pub(super) fallen_back_to_bf16: AtomicBool,
}

impl<B: Backend> Fp8ProjSlots<B> {
    fn new(dev: &B, cfg: Fp8TrainConfig) -> Result<Self> {
        Ok(Self {
            x_slot: Fp8DeviceSlot::new(dev, Fp8Format::E4m3, cfg)?,
            w_slot: Fp8DeviceSlot::new(dev, Fp8Format::E4m3, cfg)?,
            dy_slot: Fp8DeviceSlot::new(dev, Fp8Format::E5m2, cfg)?,
            fallen_back_to_bf16: AtomicBool::new(false),
        })
    }

    pub(super) fn is_fallen_back(&self) -> bool {
        self.fallen_back_to_bf16.load(Ordering::Acquire)
    }

    fn memory_bytes(&self) -> usize {
        self.x_slot.memory_bytes() + self.w_slot.memory_bytes() + self.dy_slot.memory_bytes()
    }
}

pub(super) struct Fp8DequantScratch<B: Backend> {
    pub(super) act_dq_bf16_a: B::Buffer,
    pub(super) act_dq_bf16_c: B::Buffer,
    pub(super) weight_dq_bf16: B::Buffer,
}

impl<B: Backend> Fp8DequantScratch<B> {
    fn allocate(dev: &B, max_act_elems: usize, max_w_elems: usize) -> Result<Self> {
        Ok(Self {
            act_dq_bf16_a: dev.alloc_buffer(max_act_elems * 2, Placement::Device)?,
            act_dq_bf16_c: dev.alloc_buffer(max_act_elems * 2, Placement::Device)?,
            weight_dq_bf16: dev.alloc_buffer(max_w_elems * 2, Placement::Device)?,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.act_dq_bf16_a.len_bytes()
            + self.act_dq_bf16_c.len_bytes()
            + self.weight_dq_bf16.len_bytes()
    }
}

pub(super) struct Fp8Scratch<B: Backend> {
    pub(super) max_seq: usize,
    pub(super) act_fp8_a: B::Buffer,
    pub(super) act_fp8_b: B::Buffer,
    pub(super) act_fp8_c: B::Buffer,
    pub(super) weight_fp8: B::Buffer,
    pub(super) scratch_amax: B::Buffer,
    pub(super) dequant: Option<Fp8DequantScratch<B>>,
}

impl<B: Backend> Fp8Scratch<B> {
    fn allocate(
        dev: &B,
        cfg: &CausalLmConfig,
        max_seq: usize,
        supports_hw_fp8: bool,
    ) -> Result<Self> {
        let s = max_seq.max(16);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let max_dim = d.max(q_dim).max(kv_dim).max(inter);
        let max_act_elems = s.saturating_mul(max_dim).max(16).next_multiple_of(16);
        let max_w_elems = (q_dim.saturating_mul(d))
            .max(kv_dim.saturating_mul(d))
            .max(d.saturating_mul(q_dim))
            .max(inter.saturating_mul(d))
            .max(d.saturating_mul(inter))
            .max(16)
            .next_multiple_of(16);

        let dequant = if !supports_hw_fp8 || max_w_elems <= MAX_HW_SMALL_DEQUANT_ELEMS {
            Some(Fp8DequantScratch::allocate(
                dev,
                max_act_elems,
                max_w_elems,
            )?)
        } else {
            None
        };

        Ok(Self {
            max_seq: s,
            act_fp8_a: dev.alloc_buffer(max_act_elems, Placement::Device)?,
            act_fp8_b: dev.alloc_buffer(max_act_elems, Placement::Device)?,
            act_fp8_c: dev.alloc_buffer(max_act_elems, Placement::Device)?,
            weight_fp8: dev.alloc_buffer(max_w_elems, Placement::Device)?,
            scratch_amax: dev.alloc_zeroed_buffer(4, Placement::Device)?,
            dequant,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.act_fp8_a.len_bytes()
            + self.act_fp8_b.len_bytes()
            + self.act_fp8_c.len_bytes()
            + self.weight_fp8.len_bytes()
            + self.scratch_amax.len_bytes()
            + self
                .dequant
                .as_ref()
                .map_or(0, Fp8DequantScratch::memory_bytes)
    }
}

/// Snapshot of host-visible FP8 GEMM execution counters captured before a `TrainStepGraph` call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Fp8CounterSnapshot {
    pub(crate) hw_fp8_gemms: u64,
    pub(crate) emulated_fp8_gemms: u64,
    pub(crate) bf16_fallback_calls: u64,
}

/// Persistent per-model Delayed-Scaling FP8 training state shared across forward and backward
/// linear projections of all transformer decoder blocks (`num_hidden_layers * 7` projections,
/// strictly excluding `embed_tokens` and `lm_head`).
pub struct Fp8DelayedState<B: Backend> {
    pub(super) ops: SharedFp8TrainOps<B>,
    pub(super) cfg: Fp8TrainConfig,
    pub(super) supports_hw_fp8: bool,
    pub(super) layers: Vec<[Fp8ProjSlots<B>; Fp8ProjKind::COUNT]>,
    pub(super) scratch: Fp8Scratch<B>,
    pub(super) hw_fp8_gemms: AtomicU64,
    pub(super) emulated_fp8_gemms: AtomicU64,
    pub(super) bf16_fallback_calls: AtomicU64,
    pub(super) graph_key_deltas: HashMap<StepGraphKey, Fp8CounterSnapshot>,
}

impl<B: Backend> fmt::Debug for Fp8DelayedState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fp8DelayedState")
            .field("cfg", &self.cfg)
            .field("supports_hw_fp8", &self.supports_hw_fp8)
            .field("num_layers", &self.layers.len())
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

/// Borrowed per-layer forward FP8 context passed into `decoder.rs`.
pub(crate) struct LayerFp8Forward<'a, B: Backend> {
    pub(crate) state: &'a Fp8DelayedState<B>,
    pub(crate) layer: usize,
    /// `true` on real training forward passes (updates `x_slot`/`w_slot` delayed scale history);
    /// `false` during forward-only evaluation or activation checkpoint recomputation.
    pub(crate) update_scales: bool,
}

impl<B: TrainBackend> Fp8DelayedState<B> {
    /// Allocates device-resident delayed scaling slots for all `num_hidden_layers * 7`
    /// transformer projections and reusable FP8 scratch workspace.
    ///
    /// # Errors
    ///
    /// Propagates config validation, FP8 kernel loading, or device allocation errors.
    pub fn new(
        dev: &Arc<B>,
        model_cfg: &CausalLmConfig,
        fp8_cfg: Fp8TrainConfig,
        max_seq: usize,
    ) -> Result<Self> {
        fp8_cfg.validate()?;
        let ops = dev.load_fp8_train_ops()?;
        let caps = dev.caps();
        let supports_hw_fp8 =
            caps.kind == DeviceKind::Cuda && caps.compute_capability.is_some_and(|cc| cc >= (8, 9));

        let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
        for _ in 0..model_cfg.num_hidden_layers {
            layers.push([
                Fp8ProjSlots::new(dev.as_ref(), fp8_cfg)?,
                Fp8ProjSlots::new(dev.as_ref(), fp8_cfg)?,
                Fp8ProjSlots::new(dev.as_ref(), fp8_cfg)?,
                Fp8ProjSlots::new(dev.as_ref(), fp8_cfg)?,
                Fp8ProjSlots::new(dev.as_ref(), fp8_cfg)?,
                Fp8ProjSlots::new(dev.as_ref(), fp8_cfg)?,
                Fp8ProjSlots::new(dev.as_ref(), fp8_cfg)?,
            ]);
        }
        let scratch = Fp8Scratch::allocate(dev.as_ref(), model_cfg, max_seq, supports_hw_fp8)?;
        Ok(Self {
            ops,
            cfg: fp8_cfg,
            supports_hw_fp8,
            layers,
            scratch,
            hw_fp8_gemms: AtomicU64::new(0),
            emulated_fp8_gemms: AtomicU64::new(0),
            bf16_fallback_calls: AtomicU64::new(0),
            graph_key_deltas: HashMap::new(),
        })
    }
}

impl<B: Backend> Fp8DelayedState<B> {
    /// Grows FP8 activation scratch if `needed_seq > scratch.max_seq`. Returns `true` when
    /// buffers were reallocated (caller must invalidate cached whole-step CUDA Graphs).
    ///
    /// # Errors
    ///
    /// Propagates device allocation errors.
    pub fn ensure_capacity(
        &mut self,
        dev: &B,
        model_cfg: &CausalLmConfig,
        needed_seq: usize,
    ) -> Result<bool> {
        if needed_seq > self.scratch.max_seq {
            let next = needed_seq.next_power_of_two().max(64);
            self.scratch = Fp8Scratch::allocate(dev, model_cfg, next, self.supports_hw_fp8)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Borrows a per-layer forward context for `decoder.rs`.
    pub(crate) const fn layer_forward_ctx(
        &self,
        layer: usize,
        update_scales: bool,
    ) -> LayerFp8Forward<'_, B> {
        LayerFp8Forward {
            state: self,
            layer,
            update_scales,
        }
    }

    /// Active FP8 configuration.
    #[must_use]
    pub const fn config(&self) -> Fp8TrainConfig {
        self.cfg
    }

    /// Snapshots current `(hw, emulated, bf16_fallback)` counters before a `TrainStepGraph` call.
    #[must_use]
    pub(crate) fn counter_snapshot(&self) -> Fp8CounterSnapshot {
        Fp8CounterSnapshot {
            hw_fp8_gemms: self.hw_fp8_gemms.load(Ordering::Relaxed),
            emulated_fp8_gemms: self.emulated_fp8_gemms.load(Ordering::Relaxed),
            bf16_fallback_calls: self.bf16_fallback_calls.load(Ordering::Relaxed),
        }
    }

    /// Reconciles FP8 GEMM counters across eager/capture and single-launch CUDA Graph replay.
    ///
    /// During eager execution or stream capture (`!replayed`), records the exact counter delta
    /// produced by encoding `key`. On subsequent CUDA Graph replays (`replayed`), credits that
    /// delta so `stats()` faithfully reports GPU-executed FP8 GEMMs without host re-encoding.
    pub(crate) fn finish_step_graph_exec(
        &mut self,
        key: StepGraphKey,
        replayed: bool,
        before: Fp8CounterSnapshot,
    ) {
        if replayed {
            if let Some(&delta) = self.graph_key_deltas.get(&key) {
                if delta.hw_fp8_gemms > 0 {
                    self.hw_fp8_gemms
                        .fetch_add(delta.hw_fp8_gemms, Ordering::Relaxed);
                }
                if delta.emulated_fp8_gemms > 0 {
                    self.emulated_fp8_gemms
                        .fetch_add(delta.emulated_fp8_gemms, Ordering::Relaxed);
                }
                if delta.bf16_fallback_calls > 0 {
                    self.bf16_fallback_calls
                        .fetch_add(delta.bf16_fallback_calls, Ordering::Relaxed);
                }
            }
        } else {
            let after = self.counter_snapshot();
            let delta = Fp8CounterSnapshot {
                hw_fp8_gemms: after.hw_fp8_gemms.saturating_sub(before.hw_fp8_gemms),
                emulated_fp8_gemms: after
                    .emulated_fp8_gemms
                    .saturating_sub(before.emulated_fp8_gemms),
                bf16_fallback_calls: after
                    .bf16_fallback_calls
                    .saturating_sub(before.bf16_fallback_calls),
            };
            self.graph_key_deltas.insert(key, delta);
        }
    }

    /// Drops cached per-graph counter deltas when step graphs are invalidated.
    pub(crate) fn clear_graph_deltas(&mut self) {
        self.graph_key_deltas.clear();
    }

    /// Total GPU memory in bytes occupied by per-projection delayed scaling state and scratch.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let slots_bytes: usize = self
            .layers
            .iter()
            .flat_map(|l| l.iter())
            .map(Fp8ProjSlots::memory_bytes)
            .sum();
        slots_bytes + self.scratch.memory_bytes()
    }

    /// Returns a snapshot of FP8 execution counters and active path without any device sync.
    #[must_use]
    pub fn stats(&self) -> Fp8TrainStats {
        let tracked = self.layers.len() * Fp8ProjKind::COUNT;
        let fallen_back = self
            .layers
            .iter()
            .flat_map(|l| l.iter())
            .filter(|p| p.is_fallen_back())
            .count();
        let active_path = if tracked > 0 && fallen_back == tracked {
            Fp8TrainPath::Bf16CircuitBreaker
        } else if self.supports_hw_fp8 {
            Fp8TrainPath::HardwareTensorCore
        } else {
            Fp8TrainPath::EmulatedDequant
        };
        Fp8TrainStats {
            enabled: true,
            hardware_fp8_supported: self.supports_hw_fp8,
            active_path,
            tracked_projections: tracked,
            hw_fp8_gemms: self.hw_fp8_gemms.load(Ordering::Relaxed),
            emulated_fp8_gemms: self.emulated_fp8_gemms.load(Ordering::Relaxed),
            bf16_fallback_calls: self.bf16_fallback_calls.load(Ordering::Relaxed),
            fallen_back_projections: fallen_back,
        }
    }

    /// Synchronizes host circuit-breaker flags from device `state_u32` across all tracked
    /// projections and returns every projection's delayed-scaling snapshot (call on audit/logging
    /// checkpoints, never inside the hot step loop).
    ///
    /// # Errors
    ///
    /// Propagates device readback errors.
    pub fn sync_circuit_breakers(&self, dev: &B) -> Result<Vec<Fp8ProjScaleSnapshot>> {
        let mut out = Vec::with_capacity(self.layers.len() * Fp8ProjKind::COUNT);
        for (l, layer_slots) in self.layers.iter().enumerate() {
            for (idx, slot) in layer_slots.iter().enumerate() {
                let sx = slot.x_slot.read_snapshot(dev)?;
                let sw = slot.w_slot.read_snapshot(dev)?;
                let sdy = slot.dy_slot.read_snapshot(dev)?;
                if sx.fallen_back_to_bf16 || sw.fallen_back_to_bf16 || sdy.fallen_back_to_bf16 {
                    slot.fallen_back_to_bf16.store(true, Ordering::Release);
                }
                out.push(Fp8ProjScaleSnapshot {
                    layer: l,
                    proj: Fp8ProjKind::ALL[idx],
                    x: sx,
                    w: sw,
                    dy: sdy,
                });
            }
        }
        Ok(out)
    }

    /// Samples live [`Fp8StepTelemetry`]. When `sync_amax` is `false`, performs zero device
    /// synchronizations (atomic counters only); when `sync_amax` is `true` (audit/log steps),
    /// synchronizes circuit-breaker strikes and reads the maximum finite `amax` across all
    /// tracked projections.
    ///
    /// # Errors
    ///
    /// Propagates device readback errors when `sync_amax == true`.
    pub fn sample_telemetry(&self, dev: &B, sync_amax: bool) -> Result<Fp8StepTelemetry> {
        if !sync_amax {
            return Ok(Fp8StepTelemetry::from_stats(self.stats(), 0, None));
        }
        let snaps = self.sync_circuit_breakers(dev)?;
        let mut strikes = 0_u64;
        for ps in &snaps {
            strikes = strikes
                .saturating_add(u64::from(ps.x.nan_strikes))
                .saturating_add(u64::from(ps.w.nan_strikes))
                .saturating_add(u64::from(ps.dy.nan_strikes));
        }
        let mut amax_max = 0.0_f32;
        for layer_slots in &self.layers {
            for slot in layer_slots {
                for cur in [
                    slot.x_slot.read_max_amax(dev)?,
                    slot.w_slot.read_max_amax(dev)?,
                    slot.dy_slot.read_max_amax(dev)?,
                ] {
                    if cur.is_finite() && cur > amax_max {
                        amax_max = cur;
                    }
                }
            }
        }
        Ok(Fp8StepTelemetry::from_stats(
            self.stats(),
            strikes,
            (amax_max > 0.0).then_some(amax_max),
        ))
    }

    /// Manually forces all tracked projections onto the BF16 circuit-breaker fallback path.
    pub fn force_bf16_fallback(&self) {
        for layer_slots in &self.layers {
            for slot in layer_slots {
                slot.fallen_back_to_bf16.store(true, Ordering::Release);
            }
        }
    }

    /// Resets all device delayed-scaling slots (`amax_history = 0`, `scale = 1.0`,
    /// `nan_strikes = 0`) and clears every BF16 circuit breaker so FP8 training resumes cleanly.
    ///
    /// # Errors
    ///
    /// Propagates device write errors.
    pub fn reset_circuit_breakers(&mut self, dev: &B) -> Result<()> {
        for layer_slots in &mut self.layers {
            for slot in layer_slots {
                slot.x_slot.reset(dev)?;
                slot.w_slot.reset(dev)?;
                slot.dy_slot.reset(dev)?;
                slot.fallen_back_to_bf16.store(false, Ordering::Release);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_train_config_defaults_validation_and_first_last_guard() {
        let def = Fp8TrainConfig::default();
        assert!(!def.enabled);
        assert_eq!(def.amax_history_len, 16);
        assert_eq!(def.margin, 0);
        assert_eq!(def.max_nan_strikes, 3);
        assert!(def.fast_accum);
        assert!(def.first_last_bf16);
        assert!(def.validate().is_ok());

        let en = Fp8TrainConfig::enabled_default();
        assert!(en.enabled);
        assert!(en.first_last_bf16);
        assert!(en.validate().is_ok());

        assert!(
            Fp8TrainConfig {
                amax_history_len: 0,
                ..en
            }
            .validate()
            .is_err()
        );
        assert!(Fp8TrainConfig { margin: 9, ..en }.validate().is_err());
        assert!(
            Fp8TrainConfig {
                first_last_bf16: false,
                ..en
            }
            .validate()
            .is_err()
        );

        assert!(!en.should_use_fp8_for_tensor("model.embed_tokens.weight"));
        assert!(!en.should_use_fp8_for_tensor("lm_head.weight"));
        assert!(!en.should_use_fp8_for_tensor("model.layers.0.input_layernorm.weight"));
        assert!(!en.should_use_fp8_for_tensor("model.layers.0.self_attn.q_proj.bias"));
        assert!(!en.should_use_fp8_for_tensor("model.norm.weight"));
        for proj in Fp8ProjKind::ALL {
            let name = format!("model.layers.0.self_attn.{}.weight", proj.name());
            assert!(en.should_use_fp8_for_tensor(&name));
            assert!(!def.should_use_fp8_for_tensor(&name));
        }
    }
}
