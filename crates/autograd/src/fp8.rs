//! Mixed-Precision FP8 (`F8E4M3` forward × `F8E5M2` backward) Differentiable Linear Layer
//! (`LinearFp8Fn`) with Device-Resident Delayed Scaling & `max_nan_strikes` BF16 Circuit Breaker
//! (`clade:DES-545` §2.2 #3 & §2.3 #5, `clade:PLAN-125` PR-6.2).
//!
//! Strict whitelist policy: ONLY Linear / GEMM projections enter FP8 (`F8E4M3` for activations
//! `X` and weights `W`; `F8E5M2` for upstream gradients `dY`). Norms, Softmax, Attention, and
//! Losses remain in BF16/FP32.
//!
//! On Ada / Hopper / Blackwell (`SM >= 8.9`), `try_encode_fp8_gemm_ex` dispatches directly to
//! `cuBLASLt` hardware FP8 Tensor Cores (`F8E4M3 × F8E4M3` forward, `F8E5M2 × F8E4M3` backward)
//! with zero D2H host synchronizations. On CPU / Apple Metal / pre-SM89 devices, the exact same
//! quantized FP8 operands are dequantized and multiplied so numerical convergence and delayed
//! scaling parity remain identical across all three backends.
#![forbid(unsafe_code)]

use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use tensa_core::{
    Backend, CommandList, DType, DeviceBuffer, Fp8GemmDescriptor, GemmDescriptor, GemmLayout,
    KernelEncoder, Placement,
};
use tensa_ops::{Fp8DelayedUpdateParams, Fp8Format, SharedFp8TrainOps, TrainBackend};
use tensa_tensor::{Device, Layout, PrimBackend, Shape, Tensor};

use crate::{
    custom::{CustomFunction, FunctionCtx, apply_custom},
    error::{AutogradError, Result},
    variable::Variable,
};

/// Configuration for [`Fp8LinearState`] delayed per-tensor amax scaling and BF16 fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8LinearConfig {
    /// Circular amax history window length (default `16`).
    pub history_len: usize,
    /// Power-of-two safety margin (`scale = fp8_max / (amax * 2^margin)`, default `0`).
    pub margin: i32,
    /// Number of non-finite (`NaN`/`Inf`) amax strikes before circuit-breaking to BF16 (default
    /// `3`; `0` disables fallback).
    pub max_nan_strikes: u32,
    /// Enable `CUBLASLT_MATMUL_DESC_FAST_ACCUM` on hardware FP8 Tensor Cores (default `true`).
    pub fast_accum: bool,
}

impl Default for Fp8LinearConfig {
    fn default() -> Self {
        Self {
            history_len: 16,
            margin: 0,
            max_nan_strikes: 3,
            fast_accum: true,
        }
    }
}

/// Host-readable snapshot of a single FP8 delayed scaling slot (read only on logging / audit
/// checkpoints, never in the hot training loop).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fp8ScaleSnapshot {
    /// Current quantization scale (`fp8 = clamp(val * scale)`).
    pub scale: f32,
    /// Current inverse scale (`val ~= fp8 * inv_scale`).
    pub inv_scale: f32,
    /// Cumulative non-finite strikes recorded on device.
    pub nan_strikes: u32,
    /// Whether the most recent update observed a non-finite amax and flagged a skip.
    pub last_step_skipped: bool,
    /// Whether `nan_strikes >= max_nan_strikes` tripped the BF16 circuit breaker.
    pub fallen_back_to_bf16: bool,
}

/// Device-resident delayed scaling buffers for one operand (`X`, `W`, or `dY`), updated purely on
/// device via [`SharedFp8TrainOps::update_delayed_scale_f32`] with zero D2H syncs.
struct Fp8DeviceSlot<B: Backend> {
    format: Fp8Format,
    history_len: usize,
    margin: i32,
    max_nan_strikes: u32,
    /// 4-byte `u32` atomic amax accumulator (non-negative IEEE float bits).
    amax_cur_bits: B::Buffer,
    /// `history_len * 4` bytes circular history of `f32` amax values.
    amax_history: B::Buffer,
    /// 8 bytes: `[scale: f32, inv_scale: f32]`.
    scale_buf: B::Buffer,
    /// 16 bytes: `[cursor: u32, nan_strikes: u32, skip_step: u32, fallen_back_bf16: u32]`.
    state_u32: B::Buffer,
}

fn commit_stream_ordered<B: Backend>(backend: &B, batch: B::Batch) -> Result<()> {
    if backend.supports_whole_step_graph() {
        let _pending = batch.commit_async();
        Ok(())
    } else {
        batch.commit_and_wait()?;
        Ok(())
    }
}

impl<B: Backend> Fp8DeviceSlot<B> {
    fn new(backend: &B, format: Fp8Format, cfg: Fp8LinearConfig) -> Result<Self> {
        let hlen = cfg.history_len.max(1);
        let amax_cur_bits = backend.alloc_zeroed_buffer(4, Placement::Device)?;
        let amax_history = backend.alloc_zeroed_buffer(hlen * 4, Placement::Device)?;
        let mut scale_buf = backend.alloc_buffer(8, Placement::Device)?;
        backend.write_device_slice(&mut scale_buf, &[1.0_f32, 1.0_f32])?;
        let state_u32 = backend.alloc_zeroed_buffer(16, Placement::Device)?;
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

    fn update_params(&self) -> Fp8DelayedUpdateParams {
        Fp8DelayedUpdateParams {
            fp8_max: self.format.max_finite(),
            margin: self.margin,
            history_len: self.history_len as u32,
            max_nan_strikes: self.max_nan_strikes,
        }
    }

    fn reset(&mut self, backend: &B) -> Result<()> {
        let zero_u32 = [0_u32; 4];
        let zero_hist = vec![0.0_f32; self.history_len];
        backend.write_device_slice(&mut self.amax_cur_bits, &zero_u32[..1])?;
        backend.write_device_slice(&mut self.amax_history, &zero_hist)?;
        backend.write_device_slice(&mut self.scale_buf, &[1.0_f32, 1.0_f32])?;
        backend.write_device_slice(&mut self.state_u32, &zero_u32)?;
        Ok(())
    }

    fn read_snapshot(&self, backend: &B) -> Result<Fp8ScaleSnapshot> {
        let mut sc_bytes = [0_u8; 8];
        backend.read_device_bytes_at(&self.scale_buf, 0, &mut sc_bytes)?;
        let scale = f32::from_ne_bytes([sc_bytes[0], sc_bytes[1], sc_bytes[2], sc_bytes[3]]);
        let inv_scale = f32::from_ne_bytes([sc_bytes[4], sc_bytes[5], sc_bytes[6], sc_bytes[7]]);
        let mut st_bytes = [0_u8; 16];
        backend.read_device_bytes_at(&self.state_u32, 0, &mut st_bytes)?;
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
}

struct Fp8StateInner<B: Backend> {
    x_slot: Fp8DeviceSlot<B>,
    w_slot: Fp8DeviceSlot<B>,
    dy_slot: Fp8DeviceSlot<B>,
    /// 4-byte scratch amax sink used during backward transpose quantization of `X`/`W` so
    /// backward never perturbs the next step's forward `x_slot`/`w_slot` amax accumulators.
    scratch_amax: B::Buffer,
}

/// Active execution backend path for [`Fp8LinearState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8ExecutionPath {
    /// Native CUDA `sm_89+` hardware FP8 Tensor Core (`cuBLASLt` `F8E4M3`/`F8E5M2`).
    HardwareTensorCore,
    /// Numerically faithful FP8 quantize/dequantize fallback (`sm_80` / Apple Metal / CPU).
    EmulatedDequant,
    /// Circuit-breaker tripped to native BF16 (`nan_strikes >= max_nan_strikes` or forced).
    Bf16CircuitBreaker,
}

/// Runtime execution telemetry counters for [`Fp8LinearState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Fp8LinearStats {
    /// Whether the underlying device supports native `sm_89+` hardware FP8 Tensor Cores.
    pub hardware_fp8_supported: bool,
    /// Number of GEMM launches executed via native hardware FP8 Tensor Cores.
    pub hw_fp8_gemms: u64,
    /// Number of GEMM launches executed via exact FP8 dequantization fallback.
    pub emulated_fp8_gemms: u64,
    /// Number of `linear_fp8` calls routed through BF16 circuit-breaker fallback.
    pub bf16_fallback_calls: u64,
}

/// Persistent per-layer FP8 delayed scaling state (`X` E4M3, `W` E4M3, `dY` E5M2) with automatic
/// `max_nan_strikes` BF16 circuit-breaker fallback (`clade:PLAN-125` PR-6.2).
pub struct Fp8LinearState<B: Backend> {
    backend: Arc<B>,
    ops: Arc<SharedFp8TrainOps<B>>,
    cfg: Fp8LinearConfig,
    inner: Mutex<Fp8StateInner<B>>,
    fallen_back_to_bf16: AtomicBool,
    hw_fp8_gemms: AtomicU64,
    emulated_fp8_gemms: AtomicU64,
    bf16_fallback_calls: AtomicU64,
}

impl<B: Backend> fmt::Debug for Fp8LinearState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fp8LinearState")
            .field("cfg", &self.cfg)
            .field(
                "fallen_back_to_bf16",
                &self.fallen_back_to_bf16.load(Ordering::Acquire),
            )
            .finish_non_exhaustive()
    }
}

impl<B: TrainBackend> Fp8LinearState<B> {
    /// Creates a new per-layer [`Fp8LinearState`] allocating device delayed-scaling buffers for
    /// input `X` (E4M3), weight `W` (E4M3), and upstream gradient `dY` (E5M2).
    ///
    /// # Errors
    /// Propagates kernel loading or device buffer allocation errors.
    pub fn new(backend: Arc<B>, cfg: Fp8LinearConfig) -> Result<Arc<Self>> {
        let ops = Arc::new(backend.load_fp8_train_ops()?);
        let x_slot = Fp8DeviceSlot::new(backend.as_ref(), Fp8Format::E4m3, cfg)?;
        let w_slot = Fp8DeviceSlot::new(backend.as_ref(), Fp8Format::E4m3, cfg)?;
        let dy_slot = Fp8DeviceSlot::new(backend.as_ref(), Fp8Format::E5m2, cfg)?;
        let scratch_amax = backend.alloc_zeroed_buffer(4, Placement::Device)?;
        Ok(Arc::new(Self {
            backend,
            ops,
            cfg,
            inner: Mutex::new(Fp8StateInner {
                x_slot,
                w_slot,
                dy_slot,
                scratch_amax,
            }),
            fallen_back_to_bf16: AtomicBool::new(false),
            hw_fp8_gemms: AtomicU64::new(0),
            emulated_fp8_gemms: AtomicU64::new(0),
            bf16_fallback_calls: AtomicU64::new(0),
        }))
    }

    /// Returns `true` when the attached device supports native CUDA `sm_89+` FP8 Tensor Cores.
    #[must_use]
    pub fn is_hardware_fp8_supported(&self) -> bool {
        let caps = self.backend.caps();
        caps.kind == tensa_core::DeviceKind::Cuda
            && caps.compute_capability.is_some_and(|cc| cc >= (8, 9))
    }

    /// Returns the active execution path that the next `linear_fp8` call will select.
    #[must_use]
    pub fn execution_path(&self) -> Fp8ExecutionPath {
        if self.is_fallen_back_to_bf16() {
            Fp8ExecutionPath::Bf16CircuitBreaker
        } else if self.is_hardware_fp8_supported() {
            Fp8ExecutionPath::HardwareTensorCore
        } else {
            Fp8ExecutionPath::EmulatedDequant
        }
    }

    /// Snapshot of hardware vs emulated vs BF16 fallback execution counts.
    #[must_use]
    pub fn stats(&self) -> Fp8LinearStats {
        Fp8LinearStats {
            hardware_fp8_supported: self.is_hardware_fp8_supported(),
            hw_fp8_gemms: self.hw_fp8_gemms.load(Ordering::Relaxed),
            emulated_fp8_gemms: self.emulated_fp8_gemms.load(Ordering::Relaxed),
            bf16_fallback_calls: self.bf16_fallback_calls.load(Ordering::Relaxed),
        }
    }

    /// Returns `true` if the layer has tripped its `max_nan_strikes` circuit breaker and switched
    /// cleanly to BF16 execution.
    #[must_use]
    pub fn is_fallen_back_to_bf16(&self) -> bool {
        self.fallen_back_to_bf16.load(Ordering::Acquire)
    }

    /// Synchronizes host circuit-breaker flag with device `state_u32` (call on periodic audit /
    /// logging steps or after overflow recovery; NOT required on every hot step).
    ///
    /// Returns `(x_snapshot, w_snapshot, dy_snapshot)`.
    ///
    /// # Errors
    /// Propagates device readback errors.
    pub fn sync_circuit_breaker(
        &self,
    ) -> Result<(Fp8ScaleSnapshot, Fp8ScaleSnapshot, Fp8ScaleSnapshot)> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sx = guard.x_slot.read_snapshot(self.backend.as_ref())?;
        let sw = guard.w_slot.read_snapshot(self.backend.as_ref())?;
        let sdy = guard.dy_slot.read_snapshot(self.backend.as_ref())?;
        if sx.fallen_back_to_bf16 || sw.fallen_back_to_bf16 || sdy.fallen_back_to_bf16 {
            self.fallen_back_to_bf16.store(true, Ordering::Release);
        }
        Ok((sx, sw, sdy))
    }

    /// Manually forces BF16 fallback (e.g. from an external global strike monitor).
    pub fn force_bf16_fallback(&self) {
        self.fallen_back_to_bf16.store(true, Ordering::Release);
    }

    /// Resets the device delayed-scaling slots (`amax_history`, `scale = 1.0`, `nan_strikes = 0`)
    /// and clears the BF16 circuit breaker so FP8 execution can resume cleanly after recovering
    /// from a transient `Inf`/`NaN` spike.
    ///
    /// # Errors
    /// Propagates device write errors.
    pub fn reset_circuit_breaker(&self) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.x_slot.reset(self.backend.as_ref())?;
        guard.w_slot.reset(self.backend.as_ref())?;
        guard.dy_slot.reset(self.backend.as_ref())?;
        self.fallen_back_to_bf16.store(false, Ordering::Release);
        Ok(())
    }

    /// Configuration active on this layer.
    #[must_use]
    pub const fn config(&self) -> Fp8LinearConfig {
        self.cfg
    }
}

/// Helper executing `C[M, N] = A_fp8[M, K] @ B_fp8[N, K]^T (+ bias)` using hardware
/// `try_encode_fp8_gemm_ex` when available (Ada/Hopper/Blackwell SM89+), falling back cleanly to
/// exact FP8 dequantization + GEMM on CPU / Metal / pre-SM89.
#[allow(clippy::too_many_arguments)]
fn fp8_nt_gemm_with_fallback<B: PrimBackend + TrainBackend>(
    device: &Device<B>,
    state: &Fp8LinearState<B>,
    a_fp8: &B::Buffer,
    b_fp8: &B::Buffer,
    a_inv_scale: &B::Buffer,
    b_inv_scale: &B::Buffer,
    a_format: Fp8Format,
    b_format: Fp8Format,
    bias: Option<&Tensor<B>>,
    m: usize,
    n: usize,
    k: usize,
    out_dtype: DType,
    fast_accum: bool,
) -> Result<Tensor<B>> {
    let ops = &state.ops;
    let backend = device.backend();
    let out_elem_b = out_dtype.byte_size();
    let out_buf = Arc::new(
        device
            .allocator()
            .alloc(m * n * out_elem_b, device.placement())?,
    );
    let desc = Fp8GemmDescriptor {
        base: GemmDescriptor {
            layout: GemmLayout::Nt,
            in_dtype: a_format.dtype(),
            out_dtype,
            m,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
        },
        b_dtype: Some(b_format.dtype()),
        fast_accum,
    };

    // Materialize optional bias conversion BEFORE opening a backend command batch so all lazy
    // tensor queue ops flush cleanly and stay alive through submission (`P0-4`).
    let bias_cont = bias
        .map(|b| b.to_dtype(out_dtype)?.contiguous())
        .transpose()?;
    if bias_cont.is_some() {
        device.flush()?;
    }

    // Fast path: hardware FP8 Tensor Core GEMM via `cuBLASLt` (SM89+ Ada/Hopper/Blackwell).
    // Only open a batch for `try_encode_fp8_gemm_ex` when the hardware actually supports native
    // FP8 Tensor Cores, and never drop an uncommitted Metal 4 command batch.
    // Note: cuBLASLt FP8 `CUBLASLT_EPILOGUE_BIAS` requires BF16/F16 outputs; for F32 outputs with
    // bias, execute the hardware FP8 GEMM without fused bias and add bias cleanly afterward.
    let fuse_bias_in_hw = matches!(out_dtype, DType::BF16 | DType::F16);
    let supports_hw_fp8 = backend.caps().kind == tensa_core::DeviceKind::Cuda
        && backend
            .caps()
            .compute_capability
            .is_some_and(|cc| cc >= (8, 9));
    let hw_ok = if supports_hw_fp8 {
        let mut batch = backend.begin_batch()?;
        let a_v = a_fp8.slice(0, m * k)?;
        let b_v = b_fp8.slice(0, n * k)?;
        // `scale_buf` layout is `[scale: f32, inv_scale: f32]`; cuBLASLt expects dequant scale
        // (`inv_scale` at byte offset 4).
        let a_sc_v = a_inv_scale.slice(4, 4)?;
        let b_sc_v = b_inv_scale.slice(4, 4)?;
        let c_v = out_buf.view()?;
        let bias_v = if fuse_bias_in_hw {
            bias_cont.as_ref().map(|b| b.storage().view()).transpose()?
        } else {
            None
        };
        let encoded =
            batch.try_encode_fp8_gemm_ex(a_v, b_v, a_sc_v, b_sc_v, bias_v, c_v, None, desc)?;
        if encoded {
            commit_stream_ordered(backend.as_ref(), batch)?;
            true
        } else {
            // Empty CUDA batch: commit_async is a no-op and releases pooled storage cleanly.
            let _ = batch.commit_async();
            false
        }
    } else {
        false
    };
    if hw_ok {
        state.hw_fp8_gemms.fetch_add(1, Ordering::Relaxed);
        let mut y = Tensor::from_storage(
            device.clone(),
            out_buf,
            Layout::contiguous(Shape::new(vec![m, n])),
            out_dtype,
        )?;
        if !fuse_bias_in_hw && let Some(ref b) = bias_cont {
            y = y.add(b)?;
        }
        return Ok(y);
    }

    state.emulated_fp8_gemms.fetch_add(1, Ordering::Relaxed);

    // Portable path (CPU / Apple Metal / pre-SM89): dequantize the exact FP8 operands with the
    // exact delayed inv_scales on device and multiply so FP8 numerical semantics are 100% faithful.
    let a_dq_buf = Arc::new(device.allocator().alloc(m * k * 4, device.placement())?);
    let b_dq_buf = Arc::new(device.allocator().alloc(n * k * 4, device.placement())?);
    {
        let mut batch = backend.begin_batch()?;
        ops.dequant_to_f32(
            &mut batch,
            a_fp8.slice(0, m * k)?,
            a_dq_buf.view()?,
            a_inv_scale.slice(4, 4)?,
            m * k,
            a_format,
        )?;
        ops.dequant_to_f32(
            &mut batch,
            b_fp8.slice(0, n * k)?,
            b_dq_buf.view()?,
            b_inv_scale.slice(4, 4)?,
            n * k,
            b_format,
        )?;
        commit_stream_ordered(backend.as_ref(), batch)?;
    }
    let a_dq = Tensor::from_storage(
        device.clone(),
        a_dq_buf,
        Layout::contiguous(Shape::new(vec![m, k])),
        DType::F32,
    )?;
    let b_dq = Tensor::from_storage(
        device.clone(),
        b_dq_buf,
        Layout::contiguous(Shape::new(vec![n, k])),
        DType::F32,
    )?;
    let mut y = a_dq.matmul_transposed(&b_dq, false, true)?;
    if let Some(b) = bias {
        let bf = if b.dtype() == DType::F32 {
            b.clone()
        } else {
            b.to_dtype(DType::F32)?
        };
        y = y.add(&bf)?;
    }
    if out_dtype != DType::F32 {
        y = y.to_dtype(out_dtype)?;
    }
    Ok(y)
}

/// Differentiable [`CustomFunction`] implementing mixed FP8 `Linear` (`E4M3 × E4M3` forward,
/// `E5M2 × E4M3` backward for `dX` and `dW`, zero-D2H device delayed scaling).
pub struct LinearFp8Fn<B: Backend> {
    state: Arc<Fp8LinearState<B>>,
    bias_dtype: Option<DType>,
    out_dtype: DType,
}

impl<B: Backend> fmt::Debug for LinearFp8Fn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LinearFp8Fn")
            .field("bias_dtype", &self.bias_dtype)
            .field("out_dtype", &self.out_dtype)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for LinearFp8Fn<B> {
    fn name(&self) -> &'static str {
        "LinearFp8Fn"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        let x = inputs[0].contiguous()?;
        let w = inputs[1].contiguous()?;
        let bias = self.bias_dtype.is_some().then(|| inputs[2].clone());
        if x.rank() != 2 || w.rank() != 2 {
            return Err(AutogradError::InvalidGrad(format!(
                "LinearFp8Fn expects 2D x and 2D weight, got {:?} and {:?}",
                x.dims(),
                w.dims()
            )));
        }
        let m = x.dims()[0];
        let k = x.dims()[1];
        let n = w.dims()[0];
        if w.dims()[1] != k {
            return Err(AutogradError::InvalidGrad(format!(
                "LinearFp8Fn K mismatch: x={:?}, w={:?}",
                x.dims(),
                w.dims()
            )));
        }

        let device = x.device().clone();
        // Materialize any non-F32/non-BF16 operands (e.g. F16) BEFORE opening a backend batch so
        // no nested `device.flush()` occurs and temporary buffers stay alive through commit.
        let x_mat = if matches!(x.dtype(), DType::F32 | DType::BF16) {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?.contiguous()?
        };
        let w_mat = if matches!(w.dtype(), DType::F32 | DType::BF16) {
            w.clone()
        } else {
            w.to_dtype(DType::F32)?.contiguous()?
        };
        device.flush()?;
        ctx.save_for_backward(vec![x, w]);

        let backend = device.backend();
        let x_fp8 = device.allocator().alloc(m * k, device.placement())?;
        let w_fp8 = device.allocator().alloc(n * k, device.placement())?;

        let guard = self
            .state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let mut batch = backend.begin_batch()?;
            let x_sc = guard.x_slot.scale_buf.slice(0, 4)?;
            let x_amax = guard.x_slot.amax_cur_bits.slice(0, 4)?;
            match x_mat.dtype() {
                DType::BF16 => self.state.ops.quant_amax_bf16(
                    &mut batch,
                    x_mat.storage().view()?,
                    x_fp8.view()?,
                    x_sc,
                    x_amax,
                    m * k,
                    Fp8Format::E4m3,
                )?,
                _ => self.state.ops.quant_amax_f32(
                    &mut batch,
                    x_mat.storage().view()?,
                    x_fp8.view()?,
                    x_sc,
                    x_amax,
                    m * k,
                    Fp8Format::E4m3,
                )?,
            }

            let w_sc = guard.w_slot.scale_buf.slice(0, 4)?;
            let w_amax = guard.w_slot.amax_cur_bits.slice(0, 4)?;
            match w_mat.dtype() {
                DType::BF16 => self.state.ops.quant_amax_bf16(
                    &mut batch,
                    w_mat.storage().view()?,
                    w_fp8.view()?,
                    w_sc,
                    w_amax,
                    n * k,
                    Fp8Format::E4m3,
                )?,
                _ => self.state.ops.quant_amax_f32(
                    &mut batch,
                    w_mat.storage().view()?,
                    w_fp8.view()?,
                    w_sc,
                    w_amax,
                    n * k,
                    Fp8Format::E4m3,
                )?,
            }
            commit_stream_ordered(backend.as_ref(), batch)?;
        }

        let y = fp8_nt_gemm_with_fallback(
            &device,
            self.state.as_ref(),
            x_fp8.buffer(),
            w_fp8.buffer(),
            &guard.x_slot.scale_buf,
            &guard.w_slot.scale_buf,
            Fp8Format::E4m3,
            Fp8Format::E4m3,
            bias.as_ref(),
            m,
            n,
            k,
            self.out_dtype,
            self.state.cfg.fast_accum,
        )?;

        // Update device delayed scale history for X and W (0 D2H syncs!).
        {
            let mut batch = backend.begin_batch()?;
            let xp = guard.x_slot.update_params();
            self.state.ops.update_delayed_scale_f32(
                &mut batch,
                guard.x_slot.amax_cur_bits.slice(0, 4)?,
                guard
                    .x_slot
                    .amax_history
                    .slice(0, guard.x_slot.history_len * 4)?,
                guard.x_slot.scale_buf.slice(0, 8)?,
                guard.x_slot.state_u32.slice(0, 16)?,
                xp,
            )?;
            let wp = guard.w_slot.update_params();
            self.state.ops.update_delayed_scale_f32(
                &mut batch,
                guard.w_slot.amax_cur_bits.slice(0, 4)?,
                guard
                    .w_slot
                    .amax_history
                    .slice(0, guard.w_slot.history_len * 4)?,
                guard.w_slot.scale_buf.slice(0, 8)?,
                guard.w_slot.state_u32.slice(0, 16)?,
                wp,
            )?;
            commit_stream_ordered(backend.as_ref(), batch)?;
        }
        Ok(y)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let x = &saved[0];
        let w = &saved[1];
        let dy = grad_output.data().contiguous()?;
        let m = x.dims()[0];
        let k = x.dims()[1];
        let n = w.dims()[0];
        let device = x.device().clone();
        // Materialize any F16/non-standard operands BEFORE opening the backend command batch.
        let dy_mat = if matches!(dy.dtype(), DType::F32 | DType::BF16) {
            dy
        } else {
            dy.to_dtype(DType::F32)?.contiguous()?
        };
        let w_mat = if matches!(w.dtype(), DType::F32 | DType::BF16) {
            w.clone()
        } else {
            w.to_dtype(DType::BF16)?.contiguous()?
        };
        let x_mat = if matches!(x.dtype(), DType::F32 | DType::BF16) {
            x.clone()
        } else {
            x.to_dtype(DType::BF16)?.contiguous()?
        };
        device.flush()?;
        let backend = device.backend();

        let dy_e5m2 = device.allocator().alloc(m * n, device.placement())?;
        let dy_t_e5m2 = device.allocator().alloc(n * m, device.placement())?;
        let w_t_e4m3 = device.allocator().alloc(k * n, device.placement())?;
        let x_t_e4m3 = device.allocator().alloc(k * m, device.placement())?;

        let guard = self
            .state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let mut batch = backend.begin_batch()?;
            let dy_sc = guard.dy_slot.scale_buf.slice(0, 4)?;
            let dy_amax = guard.dy_slot.amax_cur_bits.slice(0, 4)?;
            let w_sc = guard.w_slot.scale_buf.slice(0, 4)?;
            let x_sc = guard.x_slot.scale_buf.slice(0, 4)?;
            let scratch_amax = guard.scratch_amax.slice(0, 4)?;

            match dy_mat.dtype() {
                DType::F32 => {
                    self.state.ops.quant_amax_f32(
                        &mut batch,
                        dy_mat.storage().view()?,
                        dy_e5m2.view()?,
                        dy_sc,
                        dy_amax,
                        m * n,
                        Fp8Format::E5m2,
                    )?;
                    self.state.ops.quant_transpose_amax_f32(
                        &mut batch,
                        dy_mat.storage().view()?,
                        dy_t_e5m2.view()?,
                        dy_sc,
                        dy_amax,
                        m,
                        n,
                        Fp8Format::E5m2,
                    )?;
                }
                _ => {
                    self.state.ops.quant_amax_bf16(
                        &mut batch,
                        dy_mat.storage().view()?,
                        dy_e5m2.view()?,
                        dy_sc,
                        dy_amax,
                        m * n,
                        Fp8Format::E5m2,
                    )?;
                    self.state.ops.quant_transpose_amax_bf16(
                        &mut batch,
                        dy_mat.storage().view()?,
                        dy_t_e5m2.view()?,
                        dy_sc,
                        dy_amax,
                        m,
                        n,
                        Fp8Format::E5m2,
                    )?;
                }
            }

            // Fused transpose + quantize `W[N, K]` -> `W_t[K, N]` (E4M3) for `dX = dY @ W_t^T`.
            match w_mat.dtype() {
                DType::F32 => self.state.ops.quant_transpose_amax_f32(
                    &mut batch,
                    w_mat.storage().view()?,
                    w_t_e4m3.view()?,
                    w_sc,
                    scratch_amax,
                    n,
                    k,
                    Fp8Format::E4m3,
                )?,
                _ => self.state.ops.quant_transpose_amax_bf16(
                    &mut batch,
                    w_mat.storage().view()?,
                    w_t_e4m3.view()?,
                    w_sc,
                    scratch_amax,
                    n,
                    k,
                    Fp8Format::E4m3,
                )?,
            }

            // Fused transpose + quantize `X[M, K]` -> `X_t[K, M]` (E4M3) for `dW = dY_t @ X_t^T`.
            match x_mat.dtype() {
                DType::F32 => self.state.ops.quant_transpose_amax_f32(
                    &mut batch,
                    x_mat.storage().view()?,
                    x_t_e4m3.view()?,
                    x_sc,
                    scratch_amax,
                    m,
                    k,
                    Fp8Format::E4m3,
                )?,
                _ => self.state.ops.quant_transpose_amax_bf16(
                    &mut batch,
                    x_mat.storage().view()?,
                    x_t_e4m3.view()?,
                    x_sc,
                    scratch_amax,
                    m,
                    k,
                    Fp8Format::E4m3,
                )?,
            }
            commit_stream_ordered(backend.as_ref(), batch)?;
        }

        // Mixed FP8 backward GEMMs (`F8E5M2 × F8E4M3` in TN layout!).
        let dx = fp8_nt_gemm_with_fallback(
            &device,
            self.state.as_ref(),
            dy_e5m2.buffer(),
            w_t_e4m3.buffer(),
            &guard.dy_slot.scale_buf,
            &guard.w_slot.scale_buf,
            Fp8Format::E5m2,
            Fp8Format::E4m3,
            None,
            m,
            k,
            n,
            x.dtype(),
            self.state.cfg.fast_accum,
        )?;
        let dw = fp8_nt_gemm_with_fallback(
            &device,
            self.state.as_ref(),
            dy_t_e5m2.buffer(),
            x_t_e4m3.buffer(),
            &guard.dy_slot.scale_buf,
            &guard.x_slot.scale_buf,
            Fp8Format::E5m2,
            Fp8Format::E4m3,
            None,
            n,
            k,
            m,
            w.dtype(),
            self.state.cfg.fast_accum,
        )?;

        // Update device delayed scale for `dY` (E5M2) with zero D2H syncs.
        {
            let mut batch = backend.begin_batch()?;
            let dyp = guard.dy_slot.update_params();
            self.state.ops.update_delayed_scale_f32(
                &mut batch,
                guard.dy_slot.amax_cur_bits.slice(0, 4)?,
                guard
                    .dy_slot
                    .amax_history
                    .slice(0, guard.dy_slot.history_len * 4)?,
                guard.dy_slot.scale_buf.slice(0, 8)?,
                guard.dy_slot.state_u32.slice(0, 16)?,
                dyp,
            )?;
            commit_stream_ordered(backend.as_ref(), batch)?;
        }

        let mut grads = vec![Some(Variable::constant(dx)), Some(Variable::constant(dw))];
        if let Some(b_dt) = self.bias_dtype {
            let db_raw = grad_output.sum_dim(0, false)?;
            let db = if db_raw.dtype() == b_dt {
                db_raw
            } else {
                db_raw.to_dtype(b_dt)?
            };
            grads.push(Some(db));
        }
        Ok(grads)
    }
}

/// Applies a mixed-precision FP8 (`E4M3` forward, `E5M2 × E4M3` backward) Linear projection
/// `Y = X @ W^T (+ bias)` governed by `state` (`clade:DES-545` §2.2 #3 & §2.3 #5,
/// `clade:PLAN-125` PR-6.2).
///
/// Automatically falls back cleanly to BF16 [`Variable::linear`] if
/// `state.is_fallen_back_to_bf16()` has been tripped by `max_nan_strikes`. Supports arbitrary
/// leading batch/sequence dimensions `[..., K]`.
///
/// # Errors
/// Propagates shape, quantization, or GEMM errors.
pub fn linear_fp8<B: PrimBackend + TrainBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    state: &Arc<Fp8LinearState<B>>,
) -> Result<Variable<B>> {
    if state.is_fallen_back_to_bf16() {
        state.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
        let xb = crate::amp::autocast_var(x, DType::BF16)?;
        let wb = crate::amp::autocast_var(weight, DType::BF16)?;
        let bb = bias
            .map(|b| crate::amp::autocast_var(b, DType::BF16))
            .transpose()?;
        let y_bf16 = xb.linear(&wb, bb.as_ref())?;
        return if y_bf16.dtype() == x.dtype() {
            Ok(y_bf16)
        } else {
            y_bf16.to_dtype(x.dtype())
        };
    }

    let rank = x.rank();
    if rank < 2 || weight.rank() != 2 {
        return Err(AutogradError::InvalidGrad(format!(
            "linear_fp8 requires rank(x) >= 2 and rank(weight) == 2, got {:?} and {:?}",
            x.dims(),
            weight.dims()
        )));
    }
    let k = x.dims()[rank - 1];
    let n = weight.dims()[0];
    let m_flat = x.numel() / k.max(1);
    let mut out_dims = x.dims()[..rank - 1].to_vec();
    out_dims.push(n);

    let x2d = if rank > 2 {
        x.reshape([m_flat, k])?
    } else {
        x.clone()
    };

    let out_dtype = x.dtype();
    let func = LinearFp8Fn {
        state: Arc::clone(state),
        bias_dtype: bias.map(Variable::dtype),
        out_dtype,
    };
    let y2d = match bias {
        Some(b) => apply_custom(func, &[&x2d, weight, b])?,
        None => apply_custom(func, &[&x2d, weight])?,
    };
    if rank > 2 {
        y2d.reshape(out_dims)
    } else {
        Ok(y2d)
    }
}
