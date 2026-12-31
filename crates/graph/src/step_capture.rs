//! Full-Step Single-GPU Training Harness (`StepRunner`), Fixed-Bucket Whole-Step CUDA Graph
//! Capture/Replay, and Zero-D2H [`DeviceGradScaler`] (`clade:DES-497` M2-PR2,
//! `clade:DES-545` §2.2 & §3.2, `clade:PLAN-125` PR-6.1).
#![forbid(unsafe_code)]

use std::{collections::VecDeque, fmt, sync::Arc};

use tensa_autograd::Variable;
use tensa_core::{
    Backend, CommandList, DType, DeviceBuffer, PendingWork, Placement, SyncAuditGuard,
    SyncAuditMode,
};
use tensa_ops::{SharedOptimFusedOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    amp::{AutocastPolicy, GradScaler, autocast},
    error::{GraphError, Result},
};

/// Default maximum number of fixed-shape step-graph buckets retained simultaneously in LRU order.
pub const DEFAULT_MAX_STEP_GRAPH_BUCKETS: usize = 8;

/// Whole-step CUDA Graph capture policy for [`StepRunner`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CudaGraphMode {
    /// Capture and replay whole-step graphs automatically whenever the active backend supports it.
    #[default]
    Auto,
    /// Require whole-step graph capture; returns an error if the backend does not support it or
    /// capture fails.
    ForceOn,
    /// Disable whole-step graph capture and run every step eagerly.
    Off,
}

/// Fixed-shape bucket key governing whole-step CUDA Graph reuse (`clade:DES-545` §2.2).
///
/// Paired with `BucketBatchSampler`, distinct `(micro_batch, seq_tokens, precision)` buckets each
/// capture at most one executable graph (up to `max_cached_buckets`, LRU evicted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StepBucketKey {
    /// Micro-batch size (number of sequences).
    pub micro_batch: usize,
    /// Padded / packed token count per micro-batch.
    pub seq_tokens: usize,
    /// Active mixed-precision policy.
    pub precision: AutocastPolicy,
}

/// Live telemetry for fixed-bucket whole-step CUDA Graph capture and replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepGraphStats {
    /// Total training steps dispatched through [`StepRunner::run_step_zero_sync`].
    pub total_steps: u64,
    /// Steps executed eagerly during per-bucket warmup prior to capture.
    pub warmup_steps: u64,
    /// Successful whole-step graph captures.
    pub captures: u64,
    /// Steps executed via `replay_step_graph` (zero host launch overhead).
    pub replays: u64,
    /// Steps executed eagerly (graph mode `Off`, unsupported backend, or fallback).
    pub eager_steps: u64,
    /// Capture attempts that failed and fell back cleanly to eager mode.
    pub capture_failures: u64,
    /// Number of captured buckets evicted due to `max_cached_buckets` capacity.
    pub evictions: u64,
    /// Number of currently live captured bucket graphs.
    pub cached_buckets: usize,
}

impl StepGraphStats {
    /// Fraction of all steps executed using a captured graph (`(captures + replays) /
    /// total_steps`).
    ///
    /// On a fixed bucket with `warmup_steps = 1`, step 1 warms up and steps 2..=50 capture/replay,
    /// yielding `49 / 50 = 0.98` (`98.0%`).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.total_steps == 0 {
            return 0.0;
        }
        ((self.captures + self.replays) as f64) / (self.total_steps as f64)
    }

    /// Fraction of post-warmup steps served directly from a captured replay (`replays / eligible`).
    #[must_use]
    pub fn replay_rate(&self) -> f64 {
        let eligible = self.total_steps.saturating_sub(self.warmup_steps);
        if eligible == 0 {
            return 0.0;
        }
        (self.replays as f64) / (eligible as f64)
    }
}

/// Telemetry returned by one executed training step in [`StepRunner`].
#[derive(Debug, Clone, Copy)]
pub struct StepTelemetry {
    /// Unscaled scalar training loss (`0.0` on non-logging zero-sync steps).
    pub loss: f32,
    /// Global L2 gradient norm before clipping (`0.0` if skipped or deferred on zero-sync steps).
    pub grad_norm: f32,
    /// `true` if `GradScaler` skipped the optimizer update due to FP16 overflow.
    pub skipped_overflow: bool,
    /// Peak live allocator bytes observed across the device.
    pub peak_live_bytes: usize,
    /// Active `GradScaler` loss scale after this step.
    pub loss_scale: f32,
    /// `true` if this step ran via a captured whole-step graph replay.
    pub graph_replayed: bool,
}

/// Device-resident zero-D2H gradient norm, overflow guard, and loss-scale controller
/// (`clade:DES-545` §2.2, `clade:PLAN-125` PR-6.1).
///
/// Uses [`SharedOptimFusedOps`] to accumulate `sum(g^2)` and detect `NaN`/`Inf` into two 8-byte
/// device buffers (`stats: [norm_sq_bits, found_inf]`, `ctrl: [clip_coef_bits, skip_step]`) with
/// **zero** device-to-host synchronizations on non-logging steps.
pub struct DeviceGradScaler<B: Backend> {
    backend: Arc<B>,
    ops: SharedOptimFusedOps<B>,
    /// Device buffer `[norm_sq_bits: u32, found_inf: u32]`.
    stats_buf: B::Buffer,
    /// Device buffer `[clip_coef_bits: u32, skip_step: u32, bc1_inv_bits: u32, bc2_inv_bits:
    /// u32]`.
    ctrl_buf: B::Buffer,
    loss_scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: u64,
    growth_tracker: u64,
    min_scale: f32,
    max_scale: f32,
    enabled: bool,
}

impl<B: Backend> fmt::Debug for DeviceGradScaler<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceGradScaler")
            .field("loss_scale", &self.loss_scale)
            .field("enabled", &self.enabled)
            .finish_non_exhaustive()
    }
}

impl<B: TrainBackend> DeviceGradScaler<B> {
    /// Allocates device-resident `stats` and `ctrl` guard buffers and loads
    /// [`SharedOptimFusedOps`].
    ///
    /// # Errors
    /// Propagates kernel loading or device buffer allocation errors.
    pub fn new(backend: Arc<B>, init_scale: f32, enabled: bool) -> Result<Self> {
        let ops = backend.load_optim_fused_ops()?;
        let stats_buf = backend.alloc_zeroed_buffer(8, Placement::Device)?;
        let ctrl_buf = backend.alloc_zeroed_buffer(16, Placement::Device)?;
        Ok(Self {
            backend,
            ops,
            stats_buf,
            ctrl_buf,
            loss_scale: if enabled { init_scale.max(1.0) } else { 1.0 },
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            growth_tracker: 0,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            enabled,
        })
    }

    /// Updates dynamic FP16 loss scale after reading `found_inf` on a host logging/check step.
    pub fn update_scale_from_host(&mut self, found_inf: bool) {
        if !self.enabled {
            return;
        }
        if found_inf {
            self.loss_scale = (self.loss_scale * self.backoff_factor).max(self.min_scale);
            self.growth_tracker = 0;
        } else {
            self.growth_tracker = self.growth_tracker.saturating_add(1);
            if self.growth_tracker >= self.growth_interval {
                self.loss_scale = (self.loss_scale * self.growth_factor).min(self.max_scale);
                self.growth_tracker = 0;
            }
        }
    }

    /// Active loss scale (`1.0` when disabled).
    #[must_use]
    pub const fn scale(&self) -> f32 {
        if self.enabled { self.loss_scale } else { 1.0 }
    }

    /// Borrowed device view over the 16-byte `ctrl: [clip_coef_bits, skip_step, bc1_inv_bits,
    /// bc2_inv_bits]` guard buffer consumed by guarded optimizer kernels
    /// (`AdamW::step_with_guard`).
    ///
    /// # Errors
    /// Propagates buffer view errors.
    pub fn ctrl_view(&self) -> Result<B::View<'_>> {
        self.ctrl_buf.slice(0, 16).map_err(Into::into)
    }

    /// Underlying 16-byte device `ctrl` buffer (`[clip_coef_bits, skip_step, bc1_inv_bits,
    /// bc2_inv_bits]`).
    #[must_use]
    pub const fn ctrl_buffer(&self) -> &B::Buffer {
        &self.ctrl_buf
    }

    /// Computes global L2 gradient norm, detects any `NaN`/`Inf`, finalizes
    /// `ctrl = [clip_coef_bits, skip_step]`, and optionally scales every F32 gradient in place —
    /// all encoded in a single device command batch with **zero** D2H host synchronizations.
    ///
    /// # Errors
    /// Propagates tensor contiguity or GPU command encoding errors.
    pub fn compute_guard_and_clip_zero_sync(
        &mut self,
        device: &Device<B>,
        grads: &[Option<Tensor<B>>],
        max_grad_norm: Option<f32>,
        apply_scale_in_place: bool,
    ) -> Result<()>
    where
        B: PrimBackend,
    {
        // Flush any queued tensor ops so all gradient buffers are materialized in stream order.
        device.flush()?;
        let mut f32_grads: Vec<Tensor<B>> = Vec::with_capacity(grads.len());
        for g in grads.iter().flatten() {
            if apply_scale_in_place && (g.dtype() != DType::F32 || !g.is_contiguous()) {
                return Err(GraphError::InvalidGraph(
                    "apply_scale_in_place requires contiguous F32 gradients (use guarded \
                     optimizer ctrl_buffer with apply_scale_in_place = false for BF16/F16 or \
                     strided gradients)"
                        .to_owned(),
                ));
            }
            let fg = if g.dtype() == DType::F32 {
                g.contiguous()?
            } else {
                g.to_dtype(DType::F32)?.contiguous()?
            };
            f32_grads.push(fg);
        }
        device.flush()?;

        self.backend.zero_buffer(&mut self.stats_buf)?;
        self.backend.zero_buffer(&mut self.ctrl_buf)?;

        let mut batch = self.backend.begin_batch()?;
        let stats_view = self.stats_buf.slice(0, 8)?;
        let ctrl_view = self.ctrl_buf.slice(0, 16)?;
        for g in &f32_grads {
            let view = g.storage().view()?;
            self.ops
                .grad_norm_sq_and_inf_f32(&mut batch, view, stats_view, g.numel())?;
        }
        batch.barrier()?;
        let max_norm = max_grad_norm.unwrap_or(-1.0);
        let inv_scale = 1.0_f32 / self.scale();
        self.ops.finalize_clip_and_guard_f32(
            &mut batch, stats_view, ctrl_view, max_norm, inv_scale, 1e-6,
        )?;
        if apply_scale_in_place {
            batch.barrier()?;
            for g in &f32_grads {
                let view = g.storage().view()?;
                self.ops
                    .scale_grad_guarded_f32(&mut batch, view, ctrl_view, g.numel())?;
            }
        }
        let pending = batch.commit_async();
        // Wait only on backends without stream-ordered async execution; CUDA/Metal submit async
        // onto the single compute stream without any D2H readback.
        if !self.backend.supports_whole_step_graph() {
            pending.wait()?;
        }
        Ok(())
    }

    /// Reads back unscaled `(grad_norm, skipped_overflow)` to the host (call ONLY on logging
    /// steps!).
    ///
    /// # Errors
    /// Propagates device readback errors.
    pub fn read_stats_host(&self) -> Result<(f32, bool)> {
        let mut bytes = [0_u8; 8];
        self.backend
            .read_device_bytes_at(&self.stats_buf, 0, &mut bytes)?;
        let norm_sq = f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let found_inf = u32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) != 0;
        let grad_norm = if found_inf || !norm_sq.is_finite() {
            0.0
        } else {
            norm_sq.max(0.0).sqrt() / self.scale()
        };
        Ok((grad_norm, found_inf))
    }
}

/// Strategy trait abstracting whole-step GPU graph capture/replay behind a backend-neutral
/// boundary (real CUDA implementation via [`BackendStepGraphDriver`], deterministic mockable in
/// CPU/Metal tests).
pub trait StepGraphDriver: fmt::Debug + Send + Sync {
    /// Returns `true` when whole-step graph capture is supported.
    fn supports_capture(&self) -> bool;
    /// Begins stream graph capture.
    ///
    /// # Errors
    /// Propagates backend capture errors.
    fn begin_capture(&self) -> tensa_core::Result<()>;
    /// Ends stream graph capture and returns an owned opaque handle.
    ///
    /// # Errors
    /// Propagates backend capture/instantiation errors.
    fn end_capture(&self) -> tensa_core::Result<u64>;
    /// Aborts an in-progress capture cleanly.
    fn abort_capture(&self);
    /// Replays a captured graph handle.
    ///
    /// # Errors
    /// Propagates backend replay errors.
    fn replay(&self, handle: u64) -> tensa_core::Result<()>;
    /// Destroys a captured graph handle, freeing GPU resources.
    fn destroy(&self, handle: u64);
}

/// Default [`StepGraphDriver`] delegating directly to [`Backend`]'s whole-step graph hooks
/// (`CudaContext` implements real `cuStreamBeginCapture_v2` / `cuGraphLaunch`).
pub struct BackendStepGraphDriver<B: Backend> {
    backend: Arc<B>,
}

impl<B: Backend> fmt::Debug for BackendStepGraphDriver<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackendStepGraphDriver")
            .field("backend", &B::NAME)
            .finish()
    }
}

impl<B: Backend> BackendStepGraphDriver<B> {
    /// Wraps `backend` as a [`StepGraphDriver`].
    #[must_use]
    pub const fn new(backend: Arc<B>) -> Self {
        Self { backend }
    }
}

impl<B: Backend> StepGraphDriver for BackendStepGraphDriver<B> {
    fn supports_capture(&self) -> bool {
        self.backend.supports_whole_step_graph()
    }

    fn begin_capture(&self) -> tensa_core::Result<()> {
        self.backend.begin_step_graph_capture()
    }

    fn end_capture(&self) -> tensa_core::Result<u64> {
        self.backend.end_step_graph_capture()
    }

    fn abort_capture(&self) {
        self.backend.abort_step_graph_capture();
    }

    fn replay(&self, handle: u64) -> tensa_core::Result<()> {
        self.backend.replay_step_graph(handle)
    }

    fn destroy(&self, handle: u64) {
        self.backend.destroy_step_graph(handle);
    }
}

struct BucketEntry<B: PrimBackend> {
    key: StepBucketKey,
    warmup_seen: usize,
    graph_handle: Option<u64>,
    /// Intermediate device buffers pinned during capture so their addresses remain immutable and
    /// unrecycled across every `replay_step_graph` invocation until this bucket is
    /// evicted/dropped.
    _pinned_buffers: Vec<B::Buffer>,
    /// Static loss tensor output written on every replay for optional logging-step readback.
    static_loss: Option<Tensor<B>>,
    blocked: bool,
}

/// Panic-safe RAII scope guaranteeing stream capture abort + allocator pin release on unwind.
struct CaptureScopeGuard<'a, B: PrimBackend> {
    device: &'a Device<B>,
    driver: &'a dyn StepGraphDriver,
    active: bool,
}

impl<'a, B: PrimBackend> CaptureScopeGuard<'a, B> {
    fn enter(device: &'a Device<B>, driver: &'a dyn StepGraphDriver) -> tensa_core::Result<Self> {
        device.allocator().begin_capture_pin();
        if let Err(err) = driver.begin_capture() {
            let _ = device.allocator().end_capture_pin();
            return Err(err);
        }
        Ok(Self {
            device,
            driver,
            active: true,
        })
    }

    fn finish(mut self) -> tensa_core::Result<(u64, Vec<B::Buffer>)> {
        self.active = false;
        let handle_res = self.driver.end_capture();
        let pinned = self.device.allocator().end_capture_pin();
        match handle_res {
            Ok(h) => Ok((h, pinned)),
            Err(err) => {
                self.driver.abort_capture();
                drop(pinned);
                Err(err)
            }
        }
    }
}

impl<B: PrimBackend> Drop for CaptureScopeGuard<'_, B> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.driver.abort_capture();
            let _ = self.device.allocator().end_capture_pin();
        }
    }
}

/// Reusable full-step single-device training harness combining AMP autocast, dynamic loss scaling,
/// fixed-bucket whole-step CUDA Graph capture/replay, global gradient norm clipping, and peak
/// memory tracking.
pub struct StepRunner<B: PrimBackend> {
    device: Device<B>,
    amp_policy: AutocastPolicy,
    scaler: GradScaler,
    max_grad_norm: Option<f32>,
    graph_mode: CudaGraphMode,
    max_cached_buckets: usize,
    warmup_steps: usize,
    driver: Arc<dyn StepGraphDriver>,
    buckets: VecDeque<BucketEntry<B>>,
    graph_stats: StepGraphStats,
}

impl<B: PrimBackend> fmt::Debug for StepRunner<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepRunner")
            .field("amp_policy", &self.amp_policy)
            .field("max_grad_norm", &self.max_grad_norm)
            .field("graph_mode", &self.graph_mode)
            .field("max_cached_buckets", &self.max_cached_buckets)
            .field("warmup_steps", &self.warmup_steps)
            .field("graph_stats", &self.graph_stats)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend> Drop for StepRunner<B> {
    fn drop(&mut self) {
        self.clear_captured_graphs();
    }
}

impl<B: PrimBackend> StepRunner<B> {
    /// Creates a [`StepRunner`] configured with `amp_policy` and optional global L2 grad clipping.
    #[must_use]
    pub fn new(device: Device<B>, amp_policy: AutocastPolicy, max_grad_norm: Option<f32>) -> Self {
        let scaler = match amp_policy {
            AutocastPolicy::Fp16 => GradScaler::default(),
            AutocastPolicy::Off | AutocastPolicy::Bf16 | AutocastPolicy::Fp8E4M3 => {
                GradScaler::disabled()
            }
        };
        let driver: Arc<dyn StepGraphDriver> =
            Arc::new(BackendStepGraphDriver::new(Arc::clone(device.backend())));
        Self {
            device,
            amp_policy,
            scaler,
            max_grad_norm,
            graph_mode: CudaGraphMode::Auto,
            max_cached_buckets: DEFAULT_MAX_STEP_GRAPH_BUCKETS,
            warmup_steps: 1,
            driver,
            buckets: VecDeque::new(),
            graph_stats: StepGraphStats::default(),
        }
    }

    /// Overrides the internal [`GradScaler`] (e.g. custom initial scale or growth interval).
    #[must_use]
    pub const fn with_scaler(mut self, scaler: GradScaler) -> Self {
        self.scaler = scaler;
        self
    }

    /// Configures whole-step CUDA Graph capture policy (`Auto`, `ForceOn`, `Off`).
    #[must_use]
    pub const fn with_cuda_graph_mode(mut self, mode: CudaGraphMode) -> Self {
        self.graph_mode = mode;
        self
    }

    /// Sets the maximum number of fixed-shape step graphs kept resident in LRU order (default `8`).
    #[must_use]
    pub fn with_max_cached_buckets(mut self, max_buckets: usize) -> Self {
        self.max_cached_buckets = max_buckets.max(1);
        self
    }

    /// Sets the number of eager warmup steps per bucket before whole-step graph capture
    /// (default `1`, yielding `>= 98%` graph hit rate over 50 fixed-bucket steps).
    #[must_use]
    pub const fn with_warmup_steps(mut self, warmup_steps: usize) -> Self {
        self.warmup_steps = warmup_steps;
        self
    }

    /// Installs a custom [`StepGraphDriver`] (e.g. deterministic test spy on CPU/Metal).
    #[must_use]
    pub fn with_graph_driver(mut self, driver: Arc<dyn StepGraphDriver>) -> Self {
        self.clear_captured_graphs();
        self.driver = driver;
        self
    }

    /// Active [`GradScaler`].
    #[must_use]
    pub const fn scaler(&self) -> &GradScaler {
        &self.scaler
    }

    /// Current fixed-bucket whole-step CUDA Graph capture/replay statistics.
    #[must_use]
    pub const fn graph_stats(&self) -> StepGraphStats {
        self.graph_stats
    }

    /// Destroys all captured whole-step graph handles and resets the bucket cache.
    pub fn clear_captured_graphs(&mut self) {
        while let Some(entry) = self.buckets.pop_front() {
            if let Some(handle) = entry.graph_handle {
                self.driver.destroy(handle);
            }
        }
        self.graph_stats.cached_buckets = 0;
    }

    fn count_live_graphs(&self) -> usize {
        self.buckets
            .iter()
            .filter(|e| e.graph_handle.is_some())
            .count()
    }

    fn evict_oldest_captured_if_full(&mut self) {
        while self.count_live_graphs() >= self.max_cached_buckets {
            if let Some(pos) = self.buckets.iter().position(|e| e.graph_handle.is_some()) {
                if let Some(mut evicted) = self.buckets.remove(pos)
                    && let Some(handle) = evicted.graph_handle.take()
                {
                    self.driver.destroy(handle);
                    self.graph_stats.evictions = self.graph_stats.evictions.saturating_add(1);
                }
            } else {
                break;
            }
        }
        self.graph_stats.cached_buckets = self.count_live_graphs();
    }

    /// Executes one complete training step using host-checked [`GradScaler`] (logging / legacy
    /// path). For zero-D2H whole-step CUDA Graph execution, prefer [`Self::run_step_zero_sync`].
    ///
    /// # Errors
    /// Propagates forward, backward, or optimizer step errors.
    pub fn run_step<F, O>(
        &mut self,
        params: &[&Variable<B>],
        forward_loss: F,
        mut optim_step: O,
    ) -> Result<StepTelemetry>
    where
        F: FnOnce() -> tensa_autograd::Result<Variable<B>>,
        O: FnMut(&[Option<Tensor<B>>]) -> Result<()>,
    {
        for p in params {
            p.zero_grad();
        }
        let loss_var = autocast(self.amp_policy, forward_loss)
            .map_err(|e| GraphError::InvalidGraph(format!("step forward failed: {e}")))?;
        let loss_val = loss_var.data().item_f32()?;

        let scaled = self.scaler.scale_loss(&loss_var)?;
        scaled
            .backward()
            .map_err(|e| GraphError::InvalidGraph(format!("step backward failed: {e}")))?;

        let mut grads: Vec<Option<Tensor<B>>> = params.iter().map(|p| p.grad()).collect();
        let all_finite = self.scaler.unscale_and_check(&mut grads)?;
        if !all_finite {
            self.scaler.update(true);
            return Ok(StepTelemetry {
                loss: loss_val,
                grad_norm: 0.0,
                skipped_overflow: true,
                peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                loss_scale: self.scaler.scale(),
                graph_replayed: false,
            });
        }

        // Global L2 gradient norm & optional clipping
        let mut norm_sq = 0.0_f64;
        for g in grads.iter().flatten() {
            let s = g.square()?.sum_all()?.item_f32()?;
            norm_sq += f64::from(s);
        }
        let grad_norm = norm_sq.sqrt() as f32;
        if let Some(max_norm) = self.max_grad_norm
            && grad_norm > max_norm
            && grad_norm > 0.0
        {
            let clip_coef = max_norm / (grad_norm + 1e-6);
            for g in grads.iter_mut().flatten() {
                *g = g.mul_scalar(clip_coef)?;
            }
        }

        optim_step(&grads)?;
        crate::amp::bump_autocast_epoch();
        self.scaler.update(false);

        Ok(StepTelemetry {
            loss: loss_val,
            grad_norm,
            skipped_overflow: false,
            peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
            loss_scale: self.scaler.scale(),
            graph_replayed: false,
        })
    }

    /// Executes one full forward + backward + guarded optimizer step with **zero** D2H host
    /// synchronizations and fixed-bucket whole-step CUDA Graph capture/replay (`clade:DES-545`
    /// §2.2 & §3.2, `clade:PLAN-125` PR-6.1).
    ///
    /// - Replays the cached executable graph immediately when `bucket` has already been captured.
    /// - During capture, installs a strict [`SyncAuditGuard`] (`SyncAuditMode::Error`) so any
    ///   accidental host readback is caught immediately; on capture error in
    ///   [`CudaGraphMode::Auto`], aborts capture cleanly and falls back to eager execution.
    /// - Non-logging steps perform **0** host readbacks (`read_host_metrics == false`); pass
    ///   `read_host_metrics == true` only on periodic logging steps.
    ///
    /// # Errors
    /// Propagates forward, backward, capture (when `ForceOn`), or optimizer step errors.
    #[allow(clippy::too_many_arguments)]
    pub fn run_step_zero_sync<F, O>(
        &mut self,
        bucket: StepBucketKey,
        params: &[&Variable<B>],
        dev_scaler: &mut DeviceGradScaler<B>,
        read_host_metrics: bool,
        forward_loss: F,
        mut guarded_optim_step: O,
    ) -> Result<StepTelemetry>
    where
        B: TrainBackend,
        F: FnMut() -> tensa_autograd::Result<Variable<B>>,
        O: FnMut(&[Option<Tensor<B>>], &B::Buffer) -> Result<()>,
    {
        self.graph_stats.total_steps = self.graph_stats.total_steps.saturating_add(1);

        let capture_allowed = match self.graph_mode {
            CudaGraphMode::Off => false,
            CudaGraphMode::Auto => self.driver.supports_capture(),
            CudaGraphMode::ForceOn => {
                if !self.driver.supports_capture() {
                    return Err(GraphError::InvalidGraph(
                        "CudaGraphMode::ForceOn requested on a backend that does not support \
                         whole-step graph capture"
                            .to_owned(),
                    ));
                }
                true
            }
        };

        // Fast path: check LRU bucket table for an already-captured graph handle.
        if capture_allowed
            && let Some(pos) = self.buckets.iter().position(|e| e.key == bucket)
            && let Some(handle) = self.buckets[pos].graph_handle
        {
            // Touch LRU order.
            if let Some(entry) = self.buckets.remove(pos) {
                self.buckets.push_back(entry);
            }
            self.driver.replay(handle)?;
            crate::amp::bump_autocast_epoch();
            self.graph_stats.replays = self.graph_stats.replays.saturating_add(1);
            let (loss, grad_norm, skipped_overflow) = if read_host_metrics {
                let l = self
                    .buckets
                    .back()
                    .and_then(|e| e.static_loss.as_ref())
                    .map(|t| t.item_f32())
                    .transpose()?
                    .unwrap_or(0.0);
                let (gn, sk) = dev_scaler.read_stats_host()?;
                dev_scaler.update_scale_from_host(sk);
                (l, gn, sk)
            } else {
                (0.0, 0.0, false)
            };
            return Ok(StepTelemetry {
                loss,
                grad_norm,
                skipped_overflow,
                peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                loss_scale: dev_scaler.scale(),
                graph_replayed: true,
            });
        }

        // Helper running one complete eager zero-sync step body.
        // Passes `apply_scale_in_place = false` so guarded optimizers apply `ctrl[0]` once without
        // double-clipping (`P0-3`).
        let mut forward_loss = forward_loss;
        let run_body = |fwd: &mut F,
                        opt: &mut O,
                        scaler: &mut DeviceGradScaler<B>,
                        device: &Device<B>,
                        policy: AutocastPolicy,
                        max_norm: Option<f32>|
         -> Result<Variable<B>> {
            for p in params {
                p.zero_grad();
            }
            let loss_var = autocast(policy, fwd)
                .map_err(|e| GraphError::InvalidGraph(format!("step forward failed: {e}")))?;
            let scaled = if (scaler.scale() - 1.0).abs() > f32::EPSILON {
                loss_var
                    .mul_scalar(scaler.scale())
                    .map_err(|e| GraphError::InvalidGraph(format!("loss scale failed: {e}")))?
            } else {
                loss_var.clone()
            };
            scaled
                .backward()
                .map_err(|e| GraphError::InvalidGraph(format!("step backward failed: {e}")))?;
            let grads: Vec<Option<Tensor<B>>> = params.iter().map(|p| p.grad()).collect();
            scaler.compute_guard_and_clip_zero_sync(device, &grads, max_norm, false)?;
            opt(&grads, scaler.ctrl_buffer())?;
            device.flush()?;
            Ok(loss_var)
        };

        if !capture_allowed {
            let loss_var = run_body(
                &mut forward_loss,
                &mut guarded_optim_step,
                dev_scaler,
                &self.device,
                self.amp_policy,
                self.max_grad_norm,
            )?;
            crate::amp::bump_autocast_epoch();
            self.graph_stats.eager_steps = self.graph_stats.eager_steps.saturating_add(1);
            let (loss, grad_norm, skipped_overflow) = if read_host_metrics {
                let l = loss_var.data().item_f32()?;
                let (gn, sk) = dev_scaler.read_stats_host()?;
                dev_scaler.update_scale_from_host(sk);
                (l, gn, sk)
            } else {
                (0.0, 0.0, false)
            };
            return Ok(StepTelemetry {
                loss,
                grad_norm,
                skipped_overflow,
                peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                loss_scale: dev_scaler.scale(),
                graph_replayed: false,
            });
        }

        // Look up or insert bucket state.
        let pos = if let Some(idx) = self.buckets.iter().position(|e| e.key == bucket) {
            idx
        } else {
            self.buckets.push_back(BucketEntry {
                key: bucket,
                warmup_seen: 0,
                graph_handle: None,
                _pinned_buffers: Vec::new(),
                static_loss: None,
                blocked: false,
            });
            self.buckets.len() - 1
        };

        let is_blocked = self.buckets[pos].blocked;
        let warmup_seen = self.buckets[pos].warmup_seen;

        if is_blocked || warmup_seen < self.warmup_steps {
            let loss_var = run_body(
                &mut forward_loss,
                &mut guarded_optim_step,
                dev_scaler,
                &self.device,
                self.amp_policy,
                self.max_grad_norm,
            )?;
            crate::amp::bump_autocast_epoch();
            if !is_blocked {
                self.buckets[pos].warmup_seen = warmup_seen.saturating_add(1);
                self.graph_stats.warmup_steps = self.graph_stats.warmup_steps.saturating_add(1);
            } else {
                self.graph_stats.eager_steps = self.graph_stats.eager_steps.saturating_add(1);
            }
            let (loss, grad_norm, skipped_overflow) = if read_host_metrics {
                let l = loss_var.data().item_f32()?;
                let (gn, sk) = dev_scaler.read_stats_host()?;
                dev_scaler.update_scale_from_host(sk);
                (l, gn, sk)
            } else {
                (0.0, 0.0, false)
            };
            return Ok(StepTelemetry {
                loss,
                grad_norm,
                skipped_overflow,
                peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                loss_scale: dev_scaler.scale(),
                graph_replayed: false,
            });
        }

        // Capture phase: drain pending work, evict LRU bucket if full, guard against panics & D2H.
        self.device.flush()?;
        self.evict_oldest_captured_if_full();

        let cap_guard = match CaptureScopeGuard::enter(&self.device, self.driver.as_ref()) {
            Ok(g) => g,
            Err(err) => {
                self.graph_stats.capture_failures =
                    self.graph_stats.capture_failures.saturating_add(1);
                if self.graph_mode == CudaGraphMode::ForceOn {
                    return Err(err.into());
                }
                if let Some(entry) = self.buckets.iter_mut().find(|e| e.key == bucket) {
                    entry.blocked = true;
                }
                let loss_var = run_body(
                    &mut forward_loss,
                    &mut guarded_optim_step,
                    dev_scaler,
                    &self.device,
                    self.amp_policy,
                    self.max_grad_norm,
                )?;
                crate::amp::bump_autocast_epoch();
                self.graph_stats.eager_steps = self.graph_stats.eager_steps.saturating_add(1);
                let (loss, grad_norm, skipped_overflow) = if read_host_metrics {
                    let l = loss_var.data().item_f32()?;
                    let (gn, sk) = dev_scaler.read_stats_host()?;
                    dev_scaler.update_scale_from_host(sk);
                    (l, gn, sk)
                } else {
                    (0.0, 0.0, false)
                };
                return Ok(StepTelemetry {
                    loss,
                    grad_norm,
                    skipped_overflow,
                    peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                    loss_scale: dev_scaler.scale(),
                    graph_replayed: false,
                });
            }
        };

        let body_res = {
            let _audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            run_body(
                &mut forward_loss,
                &mut guarded_optim_step,
                dev_scaler,
                &self.device,
                self.amp_policy,
                self.max_grad_norm,
            )
        };

        let captured = match body_res {
            Ok(loss_var) => match cap_guard.finish() {
                Ok((handle, pinned)) => Ok((handle, pinned, loss_var)),
                Err(err) => Err(GraphError::from(err)),
            },
            Err(err) => {
                drop(cap_guard);
                Err(err)
            }
        };

        match captured {
            Ok((handle, pinned, loss_var)) => {
                // Capture itself does not execute the recorded graph; replay it once for this step.
                // Destroy `handle` immediately on replay error so handles can never leak (`P1-2`).
                if let Err(err) = self.driver.replay(handle) {
                    self.driver.destroy(handle);
                    drop(pinned);
                    self.graph_stats.capture_failures =
                        self.graph_stats.capture_failures.saturating_add(1);
                    if self.graph_mode == CudaGraphMode::ForceOn {
                        return Err(err.into());
                    }
                    if let Some(entry) = self.buckets.iter_mut().find(|e| e.key == bucket) {
                        entry.blocked = true;
                    }
                    let loss_var = run_body(
                        &mut forward_loss,
                        &mut guarded_optim_step,
                        dev_scaler,
                        &self.device,
                        self.amp_policy,
                        self.max_grad_norm,
                    )?;
                    crate::amp::bump_autocast_epoch();
                    self.graph_stats.eager_steps = self.graph_stats.eager_steps.saturating_add(1);
                    let (loss, grad_norm, skipped_overflow) = if read_host_metrics {
                        let l = loss_var.data().item_f32()?;
                        let (gn, sk) = dev_scaler.read_stats_host()?;
                        dev_scaler.update_scale_from_host(sk);
                        (l, gn, sk)
                    } else {
                        (0.0, 0.0, false)
                    };
                    return Ok(StepTelemetry {
                        loss,
                        grad_norm,
                        skipped_overflow,
                        peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                        loss_scale: dev_scaler.scale(),
                        graph_replayed: false,
                    });
                }
                let static_loss = loss_var.data().clone();
                if let Some(idx) = self.buckets.iter().position(|e| e.key == bucket) {
                    let mut entry = self.buckets.remove(idx).ok_or_else(|| {
                        GraphError::InvalidGraph("bucket vanished during capture".to_owned())
                    })?;
                    entry.graph_handle = Some(handle);
                    entry._pinned_buffers = pinned;
                    entry.static_loss = Some(static_loss.clone());
                    self.buckets.push_back(entry);
                } else {
                    self.buckets.push_back(BucketEntry {
                        key: bucket,
                        warmup_seen: self.warmup_steps,
                        graph_handle: Some(handle),
                        _pinned_buffers: pinned,
                        static_loss: Some(static_loss.clone()),
                        blocked: false,
                    });
                }
                self.graph_stats.captures = self.graph_stats.captures.saturating_add(1);
                self.graph_stats.cached_buckets = self.count_live_graphs();
                crate::amp::bump_autocast_epoch();
                let (loss, grad_norm, skipped_overflow) = if read_host_metrics {
                    let l = static_loss.item_f32()?;
                    let (gn, sk) = dev_scaler.read_stats_host()?;
                    dev_scaler.update_scale_from_host(sk);
                    (l, gn, sk)
                } else {
                    (0.0, 0.0, false)
                };
                Ok(StepTelemetry {
                    loss,
                    grad_norm,
                    skipped_overflow,
                    peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                    loss_scale: dev_scaler.scale(),
                    graph_replayed: true,
                })
            }
            Err(err) => {
                self.graph_stats.capture_failures =
                    self.graph_stats.capture_failures.saturating_add(1);
                if self.graph_mode == CudaGraphMode::ForceOn {
                    return Err(err);
                }
                if let Some(entry) = self.buckets.iter_mut().find(|e| e.key == bucket) {
                    entry.blocked = true;
                }
                // Clean eager fallback so training continues uninterrupted.
                let loss_var = run_body(
                    &mut forward_loss,
                    &mut guarded_optim_step,
                    dev_scaler,
                    &self.device,
                    self.amp_policy,
                    self.max_grad_norm,
                )?;
                crate::amp::bump_autocast_epoch();
                self.graph_stats.eager_steps = self.graph_stats.eager_steps.saturating_add(1);
                let (loss, grad_norm, skipped_overflow) = if read_host_metrics {
                    let l = loss_var.data().item_f32()?;
                    let (gn, sk) = dev_scaler.read_stats_host()?;
                    dev_scaler.update_scale_from_host(sk);
                    (l, gn, sk)
                } else {
                    (0.0, 0.0, false)
                };
                Ok(StepTelemetry {
                    loss,
                    grad_norm,
                    skipped_overflow,
                    peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                    loss_scale: dev_scaler.scale(),
                    graph_replayed: false,
                })
            }
        }
    }
}
