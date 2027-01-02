//! GPU-packed fused `QKV` (`[q_dim + 2 * kv_dim, D]`) and `Gate+Up` (`[2 * inter, D]`) BF16
//! inference weights for [`super::ContinuousBatchEngine`] (`clade:RES-312` Wave 3B).
//!
//! Packing is performed on-GPU in a single command batch (`< 2 ms` on Blackwell HBM) only when
//! ample GPU VRAM headroom exists above the base model weights, keeping [`crate::CausalLmModel`]
//! and [`crate::CausalDecoderLayer`] untouched for zero-duplication training compatibility while
//! cutting 5 separate `cuBLASLt` / `bf16_gemv_nr2` GEMM launches per layer down to 2 (saving 84
//! GEMM launches per decode step on 28-layer models).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceKind, MemoryPolicy, Placement};
use tensa_ops::SharedPagedInferOps;

use crate::{
    error::Result,
    model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
};

/// Fused inference projection buffers for one decoder layer.
pub(super) struct FusedLayerWeights<B: Backend> {
    /// Optional concatenated `[q_dim + 2 * kv_dim, D]` BF16 QKV weight matrix.
    pub(super) qkv_w: Option<B::Buffer>,
    /// Optional concatenated `[q_dim + 2 * kv_dim]` BF16 QKV bias vector.
    pub(super) qkv_bias: Option<B::Buffer>,
    /// Optional concatenated `[2 * inter, D]` BF16 Gate+Up weight matrix.
    pub(super) gate_up_w: Option<B::Buffer>,
}

/// Optional fused projection packs across all decoder layers owned by
/// [`super::ContinuousBatchEngine`].
pub(super) struct FusedModelWeights<B: Backend> {
    layers: Vec<FusedLayerWeights<B>>,
    has_any_qkv: bool,
    has_any_gate_up: bool,
    memory_bytes: usize,
}

impl<B: Backend> FusedModelWeights<B> {
    /// Empty (unfused) placeholder used when VRAM is tight or backend is CPU.
    #[must_use]
    pub(super) const fn empty() -> Self {
        Self {
            layers: Vec::new(),
            has_any_qkv: false,
            has_any_gate_up: false,
            memory_bytes: 0,
        }
    }

    /// Builds GPU-concatenated fused `qkv` and `gate_up` BF16 weight buffers for eligible layers
    /// whenever GPU VRAM headroom comfortably accommodates them.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or copy-batch errors.
    pub(super) fn build(
        dev: &B,
        model: &CausalLmModel<B>,
        paged_ops: &SharedPagedInferOps<B>,
        gpu_memory_utilization: f32,
    ) -> Result<Self> {
        let caps = dev.caps();
        if caps.kind == DeviceKind::Cpu || model.layers.is_empty() {
            return Ok(Self::empty());
        }
        let cfg = &model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let qkv_dim = q_dim.saturating_add(kv_dim.saturating_mul(2));
        let inter = cfg.intermediate_size;
        let allow_qkv = paged_ops.has_fused_qkv_packed_norm_rope_scatter_bf16()
            || paged_ops.has_fused_qkv_packed_norm_rope_scatter_fp8();
        let allow_gate_up = !cfg.use_geglu();

        let mut planned_bytes = 0_usize;
        let mut plan: Vec<(bool, bool, bool)> = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let can_qkv = allow_qkv && layer_can_fuse_qkv(layer);
            let has_qkv_bias = can_qkv && layer.q_bias.is_some();
            let can_gu = allow_gate_up && layer_can_fuse_gate_up(layer);
            if can_qkv {
                planned_bytes = planned_bytes.saturating_add(qkv_dim * d * 2);
                if has_qkv_bias {
                    planned_bytes = planned_bytes.saturating_add(qkv_dim * 2);
                }
            }
            if can_gu {
                planned_bytes = planned_bytes.saturating_add(inter * 2 * d * 2);
            }
            plan.push((can_qkv, has_qkv_bias, can_gu));
        }
        if planned_bytes == 0 {
            return Ok(Self::empty());
        }

        // Preserve generous KV-cache headroom: only materialize fused copies when they fit within
        // 1/3 of the remaining usable GPU VRAM budget (clamped against live `MemoryPolicy` safe
        // available bytes so high `gpu_memory_utilization` never crowds out `BatchWorkspace`).
        let ws_bytes = dev.recommended_max_working_set_bytes();
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let usable_budget = (ws_bytes as f64 * f64::from(gpu_memory_utilization)) as u64;
        let util_remaining = usable_budget.saturating_sub(model.memory_bytes() as u64);
        let remaining = if let Some(tel) = dev.memory_telemetry() {
            let live_safe = MemoryPolicy::default().safe_available_bytes(&tel, 0);
            if ws_bytes > 0 {
                util_remaining.min(live_safe)
            } else {
                live_safe
            }
        } else {
            util_remaining
        };
        if (ws_bytes > 0 || dev.memory_telemetry().is_some())
            && (planned_bytes as u64) > remaining / 3
        {
            return Ok(Self::empty());
        }

        let mut layers = Vec::with_capacity(model.layers.len());
        let mut has_any_qkv = false;
        let mut has_any_gate_up = false;
        let mut memory_bytes = 0_usize;

        let mut batch = dev.begin_batch()?;
        for (layer, &(can_qkv, has_qkv_bias, can_gu)) in model.layers.iter().zip(&plan) {
            let (qkv_w, qkv_bias) = if can_qkv
                && let (LinearWeight::Bf16(qw), LinearWeight::Bf16(kw), LinearWeight::Bf16(vw)) =
                    (&layer.q_proj, &layer.k_proj, &layer.v_proj)
            {
                let buf = dev.alloc_buffer(qkv_dim * d * 2, Placement::Device)?;
                model
                    .ops
                    .copy_rows_bf16(&mut batch, qw.view(), buf.view(), q_dim, d, 0, 0)?;
                model
                    .ops
                    .copy_rows_bf16(&mut batch, kw.view(), buf.view(), kv_dim, d, 0, q_dim)?;
                model.ops.copy_rows_bf16(
                    &mut batch,
                    vw.view(),
                    buf.view(),
                    kv_dim,
                    d,
                    0,
                    q_dim + kv_dim,
                )?;
                memory_bytes = memory_bytes.saturating_add(buf.len_bytes());
                has_any_qkv = true;

                let bias_buf = if has_qkv_bias
                    && let (Some(qb), Some(kb), Some(vb)) =
                        (&layer.q_bias, &layer.k_bias, &layer.v_bias)
                {
                    let b = dev.alloc_buffer(qkv_dim * 2, Placement::Device)?;
                    model
                        .ops
                        .copy_rows_bf16(&mut batch, qb.view(), b.view(), q_dim, 1, 0, 0)?;
                    model.ops.copy_rows_bf16(
                        &mut batch,
                        kb.view(),
                        b.view(),
                        kv_dim,
                        1,
                        0,
                        q_dim,
                    )?;
                    model.ops.copy_rows_bf16(
                        &mut batch,
                        vb.view(),
                        b.view(),
                        kv_dim,
                        1,
                        0,
                        q_dim + kv_dim,
                    )?;
                    memory_bytes = memory_bytes.saturating_add(b.len_bytes());
                    Some(b)
                } else {
                    None
                };
                (Some(buf), bias_buf)
            } else {
                (None, None)
            };

            let gate_up_w = if can_gu
                && let (LinearWeight::Bf16(gw), LinearWeight::Bf16(uw)) =
                    (&layer.gate_proj, &layer.up_proj)
            {
                let buf = dev.alloc_buffer(inter * 2 * d * 2, Placement::Device)?;
                model
                    .ops
                    .copy_rows_bf16(&mut batch, gw.view(), buf.view(), inter, d, 0, 0)?;
                model
                    .ops
                    .copy_rows_bf16(&mut batch, uw.view(), buf.view(), inter, d, 0, inter)?;
                memory_bytes = memory_bytes.saturating_add(buf.len_bytes());
                has_any_gate_up = true;
                Some(buf)
            } else {
                None
            };

            layers.push(FusedLayerWeights {
                qkv_w,
                qkv_bias,
                gate_up_w,
            });
        }
        batch.commit_and_wait()?;

        Ok(Self {
            layers,
            has_any_qkv,
            has_any_gate_up,
            memory_bytes,
        })
    }

    #[must_use]
    pub(super) fn layer(&self, idx: usize) -> Option<&FusedLayerWeights<B>> {
        self.layers.get(idx)
    }

    #[must_use]
    pub(super) const fn has_any_qkv(&self) -> bool {
        self.has_any_qkv
    }

    #[must_use]
    pub(super) const fn has_any_gate_up(&self) -> bool {
        self.has_any_gate_up
    }

    #[must_use]
    pub(super) const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }
}

fn layer_can_fuse_qkv<B: Backend>(layer: &CausalDecoderLayer<B>) -> bool {
    let all_bf16 = matches!(
        (&layer.q_proj, &layer.k_proj, &layer.v_proj),
        (
            LinearWeight::Bf16(_),
            LinearWeight::Bf16(_),
            LinearWeight::Bf16(_)
        )
    );
    let uniform_bias = (layer.q_bias.is_none() && layer.k_bias.is_none() && layer.v_bias.is_none())
        || (layer.q_bias.is_some() && layer.k_bias.is_some() && layer.v_bias.is_some());
    all_bf16 && uniform_bias
}

fn layer_can_fuse_gate_up<B: Backend>(layer: &CausalDecoderLayer<B>) -> bool {
    matches!(
        (&layer.gate_proj, &layer.up_proj),
        (LinearWeight::Bf16(_), LinearWeight::Bf16(_))
    )
}
