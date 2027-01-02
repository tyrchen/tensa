//! Configuration, parameter state, scratchpad, and in-memory snapshot types for
//! [`super::CausalFullTrainer`] (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use half::bf16;
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, DeviceBuffer, Placement};

use super::block_quant::BlockPrecisionMode;
use crate::{
    checkpointing::{CheckpointingMode, LayerSavedActivations},
    composable::{ParamGroupRule, QatRecipe, ResolvedParamGroupPolicy},
    config::CausalLmConfig,
    decoder::DecoderLayerBuffers,
    error::{LmTrainError, Result},
    fp8_delayed::{Fp8DelayedState, Fp8ProjScaleSnapshot, Fp8TrainConfig, Fp8TrainStats},
    lora::AdamState,
};

/// Hyperparameters for [`super::CausalFullTrainer`] (v2: supports per-module Group-STE QAT and
/// multi-`ParamGroup` LR/WD/freeze rules).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CausalFullConfig {
    /// Decoupled AdamW weight decay applied to 2D weight matrices (1D norms & biases use `0.0`).
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub grad_clip_norm: f32,
    /// AdamW `beta1`.
    pub beta1: f32,
    /// AdamW `beta2`.
    pub beta2: f32,
    /// AdamW numerical stability epsilon.
    pub eps: f32,
    /// Enable 8-bit block-quantized AdamW (`3.94x` smaller optimizer state).
    pub optimizer_8bit: bool,
    /// Freeze token embeddings (and tied `lm_head` when `tie_word_embeddings = true`) to save
    /// single-GPU memory on small-budget fine-tunes.
    pub freeze_embeddings: bool,
    /// Apple CCE sequence chunk size (default `128`).
    pub cce_chunk_s: usize,
    /// Apple CCE vocabulary tile width (default `4096`; `1.00 MiB` scratch).
    pub cce_chunk_v: usize,
    /// Optional per-module mixed-precision Group-STE QAT recipe (`clade:DES-545` §4.1–4.2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qat: Option<QatRecipe>,
    /// Optional ordered glob rules overriding per-module `lr_scale`, `weight_decay`, or `freeze`.
    pub param_groups: Vec<ParamGroupRule>,
    /// Optional activation VRAM budget in bytes driving selective rematerialization (`None`
    /// probes available GPU VRAM automatically when `checkpointing == CheckpointingMode::Auto`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remat_budget_bytes: Option<usize>,
    /// VRAM-adaptive activation checkpointing policy (`Auto`, `Off`, `Selective`, `EveryK(k)`,
    /// `Full`).
    #[serde(default)]
    pub checkpointing: CheckpointingMode,
    /// Microscaling compute precision mode (`bf16`, `mxfp8`, or `nvfp4`, `clade:DES-561` §1).
    pub precision_mode: BlockPrecisionMode,
    /// Native Delayed-Scaling FP8 Tensor Core training configuration (default disabled; keeps
    /// `embed_tokens` and `lm_head` in BF16/FP32).
    #[serde(default)]
    pub fp8: Fp8TrainConfig,
    /// Enable deterministic stochastic rounding for `nvfp4` block-16 STE projections.
    pub stochastic_rounding: bool,
    /// Target constant for optional self-normalized partition-function regularizer
    /// `log_z_weight * mean((logsumexp(logits) - log_z_target)^2)` (Andreas & Klein 2015).
    pub log_z_target: f32,
    /// Weight on optional `log Z` anchor regularizer (`0.0` disables).
    pub log_z_weight: f32,
    /// Enable whole-step CUDA Graph capture/replay on static-bucket CUDA runs (default `true`;
    /// set `false` or pass `--no-cuda-graph` to force eager kernel submission).
    #[serde(default = "default_cuda_graph_enabled")]
    pub cuda_graph: bool,
}

const fn default_cuda_graph_enabled() -> bool {
    true
}

impl Default for CausalFullConfig {
    fn default() -> Self {
        Self {
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            optimizer_8bit: false,
            freeze_embeddings: false,
            cce_chunk_s: 128,
            cce_chunk_v: 4096,
            qat: None,
            param_groups: Vec::new(),
            remat_budget_bytes: None,
            checkpointing: CheckpointingMode::Auto,
            precision_mode: BlockPrecisionMode::Bf16,
            fp8: Fp8TrainConfig::default(),
            stochastic_rounding: false,
            log_z_target: 0.0,
            log_z_weight: 0.0,
            cuda_graph: true,
        }
    }
}

impl CausalFullConfig {
    /// Validates hyperparameters, optional [`QatRecipe`], and [`ParamGroupRule`]s.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on invalid values.
    pub fn validate(&self) -> Result<()> {
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(LmTrainError::Config(format!(
                "weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if !self.grad_clip_norm.is_finite() {
            return Err(LmTrainError::Config(format!(
                "grad_clip_norm must be finite, got {}",
                self.grad_clip_norm
            )));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(LmTrainError::Config(format!(
                "beta1 ({}) and beta2 ({}) must be in [0, 1)",
                self.beta1, self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "eps must be finite and > 0, got {}",
                self.eps
            )));
        }
        if !self.log_z_target.is_finite() {
            return Err(LmTrainError::Config(format!(
                "log_z_target must be finite, got {}",
                self.log_z_target
            )));
        }
        if !self.log_z_weight.is_finite() || self.log_z_weight < 0.0 {
            return Err(LmTrainError::Config(format!(
                "log_z_weight must be finite and >= 0, got {}",
                self.log_z_weight
            )));
        }
        if self.cce_chunk_s == 0 || self.cce_chunk_v == 0 {
            return Err(LmTrainError::Config(
                "cce_chunk_s and cce_chunk_v must be >= 1".to_owned(),
            ));
        }
        self.fp8.validate()?;
        if self.fp8.enabled && self.qat.is_some() {
            return Err(LmTrainError::Config(
                "fp8 delayed scaling and qat cannot both be enabled simultaneously".to_owned(),
            ));
        }
        if self.fp8.enabled && self.precision_mode != BlockPrecisionMode::Bf16 {
            return Err(LmTrainError::Config(
                "fp8 delayed scaling and block precision_mode (mxfp8/nvfp4) cannot both be \
                 enabled simultaneously"
                    .to_owned(),
            ));
        }
        if self.precision_mode != BlockPrecisionMode::Bf16 && self.qat.is_some() {
            return Err(LmTrainError::Config(
                "precision_mode (mxfp8/nvfp4) and qat cannot both be enabled simultaneously"
                    .to_owned(),
            ));
        }
        if let Some(ref qat) = self.qat {
            qat.validate()?;
        }
        for rule in &self.param_groups {
            rule.validate()?;
        }
        Ok(())
    }

    /// Computes per-valid-token `log Z` anchor scale from `row_weights` for CrossEntropy steps.
    #[must_use]
    pub(in crate::full) fn effective_log_z_scale(
        &self,
        targets: &[u32],
        row_weights: &[f32],
        is_ce: bool,
    ) -> f32 {
        if !is_ce || self.log_z_weight <= 0.0 {
            return 0.0;
        }
        let (mut sup, mut w_sum) = (0_usize, 0.0_f64);
        for (&t, &w) in targets.iter().zip(row_weights.iter()) {
            if t != tensa_ops::CCE_IGNORE_INDEX {
                sup += 1;
                w_sum += f64::from(w);
            }
        }
        if sup == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        {
            ((w_sum / (sup as f64)) as f32) * self.log_z_weight
        }
    }
}

/// In-memory host snapshot of all trainable FP32 master weights (for best-checkpoint rollback or
/// online self-KL anchor comparisons).
#[derive(Debug, Clone)]
pub struct FullWeightSnapshot {
    /// Optimizer step at snapshot capture.
    pub step: u64,
    /// Parameter name -> `(shape, FP32 weights)`.
    pub weights: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

pub(super) struct FullParamState<B: Backend> {
    pub(super) name: String,
    pub(super) shape: Vec<usize>,
    pub(super) count: usize,
    pub(super) is_rmsnorm_weight: bool,
    pub(super) lr_scale: f32,
    pub(super) weight_decay: f32,
    pub(super) frozen: bool,
    pub(super) param_f32: B::Buffer,
    pub(super) grad_f32: B::Buffer,
    pub(super) opt: AdamState<B>,
    /// Optional 1-bit packed STE in-range mask (`count.div_ceil(32)` `u32` words) allocated when
    /// `config.qat.clip_grad_outside_range == true`.
    pub(super) qat_mask: Option<B::Buffer>,
}

impl<B: Backend> FullParamState<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_bf16_buffer(
        dev: &B,
        name: String,
        shape: Vec<usize>,
        bf16_buf: &B::Buffer,
        apply_weight_decay: bool,
        is_rmsnorm_weight: bool,
        config: &CausalFullConfig,
    ) -> Result<Self> {
        let count: usize = shape.iter().product();
        let expected_bytes = count * 2;
        if bf16_buf.len_bytes() < expected_bytes {
            return Err(LmTrainError::Config(format!(
                "BF16 buffer for `{name}` has {} B, expected >= {expected_bytes} B",
                bf16_buf.len_bytes()
            )));
        }
        let mut raw = vec![0_u8; expected_bytes];
        dev.read_device_bytes_at(bf16_buf, 0, &mut raw)?;
        let mut f32_vals = Vec::with_capacity(count);
        for pair in raw.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(*pair);
            f32_vals.push(bf16::from_bits(bits).to_f32());
        }
        let default_wd = if apply_weight_decay {
            config.weight_decay
        } else {
            0.0
        };
        let policy = ResolvedParamGroupPolicy::resolve(&name, default_wd, &config.param_groups);
        let param_f32 = dev.device_buffer_from_slice(&f32_vals)?;
        let grad_f32 = dev.alloc_zeroed_buffer(count * 4, Placement::Device)?;
        let opt = AdamState::allocate(dev, count, config.optimizer_8bit)?;
        let qat_mask = if config
            .qat
            .as_ref()
            .is_some_and(|r| r.clip_grad_outside_range && shape.len() == 2)
        {
            Some(dev.alloc_zeroed_buffer(count.div_ceil(32).max(1) * 4, Placement::Device)?)
        } else {
            None
        };
        Ok(Self {
            name,
            shape,
            count,
            is_rmsnorm_weight,
            lr_scale: policy.lr_scale,
            weight_decay: policy.weight_decay,
            frozen: policy.freeze,
            param_f32,
            grad_f32,
            opt,
            qat_mask,
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.param_f32.len_bytes()
            + self.grad_f32.len_bytes()
            + self.opt.memory_bytes()
            + self.qat_mask.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

pub(super) struct FullLayerState<B: Backend> {
    pub(super) input_layernorm: FullParamState<B>,
    pub(super) q_proj: FullParamState<B>,
    pub(super) q_bias: Option<FullParamState<B>>,
    pub(super) q_norm: Option<FullParamState<B>>,
    pub(super) k_proj: FullParamState<B>,
    pub(super) k_bias: Option<FullParamState<B>>,
    pub(super) k_norm: Option<FullParamState<B>>,
    pub(super) v_proj: FullParamState<B>,
    pub(super) v_bias: Option<FullParamState<B>>,
    pub(super) o_proj: FullParamState<B>,
    pub(super) post_attention_subnorm: Option<FullParamState<B>>,
    pub(super) post_attention_layernorm: FullParamState<B>,
    pub(super) gate_proj: FullParamState<B>,
    pub(super) up_proj: FullParamState<B>,
    pub(super) down_proj: FullParamState<B>,
    pub(super) post_feedforward_layernorm: Option<FullParamState<B>>,
}

pub(super) struct FullTrainScratch<B: Backend> {
    pub(super) max_seq: usize,
    pub(super) layer_inputs: Vec<B::Buffer>,
    pub(super) pre_final_hidden: B::Buffer,
    pub(super) final_hidden: B::Buffer,
    pub(super) x_norm: B::Buffer,
    pub(super) q_raw: B::Buffer,
    pub(super) q_normed: B::Buffer,
    pub(super) q_rot: B::Buffer,
    pub(super) k_raw: B::Buffer,
    pub(super) k_normed: B::Buffer,
    pub(super) k_rot: B::Buffer,
    pub(super) v: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) lse: B::Buffer,
    pub(super) sdpa_delta: B::Buffer,
    pub(super) o_out: B::Buffer,
    pub(super) h_mid: B::Buffer,
    pub(super) mlp_norm: B::Buffer,
    pub(super) gate: B::Buffer,
    pub(super) up: B::Buffer,
    pub(super) mlp_act: B::Buffer,
    pub(super) down_out: B::Buffer,
    pub(super) dh: B::Buffer,
    pub(super) d_final: B::Buffer,
    pub(super) d_mlp_act: B::Buffer,
    pub(super) d_gate: B::Buffer,
    pub(super) d_up: B::Buffer,
    pub(super) d_mlp_norm: B::Buffer,
    pub(super) d_attn_out: B::Buffer,
    pub(super) d_qr: B::Buffer,
    pub(super) d_kr_f32: B::Buffer,
    pub(super) d_v_f32: B::Buffer,
    pub(super) d_kr_bf16: B::Buffer,
    pub(super) d_v_bf16: B::Buffer,
    pub(super) d_qn: B::Buffer,
    pub(super) d_kn: B::Buffer,
    pub(super) d_q: B::Buffer,
    pub(super) d_k: B::Buffer,
    pub(super) d_x_norm: B::Buffer,
    pub(super) inv_rms: B::Buffer,
    /// Pre-allocated device input buffers (`max_seq * 4 B` each) for zero-alloc step graph replay.
    pub(super) input_ids_dev: B::Buffer,
    pub(super) pos_ids_dev: B::Buffer,
    pub(super) targets_dev: B::Buffer,
    pub(super) row_weights_dev: B::Buffer,
    pub(super) cu_seqlens_dev: B::Buffer,
    /// Per-layer saved activation caches controlled by `CheckpointingMode`.
    pub(super) checkpointing: CheckpointingMode,
    pub(super) resolved_checkpointing: CheckpointingMode,
    pub(super) remat_budget_bytes: Option<usize>,
    pub(super) layer_caches: Vec<LayerSavedActivations<B>>,
    pub(super) loss_host: B::Buffer,
    pub(super) logprob_host: B::Buffer,
    pub(super) norm_partial: B::Buffer,
    /// Reusable 4-word `U32` device control buffer for zero-sync gradient clip/guard.
    pub(super) opt_stats_dev: B::Buffer,
    pub(super) opt_ctrl_dev: B::Buffer,
    /// Device-resident `U32 [1]` step counter updated only on finite steps (`use_ctrl = 2`).
    pub(super) opt_step_dev: B::Buffer,
    /// Reusable 1-word dummy clip mask buffer when QAT runs without gradient masking.
    pub(super) qat_dummy_mask: B::Buffer,
}

impl<B: Backend> FullTrainScratch<B> {
    pub(super) fn allocate(
        dev: &B,
        cfg: &CausalLmConfig,
        max_seq: usize,
        max_norm_blocks: usize,
        checkpointing: CheckpointingMode,
        remat_budget_bytes: Option<usize>,
    ) -> Result<Self> {
        let s = max_seq.max(16);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let max_inv_rms = s * cfg.num_attention_heads.max(1);

        let mut layer_inputs = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layer_inputs.push(dev.alloc_buffer(s * d * 2, Placement::Device)?);
        }
        let input_placement = if dev.supports_whole_step_graph() {
            Placement::Device
        } else {
            Placement::Host
        };
        let resolved_checkpointing =
            checkpointing.resolve_for_device(dev, cfg, s, remat_budget_bytes);
        let layer_caches =
            LayerSavedActivations::allocate_layers(dev, cfg, s, resolved_checkpointing)?;
        Ok(Self {
            max_seq: s,
            layer_inputs,
            pre_final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            lse: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            sdpa_delta: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            dh: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_final: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_qr: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kr_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_v_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_kr_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_v_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_qn: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kn: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_q: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_k: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            inv_rms: dev.alloc_buffer(max_inv_rms * 4, Placement::Device)?,
            input_ids_dev: dev.alloc_buffer(s * 4, input_placement)?,
            pos_ids_dev: dev.alloc_buffer(s * 4, input_placement)?,
            targets_dev: dev.alloc_buffer(s * 4, input_placement)?,
            row_weights_dev: dev.alloc_buffer(s * 4, input_placement)?,
            cu_seqlens_dev: dev.alloc_buffer((s + 1) * 4, input_placement)?,
            checkpointing,
            resolved_checkpointing,
            remat_budget_bytes,
            layer_caches,
            loss_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            logprob_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            norm_partial: dev.alloc_buffer(max_norm_blocks.max(64) * 4, Placement::Host)?,
            opt_stats_dev: dev.alloc_zeroed_buffer(8, Placement::Device)?,
            opt_ctrl_dev: dev.alloc_zeroed_buffer(20, Placement::Device)?,
            opt_step_dev: dev.alloc_zeroed_buffer(4, Placement::Device)?,
            qat_dummy_mask: dev.alloc_zeroed_buffer(4, Placement::Device)?,
        })
    }

    pub(super) fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        needed_seq: usize,
        max_norm_blocks: usize,
    ) -> Result<bool> {
        if needed_seq > self.max_seq {
            let next = needed_seq.next_power_of_two().max(64);
            let mut next_scratch = Self::allocate(
                dev,
                cfg,
                next,
                max_norm_blocks,
                self.checkpointing,
                self.remat_budget_bytes,
            )?;
            std::mem::swap(&mut self.opt_step_dev, &mut next_scratch.opt_step_dev);
            *self = next_scratch;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn layer_decoder_bufs(&self, l: usize) -> DecoderLayerBuffers<'_, B> {
        self.layer_caches[l].bind_buffers(self.as_decoder_bufs())
    }

    pub(super) fn layer_cache_memory_bytes(&self) -> usize {
        self.layer_caches
            .iter()
            .map(LayerSavedActivations::memory_bytes)
            .sum()
    }

    pub(super) fn as_decoder_bufs(&self) -> DecoderLayerBuffers<'_, B> {
        DecoderLayerBuffers {
            x_norm: &self.x_norm,
            q_raw: &self.q_raw,
            q_normed: &self.q_normed,
            q_rot: &self.q_rot,
            k_raw: &self.k_raw,
            k_normed: &self.k_normed,
            k_rot: &self.k_rot,
            v: &self.v,
            attn_out: &self.attn_out,
            lse: &self.lse,
            o_out: &self.o_out,
            h_mid: &self.h_mid,
            mlp_norm: &self.mlp_norm,
            gate: &self.gate,
            up: &self.up,
            mlp_act: &self.mlp_act,
            down_out: &self.down_out,
            post_ffn_tmp: &self.d_x_norm,
            dequant_w_scratch: None,
        }
    }
}

impl<B: Backend> super::CausalFullTrainer<B> {
    /// Runtime telemetry for Delayed-Scaling FP8 training (zero device sync).
    #[must_use]
    pub fn fp8_stats(&self) -> Fp8TrainStats {
        self.fp8_state
            .as_ref()
            .map_or_else(Fp8TrainStats::default, Fp8DelayedState::stats)
    }

    /// Samples live [`crate::Fp8StepTelemetry`] when Delayed-Scaling FP8 is enabled (`None`
    /// otherwise). Set `sync_amax = false` on hot steps for zero D2H syncs; `true` on audit
    /// steps.
    #[must_use]
    pub fn fp8_telemetry(&self, sync_amax: bool) -> Option<crate::Fp8StepTelemetry> {
        let st = self.fp8_state.as_ref()?;
        Some(
            st.sample_telemetry(self.model.dev.as_ref(), sync_amax)
                .unwrap_or_else(|_| crate::Fp8StepTelemetry::from_stats(st.stats(), 0, None)),
        )
    }

    /// Synchronizes host FP8 circuit-breaker flags with device state and returns per-projection
    /// delayed-scaling snapshots (audit/logging path; never called on hot steps).
    ///
    /// # Errors
    ///
    /// Propagates device readback errors.
    pub fn sync_fp8_circuit_breakers(&self) -> Result<Vec<Fp8ProjScaleSnapshot>> {
        self.fp8_state.as_ref().map_or_else(
            || Ok(Vec::new()),
            |st| st.sync_circuit_breakers(self.model.dev.as_ref()),
        )
    }

    /// Forces all FP8 projections onto the native BF16 circuit-breaker fallback path and
    /// invalidates any captured whole-step CUDA Graphs.
    pub fn force_fp8_bf16_fallback(&mut self) {
        if let Some(ref st) = self.fp8_state {
            st.force_bf16_fallback();
            self.invalidate_step_graphs();
        }
    }

    /// Resets all FP8 delayed-scaling histories/scales and clears BF16 circuit breakers.
    ///
    /// # Errors
    ///
    /// Propagates device write errors.
    pub fn reset_fp8_circuit_breakers(&mut self) -> Result<()> {
        if let Some(ref mut st) = self.fp8_state {
            st.reset_circuit_breakers(self.model.dev.as_ref())?;
            self.invalidate_step_graphs();
        }
        Ok(())
    }
}
