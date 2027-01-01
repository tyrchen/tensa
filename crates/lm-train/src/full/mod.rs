//! Zero-PyTorch full-parameter Causal LM fine-tuning & continued pre-training engine
//! (`CausalFullTrainer` v2, `clade:DES-497` M0-PR2, `clade:DES-545` §4.2, `clade:PLAN-125`
//! PR-2.1).
//!
//! Modularized under `crates/lm-train/src/full/{mod,state,backward,export}.rs` (`<= 1,100` lines
//! per file):
//! - FP32 master weights + in-place BF16 model weight sync + per-module Group-STE QAT
//! - FP32 AdamW or `3.94x`-smaller 8-bit block-quantized AdamW with per-module `ParamGroupRule`
//!   (`lr_scale`, `weight_decay`, `freeze`) and zero-sync `optim_step_zero_sync`
//! - Full lifecycle closure: `snapshot`/`restore_snapshot`, `save_state`/`load_state` (BLAKE3),
//!   sharded 4 GiB Safetensors export + bit-exact MLX-affine Q4/Q8 export.
#![forbid(unsafe_code)]

mod backward;
mod block_quant;
mod distill;
mod export;
mod full_step;
mod multimodal;
mod qat;
mod state;

use std::{collections::BTreeMap, sync::Arc};

pub use block_quant::{
    BlockPrecisionMode, BlockQuantStats, MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE,
    quantize_dequantize_mxfp8_block32, quantize_dequantize_nvfp4_block16,
};
pub use distill::{
    ChunkedDistillConfig, DeviceTeacherTopK, DistillStepStats, TeacherForwardScratch,
    extract_teacher_topk_from_model_1mib, extract_teacher_topk_with_scratch_1mib,
};
pub use multimodal::{EmbeddedSpan, EmbeddedSpanBackwardOutput};
pub use state::{CausalFullConfig, FullWeightSnapshot};
use state::{FullLayerState, FullParamState, FullTrainScratch};
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    AdamWStepParams, CceScratch, DistillScratch, OptimAdamWGuardedParams, SharedDistillOps,
    SharedOptimFusedOps, SharedQatOps, TrainBackend,
};

use crate::{
    checkpointing::CheckpointingMode,
    error::{LmTrainError, Result},
    fp8_delayed::Fp8DelayedState,
    lora::{AdamState, OptimStepStats, RopeCache, read_f32_host},
    model::{CausalLmModel, LinearWeight},
    step_graph::{StepGraphCache, StepGraphStats},
};

/// Full-parameter Causal LM trainer supporting SFT, batched linear RL/preference objectives,
/// per-module Group-STE QAT, multi-`ParamGroup` policies, 8-bit AdamW, full state resume, and
/// sharded/quantized HuggingFace Safetensors export across CPU, Metal, and CUDA.
pub struct CausalFullTrainer<B: Backend> {
    pub(in crate::full) model: CausalLmModel<B>,
    pub(in crate::full) config: CausalFullConfig,
    pub(in crate::full) embed: Option<FullParamState<B>>,
    pub(in crate::full) layers: Vec<FullLayerState<B>>,
    pub(in crate::full) final_norm: FullParamState<B>,
    pub(in crate::full) lm_head: Option<FullParamState<B>>,
    pub(in crate::full) rope: RopeCache<B>,
    pub(in crate::full) scratch: FullTrainScratch<B>,
    pub(in crate::full) cce_scratch: CceScratch<B>,
    pub(in crate::full) distill_scratch: DistillScratch<B>,
    pub(in crate::full) optim_ops: Option<SharedOptimFusedOps<B>>,
    pub(in crate::full) qat_ops: Option<SharedQatOps<B>>,
    pub(in crate::full) distill_ops: Option<SharedDistillOps<B>>,
    pub(in crate::full) fp8_state: Option<Fp8DelayedState<B>>,
    pub(in crate::full) step_graphs: Option<StepGraphCache<B>>,
    pub(in crate::full) max_norm_blocks: usize,
    pub(in crate::full) step: u64,
}

impl<B: Backend> std::fmt::Debug for CausalFullTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalFullTrainer")
            .field("step", &self.step)
            .field("trainable_params", &self.trainable_param_count())
            .field("optimizer_8bit", &self.config.optimizer_8bit)
            .field("has_qat", &self.config.qat.is_some())
            .field("fp8_enabled", &self.config.fp8.enabled)
            .finish_non_exhaustive()
    }
}

impl<B: TrainBackend> CausalFullTrainer<B> {
    /// Creates a new full-parameter trainer owning `model` (all linear projections must be loaded
    /// with `BaseQuantMode::Bf16`).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if any projection is quantized or config is invalid, or
    /// propagates device allocation errors.
    pub fn new(model: CausalLmModel<B>, config: CausalFullConfig) -> Result<Self> {
        config.validate()?;
        let dev = model.dev.as_ref();
        let cfg = &model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;

        let embed = if config.freeze_embeddings {
            None
        } else {
            Some(FullParamState::from_bf16_buffer(
                dev,
                "model.embed_tokens.weight".to_owned(),
                vec![cfg.vocab_size, d],
                &model.embed_tokens,
                true,
                false,
                &config,
            )?)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, layer) in model.layers.iter().enumerate() {
            let prefix = format!("model.layers.{l}");
            let post_attn_name = if layer.post_attention_subnorm.is_some()
                || layer.post_feedforward_layernorm.is_some()
            {
                format!("{prefix}.pre_feedforward_layernorm.weight")
            } else {
                format!("{prefix}.post_attention_layernorm.weight")
            };
            let q_w = layer
                .q_proj
                .as_bf16(&format!("{prefix}.self_attn.q_proj"))?;
            let k_w = layer
                .k_proj
                .as_bf16(&format!("{prefix}.self_attn.k_proj"))?;
            let v_w = layer
                .v_proj
                .as_bf16(&format!("{prefix}.self_attn.v_proj"))?;
            let o_w = layer
                .o_proj
                .as_bf16(&format!("{prefix}.self_attn.o_proj"))?;
            let gate_w = layer
                .gate_proj
                .as_bf16(&format!("{prefix}.mlp.gate_proj"))?;
            let up_w = layer.up_proj.as_bf16(&format!("{prefix}.mlp.up_proj"))?;
            let down_w = layer
                .down_proj
                .as_bf16(&format!("{prefix}.mlp.down_proj"))?;

            layers.push(FullLayerState {
                input_layernorm: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.input_layernorm.weight"),
                    vec![d],
                    &layer.input_layernorm,
                    false,
                    true,
                    &config,
                )?,
                q_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.q_proj.weight"),
                    vec![q_dim, d],
                    q_w,
                    true,
                    false,
                    &config,
                )?,
                q_bias: layer
                    .q_bias
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.q_proj.bias"),
                            vec![q_dim],
                            b,
                            false,
                            false,
                            &config,
                        )
                    })
                    .transpose()?,
                q_norm: layer
                    .q_norm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.q_norm.weight"),
                            vec![hd],
                            b,
                            false,
                            true,
                            &config,
                        )
                    })
                    .transpose()?,
                k_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.k_proj.weight"),
                    vec![kv_dim, d],
                    k_w,
                    true,
                    false,
                    &config,
                )?,
                k_bias: layer
                    .k_bias
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.k_proj.bias"),
                            vec![kv_dim],
                            b,
                            false,
                            false,
                            &config,
                        )
                    })
                    .transpose()?,
                k_norm: layer
                    .k_norm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.k_norm.weight"),
                            vec![hd],
                            b,
                            false,
                            true,
                            &config,
                        )
                    })
                    .transpose()?,
                v_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.v_proj.weight"),
                    vec![kv_dim, d],
                    v_w,
                    true,
                    false,
                    &config,
                )?,
                v_bias: layer
                    .v_bias
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.v_proj.bias"),
                            vec![kv_dim],
                            b,
                            false,
                            false,
                            &config,
                        )
                    })
                    .transpose()?,
                o_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.o_proj.weight"),
                    vec![d, q_dim],
                    o_w,
                    true,
                    false,
                    &config,
                )?,
                post_attention_subnorm: layer
                    .post_attention_subnorm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.post_attention_layernorm.weight"),
                            vec![d],
                            b,
                            false,
                            true,
                            &config,
                        )
                    })
                    .transpose()?,
                post_attention_layernorm: FullParamState::from_bf16_buffer(
                    dev,
                    post_attn_name,
                    vec![d],
                    &layer.post_attention_layernorm,
                    false,
                    true,
                    &config,
                )?,
                gate_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.mlp.gate_proj.weight"),
                    vec![inter, d],
                    gate_w,
                    true,
                    false,
                    &config,
                )?,
                up_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.mlp.up_proj.weight"),
                    vec![inter, d],
                    up_w,
                    true,
                    false,
                    &config,
                )?,
                down_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.mlp.down_proj.weight"),
                    vec![d, inter],
                    down_w,
                    true,
                    false,
                    &config,
                )?,
                post_feedforward_layernorm: layer
                    .post_feedforward_layernorm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.post_feedforward_layernorm.weight"),
                            vec![d],
                            b,
                            false,
                            true,
                            &config,
                        )
                    })
                    .transpose()?,
            });
        }

        let final_norm = FullParamState::from_bf16_buffer(
            dev,
            "model.norm.weight".to_owned(),
            vec![d],
            &model.final_norm,
            false,
            true,
            &config,
        )?;

        let lm_head = match &model.lm_head {
            Some(head_buf) => Some(FullParamState::from_bf16_buffer(
                dev,
                "lm_head.weight".to_owned(),
                vec![cfg.vocab_size, d],
                head_buf,
                true,
                false,
                &config,
            )?),
            None => None,
        };

        let num_tensors = 2 + cfg.num_hidden_layers * 16;
        let max_norm_blocks = num_tensors * 64;
        let rope = RopeCache::build(dev, cfg, 512)?;
        let scratch = FullTrainScratch::allocate(
            dev,
            cfg,
            128,
            max_norm_blocks,
            config.checkpointing,
            config.remat_budget_bytes,
        )?;
        let cce_scratch = if config.cce_chunk_s == CceScratch::<B>::DEFAULT_CHUNK_S
            && config.cce_chunk_v == CceScratch::<B>::DEFAULT_CHUNK_V
        {
            CceScratch::with_adaptive_budget(dev)?
        } else {
            CceScratch::allocate(dev, config.cce_chunk_s, config.cce_chunk_v)?
        };
        let distill_scratch = DistillScratch::for_cce(dev, &cce_scratch)?;

        let fp8_state = if config.fp8.enabled {
            Some(Fp8DelayedState::new(&model.dev, cfg, config.fp8, 128)?)
        } else {
            None
        };
        let step_graphs = Some(StepGraphCache::with_enabled(
            Arc::clone(&model.dev),
            config.cuda_graph,
        ));
        Ok(Self {
            model,
            config,
            embed,
            layers,
            final_norm,
            lm_head,
            rope,
            scratch,
            cce_scratch,
            distill_scratch,
            optim_ops: None,
            qat_ops: None,
            distill_ops: None,
            fp8_state,
            step_graphs,
            max_norm_blocks,
            step: 0,
        })
    }
}

impl<B: Backend> CausalFullTrainer<B> {
    /// Whole-step CUDA Graph capture/replay telemetry (`clade:DES-569`).
    #[must_use]
    pub fn step_graph_stats(&self) -> StepGraphStats {
        self.step_graphs
            .as_ref()
            .map(StepGraphCache::stats)
            .unwrap_or_default()
    }

    /// Effective activation checkpointing mode active in the scratch workspace.
    #[must_use]
    pub const fn resolved_checkpointing(&self) -> CheckpointingMode {
        self.scratch.resolved_checkpointing
    }

    pub(in crate::full) fn invalidate_step_graphs(&mut self) {
        if let Some(ref mut sg) = self.step_graphs {
            sg.invalidate_all();
        }
        if let Some(ref mut fp8) = self.fp8_state {
            fp8.clear_graph_deltas();
        }
    }

    /// Grows RoPE and scratch workspaces as needed, invalidating cached whole-step CUDA Graphs
    /// immediately after each reallocation so a partial OOM can never leave dangling pointers.
    pub(in crate::full) fn ensure_step_capacity(
        &mut self,
        max_seq_len: usize,
        total_s: usize,
    ) -> Result<()> {
        if self
            .rope
            .ensure_capacity(self.model.dev.as_ref(), &self.model.config, max_seq_len)?
        {
            self.invalidate_step_graphs();
        }
        if self.scratch.ensure_capacity(
            self.model.dev.as_ref(),
            &self.model.config,
            total_s,
            self.max_norm_blocks,
        )? {
            self.invalidate_step_graphs();
        }
        if let Some(ref mut fp8) = self.fp8_state
            && fp8.ensure_capacity(self.model.dev.as_ref(), &self.model.config, total_s)?
        {
            self.invalidate_step_graphs();
        }
        Ok(())
    }

    /// Borrowed reference to the underlying model.
    #[must_use]
    pub const fn model(&self) -> &CausalLmModel<B> {
        &self.model
    }

    /// Active full-parameter training configuration.
    #[must_use]
    pub const fn config(&self) -> &CausalFullConfig {
        &self.config
    }

    /// Number of completed optimizer steps.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    pub(in crate::full) fn visit_params<'a>(
        &'a self,
        mut f: impl FnMut(&'a FullParamState<B>, &'a B::Buffer),
    ) {
        if let Some(ref e) = self.embed {
            f(e, &self.model.embed_tokens);
        }
        for (st, layer) in self.layers.iter().zip(&self.model.layers) {
            f(&st.input_layernorm, &layer.input_layernorm);
            if let LinearWeight::Bf16(ref b) = layer.q_proj {
                f(&st.q_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.q_bias, &layer.q_bias) {
                f(p, b);
            }
            if let (Some(p), Some(b)) = (&st.q_norm, &layer.q_norm) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.k_proj {
                f(&st.k_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.k_bias, &layer.k_bias) {
                f(p, b);
            }
            if let (Some(p), Some(b)) = (&st.k_norm, &layer.k_norm) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.v_proj {
                f(&st.v_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.v_bias, &layer.v_bias) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.o_proj {
                f(&st.o_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.post_attention_subnorm, &layer.post_attention_subnorm)
            {
                f(p, b);
            }
            f(
                &st.post_attention_layernorm,
                &layer.post_attention_layernorm,
            );
            if let LinearWeight::Bf16(ref b) = layer.gate_proj {
                f(&st.gate_proj, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.up_proj {
                f(&st.up_proj, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.down_proj {
                f(&st.down_proj, b);
            }
            if let (Some(p), Some(b)) = (
                &st.post_feedforward_layernorm,
                &layer.post_feedforward_layernorm,
            ) {
                f(p, b);
            }
        }
        f(&self.final_norm, &self.model.final_norm);
        if let (Some(p), Some(b)) = (&self.lm_head, &self.model.lm_head) {
            f(p, b);
        }
    }

    pub(in crate::full) fn visit_params_mut(
        &mut self,
        mut f: impl FnMut(&mut FullParamState<B>, &mut B::Buffer),
    ) {
        if let Some(ref mut e) = self.embed {
            f(e, &mut self.model.embed_tokens);
        }
        for (st, layer) in self.layers.iter_mut().zip(&mut self.model.layers) {
            f(&mut st.input_layernorm, &mut layer.input_layernorm);
            if let LinearWeight::Bf16(ref mut b) = layer.q_proj {
                f(&mut st.q_proj, b);
            }
            if let (Some(p), Some(b)) = (&mut st.q_bias, &mut layer.q_bias) {
                f(p, b);
            }
            if let (Some(p), Some(b)) = (&mut st.q_norm, &mut layer.q_norm) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref mut b) = layer.k_proj {
                f(&mut st.k_proj, b);
            }
            if let (Some(p), Some(b)) = (&mut st.k_bias, &mut layer.k_bias) {
                f(p, b);
            }
            if let (Some(p), Some(b)) = (&mut st.k_norm, &mut layer.k_norm) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref mut b) = layer.v_proj {
                f(&mut st.v_proj, b);
            }
            if let (Some(p), Some(b)) = (&mut st.v_bias, &mut layer.v_bias) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref mut b) = layer.o_proj {
                f(&mut st.o_proj, b);
            }
            if let (Some(p), Some(b)) = (
                &mut st.post_attention_subnorm,
                &mut layer.post_attention_subnorm,
            ) {
                f(p, b);
            }
            f(
                &mut st.post_attention_layernorm,
                &mut layer.post_attention_layernorm,
            );
            if let LinearWeight::Bf16(ref mut b) = layer.gate_proj {
                f(&mut st.gate_proj, b);
            }
            if let LinearWeight::Bf16(ref mut b) = layer.up_proj {
                f(&mut st.up_proj, b);
            }
            if let LinearWeight::Bf16(ref mut b) = layer.down_proj {
                f(&mut st.down_proj, b);
            }
            if let (Some(p), Some(b)) = (
                &mut st.post_feedforward_layernorm,
                &mut layer.post_feedforward_layernorm,
            ) {
                f(p, b);
            }
        }
        f(&mut self.final_norm, &mut self.model.final_norm);
        if let (Some(p), Some(b)) = (&mut self.lm_head, &mut self.model.lm_head) {
            f(p, b);
        }
    }

    /// Total number of trainable (unfrozen) scalar parameters.
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        let mut total = 0_usize;
        self.visit_params(|p, _| {
            if !p.frozen {
                total += p.count;
            }
        });
        total
    }

    /// Total device memory occupied by FP32 master weights, gradients, optimizer states, and
    /// saved activation caches.
    #[must_use]
    pub fn trainer_memory_bytes(&self) -> usize {
        let mut total = 0_usize;
        self.visit_params(|p, _| total += p.memory_bytes());
        total
            + self.cce_scratch.memory_bytes()
            + self.scratch.layer_cache_memory_bytes()
            + self
                .fp8_state
                .as_ref()
                .map_or(0, Fp8DelayedState::memory_bytes)
    }

    /// Zeros all accumulated FP32 parameter gradients.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn zero_grad(&mut self) -> Result<()> {
        let mut batch = self.model.dev.begin_batch()?;
        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, _| {
            if err.is_some() {
                return;
            }
            if let Err(e) = self
                .model
                .ops
                .zero_u32(&mut batch, p.grad_f32.view(), p.count)
            {
                err = Some(e.into());
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Reads every accumulated FP32 gradient tensor back to host memory keyed by HuggingFace
    /// parameter name (primarily for numerical parity tests and diagnostics).
    ///
    /// # Errors
    /// Propagates device readback errors.
    pub fn read_grads(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        let dev = self.model.dev.as_ref();
        let mut out = BTreeMap::new();
        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, _| {
            if err.is_some() {
                return;
            }
            let mut raw = vec![0_u8; p.count * 4];
            if let Err(e) = dev.read_device_bytes_at(&p.grad_f32, 0, &mut raw) {
                err = Some(e.into());
                return;
            }
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            out.insert(p.name.clone(), vals);
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(out)
    }

    /// Computes global L2 gradient norm across all unfrozen parameters, applies gradient clipping,
    /// and runs fused FP32 or 8-bit AdamW respecting per-module `lr_scale` / `weight_decay`,
    /// `zero_grad`, and in-place BF16 model weight sync in ONE command batch.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn optim_step(&mut self, lr: f32) -> Result<OptimStepStats> {
        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;

        let mut total_blocks = 0_usize;
        {
            let mut batch = dev.begin_batch()?;
            let mut encode_err: Option<LmTrainError> = None;
            self.visit_params(|p, _| {
                if encode_err.is_some() || p.frozen {
                    return;
                }
                let blocks = p.count.div_ceil(256).clamp(1, 64);
                let dst = match self
                    .scratch
                    .norm_partial
                    .slice(total_blocks * 4, blocks * 4)
                {
                    Ok(v) => v,
                    Err(e) => {
                        encode_err = Some(e.into());
                        return;
                    }
                };
                if let Err(e) =
                    ops.grad_norm_sq_f32(&mut batch, p.grad_f32.view(), dst, p.count, blocks)
                {
                    encode_err = Some(e.into());
                    return;
                }
                total_blocks += blocks;
            });
            if let Some(e) = encode_err {
                return Err(e);
            }
            batch.commit_and_wait()?;
        }

        let partials = read_f32_host::<B>(&self.scratch.norm_partial, total_blocks)?;
        let norm_sq: f64 = partials.iter().map(|&v| f64::from(v)).sum();
        let grad_norm = norm_sq.sqrt() as f32;
        let grad_scale =
            if self.config.grad_clip_norm > 0.0 && grad_norm > self.config.grad_clip_norm {
                self.config.grad_clip_norm / grad_norm.max(1e-12)
            } else {
                1.0
            };

        let mut step_raw = [0u8; 4];
        dev.read_device_bytes_at(&self.scratch.opt_step_dev, 0, &mut step_raw)?;
        self.step = u64::from(u32::from_le_bytes(step_raw)) + 1;
        let next_u32 = u32::try_from(self.step).unwrap_or(u32::MAX);
        dev.write_device_bytes_at(&mut self.scratch.opt_step_dev, 0, &next_u32.to_le_bytes())?;
        let step_i32 = i32::try_from(self.step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.config.beta1.powi(step_i32);
        let bc2 = 1.0 - self.config.beta2.powi(step_i32);

        let mut batch = dev.begin_batch()?;
        let mut step_err: Option<LmTrainError> = None;
        self.visit_params(|p, bf16_buf| {
            if step_err.is_some() || p.frozen {
                return;
            }
            let params = AdamWStepParams {
                count: p.count as u32,
                lr: lr * p.lr_scale,
                beta1: self.config.beta1,
                beta2: self.config.beta2,
                eps: self.config.eps,
                weight_decay: p.weight_decay,
                grad_scale,
                bc1,
                bc2,
                zero_grad: 1,
                sync_bf16: 1,
                _pad: 0,
            };
            let res = match &p.opt {
                AdamState::Fp32 { m, v } => ops.adamw_step_f32(
                    &mut batch,
                    p.param_f32.view(),
                    p.grad_f32.view(),
                    m.view(),
                    v.view(),
                    bf16_buf.view(),
                    &params,
                ),
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => ops.adamw_step_q8_f32(
                    &mut batch,
                    p.param_f32.view(),
                    p.grad_f32.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    bf16_buf.view(),
                    &params,
                ),
            };
            if let Err(e) = res {
                step_err = Some(e.into());
            }
        });
        if let Some(e) = step_err {
            return Err(e);
        }
        batch.commit_and_wait()?;

        Ok(OptimStepStats {
            step: self.step,
            lr,
            grad_norm,
            grad_scale,
        })
    }

    /// Reads the authoritative device step counter without mutating `self`.
    pub(in crate::full) fn read_device_step(&self) -> Result<u64> {
        let mut raw = [0u8; 4];
        self.model
            .dev
            .read_device_bytes_at(&self.scratch.opt_step_dev, 0, &mut raw)?;
        Ok(u64::from(u32::from_le_bytes(raw)))
    }

    /// Writes `step` into the device step counter `opt_step_dev`.
    pub(in crate::full) fn write_device_step(&mut self, step: u64) -> Result<()> {
        let s32 = u32::try_from(step).unwrap_or(u32::MAX);
        self.model.dev.write_device_bytes_at(
            &mut self.scratch.opt_step_dev,
            0,
            &s32.to_le_bytes(),
        )?;
        self.step = step;
        Ok(())
    }
}

impl<B: Backend + TrainBackend> CausalFullTrainer<B> {
    /// Applies Group-STE QAT fake quantization using a lazily cached [`SharedQatOps`] instance.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn apply_qat_weights_auto(&mut self) -> Result<usize> {
        if self.config.qat.is_none() {
            return Ok(0);
        }
        if self.qat_ops.is_none() {
            let ops = self.model.dev.load_qat_ops()?;
            self.qat_ops = Some(ops);
        }
        let ops = self
            .qat_ops
            .take()
            .ok_or_else(|| LmTrainError::Config("qat_ops uninitialized".to_owned()))?;
        let res = self.apply_qat_weights(&ops);
        self.qat_ops = Some(ops);
        res
    }

    /// Zero-sync optimizer step using a lazily cached [`SharedOptimFusedOps`] instance on this
    /// trainer (zero kernel recompilation after step 1, zero D2H host syncs).
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn optim_step_zero_sync_auto(&mut self, lr: f32) -> Result<u64> {
        if self.optim_ops.is_none() {
            let ops = self.model.dev.load_optim_fused_ops()?;
            self.optim_ops = Some(ops);
        }
        let ops = self
            .optim_ops
            .take()
            .ok_or_else(|| LmTrainError::Config("optim_ops uninitialized".to_owned()))?;
        let res = self.optim_step_zero_sync(&ops, lr);
        self.optim_ops = Some(ops);
        res
    }

    /// Zero-sync device-side gradient norm/clipping + guarded FP32/Q8 AdamW + BF16 weight sync +
    /// gradient zeroing in ONE command batch with **strictly zero D2H host syncs**
    /// (`clade:DES-545` §2.3 #6 & §4.2, `clade:PLAN-125` PR-2.1).
    ///
    /// Uses `advance_adamw_step_guarded_f32` (`use_ctrl = 2`) so skipped NaN/Inf overflow steps
    /// never advance the device step counter or corrupt AdamW bias correction.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn optim_step_zero_sync(
        &mut self,
        optim_ops: &SharedOptimFusedOps<B>,
        lr: f32,
    ) -> Result<u64> {
        if self
            .config
            .qat
            .as_ref()
            .is_some_and(|r| r.clip_grad_outside_range)
            && self.qat_ops.is_none()
        {
            self.qat_ops = Some(self.model.dev.load_qat_ops()?);
        }
        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;

        let mut batch = dev.begin_batch()?;
        if let Some(ref qops) = self.qat_ops {
            self.encode_qat_grad_masks(&mut batch, qops)?;
        }
        ops.zero_u32(&mut batch, self.scratch.opt_stats_dev.view(), 2)?;
        batch.barrier()?;

        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, _| {
            if err.is_some() || p.frozen {
                return;
            }
            if let Err(e) = optim_ops.grad_norm_sq_and_inf_f32(
                &mut batch,
                p.grad_f32.view(),
                self.scratch.opt_stats_dev.view(),
                p.count,
            ) {
                err = Some(e.into());
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        batch.barrier()?;
        let max_norm = if self.config.grad_clip_norm > 0.0 {
            self.config.grad_clip_norm
        } else {
            -1.0
        };
        optim_ops.finalize_clip_and_guard_f32(
            &mut batch,
            self.scratch.opt_stats_dev.view(),
            self.scratch.opt_ctrl_dev.view(),
            max_norm,
            1.0,
            1e-6,
        )?;
        batch.barrier()?;
        optim_ops.advance_adamw_step_guarded_f32(
            &mut batch,
            self.scratch.opt_ctrl_dev.view(),
            self.scratch.opt_step_dev.view(),
            self.config.beta1,
            self.config.beta2,
        )?;
        batch.barrier()?;

        // Pass 1: all guarded AdamW updates run concurrently without per-tensor barriers.
        self.visit_params(|p, _| {
            if err.is_some() || p.frozen {
                return;
            }
            let params = OptimAdamWGuardedParams {
                count: p.count as u32,
                lr: lr * p.lr_scale,
                beta1: self.config.beta1,
                beta2: self.config.beta2,
                eps: self.config.eps,
                weight_decay: p.weight_decay,
                bc1_inv: 1.0,
                bc2_inv: 1.0,
                use_ctrl: 2,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let upd_res = match &p.opt {
                AdamState::Fp32 { m, v } => optim_ops.adamw_fp32_guarded_f32(
                    &mut batch,
                    p.param_f32.view(),
                    p.grad_f32.view(),
                    m.view(),
                    v.view(),
                    self.scratch.opt_ctrl_dev.view(),
                    &params,
                ),
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => optim_ops.adamw_q8_guarded_f32(
                    &mut batch,
                    p.param_f32.view(),
                    p.grad_f32.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    self.scratch.opt_ctrl_dev.view(),
                    &params,
                ),
            };
            if let Err(e) = upd_res {
                err = Some(e.into());
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        // Single global barrier before syncing updated FP32 master weights to BF16 & zeroing grads.
        batch.barrier()?;
        self.visit_params(|p, bf16_buf| {
            if err.is_some() || p.frozen {
                return;
            }
            if let Err(e) =
                ops.f32_to_bf16(&mut batch, p.param_f32.view(), bf16_buf.view(), p.count)
            {
                err = Some(e.into());
                return;
            }
            if let Err(e) = ops.zero_u32(&mut batch, p.grad_f32.view(), p.count) {
                err = Some(e.into());
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        batch.commit_and_wait()?;
        self.step += 1;
        Ok(self.step)
    }
}
