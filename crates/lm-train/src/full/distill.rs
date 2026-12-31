//! 1 MiB Chunked Online & Offline Top-K KL Distillation and Anchor Self-KL on
//! [`CausalFullTrainer`] (`clade:DES-545` §2.3 #2, §4.1, D3; `clade:PLAN-125` PR-4.1).
//!
//! Never materializes `[S, V]` logits on either student or teacher: peak logits scratch stays
//! fixed at `CceScratch + DistillScratch` (`~1.05 MiB`) even at `V = 151,936+`.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    CCE_IGNORE_INDEX, CceParams, CceScratch, ChunkedKlParams, DistillScratch, ReadoutLossMode,
    SharedDistillOps, TrainBackend,
};

use super::CausalFullTrainer;
use crate::{
    composable::{SubspaceWeightTable, VocabIndexMap},
    data::CausalExample,
    decoder::{LayerAttnMode, encode_decoder_layer_forward},
    error::{LmTrainError, Result},
    lora::{PackedSeq, RopeCache, validate_causal_example},
    model::CausalLmModel,
};

/// Configuration for 1 MiB chunked Top-K KL distillation (with optional SFT and Self-KL anchor).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ChunkedDistillConfig {
    /// Sparse Top-K entries extracted per token from the teacher (`1..=128`).
    pub top_k: usize,
    /// Softmax distillation temperature `T > 0`.
    pub temperature: f32,
    /// Optional logit softcapping (`<= 0.0` disables).
    pub softcap: f32,
    /// Weight on the Top-K KL distillation loss (`alpha`, default `1.0`).
    pub kl_weight: f32,
    /// Optional weight on ground-truth SFT cross-entropy loss (`1 - alpha`, default `0.0`).
    pub sft_weight: f32,
    /// Apply Hinton `T^2` loss scaling (and `T` logit gradient scaling).
    pub scale_by_t2: bool,
    /// Renormalize extracted Top-K teacher probabilities to sum to `1.0`.
    pub renormalize_teacher_topk: bool,
    /// Optional Self-KL anchor weight against a frozen reference snapshot (`0.0` disables).
    pub anchor_self_kl_weight: f32,
    /// Softmax temperature for Anchor Self-KL (default `1.0`).
    pub anchor_temperature: f32,
    /// Target constant for self-normalized partition-function regularizer (Andreas & Klein 2015):
    /// `log_z_weight * mean((logsumexp(logits) - log_z_target)^2)` over valid supervised tokens.
    pub log_z_target: f32,
    /// Weight on the `log Z` anchor regularizer (`0.0` disables).
    pub log_z_weight: f32,
}

impl Default for ChunkedDistillConfig {
    fn default() -> Self {
        Self {
            top_k: 64,
            temperature: 2.0,
            softcap: 0.0,
            kl_weight: 1.0,
            sft_weight: 0.0,
            scale_by_t2: true,
            renormalize_teacher_topk: true,
            anchor_self_kl_weight: 0.0,
            anchor_temperature: 1.0,
            log_z_target: 0.0,
            log_z_weight: 0.0,
        }
    }
}

impl ChunkedDistillConfig {
    /// Validates distillation hyperparameters.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid ranges.
    pub fn validate(&self) -> Result<()> {
        if self.top_k == 0 || self.top_k > tensa_ops::DISTILL_MAX_TOP_K {
            return Err(LmTrainError::Config(format!(
                "distill top_k={} out of supported range 1..={}",
                self.top_k,
                tensa_ops::DISTILL_MAX_TOP_K
            )));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "distill temperature must be finite > 0, got {}",
                self.temperature
            )));
        }
        if !self.softcap.is_finite() {
            return Err(LmTrainError::Config(format!(
                "distill softcap must be finite, got {}",
                self.softcap
            )));
        }
        if !self.anchor_temperature.is_finite() || self.anchor_temperature <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "distill anchor_temperature must be finite > 0, got {}",
                self.anchor_temperature
            )));
        }
        if !self.kl_weight.is_finite() || self.kl_weight < 0.0 {
            return Err(LmTrainError::Config(format!(
                "distill kl_weight must be finite >= 0, got {}",
                self.kl_weight
            )));
        }
        if !self.sft_weight.is_finite() || self.sft_weight < 0.0 {
            return Err(LmTrainError::Config(format!(
                "distill sft_weight must be finite >= 0, got {}",
                self.sft_weight
            )));
        }
        if !self.anchor_self_kl_weight.is_finite() || self.anchor_self_kl_weight < 0.0 {
            return Err(LmTrainError::Config(format!(
                "distill anchor_self_kl_weight must be finite >= 0, got {}",
                self.anchor_self_kl_weight
            )));
        }
        if !self.log_z_target.is_finite() {
            return Err(LmTrainError::Config(format!(
                "distill log_z_target must be finite, got {}",
                self.log_z_target
            )));
        }
        if !self.log_z_weight.is_finite() || self.log_z_weight < 0.0 {
            return Err(LmTrainError::Config(format!(
                "distill log_z_weight must be finite >= 0, got {}",
                self.log_z_weight
            )));
        }
        Ok(())
    }
}

/// Telemetry returned by one 1 MiB chunked distillation forward+backward micro-batch.
#[derive(Debug, Clone, Copy, Default)]
pub struct DistillStepStats {
    /// Weighted Top-K KL distillation loss summed over supervised tokens.
    pub kl_loss: f64,
    /// Optional weighted SFT cross-entropy loss (`0.0` when `sft_weight == 0`).
    pub sft_loss: f64,
    /// Optional weighted Anchor Self-KL loss (`0.0` when `anchor_self_kl_weight == 0`).
    pub anchor_kl_loss: f64,
    /// Optional weighted self-normalized `log Z` anchor loss (`0.0` when `log_z_weight == 0`).
    pub log_z_loss: f64,
    /// Combined scalar loss (`kl_loss + sft_loss + anchor_kl_loss + log_z_loss`).
    pub total_loss: f64,
    /// Total supervised tokens in this packed batch.
    pub supervised_tokens: usize,
}

/// Extracted device-resident sparse Top-K teacher targets (`[S, K]`) produced using only 1 MiB
/// of logits scratch.
#[derive(Debug)]
pub struct DeviceTeacherTopK<B: Backend> {
    /// Student-vocab token IDs (`u32 [S, K]`, `u32::MAX` for unmapped/masked slots).
    pub topk_ids: B::Buffer,
    /// Teacher softmax probabilities (`f32 [S, K]`).
    pub topk_probs: B::Buffer,
    /// Total sequence tokens `S`.
    pub seq_len: usize,
    /// Top-K width `K`.
    pub top_k: usize,
}

/// Lightweight, reusable forward-only ping-pong scratchpad for a frozen teacher
/// [`CausalLmModel`] (`clade:DES-545` §2.3 #2, D3).
///
/// Allocates ONLY 2 ping-pong `[max_s, D]` buffers + single-layer forward intermediates + 1 MiB
/// `CceScratch`/`DistillScratch` (zero `L`-layer activation checkpoints and zero backward gradient
/// buffers — `~40x` smaller than `FullTrainScratch` on 14B teachers!).
pub struct TeacherForwardScratch<B: Backend> {
    pub(crate) cap_s: usize,
    pub(crate) ping: B::Buffer,
    pub(crate) pong: B::Buffer,
    pub(crate) final_hidden: B::Buffer,
    x_norm: B::Buffer,
    q_raw: B::Buffer,
    q_normed: B::Buffer,
    q_rot: B::Buffer,
    k_raw: B::Buffer,
    k_normed: B::Buffer,
    k_rot: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    lse: B::Buffer,
    o_out: B::Buffer,
    h_mid: B::Buffer,
    mlp_norm: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    mlp_act: B::Buffer,
    down_out: B::Buffer,
    post_ffn_tmp: B::Buffer,
    pub(crate) rope: RopeCache<B>,
    pub(crate) cce_scratch: CceScratch<B>,
    distill_scratch: DistillScratch<B>,
}

impl<B: Backend> std::fmt::Debug for TeacherForwardScratch<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TeacherForwardScratch")
            .field("cap_s", &self.cap_s)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> TeacherForwardScratch<B> {
    /// Allocates a forward-only teacher scratchpad sized for up to `max_s` packed tokens.
    ///
    /// # Errors
    /// Propagates device allocation errors.
    pub fn allocate(dev: &B, cfg: &crate::config::CausalLmConfig, max_s: usize) -> Result<Self> {
        let cap = max_s.max(1);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let alloc_bf16 = |elems: usize| dev.alloc_buffer((elems * 2).max(16), Placement::Device);
        let alloc_f32 = |elems: usize| dev.alloc_buffer((elems * 4).max(16), Placement::Device);
        let cce_scratch = CceScratch::with_adaptive_budget(dev)?;
        let distill_scratch = DistillScratch::for_cce(dev, &cce_scratch)?;

        Ok(Self {
            cap_s: cap,
            ping: alloc_bf16(cap * d)?,
            pong: alloc_bf16(cap * d)?,
            final_hidden: alloc_bf16(cap * d)?,
            x_norm: alloc_bf16(cap * d)?,
            q_raw: alloc_bf16(cap * q_dim)?,
            q_normed: alloc_bf16(cap * q_dim)?,
            q_rot: alloc_bf16(cap * q_dim)?,
            k_raw: alloc_bf16(cap * kv_dim)?,
            k_normed: alloc_bf16(cap * kv_dim)?,
            k_rot: alloc_bf16(cap * kv_dim)?,
            v: alloc_bf16(cap * kv_dim)?,
            attn_out: alloc_bf16(cap * q_dim)?,
            lse: alloc_f32(cap * cfg.num_attention_heads)?,
            o_out: alloc_bf16(cap * d)?,
            h_mid: alloc_bf16(cap * d)?,
            mlp_norm: alloc_bf16(cap * d)?,
            gate: alloc_bf16(cap * inter)?,
            up: alloc_bf16(cap * inter)?,
            mlp_act: alloc_bf16(cap * inter)?,
            down_out: alloc_bf16(cap * d)?,
            post_ffn_tmp: alloc_bf16(cap * d)?,
            rope: RopeCache::build(dev, cfg, cap.max(16))?,
            cce_scratch,
            distill_scratch,
        })
    }

    /// Grows capacity lazily if `needed_s > cap_s`.
    ///
    /// # Errors
    /// Propagates device allocation errors.
    pub fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &crate::config::CausalLmConfig,
        needed_s: usize,
        max_seq_len: usize,
    ) -> Result<()> {
        if needed_s > self.cap_s {
            *self = Self::allocate(dev, cfg, needed_s.next_power_of_two())?;
        }
        self.rope.ensure_capacity(dev, cfg, max_seq_len)?;
        Ok(())
    }

    pub(crate) fn as_decoder_bufs(&self) -> crate::decoder::DecoderLayerBuffers<'_, B> {
        crate::decoder::DecoderLayerBuffers {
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
            post_ffn_tmp: &self.post_ffn_tmp,
            dequant_w_scratch: None,
        }
    }
}

/// Runs a frozen teacher [`CausalLmModel`] forward pass using a reusable forward-only
/// [`TeacherForwardScratch`] (ping-pong buffers + 1 MiB `CceScratch`/`DistillScratch`, zero
/// backward buffers and zero `[S, V_teacher]` logits materialization).
///
/// # Errors
/// Propagates validation, allocation, or GPU execution errors.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn extract_teacher_topk_with_scratch_1mib<B: TrainBackend>(
    teacher: &CausalLmModel<B>,
    distill_ops: &SharedDistillOps<B>,
    scratch: &mut TeacherForwardScratch<B>,
    examples: &[&CausalExample],
    top_k: usize,
    temperature: f32,
    softcap: f32,
    renormalize_topk: bool,
    vocab_map: Option<&VocabIndexMap>,
) -> Result<DeviceTeacherTopK<B>> {
    if examples.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "extract_teacher_topk_with_scratch_1mib requires at least one example".to_owned(),
        ));
    }
    let mut total_s = 0_usize;
    let mut max_seq_len = 0_usize;
    let mut segs = Vec::with_capacity(examples.len());
    for &ex in examples {
        validate_causal_example(ex)?;
        let len = ex.seq_len();
        segs.push(PackedSeq {
            offset: total_s,
            len,
        });
        total_s += len;
        max_seq_len = max_seq_len.max(len);
    }

    let dev = teacher.dev.as_ref();
    let cfg = &teacher.config;
    let d = cfg.hidden_size;
    scratch.ensure_capacity(dev, cfg, total_s, max_seq_len)?;

    let map_buf_opt = if let Some(vm) = vocab_map {
        vm.validate()?;
        let t2s = vm.to_teacher_to_student_u32();
        Some((dev.device_buffer_from_slice(&t2s)?, t2s.len()))
    } else {
        None
    };

    let mut ids_i32 = Vec::with_capacity(total_s);
    let mut pos_ids = Vec::with_capacity(total_s);
    for &ex in examples {
        if let Some(vm) = vocab_map {
            ids_i32.extend(ex.input_ids.iter().map(|&id| {
                let mapped = vm
                    .student_to_teacher
                    .get(id as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0);
                let clamped = if cfg.vocab_size > 0 {
                    (mapped as usize).min(cfg.vocab_size - 1)
                } else {
                    0
                };
                clamped as i32
            }));
        } else {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
        }
        pos_ids.extend(0..ex.seq_len() as u32);
    }
    let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
    let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;

    let topk_probs = dev.alloc_zeroed_buffer((total_s * top_k * 4).max(16), Placement::Device)?;
    let topk_ids = dev.alloc_zeroed_buffer((total_s * top_k * 4).max(16), Placement::Device)?;

    let mut batch = dev.begin_batch()?;
    teacher.ops.embed_lookup_bf16(
        &mut batch,
        ids_buf.view(),
        teacher.embed_tokens.view(),
        scratch.ping.view(),
        total_s,
        d,
        cfg.vocab_size,
        cfg.embed_scale(),
    )?;
    batch.barrier()?;

    let bufs = scratch.as_decoder_bufs();
    for l in 0..cfg.num_hidden_layers {
        let (h_in, h_out) = if l.is_multiple_of(2) {
            (scratch.ping.view(), scratch.pong.view())
        } else {
            (scratch.pong.view(), scratch.ping.view())
        };
        encode_decoder_layer_forward(
            teacher,
            &teacher.layers[l],
            &scratch.rope,
            &bufs,
            None,
            LayerAttnMode::Packed { segs: &segs },
            &mut batch,
            h_in,
            Some(h_out),
            pos_buf.view(),
            total_s,
        )?;
    }
    let pre_final = if cfg.num_hidden_layers.is_multiple_of(2) {
        scratch.ping.view()
    } else {
        scratch.pong.view()
    };
    teacher.ops.rmsnorm_bf16(
        &mut batch,
        pre_final,
        teacher.final_norm.view(),
        scratch.final_hidden.view(),
        total_s,
        d,
        cfg.rms_norm_eps,
    )?;
    batch.barrier()?;

    let map_arg = map_buf_opt.as_ref().map(|(b, len)| (b, *len));
    distill_ops.chunked_teacher_topk_bf16(
        &teacher.ops,
        &mut batch,
        &scratch.final_hidden,
        teacher.lm_head_weight(),
        &topk_probs,
        &topk_ids,
        map_arg,
        &scratch.cce_scratch,
        &scratch.distill_scratch,
        total_s,
        cfg.vocab_size,
        d,
        top_k,
        temperature,
        softcap,
        renormalize_topk,
    )?;
    batch.commit_and_wait()?;

    Ok(DeviceTeacherTopK {
        topk_ids,
        topk_probs,
        seq_len: total_s,
        top_k,
    })
}

/// Convenience one-shot wrapper around [`extract_teacher_topk_with_scratch_1mib`].
///
/// For multi-step distillation loops, prefer allocating [`TeacherForwardScratch`] once and
/// calling [`extract_teacher_topk_with_scratch_1mib`] to avoid per-step buffer churn.
///
/// # Errors
/// Propagates validation, allocation, or GPU execution errors.
#[allow(clippy::too_many_arguments)]
pub fn extract_teacher_topk_from_model_1mib<B: TrainBackend>(
    teacher: &CausalLmModel<B>,
    distill_ops: &SharedDistillOps<B>,
    examples: &[&CausalExample],
    top_k: usize,
    temperature: f32,
    softcap: f32,
    renormalize_topk: bool,
    vocab_map: Option<&VocabIndexMap>,
) -> Result<DeviceTeacherTopK<B>> {
    let total_s: usize = examples.iter().map(|e| e.seq_len()).sum();
    let mut scratch =
        TeacherForwardScratch::allocate(teacher.dev.as_ref(), &teacher.config, total_s.max(1))?;
    extract_teacher_topk_with_scratch_1mib(
        teacher,
        distill_ops,
        &mut scratch,
        examples,
        top_k,
        temperature,
        softcap,
        renormalize_topk,
        vocab_map,
    )
}

impl<B: TrainBackend> CausalFullTrainer<B> {
    /// Lazily loads [`SharedDistillOps`] for 1 MiB chunked Top-K KL distillation.
    ///
    /// # Errors
    /// Propagates shader library compilation errors.
    pub fn ensure_distill_ops(&mut self) -> Result<()> {
        if self.distill_ops.is_none() {
            self.distill_ops = Some(self.model.dev.load_distill_ops()?);
        }
        Ok(())
    }

    /// Extracts sparse `[S, K]` Top-K teacher probabilities + remapped student IDs from `teacher`
    /// using a reusable forward-only [`TeacherForwardScratch`] and this trainer's lazily loaded
    /// [`SharedDistillOps`].
    ///
    /// # Errors
    /// Propagates validation, allocation, or GPU execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_teacher_topk_with_scratch_1mib(
        &mut self,
        teacher: &CausalLmModel<B>,
        scratch: &mut TeacherForwardScratch<B>,
        examples: &[&CausalExample],
        top_k: usize,
        temperature: f32,
        softcap: f32,
        renormalize_topk: bool,
        vocab_map: Option<&VocabIndexMap>,
    ) -> Result<DeviceTeacherTopK<B>> {
        self.ensure_distill_ops()?;
        let distill_ops = self
            .distill_ops
            .as_ref()
            .ok_or_else(|| LmTrainError::Config("distill_ops not initialized".to_owned()))?;
        extract_teacher_topk_with_scratch_1mib(
            teacher,
            distill_ops,
            scratch,
            examples,
            top_k,
            temperature,
            softcap,
            renormalize_topk,
            vocab_map,
        )
    }

    /// Extracts sparse `[S, K]` Top-K teacher probabilities + remapped student IDs from `teacher`
    /// using this trainer's lazily loaded [`SharedDistillOps`] and 1 MiB scratchpad.
    ///
    /// # Errors
    /// Propagates validation, allocation, or GPU execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_teacher_topk_1mib(
        &mut self,
        teacher: &CausalLmModel<B>,
        examples: &[&CausalExample],
        top_k: usize,
        temperature: f32,
        softcap: f32,
        renormalize_topk: bool,
        vocab_map: Option<&VocabIndexMap>,
    ) -> Result<DeviceTeacherTopK<B>> {
        self.ensure_distill_ops()?;
        let distill_ops = self
            .distill_ops
            .as_ref()
            .ok_or_else(|| LmTrainError::Config("distill_ops not initialized".to_owned()))?;
        extract_teacher_topk_from_model_1mib(
            teacher,
            distill_ops,
            examples,
            top_k,
            temperature,
            softcap,
            renormalize_topk,
            vocab_map,
        )
    }

    /// Runs a 1 MiB chunked Top-K KL distillation forward + backward micro-batch (with optional
    /// SFT CE loss and optional Anchor Self-KL against a frozen reference [`DeviceTeacherTopK`])
    /// while never materializing `[S, V]` logits.
    ///
    /// # Errors
    /// Propagates validation or GPU execution errors.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    pub fn forward_backward_distill_batch(
        &mut self,
        examples: &[&CausalExample],
        teacher: &DeviceTeacherTopK<B>,
        anchor_ref: Option<&DeviceTeacherTopK<B>>,
        subspace_table: Option<&SubspaceWeightTable>,
        cfg_d: &ChunkedDistillConfig,
        loss_scale: f32,
        readback_metrics: bool,
    ) -> Result<DistillStepStats> {
        cfg_d.validate()?;
        self.ensure_distill_ops()?;
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "forward_backward_distill_batch requires at least one example".to_owned(),
            ));
        }

        let mut total_s = 0_usize;
        let mut max_seq_len = 0_usize;
        let mut total_sup = 0_usize;
        let mut segs = Vec::with_capacity(examples.len());
        for &ex in examples {
            validate_causal_example(ex)?;
            let len = ex.seq_len();
            segs.push(PackedSeq {
                offset: total_s,
                len,
            });
            total_s += len;
            max_seq_len = max_seq_len.max(len);
            total_sup += ex
                .targets
                .iter()
                .filter(|&&t| t != CCE_IGNORE_INDEX)
                .count();
        }
        if teacher.seq_len != total_s || teacher.top_k != cfg_d.top_k {
            return Err(LmTrainError::InvalidInput(format!(
                "teacher Top-K shape [{}, {}] != expected [{total_s}, {}]",
                teacher.seq_len, teacher.top_k, cfg_d.top_k
            )));
        }

        self.ensure_step_capacity(max_seq_len, total_s)?;
        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let d = cfg.hidden_size;

        let mut ids_i32 = Vec::with_capacity(total_s);
        let mut pos_ids = Vec::with_capacity(total_s);
        let mut targets = Vec::with_capacity(total_s);
        let mut base_mask = Vec::with_capacity(total_s);
        let inv_sup = if total_sup > 0 {
            loss_scale / (total_sup as f32)
        } else {
            0.0
        };
        for &ex in examples {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
            pos_ids.extend(0..ex.seq_len() as u32);
            targets.extend_from_slice(&ex.targets);
            for &t in &ex.targets {
                base_mask.push(if t == CCE_IGNORE_INDEX { 0.0 } else { inv_sup });
            }
        }

        let kl_weights: Vec<f32> = base_mask.iter().map(|&w| w * cfg_d.kl_weight).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let kl_wt_buf = dev.device_buffer_from_slice(&kl_weights)?;
        let sub_buf_opt = if let Some(tbl) = subspace_table {
            let weights = tbl.materialize_weights(cfg.vocab_size)?;
            Some(dev.device_buffer_from_slice(&weights)?)
        } else {
            None
        };
        let kl_loss_buf = dev.alloc_zeroed_buffer((total_s * 4).max(16), Placement::Device)?;
        let sft_loss_buf = dev.alloc_zeroed_buffer((total_s * 4).max(16), Placement::Device)?;
        let anchor_loss_buf = dev.alloc_zeroed_buffer((total_s * 4).max(16), Placement::Device)?;

        let sft_weights: Vec<f32> = base_mask.iter().map(|&w| w * cfg_d.sft_weight).collect();
        let run_cce = cfg_d.sft_weight > 0.0 || cfg_d.log_z_weight > 0.0;
        let sft_bufs = if run_cce {
            Some((
                dev.device_buffer_from_slice(&targets)?,
                dev.device_buffer_from_slice(&sft_weights)?,
            ))
        } else {
            None
        };
        let anchor_wt_buf = if cfg_d.anchor_self_kl_weight > 0.0 && anchor_ref.is_some() {
            let aw: Vec<f32> = base_mask
                .iter()
                .map(|&w| w * cfg_d.anchor_self_kl_weight)
                .collect();
            Some(dev.device_buffer_from_slice(&aw)?)
        } else {
            None
        };

        let distill_ops = self
            .distill_ops
            .as_ref()
            .ok_or_else(|| LmTrainError::Config("distill_ops not initialized".to_owned()))?;

        let cu_host = crate::step_graph::build_padded_cu_seqlens(&segs, total_s);
        let cu_buf = dev.device_buffer_from_slice(&cu_host)?;
        let mut batch = dev.begin_batch()?;

        // 1. Student forward pass (saves layer activations per `CheckpointingMode`)
        self.encode_full_forward(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            cu_buf.view(),
            total_s,
            true,
        )?;

        let d_lm_head_opt: Option<&B::Buffer> = match (&self.lm_head, &self.embed) {
            (Some(head), _) if !head.frozen => Some(&head.grad_f32),
            (None, Some(emb)) if !emb.frozen => Some(&emb.grad_f32),
            _ => None,
        };

        // 2a. Optional 1 MiB SFT CCE + fused self-normalized `log Z` anchor (writes d_final first)
        let mut dh_written = false;
        let log_z_scale = inv_sup * cfg_d.log_z_weight;
        if let Some((ref tgt_buf, ref sft_wt_buf)) = sft_bufs {
            let cce_params = CceParams {
                seq_len: total_s,
                vocab: cfg.vocab_size,
                hidden_dim: d,
                mode: ReadoutLossMode::CrossEntropy,
                softcap: cfg_d.softcap,
                temperature: 1.0,
            };
            self.model.ops.chunked_ce_bwd_bf16_with_log_z(
                &mut batch,
                &self.scratch.final_hidden,
                self.model.lm_head_weight(),
                tgt_buf,
                sft_wt_buf,
                &self.scratch.d_final,
                d_lm_head_opt,
                &sft_loss_buf,
                &self.scratch.logprob_host,
                &self.cce_scratch,
                &cce_params,
                true,
                cfg_d.log_z_target,
                log_z_scale,
            )?;
            dh_written = true;
        }

        // 2b. Primary 1 MiB Chunked Top-K KL Distillation
        let run_kl = cfg_d.kl_weight > 0.0 || !dh_written;
        if run_kl {
            let kl_params = ChunkedKlParams {
                seq_len: total_s,
                vocab: cfg.vocab_size,
                hidden_dim: d,
                top_k: cfg_d.top_k,
                temperature: cfg_d.temperature,
                softcap: cfg_d.softcap,
                scale_by_t2: cfg_d.scale_by_t2,
                accumulate_d_hidden: dh_written,
            };
            distill_ops.chunked_topk_kl_bwd_bf16(
                &self.model.ops,
                &mut batch,
                &self.scratch.final_hidden,
                self.model.lm_head_weight(),
                &teacher.topk_ids,
                &teacher.topk_probs,
                &kl_wt_buf,
                sub_buf_opt.as_ref(),
                &self.scratch.d_final,
                d_lm_head_opt,
                &kl_loss_buf,
                &self.cce_scratch,
                &self.distill_scratch,
                &kl_params,
            )?;
            dh_written = true;
        }

        // 2c. Optional 1 MiB Anchor Self-KL against frozen reference snapshot
        if let (Some(aref), Some(aw_buf)) = (anchor_ref, &anchor_wt_buf) {
            if aref.seq_len != total_s {
                return Err(LmTrainError::InvalidInput(format!(
                    "anchor_ref seq_len {} != total_s {total_s}",
                    aref.seq_len
                )));
            }
            let anchor_params = ChunkedKlParams {
                seq_len: total_s,
                vocab: cfg.vocab_size,
                hidden_dim: d,
                top_k: aref.top_k,
                temperature: cfg_d.anchor_temperature,
                softcap: cfg_d.softcap,
                scale_by_t2: false,
                accumulate_d_hidden: dh_written,
            };
            distill_ops.chunked_topk_kl_bwd_bf16(
                &self.model.ops,
                &mut batch,
                &self.scratch.final_hidden,
                self.model.lm_head_weight(),
                &aref.topk_ids,
                &aref.topk_probs,
                aw_buf,
                None,
                &self.scratch.d_final,
                d_lm_head_opt,
                &anchor_loss_buf,
                &self.cce_scratch,
                &self.distill_scratch,
                &anchor_params,
            )?;
        }

        // 3. Final RMSNorm + all L decoder layers + embedding backward
        self.encode_post_readout_backward(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            cu_buf.view(),
            total_s,
        )?;
        batch.commit_and_wait()?;

        if !readback_metrics {
            return Ok(DistillStepStats {
                supervised_tokens: total_sup,
                ..DistillStepStats::default()
            });
        }

        let read_sum = |buf: &B::Buffer| -> Result<f64> {
            let mut raw = vec![0_u8; total_s * 4];
            self.model.dev.read_device_bytes_at(buf, 0, &mut raw)?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .sum())
        };
        let kl_loss = if run_kl { read_sum(&kl_loss_buf)? } else { 0.0 };
        let (sft_loss, log_z_loss) = if cfg_d.sft_weight > 0.0 && cfg_d.log_z_weight > 0.0 {
            let combined = read_sum(&sft_loss_buf)?;
            let logprobs = crate::lora::read_f32_host::<B>(&self.scratch.logprob_host, total_s)?;
            let ce: f64 = targets
                .iter()
                .zip(sft_weights.iter())
                .zip(logprobs.iter())
                .filter(|&((&t, _), _)| t != CCE_IGNORE_INDEX)
                .map(|((_, &w), &lp)| f64::from(w) * (-f64::from(lp)))
                .sum();
            (ce, (combined - ce).max(0.0))
        } else if cfg_d.sft_weight > 0.0 {
            (read_sum(&sft_loss_buf)?, 0.0)
        } else if cfg_d.log_z_weight > 0.0 {
            (0.0, read_sum(&sft_loss_buf)?)
        } else {
            (0.0, 0.0)
        };
        let anchor_kl_loss = if anchor_wt_buf.is_some() {
            read_sum(&anchor_loss_buf)?
        } else {
            0.0
        };
        Ok(DistillStepStats {
            kl_loss,
            sft_loss,
            anchor_kl_loss,
            log_z_loss,
            total_loss: kl_loss + sft_loss + anchor_kl_loss + log_z_loss,
            supervised_tokens: total_sup,
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
mod tests {
    use std::sync::Arc;

    use half::bf16;
    use tensa_cpu::CpuContext;

    use super::*;
    use crate::lora::SplitMix64;

    /// Finite-difference check of the fused 1 MiB chunked `LogZAnchor` loss & exact gradient
    /// `dL/dz_i = (2 * weight / n_valid) * (lse - target) * softmax(z)_i`, verified directly
    /// through `chunked_ce_bwd_bf16_with_log_z` (both standalone and combined with SFT CCE).
    #[test]
    fn test_should_match_finite_difference_gradient_for_chunked_log_z_anchor() {
        let dev = Arc::new(CpuContext::new());
        let ops = dev.load_train_ops().expect("load CPU train ops");

        let s = 4_usize;
        let v = 17_usize;
        let d = 8_usize;
        let targets: Vec<u32> = vec![CCE_IGNORE_INDEX, 3, 11, 5];
        let n_valid = targets.iter().filter(|&&t| t != CCE_IGNORE_INDEX).count();
        let target_c = 3.25_f32;
        let log_z_weight = 0.35_f32;
        let log_z_scale = log_z_weight / (n_valid as f32);

        let mut rng = SplitMix64::new(2026);
        let h_f32: Vec<f32> = (0..s * d)
            .map(|_| ((rng.next_f64() * 2.0 - 1.0) * 0.6) as f32)
            .collect();
        let w_f32: Vec<f32> = (0..v * d)
            .map(|_| ((rng.next_f64() * 2.0 - 1.0) * 0.6) as f32)
            .collect();
        let h_bf16: Vec<bf16> = h_f32.iter().map(|&x| bf16::from_f32(x)).collect();
        let w_bf16: Vec<bf16> = w_f32.iter().map(|&x| bf16::from_f32(x)).collect();
        let h_q: Vec<f64> = h_bf16.iter().map(|x| f64::from(x.to_f32())).collect();
        let w_q: Vec<f64> = w_bf16.iter().map(|x| f64::from(x.to_f32())).collect();

        // Check both pure LogZAnchor (`sft_weight = 0.0`) and fused SFT + LogZAnchor (`sft_weight =
        // 0.7`).
        for &sft_weight in &[0.0_f32, 0.7_f32] {
            let row_weights: Vec<f32> = targets
                .iter()
                .map(|&t| {
                    if t == CCE_IGNORE_INDEX {
                        0.0
                    } else {
                        sft_weight / (n_valid as f32)
                    }
                })
                .collect();

            // Exact FP64 analytical loss and gradients w.r.t. hidden `H` and lm_head `W`
            let eval_loss_f64 = |h_vals: &[f64], w_vals: &[f64]| -> f64 {
                let mut total = 0.0_f64;
                for r in 0..s {
                    if targets[r] == CCE_IGNORE_INDEX {
                        continue;
                    }
                    let mut logits = vec![0.0_f64; v];
                    let mut max_z = f64::NEG_INFINITY;
                    for j in 0..v {
                        let mut acc = 0.0_f64;
                        for k in 0..d {
                            acc += h_vals[r * d + k] * w_vals[j * d + k];
                        }
                        logits[j] = acc;
                        max_z = max_z.max(acc);
                    }
                    let sum_exp: f64 = logits.iter().map(|&z| (z - max_z).exp()).sum();
                    let lse = max_z + sum_exp.ln();
                    let tgt = targets[r] as usize;
                    let ce = f64::from(row_weights[r]) * (lse - logits[tgt]);
                    let lz = f64::from(log_z_scale) * (lse - f64::from(target_c)).powi(2);
                    total += ce + lz;
                }
                total
            };

            let h_buf = dev.device_buffer_from_slice(&h_bf16).expect("h_buf");
            let w_buf = dev.device_buffer_from_slice(&w_bf16).expect("w_buf");
            let tgt_buf = dev.device_buffer_from_slice(&targets).expect("tgt_buf");
            let wt_buf = dev.device_buffer_from_slice(&row_weights).expect("wt_buf");
            let dh_buf = dev
                .alloc_zeroed_buffer(s * d * 2, Placement::Device)
                .expect("dh_buf");
            let dw_buf = dev
                .alloc_zeroed_buffer(v * d * 4, Placement::Device)
                .expect("dw_buf");
            let loss_buf = dev
                .alloc_zeroed_buffer(s * 4, Placement::Host)
                .expect("loss_buf");
            let lp_buf = dev
                .alloc_zeroed_buffer(s * 4, Placement::Host)
                .expect("lp_buf");
            let scratch = CceScratch::allocate(dev.as_ref(), 2, 5).expect("scratch");
            let params = CceParams {
                seq_len: s,
                vocab: v,
                hidden_dim: d,
                mode: ReadoutLossMode::CrossEntropy,
                softcap: 0.0,
                temperature: 1.0,
            };

            let mut batch = dev.begin_batch().expect("batch");
            ops.chunked_ce_bwd_bf16_with_log_z(
                &mut batch,
                &h_buf,
                &w_buf,
                &tgt_buf,
                &wt_buf,
                &dh_buf,
                Some(&dw_buf),
                &loss_buf,
                &lp_buf,
                &scratch,
                &params,
                true,
                target_c,
                log_z_scale,
            )
            .expect("chunked_ce_bwd_bf16_with_log_z");
            batch.commit_and_wait().expect("commit");

            let losses = crate::lora::read_f32_host::<CpuContext>(&loss_buf, s).expect("losses");
            let got_loss: f64 = losses.iter().map(|&x| f64::from(x)).sum();
            let ref_loss = eval_loss_f64(&h_q, &w_q);
            assert!(
                (got_loss - ref_loss).abs() < 2e-2,
                "sft_w={sft_weight}: loss mismatch got={got_loss} ref={ref_loss}"
            );

            let mut dh_bytes = vec![0_u8; s * d * 2];
            dev.read_device_bytes_at(&dh_buf, 0, &mut dh_bytes)
                .expect("read dh");
            let dh_got: Vec<f64> = dh_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f64::from(bf16::from_le_bytes(b).to_f32()))
                .collect();

            let mut dw_bytes = vec![0_u8; v * d * 4];
            dev.read_device_bytes_at(&dw_buf, 0, &mut dw_bytes)
                .expect("read dw");
            let dw_got: Vec<f64> = dw_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f64::from(f32::from_le_bytes(b)))
                .collect();

            // Central finite-difference check on every element of `H` and `W`
            let eps = 1e-4_f64;
            let mut max_h_err = 0.0_f64;
            for idx in 0..s * d {
                let mut hp = h_q.clone();
                let mut hm = h_q.clone();
                hp[idx] += eps;
                hm[idx] -= eps;
                let fd = (eval_loss_f64(&hp, &w_q) - eval_loss_f64(&hm, &w_q)) / (2.0 * eps);
                max_h_err = max_h_err.max((dh_got[idx] - fd).abs());
            }
            assert!(
                max_h_err < 1.5e-2,
                "sft_w={sft_weight}: dH finite-diff max_err={max_h_err}"
            );

            let mut max_w_err = 0.0_f64;
            for idx in 0..v * d {
                let mut wp = w_q.clone();
                let mut wm = w_q.clone();
                wp[idx] += eps;
                wm[idx] -= eps;
                let fd = (eval_loss_f64(&h_q, &wp) - eval_loss_f64(&h_q, &wm)) / (2.0 * eps);
                max_w_err = max_w_err.max((dw_got[idx] - fd).abs());
            }
            assert!(
                max_w_err < 1.5e-2,
                "sft_w={sft_weight}: dW finite-diff max_err={max_w_err}"
            );
        }
    }
}
