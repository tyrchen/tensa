//! Pluggable weight backend trait, format auto-detection, and shared side-weight loader
//! (`MlxAffineWeights`, `Nvfp4ModelOptWeights`, `Bf16Weights`) for `tensa-nemotron`
//! (`clade:RFC-160`).
#![forbid(unsafe_code)]

use std::{fmt, path::Path, sync::Arc};

use tensa_core::{Backend, DeviceBuffer, SafetensorsRepo};

use crate::{
    config::{
        AttnSlotIdx, LayerSlot, MambaSlotIdx, MlpSlotIdx, MoeSlotIdx, NemotronConfig,
        NemotronSchedule,
    },
    error::{NemotronError, Result},
    ops::NemotronOps,
    weights_bf16::Bf16Weights,
    weights_io::{load_bf16_buf, load_f32_buf},
    weights_mlx::MlxAffineWeights,
    weights_nvfp4::Nvfp4ModelOptWeights,
};

/// Detected on-disk checkpoint encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NemotronWeightFormat {
    /// MLX-Affine Q4/Q8 with 3D pre-stacked `switch_mlp.{fc1,fc2}` (`mlx-community`).
    MlxAffine {
        /// Bit width (`4` or `8`).
        bits: u32,
        /// Group size (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// NVIDIA ModelOpt NVFP4 (`weight` + `weight_scale` + `weight_scale_2`) with BF16 attention.
    Nvfp4ModelOpt,
    /// Official uncompressed BF16 (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`).
    Bf16,
}

/// Identifies a non-expert dense linear projection inside a `NemotronH` layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NemotronLinearTag {
    /// Mamba-2 fused input projection `[in_proj_dim, D]`.
    MambaIn(MambaSlotIdx),
    /// Mamba-2 output projection `[D, d_inner]`.
    MambaOut(MambaSlotIdx),
    /// Attention query projection `[H_q * head_dim, D]`.
    AttnQ(AttnSlotIdx),
    /// Attention key projection `[H_kv * head_dim, D]`.
    AttnK(AttnSlotIdx),
    /// Attention value projection `[H_kv * head_dim, D]`.
    AttnV(AttnSlotIdx),
    /// Attention output projection `[D, H_q * head_dim]`.
    AttnO(AttnSlotIdx),
    /// Shared expert `up_proj` `[I_shared, D]`.
    MoeSharedUp(MoeSlotIdx),
    /// Shared expert `down_proj` `[D, I_shared]`.
    MoeSharedDown(MoeSlotIdx),
    /// Dense MLP `up_proj` `[I, D]`.
    MlpUp(MlpSlotIdx),
    /// Dense MLP `down_proj` `[D, I]`.
    MlpDown(MlpSlotIdx),
}

/// Non-quantized per-layer side weights shared identically across all weight backends.
#[derive(Debug)]
pub struct NemotronSideWeights<B: Backend> {
    /// Per-layer pre-norm gammas `[num_hidden_layers]` (each `[D]` BF16).
    pub layer_norms: Vec<B::Buffer>,
    /// Final RMSNorm weight `[D]` BF16 (`backbone.norm_f.weight`).
    pub norm_f: B::Buffer,
    /// Per-Mamba-slot side parameters (`conv1d`, `A_log`, `dt_bias`, `D`, `norm.weight`).
    pub mamba: Vec<MambaSideWeights<B>>,
    /// Per-MoE-slot router parameters (`gate.weight` BF16, `gate.e_score_correction_bias` F32).
    pub moe_routers: Vec<MoeRouterSideWeights<B>>,
}

/// Non-quantized Mamba-2 side weights for one Mamba slot.
#[derive(Debug)]
pub struct MambaSideWeights<B: Backend> {
    /// Depthwise Conv1d weight `[conv_dim, conv_k]` BF16.
    pub conv_w: B::Buffer,
    /// Optional Conv1d bias `[conv_dim]` BF16.
    pub conv_b: Option<B::Buffer>,
    /// Log decay `A_log` `[H]` F32.
    pub a_log: B::Buffer,
    /// Time-step bias `dt_bias` `[H]` F32.
    pub dt_bias: B::Buffer,
    /// Skip connection `D` `[H]` F32.
    pub d_skip: B::Buffer,
    /// `MambaRMSNormGated` weight `[d_inner]` F32.
    pub gated_norm_w: B::Buffer,
}

/// Non-quantized MoE router weights for one MoE slot.
#[derive(Debug)]
pub struct MoeRouterSideWeights<B: Backend> {
    /// Router linear weight `[E, D]` BF16.
    pub gate_w_bf16: B::Buffer,
    /// Auxiliary-loss-free score correction bias `[E]` F32.
    pub e_score_correction_bias: Option<B::Buffer>,
}

/// Pluggable weight backend decoupling `NemotronEngine` execution from on-disk quantization.
pub trait NemotronWeightBackend<B: Backend>: Send + Sync + fmt::Debug {
    /// Active weight format tag.
    fn format(&self) -> NemotronWeightFormat;

    /// Embedding lookup (`token_ids_u32 -> out_bf16 [T, D]`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    fn embed_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        token_ids: B::View<'_>,
        out_bf16: B::View<'_>,
        seq_len: usize,
    ) -> Result<()>;

    /// Non-expert dense linear projection (`x_bf16 [m, K] -> out_bf16 [m, N]`).
    ///
    /// # Errors
    ///
    /// Propagates invalid tag or GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn linear_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        tag: NemotronLinearTag,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()>;

    /// Non-expert dense linear projection with optional pre-quantized W4A4 activation scratch.
    ///
    /// Defaults to [`Self::linear_bf16`] for non-NVFP4 weight backends.
    ///
    /// # Errors
    ///
    /// Propagates invalid tag or GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn linear_preq_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        tag: NemotronLinearTag,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        _preq_buf: Option<B::View<'_>>,
        m: usize,
    ) -> Result<()> {
        self.linear_bf16(enc, ops, tag, x_bf16, out_bf16, m)
    }

    /// Returns static calibrated `input_scale` when `tag` is backed by ModelOpt NVFP4 weights,
    /// enabling fused activation quantization epilogues (e.g. `MambaRMSNormGated -> NVFP4`).
    fn nvfp4_input_scale(&self, _tag: NemotronLinearTag) -> Option<f32> {
        None
    }

    /// Dense linear projection with optional already-quantized FP4 activations (`preq_ready`) and
    /// optional fused `ReLU²` epilogue (`apply_relu2`). Returns `Ok(true)` if `ReLU²` was fused
    /// into the epilogue, or `Ok(false)` if the caller must apply `relu2_bf16` separately.
    ///
    /// # Errors
    ///
    /// Propagates invalid tag or GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn linear_preq_opt_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        tag: NemotronLinearTag,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        preq_buf: Option<B::View<'_>>,
        _preq_ready: bool,
        _apply_relu2: bool,
        m: usize,
    ) -> Result<bool> {
        self.linear_preq_bf16(enc, ops, tag, x_bf16, out_bf16, preq_buf, m)?;
        Ok(false)
    }

    /// Routed 2-matrix ReLU² MoE forward (`x_bf16 [T, D] -> out_f32 [T, D]`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_routed_f32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        num_tokens: usize,
    ) -> Result<()>;

    /// Routed 2-matrix ReLU² MoE forward with optional pre-quantized W4A4 activation scratch.
    ///
    /// Defaults to [`Self::moe_routed_f32`] for non-NVFP4 weight backends.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_routed_w4a4_preq_f32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        _preq_buf: Option<B::View<'_>>,
        num_tokens: usize,
    ) -> Result<()> {
        self.moe_routed_f32(
            enc,
            ops,
            slot,
            x_bf16,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            num_tokens,
        )
    }

    /// Routed 2-matrix ReLU² MoE forward accepting an optional already-quantized input buffer
    /// `x_preq_ready` so the Up pass skips redundant `nvfp4_quant_rows_bf16`.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_routed_w4a4_preq_a_f32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        preq_buf: Option<B::View<'_>>,
        _x_preq_ready: Option<B::View<'_>>,
        num_tokens: usize,
    ) -> Result<()> {
        self.moe_routed_w4a4_preq_f32(
            enc,
            ops,
            slot,
            x_bf16,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            preq_buf,
            num_tokens,
        )
    }

    /// Returns `true` when this backend supports fused SM120a W4A4 `SharedUp(ReLU² -> NVFP4)`
    /// followed by `SharedDown(NVFP4 -> BF16)` on disjoint pre-quantized scratch buffers,
    /// eliminating `relu2_bf16`, `nvfp4_quant_rows_bf16`, and the intermediate BF16 round-trip.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn try_shared_mlp_fused_fp4(
        &self,
        _enc: &mut B::Batch,
        _ops: &NemotronOps<B>,
        _slot: MoeSlotIdx,
        _x_preq_buf: B::View<'_>,
        _sh_preq_buf: B::View<'_>,
        _sh_out_bf16: B::View<'_>,
        _num_tokens: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Returns `true` when this backend supports split small-batch (`1 <= T <= 4`) routed up/down
    /// dispatch so `relu2(shared_inter)` overlaps with `routed_up` and `shared_down` overlaps with
    /// `routed_down`.
    fn supports_split_moe_small(&self) -> bool {
        false
    }

    /// Split small-batch (`1 <= T <= 4`) routed up+ReLU² stage (`x_bf16 [T, D] -> inter_bf16 [T*K,
    /// I]`).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::UnsupportedFeature`] unless overridden.
    #[allow(clippy::too_many_arguments)]
    fn moe_routed_up_small_bf16(
        &self,
        _enc: &mut B::Batch,
        _ops: &NemotronOps<B>,
        _slot: MoeSlotIdx,
        _x_bf16: B::View<'_>,
        _topk_idx_u32: B::View<'_>,
        _inter_bf16: B::View<'_>,
        _num_tokens: usize,
    ) -> Result<()> {
        Err(NemotronError::UnsupportedFeature(
            "split small-batch routed MoE up not supported by this weight backend".to_owned(),
        ))
    }

    /// Split small-batch (`1 <= T <= 4`) routed down+combine stage (`inter_bf16 [T*K, I] -> out_f32
    /// [T, D]`).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::UnsupportedFeature`] unless overridden.
    #[allow(clippy::too_many_arguments)]
    fn moe_routed_down_small_f32(
        &self,
        _enc: &mut B::Batch,
        _ops: &NemotronOps<B>,
        _slot: MoeSlotIdx,
        _inter_bf16: B::View<'_>,
        _topk_idx_u32: B::View<'_>,
        _topk_w_f32: B::View<'_>,
        _out_f32: B::View<'_>,
        _num_tokens: usize,
    ) -> Result<()> {
        Err(NemotronError::UnsupportedFeature(
            "split small-batch routed MoE down not supported by this weight backend".to_owned(),
        ))
    }

    /// Optional fused post-MoE `routed_down + shared_down + residual_add` updating `hidden_bf16`
    /// in place without intermediate `out_f32` / `shared_out_bf16` materialization.
    /// Returns `Ok(true)` when encoded, or `Ok(false)` to use the standard unfused path.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn try_moe_down_shared_add_bf16(
        &self,
        _enc: &mut B::Batch,
        _ops: &NemotronOps<B>,
        _slot: MoeSlotIdx,
        _inter_bf16: B::View<'_>,
        _topk_idx_u32: B::View<'_>,
        _topk_w_f32: B::View<'_>,
        _shared_inter_bf16: B::View<'_>,
        _hidden_bf16: B::View<'_>,
        _num_tokens: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Final LM head projection (`x_bf16 [m, D] -> logits_bf16 [m, vocab_size]`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    fn lm_head_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        logits_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()>;

    /// Optional fused single-token LM-head matvec + GPU argmax (`x_bf16 [1, D] -> out_idx_u32[0]`).
    ///
    /// Returns `Ok(true)` if encoded on GPU, or `Ok(false)` to fall back to [`Self::lm_head_bf16`].
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    fn lm_head_argmax_u32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        partial_vals_f32: B::View<'_>,
        partial_idxs_u32: B::View<'_>,
        out_idx_u32: B::View<'_>,
    ) -> Result<bool>;

    /// Shared non-quantized side buffers.
    fn side_weights(&self) -> &NemotronSideWeights<B>;

    /// Total GPU-resident bytes held by this weight backend.
    fn resident_bytes(&self) -> u64;
}

/// Auto-detects checkpoint encoding and loads weights from `dir` via `tensa-core::SafetensorsRepo`
/// (`clade:RFC-159` validated paths).
///
/// # Errors
///
/// Returns weight/config/backend errors if required tensors are missing or malformed.
pub fn load_nemotron_weights<B: Backend>(
    dev: &B,
    dir: &Path,
    cfg: &NemotronConfig,
) -> Result<Arc<dyn NemotronWeightBackend<B>>> {
    let repo = SafetensorsRepo::open(dir)?;
    let _load_reservation = repo.preflight_memory_check(dev, 0, "nemotron")?;
    let schedule = cfg.schedule();
    let format = detect_weight_format(&repo, cfg, &schedule)?;
    let side = load_side_weights(dev, &repo, cfg, &schedule)?;
    match format {
        NemotronWeightFormat::MlxAffine { bits, group_size } => Ok(Arc::new(
            MlxAffineWeights::load(dev, &repo, cfg, &schedule, side, bits, group_size)?,
        )),
        NemotronWeightFormat::Nvfp4ModelOpt => Ok(Arc::new(Nvfp4ModelOptWeights::load(
            dev, &repo, cfg, &schedule, side,
        )?)),
        NemotronWeightFormat::Bf16 => Ok(Arc::new(Bf16Weights::load(
            dev, &repo, cfg, &schedule, side,
        )?)),
    }
}

/// Inspects `config.json` quantization metadata and safetensors tensor keys to identify the exact
/// checkpoint encoding without reading tensor payloads.
///
/// # Errors
///
/// Returns [`NemotronError::Unsupported`] when an unsupported quantization bit width or group size
/// is declared.
pub fn detect_weight_format(
    repo: &SafetensorsRepo,
    cfg: &NemotronConfig,
    schedule: &NemotronSchedule,
) -> Result<NemotronWeightFormat> {
    detect_weight_format_with(cfg, schedule, |name| repo.contains(name))
}

/// Lightweight control-plane weight-format detector for `dir` that avoids opening `.safetensors`
/// shard files during on-demand registration.
///
/// - When `cfg.mlx_quant` is declared in `config.json`, returns immediately with **zero**
///   safetensors I/O.
/// - Otherwise probes tensor names via [`SafetensorsRepo::probe_tensor_names`] (reading only
///   `model.safetensors.index.json` for sharded checkpoints).
///
/// # Errors
///
/// Returns [`NemotronError`] if quantization settings are unsupported or checkpoint headers cannot
/// be probed.
pub fn detect_weight_format_from_dir(
    dir: &std::path::Path,
    cfg: &NemotronConfig,
    schedule: &NemotronSchedule,
) -> Result<NemotronWeightFormat> {
    if let Some(q) = cfg.mlx_quant.as_ref() {
        let bits = q.bits;
        let group_size = q.group_size;
        if !matches!(bits, 4 | 8) || !matches!(group_size, 32 | 64 | 128) {
            return Err(NemotronError::UnsupportedFeature(format!(
                "unsupported MLX affine quantization bits={bits}, group_size={group_size}"
            )));
        }
        return Ok(NemotronWeightFormat::MlxAffine { bits, group_size });
    }
    let names: std::collections::HashSet<String> = SafetensorsRepo::probe_tensor_names(dir)?
        .into_iter()
        .collect();
    detect_weight_format_with(cfg, schedule, |name| names.contains(name))
}

fn detect_weight_format_with(
    cfg: &NemotronConfig,
    schedule: &NemotronSchedule,
    mut contains: impl FnMut(&str) -> bool,
) -> Result<NemotronWeightFormat> {
    if let Some(q) = cfg.mlx_quant.as_ref() {
        let bits = q.bits;
        let group_size = q.group_size;
        if !matches!(bits, 4 | 8) || !matches!(group_size, 32 | 64 | 128) {
            return Err(NemotronError::UnsupportedFeature(format!(
                "unsupported MLX affine quantization bits={bits}, group_size={group_size}"
            )));
        }
        return Ok(NemotronWeightFormat::MlxAffine { bits, group_size });
    }

    for slot in &schedule.slots {
        if let LayerSlot::Moe { global, .. } = *slot {
            let sw = format!("backbone.layers.{}.mixer.switch_mlp.fc1.scales", global.0);
            if contains(&sw) {
                return Ok(NemotronWeightFormat::MlxAffine {
                    bits: 4,
                    group_size: 64,
                });
            }
            let nv = format!(
                "backbone.layers.{}.mixer.experts.0.up_proj.weight_scale_2",
                global.0
            );
            if contains(&nv) {
                return Ok(NemotronWeightFormat::Nvfp4ModelOpt);
            }
        }
        if let LayerSlot::Mamba { global, .. } = *slot {
            let nv = format!("backbone.layers.{}.mixer.in_proj.weight_scale_2", global.0);
            if contains(&nv) {
                return Ok(NemotronWeightFormat::Nvfp4ModelOpt);
            }
            let mlx = format!("backbone.layers.{}.mixer.in_proj.scales", global.0);
            if contains(&mlx) {
                return Ok(NemotronWeightFormat::MlxAffine {
                    bits: 4,
                    group_size: 64,
                });
            }
        }
    }

    Ok(NemotronWeightFormat::Bf16)
}

pub(crate) fn side_weights_bytes<B: Backend>(side: &NemotronSideWeights<B>) -> u64 {
    let mut total = side.norm_f.len_bytes() as u64;
    for b in &side.layer_norms {
        total += b.len_bytes() as u64;
    }
    for m in &side.mamba {
        total += (m.conv_w.len_bytes()
            + m.conv_b.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + m.a_log.len_bytes()
            + m.dt_bias.len_bytes()
            + m.d_skip.len_bytes()
            + m.gated_norm_w.len_bytes()) as u64;
    }
    for r in &side.moe_routers {
        total += (r.gate_w_bf16.len_bytes()
            + r.e_score_correction_bias
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)) as u64;
    }
    total
}

fn load_side_weights<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    cfg: &NemotronConfig,
    schedule: &NemotronSchedule,
) -> Result<NemotronSideWeights<B>> {
    let d = cfg.hidden_size;
    let mut layer_norms = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let name = format!("backbone.layers.{l}.norm.weight");
        layer_norms.push(load_bf16_buf(dev, repo, &name, d)?);
    }
    let norm_f = load_bf16_buf(dev, repo, "backbone.norm_f.weight", d)?;

    let mut mamba = Vec::with_capacity(schedule.num_mamba);
    let mut moe_routers = Vec::with_capacity(schedule.num_moe);

    for slot in &schedule.slots {
        match *slot {
            LayerSlot::Mamba { global, .. } => {
                let pfx = format!("backbone.layers.{}.mixer", global.0);
                let conv_dim = cfg.mamba_conv_dim();
                let conv_k = cfg.conv_kernel;
                let h = cfg.mamba_num_heads;
                let d_inner = cfg.mamba_d_inner();
                let conv_w = load_bf16_buf(
                    dev,
                    repo,
                    &format!("{pfx}.conv1d.weight"),
                    conv_dim * conv_k,
                )?;
                let conv_b = if cfg.use_conv_bias {
                    Some(load_bf16_buf(
                        dev,
                        repo,
                        &format!("{pfx}.conv1d.bias"),
                        conv_dim,
                    )?)
                } else {
                    None
                };
                let a_log = load_f32_buf(dev, repo, &format!("{pfx}.A_log"), h)?;
                let dt_bias = load_f32_buf(dev, repo, &format!("{pfx}.dt_bias"), h)?;
                let d_skip = load_f32_buf(dev, repo, &format!("{pfx}.D"), h)?;
                let gated_norm_w = load_f32_buf(dev, repo, &format!("{pfx}.norm.weight"), d_inner)?;
                mamba.push(MambaSideWeights {
                    conv_w,
                    conv_b,
                    a_log,
                    dt_bias,
                    d_skip,
                    gated_norm_w,
                });
            }
            LayerSlot::Moe { global, .. } => {
                let pfx = format!("backbone.layers.{}.mixer.gate", global.0);
                let e = cfg.n_routed_experts;
                let gate_w_bf16 = load_bf16_buf(dev, repo, &format!("{pfx}.weight"), e * d)?;
                let bias_name = format!("{pfx}.e_score_correction_bias");
                let e_score_correction_bias = if repo.contains(&bias_name) {
                    Some(load_f32_buf(dev, repo, &bias_name, e)?)
                } else {
                    None
                };
                moe_routers.push(MoeRouterSideWeights {
                    gate_w_bf16,
                    e_score_correction_bias,
                });
            }
            LayerSlot::Attention { .. } | LayerSlot::Mlp { .. } => {}
        }
    }

    Ok(NemotronSideWeights {
        layer_norms,
        norm_f,
        mamba,
        moe_routers,
    })
}
