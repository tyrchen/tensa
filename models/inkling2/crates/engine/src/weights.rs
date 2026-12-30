//! Pluggable weight backend trait and official mixed-precision (`NVFP4` + `MXFP8` + `BF16` +
//! `FP32`) safetensors loader for `tensa-inkling2` (`clade:DES-525` §4.2, `clade:RES-289`).

use std::{fmt, path::Path};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_ops::{NvfpMoeParams, SharedNvfpOps};

use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    kernels::{InkEmbedNormParams, InkLinearParams, Inkling2Kernels},
    schedule::PhysLayerIdx,
    weights_io::{
        load_bf16_shaped, load_f32_shaped, load_layer_experts, load_message_queries,
        load_rel_proj_transposed_bf16,
    },
};

/// Identifies a shared non-expert linear projection inside a physical decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LinearTag {
    /// Query projection (`[H * D_h, D]`).
    AttnQ,
    /// Key projection (`[H_kv * D_h, D]`).
    AttnK,
    /// Value projection (`[H_kv * D_h, D]`).
    AttnV,
    /// Output projection (`[D, H * D_h]`).
    AttnO,
    /// Sigmoid output gate projection (`[H * D_h, D]`).
    AttnGate,
    /// Relative bias query projection (`[H * d_rel, D]`).
    AttnRel,
    /// Per-token attention sink projection (`[H, D]`).
    AttnSink,
    /// Dynamic K short-conv tap projection on Full layers (`[H_kv * K, D]`).
    DynKConvProj,
    /// Dynamic V short-conv tap projection on Full layers (`[H_kv * K, D]`).
    DynVConvProj,
    /// MoE router gate projection (`[E, D]`).
    MoeRouter,
    /// Cross-pass MessageGate bottleneck down projection (`ctrl in 0..4`, `[rank, 2 * D]`).
    MsgDown(u8),
    /// Cross-pass MessageGate forget projection (`ctrl in 0..4`, `[D, rank]`).
    MsgForget(u8),
    /// Cross-pass MessageGate gain projection (`ctrl in 0..4`, `[D, rank]`).
    MsgGain(u8),
}

/// Pluggable weight backend decoupling the `inkling2_loop` execution graph from on-disk encoding
/// (`OfficialMixedWeights` today; future `RequantizedWeights` or published `FV51` later).
pub trait Inkling2WeightBackend<B: Backend>: Send + Sync + fmt::Debug {
    /// Normed token embedding lookup (`token_ids_u32 -> [T, D] BF16`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    fn embed_norm_bf16(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        token_ids: B::View<'_>,
        out_bf16: B::View<'_>,
        num_tokens: usize,
        eps: f32,
    ) -> Result<()>;

    /// Executes a shared layer linear projection (`[M, K] -> [M, N]`).
    ///
    /// # Errors
    ///
    /// Propagates invalid tag or GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    fn linear_proj(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        tag: LinearTag,
        phys: PhysLayerIdx,
        x: B::View<'_>,
        out: B::View<'_>,
        m: usize,
        x_is_f32: bool,
        out_is_f32: bool,
    ) -> Result<()>;

    /// Executes the sparse MoE block (`gate_up + SiTU-GLU` followed by `down + combine`) into
    /// `out_f32` (`[T, D] FP32`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch or validation errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_forward_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        phys: PhysLayerIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        num_tokens: usize,
    ) -> Result<()>;

    /// Executes final unembedding projection (`[M, D] BF16 -> [M, vocab_size] FP32`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    fn lm_head_f32(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        x_bf16: B::View<'_>,
        logits_f32: B::View<'_>,
        m: usize,
    ) -> Result<()>;

    /// Optional fast BF16 unembedding projection (`[M, D] BF16 -> [M, vocab_size] BF16`) enabling
    /// Metal 4 NAX / CUDA Tensor Core acceleration for multi-token verification (`M >= 5`).
    ///
    /// Returns `Ok(true)` if encoded, or `Ok(false)` to fall back to [`Self::lm_head_f32`].
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    fn lm_head_bf16(
        &self,
        _enc: &mut B::Batch,
        _kernels: &Inkling2Kernels<B>,
        _x_bf16: B::View<'_>,
        _logits_bf16: B::View<'_>,
        _m: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional read-only view of the BF16 unembedding matrix (`[eff_vocab, D]`) for load-time
    /// MTP Markov-head weight folding (`unembed @ hidden_out`).
    fn unembed_view(&self) -> Option<B::View<'_>> {
        None
    }

    /// Non-quantized per-layer side buffers (norms, SConv weights, AttnRes queries, RelBias bank).
    fn side_weights(&self) -> &Inkling2SideWeights<B>;

    /// Total GPU-resident bytes held by this weight backend.
    fn resident_bytes(&self) -> u64;
}

/// Per-layer non-quantized attention input norms (`SWA`: 1 norm; `Full`: 3 independent norms).
#[derive(Debug)]
#[non_exhaustive]
pub enum LayerAttnNorms<B: Backend> {
    /// Sliding-window layer shared pre-attention norm (`[D] BF16`).
    Sliding {
        /// Shared `attn_norm` (`[D] BF16`).
        norm: B::Buffer,
    },
    /// Full-attention layer independent Q/K/V pre-attention norms (`[D] BF16` each).
    Full {
        /// Query input norm (`[D] BF16`).
        q_norm: B::Buffer,
        /// Key input norm (`[D] BF16`).
        k_norm: B::Buffer,
        /// Value input norm (`[D] BF16`).
        v_norm: B::Buffer,
    },
}

/// Per-layer K/V SConv weights (`Static` for SWA; `Dynamic` for Full).
#[derive(Debug)]
#[non_exhaustive]
pub enum LayerKvSConv<B: Backend> {
    /// Static depthwise Conv1d weights (`[H_kv * D_h, K] BF16`).
    Static {
        /// Key SConv weight.
        k_weight: B::Buffer,
        /// Value SConv weight.
        v_weight: B::Buffer,
    },
    /// Dynamic input-dependent SConv static tap matrices (`[K, H_kv * D_h] BF16`).
    /// Linear projections (`DynKConvProj` / `DynVConvProj`) live in [`Inkling2WeightBackend`].
    Dynamic {
        /// Key static taps `[K, C]`.
        k_static: B::Buffer,
        /// Value static taps `[K, C]`.
        v_static: B::Buffer,
    },
}

/// Non-quantized side parameters for one physical layer (always FP32/BF16).
#[derive(Debug)]
#[non_exhaustive]
pub struct LayerSideWeights<B: Backend> {
    /// Pre-attention RMSNorm(s).
    pub attn_norms: LayerAttnNorms<B>,
    /// Attention residual input query (`None` for layer 0; `[1, D]` SWA or `[3, D]` Full, FP32).
    pub attn_res_query: Option<B::Buffer>,
    /// MLP residual input query (`[D]` FP32).
    pub mlp_res_query: B::Buffer,
    /// Post-attention RMSNorm (`[D]` BF16).
    pub mlp_norm: B::Buffer,
    /// Q L2-clip learned scale (`[H, D_h]` BF16).
    pub q_clip_scale: B::Buffer,
    /// Rel L2-clip learned scale (`[H, d_rel]` BF16).
    pub rel_clip_scale: B::Buffer,
    /// Pre-transposed relative position bias bank (`[rel_extent, d_rel]` BF16, `clade:RES-291`).
    pub rel_logits_proj_t: B::Buffer,
    /// Key/Value short convolution weights.
    pub kv_sconv: LayerKvSConv<B>,
    /// Post-attention static SConv (`[D, K]` BF16).
    pub attn_post_sconv: B::Buffer,
    /// Post-MLP static SConv (`[D, K]` BF16).
    pub mlp_post_sconv: B::Buffer,
    /// Optional FP32 MoE router score correction bias (`[E]`).
    pub moe_router_bias: Option<B::Buffer>,
}

/// Global + per-layer non-quantized side weights shared across weight backend formats.
#[derive(Debug)]
#[non_exhaustive]
pub struct Inkling2SideWeights<B: Backend> {
    /// Final `AttnRes` output query (`[D]` FP32).
    pub output_res_query: B::Buffer,
    /// Final RMSNorm weight (`[D]` BF16).
    pub final_norm: B::Buffer,
    /// Cross-pass message queries per core layer (`[core_len]` buffers, each `[4, D]` FP32).
    pub message_queries: Vec<B::Buffer>,
    /// Per-physical-layer side weights (`len == num_hidden_layers`).
    pub layers: Vec<LayerSideWeights<B>>,
}

/// Expert weight storage per layer (automatically selected from checkpoint dtypes).
#[derive(Debug)]
pub(crate) enum ExpertWeights<B: Backend> {
    Nvfp4 {
        w13: B::Buffer,
        ws13: B::Buffer,
        amax13: B::Buffer,
        denom13: f32,
        w2: B::Buffer,
        ws2: B::Buffer,
        amax2: B::Buffer,
        denom2: f32,
    },
    Mxfp8 {
        w13: B::Buffer,
        ws13: B::Buffer,
        w2: B::Buffer,
        ws2: B::Buffer,
    },
}

/// Per-layer non-expert linear weights shared across [`OfficialMixedWeights`] and
/// [`crate::requant::RequantizedWeights`].
#[derive(Debug)]
pub(crate) struct DenseLayerWeights<B: Backend> {
    pub(crate) wq: B::Buffer,
    pub(crate) wk: B::Buffer,
    pub(crate) wv: B::Buffer,
    pub(crate) wo: B::Buffer,
    pub(crate) wgate: B::Buffer,
    pub(crate) wrel: B::Buffer,
    pub(crate) wsink: B::Buffer,
    pub(crate) dyn_k_proj: Option<B::Buffer>,
    pub(crate) dyn_v_proj: Option<B::Buffer>,
    pub(crate) moe_router: B::Buffer,
    /// `[4]` controllers (`attn/q, k, v, mlp`) on core loop layers.
    pub(crate) msg_down: Option<[B::Buffer; 4]>,
    pub(crate) msg_forget: Option<[B::Buffer; 4]>,
    pub(crate) msg_gain: Option<[B::Buffer; 4]>,
}

/// Shared non-expert dense backbone & side weights reusable by any [`Inkling2WeightBackend`].
#[derive(Debug)]
pub(crate) struct SharedDenseWeights<B: Backend> {
    pub(crate) cfg: Inkling2TextConfig,
    pub(crate) embed: B::Buffer,
    pub(crate) embed_norm: B::Buffer,
    pub(crate) unembed: B::Buffer,
    pub(crate) layers: Vec<DenseLayerWeights<B>>,
    pub(crate) side: Inkling2SideWeights<B>,
    pub(crate) resident_bytes: u64,
}

impl<B: Backend> SharedDenseWeights<B> {
    pub(crate) fn load_from_repo(
        dev: &B,
        repo: &SafetensorsRepo,
        cfg: &Inkling2TextConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let mut total_bytes = 0u64;
        let mut extra_bytes = 0u64;
        let mut track = |buf: B::Buffer| -> B::Buffer {
            total_bytes = total_bytes.saturating_add(buf.len_bytes() as u64);
            buf
        };

        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let rel_dim = cfg.num_attention_heads * cfg.d_rel;
        let kconv = cfg.sconv_kernel_size;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let ne = cfg.n_routed_experts;
        let grank = cfg.loop_config.gate_rank;

        let embed = track(load_bf16_shaped(
            dev,
            repo,
            &["model.llm.embed.weight", "model.embed_tokens.weight"],
            &[&[cfg.vocab_size, d]],
        )?);
        let embed_norm = track(load_bf16_shaped(
            dev,
            repo,
            &[
                "model.llm.embed_norm.weight",
                "model.embed_tokens.embed_norm.weight",
            ],
            &[&[d]],
        )?);
        let unembed = track(load_bf16_shaped(
            dev,
            repo,
            &["model.llm.unembed.weight", "lm_head.weight"],
            &[&[cfg.vocab_size, d]],
        )?);
        let final_norm = track(load_bf16_shaped(
            dev,
            repo,
            &["model.llm.norm.weight", "model.norm.weight"],
            &[&[d]],
        )?);
        let output_res_query = track(load_f32_shaped(
            dev,
            repo,
            &["model.llm.attn_res.output_query", "model.final_input.query"],
            &[&[d], &[1, d]],
        )?);

        let (message_queries, mq_bytes) = load_message_queries(dev, repo, cfg)?;
        extra_bytes = extra_bytes.saturating_add(mq_bytes);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut side_layers = Vec::with_capacity(cfg.num_hidden_layers);

        // Official `thinkingmachines/Inkling-2-Mini` stores 23 `attn_queries` indexed `0..=22`
        // for physical layers `1..=23` (physical layer 0 has no pre-attention AttnRes query),
        // while synthetic fixtures may use 1-based `1..=num_hidden_layers-1`. Auto-detect via
        // presence of index 0 and absence of index `num_hidden_layers - 1`.
        let attn_queries_zero_based = repo.meta("model.llm.attn_res.attn_queries.0").is_some()
            && repo
                .meta(&format!(
                    "model.llm.attn_res.attn_queries.{}",
                    cfg.num_hidden_layers - 1
                ))
                .is_none();

        for i in 0..cfg.num_hidden_layers {
            let is_swa = cfg.is_swa_layer(i);
            let p_raw = format!("model.llm.layers.{i}");
            let p_hf = format!("model.layers.{i}");

            let wq = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.wq_du.weight"),
                    &format!("{p_hf}.self_attn.q_proj.linear.weight"),
                ],
                &[&[q_dim, d]],
            )?);
            let wk = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.wk_dv.weight"),
                    &format!("{p_hf}.self_attn.k_proj.linear.weight"),
                ],
                &[&[kv_dim, d]],
            )?);
            let wv = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.wv_dv.weight"),
                    &format!("{p_hf}.self_attn.v_proj.linear.weight"),
                ],
                &[&[kv_dim, d]],
            )?);
            let wo = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.wo_ud.weight"),
                    &format!("{p_hf}.self_attn.o_proj.linear.weight"),
                ],
                &[&[d, q_dim]],
            )?);
            let wgate = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.gate_attn.weight"),
                    &format!("{p_hf}.self_attn.o_proj.gate_proj.weight"),
                ],
                &[&[q_dim, d]],
            )?);
            let wrel = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.wr_du.weight"),
                    &format!("{p_hf}.self_attn.relative_position_bias.linear.weight"),
                ],
                &[&[rel_dim, d]],
            )?);
            let wsink = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.attn_sink_proj.weight"),
                    &format!("{p_hf}.self_attn.sink_proj.weight"),
                ],
                &[&[nh, d]],
            )?);

            let (attn_norms, kv_sconv, dyn_k_proj, dyn_v_proj) = if is_swa {
                let norm = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.attn_norm.weight"),
                        &format!("{p_hf}.input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?);
                let k_w = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.attn.k_sconv.weight"),
                        &format!("{p_hf}.self_attn.k_proj.sconv.conv1d.weight"),
                    ],
                    &[&[kv_dim, 1, kconv], &[kv_dim, kconv]],
                )?);
                let v_w = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.attn.v_sconv.weight"),
                        &format!("{p_hf}.self_attn.v_proj.sconv.conv1d.weight"),
                    ],
                    &[&[kv_dim, 1, kconv], &[kv_dim, kconv]],
                )?);
                (
                    LayerAttnNorms::Sliding { norm },
                    LayerKvSConv::Static {
                        k_weight: k_w,
                        v_weight: v_w,
                    },
                    None,
                    None,
                )
            } else {
                let q_norm = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.q_input_norm.weight"),
                        &format!("{p_hf}.q_input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?);
                let k_norm = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.k_input_norm.weight"),
                        &format!("{p_hf}.k_input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?);
                let v_norm = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.v_input_norm.weight"),
                        &format!("{p_hf}.v_input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?);
                let k_static = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.attn.k_sconv.static_w"),
                        &format!("{p_hf}.self_attn.k_proj.sconv.static_weight"),
                    ],
                    &[&[kconv, kv_dim]],
                )?);
                let v_static = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.attn.v_sconv.static_w"),
                        &format!("{p_hf}.self_attn.v_proj.sconv.static_weight"),
                    ],
                    &[&[kconv, kv_dim]],
                )?);
                let dk_proj = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.attn.k_sconv.weight_proj"),
                        &format!("{p_hf}.self_attn.k_proj.sconv.weight_proj.weight"),
                    ],
                    &[&[nkv * kconv, d]],
                )?);
                let dv_proj = track(load_bf16_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.attn.v_sconv.weight_proj"),
                        &format!("{p_hf}.self_attn.v_proj.sconv.weight_proj.weight"),
                    ],
                    &[&[nkv * kconv, d]],
                )?);
                (
                    LayerAttnNorms::Full {
                        q_norm,
                        k_norm,
                        v_norm,
                    },
                    LayerKvSConv::Dynamic { k_static, v_static },
                    Some(dk_proj),
                    Some(dv_proj),
                )
            };

            let attn_res_query = if i > 0 {
                let allowed: &[&[usize]] = if is_swa { &[&[d], &[1, d]] } else { &[&[3, d]] };
                let q_idx = if attn_queries_zero_based { i - 1 } else { i };
                Some(track(load_f32_shaped(
                    dev,
                    repo,
                    &[
                        &format!("model.llm.attn_res.attn_queries.{q_idx}"),
                        &format!("{p_hf}.attention_input.query"),
                    ],
                    allowed,
                )?))
            } else {
                None
            };
            let mlp_res_query = track(load_f32_shaped(
                dev,
                repo,
                &[
                    &format!("model.llm.attn_res.mlp_queries.{i}"),
                    &format!("{p_hf}.mlp_input.query"),
                ],
                &[&[d], &[1, d]],
            )?);
            let mlp_norm = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.mlp_norm.weight"),
                    &format!("{p_hf}.post_attention_layernorm.weight"),
                ],
                &[&[d]],
            )?);
            let q_clip_scale = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.q_l2_clip.scale"),
                    &format!("{p_hf}.self_attn.q_proj.norm.scale"),
                ],
                &[&[nh, cfg.head_dim], &[q_dim]],
            )?);
            let rel_clip_scale = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.rel_l2_clip.scale"),
                    &format!("{p_hf}.self_attn.relative_position_bias.norm.scale"),
                ],
                &[&[nh, cfg.d_rel], &[rel_dim]],
            )?);
            // Transpose [d_rel, src_extent] -> [layer_rel_extent, d_rel] BF16 on load
            // (clade:RES-291)
            let rel_logits_proj_t = track(load_rel_proj_transposed_bf16(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn.rel_logits_proj.proj"),
                    &format!("{p_hf}.self_attn.relative_position_bias.proj"),
                ],
                cfg.d_rel,
                cfg.layer_rel_extent(i),
                cfg.rel_extent,
            )?);
            let attn_post_sconv = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.attn_sconv.weight"),
                    &format!("{p_hf}.post_attention_convolution.conv1d.weight"),
                ],
                &[&[d, 1, kconv], &[d, kconv]],
            )?);
            let mlp_post_sconv = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.mlp_sconv.weight"),
                    &format!("{p_hf}.post_mlp_convolution.conv1d.weight"),
                ],
                &[&[d, 1, kconv], &[d, kconv]],
            )?);
            let moe_router = track(load_bf16_shaped(
                dev,
                repo,
                &[
                    &format!("{p_raw}.mlp.gate.weight"),
                    &format!("{p_hf}.mlp.gate.weight"),
                ],
                &[&[ne, d]],
            )?);
            let moe_router_bias = if cfg.use_gate_bias {
                Some(track(load_f32_shaped(
                    dev,
                    repo,
                    &[
                        &format!("{p_raw}.mlp.gate.bias"),
                        &format!("{p_hf}.mlp.gate.e_score_correction_bias"),
                    ],
                    &[&[ne]],
                )?))
            } else {
                None
            };

            let (msg_down, msg_forget, msg_gain) = if (cfg.loop_config.core_start
                ..cfg.loop_config.core_end)
                .contains(&i)
            {
                let controllers = [
                    ("attn", "q_message_gate"),
                    ("k", "k_message_gate"),
                    ("v", "v_message_gate"),
                    ("mlp", "mlp_message_gate"),
                ];
                let mut downs = Vec::with_capacity(4);
                let mut forgets = Vec::with_capacity(4);
                let mut gains = Vec::with_capacity(4);
                for (raw_c, hf_c) in controllers {
                    downs.push(track(load_bf16_shaped(
                        dev,
                        repo,
                        &[
                            &format!("{p_raw}.controllers.{raw_c}.down_weight"),
                            &format!("{p_hf}.{hf_c}.down_proj.weight"),
                        ],
                        &[&[grank, 2 * d]],
                    )?));
                    forgets.push(track(load_bf16_shaped(
                        dev,
                        repo,
                        &[
                            &format!("{p_raw}.controllers.{raw_c}.forget_weight"),
                            &format!("{p_hf}.{hf_c}.forget_gate_proj.weight"),
                        ],
                        &[&[d, grank]],
                    )?));
                    gains.push(track(load_bf16_shaped(
                        dev,
                        repo,
                        &[
                            &format!("{p_raw}.controllers.{raw_c}.gain_weight"),
                            &format!("{p_hf}.{hf_c}.message_gate_proj.weight"),
                        ],
                        &[&[d, grank]],
                    )?));
                }
                let d_arr: [B::Buffer; 4] = downs.try_into().map_err(|_| {
                    Inkling2Error::InvalidArgs("expected 4 controller down weights".to_owned())
                })?;
                let f_arr: [B::Buffer; 4] = forgets.try_into().map_err(|_| {
                    Inkling2Error::InvalidArgs("expected 4 controller forget weights".to_owned())
                })?;
                let g_arr: [B::Buffer; 4] = gains.try_into().map_err(|_| {
                    Inkling2Error::InvalidArgs("expected 4 controller gain weights".to_owned())
                })?;
                (Some(d_arr), Some(f_arr), Some(g_arr))
            } else {
                (None, None, None)
            };

            layers.push(DenseLayerWeights {
                wq,
                wk,
                wv,
                wo,
                wgate,
                wrel,
                wsink,
                dyn_k_proj,
                dyn_v_proj,
                moe_router,
                msg_down,
                msg_forget,
                msg_gain,
            });
            side_layers.push(LayerSideWeights {
                attn_norms,
                attn_res_query,
                mlp_res_query,
                mlp_norm,
                q_clip_scale,
                rel_clip_scale,
                rel_logits_proj_t,
                kv_sconv,
                attn_post_sconv,
                mlp_post_sconv,
                moe_router_bias,
            });
        }

        let resident_bytes = total_bytes.saturating_add(extra_bytes);
        Ok(Self {
            cfg: cfg.clone(),
            embed,
            embed_norm,
            unembed,
            layers,
            side: Inkling2SideWeights {
                output_res_query,
                final_norm,
                message_queries,
                layers: side_layers,
            },
            resident_bytes,
        })
    }

    pub(crate) fn embed_norm_bf16(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        token_ids: B::View<'_>,
        out_bf16: B::View<'_>,
        num_tokens: usize,
        eps: f32,
    ) -> Result<()> {
        kernels.embed_norm_bf16(
            enc,
            token_ids,
            self.embed.view(),
            self.embed_norm.view(),
            out_bf16,
            InkEmbedNormParams {
                num_tokens: num_tokens as u32,
                hidden_dim: self.cfg.hidden_size as u32,
                vocab_size: self.cfg.vocab_size as u32,
                eps,
            },
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_proj(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        tag: LinearTag,
        phys: PhysLayerIdx,
        x: B::View<'_>,
        out: B::View<'_>,
        m: usize,
        x_is_f32: bool,
        out_is_f32: bool,
    ) -> Result<()> {
        let layer = self.layers.get(phys.as_usize()).ok_or_else(|| {
            Inkling2Error::InvalidArgs(format!("physical layer {:?} out of range", phys))
        })?;
        let d = self.cfg.hidden_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let (w_buf, n, k) = match tag {
            LinearTag::AttnQ => (&layer.wq, q_dim, d),
            LinearTag::AttnK => (&layer.wk, kv_dim, d),
            LinearTag::AttnV => (&layer.wv, kv_dim, d),
            LinearTag::AttnO => (&layer.wo, d, q_dim),
            LinearTag::AttnGate => (&layer.wgate, q_dim, d),
            LinearTag::AttnRel => (
                &layer.wrel,
                self.cfg.num_attention_heads * self.cfg.d_rel,
                d,
            ),
            LinearTag::AttnSink => (&layer.wsink, self.cfg.num_attention_heads, d),
            LinearTag::DynKConvProj => (
                layer.dyn_k_proj.as_ref().ok_or_else(|| {
                    Inkling2Error::InvalidArgs(format!("layer {:?} has no dyn_k_proj", phys))
                })?,
                self.cfg.num_key_value_heads * self.cfg.sconv_kernel_size,
                d,
            ),
            LinearTag::DynVConvProj => (
                layer.dyn_v_proj.as_ref().ok_or_else(|| {
                    Inkling2Error::InvalidArgs(format!("layer {:?} has no dyn_v_proj", phys))
                })?,
                self.cfg.num_key_value_heads * self.cfg.sconv_kernel_size,
                d,
            ),
            LinearTag::MoeRouter => (&layer.moe_router, self.cfg.n_routed_experts, d),
            LinearTag::MsgDown(c) => (
                layer
                    .msg_down
                    .as_ref()
                    .and_then(|arr| arr.get(c as usize))
                    .ok_or_else(|| {
                        Inkling2Error::InvalidArgs(format!(
                            "layer {:?} missing msg_down({c})",
                            phys
                        ))
                    })?,
                self.cfg.loop_config.gate_rank,
                2 * d,
            ),
            LinearTag::MsgForget(c) => (
                layer
                    .msg_forget
                    .as_ref()
                    .and_then(|arr| arr.get(c as usize))
                    .ok_or_else(|| {
                        Inkling2Error::InvalidArgs(format!(
                            "layer {:?} missing msg_forget({c})",
                            phys
                        ))
                    })?,
                d,
                self.cfg.loop_config.gate_rank,
            ),
            LinearTag::MsgGain(c) => (
                layer
                    .msg_gain
                    .as_ref()
                    .and_then(|arr| arr.get(c as usize))
                    .ok_or_else(|| {
                        Inkling2Error::InvalidArgs(format!(
                            "layer {:?} missing msg_gain({c})",
                            phys
                        ))
                    })?,
                d,
                self.cfg.loop_config.gate_rank,
            ),
        };
        let params = InkLinearParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            pad: 0,
        };
        if x_is_f32 {
            kernels.f32_bf16w_linear_f32(enc, x, w_buf.view(), out, params)?;
        } else if out_is_f32 {
            kernels.bf16_linear_f32(enc, x, w_buf.view(), out, params)?;
        } else {
            kernels.bf16_linear_bf16(enc, x, w_buf.view(), out, params)?;
        }
        Ok(())
    }

    pub(crate) fn lm_head_f32(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        x_bf16: B::View<'_>,
        logits_f32: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        kernels.bf16_linear_f32(
            enc,
            x_bf16,
            self.unembed.view(),
            logits_f32,
            InkLinearParams {
                m: m as u32,
                n: self.cfg.effective_vocab_size() as u32,
                k: self.cfg.hidden_size as u32,
                pad: 0,
            },
        )?;
        Ok(())
    }

    pub(crate) fn lm_head_bf16(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        x_bf16: B::View<'_>,
        logits_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        kernels.bf16_linear_bf16(
            enc,
            x_bf16,
            self.unembed.view(),
            logits_bf16,
            InkLinearParams {
                m: m as u32,
                n: self.cfg.effective_vocab_size() as u32,
                k: self.cfg.hidden_size as u32,
                pad: 0,
            },
        )?;
        Ok(())
    }

    pub(crate) fn unembed_view(&self) -> B::View<'_> {
        self.unembed.view()
    }
}

/// Maximum token batch size using GPU expert-grouped MoE scratch in [`OfficialMixedWeights`].
const MAX_GROUPED_MOE_TOKENS: usize = 512;

/// Official `thinkingmachines/Inkling-2-Mini` mixed-precision checkpoint backend
/// (`L0–L19` NVFP4 + `L20–L23` MXFP8 + BF16 + FP32, `clade:RES-289`).
#[derive(Debug)]
pub struct OfficialMixedWeights<B: Backend> {
    dense: SharedDenseWeights<B>,
    experts: Vec<ExpertWeights<B>>,
    moe_tiles: B::Buffer,
    moe_tile_count: B::Buffer,
    moe_partial_out: B::Buffer,
    max_grouped_tokens: usize,
    resident_bytes: u64,
}

impl<B: Backend> OfficialMixedWeights<B> {
    /// Loads all text backbone tensors from a safetensors checkpoint directory.
    ///
    /// Supports both official `model.llm.*` tensor names and Hugging Face `transformers` naming.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::WeightFormat`] or [`Inkling2Error::Backend`] when required tensors
    /// are missing, have unexpected dtypes/shapes, or fail GPU allocation.
    pub fn load_from_dir(dev: &B, dir: &Path, cfg: &Inkling2TextConfig) -> Result<Self> {
        let repo = SafetensorsRepo::open(dir)?;
        let _load_reservation = repo.preflight_memory_check(dev, 0, "inkling2")?;
        let dense = SharedDenseWeights::load_from_repo(dev, &repo, cfg)?;
        let mut experts = Vec::with_capacity(cfg.num_hidden_layers);
        let mut exp_total = 0u64;
        for i in 0..cfg.num_hidden_layers {
            let (exp, bytes) = load_layer_experts(dev, &repo, cfg, i)?;
            exp_total = exp_total.saturating_add(bytes);
            experts.push(exp);
        }
        let max_grouped_tokens = MAX_GROUPED_MOE_TOKENS;
        let max_pairs = max_grouped_tokens * cfg.num_experts_per_tok;
        let moe_tiles = dev.alloc_zeroed_buffer(
            max_pairs * tensa_ops::NVFP_MOE_TILE_BYTES,
            Placement::Device,
        )?;
        let moe_tile_count = dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let moe_partial_out =
            dev.alloc_zeroed_buffer(max_pairs * cfg.hidden_size * 4, Placement::Device)?;
        let scratch_bytes = (moe_tiles.len_bytes()
            + moe_tile_count.len_bytes()
            + moe_partial_out.len_bytes()) as u64;
        let resident_bytes = dense
            .resident_bytes
            .saturating_add(exp_total)
            .saturating_add(scratch_bytes);
        Ok(Self {
            dense,
            experts,
            moe_tiles,
            moe_tile_count,
            moe_partial_out,
            max_grouped_tokens,
            resident_bytes,
        })
    }
}

impl<B: Backend> Inkling2WeightBackend<B> for OfficialMixedWeights<B> {
    fn embed_norm_bf16(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        token_ids: B::View<'_>,
        out_bf16: B::View<'_>,
        num_tokens: usize,
        eps: f32,
    ) -> Result<()> {
        self.dense
            .embed_norm_bf16(enc, kernels, token_ids, out_bf16, num_tokens, eps)
    }

    fn linear_proj(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        tag: LinearTag,
        phys: PhysLayerIdx,
        x: B::View<'_>,
        out: B::View<'_>,
        m: usize,
        x_is_f32: bool,
        out_is_f32: bool,
    ) -> Result<()> {
        self.dense
            .linear_proj(enc, kernels, tag, phys, x, out, m, x_is_f32, out_is_f32)
    }

    fn moe_forward_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        phys: PhysLayerIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        num_tokens: usize,
    ) -> Result<()> {
        let experts = self.experts.get(phys.as_usize()).ok_or_else(|| {
            Inkling2Error::InvalidArgs(format!("physical layer {:?} out of range", phys))
        })?;
        let base_params = NvfpMoeParams {
            num_tokens: num_tokens as u32,
            top_k: self.dense.cfg.num_experts_per_tok as u32,
            hidden_dim: self.dense.cfg.hidden_size as u32,
            inter_dim: self.dense.cfg.intermediate_size as u32,
            gate_softcap: self.dense.cfg.mlp_gate_softcap,
            up_softcap: self.dense.cfg.mlp_up_softcap,
            outer_denom: 1.0,
            num_experts: self.dense.cfg.n_routed_experts as u32,
        };
        let use_grouped = num_tokens >= 2
            && num_tokens <= self.max_grouped_tokens
            && self.dense.cfg.n_routed_experts <= tensa_ops::NVFP_MOE_GROUPED_MAX_EXPERTS;
        match experts {
            ExpertWeights::Nvfp4 {
                w13,
                ws13,
                amax13,
                denom13,
                w2,
                ws2,
                amax2,
                denom2,
            } => {
                let p13 = NvfpMoeParams {
                    outer_denom: *denom13,
                    ..base_params
                };
                let p2 = NvfpMoeParams {
                    outer_denom: *denom2,
                    ..base_params
                };
                if use_grouped {
                    nvfp_ops.nvfp4_moe_forward_grouped_f32(
                        enc,
                        x_bf16,
                        w13.view(),
                        ws13.view(),
                        amax13.view(),
                        w2.view(),
                        ws2.view(),
                        amax2.view(),
                        topk_idx_u32,
                        topk_w_f32,
                        inter_bf16,
                        out_f32,
                        self.moe_tiles.view(),
                        self.moe_tile_count.view(),
                        self.moe_partial_out.view(),
                        p13,
                        p2,
                    )?;
                } else {
                    nvfp_ops.nvfp4_moe_gate_up_situ_bf16(
                        enc,
                        x_bf16,
                        w13.view(),
                        ws13.view(),
                        amax13.view(),
                        B::reborrow(topk_idx_u32),
                        B::reborrow(inter_bf16),
                        p13,
                    )?;
                    enc.barrier()?;
                    nvfp_ops.nvfp4_moe_down_combine_f32(
                        enc,
                        inter_bf16,
                        w2.view(),
                        ws2.view(),
                        amax2.view(),
                        topk_idx_u32,
                        topk_w_f32,
                        out_f32,
                        p2,
                    )?;
                }
            }
            ExpertWeights::Mxfp8 { w13, ws13, w2, ws2 } => {
                if use_grouped {
                    nvfp_ops.mxfp8_moe_forward_grouped_f32(
                        enc,
                        x_bf16,
                        w13.view(),
                        ws13.view(),
                        w2.view(),
                        ws2.view(),
                        topk_idx_u32,
                        topk_w_f32,
                        inter_bf16,
                        out_f32,
                        self.moe_tiles.view(),
                        self.moe_tile_count.view(),
                        self.moe_partial_out.view(),
                        base_params,
                    )?;
                } else {
                    nvfp_ops.mxfp8_moe_gate_up_situ_bf16(
                        enc,
                        x_bf16,
                        w13.view(),
                        ws13.view(),
                        B::reborrow(topk_idx_u32),
                        B::reborrow(inter_bf16),
                        base_params,
                    )?;
                    enc.barrier()?;
                    nvfp_ops.mxfp8_moe_down_combine_f32(
                        enc,
                        inter_bf16,
                        w2.view(),
                        ws2.view(),
                        topk_idx_u32,
                        topk_w_f32,
                        out_f32,
                        base_params,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn lm_head_f32(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        x_bf16: B::View<'_>,
        logits_f32: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        self.dense.lm_head_f32(enc, kernels, x_bf16, logits_f32, m)
    }

    fn lm_head_bf16(
        &self,
        enc: &mut B::Batch,
        kernels: &Inkling2Kernels<B>,
        x_bf16: B::View<'_>,
        logits_bf16: B::View<'_>,
        m: usize,
    ) -> Result<bool> {
        self.dense
            .lm_head_bf16(enc, kernels, x_bf16, logits_bf16, m)?;
        Ok(true)
    }

    fn unembed_view(&self) -> Option<B::View<'_>> {
        Some(self.dense.unembed_view())
    }

    fn side_weights(&self) -> &Inkling2SideWeights<B> {
        &self.dense.side
    }

    fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}
