//! Internal scratch-slot and parameter layout structs for [`crate::Qwen3Asr`] decoder passes.

use half::f16;
use tensa_core::{ArenaSlot, Backend};
use tensa_ops::{InferCausalAttnParams, InferNormParams, InferQkRopeParams, InferSparseBiasEntry};

use crate::config::AsrTextConfig;

pub(crate) struct AsrDecoderScratchSlots {
    pub(crate) hidden: ArenaSlot,
    pub(crate) normed: ArenaSlot,
    pub(crate) qkv: ArenaSlot,
    pub(crate) q_rot: ArenaSlot,
    pub(crate) attn: ArenaSlot,
    pub(crate) mlp: ArenaSlot,
    pub(crate) gu_raw: Option<ArenaSlot>,
    pub(crate) lora_low: Option<ArenaSlot>,
    pub(crate) logits: Option<ArenaSlot>,
    pub(crate) pvals: Option<ArenaSlot>,
    pub(crate) pidxs: Option<ArenaSlot>,
    pub(crate) psums: Option<ArenaSlot>,
}

pub(crate) struct AsrDecoderScratchViews<'a, B: Backend> {
    pub(crate) hidden: B::View<'a>,
    pub(crate) normed: B::View<'a>,
    pub(crate) qkv: B::View<'a>,
    pub(crate) q_rot: B::View<'a>,
    pub(crate) attn: B::View<'a>,
    pub(crate) mlp: B::View<'a>,
    pub(crate) gu_raw: Option<B::View<'a>>,
    pub(crate) lora_low: Option<B::View<'a>>,
    pub(crate) logits: Option<B::View<'a>>,
    pub(crate) pvals: Option<B::View<'a>>,
    pub(crate) pidxs: Option<B::View<'a>>,
    pub(crate) psums: Option<B::View<'a>>,
}

#[derive(Clone, Copy)]
pub(crate) struct AsrDecoderLayerParams {
    pub(crate) m: usize,
    pub(crate) m_u32: u32,
    pub(crate) h_u32: u32,
    pub(crate) q_dim_u32: u32,
    pub(crate) kv_dim_u32: u32,
    pub(crate) qkv_stride_u32: u32,
    pub(crate) inter_u32: u32,
    pub(crate) norm_p: InferNormParams,
    pub(crate) qk_p: InferQkRopeParams,
    pub(crate) attn_p: InferCausalAttnParams,
}

impl AsrDecoderLayerParams {
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn new(tcfg: &AsrTextConfig, m: usize, start_pos: usize) -> Self {
        let q_dim = tcfg.num_attention_heads * tcfg.head_dim;
        let kv_dim = tcfg.num_key_value_heads * tcfg.head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let h_u32 = u32::try_from(tcfg.hidden_size).unwrap_or(2048);
        let n_heads_u32 = u32::try_from(tcfg.num_attention_heads).unwrap_or(16);
        let n_kv_u32 = u32::try_from(tcfg.num_key_value_heads).unwrap_or(8);
        let head_dim_u32 = u32::try_from(tcfg.head_dim).unwrap_or(128);
        Self {
            m,
            m_u32,
            h_u32,
            q_dim_u32: u32::try_from(q_dim).unwrap_or(2048),
            kv_dim_u32: u32::try_from(kv_dim).unwrap_or(1024),
            qkv_stride_u32: u32::try_from(qkv_stride).unwrap_or(4096),
            inter_u32: u32::try_from(tcfg.intermediate_size).unwrap_or(6144),
            norm_p: InferNormParams {
                m: m_u32,
                d: h_u32,
                eps: tcfg.rms_norm_eps,
            },
            qk_p: InferQkRopeParams {
                m: m_u32,
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                eps: tcfg.rms_norm_eps,
                rope_theta: tcfg.rope_theta,
                has_qk_norm: 1,
            },
            attn_p: InferCausalAttnParams {
                m: m_u32,
                start_pos: u32::try_from(start_pos).unwrap_or(0),
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                scale: 1.0_f32 / (tcfg.head_dim as f32).sqrt(),
            },
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DecoderOutputPlan<'a> {
    pub(crate) m: usize,
    pub(crate) logits_rows: usize,
    pub(crate) bias_entries: &'a [InferSparseBiasEntry],
    pub(crate) with_lse: bool,
    pub(crate) hidden_slot: ArenaSlot,
}

#[derive(Clone, Copy)]
pub(crate) enum DecoderInput<'a> {
    Tokens(&'a [u32]),
    Embeds(&'a [f16], usize),
    Mixed {
        prefix: &'a [u32],
        audio: &'a [f16],
        audio_len: usize,
        tail: &'a [u32],
    },
}

impl DecoderInput<'_> {
    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Tokens(t) => t.len(),
            Self::Embeds(_, len) => len,
            Self::Mixed {
                prefix,
                audio_len,
                tail,
                ..
            } => prefix.len() + audio_len + tail.len(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DecoderOutput<'a> {
    KvOnly,
    Last {
        biases: &'a [InferSparseBiasEntry],
        with_lse: bool,
    },
    All {
        biases: &'a [InferSparseBiasEntry],
        with_lse: bool,
    },
}
