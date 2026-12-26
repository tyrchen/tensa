//! Auxiliary output types, checked scratch allocation, and MessageGate helper for
//! [`crate::model::Inkling2Model`].

use std::collections::BTreeMap;

use tensa_core::{Backend, Placement};

use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    kernels::{InkMsgGateParams, Inkling2Kernels},
    schedule::PhysLayerIdx,
    weights::{Inkling2WeightBackend, LinearTag},
};

/// Forward pass output containing final unpadded logits and optional per-visit diagnostics.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ForwardOutput {
    /// Final token logits after softcap & unpadded slice (`[num_tokens, vocab_size]` FP32).
    pub logits: Vec<f32>,
    /// Number of logit rows returned (`T` for `forward_tokens`, `1` for
    /// `forward_tokens_last_logits`).
    pub num_tokens: usize,
    /// Effective active vocabulary size (`unpadded_vocab_size`).
    pub vocab_size: usize,
    /// Optional per-visit last-token hidden states (`visit_{v}_p{phys}_s{slot}` -> `[D]`) for
    /// layerwise conformance testing.
    pub visit_hidden_states: BTreeMap<String, Vec<f32>>,
}

impl ForwardOutput {
    /// Returns the last token's logit slice (`[vocab_size]`).
    #[must_use]
    pub fn last_logits(&self) -> &[f32] {
        let start = self.num_tokens.saturating_sub(1) * self.vocab_size;
        self.logits
            .get(start..start + self.vocab_size)
            .unwrap_or(&[])
    }

    /// Computes greedy argmax token ID over the last token's logits.
    #[must_use]
    pub fn greedy_next_token(&self) -> Option<u32> {
        self.last_logits()
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
    }
}

/// Checked byte-size multiplication helper preventing silent overflow on scratch allocations.
pub(crate) fn checked_size(dims: &[usize]) -> Result<usize> {
    let mut acc = 1usize;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| Inkling2Error::InvalidArgs("scratch buffer size overflow".to_owned()))?;
    }
    Ok(acc)
}

/// Per-call activation scratch buffers for [`crate::model::Inkling2Model`].
pub(crate) struct ForwardScratch<B: Backend> {
    pub cur_bf16: B::Buffer,
    pub cur_f32: B::Buffer,
    pub block_res_f32: B::Buffer,
    pub mid_f32: B::Buffer,
    pub blocks_buf: B::Buffer,
    pub prelude_cur: B::Buffer,
    pub prelude_blocks: B::Buffer,
    pub prev_bank_blocks: B::Buffer,
    pub prev_bank_out: B::Buffer,
    pub attn_mix_f32: B::Buffer,
    pub msgs_f32: B::Buffer,
    pub mg_cat_bf16: B::Buffer,
    pub mg_z_f32: B::Buffer,
    pub mg_fg_f32: B::Buffer,
    pub mg_gain_f32: B::Buffer,
    pub hq_f32: B::Buffer,
    pub hk_f32: B::Buffer,
    pub hv_f32: B::Buffer,
    pub hq_bf16: B::Buffer,
    pub hk_bf16: B::Buffer,
    pub hv_bf16: B::Buffer,
    pub q_buf: B::Buffer,
    pub k_raw: B::Buffer,
    pub k_conv: B::Buffer,
    pub v_raw: B::Buffer,
    pub v_conv: B::Buffer,
    pub r_buf: B::Buffer,
    pub sink_f32: B::Buffer,
    pub dyn_w_f32: B::Buffer,
    pub attn_out_bf16: B::Buffer,
    pub gate_bf16: B::Buffer,
    pub wo_bf16: B::Buffer,
    pub delta_f32: B::Buffer,
    pub router_logits: B::Buffer,
    pub topk_idx: B::Buffer,
    pub topk_w: B::Buffer,
    pub moe_inter: B::Buffer,
    pub moe_bf16: B::Buffer,
    pub logits_buf: B::Buffer,
    pub block_stride_bytes: usize,
    pub logit_rows: usize,
}

impl<B: Backend> ForwardScratch<B> {
    pub(crate) fn allocate(
        dev: &B,
        tc: &Inkling2TextConfig,
        t_len: usize,
        max_blocks: usize,
        last_logits_only: bool,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let q_dim = checked_size(&[tc.num_attention_heads, tc.head_dim])?;
        let kv_dim = checked_size(&[tc.num_key_value_heads, tc.head_dim])?;
        let rel_dim = checked_size(&[tc.num_attention_heads, tc.d_rel])?;
        let eff_vocab = tc.effective_vocab_size();
        let logit_rows = if last_logits_only { 1 } else { t_len };

        // Guard softcap element count against u32 overflow
        let logit_elems = checked_size(&[logit_rows, eff_vocab])?;
        if u32::try_from(logit_elems).is_err() {
            return Err(Inkling2Error::InvalidArgs(format!(
                "logit tensor element count {logit_elems} ({logit_rows} x {eff_vocab}) exceeds \
                 u32::MAX; use forward_tokens_last_logits for long prefills"
            )));
        }

        let td_bf16 = checked_size(&[t_len, d, 2])?;
        let td_f32 = checked_size(&[t_len, d, 4])?;
        let stack_bytes = checked_size(&[max_blocks, td_f32])?;
        let tq_bf16 = checked_size(&[t_len, q_dim, 2])?;
        let tkv_bf16 = checked_size(&[t_len, kv_dim, 2])?;

        Ok(Self {
            cur_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Host)?,
            cur_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Host)?,
            block_res_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            mid_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            blocks_buf: dev.alloc_zeroed_buffer(stack_bytes, Placement::Device)?,
            prelude_cur: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            prelude_blocks: dev.alloc_zeroed_buffer(stack_bytes, Placement::Device)?,
            prev_bank_blocks: dev.alloc_zeroed_buffer(stack_bytes, Placement::Device)?,
            prev_bank_out: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            attn_mix_f32: dev
                .alloc_zeroed_buffer(checked_size(&[3, td_f32])?, Placement::Device)?,
            msgs_f32: dev.alloc_zeroed_buffer(checked_size(&[4, td_f32])?, Placement::Device)?,
            mg_cat_bf16: dev
                .alloc_zeroed_buffer(checked_size(&[2, td_bf16])?, Placement::Device)?,
            mg_z_f32: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.loop_config.gate_rank, 4])?,
                Placement::Device,
            )?,
            mg_fg_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            mg_gain_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hq_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hk_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hv_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hq_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            hk_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            hv_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            q_buf: dev.alloc_zeroed_buffer(tq_bf16, Placement::Device)?,
            k_raw: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            k_conv: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            v_raw: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            v_conv: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            r_buf: dev
                .alloc_zeroed_buffer(checked_size(&[t_len, rel_dim, 2])?, Placement::Device)?,
            sink_f32: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_attention_heads, 4])?,
                Placement::Device,
            )?,
            dyn_w_f32: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_key_value_heads, tc.sconv_kernel_size, 4])?,
                Placement::Device,
            )?,
            attn_out_bf16: dev.alloc_zeroed_buffer(tq_bf16, Placement::Device)?,
            gate_bf16: dev.alloc_zeroed_buffer(tq_bf16, Placement::Device)?,
            wo_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            delta_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            router_logits: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.n_routed_experts, 4])?,
                Placement::Device,
            )?,
            topk_idx: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_experts_per_tok, 4])?,
                Placement::Device,
            )?,
            topk_w: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_experts_per_tok, 4])?,
                Placement::Device,
            )?,
            moe_inter: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_experts_per_tok, tc.intermediate_size, 2])?,
                Placement::Device,
            )?,
            moe_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            logits_buf: dev
                .alloc_zeroed_buffer(checked_size(&[logit_elems, 4])?, Placement::Host)?,
            block_stride_bytes: td_f32,
            logit_rows,
        })
    }
}

/// Applies the cross-pass low-rank `MessageGate`:
/// `RMSNorm([h, msg]) -> down -> forget/gain -> (1 - tanh(fg)) * h + tanh(gain) * msg`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_message_gate<B: Backend>(
    weights: &dyn Inkling2WeightBackend<B>,
    kernels: &Inkling2Kernels<B>,
    batch: &mut B::Batch,
    phys: PhysLayerIdx,
    ctrl: u8,
    h_in: B::View<'_>,
    msg_in: B::View<'_>,
    h_out: B::View<'_>,
    mg_cat_bf16: B::View<'_>,
    mg_z_f32: B::View<'_>,
    mg_fg_f32: B::View<'_>,
    mg_gain_f32: B::View<'_>,
    t_len: usize,
    tc: &Inkling2TextConfig,
) -> Result<()> {
    let d = tc.hidden_size;
    kernels.message_gate_prep_bf16(
        batch,
        h_in,
        msg_in,
        mg_cat_bf16,
        InkMsgGateParams {
            num_tokens: t_len as u32,
            hidden_dim: d as u32,
            eps: tc.rms_norm_eps,
            pad: 0,
        },
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::MsgDown(ctrl),
        phys,
        mg_cat_bf16,
        mg_z_f32,
        t_len,
        false,
        true,
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::MsgForget(ctrl),
        phys,
        mg_z_f32,
        mg_fg_f32,
        t_len,
        true,
        true,
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::MsgGain(ctrl),
        phys,
        mg_z_f32,
        mg_gain_f32,
        t_len,
        true,
        true,
    )?;
    kernels.message_gate_apply_f32(
        batch,
        h_in,
        msg_in,
        mg_fg_f32,
        mg_gain_f32,
        h_out,
        t_len * d,
    )?;
    Ok(())
}
