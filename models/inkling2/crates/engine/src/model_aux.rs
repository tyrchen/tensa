//! Auxiliary output types and MessageGate helper for [`crate::model::Inkling2Model`].

use std::collections::BTreeMap;

use tensa_core::Backend;

use crate::{
    config::Inkling2TextConfig,
    error::Result,
    kernels::{InkMsgGateParams, Inkling2Kernels},
    schedule::PhysLayerIdx,
    weights::{Inkling2WeightBackend, LinearTag},
};

/// Forward pass output containing final unpadded logits and optional per-visit diagnostics.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ForwardOutput {
    /// Final token logits after softcap & unpadded slice (`[T, unpadded_vocab_size]` FP32).
    pub logits: Vec<f32>,
    /// Number of tokens processed in this forward pass (`T`).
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

/// Applies the cross-pass low-rank `MessageGate` (`RMSNorm([h, msg]) -> down -> forget/gain ->
/// (1 - sigmoid(fg)) * h + (1 + tanh(gain)) * msg`).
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
