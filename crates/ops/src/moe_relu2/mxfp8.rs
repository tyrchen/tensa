//! MXFP8 `[1, 32]` 2-matrix ReLU² sparse MoE dispatch path for [`SharedRelu2MoeOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{Relu2MoeParams, SharedRelu2MoeOps, check_len, checked_bytes, validate_moe_basic};
use crate::nvfp::{NvfpMoeParams, SharedNvfpOps};

impl<B: Backend> SharedRelu2MoeOps<B> {
    /// Encodes MXFP8 `[1, 32]` 2-matrix ReLU² MoE (`up_relu2` + `down_combine`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_relu2_forward_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mxfp8_moe_relu2_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        if !d.is_multiple_of(32) || !inter.is_multiple_of(32) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "MXFP8 MoE requires hidden_dim & inter_dim multiples of 32".to_owned(),
            });
        }
        let pairs = t * k;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1",
            w1.len_bytes(),
            checked_bytes(K, &[e, inter, d], 1)?,
        )?;
        check_len(
            K,
            "ws1",
            ws1.len_bytes(),
            checked_bytes(K, &[e, inter, d / 32], 1)?,
        )?;
        check_len(
            K,
            "w2",
            w2.len_bytes(),
            checked_bytes(K, &[e, d, inter], 1)?,
        )?;
        check_len(
            K,
            "ws2",
            ws2.len_bytes(),
            checked_bytes(K, &[e, d, inter / 32], 1)?,
        )?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        enc.set_kernel(&self.mxfp8_up_relu2)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1)?;
        enc.set_buffer(2, ws1)?;
        enc.set_buffer(3, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(4, B::reborrow(inter_bf16))?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
        enc.barrier()?;

        let nvfp_p = NvfpMoeParams {
            num_tokens: p.num_tokens,
            top_k: p.top_k,
            hidden_dim: p.hidden_dim,
            inter_dim: p.inter_dim,
            gate_softcap: 1.0,
            up_softcap: 1.0,
            outer_denom: 1.0,
            num_experts: p.num_experts,
        };
        nvfp_ops.mxfp8_moe_down_combine_f32(
            enc,
            inter_bf16,
            w2,
            ws2,
            topk_idx_u32,
            topk_w_f32,
            out_f32,
            nvfp_p,
        )
    }
}
