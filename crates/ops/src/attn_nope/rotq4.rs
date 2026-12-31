//! 4-bit Hadamard Rotated KV (`RotQ4`) GQA attention and Split-KV FlashDecoding on
//! [`SharedNopeAttnOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{NopeAttnParams, SharedNopeAttnOps, check_len, checked_bytes, validate_attn_params};
use crate::kv_rot::{is_valid_kv_rot_head_dim, kv_rot_4b_group_size};

impl<B: Backend> SharedNopeAttnOps<B> {
    /// Encodes causal NoPE GQA Attention over 4-bit Hadamard Rotated KV (`SharedKvRotOps`).
    ///
    /// Caller must apply [`crate::SharedKvRotOps::hadamard_rot_bf16`] to `q_rot_bf16` beforehand
    /// and to `out_rot_bf16` afterward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_rotq4_bf16(
        &self,
        enc: &mut B::Batch,
        q_rot_bf16: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        out_rot_bf16: B::View<'_>,
        mut p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_attn_rotq4_bf16";
        validate_attn_params(K, &p)?;
        let hd = p.head_dim as usize;
        if !is_valid_kv_rot_head_dim(hd) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("RotQ4 requires power-of-two head_dim in 16..=256, got {hd}"),
            });
        }
        let gs = kv_rot_4b_group_size(hd);
        p.group_size = gs as u32;
        let ql = p.q_len as usize;
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let n_grps = hd / gs;

        check_len(
            K,
            "q_rot",
            q_rot_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;
        check_len(
            K,
            "k_packed",
            k_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "k_meta",
            k_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "v_packed",
            v_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "v_meta",
            v_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "out_rot",
            out_rot_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;

        let gqa = hq / hkv;
        let g_blocks = gqa.div_ceil(16);
        enc.set_kernel(&self.gqa_attn_rotq4_bf16)?;
        enc.set_buffer(0, q_rot_bf16)?;
        enc.set_buffer(1, k_packed)?;
        enc.set_buffer(2, k_meta)?;
        enc.set_buffer(3, v_packed)?;
        enc.set_buffer(4, v_meta)?;
        enc.set_buffer(5, out_rot_bf16)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((hkv * g_blocks, ql, 1), (128, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding Pass 1 (`q_len == 1`) over 4-bit Hadamard Rotated KV
    /// without a trailing barrier (pair with [`Self::gqa_decode_splitkv_pass2`]).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_rotq4_bf16_pass1(
        &self,
        enc: &mut B::Batch,
        q_rot_bf16: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        mut p: NopeAttnParams,
    ) -> Result<NopeAttnParams> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_rotq4_bf16_pass1";
        validate_attn_params(K, &p)?;
        let hd = p.head_dim as usize;
        if p.q_len != 1 || p.num_splits == 0 || !is_valid_kv_rot_head_dim(hd) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "split-KV RotQ4 decode requires q_len == 1, num_splits >= 1, valid \
                         head_dim"
                    .to_owned(),
            });
        }
        let gs = kv_rot_4b_group_size(hd);
        p.group_size = gs as u32;
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let sp = p.num_splits as usize;
        let n_grps = hd / gs;

        check_len(
            K,
            "q_rot",
            q_rot_bf16.len_bytes(),
            checked_bytes(K, &[hq, hd], 2)?,
        )?;
        check_len(
            K,
            "k_packed",
            k_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "k_meta",
            k_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "v_packed",
            v_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "v_meta",
            v_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, hd], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, 2], 4)?,
        )?;

        enc.set_kernel(&self.splitkv_rotq4_pass1_bf16)?;
        enc.set_buffer(0, q_rot_bf16)?;
        enc.set_buffer(1, k_packed)?;
        enc.set_buffer(2, k_meta)?;
        enc.set_buffer(3, v_packed)?;
        enc.set_buffer(4, v_meta)?;
        enc.set_buffer(5, partial_o_f32)?;
        enc.set_buffer(6, partial_lse_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((hq, sp, 1), (32, 1, 1))?;
        Ok(p)
    }

    /// Encodes Split-KV FlashDecoding (`q_len == 1`) over 4-bit Hadamard Rotated KV.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_rotq4_bf16(
        &self,
        enc: &mut B::Batch,
        q_rot_bf16: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_rot_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        let p = self.gqa_decode_splitkv_rotq4_bf16_pass1(
            enc,
            q_rot_bf16,
            k_packed,
            k_meta,
            v_packed,
            v_meta,
            B::reborrow(partial_o_f32),
            B::reborrow(partial_lse_f32),
            p,
        )?;
        enc.barrier()?;
        self.gqa_decode_splitkv_pass2(enc, partial_o_f32, partial_lse_f32, out_rot_bf16, p)
    }
}
