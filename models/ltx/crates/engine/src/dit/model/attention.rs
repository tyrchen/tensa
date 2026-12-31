//! Self-Attention and Cross-Attention module with QK-RMSNorm, Split-RoPE, FlashAttention-2,
//! ConvRot FWHT pre-rotation fusion, and Gated Attention.

use half::bf16;

use crate::{
    dit::DitError,
    metal_runtime::{
        BufferSlice, CommandBatch, LinearWeight, MetalBuffer, MetalContext, MetalOps,
        MetalResidencySet, SafetensorsReader, ScratchArena,
    },
};

#[derive(Debug)]
pub(super) struct AttentionModule {
    pub(super) to_q: LinearWeight,
    pub(super) to_k: LinearWeight,
    pub(super) to_v: LinearWeight,
    to_out: LinearWeight,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    pub(super) to_gate_logits: Option<LinearWeight>,
    heads: usize,
    head_dim: usize,
}

impl AttentionModule {
    pub(super) fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        prefix: &str,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, DitError> {
        let gate_key = format!("{prefix}.to_gate_logits.weight");
        let to_gate_logits = if reader.contains(&gate_key) {
            Some(reader.load_linear(ctx, &format!("{prefix}.to_gate_logits"))?)
        } else {
            None
        };
        Ok(Self {
            to_q: reader.load_linear(ctx, &format!("{prefix}.to_q"))?,
            to_k: reader.load_linear(ctx, &format!("{prefix}.to_k"))?,
            to_v: reader.load_linear(ctx, &format!("{prefix}.to_v"))?,
            to_out: reader.load_linear(ctx, &format!("{prefix}.to_out.0"))?,
            q_norm: reader.load_bf16_tensor(ctx, &format!("{prefix}.q_norm.weight"))?,
            k_norm: reader.load_bf16_tensor(ctx, &format!("{prefix}.k_norm.weight"))?,
            to_gate_logits,
            heads,
            head_dim,
        })
    }

    pub(super) fn add_to_residency(&self, res: &mut MetalResidencySet) {
        self.to_q.add_to_residency(res);
        self.to_k.add_to_residency(res);
        self.to_v.add_to_residency(res);
        self.to_out.add_to_residency(res);
        res.add_buffer(&self.q_norm);
        res.add_buffer(&self.k_norm);
        if let Some(g) = &self.to_gate_logits {
            g.add_to_residency(res);
        }
    }

    /// Dispatches Self-Attention or Cross-Attention with QK-RMSNorm, optional Split-RoPE,
    /// FlashAttention-2, optional Gated Attention, and `to_out`.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub(super) fn forward(
        &self,
        batch: &CommandBatch,
        ops: &MetalOps,
        arena: &ScratchArena,
        q_in: BufferSlice<'_>,
        kv_in: BufferSlice<'_>,
        l_q: usize,
        l_k: usize,
        q_rope: Option<(&MetalBuffer, &MetalBuffer)>,
        k_rope: Option<(&MetalBuffer, &MetalBuffer)>,
        out: BufferSlice<'_>,
        norm_eps: f32,
        is_self: bool,
    ) -> Result<(), DitError> {
        let inner_dim = self.heads * self.head_dim;
        let q_buf = arena.alloc_elems::<bf16>(l_q * inner_dim)?;
        let k_buf = arena.alloc_elems::<bf16>(l_k * inner_dim)?;
        let v_buf = arena.alloc_elems::<bf16>(l_k * inner_dim)?;

        if is_self
            && let Some(g) = self.to_q.convrot_group_size()
            && self.to_k.convrot_group_size() == Some(g)
            && self.to_v.convrot_group_size() == Some(g)
        {
            let rot = arena.alloc_elems::<bf16>(l_q * self.to_q.in_features())?;
            ops.fwht_block(batch, q_in, rot, l_q, self.to_q.in_features(), g)?;
            ops.barrier(batch);
            ops.linear_pre_rotated(batch, rot, &self.to_q, q_buf, l_q)?;
            ops.linear_pre_rotated(batch, rot, &self.to_k, k_buf, l_k)?;
            ops.linear_pre_rotated(batch, rot, &self.to_v, v_buf, l_k)?;
        } else {
            ops.linear(batch, arena, q_in, &self.to_q, q_buf, l_q)?;
            if let Some(g) = self.to_k.convrot_group_size()
                && self.to_v.convrot_group_size() == Some(g)
            {
                let rot_kv = arena.alloc_elems::<bf16>(l_k * self.to_k.in_features())?;
                ops.fwht_block(batch, kv_in, rot_kv, l_k, self.to_k.in_features(), g)?;
                ops.barrier(batch);
                ops.linear_pre_rotated(batch, rot_kv, &self.to_k, k_buf, l_k)?;
                ops.linear_pre_rotated(batch, rot_kv, &self.to_v, v_buf, l_k)?;
            } else {
                ops.linear(batch, arena, kv_in, &self.to_k, k_buf, l_k)?;
                ops.linear(batch, arena, kv_in, &self.to_v, v_buf, l_k)?;
            }
        }
        ops.barrier(batch);

        // Full inner-dim QK-RMSNorm
        ops.rmsnorm(
            batch,
            q_buf,
            Some(self.q_norm.as_slice()),
            q_buf,
            l_q,
            inner_dim,
            norm_eps,
        )?;
        ops.rmsnorm(
            batch,
            k_buf,
            Some(self.k_norm.as_slice()),
            k_buf,
            l_k,
            inner_dim,
            norm_eps,
        )?;
        ops.barrier(batch);

        if let Some((cos, sin)) = q_rope {
            ops.apply_split_rope(
                batch,
                q_buf,
                cos.as_slice(),
                sin.as_slice(),
                l_q,
                self.heads,
                self.head_dim,
            )?;
        }
        if let Some((cos, sin)) = k_rope {
            ops.apply_split_rope(
                batch,
                k_buf,
                cos.as_slice(),
                sin.as_slice(),
                l_k,
                self.heads,
                self.head_dim,
            )?;
        }
        if q_rope.is_some() || k_rope.is_some() {
            ops.barrier(batch);
        }

        let attn_buf = arena.alloc_elems::<bf16>(l_q * inner_dim)?;
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        ops.flash_sdpa(
            batch,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            l_q,
            l_k,
            self.heads,
            self.heads,
            self.head_dim,
            scale,
            false,
        )?;
        ops.barrier(batch);

        if let Some(gate_w) = &self.to_gate_logits {
            let gate_logits = arena.alloc_elems::<bf16>(l_q * self.heads)?;
            ops.linear(batch, arena, q_in, gate_w, gate_logits, l_q)?;
            ops.barrier(batch);
            ops.apply_attn_gate(batch, attn_buf, gate_logits, l_q, self.heads, self.head_dim)?;
            ops.barrier(batch);
        }

        ops.linear(batch, arena, attn_buf, &self.to_out, out, l_q)?;
        Ok(())
    }

    /// Dispatches Self-Attention when `q_rot` has already been produced by fused
    /// `rmsnorm_adaln_fwht`, skipping the redundant `fwht_block` pass.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub(super) fn forward_self_pre_rotated(
        &self,
        batch: &CommandBatch,
        ops: &MetalOps,
        arena: &ScratchArena,
        q_rot: BufferSlice<'_>,
        q_norm_unrot: BufferSlice<'_>,
        seq_len: usize,
        rope: Option<(&MetalBuffer, &MetalBuffer)>,
        out: BufferSlice<'_>,
        norm_eps: f32,
    ) -> Result<(), DitError> {
        let inner_dim = self.heads * self.head_dim;
        let q_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;
        let k_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;
        let v_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;

        ops.linear_pre_rotated(batch, q_rot, &self.to_q, q_buf, seq_len)?;
        ops.linear_pre_rotated(batch, q_rot, &self.to_k, k_buf, seq_len)?;
        ops.linear_pre_rotated(batch, q_rot, &self.to_v, v_buf, seq_len)?;

        ops.rmsnorm(
            batch,
            q_buf,
            Some(self.q_norm.as_slice()),
            q_buf,
            seq_len,
            inner_dim,
            norm_eps,
        )?;
        ops.rmsnorm(
            batch,
            k_buf,
            Some(self.k_norm.as_slice()),
            k_buf,
            seq_len,
            inner_dim,
            norm_eps,
        )?;

        if let Some((cos, sin)) = rope {
            ops.apply_split_rope(
                batch,
                q_buf,
                cos.as_slice(),
                sin.as_slice(),
                seq_len,
                self.heads,
                self.head_dim,
            )?;
            ops.apply_split_rope(
                batch,
                k_buf,
                cos.as_slice(),
                sin.as_slice(),
                seq_len,
                self.heads,
                self.head_dim,
            )?;
        }

        let attn_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        ops.flash_sdpa(
            batch,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            seq_len,
            seq_len,
            self.heads,
            self.heads,
            self.head_dim,
            scale,
            false,
        )?;

        if let Some(gate_w) = &self.to_gate_logits {
            let gate_logits = arena.alloc_elems::<bf16>(seq_len * self.heads)?;
            ops.linear(batch, arena, q_norm_unrot, gate_w, gate_logits, seq_len)?;
            ops.apply_attn_gate(
                batch,
                attn_buf,
                gate_logits,
                seq_len,
                self.heads,
                self.head_dim,
            )?;
        }

        ops.linear(batch, arena, attn_buf, &self.to_out, out, seq_len)?;
        Ok(())
    }
}
