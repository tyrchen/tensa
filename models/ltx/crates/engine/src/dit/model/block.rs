//! Per-block dual-stream `BasicAVTransformerBlock` GPU command encoding (video self/cross
//! attention, audio self/cross attention, bidirectional A2V/V2A cross-attention, and FFNs).

use half::bf16;

use super::{
    AvTransformerBlock, DitWorkspace, LtxDitModel,
    modulation::{BlockModOffsets, VideoCondModOffsets},
};
use crate::{
    dit::DitError,
    metal_runtime::{CommandBatch, MetalBuffer, ScratchArena},
};

impl LtxDitModel {
    /// Encodes a single dual-stream `BasicAVTransformerBlock` into `batch` using `arena`.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(super) fn encode_transformer_block(
        &self,
        batch: &CommandBatch,
        arena: &ScratchArena,
        ws: &DitWorkspace,
        blk: &AvTransformerBlock,
        mo: &BlockModOffsets,
        cmo: Option<&VideoCondModOffsets>,
        v_segments: &[(usize, usize, bool)],
        video_ctx: &MetalBuffer,
        audio_ctx: Option<&MetalBuffer>,
        v_tokens: usize,
        a_tokens: usize,
    ) -> Result<(), DitError> {
        let v_dim = self.config.video_dim();
        let a_dim = self.config.audio_dim();
        let eps = self.config.norm_eps;
        let text_len = ws.text_len;
        let v_bytes = v_dim * 2;
        let a_bytes = a_dim * 2;

        // --- Video Self-Attention ---
        let norm_vx = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
        let v_tmp = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
        if let Some(g) = blk.attn1.to_q.convrot_group_size()
            && blk.attn1.to_k.convrot_group_size() == Some(g)
            && blk.attn1.to_v.convrot_group_size() == Some(g)
        {
            let rot_vx = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
            let need_norm = blk.attn1.to_gate_logits.is_some();
            for &(tok0, ntok, is_cond) in v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = match (is_cond, cmo) {
                    (true, Some(c)) => (c.v_scale_msa, c.v_shift_msa),
                    _ => (mo.v_scale_msa, mo.v_shift_msa),
                };
                self.ops.rmsnorm_adaln_fwht(
                    batch,
                    ws.vx.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    rot_vx.subslice(off, len)?,
                    if need_norm {
                        Some(norm_vx.subslice(off, len)?)
                    } else {
                        None
                    },
                    ntok,
                    v_dim,
                    eps,
                    g,
                    false,
                )?;
            }
            blk.attn1.forward_self_pre_rotated(
                batch,
                &self.ops,
                arena,
                rot_vx,
                norm_vx,
                v_tokens,
                Some((&ws.v_cos, &ws.v_sin)),
                v_tmp,
                eps,
            )?;
        } else {
            for &(tok0, ntok, is_cond) in v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = match (is_cond, cmo) {
                    (true, Some(c)) => (c.v_scale_msa, c.v_shift_msa),
                    _ => (mo.v_scale_msa, mo.v_shift_msa),
                };
                self.ops.rmsnorm_adaln(
                    batch,
                    ws.vx.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    eps,
                    false,
                )?;
            }
            blk.attn1.forward(
                batch,
                &self.ops,
                arena,
                norm_vx,
                norm_vx,
                v_tokens,
                v_tokens,
                Some((&ws.v_cos, &ws.v_sin)),
                Some((&ws.v_cos, &ws.v_sin)),
                v_tmp,
                eps,
                true,
            )?;
        }
        self.ops.barrier(batch);
        for &(tok0, ntok, is_cond) in v_segments {
            let off = tok0 * v_bytes;
            let len = ntok * v_bytes;
            let gate_off = match (is_cond, cmo) {
                (true, Some(c)) => c.v_gate_msa,
                _ => mo.v_gate_msa,
            };
            self.ops.residual_gate_add(
                batch,
                ws.vx.subslice(off, len)?,
                v_tmp.subslice(off, len)?,
                ws.mod_pack.subslice(gate_off, v_bytes)?,
                ws.vx.subslice(off, len)?,
                ntok,
                v_dim,
                false,
            )?;
        }
        self.ops.barrier(batch);

        // --- Video Text Cross-Attention (with Cross-Attn AdaLN) ---
        for &(tok0, ntok, is_cond) in v_segments {
            let off = tok0 * v_bytes;
            let len = ntok * v_bytes;
            let (sc_off, sh_off) = match (is_cond, cmo) {
                (true, Some(c)) => (c.v_q_scale, c.v_q_shift),
                _ => (mo.v_q_scale, mo.v_q_shift),
            };
            self.ops.rmsnorm_adaln(
                batch,
                ws.vx.subslice(off, len)?,
                ws.mod_pack.subslice(sc_off, v_bytes)?,
                ws.mod_pack.subslice(sh_off, v_bytes)?,
                norm_vx.subslice(off, len)?,
                ntok,
                v_dim,
                eps,
                false,
            )?;
        }
        let v_ctx_mod = arena.alloc_elems::<bf16>(text_len * v_dim)?;
        self.ops.affine_mod(
            batch,
            video_ctx.as_slice(),
            ws.mod_pack.subslice(mo.v_k_scale, v_bytes)?,
            ws.mod_pack.subslice(mo.v_k_shift, v_bytes)?,
            v_ctx_mod,
            text_len,
            v_dim,
        )?;
        self.ops.barrier(batch);

        blk.attn2.forward(
            batch, &self.ops, arena, norm_vx, v_ctx_mod, v_tokens, text_len, None, None, v_tmp,
            eps, false,
        )?;
        self.ops.barrier(batch);
        for &(tok0, ntok, is_cond) in v_segments {
            let off = tok0 * v_bytes;
            let len = ntok * v_bytes;
            let gate_off = match (is_cond, cmo) {
                (true, Some(c)) => c.v_ca_gate,
                _ => mo.v_ca_gate,
            };
            self.ops.residual_gate_add(
                batch,
                ws.vx.subslice(off, len)?,
                v_tmp.subslice(off, len)?,
                ws.mod_pack.subslice(gate_off, v_bytes)?,
                ws.vx.subslice(off, len)?,
                ntok,
                v_dim,
                false,
            )?;
        }
        self.ops.barrier(batch);

        // --- Audio Self-Attention + Text Cross-Attention + Bidirectional A2V/V2A ---
        if let (
            Some(amo),
            Some(ax_buf),
            Some(ax_snap),
            Some(a_ctx_buf),
            Some(ac),
            Some(as_),
            Some(vcac),
            Some(vcas),
        ) = (
            mo.audio.as_ref(),
            ws.ax.as_ref(),
            ws.ax_pre_av.as_ref(),
            audio_ctx,
            ws.a_cos.as_ref(),
            ws.a_sin.as_ref(),
            ws.v_ca_cos.as_ref(),
            ws.v_ca_sin.as_ref(),
        ) {
            let norm_ax = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
            let a_tmp = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
            if let Some(g) = blk.audio_attn1.to_q.convrot_group_size()
                && blk.audio_attn1.to_k.convrot_group_size() == Some(g)
                && blk.audio_attn1.to_v.convrot_group_size() == Some(g)
            {
                let rot_ax = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
                let need_norm = blk.audio_attn1.to_gate_logits.is_some();
                self.ops.rmsnorm_adaln_fwht(
                    batch,
                    ax_buf.as_slice(),
                    ws.mod_pack.subslice(amo.a_scale_msa, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_shift_msa, a_bytes)?,
                    rot_ax,
                    need_norm.then_some(norm_ax),
                    a_tokens,
                    a_dim,
                    eps,
                    g,
                    false,
                )?;
                blk.audio_attn1.forward_self_pre_rotated(
                    batch,
                    &self.ops,
                    arena,
                    rot_ax,
                    norm_ax,
                    a_tokens,
                    Some((ac, as_)),
                    a_tmp,
                    eps,
                )?;
            } else {
                self.ops.rmsnorm_adaln(
                    batch,
                    ax_buf.as_slice(),
                    ws.mod_pack.subslice(amo.a_scale_msa, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_shift_msa, a_bytes)?,
                    norm_ax,
                    a_tokens,
                    a_dim,
                    eps,
                    false,
                )?;
                blk.audio_attn1.forward(
                    batch,
                    &self.ops,
                    arena,
                    norm_ax,
                    norm_ax,
                    a_tokens,
                    a_tokens,
                    Some((ac, as_)),
                    Some((ac, as_)),
                    a_tmp,
                    eps,
                    true,
                )?;
            }
            self.ops.barrier(batch);
            self.ops.residual_gate_add(
                batch,
                ax_buf.as_slice(),
                a_tmp,
                ws.mod_pack.subslice(amo.a_gate_msa, a_bytes)?,
                ax_buf.as_slice(),
                a_tokens,
                a_dim,
                false,
            )?;
            self.ops.barrier(batch);

            // Audio text cross-attention
            self.ops.rmsnorm_adaln(
                batch,
                ax_buf.as_slice(),
                ws.mod_pack.subslice(amo.a_q_scale, a_bytes)?,
                ws.mod_pack.subslice(amo.a_q_shift, a_bytes)?,
                norm_ax,
                a_tokens,
                a_dim,
                eps,
                false,
            )?;
            let a_ctx_mod = arena.alloc_elems::<bf16>(text_len * a_dim)?;
            self.ops.affine_mod(
                batch,
                a_ctx_buf.as_slice(),
                ws.mod_pack.subslice(amo.a_k_scale, a_bytes)?,
                ws.mod_pack.subslice(amo.a_k_shift, a_bytes)?,
                a_ctx_mod,
                text_len,
                a_dim,
            )?;
            self.ops.barrier(batch);
            blk.audio_attn2.forward(
                batch, &self.ops, arena, norm_ax, a_ctx_mod, a_tokens, text_len, None, None, a_tmp,
                eps, false,
            )?;
            self.ops.barrier(batch);
            self.ops.residual_gate_add(
                batch,
                ax_buf.as_slice(),
                a_tmp,
                ws.mod_pack.subslice(amo.a_ca_gate, a_bytes)?,
                ax_buf.as_slice(),
                a_tokens,
                a_dim,
                false,
            )?;
            self.ops.barrier(batch);

            // Snapshot vx & ax before bidirectional A2V / V2A cross-attention!
            self.ops.scale(
                batch,
                ws.vx.as_slice(),
                ws.vx_pre_av.as_slice(),
                v_tokens * v_dim,
                1.0,
            )?;
            self.ops.scale(
                batch,
                ax_buf.as_slice(),
                ax_snap.as_slice(),
                a_tokens * a_dim,
                1.0,
            )?;
            self.ops.barrier(batch);

            // A2V Cross-Attention (Q = Video, KV = Audio)
            for &(tok0, ntok, is_cond) in v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = match (is_cond, cmo) {
                    (true, Some(c)) => (c.v_a2v_sc, c.v_a2v_sh),
                    _ => (amo.v_a2v_sc, amo.v_a2v_sh),
                };
                self.ops.rmsnorm_adaln(
                    batch,
                    ws.vx_pre_av.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    eps,
                    false,
                )?;
            }
            self.ops.rmsnorm_adaln(
                batch,
                ax_snap.as_slice(),
                ws.mod_pack.subslice(amo.a_a2v_sc, a_bytes)?,
                ws.mod_pack.subslice(amo.a_a2v_sh, a_bytes)?,
                norm_ax,
                a_tokens,
                a_dim,
                eps,
                false,
            )?;
            self.ops.barrier(batch);

            blk.audio_to_video_attn.forward(
                batch,
                &self.ops,
                arena,
                norm_vx,
                norm_ax,
                v_tokens,
                a_tokens,
                Some((vcac, vcas)),
                Some((ac, as_)),
                v_tmp,
                eps,
                false,
            )?;
            self.ops.barrier(batch);
            for &(tok0, ntok, is_cond) in v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let gate_off = match (is_cond, cmo) {
                    (true, Some(c)) => c.a2v_gate,
                    _ => amo.a2v_gate,
                };
                self.ops.residual_gate_add(
                    batch,
                    ws.vx.subslice(off, len)?,
                    v_tmp.subslice(off, len)?,
                    ws.mod_pack.subslice(gate_off, v_bytes)?,
                    ws.vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    false,
                )?;
            }

            // V2A Cross-Attention (Q = Audio, KV = Video)
            self.ops.rmsnorm_adaln(
                batch,
                ax_snap.as_slice(),
                ws.mod_pack.subslice(amo.a_v2a_sc, a_bytes)?,
                ws.mod_pack.subslice(amo.a_v2a_sh, a_bytes)?,
                norm_ax,
                a_tokens,
                a_dim,
                eps,
                false,
            )?;
            for &(tok0, ntok, is_cond) in v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = match (is_cond, cmo) {
                    (true, Some(c)) => (c.v_v2a_sc, c.v_v2a_sh),
                    _ => (amo.v_v2a_sc, amo.v_v2a_sh),
                };
                self.ops.rmsnorm_adaln(
                    batch,
                    ws.vx_pre_av.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    eps,
                    false,
                )?;
            }
            self.ops.barrier(batch);

            blk.video_to_audio_attn.forward(
                batch,
                &self.ops,
                arena,
                norm_ax,
                norm_vx,
                a_tokens,
                v_tokens,
                Some((ac, as_)),
                Some((vcac, vcas)),
                a_tmp,
                eps,
                false,
            )?;
            self.ops.barrier(batch);
            self.ops.residual_gate_add(
                batch,
                ax_buf.as_slice(),
                a_tmp,
                ws.mod_pack.subslice(amo.v2a_gate, a_bytes)?,
                ax_buf.as_slice(),
                a_tokens,
                a_dim,
                false,
            )?;
            self.ops.barrier(batch);

            // Audio FFN (fuse RMSNorm+AdaLN+FWHT when `audio_ff_in` is ConvRot!)
            let a_ff = blk.audio_ff_in.out_features();
            let a_ff_mid = arena.alloc_elems::<bf16>(a_tokens * a_ff)?;
            if let Some(g) = blk.audio_ff_in.convrot_group_size() {
                self.ops.rmsnorm_adaln_fwht(
                    batch,
                    ax_buf.as_slice(),
                    ws.mod_pack.subslice(amo.a_scale_mlp, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_shift_mlp, a_bytes)?,
                    norm_ax,
                    None,
                    a_tokens,
                    a_dim,
                    eps,
                    g,
                    false,
                )?;
                self.ops.linear_pre_rotated(
                    batch,
                    norm_ax,
                    &blk.audio_ff_in,
                    a_ff_mid,
                    a_tokens,
                )?;
            } else {
                self.ops.rmsnorm_adaln(
                    batch,
                    ax_buf.as_slice(),
                    ws.mod_pack.subslice(amo.a_scale_mlp, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_shift_mlp, a_bytes)?,
                    norm_ax,
                    a_tokens,
                    a_dim,
                    eps,
                    false,
                )?;
                self.ops
                    .linear(batch, arena, norm_ax, &blk.audio_ff_in, a_ff_mid, a_tokens)?;
            }
            self.ops.barrier(batch);
            if let Some(g) = blk.audio_ff_out.convrot_group_size() {
                self.ops
                    .gelu_fwht_block(batch, a_ff_mid, a_ff_mid, a_tokens, a_ff, g)?;
                self.ops.barrier(batch);
                self.ops
                    .linear_pre_rotated(batch, a_ff_mid, &blk.audio_ff_out, a_tmp, a_tokens)?;
            } else {
                self.ops
                    .gelu_approx(batch, a_ff_mid, a_ff_mid, a_tokens * a_ff)?;
                self.ops.barrier(batch);
                self.ops
                    .linear(batch, arena, a_ff_mid, &blk.audio_ff_out, a_tmp, a_tokens)?;
            }
            self.ops.barrier(batch);
            self.ops.residual_gate_add(
                batch,
                ax_buf.as_slice(),
                a_tmp,
                ws.mod_pack.subslice(amo.a_gate_mlp, a_bytes)?,
                ax_buf.as_slice(),
                a_tokens,
                a_dim,
                false,
            )?;
            self.ops.barrier(batch);
        }

        // --- Video FFN (fuse RMSNorm+AdaLN+FWHT when `ff_in` is ConvRot!) ---
        let v_ff = blk.ff_in.out_features();
        let v_ff_mid = arena.alloc_elems::<bf16>(v_tokens * v_ff)?;
        if let Some(g) = blk.ff_in.convrot_group_size() {
            for &(tok0, ntok, is_cond) in v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = match (is_cond, cmo) {
                    (true, Some(c)) => (c.v_scale_mlp, c.v_shift_mlp),
                    _ => (mo.v_scale_mlp, mo.v_shift_mlp),
                };
                self.ops.rmsnorm_adaln_fwht(
                    batch,
                    ws.vx.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_vx.subslice(off, len)?,
                    None,
                    ntok,
                    v_dim,
                    eps,
                    g,
                    false,
                )?;
            }
            self.ops
                .linear_pre_rotated(batch, norm_vx, &blk.ff_in, v_ff_mid, v_tokens)?;
        } else {
            for &(tok0, ntok, is_cond) in v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = match (is_cond, cmo) {
                    (true, Some(c)) => (c.v_scale_mlp, c.v_shift_mlp),
                    _ => (mo.v_scale_mlp, mo.v_shift_mlp),
                };
                self.ops.rmsnorm_adaln(
                    batch,
                    ws.vx.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    eps,
                    false,
                )?;
            }
            self.ops
                .linear(batch, arena, norm_vx, &blk.ff_in, v_ff_mid, v_tokens)?;
        }
        self.ops.barrier(batch);
        if let Some(g) = blk.ff_out.convrot_group_size() {
            self.ops
                .gelu_fwht_block(batch, v_ff_mid, v_ff_mid, v_tokens, v_ff, g)?;
            self.ops.barrier(batch);
            self.ops
                .linear_pre_rotated(batch, v_ff_mid, &blk.ff_out, v_tmp, v_tokens)?;
        } else {
            self.ops
                .gelu_approx(batch, v_ff_mid, v_ff_mid, v_tokens * v_ff)?;
            self.ops.barrier(batch);
            self.ops
                .linear(batch, arena, v_ff_mid, &blk.ff_out, v_tmp, v_tokens)?;
        }
        self.ops.barrier(batch);
        for &(tok0, ntok, is_cond) in v_segments {
            let off = tok0 * v_bytes;
            let len = ntok * v_bytes;
            let gate_off = match (is_cond, cmo) {
                (true, Some(c)) => c.v_gate_mlp,
                _ => mo.v_gate_mlp,
            };
            self.ops.residual_gate_add(
                batch,
                ws.vx.subslice(off, len)?,
                v_tmp.subslice(off, len)?,
                ws.mod_pack.subslice(gate_off, v_bytes)?,
                ws.vx.subslice(off, len)?,
                ntok,
                v_dim,
                false,
            )?;
        }
        Ok(())
    }
}
