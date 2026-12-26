//! Pure-Metal `Embeddings1DConnector` (8-layer gated 1D Transformer with learnable registers)
//! for video (`4096D`) and audio (`2048D`) text conditioning (`clade:DES-419`).

use std::sync::Arc;

use half::bf16;

use crate::{
    core::precompute_1d_split_rope,
    dit::DitError,
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, MetalOps, MetalResidencySet, SafetensorsReader,
        ScratchArena,
    },
};

#[derive(Debug)]
struct ConnectorBlock {
    to_q: LinearWeight,
    to_k: LinearWeight,
    to_v: LinearWeight,
    to_out: LinearWeight,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    to_gate_logits: Option<LinearWeight>,
    ff_in: LinearWeight,
    ff_out: LinearWeight,
}

impl ConnectorBlock {
    fn add_to_residency(&self, res: &mut MetalResidencySet) {
        self.to_q.add_to_residency(res);
        self.to_k.add_to_residency(res);
        self.to_v.add_to_residency(res);
        self.to_out.add_to_residency(res);
        res.add_buffer(&self.q_norm);
        res.add_buffer(&self.k_norm);
        if let Some(g) = &self.to_gate_logits {
            g.add_to_residency(res);
        }
        self.ff_in.add_to_residency(res);
        self.ff_out.add_to_residency(res);
    }
}

/// 8-layer 1D Transformer connector refining Gemma 4 text embeddings for LTX-2.5 cross-attention.
#[derive(Debug)]
pub struct Embeddings1DConnector {
    dim: usize,
    heads: usize,
    head_dim: usize,
    norm_eps: f32,
    theta: f64,
    max_pos: f64,
    norm_output: bool,
    learnable_registers: Vec<bf16>,
    num_registers: usize,
    blocks: Vec<ConnectorBlock>,
}

impl Embeddings1DConnector {
    /// Loads a video or audio `Embeddings1DConnector` from `prefix` inside the DiT checkpoint.
    ///
    /// # Errors
    /// Returns [`DitError`] if tensors are missing or shapes mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        residency: &mut MetalResidencySet,
        prefix: &str,
        heads: usize,
        head_dim: usize,
        num_layers: usize,
        num_registers: usize,
        theta: f64,
        max_pos: f64,
        norm_eps: f32,
        norm_output: bool,
    ) -> Result<Self, DitError> {
        let dim = heads * head_dim;
        let reg_key = format!("{prefix}.learnable_registers");
        let reg_raw = reader.read_f32_vec(&reg_key)?;
        let learnable_registers: Vec<bf16> = reg_raw.into_iter().map(bf16::from_f32).collect();

        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let bp = format!("{prefix}.transformer_1d_blocks.{i}");
            let gate_key = format!("{bp}.attn1.to_gate_logits.weight");
            let to_gate_logits = if reader.contains(&gate_key) {
                Some(reader.load_linear(ctx, &format!("{bp}.attn1.to_gate_logits"))?)
            } else {
                None
            };
            let blk = ConnectorBlock {
                to_q: reader.load_linear(ctx, &format!("{bp}.attn1.to_q"))?,
                to_k: reader.load_linear(ctx, &format!("{bp}.attn1.to_k"))?,
                to_v: reader.load_linear(ctx, &format!("{bp}.attn1.to_v"))?,
                to_out: reader.load_linear(ctx, &format!("{bp}.attn1.to_out.0"))?,
                q_norm: reader.load_bf16_tensor(ctx, &format!("{bp}.attn1.q_norm.weight"))?,
                k_norm: reader.load_bf16_tensor(ctx, &format!("{bp}.attn1.k_norm.weight"))?,
                to_gate_logits,
                ff_in: reader.load_linear(ctx, &format!("{bp}.ff.net.0.proj"))?,
                ff_out: reader.load_linear(ctx, &format!("{bp}.ff.net.2"))?,
            };
            blk.add_to_residency(residency);
            blocks.push(blk);
        }

        Ok(Self {
            dim,
            heads,
            head_dim,
            norm_eps,
            theta,
            max_pos,
            norm_output,
            learnable_registers,
            num_registers,
            blocks,
        })
    }

    /// Runs register replacement + 8-layer 1D gated transformer on `[seq_len, dim]` BF16 features
    /// and returns a GPU [`MetalBuffer`] ready for DiT text cross-attention.
    ///
    /// # Errors
    /// Returns [`DitError`] on shape mismatch or Metal execution error.
    #[allow(clippy::cast_precision_loss)]
    pub fn forward(
        &self,
        ctx: &Arc<MetalContext>,
        ops: &MetalOps,
        features: &[bf16],
        attention_mask: &[u32],
    ) -> Result<MetalBuffer, DitError> {
        let seq_len = attention_mask.len();
        if seq_len == 0 || features.len() != seq_len * self.dim {
            return Err(DitError::Config(format!(
                "connector input mismatch: seq_len={seq_len}, dim={}, features={}",
                self.dim,
                features.len()
            )));
        }

        // Official LTX-2 `EmbeddingsProcessor._compute_right_pad_order`:
        // Move all valid tokens to the front `[0..n_valid)` (preserving relative order) and
        // push masked/padded slots to the right `[n_valid..seq_len)` before replacing them
        // with tiled `learnable_registers`.
        let mut h_init = vec![bf16::ZERO; seq_len * self.dim];
        let mut right_valid = vec![false; seq_len];
        let mut write_idx = 0usize;
        for (t, &valid) in attention_mask.iter().enumerate() {
            if valid != 0 {
                h_init[write_idx * self.dim..(write_idx + 1) * self.dim]
                    .copy_from_slice(&features[t * self.dim..(t + 1) * self.dim]);
                right_valid[write_idx] = true;
                write_idx += 1;
            }
        }
        if self.num_registers > 0 && self.learnable_registers.len() == self.num_registers * self.dim
        {
            for (t, &is_valid) in right_valid.iter().enumerate() {
                if !is_valid {
                    let reg_row = t % self.num_registers;
                    h_init[t * self.dim..(t + 1) * self.dim].copy_from_slice(
                        &self.learnable_registers[reg_row * self.dim..(reg_row + 1) * self.dim],
                    );
                }
            }
        }

        let positions: Vec<f64> = (0..seq_len).map(|i| i as f64).collect();
        let rope = precompute_1d_split_rope(&positions, self.theta, self.max_pos, self.dim)?;
        let cos_buf = ctx.buffer_from_slice(&rope.cos)?;
        let sin_buf = ctx.buffer_from_slice(&rope.sin)?;

        let hidden = ctx.buffer_from_slice(&h_init)?;
        let ff_dim = self
            .blocks
            .first()
            .map_or(self.dim * 4, |b| b.ff_in.out_features());
        let arena = ScratchArena::new(
            ctx,
            seq_len * (self.dim * 16 + ff_dim * 4 + self.heads) * 2 + 8 * 1024 * 1024,
        )?;
        let attn_scale = 1.0_f32 / (self.head_dim as f32).sqrt();

        for blk in &self.blocks {
            arena.reset();
            let batch = ctx.begin_unretained_batch()?;

            // 1. Pre-attn parameter-free RMSNorm
            let norm_h = arena.alloc_elems::<bf16>(seq_len * self.dim)?;
            ops.rmsnorm(
                &batch,
                hidden.as_slice(),
                None,
                norm_h,
                seq_len,
                self.dim,
                self.norm_eps,
            )?;
            ops.barrier(&batch);

            // 2. Q/K/V projections (share single Block-FWHT rotation when ConvRot matches)
            let q_buf = arena.alloc_elems::<bf16>(seq_len * self.dim)?;
            let k_buf = arena.alloc_elems::<bf16>(seq_len * self.dim)?;
            let v_buf = arena.alloc_elems::<bf16>(seq_len * self.dim)?;
            if let Some(g) = blk.to_q.convrot_group_size()
                && blk.to_k.convrot_group_size() == Some(g)
                && blk.to_v.convrot_group_size() == Some(g)
            {
                let rot = arena.alloc_elems::<bf16>(seq_len * self.dim)?;
                ops.fwht_block(&batch, norm_h, rot, seq_len, self.dim, g)?;
                ops.barrier(&batch);
                ops.linear_pre_rotated(&batch, rot, &blk.to_q, q_buf, seq_len)?;
                ops.linear_pre_rotated(&batch, rot, &blk.to_k, k_buf, seq_len)?;
                ops.linear_pre_rotated(&batch, rot, &blk.to_v, v_buf, seq_len)?;
            } else {
                ops.linear(&batch, &arena, norm_h, &blk.to_q, q_buf, seq_len)?;
                ops.linear(&batch, &arena, norm_h, &blk.to_k, k_buf, seq_len)?;
                ops.linear(&batch, &arena, norm_h, &blk.to_v, v_buf, seq_len)?;
            }
            ops.barrier(&batch);

            // 3. Full-inner-dim QK-RMSNorm + 1D Split-RoPE
            ops.rmsnorm(
                &batch,
                q_buf,
                Some(blk.q_norm.as_slice()),
                q_buf,
                seq_len,
                self.dim,
                self.norm_eps,
            )?;
            ops.rmsnorm(
                &batch,
                k_buf,
                Some(blk.k_norm.as_slice()),
                k_buf,
                seq_len,
                self.dim,
                self.norm_eps,
            )?;
            ops.barrier(&batch);

            ops.apply_split_rope(
                &batch,
                q_buf,
                cos_buf.as_slice(),
                sin_buf.as_slice(),
                seq_len,
                self.heads,
                self.head_dim,
            )?;
            ops.apply_split_rope(
                &batch,
                k_buf,
                cos_buf.as_slice(),
                sin_buf.as_slice(),
                seq_len,
                self.heads,
                self.head_dim,
            )?;
            ops.barrier(&batch);

            // 4. Bidirectional FlashAttention + optional Gated Attention + to_out + residual
            let attn_out = arena.alloc_elems::<bf16>(seq_len * self.dim)?;
            ops.flash_sdpa(
                &batch,
                q_buf,
                k_buf,
                v_buf,
                attn_out,
                seq_len,
                seq_len,
                self.heads,
                self.heads,
                self.head_dim,
                attn_scale,
                false,
            )?;
            ops.barrier(&batch);

            if let Some(gate_w) = &blk.to_gate_logits {
                let gate_logits = arena.alloc_elems::<bf16>(seq_len * self.heads)?;
                ops.linear(&batch, &arena, norm_h, gate_w, gate_logits, seq_len)?;
                ops.barrier(&batch);
                ops.apply_attn_gate(
                    &batch,
                    attn_out,
                    gate_logits,
                    seq_len,
                    self.heads,
                    self.head_dim,
                )?;
                ops.barrier(&batch);
            }

            let proj_out = arena.alloc_elems::<bf16>(seq_len * self.dim)?;
            ops.linear(&batch, &arena, attn_out, &blk.to_out, proj_out, seq_len)?;
            ops.barrier(&batch);
            ops.add_scaled(
                &batch,
                hidden.as_slice(),
                proj_out,
                hidden.as_slice(),
                seq_len * self.dim,
                1.0,
            )?;
            ops.barrier(&batch);

            // 5. FFN: RMSNorm -> ff_in -> GELU-approx -> ff_out -> residual
            ops.rmsnorm(
                &batch,
                hidden.as_slice(),
                None,
                norm_h,
                seq_len,
                self.dim,
                self.norm_eps,
            )?;
            ops.barrier(&batch);
            let ff_mid = arena.alloc_elems::<bf16>(seq_len * ff_dim)?;
            ops.linear(&batch, &arena, norm_h, &blk.ff_in, ff_mid, seq_len)?;
            ops.barrier(&batch);
            ops.gelu_approx(&batch, ff_mid, ff_mid, seq_len * ff_dim)?;
            ops.barrier(&batch);
            ops.linear(&batch, &arena, ff_mid, &blk.ff_out, proj_out, seq_len)?;
            ops.barrier(&batch);
            ops.add_scaled(
                &batch,
                hidden.as_slice(),
                proj_out,
                hidden.as_slice(),
                seq_len * self.dim,
                1.0,
            )?;
            batch.commit_and_wait()?;
        }

        if self.norm_output {
            let batch = ctx.begin_unretained_batch()?;
            ops.rmsnorm(
                &batch,
                hidden.as_slice(),
                None,
                hidden.as_slice(),
                seq_len,
                self.dim,
                self.norm_eps,
            )?;
            batch.commit_and_wait()?;
        }

        Ok(hidden)
    }
}
