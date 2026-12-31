//! Normalization, embedding, RoPE, gated activation, sampling, and row utility kernels.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{
    BiasBwdParams, CopyRowsParams, EmbedBwdParams, GatedSplitBwdParams, RmsNormBwdParams,
    RopeBwdParams, SampleTopKTopPParams, SharedTrainOps,
};

impl<B: Backend> SharedTrainOps<B> {
    /// Encodes RMSNorm backward (`dx = beta * dx + rmsnorm_bwd(x, w, dy)`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        s: usize,
        d: usize,
        has_weight: bool,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = RmsNormBwdParams {
            s: s as u32,
            d: d as u32,
            has_weight: u32::from(has_weight),
            eps,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.rmsnorm_bwd_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((1, s, 1), (256, 1, 1))
    }

    /// Computes per-row FP32 inverse RMS `inv_rms_out[s] = rsqrt(mean(x[s]^2) + eps)` for
    /// zero-atomic [`Self::rmsnorm_bwd_dw_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn rmsnorm_inv_rms_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        inv_rms_out: B::View<'_>,
        s: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = RmsNormBwdParams {
            s: s as u32,
            d: d as u32,
            has_weight: 0,
            eps,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.rmsnorm_inv_rms_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, inv_rms_out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, s, 1), (256, 1, 1))
    }

    /// Encodes zero-atomic deterministic RMSNorm weight gradient:
    /// `dw_f32[j] = beta * dw_f32[j] + sum_{r=0..s-1} dy[r, j] * x[r, j] * inv_rms[r]`.
    ///
    /// Caller must run [`Self::rmsnorm_inv_rms_bf16`] (followed by a barrier in concurrent
    /// batches) to populate `inv_rms`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn rmsnorm_bwd_dw_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        inv_rms: B::View<'_>,
        dw_f32: B::View<'_>,
        s: usize,
        d: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = RmsNormBwdParams {
            s: s as u32,
            d: d as u32,
            has_weight: 1,
            eps,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.rmsnorm_bwd_dw_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, inv_rms)?;
        enc.set_buffer(3, dw_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((d, 1, 1), (64, 1, 1))
    }

    /// Encodes zero-atomic deterministic row-sum bias gradient:
    /// `db_f32[c] = beta * db_f32[c] + sum_{r=0..rows-1} dy[r, c]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn bias_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        db_f32: B::View<'_>,
        rows: usize,
        cols: usize,
        beta: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = BiasBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.bias_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, db_f32)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((cols, 1, 1), (64, 1, 1))
    }

    /// Encodes zero-atomic deterministic embedding scatter-add backward:
    /// `d_table_f32[ids[s], d] += scale * dy[s, d]` for `0 <= ids[s] < vocab_size`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn embed_bwd_scatter_add_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ids_i32: B::View<'_>,
        dy: B::View<'_>,
        d_table_f32: B::View<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        if seq_len == 0 || embed_dim == 0 || vocab_size == 0 {
            return Ok(());
        }
        let params = EmbedBwdParams {
            seq_len: seq_len as u32,
            embed_dim: embed_dim as u32,
            vocab_size: vocab_size as u32,
            scale,
        };
        enc.set_kernel(&self.embed_bwd_scatter_add_f32)?;
        enc.set_buffer(0, ids_i32)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, d_table_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((embed_dim, 1, 1), (embed_dim.min(256), 1, 1))
    }

    /// Encodes inverse half-split RoPE backward on `[S, H, head_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim` is odd.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        dx: B::View<'_>,
        s: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "rope_bwd_bf16",
                reason: format!("requires even head_dim, got {head_dim}"),
            });
        }
        if s == 0 || heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let params = RopeBwdParams {
            s: s as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            _pad: 0,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_bwd_bf16)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, pos_ids)?;
        enc.set_buffer(2, cos_tbl)?;
        enc.set_buffer(3, sin_tbl)?;
        enc.set_buffer(4, dx)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((half_d, heads, s), (half_d.min(64), 1, 1))
    }

    /// Encodes fused split-GeGLU (`gelu_pytorch_tanh`) backward (`[M, 2*inter]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    pub fn geglu_split_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up: B::View<'_>,
        dy: B::View<'_>,
        d_gate_up: B::View<'_>,
        m: usize,
        inter: usize,
    ) -> Result<()> {
        if m == 0 || inter == 0 {
            return Ok(());
        }
        let params = GatedSplitBwdParams {
            m: m as u32,
            inter: inter as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.geglu_split_bwd_bf16)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, d_gate_up)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((inter, m, 1), (inter.min(256), 1, 1))
    }

    /// Encodes fused split-SwiGLU (`silu`) backward (`[M, 2*inter]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    pub fn swiglu_split_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up: B::View<'_>,
        dy: B::View<'_>,
        d_gate_up: B::View<'_>,
        m: usize,
        inter: usize,
    ) -> Result<()> {
        if m == 0 || inter == 0 {
            return Ok(());
        }
        let params = GatedSplitBwdParams {
            m: m as u32,
            inter: inter as u32,
            _pad0: 0,
            _pad1: 0,
        };
        if inter.is_multiple_of(4)
            && let Some(vec4) = &self.swiglu_split_bwd_vec4_bf16
        {
            let inter4 = inter / 4;
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, gate_up)?;
            enc.set_buffer(1, dy)?;
            enc.set_buffer(2, d_gate_up)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threads((inter4, m, 1), (inter4.min(256), 1, 1));
        }
        enc.set_kernel(&self.swiglu_split_bwd_bf16)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, d_gate_up)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((inter, m, 1), (inter.min(256), 1, 1))
    }

    /// Encodes BF16 token embedding lookup `out[r, c] = table[ids[r], c] * scale`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn embed_lookup_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ids_i32: B::View<'_>,
        table: B::View<'_>,
        out: B::View<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        if seq_len == 0 || embed_dim == 0 {
            return Ok(());
        }
        let s_u = seq_len as u32;
        let d_u = embed_dim as u32;
        let v_u = vocab_size as u32;
        enc.set_kernel(&self.embed_lookup_bf16)?;
        enc.set_buffer(0, ids_i32)?;
        enc.set_buffer(1, table)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &s_u)?;
        enc.set_bytes(4, &d_u)?;
        enc.set_bytes(5, &v_u)?;
        enc.set_bytes(6, &scale)?;
        enc.dispatch_threads((embed_dim, seq_len, 1), (embed_dim.min(256), 1, 1))
    }

    /// Encodes per-row weighted RMSNorm forward `y = weight * rmsnorm(x, eps)`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn rmsnorm_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let d_u = d_dim as u32;
        enc.set_kernel(&self.rmsnorm_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, weight)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &d_u)?;
        enc.set_bytes(4, &eps)?;
        let tg = if d_dim <= 64 {
            64
        } else if d_dim <= 128 {
            128
        } else {
            256
        };
        enc.dispatch_threadgroups((rows, 1, 1), (tg, 1, 1))
    }

    /// Encodes fused residual add + weighted RMSNorm forward:
    /// `res_out = a + scale * b`, `norm_out = weight * rmsnorm(res_out, eps)`.
    ///
    /// Falls back to `add_scaled_bf16` + `encoder_barrier` + `rmsnorm_bf16` on backends that do
    /// not provide `add_rmsnorm_bf16`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn add_rmsnorm_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        weight: B::View<'_>,
        res_out: B::View<'_>,
        norm_out: B::View<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        if let Some(k_fused) = &self.add_rmsnorm_bf16 {
            let d_u = d_dim as u32;
            enc.set_kernel(k_fused)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, weight)?;
            enc.set_buffer(3, res_out)?;
            enc.set_buffer(4, norm_out)?;
            enc.set_bytes(5, &scale)?;
            enc.set_bytes(6, &d_u)?;
            enc.set_bytes(7, &eps)?;
            let tg = if d_dim <= 64 {
                64
            } else if d_dim <= 128 {
                128
            } else {
                256
            };
            return enc.dispatch_threadgroups((rows, 1, 1), (tg, 1, 1));
        }
        self.add_scaled_bf16(enc, a, b, B::reborrow(res_out), scale, rows * d_dim)?;
        enc.encoder_barrier()?;
        self.rmsnorm_bf16(enc, res_out, weight, norm_out, rows, d_dim, eps)
    }

    /// Encodes fused split SwiGLU forward from concatenated `[rows, 2*inter]` Gate+Up buffer.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn swiglu_split_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let r_u = rows as u32;
        let i_u = inter as u32;
        if inter.is_multiple_of(4)
            && let Some(vec4) = &self.swiglu_split_vec4_bf16
        {
            let inter4 = inter / 4;
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, gate_up)?;
            enc.set_buffer(1, out)?;
            enc.set_bytes(2, &r_u)?;
            enc.set_bytes(3, &i_u)?;
            return enc.dispatch_threads((inter4, rows, 1), (inter4.min(256), 1, 1));
        }
        enc.set_kernel(&self.swiglu_split_bf16)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &r_u)?;
        enc.set_bytes(3, &i_u)?;
        enc.dispatch_threads((inter, rows, 1), (inter.min(256), 1, 1))
    }

    /// Encodes separate-buffer SwiGLU forward `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn swiglu_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.swiglu_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes separate-buffer SwiGLU backward `(d_gate, d_up)` from `(gate, up, dy)`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn swiglu_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        dy: B::View<'_>,
        d_gate: B::View<'_>,
        d_up: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.swiglu_bwd_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, d_gate)?;
        enc.set_buffer(4, d_up)?;
        enc.set_bytes(5, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes separate-buffer GeGLU forward `out[i] = gelu_tanh(gate[i]) * up[i]` (Gemma 2 / 3).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn geglu_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.geglu_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes separate-buffer GeGLU backward `(d_gate, d_up)` from `(gate, up, dy)` (Gemma 2 / 3).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn geglu_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        dy: B::View<'_>,
        d_gate: B::View<'_>,
        d_up: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.geglu_bwd_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, d_gate)?;
        enc.set_buffer(4, d_up)?;
        enc.set_bytes(5, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes elementwise FP32 -> BF16 cast (`dst[i] = bf16(src[i])`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn f32_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        if let Some(vec4) = &self.f32_to_bf16_vec4 {
            let n8 = count.div_ceil(8);
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, src)?;
            enc.set_buffer(1, dst)?;
            enc.set_bytes(2, &c_u)?;
            return enc.dispatch_threads((n8, 1, 1), (n8.min(256), 1, 1));
        }
        enc.set_kernel(&self.f32_to_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes `dst[i] = a[i] + scale * b[i]` in BF16 (may alias `a` or `b`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_scaled_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        dst: B::View<'_>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        if let Some(vec8) = &self.add_scaled_vec8_bf16 {
            let n8 = count.div_ceil(8);
            enc.set_kernel(vec8)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, dst)?;
            enc.set_bytes(3, &scale)?;
            enc.set_bytes(4, &c_u)?;
            return enc.dispatch_threads((n8, 1, 1), (n8.min(256), 1, 1));
        }
        enc.set_kernel(&self.add_scaled_bf16)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, dst)?;
        enc.set_bytes(3, &scale)?;
        enc.set_bytes(4, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes forward half-split RoPE (`y0 = x0*c - x1*sn`, `y1 = x1*c + x0*sn`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim` is odd or zero.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn rope_fwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        y: B::View<'_>,
        s: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "rope_fwd_bf16",
                reason: format!("head_dim must be positive and even, got {head_dim}"),
            });
        }
        if s == 0 || heads == 0 {
            return Ok(());
        }
        let params = RopeBwdParams {
            s: s as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            _pad: 0,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_fwd_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, pos_ids)?;
        enc.set_buffer(2, cos_tbl)?;
        enc.set_buffer(3, sin_tbl)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((half_d, heads, s), (half_d.min(64), heads.min(4), 1))
    }

    /// Encodes on-GPU batched Top-K / Top-P categorical sampling over BF16 logits `[batch, vocab]`,
    /// writing compact `(token_id, logprob, entropy)` per sequence with zero `[B, V]` logits D2H.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `vocab == 0` or `temperature < 0` or non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_top_k_top_p_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        u_vals: B::View<'_>,
        out_tokens: B::View<'_>,
        out_logprobs: B::View<'_>,
        out_entropies: B::View<'_>,
        params: &SampleTopKTopPParams,
    ) -> Result<()> {
        if params.vocab == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "sample_top_k_top_p_bf16",
                reason: "vocab must be >= 1".to_owned(),
            });
        }
        if !params.temperature.is_finite() || params.temperature < 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "sample_top_k_top_p_bf16",
                reason: format!(
                    "temperature must be finite >= 0, got {}",
                    params.temperature
                ),
            });
        }
        if params.batch == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.sample_top_k_top_p_bf16)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, u_vals)?;
        enc.set_buffer(2, out_tokens)?;
        enc.set_buffer(3, out_logprobs)?;
        enc.set_buffer(4, out_entropies)?;
        enc.set_bytes(5, params)?;
        enc.dispatch_threadgroups((params.batch as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes in-place row-wise BF16 bias addition `y[r, c] += bias[c]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn bias_add_rows_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        y: B::View<'_>,
        bias: B::View<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let r_u = rows as u32;
        let c_u = cols as u32;
        enc.set_kernel(&self.bias_add_rows_bf16)?;
        enc.set_buffer(0, y)?;
        enc.set_buffer(1, bias)?;
        enc.set_bytes(2, &r_u)?;
        enc.set_bytes(3, &c_u)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(256), 1, 1))
    }

    /// Encodes GPU buffer zeroing of `count` `u32` words.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn zero_u32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.zero_u32)?;
        enc.set_buffer(0, dst)?;
        enc.set_bytes(1, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes contiguous BF16 row copy `dst[dst_row_off..] = src[src_row_off..]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn copy_rows_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: usize,
        cols: usize,
        src_row_off: usize,
        dst_row_off: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = CopyRowsParams {
            rows: rows as u32,
            cols: cols as u32,
            src_row_off: src_row_off as u32,
            dst_row_off: dst_row_off as u32,
        };
        enc.set_kernel(&self.copy_rows_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(256), 1, 1))
    }
}
