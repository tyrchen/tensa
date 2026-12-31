//! Wan 2.2 custom Metal / CUDA compute kernel dispatchers (`WanGpu` op methods).
#![forbid(unsafe_code)]

use super::{BufferSlice, ScopedBatch, SharedBuffer, WanConv3dParams, WanGpu, WanIm2Col3dParams};
use crate::core::error::{Result, WanError};

impl WanGpu {
    /// Encodes `wan_layernorm_bf16` over `[rows, d_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: Option<&SharedBuffer>,
        bias: Option<&SharedBuffer>,
        out: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(d_dim)
            .map_err(|_| WanError::InvalidInput("d_dim overflows u32".to_owned()))?;
        let (w_buf, b_buf, has_affine) = match (weight, bias) {
            (Some(w), Some(b)) => (w, b, 1u32),
            _ => (&self.dummy_buf, &self.dummy_buf, 0u32),
        };
        batch.set_pipeline(&self.layernorm_bf16);
        batch.set_slice(0, x);
        batch.set_buffer(1, w_buf, 0);
        batch.set_buffer(2, b_buf, 0);
        batch.set_slice(3, out);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &eps);
        batch.set_bytes(6, &has_affine);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes fused AdaLN-Zero `LayerNorm(x) * (1 + scale) + shift` over `[rows, d_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(d_dim)
            .map_err(|_| WanError::InvalidInput("d_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.adaln_modulate_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, shift);
        batch.set_slice(2, scale);
        batch.set_slice(3, out);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes in-place gated residual `x += gate * h` over `[rows, d_dim]`.
    pub fn gate_residual_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        h: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
    ) -> Result<()> {
        let total = rows.saturating_mul(d_dim);
        if total == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(d_dim)
            .map_err(|_| WanError::InvalidInput("d_dim overflows u32".to_owned()))?;
        let t_u = u32::try_from(total)
            .map_err(|_| WanError::InvalidInput("total overflows u32".to_owned()))?;
        let vec_threads = total.div_ceil(4);
        batch.set_pipeline(&self.gate_residual_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, h);
        batch.set_slice(2, gate);
        batch.set_bytes(3, &d_u);
        batch.set_bytes(4, &t_u);
        batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        Ok(())
    }

    /// Encodes RMSNorm over `[rows, d_dim]` with BF16 weight `[d_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        out: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        self.ops
            .rmsnorm_bf16(batch, x, weight, out, rows, d_dim, eps)?;
        Ok(())
    }

    /// Applies 3D factorized RoPE in-place on `[seq_len, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cos_tbl: &SharedBuffer,
        sin_tbl: &SharedBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total_pairs = seq_len * num_heads * (head_dim / 2);
        if total_pairs == 0 {
            return Ok(());
        }
        let h_u = u32::try_from(num_heads)
            .map_err(|_| WanError::InvalidInput("num_heads overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| WanError::InvalidInput("head_dim overflows u32".to_owned()))?;
        let p_u = u32::try_from(total_pairs)
            .map_err(|_| WanError::InvalidInput("total_pairs overflows u32".to_owned()))?;
        batch.set_pipeline(&self.rope_3d_bf16);
        batch.set_slice(0, x);
        batch.set_buffer(1, cos_tbl, 0);
        batch.set_buffer(2, sin_tbl, 0);
        batch.set_bytes(3, &h_u);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &p_u);
        batch.dispatch_threads((total_pairs, 1, 1), (256.min(total_pairs), 1, 1));
        Ok(())
    }

    /// Encodes online-softmax SDPA for `[l_q, num_heads, head_dim]` × `[l_k, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        key_mask: Option<&SharedBuffer>,
        rel_bias: Option<&SharedBuffer>,
        out: BufferSlice<'_>,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if l_q == 0 || l_k == 0 || num_heads == 0 {
            return Ok(());
        }
        if head_dim > 128 {
            return Err(WanError::InvalidInput(format!(
                "wan_sdpa_bf16 supports head_dim <= 128, got {head_dim}"
            )));
        }
        let lq_u = u32::try_from(l_q)
            .map_err(|_| WanError::InvalidInput("l_q overflows u32".to_owned()))?;
        let lk_u = u32::try_from(l_k)
            .map_err(|_| WanError::InvalidInput("l_k overflows u32".to_owned()))?;
        let nh_u = u32::try_from(num_heads)
            .map_err(|_| WanError::InvalidInput("num_heads overflows u32".to_owned()))?;
        let hd_u = u32::try_from(head_dim)
            .map_err(|_| WanError::InvalidInput("head_dim overflows u32".to_owned()))?;

        // Fast FlashAttention-2 Tensor Core / simdgroup_matrix path for unmasked Wan DiT SDPA.
        #[cfg(feature = "cuda")]
        let head_dim_ok = head_dim == 64 || head_dim == 128;
        #[cfg(not(feature = "cuda"))]
        let head_dim_ok = head_dim.is_multiple_of(16) && (64..=128).contains(&head_dim);
        let use_fa2 = key_mask.is_none()
            && rel_bias.is_none()
            && head_dim_ok
            && (l_q >= 16 || l_k >= 32)
            && self.ops.supports_nax();
        if use_fa2 {
            #[cfg(feature = "cuda")]
            let bq = 64usize;
            #[cfg(not(feature = "cuda"))]
            let bq = 32usize;
            batch.set_pipeline(&self.sdpa_fa2_bf16);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &lq_u);
            batch.set_bytes(5, &lk_u);
            batch.set_bytes(6, &nh_u);
            batch.set_bytes(7, &hd_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((num_heads, l_q.div_ceil(bq), 1), (128, 1, 1));
            return Ok(());
        }

        let (mask_buf, has_mask) = match key_mask {
            Some(m) => (m, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let (rb_buf, has_rb) = match rel_bias {
            Some(r) => (r, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        batch.set_pipeline(&self.sdpa_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_buffer(3, mask_buf, 0);
        batch.set_buffer(4, rb_buf, 0);
        batch.set_slice(5, out);
        batch.set_bytes(6, &lq_u);
        batch.set_bytes(7, &lk_u);
        batch.set_bytes(8, &nh_u);
        batch.set_bytes(9, &hd_u);
        batch.set_bytes(10, &scale);
        batch.set_bytes(11, &has_mask);
        batch.set_bytes(12, &has_rb);
        batch.dispatch_threadgroups((num_heads, l_q.div_ceil(4), 1), (128, 1, 1));
        Ok(())
    }

    /// Encodes `GELU(approximate="tanh")` in BF16.
    pub fn gelu_tanh_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        let vec_threads = count.div_ceil(4);
        batch.set_pipeline(&self.gelu_tanh_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &c_u);
        batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        Ok(())
    }

    /// Encodes UMT5 gated GELU `GELU(tanh)(a) * b` in BF16.
    pub fn gated_gelu_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        let vec_threads = count.div_ceil(4);
        batch.set_pipeline(&self.gated_gelu_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, out);
        batch.set_bytes(3, &c_u);
        batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        Ok(())
    }

    /// Encodes elementwise `dst = a + b` in BF16.
    pub fn add_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.ops.add_scaled_bf16(batch, a, b, dst, 1.0, count)?;
        Ok(())
    }

    /// Encodes Wan 3D VAE Channel RMSNorm over `[channels, spatial_total]`.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_rmsnorm_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        gamma: &SharedBuffer,
        out: BufferSlice<'_>,
        channels: usize,
        spatial_total: usize,
        eps: f32,
    ) -> Result<()> {
        if channels == 0 || spatial_total == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(channels)
            .map_err(|_| WanError::InvalidInput("channels overflows u32".to_owned()))?;
        let s_u = u32::try_from(spatial_total)
            .map_err(|_| WanError::InvalidInput("spatial_total overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_rmsnorm_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, gamma, 0);
        batch.set_slice(2, out);
        batch.set_bytes(3, &c_u);
        batch.set_bytes(4, &s_u);
        batch.set_bytes(5, &eps);
        batch.dispatch_threadgroups((spatial_total, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE elementwise SiLU in FP32.
    pub fn vae_silu_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_silu_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &c_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE elementwise FP32 add `dst = a + b`.
    pub fn vae_add_f32(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_add_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &c_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE 2× spatial nearest-neighbor upsampling.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_upsample2d_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        channels: usize,
        t_dim: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<()> {
        let total = channels * t_dim * (h_in * 2) * (w_in * 2);
        if total == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(channels)
            .map_err(|_| WanError::InvalidInput("channels overflows u32".to_owned()))?;
        let t_u = u32::try_from(t_dim)
            .map_err(|_| WanError::InvalidInput("t_dim overflows u32".to_owned()))?;
        let h_u = u32::try_from(h_in)
            .map_err(|_| WanError::InvalidInput("h_in overflows u32".to_owned()))?;
        let w_u = u32::try_from(w_in)
            .map_err(|_| WanError::InvalidInput("w_in overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_upsample2d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &c_u);
        batch.set_bytes(3, &t_u);
        batch.set_bytes(4, &h_u);
        batch.set_bytes(5, &w_u);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE causal 3D convolution in FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_conv3d_causal_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<&SharedBuffer>,
        weight: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        out: BufferSlice<'_>,
        params: WanConv3dParams,
    ) -> Result<()> {
        let total = (params.c_out as usize)
            * (params.t_out as usize)
            * (params.h_out as usize)
            * (params.w_out as usize);
        if total == 0 {
            return Ok(());
        }
        let cache_buf = cache.unwrap_or(&self.dummy_buf);
        let bias_buf = bias.unwrap_or(&self.dummy_buf);
        batch.set_pipeline(&self.vae_conv3d_causal_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, cache_buf, 0);
        batch.set_buffer(2, weight, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, out);
        batch.set_bytes(5, &params);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes channel-last (`[T, H, W, C]` BF16) causal 3D im2col gather into `cols`.
    pub fn im2col_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<&SharedBuffer>,
        cols: BufferSlice<'_>,
        params: WanIm2Col3dParams,
    ) -> Result<()> {
        let total = (params.strip_rows as usize)
            * (params.kt as usize)
            * (params.kh as usize)
            * (params.kw as usize)
            * (params.c_in as usize);
        if total == 0 {
            return Ok(());
        }
        let cache_buf = cache.unwrap_or(&self.dummy_buf);
        let use_vec8 = params.c_in.is_multiple_of(8)
            && x.offset().is_multiple_of(16)
            && cols.offset().is_multiple_of(16);
        if use_vec8 {
            let total8 = total / 8;
            batch.set_pipeline(&self.im2col_3d_vec8_bf16);
            batch.set_slice(0, x);
            batch.set_buffer(1, cache_buf, 0);
            batch.set_slice(2, cols);
            batch.set_bytes(3, &params);
            batch.dispatch_threads((total8, 1, 1), (256.min(total8), 1, 1));
        } else {
            batch.set_pipeline(&self.im2col_3d_bf16);
            batch.set_slice(0, x);
            batch.set_buffer(1, cache_buf, 0);
            batch.set_slice(2, cols);
            batch.set_bytes(3, &params);
            batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        }
        Ok(())
    }

    /// Encodes nearest-neighbor 2× spatial upsampling in channel-last `[T, H, W, C]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_2x_nhwc_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_dim: usize,
        h_in: usize,
        w_in: usize,
        c_dim: usize,
    ) -> Result<()> {
        let total = t_dim * (h_in * 2) * (w_in * 2) * c_dim;
        if total == 0 {
            return Ok(());
        }
        let t_u = u32::try_from(t_dim)
            .map_err(|_| WanError::InvalidInput("t_dim overflows u32".to_owned()))?;
        let h_u = u32::try_from(h_in)
            .map_err(|_| WanError::InvalidInput("h_in overflows u32".to_owned()))?;
        let w_u = u32::try_from(w_in)
            .map_err(|_| WanError::InvalidInput("w_in overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| WanError::InvalidInput("c_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.upsample_2x_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &t_u);
        batch.set_bytes(3, &h_u);
        batch.set_bytes(4, &w_u);
        batch.set_bytes(5, &c_u);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes temporal 2× unshuffle `[T, H, W, 2*C] -> [2*T, H, W, C]` in BF16.
    pub fn time_unshuffle_2x_nhwc_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_in: usize,
        hw: usize,
        c_dim: usize,
    ) -> Result<()> {
        let total = t_in * 2 * hw * c_dim;
        if total == 0 {
            return Ok(());
        }
        let t_u = u32::try_from(t_in)
            .map_err(|_| WanError::InvalidInput("t_in overflows u32".to_owned()))?;
        let hw_u =
            u32::try_from(hw).map_err(|_| WanError::InvalidInput("hw overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| WanError::InvalidInput("c_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.time_unshuffle_2x_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &t_u);
        batch.set_bytes(3, &hw_u);
        batch.set_bytes(4, &c_u);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes single-head spatial self-attention for Wan 3D VAE middle block (`c <= 1024`).
    pub fn vae_attn_bf16(
        &self,
        batch: &ScopedBatch,
        qkv: BufferSlice<'_>,
        out: BufferSlice<'_>,
        hw: usize,
        c_dim: usize,
    ) -> Result<()> {
        if hw == 0 || c_dim == 0 {
            return Ok(());
        }
        if c_dim > 1024 {
            return Err(WanError::InvalidInput(format!(
                "wan_vae_attn_bf16 supports c_dim <= 1024, got {c_dim}"
            )));
        }
        let hw_u =
            u32::try_from(hw).map_err(|_| WanError::InvalidInput("hw overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| WanError::InvalidInput("c_dim overflows u32".to_owned()))?;
        let scale = (c_dim as f32).sqrt().recip();
        #[cfg(feature = "cuda")]
        if c_dim.is_multiple_of(128) && hw >= 64 && self.ops.supports_nax() {
            batch.set_pipeline(&self.vae_attn_fa2_bf16);
            batch.set_slice(0, qkv);
            batch.set_slice(1, out);
            batch.set_bytes(2, &hw_u);
            batch.set_bytes(3, &c_u);
            batch.set_bytes(4, &scale);
            batch.dispatch_threadgroups((hw.div_ceil(64), c_dim / 128, 1), (128, 1, 1));
            return Ok(());
        }
        batch.set_pipeline(&self.vae_attn_bf16);
        batch.set_slice(0, qkv);
        batch.set_slice(1, out);
        batch.set_bytes(2, &hw_u);
        batch.set_bytes(3, &c_u);
        batch.set_bytes(4, &scale);
        batch.dispatch_threadgroups((hw.div_ceil(4), 1, 1), (128, 1, 1));
        Ok(())
    }

    /// Encodes a device-to-device copy of `count` 16-bit elements (`count * 2` bytes) from `src`
    /// to `dst` using 128-bit vectorized loads/stores when 16-byte aligned.
    ///
    /// # Errors
    /// Returns [`WanError::InvalidInput`] if `count` overflows `u64`.
    pub fn copy_u16(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let count_u = u64::try_from(count)
            .map_err(|_| WanError::InvalidInput("copy_u16 count overflows u64".to_owned()))?;
        let vec8_threads = count.div_ceil(8);
        batch.set_pipeline(&self.copy_u16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &count_u);
        batch.dispatch_threads((vec8_threads, 1, 1), (256.min(vec8_threads), 1, 1));
        Ok(())
    }
}
