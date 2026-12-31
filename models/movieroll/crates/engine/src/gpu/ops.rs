//! Extended GPU kernel dispatchers and `SafetensorsRepo` BF16 weight upload helpers for
//! `Qwen2.5-VL-7B`, `ByT5-small`, `AutoencoderKLConv3D`, and `GpuMovieRollDit`.
#![forbid(unsafe_code)]

use tensa_core::SafetensorsRepo;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, ScopedBatch, SharedBuffer},
};

impl MovieRollGpu {
    /// Streams a tensor from `repo` (`BF16`, `F16`, or `F32`) directly into a GPU `BF16` buffer.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] if the tensor is missing or cannot be converted/uploaded.
    pub fn load_bf16_tensor(&self, repo: &SafetensorsRepo, name: &str) -> Result<SharedBuffer> {
        let inner = repo.load_bf16_converting(self.rt.backend(), name)?;
        Ok(SharedBuffer::from_inner(inner))
    }

    /// Streams a dense linear layer (`{prefix}.weight` + optional `{prefix}.bias`) from `repo`
    /// into a BF16 [`GpuLinear`] on device, validating dimensions `[out_features, in_features]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on missing weight, shape mismatch, or GPU allocation failure.
    pub fn load_gpu_linear_from_repo(
        &self,
        repo: &SafetensorsRepo,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        require_bias: bool,
    ) -> Result<GpuLinear> {
        let w_key = format!("{prefix}.weight");
        let meta = repo
            .meta(&w_key)
            .ok_or_else(|| MovieRollError::Weight(format!("missing tensor `{w_key}`")))?;
        let total_elems: usize = meta.shape.iter().product();
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| MovieRollError::Weight(format!("shape overflow for `{w_key}`")))?;
        if total_elems != expected {
            return Err(MovieRollError::Weight(format!(
                "tensor `{w_key}` shape {:?} ({total_elems} elems) != [{out_features}, \
                 {in_features}]",
                meta.shape
            )));
        }
        let w_buf = self.load_bf16_tensor(repo, &w_key)?;
        let b_key = format!("{prefix}.bias");
        let bias = if repo.contains(&b_key) {
            let b_meta = repo
                .meta(&b_key)
                .ok_or_else(|| MovieRollError::Weight(format!("missing bias meta `{b_key}`")))?;
            let b_elems: usize = b_meta.shape.iter().product();
            if b_elems != out_features {
                return Err(MovieRollError::Weight(format!(
                    "bias `{b_key}` shape {:?} ({b_elems} elems) != [{out_features}]",
                    b_meta.shape
                )));
            }
            Some(self.load_bf16_tensor(repo, &b_key)?)
        } else if require_bias {
            return Err(MovieRollError::Weight(format!("missing bias `{b_key}`")));
        } else {
            None
        };
        Ok(GpuLinear {
            out_features,
            in_features,
            storage: crate::gpu::GpuWeightStorage::Bf16(w_buf),
            bias,
        })
    }

    /// Dispatches BF16 token embedding lookup via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_bf16(
        &self,
        batch: &ScopedBatch,
        ids: BufferSlice<'_>,
        weight: &SharedBuffer,
        out: BufferSlice<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
    ) -> Result<()> {
        self.ops
            .embed_lookup_bf16(batch, ids, weight, out, seq_len, embed_dim, vocab_size, 1.0)?;
        Ok(())
    }

    /// Dispatches per-row BF16 RMSNorm via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        y: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.ops
            .rmsnorm_bf16(batch, x, weight, y, rows, d_dim, eps)?;
        Ok(())
    }

    /// Dispatches elementwise SwiGLU `out = silu(gate) * up` via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    pub fn swiglu_bf16(
        &self,
        batch: &ScopedBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        self.ops.swiglu_bf16(batch, gate, up, out, count)?;
        Ok(())
    }

    /// Dispatches elementwise `out = silu(x)` via `SharedBf16Ops`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    pub fn silu_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        self.ops.silu_bf16(batch, x, out, count)?;
        Ok(())
    }

    /// Dispatches online-softmax multi-head SDPA with additive `[heads, q_len, k_len]` f32 bias.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bias_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        bias_f32: BufferSlice<'_>,
        out: BufferSlice<'_>,
        q_len: usize,
        k_len: usize,
        heads_num: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if q_len == 0 || k_len == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_sdpa_bias_bf16 requires head_dim in 1..=128, got {head_dim}"
            )));
        }
        let ql = u32::try_from(q_len)
            .map_err(|_| MovieRollError::Invariant("q_len overflows u32".to_owned()))?;
        let kl = u32::try_from(k_len)
            .map_err(|_| MovieRollError::Invariant("k_len overflows u32".to_owned()))?;
        let h_u = u32::try_from(heads_num)
            .map_err(|_| MovieRollError::Invariant("heads_num overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.sdpa_bias_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, bias_f32);
        batch.set_slice(4, out);
        batch.set_bytes(5, &ql);
        batch.set_bytes(6, &kl);
        batch.set_bytes(7, &h_u);
        batch.set_bytes(8, &d_u);
        batch.set_bytes(9, &scale);
        batch.dispatch_threadgroups((q_len, heads_num, 1), (128, 1, 1));
        Ok(())
    }

    /// Dispatches elementwise GEGLU `out = gelu_tanh(gate) * up` for ByT5 FFN.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn geglu_bf16(
        &self,
        batch: &ScopedBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let t_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("total overflows u32".to_owned()))?;
        batch.set_pipeline(&self.geglu_bf16);
        batch.set_slice(0, gate);
        batch.set_slice(1, up);
        batch.set_slice(2, out);
        batch.set_bytes(3, &t_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches elementwise BF16 add `out = a + b` (128-bit `uint4` fast path on CUDA).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn add_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        out: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if total.is_multiple_of(8)
            && a.offset().is_multiple_of(16)
            && b.offset().is_multiple_of(16)
            && out.offset().is_multiple_of(16)
        {
            let total8 = total / 8;
            let t8_u = u32::try_from(total8)
                .map_err(|_| MovieRollError::Invariant("total8 overflows u32".to_owned()))?;
            batch.set_pipeline(&self.add_vec8_bf16);
            batch.set_slice(0, a);
            batch.set_slice(1, b);
            batch.set_slice(2, out);
            batch.set_bytes(3, &t8_u);
            batch.dispatch_threadgroups((total8.div_ceil(256), 1, 1), (256, 1, 1));
            return Ok(());
        }
        let t_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("total overflows u32".to_owned()))?;
        batch.set_pipeline(&self.add_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, out);
        batch.set_bytes(3, &t_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Copies `total` BF16 elements from `src` to `dst` on device (128-bit `uint4` fast path on
    /// CUDA).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn copy_bf16(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if total.is_multiple_of(8)
            && src.offset().is_multiple_of(16)
            && dst.offset().is_multiple_of(16)
        {
            let total8 = total / 8;
            let t8_u = u32::try_from(total8)
                .map_err(|_| MovieRollError::Invariant("total8 overflows u32".to_owned()))?;
            batch.set_pipeline(&self.copy_vec8_bf16);
            batch.set_slice(0, src);
            batch.set_slice(1, dst);
            batch.set_bytes(2, &t8_u);
            batch.dispatch_threadgroups((total8.div_ceil(256), 1, 1), (256, 1, 1));
            return Ok(());
        }
        let t_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("total overflows u32".to_owned()))?;
        batch.set_pipeline(&self.copy_bf16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &t_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Fused Split-QKV + per-head QK-RMSNorm from `[tokens, 3 * H]` into `(q_out, k_out, v_out)`
    /// (`[tokens, H]` each), executing 1 warp per `(token, head)` with zero barriers.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_qk_norm_bf16(
        &self,
        batch: &ScopedBatch,
        qkv: BufferSlice<'_>,
        q_norm: BufferSlice<'_>,
        k_norm: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_out: BufferSlice<'_>,
        v_out: BufferSlice<'_>,
        tokens: usize,
        heads_num: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let total_heads = tokens * heads_num;
        if total_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let tok_u = u32::try_from(tokens)
            .map_err(|_| MovieRollError::Invariant("tokens overflows u32".to_owned()))?;
        let h_u = u32::try_from(heads_num)
            .map_err(|_| MovieRollError::Invariant("heads_num overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.split_qkv_qk_norm_bf16);
        batch.set_slice(0, qkv);
        batch.set_slice(1, q_norm);
        batch.set_slice(2, k_norm);
        batch.set_slice(3, q_out);
        batch.set_slice(4, k_out);
        batch.set_slice(5, v_out);
        batch.set_bytes(6, &tok_u);
        batch.set_bytes(7, &h_u);
        batch.set_bytes(8, &d_u);
        batch.set_bytes(9, &eps);
        batch.dispatch_threadgroups((total_heads.div_ceil(4), 1, 1), (128, 1, 1));
        Ok(())
    }

    /// Attempts cuBLASLt BF16 Tensor Core frame-causal VAE `mid.attn_1` (`Q_f @ K^T -> softmax ->
    /// P @ V`) on CUDA SM80+. Returns `Ok(true)` if encoded, or `Ok(false)` to fall back to scalar.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_causal_attn_tensorcore_cuda(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        scores_scratch: &SharedBuffer,
        t_q: usize,
        t_k: usize,
        hw: usize,
        c_dim: usize,
    ) -> Result<bool> {
        if !self.rt.shared_context().cublaslt_enabled()
            || self.rt.compute_capability() < (8, 0)
            || hw < 2
            || !c_dim.is_multiple_of(8)
            || c_dim < 8
        {
            return Ok(false);
        }
        let hist_t = t_k.saturating_sub(t_q);
        let scale = 1.0_f32 / (c_dim as f32).sqrt();
        for tq in 0..t_q {
            let max_k_rows = ((hist_t + tq + 1) * hw).min(t_k * hw);
            let k_pad = max_k_rows.next_multiple_of(8);
            if k_pad * c_dim * 2 > k.len() || k_pad * c_dim * 2 > v.len() {
                return Ok(false);
            }
            let q_f = q.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            let k_f = k.subslice(0, k_pad * c_dim * 2)?;
            let v_f = v.subslice(0, k_pad * c_dim * 2)?;
            let o_f = out.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            let s_f = BufferSlice::whole(scores_scratch).subslice(0, hw * k_pad * 2)?;

            let nt_desc = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::BF16,
                out_dtype: tensa_core::DType::BF16,
                m: hw,
                n: k_pad,
                k: c_dim,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_gemm(q_f, k_f, None, s_f, nt_desc)? {
                return Ok(false);
            }

            let rows_u = u32::try_from(hw)
                .map_err(|_| MovieRollError::Invariant("hw overflows u32".to_owned()))?;
            let stride_u = u32::try_from(k_pad)
                .map_err(|_| MovieRollError::Invariant("k_pad overflows u32".to_owned()))?;
            let valid_u = u32::try_from(max_k_rows)
                .map_err(|_| MovieRollError::Invariant("max_k_rows overflows u32".to_owned()))?;
            batch.set_pipeline(&self.row_softmax_scale_bf16);
            batch.set_slice(0, s_f);
            batch.set_bytes(1, &rows_u);
            batch.set_bytes(2, &stride_u);
            batch.set_bytes(3, &valid_u);
            batch.set_bytes(4, &scale);
            batch.dispatch_threadgroups((hw, 1, 1), (256, 1, 1));

            let nn_desc = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nn,
                in_dtype: tensa_core::DType::BF16,
                out_dtype: tensa_core::DType::BF16,
                m: hw,
                n: c_dim,
                k: k_pad,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_gemm(s_f, v_f, None, o_f, nn_desc)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Dispatches VAE `conv_in` channel-repeat residual add (`conv_out + repeat_interleave(x_in)`).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_repeat_add_bf16(
        &self,
        batch: &ScopedBatch,
        conv_out: BufferSlice<'_>,
        x_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        c_out: usize,
        c_in: usize,
    ) -> Result<()> {
        let total = rows * c_out;
        if total == 0 {
            return Ok(());
        }
        let tot_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("total overflows u32".to_owned()))?;
        let co_u = u32::try_from(c_out)
            .map_err(|_| MovieRollError::Invariant("c_out overflows u32".to_owned()))?;
        let ci_u = u32::try_from(c_in)
            .map_err(|_| MovieRollError::Invariant("c_in overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_repeat_add_bf16);
        batch.set_slice(0, conv_out);
        batch.set_slice(1, x_in);
        batch.set_slice(2, out);
        batch.set_bytes(3, &tot_u);
        batch.set_bytes(4, &co_u);
        batch.set_bytes(5, &ci_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches fused `UpsampleDCAE` unshuffle + residual shortcut.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_upsample_dcae_bf16(
        &self,
        batch: &ScopedBatch,
        conv_out: BufferSlice<'_>,
        x_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        c_out: usize,
        ft: usize,
        drop_first: usize,
        add_shortcut: bool,
    ) -> Result<()> {
        let t_out = t_in
            .checked_mul(ft)
            .and_then(|v| v.checked_sub(drop_first))
            .ok_or_else(|| {
                MovieRollError::Invariant(format!(
                    "invalid UpsampleDCAE frames: t_in={t_in}, ft={ft}, drop_first={drop_first}"
                ))
            })?;
        let total = t_out * (h_in * 2) * (w_in * 2) * c_out;
        if total == 0 {
            return Ok(());
        }
        let ti = u32::try_from(t_in)
            .map_err(|_| MovieRollError::Invariant("t_in overflows u32".to_owned()))?;
        let hi = u32::try_from(h_in)
            .map_err(|_| MovieRollError::Invariant("h_in overflows u32".to_owned()))?;
        let wi = u32::try_from(w_in)
            .map_err(|_| MovieRollError::Invariant("w_in overflows u32".to_owned()))?;
        let ci = u32::try_from(c_in)
            .map_err(|_| MovieRollError::Invariant("c_in overflows u32".to_owned()))?;
        let co = u32::try_from(c_out)
            .map_err(|_| MovieRollError::Invariant("c_out overflows u32".to_owned()))?;
        let ft_u = u32::try_from(ft)
            .map_err(|_| MovieRollError::Invariant("ft overflows u32".to_owned()))?;
        let df_u = u32::try_from(drop_first)
            .map_err(|_| MovieRollError::Invariant("drop_first overflows u32".to_owned()))?;
        let sc_u = u32::from(add_shortcut);
        #[cfg(feature = "cuda")]
        if c_out.is_multiple_of(8)
            && conv_out.offset().is_multiple_of(16)
            && out.offset().is_multiple_of(16)
        {
            batch.set_pipeline(&self.vae_upsample_dcae_vec8_bf16);
            batch.set_slice(0, conv_out);
            batch.set_slice(1, x_in);
            batch.set_slice(2, out);
            batch.set_bytes(3, &ti);
            batch.set_bytes(4, &hi);
            batch.set_bytes(5, &wi);
            batch.set_bytes(6, &ci);
            batch.set_bytes(7, &co);
            batch.set_bytes(8, &ft_u);
            batch.set_bytes(9, &df_u);
            batch.set_bytes(10, &sc_u);
            batch.dispatch_threadgroups(((total / 8).div_ceil(256), 1, 1), (256, 1, 1));
            return Ok(());
        }
        batch.set_pipeline(&self.vae_upsample_dcae_bf16);
        batch.set_slice(0, conv_out);
        batch.set_slice(1, x_in);
        batch.set_slice(2, out);
        batch.set_bytes(3, &ti);
        batch.set_bytes(4, &hi);
        batch.set_bytes(5, &wi);
        batch.set_bytes(6, &ci);
        batch.set_bytes(7, &co);
        batch.set_bytes(8, &ft_u);
        batch.set_bytes(9, &df_u);
        batch.set_bytes(10, &sc_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches fused single-frame `DownsampleDCAE` pixel-unshuffle + residual shortcut for I2V
    /// anchor encoding (`t_in == 1`).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_downsample_2d_shortcut_bf16(
        &self,
        batch: &ScopedBatch,
        conv_out: BufferSlice<'_>,
        x_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        conv_c: usize,
        c_out: usize,
        add_shortcut: bool,
    ) -> Result<()> {
        let total = (h_in / 2) * (w_in / 2) * c_out;
        if total == 0 {
            return Ok(());
        }
        let hi = u32::try_from(h_in)
            .map_err(|_| MovieRollError::Invariant("h_in overflows u32".to_owned()))?;
        let wi = u32::try_from(w_in)
            .map_err(|_| MovieRollError::Invariant("w_in overflows u32".to_owned()))?;
        let ci = u32::try_from(c_in)
            .map_err(|_| MovieRollError::Invariant("c_in overflows u32".to_owned()))?;
        let cc = u32::try_from(conv_c)
            .map_err(|_| MovieRollError::Invariant("conv_c overflows u32".to_owned()))?;
        let co = u32::try_from(c_out)
            .map_err(|_| MovieRollError::Invariant("c_out overflows u32".to_owned()))?;
        let sc = u32::from(add_shortcut);
        batch.set_pipeline(&self.vae_downsample_2d_shortcut_bf16);
        batch.set_slice(0, conv_out);
        batch.set_slice(1, x_in);
        batch.set_slice(2, out);
        batch.set_bytes(3, &hi);
        batch.set_bytes(4, &wi);
        batch.set_bytes(5, &ci);
        batch.set_bytes(6, &cc);
        batch.set_bytes(7, &co);
        batch.set_bytes(8, &sc);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches causal 3D attention over `[t_q * hw, c_dim]` attending to `[t_k * hw, c_dim]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_causal_attn_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_q: usize,
        t_k: usize,
        hw: usize,
        c_dim: usize,
    ) -> Result<()> {
        let q_rows = t_q * hw;
        if q_rows == 0 || t_k == 0 || c_dim == 0 {
            return Ok(());
        }
        if c_dim > 1024 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_vae_causal_attn_bf16 requires c_dim in 1..=1024, got {c_dim}"
            )));
        }
        let tq_u = u32::try_from(t_q)
            .map_err(|_| MovieRollError::Invariant("t_q overflows u32".to_owned()))?;
        let tk_u = u32::try_from(t_k)
            .map_err(|_| MovieRollError::Invariant("t_k overflows u32".to_owned()))?;
        let hw_u = u32::try_from(hw)
            .map_err(|_| MovieRollError::Invariant("hw overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| MovieRollError::Invariant("c_dim overflows u32".to_owned()))?;
        let scale = 1.0_f32 / (c_dim as f32).sqrt();
        batch.set_pipeline(&self.vae_causal_attn_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, out);
        batch.set_bytes(4, &tq_u);
        batch.set_bytes(5, &tk_u);
        batch.set_bytes(6, &hw_u);
        batch.set_bytes(7, &c_u);
        batch.set_bytes(8, &scale);
        batch.dispatch_threadgroups((q_rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Converts `total` BF16 RGB pixels in `[-1, 1]` directly into `u8 [0, 255]` on device.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn bf16_to_rgb24_u8(
        &self,
        batch: &ScopedBatch,
        src_bf16: BufferSlice<'_>,
        dst_u8: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let tot_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("rgb total overflows u32".to_owned()))?;
        batch.set_pipeline(&self.bf16_to_rgb24_u8);
        batch.set_slice(0, src_bf16);
        batch.set_slice(1, dst_u8);
        batch.set_bytes(2, &tot_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches affine LayerNorm over `[rows, dim]` BF16 (`(x - mean) * inv_std * w + b`).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_affine_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        bias: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(dim)
            .map_err(|_| MovieRollError::Invariant("dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.layernorm_affine_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias);
        batch.set_slice(3, out);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Broadcasts `row_bias[dim]` onto every row of `x[rows, dim]` BF16.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn add_row_bias_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        row_bias: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        let tot_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("total overflows u32".to_owned()))?;
        let d_u = u32::try_from(dim)
            .map_err(|_| MovieRollError::Invariant("dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.add_row_bias_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, row_bias);
        batch.set_slice(2, out);
        batch.set_bytes(3, &tot_u);
        batch.set_bytes(4, &d_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Fused on-the-fly rowwise INT8 GEMM / GEMV on Apple Silicon Metal:
    /// - `M <= 4`: vectorized `mr_qmv_i8_rowwise_bf16` (4 rows/TG, zero scratch)
    /// - Metal 4 NAX (`M >= 64` -> 64x64x64, else 32x64x64) with direct device `X` tensor
    /// - Metal 2.4 / 3 `simdgroup_float8x8` (`mr_qmm_i8_rowwise_bf16`, 32x32x32 tiles)
    ///
    /// Zero temporary dequantization buffer allocation; cuts weight memory traffic by 2x vs BF16.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_int8_rowwise_metal(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        w_i8: &SharedBuffer,
        scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let m_u = u32::try_from(m)
            .map_err(|_| MovieRollError::Invariant("m overflows u32".to_owned()))?;
        let k_u = u32::try_from(k)
            .map_err(|_| MovieRollError::Invariant("k overflows u32".to_owned()))?;
        let n_u = u32::try_from(n)
            .map_err(|_| MovieRollError::Invariant("n overflows u32".to_owned()))?;
        let has_bias = u32::from(bias_bf16.is_some());
        let bias_buf = bias_bf16.unwrap_or(&self.dummy_buf);

        let (pipe, grid) = if m <= 4 {
            (&self.qmv_i8_rowwise_bf16, (n.div_ceil(4), m, 1))
        } else if m >= 64
            && n >= 64
            && let Some(nax64) = self.qmm_i8_rowwise_nax_bm64_bf16.as_ref()
        {
            (nax64, (n.div_ceil(64), m.div_ceil(64), 1))
        } else if m >= 16
            && let Some(nax32) = self.qmm_i8_rowwise_nax_bf16.as_ref()
        {
            (nax32, (n.div_ceil(64), m.div_ceil(32), 1))
        } else {
            (
                &self.qmm_i8_rowwise_bf16,
                (n.div_ceil(32), m.div_ceil(32), 1),
            )
        };

        batch.set_pipeline(pipe);
        batch.set_slice(0, x_bf16);
        batch.set_buffer(1, w_i8, 0);
        batch.set_buffer(2, scales_f32, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, y_bf16);
        batch.set_bytes(5, &m_u);
        batch.set_bytes(6, &k_u);
        batch.set_bytes(7, &n_u);
        batch.set_bytes(8, &has_bias);
        batch.dispatch_threadgroups(grid, (128, 1, 1));
        Ok(())
    }

    /// Borrows or grows the reusable BF16 dequantization scratch buffer (`bytes` minimum).
    #[cfg(feature = "cuda")]
    pub(crate) fn with_dequant_scratch<F>(&self, min_bytes: usize, f: F) -> Result<()>
    where
        F: FnOnce(&SharedBuffer) -> Result<()>,
    {
        let mut guard = self
            .dequant_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("dequant_scratch mutex poisoned".to_owned()))?;
        let need_alloc = guard.as_ref().is_none_or(|buf| buf.byte_len() < min_bytes);
        if need_alloc {
            *guard = Some(self.alloc_buffer(min_bytes)?);
        }
        let buf = guard
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("dequant_scratch missing".to_owned()))?;
        f(buf)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn run_int8_w8a8_with_quant<F>(
        &self,
        batch: &ScopedBatch,
        w_i8: &SharedBuffer,
        w_scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        encode_quant: F,
    ) -> Result<bool>
    where
        F: FnOnce(BufferSlice<'_>, BufferSlice<'_>) -> Result<()>,
    {
        if !self.rt.shared_context().cublaslt_enabled()
            || self.rt.compute_capability() < (7, 5)
            || m < 4
            || !k.is_multiple_of(4)
            || !n.is_multiple_of(4)
        {
            return Ok(false);
        }
        if (m as u64).saturating_mul(n as u64).saturating_mul(k as u64) < 32_768 {
            return Ok(false);
        }
        let x_i8_bytes = m
            .checked_mul(k)
            .ok_or_else(|| MovieRollError::Invariant("INT8 x_i8 size overflow".to_owned()))?;
        let x_sc_bytes = m
            .checked_mul(4)
            .ok_or_else(|| MovieRollError::Invariant("INT8 x_scales size overflow".to_owned()))?;
        let acc_bytes = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MovieRollError::Invariant("INT8 acc_i32 size overflow".to_owned()))?;
        let mut guard = self
            .int8_w8a8_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("int8_w8a8_scratch poisoned".to_owned()))?;
        if guard.as_ref().is_none_or(|s| {
            s.x_i8.byte_len() < x_i8_bytes
                || s.x_scales.byte_len() < x_sc_bytes
                || s.acc_i32.byte_len() < acc_bytes
        }) {
            // Grow each buffer monotonically (high-watermark) so alternating shapes within a
            // single ScopedBatch (e.g. FC1 large N vs FC2 large K) never ping-pong reallocate
            // and pin dozens of GB of stale scratch allocations until batch commit.
            let prev = guard.as_ref();
            let x_i8_cap = x_i8_bytes.max(prev.map_or(16, |s| s.x_i8.byte_len()));
            let x_sc_cap = x_sc_bytes.max(prev.map_or(16, |s| s.x_scales.byte_len()));
            let acc_cap = acc_bytes.max(prev.map_or(16, |s| s.acc_i32.byte_len()));
            *guard = Some(crate::gpu::Int8W8A8Scratch {
                x_i8: self.alloc_buffer(x_i8_cap)?,
                x_scales: self.alloc_buffer(x_sc_cap)?,
                acc_i32: self.alloc_buffer(acc_cap)?,
            });
        }
        let scratch = guard
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("int8_w8a8_scratch missing".to_owned()))?;
        let x_i8_slice = BufferSlice::whole(&scratch.x_i8).subslice(0, x_i8_bytes)?;
        let x_sc_slice = BufferSlice::whole(&scratch.x_scales).subslice(0, x_sc_bytes)?;
        let acc_slice = BufferSlice::whole(&scratch.acc_i32).subslice(0, acc_bytes)?;

        encode_quant(x_i8_slice, x_sc_slice)?;

        let desc = tensa_core::GemmDescriptor {
            layout: tensa_core::GemmLayout::Nt,
            in_dtype: tensa_core::DType::I8,
            out_dtype: tensa_core::DType::I32,
            m,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
        };
        if !batch.try_encode_gemm(
            x_i8_slice,
            BufferSlice::whole(w_i8).subslice(0, n * k)?,
            None,
            acc_slice,
            desc,
        )? {
            return Ok(false);
        }

        let rows_u = u32::try_from(m)
            .map_err(|_| MovieRollError::Invariant("m overflows u32".to_owned()))?;
        let has_bias = u32::from(bias_bf16.is_some());
        let bias_buf = bias_bf16.unwrap_or(&self.dummy_buf);
        if n.is_multiple_of(4) && y_bf16.offset().is_multiple_of(8) {
            let cols4 = n / 4;
            let cols4_u = u32::try_from(cols4)
                .map_err(|_| MovieRollError::Invariant("cols4 overflows u32".to_owned()))?;
            batch.set_pipeline(&self.dequant_i32_to_bf16_vec4_epilogue);
            batch.set_slice(0, acc_slice);
            batch.set_slice(1, x_sc_slice);
            batch.set_buffer(2, w_scales_f32, 0);
            batch.set_buffer(3, bias_buf, 0);
            batch.set_slice(4, y_bf16);
            batch.set_bytes(5, &rows_u);
            batch.set_bytes(6, &cols4_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((cols4.div_ceil(256), m, 1), (256, 1, 1));
            return Ok(true);
        }
        let cols_u = u32::try_from(n)
            .map_err(|_| MovieRollError::Invariant("n overflows u32".to_owned()))?;
        batch.set_pipeline(&self.dequant_i32_to_bf16_epilogue);
        batch.set_slice(0, acc_slice);
        batch.set_slice(1, x_sc_slice);
        batch.set_buffer(2, w_scales_f32, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, y_bf16);
        batch.set_bytes(5, &rows_u);
        batch.set_bytes(6, &cols_u);
        batch.set_bytes(7, &has_bias);
        batch.dispatch_threadgroups(((m * n).div_ceil(256), 1, 1), (256, 1, 1));
        Ok(true)
    }

    /// Attempts native CUDA SM75+ INT8 Tensor Core W8A8 GEMM (`mr_quantize_rowwise_i8` ->
    /// `cuBLASLt INT8 GEMM -> INT32` -> `mr_dequant_i32_to_bf16_vec4_epilogue`).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_linear_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        w_i8: &SharedBuffer,
        w_scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool> {
        let k_u = u32::try_from(k)
            .map_err(|_| MovieRollError::Invariant("k overflows u32".to_owned()))?;
        self.run_int8_w8a8_with_quant(
            batch,
            w_i8,
            w_scales_f32,
            bias_bf16,
            y_bf16,
            m,
            k,
            n,
            |x_i8, x_sc| {
                batch.set_pipeline(&self.quantize_rowwise_i8);
                batch.set_slice(0, x_bf16);
                batch.set_slice(1, x_i8);
                batch.set_slice(2, x_sc);
                batch.set_bytes(3, &k_u);
                batch.dispatch_threadgroups((m, 1, 1), (256, 1, 1));
                Ok(())
            },
        )
    }

    /// Fused `AdaLN + Dynamic INT8 Quantize -> cuBLASLt INT8 GEMM -> Epilogue` on CUDA
    /// (eliminates writing & re-reading intermediate BF16 `normed`).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_adaln_linear_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        lin: &GpuLinear,
        y_bf16: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<bool> {
        let crate::gpu::GpuWeightStorage::Int8Rowwise {
            weight_i8,
            scales_f32,
        } = &lin.storage
        else {
            return Ok(false);
        };
        if dim > 2048
            || !dim.is_multiple_of(8)
            || !mod_stride.is_multiple_of(8)
            || !x_bf16.offset().is_multiple_of(16)
            || !shift.offset().is_multiple_of(16)
            || !scale.offset().is_multiple_of(16)
        {
            return Ok(false);
        }
        let d_u = u32::try_from(dim)
            .map_err(|_| MovieRollError::Invariant("dim overflows u32".to_owned()))?;
        let tpf_u = u32::try_from(tpf.max(1))
            .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;
        let ms_u = u32::try_from(mod_stride)
            .map_err(|_| MovieRollError::Invariant("mod_stride overflows u32".to_owned()))?;
        self.run_int8_w8a8_with_quant(
            batch,
            weight_i8,
            scales_f32,
            lin.bias.as_ref(),
            y_bf16,
            rows,
            dim,
            lin.out_features,
            |x_i8, x_sc| {
                batch.set_pipeline(&self.adaln_modulate_quantize_i8);
                batch.set_slice(0, x_bf16);
                batch.set_slice(1, shift);
                batch.set_slice(2, scale);
                batch.set_slice(3, x_i8);
                batch.set_slice(4, x_sc);
                batch.set_bytes(5, &d_u);
                batch.set_bytes(6, &tpf_u);
                batch.set_bytes(7, &eps);
                batch.set_bytes(8, &ms_u);
                batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
                Ok(())
            },
        )
    }

    /// Fused `GELU_tanh + Dynamic INT8 Quantize -> cuBLASLt INT8 GEMM -> Epilogue` on CUDA
    /// (eliminates ~25.7 GB/step of intermediate BF16 `gelu(mlp)` HBM traffic).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_gelu_linear_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        lin: &GpuLinear,
        y_bf16: BufferSlice<'_>,
        rows: usize,
    ) -> Result<bool> {
        let crate::gpu::GpuWeightStorage::Int8Rowwise {
            weight_i8,
            scales_f32,
        } = &lin.storage
        else {
            return Ok(false);
        };
        let cols = lin.in_features;
        if !cols.is_multiple_of(8) || !x_bf16.offset().is_multiple_of(16) {
            return Ok(false);
        }
        let c_u = u32::try_from(cols)
            .map_err(|_| MovieRollError::Invariant("cols overflows u32".to_owned()))?;
        self.run_int8_w8a8_with_quant(
            batch,
            weight_i8,
            scales_f32,
            lin.bias.as_ref(),
            y_bf16,
            rows,
            cols,
            lin.out_features,
            |x_i8, x_sc| {
                batch.set_pipeline(&self.gelu_tanh_quantize_i8);
                batch.set_slice(0, x_bf16);
                batch.set_slice(1, x_i8);
                batch.set_slice(2, x_sc);
                batch.set_bytes(3, &c_u);
                batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
                Ok(())
            },
        )
    }

    /// Returns `true` when SM80+ CUDA Tensor Core direct implicit-GEMM 3D Conv is available.
    #[must_use]
    pub fn supports_cuda_vae_tc_conv(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.rt.compute_capability() >= (8, 0)
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Attempts SM80+ Tensor Core direct implicit-GEMM 3x3x3 causal Conv3D with fused bias and
    /// optional residual add (eliminating `im2col` HBM traffic).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_tc_cuda(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        linear: &GpuLinear,
        residual: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        c_out: usize,
        cache_t: usize,
    ) -> Result<bool> {
        let crate::gpu::GpuWeightStorage::Bf16(w_buf) = &linear.storage else {
            return Ok(false);
        };
        if self.rt.compute_capability() < (8, 0)
            || t_in == 0
            || h_in == 0
            || w_in == 0
            || c_in == 0
            || !c_in.is_multiple_of(32)
            || c_out == 0
            || !c_out.is_multiple_of(2)
            || !x.offset().is_multiple_of(16)
            || !out.offset().is_multiple_of(16)
            || cache.is_some_and(|c| !c.offset().is_multiple_of(16))
            || residual.is_some_and(|r| !r.offset().is_multiple_of(16))
        {
            return Ok(false);
        }
        let n_tiles = c_out.div_ceil(128);
        let grid_z = t_in.saturating_mul(n_tiles);
        if grid_z == 0 || grid_z > 65_535 {
            return Ok(false);
        }
        let t_u = u32::try_from(t_in)
            .map_err(|_| MovieRollError::Invariant("t_in overflows u32".to_owned()))?;
        let h_u = u32::try_from(h_in)
            .map_err(|_| MovieRollError::Invariant("h_in overflows u32".to_owned()))?;
        let w_u = u32::try_from(w_in)
            .map_err(|_| MovieRollError::Invariant("w_in overflows u32".to_owned()))?;
        let ci_u = u32::try_from(c_in)
            .map_err(|_| MovieRollError::Invariant("c_in overflows u32".to_owned()))?;
        let co_u = u32::try_from(c_out)
            .map_err(|_| MovieRollError::Invariant("c_out overflows u32".to_owned()))?;
        let ct_u = u32::try_from(cache_t)
            .map_err(|_| MovieRollError::Invariant("cache_t overflows u32".to_owned()))?;
        let has_bias = u32::from(linear.bias.is_some());
        let has_res = u32::from(residual.is_some());

        batch.set_pipeline(&self.vae_conv3d_tc_bf16);
        batch.set_slice(0, x);
        match cache {
            Some(c) => batch.set_slice(1, c),
            None => batch.set_buffer(1, &self.dummy_buf, 0),
        }
        batch.set_buffer(2, w_buf, 0);
        match linear.bias.as_ref() {
            Some(b) => batch.set_buffer(3, b, 0),
            None => batch.set_buffer(3, &self.dummy_buf, 0),
        }
        match residual {
            Some(r) => batch.set_slice(4, r),
            None => batch.set_buffer(4, &self.dummy_buf, 0),
        }
        batch.set_slice(5, out);
        batch.set_bytes(6, &t_u);
        batch.set_bytes(7, &h_u);
        batch.set_bytes(8, &w_u);
        batch.set_bytes(9, &ci_u);
        batch.set_bytes(10, &co_u);
        batch.set_bytes(11, &ct_u);
        batch.set_bytes(12, &has_bias);
        batch.set_bytes(13, &has_res);
        batch.dispatch_threadgroups((w_in.div_ceil(16), h_in.div_ceil(4), grid_z), (256, 1, 1));
        Ok(true)
    }

    /// Attempts direct fused `conv_out (c_in -> 3)` + RGB24 `u8` conversion on CUDA.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_out3_rgb24_u8_cuda(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        linear: &GpuLinear,
        rgb_u8: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        cache_t: usize,
    ) -> Result<bool> {
        let crate::gpu::GpuWeightStorage::Bf16(w_buf) = &linear.storage else {
            return Ok(false);
        };
        if linear.out_features != 3
            || t_in == 0
            || t_in > 65_535
            || h_in == 0
            || w_in == 0
            || c_in == 0
            || c_in > 128
            || !c_in.is_multiple_of(8)
            || !x.offset().is_multiple_of(16)
            || cache.is_some_and(|c| !c.offset().is_multiple_of(16))
        {
            return Ok(false);
        }
        let t_u = u32::try_from(t_in)
            .map_err(|_| MovieRollError::Invariant("t_in overflows u32".to_owned()))?;
        let h_u = u32::try_from(h_in)
            .map_err(|_| MovieRollError::Invariant("h_in overflows u32".to_owned()))?;
        let w_u = u32::try_from(w_in)
            .map_err(|_| MovieRollError::Invariant("w_in overflows u32".to_owned()))?;
        let ci_u = u32::try_from(c_in)
            .map_err(|_| MovieRollError::Invariant("c_in overflows u32".to_owned()))?;
        let ct_u = u32::try_from(cache_t)
            .map_err(|_| MovieRollError::Invariant("cache_t overflows u32".to_owned()))?;
        let has_bias = u32::from(linear.bias.is_some());

        batch.set_pipeline(&self.vae_conv3d_out3_rgb24_u8);
        batch.set_slice(0, x);
        match cache {
            Some(c) => batch.set_slice(1, c),
            None => batch.set_buffer(1, &self.dummy_buf, 0),
        }
        batch.set_buffer(2, w_buf, 0);
        match linear.bias.as_ref() {
            Some(b) => batch.set_buffer(3, b, 0),
            None => batch.set_buffer(3, &self.dummy_buf, 0),
        }
        batch.set_slice(4, rgb_u8);
        batch.set_bytes(5, &t_u);
        batch.set_bytes(6, &h_u);
        batch.set_bytes(7, &w_u);
        batch.set_bytes(8, &ci_u);
        batch.set_bytes(9, &ct_u);
        batch.set_bytes(10, &has_bias);
        batch.dispatch_threadgroups((w_in.div_ceil(16), h_in.div_ceil(4), t_in), (256, 1, 1));
        Ok(true)
    }
}
