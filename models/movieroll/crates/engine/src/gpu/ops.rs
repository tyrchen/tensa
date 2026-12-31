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
        // Use a single fixed `k_pad` matching the pre-padded `k`/`v` capacity (e.g. `32 * hw`)
        // across all `tq` frames and chunks so `cuBLASLt` compiles only ONE `(NT, NN)` plan
        // instead of autotuning 30+ distinct shapes across rounds 6..12 (`clade:DES-592`).
        let min_k_pad = (t_k * hw).next_multiple_of(8);
        let buf_k_rows = (k.len().min(v.len()) / (c_dim * 2)) & !7usize;
        let scores_k_rows = (scores_scratch.byte_len() / (hw * 2)) & !7usize;
        let fixed_k_pad = buf_k_rows.min(scores_k_rows);
        if fixed_k_pad < min_k_pad {
            return Ok(false);
        }
        let k_f = k.subslice(0, fixed_k_pad * c_dim * 2)?;
        let v_f = v.subslice(0, fixed_k_pad * c_dim * 2)?;
        let s_f = BufferSlice::whole(scores_scratch).subslice(0, hw * fixed_k_pad * 2)?;
        let nt_desc = tensa_core::GemmDescriptor {
            layout: tensa_core::GemmLayout::Nt,
            in_dtype: tensa_core::DType::BF16,
            out_dtype: tensa_core::DType::BF16,
            m: hw,
            n: fixed_k_pad,
            k: c_dim,
            alpha: 1.0,
            beta: 0.0,
        };
        let nn_desc = tensa_core::GemmDescriptor {
            layout: tensa_core::GemmLayout::Nn,
            in_dtype: tensa_core::DType::BF16,
            out_dtype: tensa_core::DType::BF16,
            m: hw,
            n: c_dim,
            k: fixed_k_pad,
            alpha: 1.0,
            beta: 0.0,
        };
        let rows_u = u32::try_from(hw)
            .map_err(|_| MovieRollError::Invariant("hw overflows u32".to_owned()))?;
        let stride_u = u32::try_from(fixed_k_pad)
            .map_err(|_| MovieRollError::Invariant("k_pad overflows u32".to_owned()))?;
        for tq in 0..t_q {
            let max_k_rows = ((hist_t + tq + 1) * hw).min(t_k * hw);
            let q_f = q.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            let o_f = out.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            if !batch.try_encode_gemm(q_f, k_f, None, s_f, nt_desc)? {
                return Ok(false);
            }

            let valid_u = u32::try_from(max_k_rows)
                .map_err(|_| MovieRollError::Invariant("max_k_rows overflows u32".to_owned()))?;
            batch.set_pipeline(&self.row_softmax_scale_bf16);
            batch.set_slice(0, s_f);
            batch.set_bytes(1, &rows_u);
            batch.set_bytes(2, &stride_u);
            batch.set_bytes(3, &valid_u);
            batch.set_bytes(4, &scale);
            batch.dispatch_threadgroups((hw, 1, 1), (256, 1, 1));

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

    /// Executes rowwise INT8 GEMM / GEMV on Apple Silicon Metal:
    /// - `M <= 4`: fused vectorized `mr_qmv_i8_rowwise_bf16` (4 rows/TG, zero scratch)
    /// - Large compute-bound `M >= 256` on Metal 4 NAX: vectorized 4-element `dequant` into
    ///   reusable `dequant_scratch` + zero-barrier direct-device `tensa-ops` NAX BF16 GEMM
    ///   (measured 17–37% faster on M5 Pro than threadgroup-staged fused INT8 at `M >= 256`)
    /// - Medium `M` on Metal 4 NAX (`16 <= M < 256`): fused `mr_qmm_i8_rowwise_nax_*` (zero
    ///   scratch)
    /// - Metal 2.4 / 3 `simdgroup_float8x8` (`mr_qmm_i8_rowwise_bf16`, 32x32x32 tiles)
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
        if m >= 256 && self.ops.supports_nax() {
            let dequant_bytes = n
                .checked_mul(k)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| MovieRollError::Invariant("dequant_bytes overflow".to_owned()))?;
            return self.with_dequant_scratch(dequant_bytes, |scratch| {
                let dst = BufferSlice::whole(scratch).subslice(0, dequant_bytes)?;
                if k.is_multiple_of(4) {
                    let r_u = u32::try_from(n)
                        .map_err(|_| MovieRollError::Invariant("n overflows u32".to_owned()))?;
                    let c4_u = u32::try_from(k / 4)
                        .map_err(|_| MovieRollError::Invariant("k/4 overflows u32".to_owned()))?;
                    let total4 = n * (k / 4);
                    batch.set_pipeline(&self.dequant_i8_rowwise_vec4_bf16);
                    batch.set_buffer(0, w_i8, 0);
                    batch.set_buffer(1, scales_f32, 0);
                    batch.set_slice(2, dst);
                    batch.set_bytes(3, &r_u);
                    batch.set_bytes(4, &c4_u);
                    batch.dispatch_threadgroups((total4.div_ceil(256), 1, 1), (256, 1, 1));
                } else {
                    self.dequant_i8_rowwise_bf16(
                        batch,
                        BufferSlice::whole(w_i8),
                        BufferSlice::whole(scales_f32),
                        dst,
                        n,
                        k,
                    )?;
                }
                self.ops.linear_bf16_slices(
                    batch,
                    x_bf16,
                    dst,
                    bias_bf16.map(BufferSlice::whole),
                    y_bf16,
                    m,
                    k,
                    n,
                    true,
                )?;
                Ok(())
            });
        }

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

    /// Executes Metal 4 NAX SpargeAttn Protected Block-Sparse FlashAttention-2 (`BQ=64, BK=64,
    /// D=128`) in exact BF16, preserving mandatory text, sink anchor, and current-frame diagonal
    /// blocks while skipping pruned history K-blocks (`clade:DES-592`).
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub fn try_sdpa_sparge_d128_metal(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        q_len: usize,
        k_len: usize,
        img_k_len: usize,
        past_tokens: usize,
        tpf: usize,
        heads_num: usize,
        head_dim: usize,
        topk_ratio: f32,
    ) -> Result<bool> {
        let Some(sparge_pipe) = self.sdpa_sparge_nax_bf16.as_ref() else {
            return Ok(false);
        };
        if head_dim != 128 || q_len < 16 || k_len < 16 || heads_num == 0 {
            return Ok(false);
        }
        let n_qb = q_len.div_ceil(64);
        let n_kb = k_len.div_ceil(64);
        if topk_ratio >= 0.999 || n_kb <= 4 || n_kb > 2048 {
            return Ok(false);
        }

        let max_k = n_kb;
        let q_mean_bytes = (heads_num * n_qb * 128 * 4).max(16);
        let k_mean_bytes = (heads_num * n_kb * 128 * 4).max(16);
        let act_blocks_bytes = (heads_num * n_qb * max_k * 2).max(16);
        let act_counts_bytes = (heads_num * n_qb * 2).max(16);

        let mut guard = self
            .metal_sparge_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("metal_sparge_scratch poisoned".to_owned()))?;
        if let Some(s) = guard.as_mut() {
            if s.q_mean.byte_len() < q_mean_bytes {
                s.q_mean = self.alloc_buffer(q_mean_bytes)?;
            }
            if s.k_mean.byte_len() < k_mean_bytes {
                s.k_mean = self.alloc_buffer(k_mean_bytes)?;
            }
            if s.active_k_blocks.byte_len() < act_blocks_bytes {
                s.active_k_blocks = self.alloc_buffer(act_blocks_bytes)?;
            }
            if s.active_k_counts.byte_len() < act_counts_bytes {
                s.active_k_counts = self.alloc_buffer(act_counts_bytes)?;
            }
        } else {
            *guard = Some(crate::gpu::MetalSpargeScratch {
                q_mean: self.alloc_buffer(q_mean_bytes)?,
                k_mean: self.alloc_buffer(k_mean_bytes)?,
                active_k_blocks: self.alloc_buffer(act_blocks_bytes)?,
                active_k_counts: self.alloc_buffer(act_counts_bytes)?,
            });
        }
        let s = guard
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("metal_sparge_scratch missing".to_owned()))?;

        let q_u = u32::try_from(q_len)
            .map_err(|_| MovieRollError::Invariant("q_len overflows u32".to_owned()))?;
        let k_u = u32::try_from(k_len)
            .map_err(|_| MovieRollError::Invariant("k_len overflows u32".to_owned()))?;
        let h_u = u32::try_from(heads_num)
            .map_err(|_| MovieRollError::Invariant("heads_num overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;

        // 1. Mean-pool Q -> Q_mean [H, n_qb, 128]
        batch.set_pipeline(&self.sparge_pool_bf16);
        batch.set_slice(0, q);
        batch.set_buffer(1, &s.q_mean, 0);
        batch.set_bytes(2, &q_u);
        batch.set_bytes(3, &h_u);
        batch.dispatch_threadgroups((heads_num, n_qb, 1), (128, 1, 1));

        // 2. Mean-pool K -> K_mean [H, n_kb, 128]
        batch.set_pipeline(&self.sparge_pool_bf16);
        batch.set_slice(0, k);
        batch.set_buffer(1, &s.k_mean, 0);
        batch.set_bytes(2, &k_u);
        batch.set_bytes(3, &h_u);
        batch.dispatch_threadgroups((heads_num, n_kb, 1), (128, 1, 1));

        // 3. Protected Top-K K-block selection
        let n_qb_u = u32::try_from(n_qb)
            .map_err(|_| MovieRollError::Invariant("n_qb overflows u32".to_owned()))?;
        let n_kb_u = u32::try_from(n_kb)
            .map_err(|_| MovieRollError::Invariant("n_kb overflows u32".to_owned()))?;
        let max_k_u = u32::try_from(max_k)
            .map_err(|_| MovieRollError::Invariant("max_k overflows u32".to_owned()))?;
        let target_k = (((n_kb as f32) * topk_ratio).ceil() as usize).clamp(1, n_kb);
        let target_k_u = u32::try_from(target_k)
            .map_err(|_| MovieRollError::Invariant("target_k overflows u32".to_owned()))?;
        let img_k_blocks_u = u32::try_from((img_k_len / 64).min(n_kb))
            .map_err(|_| MovieRollError::Invariant("img_k_blocks overflows u32".to_owned()))?;
        let sink_protect_u = u32::try_from(if past_tokens > 0 && tpf > 0 {
            tpf.div_ceil(64).min(n_kb)
        } else {
            0
        })
        .map_err(|_| MovieRollError::Invariant("sink_protect overflows u32".to_owned()))?;
        let past_u = u32::try_from(past_tokens)
            .map_err(|_| MovieRollError::Invariant("past_tokens overflows u32".to_owned()))?;
        let tpf_u = u32::try_from(tpf)
            .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;

        batch.set_pipeline(&self.sparge_select_kblocks);
        batch.set_buffer(0, &s.q_mean, 0);
        batch.set_buffer(1, &s.k_mean, 0);
        batch.set_buffer(2, &s.active_k_blocks, 0);
        batch.set_buffer(3, &s.active_k_counts, 0);
        batch.set_bytes(4, &n_qb_u);
        batch.set_bytes(5, &n_kb_u);
        batch.set_bytes(6, &max_k_u);
        batch.set_bytes(7, &target_k_u);
        batch.set_bytes(8, &img_k_blocks_u);
        batch.set_bytes(9, &sink_protect_u);
        batch.set_bytes(10, &past_u);
        batch.set_bytes(11, &tpf_u);
        batch.set_bytes(12, &h_u);
        batch.dispatch_threadgroups((heads_num, n_qb, 1), (128, 1, 1));

        // 4. Metal 4 NAX block-sparse FlashAttention-2 (BQ=64, BK=64, BD=64)
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        batch.set_pipeline(sparge_pipe);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_buffer(3, &s.active_k_blocks, 0);
        batch.set_buffer(4, &s.active_k_counts, 0);
        batch.set_slice(5, out);
        batch.set_bytes(6, &q_u);
        batch.set_bytes(7, &k_u);
        batch.set_bytes(8, &h_u);
        batch.set_bytes(9, &d_u);
        batch.set_bytes(10, &max_k_u);
        batch.set_bytes(11, &scale);
        batch.dispatch_threadgroups((heads_num, n_qb, 1), (128, 1, 1));
        Ok(true)
    }

    /// Executes Metal 4 NAX frame-causal VAE `mid.attn_1` (`Q_f @ K^T -> exp2 softmax -> P @ V`)
    /// using zero-barrier direct-device NAX NT/NN GEMMs (`20–50x` faster than scalar attention).
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_causal_attn_nax_metal(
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
        let Some(nn_pipe) = self.gemm_nn_bf16_nax.as_ref() else {
            return Ok(false);
        };
        if !self.ops.supports_nax() || hw < 4 || c_dim < 8 {
            return Ok(false);
        }
        let hist_t = t_k.saturating_sub(t_q);
        let scale = 1.0_f32 / (c_dim as f32).sqrt();
        let min_k_rows = t_k * hw;
        if scores_scratch.byte_len() < hw * min_k_rows * 2 {
            return Ok(false);
        }
        let rows_u = u32::try_from(hw)
            .map_err(|_| MovieRollError::Invariant("hw overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| MovieRollError::Invariant("c_dim overflows u32".to_owned()))?;

        for tq in 0..t_q {
            let max_k_rows = ((hist_t + tq + 1) * hw).min(min_k_rows);
            let q_f = q.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            let k_f = k.subslice(0, max_k_rows * c_dim * 2)?;
            let v_f = v.subslice(0, max_k_rows * c_dim * 2)?;
            let s_f = BufferSlice::whole(scores_scratch).subslice(0, hw * max_k_rows * 2)?;
            let o_f = out.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;

            // 1. S[hw, max_k_rows] = Q_f[hw, c] @ K[max_k_rows, c]^T (zero-barrier NAX NT GEMM)
            self.ops
                .linear_bf16_slices(batch, q_f, k_f, None, s_f, hw, c_dim, max_k_rows, true)?;

            // 2. In-place rowwise exp2 softmax over S[hw, max_k_rows]
            let mk_u = u32::try_from(max_k_rows)
                .map_err(|_| MovieRollError::Invariant("max_k_rows overflows u32".to_owned()))?;
            batch.set_pipeline(&self.row_softmax_scale_bf16);
            batch.set_slice(0, s_f);
            batch.set_bytes(1, &rows_u);
            batch.set_bytes(2, &mk_u);
            batch.set_bytes(3, &mk_u);
            batch.set_bytes(4, &scale);
            batch.dispatch_threadgroups((hw, 1, 1), (256, 1, 1));

            // 3. O_f[hw, c] = S[hw, max_k_rows] @ V[max_k_rows, c] (zero-barrier NAX NN GEMM)
            batch.set_pipeline(nn_pipe);
            batch.set_slice(0, s_f);
            batch.set_slice(1, v_f);
            batch.set_slice(2, o_f);
            batch.set_bytes(3, &rows_u);
            batch.set_bytes(4, &mk_u);
            batch.set_bytes(5, &c_u);
            batch.dispatch_threadgroups((c_dim.div_ceil(64), hw.div_ceil(64), 1), (128, 1, 1));
        }
        Ok(true)
    }

    /// Executes Metal 4 NAX Direct Implicit-GEMM 3x3x3 Causal Conv3D with fused bias and optional
    /// residual add (eliminates global `im2col` HBM traffic for all `c_in % 64 == 0` VAE layers).
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_nax_metal(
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
        let Some(conv_pipe) = self.vae_conv3d_nax_bf16.as_ref() else {
            return Ok(false);
        };
        let crate::gpu::GpuWeightStorage::Bf16(w_buf) = &linear.storage else {
            return Ok(false);
        };
        if t_in == 0
            || h_in == 0
            || w_in == 0
            || c_in == 0
            || !c_in.is_multiple_of(64)
            || c_out == 0
            || !x.offset().is_multiple_of(16)
            || !out.offset().is_multiple_of(16)
            || cache.is_some_and(|c| !c.offset().is_multiple_of(16))
            || residual.is_some_and(|r| !r.offset().is_multiple_of(16))
        {
            return Ok(false);
        }
        let n_tiles = c_out.div_ceil(64);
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

        batch.set_pipeline(conv_pipe);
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
        batch.dispatch_threadgroups((w_in.div_ceil(16), h_in.div_ceil(4), grid_z), (128, 1, 1));
        Ok(true)
    }

    /// Borrows or grows one of the two ping-ponged BF16 dequantization scratch buffers (`bytes`
    /// minimum), avoiding WAR hazard stalls across back-to-back GEMMs in a single `ScopedBatch`.
    pub(crate) fn with_dequant_scratch<F>(&self, min_bytes: usize, f: F) -> Result<()>
    where
        F: FnOnce(&SharedBuffer) -> Result<()>,
    {
        let slot = self
            .dequant_slot
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            & 1;
        let mut guard = self
            .dequant_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("dequant_scratch mutex poisoned".to_owned()))?;
        let need_alloc = guard[slot]
            .as_ref()
            .is_none_or(|buf| buf.byte_len() < min_bytes);
        if need_alloc {
            guard[slot] = Some(self.alloc_buffer(min_bytes)?);
        }
        let buf = guard[slot]
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("dequant_scratch missing".to_owned()))?;
        f(buf)
    }

    #[cfg(feature = "cuda")]
    fn ensure_int8_w8a8_scratch<'a>(
        &self,
        guard: &'a mut Option<crate::gpu::Int8W8A8Scratch>,
        x_i8_bytes: usize,
        x_sc_bytes: usize,
        acc_bytes: usize,
    ) -> Result<&'a crate::gpu::Int8W8A8Scratch> {
        if let Some(s) = guard.as_mut() {
            if s.x_i8.byte_len() < x_i8_bytes {
                s.x_i8 = self.alloc_buffer(x_i8_bytes)?;
            }
            if s.x_scales.byte_len() < x_sc_bytes {
                s.x_scales = self.alloc_buffer(x_sc_bytes)?;
            }
            if s.x_scales_alt.byte_len() < x_sc_bytes {
                s.x_scales_alt = self.alloc_buffer(x_sc_bytes)?;
            }
            if s.acc_i32.byte_len() < acc_bytes {
                s.acc_i32 = self.alloc_buffer(acc_bytes)?;
            }
        } else {
            *guard = Some(crate::gpu::Int8W8A8Scratch {
                x_i8: self.alloc_buffer(x_i8_bytes.max(16))?,
                x_scales: self.alloc_buffer(x_sc_bytes.max(16))?,
                x_scales_alt: self.alloc_buffer(x_sc_bytes.max(16))?,
                acc_i32: self.alloc_buffer(acc_bytes.max(16))?,
            });
        }
        guard
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("int8_w8a8_scratch missing".to_owned()))
    }

    #[cfg(feature = "cuda")]
    fn can_run_int8_w8a8(&self, m: usize, k: usize, n: usize) -> bool {
        self.rt.shared_context().cublaslt_enabled()
            && self.rt.compute_capability() >= (7, 5)
            && m >= 4
            && k.is_multiple_of(4)
            && n.is_multiple_of(4)
            && (m as u64).saturating_mul(n as u64).saturating_mul(k as u64) >= 32_768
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
        if !self.can_run_int8_w8a8(m, k, n) {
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
        let scratch =
            self.ensure_int8_w8a8_scratch(&mut guard, x_i8_bytes, x_sc_bytes, acc_bytes)?;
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

    /// Fallback rowwise FP8 E4M3 -> BF16 weight dequantization on CUDA (when cuBLASLt is off).
    #[cfg(feature = "cuda")]
    pub fn dequant_fp8_rowwise_bf16(
        &self,
        batch: &ScopedBatch,
        w_fp8: BufferSlice<'_>,
        scales_f32: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let total = rows * cols;
        if total == 0 {
            return Ok(());
        }
        let r_u = u32::try_from(rows)
            .map_err(|_| MovieRollError::Invariant("rows overflows u32".to_owned()))?;
        let c_u = u32::try_from(cols)
            .map_err(|_| MovieRollError::Invariant("cols overflows u32".to_owned()))?;
        batch.set_pipeline(&self.dequant_fp8_rowwise_bf16);
        batch.set_slice(0, w_fp8);
        batch.set_slice(1, scales_f32);
        batch.set_slice(2, out_bf16);
        batch.set_bytes(3, &r_u);
        batch.set_bytes(4, &c_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn can_run_fp8_w8a8(&self, m: usize, k: usize, n: usize) -> bool {
        let m_pad = m.next_multiple_of(16);
        self.supports_cuda_fp8_tensor_cores()
            && self.rt.shared_context().cublaslt_enabled()
            && m > 0
            && k >= 16
            && n >= 16
            && k.is_multiple_of(16)
            && n.is_multiple_of(16)
            && (m_pad as u64)
                .saturating_mul(n as u64)
                .saturating_mul(k as u64)
                >= 32_768
    }

    /// Executes SM89+/SM120 native rowwise FP8 E4M3 W8A8 GEMM (`cuBLASLt` `FAST_ACCUM=1`,
    /// `BF16` intermediate accumulator) + vectorized rowwise dequant/bias epilogue
    /// (`clade:DES-592`).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_linear_fp8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        w_fp8: &SharedBuffer,
        w_scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool> {
        if !self.can_run_fp8_w8a8(m, k, n)
            || !x_bf16.offset().is_multiple_of(8)
            || !y_bf16.offset().is_multiple_of(8)
        {
            return Ok(false);
        }
        let m_pad = m.next_multiple_of(16);
        let x_fp8_bytes = m_pad * k;
        let x_sc_bytes = m * 4;
        let acc_bytes = m_pad * n * 2;
        let mut guard = self
            .int8_w8a8_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("int8_w8a8_scratch poisoned".to_owned()))?;
        let scratch =
            self.ensure_int8_w8a8_scratch(&mut guard, x_fp8_bytes, x_sc_bytes, acc_bytes)?;
        let x_fp8_s = BufferSlice::whole(&scratch.x_i8).subslice(0, x_fp8_bytes)?;
        let x_sc_s = BufferSlice::whole(&scratch.x_scales).subslice(0, x_sc_bytes)?;
        let acc_s = BufferSlice::whole(&scratch.acc_i32).subslice(0, acc_bytes)?;

        let m_u = u32::try_from(m)
            .map_err(|_| MovieRollError::Invariant("m overflows u32".to_owned()))?;
        let k4_u = u32::try_from(k / 4)
            .map_err(|_| MovieRollError::Invariant("k4 overflows u32".to_owned()))?;
        batch.set_pipeline(&self.quantize_rowwise_fp8);
        batch.set_slice(0, x_bf16);
        batch.set_slice(1, x_fp8_s);
        batch.set_slice(2, x_sc_s);
        batch.set_bytes(3, &m_u);
        batch.set_bytes(4, &k4_u);
        batch.dispatch_threadgroups((m_pad, 1, 1), (256, 1, 1));

        let desc = tensa_core::GemmDescriptor {
            layout: tensa_core::GemmLayout::Nt,
            in_dtype: tensa_core::DType::F8E4M3,
            out_dtype: tensa_core::DType::BF16,
            m: m_pad,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
        };
        let one_s = BufferSlice::whole(&self.one_f32).subslice(0, 4)?;
        if !batch.try_encode_fp8_gemm(
            x_fp8_s,
            BufferSlice::whole(w_fp8).subslice(0, n * k)?,
            one_s,
            one_s,
            None,
            acc_s,
            desc,
        )? {
            return Ok(false);
        }

        let cols4 = n / 4;
        let cols4_u = u32::try_from(cols4)
            .map_err(|_| MovieRollError::Invariant("cols4 overflows u32".to_owned()))?;
        let has_bias = u32::from(bias_bf16.is_some());
        let bias_buf = bias_bf16.unwrap_or(&self.dummy_buf);
        batch.set_pipeline(&self.dequant_bf16_to_bf16_vec4_epilogue);
        batch.set_slice(0, acc_s);
        batch.set_slice(1, x_sc_s);
        batch.set_buffer(2, w_scales_f32, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, y_bf16);
        batch.set_bytes(5, &m_u);
        batch.set_bytes(6, &cols4_u);
        batch.set_bytes(7, &has_bias);
        batch.dispatch_threadgroups((cols4.div_ceil(256), m, 1), (256, 1, 1));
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

    /// Fused `AdaLN+Quant_I8 -> cuBLASLt INT8 QKV -> i32 Dequant + Split + QK-RMSNorm + optional
    /// 3D RoPE` (`clade:DES-592`). Eliminates the 238 MiB `img_qkv` BF16 write/read and separate
    /// Q/K RoPE HBM passes (~320 GB/round saved).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_adaln_qkv_split_qknorm_rope_int8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        qkv_lin: &GpuLinear,
        q_norm: BufferSlice<'_>,
        k_norm: BufferSlice<'_>,
        rope: Option<(BufferSlice<'_>, BufferSlice<'_>, bool, bool)>,
        q_out: BufferSlice<'_>,
        k_out: BufferSlice<'_>,
        v_out: BufferSlice<'_>,
        num_tokens: usize,
        heads_num: usize,
        head_dim: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<bool> {
        let (weight_buf, scales_f32, is_fp8) = match &qkv_lin.storage {
            crate::gpu::GpuWeightStorage::Fp8Rowwise {
                weight_fp8,
                scales_f32,
            } => (weight_fp8, scales_f32, true),
            crate::gpu::GpuWeightStorage::Int8Rowwise {
                weight_i8,
                scales_f32,
            } => (weight_i8, scales_f32, false),
            crate::gpu::GpuWeightStorage::Bf16(_) => return Ok(false),
        };
        let hidden = heads_num * head_dim;
        if head_dim != 128
            || hidden > 2048
            || qkv_lin.in_features != hidden
            || qkv_lin.out_features != 3 * hidden
            || (is_fp8 && !self.can_run_fp8_w8a8(num_tokens, hidden, 3 * hidden))
            || (!is_fp8 && !self.can_run_int8_w8a8(num_tokens, hidden, 3 * hidden))
            || !mod_stride.is_multiple_of(8)
            || !x_bf16.offset().is_multiple_of(16)
            || !shift.offset().is_multiple_of(16)
            || !scale.offset().is_multiple_of(16)
            || !q_out.offset().is_multiple_of(8)
            || !k_out.offset().is_multiple_of(8)
            || !v_out.offset().is_multiple_of(8)
        {
            return Ok(false);
        }
        let m_pad = if is_fp8 {
            num_tokens.next_multiple_of(16)
        } else {
            num_tokens
        };
        let x_q_bytes = m_pad * hidden;
        let x_sc_bytes = num_tokens * 4;
        let acc_bytes = m_pad * 3 * hidden * if is_fp8 { 2 } else { 4 };
        let mut guard = self
            .int8_w8a8_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("int8_w8a8_scratch poisoned".to_owned()))?;
        let scratch =
            self.ensure_int8_w8a8_scratch(&mut guard, x_q_bytes, x_sc_bytes, acc_bytes)?;
        let x_q_slice = BufferSlice::whole(&scratch.x_i8).subslice(0, x_q_bytes)?;
        let x_sc_slice = BufferSlice::whole(&scratch.x_scales).subslice(0, x_sc_bytes)?;
        let acc_slice = BufferSlice::whole(&scratch.acc_i32).subslice(0, acc_bytes)?;

        let n_u = u32::try_from(num_tokens)
            .map_err(|_| MovieRollError::Invariant("num_tokens overflows u32".to_owned()))?;
        let d_u = u32::try_from(hidden)
            .map_err(|_| MovieRollError::Invariant("hidden overflows u32".to_owned()))?;
        let tpf_u = u32::try_from(tpf.max(1))
            .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;
        let ms_u = u32::try_from(mod_stride)
            .map_err(|_| MovieRollError::Invariant("mod_stride overflows u32".to_owned()))?;

        if is_fp8 {
            batch.set_pipeline(&self.adaln_modulate_quantize_fp8);
            batch.set_slice(0, x_bf16);
            batch.set_slice(1, shift);
            batch.set_slice(2, scale);
            batch.set_slice(3, x_q_slice);
            batch.set_slice(4, x_sc_slice);
            batch.set_bytes(5, &n_u);
            batch.set_bytes(6, &d_u);
            batch.set_bytes(7, &tpf_u);
            batch.set_bytes(8, &eps);
            batch.set_bytes(9, &ms_u);
            batch.dispatch_threadgroups((m_pad, 1, 1), (256, 1, 1));

            let desc = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::F8E4M3,
                out_dtype: tensa_core::DType::BF16,
                m: m_pad,
                n: 3 * hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            };
            let one_s = BufferSlice::whole(&self.one_f32).subslice(0, 4)?;
            if !batch.try_encode_fp8_gemm(
                x_q_slice,
                BufferSlice::whole(weight_buf).subslice(0, 3 * hidden * hidden)?,
                one_s,
                one_s,
                None,
                acc_slice,
                desc,
            )? {
                return Ok(false);
            }
        } else {
            batch.set_pipeline(&self.adaln_modulate_quantize_i8);
            batch.set_slice(0, x_bf16);
            batch.set_slice(1, shift);
            batch.set_slice(2, scale);
            batch.set_slice(3, x_q_slice);
            batch.set_slice(4, x_sc_slice);
            batch.set_bytes(5, &d_u);
            batch.set_bytes(6, &tpf_u);
            batch.set_bytes(7, &eps);
            batch.set_bytes(8, &ms_u);
            batch.dispatch_threadgroups((num_tokens, 1, 1), (256, 1, 1));

            let desc = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::I8,
                out_dtype: tensa_core::DType::I32,
                m: num_tokens,
                n: 3 * hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_gemm(
                x_q_slice,
                BufferSlice::whole(weight_buf).subslice(0, 3 * hidden * hidden)?,
                None,
                acc_slice,
                desc,
            )? {
                return Ok(false);
            }
        }

        let h_u = u32::try_from(heads_num)
            .map_err(|_| MovieRollError::Invariant("heads_num overflows u32".to_owned()))?;
        let has_bias = u32::from(qkv_lin.bias.is_some());
        let bias_buf = qkv_lin.bias.as_ref().unwrap_or(&self.dummy_buf);
        let (cos_s, sin_s, apply_q, apply_k) = match rope {
            Some((c, s, aq, ak)) => (c, s, u32::from(aq), u32::from(ak)),
            None => (
                BufferSlice::whole(&self.dummy_buf),
                BufferSlice::whole(&self.dummy_buf),
                0u32,
                0u32,
            ),
        };

        batch.set_pipeline(if is_fp8 {
            &self.qkv_bf16_split_qknorm_rope_bf16
        } else {
            &self.qkv_i32_split_qknorm_rope_bf16
        });
        batch.set_slice(0, acc_slice);
        batch.set_slice(1, x_sc_slice);
        batch.set_buffer(2, scales_f32, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, q_norm);
        batch.set_slice(5, k_norm);
        batch.set_slice(6, cos_s);
        batch.set_slice(7, sin_s);
        batch.set_slice(8, q_out);
        batch.set_slice(9, k_out);
        batch.set_slice(10, v_out);
        batch.set_bytes(11, &n_u);
        batch.set_bytes(12, &h_u);
        batch.set_bytes(13, &eps);
        batch.set_bytes(14, &has_bias);
        batch.set_bytes(15, &apply_q);
        batch.set_bytes(16, &apply_k);
        batch.dispatch_threadgroups((heads_num.div_ceil(4), num_tokens, 1), (128, 1, 1));
        Ok(true)
    }

    /// Fused `Quant_I8 -> cuBLASLt INT8 GEMM -> i32 Dequant + Strided Gate Residual`
    /// (`clade:DES-592`). Eliminates `scratch_proj` BF16 write/read for `attn_proj`.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_linear_gate_residual_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        lin: &GpuLinear,
        res_in: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        tpf: usize,
        mod_stride: usize,
    ) -> Result<bool> {
        let (weight_buf, scales_f32, is_fp8) = match &lin.storage {
            crate::gpu::GpuWeightStorage::Fp8Rowwise {
                weight_fp8,
                scales_f32,
            } => (weight_fp8, scales_f32, true),
            crate::gpu::GpuWeightStorage::Int8Rowwise {
                weight_i8,
                scales_f32,
            } => (weight_i8, scales_f32, false),
            crate::gpu::GpuWeightStorage::Bf16(_) => return Ok(false),
        };
        let k = lin.in_features;
        let n = lin.out_features;
        if (is_fp8 && !self.can_run_fp8_w8a8(rows, k, n))
            || (!is_fp8 && !self.can_run_int8_w8a8(rows, k, n))
            || !n.is_multiple_of(4)
            || !mod_stride.is_multiple_of(4)
            || !x_bf16.offset().is_multiple_of(8)
            || !res_in.offset().is_multiple_of(8)
            || !gate.offset().is_multiple_of(8)
            || !out_bf16.offset().is_multiple_of(8)
        {
            return Ok(false);
        }
        let m_pad = if is_fp8 {
            rows.next_multiple_of(16)
        } else {
            rows
        };
        let x_q_bytes = m_pad * k;
        let x_sc_bytes = rows * 4;
        let acc_bytes = m_pad * n * if is_fp8 { 2 } else { 4 };
        let mut guard = self
            .int8_w8a8_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("int8_w8a8_scratch poisoned".to_owned()))?;
        let scratch =
            self.ensure_int8_w8a8_scratch(&mut guard, x_q_bytes, x_sc_bytes, acc_bytes)?;
        let x_q_slice = BufferSlice::whole(&scratch.x_i8).subslice(0, x_q_bytes)?;
        let x_sc_slice = BufferSlice::whole(&scratch.x_scales).subslice(0, x_sc_bytes)?;
        let acc_slice = BufferSlice::whole(&scratch.acc_i32).subslice(0, acc_bytes)?;

        let rows_u = u32::try_from(rows)
            .map_err(|_| MovieRollError::Invariant("rows overflows u32".to_owned()))?;
        if is_fp8 {
            let k4_u = u32::try_from(k / 4)
                .map_err(|_| MovieRollError::Invariant("k4 overflows u32".to_owned()))?;
            batch.set_pipeline(&self.quantize_rowwise_fp8);
            batch.set_slice(0, x_bf16);
            batch.set_slice(1, x_q_slice);
            batch.set_slice(2, x_sc_slice);
            batch.set_bytes(3, &rows_u);
            batch.set_bytes(4, &k4_u);
            batch.dispatch_threadgroups((m_pad, 1, 1), (256, 1, 1));

            let desc = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::F8E4M3,
                out_dtype: tensa_core::DType::BF16,
                m: m_pad,
                n,
                k,
                alpha: 1.0,
                beta: 0.0,
            };
            let one_s = BufferSlice::whole(&self.one_f32).subslice(0, 4)?;
            if !batch.try_encode_fp8_gemm(
                x_q_slice,
                BufferSlice::whole(weight_buf).subslice(0, n * k)?,
                one_s,
                one_s,
                None,
                acc_slice,
                desc,
            )? {
                return Ok(false);
            }
        } else {
            let k_u = u32::try_from(k)
                .map_err(|_| MovieRollError::Invariant("k overflows u32".to_owned()))?;
            batch.set_pipeline(&self.quantize_rowwise_i8);
            batch.set_slice(0, x_bf16);
            batch.set_slice(1, x_q_slice);
            batch.set_slice(2, x_sc_slice);
            batch.set_bytes(3, &k_u);
            batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));

            let desc = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::I8,
                out_dtype: tensa_core::DType::I32,
                m: rows,
                n,
                k,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_gemm(
                x_q_slice,
                BufferSlice::whole(weight_buf).subslice(0, n * k)?,
                None,
                acc_slice,
                desc,
            )? {
                return Ok(false);
            }
        }

        let cols4 = n / 4;
        let cols4_u = u32::try_from(cols4)
            .map_err(|_| MovieRollError::Invariant("cols4 overflows u32".to_owned()))?;
        let tpf_u = u32::try_from(tpf.max(1))
            .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;
        let ms4_u = u32::try_from(mod_stride / 4)
            .map_err(|_| MovieRollError::Invariant("mod_stride4 overflows u32".to_owned()))?;
        let has_bias = u32::from(lin.bias.is_some());
        let bias_buf = lin.bias.as_ref().unwrap_or(&self.dummy_buf);

        batch.set_pipeline(if is_fp8 {
            &self.dequant_bf16_gate_residual_bf16
        } else {
            &self.dequant_i32_gate_residual_bf16
        });
        batch.set_slice(0, acc_slice);
        batch.set_slice(1, x_sc_slice);
        batch.set_buffer(2, scales_f32, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, res_in);
        batch.set_slice(5, gate);
        batch.set_slice(6, out_bf16);
        batch.set_bytes(7, &rows_u);
        batch.set_bytes(8, &cols4_u);
        batch.set_bytes(9, &tpf_u);
        batch.set_bytes(10, &ms4_u);
        batch.set_bytes(11, &has_bias);
        batch.dispatch_threadgroups((cols4.div_ceil(256), rows, 1), (256, 1, 1));
        Ok(true)
    }

    /// Fully fused MLP block (`AdaLN+Quant_I8 -> FC1(INT8->i32) -> i32 Dequant+GELU+Quant_I8 ->
    /// FC2(INT8->i32) -> i32 Dequant+GateResidual`, `clade:DES-592`). Eliminates BOTH `scratch_mlp`
    /// (318 MiB) and `scratch_proj` (80 MiB) BF16 intermediates (~260 GB/round HBM saved).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_adaln_mlp_fused_gate_residual_int8_cuda(
        &self,
        batch: &ScopedBatch,
        res_in: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        fc1: &GpuLinear,
        fc2: &GpuLinear,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<bool> {
        let (w1_buf, w1_sc, w2_buf, w2_sc, is_fp8) = match (&fc1.storage, &fc2.storage) {
            (
                crate::gpu::GpuWeightStorage::Fp8Rowwise {
                    weight_fp8: w1,
                    scales_f32: s1,
                },
                crate::gpu::GpuWeightStorage::Fp8Rowwise {
                    weight_fp8: w2,
                    scales_f32: s2,
                },
            ) => (w1, s1, w2, s2, true),
            (
                crate::gpu::GpuWeightStorage::Int8Rowwise {
                    weight_i8: w1,
                    scales_f32: s1,
                },
                crate::gpu::GpuWeightStorage::Int8Rowwise {
                    weight_i8: w2,
                    scales_f32: s2,
                },
            ) => (w1, s1, w2, s2, false),
            _ => return Ok(false),
        };
        let h = fc1.in_features;
        let mlp_h = fc1.out_features;
        if fc2.in_features != mlp_h
            || fc2.out_features != h
            || h > 2048
            || !h.is_multiple_of(8)
            || !mlp_h.is_multiple_of(4)
            || !mod_stride.is_multiple_of(8)
            || (is_fp8
                && (!self.can_run_fp8_w8a8(rows, h, mlp_h)
                    || !self.can_run_fp8_w8a8(rows, mlp_h, h)))
            || (!is_fp8
                && (!self.can_run_int8_w8a8(rows, h, mlp_h)
                    || !self.can_run_int8_w8a8(rows, mlp_h, h)))
            || !res_in.offset().is_multiple_of(16)
            || !shift.offset().is_multiple_of(16)
            || !scale.offset().is_multiple_of(16)
            || !gate.offset().is_multiple_of(8)
            || !out_bf16.offset().is_multiple_of(8)
        {
            return Ok(false);
        }

        let m_pad = if is_fp8 {
            rows.next_multiple_of(16)
        } else {
            rows
        };
        let acc_elem_bytes = if is_fp8 { 2 } else { 4 };
        let max_x_q = m_pad * h.max(mlp_h);
        let x_sc_bytes = rows * 4;
        let max_acc = m_pad * mlp_h.max(h) * acc_elem_bytes;
        let mut guard = self
            .int8_w8a8_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("int8_w8a8_scratch poisoned".to_owned()))?;
        let scratch = self.ensure_int8_w8a8_scratch(&mut guard, max_x_q, x_sc_bytes, max_acc)?;

        let x1_q = BufferSlice::whole(&scratch.x_i8).subslice(0, m_pad * h)?;
        let x1_sc = BufferSlice::whole(&scratch.x_scales).subslice(0, x_sc_bytes)?;
        let acc1 =
            BufferSlice::whole(&scratch.acc_i32).subslice(0, m_pad * mlp_h * acc_elem_bytes)?;
        let x2_q = BufferSlice::whole(&scratch.x_i8).subslice(0, m_pad * mlp_h)?;
        let x2_sc = BufferSlice::whole(&scratch.x_scales_alt).subslice(0, x_sc_bytes)?;
        let acc2 = BufferSlice::whole(&scratch.acc_i32).subslice(0, m_pad * h * acc_elem_bytes)?;

        let rows_u = u32::try_from(rows)
            .map_err(|_| MovieRollError::Invariant("rows overflows u32".to_owned()))?;
        let h_u = u32::try_from(h)
            .map_err(|_| MovieRollError::Invariant("h overflows u32".to_owned()))?;
        let tpf_u = u32::try_from(tpf.max(1))
            .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;
        let ms_u = u32::try_from(mod_stride)
            .map_err(|_| MovieRollError::Invariant("mod_stride overflows u32".to_owned()))?;
        let has_b1 = u32::from(fc1.bias.is_some());
        let b1_buf = fc1.bias.as_ref().unwrap_or(&self.dummy_buf);

        if is_fp8 {
            let one_s = BufferSlice::whole(&self.one_f32).subslice(0, 4)?;
            // 1. AdaLN + quantize -> x1_fp8, x1_sc
            batch.set_pipeline(&self.adaln_modulate_quantize_fp8);
            batch.set_slice(0, res_in);
            batch.set_slice(1, shift);
            batch.set_slice(2, scale);
            batch.set_slice(3, x1_q);
            batch.set_slice(4, x1_sc);
            batch.set_bytes(5, &rows_u);
            batch.set_bytes(6, &h_u);
            batch.set_bytes(7, &tpf_u);
            batch.set_bytes(8, &eps);
            batch.set_bytes(9, &ms_u);
            batch.dispatch_threadgroups((m_pad, 1, 1), (256, 1, 1));

            // 2. FC1 FP8 GEMM -> acc1 (bf16)
            let desc1 = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::F8E4M3,
                out_dtype: tensa_core::DType::BF16,
                m: m_pad,
                n: mlp_h,
                k: h,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_fp8_gemm(
                x1_q,
                BufferSlice::whole(w1_buf).subslice(0, mlp_h * h)?,
                one_s,
                one_s,
                None,
                acc1,
                desc1,
            )? {
                return Ok(false);
            }

            // 3. Fused BF16 dequant + bias + GELU + rowwise FP8 quantize -> x2_fp8, x2_sc
            let mlp4_u = u32::try_from(mlp_h / 4)
                .map_err(|_| MovieRollError::Invariant("mlp4 overflows u32".to_owned()))?;
            batch.set_pipeline(&self.dequant_bf16_gelu_quantize_fp8);
            batch.set_slice(0, acc1);
            batch.set_slice(1, x1_sc);
            batch.set_buffer(2, w1_sc, 0);
            batch.set_buffer(3, b1_buf, 0);
            batch.set_slice(4, x2_q);
            batch.set_slice(5, x2_sc);
            batch.set_bytes(6, &rows_u);
            batch.set_bytes(7, &mlp4_u);
            batch.set_bytes(8, &has_b1);
            batch.dispatch_threadgroups((m_pad, 1, 1), (256, 1, 1));

            // 4. FC2 FP8 GEMM -> acc2 (bf16)
            let desc2 = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::F8E4M3,
                out_dtype: tensa_core::DType::BF16,
                m: m_pad,
                n: h,
                k: mlp_h,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_fp8_gemm(
                x2_q,
                BufferSlice::whole(w2_buf).subslice(0, h * mlp_h)?,
                one_s,
                one_s,
                None,
                acc2,
                desc2,
            )? {
                return Ok(false);
            }
        } else {
            let mlp_u = u32::try_from(mlp_h)
                .map_err(|_| MovieRollError::Invariant("mlp_h overflows u32".to_owned()))?;
            // 1. AdaLN + quantize -> x1_i8, x1_sc
            batch.set_pipeline(&self.adaln_modulate_quantize_i8);
            batch.set_slice(0, res_in);
            batch.set_slice(1, shift);
            batch.set_slice(2, scale);
            batch.set_slice(3, x1_q);
            batch.set_slice(4, x1_sc);
            batch.set_bytes(5, &h_u);
            batch.set_bytes(6, &tpf_u);
            batch.set_bytes(7, &eps);
            batch.set_bytes(8, &ms_u);
            batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));

            // 2. FC1 INT8 GEMM -> acc1 (i32)
            let desc1 = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::I8,
                out_dtype: tensa_core::DType::I32,
                m: rows,
                n: mlp_h,
                k: h,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_gemm(
                x1_q,
                BufferSlice::whole(w1_buf).subslice(0, mlp_h * h)?,
                None,
                acc1,
                desc1,
            )? {
                return Ok(false);
            }

            // 3. Fused i32 dequant + bias + GELU + rowwise INT8 quantize -> x2_i8, x2_sc
            batch.set_pipeline(&self.dequant_i32_gelu_quantize_i8);
            batch.set_slice(0, acc1);
            batch.set_slice(1, x1_sc);
            batch.set_buffer(2, w1_sc, 0);
            batch.set_buffer(3, b1_buf, 0);
            batch.set_slice(4, x2_q);
            batch.set_slice(5, x2_sc);
            batch.set_bytes(6, &mlp_u);
            batch.set_bytes(7, &has_b1);
            batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));

            // 4. FC2 INT8 GEMM -> acc2 (i32)
            let desc2 = tensa_core::GemmDescriptor {
                layout: tensa_core::GemmLayout::Nt,
                in_dtype: tensa_core::DType::I8,
                out_dtype: tensa_core::DType::I32,
                m: rows,
                n: h,
                k: mlp_h,
                alpha: 1.0,
                beta: 0.0,
            };
            if !batch.try_encode_gemm(
                x2_q,
                BufferSlice::whole(w2_buf).subslice(0, h * mlp_h)?,
                None,
                acc2,
                desc2,
            )? {
                return Ok(false);
            }
        }

        // 5. Fused dequant + bias + strided gate residual -> out_bf16
        let cols4 = h / 4;
        let cols4_u = u32::try_from(cols4)
            .map_err(|_| MovieRollError::Invariant("cols4 overflows u32".to_owned()))?;
        let ms4_u = u32::try_from(mod_stride / 4)
            .map_err(|_| MovieRollError::Invariant("mod_stride4 overflows u32".to_owned()))?;
        let has_b2 = u32::from(fc2.bias.is_some());
        let b2_buf = fc2.bias.as_ref().unwrap_or(&self.dummy_buf);

        batch.set_pipeline(if is_fp8 {
            &self.dequant_bf16_gate_residual_bf16
        } else {
            &self.dequant_i32_gate_residual_bf16
        });
        batch.set_slice(0, acc2);
        batch.set_slice(1, x2_sc);
        batch.set_buffer(2, w2_sc, 0);
        batch.set_buffer(3, b2_buf, 0);
        batch.set_slice(4, res_in);
        batch.set_slice(5, gate);
        batch.set_slice(6, out_bf16);
        batch.set_bytes(7, &rows_u);
        batch.set_bytes(8, &cols4_u);
        batch.set_bytes(9, &tpf_u);
        batch.set_bytes(10, &ms4_u);
        batch.set_bytes(11, &has_b2);
        batch.dispatch_threadgroups((cols4.div_ceil(256), rows, 1), (256, 1, 1));
        Ok(true)
    }

    /// Executes SM80+/SM120 Smooth-K SageAttention (`INT8 m16n8k32 QK^T` + `BF16 P@V`) with
    /// optional SpargeAttn protected block-sparse K-block selection (`clade:DES-592`).
    ///
    /// When `topk_ratio >= 0.999` or `n_kb > 1024`, runs dense SageAttention (`is_sparse = 0`).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_sdpa_sage_sparge_d128_cuda(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        q_len: usize,
        k_len: usize,
        img_k_len: usize,
        past_tokens: usize,
        tpf: usize,
        heads_num: usize,
        head_dim: usize,
        topk_ratio: f32,
    ) -> Result<bool> {
        if self.rt.compute_capability() < (8, 0)
            || head_dim != 128
            || q_len == 0
            || k_len == 0
            || heads_num == 0
            || !q.offset().is_multiple_of(16)
            || !k.offset().is_multiple_of(16)
            || !v.offset().is_multiple_of(16)
            || !out.offset().is_multiple_of(16)
        {
            return Ok(false);
        }

        let n_qb = q_len.div_ceil(64);
        let n_kb = k_len.div_ceil(64);
        let use_sparse = topk_ratio < 0.999 && n_kb > 4 && n_kb <= 2048;
        let use_sage2_fp8 = self.supports_cuda_fp8_tensor_cores();
        let max_k = n_kb;

        let k_mean_part_bytes = (heads_num * 16 * 128 * 4).max(16);
        let q_i8_bytes = (heads_num * q_len * 128).max(16);
        let q_sc_bytes = (heads_num * q_len * 4).max(16);
        let q_mean_bytes = (heads_num * n_qb * 128 * 4).max(16);
        let k_i8_bytes = (heads_num * k_len * 128).max(16);
        let k_sc_bytes = (heads_num * n_kb * 4).max(16);
        let k_mean_bytes = (heads_num * n_kb * 128 * 4).max(16);
        let act_blocks_bytes = if use_sparse {
            (heads_num * n_qb * max_k * 2).max(16)
        } else {
            16
        };
        let act_counts_bytes = if use_sparse {
            (heads_num * n_qb * 2).max(16)
        } else {
            16
        };
        let v_fp8_bytes = if use_sage2_fp8 {
            (heads_num * n_kb * 128 * 64).max(16)
        } else {
            16
        };
        let v_sc_bytes = if use_sage2_fp8 {
            (heads_num * 128 * 4).max(16)
        } else {
            16
        };

        let mut guard = self
            .sage_sparge_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("sage_sparge_scratch poisoned".to_owned()))?;
        if let Some(s) = guard.as_mut() {
            if s.k_mean_part.byte_len() < k_mean_part_bytes {
                s.k_mean_part = self.alloc_buffer(k_mean_part_bytes)?;
            }
            if s.q_i8.byte_len() < q_i8_bytes {
                s.q_i8 = self.alloc_buffer(q_i8_bytes)?;
            }
            if s.q_scales.byte_len() < q_sc_bytes {
                s.q_scales = self.alloc_buffer(q_sc_bytes)?;
            }
            if s.q_mean.byte_len() < q_mean_bytes {
                s.q_mean = self.alloc_buffer(q_mean_bytes)?;
            }
            if s.k_i8.byte_len() < k_i8_bytes {
                s.k_i8 = self.alloc_buffer(k_i8_bytes)?;
            }
            if s.k_scales.byte_len() < k_sc_bytes {
                s.k_scales = self.alloc_buffer(k_sc_bytes)?;
            }
            if s.k_mean.byte_len() < k_mean_bytes {
                s.k_mean = self.alloc_buffer(k_mean_bytes)?;
            }
            if s.active_k_blocks.byte_len() < act_blocks_bytes {
                s.active_k_blocks = self.alloc_buffer(act_blocks_bytes)?;
            }
            if s.active_k_counts.byte_len() < act_counts_bytes {
                s.active_k_counts = self.alloc_buffer(act_counts_bytes)?;
            }
            if s.v_fp8_t.byte_len() < v_fp8_bytes {
                s.v_fp8_t = self.alloc_buffer(v_fp8_bytes)?;
            }
            if s.v_scales.byte_len() < v_sc_bytes {
                s.v_scales = self.alloc_buffer(v_sc_bytes)?;
            }
        } else {
            *guard = Some(crate::gpu::SageSpargeScratch {
                k_mean_part: self.alloc_buffer(k_mean_part_bytes)?,
                q_i8: self.alloc_buffer(q_i8_bytes)?,
                q_scales: self.alloc_buffer(q_sc_bytes)?,
                q_mean: self.alloc_buffer(q_mean_bytes)?,
                k_i8: self.alloc_buffer(k_i8_bytes)?,
                k_scales: self.alloc_buffer(k_sc_bytes)?,
                k_mean: self.alloc_buffer(k_mean_bytes)?,
                active_k_blocks: self.alloc_buffer(act_blocks_bytes)?,
                active_k_counts: self.alloc_buffer(act_counts_bytes)?,
                v_fp8_t: self.alloc_buffer(v_fp8_bytes)?,
                v_scales: self.alloc_buffer(v_sc_bytes)?,
            });
        }
        let s = guard
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("sage_sparge_scratch missing".to_owned()))?;

        let q_u = u32::try_from(q_len)
            .map_err(|_| MovieRollError::Invariant("q_len overflows u32".to_owned()))?;
        let k_u = u32::try_from(k_len)
            .map_err(|_| MovieRollError::Invariant("k_len overflows u32".to_owned()))?;
        let h_u = u32::try_from(heads_num)
            .map_err(|_| MovieRollError::Invariant("heads_num overflows u32".to_owned()))?;

        // 1. Smooth-K partial channel mean
        batch.set_pipeline(&self.sage_k_mean_part_bf16);
        batch.set_slice(0, k);
        batch.set_buffer(1, &s.k_mean_part, 0);
        batch.set_bytes(2, &k_u);
        batch.set_bytes(3, &h_u);
        batch.dispatch_threadgroups((heads_num, 16, 1), (128, 1, 1));

        // 2. Quantize + pool Q -> head-major Q_i8, Q_scales, Q_mean
        batch.set_pipeline(&self.sage_quant_pool_q_bf16);
        batch.set_slice(0, q);
        batch.set_buffer(1, &s.q_i8, 0);
        batch.set_buffer(2, &s.q_scales, 0);
        batch.set_buffer(3, &s.q_mean, 0);
        batch.set_bytes(4, &q_u);
        batch.set_bytes(5, &h_u);
        batch.dispatch_threadgroups((heads_num, n_qb, 1), (128, 1, 1));

        // 3. Smooth-K + quantize + pool K -> head-major K_i8, K_scales, K_mean
        batch.set_pipeline(&self.sage_quant_pool_k_bf16);
        batch.set_slice(0, k);
        batch.set_buffer(1, &s.k_mean_part, 0);
        batch.set_buffer(2, &s.k_i8, 0);
        batch.set_buffer(3, &s.k_scales, 0);
        batch.set_buffer(4, &s.k_mean, 0);
        batch.set_bytes(5, &k_u);
        batch.set_bytes(6, &h_u);
        batch.dispatch_threadgroups((heads_num, n_kb, 1), (128, 1, 1));

        // 4. Optional SpargeAttn protected block selector
        let max_k_u = u32::try_from(max_k)
            .map_err(|_| MovieRollError::Invariant("max_k overflows u32".to_owned()))?;
        if use_sparse {
            let n_qb_u = u32::try_from(n_qb)
                .map_err(|_| MovieRollError::Invariant("n_qb overflows u32".to_owned()))?;
            let n_kb_u = u32::try_from(n_kb)
                .map_err(|_| MovieRollError::Invariant("n_kb overflows u32".to_owned()))?;
            let target_k = (((n_kb as f32) * topk_ratio).ceil() as usize).clamp(1, n_kb);
            let target_k_u = u32::try_from(target_k)
                .map_err(|_| MovieRollError::Invariant("target_k overflows u32".to_owned()))?;
            // Floor division ensures any partially-text K-block is marked mandatory.
            let img_k_blocks_u = u32::try_from((img_k_len / 64).min(n_kb))
                .map_err(|_| MovieRollError::Invariant("img_k_blocks overflows u32".to_owned()))?;
            let sink_protect_u = u32::try_from(if past_tokens > 0 && tpf > 0 {
                tpf.div_ceil(64).min(n_kb)
            } else {
                0
            })
            .map_err(|_| MovieRollError::Invariant("sink_protect overflows u32".to_owned()))?;
            let past_u = u32::try_from(past_tokens)
                .map_err(|_| MovieRollError::Invariant("past_tokens overflows u32".to_owned()))?;
            let tpf_u = u32::try_from(tpf)
                .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;

            batch.set_pipeline(&self.sparge_select_kblocks);
            batch.set_buffer(0, &s.q_mean, 0);
            batch.set_buffer(1, &s.k_mean, 0);
            batch.set_buffer(2, &s.active_k_blocks, 0);
            batch.set_buffer(3, &s.active_k_counts, 0);
            batch.set_bytes(4, &n_qb_u);
            batch.set_bytes(5, &n_kb_u);
            batch.set_bytes(6, &max_k_u);
            batch.set_bytes(7, &target_k_u);
            batch.set_bytes(8, &img_k_blocks_u);
            batch.set_bytes(9, &sink_protect_u);
            batch.set_bytes(10, &past_u);
            batch.set_bytes(11, &tpf_u);
            batch.set_bytes(12, &h_u);
            batch.dispatch_threadgroups((heads_num, n_qb, 1), (128, 1, 1));
        }

        // 5. SageAttention2 (SM89+/SM120: INT8 QK^T + FP8 E4M3 P@V, 4 CTAs/SM) or SageAttention
        //    (SM80: INT8 QK^T + BF16 P@V).
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let is_sparse_u = u32::from(use_sparse);
        if use_sage2_fp8 {
            // Reuse `s.k_mean_part` (already consumed by `mr_sage_quant_pool_k_bf16` on the FIFO
            // stream) as the 16-partition V absmax buffer.
            batch.set_pipeline(&self.sage_v_absmax_part_bf16);
            batch.set_slice(0, v);
            batch.set_buffer(1, &s.k_mean_part, 0);
            batch.set_bytes(2, &k_u);
            batch.set_bytes(3, &h_u);
            batch.dispatch_threadgroups((heads_num, 16, 1), (128, 1, 1));

            batch.set_pipeline(&self.sage_quant_pack_v_fp8);
            batch.set_slice(0, v);
            batch.set_buffer(1, &s.k_mean_part, 0);
            batch.set_buffer(2, &s.v_fp8_t, 0);
            batch.set_buffer(3, &s.v_scales, 0);
            batch.set_bytes(4, &k_u);
            batch.set_bytes(5, &h_u);
            batch.dispatch_threadgroups((heads_num, n_kb, 1), (128, 1, 1));

            batch.set_pipeline(&self.sdpa_sage2_fp8_d128_bf16);
            batch.set_buffer(0, &s.q_i8, 0);
            batch.set_buffer(1, &s.q_scales, 0);
            batch.set_buffer(2, &s.k_i8, 0);
            batch.set_buffer(3, &s.k_scales, 0);
            batch.set_buffer(4, &s.v_fp8_t, 0);
            batch.set_buffer(5, &s.v_scales, 0);
            batch.set_buffer(6, &s.active_k_blocks, 0);
            batch.set_buffer(7, &s.active_k_counts, 0);
            batch.set_slice(8, out);
            batch.set_bytes(9, &q_u);
            batch.set_bytes(10, &k_u);
            batch.set_bytes(11, &h_u);
            batch.set_bytes(12, &max_k_u);
            batch.set_bytes(13, &scale);
            batch.set_bytes(14, &is_sparse_u);
            batch.dispatch_threadgroups((heads_num, n_qb, 1), (128, 1, 1));
        } else {
            batch.set_pipeline(&self.sdpa_sage_i8_d128_bf16);
            batch.set_buffer(0, &s.q_i8, 0);
            batch.set_buffer(1, &s.q_scales, 0);
            batch.set_buffer(2, &s.k_i8, 0);
            batch.set_buffer(3, &s.k_scales, 0);
            batch.set_slice(4, v);
            batch.set_buffer(5, &s.active_k_blocks, 0);
            batch.set_buffer(6, &s.active_k_counts, 0);
            batch.set_slice(7, out);
            batch.set_bytes(8, &q_u);
            batch.set_bytes(9, &k_u);
            batch.set_bytes(10, &h_u);
            batch.set_bytes(11, &max_k_u);
            batch.set_bytes(12, &scale);
            batch.set_bytes(13, &is_sparse_u);
            batch.dispatch_threadgroups((heads_num, n_qb, 1), (128, 1, 1));
        }
        Ok(true)
    }

    /// Returns `true` when SM89+/SM120 native FP8 E4M3 Tensor Core kernels are supported.
    #[must_use]
    pub fn supports_cuda_fp8_tensor_cores(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.rt.shared_context().supports_fp8_tensor_cores()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Attempts SM89+/SM120 FP8 E4M3 Tensor Core direct implicit-GEMM 3x3x3 causal Conv3D
    /// (`BK=64`, 2x TC throughput vs BF16, `clade:DES-592` §5).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_tc_fp8_cuda(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        w_fp8: &SharedBuffer,
        w_scales: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        residual: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        c_out: usize,
        cache_t: usize,
    ) -> Result<bool> {
        if !self.supports_cuda_fp8_tensor_cores()
            || t_in == 0
            || h_in == 0
            || w_in == 0
            || c_in == 0
            || !c_in.is_multiple_of(64)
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
        let has_bias = u32::from(bias.is_some());
        let has_res = u32::from(residual.is_some());

        batch.set_pipeline(&self.vae_conv3d_tc_fp8);
        batch.set_slice(0, x);
        match cache {
            Some(c) => batch.set_slice(1, c),
            None => batch.set_buffer(1, &self.dummy_buf, 0),
        }
        batch.set_buffer(2, w_fp8, 0);
        batch.set_buffer(3, w_scales, 0);
        match bias {
            Some(b) => batch.set_buffer(4, b, 0),
            None => batch.set_buffer(4, &self.dummy_buf, 0),
        }
        match residual {
            Some(r) => batch.set_slice(5, r),
            None => batch.set_buffer(5, &self.dummy_buf, 0),
        }
        batch.set_slice(6, out);
        batch.set_bytes(7, &t_u);
        batch.set_bytes(8, &h_u);
        batch.set_bytes(9, &w_u);
        batch.set_bytes(10, &ci_u);
        batch.set_bytes(11, &co_u);
        batch.set_bytes(12, &ct_u);
        batch.set_bytes(13, &has_bias);
        batch.set_bytes(14, &has_res);
        batch.dispatch_threadgroups((w_in.div_ceil(16), h_in.div_ceil(4), grid_z), (256, 1, 1));
        Ok(true)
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

    /// Attempts direct fused `conv_out (c_in -> 3)` + RGB24 `u8` conversion on CUDA & Metal.
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_out3_rgb24_u8(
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
