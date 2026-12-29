//! FlashAttention-2, fused GEMM epilogues, ConvTranspose1d, Snake1d, AdaIN1d, and LSGAN.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::*;

impl<B: Backend> SharedAudioOps<B> {
    /// Encodes FlashAttention-2 Tiled 32x32 Matrix SDPA forward (`head_dim <= 64`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_flash_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        lse: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_flash_fwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_flash_fwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(16), heads, batch), (64, 1, 1))
    }

    /// Encodes FlashAttention-2 Tiled 32x32 Matrix SDPA backward (`dQ`, `dK`, `dV`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_flash_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        dout: B::View<'_>,
        lse: B::View<'_>,
        d_buf: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_flash_bwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_flash_bwd_dq)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, dout)?;
        enc.set_buffer(6, lse)?;
        enc.set_buffer(7, dq)?;
        enc.set_buffer(8, d_buf)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(16), heads, batch), (64, 1, 1))?;

        enc.set_kernel(&self.sdpa_flash_bwd_dkv)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, dout)?;
        enc.set_buffer(5, lse)?;
        enc.set_buffer(6, d_buf)?;
        enc.set_buffer(7, dk)?;
        enc.set_buffer(8, dv)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(16), heads, batch), (64, 1, 1))
    }

    /// Encodes epilogue-fused `pre = A @ B^T + bias; gelu = GELU(pre)`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_gelu<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        pre_out: B::View<'_>,
        gelu_out: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 1,
            alpha: 1.0,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nt_gelu)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, pre_out)?;
        enc.set_buffer(4, gelu_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes epilogue-fused `raw = A @ B^T + bias; fused = res + raw * gamma`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_res_scale<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        res: B::View<'_>,
        gamma: B::View<'_>,
        raw_out: B::View<'_>,
        fused_out: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 1,
            alpha: 1.0,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nt_res_scale)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, res)?;
        enc.set_buffer(4, gamma)?;
        enc.set_buffer(5, raw_out)?;
        enc.set_buffer(6, fused_out)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes fused STFT forward + magnitude write (`mag = sqrt(re^2 + im^2 + 1e-7)`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn stft_fwd_mag<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        wav: B::View<'_>,
        win: B::View<'_>,
        spec: B::View<'_>,
        mag: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        let (kernel, gx) = match (params.n_fft, &self.stft_fwd_mag_256, &self.stft_fwd_mag_512) {
            (256, Some(k), _) => (k, (params.n_frames as usize).div_ceil(4)),
            (512, _, Some(k)) => (k, (params.n_frames as usize).div_ceil(2)),
            _ => (&self.stft_fwd_mag, params.n_frames as usize),
        };
        if gx == 0 || params.batch == 0 {
            return Ok(());
        }
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, wav)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, spec)?;
        enc.set_buffer(3, mag)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((gx, params.batch as usize, 1), (256, 1, 1))
    }

    /// Encodes GPU embedding + domain broadcast addition.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_dom_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        emb: B::View<'_>,
        dom_emb: B::View<'_>,
        ids: B::View<'_>,
        domains: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        seq_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.embed_dom_fwd)?;
        enc.set_buffer(0, emb)?;
        enc.set_buffer(1, dom_emb)?;
        enc.set_buffer(2, ids)?;
        enc.set_buffer(3, domains)?;
        enc.set_buffer(4, out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((dim, seq_len, batch), (dim.min(32), seq_len.min(8), 1))
    }

    /// Encodes in-place GPU domain broadcast addition onto `x[B, S, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn add_dom<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dom_emb: B::View<'_>,
        domains: B::View<'_>,
        x: B::View<'_>,
        batch: usize,
        seq_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.add_dom)?;
        enc.set_buffer(0, dom_emb)?;
        enc.set_buffer(1, domains)?;
        enc.set_buffer(2, x)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((dim, seq_len, batch), (dim.min(32), seq_len.min(8), 1))
    }

    /// Encodes 1D `col2im` with fused per-channel bias addition (`ConvTranspose1d` forward).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn col2im_1d_bias<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        col: B::View<'_>,
        bias: B::View<'_>,
        out: B::View<'_>,
        params: Im2Col1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.col2im_1d_bias)?;
        enc.set_buffer(0, col)?;
        enc.set_buffer(1, bias)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.c_in as usize,
                params.t_in as usize,
                params.batch as usize,
            ),
            (
                (params.c_in as usize).min(16),
                (params.t_in as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes channel-last `ConvTranspose1d` forward: `x[B, T_in, C_in]` -> `y[B, T_out, C_out]`,
    /// where `w` has PyTorch layout `[C_in, C_out * K]` and `col_scratch` has `[B * T_in, C_out *
    /// K]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose_1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        col_scratch: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_in: usize,
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        let t_out = (t_in - 1) * stride + k - 2 * pad;
        let rows = batch * t_in;
        let cols = c_out * k;
        self.gemm_nn(enc, x, w, col_scratch, rows, c_in, cols, 1.0, 0.0)?;
        let params = Im2Col1dParams {
            batch: batch as u32,
            t_in: t_out as u32,
            c_in: c_out as u32,
            kernel_size: k as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: 1,
            t_out: t_in as u32,
        };
        self.col2im_1d_bias(enc, col_scratch, bias, out, params)
    }

    /// Encodes channel-last `ConvTranspose1d` backward (`dx`, `dw`, `db`) from `dy[B, T_out,
    /// C_out]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose_1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        dy: B::View<'_>,
        dcol_scratch: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        batch: usize,
        t_in: usize,
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        pad: usize,
        beta_dx: f32,
        beta_dw: f32,
    ) -> Result<()> {
        let t_out = (t_in - 1) * stride + k - 2 * pad;
        let rows = batch * t_in;
        let cols = c_out * k;
        let params = Im2Col1dParams {
            batch: batch as u32,
            t_in: t_out as u32,
            c_in: c_out as u32,
            kernel_size: k as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: 1,
            t_out: t_in as u32,
        };
        self.im2col_1d(enc, dy, dcol_scratch, params)?;
        self.gemm_nt(
            enc,
            dcol_scratch,
            w,
            w,
            dx,
            rows,
            cols,
            c_in,
            false,
            1.0,
            beta_dx,
        )?;
        self.gemm_tn(enc, x, dcol_scratch, dw, c_in, rows, cols, 1.0, beta_dw)?;
        self.bias_bwd(enc, dy, db, batch * t_out, c_out, beta_dw)
    }

    /// Encodes BigVGAN `Snake1d` forward (`y = x + sin^2(a*x)/a`, `a = exp(clamp(log_alpha, -4,
    /// 4))`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn snake1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        log_alpha: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        cols: usize,
        clamp_abs: f32,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: clamp_abs,
            beta: 0.0,
        };
        enc.set_kernel(&self.snake1d_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, log_alpha)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes BigVGAN `Snake1d` backward (`dx` and atomic-free `dlog_alpha`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn snake1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        log_alpha: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dlog_alpha: B::View<'_>,
        rows: usize,
        cols: usize,
        clamp_abs: f32,
        beta_dx: f32,
        beta_da: f32,
    ) -> Result<()> {
        let p_dx = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: clamp_abs,
            beta: beta_dx,
        };
        enc.set_kernel(&self.snake1d_bwd_dx)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, log_alpha)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &p_dx)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))?;

        let p_da = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: clamp_abs,
            beta: beta_da,
        };
        enc.set_kernel(&self.snake1d_bwd_dalpha)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, log_alpha)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dlog_alpha)?;
        enc.set_bytes(4, &p_da)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes elementwise LSGAN loss `(v - target)^2` and gradient `2 * scale * (v - target)`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn lsgan_loss<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        dlogits: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        scale: f32,
        target: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta: target,
            _pad0: 0,
        };
        enc.set_kernel(&self.lsgan)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, dlogits)?;
        enc.set_buffer(2, elem_loss)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (256, 1, 1))
    }

    /// Encodes replicate-padding the last frame: `inp[B, T, D]` -> `out[B, T + 1, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn pad_last_frame_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        inp: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.pad_last_frame_fwd)?;
        enc.set_buffer(0, inp)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (dim, t_len + 1, batch),
            (dim.min(32), (t_len + 1).min(8), 1),
        )
    }

    /// Encodes adjoint of `pad_last_frame_fwd`: `dout[B, T + 1, D]` -> `dinp[B, T, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn pad_last_frame_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dout: B::View<'_>,
        dinp: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.pad_last_frame_bwd)?;
        enc.set_buffer(0, dout)?;
        enc.set_buffer(1, dinp)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((dim, t_len, batch), (dim.min(32), t_len.min(8), 1))
    }

    /// Encodes AdaLN modulation forward: `out[b,t,c] = h[b,t,c]*(1+scale[b,c]) + shift[b,c]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_mod_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        ada: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_mod_fwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, ada)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((dim, t_len, batch), (dim.min(32), t_len.min(8), 1))
    }

    /// Encodes AdaLN modulation backward (`dh` and `shift`/`scale` slots of `dada[B, 3*D]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_mod_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        ada: B::View<'_>,
        dout: B::View<'_>,
        dh: B::View<'_>,
        dada: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_mod_bwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, ada)?;
        enc.set_buffer(2, dout)?;
        enc.set_buffer(3, dh)?;
        enc.set_buffer(4, dada)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((dim, batch, 1), (256, 1, 1))
    }

    /// Encodes AdaLN gated residual forward: `out = res + h * tanh(gate[b,c])`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_gate_res_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        res: B::View<'_>,
        h: B::View<'_>,
        ada: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_gate_res_fwd)?;
        enc.set_buffer(0, res)?;
        enc.set_buffer(1, h)?;
        enc.set_buffer(2, ada)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((dim, t_len, batch), (dim.min(32), t_len.min(8), 1))
    }

    /// Encodes AdaLN gated residual backward (`dh` and `gate` slot of `dada[B, 3*D]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_gate_res_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        ada: B::View<'_>,
        dout: B::View<'_>,
        dh: B::View<'_>,
        dada: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_gate_res_bwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, ada)?;
        enc.set_buffer(2, dout)?;
        enc.set_buffer(3, dh)?;
        enc.set_buffer(4, dada)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((dim, batch, 1), (256, 1, 1))
    }

    /// Encodes masked binary cross-entropy with logits loss and gradient.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bce_logits_masked<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        target: B::View<'_>,
        mask: B::View<'_>,
        dlogits: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.bce_logits)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, target)?;
        enc.set_buffer(2, mask)?;
        enc.set_buffer(3, dlogits)?;
        enc.set_buffer(4, elem_loss)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((n, 1, 1), (256, 1, 1))
    }

    /// Encodes per-channel `InstanceNorm1d` / `AdaIN1d` forward on `[B, T, C]` with `gb[B, 2*C]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adain1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        gb: B::View<'_>,
        y: B::View<'_>,
        mean_out: B::View<'_>,
        rstd_out: B::View<'_>,
        batch: usize,
        t_len: usize,
        channels: usize,
        add_one: bool,
        eps: f32,
    ) -> Result<()> {
        let params = AdaIn1dParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: channels as u32,
            add_one: u32::from(add_one),
            eps,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        enc.set_kernel(&self.adain1d_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gb)?;
        enc.set_buffer(2, y)?;
        enc.set_buffer(3, mean_out)?;
        enc.set_buffer(4, rstd_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((channels.div_ceil(32), batch, 1), (32, 8, 1))
    }

    /// Encodes atomic-free `InstanceNorm1d` / `AdaIN1d` backward producing `dx[B, T, C]` and
    /// `dgb[B, 2*C]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adain1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        gb: B::View<'_>,
        mean_in: B::View<'_>,
        rstd_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dgb: B::View<'_>,
        batch: usize,
        t_len: usize,
        channels: usize,
        add_one: bool,
        eps: f32,
    ) -> Result<()> {
        let params = AdaIn1dParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: channels as u32,
            add_one: u32::from(add_one),
            eps,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        enc.set_kernel(&self.adain1d_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gb)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, rstd_in)?;
        enc.set_buffer(4, dy)?;
        enc.set_buffer(5, dx)?;
        enc.set_buffer(6, dgb)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((channels.div_ceil(32), batch, 1), (32, 8, 1))
    }

    /// Encodes fused `AdaIN1d + LeakyReLU` forward on `[B, T, C]` with `gb[B, 2*C]`, eliminating
    /// the intermediate `[B, T, C]` global-memory round-trip.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adain1d_leaky_relu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        gb: B::View<'_>,
        y: B::View<'_>,
        mean_out: B::View<'_>,
        rstd_out: B::View<'_>,
        batch: usize,
        t_len: usize,
        channels: usize,
        add_one: bool,
        eps: f32,
        neg_slope: f32,
    ) -> Result<()> {
        let params = AdaIn1dParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: channels as u32,
            add_one: u32::from(add_one),
            eps,
            _pad0: neg_slope,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        enc.set_kernel(&self.adain1d_leaky_relu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gb)?;
        enc.set_buffer(2, y)?;
        enc.set_buffer(3, mean_out)?;
        enc.set_buffer(4, rstd_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((channels.div_ceil(32), batch, 1), (32, 8, 1))
    }

    /// Encodes atomic-free fused `AdaIN1d + LeakyReLU` backward producing `dx[B, T, C]` and
    /// `dgb[B, 2*C]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adain1d_leaky_relu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        gb: B::View<'_>,
        mean_in: B::View<'_>,
        rstd_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dgb: B::View<'_>,
        batch: usize,
        t_len: usize,
        channels: usize,
        add_one: bool,
        eps: f32,
        neg_slope: f32,
    ) -> Result<()> {
        let params = AdaIn1dParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: channels as u32,
            add_one: u32::from(add_one),
            eps,
            _pad0: neg_slope,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        enc.set_kernel(&self.adain1d_leaky_relu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gb)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, rstd_in)?;
        enc.set_buffer(4, dy)?;
        enc.set_buffer(5, dx)?;
        enc.set_buffer(6, dgb)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((channels.div_ceil(32), batch, 1), (32, 8, 1))
    }
}
