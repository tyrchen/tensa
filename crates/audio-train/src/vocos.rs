//! Pure-Rust GPU `VocosMini` (256x6 ConvNeXt + 512-pt iSTFT) with zero-transpose channel-last
//! layout and pre-allocated workspace (`clade:RFC-146`, `clade:DES-481`).
//!
//! 100% architecturally and numerically isomorphic to `train_tierc.py::VocosMini`.
#![forbid(unsafe_code)]

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, Placement};
use tensa_ops::{Conv1dDwParams, Im2Col1dParams, SharedAudioOps, StftParams, VocosHeadParams};

use crate::{
    error::Result,
    param::{GpuParam, read_f32_tensor},
    spectral::{HOP, N_MEL, hann_window},
};

/// Configuration for [`VocosMini`].
#[derive(Debug, Clone, Copy)]
pub struct VocosConfig {
    /// Input Mel bin count (`80`).
    pub n_mel: usize,
    /// ConvNeXt hidden width (`256`).
    pub dim: usize,
    /// ConvNeXt MLP intermediate width (`768`).
    pub inter: usize,
    /// Number of ConvNeXt blocks (`6`).
    pub n_blocks: usize,
    /// iSTFT FFT size (`512`).
    pub n_fft: usize,
    /// Hop length (`300`).
    pub hop: usize,
}

impl Default for VocosConfig {
    fn default() -> Self {
        Self {
            n_mel: N_MEL,
            dim: 256,
            inter: 768,
            n_blocks: 6,
            n_fft: 1024,
            hop: HOP,
        }
    }
}

/// One ConvNeXt residual block (`dw Conv1d(k=7) -> LayerNorm -> pw1 -> GELU -> pw2 -> *gamma +
/// res`).
#[derive(Debug)]
pub struct ConvNeXtBlock<B: Backend> {
    /// Depthwise Conv1d weight `[dim, 7]`.
    pub dw_w: GpuParam<B>,
    /// Depthwise Conv1d bias `[dim]`.
    pub dw_b: GpuParam<B>,
    /// LayerNorm scale `[dim]`.
    pub norm_w: GpuParam<B>,
    /// LayerNorm bias `[dim]`.
    pub norm_b: GpuParam<B>,
    /// Pointwise expand weight `[inter, dim]`.
    pub pw1_w: GpuParam<B>,
    /// Pointwise expand bias `[inter]`.
    pub pw1_b: GpuParam<B>,
    /// Pointwise project weight `[dim, inter]`.
    pub pw2_w: GpuParam<B>,
    /// Pointwise project bias `[dim]`.
    pub pw2_b: GpuParam<B>,
    /// LayerScale `gamma [dim]`.
    pub gamma: GpuParam<B>,
}

/// Pre-allocated activation cache for one [`ConvNeXtBlock`] (zero allocation per step).
struct BlockCache<B: Backend> {
    dw_out: B::Buffer,
    ln_mean: B::Buffer,
    ln_rstd: B::Buffer,
    ln_out: B::Buffer,
    pw1_out: B::Buffer,
    gelu_out: B::Buffer,
    pw2_out: B::Buffer,
    out: B::Buffer,
}

/// Pre-allocated GPU scratchpad for a fixed `(batch, t_len)` step of [`VocosMini`].
pub struct VocosWorkspace<B: Backend> {
    /// Batch size.
    pub batch: usize,
    /// Frame count `T`.
    pub t_len: usize,
    /// Normalized Mel input `[B, T, n_mel]` (`(mel + 5) / 4`), populated directly on GPU or host.
    pub x_norm_in: B::Buffer,
    ones_buf: B::Buffer,
    embed_col: B::Buffer,
    embed_out: B::Buffer,
    norm0_mean: B::Buffer,
    norm0_rstd: B::Buffer,
    norm0_out: B::Buffer,
    blocks: Vec<BlockCache<B>>,
    norm1_mean: B::Buffer,
    norm1_rstd: B::Buffer,
    norm1_out: B::Buffer,
    head_out: B::Buffer,
    spec_out: B::Buffer,
    istft_frames: B::Buffer,
    /// Synthesized 24 kHz waveform `[B, T * hop]`.
    pub wav_out: B::Buffer,
    // Backward scratch buffers (reused across blocks)
    d_spec: B::Buffer,
    d_head: B::Buffer,
    d_cur: B::Buffer,
    d_next: B::Buffer,
    d_pw2: B::Buffer,
    d_gelu: B::Buffer,
    d_pw1: B::Buffer,
    d_dw: B::Buffer,
    d_embed_col: B::Buffer,
    /// Gradient wrt input mel `[B, T, n_mel]` (channel-last).
    pub d_mel: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for VocosWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VocosWorkspace")
            .field("batch", &self.batch)
            .field("t_len", &self.t_len)
            .finish_non_exhaustive()
    }
}

/// Pure-neural 24 kHz `VocosMini` vocoder on GPU.
pub struct VocosMini<B: Backend> {
    /// Architecture configuration.
    pub cfg: VocosConfig,
    /// Input Conv1d stem weight `[dim, n_mel * 7]` (OIK layout matching PyTorch).
    pub embed_w: GpuParam<B>,
    /// Input Conv1d stem bias `[dim]`.
    pub embed_b: GpuParam<B>,
    /// Initial LayerNorm scale `[dim]`.
    pub norm0_w: GpuParam<B>,
    /// Initial LayerNorm bias `[dim]`.
    pub norm0_b: GpuParam<B>,
    /// ConvNeXt residual blocks.
    pub blocks: Vec<ConvNeXtBlock<B>>,
    /// Final LayerNorm scale `[dim]`.
    pub norm1_w: GpuParam<B>,
    /// Final LayerNorm bias `[dim]`.
    pub norm1_b: GpuParam<B>,
    /// Spectral head weight `[2 * n_freq, dim]`.
    pub head_w: GpuParam<B>,
    /// Spectral head bias `[2 * n_freq]`.
    pub head_b: GpuParam<B>,
    /// Hann window `[n_fft]` on GPU.
    pub win: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for VocosMini<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VocosMini")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

fn rand_uniform(rng: &mut StdRng, len: usize, bound: f32) -> Vec<f32> {
    (0..len).map(|_| rng.random_range(-bound..bound)).collect()
}

impl<B: Backend> VocosMini<B> {
    /// Constructs a freshly initialized [`VocosMini`] on `dev`.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, cfg: VocosConfig, seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let n_freq = cfg.n_fft / 2 + 1;
        let k_emb = (1.0 / (cfg.n_mel * 7) as f32).sqrt();
        let embed_w = GpuParam::new(
            dev,
            "embed.weight",
            vec![cfg.dim, cfg.n_mel, 7],
            &rand_uniform(&mut rng, cfg.dim * cfg.n_mel * 7, k_emb),
            true,
        )?;
        let embed_b = GpuParam::new(dev, "embed.bias", vec![cfg.dim], &vec![0.0; cfg.dim], false)?;
        let norm0_w = GpuParam::new(
            dev,
            "norm0.weight",
            vec![cfg.dim],
            &vec![1.0; cfg.dim],
            false,
        )?;
        let norm0_b = GpuParam::new(dev, "norm0.bias", vec![cfg.dim], &vec![0.0; cfg.dim], false)?;

        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for i in 0..cfg.n_blocks {
            let k_dw = (1.0 / 7.0f32).sqrt();
            let k_p1 = (1.0 / cfg.dim as f32).sqrt();
            let k_p2 = (1.0 / cfg.inter as f32).sqrt();
            blocks.push(ConvNeXtBlock {
                dw_w: GpuParam::new(
                    dev,
                    format!("blocks.{i}.dw.weight"),
                    vec![cfg.dim, 1, 7],
                    &rand_uniform(&mut rng, cfg.dim * 7, k_dw),
                    true,
                )?,
                dw_b: GpuParam::new(
                    dev,
                    format!("blocks.{i}.dw.bias"),
                    vec![cfg.dim],
                    &vec![0.0; cfg.dim],
                    false,
                )?,
                norm_w: GpuParam::new(
                    dev,
                    format!("blocks.{i}.norm.weight"),
                    vec![cfg.dim],
                    &vec![1.0; cfg.dim],
                    false,
                )?,
                norm_b: GpuParam::new(
                    dev,
                    format!("blocks.{i}.norm.bias"),
                    vec![cfg.dim],
                    &vec![0.0; cfg.dim],
                    false,
                )?,
                pw1_w: GpuParam::new(
                    dev,
                    format!("blocks.{i}.pw1.weight"),
                    vec![cfg.inter, cfg.dim],
                    &rand_uniform(&mut rng, cfg.inter * cfg.dim, k_p1),
                    true,
                )?,
                pw1_b: GpuParam::new(
                    dev,
                    format!("blocks.{i}.pw1.bias"),
                    vec![cfg.inter],
                    &vec![0.0; cfg.inter],
                    false,
                )?,
                pw2_w: GpuParam::new(
                    dev,
                    format!("blocks.{i}.pw2.weight"),
                    vec![cfg.dim, cfg.inter],
                    &rand_uniform(&mut rng, cfg.dim * cfg.inter, k_p2),
                    true,
                )?,
                pw2_b: GpuParam::new(
                    dev,
                    format!("blocks.{i}.pw2.bias"),
                    vec![cfg.dim],
                    &vec![0.0; cfg.dim],
                    false,
                )?,
                gamma: GpuParam::new(
                    dev,
                    format!("blocks.{i}.gamma"),
                    vec![cfg.dim],
                    &vec![1e-2; cfg.dim],
                    false,
                )?,
            });
        }

        let norm1_w = GpuParam::new(
            dev,
            "norm1.weight",
            vec![cfg.dim],
            &vec![1.0; cfg.dim],
            false,
        )?;
        let norm1_b = GpuParam::new(dev, "norm1.bias", vec![cfg.dim], &vec![0.0; cfg.dim], false)?;
        let k_hd = (1.0 / cfg.dim as f32).sqrt();
        let head_w = GpuParam::new(
            dev,
            "head.weight",
            vec![n_freq * 2, cfg.dim],
            &rand_uniform(&mut rng, n_freq * 2 * cfg.dim, k_hd),
            true,
        )?;
        let head_b = GpuParam::new(
            dev,
            "head.bias",
            vec![n_freq * 2],
            &vec![0.0; n_freq * 2],
            false,
        )?;
        let win = dev.buffer_from_slice(&hann_window(cfg.n_fft))?;

        Ok(Self {
            cfg,
            embed_w,
            embed_b,
            norm0_w,
            norm0_b,
            blocks,
            norm1_w,
            norm1_b,
            head_w,
            head_b,
            win,
        })
    }

    /// Returns total trainable parameter count.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.len).sum()
    }

    /// Returns immutable references to all trainable parameters.
    #[must_use]
    pub fn params(&self) -> Vec<&GpuParam<B>> {
        let mut out = vec![&self.embed_w, &self.embed_b, &self.norm0_w, &self.norm0_b];
        for b in &self.blocks {
            out.extend([
                &b.dw_w, &b.dw_b, &b.norm_w, &b.norm_b, &b.pw1_w, &b.pw1_b, &b.pw2_w, &b.pw2_b,
                &b.gamma,
            ]);
        }
        out.extend([&self.norm1_w, &self.norm1_b, &self.head_w, &self.head_b]);
        out
    }

    /// Returns mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut GpuParam<B>> {
        let mut out = vec![
            &mut self.embed_w,
            &mut self.embed_b,
            &mut self.norm0_w,
            &mut self.norm0_b,
        ];
        for b in &mut self.blocks {
            out.extend([
                &mut b.dw_w,
                &mut b.dw_b,
                &mut b.norm_w,
                &mut b.norm_b,
                &mut b.pw1_w,
                &mut b.pw1_b,
                &mut b.pw2_w,
                &mut b.pw2_b,
                &mut b.gamma,
            ]);
        }
        out.extend([
            &mut self.norm1_w,
            &mut self.norm1_b,
            &mut self.head_w,
            &mut self.head_b,
        ]);
        out
    }

    /// Loads all weights from a PyTorch-exported [`SafeTensors`] archive with optional `prefix`.
    ///
    /// # Errors
    /// Propagates missing tensor or shape mismatch errors.
    pub fn load_safetensors(&mut self, dev: &B, st: &SafeTensors<'_>, prefix: &str) -> Result<()> {
        for p in self.params_mut() {
            let key = format!("{prefix}{}", p.name);
            let (_, vals) = read_f32_tensor(st, &key)?;
            p.load_host(dev, &vals)?;
        }
        Ok(())
    }

    /// Allocates a reusable GPU workspace for `(batch, t_len)`.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn alloc_workspace(
        &self,
        dev: &B,
        batch: usize,
        t_len: usize,
    ) -> Result<VocosWorkspace<B>> {
        let rows = batch * t_len;
        let d = self.cfg.dim;
        let inter = self.cfg.inter;
        let n_freq = self.cfg.n_fft / 2 + 1;
        let wav_len = t_len * self.cfg.hop;
        let dev_f32 =
            |n: usize| dev.alloc_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Device);
        let host_f32 = |n: usize| {
            dev.alloc_zeroed_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Host)
        };

        let mut blocks = Vec::with_capacity(self.cfg.n_blocks);
        for _ in 0..self.cfg.n_blocks {
            blocks.push(BlockCache {
                dw_out: dev_f32(rows * d)?,
                ln_mean: dev_f32(rows)?,
                ln_rstd: dev_f32(rows)?,
                ln_out: dev_f32(rows * d)?,
                pw1_out: dev_f32(rows * inter)?,
                gelu_out: dev_f32(rows * inter)?,
                pw2_out: dev_f32(rows * d)?,
                out: dev_f32(rows * d)?,
            });
        }
        Ok(VocosWorkspace {
            batch,
            t_len,
            x_norm_in: host_f32(rows * self.cfg.n_mel)?,
            ones_buf: dev
                .device_buffer_from_slice(&vec![1.0f32; (rows * self.cfg.n_mel).max(1)])?,
            embed_col: dev_f32(rows * self.cfg.n_mel * 7)?,
            embed_out: dev_f32(rows * d)?,
            norm0_mean: dev_f32(rows)?,
            norm0_rstd: dev_f32(rows)?,
            norm0_out: dev_f32(rows * d)?,
            blocks,
            norm1_mean: dev_f32(rows)?,
            norm1_rstd: dev_f32(rows)?,
            norm1_out: dev_f32(rows * d)?,
            head_out: dev_f32(rows * n_freq * 2)?,
            spec_out: dev_f32(rows * n_freq * 2)?,
            istft_frames: dev_f32(rows * self.cfg.n_fft)?,
            wav_out: host_f32(batch * wav_len)?,
            d_spec: dev_f32(rows * n_freq * 2)?,
            d_head: dev_f32(rows * n_freq * 2)?,
            d_cur: dev_f32(rows * d)?,
            d_next: dev_f32(rows * d)?,
            d_pw2: dev_f32(rows * d)?,
            d_gelu: dev_f32(rows * inter)?,
            d_pw1: dev_f32(rows * inter)?,
            d_dw: dev_f32(rows * d)?,
            d_embed_col: dev_f32(rows * self.cfg.n_mel * 7)?,
            d_mel: host_f32(rows * self.cfg.n_mel)?,
        })
    }

    fn istft_params(&self, batch: usize, t_len: usize) -> StftParams {
        StftParams {
            batch: batch as u32,
            wav_len: (t_len * self.cfg.hop) as u32,
            n_fft: self.cfg.n_fft as u32,
            hop: self.cfg.hop as u32,
            n_frames: t_len as u32,
            n_freq: (self.cfg.n_fft / 2 + 1) as u32,
            log2_n: self.cfg.n_fft.trailing_zeros(),
            center: 1,
        }
    }

    /// Encodes the full forward pass (`mel_norm[B, T, 80] -> wav[B, T*hop]`) into a single command
    /// encoder.
    ///
    /// Note: caller passes normalized mel `x = (mel + 5.0) / 4.0` in `ws.x_norm_in` (or via
    /// `forward_mel`).
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_forward<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        ws: &VocosWorkspace<B>,
    ) -> Result<()> {
        let (b, t) = (ws.batch, ws.t_len);
        let rows = b * t;
        let d = self.cfg.dim;
        let inter = self.cfg.inter;
        let n_freq = self.cfg.n_fft / 2 + 1;

        // 1. embed: Conv1d(80 -> 256, k=7, pad=3) via im2col_1d + GEMM NT
        let p_emb = Im2Col1dParams {
            batch: b as u32,
            t_in: t as u32,
            c_in: self.cfg.n_mel as u32,
            kernel_size: 7,
            stride: 1,
            pad: 3,
            dilation: 1,
            t_out: t as u32,
        };
        audio.im2col_1d(enc, ws.x_norm_in.view(), ws.embed_col.view(), p_emb)?;
        audio.gemm_nt(
            enc,
            ws.embed_col.view(),
            self.embed_w.w.view(),
            self.embed_b.w.view(),
            ws.embed_out.view(),
            rows,
            self.cfg.n_mel * 7,
            d,
            true,
            1.0,
            0.0,
        )?;
        audio.layernorm_fwd(
            enc,
            ws.embed_out.view(),
            self.norm0_w.w.view(),
            self.norm0_b.w.view(),
            ws.norm0_out.view(),
            ws.norm0_mean.view(),
            ws.norm0_rstd.view(),
            rows,
            d,
            1e-6,
        )?;

        // 2. 6x ConvNeXt blocks in pure channel-last layout (zero transposes!)
        let p_dw = Conv1dDwParams {
            batch: b as u32,
            t_len: t as u32,
            channels: d as u32,
            kernel_size: 7,
            pad: 3,
            has_bias: 1,
            beta: 0.0,
            _pad0: 0,
        };
        for (i, blk) in self.blocks.iter().enumerate() {
            let x_in_view = if i == 0 {
                ws.norm0_out.view()
            } else {
                ws.blocks[i - 1].out.view()
            };
            let cache = &ws.blocks[i];
            audio.conv1d_dw_fwd(
                enc,
                x_in_view,
                blk.dw_w.w.view(),
                blk.dw_b.w.view(),
                cache.dw_out.view(),
                p_dw,
            )?;
            audio.layernorm_fwd(
                enc,
                cache.dw_out.view(),
                blk.norm_w.w.view(),
                blk.norm_b.w.view(),
                cache.ln_out.view(),
                cache.ln_mean.view(),
                cache.ln_rstd.view(),
                rows,
                d,
                1e-6,
            )?;
            audio.gemm_nt_gelu(
                enc,
                cache.ln_out.view(),
                blk.pw1_w.w.view(),
                blk.pw1_b.w.view(),
                cache.pw1_out.view(),
                cache.gelu_out.view(),
                rows,
                d,
                inter,
            )?;
            audio.gemm_nt_res_scale(
                enc,
                cache.gelu_out.view(),
                blk.pw2_w.w.view(),
                blk.pw2_b.w.view(),
                x_in_view,
                blk.gamma.w.view(),
                cache.pw2_out.view(),
                cache.out.view(),
                rows,
                inter,
                d,
            )?;
        }

        // 3. Final norm + spectral head + shared-memory iSTFT
        let last_out = ws.blocks[self.cfg.n_blocks - 1].out.view();
        audio.layernorm_fwd(
            enc,
            last_out,
            self.norm1_w.w.view(),
            self.norm1_b.w.view(),
            ws.norm1_out.view(),
            ws.norm1_mean.view(),
            ws.norm1_rstd.view(),
            rows,
            d,
            1e-6,
        )?;
        audio.gemm_nt(
            enc,
            ws.norm1_out.view(),
            self.head_w.w.view(),
            self.head_b.w.view(),
            ws.head_out.view(),
            rows,
            d,
            n_freq * 2,
            true,
            1.0,
            0.0,
        )?;
        let vp = VocosHeadParams {
            batch: b as u32,
            t_len: t as u32,
            n_freq: n_freq as u32,
            min_log: -10.0,
            max_log: 5.5,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        audio.vocos_head_fwd(enc, ws.head_out.view(), ws.spec_out.view(), vp)?;
        let sp = self.istft_params(b, t);
        audio.istft_fwd(
            enc,
            ws.spec_out.view(),
            self.win.view(),
            ws.istft_frames.view(),
            ws.wav_out.view(),
            sp,
        )?;
        Ok(())
    }

    /// Encodes `(mel + 5.0) / 4.0` normalization directly on GPU followed by
    /// [`Self::encode_forward`].
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_forward_from_gpu_mel<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        mel_cl: B::View<'_>,
        ws: &VocosWorkspace<B>,
    ) -> Result<()> {
        let n = ws.batch * ws.t_len * self.cfg.n_mel;
        audio.axpby(
            enc,
            mel_cl,
            ws.ones_buf.view(),
            ws.x_norm_in.view(),
            n,
            0.25,
            1.25,
        )?;
        self.encode_forward(enc, audio, ws)
    }

    /// Uploads channel-last `mel_cl[B, T, 80]`, normalizes `(mel + 5)/4`, and runs GPU forward.
    ///
    /// # Errors
    /// Propagates GPU upload/dispatch errors.
    pub fn forward_mel(
        &self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        mel_cl: &[f32],
        ws: &mut VocosWorkspace<B>,
    ) -> Result<()> {
        let norm_mel: Vec<f32> = mel_cl.iter().map(|&v| (v + 5.0) * 0.25).collect();
        dev.write_device_slice(&mut ws.x_norm_in, &norm_mel)?;
        let mut enc = dev.begin_unretained_batch()?;
        self.encode_forward(&mut enc, audio, ws)?;
        enc.commit_and_wait()?;
        Ok(())
    }

    /// Encodes the full backward pass (`d_wav -> all param grads + ws.d_mel`) in one command
    /// encoder.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_backward<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        d_wav: B::View<'_>,
        ws: &VocosWorkspace<B>,
    ) -> Result<()> {
        let (b, t) = (ws.batch, ws.t_len);
        let rows = b * t;
        let d = self.cfg.dim;
        let inter = self.cfg.inter;
        let n_freq = self.cfg.n_fft / 2 + 1;

        // 1. iSTFT backward + Vocos head backward
        let sp = self.istft_params(b, t);
        audio.istft_bwd(enc, d_wav, self.win.view(), ws.d_spec.view(), sp)?;
        let vp = VocosHeadParams {
            batch: b as u32,
            t_len: t as u32,
            n_freq: n_freq as u32,
            min_log: -10.0,
            max_log: 5.5,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        audio.vocos_head_bwd(
            enc,
            ws.head_out.view(),
            ws.d_spec.view(),
            ws.d_head.view(),
            vp,
        )?;

        // 2. head linear backward -> d_norm1_out
        audio.gemm_nn(
            enc,
            ws.d_head.view(),
            self.head_w.w.view(),
            ws.d_next.view(),
            rows,
            n_freq * 2,
            d,
            1.0,
            0.0,
        )?;
        audio.gemm_tn(
            enc,
            ws.d_head.view(),
            ws.norm1_out.view(),
            self.head_w.g.view(),
            n_freq * 2,
            rows,
            d,
            1.0,
            0.0,
        )?;
        audio.bias_bwd(
            enc,
            ws.d_head.view(),
            self.head_b.g.view(),
            rows,
            n_freq * 2,
            0.0,
        )?;

        // 3. norm1 backward -> ws.d_cur (grad wrt last block output)
        let last_out = ws.blocks[self.cfg.n_blocks - 1].out.view();
        audio.layernorm_bwd(
            enc,
            last_out,
            self.norm1_w.w.view(),
            ws.norm1_mean.view(),
            ws.norm1_rstd.view(),
            ws.d_next.view(),
            ws.d_cur.view(),
            self.norm1_w.g.view(),
            self.norm1_b.g.view(),
            rows,
            d,
            0.0,
            0.0,
        )?;

        // 4. Reverse through 6 ConvNeXt blocks (ping-pong d_cur <-> d_next)
        let p_dw = Conv1dDwParams {
            batch: b as u32,
            t_len: t as u32,
            channels: d as u32,
            kernel_size: 7,
            pad: 3,
            has_bias: 1,
            beta: 0.0,
            _pad0: 0,
        };
        let p_dw_acc = Conv1dDwParams { beta: 1.0, ..p_dw };

        // Start with grad in d_cur; accumulate residual in-place without ping-pong swap
        let grad_in_cur = true;
        for i in (0..self.cfg.n_blocks).rev() {
            let blk = &self.blocks[i];
            let cache = &ws.blocks[i];
            let x_in_view = if i == 0 {
                ws.norm0_out.view()
            } else {
                ws.blocks[i - 1].out.view()
            };
            let (dout_v, dx_in_v) = if grad_in_cur {
                (ws.d_cur.view(), ws.d_next.view())
            } else {
                (ws.d_next.view(), ws.d_cur.view())
            };

            // ResScaleAdd bwd: d_pw2 = dout * gamma, d_gamma += sum(dout * pw2_out)
            audio.res_scale_add_bwd(
                enc,
                dout_v,
                cache.pw2_out.view(),
                blk.gamma.w.view(),
                ws.d_pw2.view(),
                blk.gamma.g.view(),
                rows,
                d,
                0.0,
            )?;

            // pw2 backward
            audio.gemm_nn(
                enc,
                ws.d_pw2.view(),
                blk.pw2_w.w.view(),
                ws.d_gelu.view(),
                rows,
                d,
                inter,
                1.0,
                0.0,
            )?;
            audio.gemm_tn(
                enc,
                ws.d_pw2.view(),
                cache.gelu_out.view(),
                blk.pw2_w.g.view(),
                d,
                rows,
                inter,
                1.0,
                0.0,
            )?;
            audio.bias_bwd(enc, ws.d_pw2.view(), blk.pw2_b.g.view(), rows, d, 0.0)?;

            // GELU backward
            audio.gelu_bwd(
                enc,
                cache.pw1_out.view(),
                ws.d_gelu.view(),
                ws.d_pw1.view(),
                rows * inter,
            )?;

            // pw1 backward -> d_dw (reused as d_ln_out)
            audio.gemm_nn(
                enc,
                ws.d_pw1.view(),
                blk.pw1_w.w.view(),
                ws.d_dw.view(),
                rows,
                inter,
                d,
                1.0,
                0.0,
            )?;
            audio.gemm_tn(
                enc,
                ws.d_pw1.view(),
                cache.ln_out.view(),
                blk.pw1_w.g.view(),
                inter,
                rows,
                d,
                1.0,
                0.0,
            )?;
            audio.bias_bwd(enc, ws.d_pw1.view(), blk.pw1_b.g.view(), rows, inter, 0.0)?;

            // Block LayerNorm backward -> d_pw2 (reused as d_dw_out)
            audio.layernorm_bwd(
                enc,
                cache.dw_out.view(),
                blk.norm_w.w.view(),
                cache.ln_mean.view(),
                cache.ln_rstd.view(),
                ws.d_dw.view(),
                ws.d_pw2.view(),
                blk.norm_w.g.view(),
                blk.norm_b.g.view(),
                rows,
                d,
                0.0,
                0.0,
            )?;

            // Residual skip copy: dx_in = dout + conv1d_dw_bwd_dx(d_dw_out)
            // First write conv1d_dw_bwd_dx into dx_in (overwrite), then add dout? Or copy dout ->
            // dx_in via residual! Clever zero-extra-kernel trick: use gemm or conv1d_dw_bwd_dx into
            // d_dw, then res_scale_add with gamma=1? Even cleaner: copy dout -> dx_in by calling
            // conv1d_dw_bwd_dx into dx_in with beta=0, wait: we have norm_w=1 not guaranteed.
            // Better: copy via silu? No! Use `audio_f32_gemm_nn`? No, just pass `dx_in = dout +
            // conv_dx`: write `conv1d_dw_bwd_dx` into `ws.d_dw`, then `res_scale_add`?
            // Wait: `d_cur` and `d_next` are separate buffers! Write `conv1d_dw_bwd_dx` with
            // `beta=0` into `ws.d_dw`, then `dx_in = dout + ws.d_dw` using `audio_f32_gemm_nt`? No,
            // let's check: Actually `conv1d_dw_bwd_dx` supports `beta = 1.0`! If we copy `dout ->
            // dx_in` OR simpler: add `conv1d_dw_bwd_dx` directly into `dout`? Wait: `dout` is ONLY
            // used once more here! YES!! After `res_scale_add_bwd` finishes, `dout` is NO LONGER
            // NEEDED except to be added to `conv_dx`! So `conv1d_dw_bwd_dx(d_pw2, blk.dw_w, dout,
            // beta=1.0)` accumulates `conv_dx` IN-PLACE onto `dout`! Zero copy, zero ping-pong swap
            // needed!
            audio.conv1d_dw_bwd_dx(enc, ws.d_pw2.view(), blk.dw_w.w.view(), dout_v, p_dw_acc)?;
            audio.conv1d_dw_bwd_dw(
                enc,
                x_in_view,
                ws.d_pw2.view(),
                blk.dw_w.g.view(),
                blk.dw_b.g.view(),
                p_dw,
            )?;
            let _ = dx_in_v;
        }

        // 5. norm0 backward (ws.d_cur -> ws.d_next)
        let d_norm0_out = if grad_in_cur {
            ws.d_cur.view()
        } else {
            ws.d_next.view()
        };
        let d_embed_out = if grad_in_cur {
            ws.d_next.view()
        } else {
            ws.d_cur.view()
        };
        audio.layernorm_bwd(
            enc,
            ws.embed_out.view(),
            self.norm0_w.w.view(),
            ws.norm0_mean.view(),
            ws.norm0_rstd.view(),
            d_norm0_out,
            d_embed_out,
            self.norm0_w.g.view(),
            self.norm0_b.g.view(),
            rows,
            d,
            0.0,
            0.0,
        )?;

        // 6. embed Conv1d backward (d_embed_out -> embed_w.g, embed_b.g, d_mel)
        audio.gemm_tn(
            enc,
            d_embed_out,
            ws.embed_col.view(),
            self.embed_w.g.view(),
            d,
            rows,
            self.cfg.n_mel * 7,
            1.0,
            0.0,
        )?;
        audio.bias_bwd(enc, d_embed_out, self.embed_b.g.view(), rows, d, 0.0)?;
        // alpha = 0.25 accounts for input normalization x = (mel + 5.0) / 4.0
        audio.gemm_nn(
            enc,
            d_embed_out,
            self.embed_w.w.view(),
            ws.d_embed_col.view(),
            rows,
            d,
            self.cfg.n_mel * 7,
            0.25,
            0.0,
        )?;
        let p_emb = Im2Col1dParams {
            batch: b as u32,
            t_in: t as u32,
            c_in: self.cfg.n_mel as u32,
            kernel_size: 7,
            stride: 1,
            pad: 3,
            dilation: 1,
            t_out: t as u32,
        };
        audio.col2im_1d(enc, ws.d_embed_col.view(), ws.d_mel.view(), p_emb)?;
        Ok(())
    }
}
