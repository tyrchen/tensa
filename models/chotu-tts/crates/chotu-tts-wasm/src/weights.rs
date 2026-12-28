//! Compact `.ctts` v1 binary weights loader + deterministic DSP table synthesis.
//!
//! All matrices are transferred over the wire as compact per-row symmetric INT8 (~909 KB total)
//! and dequantized once at load time (`< 0.5 ms`) into contiguous `f32` slices (~3.4 MB RAM) so
//! hot inference runs at peak `f32x4` SIMD GEMM throughput with zero per-frame dequantization.

use core::f32::consts::PI;

use crate::fft::{Fft512, N_BINS, N_FFT};
use crate::simd::{exp_fast, f16_to_f32, ln_fast, log10_fast, sin_cos_fast};

/// Magic bytes identifying a Chotu-TTS v0.3 compact binary weight blob.
pub const CTTS_MAGIC: [u8; 4] = *b"CTTS";
/// Supported `.ctts` format version.
pub const CTTS_VERSION: u32 = 1;

/// Flag bit: matrix weights stored as per-row symmetric INT8 + `f32` scales.
pub const FLAG_MATRIX_I8: u32 = 1 << 0;
/// Flag bit: small parameter arrays stored as IEEE-754 FP16.
pub const FLAG_SMALL_F16: u32 = 1 << 1;
/// Flag bit: creak noise bank truncated to 32 frames (matching upstream streaming INT8-MIN).
pub const FLAG_CREAK_32: u32 = 1 << 2;
/// Flag bit: spectral noise/creak banks stored as per-tensor symmetric INT8.
pub const FLAG_NOISE_I8: u32 = 1 << 3;

/// Fixed Chotu-TTS v0.3 architectural constants.
pub const FS: f32 = 24_000.0;
/// 80 Hz audio frame hop in samples.
pub const HOP_80HZ: usize = 300;
/// Overlap-add tail length (`512 - 300 = 212`).
pub const OLA_TAIL: usize = N_FFT - HOP_80HZ;
/// Vocabulary size (`179`, `pad_id = 178`).
pub const VOCAB_SIZE: usize = 179;
/// Padding token ID.
pub const PAD_ID: usize = 178;
/// External speaker vector dimension (`96 + 128 = 224`).
pub const VOICE_DIM: usize = 224;
/// Encoder hidden width.
pub const ENC_DIM: usize = 96;
/// Encoder attention heads.
pub const ENC_HEADS: usize = 4;
/// Encoder per-head dimension (`96 / 4 = 24`).
pub const ENC_HEAD_DIM: usize = ENC_DIM / ENC_HEADS;
/// Encoder weight-tied loop depth.
pub const ENC_LOOPS: usize = 4;
/// Encoder sliding window size.
pub const ENC_WINDOW: usize = 60;
/// Encoder lookahead tokens.
pub const ENC_LOOKAHEAD: usize = 2;
/// Decoder speaker vector dimension (`224 - 96 = 128`).
pub const DEC_SPK_DIM: usize = 128;
/// Decoder hidden width.
pub const DEC_DIM: usize = 160;
/// Decoder attention heads.
pub const DEC_HEADS: usize = 4;
/// Decoder per-head dimension (`160 / 4 = 40`).
pub const DEC_HEAD_DIM: usize = DEC_DIM / DEC_HEADS;
/// Decoder weight-tied loop depth.
pub const DEC_LOOPS: usize = 4;
/// Decoder sliding window size in 80 Hz frames.
pub const DEC_WINDOW: usize = 122;
/// Decoder lookahead frames.
pub const DEC_LOOKAHEAD: usize = 4;
/// Number of pinned NoPE attention sinks per block.
pub const NUM_SINKS: usize = 2;
/// Positional feature count appended to expanded encoder frames.
pub const N_POS_FEAT: usize = 6;
/// Number of mel-cepstral coefficients.
pub const N_MCEP: usize = 48;
/// Number of band-aperiodicity channels.
pub const N_BAP: usize = 5;
/// Number of neural latent channels.
pub const N_LATENT: usize = 32;
/// Predictor output / vocoder input dimension (`1 + 1 + 48 + 5 + 32 + 1 = 88`).
pub const VOC_IN_DIM: usize = 88;
/// Vocoder ConvNeXt hidden width.
pub const VOC_DIM: usize = 120;
/// Vocoder ConvNeXt inverted bottleneck width.
pub const VOC_MID_DIM: usize = 240;
/// Vocoder spectral head hidden width.
pub const VOC_HEAD_MID: usize = 48;
/// FiLM MLP bottleneck width.
pub const FILM_HIDDEN: usize = 16;
/// Vocoder stem left padding (`4 - lookahead(1) = 3`).
pub const STEM_PAD_LEFT: usize = 3;
/// Causal ConvNeXt block dilations.
pub const BLK_DILATIONS: [usize; 4] = [1, 2, 4, 8];
/// Causal ConvNeXt left padding per block (`6 * d`).
pub const BLK_PADS: [usize; 4] = [6, 12, 24, 48];
/// Total ConvNeXt streaming ring-buffer length (`6 + 12 + 24 + 48 = 90`).
pub const CONV_BUF_LEN: usize = 90;
/// Number of noise spectrum bank frames.
pub const NOISE_FRAMES: usize = 64;

/// LayerNorm / ChannelNorm1d affine weights.
#[derive(Debug, Clone)]
pub struct NormWeights {
    /// Scale vector (`dim`).
    pub w: Vec<f32>,
    /// Bias vector (`dim`).
    pub b: Vec<f32>,
}

/// Weights for one `LoopedXSASWABlock` (encoder or decoder).
#[derive(Debug, Clone)]
pub struct LoopedBlockWeights {
    /// `[loops, dim]`
    pub loop_emb: Vec<f32>,
    /// `[loops, heads, sinks, head_dim]`
    pub sink_k: Vec<f32>,
    /// `[loops, heads, sinks, head_dim]`
    pub sink_v: Vec<f32>,
    /// Pre-attention LayerNorm.
    pub norm1: NormWeights,
    /// QKV projection `[3*dim, dim]`.
    pub qkv_w: Vec<f32>,
    /// QKV bias `[3*dim]`.
    pub qkv_b: Vec<f32>,
    /// Attention output projection `[dim, dim]`.
    pub out_w: Vec<f32>,
    /// Attention output bias `[dim]`.
    pub out_b: Vec<f32>,
    /// Pre-FFN LayerNorm.
    pub norm2: NormWeights,
    /// SwiGLU gate+up projection `[4*dim, dim]`.
    pub ffn_gu_w: Vec<f32>,
    /// SwiGLU gate+up bias `[4*dim]`.
    pub ffn_gu_b: Vec<f32>,
    /// SwiGLU down projection `[dim, 2*dim]`.
    pub ffn_dn_w: Vec<f32>,
    /// SwiGLU down bias `[dim]`.
    pub ffn_dn_b: Vec<f32>,
}

/// Weights for one `CausalConvNeXt1dBlockFiLM`.
#[derive(Debug, Clone)]
pub struct ConvNeXtBlockWeights {
    /// Depthwise conv weights stored kernel-major `[7, VOC_DIM]` for contiguous SIMD taps.
    pub dw_w: Vec<f32>,
    /// Depthwise conv bias `[VOC_DIM]`.
    pub dw_b: Vec<f32>,
    /// ChannelNorm1d weights.
    pub norm: NormWeights,
    /// Pointwise expand `[VOC_MID_DIM, VOC_DIM]`.
    pub pw1_w: Vec<f32>,
    /// Pointwise expand bias `[VOC_MID_DIM]`.
    pub pw1_b: Vec<f32>,
    /// Pointwise contract `[VOC_DIM, VOC_MID_DIM]`.
    pub pw2_w: Vec<f32>,
    /// Pointwise contract bias `[VOC_DIM]`.
    pub pw2_b: Vec<f32>,
}

/// Complete immutable Chotu-TTS v0.3 model weights plus deterministically synthesized DSP tables.
#[derive(Debug, Clone)]
pub struct ChotuWeights {
    /// Global log-F0 normalization mean.
    pub lf0_mean: f32,
    /// Global log-F0 normalization std.
    pub lf0_std: f32,
    /// Per-dimension mel-cepstrum mean `[48]`.
    pub mcep_mean: [f32; N_MCEP],
    /// Per-dimension mel-cepstrum std `[48]`.
    pub mcep_std: [f32; N_MCEP],

    /// Phoneme embedding `[179, 96]`.
    pub emb: Vec<f32>,
    /// 4-loop phoneme encoder.
    pub encoder: LoopedBlockWeights,
    /// Duration head layer 0 `[32, 96]`.
    pub dur0_w: Vec<f32>,
    /// Duration head bias 0 `[32]`.
    pub dur0_b: Vec<f32>,
    /// Duration head layer 1 `[32]`.
    pub dur1_w: Vec<f32>,
    /// Duration head bias 1 scalar.
    pub dur1_b: f32,

    /// Decoder input projection `[160, 102]`.
    pub dec_in_w: Vec<f32>,
    /// Decoder input bias `[160]`.
    pub dec_in_b: Vec<f32>,
    /// Decoder speaker additive projection `[160, 128]`.
    pub dec_spk_w: Vec<f32>,
    /// Decoder speaker additive bias `[160]`.
    pub dec_spk_b: Vec<f32>,
    /// Decoder FiLM layer 0 `[16, 128]`.
    pub dec_film0_w: Vec<f32>,
    /// Decoder FiLM bias 0 `[16]`.
    pub dec_film0_b: Vec<f32>,
    /// Decoder FiLM layer 1 `[1280, 16]`.
    pub dec_film1_w: Vec<f32>,
    /// Decoder FiLM bias 1 `[1280]`.
    pub dec_film1_b: Vec<f32>,
    /// 4-loop acoustic frame decoder.
    pub decoder: LoopedBlockWeights,
    /// Acoustic feature head `[88, 160]`.
    pub out_head_w: Vec<f32>,
    /// Acoustic feature bias `[88]`.
    pub out_head_b: Vec<f32>,

    /// Vocoder unfolded stem `[120, 440]` (pre-permuted `[out, k=5, in=88]`).
    pub stem_w: Vec<f32>,
    /// Vocoder stem bias `[120]`.
    pub stem_b: Vec<f32>,
    /// Vocoder stem norm.
    pub stem_norm: NormWeights,
    /// 4 causal ConvNeXt blocks (`dilations = [1, 2, 4, 8]`).
    pub blocks: [ConvNeXtBlockWeights; 4],
    /// Vocoder FiLM layer 0 `[16, 128]`.
    pub voc_film0_w: Vec<f32>,
    /// Vocoder FiLM bias 0 `[16]`.
    pub voc_film0_b: Vec<f32>,
    /// Vocoder FiLM layer 1 `[960, 16]`.
    pub voc_film1_w: Vec<f32>,
    /// Vocoder FiLM bias 1 `[960]`.
    pub voc_film1_b: Vec<f32>,
    /// Vocoder output norm.
    pub out_norm: NormWeights,
    /// Glottal spectral tilt head `[120]` + scalar bias.
    pub tilt_w: Vec<f32>,
    /// Glottal spectral tilt bias.
    pub tilt_b: f32,
    /// Spectral head bottleneck `[48, 120]`.
    pub head0_w: Vec<f32>,
    /// Spectral head bottleneck bias `[48]`.
    pub head0_b: Vec<f32>,
    /// Creak gain head `[48]` + scalar bias.
    pub creak_w: Vec<f32>,
    /// Creak gain bias.
    pub creak_b: f32,
    /// Spectral residual head `[771, 48]`.
    pub head2_w: Vec<f32>,
    /// Spectral residual bias `[771]`.
    pub head2_b: Vec<f32>,
    /// Minimum-phase scaling parameter.
    pub min_phase_scale: f32,

    /// Precomputed white-noise spectra `[64, 257]` real & imag.
    pub noise_re: Vec<f32>,
    /// Precomputed white-noise spectra imag `[64, 257]`.
    pub noise_im: Vec<f32>,
    /// Number of creak spectrum frames (`32` or `64`).
    pub creak_frames: usize,
    /// Precomputed creak spectra real `[creak_frames, 257]`.
    pub creak_re: Vec<f32>,
    /// Precomputed creak spectra imag `[creak_frames, 257]`.
    pub creak_im: Vec<f32>,

    /// Synthesis square-root raised-cosine window `[512]`.
    pub w_sqrt: [f32; N_FFT],
    /// Fused mel-cepstral synthesis + minimum-phase basis `[48, 514]`.
    pub phi_fused: Vec<f32>,
    /// Triangular band-aperiodicity interpolation matrix `[5, 257]`.
    pub bap_mat: Vec<f32>,
    /// RoPE inverse frequencies for encoder (`head_dim / 2 = 12`).
    pub enc_inv_freq: [f32; ENC_HEAD_DIM / 2],
    /// RoPE inverse frequencies for decoder (`head_dim / 2 = 20`).
    pub dec_inv_freq: [f32; DEC_HEAD_DIM / 2],
    /// 512-point FFT tables.
    pub fft: Fft512,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("ctts: offset overflow")?;
        if end > self.buf.len() {
            return Err("ctts: unexpected EOF");
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, &'static str> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, &'static str> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn vec_f32(&mut self, n: usize) -> Result<Vec<f32>, &'static str> {
        let bytes = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for &c in bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }

    fn vec_small(&mut self, n: usize, f16: bool) -> Result<Vec<f32>, &'static str> {
        if !f16 {
            return self.vec_f32(n);
        }
        let bytes = self.take(n * 2)?;
        let mut out = Vec::with_capacity(n);
        for &c in bytes.as_chunks::<2>().0 {
            out.push(f16_to_f32(u16::from_le_bytes(c)));
        }
        Ok(out)
    }

    /// Reads a matrix (`i8` per-row quantized or raw `f32`) and unpacks it to contiguous `f32`.
    fn matrix(
        &mut self,
        rows: usize,
        cols: usize,
        i8_mode: bool,
    ) -> Result<Vec<f32>, &'static str> {
        if !i8_mode {
            return self.vec_f32(rows * cols);
        }
        let scales = self.vec_f32(rows)?;
        let raw = self.take(rows * cols)?;
        let mut out = Vec::with_capacity(rows * cols);
        for (r, &scale) in scales.iter().enumerate() {
            let row = &raw[r * cols..(r + 1) * cols];
            for &b in row {
                out.push(f32::from(b as i8) * scale);
            }
        }
        Ok(out)
    }

    fn noise_bank(&mut self, n: usize, i8_mode: bool) -> Result<Vec<f32>, &'static str> {
        if !i8_mode {
            return self.vec_f32(n);
        }
        let scale = self.f32()?;
        let raw = self.take(n)?;
        Ok(raw.iter().map(|&b| f32::from(b as i8) * scale).collect())
    }

    fn norm(&mut self, dim: usize) -> Result<NormWeights, &'static str> {
        let w = self.vec_f32(dim)?;
        let b = self.vec_f32(dim)?;
        Ok(NormWeights { w, b })
    }

    fn looped_block(
        &mut self,
        dim: usize,
        heads: usize,
        loops: usize,
        mat_i8: bool,
        small_f16: bool,
    ) -> Result<LoopedBlockWeights, &'static str> {
        let head_dim = dim / heads;
        let sink_n = loops * heads * NUM_SINKS * head_dim;
        let loop_emb = self.vec_small(loops * dim, small_f16)?;
        let sink_k = self.vec_small(sink_n, small_f16)?;
        let sink_v = self.vec_small(sink_n, small_f16)?;
        let norm1 = self.norm(dim)?;
        let qkv_w = self.matrix(3 * dim, dim, mat_i8)?;
        let qkv_b = self.vec_f32(3 * dim)?;
        let out_w = self.matrix(dim, dim, mat_i8)?;
        let out_b = self.vec_f32(dim)?;
        let norm2 = self.norm(dim)?;
        let ffn_gu_w = self.matrix(4 * dim, dim, mat_i8)?;
        let ffn_gu_b = self.vec_f32(4 * dim)?;
        let ffn_dn_w = self.matrix(dim, 2 * dim, mat_i8)?;
        let ffn_dn_b = self.vec_f32(dim)?;
        Ok(LoopedBlockWeights {
            loop_emb,
            sink_k,
            sink_v,
            norm1,
            qkv_w,
            qkv_b,
            out_w,
            out_b,
            norm2,
            ffn_gu_w,
            ffn_gu_b,
            ffn_dn_w,
            ffn_dn_b,
        })
    }

    fn convnext_block(
        &mut self,
        mat_i8: bool,
        small_f16: bool,
    ) -> Result<ConvNeXtBlockWeights, &'static str> {
        let dw_w = self.vec_small(7 * VOC_DIM, small_f16)?;
        let dw_b = self.vec_f32(VOC_DIM)?;
        let norm = self.norm(VOC_DIM)?;
        let pw1_w = self.matrix(VOC_MID_DIM, VOC_DIM, mat_i8)?;
        let pw1_b = self.vec_f32(VOC_MID_DIM)?;
        let pw2_w = self.matrix(VOC_DIM, VOC_MID_DIM, mat_i8)?;
        let pw2_b = self.vec_f32(VOC_DIM)?;
        Ok(ConvNeXtBlockWeights {
            dw_w,
            dw_b,
            norm,
            pw1_w,
            pw1_b,
            pw2_w,
            pw2_b,
        })
    }
}

impl ChotuWeights {
    /// Parses a `.ctts` v1 binary weight blob, unpacks to `f32`, and synthesizes DSP tables.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = Reader::new(bytes);
        let magic = r.take(4)?;
        if magic != CTTS_MAGIC {
            return Err("ctts: invalid magic header (expected CTTS)");
        }
        let version = r.u32()?;
        if version != CTTS_VERSION {
            return Err("ctts: unsupported format version");
        }
        let flags = r.u32()?;
        let mat_i8 = (flags & FLAG_MATRIX_I8) != 0;
        let small_f16 = (flags & FLAG_SMALL_F16) != 0;
        let creak_frames = if (flags & FLAG_CREAK_32) != 0 {
            32
        } else {
            NOISE_FRAMES
        };
        let noise_i8 = (flags & FLAG_NOISE_I8) != 0;

        let lf0_mean = r.f32()?;
        let lf0_std = r.f32()?;
        let mcep_mean_v = r.vec_f32(N_MCEP)?;
        let mcep_std_v = r.vec_f32(N_MCEP)?;
        let mut mcep_mean = [0.0f32; N_MCEP];
        let mut mcep_std = [0.0f32; N_MCEP];
        mcep_mean.copy_from_slice(&mcep_mean_v);
        mcep_std.copy_from_slice(&mcep_std_v);

        let emb = r.matrix(VOCAB_SIZE, ENC_DIM, mat_i8)?;
        let encoder = r.looped_block(ENC_DIM, ENC_HEADS, ENC_LOOPS, mat_i8, small_f16)?;
        let dur0_w = r.vec_small(32 * ENC_DIM, small_f16)?;
        let dur0_b = r.vec_f32(32)?;
        let dur1_w = r.vec_f32(32)?;
        let dur1_b = r.f32()?;

        let dec_in_w = r.matrix(DEC_DIM, ENC_DIM + N_POS_FEAT, mat_i8)?;
        let dec_in_b = r.vec_f32(DEC_DIM)?;
        let dec_spk_w = r.matrix(DEC_DIM, DEC_SPK_DIM, mat_i8)?;
        let dec_spk_b = r.vec_f32(DEC_DIM)?;
        let dec_film0_w = r.vec_small(FILM_HIDDEN * DEC_SPK_DIM, small_f16)?;
        let dec_film0_b = r.vec_f32(FILM_HIDDEN)?;
        let dec_film1_w = r.matrix(DEC_LOOPS * 2 * DEC_DIM, FILM_HIDDEN, mat_i8)?;
        let dec_film1_b = r.vec_f32(DEC_LOOPS * 2 * DEC_DIM)?;
        let decoder = r.looped_block(DEC_DIM, DEC_HEADS, DEC_LOOPS, mat_i8, small_f16)?;
        let out_head_w = r.matrix(VOC_IN_DIM, DEC_DIM, mat_i8)?;
        let out_head_b = r.vec_f32(VOC_IN_DIM)?;

        let stem_w = r.matrix(VOC_DIM, VOC_IN_DIM * 5, mat_i8)?;
        let stem_b = r.vec_f32(VOC_DIM)?;
        let stem_norm = r.norm(VOC_DIM)?;
        let b0 = r.convnext_block(mat_i8, small_f16)?;
        let b1 = r.convnext_block(mat_i8, small_f16)?;
        let b2 = r.convnext_block(mat_i8, small_f16)?;
        let b3 = r.convnext_block(mat_i8, small_f16)?;
        let voc_film0_w = r.vec_small(FILM_HIDDEN * DEC_SPK_DIM, small_f16)?;
        let voc_film0_b = r.vec_f32(FILM_HIDDEN)?;
        let voc_film1_w = r.matrix(4 * 2 * VOC_DIM, FILM_HIDDEN, mat_i8)?;
        let voc_film1_b = r.vec_f32(4 * 2 * VOC_DIM)?;
        let out_norm = r.norm(VOC_DIM)?;
        let tilt_w = r.vec_f32(VOC_DIM)?;
        let tilt_b = r.f32()?;
        let head0_w = r.matrix(VOC_HEAD_MID, VOC_DIM, mat_i8)?;
        let head0_b = r.vec_f32(VOC_HEAD_MID)?;
        let creak_w = r.vec_f32(VOC_HEAD_MID)?;
        let creak_b = r.f32()?;
        let head2_w = r.matrix(3 * N_BINS, VOC_HEAD_MID, mat_i8)?;
        let head2_b = r.vec_f32(3 * N_BINS)?;
        let min_phase_scale = r.f32()?;

        let noise_re = r.noise_bank(NOISE_FRAMES * N_BINS, noise_i8)?;
        let noise_im = r.noise_bank(NOISE_FRAMES * N_BINS, noise_i8)?;
        let creak_re = r.noise_bank(creak_frames * N_BINS, noise_i8)?;
        let creak_im = r.noise_bank(creak_frames * N_BINS, noise_i8)?;

        if r.pos != bytes.len() {
            return Err("ctts: trailing unread bytes in weight blob");
        }

        let fft = Fft512::new();
        let w_sqrt = make_w_sqrt();
        let phi_fused = make_phi_fused(&fft);
        let bap_mat = make_bap_matrix();
        let ln_10k = ln_fast(10_000.0);
        let mut enc_inv_freq = [0.0f32; ENC_HEAD_DIM / 2];
        for (i, slot) in enc_inv_freq.iter_mut().enumerate() {
            *slot = exp_fast(-ln_10k * ((2 * i) as f32 / (ENC_HEAD_DIM as f32)));
        }
        let mut dec_inv_freq = [0.0f32; DEC_HEAD_DIM / 2];
        for (i, slot) in dec_inv_freq.iter_mut().enumerate() {
            *slot = exp_fast(-ln_10k * ((2 * i) as f32 / (DEC_HEAD_DIM as f32)));
        }

        Ok(Self {
            lf0_mean,
            lf0_std,
            mcep_mean,
            mcep_std,
            emb,
            encoder,
            dur0_w,
            dur0_b,
            dur1_w,
            dur1_b,
            dec_in_w,
            dec_in_b,
            dec_spk_w,
            dec_spk_b,
            dec_film0_w,
            dec_film0_b,
            dec_film1_w,
            dec_film1_b,
            decoder,
            out_head_w,
            out_head_b,
            stem_w,
            stem_b,
            stem_norm,
            blocks: [b0, b1, b2, b3],
            voc_film0_w,
            voc_film0_b,
            voc_film1_w,
            voc_film1_b,
            out_norm,
            tilt_w,
            tilt_b,
            head0_w,
            head0_b,
            creak_w,
            creak_b,
            head2_w,
            head2_b,
            min_phase_scale,
            noise_re,
            noise_im,
            creak_frames,
            creak_re,
            creak_im,
            w_sqrt,
            phi_fused,
            bap_mat,
            enc_inv_freq,
            dec_inv_freq,
            fft,
        })
    }
}

fn make_w_sqrt() -> [f32; N_FFT] {
    let mut w = [1.0f32; N_FFT];
    for i in 0..OLA_TAIL {
        let (_, c) = sin_cos_fast(PI * ((i as f32) + 0.5) / (OLA_TAIL as f32));
        let ramp = 0.5 * (1.0 - c);
        w[i] = ramp;
        w[N_FFT - 1 - i] = ramp;
    }
    for v in &mut w {
        *v = v.sqrt();
    }
    w
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * log10_fast(1.0 + hz / 700.0)
}

fn make_phi_fused(fft: &Fft512) -> Vec<f32> {
    let mut out = vec![0.0f32; N_MCEP * 2 * N_BINS];
    let nyq = FS * 0.5;
    let mel_max = hz_to_mel(nyq);
    let mut u = [0.0f32; N_BINS];
    for (k, slot) in u.iter_mut().enumerate() {
        let hz = nyq * (k as f32) / ((N_BINS - 1) as f32);
        *slot = hz_to_mel(hz) / mel_max;
    }

    let mut row_re = [0.0f32; N_BINS];
    let zero_im = [0.0f32; N_BINS];
    let mut ceps = [0.0f32; N_FFT];
    let mut spec_re = [0.0f32; N_BINS];
    let mut spec_im = [0.0f32; N_BINS];

    for m in 0..N_MCEP {
        for k in 0..N_BINS {
            let (_, c) = sin_cos_fast(PI * (m as f32) * u[k]);
            row_re[k] = c;
        }
        fft.irfft(&row_re, &zero_im, &mut ceps);
        for v in &mut ceps[1..(N_FFT / 2)] {
            *v *= 2.0;
        }
        for v in &mut ceps[(N_FFT / 2 + 1)..N_FFT] {
            *v = 0.0;
        }
        fft.rfft(&ceps, &mut spec_re, &mut spec_im);
        let dst = &mut out[m * (2 * N_BINS)..(m + 1) * (2 * N_BINS)];
        dst[..N_BINS].copy_from_slice(&row_re);
        for k in 0..N_BINS {
            dst[N_BINS + k] = -spec_im[k];
        }
    }
    out
}

fn make_bap_matrix() -> Vec<f32> {
    let nyq = (FS as f64) * 0.5;
    let edges = [0.0f64, 1000.0, 2000.0, 4000.0, 8000.0, nyq];
    let mut centers = [0.0f64; N_BAP];
    for i in 0..N_BAP {
        centers[i] = 0.5 * (edges[i] + edges[i + 1]);
    }
    let mut mat = vec![0.0f64; N_BAP * N_BINS];
    let mut col_sum = [0.0f64; N_BINS];
    for i in 0..N_BAP {
        let left = if i > 0 { centers[i - 1] } else { -1.0 };
        let mid = centers[i];
        let right = if i + 1 < N_BAP {
            centers[i + 1]
        } else {
            FS as f64
        };
        for k in 0..N_BINS {
            let f = nyq * (k as f64) / ((N_BINS - 1) as f64);
            let up = if i == 0 {
                1.0
            } else {
                ((f - left) / (mid - left).max(1e-8)).clamp(0.0, 1.0)
            };
            let dn = if i == N_BAP - 1 {
                1.0
            } else {
                ((right - f) / (right - mid).max(1e-8)).clamp(0.0, 1.0)
            };
            let v = up.min(dn);
            mat[i * N_BINS + k] = v;
            col_sum[k] += v;
        }
    }
    let mut out = vec![0.0f32; N_BAP * N_BINS];
    for i in 0..N_BAP {
        for k in 0..N_BINS {
            out[i * N_BINS + k] = (mat[i * N_BINS + k] / col_sum[k].max(1e-8)) as f32;
        }
    }
    out
}
