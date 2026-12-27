//! Pure-Rust `SpeechTokenizerV3` (`AudioEncoderV3` 12L FSMN + `FSQCodebook` $3^8 = 6561$)
//! matching `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` `speech_tokenizer_v3.onnx` (`clade:DES-526`
//! §3.1).
#![forbid(unsafe_code)]

use crate::{
    audio::whisper_log_mel_128,
    config::SpeechTokenizerConfig,
    error::{CosyVoice3Error, Result},
    weights::WeightStore,
};

/// Maximum Whisper mel frames processed in a single window (`30 s @ 100 Hz = 3000`).
const MAX_WINDOW_FRAMES: usize = 3000;
/// Overlap between adjacent 30 s windows (`4 s @ 100 Hz = 400`).
const OVERLAP_FRAMES: usize = 400;
/// Speech token rate (`25` Hz).
const TOKEN_RATE_HZ: usize = 25;

/// Finite Scalar Quantization ($3^8 = 6561$) projection head.
#[derive(Debug, Clone)]
pub struct FsqQuantizer {
    /// Linear projection weight `[8, dim]`.
    pub weight: Vec<f32>,
    /// Linear projection bias `[8]`.
    pub bias: Vec<f32>,
    /// Input hidden dimension (`1280` in production, arbitrary in unit tests).
    pub dim: usize,
    /// Quantization levels per dimension (`3`).
    pub level: usize,
    /// Bounding scale (`0.9990000128746033`).
    pub scale: f32,
}

impl FsqQuantizer {
    /// Quantizes hidden sequence `[seq_len, dim]` into discrete FSQ token IDs in `0..level^8`.
    ///
    /// Exact formula matching `s3tokenizer/model_v2.py::FSQCodebook.encode`:
    /// `h = round(tanh(x @ W^T + b) * 0.9990000128746033) + 1`,
    /// `idx = sum_{k=0..8} h_k * 3^k`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if `hidden.len() != seq_len * self.dim`.
    pub fn encode(&self, hidden: &[f32], seq_len: usize) -> Result<Vec<u32>> {
        if hidden.len() != seq_len.saturating_mul(self.dim) {
            return Err(CosyVoice3Error::validation(
                "fsq_hidden",
                format!(
                    "expected {} elements for [{seq_len}, {}], got {}",
                    seq_len * self.dim,
                    self.dim,
                    hidden.len()
                ),
            ));
        }
        let mut out = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let row = &hidden[t * self.dim..(t + 1) * self.dim];
            let mut idx = 0u32;
            let mut power = 1u32;
            for o in 0..8 {
                let mut acc = self.bias[o];
                let w_row = &self.weight[o * self.dim..(o + 1) * self.dim];
                for (&x, &w) in row.iter().zip(w_row.iter()) {
                    acc = x.mul_add(w, acc);
                }
                let q = (acc.tanh() * self.scale).round() + 1.0;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let digit = (q.clamp(0.0, (self.level - 1) as f32)) as u32;
                idx = idx.saturating_add(digit.saturating_mul(power));
                power = power.saturating_mul(self.level as u32);
            }
            out.push(idx);
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct EncoderBlockV3 {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    fsmn_w: Vec<f32>, // [d, kernel_size] depthwise
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    mlp0_w: Vec<f32>,
    mlp0_b: Vec<f32>,
    mlp2_w: Vec<f32>,
    mlp2_b: Vec<f32>,
}

/// Complete `S3TokenizerV3` encoder + FSQ quantizer (`16 kHz audio -> 25 Hz discrete tokens`).
#[derive(Debug, Clone)]
pub struct SpeechTokenizerV3 {
    cfg: SpeechTokenizerConfig,
    conv1_w: Vec<f32>, // [d, n_mels, 3]
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>, // [d, d, 3]
    conv2_b: Vec<f32>,
    blocks: Vec<EncoderBlockV3>,
    quantizer: FsqQuantizer,
}

impl SpeechTokenizerV3 {
    /// Loads `SpeechTokenizerV3` weights from a [`WeightStore`] (`encoder.*` + `quantizer.*`).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] if any required tensor is missing or has wrong shape.
    pub fn from_weights(store: &WeightStore, cfg: &SpeechTokenizerConfig) -> Result<Self> {
        let d = cfg.n_audio_state;
        let mlp_dim = d * 4;
        let conv1_w = store.get_conv1d_oik("encoder.conv1.weight", d, cfg.n_mels, 3)?;
        let conv1_b = get_1d_checked(store, "encoder.conv1.bias", d)?;
        let conv2_w = store.get_conv1d_oik("encoder.conv2.weight", d, d, 3)?;
        let conv2_b = get_1d_checked(store, "encoder.conv2.bias", d)?;

        let mut blocks = Vec::with_capacity(cfg.n_audio_layer);
        for idx in 0..cfg.n_audio_layer {
            let p = format!("encoder.blocks.{idx}");
            let fsmn = store.get_conv1d_oik(
                &format!("{p}.attn.fsmn_block.weight"),
                d,
                1,
                cfg.fsmn_kernel_size,
            )?;
            let mlp0_pfx = if store.contains(&format!("{p}.mlp.0.weight")) {
                format!("{p}.mlp.0")
            } else {
                format!("{p}.mlp.layers.0")
            };
            let mlp2_pfx = if store.contains(&format!("{p}.mlp.2.weight")) {
                format!("{p}.mlp.2")
            } else {
                format!("{p}.mlp.layers.2")
            };
            blocks.push(EncoderBlockV3 {
                attn_ln_w: get_1d_checked(store, &format!("{p}.attn_ln.weight"), d)?,
                attn_ln_b: get_1d_checked(store, &format!("{p}.attn_ln.bias"), d)?,
                q_w: get_2d_checked(store, &format!("{p}.attn.query.weight"), d, d)?,
                q_b: get_1d_checked(store, &format!("{p}.attn.query.bias"), d)?,
                k_w: get_2d_checked(store, &format!("{p}.attn.key.weight"), d, d)?,
                v_w: get_2d_checked(store, &format!("{p}.attn.value.weight"), d, d)?,
                v_b: get_1d_checked(store, &format!("{p}.attn.value.bias"), d)?,
                out_w: get_2d_checked(store, &format!("{p}.attn.out.weight"), d, d)?,
                out_b: get_1d_checked(store, &format!("{p}.attn.out.bias"), d)?,
                fsmn_w: fsmn,
                mlp_ln_w: get_1d_checked(store, &format!("{p}.mlp_ln.weight"), d)?,
                mlp_ln_b: get_1d_checked(store, &format!("{p}.mlp_ln.bias"), d)?,
                mlp0_w: get_2d_checked(store, &format!("{mlp0_pfx}.weight"), mlp_dim, d)?,
                mlp0_b: get_1d_checked(store, &format!("{mlp0_pfx}.bias"), mlp_dim)?,
                mlp2_w: get_2d_checked(store, &format!("{mlp2_pfx}.weight"), d, mlp_dim)?,
                mlp2_b: get_1d_checked(store, &format!("{mlp2_pfx}.bias"), d)?,
            });
        }

        let proj_pfx = if store.contains("quantizer._codebook.project_down.weight") {
            "quantizer._codebook.project_down"
        } else {
            "quantizer.fsq_codebook.project_down"
        };
        let proj_w = get_2d_checked(store, &format!("{proj_pfx}.weight"), cfg.fsq_dim, d)?;
        let proj_b = get_1d_checked(store, &format!("{proj_pfx}.bias"), cfg.fsq_dim)?;

        Ok(Self {
            cfg: cfg.clone(),
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            blocks,
            quantizer: FsqQuantizer {
                weight: proj_w,
                bias: proj_b,
                dim: d,
                level: cfg.fsq_level,
                scale: cfg.fsq_scale,
            },
        })
    }

    /// Encodes `16 kHz` mono audio into 25 Hz discrete FSQ speech token IDs in `0..6561`.
    ///
    /// Automatically applies 30 s windowing with 4 s overlap merging for clips longer than 30 s.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Audio`] or [`CosyVoice3Error::Validation`] on invalid input.
    pub fn tokenize_audio_16k(&self, audio_16k: &[f32]) -> Result<Vec<u32>> {
        let (mel, n_frames) = whisper_log_mel_128(audio_16k)?;
        self.tokenize_mel(&mel, n_frames)
    }

    /// Encodes a precomputed Whisper `[128, n_frames]` log-Mel spectrogram into 25 Hz FSQ tokens.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if shape mismatches.
    pub fn tokenize_mel(&self, mel_128_t: &[f32], n_frames: usize) -> Result<Vec<u32>> {
        if mel_128_t.len() != self.cfg.n_mels.saturating_mul(n_frames) || n_frames == 0 {
            return Err(CosyVoice3Error::validation(
                "mel",
                format!(
                    "expected [{}, >0], got len={} n_frames={n_frames}",
                    self.cfg.n_mels,
                    mel_128_t.len()
                ),
            ));
        }

        if n_frames <= MAX_WINDOW_FRAMES {
            return self.encode_segment(mel_128_t, n_frames);
        }

        let stride = MAX_WINDOW_FRAMES - OVERLAP_FRAMES;
        let mut segments = Vec::new();
        let mut start = 0usize;
        while start < n_frames {
            let end = (start + MAX_WINDOW_FRAMES).min(n_frames);
            let seg_len = end - start;
            let mut seg = vec![0.0_f32; self.cfg.n_mels * seg_len];
            for m in 0..self.cfg.n_mels {
                seg[m * seg_len..(m + 1) * seg_len]
                    .copy_from_slice(&mel_128_t[m * n_frames + start..m * n_frames + end]);
            }
            segments.push(self.encode_segment(&seg, seg_len)?);
            if end == n_frames {
                break;
            }
            start += stride;
        }
        Ok(merge_tokenized_segments(&segments))
    }

    fn encode_segment(&self, mel_ct: &[f32], t0: usize) -> Result<Vec<u32>> {
        let d = self.cfg.n_audio_state;
        let (mut h1, t1) =
            conv1d_stride2_pad1(mel_ct, &self.conv1_w, &self.conv1_b, self.cfg.n_mels, d, t0);
        for v in &mut h1 {
            *v = gelu_exact(*v);
        }
        let (mut h2, t2) = conv1d_stride2_pad1(&h1, &self.conv2_w, &self.conv2_b, d, d, t1);
        for v in &mut h2 {
            *v = gelu_exact(*v);
        }
        // Transpose [d, t2] -> [t2, d]
        let mut x = vec![0.0_f32; t2 * d];
        for ti in 0..t2 {
            for ci in 0..d {
                x[ti * d + ci] = h2[ci * t2 + ti];
            }
        }
        let head_dim = d / self.cfg.n_audio_head;
        let (cos, sin) = precompute_rope(head_dim, t2, self.cfg.rope_theta);

        for blk in &self.blocks {
            x = self.forward_block(blk, &x, t2, &cos, &sin);
        }
        self.quantizer.encode(&x, t2)
    }

    fn forward_block(
        &self,
        blk: &EncoderBlockV3,
        x: &[f32],
        t: usize,
        cos: &[f32],
        sin: &[f32],
    ) -> Vec<f32> {
        let d = self.cfg.n_audio_state;
        let n_head = self.cfg.n_audio_head;
        let hd = d / n_head;
        let scale = 1.0_f32 / (hd as f32).sqrt();

        let xn = layer_norm(x, &blk.attn_ln_w, &blk.attn_ln_b, t, d, 1e-5);
        let mut q = linear(&xn, &blk.q_w, Some(&blk.q_b), t, d, d);
        let mut k = linear(&xn, &blk.k_w, None, t, d, d);
        let v = linear(&xn, &blk.v_w, Some(&blk.v_b), t, d, d);

        apply_rope_half(&mut q, t, n_head, hd, cos, sin);
        apply_rope_half(&mut k, t, n_head, hd, cos, sin);

        // FSMN depthwise conv1d on V + residual V
        let fsmn = forward_fsmn(&v, &blk.fsmn_w, t, d, self.cfg.fsmn_kernel_size);

        // Multi-head bidirectional attention
        let mut wv = vec![0.0_f32; t * d];
        for h in 0..n_head {
            let h_off = h * hd;
            let mut scores = vec![0.0_f32; t];
            for ti in 0..t {
                let mut max_s = f32::NEG_INFINITY;
                for kj in 0..t {
                    let mut dot = 0.0_f32;
                    for di in 0..hd {
                        dot = q[ti * d + h_off + di].mul_add(k[kj * d + h_off + di], dot);
                    }
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores[kj] = s;
                }
                let mut sum_e = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = 1.0_f32 / sum_e.max(1e-12);
                for di in 0..hd {
                    let mut acc = 0.0_f32;
                    for kj in 0..t {
                        acc = (scores[kj] * inv).mul_add(v[kj * d + h_off + di], acc);
                    }
                    wv[ti * d + h_off + di] = acc;
                }
            }
        }

        let attn_proj = linear(&wv, &blk.out_w, Some(&blk.out_b), t, d, d);
        let mut mid = vec![0.0_f32; t * d];
        for i in 0..t * d {
            mid[i] = x[i] + attn_proj[i] + fsmn[i];
        }

        let mn = layer_norm(&mid, &blk.mlp_ln_w, &blk.mlp_ln_b, t, d, 1e-5);
        let mut h = linear(&mn, &blk.mlp0_w, Some(&blk.mlp0_b), t, d, d * 4);
        for v in &mut h {
            *v = gelu_exact(*v);
        }
        let mlp_out = linear(&h, &blk.mlp2_w, Some(&blk.mlp2_b), t, d * 4, d);
        for i in 0..t * d {
            mid[i] += mlp_out[i];
        }
        mid
    }
}

fn merge_tokenized_segments(segments: &[Vec<u32>]) -> Vec<u32> {
    let overlap_tokens = (OVERLAP_FRAMES / 100 / 2) * TOKEN_RATE_HZ;
    let mut merged = Vec::new();
    for (idx, seg) in segments.iter().enumerate() {
        let l = if idx == 0 {
            0
        } else {
            overlap_tokens.min(seg.len())
        };
        let r = if idx + 1 == segments.len() {
            seg.len()
        } else {
            seg.len().saturating_sub(overlap_tokens)
        };
        if l < r {
            merged.extend_from_slice(&seg[l..r]);
        }
    }
    merged
}

fn get_1d_checked(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [len] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{len}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

fn get_2d_checked(store: &WeightStore, key: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [rows, cols] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{rows}, {cols}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

fn conv1d_stride2_pad1(
    x_ct: &[f32],
    w_oik: &[f32],
    b: &[f32],
    c_in: usize,
    c_out: usize,
    t_in: usize,
) -> (Vec<f32>, usize) {
    let t_out = (t_in + 2 - 3) / 2 + 1;
    let mut out = vec![0.0_f32; c_out * t_out];
    for oc in 0..c_out {
        for to in 0..t_out {
            let mut acc = b[oc];
            let w_oc = oc * c_in * 3;
            for ic in 0..c_in {
                let x_row = ic * t_in;
                for k in 0..3 {
                    let ti = (to * 2 + k).wrapping_sub(1);
                    if ti < t_in {
                        acc = x_ct[x_row + ti].mul_add(w_oik[w_oc + ic * 3 + k], acc);
                    }
                }
            }
            out[oc * t_out + to] = acc;
        }
    }
    (out, t_out)
}

fn forward_fsmn(v_td: &[f32], w_dk: &[f32], t: usize, d: usize, kernel_size: usize) -> Vec<f32> {
    let left_pad = (kernel_size - 1) / 2;
    let mut out = vec![0.0_f32; t * d];
    for ti in 0..t {
        for ci in 0..d {
            let mut acc = v_td[ti * d + ci];
            let w_row = &w_dk[ci * kernel_size..(ci + 1) * kernel_size];
            for (k, &wk) in w_row.iter().enumerate() {
                let src_t = (ti + k).wrapping_sub(left_pad);
                if src_t < t {
                    acc = v_td[src_t * d + ci].mul_add(wk, acc);
                }
            }
            out[ti * d + ci] = acc;
        }
    }
    out
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mean: f32 = src.iter().sum::<f32>() / (dim as f32);
        let var: f32 = src.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (dim as f32);
        let inv = 1.0_f32 / (var + eps).sqrt();
        for d in 0..dim {
            dst[d] = (src[d] - mean) * inv * w[d] + b[d];
        }
    }
    out
}

fn linear(x: &[f32], w: &[f32], b: Option<&[f32]>, rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * n];
    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(rows.max(1));
    if n_threads <= 1 || rows.saturating_mul(n).saturating_mul(k) < 2_000_000 {
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            let dst = &mut out[r * n..(r + 1) * n];
            for o in 0..n {
                let mut acc = b.map_or(0.0_f32, |bias| bias[o]);
                let wr = &w[o * k..(o + 1) * k];
                for (&xv, &wv) in xr.iter().zip(wr.iter()) {
                    acc = xv.mul_add(wv, acc);
                }
                dst[o] = acc;
            }
        }
        return out;
    }
    let chunk_rows = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (ci, out_chunk) in out.chunks_mut(chunk_rows * n).enumerate() {
            let r_start = ci * chunk_rows;
            let r_count = out_chunk.len() / n;
            s.spawn(move || {
                for r_rel in 0..r_count {
                    let xr = &x[(r_start + r_rel) * k..(r_start + r_rel + 1) * k];
                    let dst = &mut out_chunk[r_rel * n..(r_rel + 1) * n];
                    for o in 0..n {
                        let mut acc = b.map_or(0.0_f32, |bias| bias[o]);
                        let wr = &w[o * k..(o + 1) * k];
                        for (&xv, &wv) in xr.iter().zip(wr.iter()) {
                            acc = xv.mul_add(wv, acc);
                        }
                        dst[o] = acc;
                    }
                }
            });
        }
    });
    out
}

#[allow(clippy::cast_precision_loss)]
fn precompute_rope(head_dim: usize, seq_len: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0_f32; seq_len * head_dim];
    let mut sin = vec![0.0_f32; seq_len * head_dim];
    for t in 0..seq_len {
        for i in 0..half {
            let freq = 1.0_f32 / theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = (t as f32) * freq;
            let (s, c) = angle.sin_cos();
            cos[t * head_dim + i] = c;
            cos[t * head_dim + half + i] = c;
            sin[t * head_dim + i] = s;
            sin[t * head_dim + half + i] = s;
        }
    }
    (cos, sin)
}

fn apply_rope_half(x: &mut [f32], t: usize, n_head: usize, hd: usize, cos: &[f32], sin: &[f32]) {
    let half = hd / 2;
    let d = n_head * hd;
    for ti in 0..t {
        let c_row = &cos[ti * hd..(ti + 1) * hd];
        let s_row = &sin[ti * hd..(ti + 1) * hd];
        for h in 0..n_head {
            let base = ti * d + h * hd;
            for i in 0..half {
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                x[base + i] = x0 * c_row[i] - x1 * s_row[i];
                x[base + half + i] = x1 * c_row[half + i] + x0 * s_row[half + i];
            }
        }
    }
}

fn gelu_exact(x: f32) -> f32 {
    // Abramowitz & Stegun erf approximation (max abs err < 1.5e-7).
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = z.signum();
    let a = z.abs();
    let t = 1.0_f32 / (1.0_f32 + 0.327_591_1_f32 * a);
    let poly = t
        * (0.254_829_6_f32
            + t * (-0.284_496_74_f32
                + t * (1.421_413_7_f32 + t * (-1.453_152_f32 + t * 1.061_405_4_f32))));
    let erf = sign * (1.0_f32 - poly * (-a * a).exp());
    0.5_f32 * x * (1.0_f32 + erf)
}
