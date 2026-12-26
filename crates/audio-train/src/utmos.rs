//! Pure-Rust GPU `UTMOS22` (`utmos22_strong`) neural speech quality MOS predictor on `tensa-ops`.
//!
//! Runs the exact `SpeechMOS` (`tarepan/SpeechMOS:v1.2.0` `utmos22_strong`) architecture natively
//! on Apple Metal and NVIDIA CUDA with zero Python:
//! - 7-layer Wav2Vec2-Base Conv1d feature extractor (`k=[10,3,3,3,3,2,2], s=[5,2,2,2,2,2,2]`), with
//!   per-channel `GroupNorm(512, 512)` (= `InstanceNorm1d`) after layer 0 and exact `GELU`
//! - `LayerNorm(512)` -> `Linear(512 -> 768)`
//! - Grouped `pos_conv` (`Conv1d(768 -> 768, k=128, pad=64, groups=16)` + `SamePad` + `GELU`) +
//!   `LayerNorm(768)`
//! - 12 × Post-LN Transformer layers (`d=768, heads=12, head_dim=64, ffn=3072, exact GELU`)
//! - Concat `[x (768), domain_emb (128), judge_emb (128)]` -> 1-layer `BiLSTM(1024 -> 512)`
//! - `Linear(1024 -> 2048)` -> `ReLU` -> `Linear(2048 -> 1)` -> `mean(T) * 2.0 + 3.0`
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{path::Path, sync::Arc};

use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Im2Col1dParams, SharedAudioOps, TrainBackend};

use crate::{
    error::{AudioTrainError, Result},
    param::read_f32_tensor,
};

const CONV_SPECS: [(usize, usize, usize, usize); 7] = [
    (1, 512, 10, 5),
    (512, 512, 3, 2),
    (512, 512, 3, 2),
    (512, 512, 3, 2),
    (512, 512, 3, 2),
    (512, 512, 2, 2),
    (512, 512, 2, 2),
];
const D_MODEL: usize = 768;
const N_HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const D_FFN: usize = 3072;
const N_LAYERS: usize = 12;
const POS_GROUPS: usize = 16;
const POS_K: usize = 128;
const POS_PAD: usize = 64;
const LSTM_IN: usize = 1024;
const LSTM_H: usize = 512;
const PROJ_H: usize = 2048;

struct LinearLayer<B: Backend> {
    w: B::Buffer, // [out, in]
    b: B::Buffer, // [out]
}

struct LnLayer<B: Backend> {
    w: B::Buffer,
    b: B::Buffer,
}

struct TransformerLayer<B: Backend> {
    q: LinearLayer<B>,
    k: LinearLayer<B>,
    v: LinearLayer<B>,
    out_proj: LinearLayer<B>,
    attn_ln: LnLayer<B>,
    fc1: LinearLayer<B>,
    fc2: LinearLayer<B>,
    final_ln: LnLayer<B>,
}

/// Pure-Rust GPU `UTMOS22_strong` neural speech quality predictor (1.0–5.0 MOS).
pub struct Utmos22<B: Backend> {
    dev: Arc<B>,
    ops: SharedAudioOps<B>,
    zero_bias_512: B::Buffer,
    conv_w: Vec<B::Buffer>,    // 7 weights [C_out, C_in * K]
    conv0_gn_w: Vec<f32>,      // [512]
    conv0_gn_b: Vec<f32>,      // [512]
    feat_ln: LnLayer<B>,       // 512
    post_proj: LinearLayer<B>, // 512 -> 768
    pos_conv_w: Vec<f32>,      // [768, 48, 128] folded weight_norm
    pos_conv_b: Vec<f32>,      // [768]
    enc_ln: LnLayer<B>,        // 768
    layers: Vec<TransformerLayer<B>>,
    domain_emb: Vec<f32>, // [128]
    judge_emb: Vec<f32>,  // [128]
    // 1-layer BiLSTM weights (W_ih on GPU for batched GEMM, W_hh on CPU for fast T-step
    // recurrence)
    lstm_w_ih_fwd: B::Buffer, // [2048, 1024]
    lstm_b_fwd: Vec<f32>,     // [2048] = b_ih + b_hh
    lstm_w_hh_fwd: Vec<f32>,  // [2048, 512]
    lstm_w_ih_rev: B::Buffer, // [2048, 1024]
    lstm_b_rev: Vec<f32>,     // [2048] = b_ih + b_hh
    lstm_w_hh_rev: Vec<f32>,  // [2048, 512]
    proj0: LinearLayer<B>,    // 1024 -> 2048
    proj2: LinearLayer<B>,    // 2048 -> 1
}

impl<B: Backend> std::fmt::Debug for Utmos22<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Utmos22")
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

fn alloc_f32<B: Backend>(dev: &B, n: usize, host: bool) -> Result<B::Buffer> {
    let bytes = n.max(1) * std::mem::size_of::<f32>();
    let placement = if host {
        Placement::Host
    } else {
        Placement::Device
    };
    Ok(dev.alloc_zeroed_buffer(bytes, placement)?)
}

fn load_buf_shaped<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    key: &str,
    expected: &[usize],
) -> Result<B::Buffer> {
    let data = load_vec_shaped(st, key, expected)?;
    Ok(dev.buffer_from_slice(&data)?)
}

fn load_vec_shaped(st: &SafeTensors<'_>, key: &str, expected: &[usize]) -> Result<Vec<f32>> {
    let (shape, data) = read_f32_tensor(st, key)?;
    if shape.as_slice() != expected {
        return Err(AudioTrainError::InvalidArg(format!(
            "UTMOS tensor `{key}` shape mismatch: got {shape:?}, expected {expected:?}"
        )));
    }
    Ok(data)
}

fn load_linear<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<LinearLayer<B>> {
    let (ws, wdata) = read_f32_tensor(st, &format!("{prefix}.weight"))?;
    let (bs, bdata) = read_f32_tensor(st, &format!("{prefix}.bias"))?;
    if ws != [out_dim, in_dim] || bs != [out_dim] {
        return Err(AudioTrainError::InvalidArg(format!(
            "UTMOS linear {prefix} shape mismatch: w={ws:?}, b={bs:?}, expected [{out_dim}, \
             {in_dim}]"
        )));
    }
    Ok(LinearLayer {
        w: dev.buffer_from_slice(&wdata)?,
        b: dev.buffer_from_slice(&bdata)?,
    })
}

fn load_ln<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    prefix: &str,
    dim: usize,
) -> Result<LnLayer<B>> {
    let (ws, wdata) = read_f32_tensor(st, &format!("{prefix}.weight"))?;
    let (bs, bdata) = read_f32_tensor(st, &format!("{prefix}.bias"))?;
    if ws != [dim] || bs != [dim] {
        return Err(AudioTrainError::InvalidArg(format!(
            "UTMOS LN {prefix} shape mismatch: w={ws:?}, b={bs:?}, expected [{dim}]"
        )));
    }
    Ok(LnLayer {
        w: dev.buffer_from_slice(&wdata)?,
        b: dev.buffer_from_slice(&bdata)?,
    })
}

impl<B: TrainBackend> Utmos22<B> {
    /// Loads `utmos22_strong.safetensors` onto the target GPU backend (`Metal` or `CUDA`).
    ///
    /// # Errors
    /// Propagates file I/O, safetensors parsing, and GPU allocation errors.
    pub fn load(dev: Arc<B>, safetensors_path: &Path) -> Result<Self> {
        let bytes = std::fs::read(safetensors_path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::SafeTensors(format!("safetensors parse: {e}")))?;
        let ops = dev.load_audio_ops()?;
        let zero_bias_512 = dev.buffer_from_slice(&[0.0f32; 512])?;

        let mut conv_w = Vec::with_capacity(7);
        for (i, &(c_in, c_out, k, _)) in CONV_SPECS.iter().enumerate() {
            conv_w.push(load_buf_shaped(
                dev.as_ref(),
                &st,
                &format!("wav2vec2.feature_extractor.conv_layers.{i}.0.weight"),
                &[c_out, c_in, k],
            )?);
        }
        let conv0_gn_w = load_vec_shaped(
            &st,
            "wav2vec2.feature_extractor.conv_layers.0.2.weight",
            &[512],
        )?;
        let conv0_gn_b = load_vec_shaped(
            &st,
            "wav2vec2.feature_extractor.conv_layers.0.2.bias",
            &[512],
        )?;
        let feat_ln = load_ln(dev.as_ref(), &st, "wav2vec2.layer_norm", 512)?;
        let post_proj = load_linear(
            dev.as_ref(),
            &st,
            "wav2vec2.post_extract_proj",
            512,
            D_MODEL,
        )?;

        // Always fold weight_norm(dim=2) cleanly from weight_g [1, 1, 128] and weight_v [768, 48,
        // 128]
        let pos_conv_w = {
            let g = load_vec_shaped(&st, "wav2vec2.encoder.pos_conv.0.weight_g", &[1, 1, POS_K])?;
            let v = load_vec_shaped(
                &st,
                "wav2vec2.encoder.pos_conv.0.weight_v",
                &[D_MODEL, D_MODEL / POS_GROUPS, POS_K],
            )?;
            let mut w = vec![0.0f32; v.len()];
            let stride_k = POS_K;
            for k in 0..POS_K {
                let mut norm2 = 0.0f64;
                for c in 0..(D_MODEL * (D_MODEL / POS_GROUPS)) {
                    let val = v[c * stride_k + k] as f64;
                    norm2 += val * val;
                }
                let scale = g[k] / (norm2.sqrt().max(1e-12) as f32);
                for c in 0..(D_MODEL * (D_MODEL / POS_GROUPS)) {
                    w[c * stride_k + k] = v[c * stride_k + k] * scale;
                }
            }
            w
        };
        let pos_conv_b = load_vec_shaped(&st, "wav2vec2.encoder.pos_conv.0.bias", &[D_MODEL])?;
        let enc_ln = load_ln(dev.as_ref(), &st, "wav2vec2.encoder.layer_norm", D_MODEL)?;

        let mut layers = Vec::with_capacity(N_LAYERS);
        for i in 0..N_LAYERS {
            let p = format!("wav2vec2.encoder.layers.{i}");
            layers.push(TransformerLayer {
                q: load_linear(
                    dev.as_ref(),
                    &st,
                    &format!("{p}.self_attn.q_proj"),
                    D_MODEL,
                    D_MODEL,
                )?,
                k: load_linear(
                    dev.as_ref(),
                    &st,
                    &format!("{p}.self_attn.k_proj"),
                    D_MODEL,
                    D_MODEL,
                )?,
                v: load_linear(
                    dev.as_ref(),
                    &st,
                    &format!("{p}.self_attn.v_proj"),
                    D_MODEL,
                    D_MODEL,
                )?,
                out_proj: load_linear(
                    dev.as_ref(),
                    &st,
                    &format!("{p}.self_attn.out_proj"),
                    D_MODEL,
                    D_MODEL,
                )?,
                attn_ln: load_ln(
                    dev.as_ref(),
                    &st,
                    &format!("{p}.self_attn_layer_norm"),
                    D_MODEL,
                )?,
                fc1: load_linear(dev.as_ref(), &st, &format!("{p}.fc1"), D_MODEL, D_FFN)?,
                fc2: load_linear(dev.as_ref(), &st, &format!("{p}.fc2"), D_FFN, D_MODEL)?,
                final_ln: load_ln(dev.as_ref(), &st, &format!("{p}.final_layer_norm"), D_MODEL)?,
            });
        }

        let (ds, domain_emb) = read_f32_tensor(&st, "domain_emb")?;
        if ds != [128] && ds != [1, 128] {
            return Err(AudioTrainError::InvalidArg(format!(
                "UTMOS tensor `domain_emb` shape mismatch: got {ds:?}, expected [128] or [1, 128]"
            )));
        }
        let (js, judge_emb) = read_f32_tensor(&st, "judge_emb")?;
        if js != [128] && js != [1, 128] {
            return Err(AudioTrainError::InvalidArg(format!(
                "UTMOS tensor `judge_emb` shape mismatch: got {js:?}, expected [128] or [1, 128]"
            )));
        }

        let lstm_w_ih_fwd = load_buf_shaped(
            dev.as_ref(),
            &st,
            "blstm.weight_ih_l0",
            &[4 * LSTM_H, LSTM_IN],
        )?;
        let b_ih_f = load_vec_shaped(&st, "blstm.bias_ih_l0", &[4 * LSTM_H])?;
        let b_hh_f = load_vec_shaped(&st, "blstm.bias_hh_l0", &[4 * LSTM_H])?;
        let lstm_b_fwd: Vec<f32> = b_ih_f.iter().zip(&b_hh_f).map(|(a, b)| a + b).collect();
        let lstm_w_hh_fwd = load_vec_shaped(&st, "blstm.weight_hh_l0", &[4 * LSTM_H, LSTM_H])?;

        let lstm_w_ih_rev = load_buf_shaped(
            dev.as_ref(),
            &st,
            "blstm.weight_ih_l0_reverse",
            &[4 * LSTM_H, LSTM_IN],
        )?;
        let b_ih_r = load_vec_shaped(&st, "blstm.bias_ih_l0_reverse", &[4 * LSTM_H])?;
        let b_hh_r = load_vec_shaped(&st, "blstm.bias_hh_l0_reverse", &[4 * LSTM_H])?;
        let lstm_b_rev: Vec<f32> = b_ih_r.iter().zip(&b_hh_r).map(|(a, b)| a + b).collect();
        let lstm_w_hh_rev =
            load_vec_shaped(&st, "blstm.weight_hh_l0_reverse", &[4 * LSTM_H, LSTM_H])?;

        let proj0 = load_linear(dev.as_ref(), &st, "projection.0", LSTM_IN, PROJ_H)?;
        let proj2 = load_linear(dev.as_ref(), &st, "projection.2", PROJ_H, 1)?;

        Ok(Self {
            dev,
            ops,
            zero_bias_512,
            conv_w,
            conv0_gn_w,
            conv0_gn_b,
            feat_ln,
            post_proj,
            pos_conv_w,
            pos_conv_b,
            enc_ln,
            layers,
            domain_emb,
            judge_emb,
            lstm_w_ih_fwd,
            lstm_b_fwd,
            lstm_w_hh_fwd,
            lstm_w_ih_rev,
            lstm_b_rev,
            lstm_w_hh_rev,
            proj0,
            proj2,
        })
    }

    /// Scores a mono 16 kHz FP32 waveform and returns the predicted UTMOS22 score in `[1.0, 5.0]`.
    ///
    /// # Errors
    /// Propagates GPU execution errors or returns an error if the waveform is too short (`< 400`
    /// samples).
    pub fn score_16k(&self, wav_16k: &[f32]) -> Result<f32> {
        if wav_16k.len() < 400 {
            return Err(AudioTrainError::InvalidArg(
                "wav_16k too short for UTMOS22 (< 400 samples)".into(),
            ));
        }

        // 1. Wav2Vec2 7-layer Conv1d feature extractor on GPU ([T, C])
        let mut t_cur = wav_16k.len();
        let mut cur_buf = self.dev.buffer_from_slice(wav_16k)?; // [T, 1]
        for (idx, &(c_in, c_out, k, stride)) in CONV_SPECS.iter().enumerate() {
            let t_out = (t_cur - k) / stride + 1;
            let col_buf = alloc_f32(self.dev.as_ref(), t_out * c_in * k, false)?;
            let out_buf = alloc_f32(self.dev.as_ref(), t_out * c_out, idx == 0)?;
            let mut enc = self.dev.begin_batch()?;
            self.ops.im2col_1d(
                &mut enc,
                cur_buf.view(),
                col_buf.view(),
                Im2Col1dParams {
                    batch: 1,
                    t_in: t_cur as u32,
                    t_out: t_out as u32,
                    c_in: c_in as u32,
                    kernel_size: k as u32,
                    stride: stride as u32,
                    pad: 0,
                    dilation: 1,
                },
            )?;
            self.ops.gemm_nt(
                &mut enc,
                col_buf.view(),
                self.conv_w[idx].view(),
                self.zero_bias_512.view(),
                out_buf.view(),
                t_out,
                c_in * k,
                c_out,
                false,
                1.0,
                0.0,
            )?;
            if idx == 0 {
                // GroupNorm(512, 512, eps=1e-5) = per-channel InstanceNorm over time T_out
                enc.commit_and_wait()?;
                let mut host: Vec<f32> = out_buf.to_vec()?; // [t_out, 512]
                for c in 0..512 {
                    let mut mean = 0.0f64;
                    for t in 0..t_out {
                        mean += host[t * 512 + c] as f64;
                    }
                    mean /= t_out as f64;
                    let mut var = 0.0f64;
                    for t in 0..t_out {
                        let d = host[t * 512 + c] as f64 - mean;
                        var += d * d;
                    }
                    var /= t_out as f64;
                    let inv = 1.0 / (var + 1e-5).sqrt();
                    let w = self.conv0_gn_w[c] as f64;
                    let b = self.conv0_gn_b[c] as f64;
                    for t in 0..t_out {
                        let v = ((host[t * 512 + c] as f64 - mean) * inv * w + b) as f32;
                        host[t * 512 + c] = exact_gelu(v);
                    }
                }
                cur_buf = self.dev.buffer_from_slice(&host)?;
            } else {
                let act_buf = alloc_f32(self.dev.as_ref(), t_out * c_out, false)?;
                self.ops
                    .gelu_fwd(&mut enc, out_buf.view(), act_buf.view(), t_out * c_out)?;
                enc.commit_and_wait()?;
                cur_buf = act_buf;
            }
            t_cur = t_out;
        }
        let t_len = t_cur;

        // 2. LayerNorm(512) -> post_extract_proj(512 -> 768)
        let ln_out = alloc_f32(self.dev.as_ref(), t_len * 512, false)?;
        let ln_mean = alloc_f32(self.dev.as_ref(), t_len, false)?;
        let ln_rstd = alloc_f32(self.dev.as_ref(), t_len, false)?;
        let proj_out = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, true)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.layernorm_fwd(
                &mut enc,
                cur_buf.view(),
                self.feat_ln.w.view(),
                self.feat_ln.b.view(),
                ln_out.view(),
                ln_mean.view(),
                ln_rstd.view(),
                t_len,
                512,
                1e-5,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                ln_out.view(),
                self.post_proj.w.view(),
                self.post_proj.b.view(),
                proj_out.view(),
                t_len,
                512,
                D_MODEL,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }

        // 3. Grouped pos_conv(768 -> 768, k=128, pad=64, groups=16) + SamePad(:-1) + GELU +
        //    residual
        // Fast per-group GPU im2col + gemm_nt (16 tiny groups of 48 channels!)
        let x_host: Vec<f32> = proj_out.to_vec()?; // [t_len, 768]
        let c_per_g = D_MODEL / POS_GROUPS; // 48
        let mut x_pos_sum = x_host.clone();
        for g in 0..POS_GROUPS {
            let mut xg = Vec::with_capacity(t_len * c_per_g);
            for t in 0..t_len {
                xg.extend_from_slice(
                    &x_host[t * D_MODEL + g * c_per_g..t * D_MODEL + (g + 1) * c_per_g],
                );
            }
            let wg = &self.pos_conv_w
                [g * c_per_g * c_per_g * POS_K..(g + 1) * c_per_g * c_per_g * POS_K];
            let bg = &self.pos_conv_b[g * c_per_g..(g + 1) * c_per_g];
            let xg_buf = self.dev.buffer_from_slice(&xg)?;
            let wg_buf = self.dev.buffer_from_slice(wg)?;
            let bg_buf = self.dev.buffer_from_slice(bg)?;
            // With pad=64 and SamePad(:-1), output positions 0..t_len map directly to [0..t_len]
            let col_buf = alloc_f32(self.dev.as_ref(), t_len * c_per_g * POS_K, false)?;
            let out_g = alloc_f32(self.dev.as_ref(), t_len * c_per_g, true)?;
            let mut enc = self.dev.begin_batch()?;
            self.ops.im2col_1d(
                &mut enc,
                xg_buf.view(),
                col_buf.view(),
                Im2Col1dParams {
                    batch: 1,
                    t_in: t_len as u32,
                    t_out: t_len as u32,
                    c_in: c_per_g as u32,
                    kernel_size: POS_K as u32,
                    stride: 1,
                    pad: POS_PAD as u32,
                    dilation: 1,
                },
            )?;
            self.ops.gemm_nt(
                &mut enc,
                col_buf.view(),
                wg_buf.view(),
                bg_buf.view(),
                out_g.view(),
                t_len,
                c_per_g * POS_K,
                c_per_g,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
            let og_host: Vec<f32> = out_g.to_vec()?;
            for t in 0..t_len {
                for c in 0..c_per_g {
                    x_pos_sum[t * D_MODEL + g * c_per_g + c] +=
                        exact_gelu(og_host[t * c_per_g + c]);
                }
            }
        }

        // 4. encoder.layer_norm(768) + 12 x Post-LN Transformer layers (ALL in one GPU pipeline!)
        let mut x_buf = self.dev.buffer_from_slice(&x_pos_sum)?;
        let mut res_buf = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, true)?;
        let q_flat = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, false)?;
        let k_flat = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, false)?;
        let v_flat = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, false)?;
        let attn_flat = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, false)?;
        let attn_out = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, false)?;
        let ffn_h = alloc_f32(self.dev.as_ref(), t_len * D_FFN, false)?;
        let ffn_act = alloc_f32(self.dev.as_ref(), t_len * D_FFN, false)?;
        let ffn_out = alloc_f32(self.dev.as_ref(), t_len * D_MODEL, false)?;
        let lse_buf = alloc_f32(self.dev.as_ref(), N_HEADS * t_len, false)?;
        let mask_buf = self.dev.buffer_from_slice(&vec![1.0f32; t_len])?;
        let scale = (HEAD_DIM as f32).sqrt().recip();

        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.layernorm_fwd(
                &mut enc,
                x_buf.view(),
                self.enc_ln.w.view(),
                self.enc_ln.b.view(),
                res_buf.view(),
                ln_mean.view(),
                ln_rstd.view(),
                t_len,
                D_MODEL,
                1e-5,
            )?;
            std::mem::swap(&mut x_buf, &mut res_buf);

            for layer in &self.layers {
                // Q, K, V projections: [1, T, 768] == [1, T, 12, 64] directly for
                // audio_sdpa_fwd_f32
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    layer.q.w.view(),
                    layer.q.b.view(),
                    q_flat.view(),
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    layer.k.w.view(),
                    layer.k.b.view(),
                    k_flat.view(),
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    layer.v.w.view(),
                    layer.v.b.view(),
                    v_flat.view(),
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    true,
                    1.0,
                    0.0,
                )?;
                // Full bidirectional SDPA on [1, T, H, D]
                self.ops.sdpa_fwd(
                    &mut enc,
                    q_flat.view(),
                    k_flat.view(),
                    v_flat.view(),
                    mask_buf.view(),
                    attn_flat.view(),
                    lse_buf.view(),
                    1,
                    t_len,
                    N_HEADS,
                    HEAD_DIM,
                    scale,
                )?;
                // out_proj + residual + Post-LN
                self.ops.gemm_nt(
                    &mut enc,
                    attn_flat.view(),
                    layer.out_proj.w.view(),
                    layer.out_proj.b.view(),
                    attn_out.view(),
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.axpby(
                    &mut enc,
                    x_buf.view(),
                    attn_out.view(),
                    res_buf.view(),
                    t_len * D_MODEL,
                    1.0,
                    1.0,
                )?;
                self.ops.layernorm_fwd(
                    &mut enc,
                    res_buf.view(),
                    layer.attn_ln.w.view(),
                    layer.attn_ln.b.view(),
                    x_buf.view(),
                    ln_mean.view(),
                    ln_rstd.view(),
                    t_len,
                    D_MODEL,
                    1e-5,
                )?;
                // FFN: fc1 -> GELU -> fc2 + residual + Post-LN
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    layer.fc1.w.view(),
                    layer.fc1.b.view(),
                    ffn_h.view(),
                    t_len,
                    D_MODEL,
                    D_FFN,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops
                    .gelu_fwd(&mut enc, ffn_h.view(), ffn_act.view(), t_len * D_FFN)?;
                self.ops.gemm_nt(
                    &mut enc,
                    ffn_act.view(),
                    layer.fc2.w.view(),
                    layer.fc2.b.view(),
                    ffn_out.view(),
                    t_len,
                    D_FFN,
                    D_MODEL,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.axpby(
                    &mut enc,
                    x_buf.view(),
                    ffn_out.view(),
                    res_buf.view(),
                    t_len * D_MODEL,
                    1.0,
                    1.0,
                )?;
                self.ops.layernorm_fwd(
                    &mut enc,
                    res_buf.view(),
                    layer.final_ln.w.view(),
                    layer.final_ln.b.view(),
                    x_buf.view(),
                    ln_mean.view(),
                    ln_rstd.view(),
                    t_len,
                    D_MODEL,
                    1e-5,
                )?;
            }
            enc.commit_and_wait()?;
        }

        // 5. Concat [wav2vec_out (768), domain_emb (128), judge_emb (128)] -> [t_len, 1024]
        let enc_out: Vec<f32> = x_buf.to_vec()?;
        let mut cat = Vec::with_capacity(t_len * LSTM_IN);
        for t in 0..t_len {
            cat.extend_from_slice(&enc_out[t * D_MODEL..(t + 1) * D_MODEL]);
            cat.extend_from_slice(&self.domain_emb);
            cat.extend_from_slice(&self.judge_emb);
        }
        let cat_buf = self.dev.buffer_from_slice(&cat)?;
        let gates_fwd_buf = alloc_f32(self.dev.as_ref(), t_len * 4 * LSTM_H, true)?;
        let gates_rev_buf = alloc_f32(self.dev.as_ref(), t_len * 4 * LSTM_H, true)?;
        let zero_2048 = self.dev.buffer_from_slice(&vec![0.0f32; 4 * LSTM_H])?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.gemm_nt(
                &mut enc,
                cat_buf.view(),
                self.lstm_w_ih_fwd.view(),
                zero_2048.view(),
                gates_fwd_buf.view(),
                t_len,
                LSTM_IN,
                4 * LSTM_H,
                false,
                1.0,
                0.0,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                cat_buf.view(),
                self.lstm_w_ih_rev.view(),
                zero_2048.view(),
                gates_rev_buf.view(),
                t_len,
                LSTM_IN,
                4 * LSTM_H,
                false,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let gf: Vec<f32> = gates_fwd_buf.to_vec()?;
        let gr: Vec<f32> = gates_rev_buf.to_vec()?;
        let h_fwd = run_lstm_dir(&gf, &self.lstm_w_hh_fwd, &self.lstm_b_fwd, t_len, false);
        let h_rev = run_lstm_dir(&gr, &self.lstm_w_hh_rev, &self.lstm_b_rev, t_len, true);

        let mut bi_out = Vec::with_capacity(t_len * LSTM_IN);
        for t in 0..t_len {
            bi_out.extend_from_slice(&h_fwd[t * LSTM_H..(t + 1) * LSTM_H]);
            bi_out.extend_from_slice(&h_rev[t * LSTM_H..(t + 1) * LSTM_H]);
        }

        // 6. Projection: Linear(1024 -> 2048) -> ReLU -> Linear(2048 -> 1) -> mean * 2 + 3
        let bi_buf = self.dev.buffer_from_slice(&bi_out)?;
        let p0_buf = alloc_f32(self.dev.as_ref(), t_len * PROJ_H, false)?;
        let p0_relu = alloc_f32(self.dev.as_ref(), t_len * PROJ_H, false)?;
        let score_buf = alloc_f32(self.dev.as_ref(), t_len, true)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.gemm_nt(
                &mut enc,
                bi_buf.view(),
                self.proj0.w.view(),
                self.proj0.b.view(),
                p0_buf.view(),
                t_len,
                LSTM_IN,
                PROJ_H,
                true,
                1.0,
                0.0,
            )?;
            // ReLU = leaky_relu with slope 0.0
            self.ops.leaky_relu_fwd(
                &mut enc,
                p0_buf.view(),
                p0_relu.view(),
                t_len * PROJ_H,
                0.0,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                p0_relu.view(),
                self.proj2.w.view(),
                self.proj2.b.view(),
                score_buf.view(),
                t_len,
                PROJ_H,
                1,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let scores: Vec<f32> = score_buf.to_vec()?;
        let mean_s = scores.iter().map(|&v| v as f64).sum::<f64>() / scores.len() as f64;
        Ok((mean_s * 2.0 + 3.0) as f32)
    }
}

#[inline]
fn exact_gelu(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max err 1.5e-7)
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * (-az * az).exp();
    0.5 * x * (1.0 + sign * y)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn run_lstm_dir(
    x_gates: &[f32],
    w_hh: &[f32],
    bias: &[f32],
    t_len: usize,
    reverse: bool,
) -> Vec<f32> {
    let g_dim = 4 * LSTM_H;
    let mut out = vec![0.0f32; t_len * LSTM_H];
    let mut h = vec![0.0f32; LSTM_H];
    let mut c = vec![0.0f32; LSTM_H];
    let mut g = vec![0.0f32; g_dim];

    for step in 0..t_len {
        let t = if reverse { t_len - 1 - step } else { step };
        let xg = &x_gates[t * g_dim..(t + 1) * g_dim];
        // g = xg + bias + W_hh @ h
        for r in 0..g_dim {
            let row = &w_hh[r * LSTM_H..(r + 1) * LSTM_H];
            let mut acc = xg[r] + bias[r];
            for j in 0..LSTM_H {
                acc += row[j] * h[j];
            }
            g[r] = acc;
        }
        // PyTorch LSTM gate order: i, f, g, o
        for j in 0..LSTM_H {
            let ig = sigmoid(g[j]);
            let fg = sigmoid(g[LSTM_H + j]);
            let gg = g[2 * LSTM_H + j].tanh();
            let og = sigmoid(g[3 * LSTM_H + j]);
            let nc = fg * c[j] + ig * gg;
            let nh = og * nc.tanh();
            c[j] = nc;
            h[j] = nh;
        }
        out[t * LSTM_H..(t + 1) * LSTM_H].copy_from_slice(&h);
    }
    out
}

/// Convenience helper loading `Utmos22` on the default GPU (`Metal` on macOS, `CUDA` when enabled).
///
/// # Errors
/// Propagates device initialization and weight loading errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn load_utmos22_default(
    safetensors_path: &Path,
) -> Result<Utmos22<crate::DefaultAudioBackend>> {
    let dev = crate::default_audio_device()?;
    Utmos22::load(dev, safetensors_path)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::verify::{load_wav_mono, resample_to_16k};

    #[test]
    fn utmos22_golden_parity_anchors() {
        let home = std::env::var("HOME").unwrap_or_default();
        let weights =
            std::path::PathBuf::from(&home).join(".cache/tensa/models/utmos22_strong.safetensors");
        if !weights.exists() {
            return;
        }
        let model = load_utmos22_default(&weights).expect("load utmos22_strong");
        let anchors = [
            (
                format!("{home}/chotu-tts-tyr/kokoro_v11zh/base_zm010/01_cpu_en_zh.wav"),
                3.904_406_f32,
            ),
            (
                format!("{home}/chotu-tts-tyr/kokoro_v11zh/run2_gan/samples_best/01_cpu_en_zh.wav"),
                2.854_259_f32,
            ),
            (
                format!("{home}/chotu-tts-tyr/voc_tensa/val_voc_oracle_s1500.wav"),
                1.268_191_f32,
            ),
        ];
        for (path, expected) in anchors {
            let p = Path::new(&path);
            if !p.exists() {
                continue;
            }
            let (wav, sr) = load_wav_mono(p).expect("load wav");
            let wav16 = resample_to_16k(&wav, sr).expect("resample 16k");
            let got = model.score_16k(&wav16).expect("utmos22 score");
            let diff = (got - expected).abs();
            eprintln!(
                "UTMOS22 anchor {}: got={got:.6} expected={expected:.6} diff={diff:.6}",
                p.display()
            );
            assert!(
                diff < 0.03,
                "UTMOS22 parity drift on {}: got={got:.6}, expected={expected:.6}, diff={diff:.6}",
                p.display()
            );
        }
    }
}
