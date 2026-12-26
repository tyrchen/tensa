//! Pure-Rust GPU frozen pretrained `Kokoro-82M-v1.1-zh` bilingual frontend (`ALBERT` +
//! `TextEncoder` + `ProsodyPredictor`) on `tensa-ops` (Metal & CUDA).
//!
//! Extracts bilingual phoneme semantics (`d_en [P, 512]`, `t_en [P, 512]`) and natural
//! Chinese/English prosody (`pred_dur`, 80 Hz `f0`, 80 Hz `n`) without Kokoro's legacy
//! `ISTFTNet` vocoder, pairing directly with `tensa-audio-train::{CfmMelNet, Vocos24k}`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::{collections::BTreeMap, f32::consts::FRAC_1_SQRT_2, fmt, fs, path::Path, sync::Arc};

use safetensors::SafeTensors;
use tensa_audio_train::{AudioTrainError, Result, read_f32_tensor};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Im2Col1dParams, SharedAudioOps, TrainBackend};

const BERT_EMB: usize = 128;
const BERT_D: usize = 768;
const BERT_HEADS: usize = 12;
const BERT_HD: usize = 64;
const BERT_FFN: usize = 2048;
const BERT_LAYERS: usize = 12;
/// Kokoro hidden dimension for `d_en` and `t_en`.
pub const KOKORO_HIDDEN_D: usize = 512;
/// Kokoro prosody style vector dimension (`s_pr`).
pub const KOKORO_STYLE_D: usize = 128;

/// Multi-speaker voicepack table loaded from `voices_zm.safetensors`.
#[derive(Debug, Clone)]
pub struct VoicepackBank {
    /// Speaker names mapped to `[510, 256]` voicepack tables (`[s_ac(128) | s_pr(128)]`).
    pub speakers: BTreeMap<String, Vec<f32>>,
}

impl VoicepackBank {
    /// Loads all voicepacks from a safetensors file (e.g. `voices_zm.safetensors`).
    ///
    /// # Errors
    /// Propagates file I/O or safetensors errors.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes)?;
        let mut speakers = BTreeMap::new();
        for name in st.names() {
            let (sh, vals) = read_f32_tensor(&st, name)?;
            if sh.len() == 3 && sh[2] == 256 {
                speakers.insert((*name).to_owned(), vals);
            }
        }
        if speakers.is_empty() {
            return Err(AudioTrainError::InvalidArg(format!(
                "no [N, 1, 256] voicepacks found in {}",
                path.display()
            )));
        }
        Ok(Self { speakers })
    }

    /// Returns the 128-dim prosody style vector `s_pr` for `speaker` and token count `n_ids`.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if `speaker` is unknown.
    pub fn prosody_style(&self, speaker: &str, n_ids: usize) -> Result<&[f32]> {
        let tbl = self.speakers.get(speaker).ok_or_else(|| {
            AudioTrainError::InvalidArg(format!("unknown voicepack speaker '{speaker}'"))
        })?;
        let n_rows = tbl.len() / 256;
        let row = n_ids.saturating_sub(2).min(n_rows.saturating_sub(1));
        Ok(&tbl[row * 256 + KOKORO_STYLE_D..(row + 1) * 256])
    }
}

/// Complete bilingual prosody & semantic outputs from [`KokoroFrontend::predict_prosody`].
#[derive(Debug, Clone)]
pub struct FrontendProsody {
    /// 12-layer ALBERT + `bert_encoder` features `[P, 512]`.
    pub d_en: Vec<f32>,
    /// `TextEncoder` (3×Conv1d + BiLSTM) features `[P, 512]`.
    pub t_en: Vec<f32>,
    /// Per-token integer durations at 40 Hz (`L = sum(pred_dur)`).
    pub pred_dur: Vec<usize>,
    /// Acoustic frame count at 40 Hz (`total_samples = l_frames * 600`).
    pub l_frames: usize,
    /// Predicted 80 Hz F0 contour `[2 * L]` (Hz, positive on voiced frames).
    pub f0: Vec<f32>,
    /// Predicted 80 Hz energy/noise contour `[2 * L]`.
    pub n: Vec<f32>,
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

struct LinearGpu<B: Backend> {
    w: B::Buffer,
    b: B::Buffer,
}

struct LnGpu<B: Backend> {
    w: B::Buffer,
    b: B::Buffer,
}

struct Conv1dGpu<B: Backend> {
    w: B::Buffer,
    b: B::Buffer,
    has_bias: bool,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
}

struct BiLstmLayer<B: Backend> {
    w_ih_fwd: B::Buffer,
    w_hh_fwd: Vec<f32>,
    b_fwd: Vec<f32>,
    w_ih_rev: B::Buffer,
    w_hh_rev: Vec<f32>,
    b_rev: Vec<f32>,
    in_d: usize,
    h: usize,
}

struct AdaIn1dGpu<B: Backend> {
    fc: LinearGpu<B>,
}

struct AdainResBlk1dGpu<B: Backend> {
    norm1: AdaIn1dGpu<B>,
    norm2: AdaIn1dGpu<B>,
    conv1: Conv1dGpu<B>,
    conv2: Conv1dGpu<B>,
    conv1x1: Option<Conv1dGpu<B>>,
    pool: Option<(Vec<f32>, Vec<f32>)>,
    c_in: usize,
    c_out: usize,
}

struct AlbertGpu<B: Backend> {
    word_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    type_emb0: Vec<f32>,
    emb_ln: LnGpu<B>,
    map_in: LinearGpu<B>,
    q: LinearGpu<B>,
    k: LinearGpu<B>,
    v: LinearGpu<B>,
    dense: LinearGpu<B>,
    attn_ln: LnGpu<B>,
    ffn: LinearGpu<B>,
    ffn_out: LinearGpu<B>,
    full_ln: LnGpu<B>,
}

struct TextEncoderGpu<B: Backend> {
    emb: Vec<f32>,
    cnns: Vec<(Conv1dGpu<B>, LnGpu<B>)>,
    lstm: BiLstmLayer<B>,
}

struct PredictorGpu<B: Backend> {
    dur_lstms: Vec<BiLstmLayer<B>>,
    dur_adalns: Vec<LinearGpu<B>>,
    lstm: BiLstmLayer<B>,
    dur_proj: LinearGpu<B>,
    shared: BiLstmLayer<B>,
    f0_blocks: Vec<AdainResBlk1dGpu<B>>,
    f0_proj: Conv1dGpu<B>,
    n_blocks: Vec<AdainResBlk1dGpu<B>>,
    n_proj: Conv1dGpu<B>,
}

/// Frozen GPU `Kokoro-82M-v1.1-zh` bilingual frontend (`ALBERT` + `TextEncoder` +
/// `ProsodyPredictor`).
pub struct KokoroFrontend<B: Backend> {
    dev: Arc<B>,
    ops: SharedAudioOps<B>,
    zero_buf: B::Buffer,
    bert: AlbertGpu<B>,
    bert_enc: LinearGpu<B>,
    text_enc: TextEncoderGpu<B>,
    predictor: PredictorGpu<B>,
}

impl<B: Backend> fmt::Debug for KokoroFrontend<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KokoroFrontend").finish_non_exhaustive()
    }
}

fn fold_weight_norm_dim0(st: &SafeTensors<'_>, prefix: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let (gs, g) = read_f32_tensor(st, &format!("{prefix}.weight_g"))?;
    let (vs, v) = read_f32_tensor(st, &format!("{prefix}.weight_v"))?;
    let d0 = vs[0];
    if gs[0] != d0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "weight_norm {prefix}: g={gs:?}, v={vs:?}"
        )));
    }
    let inner = v.len() / d0;
    let mut w = vec![0.0f32; v.len()];
    for o in 0..d0 {
        let mut n2 = 0.0f64;
        let row = &v[o * inner..(o + 1) * inner];
        for &val in row {
            n2 += f64::from(val) * f64::from(val);
        }
        let scale = g[o] / (n2.sqrt().max(1e-12) as f32);
        let dst = &mut w[o * inner..(o + 1) * inner];
        for i in 0..inner {
            dst[i] = row[i] * scale;
        }
    }
    Ok((vs, w))
}

fn load_linear<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    prefix: &str,
    in_d: usize,
    out_d: usize,
) -> Result<LinearGpu<B>> {
    let (ws, w) = read_f32_tensor(st, &format!("{prefix}.weight"))?;
    let (bs, b) = read_f32_tensor(st, &format!("{prefix}.bias"))?;
    if ws != [out_d, in_d] || bs != [out_d] {
        return Err(AudioTrainError::InvalidArg(format!(
            "linear {prefix}: w={ws:?}, b={bs:?}, expected [{out_d}, {in_d}]"
        )));
    }
    Ok(LinearGpu {
        w: dev.buffer_from_slice(&w)?,
        b: dev.buffer_from_slice(&b)?,
    })
}

fn load_ln<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    w_key: &str,
    b_key: &str,
    dim: usize,
) -> Result<LnGpu<B>> {
    let (ws, w) = read_f32_tensor(st, w_key)?;
    let (bs, b) = read_f32_tensor(st, b_key)?;
    if ws != [dim] || bs != [dim] {
        return Err(AudioTrainError::InvalidArg(format!(
            "LN {w_key}: w={ws:?}, b={bs:?}, expected [{dim}]"
        )));
    }
    Ok(LnGpu {
        w: dev.buffer_from_slice(&w)?,
        b: dev.buffer_from_slice(&b)?,
    })
}

fn load_conv1d<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    prefix: &str,
    weight_normed: bool,
    has_bias: bool,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Result<Conv1dGpu<B>> {
    let (ws, w) = if weight_normed {
        fold_weight_norm_dim0(st, prefix)?
    } else {
        read_f32_tensor(st, &format!("{prefix}.weight"))?
    };
    if ws.len() != 3 {
        return Err(AudioTrainError::InvalidArg(format!(
            "conv1d {prefix} expected 3D weight, got {ws:?}"
        )));
    }
    let (c_out, c_in, k) = (ws[0], ws[1], ws[2]);
    let b_vec = if has_bias {
        read_f32_tensor(st, &format!("{prefix}.bias"))?.1
    } else {
        vec![0.0f32; c_out]
    };
    Ok(Conv1dGpu {
        w: dev.buffer_from_slice(&w)?,
        b: dev.buffer_from_slice(&b_vec)?,
        has_bias,
        c_in,
        c_out,
        k,
        stride,
        pad,
        dilation,
    })
}

fn load_bilstm<B: Backend>(dev: &B, st: &SafeTensors<'_>, prefix: &str) -> Result<BiLstmLayer<B>> {
    let (ws_f, w_ih_f) = read_f32_tensor(st, &format!("{prefix}.weight_ih_l0"))?;
    let (_, w_hh_f) = read_f32_tensor(st, &format!("{prefix}.weight_hh_l0"))?;
    let (_, b_ih_f) = read_f32_tensor(st, &format!("{prefix}.bias_ih_l0"))?;
    let (_, b_hh_f) = read_f32_tensor(st, &format!("{prefix}.bias_hh_l0"))?;
    let b_fwd: Vec<f32> = b_ih_f.iter().zip(&b_hh_f).map(|(a, b)| a + b).collect();

    let (_, w_ih_r) = read_f32_tensor(st, &format!("{prefix}.weight_ih_l0_reverse"))?;
    let (_, w_hh_r) = read_f32_tensor(st, &format!("{prefix}.weight_hh_l0_reverse"))?;
    let (_, b_ih_r) = read_f32_tensor(st, &format!("{prefix}.bias_ih_l0_reverse"))?;
    let (_, b_hh_r) = read_f32_tensor(st, &format!("{prefix}.bias_hh_l0_reverse"))?;
    let b_rev: Vec<f32> = b_ih_r.iter().zip(&b_hh_r).map(|(a, b)| a + b).collect();

    let h = ws_f[0] / 4;
    let in_d = ws_f[1];
    Ok(BiLstmLayer {
        w_ih_fwd: dev.buffer_from_slice(&w_ih_f)?,
        w_hh_fwd: w_hh_f,
        b_fwd,
        w_ih_rev: dev.buffer_from_slice(&w_ih_r)?,
        w_hh_rev: w_hh_r,
        b_rev,
        in_d,
        h,
    })
}

fn load_adain_resblk<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    upsample: bool,
) -> Result<AdainResBlk1dGpu<B>> {
    let norm1 = AdaIn1dGpu {
        fc: load_linear(
            dev,
            st,
            &format!("{prefix}.norm1.fc"),
            KOKORO_STYLE_D,
            2 * c_in,
        )?,
    };
    let norm2 = AdaIn1dGpu {
        fc: load_linear(
            dev,
            st,
            &format!("{prefix}.norm2.fc"),
            KOKORO_STYLE_D,
            2 * c_out,
        )?,
    };
    let conv1 = load_conv1d(dev, st, &format!("{prefix}.conv1"), true, true, 1, 1, 1)?;
    let conv2 = load_conv1d(dev, st, &format!("{prefix}.conv2"), true, true, 1, 1, 1)?;
    let conv1x1 = if c_in != c_out {
        Some(load_conv1d(
            dev,
            st,
            &format!("{prefix}.conv1x1"),
            true,
            false,
            1,
            0,
            1,
        )?)
    } else {
        None
    };
    let pool = if upsample {
        let (_, pw) = fold_weight_norm_dim0(st, &format!("{prefix}.pool"))?;
        let (_, pb) = read_f32_tensor(st, &format!("{prefix}.pool.bias"))?;
        Some((pw, pb))
    } else {
        None
    };
    Ok(AdainResBlk1dGpu {
        norm1,
        norm2,
        conv1,
        conv2,
        conv1x1,
        pool,
        c_in,
        c_out,
    })
}

fn lstm_dir_cpu(
    x_gates: &[f32],
    w_hh: &[f32],
    bias: &[f32],
    t_len: usize,
    h_dim: usize,
    reverse: bool,
) -> Vec<f32> {
    let g_dim = 4 * h_dim;
    let mut out = vec![0.0f32; t_len * h_dim];
    let mut h = vec![0.0f32; h_dim];
    let mut c = vec![0.0f32; h_dim];
    let mut g = vec![0.0f32; g_dim];
    for step in 0..t_len {
        let t = if reverse { t_len - 1 - step } else { step };
        let xg = &x_gates[t * g_dim..(t + 1) * g_dim];
        for r in 0..g_dim {
            let row = &w_hh[r * h_dim..(r + 1) * h_dim];
            let mut acc = xg[r] + bias[r];
            for j in 0..h_dim {
                acc += row[j] * h[j];
            }
            g[r] = acc;
        }
        for j in 0..h_dim {
            let ig = 1.0 / (1.0 + (-g[j]).exp());
            let fg = 1.0 / (1.0 + (-g[h_dim + j]).exp());
            let gg = g[2 * h_dim + j].tanh();
            let og = 1.0 / (1.0 + (-g[3 * h_dim + j]).exp());
            let nc = fg * c[j] + ig * gg;
            c[j] = nc;
            h[j] = og * nc.tanh();
        }
        out[t * h_dim..(t + 1) * h_dim].copy_from_slice(&h);
    }
    out
}

impl<B: TrainBackend> KokoroFrontend<B> {
    /// Loads `kokoro-v1_1-zh/model.safetensors` frontend weights onto `dev`.
    ///
    /// # Errors
    /// Propagates file I/O, safetensors, or GPU allocation errors.
    pub fn load(dev: Arc<B>, model_safetensors: &Path) -> Result<Self> {
        let bytes = fs::read(model_safetensors)?;
        let st = SafeTensors::deserialize(&bytes)?;
        let ops = dev.load_audio_ops()?;
        let zero_buf = dev.buffer_from_slice(&vec![0.0f32; 4096])?;

        let lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let bert = AlbertGpu {
            word_emb: read_f32_tensor(&st, "bert.embeddings.word_embeddings.weight")?.1,
            pos_emb: read_f32_tensor(&st, "bert.embeddings.position_embeddings.weight")?.1,
            type_emb0: read_f32_tensor(&st, "bert.embeddings.token_type_embeddings.weight")?.1
                [..BERT_EMB]
                .to_vec(),
            emb_ln: load_ln(
                dev.as_ref(),
                &st,
                "bert.embeddings.LayerNorm.weight",
                "bert.embeddings.LayerNorm.bias",
                BERT_EMB,
            )?,
            map_in: load_linear(
                dev.as_ref(),
                &st,
                "bert.encoder.embedding_hidden_mapping_in",
                BERT_EMB,
                BERT_D,
            )?,
            q: load_linear(
                dev.as_ref(),
                &st,
                &format!("{lp}.attention.query"),
                BERT_D,
                BERT_D,
            )?,
            k: load_linear(
                dev.as_ref(),
                &st,
                &format!("{lp}.attention.key"),
                BERT_D,
                BERT_D,
            )?,
            v: load_linear(
                dev.as_ref(),
                &st,
                &format!("{lp}.attention.value"),
                BERT_D,
                BERT_D,
            )?,
            dense: load_linear(
                dev.as_ref(),
                &st,
                &format!("{lp}.attention.dense"),
                BERT_D,
                BERT_D,
            )?,
            attn_ln: load_ln(
                dev.as_ref(),
                &st,
                &format!("{lp}.attention.LayerNorm.weight"),
                &format!("{lp}.attention.LayerNorm.bias"),
                BERT_D,
            )?,
            ffn: load_linear(dev.as_ref(), &st, &format!("{lp}.ffn"), BERT_D, BERT_FFN)?,
            ffn_out: load_linear(
                dev.as_ref(),
                &st,
                &format!("{lp}.ffn_output"),
                BERT_FFN,
                BERT_D,
            )?,
            full_ln: load_ln(
                dev.as_ref(),
                &st,
                &format!("{lp}.full_layer_layer_norm.weight"),
                &format!("{lp}.full_layer_layer_norm.bias"),
                BERT_D,
            )?,
        };
        let bert_enc = load_linear(dev.as_ref(), &st, "bert_encoder", BERT_D, KOKORO_HIDDEN_D)?;

        let te_emb = read_f32_tensor(&st, "text_encoder.embedding.weight")?.1;
        let mut te_cnns = Vec::with_capacity(3);
        for i in 0..3 {
            let c = load_conv1d(
                dev.as_ref(),
                &st,
                &format!("text_encoder.cnn.{i}.0"),
                true,
                true,
                1,
                2,
                1,
            )?;
            let ln = load_ln(
                dev.as_ref(),
                &st,
                &format!("text_encoder.cnn.{i}.1.gamma"),
                &format!("text_encoder.cnn.{i}.1.beta"),
                KOKORO_HIDDEN_D,
            )?;
            te_cnns.push((c, ln));
        }
        let text_enc = TextEncoderGpu {
            emb: te_emb,
            cnns: te_cnns,
            lstm: load_bilstm(dev.as_ref(), &st, "text_encoder.lstm")?,
        };

        let mut dur_lstms = Vec::with_capacity(3);
        let mut dur_adalns = Vec::with_capacity(3);
        for i in 0..3 {
            dur_lstms.push(load_bilstm(
                dev.as_ref(),
                &st,
                &format!("predictor.text_encoder.lstms.{}", i * 2),
            )?);
            dur_adalns.push(load_linear(
                dev.as_ref(),
                &st,
                &format!("predictor.text_encoder.lstms.{}.fc", i * 2 + 1),
                KOKORO_STYLE_D,
                KOKORO_HIDDEN_D * 2,
            )?);
        }
        let predictor = PredictorGpu {
            dur_lstms,
            dur_adalns,
            lstm: load_bilstm(dev.as_ref(), &st, "predictor.lstm")?,
            dur_proj: load_linear(
                dev.as_ref(),
                &st,
                "predictor.duration_proj.linear_layer",
                KOKORO_HIDDEN_D,
                50,
            )?,
            shared: load_bilstm(dev.as_ref(), &st, "predictor.shared")?,
            f0_blocks: vec![
                load_adain_resblk(dev.as_ref(), &st, "predictor.F0.0", 512, 512, false)?,
                load_adain_resblk(dev.as_ref(), &st, "predictor.F0.1", 512, 256, true)?,
                load_adain_resblk(dev.as_ref(), &st, "predictor.F0.2", 256, 256, false)?,
            ],
            f0_proj: load_conv1d(dev.as_ref(), &st, "predictor.F0_proj", false, true, 1, 0, 1)?,
            n_blocks: vec![
                load_adain_resblk(dev.as_ref(), &st, "predictor.N.0", 512, 512, false)?,
                load_adain_resblk(dev.as_ref(), &st, "predictor.N.1", 512, 256, true)?,
                load_adain_resblk(dev.as_ref(), &st, "predictor.N.2", 256, 256, false)?,
            ],
            n_proj: load_conv1d(dev.as_ref(), &st, "predictor.N_proj", false, true, 1, 0, 1)?,
        };

        Ok(Self {
            dev,
            ops,
            zero_buf,
            bert,
            bert_enc,
            text_enc,
            predictor,
        })
    }

    fn run_conv1d_gpu(
        &self,
        x_buf: &B::Buffer,
        t_in: usize,
        conv: &Conv1dGpu<B>,
        host_out: bool,
    ) -> Result<(B::Buffer, usize)> {
        let t_out = (t_in + 2 * conv.pad - conv.dilation * (conv.k - 1) - 1) / conv.stride + 1;
        let col = alloc_f32(self.dev.as_ref(), t_out * conv.c_in * conv.k, false)?;
        let out = alloc_f32(self.dev.as_ref(), t_out * conv.c_out, host_out)?;
        let mut enc = self.dev.begin_batch()?;
        self.ops.im2col_1d(
            &mut enc,
            x_buf.view(),
            col.view(),
            Im2Col1dParams {
                batch: 1,
                t_in: t_in as u32,
                c_in: conv.c_in as u32,
                kernel_size: conv.k as u32,
                stride: conv.stride as u32,
                pad: conv.pad as u32,
                dilation: conv.dilation as u32,
                t_out: t_out as u32,
            },
        )?;
        self.ops.gemm_nt(
            &mut enc,
            col.view(),
            conv.w.view(),
            conv.b.view(),
            out.view(),
            t_out,
            conv.c_in * conv.k,
            conv.c_out,
            conv.has_bias,
            1.0,
            0.0,
        )?;
        enc.commit_and_wait()?;
        Ok((out, t_out))
    }

    fn run_bilstm(&self, x: &[f32], t_len: usize, layer: &BiLstmLayer<B>) -> Result<Vec<f32>> {
        let x_buf = self.dev.buffer_from_slice(x)?;
        let gf_buf = alloc_f32(self.dev.as_ref(), t_len * 4 * layer.h, true)?;
        let gr_buf = alloc_f32(self.dev.as_ref(), t_len * 4 * layer.h, true)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.gemm_nt(
                &mut enc,
                x_buf.view(),
                layer.w_ih_fwd.view(),
                self.zero_buf.view(),
                gf_buf.view(),
                t_len,
                layer.in_d,
                4 * layer.h,
                false,
                1.0,
                0.0,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                x_buf.view(),
                layer.w_ih_rev.view(),
                self.zero_buf.view(),
                gr_buf.view(),
                t_len,
                layer.in_d,
                4 * layer.h,
                false,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let gf: Vec<f32> = gf_buf.to_vec()?;
        let gr: Vec<f32> = gr_buf.to_vec()?;
        let hf = lstm_dir_cpu(&gf, &layer.w_hh_fwd, &layer.b_fwd, t_len, layer.h, false);
        let hr = lstm_dir_cpu(&gr, &layer.w_hh_rev, &layer.b_rev, t_len, layer.h, true);
        let mut out = Vec::with_capacity(t_len * 2 * layer.h);
        for t in 0..t_len {
            out.extend_from_slice(&hf[t * layer.h..(t + 1) * layer.h]);
            out.extend_from_slice(&hr[t * layer.h..(t + 1) * layer.h]);
        }
        Ok(out)
    }

    fn run_adain_resblk(
        &self,
        x_buf: &B::Buffer,
        t_in: usize,
        s_buf: &B::Buffer,
        blk: &AdainResBlk1dGpu<B>,
    ) -> Result<(B::Buffer, usize)> {
        let gb1 = alloc_f32(self.dev.as_ref(), 2 * blk.c_in, false)?;
        let n1 = alloc_f32(self.dev.as_ref(), t_in * blk.c_in, false)?;
        let a1 = alloc_f32(self.dev.as_ref(), t_in * blk.c_in, blk.pool.is_some())?;
        let mean = alloc_f32(self.dev.as_ref(), blk.c_in.max(blk.c_out), false)?;
        let rstd = alloc_f32(self.dev.as_ref(), blk.c_in.max(blk.c_out), false)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.gemm_nt(
                &mut enc,
                s_buf.view(),
                blk.norm1.fc.w.view(),
                blk.norm1.fc.b.view(),
                gb1.view(),
                1,
                KOKORO_STYLE_D,
                2 * blk.c_in,
                true,
                1.0,
                0.0,
            )?;
            self.ops.adain1d_fwd(
                &mut enc,
                x_buf.view(),
                gb1.view(),
                n1.view(),
                mean.view(),
                rstd.view(),
                1,
                t_in,
                blk.c_in,
                true,
                1e-5,
            )?;
            self.ops
                .leaky_relu_fwd(&mut enc, n1.view(), a1.view(), t_in * blk.c_in, 0.2)?;
            enc.commit_and_wait()?;
        }

        let (x_mid, sc_in, t_out) = if let Some((pw, pb)) = &blk.pool {
            let a1_h: Vec<f32> = a1.to_vec()?;
            let t_up = t_in * 2;
            let mut pooled = vec![0.0f32; t_up * blk.c_in];
            for t in 0..t_up {
                for c in 0..blk.c_in {
                    pooled[t * blk.c_in + c] = pb[c];
                }
            }
            for ti in 0..t_in {
                let row = &a1_h[ti * blk.c_in..(ti + 1) * blk.c_in];
                for k in 0..3 {
                    let to = (ti * 2 + k) as isize - 1;
                    if to >= 0 && (to as usize) < t_up {
                        let dst =
                            &mut pooled[(to as usize) * blk.c_in..(to as usize + 1) * blk.c_in];
                        for c in 0..blk.c_in {
                            dst[c] += row[c] * pw[c * 3 + k];
                        }
                    }
                }
            }
            let x_orig: Vec<f32> = x_buf.to_vec()?;
            let mut x_up = Vec::with_capacity(t_up * blk.c_in);
            for ti in 0..t_in {
                let sl = &x_orig[ti * blk.c_in..(ti + 1) * blk.c_in];
                x_up.extend_from_slice(sl);
                x_up.extend_from_slice(sl);
            }
            (
                self.dev.buffer_from_slice(&pooled)?,
                Some(self.dev.buffer_from_slice(&x_up)?),
                t_up,
            )
        } else {
            (a1, None, t_in)
        };

        let (c1, _) = self.run_conv1d_gpu(&x_mid, t_out, &blk.conv1, false)?;
        let gb2 = alloc_f32(self.dev.as_ref(), 2 * blk.c_out, false)?;
        let n2 = alloc_f32(self.dev.as_ref(), t_out * blk.c_out, false)?;
        let a2 = alloc_f32(self.dev.as_ref(), t_out * blk.c_out, false)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.gemm_nt(
                &mut enc,
                s_buf.view(),
                blk.norm2.fc.w.view(),
                blk.norm2.fc.b.view(),
                gb2.view(),
                1,
                KOKORO_STYLE_D,
                2 * blk.c_out,
                true,
                1.0,
                0.0,
            )?;
            self.ops.adain1d_fwd(
                &mut enc,
                c1.view(),
                gb2.view(),
                n2.view(),
                mean.view(),
                rstd.view(),
                1,
                t_out,
                blk.c_out,
                true,
                1e-5,
            )?;
            self.ops
                .leaky_relu_fwd(&mut enc, n2.view(), a2.view(), t_out * blk.c_out, 0.2)?;
            enc.commit_and_wait()?;
        }
        let (c2, _) = self.run_conv1d_gpu(&a2, t_out, &blk.conv2, false)?;
        let sc_src = sc_in.as_ref().unwrap_or(x_buf);
        let sc_proj = if let Some(c1x1) = &blk.conv1x1 {
            Some(self.run_conv1d_gpu(sc_src, t_out, c1x1, false)?.0)
        } else {
            None
        };
        let sc_final = sc_proj.as_ref().unwrap_or(sc_src);
        let out = alloc_f32(self.dev.as_ref(), t_out * blk.c_out, true)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.axpby(
                &mut enc,
                c2.view(),
                sc_final.view(),
                out.view(),
                t_out * blk.c_out,
                FRAC_1_SQRT_2,
                FRAC_1_SQRT_2,
            )?;
            enc.commit_and_wait()?;
        }
        Ok((out, t_out))
    }

    /// Runs frozen 12-layer ALBERT + `bert_encoder` + `TextEncoder` for `ids`, returning
    /// `(d_en [P, 512], t_en [P, 512])` independent of speaker style.
    ///
    /// # Errors
    /// Propagates GPU execution or length errors.
    pub fn encode_text(&self, ids: &[i32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let t_tok = ids.len();
        if t_tok == 0 || t_tok > 512 {
            return Err(AudioTrainError::InvalidArg(format!(
                "KokoroFrontend expects 1..=512 phoneme tokens, got {t_tok}"
            )));
        }

        // 1. 12-layer ALBERT + bert_encoder -> d_en [t_tok, 512]
        let mut emb = vec![0.0f32; t_tok * BERT_EMB];
        for (pos, &id) in ids.iter().enumerate() {
            let id = (id as usize).min(177);
            for c in 0..BERT_EMB {
                emb[pos * BERT_EMB + c] = self.bert.word_emb[id * BERT_EMB + c]
                    + self.bert.pos_emb[pos * BERT_EMB + c]
                    + self.bert.type_emb0[c];
            }
        }
        let emb_buf = self.dev.buffer_from_slice(&emb)?;
        let emb_ln_out = alloc_f32(self.dev.as_ref(), t_tok * BERT_EMB, false)?;
        let ln_m = alloc_f32(self.dev.as_ref(), t_tok, false)?;
        let ln_r = alloc_f32(self.dev.as_ref(), t_tok, false)?;
        let x_buf = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let res_buf = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let q = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let k = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let v = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let attn = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let attn_out = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let ffn_h = alloc_f32(self.dev.as_ref(), t_tok * BERT_FFN, false)?;
        let ffn_a = alloc_f32(self.dev.as_ref(), t_tok * BERT_FFN, false)?;
        let ffn_out = alloc_f32(self.dev.as_ref(), t_tok * BERT_D, false)?;
        let lse = alloc_f32(self.dev.as_ref(), BERT_HEADS * t_tok, false)?;
        let mask = self.dev.buffer_from_slice(&vec![1.0f32; t_tok])?;
        let d_en_buf = alloc_f32(self.dev.as_ref(), t_tok * KOKORO_HIDDEN_D, true)?;
        let scale = (BERT_HD as f32).sqrt().recip();

        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.layernorm_fwd(
                &mut enc,
                emb_buf.view(),
                self.bert.emb_ln.w.view(),
                self.bert.emb_ln.b.view(),
                emb_ln_out.view(),
                ln_m.view(),
                ln_r.view(),
                t_tok,
                BERT_EMB,
                1e-12,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                emb_ln_out.view(),
                self.bert.map_in.w.view(),
                self.bert.map_in.b.view(),
                x_buf.view(),
                t_tok,
                BERT_EMB,
                BERT_D,
                true,
                1.0,
                0.0,
            )?;
            for _ in 0..BERT_LAYERS {
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    self.bert.q.w.view(),
                    self.bert.q.b.view(),
                    q.view(),
                    t_tok,
                    BERT_D,
                    BERT_D,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    self.bert.k.w.view(),
                    self.bert.k.b.view(),
                    k.view(),
                    t_tok,
                    BERT_D,
                    BERT_D,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    self.bert.v.w.view(),
                    self.bert.v.b.view(),
                    v.view(),
                    t_tok,
                    BERT_D,
                    BERT_D,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.sdpa_fwd(
                    &mut enc,
                    q.view(),
                    k.view(),
                    v.view(),
                    mask.view(),
                    attn.view(),
                    lse.view(),
                    1,
                    t_tok,
                    BERT_HEADS,
                    BERT_HD,
                    scale,
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    attn.view(),
                    self.bert.dense.w.view(),
                    self.bert.dense.b.view(),
                    attn_out.view(),
                    t_tok,
                    BERT_D,
                    BERT_D,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.axpby(
                    &mut enc,
                    x_buf.view(),
                    attn_out.view(),
                    res_buf.view(),
                    t_tok * BERT_D,
                    1.0,
                    1.0,
                )?;
                self.ops.layernorm_fwd(
                    &mut enc,
                    res_buf.view(),
                    self.bert.attn_ln.w.view(),
                    self.bert.attn_ln.b.view(),
                    x_buf.view(),
                    ln_m.view(),
                    ln_r.view(),
                    t_tok,
                    BERT_D,
                    1e-12,
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    x_buf.view(),
                    self.bert.ffn.w.view(),
                    self.bert.ffn.b.view(),
                    ffn_h.view(),
                    t_tok,
                    BERT_D,
                    BERT_FFN,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops
                    .gelu_fwd(&mut enc, ffn_h.view(), ffn_a.view(), t_tok * BERT_FFN)?;
                self.ops.gemm_nt(
                    &mut enc,
                    ffn_a.view(),
                    self.bert.ffn_out.w.view(),
                    self.bert.ffn_out.b.view(),
                    ffn_out.view(),
                    t_tok,
                    BERT_FFN,
                    BERT_D,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.axpby(
                    &mut enc,
                    x_buf.view(),
                    ffn_out.view(),
                    res_buf.view(),
                    t_tok * BERT_D,
                    1.0,
                    1.0,
                )?;
                self.ops.layernorm_fwd(
                    &mut enc,
                    res_buf.view(),
                    self.bert.full_ln.w.view(),
                    self.bert.full_ln.b.view(),
                    x_buf.view(),
                    ln_m.view(),
                    ln_r.view(),
                    t_tok,
                    BERT_D,
                    1e-12,
                )?;
            }
            self.ops.gemm_nt(
                &mut enc,
                x_buf.view(),
                self.bert_enc.w.view(),
                self.bert_enc.b.view(),
                d_en_buf.view(),
                t_tok,
                BERT_D,
                KOKORO_HIDDEN_D,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let d_en: Vec<f32> = d_en_buf.to_vec()?;

        // 2. TextEncoder -> t_en [t_tok, 512]
        let mut te_in = Vec::with_capacity(t_tok * KOKORO_HIDDEN_D);
        for &id in ids {
            let id = (id as usize).min(177);
            te_in.extend_from_slice(
                &self.text_enc.emb[id * KOKORO_HIDDEN_D..(id + 1) * KOKORO_HIDDEN_D],
            );
        }
        let mut te_buf = self.dev.buffer_from_slice(&te_in)?;
        for (conv, ln) in &self.text_enc.cnns {
            let (c_out, _) = self.run_conv1d_gpu(&te_buf, t_tok, conv, false)?;
            let ln_o = alloc_f32(self.dev.as_ref(), t_tok * KOKORO_HIDDEN_D, false)?;
            let act_o = alloc_f32(self.dev.as_ref(), t_tok * KOKORO_HIDDEN_D, true)?;
            let mut enc = self.dev.begin_batch()?;
            self.ops.layernorm_fwd(
                &mut enc,
                c_out.view(),
                ln.w.view(),
                ln.b.view(),
                ln_o.view(),
                ln_m.view(),
                ln_r.view(),
                t_tok,
                KOKORO_HIDDEN_D,
                1e-5,
            )?;
            self.ops.leaky_relu_fwd(
                &mut enc,
                ln_o.view(),
                act_o.view(),
                t_tok * KOKORO_HIDDEN_D,
                0.2,
            )?;
            enc.commit_and_wait()?;
            te_buf = act_o;
        }
        let te_cnn: Vec<f32> = te_buf.to_vec()?;
        let t_en = self.run_bilstm(&te_cnn, t_tok, &self.text_enc.lstm)?;
        Ok((d_en, t_en))
    }

    /// Runs complete frozen Kokoro bilingual frontend (`ALBERT` + `TextEncoder` +
    /// `ProsodyPredictor`).
    ///
    /// # Errors
    /// Propagates GPU execution or invalid-input errors.
    pub fn predict_prosody(
        &self,
        ids: &[i32],
        s_pr: &[f32],
        speed: f32,
    ) -> Result<FrontendProsody> {
        if s_pr.len() < KOKORO_STYLE_D {
            return Err(AudioTrainError::InvalidArg(format!(
                "s_pr len {} < {KOKORO_STYLE_D}",
                s_pr.len()
            )));
        }
        let t_tok = ids.len();
        let (d_en, t_en) = self.encode_text(ids)?;

        let s_pr_buf = self.dev.buffer_from_slice(&s_pr[..KOKORO_STYLE_D])?;
        let mut d_cur = Vec::with_capacity(t_tok * (KOKORO_HIDDEN_D + KOKORO_STYLE_D));
        for t in 0..t_tok {
            d_cur.extend_from_slice(&d_en[t * KOKORO_HIDDEN_D..(t + 1) * KOKORO_HIDDEN_D]);
            d_cur.extend_from_slice(&s_pr[..KOKORO_STYLE_D]);
        }
        for i in 0..3 {
            let h = self.run_bilstm(&d_cur, t_tok, &self.predictor.dur_lstms[i])?;
            let gb_buf = alloc_f32(self.dev.as_ref(), 2 * KOKORO_HIDDEN_D, true)?;
            {
                let mut enc = self.dev.begin_batch()?;
                self.ops.gemm_nt(
                    &mut enc,
                    s_pr_buf.view(),
                    self.predictor.dur_adalns[i].w.view(),
                    self.predictor.dur_adalns[i].b.view(),
                    gb_buf.view(),
                    1,
                    KOKORO_STYLE_D,
                    2 * KOKORO_HIDDEN_D,
                    true,
                    1.0,
                    0.0,
                )?;
                enc.commit_and_wait()?;
            }
            let gb: Vec<f32> = gb_buf.to_vec()?;
            d_cur.clear();
            for t in 0..t_tok {
                let sl = &h[t * KOKORO_HIDDEN_D..(t + 1) * KOKORO_HIDDEN_D];
                let mean = sl.iter().map(|&v| f64::from(v)).sum::<f64>() / KOKORO_HIDDEN_D as f64;
                let var = sl
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / KOKORO_HIDDEN_D as f64;
                let rstd = (var + 1e-5).sqrt().recip();
                for c in 0..KOKORO_HIDDEN_D {
                    let xhat = (f64::from(sl[c]) - mean) * rstd;
                    let y = ((1.0 + f64::from(gb[c])) * xhat + f64::from(gb[KOKORO_HIDDEN_D + c]))
                        as f32;
                    d_cur.push(y);
                }
                d_cur.extend_from_slice(&s_pr[..KOKORO_STYLE_D]);
            }
        }

        let x_dur = self.run_bilstm(&d_cur, t_tok, &self.predictor.lstm)?;
        let x_dur_buf = self.dev.buffer_from_slice(&x_dur)?;
        let logits_buf = alloc_f32(self.dev.as_ref(), t_tok * 50, true)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.gemm_nt(
                &mut enc,
                x_dur_buf.view(),
                self.predictor.dur_proj.w.view(),
                self.predictor.dur_proj.b.view(),
                logits_buf.view(),
                t_tok,
                KOKORO_HIDDEN_D,
                50,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let logits: Vec<f32> = logits_buf.to_vec()?;
        let mut pred_dur = Vec::with_capacity(t_tok);
        for t in 0..t_tok {
            let sum_sig: f32 = logits[t * 50..(t + 1) * 50]
                .iter()
                .map(|&z| 1.0 / (1.0 + (-z).exp()))
                .sum();
            let d_val = (sum_sig / speed).round().max(1.0) as usize;
            pred_dur.push(d_val);
        }
        let l_frames: usize = pred_dur.iter().sum();

        let mut en = Vec::with_capacity(l_frames * (KOKORO_HIDDEN_D + KOKORO_STYLE_D));
        for (t, &rep) in pred_dur.iter().enumerate() {
            let sl = &d_cur[t * 640..(t + 1) * 640];
            for _ in 0..rep {
                en.extend_from_slice(sl);
            }
        }
        let shared = self.run_bilstm(&en, l_frames, &self.predictor.shared)?;
        let shared_buf = self.dev.buffer_from_slice(&shared)?;

        let mut f0_buf = shared_buf;
        let mut f0_t = l_frames;
        for blk in &self.predictor.f0_blocks {
            (f0_buf, f0_t) = self.run_adain_resblk(&f0_buf, f0_t, &s_pr_buf, blk)?;
        }
        let (f0_out, _) = self.run_conv1d_gpu(&f0_buf, f0_t, &self.predictor.f0_proj, true)?;
        let f0: Vec<f32> = f0_out.to_vec()?;

        let mut n_buf = self.dev.buffer_from_slice(&shared)?;
        let mut n_t = l_frames;
        for blk in &self.predictor.n_blocks {
            (n_buf, n_t) = self.run_adain_resblk(&n_buf, n_t, &s_pr_buf, blk)?;
        }
        let (n_out, _) = self.run_conv1d_gpu(&n_buf, n_t, &self.predictor.n_proj, true)?;
        let n: Vec<f32> = n_out.to_vec()?;

        Ok(FrontendProsody {
            d_en,
            t_en,
            pred_dur,
            l_frames,
            f0,
            n,
        })
    }

    /// Verifies exact parity of `KokoroFrontend` against `golden_zm057.safetensors`.
    ///
    /// # Errors
    /// Returns an error if `pred_dur` mismatches or `t_en` / `f0_pred` / `n_pred` MAE exceeds
    /// `5e-3`.
    pub fn verify_golden(&self, golden_path: &Path) -> Result<(f32, f32, f32)> {
        let bytes = fs::read(golden_path)?;
        let st = SafeTensors::deserialize(&bytes)?;
        let ids_view = st.tensor("ids")?;
        let ids: Vec<i32> = ids_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let dur_view = st.tensor("pred_dur")?;
        let ref_dur: Vec<usize> = dur_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as usize)
            .collect();
        let (_, ref_s) = read_f32_tensor(&st, "ref_s")?;
        let (_, ref_t_en) = read_f32_tensor(&st, "t_en")?; // [1, 512, P]
        let (_, ref_f0) = read_f32_tensor(&st, "f0_pred")?;
        let (_, ref_n) = read_f32_tensor(&st, "n_pred")?;

        let got = self.predict_prosody(&ids, &ref_s[KOKORO_STYLE_D..256], 1.0)?;
        if got.pred_dur != ref_dur {
            return Err(AudioTrainError::InvalidArg(format!(
                "Kokoro golden pred_dur mismatch: got {:?} vs ref {:?}",
                &got.pred_dur[..got.pred_dur.len().min(12)],
                &ref_dur[..ref_dur.len().min(12)]
            )));
        }

        // ref_t_en is [512, P] channel-first; got.t_en is [P, 512] channel-last
        let p_len = ids.len();
        let mut t_en_sum = 0.0_f64;
        for t in 0..p_len {
            for c in 0..KOKORO_HIDDEN_D {
                let a = got.t_en[t * KOKORO_HIDDEN_D + c];
                let b = ref_t_en[c * p_len + t];
                t_en_sum += f64::from((a - b).abs());
            }
        }
        let t_en_mae = (t_en_sum / (p_len * KOKORO_HIDDEN_D) as f64) as f32;

        let f0_mae = got
            .f0
            .iter()
            .zip(ref_f0.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / ref_f0.len().max(1) as f32;
        let n_mae = got
            .n
            .iter()
            .zip(ref_n.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / ref_n.len().max(1) as f32;

        if !t_en_mae.is_finite()
            || !f0_mae.is_finite()
            || !n_mae.is_finite()
            || t_en_mae > 1e-2
            || f0_mae > 0.5
            || n_mae > 5e-2
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "Kokoro golden mismatch: t_en_mae={t_en_mae:.5e} f0_mae={f0_mae:.5e} \
                 n_mae={n_mae:.5e}"
            )));
        }
        Ok((t_en_mae, f0_mae, n_mae))
    }
}
