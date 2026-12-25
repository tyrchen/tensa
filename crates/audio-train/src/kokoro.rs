//! Pure-Rust GPU `Kokoro-82M-v1.1-zh` neural TTS engine on `tensa-ops` (Metal & CUDA).
//!
//! Runs the complete 82M-parameter `hexgrad/Kokoro-82M-v1.1-zh` architecture natively with zero
//! Python:
//! - Weight-shared 12-layer `ALBERT` phoneme encoder (`d=768, heads=12, ffn=2048`)
//! - `TextEncoder` (`Embedding(178, 512)` + 3× `Conv1d + LayerNorm + LeakyReLU(0.2)` + `BiLSTM`)
//! - `ProsodyPredictor` (`DurationEncoder` + `duration_proj` + `shared BiLSTM` + `F0` & `N`
//!   `AdainResBlk1d` stacks)
//! - `Decoder` (`F0_conv`, `N_conv`, `asr_res`, `encode`, 4× `decode` `AdainResBlk1d`)
//! - `ISTFTNet Generator` (`SourceModuleHnNSF` + 20-pt `STFT/iSTFT` + 2× `ConvTranspose1d` +
//!   `noise_convs/noise_res` + 6× `AdaINResBlock1` using native GPU `AdaIN1d` & linear `Snake1d`)
//! - Native `KDAT001` dataset loader & 45-speaker male `VoicepackBank` for manifold-constrained
//!   voice cloning without accent or buzz degradation.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_arguments
)]

use std::{
    collections::BTreeMap,
    f32::consts::{FRAC_1_SQRT_2, PI},
    io::Read,
    path::Path,
    sync::Arc,
};

use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Im2Col1dParams, SharedAudioOps, TrainBackend};

use crate::{
    error::{AudioTrainError, Result},
    param::read_f32_tensor,
};

const BERT_EMB: usize = 128;
const BERT_D: usize = 768;
const BERT_HEADS: usize = 12;
const BERT_HD: usize = 64;
const BERT_FFN: usize = 2048;
const BERT_LAYERS: usize = 12;
const HIDDEN_D: usize = 512;
const STYLE_D: usize = 128;
const GEN_NFFT: usize = 20;
const GEN_HOP: usize = 5;
const GEN_NFREQ: usize = GEN_NFFT / 2 + 1; // 11
const GEN_UPSAMPLE_TOTAL: usize = 10 * 6 * GEN_HOP; // 300

/// One example loaded from a pure-Rust `KDAT001` Kokoro training dataset.
#[derive(Debug, Clone)]
pub struct KokoroExample {
    /// Kokoro phoneme token IDs (including leading and trailing `0` BOS/EOS).
    pub ids: Vec<i32>,
    /// 24 kHz mono FP32 target waveform.
    pub wav: Vec<f32>,
    /// Optional 80 Hz F0 contour (`2 * L` frames).
    pub f0: Vec<f32>,
    /// Optional per-token durations in 40 Hz acoustic frames (sum `= L`).
    pub dur: Vec<i32>,
}

/// Loads a binary `KDAT001` Kokoro dataset (`studio_kokoro.kdat`, `en_kokoro.kdat`).
///
/// # Errors
/// Returns an error if the file cannot be read or has an invalid magic header.
pub fn load_kdat(path: &Path) -> Result<Vec<KokoroExample>> {
    let mut f = std::fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != b"KDAT001\0" {
        return Err(AudioTrainError::InvalidArg(format!(
            "invalid KDAT magic in {}",
            path.display()
        )));
    }
    let read_u32 = |r: &mut std::fs::File| -> Result<usize> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b) as usize)
    };
    let count = read_u32(&mut f)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let n_ids = read_u32(&mut f)?;
        let mut raw_ids = vec![0u8; n_ids * 4];
        f.read_exact(&mut raw_ids)?;
        let ids: Vec<i32> = raw_ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();

        let n_wav = read_u32(&mut f)?;
        let mut raw_wav = vec![0u8; n_wav * 4];
        f.read_exact(&mut raw_wav)?;
        let wav: Vec<f32> = raw_wav
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();

        let n_f0 = read_u32(&mut f)?;
        let mut raw_f0 = vec![0u8; n_f0 * 4];
        if n_f0 > 0 {
            f.read_exact(&mut raw_f0)?;
        }
        let f0: Vec<f32> = raw_f0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();

        let n_dur = read_u32(&mut f)?;
        let mut raw_dur = vec![0u8; n_dur * 4];
        if n_dur > 0 {
            f.read_exact(&mut raw_dur)?;
        }
        let dur: Vec<i32> = raw_dur
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();

        out.push(KokoroExample { ids, wav, f0, dur });
    }
    Ok(out)
}

/// Bank of length-indexed Kokoro voicepacks (`[510, 256]` per speaker).
#[derive(Debug, Clone)]
pub struct VoicepackBank {
    /// Sorted speaker names (e.g. `zm_009..zm_100`).
    pub names: Vec<String>,
    /// Flat `[510 * 256]` FP32 tables per speaker.
    pub packs: Vec<Vec<f32>>,
}

impl VoicepackBank {
    /// Loads a packed `.safetensors` bank of `[510, 1, 256]` voicepacks.
    ///
    /// # Errors
    /// Propagates file I/O or safetensors decoding errors.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::SafeTensors(format!("voicepack bank: {e}")))?;
        let mut entries: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for name in st.names() {
            let (_, data) = read_f32_tensor(&st, name)?;
            if data.len() == 510 * 256 {
                entries.insert(name.to_string(), data);
            }
        }
        let (names, packs) = entries.into_iter().unzip();
        Ok(Self { names, packs })
    }

    /// Returns the `[256]` style vector for speaker index `spk_idx` at token length `n_ids`
    /// (`row = (n_ids - 2).clamp(0, 509)` matching official Kokoro).
    #[must_use]
    pub fn style_for(&self, spk_idx: usize, n_ids: usize) -> &[f32] {
        let row = n_ids.saturating_sub(2).min(509);
        &self.packs[spk_idx][row * 256..(row + 1) * 256]
    }

    /// Computes a manifold-constrained convex combination voicepack `[510 * 256]` where `w_ac`
    /// mixes dims `0..128` (timbre), `w_pr` mixes dims `128..256` (prosody/tones), plus an
    /// optional sphere-clamped acoustic residual `delta_ac[128]`.
    #[must_use]
    pub fn blend_table(&self, w_ac: &[f32], w_pr: &[f32], delta_ac: &[f32; STYLE_D]) -> Vec<f32> {
        let mut out = vec![0.0f32; 510 * 256];
        for (i, pack) in self.packs.iter().enumerate() {
            let wa = w_ac.get(i).copied().unwrap_or(0.0);
            let wp = w_pr.get(i).copied().unwrap_or(0.0);
            if wa == 0.0 && wp == 0.0 {
                continue;
            }
            for row in 0..510 {
                let base = row * 256;
                if wa != 0.0 {
                    for c in 0..STYLE_D {
                        out[base + c] += wa * pack[base + c];
                    }
                }
                if wp != 0.0 {
                    for c in 0..STYLE_D {
                        out[base + STYLE_D + c] += wp * pack[base + STYLE_D + c];
                    }
                }
            }
        }
        for row in 0..510 {
            let base = row * 256;
            for c in 0..STYLE_D {
                out[base + c] += delta_ac[c];
            }
        }
        out
    }

    /// Indexes a `[510 * 256]` voicepack table for token length `n_ids`.
    #[must_use]
    pub fn slice_table(table: &[f32], n_ids: usize) -> &[f32] {
        let row = n_ids.saturating_sub(2).min(509);
        &table[row * 256..(row + 1) * 256]
    }
}

/// Cached front-end outputs for a sentence so `decoder` can be swept in <15 ms per `s_ac`.
#[derive(Debug, Clone)]
pub struct CachedProsody {
    /// Aligned text features `[L, 512]`.
    pub asr: Vec<f32>,
    /// Predicted 80 Hz F0 contour `[2 * L]`.
    pub f0: Vec<f32>,
    /// Predicted 80 Hz energy/noise contour `[2 * L]`.
    pub n: Vec<f32>,
    /// Acoustic frame count `L = sum(pred_dur)`.
    pub l_frames: usize,
    /// Per-token integer durations.
    pub pred_dur: Vec<usize>,
}

// ---------------- Internal GPU Layer Containers ----------------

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
    w: B::Buffer, // [out, in]
    b: B::Buffer, // [out]
}

struct LnGpu<B: Backend> {
    w: B::Buffer,
    b: B::Buffer,
}

struct Conv1dGpu<B: Backend> {
    w: B::Buffer, // [c_out, c_in * k]
    b: B::Buffer, // [c_out]
    has_bias: bool,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
}

struct BiLstmLayer<B: Backend> {
    w_ih_fwd: B::Buffer, // [4*H, in]
    w_hh_fwd: Vec<f32>,  // [4*H, H]
    b_fwd: Vec<f32>,     // [4*H]
    w_ih_rev: B::Buffer,
    w_hh_rev: Vec<f32>,
    b_rev: Vec<f32>,
    in_d: usize,
    h: usize,
}

struct AdaIn1dGpu<B: Backend> {
    fc: LinearGpu<B>, // 128 -> 2*C
}

struct AdainResBlk1dGpu<B: Backend> {
    norm1: AdaIn1dGpu<B>,
    norm2: AdaIn1dGpu<B>,
    conv1: Conv1dGpu<B>,
    conv2: Conv1dGpu<B>,
    conv1x1: Option<Conv1dGpu<B>>,
    /// Optional depthwise ConvTranspose1d(C, C, k=3, s=2, pad=1, out_pad=1): w[C, 3], b[C]
    pool: Option<(Vec<f32>, Vec<f32>)>,
    c_in: usize,
    c_out: usize,
}

struct AdaInResBlock1Gpu<B: Backend> {
    adain1: [AdaIn1dGpu<B>; 3],
    adain2: [AdaIn1dGpu<B>; 3],
    alpha1: [B::Buffer; 3],
    alpha2: [B::Buffer; 3],
    convs1: [Conv1dGpu<B>; 3],
    convs2: [Conv1dGpu<B>; 3],
    c: usize,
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
    emb: Vec<f32>, // [178, 512]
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

struct UpStageGpu<B: Backend> {
    w: B::Buffer,
    b: B::Buffer,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

struct GeneratorGpu<B: Backend> {
    source_w: [f32; 9],
    source_b: f32,
    ups: [UpStageGpu<B>; 2],
    noise_convs: [Conv1dGpu<B>; 2],
    noise_res: [AdaInResBlock1Gpu<B>; 2],
    resblocks: [AdaInResBlock1Gpu<B>; 6],
    conv_post: Conv1dGpu<B>,
    /// Precomputed periodic Hann window `[20]` and DFT cos/sin tables `[11, 20]`.
    win20: [f32; GEN_NFFT],
    dft_cos: [[f32; GEN_NFFT]; GEN_NFREQ],
    dft_sin: [[f32; GEN_NFFT]; GEN_NFREQ],
}

struct DecoderGpu<B: Backend> {
    f0_conv: Conv1dGpu<B>,
    n_conv: Conv1dGpu<B>,
    asr_res: Conv1dGpu<B>,
    encode: AdainResBlk1dGpu<B>,
    decode: [AdainResBlk1dGpu<B>; 4],
    generator: GeneratorGpu<B>,
}

/// Complete native GPU `Kokoro-82M-v1.1-zh` model (`Metal` or `CUDA`).
pub struct KokoroModel<B: Backend> {
    dev: Arc<B>,
    ops: SharedAudioOps<B>,
    zero_buf: B::Buffer,
    bert: AlbertGpu<B>,
    bert_enc: LinearGpu<B>,
    text_enc: TextEncoderGpu<B>,
    predictor: PredictorGpu<B>,
    decoder: DecoderGpu<B>,
}

impl<B: Backend> std::fmt::Debug for KokoroModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KokoroModel").finish_non_exhaustive()
    }
}

// ---------------- Weight Loading Helpers ----------------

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

fn load_adain1d<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    prefix: &str,
    c: usize,
) -> Result<AdaIn1dGpu<B>> {
    Ok(AdaIn1dGpu {
        fc: load_linear(dev, st, &format!("{prefix}.fc"), STYLE_D, 2 * c)?,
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
    let norm1 = load_adain1d(dev, st, &format!("{prefix}.norm1"), c_in)?;
    let norm2 = load_adain1d(dev, st, &format!("{prefix}.norm2"), c_out)?;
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

fn load_adain_resblock1<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    prefix: &str,
    c: usize,
    k: usize,
) -> Result<AdaInResBlock1Gpu<B>> {
    let dils = [1usize, 3, 5];
    let mut adain1 = Vec::with_capacity(3);
    let mut adain2 = Vec::with_capacity(3);
    let mut alpha1 = Vec::with_capacity(3);
    let mut alpha2 = Vec::with_capacity(3);
    let mut convs1 = Vec::with_capacity(3);
    let mut convs2 = Vec::with_capacity(3);
    for (i, &dil) in dils.iter().enumerate() {
        adain1.push(load_adain1d(dev, st, &format!("{prefix}.adain1.{i}"), c)?);
        adain2.push(load_adain1d(dev, st, &format!("{prefix}.adain2.{i}"), c)?);
        let (_, a1) = read_f32_tensor(st, &format!("{prefix}.alpha1.{i}"))?;
        let (_, a2) = read_f32_tensor(st, &format!("{prefix}.alpha2.{i}"))?;
        alpha1.push(dev.buffer_from_slice(&a1)?);
        alpha2.push(dev.buffer_from_slice(&a2)?);
        let pad1 = (k * dil - dil) / 2;
        let pad2 = (k - 1) / 2;
        convs1.push(load_conv1d(
            dev,
            st,
            &format!("{prefix}.convs1.{i}"),
            true,
            true,
            1,
            pad1,
            dil,
        )?);
        convs2.push(load_conv1d(
            dev,
            st,
            &format!("{prefix}.convs2.{i}"),
            true,
            true,
            1,
            pad2,
            1,
        )?);
    }
    fn to_arr<T>(v: Vec<T>, label: &str) -> Result<[T; 3]> {
        v.try_into()
            .map_err(|_| AudioTrainError::InvalidArg(format!("expected 3 entries for {label}")))
    }
    Ok(AdaInResBlock1Gpu {
        adain1: to_arr(adain1, "adain1")?,
        adain2: to_arr(adain2, "adain2")?,
        alpha1: to_arr(alpha1, "alpha1")?,
        alpha2: to_arr(alpha2, "alpha2")?,
        convs1: to_arr(convs1, "convs1")?,
        convs2: to_arr(convs2, "convs2")?,
        c,
    })
}

impl<B: TrainBackend> KokoroModel<B> {
    /// Loads `kokoro-v1_1-zh/model.safetensors` onto the target GPU backend (`Metal` or `CUDA`).
    ///
    /// # Errors
    /// Propagates file I/O, safetensors parsing, or GPU allocation errors.
    pub fn load(dev: Arc<B>, model_safetensors: &Path) -> Result<Self> {
        let bytes = std::fs::read(model_safetensors)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::SafeTensors(format!("kokoro model: {e}")))?;
        let ops = dev.load_audio_ops()?;
        let zero_buf = dev.buffer_from_slice(&vec![0.0f32; 4096])?;

        // 1. ALBERT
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
        let bert_enc = load_linear(dev.as_ref(), &st, "bert_encoder", BERT_D, HIDDEN_D)?;

        // 2. TextEncoder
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
                HIDDEN_D,
            )?;
            te_cnns.push((c, ln));
        }
        let text_enc = TextEncoderGpu {
            emb: te_emb,
            cnns: te_cnns,
            lstm: load_bilstm(dev.as_ref(), &st, "text_encoder.lstm")?,
        };

        // 3. ProsodyPredictor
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
                STYLE_D,
                HIDDEN_D * 2,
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
                HIDDEN_D,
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

        // 4. Decoder + Generator
        let (_, sw_vec) = read_f32_tensor(&st, "decoder.generator.m_source.l_linear.weight")?;
        let (_, sb_vec) = read_f32_tensor(&st, "decoder.generator.m_source.l_linear.bias")?;
        let mut source_w = [0.0f32; 9];
        source_w.copy_from_slice(&sw_vec[..9]);
        let source_b = sb_vec[0];

        let up_specs = [
            (512usize, 256usize, 20usize, 10usize, 5usize),
            (256, 128, 12, 6, 3),
        ];
        let mut ups_vec = Vec::with_capacity(2);
        for (i, &(ci, co, k, s, pad)) in up_specs.iter().enumerate() {
            let (_, uw) = fold_weight_norm_dim0(&st, &format!("decoder.generator.ups.{i}"))?;
            let (_, ub) = read_f32_tensor(&st, &format!("decoder.generator.ups.{i}.bias"))?;
            ups_vec.push(UpStageGpu {
                w: dev.buffer_from_slice(&uw)?,
                b: dev.buffer_from_slice(&ub)?,
                c_in: ci,
                c_out: co,
                k,
                stride: s,
                pad,
            });
        }

        let noise_convs = [
            load_conv1d(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_convs.0",
                false,
                true,
                6,
                3,
                1,
            )?,
            load_conv1d(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_convs.1",
                false,
                true,
                1,
                0,
                1,
            )?,
        ];
        let noise_res = [
            load_adain_resblock1(dev.as_ref(), &st, "decoder.generator.noise_res.0", 256, 7)?,
            load_adain_resblock1(dev.as_ref(), &st, "decoder.generator.noise_res.1", 128, 11)?,
        ];
        let rb_specs = [(256, 3), (256, 7), (256, 11), (128, 3), (128, 7), (128, 11)];
        let mut rbs = Vec::with_capacity(6);
        for (i, &(c, k)) in rb_specs.iter().enumerate() {
            rbs.push(load_adain_resblock1(
                dev.as_ref(),
                &st,
                &format!("decoder.generator.resblocks.{i}"),
                c,
                k,
            )?);
        }

        let mut win20 = [0.0f32; GEN_NFFT];
        for (n, w) in win20.iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (2.0 * PI * n as f32 / GEN_NFFT as f32).cos();
        }
        let mut dft_cos = [[0.0f32; GEN_NFFT]; GEN_NFREQ];
        let mut dft_sin = [[0.0f32; GEN_NFFT]; GEN_NFREQ];
        for k in 0..GEN_NFREQ {
            for n in 0..GEN_NFFT {
                let ang = 2.0 * PI * (k * n) as f32 / GEN_NFFT as f32;
                dft_cos[k][n] = ang.cos();
                dft_sin[k][n] = ang.sin();
            }
        }

        let generator = GeneratorGpu {
            source_w,
            source_b,
            ups: ups_vec
                .try_into()
                .map_err(|_| AudioTrainError::InvalidArg("expected 2 upsample stages".into()))?,
            noise_convs,
            noise_res,
            resblocks: rbs
                .try_into()
                .map_err(|_| AudioTrainError::InvalidArg("expected 6 resblocks".into()))?,
            conv_post: load_conv1d(
                dev.as_ref(),
                &st,
                "decoder.generator.conv_post",
                true,
                true,
                1,
                3,
                1,
            )?,
            win20,
            dft_cos,
            dft_sin,
        };

        let decoder = DecoderGpu {
            f0_conv: load_conv1d(dev.as_ref(), &st, "decoder.F0_conv", true, true, 2, 1, 1)?,
            n_conv: load_conv1d(dev.as_ref(), &st, "decoder.N_conv", true, true, 2, 1, 1)?,
            asr_res: load_conv1d(dev.as_ref(), &st, "decoder.asr_res.0", true, true, 1, 0, 1)?,
            encode: load_adain_resblk(dev.as_ref(), &st, "decoder.encode", 514, 1024, false)?,
            decode: [
                load_adain_resblk(dev.as_ref(), &st, "decoder.decode.0", 1090, 1024, false)?,
                load_adain_resblk(dev.as_ref(), &st, "decoder.decode.1", 1090, 1024, false)?,
                load_adain_resblk(dev.as_ref(), &st, "decoder.decode.2", 1090, 1024, false)?,
                load_adain_resblk(dev.as_ref(), &st, "decoder.decode.3", 1090, 512, true)?,
            ],
            generator,
        };

        Ok(Self {
            dev,
            ops,
            zero_buf,
            bert,
            bert_enc,
            text_enc,
            predictor,
            decoder,
        })
    }

    // ---------------- Primitive Helpers ----------------

    fn run_conv1d_gpu(
        &self,
        x: &B::Buffer,
        t_in: usize,
        conv: &Conv1dGpu<B>,
        out_host: bool,
    ) -> Result<(B::Buffer, usize)> {
        let eff_k = (conv.k - 1) * conv.dilation + 1;
        let t_out = (t_in + 2 * conv.pad - eff_k) / conv.stride + 1;
        let col = alloc_f32(self.dev.as_ref(), t_out * conv.c_in * conv.k, false)?;
        let out = alloc_f32(self.dev.as_ref(), t_out * conv.c_out, out_host)?;
        let mut enc = self.dev.begin_batch()?;
        self.ops.im2col_1d(
            &mut enc,
            x.view(),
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
        // 1. norm1(x, s) -> LeakyReLU(0.2)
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
                STYLE_D,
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

        // 2. Optional depthwise ConvTranspose1d(k=3, s=2, pad=1, out_pad=1) + shortcut nearest 2x
        //    upsample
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

        // 3. conv1 -> norm2(s) -> LeakyReLU(0.2) -> conv2 + shortcut * rsqrt(2)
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
                STYLE_D,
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

    fn run_adain_resblock1(
        &self,
        x_in: &B::Buffer,
        t_len: usize,
        s_buf: &B::Buffer,
        blk: &AdaInResBlock1Gpu<B>,
    ) -> Result<B::Buffer> {
        let x = alloc_f32(self.dev.as_ref(), t_len * blk.c, false)?;
        let gb = alloc_f32(self.dev.as_ref(), 2 * blk.c, false)?;
        let mean = alloc_f32(self.dev.as_ref(), blk.c, false)?;
        let rstd = alloc_f32(self.dev.as_ref(), blk.c, false)?;
        let xt1 = alloc_f32(self.dev.as_ref(), t_len * blk.c, false)?;
        let xt2 = alloc_f32(self.dev.as_ref(), t_len * blk.c, false)?;
        let max_k = blk.convs1[0].k;
        let col = alloc_f32(self.dev.as_ref(), t_len * blk.c * max_k, false)?;
        let out_c = alloc_f32(self.dev.as_ref(), t_len * blk.c, false)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.axpby(
                &mut enc,
                x_in.view(),
                x_in.view(),
                x.view(),
                t_len * blk.c,
                1.0,
                0.0,
            )?;
            for i in 0..3 {
                // n1 -> snake1(linear alpha: clamp=0.0) -> conv1
                self.ops.gemm_nt(
                    &mut enc,
                    s_buf.view(),
                    blk.adain1[i].fc.w.view(),
                    blk.adain1[i].fc.b.view(),
                    gb.view(),
                    1,
                    STYLE_D,
                    2 * blk.c,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.adain1d_fwd(
                    &mut enc,
                    x.view(),
                    gb.view(),
                    xt1.view(),
                    mean.view(),
                    rstd.view(),
                    1,
                    t_len,
                    blk.c,
                    true,
                    1e-5,
                )?;
                self.ops.snake1d_fwd(
                    &mut enc,
                    xt1.view(),
                    blk.alpha1[i].view(),
                    xt2.view(),
                    t_len,
                    blk.c,
                    0.0,
                )?;
                let c1 = &blk.convs1[i];
                self.ops.im2col_1d(
                    &mut enc,
                    xt2.view(),
                    col.view(),
                    Im2Col1dParams {
                        batch: 1,
                        t_in: t_len as u32,
                        c_in: c1.c_in as u32,
                        kernel_size: c1.k as u32,
                        stride: 1,
                        pad: c1.pad as u32,
                        dilation: c1.dilation as u32,
                        t_out: t_len as u32,
                    },
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    col.view(),
                    c1.w.view(),
                    c1.b.view(),
                    out_c.view(),
                    t_len,
                    c1.c_in * c1.k,
                    c1.c_out,
                    true,
                    1.0,
                    0.0,
                )?;

                // n2 -> snake2(linear alpha: clamp=0.0) -> conv2 -> residual add
                self.ops.gemm_nt(
                    &mut enc,
                    s_buf.view(),
                    blk.adain2[i].fc.w.view(),
                    blk.adain2[i].fc.b.view(),
                    gb.view(),
                    1,
                    STYLE_D,
                    2 * blk.c,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.adain1d_fwd(
                    &mut enc,
                    out_c.view(),
                    gb.view(),
                    xt1.view(),
                    mean.view(),
                    rstd.view(),
                    1,
                    t_len,
                    blk.c,
                    true,
                    1e-5,
                )?;
                self.ops.snake1d_fwd(
                    &mut enc,
                    xt1.view(),
                    blk.alpha2[i].view(),
                    xt2.view(),
                    t_len,
                    blk.c,
                    0.0,
                )?;
                let c2 = &blk.convs2[i];
                self.ops.im2col_1d(
                    &mut enc,
                    xt2.view(),
                    col.view(),
                    Im2Col1dParams {
                        batch: 1,
                        t_in: t_len as u32,
                        c_in: c2.c_in as u32,
                        kernel_size: c2.k as u32,
                        stride: 1,
                        pad: c2.pad as u32,
                        dilation: 1,
                        t_out: t_len as u32,
                    },
                )?;
                self.ops.gemm_nt(
                    &mut enc,
                    col.view(),
                    c2.w.view(),
                    c2.b.view(),
                    out_c.view(),
                    t_len,
                    c2.c_in * c2.k,
                    c2.c_out,
                    true,
                    1.0,
                    0.0,
                )?;
                self.ops.axpby(
                    &mut enc,
                    x.view(),
                    out_c.view(),
                    x.view(),
                    t_len * blk.c,
                    1.0,
                    1.0,
                )?;
            }
            enc.commit_and_wait()?;
        }
        Ok(x)
    }

    // ---------------- High-Level Kokoro Forward Stages ----------------

    /// Runs `ALBERT` + `bert_encoder` + `TextEncoder` + `ProsodyPredictor` for `ids` and
    /// `s_pr[128]`, returning cached `(asr, f0, n, pred_dur)` so `decode_with_style` can be
    /// evaluated rapidly.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn predict_prosody(&self, ids: &[i32], s_pr: &[f32], speed: f32) -> Result<CachedProsody> {
        let t_tok = ids.len();
        if t_tok == 0 || t_tok > 512 {
            return Err(AudioTrainError::InvalidArg(format!(
                "invalid token len {t_tok}"
            )));
        }

        // 1. ALBERT embeddings + 12 weight-shared Transformer iterations on GPU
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
        let d_en_buf = alloc_f32(self.dev.as_ref(), t_tok * HIDDEN_D, true)?;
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
                HIDDEN_D,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let d_en: Vec<f32> = d_en_buf.to_vec()?;

        // 2. DurationEncoder: 3 x (BiLSTM(640->512) + AdaLayerNorm(512, s_pr) + concat s_pr)
        let s_pr_buf = self.dev.buffer_from_slice(&s_pr[..STYLE_D])?;
        let mut d_cur = Vec::with_capacity(t_tok * (HIDDEN_D + STYLE_D));
        for t in 0..t_tok {
            d_cur.extend_from_slice(&d_en[t * HIDDEN_D..(t + 1) * HIDDEN_D]);
            d_cur.extend_from_slice(&s_pr[..STYLE_D]);
        }
        for i in 0..3 {
            let h = self.run_bilstm(&d_cur, t_tok, &self.predictor.dur_lstms[i])?;
            let gb_buf = alloc_f32(self.dev.as_ref(), 2 * HIDDEN_D, true)?;
            {
                let mut enc = self.dev.begin_batch()?;
                self.ops.gemm_nt(
                    &mut enc,
                    s_pr_buf.view(),
                    self.predictor.dur_adalns[i].w.view(),
                    self.predictor.dur_adalns[i].b.view(),
                    gb_buf.view(),
                    1,
                    STYLE_D,
                    2 * HIDDEN_D,
                    true,
                    1.0,
                    0.0,
                )?;
                enc.commit_and_wait()?;
            }
            let gb: Vec<f32> = gb_buf.to_vec()?;
            d_cur.clear();
            for t in 0..t_tok {
                let sl = &h[t * HIDDEN_D..(t + 1) * HIDDEN_D];
                let mean = sl.iter().map(|&v| f64::from(v)).sum::<f64>() / HIDDEN_D as f64;
                let var = sl
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / HIDDEN_D as f64;
                let rstd = (var + 1e-5).sqrt().recip();
                for c in 0..HIDDEN_D {
                    let xhat = (f64::from(sl[c]) - mean) * rstd;
                    let y = ((1.0 + f64::from(gb[c])) * xhat + f64::from(gb[HIDDEN_D + c])) as f32;
                    d_cur.push(y);
                }
                d_cur.extend_from_slice(&s_pr[..STYLE_D]);
            }
        }
        // d_cur is [t_tok, 640]

        // 3. Duration prediction: predictor.lstm -> duration_proj(512 -> 50) -> sigmoid().sum()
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
                HIDDEN_D,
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

        // 4. Expand d_cur [t_tok, 640] -> en [l_frames, 640], then F0Ntrain
        let mut en = Vec::with_capacity(l_frames * (HIDDEN_D + STYLE_D));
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

        // 5. TextEncoder -> expand to asr [l_frames, 512]
        let mut te_in = Vec::with_capacity(t_tok * HIDDEN_D);
        for &id in ids {
            let id = (id as usize).min(177);
            te_in.extend_from_slice(&self.text_enc.emb[id * HIDDEN_D..(id + 1) * HIDDEN_D]);
        }
        let mut te_buf = self.dev.buffer_from_slice(&te_in)?;
        for (conv, ln) in &self.text_enc.cnns {
            let (c_out, _) = self.run_conv1d_gpu(&te_buf, t_tok, conv, false)?;
            let ln_o = alloc_f32(self.dev.as_ref(), t_tok * HIDDEN_D, false)?;
            let act_o = alloc_f32(self.dev.as_ref(), t_tok * HIDDEN_D, true)?;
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
                HIDDEN_D,
                1e-5,
            )?;
            self.ops
                .leaky_relu_fwd(&mut enc, ln_o.view(), act_o.view(), t_tok * HIDDEN_D, 0.2)?;
            enc.commit_and_wait()?;
            te_buf = act_o;
        }
        let te_cnn: Vec<f32> = te_buf.to_vec()?;
        let t_en = self.run_bilstm(&te_cnn, t_tok, &self.text_enc.lstm)?;
        let mut asr = Vec::with_capacity(l_frames * HIDDEN_D);
        for (t, &rep) in pred_dur.iter().enumerate() {
            let sl = &t_en[t * HIDDEN_D..(t + 1) * HIDDEN_D];
            for _ in 0..rep {
                asr.extend_from_slice(sl);
            }
        }

        Ok(CachedProsody {
            asr,
            f0,
            n,
            l_frames,
            pred_dur,
        })
    }

    /// Runs `Decoder` + `ISTFTNet Generator` given cached `(asr, f0, n)` and acoustic style
    /// `s_ac[128]`.
    ///
    /// Pass `seed = Some(0)` for deterministic harmonic excitation (parity/search), or `None` for
    /// standard random-phase excitation.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn decode_with_style(
        &self,
        prosody: &CachedProsody,
        s_ac: &[f32],
        seed: Option<u64>,
    ) -> Result<Vec<f32>> {
        let l = prosody.l_frames;
        let s_buf = self.dev.buffer_from_slice(&s_ac[..STYLE_D])?;
        let f0_in = self.dev.buffer_from_slice(&prosody.f0)?;
        let n_in = self.dev.buffer_from_slice(&prosody.n)?;
        let asr_buf = self.dev.buffer_from_slice(&prosody.asr)?;

        let (f0_ds_buf, l_f0) = self.run_conv1d_gpu(&f0_in, 2 * l, &self.decoder.f0_conv, true)?;
        let (n_ds_buf, l_n) = self.run_conv1d_gpu(&n_in, 2 * l, &self.decoder.n_conv, true)?;
        let (asr_res_buf, _) = self.run_conv1d_gpu(&asr_buf, l, &self.decoder.asr_res, true)?;
        debug_assert_eq!(l_f0, l);
        debug_assert_eq!(l_n, l);

        let f0_ds: Vec<f32> = f0_ds_buf.to_vec()?;
        let n_ds: Vec<f32> = n_ds_buf.to_vec()?;
        let asr_res: Vec<f32> = asr_res_buf.to_vec()?;

        // encode(cat([asr(512), f0_ds(1), n_ds(1)])) -> [L, 1024]
        let mut enc_in = Vec::with_capacity(l * 514);
        for t in 0..l {
            enc_in.extend_from_slice(&prosody.asr[t * 512..(t + 1) * 512]);
            enc_in.push(f0_ds[t]);
            enc_in.push(n_ds[t]);
        }
        let enc_in_buf = self.dev.buffer_from_slice(&enc_in)?;
        let (mut x_buf, mut t_cur) =
            self.run_adain_resblk(&enc_in_buf, l, &s_buf, &self.decoder.encode)?;

        // decode[0..4]: concat([x(1024), asr_res(64), f0_ds(1), n_ds(1)]) -> 1090
        for blk in &self.decoder.decode {
            let x_h: Vec<f32> = x_buf.to_vec()?;
            let mut dec_in = Vec::with_capacity(t_cur * 1090);
            for t in 0..t_cur {
                dec_in.extend_from_slice(&x_h[t * 1024..(t + 1) * 1024]);
                dec_in.extend_from_slice(&asr_res[t * 64..(t + 1) * 64]);
                dec_in.push(f0_ds[t]);
                dec_in.push(n_ds[t]);
            }
            let dec_in_buf = self.dev.buffer_from_slice(&dec_in)?;
            (x_buf, t_cur) = self.run_adain_resblk(&dec_in_buf, t_cur, &s_buf, blk)?;
        }
        // Now x_buf is [2*L, 512]

        // Generator: SineGen + 20-pt STFT -> har [120*L + 1, 22]
        let har = self.compute_har_source(&prosody.f0, seed);
        let har_frames = har.len() / (GEN_NFREQ * 2);
        let har_buf = self.dev.buffer_from_slice(&har)?;

        let mut x = x_buf;
        let mut t_x = t_cur;
        let mut c_x = 512usize;
        for i in 0..2 {
            let up = &self.decoder.generator.ups[i];
            let (up_w, up_b, ci, co, up_k, up_s, up_pad) =
                (&up.w, &up.b, up.c_in, up.c_out, up.k, up.stride, up.pad);
            let lrelu = alloc_f32(self.dev.as_ref(), t_x * c_x, false)?;
            let t_up = (t_x - 1) * up_s + up_k - 2 * up_pad;
            let col_scr = alloc_f32(self.dev.as_ref(), t_x * co * up_k, false)?;
            let up_out = alloc_f32(self.dev.as_ref(), t_up * co, i == 1)?;
            {
                let mut enc = self.dev.begin_batch()?;
                self.ops
                    .leaky_relu_fwd(&mut enc, x.view(), lrelu.view(), t_x * c_x, 0.1)?;
                self.ops.conv_transpose_1d_fwd(
                    &mut enc,
                    lrelu.view(),
                    up_w.view(),
                    up_b.view(),
                    col_scr.view(),
                    up_out.view(),
                    1,
                    t_x,
                    ci,
                    co,
                    up_k,
                    up_s,
                    up_pad,
                )?;
                enc.commit_and_wait()?;
            }
            let (up_ready, t_stage) = if i == 1 {
                // ReflectionPad1d((1, 0)): prepend frame[1] before frame[0]
                let uh: Vec<f32> = up_out.to_vec()?;
                let mut padded = Vec::with_capacity((t_up + 1) * co);
                let ref_idx = 1.min(t_up.saturating_sub(1));
                padded.extend_from_slice(&uh[ref_idx * co..(ref_idx + 1) * co]);
                padded.extend_from_slice(&uh);
                (self.dev.buffer_from_slice(&padded)?, t_up + 1)
            } else {
                (up_out, t_up)
            };

            let (ns_conv, ns_t) = self.run_conv1d_gpu(
                &har_buf,
                har_frames,
                &self.decoder.generator.noise_convs[i],
                false,
            )?;
            debug_assert_eq!(ns_t, t_stage);
            let ns_res = self.run_adain_resblock1(
                &ns_conv,
                t_stage,
                &s_buf,
                &self.decoder.generator.noise_res[i],
            )?;

            let stage_in = alloc_f32(self.dev.as_ref(), t_stage * co, false)?;
            {
                let mut enc = self.dev.begin_batch()?;
                self.ops.axpby(
                    &mut enc,
                    up_ready.view(),
                    ns_res.view(),
                    stage_in.view(),
                    t_stage * co,
                    1.0,
                    1.0,
                )?;
                enc.commit_and_wait()?;
            }

            let rb0 = self.run_adain_resblock1(
                &stage_in,
                t_stage,
                &s_buf,
                &self.decoder.generator.resblocks[i * 3],
            )?;
            let rb1 = self.run_adain_resblock1(
                &stage_in,
                t_stage,
                &s_buf,
                &self.decoder.generator.resblocks[i * 3 + 1],
            )?;
            let rb2 = self.run_adain_resblock1(
                &stage_in,
                t_stage,
                &s_buf,
                &self.decoder.generator.resblocks[i * 3 + 2],
            )?;
            let stage_out = alloc_f32(self.dev.as_ref(), t_stage * co, false)?;
            {
                let mut enc = self.dev.begin_batch()?;
                self.ops.axpby(
                    &mut enc,
                    rb0.view(),
                    rb1.view(),
                    stage_out.view(),
                    t_stage * co,
                    1.0 / 3.0,
                    1.0 / 3.0,
                )?;
                self.ops.axpby(
                    &mut enc,
                    stage_out.view(),
                    rb2.view(),
                    stage_out.view(),
                    t_stage * co,
                    1.0,
                    1.0 / 3.0,
                )?;
                enc.commit_and_wait()?;
            }
            x = stage_out;
            t_x = t_stage;
            c_x = co;
        }

        // Final LeakyReLU(0.01) -> conv_post(128 -> 22, k=7, pad=3) -> exp/sin -> 20-pt iSTFT
        let post_act = alloc_f32(self.dev.as_ref(), t_x * c_x, false)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops
                .leaky_relu_fwd(&mut enc, x.view(), post_act.view(), t_x * c_x, 0.01)?;
            enc.commit_and_wait()?;
        }
        let (post_out, post_t) =
            self.run_conv1d_gpu(&post_act, t_x, &self.decoder.generator.conv_post, true)?;
        let spec_raw: Vec<f32> = post_out.to_vec()?;
        let wav = self.istft_20(&spec_raw, post_t);
        Ok(wav)
    }

    /// Full end-to-end synthesis from Kokoro phoneme token IDs and a `[256]` style vector.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn synthesize_tokens(
        &self,
        ids: &[i32],
        ref_s: &[f32],
        speed: f32,
        seed: Option<u64>,
    ) -> Result<(Vec<f32>, CachedProsody)> {
        let pros = self.predict_prosody(ids, &ref_s[STYLE_D..2 * STYLE_D], speed)?;
        let wav = self.decode_with_style(&pros, &ref_s[..STYLE_D], seed)?;
        Ok((wav, pros))
    }

    /// Extracts frozen front-end features `(x_dur[T, 512], shared[L, 512], asr[L, 512])` given
    /// ground-truth per-token durations `dur_gt` (in 40 Hz frames, `sum = L`) and prosody style
    /// `s_pr[128]`. Used by [`crate::kokoro_train`] to cache frozen BERT + TextEncoder + BiLSTM
    /// representations so Stage 1 & Stage 2 fine-tuning runs at maximum GPU throughput.
    ///
    /// # Errors
    /// Propagates GPU execution errors or invalid input length errors.
    pub fn extract_frozen_features(
        &self,
        ids: &[i32],
        dur_gt: &[usize],
        s_pr: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let t_tok = ids.len();
        if t_tok == 0 || t_tok > 512 || dur_gt.len() != t_tok {
            return Err(AudioTrainError::InvalidArg(format!(
                "invalid ids({}) / dur_gt({})",
                ids.len(),
                dur_gt.len()
            )));
        }

        // 1. ALBERT + bert_encoder -> d_en [t_tok, 512]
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
        let d_en_buf = alloc_f32(self.dev.as_ref(), t_tok * HIDDEN_D, true)?;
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
                HIDDEN_D,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let d_en: Vec<f32> = d_en_buf.to_vec()?;

        // 2. DurationEncoder -> d_cur [t_tok, 640] & x_dur [t_tok, 512]
        let s_pr_buf = self.dev.buffer_from_slice(&s_pr[..STYLE_D])?;
        let mut d_cur = Vec::with_capacity(t_tok * (HIDDEN_D + STYLE_D));
        for t in 0..t_tok {
            d_cur.extend_from_slice(&d_en[t * HIDDEN_D..(t + 1) * HIDDEN_D]);
            d_cur.extend_from_slice(&s_pr[..STYLE_D]);
        }
        for i in 0..3 {
            let h = self.run_bilstm(&d_cur, t_tok, &self.predictor.dur_lstms[i])?;
            let gb_buf = alloc_f32(self.dev.as_ref(), 2 * HIDDEN_D, true)?;
            {
                let mut enc = self.dev.begin_batch()?;
                self.ops.gemm_nt(
                    &mut enc,
                    s_pr_buf.view(),
                    self.predictor.dur_adalns[i].w.view(),
                    self.predictor.dur_adalns[i].b.view(),
                    gb_buf.view(),
                    1,
                    STYLE_D,
                    2 * HIDDEN_D,
                    true,
                    1.0,
                    0.0,
                )?;
                enc.commit_and_wait()?;
            }
            let gb: Vec<f32> = gb_buf.to_vec()?;
            d_cur.clear();
            for t in 0..t_tok {
                let sl = &h[t * HIDDEN_D..(t + 1) * HIDDEN_D];
                let mean = sl.iter().map(|&v| f64::from(v)).sum::<f64>() / HIDDEN_D as f64;
                let var = sl
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / HIDDEN_D as f64;
                let rstd = (var + 1e-5).sqrt().recip();
                for c in 0..HIDDEN_D {
                    let xhat = (f64::from(sl[c]) - mean) * rstd;
                    let y = ((1.0 + f64::from(gb[c])) * xhat + f64::from(gb[HIDDEN_D + c])) as f32;
                    d_cur.push(y);
                }
                d_cur.extend_from_slice(&s_pr[..STYLE_D]);
            }
        }
        let x_dur = self.run_bilstm(&d_cur, t_tok, &self.predictor.lstm)?;

        // 3. Expand d_cur by dur_gt -> shared [L, 512]
        let l_frames: usize = dur_gt.iter().sum();
        let mut en = Vec::with_capacity(l_frames * (HIDDEN_D + STYLE_D));
        for (t, &rep) in dur_gt.iter().enumerate() {
            let sl = &d_cur[t * 640..(t + 1) * 640];
            for _ in 0..rep {
                en.extend_from_slice(sl);
            }
        }
        let shared = self.run_bilstm(&en, l_frames, &self.predictor.shared)?;

        // 4. TextEncoder -> expand by dur_gt -> asr [L, 512]
        let mut te_in = Vec::with_capacity(t_tok * HIDDEN_D);
        for &id in ids {
            let id = (id as usize).min(177);
            te_in.extend_from_slice(&self.text_enc.emb[id * HIDDEN_D..(id + 1) * HIDDEN_D]);
        }
        let mut te_buf = self.dev.buffer_from_slice(&te_in)?;
        for (conv, ln) in &self.text_enc.cnns {
            let (c_out, _) = self.run_conv1d_gpu(&te_buf, t_tok, conv, false)?;
            let ln_o = alloc_f32(self.dev.as_ref(), t_tok * HIDDEN_D, false)?;
            let act_o = alloc_f32(self.dev.as_ref(), t_tok * HIDDEN_D, true)?;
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
                HIDDEN_D,
                1e-5,
            )?;
            self.ops
                .leaky_relu_fwd(&mut enc, ln_o.view(), act_o.view(), t_tok * HIDDEN_D, 0.2)?;
            enc.commit_and_wait()?;
            te_buf = act_o;
        }
        let te_cnn: Vec<f32> = te_buf.to_vec()?;
        let t_en = self.run_bilstm(&te_cnn, t_tok, &self.text_enc.lstm)?;
        let mut asr = Vec::with_capacity(l_frames * HIDDEN_D);
        for (t, &rep) in dur_gt.iter().enumerate() {
            let sl = &t_en[t * HIDDEN_D..(t + 1) * HIDDEN_D];
            for _ in 0..rep {
                asr.extend_from_slice(sl);
            }
        }
        Ok((x_dur, shared, asr))
    }

    fn compute_har_source(&self, f0_80hz: &[f32], seed: Option<u64>) -> Vec<f32> {
        let t_f0 = f0_80hz.len();
        let n_wav = t_f0 * GEN_UPSAMPLE_TOTAL;
        let mut rng = LcgRng::new(seed.unwrap_or(0x5A17_C0DE_9E37_79B9));
        let mut rand_ini = [0.0f32; 9];
        if seed.is_none() {
            for r in &mut rand_ini[1..] {
                *r = rng.next_u01();
            }
        }
        // PyTorch SineGen:
        // f0_up = nearest(f0, 300x), rad = (f0_up * h / 24000) % 1, downsample 300x -> cumsum ->
        // upsample 300x Note: downsampling nearest-300x linear(align_corners=False) recovers exact
        // frame values f0_80hz!
        let mut phase_low = vec![0.0f64; t_f0 * 9];
        for h in 0..9 {
            let mult = (h + 1) as f64;
            let mut acc = 0.0f64;
            for t in 0..t_f0 {
                let mut rad = (f64::from(f0_80hz[t]) * mult / 24_000.0).rem_euclid(1.0);
                if t == 0 {
                    rad += f64::from(rand_ini[h]);
                }
                acc += rad;
                phase_low[t * 9 + h] = acc * 2.0 * std::f64::consts::PI * GEN_UPSAMPLE_TOTAL as f64;
            }
        }

        // Upsample phase_low linearly (align_corners=False) and mix 9 harmonics via
        // m_source.l_linear + tanh
        let mut har_wav = vec![0.0f32; n_wav];
        let scale_f = GEN_UPSAMPLE_TOTAL as f64;
        for (s, dst) in har_wav.iter_mut().enumerate() {
            let t_uv = s / GEN_UPSAMPLE_TOTAL;
            let uv = if f0_80hz[t_uv] > 10.0 { 1.0f32 } else { 0.0f32 };
            let noise_std = if uv > 0.5 { 0.003f32 } else { 0.1f32 / 3.0 };
            let src_pos = ((s as f64 + 0.5) / scale_f - 0.5).clamp(0.0, (t_f0 - 1) as f64);
            let t0 = src_pos.floor() as usize;
            let t1 = (t0 + 1).min(t_f0 - 1);
            let frac = src_pos - t0 as f64;

            let mut acc = self.decoder.generator.source_b;
            for h in 0..9 {
                let p = phase_low[t0 * 9 + h] * (1.0 - frac) + phase_low[t1 * 9 + h] * frac;
                let sine = (p.sin() as f32) * 0.1 * uv;
                let n = if seed == Some(0) {
                    0.0
                } else {
                    rng.next_normal() * noise_std
                };
                acc += self.decoder.generator.source_w[h] * (sine + n);
            }
            *dst = acc.tanh();
        }
        self.stft_20_mag_phase(&har_wav)
    }

    fn stft_20_mag_phase(&self, wav: &[f32]) -> Vec<f32> {
        let pad = GEN_NFFT / 2; // 10
        let n_wav = wav.len();
        let n_frames = n_wav / GEN_HOP + 1;
        let mut out = vec![0.0f32; n_frames * (GEN_NFREQ * 2)];
        let get_reflected = |idx: isize| -> f32 {
            let i = if idx < 0 {
                (-idx) as usize
            } else if idx >= n_wav as isize {
                (2 * (n_wav as isize - 1) - idx).max(0) as usize
            } else {
                idx as usize
            };
            wav[i.min(n_wav - 1)]
        };
        let mut frame = [0.0f32; GEN_NFFT];
        for t in 0..n_frames {
            let start = (t * GEN_HOP) as isize - pad as isize;
            for n in 0..GEN_NFFT {
                frame[n] = get_reflected(start + n as isize) * self.decoder.generator.win20[n];
            }
            let base = t * (GEN_NFREQ * 2);
            for k in 0..GEN_NFREQ {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..GEN_NFFT {
                    re += frame[n] * self.decoder.generator.dft_cos[k][n];
                    im -= frame[n] * self.decoder.generator.dft_sin[k][n];
                }
                out[base + k] = (re * re + im * im).sqrt();
                out[base + GEN_NFREQ + k] = im.atan2(re);
            }
        }
        out
    }

    fn istft_20(&self, spec_raw: &[f32], n_frames: usize) -> Vec<f32> {
        let pad = GEN_NFFT / 2;
        let full_len = (n_frames - 1) * GEN_HOP + GEN_NFFT;
        let mut wav_acc = vec![0.0f32; full_len];
        let mut win_acc = vec![0.0f32; full_len];
        let inv_n = 1.0 / GEN_NFFT as f32;

        for t in 0..n_frames {
            let row = &spec_raw[t * 22..(t + 1) * 22];
            let mut re = [0.0f32; GEN_NFREQ];
            let mut im = [0.0f32; GEN_NFREQ];
            for k in 0..GEN_NFREQ {
                let mag = row[k].clamp(-20.0, 20.0).exp();
                let ph = row[GEN_NFREQ + k].sin();
                re[k] = mag * ph.cos();
                im[k] = mag * ph.sin();
            }
            let pos = t * GEN_HOP;
            for n in 0..GEN_NFFT {
                let mut val =
                    re[0] + re[GEN_NFREQ - 1] * self.decoder.generator.dft_cos[GEN_NFREQ - 1][n];
                for k in 1..(GEN_NFREQ - 1) {
                    val += 2.0
                        * (re[k] * self.decoder.generator.dft_cos[k][n]
                            - im[k] * self.decoder.generator.dft_sin[k][n]);
                }
                val *= inv_n;
                let w = self.decoder.generator.win20[n];
                wav_acc[pos + n] += val * w;
                win_acc[pos + n] += w * w;
            }
        }
        let out_len = full_len.saturating_sub(2 * pad);
        let mut out = vec![0.0f32; out_len];
        for i in 0..out_len {
            let d = win_acc[i + pad];
            out[i] = if d > 1e-8 { wav_acc[i + pad] / d } else { 0.0 };
        }
        out
    }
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

struct LcgRng(u64);
impl LcgRng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u01(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_u01().max(1e-7);
        let u2 = self.next_u01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Convenience helper loading `KokoroModel` on the default Metal GPU on macOS.
///
/// # Errors
/// Propagates device initialization and weight loading errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn load_kokoro_default(
    model_safetensors: &Path,
) -> Result<KokoroModel<crate::DefaultAudioBackend>> {
    let dev = crate::default_audio_device()?;
    KokoroModel::load(dev, model_safetensors)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::{
        utmos::load_utmos22_default,
        verify::{resample_to_16k, spectral_audit},
    };

    #[test]
    fn kokoro_golden_parity_zm057() {
        let home = std::env::var("HOME").unwrap_or_default();
        let dir = std::path::PathBuf::from(&home).join(".cache/tensa/models/kokoro-v1_1-zh");
        let model_path = dir.join("model.safetensors");
        let golden_path = dir.join("golden_zm057.safetensors");
        if !model_path.exists() || !golden_path.exists() {
            return;
        }
        let gbytes = std::fs::read(&golden_path).expect("read golden");
        let gst = SafeTensors::deserialize(&gbytes).expect("parse golden");
        let ids_view = gst.tensor("ids").expect("ids");
        let ids: Vec<i32> = ids_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        let (_, ref_s) = read_f32_tensor(&gst, "ref_s").expect("ref_s");
        let (_, f0_ref) = read_f32_tensor(&gst, "f0_pred").expect("f0_pred");
        let (_, n_ref) = read_f32_tensor(&gst, "n_pred").expect("n_pred");
        let (_, wav_ref) = read_f32_tensor(&gst, "audio").expect("audio");
        let pd_view = gst.tensor("pred_dur").expect("pred_dur");
        let dur_ref: Vec<usize> = pd_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as usize)
            .collect();

        let t0 = std::time::Instant::now();
        let model = load_kokoro_default(&model_path).expect("load kokoro");
        eprintln!(
            "Kokoro loaded on Metal in {:.2}s",
            t0.elapsed().as_secs_f32()
        );

        let t1 = std::time::Instant::now();
        let (wav, pros) = model
            .synthesize_tokens(&ids, &ref_s, 1.0, Some(0))
            .expect("synth");
        eprintln!(
            "Kokoro Metal synth {} samples ({:.2}s audio) in {:.1} ms!",
            wav.len(),
            wav.len() as f32 / 24_000.0,
            t1.elapsed().as_secs_f32() * 1000.0
        );

        assert_eq!(pros.pred_dur, dur_ref, "pred_dur exact match");
        let f0_mae: f32 = pros
            .f0
            .iter()
            .zip(&f0_ref)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / f0_ref.len() as f32;
        let n_mae: f32 = pros
            .n
            .iter()
            .zip(&n_ref)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / n_ref.len() as f32;
        eprintln!(
            "Kokoro parity: pred_dur EXACT, f0_mae={f0_mae:.5}, n_mae={n_mae:.5}, wav_len={} vs {}",
            wav.len(),
            wav_ref.len()
        );
        assert!(f0_mae < 0.5, "f0_mae too high: {f0_mae}");
        assert!(n_mae < 0.05, "n_mae too high: {n_mae}");
        assert_eq!(wav.len(), wav_ref.len(), "wav len match");

        let sp_rust = spectral_audit(&wav, 24_000);
        let sp_ref = spectral_audit(&wav_ref, 24_000);
        eprintln!(
            "Spectral: rust(rms={:.3}, cent={:.0}Hz, spike={:.1}dB, df={:.3}) vs ref(rms={:.3}, \
             cent={:.0}Hz, spike={:.1}dB, df={:.3})",
            sp_rust.rms,
            sp_rust.cent_hz,
            sp_rust.max_spike_db,
            sp_rust.df_sharp,
            sp_ref.rms,
            sp_ref.cent_hz,
            sp_ref.max_spike_db,
            sp_ref.df_sharp
        );

        let utmos_p =
            std::path::PathBuf::from(&home).join(".cache/tensa/models/utmos22_strong.safetensors");
        if utmos_p.exists() {
            let utmos = load_utmos22_default(&utmos_p).expect("load utmos");
            let u_rust = utmos
                .score_16k(&resample_to_16k(&wav, 24_000).expect("res"))
                .expect("u");
            let u_ref = utmos
                .score_16k(&resample_to_16k(&wav_ref, 24_000).expect("res"))
                .expect("u");
            eprintln!(
                "UTMOS22 parity: rust={u_rust:.4} vs ref={u_ref:.4} (diff={:.4})",
                (u_rust - u_ref).abs()
            );
            assert!(
                (u_rust - u_ref).abs() < 0.15,
                "UTMOS mismatch: rust={u_rust} ref={u_ref}"
            );
        }
    }
}
