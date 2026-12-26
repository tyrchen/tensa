//! Lance multimodal dataset loading, FP16 Kokoro frontend feature cache (`d_en + t_en`),
//! multi-domain speaker bucketing (`0=target_clean, 1=distill, 2=aux_en`), and 93.75 Hz
//! (`hop=256`) sample-exact batch / inference feature construction.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_arguments
)]

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

use half::f16;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use tensa_audio_train::{AudioTrainError, Result, VOCOS_HOP};
use tensa_data::{Dataset, LanceAudioDataset};
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    kokoro_frontend::{FrontendProsody, KOKORO_HIDDEN_D, KokoroFrontend},
    model::{IN_FEAT_DIM, N_POS_FEAT, N_PROSODY_FEAT},
};

const HOP_80HZ: usize = 300;
const CACHE_MAGIC: &[u8; 8] = b"KFCF001\0";

/// Dataset-level prosody normalization & inference calibration statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProsodyStats {
    /// Mean voiced log-F0 in training data.
    pub lf0_mean: f32,
    /// Std voiced log-F0 in training data.
    pub lf0_std: f32,
    /// Mean frame energy in training data.
    pub energy_mean: f32,
    /// Std frame energy in training data.
    pub energy_std: f32,
    /// Reference Kokoro frontend median voiced F0 (Hz) for the chosen prosody style.
    pub kokoro_f0_med_hz: f32,
    /// Reference Kokoro frontend `n` mean for z-score alignment.
    pub kokoro_n_mean: f32,
    /// Reference Kokoro frontend `n` std for z-score alignment.
    pub kokoro_n_std: f32,
    /// Target speaker median F0 (Hz) used to shift Kokoro F0 onto the target pitch register.
    pub target_f0_med_hz: f32,
}

impl Default for ProsodyStats {
    fn default() -> Self {
        Self {
            lf0_mean: 4.87,
            lf0_std: 0.25,
            energy_mean: -3.64,
            energy_std: 1.76,
            kokoro_f0_med_hz: 126.9,
            kokoro_n_mean: -2.0,
            kokoro_n_std: 1.5,
            target_f0_med_hz: 130.4,
        }
    }
}

/// One training utterance with audio, 80 Hz prosody, phoneme IDs/durations, and domain bucket.
#[derive(Debug, Clone)]
pub struct KokoroCfmClip {
    /// Unique utterance identifier.
    pub id: String,
    /// Multi-domain speaker bucket (`0=studio/voxcpm2, 1=train_v9, 2=en_kokoro`).
    pub domain_id: u32,
    /// Balanced sampling weight.
    pub weight: u32,
    /// Kokoro phoneme token IDs `[P]`.
    pub ids: Vec<i32>,
    /// 80 Hz per-token durations `[P]`.
    pub durs: Vec<u32>,
    /// Number of 80 Hz prosody frames.
    pub frames: usize,
    /// 80 Hz log-F0 `[T80]`.
    pub log_f0: Vec<f32>,
    /// 80 Hz voicing probability `[T80]`.
    pub voicing: Vec<f32>,
    /// 80 Hz log-energy `[T80]`.
    pub energy: Vec<f32>,
    /// 24 kHz mono PCM16 waveform.
    pub wav_i16: Vec<i16>,
}

/// In-memory Lance dataset for Kokoro-CFM training.
#[derive(Debug, Clone)]
pub struct KokoroCfmDataset {
    /// Unique clips loaded from Lance.
    pub clips: Vec<KokoroCfmClip>,
}

/// Compact FP16 cache of frozen Kokoro `(d_en [P, 512], t_en [P, 512])` indexed by clip ID.
#[derive(Debug, Clone)]
pub struct KokoroFeatureCache {
    /// Flattened FP16 `[P, 1024]` (`[d_en | t_en]` per token) per clip ID.
    pub by_id: HashMap<String, (usize, Vec<u16>)>,
}

impl KokoroFeatureCache {
    /// Builds and writes a compact FP16 feature cache using frozen [`KokoroFrontend`].
    ///
    /// # Errors
    /// Propagates GPU execution or file I/O errors.
    pub fn build_and_save<B: TrainBackend>(
        frontend: &KokoroFrontend<B>,
        ds: &KokoroCfmDataset,
        out_path: &Path,
    ) -> Result<Self> {
        let mut by_id = HashMap::with_capacity(ds.clips.len());
        let file = File::create(out_path)?;
        let mut w = BufWriter::new(file);
        w.write_all(CACHE_MAGIC)?;
        w.write_all(&(ds.clips.len() as u32).to_le_bytes())?;

        for (idx, clip) in ds.clips.iter().enumerate() {
            let (d_en, t_en) = frontend.encode_text(&clip.ids)?;
            let p_len = clip.ids.len();
            let mut packed = Vec::with_capacity(p_len * 2 * KOKORO_HIDDEN_D);
            for p in 0..p_len {
                for c in 0..KOKORO_HIDDEN_D {
                    packed.push(f16::from_f32(d_en[p * KOKORO_HIDDEN_D + c]).to_bits());
                }
                for c in 0..KOKORO_HIDDEN_D {
                    packed.push(f16::from_f32(t_en[p * KOKORO_HIDDEN_D + c]).to_bits());
                }
            }
            let id_bytes = clip.id.as_bytes();
            w.write_all(&(id_bytes.len() as u32).to_le_bytes())?;
            w.write_all(id_bytes)?;
            w.write_all(&(p_len as u32).to_le_bytes())?;
            let raw_bytes: Vec<u8> = packed.iter().flat_map(|&b| b.to_le_bytes()).collect();
            w.write_all(&raw_bytes)?;
            by_id.insert(clip.id.clone(), (p_len, packed));
            if (idx + 1) % 500 == 0 || idx + 1 == ds.clips.len() {
                tracing::info!(
                    "cached Kokoro frontend features {}/{}",
                    idx + 1,
                    ds.clips.len()
                );
            }
        }
        w.flush()?;
        Ok(Self { by_id })
    }

    /// Loads an existing FP16 Kokoro feature cache (`KFCF001`) from disk.
    ///
    /// # Errors
    /// Propagates file I/O or format errors.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            return Err(AudioTrainError::InvalidArg(format!(
                "invalid KokoroFeatureCache magic in {}",
                path.display()
            )));
        }
        let mut u32_buf = [0u8; 4];
        r.read_exact(&mut u32_buf)?;
        let count = u32::from_le_bytes(u32_buf) as usize;
        let mut by_id = HashMap::with_capacity(count);
        for _ in 0..count {
            r.read_exact(&mut u32_buf)?;
            let id_len = u32::from_le_bytes(u32_buf) as usize;
            let mut id_bytes = vec![0u8; id_len];
            r.read_exact(&mut id_bytes)?;
            let id = String::from_utf8(id_bytes)
                .map_err(|e| AudioTrainError::InvalidArg(format!("utf8 clip id: {e}")))?;
            r.read_exact(&mut u32_buf)?;
            let p_len = u32::from_le_bytes(u32_buf) as usize;
            let n_vals = p_len * 2 * KOKORO_HIDDEN_D;
            let mut raw = vec![0u8; n_vals * 2];
            r.read_exact(&mut raw)?;
            let packed: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            by_id.insert(id, (p_len, packed));
        }
        Ok(Self { by_id })
    }
}

/// Classifies clip ID into `(domain_id, sampling_weight)` for multi-domain speaker isolation.
#[must_use]
pub fn classify_domain_and_weight(id: &str) -> (u32, u32) {
    if id.starts_with("studio_") {
        (0, 6)
    } else if id.starts_with("voxcpm2_en") {
        (0, 10)
    } else if id.starts_with("voxcpm2_") {
        (0, 4)
    } else if id.starts_with("en_") {
        (2, 2)
    } else {
        (1, 1)
    }
}

impl KokoroCfmDataset {
    /// Loads a `LanceAudioDataset` URI (local path, `s3://`, or `hf://`).
    ///
    /// # Errors
    /// Propagates Lance open or column read errors.
    pub fn load_lance(uri: &str) -> Result<Self> {
        let lance_ds = LanceAudioDataset::open(uri)
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance open {uri}: {e}")))?;
        let n = lance_ds.len();
        if n == 0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "empty Lance dataset: {uri}"
            )));
        }
        let all_idx: Vec<usize> = (0..n).collect();
        let records = lance_ds
            .take_batch(&all_idx)
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance take_batch: {e}")))?;
        let lf0s = lance_ds
            .read_f32_list_column("log_f0", &all_idx)
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance log_f0: {e}")))?;
        let vois = lance_ds
            .read_f32_list_column("voicing", &all_idx)
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance voicing: {e}")))?;
        let energies = lance_ds
            .read_f32_list_column("energy", &all_idx)
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance energy: {e}")))?;

        let mut clips = Vec::with_capacity(n);
        for i in 0..n {
            let rec = &records[i];
            let frames = lf0s[i].len().min(vois[i].len()).min(energies[i].len());
            if rec.phoneme_ids.is_empty()
                || rec.phoneme_ids.len() != rec.durations.len()
                || frames < 8
                || rec.wav_pcm16.len() < 2048
            {
                continue;
            }
            let (domain_id, weight) = classify_domain_and_weight(&rec.id);
            clips.push(KokoroCfmClip {
                id: rec.id.clone(),
                domain_id,
                weight,
                ids: rec.phoneme_ids.clone(),
                durs: rec.durations.iter().map(|&d| d.max(1) as u32).collect(),
                frames,
                log_f0: lf0s[i][..frames].to_vec(),
                voicing: vois[i][..frames].to_vec(),
                energy: energies[i][..frames].to_vec(),
                wav_i16: rec.wav_pcm16.clone(),
            });
        }
        if clips.is_empty() {
            return Err(AudioTrainError::InvalidArg(
                "no valid clips loaded from Lance dataset".to_owned(),
            ));
        }
        Ok(Self { clips })
    }

    /// Splits dataset strictly by unique clip ID into `(weighted_train_indices,
    /// unique_val_indices)`.
    #[must_use]
    pub fn split_by_id(&self, val_fraction: f32, seed: u64) -> (Vec<usize>, Vec<usize>) {
        let n = self.clips.len();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut rng = StdRng::seed_from_u64(seed);
        perm.shuffle(&mut rng);
        let n_val = ((n as f32 * val_fraction) as usize).clamp(1, n.saturating_sub(1).max(1));
        let val_set: HashSet<usize> = perm[..n_val].iter().copied().collect();
        let mut train_w = Vec::new();
        let mut val_u = Vec::with_capacity(n_val);
        for (i, clip) in self.clips.iter().enumerate() {
            if val_set.contains(&i) {
                val_u.push(i);
            } else {
                for _ in 0..clip.weight.max(1) {
                    train_w.push(i);
                }
            }
        }
        (train_w, val_u)
    }

    /// Computes training-set prosody normalization statistics.
    #[must_use]
    pub fn compute_prosody_stats(&self, indices: &[usize]) -> ProsodyStats {
        let mut lf0_sum = 0.0_f64;
        let mut lf0_sq = 0.0_f64;
        let mut lf0_n = 0_u64;
        let mut eng_sum = 0.0_f64;
        let mut eng_sq = 0.0_f64;
        let mut eng_n = 0_u64;
        for &idx in indices {
            let c = &self.clips[idx];
            for t in 0..c.frames {
                if c.voicing[t] > 0.5 && c.log_f0[t].is_finite() {
                    let v = f64::from(c.log_f0[t]);
                    lf0_sum += v;
                    lf0_sq += v * v;
                    lf0_n += 1;
                }
                if c.energy[t].is_finite() {
                    let e = f64::from(c.energy[t]);
                    eng_sum += e;
                    eng_sq += e * e;
                    eng_n += 1;
                }
            }
        }
        let lf0_mean = if lf0_n > 0 {
            (lf0_sum / lf0_n as f64) as f32
        } else {
            4.87
        };
        let lf0_std = if lf0_n > 1 {
            ((lf0_sq / lf0_n as f64 - f64::from(lf0_mean).powi(2))
                .max(0.0)
                .sqrt() as f32)
                .max(0.05)
        } else {
            0.25
        };
        let energy_mean = if eng_n > 0 {
            (eng_sum / eng_n as f64) as f32
        } else {
            -3.64
        };
        let energy_std = if eng_n > 1 {
            ((eng_sq / eng_n as f64 - f64::from(energy_mean).powi(2))
                .max(0.0)
                .sqrt() as f32)
                .max(0.1)
        } else {
            1.76
        };
        ProsodyStats {
            lf0_mean,
            lf0_std,
            energy_mean,
            energy_std,
            ..ProsodyStats::default()
        }
    }
}

/// Proportionally rescales per-token durations to exact 93.75 Hz (`hop=256`) frame count
/// `T_93 = wav_len / 256 + 1`, preserving exact sum.
#[must_use]
pub fn rescale_durs_to_hop256(durs: &[u32], wav_len: usize) -> Vec<u32> {
    let target_total = (wav_len / VOCOS_HOP + 1).max(durs.len());
    let src_total: usize = durs.iter().map(|&d| d.max(1) as usize).sum();
    if src_total == 0 || durs.is_empty() {
        return vec![1; durs.len()];
    }
    let scale = target_total as f64 / src_total as f64;
    let mut out = Vec::with_capacity(durs.len());
    let mut cum_src = 0.0_f64;
    let mut cum_dst = 0usize;
    let n = durs.len();
    for (i, &d) in durs.iter().enumerate() {
        cum_src += (d.max(1) as f64) * scale;
        let rem = n - 1 - i;
        let target_end = if i + 1 == n {
            target_total
        } else {
            (cum_src.round() as usize)
                .max(cum_dst + 1)
                .min(target_total.saturating_sub(rem))
        };
        let dur = target_end.saturating_sub(cum_dst).max(1);
        out.push(dur as u32);
        cum_dst += dur;
    }
    out
}

/// Computes per-frame phoneme index and 6 positional features for `[start .. start + avail)`.
#[must_use]
pub fn frame_positions(durs: &[u32], start: usize, avail: usize) -> (Vec<usize>, Vec<f32>) {
    let mut cum = Vec::with_capacity(durs.len() + 1);
    cum.push(0usize);
    for &d in durs {
        cum.push(cum.last().copied().unwrap_or(0) + d.max(1) as usize);
    }
    let mut phon = Vec::with_capacity(avail);
    let mut pos = Vec::with_capacity(avail * N_POS_FEAT);
    let mut idx = 0usize;
    for t in 0..avail {
        let frame = start + t;
        while idx + 1 < durs.len() && cum[idx + 1] <= frame {
            idx += 1;
        }
        let dur_f = durs[idx].max(1) as f32;
        let j = frame.saturating_sub(cum[idx]) as f32;
        let frac = (j / dur_f).clamp(0.0, 1.0);
        let pos_start = (j / 10.0).clamp(0.0, 1.0);
        let pos_end = ((dur_f - 1.0 - j) / 10.0).clamp(0.0, 1.0);
        let log_dur = dur_f.ln();
        let stream_pos = (frame as f32 / 300.0).tanh();
        phon.push(idx);
        pos.extend_from_slice(&[frac, frac * frac, pos_start, pos_end, log_dur, stream_pos]);
    }
    (phon, pos)
}

fn write_prosody_12(
    dst: &mut [f32],
    lf0_n: f32,
    voi: f32,
    eng_n: f32,
    delta_lf0: f32,
    drop_prosody: bool,
) {
    if drop_prosody {
        dst[..N_PROSODY_FEAT].fill(0.0);
        return;
    }
    let f1 = lf0_n;
    let f2 = lf0_n * 2.0;
    let f4 = lf0_n * 4.0;
    let f8 = lf0_n * 8.0;
    dst[0] = lf0_n;
    dst[1] = f1.sin();
    dst[2] = f1.cos();
    dst[3] = f2.sin();
    dst[4] = f2.cos();
    dst[5] = f4.sin();
    dst[6] = f4.cos();
    dst[7] = f8.sin();
    dst[8] = f8.cos();
    dst[9] = voi;
    dst[10] = eng_n;
    dst[11] = delta_lf0;
}

/// GPU-resident training batch for [`crate::KokoroCfmModel`].
#[derive(Debug)]
pub struct TrainingBatch<B: PrimBackend> {
    /// Batch size `B`.
    pub batch_size: usize,
    /// Frame count `T` at 93.75 Hz.
    pub t_use: usize,
    /// Input per-frame conditioning `[B, T, IN_FEAT_DIM]`.
    pub feat: Tensor<B>,
    /// Multi-domain speaker IDs `[B]` (`I32`).
    pub domain_ids: Tensor<B>,
    /// Frame validity mask `[B, T]`.
    pub f_mask: Tensor<B>,
    /// Aligned 24 kHz waveform `[B, (T - 1) * 256]`.
    pub wav: Tensor<B>,
}

/// Builds a sample-exact 93.75 Hz training batch aligned with `Vocos24k::extract_mel`.
///
/// # Errors
/// Propagates missing cache entry or tensor upload errors.
pub fn build_batch<B: PrimBackend>(
    dev: &Device<B>,
    ds: &KokoroCfmDataset,
    cache: &KokoroFeatureCache,
    stats: &ProsodyStats,
    clip_indices: &[usize],
    crop_frames: usize,
    prosody_drop_prob: f32,
    rng: &mut StdRng,
) -> Result<TrainingBatch<B>> {
    let bsz = clip_indices.len();
    if bsz == 0 {
        return Err(AudioTrainError::InvalidArg("empty batch".to_owned()));
    }
    let mut d93_all = Vec::with_capacity(bsz);
    let mut starts = Vec::with_capacity(bsz);
    let mut avails = Vec::with_capacity(bsz);
    for &idx in clip_indices {
        let c = &ds.clips[idx];
        let d93 = rescale_durs_to_hop256(&c.durs, c.wav_i16.len());
        let max_t = (c.wav_i16.len() / VOCOS_HOP + 1).min(d93.iter().map(|&d| d as usize).sum());
        let start = if max_t > crop_frames {
            rng.random_range(0..=(max_t - crop_frames))
        } else {
            0
        };
        let avail = crop_frames.min(max_t.saturating_sub(start));
        d93_all.push(d93);
        starts.push(start);
        avails.push(avail);
    }
    let t_use = avails
        .iter()
        .copied()
        .min()
        .unwrap_or(0)
        .clamp(8, crop_frames);
    let wav_len = (t_use - 1) * VOCOS_HOP;

    let mut feat_v = vec![0.0_f32; bsz * t_use * IN_FEAT_DIM];
    let mut dom_v = vec![0_i32; bsz];
    let mut f_mask_v = vec![0.0_f32; bsz * t_use];
    let mut wav_v = vec![0.0_f32; bsz * wav_len];
    let text_dim = 2 * KOKORO_HIDDEN_D;

    for (bi, &idx) in clip_indices.iter().enumerate() {
        let c = &ds.clips[idx];
        let (p_cached, packed) = cache.by_id.get(&c.id).ok_or_else(|| {
            AudioTrainError::InvalidArg(format!("clip '{}' missing from KokoroFeatureCache", c.id))
        })?;
        dom_v[bi] = c.domain_id as i32;
        let start = starts[bi];
        let avail = avails[bi].min(t_use);
        let (phon, pos_f) = frame_positions(&d93_all[bi], start, avail);
        let drop_prosody = rng.random_range(0.0_f32..1.0_f32) < prosody_drop_prob;
        let lf0_jitter: f32 = rng.random_range(-0.02_f32..0.02_f32);
        let max_f80 = c.frames.saturating_sub(1);
        let mut prev_lf0_n = 0.0_f32;

        for t in 0..avail {
            f_mask_v[bi * t_use + t] = 1.0;
            let dst =
                &mut feat_v[(bi * t_use + t) * IN_FEAT_DIM..(bi * t_use + t + 1) * IN_FEAT_DIM];
            let p_idx = phon[t].min(p_cached.saturating_sub(1));
            let src_p = &packed[p_idx * text_dim..(p_idx + 1) * text_dim];
            for (k, &bits) in src_p.iter().enumerate() {
                dst[k] = f16::from_bits(bits).to_f32();
            }
            dst[text_dim..text_dim + N_POS_FEAT]
                .copy_from_slice(&pos_f[t * N_POS_FEAT..(t + 1) * N_POS_FEAT]);

            let f80_pos = ((start + t) as f32 * (VOCOS_HOP as f32 / HOP_80HZ as f32))
                .clamp(0.0, max_f80 as f32);
            let i0 = (f80_pos.floor() as usize).min(max_f80);
            let i1 = (i0 + 1).min(max_f80);
            let w1 = f80_pos - i0 as f32;
            let w0 = 1.0 - w1;
            let lf0 = c.log_f0[i0] * w0 + c.log_f0[i1] * w1;
            let voi = if (c.voicing[i0] * w0 + c.voicing[i1] * w1) >= 0.5 {
                1.0_f32
            } else {
                0.0_f32
            };
            let eng = c.energy[i0] * w0 + c.energy[i1] * w1;
            let lf0_n = if voi > 0.5 {
                ((lf0 - stats.lf0_mean) / stats.lf0_std + lf0_jitter).clamp(-4.0, 4.0)
            } else {
                0.0
            };
            let eng_n = ((eng - stats.energy_mean) / stats.energy_std).clamp(-4.0, 4.0);
            let delta = if t > 0 && voi > 0.5 {
                (lf0_n - prev_lf0_n).clamp(-2.0, 2.0)
            } else {
                0.0
            };
            prev_lf0_n = lf0_n;
            write_prosody_12(
                &mut dst[text_dim + N_POS_FEAT..],
                lf0_n,
                voi,
                eng_n,
                delta,
                drop_prosody,
            );
        }

        let s0 = start * VOCOS_HOP;
        let dst_w = &mut wav_v[bi * wav_len..(bi + 1) * wav_len];
        let copy_n = wav_len.min(c.wav_i16.len().saturating_sub(s0));
        for i in 0..copy_n {
            dst_w[i] = f32::from(c.wav_i16[s0 + i]) / 32768.0;
        }
    }

    Ok(TrainingBatch {
        batch_size: bsz,
        t_use,
        feat: Tensor::from_slice_f32(dev, &feat_v, [bsz, t_use, IN_FEAT_DIM])?,
        domain_ids: Tensor::from_slice_i32(dev, &dom_v, [bsz])?,
        f_mask: Tensor::from_slice_f32(dev, &f_mask_v, [bsz, t_use])?,
        wav: Tensor::from_slice_f32(dev, &wav_v, [bsz, wav_len])?,
    })
}

/// Converts [`FrontendProsody`] (from frozen `KokoroFrontend::predict_prosody`) into `[1, T_93,
/// IN_FEAT_DIM]` calibrated to match training-set F0/energy distributions.
///
/// # Errors
/// Propagates tensor upload errors.
pub fn build_inference_features<B: PrimBackend>(
    dev: &Device<B>,
    prosody: &FrontendProsody,
    stats: &ProsodyStats,
    f0_scale: f32,
) -> Result<Tensor<B>> {
    let total_samples = prosody.l_frames * 600;
    let durs_80: Vec<u32> = prosody
        .pred_dur
        .iter()
        .map(|&d| (d.max(1) * 2) as u32)
        .collect();
    let d93 = rescale_durs_to_hop256(&durs_80, total_samples);
    let t_93: usize = d93.iter().map(|&d| d as usize).sum();
    let (phon, pos_f) = frame_positions(&d93, 0, t_93);

    // Align Kokoro predicted F0 register to target speaker median F0 (preserving utterance contour)
    let log_shift = (stats.target_f0_med_hz.max(50.0) / stats.kokoro_f0_med_hz.max(50.0)).ln();
    let n_f80 = prosody.f0.len().min(prosody.n.len());
    let max_f80 = n_f80.saturating_sub(1);
    let text_dim = 2 * KOKORO_HIDDEN_D;
    let mut feat_v = vec![0.0_f32; t_93 * IN_FEAT_DIM];
    let mut prev_lf0_n = 0.0_f32;

    for t in 0..t_93 {
        let dst = &mut feat_v[t * IN_FEAT_DIM..(t + 1) * IN_FEAT_DIM];
        let p = phon[t].min(prosody.pred_dur.len().saturating_sub(1));
        dst[..KOKORO_HIDDEN_D]
            .copy_from_slice(&prosody.d_en[p * KOKORO_HIDDEN_D..(p + 1) * KOKORO_HIDDEN_D]);
        dst[KOKORO_HIDDEN_D..text_dim]
            .copy_from_slice(&prosody.t_en[p * KOKORO_HIDDEN_D..(p + 1) * KOKORO_HIDDEN_D]);
        dst[text_dim..text_dim + N_POS_FEAT]
            .copy_from_slice(&pos_f[t * N_POS_FEAT..(t + 1) * N_POS_FEAT]);

        let f80_pos = (t as f32 * (VOCOS_HOP as f32 / HOP_80HZ as f32)).clamp(0.0, max_f80 as f32);
        let i0 = (f80_pos.floor() as usize).min(max_f80);
        let i1 = (i0 + 1).min(max_f80);
        let w1 = f80_pos - i0 as f32;
        let w0 = 1.0 - w1;
        let f0_hz = prosody.f0[i0] * w0 + prosody.f0[i1] * w1;
        let n_val = prosody.n[i0] * w0 + prosody.n[i1] * w1;

        let voi = if f0_hz > 40.0 { 1.0_f32 } else { 0.0_f32 };
        let lf0_n = if voi > 0.5 {
            let lf0_cal = f0_hz.max(40.0).ln() + log_shift;
            (((lf0_cal - stats.lf0_mean) * f0_scale) / stats.lf0_std).clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let eng_n = ((n_val - stats.kokoro_n_mean) / stats.kokoro_n_std.max(0.1)).clamp(-4.0, 4.0);
        let delta = if t > 0 && voi > 0.5 {
            (lf0_n - prev_lf0_n).clamp(-2.0, 2.0)
        } else {
            0.0
        };
        prev_lf0_n = lf0_n;
        write_prosody_12(
            &mut dst[text_dim + N_POS_FEAT..],
            lf0_n,
            voi,
            eng_n,
            delta,
            false,
        );
    }

    Ok(Tensor::from_slice_f32(
        dev,
        &feat_v,
        [1, t_93, IN_FEAT_DIM],
    )?)
}
