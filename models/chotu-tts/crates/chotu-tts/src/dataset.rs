//! Columnar Lance dataset & 80 Hz cropped batch builder for `Chotu-TTS v0.3` training.
//!
//! Stores 24 kHz PCM16 waveforms alongside pre-extracted 80 Hz acoustic features (`mcep[48]`,
//! `bap[5]`, `log_f0`, `voicing`, `energy`), aligned phoneme IDs, and integer 80 Hz durations in
//! one O(1) random-access Lance dataset, with Gate-0 startup corpus hygiene assertions.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use arrow_array::{
    Array, ArrayRef, Float32Array, Int16Array, Int32Array, ListArray, RecordBatch,
    RecordBatchIterator, StringArray, UInt32Array,
    builder::{Float32Builder, Int16Builder, Int32Builder, ListBuilder},
};
use arrow_schema::{DataType, Field, Schema};
use rand::Rng;
use tensa_audio_train::{AudioTrainError, Result};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::config::{HOP_80HZ, N_BAP, N_LATENT, N_MCEP, N_POS_FEAT};

/// One aligned 80 Hz acoustic utterance stored in Lance or in memory.
#[derive(Debug, Clone)]
pub struct ChotuSample {
    /// Unique stable clip ID.
    pub id: String,
    /// Raw transcript text.
    pub text: String,
    /// Language tag (`"zh"`, `"en"`, `"mix"`).
    pub lang: String,
    /// Speaker/voice name (e.g. `"af_heart"` or `"zh_f01"`).
    pub speaker: String,
    /// Speaker index into `voice_table`.
    pub spk_id: u32,
    /// Normalized 24 kHz mono PCM16 waveform.
    pub wav_pcm16: Vec<i16>,
    /// Phoneme token IDs `[P]` (including BOS/EOS `0`).
    pub ids: Vec<i32>,
    /// Per-phoneme 80 Hz frame durations `[P]` (`sum == n_frames`).
    pub durs: Vec<i32>,
    /// Flattened `[T, 48]` mel-cepstrum.
    pub mcep: Vec<f32>,
    /// Flattened `[T, 5]` band aperiodicity.
    pub bap: Vec<f32>,
    /// Interpolated log-F0 `[T]`.
    pub log_f0: Vec<f32>,
    /// Voicing flags `[T]` (`0.0` / `1.0`).
    pub voicing: Vec<f32>,
    /// Corpus-normalized 80 Hz log-RMS energy `[T]`.
    pub energy: Vec<f32>,
    /// Optional teacher-distilled 32-dim latent `[T, 32]` (empty when unavailable).
    pub latent: Vec<f32>,
}

impl ChotuSample {
    /// Number of aligned 80 Hz frames (`T`).
    #[must_use]
    pub fn n_frames(&self) -> usize {
        self.log_f0
            .len()
            .min(self.voicing.len())
            .min(self.energy.len())
            .min(self.mcep.len() / N_MCEP)
            .min(self.bap.len() / N_BAP)
    }

    /// Decodes PCM16 waveform to FP32 in `[-1.0, 1.0]`.
    #[must_use]
    pub fn wav_f32(&self) -> Vec<f32> {
        let inv = 1.0_f32 / 32_767.0;
        self.wav_pcm16.iter().map(|&v| f32::from(v) * inv).collect()
    }

    /// Encodes normalized FP32 samples into clipping-safe PCM16.
    #[must_use]
    pub fn pcm16_from_f32(samples: &[f32]) -> Vec<i16> {
        let peak = samples.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = if peak > 1.0 { 0.999 / peak } else { 1.0 };
        samples
            .iter()
            .map(|&v| ((v * scale).clamp(-1.0, 1.0) * 32_767.0).round() as i16)
            .collect()
    }
}

/// Gate-0 corpus summary verified before training begins.
#[derive(Debug, Clone)]
pub struct CorpusHygieneReport {
    /// Total valid clips.
    pub total_clips: usize,
    /// Total audio hours at 80 Hz.
    pub total_hours: f32,
    /// Clip count per language tag.
    pub per_lang: BTreeMap<String, usize>,
    /// Clip count per speaker ID.
    pub per_spk: BTreeMap<u32, usize>,
    /// Mean voiced frame fraction across the corpus.
    pub voiced_fraction: f32,
}

/// Validates Gate-0 corpus invariants (non-empty, finite features, duration-frame alignment,
/// valid vocab/speaker bounds) and returns a summary report.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] on any corrupt or out-of-bounds record.
pub fn assert_corpus_hygiene(
    samples: &[ChotuSample],
    vocab_size: usize,
    num_speakers: usize,
) -> Result<CorpusHygieneReport> {
    if samples.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "Gate-0 failed: dataset is empty".into(),
        ));
    }
    let mut per_lang = BTreeMap::new();
    let mut per_spk = BTreeMap::new();
    let mut total_frames = 0usize;
    let mut voiced_frames = 0usize;

    for s in samples {
        let t = s.n_frames();
        if t < 4 || s.ids.is_empty() || s.ids.len() != s.durs.len() {
            return Err(AudioTrainError::InvalidArg(format!(
                "Gate-0 failed on `{}`: invalid frames={t}, ids={}, durs={}",
                s.id,
                s.ids.len(),
                s.durs.len()
            )));
        }
        if (s.spk_id as usize) >= num_speakers {
            return Err(AudioTrainError::InvalidArg(format!(
                "Gate-0 failed on `{}`: spk_id {} >= num_speakers {num_speakers}",
                s.id, s.spk_id
            )));
        }
        for &id in &s.ids {
            if id < 0 || (id as usize) >= vocab_size {
                return Err(AudioTrainError::InvalidArg(format!(
                    "Gate-0 failed on `{}`: token id {id} outside 0..{vocab_size}",
                    s.id
                )));
            }
        }
        let dur_sum: i64 = s.durs.iter().map(|&d| i64::from(d.max(1))).sum();
        if (dur_sum - t as i64).abs() > 2 {
            return Err(AudioTrainError::InvalidArg(format!(
                "Gate-0 failed on `{}`: sum(durs)={dur_sum} != n_frames={t}",
                s.id
            )));
        }
        let all_finite = s.mcep.iter().all(|v| v.is_finite())
            && s.bap.iter().all(|v| v.is_finite())
            && s.log_f0.iter().all(|v| v.is_finite())
            && s.voicing.iter().all(|v| v.is_finite())
            && s.energy.iter().all(|v| v.is_finite());
        if !all_finite {
            return Err(AudioTrainError::InvalidArg(format!(
                "Gate-0 failed on `{}`: non-finite feature values",
                s.id
            )));
        }
        *per_lang.entry(s.lang.clone()).or_insert(0) += 1;
        *per_spk.entry(s.spk_id).or_insert(0) += 1;
        total_frames += t;
        voiced_frames += s.voicing.iter().filter(|&&v| v > 0.5).count();
    }

    Ok(CorpusHygieneReport {
        total_clips: samples.len(),
        total_hours: total_frames as f32 / (80.0 * 3600.0),
        per_lang,
        per_spk,
        voiced_fraction: voiced_frames as f32 / total_frames.max(1) as f32,
    })
}

/// Exact host implementation of upstream `training/dataset.py::frame_positions`.
#[must_use]
pub fn frame_positions(durs: &[i32], start: usize, n_frames: usize) -> (Vec<i32>, Vec<f32>) {
    let mut ends = Vec::with_capacity(durs.len());
    let mut starts = Vec::with_capacity(durs.len());
    let mut acc = 0usize;
    for &raw_d in durs {
        let d = raw_d.max(1) as usize;
        starts.push(acc);
        acc += d;
        ends.push(acc);
    }
    let last_p = durs.len().saturating_sub(1);
    let mut phon = Vec::with_capacity(n_frames);
    let mut pos = Vec::with_capacity(n_frames * N_POS_FEAT);
    for off in 0..n_frames {
        let frame = start + off;
        let p = ends.partition_point(|&e| e <= frame).min(last_p);
        let j = frame.saturating_sub(starts[p]) as f32;
        let dur_f = durs[p].max(1) as f32;
        let frac = if dur_f > 1.0 {
            j / (dur_f - 1.0).max(1.0)
        } else {
            0.5
        };
        let pos_start = j.min(10.0) / 10.0;
        let pos_end = (dur_f - 1.0 - j).clamp(0.0, 10.0) / 10.0;
        let log_dur = dur_f.ln();
        let stream_pos = (frame as f32 / 300.0).tanh();
        phon.push(p as i32);
        pos.extend_from_slice(&[frac, frac * frac, pos_start, pos_end, log_dur, stream_pos]);
    }
    (phon, pos)
}

/// Cropped GPU training batch for Stages 1, 2, and 3.
#[derive(Debug)]
pub struct ChotuBatch<B: PrimBackend> {
    /// Phoneme IDs `[B, P]`.
    pub ids: Tensor<B>,
    /// Phoneme mask `[B, P]` on device.
    pub p_mask: Tensor<B>,
    /// Phoneme mask `[B * P]` on host (for sliding-window attention bias).
    pub p_mask_host: Vec<f32>,
    /// Ground-truth integer durations as f32 `[B, P]`.
    pub durs: Tensor<B>,
    /// Speaker IDs `[B]`.
    pub spk: Tensor<B>,
    /// Pre-offset flat `p2f` indices `[B * T]` indexing flattened `[B * P, C]`.
    pub p2f_flat: Tensor<B>,
    /// Positional features `[B, T, 6]`.
    pub pos: Tensor<B>,
    /// Frame mask `[B, T]` on device.
    pub f_mask: Tensor<B>,
    /// Frame mask `[B * T]` on host.
    pub f_mask_host: Vec<f32>,
    /// Minimum valid cropped frames across batch (for aligned waveform slice).
    pub t_use: usize,
    /// Ground-truth MCEP `[B, T, 48]`.
    pub mcep: Tensor<B>,
    /// Ground-truth BAP `[B, T, 5]`.
    pub bap: Tensor<B>,
    /// Ground-truth log-F0 `[B, T]`.
    pub lf0: Tensor<B>,
    /// Ground-truth voicing `[B, T]`.
    pub voi: Tensor<B>,
    /// Ground-truth energy `[B, T]`.
    pub energy: Tensor<B>,
    /// Teacher-distilled latent `[B, T, 32]` (zero where unavailable).
    pub gt_latent: Tensor<B>,
    /// Mask `[B, T]` (`1.0` where `gt_latent` comes from a teacher sample, `0.0` otherwise).
    pub latent_mask: Tensor<B>,
    /// Aligned 24 kHz ground-truth waveform `[B, t_use * 300]` (populated when `include_wav`).
    pub wav: Option<Tensor<B>>,
}

/// Builds a cropped training batch on `dev` matching upstream `build_batch` /
/// `build_vocoder_batch`.
///
/// # Errors
/// Propagates device upload errors.
pub fn build_batch<B: PrimBackend>(
    dev: &Device<B>,
    samples: &[&ChotuSample],
    crop_frames: usize,
    pad_id: i32,
    include_wav: bool,
    rng: &mut impl Rng,
) -> Result<ChotuBatch<B>> {
    let bsz = samples.len();
    let max_p = samples.iter().map(|s| s.ids.len()).max().unwrap_or(1);

    let mut ids_v = vec![pad_id; bsz * max_p];
    let mut p_mask_v = vec![0.0_f32; bsz * max_p];
    let mut durs_v = vec![1.0_f32; bsz * max_p];
    let mut spk_v = vec![0_i32; bsz];

    let mut p2f_flat_v = vec![0_i32; bsz * crop_frames];
    let mut pos_v = vec![0.0_f32; bsz * crop_frames * N_POS_FEAT];
    let mut f_mask_v = vec![0.0_f32; bsz * crop_frames];
    let mut mcep_v = vec![0.0_f32; bsz * crop_frames * N_MCEP];
    let mut bap_v = vec![1.0_f32; bsz * crop_frames * N_BAP];
    let mut lf0_v = vec![0.0_f32; bsz * crop_frames];
    let mut voi_v = vec![0.0_f32; bsz * crop_frames];
    let mut energy_v = vec![0.0_f32; bsz * crop_frames];
    let mut latent_v = vec![0.0_f32; bsz * crop_frames * N_LATENT];
    let mut latent_mask_v = vec![0.0_f32; bsz * crop_frames];
    let mut starts_v = vec![0usize; bsz];
    let mut t_use = crop_frames;

    for (bi, s) in samples.iter().enumerate() {
        let p_len = s.ids.len();
        ids_v[bi * max_p..bi * max_p + p_len].copy_from_slice(&s.ids);
        for i in 0..p_len {
            p_mask_v[bi * max_p + i] = 1.0;
            durs_v[bi * max_p + i] = s.durs[i].max(1) as f32;
        }
        spk_v[bi] = s.spk_id as i32;

        let t_len = s.n_frames();
        let start = if t_len > crop_frames {
            rng.random_range(0..=(t_len - crop_frames))
        } else {
            0
        };
        starts_v[bi] = start;
        let avail = crop_frames.min(t_len.saturating_sub(start));
        t_use = t_use.min(avail);
        if avail == 0 {
            continue;
        }
        let (phon, pos_f) = frame_positions(&s.durs, start, avail);
        let p_base = (bi * max_p) as i32;
        for f in 0..avail {
            p2f_flat_v[bi * crop_frames + f] = p_base + phon[f];
            f_mask_v[bi * crop_frames + f] = 1.0;
        }
        // Pad remaining frame slots safely inside this sample's phoneme range.
        for f in avail..crop_frames {
            p2f_flat_v[bi * crop_frames + f] = p_base;
        }
        let pos_off = bi * crop_frames * N_POS_FEAT;
        pos_v[pos_off..pos_off + avail * N_POS_FEAT].copy_from_slice(&pos_f);

        let m_dst = bi * crop_frames * N_MCEP;
        mcep_v[m_dst..m_dst + avail * N_MCEP]
            .copy_from_slice(&s.mcep[start * N_MCEP..(start + avail) * N_MCEP]);
        let b_dst = bi * crop_frames * N_BAP;
        bap_v[b_dst..b_dst + avail * N_BAP]
            .copy_from_slice(&s.bap[start * N_BAP..(start + avail) * N_BAP]);
        let f_dst = bi * crop_frames;
        lf0_v[f_dst..f_dst + avail].copy_from_slice(&s.log_f0[start..start + avail]);
        voi_v[f_dst..f_dst + avail].copy_from_slice(&s.voicing[start..start + avail]);
        energy_v[f_dst..f_dst + avail].copy_from_slice(&s.energy[start..start + avail]);
        if s.latent.len() >= (start + avail) * N_LATENT {
            let l_dst = bi * crop_frames * N_LATENT;
            latent_v[l_dst..l_dst + avail * N_LATENT]
                .copy_from_slice(&s.latent[start * N_LATENT..(start + avail) * N_LATENT]);
            for f in 0..avail {
                latent_mask_v[f_dst + f] = 1.0;
            }
        }
    }

    let wav = if include_wav && t_use > 0 {
        let wav_len = t_use * HOP_80HZ;
        let mut wav_v = vec![0.0_f32; bsz * wav_len];
        for (bi, s) in samples.iter().enumerate() {
            let wf = s.wav_f32();
            let s0 = starts_v[bi] * HOP_80HZ;
            let copy_n = wav_len.min(wf.len().saturating_sub(s0));
            if copy_n > 0 {
                wav_v[bi * wav_len..bi * wav_len + copy_n].copy_from_slice(&wf[s0..s0 + copy_n]);
            }
        }
        Some(Tensor::from_slice_f32(dev, &wav_v, [bsz, wav_len])?)
    } else {
        None
    };

    Ok(ChotuBatch {
        ids: Tensor::from_slice_i32(dev, &ids_v, [bsz, max_p])?,
        p_mask: Tensor::from_slice_f32(dev, &p_mask_v, [bsz, max_p])?,
        p_mask_host: p_mask_v,
        durs: Tensor::from_slice_f32(dev, &durs_v, [bsz, max_p])?,
        spk: Tensor::from_slice_i32(dev, &spk_v, [bsz])?,
        p2f_flat: Tensor::from_slice_i32(dev, &p2f_flat_v, [bsz * crop_frames])?,
        pos: Tensor::from_slice_f32(dev, &pos_v, [bsz, crop_frames, N_POS_FEAT])?,
        f_mask: Tensor::from_slice_f32(dev, &f_mask_v, [bsz, crop_frames])?,
        f_mask_host: f_mask_v,
        t_use,
        mcep: Tensor::from_slice_f32(dev, &mcep_v, [bsz, crop_frames, N_MCEP])?,
        bap: Tensor::from_slice_f32(dev, &bap_v, [bsz, crop_frames, N_BAP])?,
        lf0: Tensor::from_slice_f32(dev, &lf0_v, [bsz, crop_frames])?,
        voi: Tensor::from_slice_f32(dev, &voi_v, [bsz, crop_frames])?,
        energy: Tensor::from_slice_f32(dev, &energy_v, [bsz, crop_frames])?,
        gt_latent: Tensor::from_slice_f32(dev, &latent_v, [bsz, crop_frames, N_LATENT])?,
        latent_mask: Tensor::from_slice_f32(dev, &latent_mask_v, [bsz, crop_frames])?,
        wav,
    })
}

/// Computes corpus-level `(lf0_mean, lf0_std, mcep_mean[48], mcep_std[48])` across `samples`.
#[must_use]
pub fn compute_feature_stats(samples: &[ChotuSample]) -> (f32, f32, Vec<f32>, Vec<f32>) {
    let mut lf0_sum = 0.0_f64;
    let mut lf0_sq = 0.0_f64;
    let mut lf0_n = 0usize;
    let mut mcep_sum = vec![0.0_f64; N_MCEP];
    let mut mcep_sq = vec![0.0_f64; N_MCEP];
    let mut mcep_n = 0usize;

    for s in samples {
        let t = s.n_frames();
        for i in 0..t {
            if s.voicing[i] > 0.5 {
                let v = f64::from(s.log_f0[i]);
                lf0_sum += v;
                lf0_sq += v * v;
                lf0_n += 1;
            }
            for m in 0..N_MCEP {
                let v = f64::from(s.mcep[i * N_MCEP + m]);
                mcep_sum[m] += v;
                mcep_sq[m] += v * v;
            }
            mcep_n += 1;
        }
    }
    let lf0_mean = if lf0_n > 0 {
        (lf0_sum / lf0_n as f64) as f32
    } else {
        5.0
    };
    let lf0_std = if lf0_n > 1 {
        ((lf0_sq / lf0_n as f64 - f64::from(lf0_mean).powi(2))
            .max(1e-6)
            .sqrt()) as f32
    } else {
        0.35
    };
    let mcep_mean: Vec<f32> = mcep_sum
        .iter()
        .map(|&s| {
            if mcep_n > 0 {
                (s / mcep_n as f64) as f32
            } else {
                0.0
            }
        })
        .collect();
    let mcep_std: Vec<f32> = mcep_sq
        .iter()
        .zip(mcep_mean.iter())
        .map(|(&sq, &mu)| {
            if mcep_n > 1 {
                ((sq / mcep_n as f64 - f64::from(mu).powi(2))
                    .max(1e-6)
                    .sqrt()) as f32
            } else {
                1.0
            }
        })
        .collect();
    (lf0_mean, lf0_std, mcep_mean, mcep_std)
}

fn chotu_schema() -> Arc<Schema> {
    let list_i16 = |name: &str| {
        Field::new(
            name,
            DataType::List(Arc::new(Field::new("item", DataType::Int16, true))),
            false,
        )
    };
    let list_i32 = |name: &str| {
        Field::new(
            name,
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            false,
        )
    };
    let list_f32 = |name: &str| {
        Field::new(
            name,
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        )
    };
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("lang", DataType::Utf8, false),
        Field::new("speaker", DataType::Utf8, false),
        Field::new("spk_id", DataType::UInt32, false),
        list_i16("wav_pcm16"),
        list_i32("ids"),
        list_i32("durs"),
        list_f32("mcep"),
        list_f32("bap"),
        list_f32("log_f0"),
        list_f32("voicing"),
        list_f32("energy"),
        list_f32("latent"),
    ]))
}

#[cfg(feature = "cli")]
fn samples_to_batch(samples: &[ChotuSample]) -> Result<RecordBatch> {
    let ids = StringArray::from_iter_values(samples.iter().map(|s| s.id.as_str()));
    let texts = StringArray::from_iter_values(samples.iter().map(|s| s.text.as_str()));
    let langs = StringArray::from_iter_values(samples.iter().map(|s| s.lang.as_str()));
    let spks = StringArray::from_iter_values(samples.iter().map(|s| s.speaker.as_str()));
    let spk_ids = UInt32Array::from_iter_values(samples.iter().map(|s| s.spk_id));

    let mut wav_b = ListBuilder::new(Int16Builder::new());
    let mut ids_b = ListBuilder::new(Int32Builder::new());
    let mut durs_b = ListBuilder::new(Int32Builder::new());
    let mut mcep_b = ListBuilder::new(Float32Builder::new());
    let mut bap_b = ListBuilder::new(Float32Builder::new());
    let mut lf0_b = ListBuilder::new(Float32Builder::new());
    let mut voi_b = ListBuilder::new(Float32Builder::new());
    let mut eng_b = ListBuilder::new(Float32Builder::new());
    let mut lat_b = ListBuilder::new(Float32Builder::new());

    for s in samples {
        wav_b.values().append_slice(&s.wav_pcm16);
        wav_b.append(true);
        ids_b.values().append_slice(&s.ids);
        ids_b.append(true);
        durs_b.values().append_slice(&s.durs);
        durs_b.append(true);
        mcep_b.values().append_slice(&s.mcep);
        mcep_b.append(true);
        bap_b.values().append_slice(&s.bap);
        bap_b.append(true);
        lf0_b.values().append_slice(&s.log_f0);
        lf0_b.append(true);
        voi_b.values().append_slice(&s.voicing);
        voi_b.append(true);
        eng_b.values().append_slice(&s.energy);
        eng_b.append(true);
        lat_b.values().append_slice(&s.latent);
        lat_b.append(true);
    }

    let cols: Vec<ArrayRef> = vec![
        Arc::new(ids),
        Arc::new(texts),
        Arc::new(langs),
        Arc::new(spks),
        Arc::new(spk_ids),
        Arc::new(wav_b.finish()),
        Arc::new(ids_b.finish()),
        Arc::new(durs_b.finish()),
        Arc::new(mcep_b.finish()),
        Arc::new(bap_b.finish()),
        Arc::new(lf0_b.finish()),
        Arc::new(voi_b.finish()),
        Arc::new(eng_b.finish()),
        Arc::new(lat_b.finish()),
    ];
    RecordBatch::try_new(chotu_schema(), cols)
        .map_err(|e| AudioTrainError::InvalidArg(format!("arrow RecordBatch build failed: {e}")))
}

#[cfg(feature = "cli")]
fn batch_to_samples(batch: &RecordBatch) -> Result<Vec<ChotuSample>> {
    let str_col = |name: &str| -> Result<&StringArray> {
        batch
            .column_by_name(name)
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
            .ok_or_else(|| AudioTrainError::InvalidArg(format!("missing String column `{name}`")))
    };
    let list_col = |name: &str| -> Result<&ListArray> {
        batch
            .column_by_name(name)
            .and_then(|c| c.as_any().downcast_ref::<ListArray>())
            .ok_or_else(|| AudioTrainError::InvalidArg(format!("missing List column `{name}`")))
    };
    let ids = str_col("id")?;
    let texts = str_col("text")?;
    let langs = str_col("lang")?;
    let spks = str_col("speaker")?;
    let spk_ids = batch
        .column_by_name("spk_id")
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .ok_or_else(|| AudioTrainError::InvalidArg("missing UInt32 column `spk_id`".into()))?;

    let wav_l = list_col("wav_pcm16")?;
    let ids_l = list_col("ids")?;
    let durs_l = list_col("durs")?;
    let mcep_l = list_col("mcep")?;
    let bap_l = list_col("bap")?;
    let lf0_l = list_col("log_f0")?;
    let voi_l = list_col("voicing")?;
    let eng_l = list_col("energy")?;
    let lat_l = batch
        .column_by_name("latent")
        .and_then(|c| c.as_any().downcast_ref::<ListArray>());

    let get_f32 = |l: &ListArray, row: usize| -> Result<Vec<f32>> {
        let a = l.value(row);
        let arr = a
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| AudioTrainError::InvalidArg("expected Float32 list".into()))?;
        Ok(arr.values().to_vec())
    };
    let get_i32 = |l: &ListArray, row: usize| -> Result<Vec<i32>> {
        let a = l.value(row);
        let arr = a
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| AudioTrainError::InvalidArg("expected Int32 list".into()))?;
        Ok(arr.values().to_vec())
    };

    let mut out = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let wa = wav_l.value(row);
        let wav_arr = wa
            .as_any()
            .downcast_ref::<Int16Array>()
            .ok_or_else(|| AudioTrainError::InvalidArg("expected Int16 list".into()))?;
        out.push(ChotuSample {
            id: ids.value(row).to_owned(),
            text: texts.value(row).to_owned(),
            lang: langs.value(row).to_owned(),
            speaker: spks.value(row).to_owned(),
            spk_id: spk_ids.value(row),
            wav_pcm16: wav_arr.values().to_vec(),
            ids: get_i32(ids_l, row)?,
            durs: get_i32(durs_l, row)?,
            mcep: get_f32(mcep_l, row)?,
            bap: get_f32(bap_l, row)?,
            log_f0: get_f32(lf0_l, row)?,
            voicing: get_f32(voi_l, row)?,
            energy: get_f32(eng_l, row)?,
            latent: match lat_l {
                Some(l) => get_f32(l, row)?,
                None => Vec::new(),
            },
        });
    }
    Ok(out)
}

/// Writes `samples` into a Lance columnar dataset at `out_dir` (chunked for low memory usage).
///
/// # Errors
/// Propagates Lance I/O errors.
#[cfg(feature = "cli")]
pub fn write_chotu_lance(out_dir: &Path, samples: &[ChotuSample]) -> Result<()> {
    if samples.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "cannot write empty ChotuSample slice".into(),
        ));
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| AudioTrainError::InvalidArg(format!("tokio runtime failed: {e}")))?;
    let uri = out_dir.to_string_lossy().into_owned();
    let schema = chotu_schema();
    let chunk_size = 512usize;
    let batches: Vec<std::result::Result<RecordBatch, arrow_schema::ArrowError>> = samples
        .chunks(chunk_size)
        .map(|c| {
            samples_to_batch(c)
                .map_err(|e| arrow_schema::ArrowError::InvalidArgumentError(e.to_string()))
        })
        .collect();
    let reader = RecordBatchIterator::new(batches, schema);
    let params = lance::dataset::WriteParams {
        mode: lance::dataset::WriteMode::Overwrite,
        ..Default::default()
    };
    rt.block_on(async {
        lance::Dataset::write(reader, uri.as_str(), Some(params))
            .await
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance write failed: {e}")))
    })?;
    Ok(())
}

/// Reads all [`ChotuSample`] records from a Lance dataset directory (or `hf://` URI).
///
/// # Errors
/// Propagates Lance I/O or schema errors.
#[cfg(feature = "cli")]
pub fn read_chotu_lance(uri: &str) -> Result<Vec<ChotuSample>> {
    use futures_util::TryStreamExt;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| AudioTrainError::InvalidArg(format!("tokio runtime failed: {e}")))?;
    let batches: Vec<RecordBatch> = rt.block_on(async {
        let ds = lance::Dataset::open(uri)
            .await
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance open `{uri}` failed: {e}")))?;
        let mut stream = ds
            .scan()
            .try_into_stream()
            .await
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance scan failed: {e}")))?;
        let mut out = Vec::new();
        while let Some(b) = stream
            .try_next()
            .await
            .map_err(|e| AudioTrainError::InvalidArg(format!("lance batch read failed: {e}")))?
        {
            out.push(b);
        }
        Ok::<_, AudioTrainError>(out)
    })?;
    let mut samples = Vec::new();
    for b in &batches {
        samples.extend(batch_to_samples(b)?);
    }
    Ok(samples)
}
