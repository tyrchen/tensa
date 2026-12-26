//! Lance columnar dataset integration (`tensa-data::LanceAudioDataset`), zero-dependency `.npz`
//! importer, `id`-grouped train/val splitting, and Chotu-TTS 80 Hz batch builders.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde::Deserialize;
use tensa_data::{Dataset, LanceAudioDataset, LanceWriteMode, MultimodalAudioRecord};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    config::{FS, HOP_80HZ, N_POS_FEAT},
    error::{ChotuError, Result},
};

/// One utterance with 80 Hz acoustic features and 24 kHz PCM16 audio.
#[derive(Debug, Clone)]
pub struct ChotuClip {
    /// Unique utterance identifier (used for leakage-free train/val splitting).
    pub id: String,
    /// Raw transcript text (preserved in Lance for cross-architecture reuse).
    pub text: String,
    /// Sampling weight (`>= 1`) from balanced manifest aggregation.
    pub weight: u32,
    /// Speaker index.
    pub spk_id: u32,
    /// Phoneme token IDs `[P]`.
    pub ids: Vec<u32>,
    /// Per-phoneme durations in 80 Hz frames `[P]`.
    pub durs: Vec<u32>,
    /// Number of aligned 80 Hz acoustic frames `T`.
    pub frames: usize,
    /// Mel-cepstrum `[T * n_mcep]`.
    pub mcep: Vec<f32>,
    /// Band aperiodicity `[T * n_bap]`.
    pub bap: Vec<f32>,
    /// Log fundamental frequency `[T]`.
    pub log_f0: Vec<f32>,
    /// Voicing probability `[T]`.
    pub voicing: Vec<f32>,
    /// Normalized log-energy `[T]`.
    pub energy: Vec<f32>,
    /// 24 kHz mono PCM16 audio samples.
    pub wav_i16: Vec<i16>,
}

/// Complete in-memory Chotu-TTS dataset loaded from a Lance URI (local path, `s3://`, or `hf://`).
#[derive(Debug, Clone)]
pub struct ChotuDataset {
    /// Mel-cepstrum dimension (48).
    pub n_mcep: usize,
    /// Band aperiodicity dimension (5).
    pub n_bap: usize,
    /// Unique utterances.
    pub clips: Vec<ChotuClip>,
}

/// Dataset-level feature normalization statistics (`lf0` on voiced frames, `mcep` across all frames).
#[derive(Debug, Clone)]
pub struct FeatureStats {
    /// Mean log-F0 on voiced frames (`voicing > 0.5`).
    pub lf0_mean: f32,
    /// Std of log-F0 on voiced frames.
    pub lf0_std: f32,
    /// Per-bin mean MCEP `[n_mcep]`.
    pub mcep_mean: Vec<f32>,
    /// Per-bin std MCEP `[n_mcep]`.
    pub mcep_std: Vec<f32>,
}

impl ChotuDataset {
    /// Computes feature normalization statistics across the given clip indices.
    #[must_use]
    pub fn compute_stats(&self, indices: &[usize]) -> FeatureStats {
        let mut lf0_sum = 0.0_f64;
        let mut lf0_sq = 0.0_f64;
        let mut lf0_n = 0_u64;
        let mut mcep_sum = vec![0.0_f64; self.n_mcep];
        let mut mcep_sq = vec![0.0_f64; self.n_mcep];
        let mut mcep_n = 0_u64;

        for &idx in indices {
            let c = &self.clips[idx];
            for t in 0..c.frames {
                if c.voicing[t] > 0.5 {
                    let v = f64::from(c.log_f0[t]);
                    lf0_sum += v;
                    lf0_sq += v * v;
                    lf0_n += 1;
                }
                let base = t * self.n_mcep;
                for m in 0..self.n_mcep {
                    let v = f64::from(c.mcep[base + m]);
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
            let var = (lf0_sq / lf0_n as f64 - f64::from(lf0_mean).powi(2)).max(0.0);
            (var.sqrt() as f32).max(1e-3)
        } else {
            0.35
        };
        let mut mcep_mean = vec![0.0_f32; self.n_mcep];
        let mut mcep_std = vec![1.0_f32; self.n_mcep];
        if mcep_n > 0 {
            let denom = mcep_n as f64;
            for m in 0..self.n_mcep {
                let mu = mcep_sum[m] / denom;
                let var = (mcep_sq[m] / denom - mu * mu).max(0.0);
                mcep_mean[m] = mu as f32;
                mcep_std[m] = (var.sqrt() as f32).max(1e-3);
            }
        }
        FeatureStats {
            lf0_mean,
            lf0_std,
            mcep_mean,
            mcep_std,
        }
    }

    /// Splits dataset strictly by unique clip ID into `(weighted_train_indices, unique_val_indices)`.
    #[must_use]
    pub fn split_by_id(&self, val_fraction: f32, seed: u64) -> (Vec<usize>, Vec<usize>) {
        let n = self.clips.len();
        if val_fraction <= 0.0 || n < 2 {
            let all_w = self.weighted_indices(&(0..n).collect::<Vec<_>>());
            return (all_w, (0..n).collect());
        }
        let mut perm: Vec<usize> = (0..n).collect();
        let mut rng = StdRng::seed_from_u64(seed);
        perm.shuffle(&mut rng);
        let n_val = ((n as f32 * val_fraction) as usize).clamp(1, n - 1);
        let val_set: HashSet<usize> = perm[..n_val].iter().copied().collect();
        let mut train_unique = Vec::with_capacity(n - n_val);
        let mut val_unique = Vec::with_capacity(n_val);
        for i in 0..n {
            if val_set.contains(&i) {
                val_unique.push(i);
            } else {
                train_unique.push(i);
            }
        }
        (self.weighted_indices(&train_unique), val_unique)
    }

    fn weighted_indices(&self, unique_indices: &[usize]) -> Vec<usize> {
        let mut out = Vec::new();
        for &idx in unique_indices {
            let w = self.clips[idx].weight.max(1) as usize;
            for _ in 0..w {
                out.push(idx);
            }
        }
        out
    }

    /// Writes dataset into a canonical Lance multimodal audio dataset with zero-rewrite merged
    /// 80 Hz acoustic feature columns (`mcep`, `bap`, `log_f0`, `voicing`, `energy`,
    /// `sample_weight`, `spk_id`).
    ///
    /// # Errors
    /// Propagates Lance write or column-merge errors.
    pub fn save_lance(&self, uri: &str) -> Result<u64> {
        let mut records = Vec::with_capacity(self.clips.len());
        let mut ids = Vec::with_capacity(self.clips.len());
        let mut weights = Vec::with_capacity(self.clips.len());
        let mut spk_ids = Vec::with_capacity(self.clips.len());
        let mut mceps = Vec::with_capacity(self.clips.len());
        let mut baps = Vec::with_capacity(self.clips.len());
        let mut lf0s = Vec::with_capacity(self.clips.len());
        let mut vois = Vec::with_capacity(self.clips.len());
        let mut energies = Vec::with_capacity(self.clips.len());

        for c in &self.clips {
            let f0_hz: Vec<f32> = c
                .log_f0
                .iter()
                .zip(c.voicing.iter())
                .map(|(&lf, &v)| if v > 0.5 { lf.exp() } else { 0.0 })
                .collect();
            let domain = if c.id.starts_with("studio_") { 1 } else { 0 };
            records.push(MultimodalAudioRecord {
                id: c.id.clone(),
                text: c.text.clone(),
                lang: if c.id.contains("en_") {
                    "en".to_owned()
                } else {
                    "zh-en".to_owned()
                },
                speaker: format!("spk_{}", c.spk_id),
                sample_rate: FS as u32,
                wav_pcm16: c.wav_i16.clone(),
                f0_hz,
                phoneme_ids: c.ids.iter().map(|&x| x as i32).collect(),
                durations: c.durs.iter().map(|&x| x as i32).collect(),
                domain,
            });
            ids.push(c.id.clone());
            weights.push(c.weight.max(1));
            spk_ids.push(c.spk_id);
            mceps.push(c.mcep.clone());
            baps.push(c.bap.clone());
            lf0s.push(c.log_f0.clone());
            vois.push(c.voicing.clone());
            energies.push(c.energy.clone());
        }

        let mut lance_ds =
            LanceAudioDataset::write_records(uri, &records, LanceWriteMode::Overwrite)?;
        lance_ds.merge_u32_column("sample_weight", &ids, &weights)?;
        lance_ds.merge_u32_column("spk_id", &ids, &spk_ids)?;
        lance_ds.merge_f32_list_column("mcep", &ids, &mceps)?;
        lance_ds.merge_f32_list_column("bap", &ids, &baps)?;
        lance_ds.merge_f32_list_column("log_f0", &ids, &lf0s)?;
        lance_ds.merge_f32_list_column("voicing", &ids, &vois)?;
        let ver = lance_ds.merge_f32_list_column("energy", &ids, &energies)?;
        Ok(ver)
    }

    /// Loads all utterances and 80 Hz acoustic feature columns from a Lance URI (local directory,
    /// `s3://...`, or `hf://datasets/...`).
    ///
    /// # Errors
    /// Propagates Lance open, take, or schema errors.
    pub fn load_lance(uri: &str) -> Result<Self> {
        let lance_ds = LanceAudioDataset::open(uri)?;
        let n = lance_ds.len();
        if n == 0 {
            return Err(ChotuError::Invalid(format!("empty Lance dataset: {uri}")));
        }
        let cols: HashSet<String> = lance_ds.column_names().into_iter().collect();
        let has_weight = cols.contains("sample_weight");
        let has_spk_id = cols.contains("spk_id");

        let chunk_sz = 1024usize;
        let mut clips = Vec::with_capacity(n);
        for start in (0..n).step_by(chunk_sz) {
            let end = (start + chunk_sz).min(n);
            let idx: Vec<usize> = (start..end).collect();
            let core = lance_ds.take_batch(&idx)?;
            let weights = if has_weight {
                lance_ds.read_u32_column("sample_weight", &idx)?
            } else {
                vec![1; idx.len()]
            };
            let spk_ids = if has_spk_id {
                lance_ds.read_u32_column("spk_id", &idx)?
            } else {
                vec![0; idx.len()]
            };
            let mceps = lance_ds.read_f32_list_column("mcep", &idx)?;
            let baps = lance_ds.read_f32_list_column("bap", &idx)?;
            let lf0s = lance_ds.read_f32_list_column("log_f0", &idx)?;
            let vois = lance_ds.read_f32_list_column("voicing", &idx)?;
            let energies = lance_ds.read_f32_list_column("energy", &idx)?;

            for i in 0..core.len() {
                let r = &core[i];
                let frames = lf0s[i]
                    .len()
                    .min(vois[i].len())
                    .min(energies[i].len())
                    .min(mceps[i].len() / 48)
                    .min(baps[i].len() / 5);
                if frames == 0 || r.phoneme_ids.is_empty() {
                    continue;
                }
                clips.push(ChotuClip {
                    id: r.id.clone(),
                    text: r.text.clone(),
                    weight: weights[i].max(1),
                    spk_id: spk_ids[i],
                    ids: r.phoneme_ids.iter().map(|&x| x.max(0) as u32).collect(),
                    durs: r.durations.iter().map(|&x| x.max(1) as u32).collect(),
                    frames,
                    mcep: mceps[i][..frames * 48].to_vec(),
                    bap: baps[i][..frames * 5].to_vec(),
                    log_f0: lf0s[i][..frames].to_vec(),
                    voicing: vois[i][..frames].to_vec(),
                    energy: energies[i][..frames].to_vec(),
                    wav_i16: r.wav_pcm16.clone(),
                });
            }
        }
        Ok(Self {
            n_mcep: 48,
            n_bap: 5,
            clips,
        })
    }
}

#[derive(Debug, Deserialize)]
struct ManifestRow {
    id: String,
    #[serde(default)]
    text: String,
    audio_path: String,
    feat_path: String,
    #[serde(default)]
    spk_id: u32,
}

/// Imports a JSONL manifest (uncompressed `.npz` features + 24 kHz WAVs) into a canonical Lance
/// dataset at `out_uri`. Duplicate clip IDs in balanced manifests are deduplicated into exact
/// `sample_weight` counts.
///
/// # Errors
/// Propagates I/O, JSON, WAV, `.npz`, or Lance write errors.
pub fn pack_manifest_to_lance(manifest_path: &Path, out_uri: &str) -> Result<(ChotuDataset, u64)> {
    let f = File::open(manifest_path)?;
    let reader = BufReader::new(f);
    let mut order: Vec<String> = Vec::new();
    let mut rows_by_id: HashMap<String, (ManifestRow, u32)> = HashMap::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: ManifestRow = serde_json::from_str(trimmed)?;
        if let Some(entry) = rows_by_id.get_mut(&row.id) {
            entry.1 += 1;
        } else {
            order.push(row.id.clone());
            rows_by_id.insert(row.id.clone(), (row, 1));
        }
    }
    if order.is_empty() {
        return Err(ChotuError::Invalid(format!(
            "empty manifest: {}",
            manifest_path.display()
        )));
    }
    let work: Vec<(ManifestRow, u32)> = order
        .into_iter()
        .filter_map(|id| rows_by_id.remove(&id))
        .collect();

    let clips_res: Vec<Result<ChotuClip>> = work
        .into_par_iter()
        .map(|(row, weight)| load_one_npz_wav(&row, weight))
        .collect();
    let mut clips = Vec::with_capacity(clips_res.len());
    for item in clips_res {
        clips.push(item?);
    }
    let ds = ChotuDataset {
        n_mcep: 48,
        n_bap: 5,
        clips,
    };
    let ver = ds.save_lance(out_uri)?;
    Ok((ds, ver))
}

fn load_one_npz_wav(row: &ManifestRow, weight: u32) -> Result<ChotuClip> {
    let npz_bytes = std::fs::read(&row.feat_path)?;
    let entries = parse_uncompressed_zip(&npz_bytes)?;
    let ids = parse_npy_u32(entries.get("ids.npy").ok_or_else(|| {
        ChotuError::Invalid(format!("{}: missing ids.npy", row.feat_path))
    })?)?;
    let durs = parse_npy_u32(entries.get("durs.npy").ok_or_else(|| {
        ChotuError::Invalid(format!("{}: missing durs.npy", row.feat_path))
    })?)?;
    let mcep = parse_npy_f32(entries.get("mcep.npy").ok_or_else(|| {
        ChotuError::Invalid(format!("{}: missing mcep.npy", row.feat_path))
    })?)?;
    let bap = parse_npy_f32(entries.get("bap.npy").ok_or_else(|| {
        ChotuError::Invalid(format!("{}: missing bap.npy", row.feat_path))
    })?)?;
    let log_f0 = parse_npy_f32(entries.get("log_f0.npy").ok_or_else(|| {
        ChotuError::Invalid(format!("{}: missing log_f0.npy", row.feat_path))
    })?)?;
    let voicing = parse_npy_f32(entries.get("voicing.npy").ok_or_else(|| {
        ChotuError::Invalid(format!("{}: missing voicing.npy", row.feat_path))
    })?)?;
    let energy = parse_npy_f32(entries.get("energy.npy").ok_or_else(|| {
        ChotuError::Invalid(format!("{}: missing energy.npy", row.feat_path))
    })?)?;
    let frames = log_f0
        .len()
        .min(voicing.len())
        .min(energy.len())
        .min(mcep.len() / 48)
        .min(bap.len() / 5);
    if frames == 0 || ids.is_empty() || ids.len() != durs.len() {
        return Err(ChotuError::Invalid(format!(
            "{}: invalid shapes frames={frames} ids={} durs={}",
            row.feat_path,
            ids.len(),
            durs.len()
        )));
    }
    let mut reader = hound::WavReader::open(&row.audio_path)?;
    let spec = reader.spec();
    if spec.sample_rate != FS as u32 {
        return Err(ChotuError::Invalid(format!(
            "{}: expected {FS} Hz WAV, got {}",
            row.audio_path, spec.sample_rate
        )));
    }
    let wav_i16: Vec<i16> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let raw: Vec<i16> = reader
                .samples::<i16>()
                .collect::<std::result::Result<_, _>>()?;
            if spec.channels == 1 {
                raw
            } else {
                let ch = spec.channels as usize;
                raw.chunks_exact(ch)
                    .map(|c| {
                        let sum: i32 = c.iter().map(|&v| i32::from(v)).sum();
                        (sum / ch as i32) as i16
                    })
                    .collect()
            }
        }
        hound::SampleFormat::Float => {
            let raw: Vec<f32> = reader
                .samples::<f32>()
                .collect::<std::result::Result<_, _>>()?;
            let ch = spec.channels.max(1) as usize;
            let mono: Vec<f32> = raw
                .chunks_exact(ch)
                .map(|c| c.iter().sum::<f32>() / ch as f32)
                .collect();
            MultimodalAudioRecord::wav_from_f32_normalized(&mono)
        }
    };
    Ok(ChotuClip {
        id: row.id.clone(),
        text: row.text.clone(),
        weight,
        spk_id: row.spk_id,
        ids,
        durs,
        frames,
        mcep: mcep[..frames * 48].to_vec(),
        bap: bap[..frames * 5].to_vec(),
        log_f0: log_f0[..frames].to_vec(),
        voicing: voicing[..frames].to_vec(),
        energy: energy[..frames].to_vec(),
        wav_i16,
    })
}

fn parse_uncompressed_zip(data: &[u8]) -> Result<BTreeMap<String, &[u8]>> {
    // Locate End of Central Directory record (`PK\x05\x06`) from the back.
    if data.len() < 22 {
        return Err(ChotuError::Invalid("truncated zip archive".to_owned()));
    }
    let search_lo = data.len().saturating_sub(65_557);
    let mut eocd = None;
    for i in (search_lo..=(data.len() - 22)).rev() {
        if &data[i..i + 4] == b"PK\x05\x06" {
            eocd = Some(i);
            break;
        }
    }
    let eocd_pos =
        eocd.ok_or_else(|| ChotuError::Invalid("missing ZIP EOCD in npz".to_owned()))?;
    let total_entries = u16::from_le_bytes([data[eocd_pos + 10], data[eocd_pos + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        data[eocd_pos + 16],
        data[eocd_pos + 17],
        data[eocd_pos + 18],
        data[eocd_pos + 19],
    ]) as usize;

    let mut map = BTreeMap::new();
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if pos + 46 > data.len() || &data[pos..pos + 4] != b"PK\x01\x02" {
            return Err(ChotuError::Invalid(
                "invalid ZIP central directory entry in npz".to_owned(),
            ));
        }
        let method = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
        if method != 0 {
            return Err(ChotuError::Invalid(format!(
                "compressed npz entry (method={method}) not supported; save with np.savez"
            )));
        }
        let comp_size = u32::from_le_bytes([
            data[pos + 20],
            data[pos + 21],
            data[pos + 22],
            data[pos + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([data[pos + 30], data[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([data[pos + 32], data[pos + 33]]) as usize;
        let local_hdr_off = u32::from_le_bytes([
            data[pos + 42],
            data[pos + 43],
            data[pos + 44],
            data[pos + 45],
        ]) as usize;
        let name_start = pos + 46;
        let name_end = name_start + name_len;
        if name_end > data.len() || local_hdr_off + 30 > data.len() {
            return Err(ChotuError::Invalid(
                "truncated ZIP entry metadata in npz".to_owned(),
            ));
        }
        let name = String::from_utf8(data[name_start..name_end].to_vec())
            .map_err(|e| ChotuError::Invalid(format!("non-UTF8 zip entry name: {e}")))?;
        let l_name_len =
            u16::from_le_bytes([data[local_hdr_off + 26], data[local_hdr_off + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([data[local_hdr_off + 28], data[local_hdr_off + 29]]) as usize;
        let data_start = local_hdr_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start + comp_size;
        if data_end > data.len() {
            return Err(ChotuError::Invalid("truncated zip entry in npz".to_owned()));
        }
        map.insert(name, &data[data_start..data_end]);
        pos = name_end + extra_len + comment_len;
    }
    Ok(map)
}

fn parse_npy_header(bytes: &[u8]) -> Result<(&str, &[u8])> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(ChotuError::Invalid("invalid .npy magic".to_owned()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else if major == 2 || major == 3 {
        if bytes.len() < 12 {
            return Err(ChotuError::Invalid("truncated .npy v2 header".to_owned()));
        }
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    } else {
        return Err(ChotuError::Invalid(format!(
            "unsupported .npy major version {major}"
        )));
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err(ChotuError::Invalid("truncated .npy header".to_owned()));
    }
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| ChotuError::Invalid(format!("non-UTF8 .npy header: {e}")))?;
    Ok((hdr, &bytes[data_start..]))
}

fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    let (hdr, payload) = parse_npy_header(bytes)?;
    if hdr.contains("'<f4'") || hdr.contains("\"<f4\"") {
        Ok(payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    } else if hdr.contains("'<f8'") || hdr.contains("\"<f8\"") {
        Ok(payload
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c) as f32)
            .collect())
    } else {
        Err(ChotuError::Invalid(format!(
            "expected float32/float64 .npy, header={hdr}"
        )))
    }
}

fn parse_npy_u32(bytes: &[u8]) -> Result<Vec<u32>> {
    let (hdr, payload) = parse_npy_header(bytes)?;
    if hdr.contains("'<i8'") || hdr.contains("\"<i8\"") {
        Ok(payload
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c).max(0) as u32)
            .collect())
    } else if hdr.contains("'<i4'") || hdr.contains("\"<i4\"") {
        Ok(payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c).max(0) as u32)
            .collect())
    } else if hdr.contains("'<u4'") || hdr.contains("\"<u4\"") {
        Ok(payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    } else {
        Err(ChotuError::Invalid(format!(
            "expected integer .npy, header={hdr}"
        )))
    }
}

/// Computes `(phoneme_idx [n_frames], pos_feats [n_frames * 6])` matching Chotu's `frame_positions`.
#[must_use]
pub fn frame_positions(durs: &[u32], start: usize, n_frames: usize) -> (Vec<i32>, Vec<f32>) {
    let mut ends = Vec::with_capacity(durs.len());
    let mut starts = Vec::with_capacity(durs.len());
    let mut acc = 0usize;
    for &d in durs {
        let dc = (d as usize).max(1);
        starts.push(acc);
        acc += dc;
        ends.push(acc);
    }
    let mut phon = Vec::with_capacity(n_frames);
    let mut pos = Vec::with_capacity(n_frames * N_POS_FEAT);
    let max_p = durs.len().saturating_sub(1);
    for off in 0..n_frames {
        let frame = start + off;
        let idx = ends.partition_point(|&e| e <= frame).min(max_p);
        let j = frame.saturating_sub(starts[idx]) as f32;
        let dur_f = (durs[idx].max(1)) as f32;
        let frac = if dur_f > 1.0 {
            j / (dur_f - 1.0).max(1.0)
        } else {
            0.5
        };
        let pos_start = j.clamp(0.0, 10.0) / 10.0;
        let pos_end = (dur_f - 1.0 - j).clamp(0.0, 10.0) / 10.0;
        let log_dur = dur_f.ln();
        let stream_pos = (frame as f32 / 300.0).tanh();
        phon.push(idx as i32);
        pos.extend_from_slice(&[frac, frac * frac, pos_start, pos_end, log_dur, stream_pos]);
    }
    (phon, pos)
}

/// Device-resident training batch for predictor and/or vocoder stages.
#[derive(Debug)]
pub struct TrainingBatch<B: PrimBackend> {
    /// Batch size `B`.
    pub batch_size: usize,
    /// Maximum phoneme length `P`.
    pub max_p: usize,
    /// Active frame length `T_use` (`<= crop_frames`).
    pub t_use: usize,
    /// Phoneme IDs `[B, P]` (`I32`).
    pub ids: Tensor<B>,
    /// Phoneme validity mask `[B, P]` (`F32`, 1.0 or 0.0).
    pub p_mask: Tensor<B>,
    /// Ground-truth phoneme durations `[B, P]` (`F32`, >= 1.0).
    pub durs: Tensor<B>,
    /// Speaker IDs `[B]` (`I32`).
    pub spk: Tensor<B>,
    /// Flat gather indices `[B * T_use]` (`I32`) into flattened `enc[B * P, enc_dim]`.
    pub p2f_flat: Tensor<B>,
    /// Positional features `[B, T_use, 6]` (`F32`).
    pub pos: Tensor<B>,
    /// Frame validity mask `[B, T_use]` (`F32`).
    pub f_mask: Tensor<B>,
    /// Ground-truth MCEP `[B, T_use, n_mcep]` (`F32`).
    pub mcep: Tensor<B>,
    /// Ground-truth BAP `[B, T_use, n_bap]` (`F32`).
    pub bap: Tensor<B>,
    /// Ground-truth log-F0 `[B, T_use]` (`F32`).
    pub lf0: Tensor<B>,
    /// Ground-truth voicing `[B, T_use]` (`F32`).
    pub voi: Tensor<B>,
    /// Ground-truth energy `[B, T_use]` (`F32`).
    pub energy: Tensor<B>,
    /// Optional ground-truth 24 kHz waveform `[B, T_use * 300]` (`F32`).
    pub wav: Option<Tensor<B>>,
}

/// Builds a training batch from `clip_indices`, cropping each utterance to `crop_frames`.
///
/// # Errors
/// Propagates device upload or shape errors.
pub fn build_batch<B: PrimBackend>(
    dev: &Device<B>,
    ds: &ChotuDataset,
    clip_indices: &[usize],
    crop_frames: usize,
    pad_id: u32,
    include_wav: bool,
    rng: &mut StdRng,
) -> Result<TrainingBatch<B>> {
    let bsz = clip_indices.len();
    if bsz == 0 {
        return Err(ChotuError::Invalid("empty batch".to_owned()));
    }
    let max_p = clip_indices
        .iter()
        .map(|&i| ds.clips[i].ids.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let mut starts = Vec::with_capacity(bsz);
    let mut avails = Vec::with_capacity(bsz);
    for &idx in clip_indices {
        let c = &ds.clips[idx];
        let max_t = if include_wav {
            c.frames.min(c.wav_i16.len() / HOP_80HZ)
        } else {
            c.frames
        };
        let start = if max_t > crop_frames {
            rng.random_range(0..=(max_t - crop_frames))
        } else {
            0
        };
        let avail = crop_frames.min(max_t.saturating_sub(start));
        starts.push(start);
        avails.push(avail);
    }

    let t_use = if include_wav {
        avails.iter().copied().min().unwrap_or(0).clamp(4, crop_frames)
    } else {
        crop_frames
    };

    let mut ids_v = vec![pad_id as i32; bsz * max_p];
    let mut p_mask_v = vec![0.0_f32; bsz * max_p];
    let mut durs_v = vec![1.0_f32; bsz * max_p];
    let mut spk_v = vec![0_i32; bsz];
    let mut p2f_flat_v = vec![0_i32; bsz * t_use];
    let mut pos_v = vec![0.0_f32; bsz * t_use * N_POS_FEAT];
    let mut f_mask_v = vec![0.0_f32; bsz * t_use];
    let mut mcep_v = vec![0.0_f32; bsz * t_use * ds.n_mcep];
    let mut bap_v = vec![1.0_f32; bsz * t_use * ds.n_bap];
    let mut lf0_v = vec![5.0_f32; bsz * t_use];
    let mut voi_v = vec![0.0_f32; bsz * t_use];
    let mut energy_v = vec![0.0_f32; bsz * t_use];
    let mut wav_v = if include_wav {
        vec![0.0_f32; bsz * t_use * HOP_80HZ]
    } else {
        Vec::new()
    };

    for (bi, &idx) in clip_indices.iter().enumerate() {
        let c = &ds.clips[idx];
        let p_len = c.ids.len();
        for p in 0..p_len {
            ids_v[bi * max_p + p] = c.ids[p] as i32;
            p_mask_v[bi * max_p + p] = 1.0;
            durs_v[bi * max_p + p] = c.durs[p].max(1) as f32;
        }
        spk_v[bi] = c.spk_id as i32;

        let start = starts[bi];
        let avail = avails[bi].min(t_use);
        let (phon, pos_f) = frame_positions(&c.durs, start, avail);
        let base_p = (bi * max_p) as i32;
        for t in 0..t_use {
            p2f_flat_v[bi * t_use + t] = if t < avail {
                base_p + phon[t]
            } else {
                base_p
            };
        }
        for t in 0..avail {
            f_mask_v[bi * t_use + t] = 1.0;
            lf0_v[bi * t_use + t] = c.log_f0[start + t];
            voi_v[bi * t_use + t] = c.voicing[start + t];
            energy_v[bi * t_use + t] = c.energy[start + t];
            let p_dst = (bi * t_use + t) * N_POS_FEAT;
            let p_src = t * N_POS_FEAT;
            pos_v[p_dst..p_dst + N_POS_FEAT].copy_from_slice(&pos_f[p_src..p_src + N_POS_FEAT]);
            let m_dst = (bi * t_use + t) * ds.n_mcep;
            let m_src = (start + t) * ds.n_mcep;
            mcep_v[m_dst..m_dst + ds.n_mcep].copy_from_slice(&c.mcep[m_src..m_src + ds.n_mcep]);
            let b_dst = (bi * t_use + t) * ds.n_bap;
            let b_src = (start + t) * ds.n_bap;
            bap_v[b_dst..b_dst + ds.n_bap].copy_from_slice(&c.bap[b_src..b_src + ds.n_bap]);
        }
        if include_wav {
            let wav_len = t_use * HOP_80HZ;
            let s0 = start * HOP_80HZ;
            let dst = &mut wav_v[bi * wav_len..(bi + 1) * wav_len];
            let copy_n = wav_len.min(c.wav_i16.len().saturating_sub(s0));
            for i in 0..copy_n {
                dst[i] = f32::from(c.wav_i16[s0 + i]) / 32768.0;
            }
        }
    }

    let wav = if include_wav {
        Some(Tensor::from_slice_f32(dev, &wav_v, [bsz, t_use * HOP_80HZ])?)
    } else {
        None
    };

    Ok(TrainingBatch {
        batch_size: bsz,
        max_p,
        t_use,
        ids: Tensor::from_slice_i32(dev, &ids_v, [bsz, max_p])?,
        p_mask: Tensor::from_slice_f32(dev, &p_mask_v, [bsz, max_p])?,
        durs: Tensor::from_slice_f32(dev, &durs_v, [bsz, max_p])?,
        spk: Tensor::from_slice_i32(dev, &spk_v, [bsz])?,
        p2f_flat: Tensor::from_slice_i32(dev, &p2f_flat_v, [bsz * t_use])?,
        pos: Tensor::from_slice_f32(dev, &pos_v, [bsz, t_use, N_POS_FEAT])?,
        f_mask: Tensor::from_slice_f32(dev, &f_mask_v, [bsz, t_use])?,
        mcep: Tensor::from_slice_f32(dev, &mcep_v, [bsz, t_use, ds.n_mcep])?,
        bap: Tensor::from_slice_f32(dev, &bap_v, [bsz, t_use, ds.n_bap])?,
        lf0: Tensor::from_slice_f32(dev, &lf0_v, [bsz, t_use])?,
        voi: Tensor::from_slice_f32(dev, &voi_v, [bsz, t_use])?,
        energy: Tensor::from_slice_f32(dev, &energy_v, [bsz, t_use])?,
        wav,
    })
}

/// Proportionally rescales 80 Hz (`hop=300`) phoneme durations to exact 93.75 Hz (`hop=256`)
/// Vocos-24k frame counts (`T_93 = wav_len / 256 + 1`), preserving exact total frame sum.
#[must_use]
pub fn rescale_durs_to_hop256(durs_80: &[u32], wav_len: usize) -> Vec<u32> {
    let target_total = (wav_len / 256 + 1).max(durs_80.len());
    let src_total: usize = durs_80.iter().map(|&d| d.max(1) as usize).sum();
    if src_total == 0 || durs_80.is_empty() {
        return vec![1; durs_80.len()];
    }
    let scale = target_total as f64 / src_total as f64;
    let mut out = Vec::with_capacity(durs_80.len());
    let mut cum_src = 0.0_f64;
    let mut cum_dst = 0usize;
    let n = durs_80.len();
    for (i, &d) in durs_80.iter().enumerate() {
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

/// Builds a 93.75 Hz (`hop=256`) training batch aligned sample-exact with `Vocos-mel-24khz`.
/// When `include_wav` is true, `wav` has exact length `(t_use - 1) * 256` so
/// `Vocos24k::extract_mel(&wav)` has exact shape `[B, t_use, 100]` and
/// `Vocos24k::forward(&mel)` reconstructs exact `[B, (t_use - 1) * 256]`.
///
/// # Errors
/// Propagates device upload or shape errors.
pub fn build_batch_vocos24k<B: PrimBackend>(
    dev: &Device<B>,
    ds: &ChotuDataset,
    clip_indices: &[usize],
    crop_frames: usize,
    pad_id: u32,
    include_wav: bool,
    rng: &mut StdRng,
) -> Result<TrainingBatch<B>> {
    const HOP_256: usize = 256;
    let bsz = clip_indices.len();
    if bsz == 0 {
        return Err(ChotuError::Invalid("empty batch".to_owned()));
    }
    let max_p = clip_indices
        .iter()
        .map(|&i| ds.clips[i].ids.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let mut durs93_all = Vec::with_capacity(bsz);
    let mut starts = Vec::with_capacity(bsz);
    let mut avails = Vec::with_capacity(bsz);
    for &idx in clip_indices {
        let c = &ds.clips[idx];
        let d93 = rescale_durs_to_hop256(&c.durs, c.wav_i16.len());
        let max_t = if include_wav {
            (c.wav_i16.len() / HOP_256 + 1).min(d93.iter().map(|&d| d as usize).sum())
        } else {
            d93.iter().map(|&d| d as usize).sum()
        };
        let start = if max_t > crop_frames {
            rng.random_range(0..=(max_t - crop_frames))
        } else {
            0
        };
        let avail = crop_frames.min(max_t.saturating_sub(start));
        durs93_all.push(d93);
        starts.push(start);
        avails.push(avail);
    }

    let t_use = if include_wav {
        avails.iter().copied().min().unwrap_or(0).clamp(8, crop_frames)
    } else {
        crop_frames
    };
    let wav_len = (t_use - 1) * HOP_256;

    let mut ids_v = vec![pad_id as i32; bsz * max_p];
    let mut p_mask_v = vec![0.0_f32; bsz * max_p];
    let mut durs_v = vec![1.0_f32; bsz * max_p];
    let mut spk_v = vec![0_i32; bsz];
    let mut p2f_flat_v = vec![0_i32; bsz * t_use];
    let mut pos_v = vec![0.0_f32; bsz * t_use * N_POS_FEAT];
    let mut f_mask_v = vec![0.0_f32; bsz * t_use];
    let mut mcep_v = vec![0.0_f32; bsz * t_use * ds.n_mcep];
    let mut bap_v = vec![1.0_f32; bsz * t_use * ds.n_bap];
    let mut lf0_v = vec![5.0_f32; bsz * t_use];
    let mut voi_v = vec![0.0_f32; bsz * t_use];
    let mut energy_v = vec![0.0_f32; bsz * t_use];
    let mut wav_v = if include_wav {
        vec![0.0_f32; bsz * wav_len]
    } else {
        Vec::new()
    };

    for (bi, &idx) in clip_indices.iter().enumerate() {
        let c = &ds.clips[idx];
        let d93 = &durs93_all[bi];
        let p_len = c.ids.len();
        for p in 0..p_len {
            ids_v[bi * max_p + p] = c.ids[p] as i32;
            p_mask_v[bi * max_p + p] = 1.0;
            durs_v[bi * max_p + p] = d93[p].max(1) as f32;
        }
        spk_v[bi] = c.spk_id as i32;

        let start = starts[bi];
        let avail = avails[bi].min(t_use);
        let (phon, pos_f) = frame_positions(d93, start, avail);
        let base_p = (bi * max_p) as i32;
        for t in 0..t_use {
            p2f_flat_v[bi * t_use + t] = if t < avail {
                base_p + phon[t]
            } else {
                base_p
            };
        }
        let max_f80 = c.frames.saturating_sub(1);
        for t in 0..avail {
            f_mask_v[bi * t_use + t] = 1.0;
            // Exact time-aligned linear interpolation from 80 Hz (hop=300) to 93.75 Hz (hop=256)
            let f80_pos = ((start + t) as f32 * (HOP_256 as f32 / HOP_80HZ as f32))
                .clamp(0.0, max_f80 as f32);
            let i0 = (f80_pos.floor() as usize).min(max_f80);
            let i1 = (i0 + 1).min(max_f80);
            let w1 = f80_pos - i0 as f32;
            let w0 = 1.0 - w1;
            lf0_v[bi * t_use + t] = c.log_f0[i0] * w0 + c.log_f0[i1] * w1;
            voi_v[bi * t_use + t] = if (c.voicing[i0] * w0 + c.voicing[i1] * w1) >= 0.5 {
                1.0
            } else {
                0.0
            };
            energy_v[bi * t_use + t] = c.energy[i0] * w0 + c.energy[i1] * w1;
            let p_dst = (bi * t_use + t) * N_POS_FEAT;
            let p_src = t * N_POS_FEAT;
            pos_v[p_dst..p_dst + N_POS_FEAT].copy_from_slice(&pos_f[p_src..p_src + N_POS_FEAT]);
            let m_dst = (bi * t_use + t) * ds.n_mcep;
            for k in 0..ds.n_mcep {
                mcep_v[m_dst + k] =
                    c.mcep[i0 * ds.n_mcep + k] * w0 + c.mcep[i1 * ds.n_mcep + k] * w1;
            }
            let b_dst = (bi * t_use + t) * ds.n_bap;
            for k in 0..ds.n_bap {
                bap_v[b_dst + k] =
                    c.bap[i0 * ds.n_bap + k] * w0 + c.bap[i1 * ds.n_bap + k] * w1;
            }
        }
        if include_wav {
            let s0 = start * HOP_256;
            let dst = &mut wav_v[bi * wav_len..(bi + 1) * wav_len];
            let copy_n = wav_len.min(c.wav_i16.len().saturating_sub(s0));
            for i in 0..copy_n {
                dst[i] = f32::from(c.wav_i16[s0 + i]) / 32768.0;
            }
        }
    }

    let wav = if include_wav {
        Some(Tensor::from_slice_f32(dev, &wav_v, [bsz, wav_len])?)
    } else {
        None
    };

    Ok(TrainingBatch {
        batch_size: bsz,
        max_p,
        t_use,
        ids: Tensor::from_slice_i32(dev, &ids_v, [bsz, max_p])?,
        p_mask: Tensor::from_slice_f32(dev, &p_mask_v, [bsz, max_p])?,
        durs: Tensor::from_slice_f32(dev, &durs_v, [bsz, max_p])?,
        spk: Tensor::from_slice_i32(dev, &spk_v, [bsz])?,
        p2f_flat: Tensor::from_slice_i32(dev, &p2f_flat_v, [bsz * t_use])?,
        pos: Tensor::from_slice_f32(dev, &pos_v, [bsz, t_use, N_POS_FEAT])?,
        f_mask: Tensor::from_slice_f32(dev, &f_mask_v, [bsz, t_use])?,
        mcep: Tensor::from_slice_f32(dev, &mcep_v, [bsz, t_use, ds.n_mcep])?,
        bap: Tensor::from_slice_f32(dev, &bap_v, [bsz, t_use, ds.n_bap])?,
        lf0: Tensor::from_slice_f32(dev, &lf0_v, [bsz, t_use])?,
        voi: Tensor::from_slice_f32(dev, &voi_v, [bsz, t_use])?,
        energy: Tensor::from_slice_f32(dev, &energy_v, [bsz, t_use])?,
        wav,
    })
}
