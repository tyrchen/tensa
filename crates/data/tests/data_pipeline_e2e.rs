//! Strictly orthogonal, deterministic, zero-network E2E test suite for `tensa-data`:
//! - All built-in `Dataset` implementations (`InMemoryDataset`, `JsonlDataset`, `ImageDataset`,
//!   `WavAudioDataset`, plus feature-gated `LanceAudioDataset`).
//! - Deterministic samplers (`SequentialSampler`, `DeterministicShuffleSampler`,
//!   `SamplerCheckpoint` serialization/resume, sharded distributed disjoint coverage).
//! - Multi-threaded async prefetch `DataLoader` (`drop_last`, oversized batches, out-of-order
//!   worker jitter reordering, multi-epoch iteration, mid-epoch exact checkpoint/resume, error
//!   propagation, full multimodal collation pipelines).
//! - Vision & audio augmentations (`horizontal_flip_chw`, `crop_chw`, `normalize_chw`,
//!   `spec_augment_mask`, and composed deterministic pipelines).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{
    collections::HashSet, fs::File, io::Write, path::Path, sync::Arc, thread, time::Duration,
};

use serde::{Deserialize, Serialize};
use tensa_data::{
    DataError, DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, ImageDataset,
    InMemoryDataset, JsonlDataset, Result, Sampler, SamplerCheckpoint, SequentialSampler,
    WavAudioDataset, crop_chw, horizontal_flip_chw, normalize_chw, spec_augment_mask,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Record {
    id: usize,
    tag: String,
    payload: String,
}

/// Custom distributed sharded sampler over any inner [`Sampler`], demonstrating disjoint
/// multi-rank partitioning (`rank` takes indices `i % world_size == rank`).
#[derive(Debug)]
struct ShardedSampler<S> {
    inner: S,
    rank: usize,
    world_size: usize,
}

impl<S: Sampler> Sampler for ShardedSampler<S> {
    fn indices(&self) -> Vec<usize> {
        self.inner
            .indices()
            .into_iter()
            .enumerate()
            .filter_map(|(pos, idx)| (pos % self.world_size == self.rank).then_some(idx))
            .collect()
    }
}

/// Dataset injecting asymmetric per-index latency to force out-of-order worker completion.
#[derive(Debug)]
struct JitterDataset {
    len: usize,
}

impl Dataset for JitterDataset {
    type Item = usize;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        if index >= self.len {
            return Err(DataError::InvalidData(format!(
                "index {index} out of bounds"
            )));
        }
        let delay_us = ((13 - (index % 13)) as u64) * 150;
        thread::sleep(Duration::from_micros(delay_us));
        Ok(index * 10 + 1)
    }
}

/// Dataset that fails deterministically at one poisoned index.
#[derive(Debug)]
struct FaultyDataset {
    len: usize,
    fail_at: usize,
}

impl Dataset for FaultyDataset {
    type Item = usize;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        if index == self.fail_at {
            return Err(DataError::InvalidData(format!("injected fault at {index}")));
        }
        Ok(index)
    }
}

fn write_int16_wav(path: &Path, sample_rate: u32, channels: u16, samples: &[i16]) {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).expect("create int16 wav");
    for &s in samples {
        writer.write_sample(s).expect("write int16 sample");
    }
    writer.finalize().expect("finalize int16 wav");
}

fn write_f32_wav(path: &Path, sample_rate: u32, channels: u16, samples: &[f32]) {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec).expect("create f32 wav");
    for &s in samples {
        writer.write_sample(s).expect("write f32 sample");
    }
    writer.finalize().expect("finalize f32 wav");
}

// ===========================================================================
// Group A: InMemoryDataset & JsonlDataset
// ===========================================================================

#[test]
fn test_e2e_in_memory_dataset_random_access_and_bounds() {
    let ds = InMemoryDataset::new((100_usize..115).collect());
    assert_eq!(ds.len(), 15);
    assert!(!ds.is_empty());

    for &idx in &[14, 0, 7, 3, 14, 1] {
        assert_eq!(ds.get(idx).expect("valid index"), 100 + idx);
    }
    assert!(matches!(ds.get(15), Err(DataError::InvalidData(_))));
    assert!(matches!(ds.get(usize::MAX), Err(DataError::InvalidData(_))));
}

#[test]
fn test_e2e_in_memory_dataset_empty_handling() {
    let ds = InMemoryDataset::<String>::new(Vec::new());
    assert_eq!(ds.len(), 0);
    assert!(ds.is_empty());
    assert!(matches!(ds.get(0), Err(DataError::InvalidData(_))));
}

#[test]
fn test_e2e_jsonl_dataset_random_access_blank_lines_and_unicode() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("corpus.jsonl");
    let expected = [
        Record {
            id: 0,
            tag: "zh".to_owned(),
            payload: "你好，世界！🚀".to_owned(),
        },
        Record {
            id: 1,
            tag: "quote".to_owned(),
            payload: "escaped \"quotes\" and \\backslash\\".to_owned(),
        },
        Record {
            id: 2,
            tag: "long".to_owned(),
            payload: "x".repeat(512),
        },
        Record {
            id: 3,
            tag: "tail".to_owned(),
            payload: "last-line-no-newline".to_owned(),
        },
    ];
    {
        let mut f = File::create(&path).expect("create jsonl");
        writeln!(f).expect("leading blank");
        writeln!(f, "{}", serde_json::to_string(&expected[0]).expect("ser 0")).expect("w0");
        writeln!(f, "   \t  ").expect("whitespace blank");
        write!(
            f,
            "{}\r\n",
            serde_json::to_string(&expected[1]).expect("ser 1")
        )
        .expect("w1");
        writeln!(f, "{}", serde_json::to_string(&expected[2]).expect("ser 2")).expect("w2");
        write!(f, "{}", serde_json::to_string(&expected[3]).expect("ser 3")).expect("w3");
    }

    let ds = JsonlDataset::<Record>::open(&path).expect("open jsonl");
    assert_eq!(ds.len(), 4);
    assert!(!ds.is_empty());

    // Arbitrary random-access order proves byte-offset seeking is exact across multibyte UTF-8.
    for &idx in &[3, 0, 2, 1, 3, 0] {
        assert_eq!(ds.get(idx).expect("get jsonl"), expected[idx]);
    }
    assert!(matches!(ds.get(4), Err(DataError::InvalidData(_))));
}

#[test]
fn test_e2e_jsonl_dataset_empty_missing_and_malformed_rejection() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Missing file -> Io error
    let missing = dir.path().join("does_not_exist.jsonl");
    assert!(matches!(
        JsonlDataset::<Record>::open(&missing),
        Err(DataError::Io(_))
    ));

    // 2. Empty / whitespace-only file -> len == 0
    let empty_path = dir.path().join("empty.jsonl");
    std::fs::write(&empty_path, "\n  \n\t\n").expect("write empty");
    let empty_ds = JsonlDataset::<Record>::open(&empty_path).expect("open empty");
    assert!(empty_ds.is_empty());
    assert!(matches!(empty_ds.get(0), Err(DataError::InvalidData(_))));

    // 3. Corrupt middle line: open indexes all 3 lines; good lines still decode, bad line fails.
    let bad_path = dir.path().join("corrupt.jsonl");
    std::fs::write(
        &bad_path,
        "{\"id\":0,\"tag\":\"a\",\"payload\":\"ok\"}\n{not valid \
         json\n{\"id\":2,\"tag\":\"c\",\"payload\":\"ok2\"}\n",
    )
    .expect("write corrupt");
    let bad_ds = JsonlDataset::<Record>::open(&bad_path).expect("open corrupt");
    assert_eq!(bad_ds.len(), 3);
    assert_eq!(bad_ds.get(0).expect("row 0").id, 0);
    assert!(matches!(bad_ds.get(1), Err(DataError::Json(_))));
    assert_eq!(bad_ds.get(2).expect("row 2").id, 2);
}

// ===========================================================================
// Group B: ImageDataset & WavAudioDataset
// ===========================================================================

#[test]
fn test_e2e_image_dataset_multi_format_chw_layout_and_resize() {
    let dir = tempfile::tempdir().expect("tempdir");
    let png_path = dir.path().join("a.png");
    let jpg_path = dir.path().join("b.jpg");
    let webp_path = dir.path().join("c.webp");

    // 4x3 (W=4, H=3) PNG with distinct per-pixel RGB values to verify planar [3, H, W] indexing.
    let mut img_a = image::RgbImage::new(4, 3);
    for y in 0..3 {
        for x in 0..4 {
            img_a.put_pixel(x, y, image::Rgb([(x * 60) as u8, (y * 100) as u8, 255]));
        }
    }
    img_a.save(&png_path).expect("save png");

    let img_b = image::RgbImage::from_pixel(8, 6, image::Rgb([255, 0, 0]));
    img_b.save(&jpg_path).expect("save jpg");

    let img_c = image::RgbImage::from_pixel(6, 4, image::Rgb([0, 255, 0]));
    img_c.save(&webp_path).expect("save webp");

    // Native dimensions (resize_hw = None)
    let ds = ImageDataset::new(
        vec![
            (png_path.clone(), 10),
            (jpg_path.clone(), 20),
            (webp_path.clone(), 30),
        ],
        None,
    );
    assert_eq!(ds.len(), 3);

    let s0 = ds.get(0).expect("png sample");
    assert_eq!((s0.height, s0.width, s0.label), (3, 4, 10));
    assert_eq!(s0.pixels.len(), 3 * 3 * 4);
    assert!(s0.pixels.iter().all(|&v| (0.0..=1.0).contains(&v)));
    // Check pixel (y=2, x=3): R=180/255, G=200/255, B=255/255
    let hw = s0.height * s0.width;
    let off = 2 * s0.width + 3;
    assert!((s0.pixels[off] - 180.0 / 255.0).abs() < 1e-4);
    assert!((s0.pixels[hw + off] - 200.0 / 255.0).abs() < 1e-4);
    assert!((s0.pixels[2 * hw + off] - 1.0).abs() < 1e-4);

    // JPEG + WebP decode cleanly
    let s1 = ds.get(1).expect("jpg sample");
    assert_eq!((s1.height, s1.width, s1.label), (6, 8, 20));
    assert!(s1.pixels[0] > 0.9 && s1.pixels[s1.height * s1.width] < 0.1);
    let s2 = ds.get(2).expect("webp sample");
    assert_eq!((s2.height, s2.width, s2.label), (4, 6, 30));

    // Resize mode (resize_hw = Some((H=5, W=7)))
    let ds_resized = ImageDataset::new(vec![(png_path, 99)], Some((5, 7)));
    let sr = ds_resized.get(0).expect("resized sample");
    assert_eq!((sr.height, sr.width, sr.label), (5, 7, 99));
    assert_eq!(sr.pixels.len(), 3 * 5 * 7);
}

#[test]
fn test_e2e_image_dataset_empty_oob_missing_and_corrupt_rejection() {
    let empty = ImageDataset::new(Vec::new(), None);
    assert!(empty.is_empty());
    assert!(matches!(empty.get(0), Err(DataError::InvalidData(_))));

    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("nope.png");
    let corrupt = dir.path().join("bad.png");
    std::fs::write(&corrupt, b"\x89PNG\r\n\x1a\nCORRUPT").expect("write corrupt png");

    let ds = ImageDataset::new(vec![(missing, 0), (corrupt, 1)], None);
    assert!(ds.get(0).is_err());
    assert!(matches!(ds.get(1), Err(DataError::Image(_))));
    assert!(matches!(ds.get(2), Err(DataError::InvalidData(_))));
}

#[test]
fn test_e2e_wav_dataset_mono_int16_and_float32_normalization() {
    let dir = tempfile::tempdir().expect("tempdir");
    let int_path = dir.path().join("mono_i16.wav");
    let flt_path = dir.path().join("mono_f32.wav");

    let i16_samples = [0_i16, i16::MAX, -i16::MAX, 16_384, -8_192];
    write_int16_wav(&int_path, 16_000, 1, &i16_samples);

    let f32_samples = [-0.75_f32, -0.25, 0.0, 0.25, 0.75, 1.0];
    write_f32_wav(&flt_path, 24_000, 1, &f32_samples);

    let ds = WavAudioDataset::new(vec![int_path, flt_path]);
    assert_eq!(ds.len(), 2);

    let a0 = ds.get(0).expect("int16 wav");
    assert_eq!(a0.sample_rate, 16_000);
    assert_eq!(a0.samples.len(), i16_samples.len());
    assert!((a0.samples[0] - 0.0).abs() < 1e-6);
    assert!((a0.samples[1] - 1.0).abs() < 1e-5);
    assert!((a0.samples[2] + 1.0).abs() < 1e-5);
    assert!((a0.samples[3] - (16_384.0 / f32::from(i16::MAX))).abs() < 1e-5);

    let a1 = ds.get(1).expect("f32 wav");
    assert_eq!(a1.sample_rate, 24_000);
    assert_eq!(a1.samples, f32_samples);
}

#[test]
fn test_e2e_wav_dataset_stereo_downmix_to_mono() {
    let dir = tempfile::tempdir().expect("tempdir");
    let stereo_path = dir.path().join("stereo.wav");

    // 4 stereo frames interleaved [L0, R0, L1, R1, L2, R2, L3, R3]
    let interleaved = [
        16_384_i16,
        0, // avg = 8192
        10_000,
        -10_000, // avg = 0
        i16::MAX,
        i16::MAX, // avg = +1.0
        -16_384,
        -16_384, // avg = -16384 / 32767
    ];
    write_int16_wav(&stereo_path, 48_000, 2, &interleaved);

    let ds = WavAudioDataset::new(vec![stereo_path]);
    let sample = ds.get(0).expect("stereo wav");
    assert_eq!(sample.sample_rate, 48_000);
    assert_eq!(sample.samples.len(), 4);

    let scale = 1.0_f32 / f32::from(i16::MAX);
    assert!((sample.samples[0] - 8_192.0 * scale).abs() < 1e-5);
    assert!(sample.samples[1].abs() < 1e-6);
    assert!((sample.samples[2] - 1.0).abs() < 1e-5);
    assert!((sample.samples[3] + 16_384.0 * scale).abs() < 1e-5);
}

#[test]
fn test_e2e_wav_dataset_empty_oob_and_corrupt_rejection() {
    let empty = WavAudioDataset::new(Vec::new());
    assert!(empty.is_empty());
    assert!(matches!(empty.get(0), Err(DataError::InvalidData(_))));

    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("missing.wav");
    let corrupt = dir.path().join("corrupt.wav");
    std::fs::write(&corrupt, b"NOT_A_RIFF_WAV_FILE").expect("write corrupt wav");

    let ds = WavAudioDataset::new(vec![missing, corrupt]);
    assert!(matches!(ds.get(0), Err(DataError::Wav(_))));
    assert!(matches!(ds.get(1), Err(DataError::Wav(_))));
    assert!(matches!(ds.get(2), Err(DataError::InvalidData(_))));
}

// ===========================================================================
// Group C: Samplers, Checkpoints, Distributed Sharding
// ===========================================================================

#[test]
fn test_e2e_sharded_distributed_sampler_disjoint_full_coverage() {
    let n = 103_usize;
    let world_size = 4_usize;

    for epoch in 0..3_u64 {
        let base = DeterministicShuffleSampler::new(n, 0xCAFE_BABE).with_epoch(epoch);
        let mut union = Vec::new();
        let mut seen = HashSet::new();
        for rank in 0..world_size {
            let sharded = ShardedSampler {
                inner: base,
                rank,
                world_size,
            };
            let shard_idxs = sharded.indices();
            // Balanced shard lengths differ by at most 1.
            assert!(
                shard_idxs.len() == n / world_size || shard_idxs.len() == n.div_ceil(world_size)
            );
            for idx in shard_idxs {
                assert!(seen.insert(idx), "duplicate index {idx} across shards");
                union.push(idx);
            }
        }
        union.sort_unstable();
        assert_eq!(union, (0..n).collect::<Vec<_>>());
    }
}

#[test]
fn test_e2e_sequential_sampler_full_cursor_and_clamped_bounds() {
    assert_eq!(SequentialSampler::new(6).indices(), vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(SequentialSampler::from_cursor(6, 4).indices(), vec![4, 5]);
    assert!(SequentialSampler::from_cursor(6, 6).indices().is_empty());
    assert!(SequentialSampler::from_cursor(6, 999).indices().is_empty());
    assert!(SequentialSampler::new(0).indices().is_empty());
}

#[test]
fn test_e2e_shuffle_sampler_seed_determinism_and_distinct_seeds() {
    let s_a1 = DeterministicShuffleSampler::new(100, 42).indices();
    let s_a2 = DeterministicShuffleSampler::new(100, 42).indices();
    let s_b = DeterministicShuffleSampler::new(100, 43).indices();
    let s_c = DeterministicShuffleSampler::new(100, 0).indices();

    assert_eq!(s_a1, s_a2, "identical seed must reproduce identical order");
    assert_ne!(s_a1, s_b, "distinct seeds must produce distinct order");
    assert_ne!(s_a1, s_c);
    assert_ne!(s_b, s_c);

    let mut sorted = s_a1;
    sorted.sort_unstable();
    assert_eq!(sorted, (0..100).collect::<Vec<_>>());
}

#[test]
fn test_e2e_shuffle_sampler_epoch_reseeding_determinism() {
    let base = DeterministicShuffleSampler::new(64, 987_654);
    let epochs: Vec<Vec<usize>> = (0..4_u64).map(|e| base.with_epoch(e).indices()).collect();

    for (e, perm) in epochs.iter().enumerate() {
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            (0..64).collect::<Vec<_>>(),
            "epoch {e} not a bijection"
        );
        // Re-creating epoch `e` is bit-identical.
        assert_eq!(*perm, base.with_epoch(e as u64).indices());
    }
    for i in 0..epochs.len() {
        for j in (i + 1)..epochs.len() {
            assert_ne!(epochs[i], epochs[j], "epochs {i} and {j} must differ");
        }
    }
}

#[test]
fn test_e2e_shuffle_sampler_degenerate_lengths_0_and_1() {
    let s0 = DeterministicShuffleSampler::new(0, 123);
    assert!(s0.indices().is_empty());
    assert!(
        DeterministicShuffleSampler::from_checkpoint(0, s0.checkpoint_at(5))
            .indices()
            .is_empty()
    );

    let s1 = DeterministicShuffleSampler::new(1, 123);
    assert_eq!(s1.indices(), vec![0]);
    assert!(
        DeterministicShuffleSampler::from_checkpoint(1, s1.checkpoint_at(1))
            .indices()
            .is_empty()
    );
    assert!(
        DeterministicShuffleSampler::from_checkpoint(1, s1.checkpoint_at(10))
            .indices()
            .is_empty()
    );
}

#[test]
fn test_e2e_sampler_checkpoint_serde_json_roundtrip_and_camel_case() {
    let sampler = DeterministicShuffleSampler::new(50, 0xDEAD_BEEF).with_epoch(7);
    let ckpt = sampler.checkpoint_at(19);
    let json = serde_json::to_string(&ckpt).expect("serialize ckpt");
    let val: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    assert_eq!(val["seed"], serde_json::json!(0xDEAD_BEEF_u64));
    assert_eq!(val["epoch"], serde_json::json!(7_u64));
    assert_eq!(val["cursor"], serde_json::json!(19_usize));

    let restored_ckpt: SamplerCheckpoint = serde_json::from_str(&json).expect("deserialize ckpt");
    assert_eq!(restored_ckpt, ckpt);

    let full = sampler.indices();
    let tail = DeterministicShuffleSampler::from_checkpoint(50, restored_ckpt).indices();
    assert_eq!(tail, full[19..]);
}

#[test]
fn test_e2e_shuffle_sampler_checkpoint_sweep_every_boundary() {
    let len = 37_usize;
    for epoch in 0..3_u64 {
        let sampler = DeterministicShuffleSampler::new(len, 2026).with_epoch(epoch);
        let full = sampler.indices();
        for cursor in 0..=len {
            let resumed =
                DeterministicShuffleSampler::from_checkpoint(len, sampler.checkpoint_at(cursor));
            let mut stitched = full[..cursor].to_vec();
            stitched.extend(resumed.indices());
            assert_eq!(
                stitched, full,
                "epoch {epoch} cursor {cursor} resume mismatch"
            );
        }
        // Overshooting cursor clamps cleanly to empty.
        let past_end =
            DeterministicShuffleSampler::from_checkpoint(len, sampler.checkpoint_at(len + 10));
        assert!(past_end.indices().is_empty());
    }
}

// ===========================================================================
// Group D: DataLoader (Batching, Prefetch, Ordering, Multi-Epoch, Resume, Errors)
// ===========================================================================

#[test]
fn test_e2e_dataloader_drop_last_false_vs_true() {
    let ds = Arc::new(InMemoryDataset::new((0..25_usize).collect()));
    let sampler = SequentialSampler::new(25);

    let keep_cfg = DataLoaderConfig {
        batch_size: 6,
        num_workers: 3,
        prefetch_factor: 2,
        drop_last: false,
    };
    let loader_keep = DataLoader::start(Arc::clone(&ds), &sampler, keep_cfg, Ok);
    assert_eq!(loader_keep.len(), 5);
    assert!(!loader_keep.is_empty());
    let batches_keep: Vec<Vec<usize>> = loader_keep
        .collect::<Result<Vec<_>>>()
        .expect("keep batches");
    let sizes_keep: Vec<usize> = batches_keep.iter().map(Vec::len).collect();
    assert_eq!(sizes_keep, vec![6, 6, 6, 6, 1]);
    assert_eq!(
        batches_keep.into_iter().flatten().collect::<Vec<_>>(),
        (0..25).collect::<Vec<_>>()
    );

    let drop_cfg = DataLoaderConfig {
        drop_last: true,
        ..keep_cfg
    };
    let loader_drop = DataLoader::start(Arc::clone(&ds), &sampler, drop_cfg, Ok);
    assert_eq!(loader_drop.len(), 4);
    let batches_drop: Vec<Vec<usize>> = loader_drop
        .collect::<Result<Vec<_>>>()
        .expect("drop batches");
    assert_eq!(
        batches_drop.into_iter().flatten().collect::<Vec<_>>(),
        (0..24).collect::<Vec<_>>()
    );

    // Exact multiple (24 / 6 = 4): drop_last true and false match identically.
    let ds_exact = Arc::new(InMemoryDataset::new((0..24_usize).collect()));
    let s_exact = SequentialSampler::new(24);
    let b_false: Vec<Vec<usize>> = DataLoader::start(Arc::clone(&ds_exact), &s_exact, keep_cfg, Ok)
        .collect::<Result<Vec<_>>>()
        .expect("exact false");
    let b_true: Vec<Vec<usize>> = DataLoader::start(ds_exact, &s_exact, drop_cfg, Ok)
        .collect::<Result<Vec<_>>>()
        .expect("exact true");
    assert_eq!(b_false, b_true);
}

#[test]
fn test_e2e_dataloader_batch_size_exceeds_dataset_len_and_empty_dataset() {
    let ds = Arc::new(InMemoryDataset::new(vec![10_usize, 20, 30, 40, 50]));
    let sampler = SequentialSampler::new(5);

    // batch_size > len with drop_last = false -> 1 batch containing all 5 items.
    let cfg_keep = DataLoaderConfig {
        batch_size: 16,
        num_workers: 4,
        prefetch_factor: 2,
        drop_last: false,
    };
    let loader_keep = DataLoader::start(Arc::clone(&ds), &sampler, cfg_keep, Ok);
    assert_eq!(loader_keep.len(), 1);
    let out: Vec<Vec<usize>> = loader_keep.collect::<Result<Vec<_>>>().expect("1 batch");
    assert_eq!(out, vec![vec![10, 20, 30, 40, 50]]);

    // batch_size > len with drop_last = true -> 0 batches.
    let cfg_drop = DataLoaderConfig {
        drop_last: true,
        ..cfg_keep
    };
    let mut loader_drop = DataLoader::start(Arc::clone(&ds), &sampler, cfg_drop, Ok);
    assert!(loader_drop.is_empty());
    assert!(loader_drop.next().is_none());

    // Empty dataset -> 0 batches cleanly.
    let empty_ds = Arc::new(InMemoryDataset::<usize>::new(Vec::new()));
    let empty_sampler = SequentialSampler::new(0);
    let mut empty_loader = DataLoader::start(empty_ds, &empty_sampler, cfg_keep, Ok);
    assert!(empty_loader.is_empty());
    assert!(empty_loader.next().is_none());

    // batch_size = 0 clamps safely to 1 without panicking.
    let zero_bs_cfg = DataLoaderConfig {
        batch_size: 0,
        num_workers: 0,
        prefetch_factor: 0,
        drop_last: false,
    };
    let zero_loader = DataLoader::start(ds, &sampler, zero_bs_cfg, Ok);
    assert_eq!(zero_loader.len(), 5);
    let flat: Vec<usize> = zero_loader
        .collect::<Result<Vec<_>>>()
        .expect("clamped bs=1")
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(flat, vec![10, 20, 30, 40, 50]);
}

#[test]
fn test_e2e_dataloader_multi_worker_reorder_determinism_under_jitter() {
    let n = 40_usize;
    let ds = Arc::new(JitterDataset { len: n });
    let sampler = DeterministicShuffleSampler::new(n, 31_415);
    let expected_order: Vec<usize> = sampler.indices().into_iter().map(|i| i * 10 + 1).collect();

    let cfg = DataLoaderConfig {
        batch_size: 3,
        num_workers: 8,
        prefetch_factor: 3,
        drop_last: false,
    };
    let got: Vec<usize> = DataLoader::start(ds, &sampler, cfg, Ok)
        .collect::<Result<Vec<_>>>()
        .expect("jittered prefetch")
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(got, expected_order);
}

#[test]
fn test_e2e_dataloader_multi_epoch_full_coverage_and_epoch_variation() {
    let n = 45_usize;
    let ds = Arc::new(InMemoryDataset::new((0..n).collect()));
    let cfg = DataLoaderConfig {
        batch_size: 8,
        num_workers: 4,
        prefetch_factor: 2,
        drop_last: false,
    };

    let mut epoch_orders = Vec::new();
    for epoch in 0..3_u64 {
        let sampler = DeterministicShuffleSampler::new(n, 777).with_epoch(epoch);
        let flat: Vec<usize> = DataLoader::start(Arc::clone(&ds), &sampler, cfg, Ok)
            .collect::<Result<Vec<_>>>()
            .expect("epoch batches")
            .into_iter()
            .flatten()
            .collect();
        let mut sorted = flat.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        epoch_orders.push(flat);
    }

    assert_ne!(epoch_orders[0], epoch_orders[1]);
    assert_ne!(epoch_orders[1], epoch_orders[2]);

    // Re-running epoch 1 reproduces epoch 1 identically.
    let replay_sampler = DeterministicShuffleSampler::new(n, 777).with_epoch(1);
    let replay: Vec<usize> = DataLoader::start(ds, &replay_sampler, cfg, Ok)
        .collect::<Result<Vec<_>>>()
        .expect("replay epoch 1")
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(replay, epoch_orders[1]);
}

#[test]
fn test_e2e_dataloader_mid_epoch_exact_checkpoint_resume_multi_worker() {
    let n = 73_usize;
    let ds = Arc::new(InMemoryDataset::new((0..n).collect()));
    let cfg = DataLoaderConfig {
        batch_size: 5,
        num_workers: 4,
        prefetch_factor: 2,
        drop_last: false,
    };
    let sampler = DeterministicShuffleSampler::new(n, 0x55AA_1234).with_epoch(2);

    // Reference full uninterrupted epoch.
    let reference: Vec<usize> = DataLoader::start(Arc::clone(&ds), &sampler, cfg, Ok)
        .collect::<Result<Vec<_>>>()
        .expect("full epoch")
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(reference.len(), n);

    // Simulate crash/interruption after consuming 6 batches (30 samples), dropping the active
    // multi-worker DataLoader early!
    let mut consumed = Vec::new();
    {
        let mut loader = DataLoader::start(Arc::clone(&ds), &sampler, cfg, Ok);
        for _ in 0..6 {
            let batch = loader.next().expect("batch exists").expect("batch ok");
            consumed.extend(batch);
        }
        // `loader` drops here while background workers still have prefetched batches.
    }
    assert_eq!(consumed.len(), 30);

    // Persist checkpoint through JSON and resume from exact cursor.
    let ckpt_json = serde_json::to_string(&sampler.checkpoint_at(consumed.len())).expect("ser");
    let ckpt: SamplerCheckpoint = serde_json::from_str(&ckpt_json).expect("de");
    let resumed_sampler = DeterministicShuffleSampler::from_checkpoint(n, ckpt);
    let tail: Vec<usize> = DataLoader::start(ds, &resumed_sampler, cfg, Ok)
        .collect::<Result<Vec<_>>>()
        .expect("resumed epoch")
        .into_iter()
        .flatten()
        .collect();

    // Zero duplicates, zero missed samples, bit-exact match with uninterrupted epoch!
    let mut combined = consumed;
    combined.extend(tail);
    assert_eq!(combined, reference);
    let uniq: HashSet<usize> = combined.iter().copied().collect();
    assert_eq!(uniq.len(), n);
}

#[test]
fn test_e2e_dataloader_propagates_dataset_and_collate_errors() {
    // 1. Dataset::get error in batch 1 (indices 4..8, failing at index 7).
    let ds = Arc::new(FaultyDataset {
        len: 12,
        fail_at: 7,
    });
    let sampler = SequentialSampler::new(12);
    let cfg = DataLoaderConfig {
        batch_size: 4,
        num_workers: 3,
        prefetch_factor: 2,
        drop_last: false,
    };
    let results: Vec<Result<Vec<usize>>> = DataLoader::start(ds, &sampler, cfg, Ok).collect();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].as_ref().expect("batch 0 ok"), &vec![0, 1, 2, 3]);
    assert!(matches!(results[1], Err(DataError::InvalidData(_))));
    assert_eq!(
        results[2].as_ref().expect("batch 2 ok"),
        &vec![8, 9, 10, 11]
    );

    // 2. Collate error on a specific batch surfaces cleanly without deadlocking workers.
    let ok_ds = Arc::new(InMemoryDataset::new((0..12_usize).collect()));
    let col_results: Vec<Result<usize>> =
        DataLoader::start(ok_ds, &sampler, cfg, |items: Vec<usize>| {
            if items.contains(&5) {
                Err(DataError::InvalidData("collate rejected item 5".to_owned()))
            } else {
                Ok(items.into_iter().sum())
            }
        })
        .collect();
    assert_eq!(col_results.len(), 3);
    assert_eq!(col_results[0].as_ref().expect("sum 0..4"), &6);
    assert!(col_results[1].is_err());
    assert_eq!(col_results[2].as_ref().expect("sum 8..12"), &38);
}

#[test]
fn test_e2e_dataloader_end_to_end_jsonl_image_wav_pipeline_with_collate() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. JSONL -> DataLoader batched text lengths
    let jsonl_path = dir.path().join("pipe.jsonl");
    {
        let mut f = File::create(&jsonl_path).expect("jsonl");
        for i in 0..9 {
            writeln!(
                f,
                "{}",
                serde_json::to_string(&Record {
                    id: i,
                    tag: "t".to_owned(),
                    payload: "a".repeat(i + 1),
                })
                .expect("ser")
            )
            .expect("write");
        }
    }
    let jds = Arc::new(JsonlDataset::<Record>::open(&jsonl_path).expect("open jsonl"));
    let j_sampler = DeterministicShuffleSampler::new(jds.len(), 11);
    let j_cfg = DataLoaderConfig {
        batch_size: 4,
        num_workers: 2,
        prefetch_factor: 2,
        drop_last: false,
    };
    let mut seen_ids = Vec::new();
    for batch in DataLoader::start(jds, &j_sampler, j_cfg, |items| {
        Ok(items
            .into_iter()
            .map(|r| (r.id, r.payload.len()))
            .collect::<Vec<_>>())
    }) {
        for (id, len) in batch.expect("jsonl batch") {
            assert_eq!(len, id + 1);
            seen_ids.push(id);
        }
    }
    seen_ids.sort_unstable();
    assert_eq!(seen_ids, (0..9).collect::<Vec<_>>());

    // 2. ImageDataset -> DataLoader collated flat [B, 3, 4, 4] tensor + labels
    let mut img_entries = Vec::new();
    for i in 0..6_i32 {
        let p = dir.path().join(format!("img_{i}.png"));
        image::RgbImage::from_pixel(8, 8, image::Rgb([(i * 40) as u8, 128, 255]))
            .save(&p)
            .expect("save img");
        img_entries.push((p, i));
    }
    let ids = Arc::new(ImageDataset::new(img_entries, Some((4, 4))));
    let i_sampler = SequentialSampler::new(ids.len());
    let img_batches: Vec<(Vec<f32>, Vec<i32>)> = DataLoader::start(
        ids,
        &i_sampler,
        DataLoaderConfig {
            batch_size: 3,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        },
        |items| {
            let mut tensor = Vec::with_capacity(items.len() * 3 * 4 * 4);
            let mut labels = Vec::with_capacity(items.len());
            for it in items {
                tensor.extend_from_slice(&it.pixels);
                labels.push(it.label);
            }
            Ok((tensor, labels))
        },
    )
    .collect::<Result<Vec<_>>>()
    .expect("img batches");
    assert_eq!(img_batches.len(), 2);
    assert_eq!(img_batches[0].0.len(), 3 * 3 * 4 * 4);
    assert_eq!(img_batches[0].1, vec![0, 1, 2]);
    assert_eq!(img_batches[1].1, vec![3, 4, 5]);

    // 3. WavAudioDataset -> DataLoader padded [B, max_len] waveform batch
    let mut wav_paths = Vec::new();
    for (idx, len) in [40_usize, 80, 60, 100].into_iter().enumerate() {
        let p = dir.path().join(format!("clip_{idx}.wav"));
        let samples: Vec<i16> = (0..len).map(|s| (s as i16) * 50).collect();
        write_int16_wav(&p, 16_000, 1, &samples);
        wav_paths.push(p);
    }
    let wds = Arc::new(WavAudioDataset::new(wav_paths));
    let w_sampler = SequentialSampler::new(wds.len());
    let wav_batches: Vec<(usize, Vec<usize>)> = DataLoader::start(
        wds,
        &w_sampler,
        DataLoaderConfig {
            batch_size: 2,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        },
        |items| {
            let max_len = items.iter().map(|a| a.samples.len()).max().unwrap_or(0);
            let lengths: Vec<usize> = items.iter().map(|a| a.samples.len()).collect();
            let mut padded = vec![0.0_f32; items.len() * max_len];
            for (b, a) in items.iter().enumerate() {
                padded[b * max_len..b * max_len + a.samples.len()].copy_from_slice(&a.samples);
            }
            assert_eq!(padded.len(), items.len() * max_len);
            Ok((max_len, lengths))
        },
    )
    .collect::<Result<Vec<_>>>()
    .expect("wav batches");
    assert_eq!(wav_batches, vec![(80, vec![40, 80]), (100, vec![60, 100])]);
}

// ===========================================================================
// Group E: Vision & Audio Augmentations
// ===========================================================================

#[test]
fn test_e2e_augment_horizontal_flip_involution_and_channel_independence() {
    let (c, h, w) = (3, 4, 5);
    let mut orig = Vec::with_capacity(c * h * w);
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                orig.push((ch * 100 + y * 10 + x) as f32);
            }
        }
    }

    let mut flipped = orig.clone();
    horizontal_flip_chw(&mut flipped, c, h, w);
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                let got = flipped[(ch * h + y) * w + x];
                let exp = orig[(ch * h + y) * w + (w - 1 - x)];
                assert_eq!(got, exp, "mismatch at ch={ch} y={y} x={x}");
            }
        }
    }

    // Involution: flipping twice recovers the exact original tensor bit-for-bit.
    horizontal_flip_chw(&mut flipped, c, h, w);
    assert_eq!(flipped, orig);
}

#[test]
fn test_e2e_augment_crop_chw_subregion_and_full_identity() {
    let (c, h, w) = (3, 5, 6);
    let mut src = Vec::with_capacity(c * h * w);
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                src.push((ch * 1000 + y * 10 + x) as f32);
            }
        }
    }

    let cropped = crop_chw(&src, c, h, w, 1, 2, 3, 4);
    assert_eq!(cropped.len(), c * 3 * 4);
    for ch in 0..c {
        for y in 0..3 {
            for x in 0..4 {
                let got = cropped[(ch * 3 + y) * 4 + x];
                let exp = src[(ch * h + (1 + y)) * w + (2 + x)];
                assert_eq!(got, exp);
            }
        }
    }

    // Full-frame crop equals identity.
    let full = crop_chw(&src, c, h, w, 0, 0, h, w);
    assert_eq!(full, src);
}

#[test]
fn test_e2e_augment_normalize_chw_standardization_and_near_zero_std_guard() {
    let (h, w) = (2, 2);
    let mut px = vec![
        0.485, 0.714, 0.256, 0.485, // R
        0.456, 0.680, 0.232, 0.456, // G
        0.406, 0.631, 0.181, 0.406, // B
    ];
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];
    normalize_chw(&mut px, &mean, &std, h, w);

    // Channel 0: [0, +1, -1, 0]
    assert!(px[0].abs() < 1e-5);
    assert!((px[1] - 1.0).abs() < 1e-5);
    assert!((px[2] + 1.0).abs() < 1e-5);
    // Channel 1: [0, +1, -1, 0]
    assert!(px[4].abs() < 1e-5);
    assert!((px[5] - 1.0).abs() < 1e-5);
    assert!((px[6] + 1.0).abs() < 1e-5);
    // Channel 2: [0, +1, -1, 0]
    assert!(px[8].abs() < 1e-5);
    assert!((px[9] - 1.0).abs() < 1e-5);
    assert!((px[10] + 1.0).abs() < 1e-5);

    // Zero std must be clamped by 1e-8 so no NaN/Inf is produced.
    let mut zero_std_px = vec![0.5_f32, 0.5, 0.5, 0.5];
    normalize_chw(&mut zero_std_px, &[0.5], &[0.0], 2, 2);
    assert!(zero_std_px.iter().all(|v| v.is_finite() && v.abs() < 1e-6));
}

#[test]
fn test_e2e_augment_spec_augment_time_freq_masks_and_clamping() {
    let (frames, bins) = (10, 8);
    let mut spec = vec![3.5_f32; frames * bins];
    spec_augment_mask(&mut spec, frames, bins, (2, 3), (4, 2));

    for t in 0..frames {
        for f in 0..bins {
            let v = spec[t * bins + f];
            let masked = (2..5).contains(&t) || (4..6).contains(&f);
            if masked {
                assert_eq!(v, 0.0, "cell ({t},{f}) must be masked");
            } else {
                assert_eq!(v, 3.5, "cell ({t},{f}) must remain untouched");
            }
        }
    }

    // Zero-length masks leave spectrogram completely untouched.
    let mut untouched = vec![2.0_f32; frames * bins];
    spec_augment_mask(&mut untouched, frames, bins, (0, 0), (0, 0));
    assert!(untouched.iter().all(|&v| v == 2.0));

    // Oversized mask lengths clamp cleanly to spectrogram bounds without panicking.
    let mut clamped = vec![1.0_f32; frames * bins];
    spec_augment_mask(&mut clamped, frames, bins, (8, 50), (6, 50));
    assert_eq!(clamped[0], 1.0);
    assert_eq!(clamped[9 * bins], 0.0);
    assert_eq!(clamped[7], 0.0);
}

#[test]
fn test_e2e_augment_composed_vision_pipeline_determinism_and_shape() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut entries = Vec::new();
    for i in 0..8_i32 {
        let p = dir.path().join(format!("aug_{i}.png"));
        let mut img = image::RgbImage::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                img.put_pixel(
                    x,
                    y,
                    image::Rgb([((x * 20 + i as u32 * 10) & 255) as u8, (y * 30) as u8, 200]),
                );
            }
        }
        img.save(&p).expect("save aug png");
        entries.push((p, i));
    }

    let ds = Arc::new(ImageDataset::new(entries, None));
    let run_pipeline = || -> Vec<Vec<f32>> {
        let sampler = DeterministicShuffleSampler::new(ds.len(), 404);
        let cfg = DataLoaderConfig {
            batch_size: 4,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        };
        DataLoader::start(Arc::clone(&ds), &sampler, cfg, |items| {
            let mut batch_out = Vec::with_capacity(items.len() * 3 * 4 * 4);
            for sample in items {
                // Deterministic per-label crop offset + flip + ImageNet normalization.
                let top = (sample.label as usize) % 4;
                let left = ((sample.label as usize) * 3) % 4;
                let mut cropped = crop_chw(
                    &sample.pixels,
                    3,
                    sample.height,
                    sample.width,
                    top,
                    left,
                    4,
                    4,
                );
                if sample.label % 2 == 1 {
                    horizontal_flip_chw(&mut cropped, 3, 4, 4);
                }
                normalize_chw(&mut cropped, &[0.5, 0.5, 0.5], &[0.5, 0.5, 0.5], 4, 4);
                assert!(
                    cropped
                        .iter()
                        .all(|v| v.is_finite() && (-1.01..=1.01).contains(v))
                );
                batch_out.extend_from_slice(&cropped);
            }
            Ok(batch_out)
        })
        .collect::<Result<Vec<_>>>()
        .expect("augmented pipeline")
    };

    let run1 = run_pipeline();
    let run2 = run_pipeline();
    assert_eq!(run1.len(), 2);
    assert_eq!(run1[0].len(), 4 * 3 * 4 * 4);
    assert_eq!(
        run1, run2,
        "composed vision pipeline must be 100% deterministic"
    );
}

// ===========================================================================
// Group F: Feature-Gated Lance Columnar Audio Dataset E2E Tests
// ===========================================================================

#[cfg(feature = "lance")]
mod lance_e2e_tests {
    use std::sync::Arc;

    use tensa_data::{
        DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, LanceAudioDataset,
        LanceWriteMode, MultimodalAudioRecord, SamplerCheckpoint,
    };

    fn synth_record(idx: usize) -> MultimodalAudioRecord {
        let wav: Vec<f32> = (0..320)
            .map(|t| ((t as f32 + idx as f32) * 0.04).sin() * 0.6)
            .collect();
        MultimodalAudioRecord {
            id: format!("utt_{idx:04}"),
            text: format!("utterance {idx}"),
            lang: if idx.is_multiple_of(2) { "zh" } else { "en" }.to_owned(),
            speaker: format!("spk_{}", idx % 3),
            sample_rate: 24_000,
            wav_pcm16: MultimodalAudioRecord::wav_from_f32_normalized(&wav),
            f0_hz: vec![120.0 + idx as f32, 0.0],
            phoneme_ids: vec![1, 2, 3],
            durations: vec![4, 5, 6],
            domain: (idx % 2) as u32,
        }
    }

    #[test]
    fn test_e2e_lance_create_append_overwrite_versioning() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let uri = tmp.path().join("ver.lance").to_string_lossy().into_owned();

        let batch1: Vec<_> = (0..4).map(synth_record).collect();
        let ds1 = LanceAudioDataset::write_records(&uri, &batch1, LanceWriteMode::Create)
            .expect("create");
        assert_eq!(ds1.len(), 4);
        assert_eq!(ds1.version(), 1);
        assert_eq!(ds1.uri(), uri);

        // Creating again at same URI must fail.
        assert!(LanceAudioDataset::write_records(&uri, &batch1, LanceWriteMode::Create).is_err());

        // Append increases row count and version.
        let batch2: Vec<_> = (4..7).map(synth_record).collect();
        let ds2 = LanceAudioDataset::write_records(&uri, &batch2, LanceWriteMode::Append)
            .expect("append");
        assert_eq!(ds2.len(), 7);
        assert!(ds2.version() > ds1.version());

        // Overwrite replaces all rows with a fresh version.
        let batch3: Vec<_> = (10..12).map(synth_record).collect();
        let ds3 = LanceAudioDataset::write_records(&uri, &batch3, LanceWriteMode::Overwrite)
            .expect("overwrite");
        assert_eq!(ds3.len(), 2);
        assert!(ds3.version() > ds2.version());
        assert_eq!(ds3.get(0).expect("row 0").id, "utt_0010");
    }

    #[test]
    fn test_e2e_lance_wav_pcm16_normalization_and_roundtrip_fidelity() {
        let unit = [-1.0_f32, -0.5, 0.0, 0.5, 1.0];
        let pcm_unit = MultimodalAudioRecord::wav_from_f32_normalized(&unit);
        let rec = MultimodalAudioRecord {
            wav_pcm16: pcm_unit,
            ..synth_record(0)
        };
        let back = rec.wav_to_f32();
        for (&a, &b) in unit.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-4, "unit roundtrip {a} vs {b}");
        }

        // Slight overdrive (1.0..=16.0) scales cleanly to ~0.999 peak without wrap.
        let over = MultimodalAudioRecord::wav_from_f32_normalized(&[-4.0, 0.0, 4.0]);
        assert!(over[0] < -32_000 && over[2] > 32_000);

        // Unnormalized int16-scale float input (16.0..=40000.0) divides by 32768.
        let i16_flt = MultimodalAudioRecord::wav_from_f32_normalized(&[-16_384.0, 16_384.0]);
        assert!((i16_flt[0] + 16_384).abs() <= 2);
        assert!((i16_flt[1] - 16_384).abs() <= 2);

        // Extreme peak (> 40000.0) normalizes by peak without overflow.
        let huge = MultimodalAudioRecord::wav_from_f32_normalized(&[-100_000.0, 100_000.0]);
        assert_eq!(huge[0], -32_767);
        assert_eq!(huge[1], 32_767);
    }

    #[test]
    fn test_e2e_lance_zero_rewrite_merge_columns_and_read_f32_projection() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let uri = tmp
            .path()
            .join("merge.lance")
            .to_string_lossy()
            .into_owned();

        let recs: Vec<_> = (0..6).map(synth_record).collect();
        let mut ds =
            LanceAudioDataset::write_records(&uri, &recs, LanceWriteMode::Create).expect("create");
        let ids: Vec<String> = recs.iter().map(|r| r.id.clone()).collect();
        let scores: Vec<f32> = (0..6).map(|i| 4.0 + 0.1 * i as f32).collect();
        let v1 = ds
            .merge_f32_column("quality", &ids, &scores)
            .expect("merge f32");
        assert!(v1 >= 2);

        let emb: Vec<f32> = (0..6 * 4).map(|i| i as f32 * 0.25).collect();
        let v2 = ds
            .merge_embedding_column("emb4", 4, &ids, &emb)
            .expect("merge emb");
        assert!(v2 > v1);

        let reopened = LanceAudioDataset::open(&uri).expect("reopen");
        let cols = reopened.column_names();
        assert!(cols.contains(&"quality".to_owned()));
        assert!(cols.contains(&"emb4".to_owned()));

        let proj = reopened
            .read_f32_column("quality", &[5, 0, 3])
            .expect("read projected f32");
        assert!((proj[0] - 4.5).abs() < 1e-5);
        assert!((proj[1] - 4.0).abs() < 1e-5);
        assert!((proj[2] - 4.3).abs() < 1e-5);
        assert_eq!(reopened.get(4).expect("row 4"), recs[4]);
    }

    #[test]
    fn test_e2e_lance_mid_epoch_dataloader_resume_and_error_boundaries() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let uri = tmp
            .path()
            .join("resume.lance")
            .to_string_lossy()
            .into_owned();

        let recs: Vec<_> = (0..11).map(synth_record).collect();
        let ds = Arc::new(
            LanceAudioDataset::write_records(&uri, &recs, LanceWriteMode::Create).expect("create"),
        );

        // Empty take_batch / read_f32_column return empty vec; OOB returns Err.
        assert!(ds.take_batch(&[]).expect("empty take").is_empty());
        assert!(ds.get(11).is_err());
        assert!(ds.take_batch(&[0, 11]).is_err());

        // Mid-epoch DataLoader resume over LanceAudioDataset.
        let sampler = DeterministicShuffleSampler::new(ds.len(), 99);
        let cfg = DataLoaderConfig {
            batch_size: 3,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        };
        let full_ids: Vec<String> = DataLoader::start(Arc::clone(&ds), &sampler, cfg, Ok)
            .collect::<tensa_data::Result<Vec<_>>>()
            .expect("full lance")
            .into_iter()
            .flatten()
            .map(|r| r.id)
            .collect();

        let ckpt_json = serde_json::to_string(&sampler.checkpoint_at(6)).expect("ser");
        let ckpt: SamplerCheckpoint = serde_json::from_str(&ckpt_json).expect("de");
        let resumed = DeterministicShuffleSampler::from_checkpoint(ds.len(), ckpt);
        let tail_ids: Vec<String> = DataLoader::start(ds, &resumed, cfg, Ok)
            .collect::<tensa_data::Result<Vec<_>>>()
            .expect("resumed lance")
            .into_iter()
            .flatten()
            .map(|r| r.id)
            .collect();
        assert_eq!(tail_ids, full_ids[6..]);
    }
}
