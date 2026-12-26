//! Domain D37 adversarial & deep E2E tests for `tensa-data` (`clade:VP-50`).
//!
//! 25 strictly orthogonal, deterministic, zero-network integration tests covering:
//! - Adversarial JSONL: invalid UTF-8 bytes, CRLF / no trailing newline / whitespace-only files,
//!   post-open truncation, per-record schema mismatch isolation, >32 KiB lines across BufReader
//!   boundaries, and 8-thread concurrent random access
//! - Adversarial WAV & Image: 4-channel downmix, extreme `i16::MIN`/`i16::MAX` PCM16 bounds,
//!   0-sample WAV header, truncated WAV body, 24-bit int WAV behavior, grayscale/RGBA PNGs, 1x1
//!   tiny & extreme-aspect resize, truncated PNG & corrupt magic bytes
//! - Samplers: 512-item 20-epoch bijection & quartile uniformity, extreme `u64::MAX`/`0` seeds &
//!   epochs, checkpoint cursor past `len` & malformed JSON, `SequentialSampler` zero/max cursors
//! - DataLoader: zero-value config clamping (`batch_size=0, num_workers=0, prefetch_factor=0`),
//!   early-drop cancellation joining all workers cleanly without deadlock, immediate drop without
//!   polling, fused exhausted iterator, custom oversampling & OOB sampler, mid-epoch single-batch
//!   error isolation preserving subsequent batches, single-item dataset matrix, variable-length
//!   collation with padding + attention mask, and sequence packing/truncation invariants
//! - Augmentations: degenerate flip/crop dimensions (`W=1`, `0x0`, all 4 corners), negative/zero
//!   std clamping & 4-channel normalize, SpecAugment zero-length / full-mask / exact-edge clamping.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::HashSet,
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use image::{DynamicImage, GrayImage, ImageBuffer, Luma, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use tensa_data::{
    DataError, DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, ImageDataset,
    InMemoryDataset, JsonlDataset, Result, Sampler, SamplerCheckpoint, SequentialSampler,
    WavAudioDataset, crop_chw, horizontal_flip_chw, normalize_chw, spec_augment_mask,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Record {
    id: usize,
    text: String,
}

struct CustomVecSampler(Vec<usize>);

impl Sampler for CustomVecSampler {
    fn indices(&self) -> Vec<usize> {
        self.0.clone()
    }
}

struct SlowDataset {
    len: usize,
    delay: Duration,
    reads: Arc<AtomicUsize>,
}

impl Dataset for SlowDataset {
    type Item = usize;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        if index >= self.len {
            return Err(DataError::InvalidData(format!("oob {index}")));
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        thread::sleep(self.delay);
        Ok(index)
    }
}

struct FailingAtIndexDataset {
    len: usize,
    bad_idx: usize,
}

impl Dataset for FailingAtIndexDataset {
    type Item = usize;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        if index == self.bad_idx {
            return Err(DataError::InvalidData(format!("injected fault at {index}")));
        }
        if index >= self.len {
            return Err(DataError::InvalidData(format!("oob {index}")));
        }
        Ok(index * 10)
    }
}

fn write_wav_i16(path: &Path, channels: u16, sample_rate: u32, samples: &[i16]) -> Result<()> {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(())
}

// ================================================================================================
// Section A: Adversarial JSONL Dataset (Tests 1-5)
// ================================================================================================

#[test]
fn test_adv_jsonl_invalid_utf8_bytes_rejected_on_open() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("bad_utf8.jsonl");
    let mut bytes = br#"{"id":0,"text":"ok"}"#.to_vec();
    bytes.push(b'\n');
    bytes.extend_from_slice(&[0xFF, 0xFE, 0xFD, b'\n']);
    fs::write(&path, bytes).expect("write");

    let err = JsonlDataset::<Record>::open(&path).unwrap_err();
    assert!(
        matches!(err, DataError::Io(_)),
        "expected Io invalid UTF-8 error, got {err:?}"
    );
}

#[test]
fn test_adv_jsonl_crlf_no_trailing_newline_and_whitespace_only_file() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Whitespace-only file -> 0 records, is_empty == true
    let ws_path = dir.path().join("whitespace.jsonl");
    fs::write(&ws_path, "   \r\n\t\t\n  \r\n").expect("write");
    let ws_ds = JsonlDataset::<Record>::open(&ws_path).expect("open ws");
    assert_eq!(ws_ds.len(), 0);
    assert!(ws_ds.is_empty());
    assert!(matches!(ws_ds.get(0), Err(DataError::InvalidData(_))));

    // CRLF + blank lines + final line WITHOUT trailing newline
    let crlf_path = dir.path().join("crlf.jsonl");
    let content = concat!(
        "  \r\n",
        r#"{"id":1,"text":"alpha"}"#,
        "\r\n\r\n",
        r#"{"id":2,"text":"beta"}"#,
        "\r\n",
        r#"{"id":3,"text":"gamma"}"#
    );
    fs::write(&crlf_path, content).expect("write");
    let ds = JsonlDataset::<Record>::open(&crlf_path).expect("open crlf");
    assert_eq!(ds.len(), 3);
    assert_eq!(ds.get(2).expect("2").text, "gamma");
    assert_eq!(ds.get(0).expect("0").text, "alpha");
    assert_eq!(ds.get(1).expect("1").text, "beta");
}

#[test]
fn test_adv_jsonl_truncated_or_deleted_after_open_returns_error_on_get() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("shrinking.jsonl");
    let line0 = "{\"id\":0,\"text\":\"first_record\"}\n";
    let line1 = "{\"id\":1,\"text\":\"second_record\"}\n";
    fs::write(&path, format!("{line0}{line1}")).expect("write");

    let ds = JsonlDataset::<Record>::open(&path).expect("open");
    assert_eq!(ds.len(), 2);

    // Truncate file to just the first line -> get(1) reads empty string -> Json error
    fs::write(&path, line0).expect("truncate");
    assert_eq!(ds.get(0).expect("0 still ok").id, 0);
    assert!(matches!(ds.get(1), Err(DataError::Json(_))));

    // Delete file completely -> get(0) returns Io error
    fs::remove_file(&path).expect("remove");
    assert!(matches!(ds.get(0), Err(DataError::Io(_))));
}

#[test]
fn test_adv_jsonl_per_record_schema_mismatch_isolation_and_large_lines() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("mixed_and_long.jsonl");
    let big_text = "x".repeat(40_000); // > 32 KiB crosses multiple BufReader refills
    let r0 = serde_json::to_string(&Record {
        id: 0,
        text: big_text.clone(),
    })
    .expect("ser0");
    let r1_bad = r#"{"id":"not_an_integer","text":"bad_schema"}"#;
    let r2 = serde_json::to_string(&Record {
        id: 2,
        text: "after_big_and_bad".to_owned(),
    })
    .expect("ser2");
    fs::write(&path, format!("{r0}\n{r1_bad}\n{r2}\n")).expect("write");

    let ds = JsonlDataset::<Record>::open(&path).expect("open");
    assert_eq!(ds.len(), 3);
    assert_eq!(ds.get(0).expect("0").text.len(), 40_000);
    assert!(matches!(ds.get(1), Err(DataError::Json(_))));
    assert_eq!(ds.get(2).expect("2").text, "after_big_and_bad");
}

#[test]
fn test_adv_jsonl_concurrent_random_access_across_8_threads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("concurrent.jsonl");
    let mut body = String::new();
    for i in 0..80_usize {
        body.push_str(&format!("{{\"id\":{i},\"text\":\"payload_{i}\"}}\n"));
    }
    fs::write(&path, body).expect("write");
    let ds = Arc::new(JsonlDataset::<Record>::open(&path).expect("open"));

    let mut handles = Vec::new();
    for tid in 0..8_usize {
        let d = Arc::clone(&ds);
        handles.push(thread::spawn(move || {
            for step in 0..80_usize {
                let idx = (step * 17 + tid * 13) % 80;
                let rec = d.get(idx).expect("concurrent get");
                assert_eq!(rec.id, idx);
                assert_eq!(rec.text, format!("payload_{idx}"));
            }
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }
}

// ================================================================================================
// Section B: Adversarial WAV Audio & Image Datasets (Tests 6-9)
// ================================================================================================

#[test]
fn test_adv_wav_multichannel_4ch_downmix_extreme_pcm16_and_zero_samples() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 4-channel WAV: frame 0 = [i16::MAX, i16::MAX, 0, 0] -> avg = 0.5;
    //                frame 1 = [i16::MIN, i16::MIN, i16::MIN, i16::MIN] -> -32768/32767
    let p4 = dir.path().join("quad.wav");
    write_wav_i16(
        &p4,
        4,
        48_000,
        &[
            i16::MAX,
            i16::MAX,
            0,
            0,
            i16::MIN,
            i16::MIN,
            i16::MIN,
            i16::MIN,
        ],
    )
    .expect("write quad wav");

    // 0-sample valid WAV header
    let p0 = dir.path().join("zero_len.wav");
    write_wav_i16(&p0, 1, 16_000, &[]).expect("write zero wav");

    let ds = WavAudioDataset::new(vec![p4, p0]);
    let s4 = ds.get(0).expect("4ch");
    assert_eq!(s4.sample_rate, 48_000);
    assert_eq!(s4.samples.len(), 2);
    assert!(
        (s4.samples[0] - 0.5).abs() < 1e-4,
        "s4[0]={}",
        s4.samples[0]
    );
    let min_expected = f32::from(i16::MIN) / f32::from(i16::MAX);
    assert!(
        (s4.samples[1] - min_expected).abs() < 1e-5,
        "s4[1]={}",
        s4.samples[1]
    );

    let s0 = ds.get(1).expect("0-sample wav");
    assert_eq!(s0.sample_rate, 16_000);
    assert!(s0.samples.is_empty());
}

#[test]
fn test_adv_wav_truncated_body_and_24bit_int_error_boundary() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Truncated WAV: create a 500-sample WAV then chop off half the file
    let p_trunc = dir.path().join("trunc.wav");
    let data: Vec<i16> = (0..500).map(|i| (i * 10) as i16).collect();
    write_wav_i16(&p_trunc, 1, 16_000, &data).expect("write trunc wav");
    let raw = fs::read(&p_trunc).expect("read");
    fs::write(&p_trunc, &raw[..60]).expect("truncate wav");

    // 24-bit integer WAV (WavAudioDataset reads Int format as i16 -> hound returns FormatError or
    // Unsupported)
    let p24 = dir.path().join("int24.wav");
    let spec24 = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w24 = hound::WavWriter::create(&p24, spec24).expect("create 24bit");
    w24.write_sample(100_000_i32).expect("write 24bit");
    w24.finalize().expect("finalize 24bit");

    let ds = WavAudioDataset::new(vec![p_trunc, p24]);
    assert!(
        matches!(ds.get(0), Err(DataError::Wav(_))),
        "truncated wav must fail cleanly with DataError::Wav"
    );
    assert!(
        matches!(ds.get(1), Err(DataError::Wav(_))),
        "24-bit int wav exceeding i16 sample reader must return DataError::Wav"
    );
}

#[test]
fn test_adv_image_grayscale_rgba_1x1_and_extreme_aspect_resize() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Grayscale 2x3 PNG (pixel value 128 -> all 3 RGB channels equal 128/255)
    let p_gray = dir.path().join("gray.png");
    let gray: GrayImage = ImageBuffer::from_pixel(3, 2, Luma([128_u8]));
    DynamicImage::ImageLuma8(gray)
        .save(&p_gray)
        .expect("save gray");

    // RGBA 2x2 PNG with semi-transparent alpha (alpha discarded cleanly into 3-channel RGB)
    let p_rgba = dir.path().join("rgba.png");
    let rgba: RgbaImage = ImageBuffer::from_pixel(2, 2, Rgba([255_u8, 0, 51, 64]));
    DynamicImage::ImageRgba8(rgba)
        .save(&p_rgba)
        .expect("save rgba");

    // 1x1 tiny PNG
    let p_1x1 = dir.path().join("tiny.png");
    let tiny: RgbaImage = ImageBuffer::from_pixel(1, 1, Rgba([10_u8, 20, 30, 255]));
    DynamicImage::ImageRgba8(tiny)
        .save(&p_1x1)
        .expect("save 1x1");

    let ds = ImageDataset::new(
        vec![(p_gray.clone(), 0), (p_rgba, 1), (p_1x1.clone(), 2)],
        None,
    );
    let g = ds.get(0).expect("gray");
    assert_eq!((g.height, g.width, g.pixels.len()), (2, 3, 18));
    let expected_gray = 128.0_f32 / 255.0;
    for &p in &g.pixels {
        assert!((p - expected_gray).abs() < 1e-5);
    }

    let r = ds.get(1).expect("rgba");
    assert_eq!((r.height, r.width, r.pixels.len()), (2, 2, 12));
    assert!((r.pixels[0] - 1.0).abs() < 1e-5); // R
    assert!(r.pixels[4].abs() < 1e-5); // G
    assert!((r.pixels[8] - 51.0 / 255.0).abs() < 1e-5); // B

    let t = ds.get(2).expect("1x1");
    assert_eq!((t.height, t.width, t.pixels.len()), (1, 1, 3));

    // Extreme aspect resize on 1x1 -> (16, 4)
    let ds_rs = ImageDataset::new(vec![(p_1x1, 7)], Some((16, 4)));
    let rs = ds_rs.get(0).expect("resized");
    assert_eq!(
        (rs.height, rs.width, rs.pixels.len(), rs.label),
        (16, 4, 3 * 16 * 4, 7)
    );
    assert!(rs.pixels.iter().all(|&v| (0.0..=1.0).contains(&v)));
}

#[test]
fn test_adv_image_truncated_png_and_wrong_extension_corrupt_rejection() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Valid PNG truncated halfway
    let p_trunc = dir.path().join("trunc.png");
    let img: GrayImage = ImageBuffer::from_pixel(16, 16, Luma([200_u8]));
    DynamicImage::ImageLuma8(img).save(&p_trunc).expect("save");
    let raw = fs::read(&p_trunc).expect("read");
    fs::write(&p_trunc, &raw[..raw.len() / 2]).expect("truncate");

    // Corrupt garbage with .jpg extension
    let p_bad = dir.path().join("fake.jpg");
    fs::write(&p_bad, b"NOT_A_JPEG_FILE_HEADER_12345").expect("write");

    let ds = ImageDataset::new(vec![(p_trunc, 0), (p_bad, 1)], None);
    assert!(matches!(ds.get(0), Err(DataError::Image(_))));
    assert!(matches!(ds.get(1), Err(DataError::Image(_))));
}

// ================================================================================================
// Section C: Sampler Bijection, Overflow & Checkpoint Boundaries (Tests 10-13)
// ================================================================================================

#[test]
fn test_adv_sampler_shuffle_bijection_and_statistical_uniformity() {
    let n = 512_usize;
    let mut first_slots = Vec::with_capacity(20);
    for epoch in 0..20_u64 {
        let perm = DeterministicShuffleSampler::new(n, 0xCAFE_BABE_1234_5678)
            .with_epoch(epoch)
            .indices();
        assert_eq!(perm.len(), n);
        let uniq: HashSet<usize> = perm.iter().copied().collect();
        assert_eq!(uniq.len(), n, "epoch {epoch} is not a bijection");
        assert!(perm.iter().all(|&x| x < n));
        let fixed_points = perm.iter().enumerate().filter(|&(i, &v)| i == v).count();
        assert!(
            fixed_points < 20,
            "epoch {epoch} suspiciously high fixed points: {fixed_points}"
        );
        first_slots.push(perm[0]);
    }
    // First slots across 20 epochs must span multiple distinct quartiles (non-degenerate RNG)
    let quartiles: HashSet<usize> = first_slots.iter().map(|&x| x / 128).collect();
    assert!(
        quartiles.len() >= 3,
        "poor uniformity across quartiles: {first_slots:?}"
    );
}

#[test]
fn test_adv_sampler_extreme_seeds_u64_max_zero_and_epoch_overflow() {
    let a = DeterministicShuffleSampler::new(32, 0)
        .with_epoch(0)
        .indices();
    let b = DeterministicShuffleSampler::new(32, u64::MAX)
        .with_epoch(u64::MAX)
        .indices();
    let c = DeterministicShuffleSampler::new(32, u64::MAX)
        .with_epoch(u64::MAX - 1)
        .indices();

    for p in [&a, &b, &c] {
        let mut sorted = p.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..32).collect::<Vec<_>>());
    }
    assert_ne!(a, b);
    assert_ne!(b, c);
}

#[test]
fn test_adv_sampler_checkpoint_cursor_past_len_and_malformed_json() {
    let ckpt = SamplerCheckpoint {
        seed: 77,
        epoch: 3,
        cursor: usize::MAX,
    };
    let resumed = DeterministicShuffleSampler::from_checkpoint(20, ckpt);
    assert!(resumed.indices().is_empty());

    let ckpt_exact = SamplerCheckpoint {
        seed: 77,
        epoch: 3,
        cursor: 20,
    };
    assert!(
        DeterministicShuffleSampler::from_checkpoint(20, ckpt_exact)
            .indices()
            .is_empty()
    );

    // Malformed / missing-field JSON rejected cleanly
    assert!(serde_json::from_str::<SamplerCheckpoint>(r#"{"seed":1}"#).is_err());
    assert!(
        serde_json::from_str::<SamplerCheckpoint>(r#"{"seed":"abc","epoch":0,"cursor":0}"#)
            .is_err()
    );
}

#[test]
fn test_adv_sequential_sampler_zero_len_and_cursor_boundaries() {
    assert!(SequentialSampler::new(0).indices().is_empty());
    assert!(SequentialSampler::from_cursor(0, 0).indices().is_empty());
    assert!(SequentialSampler::from_cursor(0, 100).indices().is_empty());
    assert!(SequentialSampler::from_cursor(5, 5).indices().is_empty());
    assert!(
        SequentialSampler::from_cursor(5, usize::MAX)
            .indices()
            .is_empty()
    );
    assert_eq!(SequentialSampler::from_cursor(5, 4).indices(), vec![4]);
}

// ================================================================================================
// Section D: Adversarial DataLoader Concurrency, Cancellation & Collation (Tests 14-22)
// ================================================================================================

#[test]
fn test_adv_dataloader_degenerate_zero_config_clamping() {
    let ds = Arc::new(InMemoryDataset::new(vec![10_usize, 20, 30, 40]));
    let sampler = SequentialSampler::new(ds.len());
    let cfg = DataLoaderConfig {
        batch_size: 0,      // clamped to 1
        num_workers: 0,     // clamped to 1
        prefetch_factor: 0, // clamped to 1
        drop_last: false,
    };
    let loader = DataLoader::start(ds, &sampler, cfg, Ok);
    assert_eq!(loader.len(), 4);
    assert!(!loader.is_empty());
    let batches: Vec<Vec<usize>> = loader.collect::<Result<_>>().expect("collect");
    assert_eq!(batches, vec![vec![10], vec![20], vec![30], vec![40]]);
}

#[test]
fn test_adv_dataloader_early_drop_cancellation_joins_all_workers_cleanly() {
    let reads = Arc::new(AtomicUsize::new(0));
    let ds = Arc::new(SlowDataset {
        len: 400,
        delay: Duration::from_millis(5),
        reads: Arc::clone(&reads),
    });
    let sampler = SequentialSampler::new(ds.len());
    let cfg = DataLoaderConfig {
        batch_size: 4,
        num_workers: 4,
        prefetch_factor: 2,
        drop_last: false,
    };
    let t0 = Instant::now();
    {
        let mut loader = DataLoader::start(ds, &sampler, cfg, Ok);
        let b0 = loader.next().expect("b0").expect("ok");
        let b1 = loader.next().expect("b1").expect("ok");
        assert_eq!(b0, vec![0, 1, 2, 3]);
        assert_eq!(b1, vec![4, 5, 6, 7]);
        // Drop immediately while 98 batches remain in job queue!
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "early drop stalled waiting for remaining batches: {elapsed:?}"
    );
    // Workers must have stopped early instead of reading all 400 items
    assert!(
        reads.load(Ordering::Relaxed) < 150,
        "workers did not cancel early: reads={}",
        reads.load(Ordering::Relaxed)
    );
}

#[test]
fn test_adv_dataloader_drop_immediately_without_calling_next() {
    // Non-empty dataset with 8 workers dropped immediately without polling
    let ds = Arc::new(InMemoryDataset::new((0..200_usize).collect()));
    let sampler = DeterministicShuffleSampler::new(200, 99);
    let loader = DataLoader::start(
        ds,
        &sampler,
        DataLoaderConfig {
            batch_size: 8,
            num_workers: 8,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    assert_eq!(loader.len(), 25);
    drop(loader);

    // Empty dataset dropped immediately
    let empty_ds = Arc::new(InMemoryDataset::<usize>::new(Vec::new()));
    let empty_loader = DataLoader::start(
        empty_ds,
        &SequentialSampler::new(0),
        DataLoaderConfig::default(),
        Ok,
    );
    assert!(empty_loader.is_empty());
    drop(empty_loader);
}

#[test]
fn test_adv_dataloader_exhausted_iterator_stays_none_and_len_immutable() {
    let ds = Arc::new(InMemoryDataset::new(vec![1_usize, 2, 3]));
    let mut loader = DataLoader::start(
        ds,
        &SequentialSampler::new(3),
        DataLoaderConfig {
            batch_size: 2,
            num_workers: 2,
            prefetch_factor: 1,
            drop_last: false,
        },
        Ok,
    );
    assert_eq!(loader.len(), 2);
    assert_eq!(loader.next().expect("b0").expect("ok"), vec![1, 2]);
    assert_eq!(loader.next().expect("b1").expect("ok"), vec![3]);
    assert!(loader.next().is_none());
    assert!(loader.next().is_none());
    assert!(loader.next().is_none());
    assert_eq!(loader.len(), 2);
}

#[test]
fn test_adv_dataloader_custom_sampler_duplicate_and_oob_indices() {
    let ds = Arc::new(InMemoryDataset::new(vec![100_usize, 200, 300]));

    // Oversampling with duplicate indices preserves exact sequence
    let dup_sampler = CustomVecSampler(vec![2, 0, 2, 2, 1, 0]);
    let loader = DataLoader::start(
        Arc::clone(&ds),
        &dup_sampler,
        DataLoaderConfig {
            batch_size: 2,
            num_workers: 3,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    let out: Vec<Vec<usize>> = loader.collect::<Result<_>>().expect("oversample");
    assert_eq!(out, vec![vec![300, 100], vec![300, 300], vec![200, 100]]);

    // OOB index in batch 1 fails ONLY batch 1; batch 0 & 2 succeed
    let oob_sampler = CustomVecSampler(vec![0, 1, 2, 99, 1, 2]);
    let oob_loader = DataLoader::start(
        ds,
        &oob_sampler,
        DataLoaderConfig {
            batch_size: 2,
            num_workers: 3,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    let results: Vec<Result<Vec<usize>>> = oob_loader.collect();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].as_ref().expect("b0"), &vec![100, 200]);
    assert!(matches!(results[1], Err(DataError::InvalidData(_))));
    assert_eq!(results[2].as_ref().expect("b2"), &vec![200, 300]);
}

#[test]
fn test_adv_dataloader_error_in_middle_batch_preserves_subsequent_batches() {
    let ds = Arc::new(FailingAtIndexDataset {
        len: 15,
        bad_idx: 7, // inside batch 2 (indices 6, 7, 8)
    });
    let loader = DataLoader::start(
        ds,
        &SequentialSampler::new(15),
        DataLoaderConfig {
            batch_size: 3,
            num_workers: 4,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    let res: Vec<Result<Vec<usize>>> = loader.collect();
    assert_eq!(res.len(), 5);
    assert_eq!(res[0].as_ref().expect("b0"), &vec![0, 10, 20]);
    assert_eq!(res[1].as_ref().expect("b1"), &vec![30, 40, 50]);
    assert!(matches!(res[2], Err(DataError::InvalidData(_))));
    assert_eq!(res[3].as_ref().expect("b3"), &vec![90, 100, 110]);
    assert_eq!(res[4].as_ref().expect("b4"), &vec![120, 130, 140]);
}

#[test]
fn test_adv_dataloader_single_item_dataset_all_drop_last_and_batch_combos() {
    let ds = Arc::new(InMemoryDataset::new(vec![42_usize]));
    let sampler = SequentialSampler::new(1);

    for num_workers in [1_usize, 4] {
        // bs=1, drop_last=false -> 1 batch
        let l1 = DataLoader::start(
            Arc::clone(&ds),
            &sampler,
            DataLoaderConfig {
                batch_size: 1,
                num_workers,
                prefetch_factor: 1,
                drop_last: false,
            },
            Ok,
        );
        assert_eq!(l1.collect::<Result<Vec<_>>>().expect("l1"), vec![vec![42]]);

        // bs=1, drop_last=true -> 1 full batch
        let l2 = DataLoader::start(
            Arc::clone(&ds),
            &sampler,
            DataLoaderConfig {
                batch_size: 1,
                num_workers,
                prefetch_factor: 1,
                drop_last: true,
            },
            Ok,
        );
        assert_eq!(l2.collect::<Result<Vec<_>>>().expect("l2"), vec![vec![42]]);

        // bs=4, drop_last=false -> 1 partial batch
        let l3 = DataLoader::start(
            Arc::clone(&ds),
            &sampler,
            DataLoaderConfig {
                batch_size: 4,
                num_workers,
                prefetch_factor: 1,
                drop_last: false,
            },
            Ok,
        );
        assert_eq!(l3.collect::<Result<Vec<_>>>().expect("l3"), vec![vec![42]]);

        // bs=4, drop_last=true -> 0 batches
        let l4 = DataLoader::start(
            Arc::clone(&ds),
            &sampler,
            DataLoaderConfig {
                batch_size: 4,
                num_workers,
                prefetch_factor: 1,
                drop_last: true,
            },
            Ok,
        );
        assert!(l4.is_empty());
        assert!(l4.collect::<Result<Vec<_>>>().expect("l4").is_empty());
    }
}

#[test]
fn test_adv_dataloader_collation_variable_length_padding_and_attention_mask() {
    #[derive(Debug, PartialEq, Eq)]
    struct PaddedBatch {
        input_ids: Vec<Vec<u32>>,
        attention_mask: Vec<Vec<u8>>,
        max_len: usize,
    }

    let seqs: Vec<Vec<u32>> = vec![
        vec![1, 2],
        vec![3, 4, 5, 6, 7],
        vec![],
        vec![8, 9, 10],
        vec![11],
        vec![12, 13, 14, 15],
    ];
    let ds = Arc::new(InMemoryDataset::new(seqs));
    let sampler = DeterministicShuffleSampler::new(6, 12345);
    let pad_id = 0_u32;

    let run = |workers: usize| -> Vec<PaddedBatch> {
        let loader = DataLoader::start(
            Arc::clone(&ds),
            &sampler,
            DataLoaderConfig {
                batch_size: 3,
                num_workers: workers,
                prefetch_factor: 2,
                drop_last: false,
            },
            move |items| {
                let max_len = items.iter().map(Vec::len).max().unwrap_or(0);
                let mut input_ids = Vec::with_capacity(items.len());
                let mut attention_mask = Vec::with_capacity(items.len());
                for mut seq in items {
                    let real_len = seq.len();
                    seq.resize(max_len, pad_id);
                    let mut mask = vec![1_u8; real_len];
                    mask.resize(max_len, 0);
                    input_ids.push(seq);
                    attention_mask.push(mask);
                }
                Ok(PaddedBatch {
                    input_ids,
                    attention_mask,
                    max_len,
                })
            },
        );
        loader.collect::<Result<_>>().expect("collect padded")
    };

    let b1 = run(1);
    let b4 = run(4);
    assert_eq!(
        b1, b4,
        "1-worker and 4-worker padded collation must match bit-exact"
    );
    for batch in &b1 {
        for (ids, mask) in batch.input_ids.iter().zip(&batch.attention_mask) {
            assert_eq!(ids.len(), batch.max_len);
            assert_eq!(mask.len(), batch.max_len);
            for (&tok, &m) in ids.iter().zip(mask) {
                if m == 0 {
                    assert_eq!(tok, pad_id);
                }
            }
        }
    }
}

#[test]
fn test_adv_dataloader_sequence_packing_and_truncation_boundary_invariants() {
    let eos = 2_u32;
    let max_ctx = 6_usize;
    let docs: Vec<Vec<u32>> = vec![
        vec![10, 11, 12],
        vec![],
        vec![20, 21, 22, 23, 24, 25, 26, 27], // exceeds max_ctx -> truncated
        vec![30, 31],
        vec![40, 41, 42, 43],
    ];
    let ds = Arc::new(InMemoryDataset::new(docs));
    let loader = DataLoader::start(
        ds,
        &SequentialSampler::new(5),
        DataLoaderConfig {
            batch_size: 5,
            num_workers: 2,
            prefetch_factor: 1,
            drop_last: false,
        },
        move |items| {
            // Truncate each doc to max_ctx, append EOS if non-empty, pack into fixed max_ctx chunks
            let mut stream = Vec::new();
            for doc in items {
                if doc.is_empty() {
                    continue;
                }
                let take = doc.len().min(max_ctx.saturating_sub(1));
                stream.extend_from_slice(&doc[..take]);
                stream.push(eos);
            }
            let packed: Vec<Vec<u32>> = stream
                .chunks(max_ctx)
                .map(|c| {
                    let mut v = c.to_vec();
                    v.resize(max_ctx, 0);
                    v
                })
                .collect();
            Ok(packed)
        },
    );
    let batches: Vec<Vec<Vec<u32>>> = loader.collect::<Result<_>>().expect("packed");
    assert_eq!(batches.len(), 1);
    let chunks = &batches[0];
    // Doc0: [10,11,12,2] (4) + Doc2 trunc: [20,21,22,23,24,2] (6) + Doc3: [30,31,2] (3) + Doc4:
    // [40,41,42,43,2] (5) = 18 tokens -> 3 exact chunks of 6!
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0], vec![10, 11, 12, 2, 20, 21]);
    assert_eq!(chunks[1], vec![22, 23, 24, 2, 30, 31]);
    assert_eq!(chunks[2], vec![2, 40, 41, 42, 43, 2]);
}

// ================================================================================================
// Section E: Augmentation Edge Dimensions & Boundary Invariants (Tests 23-25)
// ================================================================================================

#[test]
fn test_adv_augment_flip_and_crop_edge_dimensions() {
    // W = 1 flip is identity
    let mut w1 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3, 1]
    let w1_orig = w1.clone();
    horizontal_flip_chw(&mut w1, 2, 3, 1);
    assert_eq!(w1, w1_orig);

    // W = 0 / H = 0 degenerate flip is no-op
    let mut empty: Vec<f32> = Vec::new();
    horizontal_flip_chw(&mut empty, 3, 0, 4);
    horizontal_flip_chw(&mut empty, 3, 4, 0);

    // Single-pixel 1x1 crops at all 4 corners of [2, 3, 4]
    let img: Vec<f32> = (0..24).map(|i| i as f32).collect();
    assert_eq!(crop_chw(&img, 2, 3, 4, 0, 0, 1, 1), vec![0.0, 12.0]);
    assert_eq!(crop_chw(&img, 2, 3, 4, 0, 3, 1, 1), vec![3.0, 15.0]);
    assert_eq!(crop_chw(&img, 2, 3, 4, 2, 0, 1, 1), vec![8.0, 20.0]);
    assert_eq!(crop_chw(&img, 2, 3, 4, 2, 3, 1, 1), vec![11.0, 23.0]);

    // 0x0 empty crop returns empty Vec
    assert!(crop_chw(&img, 2, 3, 4, 1, 1, 0, 0).is_empty());
}

#[test]
fn test_adv_augment_normalize_zero_negative_std_and_4ch_asymmetry() {
    // 4-channel (RGBA) with zero and negative std clamped safely by 1e-8 (no NaN/Inf)
    let mut px = vec![
        1.0, 2.0, // ch 0
        3.0, 5.0, // ch 1
        2.0, 2.0, // ch 2 (std=0.0)
        4.0, 6.0, // ch 3 (std=-2.0)
    ];
    let mean = [1.0, 3.0, 2.0, 4.0];
    let std = [0.5, 2.0, 0.0, -2.0];
    normalize_chw(&mut px, &mean, &std, 1, 2);

    assert!(
        px.iter().all(|v| v.is_finite()),
        "normalize produced non-finite: {px:?}"
    );
    assert!((px[0] - 0.0).abs() < 1e-6);
    assert!((px[1] - 2.0).abs() < 1e-6);
    assert!((px[2] - 0.0).abs() < 1e-6);
    assert!((px[3] - 1.0).abs() < 1e-6);
    assert_eq!(px[4], 0.0); // (2 - 2) / 1e-8 == 0
    assert_eq!(px[5], 0.0);
    assert!((px[7] - 2.0 / 1e-8).abs() < 10.0); // clamped std = 1e-8
}

#[test]
fn test_adv_augment_spec_augment_zero_length_full_mask_and_edge_clamping() {
    let orig: Vec<f32> = (1..=20).map(|i| i as f32).collect(); // [4, 5]

    // Zero-length masks are exact identity
    let mut s_id = orig.clone();
    spec_augment_mask(&mut s_id, 4, 5, (2, 0), (3, 0));
    assert_eq!(s_id, orig);

    // Boundary start == frames / start == freq_bins with length > 0 is safe no-op
    let mut s_edge = orig.clone();
    spec_augment_mask(&mut s_edge, 4, 5, (4, 10), (5, 10));
    assert_eq!(s_edge, orig);

    // Full time mask zeroes entire spectrogram
    let mut s_full_t = orig.clone();
    spec_augment_mask(&mut s_full_t, 4, 5, (0, 100), (0, 0));
    assert!(s_full_t.iter().all(|&v| v == 0.0));

    // Full freq mask zeroes entire spectrogram
    let mut s_full_f = orig.clone();
    spec_augment_mask(&mut s_full_f, 4, 5, (0, 0), (0, 100));
    assert!(s_full_f.iter().all(|&v| v == 0.0));

    // Overlapping time + freq masks count exact zeroed cells: 2*5 + 4*2 - 2*2 = 14 zeros
    let mut s_ov = orig;
    spec_augment_mask(&mut s_ov, 4, 5, (1, 2), (2, 2));
    let zeros = s_ov.iter().filter(|&&v| v == 0.0).count();
    assert_eq!(zeros, 14);
}
