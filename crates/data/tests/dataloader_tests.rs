//! Integration tests for `tensa-data`: multi-threaded async prefetch `DataLoader`, deterministic
//! mid-epoch `SamplerCheckpoint` resume, `JsonlDataset`, `ImageDataset`, `WavAudioDataset`, and
//! Vision/Audio augmentations (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{fs::File, io::Write, sync::Arc};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tensa_data::{
    DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, ImageDataset,
    InMemoryDataset, JsonlDataset, WavAudioDataset, crop_chw, horizontal_flip_chw, normalize_chw,
    spec_augment_mask,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ToyRecord {
    id: usize,
    text: String,
}

#[test]
fn test_should_prefetch_deterministically_and_resume_mid_epoch() -> Result<()> {
    let ds = Arc::new(InMemoryDataset::new((0..50_usize).collect()));
    let sampler = DeterministicShuffleSampler::new(ds.len(), 0x1234_5678);
    let cfg = DataLoaderConfig {
        batch_size: 7,
        num_workers: 4,
        prefetch_factor: 2,
        drop_last: false,
    };

    let full_batches: Vec<Vec<usize>> = DataLoader::start(Arc::clone(&ds), &sampler, cfg, Ok)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let full_flat: Vec<usize> = full_batches.into_iter().flatten().collect();
    assert_eq!(full_flat.len(), 50);

    // Resume mid-epoch after consuming 21 samples -> MUST match suffix bit-for-bit!
    let ckpt = sampler.checkpoint_at(21);
    let resumed = DeterministicShuffleSampler::from_checkpoint(ds.len(), ckpt);
    let tail_batches: Vec<Vec<usize>> =
        DataLoader::start(ds, &resumed, cfg, Ok).collect::<std::result::Result<Vec<_>, _>>()?;
    let tail_flat: Vec<usize> = tail_batches.into_iter().flatten().collect();
    assert_eq!(tail_flat, full_flat[21..]);
    Ok(())
}

#[test]
fn test_should_load_jsonl_image_and_wav_datasets_and_apply_augmentations() -> Result<()> {
    // 1. JSONL O(1) indexed dataset
    let jsonl_path = std::env::temp_dir().join("tensa_data_test.jsonl");
    {
        let mut f = File::create(&jsonl_path)?;
        for i in 0..5 {
            writeln!(
                f,
                "{}",
                serde_json::to_string(&ToyRecord {
                    id: i,
                    text: format!("row_{i}"),
                })?
            )?;
        }
    }
    let jds = JsonlDataset::<ToyRecord>::open(&jsonl_path)?;
    assert_eq!(jds.len(), 5);
    assert_eq!(jds.get(3)?.text, "row_3");
    let _ = std::fs::remove_file(&jsonl_path);

    // 2. ImageDataset (PNG decode -> CHW [3, H, W])
    let img_path = std::env::temp_dir().join("tensa_data_test.png");
    let mut rgb = image::RgbImage::new(4, 4);
    rgb.put_pixel(0, 0, image::Rgb([255, 0, 128]));
    rgb.save(&img_path)?;
    let ids = ImageDataset::new(vec![(img_path.clone(), 7)], Some((4, 4)));
    let sample = ids.get(0)?;
    assert_eq!(sample.label, 7);
    assert_eq!(sample.pixels.len(), 3 * 4 * 4);
    assert!((sample.pixels[0] - 1.0).abs() < 1e-4);
    let _ = std::fs::remove_file(&img_path);

    // Vision augmentations
    let mut px = sample.pixels;
    horizontal_flip_chw(&mut px, 3, 4, 4);
    assert!((px[3] - 1.0).abs() < 1e-4);
    let cropped = crop_chw(&px, 3, 4, 4, 0, 2, 2, 2);
    assert_eq!(cropped.len(), 3 * 2 * 2);
    let mut norm = cropped;
    normalize_chw(&mut norm, &[0.5, 0.5, 0.5], &[0.5, 0.5, 0.5], 2, 2);

    // 3. WavAudioDataset (PCM WAV decode -> normalized mono f32) + SpecAugment
    let wav_path = std::env::temp_dir().join("tensa_data_test.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&wav_path, spec)?;
        for i in 0..160 {
            w.write_sample((i * 100) as i16)?;
        }
        w.finalize()?;
    }
    let wds = WavAudioDataset::new(vec![wav_path.clone()]);
    let audio = wds.get(0)?;
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.samples.len(), 160);
    let _ = std::fs::remove_file(&wav_path);

    let mut spec = vec![1.0_f32; 8 * 6];
    spec_augment_mask(&mut spec, 8, 6, (2, 2), (1, 2));
    assert_eq!(spec[2 * 6], 0.0);
    assert_eq!(spec[1], 0.0);
    Ok(())
}
