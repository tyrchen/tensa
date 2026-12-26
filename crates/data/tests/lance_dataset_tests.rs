//! Full lifecycle closure tests for `tensa-data`'s Lance columnar multimodal audio backend:
//! create -> round-trip -> append -> O(1) random access -> multi-threaded DataLoader prefetch ->
//! zero-rewrite incremental column & embedding merges -> error boundary counter-examples.
#![cfg(feature = "lance")]

use std::sync::Arc;

use tensa_data::{
    DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, LanceAudioDataset,
    LanceWriteMode, MultimodalAudioRecord,
};

fn make_record(idx: usize, lang: &str, domain: u32) -> MultimodalAudioRecord {
    let raw_wav: Vec<f32> = (0..480)
        .map(|i| ((i as f32 + idx as f32) * 0.05).sin() * 0.5)
        .collect();
    MultimodalAudioRecord {
        id: format!("clip_{idx:04}"),
        text: format!("测试文本 sample {idx}"),
        lang: lang.to_string(),
        speaker: "spk_a".to_string(),
        sample_rate: 24_000,
        wav_pcm16: MultimodalAudioRecord::wav_from_f32_normalized(&raw_wav),
        f0_hz: vec![130.0 + idx as f32, 0.0, 128.5],
        phoneme_ids: vec![0, 23, 140, 173, 0],
        durations: vec![2, 4, 5, 3, 2],
        domain,
    }
}

#[test]
fn lance_audio_dataset_full_lifecycle_and_dataloader() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = tmp.path().join("audio_corpus.lance");
    let uri_str = uri.to_string_lossy().to_string();

    // 1. Create dataset (version 1)
    let initial: Vec<MultimodalAudioRecord> = (0..6)
        .map(|i| make_record(i, if i % 2 == 0 { "zh" } else { "en" }, (i % 2) as u32))
        .collect();
    let ds1 = LanceAudioDataset::write_records(&uri_str, &initial, LanceWriteMode::Create)?;
    assert_eq!(ds1.len(), 6);
    assert_eq!(ds1.version(), 1);
    assert_eq!(ds1.get(3)?, initial[3]);

    // 2. Append additional records (version 2)
    let extra: Vec<MultimodalAudioRecord> = (6..10).map(|i| make_record(i, "mix", 0)).collect();
    let mut ds = LanceAudioDataset::write_records(&uri_str, &extra, LanceWriteMode::Append)?;
    assert_eq!(ds.len(), 10);
    assert!(ds.version() >= 2);

    // 3. Vectorized O(1) random access batch take
    let picked = ds.take_batch(&[9, 0, 5])?;
    assert_eq!(picked.len(), 3);
    assert_eq!(picked[0], extra[3]);
    assert_eq!(picked[1], initial[0]);
    assert_eq!(picked[2], initial[5]);

    // 4. Zero-rewrite incremental scalar + embedding column merges
    let all_ids: Vec<String> = (0..10).map(|i| format!("clip_{i:04}")).collect();
    let utmos_scores: Vec<f32> = (0..10).map(|i| 3.2 + 0.05 * i as f32).collect();
    let v_after_utmos = ds.merge_f32_column("utmos_score", &all_ids, &utmos_scores)?;
    assert!(v_after_utmos > 2);

    let dim = 8i32;
    let emb_flat: Vec<f32> = (0..10 * dim as usize).map(|i| (i as f32) * 0.01).collect();
    let v_after_emb = ds.merge_embedding_column("spk_emb", dim, &all_ids, &emb_flat)?;
    assert!(v_after_emb > v_after_utmos);

    let cols = ds.column_names();
    assert!(cols.iter().any(|c| c == "utmos_score"));
    assert!(cols.iter().any(|c| c == "spk_emb"));
    let read_utmos = ds.read_f32_column("utmos_score", &[0, 4, 9])?;
    assert!((read_utmos[0] - 3.2).abs() < 1e-5);
    assert!((read_utmos[1] - 3.4).abs() < 1e-5);
    assert!((read_utmos[2] - 3.65).abs() < 1e-5);
    // Original waveform and transcript stay bit-exact after schema evolution
    assert_eq!(ds.get(2)?, initial[2]);

    // 5. Multi-threaded DataLoader + DeterministicShuffleSampler E2E
    let reopened = Arc::new(LanceAudioDataset::open(&uri_str)?);
    assert_eq!(reopened.len(), 10);
    let sampler = DeterministicShuffleSampler::new(reopened.len(), 42);
    let loader = DataLoader::start(
        Arc::clone(&reopened),
        &sampler,
        DataLoaderConfig {
            batch_size: 4,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    let mut seen_ids = Vec::new();
    for batch in loader {
        let items = batch?;
        for item in items {
            seen_ids.push(item.id);
        }
    }
    seen_ids.sort();
    assert_eq!(seen_ids, all_ids);
    Ok(())
}

#[test]
fn lance_audio_boundary_counter_examples() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = tmp
        .path()
        .join("bounds.lance")
        .to_string_lossy()
        .to_string();

    // Empty write must fail closed
    assert!(LanceAudioDataset::write_records(&uri, &[], LanceWriteMode::Create).is_err());

    // Extreme PCM values normalize safely without i16 wraparound
    let clipped = MultimodalAudioRecord::wav_from_f32_normalized(&[-2.5, 0.0, 2.5]);
    assert!(clipped[0] < -30_000 && clipped[2] > 30_000);
    let int16_scale = MultimodalAudioRecord::wav_from_f32_normalized(&[-16384.0, 0.0, 16384.0]);
    assert!((int16_scale[2] - 16384).abs() <= 2);

    let rec = make_record(0, "zh", 1);
    let mut ds = LanceAudioDataset::write_records(&uri, &[rec], LanceWriteMode::Create)?;
    assert!(ds.get(1).is_err());
    assert!(ds.take_batch(&[0, 5]).is_err());
    assert!(
        ds.merge_f32_column("bad", &["clip_0000".into()], &[1.0, 2.0])
            .is_err()
    );
    assert!(
        ds.merge_embedding_column("bad", 4, &["clip_0000".into()], &[1.0, 2.0])
            .is_err()
    );
    assert!(
        ds.merge_u32_column("bad_u32", &["clip_0000".into()], &[1, 2])
            .is_err()
    );
    assert!(
        ds.merge_f32_list_column("bad_list", &["clip_0000".into()], &[vec![1.0], vec![2.0]])
            .is_err()
    );
    Ok(())
}

#[test]
fn test_should_merge_and_read_u32_and_f32_list_columns() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let uri = tmp
        .path()
        .join("extra_cols.lance")
        .to_string_lossy()
        .to_string();

    let records: Vec<MultimodalAudioRecord> = (0..4)
        .map(|i| make_record(i, if i % 2 == 0 { "zh" } else { "en" }, i as u32))
        .collect();
    let mut ds = LanceAudioDataset::write_records(&uri, &records, LanceWriteMode::Create)?;

    let ids: Vec<String> = (0..4).map(|i| format!("clip_{i:04}")).collect();
    let weights = vec![4_u32, 2, 1, 6];
    let v_u32 = ds.merge_u32_column("sample_weight", &ids, &weights)?;
    assert!(v_u32 >= 2);
    assert_eq!(
        ds.read_u32_column("sample_weight", &[3, 0, 2])?,
        vec![6, 4, 1]
    );
    assert_eq!(ds.read_u32_column("sample_weight", &[])?, Vec::<u32>::new());
    assert!(ds.read_u32_column("sample_weight", &[9]).is_err());

    let lf0_lists = vec![
        vec![4.8_f32, 4.9],
        vec![5.0_f32, 5.1, 5.2],
        vec![],
        vec![4.7_f32],
    ];
    let v_list = ds.merge_f32_list_column("log_f0", &ids, &lf0_lists)?;
    assert!(v_list > v_u32);
    let read_lists = ds.read_f32_list_column("log_f0", &[1, 2, 0, 3])?;
    assert_eq!(read_lists.len(), 4);
    assert_eq!(read_lists[0], vec![5.0_f32, 5.1, 5.2]);
    assert!(read_lists[1].is_empty());
    assert_eq!(read_lists[2], vec![4.8_f32, 4.9]);
    assert_eq!(read_lists[3], vec![4.7_f32]);
    assert!(ds.read_f32_list_column("log_f0", &[4]).is_err());

    // Original records remain intact after zero-rewrite column merges
    let reopened = LanceAudioDataset::open(&uri)?;
    assert_eq!(reopened.get(1)?, records[1]);
    assert_eq!(
        reopened.read_u32_column("sample_weight", &[0, 3])?,
        vec![4, 6]
    );
    Ok(())
}
