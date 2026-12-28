//! Phase 7.1 E2E tests: `tensa-data` v2 streaming (`WebDataset`), `VarlenTokenPacker`,
//! `BucketBatchSampler`, `StatefulDataLoader` atomic mid-epoch checkpoint resume,
//! `SymphoniaAudioDataset` parallel decoding, and double-buffered pinned `DevicePrefetcher`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{collections::HashSet, sync::Arc};

use tensa_cpu::CpuContext;
use tensa_data::{
    BatchSampler, BucketBatchSampler, DataLoaderCheckpoint, DataLoaderConfig, Dataset,
    DevicePrefetcher, HostByteBatch, IterableDataset, JsonlDataset, StatefulDataLoader,
    SymphoniaAudioDataset, TokenSequence, VarlenTokenPacker, WebDataset, write_webdataset_tar,
};
use tensa_tensor::Device;

fn write_pcm16_wav(path: &std::path::Path, sample_rate: u32, samples: &[i16]) {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, out).expect("write wav");
}

#[test]
fn test_webdataset_tar_streaming_and_exact_cursor_resume() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard0 = dir.path().join("shard-000.tar");
    let shard1 = dir.path().join("shard-001.tar");

    write_webdataset_tar(
        &shard0,
        &[
            ("sample000.txt", b"hello world"),
            ("sample000.json", br#"{"id":0}"#),
            ("sample001.txt", b"second item"),
            ("sample001.json", br#"{"id":1}"#),
        ],
    )
    .expect("write shard0");

    write_webdataset_tar(
        &shard1,
        &[
            ("sample002.txt", b"third item"),
            ("sample002.json", br#"{"id":2}"#),
            ("sample003.txt", b"fourth item"),
        ],
    )
    .expect("write shard1");

    let ds = WebDataset::new(vec![shard0, shard1]);
    let full: Vec<_> = ds
        .iter()
        .expect("iter")
        .map(|r| r.expect("sample"))
        .collect();
    assert_eq!(full.len(), 4);
    assert_eq!(full[0].key, "sample000");
    assert_eq!(full[0].field_str("txt").expect("utf8"), Some("hello world"));
    assert_eq!(full[3].key, "sample003");

    // Resume directly using `sample.cursor` emitted on sample 1 (across shard boundary).
    let resume_cursor = full[1].cursor;
    let resumed_keys: Vec<String> = ds
        .iter_from(resume_cursor)
        .expect("iter_from")
        .map(|r| r.expect("resumed ok").key)
        .collect();
    let expected_tail: Vec<String> = full[2..].iter().map(|s| s.key.clone()).collect();
    assert_eq!(resumed_keys, expected_tail);
}

#[test]
fn test_parquet_row_dataset_end_to_end() {
    use parquet::{
        data_type::ByteArray,
        file::{properties::WriterProperties, writer::SerializedFileWriter},
        schema::parser::parse_message_type,
    };
    use tensa_data::ParquetRowDataset;

    let dir = tempfile::tempdir().expect("tempdir");
    let pq_path = dir.path().join("samples.parquet");
    let schema = Arc::new(
        parse_message_type(
            "message record { REQUIRED INT64 id; REQUIRED FLOAT score; REQUIRED BYTE_ARRAY text \
             (UTF8); }",
        )
        .expect("schema"),
    );
    let props = Arc::new(WriterProperties::builder().build());
    let file = std::fs::File::create(&pq_path).expect("create parquet");
    let mut writer = SerializedFileWriter::new(file, schema, props).expect("writer");
    {
        let mut rg = writer.next_row_group().expect("row group");
        {
            let mut c0 = rg.next_column().expect("c0").expect("some c0");
            c0.typed::<parquet::data_type::Int64Type>()
                .write_batch(&[10_i64, 20, 30], None, None)
                .expect("write id");
            c0.close().expect("close c0");
        }
        {
            let mut c1 = rg.next_column().expect("c1").expect("some c1");
            c1.typed::<parquet::data_type::FloatType>()
                .write_batch(&[1.25_f32, 2.5, 3.75], None, None)
                .expect("write score");
            c1.close().expect("close c1");
        }
        {
            let mut c2 = rg.next_column().expect("c2").expect("some c2");
            c2.typed::<parquet::data_type::ByteArrayType>()
                .write_batch(
                    &[
                        ByteArray::from("alpha"),
                        ByteArray::from("beta"),
                        ByteArray::from("gamma"),
                    ],
                    None,
                    None,
                )
                .expect("write text");
            c2.close().expect("close c2");
        }
        rg.close().expect("close rg");
    }
    writer.close().expect("close writer");

    let ds = ParquetRowDataset::open(&pq_path).expect("open parquet");
    assert_eq!(ds.len(), 3);
    let r1 = ds.get(1).expect("row 1");
    assert_eq!(r1["id"].as_i64(), Some(20));
    assert_eq!(r1["text"].as_str(), Some("beta"));
}

#[test]
fn test_varlen_token_packer_efficiency_and_cu_seqlens() {
    let packer = VarlenTokenPacker::new(64, 0).expect("packer");
    let seqs: Vec<TokenSequence> = vec![
        TokenSequence::new(vec![1; 32]),
        TokenSequence::new(vec![2; 32]),
        TokenSequence::new(vec![3; 24]),
        TokenSequence::new(vec![4; 24]),
        TokenSequence::new(vec![5; 16]),
    ];
    let bins = packer.pack(&seqs).expect("pack");
    // Total tokens = 128 across max_seq_len=64 -> optimal FFD packs into 2 bins (100% efficiency).
    assert_eq!(bins.len(), 2, "expected 2 optimal FFD bins");
    let eff = VarlenTokenPacker::aggregate_efficiency(&bins);
    assert!(eff >= 0.99, "expected >=99% packing efficiency, got {eff}");

    for bin in &bins {
        assert_eq!(bin.token_ids.len(), 64);
        assert_eq!(bin.position_ids.len(), 64);
        assert_eq!(bin.loss_mask.len(), 64);
        assert_eq!(*bin.cu_seqlens.first().expect("first"), 0);
        // Verify each segment resets position_ids to 0..len
        for w in bin.cu_seqlens.windows(2) {
            let start = w[0] as usize;
            let end = w[1] as usize;
            for (pos, idx) in (start..end).enumerate() {
                assert_eq!(bin.position_ids[idx], pos as i32);
                assert_eq!(bin.loss_mask[idx], 1.0);
            }
        }
    }
}

#[test]
fn test_bucket_batch_sampler_boundaries_and_cursor_resume() {
    let lengths = vec![12, 18, 25, 31, 40, 55, 62, 100, 110, 120, 14, 22];
    let boundaries = vec![32, 64, 128];
    let sampler = BucketBatchSampler::new(lengths.clone(), boundaries.clone(), 2, 77);

    let all_batches: Vec<Vec<usize>> = sampler.batches();
    let mut seen = HashSet::new();
    for batch in &all_batches {
        assert!(!batch.is_empty() && batch.len() <= 2);
        let first_bucket = sampler.bucket_id_for_len(lengths[batch[0]]);
        for &idx in batch {
            assert_eq!(
                sampler.bucket_id_for_len(lengths[idx]),
                first_bucket,
                "batch mixed different length buckets"
            );
            assert!(seen.insert(idx), "duplicate index {idx}");
        }
    }
    assert_eq!(seen.len(), lengths.len());

    // Resume from batch cursor 2
    let tail: Vec<Vec<usize>> = sampler.with_batch_cursor(2).batches();
    assert_eq!(tail, all_batches[2..]);
}

#[test]
fn test_stateful_dataloader_atomic_checkpoint_mid_epoch_resume() {
    let dir = tempfile::tempdir().expect("tempdir");
    let jsonl = dir.path().join("train.jsonl");
    let ckpt_path = dir.path().join("loader.ckpt.json");

    let mut content = String::new();
    for i in 0..17 {
        content.push_str(&format!("{{\"id\":{i}}}\n"));
    }
    std::fs::write(&jsonl, content).expect("write jsonl");

    let ds = Arc::new(JsonlDataset::<serde_json::Value>::open(&jsonl).expect("open jsonl"));
    let lengths: Vec<usize> = (0..ds.len()).map(|i| 16 + (i % 4) * 20).collect();
    let base_sampler = BucketBatchSampler::new(lengths, vec![32, 64, 128], 3, 1234).with_epoch(0);
    let cfg = DataLoaderConfig {
        batch_size: 3,
        num_workers: 2,
        prefetch_factor: 2,
        drop_last: false,
    };

    let init_ckpt = DataLoaderCheckpoint {
        seed: 1234,
        epoch: 0,
        batches_consumed: 0,
        samples_consumed: 0,
    };

    let ref_loader = StatefulDataLoader::start_with_batch_sampler(
        Arc::clone(&ds),
        &base_sampler,
        cfg,
        init_ckpt,
        Ok,
    );
    let mut expected_ids = Vec::new();
    for batch in ref_loader {
        for rec in batch.expect("batch") {
            expected_ids.push(rec["id"].as_i64().expect("id"));
        }
    }
    assert_eq!(expected_ids.len(), 17);

    // Run half an epoch (3 batches), save atomic checkpoint, drop loader, reload, finish epoch.
    let mut loader = StatefulDataLoader::start_with_batch_sampler(
        Arc::clone(&ds),
        &base_sampler,
        cfg,
        init_ckpt,
        Ok,
    );
    let mut resumed_ids = Vec::new();
    for _ in 0..3 {
        let batch = loader.next().expect("some").expect("ok");
        for rec in batch {
            resumed_ids.push(rec["id"].as_i64().expect("id"));
        }
    }
    loader
        .save_checkpoint_atomic(&ckpt_path)
        .expect("save atomic");
    drop(loader);

    let loaded_ckpt = DataLoaderCheckpoint::load(&ckpt_path).expect("load ckpt");
    assert_eq!(loaded_ckpt.batches_consumed, 3);
    let resumed_sampler = base_sampler.with_batch_cursor(loaded_ckpt.batches_consumed);
    let loader2 =
        StatefulDataLoader::start_with_batch_sampler(ds, &resumed_sampler, cfg, loaded_ckpt, Ok);
    for batch in loader2 {
        for rec in batch.expect("batch") {
            resumed_ids.push(rec["id"].as_i64().expect("id"));
        }
    }
    assert_eq!(
        resumed_ids, expected_ids,
        "mid-epoch resume must match uninterrupted epoch with 0 duplicates and 0 drops"
    );
}

#[test]
fn test_symphonia_audio_dataset_parallel_decode() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut paths = Vec::new();
    for i in 0..4 {
        let p = dir.path().join(format!("clip_{i}.wav"));
        let samples: Vec<i16> = (0..160)
            .map(|t| (((t + i * 7) as f32 * 0.1).sin() * 12000.0) as i16)
            .collect();
        write_pcm16_wav(&p, 16_000, &samples);
        paths.push(p);
    }

    let ds = SymphoniaAudioDataset::new(paths);
    let decoded = ds
        .decode_batch_parallel(&[0, 1, 2, 3])
        .expect("parallel decode");
    assert_eq!(decoded.len(), 4);
    for clip in &decoded {
        assert_eq!(clip.sample_rate, 16_000);
        assert_eq!(clip.samples.len(), 160);
        assert!(clip.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }
}

#[test]
fn test_device_prefetcher_double_buffered_pinned_h2d() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu device");
    let batches: Vec<std::result::Result<HostByteBatch, tensa_data::DataError>> = (0..6u32)
        .map(|b| {
            let vals: Vec<f32> = (0..16).map(|i| (b * 100 + i) as f32).collect();
            Ok(HostByteBatch::from_f32(&vals, [4, 4]))
        })
        .collect();

    let mut prefetcher = DevicePrefetcher::new(dev, batches.into_iter(), 4096).expect("prefetcher");
    let mut seen = 0u32;
    while let Some(res) = prefetcher.next_batch() {
        let tensor = res.expect("prefetched tensor");
        assert_eq!(tensor.dims(), &[4, 4]);
        let vals = tensor.to_vec_f32().expect("to_vec_f32");
        let expected: Vec<f32> = (0..16).map(|i| (seen * 100 + i) as f32).collect();
        assert_eq!(vals, expected);
        seen += 1;
    }
    assert_eq!(seen, 6);
    let stats = prefetcher.stats();
    assert_eq!(stats.batches_delivered, 6);
    assert_eq!(stats.bytes_transferred, 6 * 16 * 4);

    // Verify that an error on batch 1 does NOT discard valid ready batch 0 (P1-3 regression).
    let dev2 = Device::new(Arc::new(CpuContext::new())).expect("cpu dev2");
    let err_batches: Vec<std::result::Result<HostByteBatch, tensa_data::DataError>> = vec![
        Ok(HostByteBatch::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2])),
        Err(tensa_data::DataError::InvalidData(
            "injected batch 1 err".to_owned(),
        )),
    ];
    let mut pf2 = DevicePrefetcher::new(dev2, err_batches.into_iter(), 4096).expect("pf2");
    let b0 = pf2.next_batch().expect("b0 some").expect("b0 must succeed");
    assert_eq!(b0.to_vec_f32().expect("v"), vec![1.0, 2.0, 3.0, 4.0]);
    let b1 = pf2.next_batch().expect("b1 some");
    assert!(b1.is_err(), "batch 1 error must surface after batch 0");
}
