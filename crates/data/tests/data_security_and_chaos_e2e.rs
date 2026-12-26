//! Strictly orthogonal, adversarial security, format-fuzzing, chaos cancellation-storm,
//! crash-exact resumable cursor, and augmentation boundary E2E suite for `tensa-data`
//! (Domain D44 of `clade:VP-50`).
//!
//! Zero overlap with `data_pipeline_e2e.rs`, `data_adversarial_e2e.rs`, `dataloader_tests.rs`,
//! or `lance_dataset_tests.rs`.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]

use std::{
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use tensa_data::{
    DataError, DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, ImageDataset,
    InMemoryDataset, JsonlDataset, Result, Sampler, SamplerCheckpoint, SequentialSampler,
    WavAudioDataset, crop_chw, horizontal_flip_chw, normalize_chw, spec_augment_mask,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FuzzRecord {
    id: u64,
    text: String,
}

// ============================================================================
// Raw Binary Corpus Generators (WAV RIFF & PNG Chunk Forgers)
// ============================================================================

/// Builds a raw RIFF/WAVE byte buffer with arbitrary header parameters for adversarial fuzzing.
#[allow(clippy::too_many_arguments)]
fn forge_wav_bytes(
    riff_size_override: Option<u32>,
    fmt_chunk_size: u32,
    audio_format: u16,
    num_channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data_chunk_size_override: Option<u32>,
    data_payload: &[u8],
) -> Vec<u8> {
    let byte_rate = sample_rate
        .saturating_mul(u32::from(num_channels))
        .saturating_mul(u32::from(bits_per_sample) / 8);
    let block_align = num_channels.saturating_mul(bits_per_sample / 8);

    let mut fmt_body = Vec::with_capacity(16);
    fmt_body.extend_from_slice(&audio_format.to_le_bytes());
    fmt_body.extend_from_slice(&num_channels.to_le_bytes());
    fmt_body.extend_from_slice(&sample_rate.to_le_bytes());
    fmt_body.extend_from_slice(&byte_rate.to_le_bytes());
    fmt_body.extend_from_slice(&block_align.to_le_bytes());
    fmt_body.extend_from_slice(&bits_per_sample.to_le_bytes());
    let actual_fmt_len = (fmt_chunk_size as usize).min(fmt_body.len());

    let data_len = data_chunk_size_override.unwrap_or(data_payload.len() as u32);
    let riff_size = riff_size_override
        .unwrap_or(4u32.saturating_add(8 + actual_fmt_len as u32 + 8 + data_payload.len() as u32));

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_chunk_size.to_le_bytes());
    out.extend_from_slice(&fmt_body[..actual_fmt_len]);

    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(data_payload);
    out
}

/// Standard IEEE 802.3 CRC-32 for forging valid-CRC adversarial PNG chunks.
fn png_crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_png_chunk(buf: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    buf.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = buf.len();
    buf.extend_from_slice(chunk_type);
    buf.extend_from_slice(data);
    let crc = png_crc32(&buf[start..]);
    buf.extend_from_slice(&crc.to_be_bytes());
}

fn forge_png_with_ihdr(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
    idat: &[u8],
) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(bit_depth);
    ihdr.push(color_type);
    ihdr.push(0); // compression: deflate
    ihdr.push(0); // filter: adaptive
    ihdr.push(interlace);
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    if !idat.is_empty() {
        push_png_chunk(&mut out, b"IDAT", idat);
    }
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_bytes(path: &Path, data: &[u8]) {
    fs::write(path, data).expect("write temp file");
}

fn write_valid_png(path: &Path, width: u32, height: u32) {
    let mut img = image::RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]);
    }
    img.save(path).expect("save valid png");
}

/// Slow dataset that yields or sleeps briefly to amplify cancellation races across 32 workers.
struct SlowCountDataset {
    len: usize,
    delay: Duration,
    get_calls: Arc<AtomicUsize>,
}

impl Dataset for SlowCountDataset {
    type Item = usize;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        self.get_calls.fetch_add(1, Ordering::Relaxed);
        if !self.delay.is_zero() {
            thread::sleep(self.delay);
        }
        if index >= self.len {
            return Err(DataError::InvalidData(format!("oob {index}")));
        }
        Ok(index)
    }
}

/// Dataset that fails on a caller-specified predicate while succeeding on all other indices.
struct ChaosErrorDataset {
    len: usize,
    fail_mod: usize,
}

impl Dataset for ChaosErrorDataset {
    type Item = usize;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        if index >= self.len {
            return Err(DataError::InvalidData(format!("oob {index}")));
        }
        if index % self.fail_mod == 1 {
            return Err(DataError::InvalidData(format!("injected failure {index}")));
        }
        Ok(index)
    }
}

fn assert_send_sync<T: Send + Sync>() {}

// ============================================================================
// Section A: Adversarial JSONL Format Fuzzing Corpus (14 tests)
// ============================================================================

#[test]
fn fuzz_jsonl_nul_byte_in_string_and_outside_string() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nul.jsonl");
    let raw = concat!(
        "{\"id\":0,\"text\":\"raw\0nul\"}\n",
        "{\"id\":1,\"text\":\"escaped\\u0000nul\"}\n",
        "{\"id\":2,\"text\":\"ok\"}\0\n",
    );
    write_bytes(&path, raw.as_bytes());

    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 3);
    assert!(matches!(ds.get(0), Err(DataError::Json(_))));
    let rec1 = ds.get(1).unwrap();
    assert_eq!(rec1.id, 1);
    assert_eq!(rec1.text, "escaped\0nul");
    assert!(matches!(ds.get(2), Err(DataError::Json(_))));
}

#[test]
fn fuzz_jsonl_utf8_bom_prefix_handling() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bom.jsonl");
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(b"{\"id\":0,\"text\":\"with_bom\"}\n{\"id\":1,\"text\":\"clean\"}\n");
    write_bytes(&path, &bytes);

    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 2);
    // Rust's str::trim() does not strip U+FEFF BOM, so serde_json rejects line 0 cleanly.
    assert!(matches!(ds.get(0), Err(DataError::Json(_))));
    assert_eq!(
        ds.get(1).unwrap(),
        FuzzRecord {
            id: 1,
            text: "clean".to_string()
        }
    );
}

#[test]
fn fuzz_jsonl_deeply_nested_json_128_and_256_levels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested.jsonl");

    let make_nested = |depth: usize| -> String {
        let mut s = String::with_capacity(depth * 8 + 16);
        for _ in 0..depth {
            s.push_str("{\"a\":");
        }
        s.push('1');
        for _ in 0..depth {
            s.push('}');
        }
        s
    };

    let content = format!(
        "{}\n{}\n{}\n",
        make_nested(32),
        make_nested(130),
        make_nested(260)
    );
    write_bytes(&path, content.as_bytes());

    let ds = JsonlDataset::<serde_json::Value>::open(&path).unwrap();
    assert_eq!(ds.len(), 3);
    assert!(ds.get(0).is_ok());
    // serde_json enforces default recursion depth limit (128) without stack overflow.
    assert!(matches!(ds.get(1), Err(DataError::Json(_))));
    assert!(matches!(ds.get(2), Err(DataError::Json(_))));
}

#[test]
fn fuzz_jsonl_lone_utf16_surrogates_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("surrogates.jsonl");
    let content = concat!(
        "{\"id\":0,\"text\":\"\\uD800\"}\n",
        "{\"id\":1,\"text\":\"\\uDC00\"}\n",
        "{\"id\":2,\"text\":\"\\uD83Donlyhigh\"}\n",
        "{\"id\":3,\"text\":\"\\uD83D\\uDE00\"}\n",
    );
    write_bytes(&path, content.as_bytes());

    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 4);
    assert!(matches!(ds.get(0), Err(DataError::Json(_))));
    assert!(matches!(ds.get(1), Err(DataError::Json(_))));
    assert!(matches!(ds.get(2), Err(DataError::Json(_))));
    let ok = ds.get(3).unwrap();
    assert_eq!(ok.text, "\u{1F600}");
}

#[test]
fn fuzz_jsonl_64kib_and_128kib_single_line_random_seek() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("giant.jsonl");
    let big64 = "A".repeat(65_536);
    let big128 = "B".repeat(131_072);
    let content = format!(
        "{{\"id\":0,\"text\":\"head\"}}\n{{\"id\":1,\"text\":\"{big64}\"}}\n{{\"id\":2,\"text\":\"\
         mid\"}}\n{{\"id\":3,\"text\":\"{big128}\"}}\n{{\"id\":4,\"text\":\"tail\"}}\n"
    );
    write_bytes(&path, content.as_bytes());

    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 5);
    assert_eq!(ds.get(4).unwrap().text, "tail");
    assert_eq!(ds.get(1).unwrap().text.len(), 65_536);
    assert_eq!(ds.get(3).unwrap().text.len(), 131_072);
    assert_eq!(ds.get(2).unwrap().text, "mid");
    assert_eq!(ds.get(0).unwrap().text, "head");
}

#[test]
fn fuzz_jsonl_mixed_crlf_lf_and_bare_cr_line_endings() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("endings.jsonl");
    let content = concat!(
        "{\"id\":0,\"text\":\"crlf\"}\r\n",
        "{\"id\":1,\"text\":\"lf\"}\n",
        "{\"id\":2,\"text\":\"cr1\"}\r{\"id\":3,\"text\":\"cr2\"}\n",
        "{\"id\":4,\"text\":\"eof\"}",
    );
    write_bytes(&path, content.as_bytes());

    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 4);
    assert_eq!(ds.get(0).unwrap().text, "crlf");
    assert_eq!(ds.get(1).unwrap().text, "lf");
    // Bare CR does not split read_line(), so line 2 has two concatenated objects -> Json error.
    assert!(matches!(ds.get(2), Err(DataError::Json(_))));
    assert_eq!(ds.get(3).unwrap().text, "eof");
}

#[test]
fn fuzz_jsonl_binary_garbage_and_overlong_utf8_rejected_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let cases: &[(&str, &[u8])] = &[
        ("ff_fe.jsonl", &[0xFF, 0xFE, 0x00, 0x01, 0x80]),
        ("overlong.jsonl", b"{\"id\":0,\"text\":\"\xC0\xAF\"}\n"),
        (
            "truncated_utf8.jsonl",
            b"{\"id\":0,\"text\":\"\xE2\x82\"}\n",
        ),
        ("lone_continuation.jsonl", b"\x80\x81\x82\n"),
    ];
    for (name, bytes) in cases {
        let p = dir.path().join(name);
        write_bytes(&p, bytes);
        let res = JsonlDataset::<FuzzRecord>::open(&p);
        assert!(
            matches!(res, Err(DataError::Io(_))),
            "{name} should fail on open with Io error"
        );
    }
}

#[test]
fn fuzz_jsonl_empty_comment_and_unicode_whitespace_only_files() {
    let dir = tempfile::tempdir().unwrap();

    let empty = dir.path().join("empty.jsonl");
    write_bytes(&empty, b"");
    let ds_empty = JsonlDataset::<FuzzRecord>::open(&empty).unwrap();
    assert!(ds_empty.is_empty());
    assert!(matches!(ds_empty.get(0), Err(DataError::InvalidData(_))));

    let ws = dir.path().join("ws.jsonl");
    write_bytes(&ws, "   \r\n\t\t\n\u{00A0}\u{2003}\n".as_bytes());
    let ds_ws = JsonlDataset::<FuzzRecord>::open(&ws).unwrap();
    assert!(ds_ws.is_empty());

    let comments = dir.path().join("comments.jsonl");
    write_bytes(
        &comments,
        b"# hash comment\n// slash comment\n{\"id\":9,\"text\":\"valid\"}\n",
    );
    let ds_c = JsonlDataset::<FuzzRecord>::open(&comments).unwrap();
    assert_eq!(ds_c.len(), 3);
    assert!(matches!(ds_c.get(0), Err(DataError::Json(_))));
    assert!(matches!(ds_c.get(1), Err(DataError::Json(_))));
    assert_eq!(ds_c.get(2).unwrap().id, 9);
}

#[test]
fn fuzz_jsonl_nonexistent_and_directory_as_file_paths() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("does_not_exist.jsonl");
    assert!(matches!(
        JsonlDataset::<FuzzRecord>::open(&missing),
        Err(DataError::Io(_))
    ));
    // Passing a directory fails closed when read_line attempts to read from a directory fd.
    assert!(matches!(
        JsonlDataset::<FuzzRecord>::open(dir.path()),
        Err(DataError::Io(_))
    ));
}

#[test]
fn fuzz_jsonl_trailing_garbage_and_concatenated_objects_on_one_line() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("concat.jsonl");
    write_bytes(
        &path,
        b"{\"id\":0,\"text\":\"a\"}{\"id\":1,\"text\":\"b\"}\n\
          {\"id\":2,\"text\":\"c\"} trailing\n\
          {\"id\":3,\"text\":\"d\",}\n",
    );
    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 3);
    for i in 0..3 {
        assert!(matches!(ds.get(i), Err(DataError::Json(_))));
    }
}

#[test]
fn fuzz_jsonl_numeric_overflow_and_nonstandard_nan_inf_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("num.jsonl");
    write_bytes(
        &path,
        b"{\"id\":18446744073709551616,\"text\":\"u64_overflow\"}\n\
          {\"id\":-1,\"text\":\"neg_u64\"}\n\
          {\"id\":NaN,\"text\":\"nan\"}\n\
          {\"id\":Infinity,\"text\":\"inf\"}\n",
    );
    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 4);
    for i in 0..4 {
        assert!(matches!(ds.get(i), Err(DataError::Json(_))));
    }
}

#[test]
fn fuzz_jsonl_file_shrunk_mid_epoch_fails_cleanly_at_stale_offset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shrink.jsonl");
    write_bytes(
        &path,
        b"{\"id\":0,\"text\":\"first\"}\n{\"id\":1,\"text\":\"second_record_long\"}\n",
    );
    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 2);

    // Shrink file after open so offset[1] is past EOF.
    write_bytes(&path, b"{\"id\":0,\"text\":\"first\"}\n");
    assert_eq!(ds.get(0).unwrap().id, 0);
    assert!(matches!(ds.get(1), Err(DataError::Json(_))));
}

#[test]
fn fuzz_jsonl_out_of_bounds_indices_zero_max_and_len() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oob.jsonl");
    write_bytes(&path, b"{\"id\":7,\"text\":\"only\"}\n");
    let ds = JsonlDataset::<FuzzRecord>::open(&path).unwrap();
    assert_eq!(ds.len(), 1);
    assert_eq!(ds.get(0).unwrap().id, 7);
    assert!(matches!(ds.get(1), Err(DataError::InvalidData(_))));
    assert!(matches!(ds.get(usize::MAX), Err(DataError::InvalidData(_))));
}

#[test]
fn fuzz_jsonl_concurrent_16_thread_random_reads_with_mixed_bad_lines() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed_concurrent.jsonl");
    let mut content = String::new();
    for i in 0..40u64 {
        if i % 4 == 3 {
            content.push_str("{corrupt_json_line\n");
        } else {
            content.push_str(&format!("{{\"id\":{i},\"text\":\"row_{i}\"}}\n"));
        }
    }
    write_bytes(&path, content.as_bytes());

    let ds = Arc::new(JsonlDataset::<FuzzRecord>::open(&path).unwrap());
    let mut handles = Vec::new();
    for t in 0..16usize {
        let ds_c = Arc::clone(&ds);
        handles.push(thread::spawn(move || {
            for k in 0..60usize {
                let idx = (t * 7 + k * 13) % 40;
                let res = ds_c.get(idx);
                if idx % 4 == 3 {
                    assert!(matches!(res, Err(DataError::Json(_))));
                } else {
                    let rec = res.unwrap();
                    assert_eq!(rec.id, idx as u64);
                    assert_eq!(rec.text, format!("row_{idx}"));
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

// ============================================================================
// Section B: Adversarial WAV Format Fuzzing Corpus (14 tests)
// ============================================================================

#[test]
fn fuzz_wav_zero_byte_and_sub_header_truncated_files() {
    let dir = tempfile::tempdir().unwrap();
    let valid = forge_wav_bytes(None, 16, 1, 1, 16_000, 16, None, &[0, 0, 1, 0]);
    let cut_lens = [0usize, 1, 4, 8, 11, 12, 20, 35, 43];
    let mut paths = Vec::new();
    for &len in &cut_lens {
        let p = dir.path().join(format!("trunc_{len}.wav"));
        write_bytes(&p, &valid[..len.min(valid.len())]);
        paths.push(p);
    }
    let ds = WavAudioDataset::new(paths);
    for (i, &len) in cut_lens.iter().enumerate() {
        assert!(
            matches!(ds.get(i), Err(DataError::Wav(_))),
            "cut_len={len} must fail with DataError::Wav"
        );
    }
}

#[test]
fn fuzz_wav_riff_size_mismatch_too_small_and_too_large() {
    let dir = tempfile::tempdir().unwrap();
    let pcm = [0u8, 0, 0x10, 0x00, 0xF0, 0xFF, 0x00, 0x40];
    let too_small = forge_wav_bytes(Some(4), 16, 1, 1, 16_000, 16, None, &pcm);
    let too_large = forge_wav_bytes(Some(u32::MAX), 16, 1, 1, 16_000, 16, None, &pcm);

    let p_small = dir.path().join("riff_small.wav");
    let p_large = dir.path().join("riff_large.wav");
    write_bytes(&p_small, &too_small);
    write_bytes(&p_large, &too_large);

    let ds = WavAudioDataset::new(vec![p_small, p_large]);
    // Neither should panic or OOM; verify bounded sample count if accepted or clean Err.
    for i in 0..2 {
        match ds.get(i) {
            Ok(sample) => assert!(sample.samples.len() <= 4),
            Err(DataError::Wav(_)) => {}
            Err(other) => panic!("unexpected error variant: {other:?}"),
        }
    }
}

#[test]
fn fuzz_wav_truncated_fmt_chunk_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let mut paths = Vec::new();
    for fmt_len in [0u32, 4, 8, 12, 15] {
        let bytes = forge_wav_bytes(None, fmt_len, 1, 1, 16_000, 16, None, &[0, 0, 0, 0]);
        let p = dir.path().join(format!("fmt_{fmt_len}.wav"));
        write_bytes(&p, &bytes);
        paths.push(p);
    }
    let ds = WavAudioDataset::new(paths);
    for i in 0..ds.len() {
        assert!(matches!(ds.get(i), Err(DataError::Wav(_))));
    }
}

#[test]
fn fuzz_wav_zero_channels_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = forge_wav_bytes(None, 16, 1, 0, 16_000, 16, None, &[0, 0, 0, 0]);
    let p = dir.path().join("zero_ch.wav");
    write_bytes(&p, &bytes);
    let ds = WavAudioDataset::new(vec![p]);
    assert!(matches!(ds.get(0), Err(DataError::Wav(_))));
}

#[test]
fn fuzz_wav_zero_sample_rate_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = forge_wav_bytes(None, 16, 1, 1, 0, 16, None, &[0, 0, 0x00, 0x40]);
    let p = dir.path().join("zero_sr.wav");
    write_bytes(&p, &bytes);
    let ds = WavAudioDataset::new(vec![p]);
    // Must never panic on sample_rate == 0; either clean Err or decoded sample with sr == 0.
    match ds.get(0) {
        Ok(s) => {
            assert_eq!(s.sample_rate, 0);
            assert_eq!(s.samples.len(), 2);
        }
        Err(DataError::Wav(_)) => {}
        Err(e) => panic!("unexpected error: {e:?}"),
    }
}

#[test]
fn fuzz_wav_invalid_bits_per_sample_0_7_17_128_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut paths = Vec::new();
    for bps in [0u16, 7, 17, 128] {
        let bytes = forge_wav_bytes(None, 16, 1, 1, 16_000, bps, None, &[0; 16]);
        let p = dir.path().join(format!("bps_{bps}.wav"));
        write_bytes(&p, &bytes);
        paths.push(p);
    }
    let ds = WavAudioDataset::new(paths);
    for i in 0..ds.len() {
        assert!(
            matches!(ds.get(i), Err(DataError::Wav(_))),
            "index {i} must fail closed"
        );
    }
}

#[test]
fn fuzz_wav_non_pcm_format_tags_float_extensible_alaw_bogus() {
    let dir = tempfile::tempdir().unwrap();

    // 0x0003: IEEE float32 (valid)
    let mut f32_payload = Vec::new();
    f32_payload.extend_from_slice(&0.25_f32.to_le_bytes());
    f32_payload.extend_from_slice(&(-0.75_f32).to_le_bytes());
    let p_float = dir.path().join("fmt_float.wav");
    write_bytes(
        &p_float,
        &forge_wav_bytes(None, 16, 0x0003, 1, 16_000, 32, None, &f32_payload),
    );

    // 0xFFFE: WAVE_FORMAT_EXTENSIBLE with truncated 16-byte fmt (invalid extensible)
    let p_ext_bad = dir.path().join("fmt_ext_bad.wav");
    write_bytes(
        &p_ext_bad,
        &forge_wav_bytes(None, 16, 0xFFFE, 1, 16_000, 16, None, &[0; 8]),
    );

    // 0x0006 (A-law), 0x0007 (mu-law), 0x9999 (bogus)
    let p_alaw = dir.path().join("fmt_alaw.wav");
    write_bytes(
        &p_alaw,
        &forge_wav_bytes(None, 16, 0x0006, 1, 8_000, 8, None, &[0; 8]),
    );
    let p_mulaw = dir.path().join("fmt_mulaw.wav");
    write_bytes(
        &p_mulaw,
        &forge_wav_bytes(None, 16, 0x0007, 1, 8_000, 8, None, &[0; 8]),
    );
    let p_bogus = dir.path().join("fmt_bogus.wav");
    write_bytes(
        &p_bogus,
        &forge_wav_bytes(None, 16, 0x9999, 1, 16_000, 16, None, &[0; 8]),
    );

    let ds = WavAudioDataset::new(vec![p_float, p_ext_bad, p_alaw, p_mulaw, p_bogus]);
    let s0 = ds.get(0).unwrap();
    assert_eq!(s0.samples.len(), 2);
    assert!((s0.samples[0] - 0.25).abs() < 1e-6);
    assert!((s0.samples[1] + 0.75).abs() < 1e-6);

    for bad_idx in 1..5 {
        assert!(
            matches!(ds.get(bad_idx), Err(DataError::Wav(_))),
            "bad format tag idx {bad_idx} must fail"
        );
    }
}

#[test]
fn fuzz_wav_data_chunk_u32_max_overflow_no_oom() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("data_u32max.wav");
    // Declare data chunk of 4 GiB with only 4 bytes actually present.
    let bytes = forge_wav_bytes(
        Some(u32::MAX),
        16,
        1,
        1,
        16_000,
        16,
        Some(u32::MAX),
        &[0x01, 0x02, 0x03, 0x04],
    );
    write_bytes(&p, &bytes);
    let ds = WavAudioDataset::new(vec![p]);
    // Must fail on premature EOF without attempting a 4 GiB allocation.
    assert!(matches!(ds.get(0), Err(DataError::Wav(_))));
}

#[test]
fn fuzz_wav_trailing_and_interleaved_junk_list_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("junk_list.wav");

    let samples: [i16; 4] = [0, 16_384, -16_384, 32_767];
    let mut pcm = Vec::new();
    for s in samples {
        pcm.extend_from_slice(&s.to_le_bytes());
    }

    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    // Leading JUNK chunk
    body.extend_from_slice(b"JUNK");
    body.extend_from_slice(&8u32.to_le_bytes());
    body.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0, 0, 0, 0]);
    // fmt chunk
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&16u32.to_le_bytes());
    body.extend_from_slice(&1u16.to_le_bytes()); // PCM
    body.extend_from_slice(&1u16.to_le_bytes()); // mono
    body.extend_from_slice(&24_000u32.to_le_bytes());
    body.extend_from_slice(&48_000u32.to_le_bytes());
    body.extend_from_slice(&2u16.to_le_bytes());
    body.extend_from_slice(&16u16.to_le_bytes());
    // Interleaved LIST chunk
    body.extend_from_slice(b"LIST");
    body.extend_from_slice(&12u32.to_le_bytes());
    body.extend_from_slice(b"INFOINAM\x00\x00\x00\x00");
    // data chunk
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    body.extend_from_slice(&pcm);
    // Trailing JUNK chunk
    body.extend_from_slice(b"JUNK");
    body.extend_from_slice(&4u32.to_le_bytes());
    body.extend_from_slice(b"TAIL");

    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(body.len() as u32).to_le_bytes());
    wav.extend_from_slice(&body);
    write_bytes(&p, &wav);

    let ds = WavAudioDataset::new(vec![p]);
    let decoded = ds.get(0).unwrap();
    assert_eq!(decoded.sample_rate, 24_000);
    assert_eq!(decoded.samples.len(), 4);
    assert!((decoded.samples[3] - 1.0).abs() < 1e-5);
}

#[test]
fn fuzz_wav_8bit_and_32bit_int_pcm_boundaries() {
    let dir = tempfile::tempdir().unwrap();

    // 8-bit unsigned PCM (silence=128, peak=255 -> signed +127 in hound)
    let p8 = dir.path().join("pcm8.wav");
    write_bytes(
        &p8,
        &forge_wav_bytes(None, 16, 1, 1, 8_000, 8, None, &[128, 255, 0, 128]),
    );

    // 32-bit signed int PCM (exceeds i16 width used by WavAudioDataset::get)
    let p32 = dir.path().join("pcm32.wav");
    write_bytes(
        &p32,
        &forge_wav_bytes(None, 16, 1, 1, 16_000, 32, None, &[0; 16]),
    );

    let ds = WavAudioDataset::new(vec![p8, p32]);
    let s8 = ds.get(0).unwrap();
    assert_eq!(s8.samples.len(), 4);
    assert!(s8.samples.iter().all(|v| v.is_finite()));
    // 32-bit int fails cleanly with DataError::Wav (UnfinishedSample / TooWide).
    assert!(matches!(ds.get(1), Err(DataError::Wav(_))));
}

#[test]
fn fuzz_wav_float32_nan_inf_and_subnormal_samples() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("f32_special.wav");
    let vals = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE / 16.0, // subnormal
        0.5_f32,
    ];
    let mut payload = Vec::new();
    for v in vals {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes(
        &p,
        &forge_wav_bytes(None, 16, 0x0003, 1, 16_000, 32, None, &payload),
    );
    let ds = WavAudioDataset::new(vec![p]);
    let decoded = ds.get(0).unwrap();
    assert_eq!(decoded.samples.len(), 5);
    assert!(decoded.samples[0].is_nan());
    assert!(decoded.samples[1].is_infinite() && decoded.samples[1].is_sign_positive());
    assert!(decoded.samples[2].is_infinite() && decoded.samples[2].is_sign_negative());
    assert!((decoded.samples[4] - 0.5).abs() < 1e-6);
}

#[test]
fn fuzz_wav_odd_channel_3ch_and_6ch_downmix_exact() {
    let dir = tempfile::tempdir().unwrap();
    // 3-channel: frame 0 = [3000, 6000, 9000] -> avg 6000; frame 1 = [-3000, 0, 3000] -> 0
    let mut pcm3 = Vec::new();
    for s in [3000i16, 6000, 9000, -3000, 0, 3000] {
        pcm3.extend_from_slice(&s.to_le_bytes());
    }
    let p3 = dir.path().join("ch3.wav");
    write_bytes(
        &p3,
        &forge_wav_bytes(None, 16, 1, 3, 16_000, 16, None, &pcm3),
    );

    // 6-channel: 1 frame of [1000, 2000, 3000, 4000, 5000, 6000] -> avg 3500
    let mut pcm6 = Vec::new();
    for s in [1000i16, 2000, 3000, 4000, 5000, 6000] {
        pcm6.extend_from_slice(&s.to_le_bytes());
    }
    let p6 = dir.path().join("ch6.wav");
    write_bytes(
        &p6,
        &forge_wav_bytes(None, 16, 1, 6, 48_000, 16, None, &pcm6),
    );

    let ds = WavAudioDataset::new(vec![p3, p6]);
    let s3 = ds.get(0).unwrap();
    assert_eq!(s3.samples.len(), 2);
    assert!((s3.samples[0] - 6000.0 / 32_767.0).abs() < 1e-5);
    assert!(s3.samples[1].abs() < 1e-6);

    let s6 = ds.get(1).unwrap();
    assert_eq!(s6.samples.len(), 1);
    assert!((s6.samples[0] - 3500.0 / 32_767.0).abs() < 1e-5);
}

#[test]
fn fuzz_wav_nonexistent_directory_and_oob_index() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.wav");
    let ds = WavAudioDataset::new(vec![missing, dir.path().to_path_buf()]);
    assert!(matches!(ds.get(0), Err(DataError::Wav(_))));
    assert!(matches!(ds.get(1), Err(DataError::Wav(_))));
    assert!(matches!(ds.get(2), Err(DataError::InvalidData(_))));
    assert!(matches!(ds.get(usize::MAX), Err(DataError::InvalidData(_))));
}

#[test]
fn fuzz_wav_concurrent_16_thread_mixed_valid_and_corrupt_reads() {
    let dir = tempfile::tempdir().unwrap();
    let p_ok = dir.path().join("ok.wav");
    let mut pcm = Vec::new();
    for i in 0..16i16 {
        pcm.extend_from_slice(&(i * 1000).to_le_bytes());
    }
    write_bytes(
        &p_ok,
        &forge_wav_bytes(None, 16, 1, 1, 16_000, 16, None, &pcm),
    );
    let p_bad = dir.path().join("bad.wav");
    write_bytes(&p_bad, b"NOT_A_WAV_FILE");

    let ds = Arc::new(WavAudioDataset::new(vec![p_ok, p_bad]));
    let mut handles = Vec::new();
    for t in 0..16 {
        let ds_c = Arc::clone(&ds);
        handles.push(thread::spawn(move || {
            for k in 0..20 {
                let idx = (t + k) % 2;
                if idx == 0 {
                    let s = ds_c.get(0).unwrap();
                    assert_eq!(s.samples.len(), 16);
                } else {
                    assert!(matches!(ds_c.get(1), Err(DataError::Wav(_))));
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

// ============================================================================
// Section C: Adversarial PNG & Image Format Fuzzing Corpus (13 tests)
// ============================================================================

#[test]
fn fuzz_png_oversized_ihdr_100000x100000_decompression_bomb_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bomb_100k.png");
    // Valid PNG signature + valid-CRC IHDR declaring 100_000 x 100_000 RGB8 (30 GB raw).
    let bytes = forge_png_with_ihdr(100_000, 100_000, 8, 2, 0, &[0x78, 0x9C, 0x03, 0x00]);
    write_bytes(&p, &bytes);

    let ds = ImageDataset::new(vec![(p, 0)], None);
    let res = ds.get(0);
    assert!(
        matches!(res, Err(DataError::Image(_))),
        "100k x 100k decompression bomb must fail closed without OOM"
    );
}

#[test]
fn fuzz_png_zero_width_and_zero_height_ihdr_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [(0u32, 10u32), (10, 0), (0, 0)];
    let mut entries = Vec::new();
    for (w, h) in cases {
        let p = dir.path().join(format!("zero_{w}x{h}.png"));
        let bytes = forge_png_with_ihdr(w, h, 8, 2, 0, &[0x78, 0x9C, 0x03, 0x00]);
        write_bytes(&p, &bytes);
        entries.push((p, 0));
    }
    let ds = ImageDataset::new(entries, None);
    for i in 0..cases.len() {
        assert!(matches!(ds.get(i), Err(DataError::Image(_))));
    }
}

#[test]
fn fuzz_png_corrupt_signature_variants_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("valid.png");
    write_valid_png(&base_path, 4, 4);
    let valid_bytes = fs::read(&base_path).unwrap();

    let mut entries = Vec::new();
    for bit_idx in 0..8usize {
        let mut mutated = valid_bytes.clone();
        mutated[bit_idx] ^= 0x01;
        let p = dir.path().join(format!("badsig_{bit_idx}.png"));
        write_bytes(&p, &mutated);
        entries.push((p, 0));
    }
    let ds = ImageDataset::new(entries, None);
    for i in 0..8 {
        assert!(matches!(ds.get(i), Err(DataError::Image(_))));
    }
}

#[test]
fn fuzz_png_bad_crc_in_ihdr_and_idat_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("valid.png");
    write_valid_png(&base_path, 8, 8);
    let valid = fs::read(&base_path).unwrap();

    // Flip 1 bit in IHDR CRC (offset 8 + 4 + 4 + 13 = 29..33)
    let mut bad_ihdr_crc = valid.clone();
    bad_ihdr_crc[32] ^= 0x80;
    let p1 = dir.path().join("bad_ihdr_crc.png");
    write_bytes(&p1, &bad_ihdr_crc);

    // Flip 1 bit in the second-to-last byte before IEND (inside IDAT CRC)
    let mut bad_idat_crc = valid.clone();
    let idat_crc_pos = valid.len().saturating_sub(13);
    bad_idat_crc[idat_crc_pos] ^= 0x01;
    let p2 = dir.path().join("bad_idat_crc.png");
    write_bytes(&p2, &bad_idat_crc);

    let ds = ImageDataset::new(vec![(p1, 0), (p2, 1)], None);
    assert!(matches!(ds.get(0), Err(DataError::Image(_))));
    assert!(matches!(ds.get(1), Err(DataError::Image(_))));
}

#[test]
fn fuzz_png_truncated_idat_and_missing_iend_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("valid.png");
    write_valid_png(&base_path, 16, 16);
    let valid = fs::read(&base_path).unwrap();

    // Cut in the middle of IDAT
    let p_trunc = dir.path().join("trunc_idat.png");
    write_bytes(&p_trunc, &valid[..valid.len() / 2]);

    // Strip the trailing 12-byte IEND chunk
    let p_no_iend = dir.path().join("no_iend.png");
    write_bytes(&p_no_iend, &valid[..valid.len() - 12]);

    let ds = ImageDataset::new(vec![(p_trunc, 0), (p_no_iend, 1)], None);
    assert!(matches!(ds.get(0), Err(DataError::Image(_))));
    // Missing IEND may either error or decode if zlib stream finished; must never panic.
    if let Ok(sample) = ds.get(1) {
        assert_eq!((sample.height, sample.width), (16, 16));
    }
}

#[test]
fn fuzz_png_corrupt_zlib_stream_in_idat_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bad_zlib.png");
    // Valid IHDR 8x8 RGB8, valid chunk CRCs, but bogus zlib header/body in IDAT.
    let bytes = forge_png_with_ihdr(8, 8, 8, 2, 0, &[0xFF, 0xFF, 0x00, 0x01, 0x02, 0x03]);
    write_bytes(&p, &bytes);

    let ds = ImageDataset::new(vec![(p, 0)], None);
    assert!(matches!(ds.get(0), Err(DataError::Image(_))));
}

#[test]
fn fuzz_png_16bit_rgb_and_rgba_decode_normalized_range() {
    let dir = tempfile::tempdir().unwrap();

    let p_rgb16 = dir.path().join("rgb16.png");
    let mut rgb16: image::ImageBuffer<image::Rgb<u16>, Vec<u16>> = image::ImageBuffer::new(4, 3);
    for (x, y, px) in rgb16.enumerate_pixels_mut() {
        *px = image::Rgb([
            (x as u16) * 20_000,
            (y as u16) * 30_000,
            u16::MAX - (x as u16) * 10_000,
        ]);
    }
    image::DynamicImage::ImageRgb16(rgb16)
        .save(&p_rgb16)
        .unwrap();

    let p_rgba16 = dir.path().join("rgba16.png");
    let mut rgba16: image::ImageBuffer<image::Rgba<u16>, Vec<u16>> = image::ImageBuffer::new(3, 5);
    for (x, y, px) in rgba16.enumerate_pixels_mut() {
        *px = image::Rgba([65_535, (x as u16) * 15_000, (y as u16) * 10_000, 32_768]);
    }
    image::DynamicImage::ImageRgba16(rgba16)
        .save(&p_rgba16)
        .unwrap();

    let ds = ImageDataset::new(vec![(p_rgb16, 10), (p_rgba16, 20)], None);
    let s0 = ds.get(0).unwrap();
    assert_eq!((s0.height, s0.width, s0.label), (3, 4, 10));
    assert_eq!(s0.pixels.len(), 3 * 3 * 4);
    assert!(
        s0.pixels
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    );

    let s1 = ds.get(1).unwrap();
    assert_eq!((s1.height, s1.width, s1.label), (5, 3, 20));
    assert_eq!(s1.pixels.len(), 3 * 5 * 3);
    assert!(s1.pixels[..15].iter().all(|&r| (r - 1.0).abs() < 1e-6));
}

#[test]
fn fuzz_png_indexed_palette_and_interlaced_adam7_decode() {
    let dir = tempfile::tempdir().unwrap();

    // Craft a valid 2x2 palette-indexed PNG (color_type = 3, bit_depth = 8)
    // Palette: index 0 -> (255, 0, 0), index 1 -> (0, 255, 0)
    // Raw scanlines (uncompressed stored zlib block):
    // row0: filter=0, idx=0, idx=1 -> [0, 0, 1]
    // row1: filter=0, idx=1, idx=0 -> [0, 1, 0]
    let raw_scanlines: [u8; 6] = [0, 0, 1, 0, 1, 0];
    let adler_s1: u32 = 1 + raw_scanlines.iter().map(|&b| u32::from(b)).sum::<u32>();
    let mut adler_s2: u32 = 0;
    let mut s1_run: u32 = 1;
    for &b in &raw_scanlines {
        s1_run = (s1_run + u32::from(b)) % 65_521;
        adler_s2 = (adler_s2 + s1_run) % 65_521;
    }
    let adler = ((adler_s2 << 16) | (adler_s1 % 65_521)).to_be_bytes();
    let mut zlib = vec![0x78, 0x01, 0x01, 0x06, 0x00, 0xF9, 0xFF];
    zlib.extend_from_slice(&raw_scanlines);
    zlib.extend_from_slice(&adler);

    let mut indexed_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&2u32.to_be_bytes());
    ihdr.extend_from_slice(&2u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 3, 0, 0, 0]); // 8-bit indexed
    push_png_chunk(&mut indexed_png, b"IHDR", &ihdr);
    push_png_chunk(&mut indexed_png, b"PLTE", &[255, 0, 0, 0, 255, 0]);
    push_png_chunk(&mut indexed_png, b"IDAT", &zlib);
    push_png_chunk(&mut indexed_png, b"IEND", &[]);

    let p_idx = dir.path().join("indexed.png");
    write_bytes(&p_idx, &indexed_png);

    // Craft a valid 1x1 Adam7 interlaced RGB8 PNG (interlace = 1; single pass 1 pixel)
    let raw_1x1: [u8; 4] = [0, 10, 20, 30];
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in &raw_1x1 {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    let mut zlib_1x1 = vec![0x78, 0x01, 0x01, 0x04, 0x00, 0xFB, 0xFF];
    zlib_1x1.extend_from_slice(&raw_1x1);
    zlib_1x1.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    let interlaced = forge_png_with_ihdr(1, 1, 8, 2, 1, &zlib_1x1);
    let p_adam7 = dir.path().join("adam7.png");
    write_bytes(&p_adam7, &interlaced);

    let ds = ImageDataset::new(vec![(p_idx, 1), (p_adam7, 2)], None);
    let s_idx = ds.get(0).unwrap();
    assert_eq!((s_idx.height, s_idx.width), (2, 2));
    // (0,0) is red (1,0,0), (0,1) is green (0,1,0)
    assert!((s_idx.pixels[0] - 1.0).abs() < 1e-6);
    assert!(s_idx.pixels[1].abs() < 1e-6);
    assert!((s_idx.pixels[5] - 1.0).abs() < 1e-6);

    let s_a7 = ds.get(1).unwrap();
    assert_eq!((s_a7.height, s_a7.width), (1, 1));
    assert!((s_a7.pixels[0] - 10.0 / 255.0).abs() < 1e-5);
    assert!((s_a7.pixels[1] - 20.0 / 255.0).abs() < 1e-5);
    assert!((s_a7.pixels[2] - 30.0 / 255.0).abs() < 1e-5);
}

#[test]
fn fuzz_png_luma_alpha_and_transparent_rgba_decode() {
    let dir = tempfile::tempdir().unwrap();

    let p_la = dir.path().join("lumaa.png");
    let mut la = image::GrayAlphaImage::new(4, 2);
    for (x, _y, px) in la.enumerate_pixels_mut() {
        *px = image::LumaA([(x as u8) * 60, 0]);
    }
    la.save(&p_la).unwrap();

    let p_rgba = dir.path().join("transparent.png");
    let mut rgba = image::RgbaImage::new(2, 2);
    for px in rgba.pixels_mut() {
        *px = image::Rgba([128, 64, 32, 0]);
    }
    rgba.save(&p_rgba).unwrap();

    let ds = ImageDataset::new(vec![(p_la, 3), (p_rgba, 4)], None);
    let s0 = ds.get(0).unwrap();
    assert_eq!((s0.height, s0.width), (2, 4));
    // All 3 RGB channels equal grayscale value
    for idx in 0..8 {
        assert!((s0.pixels[idx] - s0.pixels[8 + idx]).abs() < 1e-6);
        assert!((s0.pixels[idx] - s0.pixels[16 + idx]).abs() < 1e-6);
    }

    let s1 = ds.get(1).unwrap();
    assert_eq!((s1.height, s1.width), (2, 2));
    assert!((s1.pixels[0] - 128.0 / 255.0).abs() < 1e-5);
    assert!((s1.pixels[4] - 64.0 / 255.0).abs() < 1e-5);
    assert!((s1.pixels[8] - 32.0 / 255.0).abs() < 1e-5);
}

#[test]
fn fuzz_image_extreme_aspect_1x512_and_512x1_resize_exact() {
    let dir = tempfile::tempdir().unwrap();
    let p_tall = dir.path().join("tall_1x512.png");
    let p_wide = dir.path().join("wide_512x1.png");
    write_valid_png(&p_tall, 1, 512);
    write_valid_png(&p_wide, 512, 1);

    let ds_sq = ImageDataset::new(
        vec![(p_tall.clone(), 0), (p_wide.clone(), 1)],
        Some((32, 32)),
    );
    for i in 0..2 {
        let s = ds_sq.get(i).unwrap();
        assert_eq!((s.height, s.width), (32, 32));
        assert_eq!(s.pixels.len(), 3 * 32 * 32);
        assert!(
            s.pixels
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
        );
    }

    // Extreme aspect target (1, 64) and (64, 1)
    let ds_thin = ImageDataset::new(vec![(p_tall, 0)], Some((1, 64)));
    let s_thin = ds_thin.get(0).unwrap();
    assert_eq!((s_thin.height, s_thin.width), (1, 64));
    assert_eq!(s_thin.pixels.len(), 3 * 64);

    let ds_col = ImageDataset::new(vec![(p_wide, 1)], Some((64, 1)));
    let s_col = ds_col.get(0).unwrap();
    assert_eq!((s_col.height, s_col.width), (64, 1));
    assert_eq!(s_col.pixels.len(), 3 * 64);
}

#[test]
fn fuzz_image_zero_target_dim_resize_no_panic() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("small.png");
    write_valid_png(&p, 4, 4);

    // Probe zero target dimensions in resize_hw: verify no panic/UB.
    // Note: image::DynamicImage::resize_exact clamps 0 -> 1 internally or returns 0-dim image
    // depending on image crate version; assert bounded non-panicking behavior either way.
    for (rh, rw) in [(0u32, 10u32), (10, 0), (0, 0)] {
        let ds = ImageDataset::new(vec![(p.clone(), 0)], Some((rh, rw)));
        match ds.get(0) {
            Ok(sample) => {
                assert_eq!(sample.pixels.len(), 3 * sample.height * sample.width);
                assert!(sample.pixels.iter().all(|v| v.is_finite()));
            }
            Err(DataError::Image(_) | DataError::InvalidData(_)) => {}
            Err(other) => panic!("unexpected error on resize ({rh}, {rw}): {other:?}"),
        }
    }
}

#[test]
fn fuzz_image_directory_as_file_empty_file_and_spoofed_magic() {
    let dir = tempfile::tempdir().unwrap();
    let p_empty = dir.path().join("empty.png");
    write_bytes(&p_empty, b"");
    let p_elf = dir.path().join("spoofed.png");
    write_bytes(&p_elf, b"\x7FELF\x02\x01\x01\x00\x00\x00\x00\x00");

    let ds = ImageDataset::new(
        vec![(dir.path().to_path_buf(), 0), (p_empty, 1), (p_elf, 2)],
        None,
    );
    for i in 0..3 {
        assert!(matches!(ds.get(i), Err(DataError::Image(_))));
    }
}

#[test]
fn fuzz_image_concurrent_16_thread_decode_and_resize_storm() {
    let dir = tempfile::tempdir().unwrap();
    let mut entries = Vec::new();
    for i in 0..8u32 {
        let p = dir.path().join(format!("img_{i}.png"));
        write_valid_png(&p, 4 + i * 2, 6 + i);
        entries.push((p, i as i32));
    }
    let ds = Arc::new(ImageDataset::new(entries, Some((8, 8))));
    let mut handles = Vec::new();
    for t in 0..16 {
        let ds_c = Arc::clone(&ds);
        handles.push(thread::spawn(move || {
            for k in 0..16 {
                let idx = (t + k) % 8;
                let s = ds_c.get(idx).unwrap();
                assert_eq!((s.height, s.width, s.label), (8, 8, idx as i32));
                assert_eq!(s.pixels.len(), 3 * 8 * 8);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

// ============================================================================
// Section D: 32-Worker Cancellation Storm, Chaos, & Resumable Cursor (13 tests)
// ============================================================================

#[test]
fn chaos_dataloader_8_16_32_workers_cancellation_storm_20_cycles() {
    let ds = Arc::new(InMemoryDataset::new((0..256usize).collect::<Vec<_>>()));
    let drop_points = [0usize, 1, 3, 7];
    let start = Instant::now();

    for &num_workers in &[8usize, 16, 32] {
        for cycle in 0..20usize {
            let stop_after = drop_points[cycle % drop_points.len()];
            let sampler = DeterministicShuffleSampler::new(ds.len(), 9000 + cycle as u64);
            let mut loader = DataLoader::start(
                Arc::clone(&ds),
                &sampler,
                DataLoaderConfig {
                    batch_size: 4,
                    num_workers,
                    prefetch_factor: 2,
                    drop_last: false,
                },
                Ok,
            );
            for (seen, batch) in loader.by_ref().enumerate() {
                if seen >= stop_after {
                    break;
                }
                let items = batch.unwrap();
                assert_eq!(items.len(), 4);
            }
            drop(loader);
            // Every worker thread must have exited and released its Arc clone cleanly.
            assert_eq!(
                Arc::strong_count(&ds),
                1,
                "leaked worker thread on workers={num_workers} cycle={cycle} \
                 stop_after={stop_after}"
            );
        }
    }
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "cancellation storm took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn chaos_dataloader_32_workers_slow_dataset_immediate_drop() {
    let calls = Arc::new(AtomicUsize::new(0));
    let ds = Arc::new(SlowCountDataset {
        len: 320,
        delay: Duration::from_micros(200),
        get_calls: Arc::clone(&calls),
    });
    let sampler = SequentialSampler::new(ds.len());
    let mut loader = DataLoader::start(
        Arc::clone(&ds),
        &sampler,
        DataLoaderConfig {
            batch_size: 4,
            num_workers: 32,
            prefetch_factor: 1,
            drop_last: false,
        },
        Ok,
    );
    let first = loader.next().unwrap().unwrap();
    assert_eq!(first, vec![0, 1, 2, 3]);
    drop(loader);
    assert_eq!(Arc::strong_count(&ds), 1);
    assert!(calls.load(Ordering::Relaxed) >= 4);
}

#[test]
fn chaos_dataloader_prefetch_factor_1_vs_8_vs_64_cancellation() {
    let ds = Arc::new(InMemoryDataset::new((0..512usize).collect::<Vec<_>>()));
    for &pf in &[1usize, 8, 64] {
        let sampler = DeterministicShuffleSampler::new(ds.len(), pf as u64);
        let mut loader = DataLoader::start(
            Arc::clone(&ds),
            &sampler,
            DataLoaderConfig {
                batch_size: 4,
                num_workers: 16,
                prefetch_factor: pf,
                drop_last: false,
            },
            Ok,
        );
        // Pull 2 batches then drop while queue may be completely full.
        assert!(loader.next().unwrap().is_ok());
        assert!(loader.next().unwrap().is_ok());
        drop(loader);
        assert_eq!(Arc::strong_count(&ds), 1);
    }
}

#[test]
fn chaos_crash_exact_resumable_sampler_200_items_bs7_seed1337_at_73() {
    let ds = Arc::new(InMemoryDataset::new((0..200usize).collect::<Vec<_>>()));
    let cfg = DataLoaderConfig {
        batch_size: 7,
        num_workers: 8,
        prefetch_factor: 2,
        drop_last: false,
    };

    // Uninterrupted full epoch
    let full_sampler = DeterministicShuffleSampler::new(ds.len(), 1337).with_epoch(3);
    let full_seq: Vec<usize> = DataLoader::start(Arc::clone(&ds), &full_sampler, cfg, Ok)
        .flat_map(|b| b.unwrap())
        .collect();
    assert_eq!(full_seq.len(), 200);

    // Crash at exact item 73 (mid-batch: 10 full batches = 70 items + 3 items into batch 10)
    let mut prefix = Vec::new();
    let loader_a = DataLoader::start(Arc::clone(&ds), &full_sampler, cfg, Ok);
    for batch in loader_a {
        for item in batch.unwrap() {
            if prefix.len() == 73 {
                break;
            }
            prefix.push(item);
        }
        if prefix.len() == 73 {
            break;
        }
    }
    assert_eq!(prefix.len(), 73);

    // Persist SamplerCheckpoint to JSON, deserialize, and reconstruct fresh sampler + loader
    let ckpt = full_sampler.checkpoint_at(prefix.len());
    let json = serde_json::to_string(&ckpt).unwrap();
    let restored_ckpt: SamplerCheckpoint = serde_json::from_str(&json).unwrap();
    assert_eq!(restored_ckpt, ckpt);

    let resumed_sampler = DeterministicShuffleSampler::from_checkpoint(ds.len(), restored_ckpt);
    let suffix: Vec<usize> = DataLoader::start(Arc::clone(&ds), &resumed_sampler, cfg, Ok)
        .flat_map(|b| b.unwrap())
        .collect();
    assert_eq!(suffix.len(), 200 - 73);

    let mut combined = prefix;
    combined.extend(suffix);
    assert_eq!(combined, full_seq);
}

#[test]
fn chaos_multi_crash_chain_resume_3_interruptions_same_epoch() {
    let ds = Arc::new(InMemoryDataset::new((0..200usize).collect::<Vec<_>>()));
    let cfg = DataLoaderConfig {
        batch_size: 5,
        num_workers: 8,
        prefetch_factor: 2,
        drop_last: false,
    };
    let base_sampler = DeterministicShuffleSampler::new(ds.len(), 4242).with_epoch(7);
    let expected: Vec<usize> = DataLoader::start(Arc::clone(&ds), &base_sampler, cfg, Ok)
        .flat_map(|b| b.unwrap())
        .collect();

    let crash_points = [19usize, 73, 157, 200];
    let mut recovered = Vec::new();
    let mut cursor = 0usize;

    for &target in &crash_points {
        let ckpt = base_sampler.checkpoint_at(cursor);
        let ckpt_rt: SamplerCheckpoint =
            serde_json::from_str(&serde_json::to_string(&ckpt).unwrap()).unwrap();
        let sampler = DeterministicShuffleSampler::from_checkpoint(ds.len(), ckpt_rt);
        let loader = DataLoader::start(Arc::clone(&ds), &sampler, cfg, Ok);
        for batch in loader {
            for item in batch.unwrap() {
                if recovered.len() == target {
                    break;
                }
                recovered.push(item);
            }
            if recovered.len() == target {
                break;
            }
        }
        cursor = recovered.len();
        assert_eq!(cursor, target);
    }
    assert_eq!(recovered, expected);
}

#[test]
fn chaos_resumable_sequential_sampler_crash_exact_parity() {
    let ds = Arc::new(InMemoryDataset::new((0..200usize).collect::<Vec<_>>()));
    let cfg = DataLoaderConfig {
        batch_size: 7,
        num_workers: 16,
        prefetch_factor: 2,
        drop_last: false,
    };
    let s0 = SequentialSampler::new(ds.len());
    let full: Vec<usize> = DataLoader::start(Arc::clone(&ds), &s0, cfg, Ok)
        .flat_map(|b| b.unwrap())
        .collect();

    let mut prefix = Vec::new();
    for b in DataLoader::start(Arc::clone(&ds), &s0, cfg, Ok) {
        for x in b.unwrap() {
            if prefix.len() == 73 {
                break;
            }
            prefix.push(x);
        }
        if prefix.len() == 73 {
            break;
        }
    }
    let s1 = SequentialSampler::from_cursor(ds.len(), 73);
    let suffix: Vec<usize> = DataLoader::start(Arc::clone(&ds), &s1, cfg, Ok)
        .flat_map(|b| b.unwrap())
        .collect();
    prefix.extend(suffix);
    assert_eq!(prefix, full);
}

#[test]
fn chaos_100_epoch_zero_drift_stress_and_bijection() {
    let n = 64usize;
    let ds = Arc::new(InMemoryDataset::new((0..n).collect::<Vec<_>>()));
    let cfg = DataLoaderConfig {
        batch_size: 5,
        num_workers: 8,
        prefetch_factor: 2,
        drop_last: false,
    };

    let mut prev_order: Option<Vec<usize>> = None;
    let mut epoch0_order = Vec::new();
    let mut epoch99_order = Vec::new();

    for epoch in 0..100u64 {
        let sampler = DeterministicShuffleSampler::new(n, 2026).with_epoch(epoch);
        let seq: Vec<usize> = DataLoader::start(Arc::clone(&ds), &sampler, cfg, Ok)
            .flat_map(|b| b.unwrap())
            .collect();
        assert_eq!(seq.len(), n);
        let mut sorted = seq.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        if let Some(ref prev) = prev_order {
            assert_ne!(prev, &seq, "adjacent epochs {epoch} must differ");
        }
        if epoch == 0 {
            epoch0_order = seq.clone();
        }
        if epoch == 99 {
            epoch99_order = seq.clone();
        }
        prev_order = Some(seq);
    }

    // Re-running epoch 0 and epoch 99 must have zero drift
    let r0 = DeterministicShuffleSampler::new(n, 2026)
        .with_epoch(0)
        .indices();
    let r99 = DeterministicShuffleSampler::new(n, 2026)
        .with_epoch(99)
        .indices();
    assert_eq!(r0, epoch0_order);
    assert_eq!(r99, epoch99_order);
}

#[test]
fn chaos_send_sync_compile_and_runtime_stress_all_datasets() {
    assert_send_sync::<InMemoryDataset<u64>>();
    assert_send_sync::<JsonlDataset<FuzzRecord>>();
    assert_send_sync::<ImageDataset>();
    assert_send_sync::<WavAudioDataset>();
    assert_send_sync::<SequentialSampler>();
    assert_send_sync::<DeterministicShuffleSampler>();

    let ds = Arc::new(InMemoryDataset::new((0..500u64).collect::<Vec<_>>()));
    let mut handles = Vec::new();
    for t in 0..16usize {
        let ds_c = Arc::clone(&ds);
        handles.push(thread::spawn(move || {
            for k in 0..100usize {
                let idx = (t * 31 + k * 17) % 500;
                assert_eq!(ds_c.get(idx).unwrap(), idx as u64);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn chaos_dataloader_error_storm_50_percent_failing_items_preserves_order() {
    let ds = Arc::new(ChaosErrorDataset {
        len: 40,
        fail_mod: 4, // indices 1, 5, 9, 13, ... fail
    });
    let sampler = SequentialSampler::new(ds.len());
    // batch_size = 2 => batch 0 has [0, 1] (Err), batch 1 has [2, 3] (Ok), batch 2 has [4, 5] (Err)
    let loader = DataLoader::start(
        ds,
        &sampler,
        DataLoaderConfig {
            batch_size: 2,
            num_workers: 16,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    let results: Vec<Result<Vec<usize>>> = loader.collect();
    assert_eq!(results.len(), 20);
    for (bid, res) in results.into_iter().enumerate() {
        if bid % 2 == 0 {
            assert!(matches!(res, Err(DataError::InvalidData(_))));
        } else {
            assert_eq!(res.unwrap(), vec![bid * 2, bid * 2 + 1]);
        }
    }
}

#[test]
fn chaos_dataloader_collate_error_storm_and_early_drop() {
    let ds = Arc::new(InMemoryDataset::new((0..120usize).collect::<Vec<_>>()));
    let sampler = SequentialSampler::new(ds.len());
    let mut loader = DataLoader::start(
        Arc::clone(&ds),
        &sampler,
        DataLoaderConfig {
            batch_size: 4,
            num_workers: 16,
            prefetch_factor: 2,
            drop_last: false,
        },
        |items| {
            if items[0] % 12 == 0 {
                Err(DataError::InvalidData("collate_reject".to_string()))
            } else {
                Ok(items)
            }
        },
    );
    // Batch 0 starts with 0 (Err), 1 starts with 4 (Ok), 2 starts with 8 (Ok), 3 starts with 12
    // (Err)
    assert!(loader.next().unwrap().is_err());
    assert_eq!(loader.next().unwrap().unwrap(), vec![4, 5, 6, 7]);
    assert_eq!(loader.next().unwrap().unwrap(), vec![8, 9, 10, 11]);
    assert!(loader.next().unwrap().is_err());
    drop(loader);
    assert_eq!(Arc::strong_count(&ds), 1);
}

#[test]
fn chaos_dataloader_drop_last_true_vs_false_with_32_workers_prime_len() {
    let ds = Arc::new(InMemoryDataset::new((0..101usize).collect::<Vec<_>>()));
    let sampler = SequentialSampler::new(ds.len());

    let l_keep = DataLoader::start(
        Arc::clone(&ds),
        &sampler,
        DataLoaderConfig {
            batch_size: 7,
            num_workers: 32,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    assert_eq!(l_keep.len(), 15);
    let kept: Vec<Vec<usize>> = l_keep.map(Result::unwrap).collect();
    assert_eq!(kept.len(), 15);
    assert_eq!(kept.last().unwrap().len(), 3);

    let l_drop = DataLoader::start(
        Arc::clone(&ds),
        &sampler,
        DataLoaderConfig {
            batch_size: 7,
            num_workers: 32,
            prefetch_factor: 2,
            drop_last: true,
        },
        Ok,
    );
    assert_eq!(l_drop.len(), 14);
    let dropped: Vec<Vec<usize>> = l_drop.map(Result::unwrap).collect();
    assert_eq!(dropped.len(), 14);
    assert!(dropped.iter().all(|b| b.len() == 7));
}

#[test]
fn chaos_dataloader_debug_format_and_len_is_empty_invariants() {
    let empty_ds = Arc::new(InMemoryDataset::<usize>::new(Vec::new()));
    let empty_s = SequentialSampler::new(0);
    let mut empty_loader = DataLoader::start(empty_ds, &empty_s, DataLoaderConfig::default(), Ok);
    assert!(empty_loader.is_empty());
    assert_eq!(empty_loader.len(), 0);
    assert!(format!("{empty_loader:?}").contains("DataLoader"));
    assert!(empty_loader.next().is_none());

    let ds = Arc::new(InMemoryDataset::new(vec![10, 20, 30]));
    let s = SequentialSampler::new(3);
    let mut loader = DataLoader::start(
        ds,
        &s,
        DataLoaderConfig {
            batch_size: 2,
            num_workers: 2,
            prefetch_factor: 1,
            drop_last: false,
        },
        Ok,
    );
    assert!(!loader.is_empty());
    assert_eq!(loader.len(), 2);
    assert!(loader.next().is_some());
    assert_eq!(loader.len(), 2);
    assert!(loader.next().is_some());
    assert!(loader.next().is_none());
}

#[test]
fn chaos_sampler_checkpoint_edge_values_and_usize_max_cursor() {
    let ckpts = [
        SamplerCheckpoint {
            seed: 0,
            epoch: 0,
            cursor: 0,
        },
        SamplerCheckpoint {
            seed: u64::MAX,
            epoch: u64::MAX,
            cursor: usize::MAX,
        },
    ];
    for ckpt in ckpts {
        let json = serde_json::to_string(&ckpt).unwrap();
        let back: SamplerCheckpoint = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ckpt);
    }
    let s = DeterministicShuffleSampler::from_checkpoint(50, ckpts[1]);
    assert!(s.indices().is_empty());
}

// ============================================================================
// Section E: Augmentation Adversarial Boundaries (12 tests)
// ============================================================================

#[test]
fn adv_spec_augment_t0_gt_frames_and_f0_gt_freq_bins() {
    let orig = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut spec = orig.clone();
    spec_augment_mask(&mut spec, 2, 3, (10, 5), (20, 5));
    assert_eq!(spec, orig);

    spec_augment_mask(&mut spec, 2, 3, (usize::MAX, 1), (usize::MAX, 1));
    assert_eq!(spec, orig);
}

#[test]
fn adv_spec_augment_t_len_and_f_len_usize_max() {
    let mut spec = vec![7.0_f32; 4 * 5];
    // Time mask from t0=2 with t_len=usize::MAX zeroes frames 2..4 only
    spec_augment_mask(&mut spec, 4, 5, (2, usize::MAX), (0, 0));
    assert!(spec[..10].iter().all(|&v| (v - 7.0).abs() < 1e-6));
    assert!(spec[10..].iter().all(|&v| v == 0.0));

    // Freq mask from f0=3 with f_len=usize::MAX zeroes bins 3..5 across all frames
    let mut spec2 = vec![9.0_f32; 4 * 5];
    spec_augment_mask(&mut spec2, 4, 5, (0, 0), (3, usize::MAX));
    for t in 0..4 {
        for f in 0..5 {
            let expected = if f >= 3 { 0.0 } else { 9.0 };
            assert!((spec2[t * 5 + f] - expected).abs() < 1e-6);
        }
    }

    // Both usize::MAX from 0 zeroes entire spectrogram without overflow
    let mut spec3 = vec![3.0_f32; 3 * 4];
    spec_augment_mask(&mut spec3, 3, 4, (0, usize::MAX), (0, usize::MAX));
    assert!(spec3.iter().all(|&v| v == 0.0));
}

#[test]
fn adv_spec_augment_zero_frames_and_zero_freq_bins() {
    let mut empty: Vec<f32> = Vec::new();
    spec_augment_mask(&mut empty, 0, 8, (0, 4), (0, 4));
    spec_augment_mask(&mut empty, 8, 0, (0, 4), (0, 4));
    spec_augment_mask(
        &mut empty,
        0,
        0,
        (usize::MAX, usize::MAX),
        (usize::MAX, usize::MAX),
    );
    assert!(empty.is_empty());
}

#[test]
fn adv_spec_augment_1x1_spectrogram_all_mask_combos() {
    let mut s = [42.0_f32];
    spec_augment_mask(&mut s, 1, 1, (0, 0), (0, 0));
    assert!((s[0] - 42.0).abs() < 1e-6);

    spec_augment_mask(&mut s, 1, 1, (1, 10), (1, 10));
    assert!((s[0] - 42.0).abs() < 1e-6);

    let mut s_t = [42.0_f32];
    spec_augment_mask(&mut s_t, 1, 1, (0, 1), (0, 0));
    assert_eq!(s_t[0], 0.0);

    let mut s_f = [42.0_f32];
    spec_augment_mask(&mut s_f, 1, 1, (0, 0), (0, usize::MAX));
    assert_eq!(s_f[0], 0.0);
}

#[test]
fn adv_spec_augment_idempotence_and_commutativity() {
    let base: Vec<f32> = (1..=30).map(|i| i as f32).collect();
    let mut a = base.clone();
    spec_augment_mask(&mut a, 5, 6, (1, 2), (2, 3));
    let once = a.clone();
    spec_augment_mask(&mut a, 5, 6, (1, 2), (2, 3));
    assert_eq!(a, once, "spec_augment_mask must be idempotent");

    let mut tf = base.clone();
    spec_augment_mask(&mut tf, 5, 6, (1, 2), (0, 0));
    spec_augment_mask(&mut tf, 5, 6, (0, 0), (2, 3));

    let mut ft = base;
    spec_augment_mask(&mut ft, 5, 6, (0, 0), (2, 3));
    spec_augment_mask(&mut ft, 5, 6, (1, 2), (0, 0));
    assert_eq!(tf, ft, "time and frequency masks must commute");
    assert_eq!(tf, once);
}

#[test]
fn adv_normalize_chw_nan_inf_pixels_and_mean() {
    let mut px = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0];
    normalize_chw(&mut px, &[1.0], &[2.0], 2, 2);
    assert!(px[0].is_nan());
    assert!(px[1].is_infinite() && px[1].is_sign_positive());
    assert!(px[2].is_infinite() && px[2].is_sign_negative());
    assert!((px[3] - 0.5).abs() < 1e-6);

    let mut px2 = vec![1.0, 2.0, 3.0, 4.0];
    normalize_chw(&mut px2, &[f32::NAN, f32::INFINITY], &[1.0, 1.0], 1, 2);
    assert!(px2[0].is_nan() && px2[1].is_nan());
    assert!(px2[2].is_infinite() && px2[2].is_sign_negative());
    assert!(px2[3].is_infinite() && px2[3].is_sign_negative());
}

#[test]
fn adv_normalize_chw_zero_neg_subnormal_inf_nan_std() {
    // 6 channels, 1x1 each, pixel = 2.0, mean = 1.0 => (x - m) = 1.0
    let mut px = vec![2.0_f32; 6];
    let mean = [1.0_f32; 6];
    let std = [
        0.0_f32,
        -5.0_f32,
        1e-30_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    normalize_chw(&mut px, &mean, &std, 1, 1);

    // 0.0, -5.0, 1e-30, -inf, and NaN (IEEE maxNum) all clamp to 1e-8 -> inv_s = 1e8.
    for &c in &[0usize, 1, 2, 4, 5] {
        assert!(
            px[c].is_finite() && (px[c] - 1e8).abs() < 10.0,
            "ch {c} got {}",
            px[c]
        );
    }
    // +inf -> 1.0 / +inf == 0.0
    assert_eq!(px[3], 0.0);
}

#[test]
fn adv_normalize_chw_zero_dimensions_and_mismatched_channel_slices() {
    let mut empty: Vec<f32> = Vec::new();
    normalize_chw(&mut empty, &[0.5, 0.5], &[1.0, 1.0], 0, 4);
    normalize_chw(&mut empty, &[0.5, 0.5], &[1.0, 1.0], 4, 0);

    // mean shorter than std: only ch 0 is normalized, ch 1 stays untouched.
    let mut px = vec![3.0, 5.0, 7.0, 9.0];
    normalize_chw(&mut px, &[1.0], &[2.0, 2.0], 1, 2);
    assert!((px[0] - 1.0).abs() < 1e-6);
    assert!((px[1] - 2.0).abs() < 1e-6);
    assert!((px[2] - 7.0).abs() < 1e-6);
    assert!((px[3] - 9.0).abs() < 1e-6);
}

#[test]
fn adv_crop_chw_degenerate_1x1_and_non_square_rect() {
    // 1x1 crop of 1x1 across 3 channels
    let single = vec![10.0_f32, 20.0, 30.0];
    assert_eq!(crop_chw(&single, 3, 1, 1, 0, 0, 1, 1), single);

    // Non-square 2x3x7 tensor: crop 1x1 at all 4 corners
    let data: Vec<f32> = (0..(2 * 3 * 7)).map(|i| i as f32).collect();
    let tl = crop_chw(&data, 2, 3, 7, 0, 0, 1, 1);
    assert_eq!(tl, vec![0.0, 21.0]);
    let br = crop_chw(&data, 2, 3, 7, 2, 6, 1, 1);
    assert_eq!(br, vec![20.0, 41.0]);

    // Extreme strip 1x512 -> crop 1x4 at left=508
    let wide: Vec<f32> = (0..512).map(|i| i as f32).collect();
    assert_eq!(
        crop_chw(&wide, 1, 1, 512, 0, 508, 1, 4),
        vec![508.0, 509.0, 510.0, 511.0]
    );
}

#[test]
fn adv_crop_chw_zero_crop_h_and_zero_crop_w() {
    let data = vec![1.0_f32; 3 * 4 * 4];
    assert!(crop_chw(&data, 3, 4, 4, 0, 0, 0, 4).is_empty());
    assert!(crop_chw(&data, 3, 4, 4, 0, 0, 4, 0).is_empty());
    assert!(crop_chw(&data, 0, 4, 4, 0, 0, 2, 2).is_empty());
}

#[test]
fn adv_horizontal_flip_chw_degenerate_1x1_1xn_nx1_and_zero_dims() {
    let mut s1 = vec![1.0_f32, 2.0, 3.0];
    horizontal_flip_chw(&mut s1, 3, 1, 1);
    assert_eq!(s1, vec![1.0, 2.0, 3.0]);

    let mut row = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    horizontal_flip_chw(&mut row, 1, 1, 5);
    assert_eq!(row, vec![5.0, 4.0, 3.0, 2.0, 1.0]);

    let mut col = vec![1.0, 2.0, 3.0, 4.0];
    horizontal_flip_chw(&mut col, 1, 4, 1);
    assert_eq!(col, vec![1.0, 2.0, 3.0, 4.0]);

    let mut empty: Vec<f32> = Vec::new();
    horizontal_flip_chw(&mut empty, 0, 4, 4);
    horizontal_flip_chw(&mut empty, 3, 0, 4);
    horizontal_flip_chw(&mut empty, 3, 4, 0);
}

#[test]
fn adv_augmentation_chain_preserves_finiteness_and_determinism_16_threads() {
    let base: Vec<f32> = (0..(3 * 8 * 12)).map(|i| (i as f32) / 288.0).collect();
    let run_once = |src: &[f32]| -> Vec<f32> {
        let mut c = crop_chw(src, 3, 8, 12, 1, 2, 5, 7);
        horizontal_flip_chw(&mut c, 3, 5, 7);
        normalize_chw(&mut c, &[0.5, 0.25, 0.75], &[0.5, 0.5, 0.5], 5, 7);
        c
    };
    let expected = run_once(&base);
    assert!(expected.iter().all(|v| v.is_finite()));

    let base_arc = Arc::new(base);
    let expected_arc = Arc::new(expected);
    let mut handles = Vec::new();
    for _ in 0..16 {
        let b = Arc::clone(&base_arc);
        let e = Arc::clone(&expected_arc);
        handles.push(thread::spawn(move || {
            for _ in 0..25 {
                assert_eq!(run_once(&b), *e);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

// ============================================================================
// Optional Lance Feature Adversarial Tests (enabled under `--features lance`)
// ============================================================================

#[cfg(feature = "lance")]
mod lance_chaos_e2e {
    use std::sync::Arc;

    use tensa_data::{
        DataError, Dataset, LanceAudioDataset, LanceWriteMode, MultimodalAudioRecord,
    };

    use super::*;

    fn mk_rec(idx: usize) -> MultimodalAudioRecord {
        MultimodalAudioRecord {
            id: format!("rec_{idx:04}"),
            text: format!("utterance {idx}"),
            lang: "en".to_string(),
            speaker: "spk".to_string(),
            sample_rate: 16_000,
            wav_pcm16: vec![0, 1000, -1000, idx as i16],
            f0_hz: vec![120.0, 0.0],
            phoneme_ids: vec![1, 2, 3],
            durations: vec![4, 5, 6],
            domain: 0,
        }
    }

    #[test]
    fn fuzz_lance_corrupt_and_missing_dataset_dir_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.lance");
        assert!(matches!(
            LanceAudioDataset::open(missing.to_string_lossy()),
            Err(DataError::Lance(_))
        ));

        let corrupt = dir.path().join("corrupt.lance");
        fs::create_dir_all(corrupt.join("_versions")).unwrap();
        write_bytes(&corrupt.join("_versions/1.manifest"), b"CORRUPT_MANIFEST");
        assert!(matches!(
            LanceAudioDataset::open(corrupt.to_string_lossy()),
            Err(DataError::Lance(_))
        ));
    }

    #[test]
    fn fuzz_lance_invalid_merge_column_names_and_dims_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir
            .path()
            .join("merge_bad.lance")
            .to_string_lossy()
            .to_string();
        let mut ds =
            LanceAudioDataset::write_records(&uri, &[mk_rec(0)], LanceWriteMode::Create).unwrap();

        assert!(matches!(
            ds.merge_f32_column("   ", &["rec_0000".into()], &[1.0]),
            Err(DataError::InvalidData(_))
        ));
        assert!(matches!(
            ds.merge_embedding_column("emb", 0, &["rec_0000".into()], &[]),
            Err(DataError::InvalidData(_))
        ));
        assert!(matches!(
            ds.merge_embedding_column("emb", -4, &["rec_0000".into()], &[]),
            Err(DataError::InvalidData(_))
        ));
        assert!(matches!(
            ds.read_f32_column("nonexistent_col", &[0]),
            Err(DataError::Lance(_))
        ));
    }

    #[test]
    fn fuzz_lance_pcm16_nan_inf_and_huge_values_normalization() {
        let out =
            MultimodalAudioRecord::wav_from_f32_normalized(&[-1e9_f32, 1e9_f32, 0.0, -0.5, 0.5]);
        assert_eq!(out.len(), 5);
        assert_eq!(out[0], -32_767);
        assert_eq!(out[1], 32_767);
        assert_eq!(out[2], 0);
    }

    #[test]
    fn chaos_lance_concurrent_16_thread_random_reads() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir
            .path()
            .join("concurrent.lance")
            .to_string_lossy()
            .to_string();
        let recs: Vec<_> = (0..32).map(mk_rec).collect();
        let ds = Arc::new(
            LanceAudioDataset::write_records(&uri, &recs, LanceWriteMode::Create).unwrap(),
        );
        let mut handles = Vec::new();
        for t in 0..16 {
            let ds_c = Arc::clone(&ds);
            handles.push(thread::spawn(move || {
                for k in 0..10 {
                    let idx = (t * 3 + k * 5) % 32;
                    let r = ds_c.get(idx).unwrap();
                    assert_eq!(r.id, format!("rec_{idx:04}"));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
