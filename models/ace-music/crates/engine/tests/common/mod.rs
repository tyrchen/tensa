//! Shared test helpers, mock model tree builders, signal/DSP utilities, and safetensors writers
//! for `tensa-ace-music` integration tests.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments
)]

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
pub mod builders;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal_harness;

use std::{fs, io::Write as _, path::Path, time::Duration};

use half::{bf16, f16};
use realfft::{RealFftPlanner, num_complex::Complex32};
use tempfile::NamedTempFile;
use tensa_ace_music::{
    lm::VocabLayout,
    pipeline::{MusicActorHandle, SessionEvent},
};

pub fn create_mock_model_tree(root: &Path) {
    create_mock_model_tree_with_steps(root, 50);
}

pub fn create_mock_model_tree_with_steps(root: &Path, num_steps: usize) {
    fs::create_dir_all(root.join("lm/loop")).expect("mkdir lm/loop");
    fs::create_dir_all(root.join("dit/tokenizer")).expect("mkdir dit/tokenizer");
    fs::create_dir_all(root.join("decoder")).expect("mkdir decoder");

    fs::write(
        root.join("config.json"),
        r#"{"model":"ace-music-v1-flash"}"#,
    )
    .expect("write root config");
    fs::write(root.join("lm/model.safetensors"), b"lm-stub").expect("write lm weights");
    fs::write(root.join("lm/loop/weights.safetensors"), b"loop-stub").expect("write loop weights");
    fs::write(
        root.join("lm/loop/config.json"),
        r#"{"injection":"orthoinj","ortho_eps":1e-6}"#,
    )
    .expect("write loop config");
    fs::write(root.join("dit/weights.safetensors"), b"dit-stub").expect("write dit weights");
    fs::write(
        root.join("dit/config.json"),
        format!(
            r#"{{"patch_size":1,"sampler":{{"num_steps":{num_steps},"cfg_scale":1.0,"shift":1.0}}}}"#
        ),
    )
    .expect("write dit config");
    fs::write(root.join("decoder/weights.safetensors"), b"dec-stub").expect("write dec weights");
    fs::write(
        root.join("decoder/config.json"),
        r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
    )
    .expect("write dec config");
}

pub fn small_vocab() -> VocabLayout {
    VocabLayout {
        vocab_size: 128,
        text_limit: 80,
        first_music_id: 90,
        last_music_id: 121,
        eos_token_id: 125,
        im_end_token_id: 126,
        think_end_token_id: 85,
    }
}

pub fn mini_vocab() -> VocabLayout {
    VocabLayout {
        vocab_size: 64,
        text_limit: 40,
        first_music_id: 44,
        last_music_id: 59,
        eos_token_id: 62,
        im_end_token_id: 63,
        think_end_token_id: 42,
    }
}

pub fn decode_i24_le(bytes: [u8; 3]) -> i32 {
    let raw = i32::from(bytes[0]) | (i32::from(bytes[1]) << 8) | (i32::from(bytes[2]) << 16);
    if (raw & 0x0080_0000) != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
    }
}

pub fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_sq = samples
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / (samples.len() as f64);
    mean_sq.sqrt()
}

pub fn l2_dist(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.is_finite() && y.is_finite() {
            let (xd, yd) = (f64::from(x), f64::from(y));
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

pub fn finite_cosine_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f32) {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    let mut max_d = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert_eq!(x.is_finite(), y.is_finite(), "mask mismatch: {x} vs {y}");
        if x.is_finite() {
            let d = (x - y).abs();
            if d > max_d {
                max_d = d;
            }
            let (xd, yd) = (f64::from(x), f64::from(y));
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-12), max_d)
}

pub fn forward_centered_stft(signal: &[f32], fft_size: usize, hop_size: usize) -> Vec<f32> {
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_size);
    let window: Vec<f32> = (0..fft_size)
        .map(|n| {
            let phase = 2.0 * std::f64::consts::PI * (n as f64) / (fft_size as f64);
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect();
    let pad = fft_size / 2;
    let n_frames = signal.len() / hop_size;
    let padded_len = fft_size + (n_frames - 1) * hop_size;
    let mut padded = vec![0.0f32; padded_len];
    let copy_len = signal.len().min(padded_len - pad);
    padded[pad..pad + copy_len].copy_from_slice(&signal[..copy_len]);

    let full_bins = fft_size / 2 + 1;
    let mut out = vec![0.0f32; n_frames * full_bins * 2];
    let mut frame_buf = vec![0.0f32; fft_size];
    let mut spec = vec![Complex32::new(0.0, 0.0); full_bins];
    let mut scratch = r2c.make_scratch_vec();

    for f in 0..n_frames {
        let start = f * hop_size;
        for ((dst, &s), &w) in frame_buf
            .iter_mut()
            .zip(&padded[start..start + fft_size])
            .zip(&window)
        {
            *dst = s * w;
        }
        r2c.process_with_scratch(&mut frame_buf, &mut spec, &mut scratch)
            .expect("r2c");
        let base = f * full_bins * 2;
        for (bin, c) in spec.iter().enumerate() {
            out[base + bin * 2] = c.re;
            out[base + bin * 2 + 1] = c.im;
        }
    }
    out
}

pub fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

pub fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

pub fn to_f16(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

pub fn bf16_bytes(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn f16_bytes(v: &[f16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn max_abs_bf16(got: &[bf16], expected: &[f64]) -> f64 {
    got.iter()
        .zip(expected.iter())
        .map(|(a, &b)| (f64::from(a.to_f32()) - b).abs())
        .fold(0.0f64, f64::max)
}

pub fn max_abs_f16(got: &[f16], expected: &[f64]) -> f64 {
    got.iter()
        .zip(expected.iter())
        .map(|(a, &b)| (f64::from(a.to_f32()) - b).abs())
        .fold(0.0f64, f64::max)
}

pub fn max_abs_f32(got: &[f32], expected: &[f64]) -> f64 {
    got.iter()
        .zip(expected.iter())
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0f64, f64::max)
}

pub fn assert_f16_close(got: &[f16], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

pub fn assert_bf16_close(got: &[bf16], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

pub fn write_safetensors<B: AsRef<[u8]>>(tensors: &[(&str, &str, &[usize], B)]) -> NamedTempFile {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes.as_ref());
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hb = serde_json::to_vec(&header).expect("ser safetensors header");
    let mut f = NamedTempFile::new().expect("tmp safetensors");
    f.write_all(&(hb.len() as u64).to_le_bytes()).expect("len");
    f.write_all(&hb).expect("hdr");
    f.write_all(&payload).expect("payload");
    f.flush().expect("flush");
    f
}

pub async fn wait_for_session_event<F>(
    handle: &MusicActorHandle,
    sid: &str,
    timeout: Duration,
    mut pred: F,
) where
    F: FnMut(&SessionEvent) -> bool,
{
    let (replayed, mut rx) = handle.subscribe(sid).expect("subscribe");
    if replayed.iter().any(&mut pred) {
        return;
    }
    loop {
        if let Ok(Ok(ev)) = tokio::time::timeout(timeout, rx.recv()).await
            && pred(&ev)
        {
            return;
        }
    }
}
