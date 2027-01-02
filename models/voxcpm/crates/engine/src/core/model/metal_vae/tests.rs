//! Unit tests for [`MetalAudioVae`] verifying transposed-conv kernel order and real-checkpoint
//! encode/decode/streaming parity.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use super::*;
use crate::core::{config::VoxCpmConfig, hub::resolve_model_files};

#[test]
fn test_should_verify_conv_transpose1d_kernel_order() {
    // Non-symmetric 1D kernel [1, 2, 3, 4], stride=2, x=[10, 20]
    // Unflipped MLX conv_transpose1d order:
    // y = [10*1, 10*2, 10*3 + 20*1, 10*4 + 20*2, 20*3, 20*4]
    //   = [10, 20, 50, 80, 60, 80]
    let expected = vec![10.0_f32, 20.0, 50.0, 80.0, 60.0, 80.0];

    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = AudioVaeOps::new(ctx.clone()).expect("ops");
    let x_buf = ctx.buffer_from_slice(&[10.0_f32, 20.0]).expect("x");
    let w_buf = ctx.buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0]).expect("w");
    let y_buf = ctx.alloc_buffer(6 * 4).expect("y");
    let batch = ctx.begin_batch().expect("batch");
    ops.conv_transpose1d_f32(
        &batch,
        x_buf.as_slice(),
        &w_buf,
        None,
        y_buf.as_slice(),
        2,
        6,
        0,
        1,
        1,
        4,
        2,
    )
    .expect("ct");
    batch.commit_and_wait().expect("commit");
    let met_vals = y_buf.read_vec::<f32>(0, 6).expect("read");
    assert_eq!(
        met_vals, expected,
        "conv_transpose1d order mismatch: metal={met_vals:?}, expected={expected:?}"
    );
}

#[test]
fn test_should_run_audio_vae_encode_decode_and_streaming_parity_on_real_checkpoint() {
    let resolved = match resolve_model_files("mlx-community/VoxCPM2-8bit") {
        Ok(r) => r,
        Err(_) => return, // Skip if model not cached locally
    };
    let cfg = VoxCpmConfig::from_file(&resolved.config_path).expect("config");

    let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
    let ops = Arc::new(AudioVaeOps::new(ctx.clone()).expect("vae ops"));
    let reader = SafetensorsReader::open_files(&resolved.weight_files).expect("reader");
    let metal_vae = MetalAudioVae::load(&reader, "audio_vae", &cfg.audio_vae_config, ops, None)
        .expect("metal vae");

    // 1. Encode: 0.4s synthetic 16 kHz speech-like signal (6400 samples = 10 frames)
    let n_samples = 6400usize;
    let audio_16k: Vec<f32> = (0..n_samples)
        .map(|i| {
            let t = (i as f32) / 16_000.0;
            0.3 * (std::f32::consts::TAU * 220.0 * t).sin()
                + 0.2 * (std::f32::consts::TAU * 660.0 * t).sin()
        })
        .collect();

    let (metal_lat_vec, t_frames) = metal_vae.encode(&audio_16k).expect("metal encode");
    assert_eq!(t_frames, 10);
    assert_eq!(metal_lat_vec.len(), 10 * metal_vae.latent_dim);
    assert!(
        metal_lat_vec.iter().all(|v| v.is_finite()),
        "encoded latents contain NaN/Inf"
    );
    let lat_rms = (metal_lat_vec
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        / (metal_lat_vec.len() as f64))
        .sqrt();
    assert!(lat_rms > 0.05, "encoded latents are silent: rms={lat_rms}");

    // 2. Decode (batch): decode latents -> 19,200 48 kHz samples
    let metal_wav = metal_vae
        .decode(&metal_lat_vec, t_frames)
        .expect("metal decode");
    assert_eq!(metal_wav.len(), t_frames * metal_vae.decode_chunk_size);
    assert!(
        metal_wav.iter().all(|v| v.is_finite() && v.abs() <= 1.001),
        "decoded waveform out of bounds or non-finite"
    );
    let wav_rms = (metal_wav.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
        / (metal_wav.len() as f64))
        .sqrt();
    assert!(wav_rms > 0.01, "decoded waveform is silent: rms={wav_rms}");

    // 3. Streaming vs Batch parity (split 10 frames into 4 + 4 + 2)
    let mut streamer = metal_vae.streaming_decoder();
    let d = metal_vae.latent_dim;
    let mut streamed = Vec::new();
    for (start, len) in [(0, 4), (4, 4), (8, 2)] {
        streamed.extend(
            streamer
                .decode_chunk(&metal_lat_vec[start * d..(start + len) * d], len)
                .expect("stream chunk"),
        );
    }
    assert_eq!(streamed.len(), metal_wav.len());
    let stream_max_err = streamed
        .iter()
        .zip(metal_wav.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        stream_max_err < 1e-4,
        "AudioVAE streaming vs batch mismatch: max_err={stream_max_err}"
    );
}
