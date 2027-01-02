//! Real-checkpoint hardware integration tests for Apple Silicon Metal 4 NAX.
//! Run explicitly with `--ignored --nocapture` once weights exist in
//! `~/.cache/ltfx/models/LTX-2.5`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
#![allow(clippy::unwrap_used, clippy::print_stdout, clippy::cast_precision_loss)]

use std::{sync::Arc, time::Instant};

use tensa_ltx::{
    core::{AudioLatentShape, GenerationConfig, VideoLatentShape},
    gemma::GemmaTextEncoder,
    metal_runtime::{MetalContext, MetalOps, VaeMetalOps},
    pipeline::{LtxPipeline, ModelRegistry, default_models_dir, mux_mp4},
    vae::{AudioVaeVocoder, ConvVideoDecoder, SpatialLatentUpsampler},
};

#[test]
#[ignore = "requires local 14.3 GiB Gemma 4 12B INT8-ConvRot checkpoint"]
fn real_gemma4_12b_encode() {
    let reg = ModelRegistry::new(default_models_dir());
    let paths = reg.paths();
    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = Arc::new(MetalOps::new(ctx.clone()).unwrap());

    let t0 = Instant::now();
    let gemma = GemmaTextEncoder::load(ctx.clone(), ops, &paths.gemma).unwrap();
    let load_s = t0.elapsed().as_secs_f32();
    let res_gib = gemma.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

    let t1 = Instant::now();
    let encoded = gemma
        .encode_prompt("A golden retriever running on a sunlit beach with crashing ocean waves.")
        .unwrap();
    let enc_s = t1.elapsed().as_secs_f32();

    println!(
        "Real Gemma 4 12B INT8-ConvRot: load={load_s:.2}s ({res_gib:.2} GiB), encode={enc_s:.2}s, \
         seq_len={}, v_dim={}, a_dim={}",
        encoded.seq_len, encoded.video_dim, encoded.audio_dim
    );
    assert_eq!(encoded.video_dim, 4096);
    assert_eq!(encoded.audio_dim, 2048);
    assert!(
        encoded
            .video_features
            .iter()
            .all(|v| v.to_f32().is_finite())
    );
    assert!(
        encoded
            .audio_features
            .iter()
            .all(|v| v.to_f32().is_finite())
    );
    assert!(
        encoded
            .video_features
            .iter()
            .any(|v| v.to_f32().abs() > 1e-3)
    );
}

#[test]
#[ignore = "requires local Video VAE, Audio VAE, and Spatial Upscaler checkpoints"]
fn real_vae_upscaler_and_videotoolbox_mux() {
    let reg = ModelRegistry::new(default_models_dir());
    let paths = reg.paths();
    let ctx = Arc::new(MetalContext::new().unwrap());
    let vae_ops = Arc::new(VaeMetalOps::new(ctx.clone()).unwrap());

    // 1. Real Spatial Upscaler x2 on small latent [128, 2, 4, 4] -> [128, 2, 8, 8]
    let t0 = Instant::now();
    let up = SpatialLatentUpsampler::load(ctx.clone(), vae_ops.clone(), &paths.spatial_upscaler)
        .unwrap();
    let s1 = VideoLatentShape {
        batch: 1,
        channels: 128,
        frames: 2,
        height: 4,
        width: 4,
    };
    let lat = vec![0.05_f32; s1.numel()];
    let (up_lat, s2) = up.upsample(&lat, s1).unwrap();
    println!(
        "Real SpatialUpscaler x2: {:.2}s, {:?} -> {:?}",
        t0.elapsed().as_secs_f32(),
        s1,
        s2
    );
    assert_eq!(s2.height, 8);
    assert_eq!(s2.width, 8);
    assert!(up_lat.iter().all(|v| v.is_finite()));
    drop(up);

    // 2. Real ConvVideoDecoder on [128, 2, 8, 8] -> [9 frames, 256x256] RGB24
    let ops = Arc::new(MetalOps::new(ctx.clone()).unwrap());
    let t1 = Instant::now();
    let vae = ConvVideoDecoder::load(ctx.clone(), ops, vae_ops.clone(), &paths.video_vae).unwrap();
    let frames = vae.decode(&up_lat, s2).unwrap();
    println!(
        "Real ConvVideoDecoder: {:.2}s, {} frames @ {}x{}",
        t1.elapsed().as_secs_f32(),
        frames.num_frames,
        frames.width,
        frames.height
    );
    assert_eq!(frames.num_frames, 9);
    assert_eq!(frames.height, 256);
    assert_eq!(frames.width, 256);
    drop(vae);

    // 3. Real AudioVaeVocoder on [128, 10] -> 48 kHz stereo PCM
    let t2 = Instant::now();
    let avae = AudioVaeVocoder::load(ctx.clone(), vae_ops, &paths.audio_vae).unwrap();
    let a_shape = AudioLatentShape {
        batch: 1,
        channels: 8,
        frames: 10,
        mel_bins: 16,
    };
    let a_lat = vec![0.02_f32; a_shape.num_tokens() * a_shape.dit_channels()];
    let audio = avae.decode(&a_lat, a_shape).unwrap();
    println!(
        "Real AudioVaeVocoder: {:.2}s, {} Hz, {} ch, {} samples",
        t2.elapsed().as_secs_f32(),
        audio.sample_rate,
        audio.channels,
        audio.interleaved_pcm.len()
    );
    assert_eq!(audio.sample_rate, 48_000);
    assert!(audio.interleaved_pcm.iter().all(|v| v.is_finite()));

    // 4. Real VideoToolbox MP4 muxing
    let dir = tempfile::tempdir().unwrap();
    let mp4 = dir.path().join("smoke_av.mp4");
    mux_mp4(&mp4, &frames, Some(&audio), 24.0).unwrap();
    assert!(std::fs::metadata(&mp4).unwrap().len() > 1000);
}

#[test]
#[ignore = "requires all 5 LTX-2.5 8-bit checkpoints (~39.7 GiB)"]
fn real_end_to_end_generate_mp4() {
    let reg = ModelRegistry::new(default_models_dir());
    let ctx = Arc::new(MetalContext::new().unwrap());
    let pipe = LtxPipeline::new(ctx, reg).unwrap();
    let cfg = GenerationConfig {
        seed: 42,
        stage1_height: 256,
        stage1_width: 384,
        num_frames: 17,
        frame_rate: 24.0,
        two_stage: false,
        enable_audio: true,
        ..GenerationConfig::default()
    };
    let out = tensa_ltx::pipeline::default_outputs_dir().join("e2e_verify_ltx25.mp4");
    let meta = pipe
        .generate(
            "A serene misty bamboo forest at sunrise with golden light rays and gentle wind \
             rustling leaves.",
            &cfg,
            &out,
            |ev| {
                println!(
                    "[{:>5.1}% | {:>5.1}s | GPU {:>5} MiB] {}",
                    ev.progress_pct, ev.elapsed_secs, ev.gpu_allocated_mib, ev.message
                )
            },
        )
        .unwrap();
    assert!(std::fs::metadata(&out).unwrap().len() > 10_000);
    println!("E2E MP4 verified: {:?}", meta);
}
