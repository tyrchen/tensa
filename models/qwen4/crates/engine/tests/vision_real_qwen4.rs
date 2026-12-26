//! Real-checkpoint multimodal vision verification for `Qwen4-35B-A3B-oQ4e-mtp` (`clade:DES-508`).
//!
//! Marked `#[ignore]` because it loads the 33 GiB local checkpoint; run serially via:
//! `cargo test -p qwen4-rs-engine --test vision_real_qwen4 -- --ignored --nocapture
//! --test-threads=1`
#![cfg(target_os = "macos")]
#![allow(clippy::disallowed_methods, clippy::expect_used)]

use std::{io::Cursor, path::PathBuf, time::Instant};

use image::{ImageFormat, Rgb, RgbImage};
use tensa_qwen4::{
    core::{
        DenseBits, ImageDetail, MultimodalChatMessage, MultimodalPart, ReasoningEffort,
        VisionLoadPolicy,
    },
    engine::{DefaultBackend, ModelLoadOptions, Qwen4Model, prepare_qwen4_image_bytes},
    tokenizer::{ImagePlaceholderSpec, Qwen4Tokenizer},
};

fn find_local_oq4e_checkpoint() -> Option<(PathBuf, PathBuf)> {
    let home = std::env::var("HOME").ok()?;
    let hub = PathBuf::from(home).join(".cache/huggingface/hub");
    let oq4e_snaps = hub.join("models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots");
    let text_snaps = hub.join("models--mlx-community--Qwen4-35B-A3B-4bit-text/snapshots");
    let model_dir = std::fs::read_dir(&oq4e_snaps)
        .ok()?
        .flatten()
        .find(|e| e.path().join("config.json").is_file())?
        .path();
    // Tokenizer assets may live in oQ4e dir or sibling text snapshot.
    let tok_dir = if model_dir.join("tokenizer.json").is_file() {
        model_dir.clone()
    } else {
        std::fs::read_dir(&text_snaps)
            .ok()?
            .flatten()
            .find(|e| e.path().join("tokenizer.json").is_file())?
            .path()
    };
    Some((model_dir, tok_dir))
}

fn make_red_blue_split_png(width: u32, height: u32) -> Vec<u8> {
    // Top half bright red, bottom half bright blue — unmistakable high-contrast visual signal.
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        let px = if y < height / 2 {
            Rgb([235, 25, 25])
        } else {
            Rgb([25, 45, 235])
        };
        for x in 0..width {
            img.put_pixel(x, y, px);
        }
    }
    let mut png = Vec::new();
    img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .expect("encode png");
    png
}

#[test]
#[ignore = "loads only 852 MiB vision_tower from local Qwen4-35B-A3B-oQ4e-mtp checkpoint"]
fn test_real_qwen4_vision_tower_only_fast() {
    use tensa_qwen4::engine::{Qwen4Config, Qwen4VisionTower};
    use tensa_qwen4_backend::{Backend, DeviceBuffer, Qwen4Kernels, SafetensorsRepo};

    let Some((model_dir, _)) = find_local_oq4e_checkpoint() else {
        eprintln!("skipping: local checkpoint not found");
        return;
    };
    let ctx = DefaultBackend::open().expect("open metal");
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
    let cfg = Qwen4Config::from_dir(&model_dir).expect("config");
    let vcfg = cfg.vision_config.as_ref().expect("vision_config");
    let repo = SafetensorsRepo::open(&model_dir).expect("open repo");

    let t0 = Instant::now();
    let tower = Qwen4VisionTower::load(&ctx, &repo, vcfg).expect("load vision tower");
    eprintln!(
        "[VisionOnly] loaded {:.2} MiB in {:.1} ms",
        tower.memory_bytes() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1e3
    );

    let png = make_red_blue_split_png(512, 512);
    let prep = prepare_qwen4_image_bytes(&png, vcfg, ImageDetail::Low, None).expect("prep");
    let t1 = Instant::now();
    let out_buf = tower
        .encode_images(&ctx, &pipes, std::slice::from_ref(&prep))
        .expect("encode 1");
    let ms1 = t1.elapsed().as_secs_f64() * 1e3;
    let t2 = Instant::now();
    let _ = tower
        .encode_images(&ctx, &pipes, std::slice::from_ref(&prep))
        .expect("encode 2");
    let ms2 = t2.elapsed().as_secs_f64() * 1e3;

    let mut out = vec![half::bf16::ZERO; out_buf.len_bytes() / 2];
    out_buf.read_into(&mut out).expect("read");
    let nan_cnt = out.iter().filter(|v| !v.to_f32().is_finite()).count();
    let rms = (out
        .iter()
        .map(|v| {
            let f = v.to_f32();
            f * f
        })
        .sum::<f32>()
        / (out.len() as f32))
        .sqrt();
    eprintln!(
        "[VisionOnly] 512x512(256tok): run1={ms1:.1}ms, run2={ms2:.1}ms, nan={nan_cnt}, \
         rms={rms:.4}, first5={:?}",
        out[..5].iter().map(|v| v.to_f32()).collect::<Vec<_>>()
    );
    assert_eq!(nan_cnt, 0, "vision embeddings must be 100% finite");
    assert!(rms > 0.05 && rms < 50.0, "unexpected rms={rms}");

    // High-resolution 1024x1024 (N=4096 patches -> 1024 visual tokens) benchmark
    let png_hi = make_red_blue_split_png(1024, 1024);
    let prep_hi =
        prepare_qwen4_image_bytes(&png_hi, vcfg, ImageDetail::High, None).expect("prep hi");
    let th1 = Instant::now();
    let out_hi = tower
        .encode_images(&ctx, &pipes, std::slice::from_ref(&prep_hi))
        .expect("encode hi 1");
    let hi_ms1 = th1.elapsed().as_secs_f64() * 1e3;
    let th2 = Instant::now();
    let _ = tower
        .encode_images(&ctx, &pipes, std::slice::from_ref(&prep_hi))
        .expect("encode hi 2");
    let hi_ms2 = th2.elapsed().as_secs_f64() * 1e3;
    let mut hi_vals = vec![half::bf16::ZERO; out_hi.len_bytes() / 2];
    out_hi.read_into(&mut hi_vals).expect("read hi");
    let hi_nan = hi_vals.iter().filter(|v| !v.to_f32().is_finite()).count();
    eprintln!(
        "[VisionOnly] 1024x1024({}tok): run1={hi_ms1:.1}ms, run2={hi_ms2:.1}ms, nan={hi_nan}",
        prep_hi.num_vision_tokens
    );
    assert_eq!(hi_nan, 0, "1024x1024 vision embeddings must be finite");
}

#[test]
#[ignore = "loads 33 GiB local Qwen4-35B-A3B-oQ4e-mtp checkpoint; run with --test-threads=1"]
fn test_real_qwen4_vision_e2e_lazy_load_and_color_recognition() {
    let Some((model_dir, tok_dir)) = find_local_oq4e_checkpoint() else {
        eprintln!("skipping: local Qwen4-35B-A3B-oQ4e-mtp checkpoint not found");
        return;
    };

    let opts = ModelLoadOptions {
        dense_bits: DenseBits::Bits6,
        include_mtp: true,
        ple_resident: false,
        vision_policy: VisionLoadPolicy::Lazy,
        ..ModelLoadOptions::default()
    };
    let model: Qwen4Model<DefaultBackend> =
        Qwen4Model::from_dir_with_load_options(&model_dir, &opts).expect("load qwen4");
    assert!(
        model.supports_vision(),
        "oQ4e-mtp checkpoint must detect embedded vision_tower"
    );
    assert_eq!(
        model.vision_memory_bytes(),
        0,
        "Lazy policy must hold 0 MiB vision GPU memory before first image"
    );

    let vcfg = model.vision_config().expect("vision_config").clone();
    let png = make_red_blue_split_png(512, 512);
    let prep =
        prepare_qwen4_image_bytes(&png, &vcfg, ImageDetail::Low, None).expect("prepare image");
    assert_eq!(prep.num_vision_tokens, 256);

    // 1. Standalone Vision Tower encode + lazy-load telemetry
    let t_vis = Instant::now();
    let vis_emb = model
        .encode_images_bf16_host(std::slice::from_ref(&prep))
        .expect("encode_images");
    let vis_ms = t_vis.elapsed().as_secs_f64() * 1e3;
    let vis_mib = (model.vision_memory_bytes() as f64) / (1024.0 * 1024.0);
    assert!(
        vis_mib > 800.0 && vis_mib < 900.0,
        "vision_mib={vis_mib:.2}"
    );
    assert_eq!(vis_emb.len(), prep.num_vision_tokens * 2048);
    assert!(
        vis_emb.iter().all(|v| v.to_f32().is_finite()),
        "vision embeddings contain NaN/Inf"
    );
    let rms = (vis_emb
        .iter()
        .map(|v| {
            let f = v.to_f32();
            f * f
        })
        .sum::<f32>()
        / (vis_emb.len() as f32))
        .sqrt();
    eprintln!(
        "[Vision Tower] lazy_loaded={vis_mib:.2} MiB, first_encode(512x512->256tok)={vis_ms:.1} \
         ms, embed_rms={rms:.4}"
    );
    assert!(
        rms > 0.05 && rms < 50.0,
        "unexpected vision embed rms={rms}"
    );

    // Warm 2nd encode timing (excludes lazy weight load)
    let t_warm = Instant::now();
    let _ = model
        .encode_images(std::slice::from_ref(&prep))
        .expect("warm encode");
    eprintln!(
        "[Vision Tower] warm_encode(512x512->256tok)={:.1} ms",
        t_warm.elapsed().as_secs_f64() * 1e3
    );

    // 2. Full Multimodal Chat Prompt + Greedy Visual Question Answering
    let tok = Qwen4Tokenizer::from_files(
        &tok_dir.join("tokenizer.json"),
        Some(&tok_dir.join("chat_template.jinja")),
    )
    .expect("load tokenizer");
    let msgs = vec![MultimodalChatMessage {
        role: "user".to_owned(),
        parts: vec![
            MultimodalPart::Image,
            MultimodalPart::Text {
                text: "What are the two main colors in the top half and bottom half of this \
                       image? Answer briefly in one sentence."
                    .to_owned(),
            },
        ],
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }];
    let specs = vec![ImagePlaceholderSpec {
        num_tokens: prep.num_vision_tokens,
        grid_t: prep.grid_t,
        grid_h: prep.grid_h,
        grid_w: prep.grid_w,
        digest: prep.digest,
    }];
    let encoded = tok
        .encode_multimodal_chat_with_checkpoints(
            &msgs,
            &[],
            ReasoningEffort::Off,
            true,
            model.config().image_token_id,
            &specs,
        )
        .expect("encode multimodal chat");

    let report = model
        .generate_with_images_greedy(
            &encoded.token_ids,
            &encoded.image_spans,
            std::slice::from_ref(&prep),
            64,
        )
        .expect("multimodal greedy generation");
    let answer = tok.decode(&report.token_ids, true).expect("decode answer");
    eprintln!(
        "[Qwen4 Multimodal E2E] prompt_toks={}, ttft={:.3}s, decode={:.1} tok/s\nAnswer: {answer}",
        report.prompt_tokens,
        report.ttft_secs,
        report.decode_tok_per_sec()
    );
    let lower = answer.to_ascii_lowercase();
    assert!(
        lower.contains("red") && lower.contains("blue"),
        "expected model to recognize both red (top) and blue (bottom), got: {answer}"
    );

    // 3. Warm 2nd multimodal turn on a different (green/yellow) image to measure true warm TTFT
    //    (excluding first-turn cold PLE page-in) and verify zero stale state across turns.
    let mut img2 = RgbImage::new(512, 512);
    for y in 0..512 {
        let px = if y < 256 {
            Rgb([30, 215, 45])
        } else {
            Rgb([245, 225, 25])
        };
        for x in 0..512 {
            img2.put_pixel(x, y, px);
        }
    }
    let mut png2 = Vec::new();
    img2.write_to(&mut Cursor::new(&mut png2), ImageFormat::Png)
        .expect("encode png2");
    let prep2 =
        prepare_qwen4_image_bytes(&png2, &vcfg, ImageDetail::Low, None).expect("prepare image 2");
    let specs2 = vec![ImagePlaceholderSpec {
        num_tokens: prep2.num_vision_tokens,
        grid_t: prep2.grid_t,
        grid_h: prep2.grid_h,
        grid_w: prep2.grid_w,
        digest: prep2.digest,
    }];
    let encoded2 = tok
        .encode_multimodal_chat_with_checkpoints(
            &msgs,
            &[],
            ReasoningEffort::Off,
            true,
            model.config().image_token_id,
            &specs2,
        )
        .expect("encode multimodal chat 2");
    let report2 = model
        .generate_with_images_greedy(
            &encoded2.token_ids,
            &encoded2.image_spans,
            std::slice::from_ref(&prep2),
            64,
        )
        .expect("warm multimodal greedy generation");
    let answer2 = tok
        .decode(&report2.token_ids, true)
        .expect("decode answer 2");
    eprintln!(
        "[Qwen4 Multimodal Warm Turn2] prompt_toks={}, ttft={:.3}s, decode={:.1} tok/s\nAnswer2: \
         {answer2}",
        report2.prompt_tokens,
        report2.ttft_secs,
        report2.decode_tok_per_sec()
    );
    let lower2 = answer2.to_ascii_lowercase();
    assert!(
        lower2.contains("green") && lower2.contains("yellow"),
        "expected model to recognize both green (top) and yellow (bottom), got: {answer2}"
    );
}
