//! Synthetic Video VAE, Spatial Upsampler, and Audio VAE + BigVGAN checkpoint builders.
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

use std::path::PathBuf;

use tempfile::TempDir;

use super::{ckpt::StWriter, f32_bytes};

#[derive(Clone, Debug)]
pub struct VideoDecoderSpec {
    pub causal: bool,
    pub patch_size: usize,
    pub latent_channels: usize,
    pub blocks: serde_json::Value,
    pub temporal_center_only: bool,
    pub spatial_center_only: bool,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

pub fn write_video_decoder_ckpt(dir: &TempDir, name: &str, spec: &VideoDecoderSpec) -> PathBuf {
    let cfg = serde_json::json!({
        "vae": {
            "patch_size": spec.patch_size,
            "causal_decoder": spec.causal,
            "latent_channels": spec.latent_channels,
            "decoder_blocks": spec.blocks
        }
    });
    let mut w = StWriter::new();
    w.set_metadata(serde_json::json!({"config": cfg.to_string()}));
    w.add_f32(
        "per_channel_statistics.mean-of-means",
        vec![spec.mean.len()],
        &spec.mean,
    );
    w.add_f32(
        "per_channel_statistics.std-of-means",
        vec![spec.std.len()],
        &spec.std,
    );

    let arr = spec.blocks.as_array().expect("decoder_blocks array");
    let temporal_tap = spec
        .temporal_center_only
        .then_some(if spec.causal { 2 } else { 1 });
    let sc = spec.spatial_center_only;
    let mut cur_c = 8usize;
    w.add_conv3d_bf16_mode(
        "decoder.conv_in",
        cur_c,
        spec.latent_channels,
        1,
        temporal_tap,
        sc,
    );
    for (idx, item) in arr.iter().rev().enumerate() {
        let btype = item[0].as_str().expect("btype");
        let up = format!("decoder.up_blocks.{idx}");
        if btype.starts_with("res") {
            let n = item[1]["num_layers"].as_u64().unwrap_or(1) as usize;
            for r in 0..n {
                w.add_conv3d_bf16_mode(
                    &format!("{up}.res_blocks.{r}.conv1"),
                    cur_c,
                    cur_c,
                    10 + r,
                    temporal_tap,
                    sc,
                );
                w.add_conv3d_bf16_mode(
                    &format!("{up}.res_blocks.{r}.conv2"),
                    cur_c,
                    cur_c,
                    20 + r,
                    temporal_tap,
                    sc,
                );
            }
        } else {
            let factor = match btype {
                "compress_space" => 4,
                "compress_time" => 2,
                _ => 8,
            };
            let next_c = 4usize;
            w.add_conv3d_bf16_mode(
                &format!("{up}.conv"),
                next_c * factor,
                cur_c,
                30 + idx,
                temporal_tap,
                sc,
            );
            cur_c = next_c;
        }
    }
    w.add_conv3d_bf16_mode(
        "decoder.conv_out",
        3 * spec.patch_size * spec.patch_size,
        cur_c,
        99,
        temporal_tap,
        sc,
    );
    let path = dir.path().join(name);
    w.finish(&path);
    path
}

pub fn write_video_encoder_ckpt(
    dir: &TempDir,
    name: &str,
    block_type: &str,
    with_shortcut: bool,
) -> PathBuf {
    let s2d_factor = if block_type == "compress_space_res" {
        4usize
    } else {
        8usize
    };
    let cfg = serde_json::json!({
        "vae": {
            "patch_size": 2,
            "latent_channels": 4,
            "encoder_blocks": [["res_x", {"num_layers": 1}], [block_type, {}]]
        }
    });
    let mut w = StWriter::new();
    w.set_metadata(serde_json::json!({"config": cfg.to_string()}));
    w.add_f32("per_channel_statistics.mean-of-means", vec![4], &[0.0; 4]);
    w.add_f32("per_channel_statistics.std-of-means", vec![4], &[1.0; 4]);
    w.add_conv3d_bf16("encoder.conv_in", 8, 12, 1);
    w.add_conv3d_bf16("encoder.down_blocks.0.res_blocks.0.conv1", 8, 8, 2);
    w.add_conv3d_bf16("encoder.down_blocks.0.res_blocks.0.conv2", 8, 8, 3);
    if with_shortcut {
        w.add_conv3d_bf16("encoder.down_blocks.0.res_blocks.0.conv_shortcut", 8, 8, 4);
    }
    w.add_conv3d_bf16("encoder.down_blocks.1.conv", 4, 8, 5);
    w.add_conv3d_bf16("encoder.conv_out", 8, 4 * s2d_factor, 6);
    let path = dir.path().join(name);
    w.finish(&path);
    path
}

pub fn write_unified_video_vae_ckpt(dir: &TempDir, name: &str) -> PathBuf {
    let cfg = serde_json::json!({
        "vae": {
            "patch_size": 2,
            "causal_decoder": true,
            "latent_channels": 8,
            "decoder_blocks": [["compress_all", {}]],
            "encoder_blocks": [["compress_all_res", {}]]
        }
    });
    let mut w = StWriter::new();
    w.set_metadata(serde_json::json!({"config": cfg.to_string()}));
    w.add_f32(
        "per_channel_statistics.mean-of-means",
        vec![8],
        &[0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.15, -0.15],
    );
    w.add_f32(
        "per_channel_statistics.std-of-means",
        vec![8],
        &[1.0, 0.8, 1.2, 0.9, 1.1, 0.7, 1.3, 0.95],
    );
    w.add_conv3d_bf16("decoder.conv_in", 8, 8, 1);
    w.add_conv3d_bf16("decoder.up_blocks.0.conv", 32, 8, 2);
    w.add_conv3d_bf16("decoder.conv_out", 12, 4, 3);
    w.add_conv3d_bf16("encoder.conv_in", 8, 12, 11);
    w.add_conv3d_bf16("encoder.down_blocks.0.conv", 4, 8, 12);
    w.add_conv3d_bf16("encoder.conv_out", 16, 32, 13);
    let path = dir.path().join(name);
    w.finish(&path);
    path
}

pub fn write_upsampler_ckpt(
    dir: &TempDir,
    name: &str,
    in_c: usize,
    mid_c: usize,
    symmetric: bool,
) -> PathBuf {
    let mut w = StWriter::new();
    w.add_conv3d_f32("initial_conv", mid_c, in_c, 1, symmetric);
    w.add_f32("initial_norm.weight", vec![mid_c], &vec![1.0; mid_c]);
    w.add_f32("initial_norm.bias", vec![mid_c], &vec![0.0; mid_c]);
    for prefix in ["res_blocks.0", "post_upsample_res_blocks.0"] {
        for (idx, seed) in [(1, 10), (2, 20)] {
            w.add_conv3d_f32(
                &format!("{prefix}.conv{idx}"),
                mid_c,
                mid_c,
                seed,
                symmetric,
            );
            w.add_f32(
                &format!("{prefix}.norm{idx}.weight"),
                vec![mid_c],
                &vec![1.0; mid_c],
            );
            w.add_f32(
                &format!("{prefix}.norm{idx}.bias"),
                vec![mid_c],
                &vec![0.0; mid_c],
            );
        }
    }
    let up_w = if symmetric {
        let mut buf = vec![0.0_f32; (4 * mid_c) * mid_c * 9];
        for co_base in 0..mid_c {
            for ci in 0..mid_c {
                for kh in 0usize..3 {
                    let dh = kh.abs_diff(1);
                    for kw in 0usize..3 {
                        let dw = kw.abs_diff(1);
                        let val =
                            (((co_base * 17 + ci * 7 + (dh + dw) * 5) as f32) * 0.21).sin() * 0.06;
                        for sub in 0..4 {
                            buf[(((co_base * 4 + sub) * mid_c + ci) * 3 + kh) * 3 + kw] = val;
                        }
                    }
                }
            }
        }
        buf
    } else {
        (0..(4 * mid_c) * mid_c * 9)
            .map(|i| ((i as f32) * 0.13).sin() * 0.05)
            .collect()
    };
    w.add_f32("upsampler.0.weight", vec![4 * mid_c, mid_c, 3, 3], &up_w);
    w.add_f32("upsampler.0.bias", vec![4 * mid_c], &vec![0.0; 4 * mid_c]);
    w.add_conv3d_f32("final_conv", in_c, mid_c, 30, symmetric);
    let path = dir.path().join(name);
    w.finish(&path);
    path
}

#[derive(Clone, Debug)]
pub struct AudioVaeCkptSpec<'a> {
    pub name: &'a str,
    pub in_channels: usize,
    pub voc_root: &'a str,
    pub zero_bias: bool,
    pub with_act_post: bool,
    pub with_shortcut: bool,
    pub positive_only: bool,
}

pub fn write_audio_vae_ckpt(dir: &TempDir, spec: &AudioVaeCkptSpec<'_>) -> PathBuf {
    let bias = if spec.zero_bias { 0.0 } else { 0.01 };
    let stats_len = spec.in_channels * 4;
    let pos = spec.positive_only;
    let mut w = StWriter::new();
    w.set_metadata(serde_json::json!({
        "config": serde_json::json!({"vocoder": {"upsample_rates": [2]}}).to_string()
    }));
    w.add_f32(
        "audio_vae.per_channel_statistics.mean-of-means",
        vec![stats_len],
        &vec![0.0; stats_len],
    );
    w.add_f32(
        "audio_vae.per_channel_statistics.std-of-means",
        vec![stats_len],
        &vec![1.0; stats_len],
    );
    w.add_conv2d_f32(
        "audio_vae.decoder.conv_in",
        4,
        spec.in_channels,
        3,
        3,
        1,
        bias,
        pos,
    );
    for blk in [
        "audio_vae.decoder.mid.block_1",
        "audio_vae.decoder.mid.block_2",
    ] {
        w.add_conv2d_f32(&format!("{blk}.conv1"), 4, 4, 3, 3, 10, bias, pos);
        w.add_conv2d_f32(&format!("{blk}.conv2"), 4, 4, 3, 3, 11, bias, pos);
    }
    let up_c = if spec.with_shortcut { 6 } else { 4 };
    w.add_conv2d_f32(
        "audio_vae.decoder.up.0.block.0.conv1",
        up_c,
        4,
        3,
        3,
        12,
        bias,
        pos,
    );
    w.add_conv2d_f32(
        "audio_vae.decoder.up.0.block.0.conv2",
        up_c,
        up_c,
        3,
        3,
        13,
        bias,
        pos,
    );
    if spec.with_shortcut {
        w.add_conv2d_f32(
            "audio_vae.decoder.up.0.block.0.nin_shortcut",
            up_c,
            4,
            1,
            1,
            14,
            bias,
            pos,
        );
    }
    w.add_conv2d_f32(
        "audio_vae.decoder.up.0.upsample.conv",
        up_c,
        up_c,
        3,
        3,
        15,
        bias,
        pos,
    );
    w.add_conv2d_f32("audio_vae.decoder.conv_out", 2, up_c, 3, 3, 20, bias, pos);

    let mk_w = |n: usize, freq: f32, scale: f32, off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = (((i + off) as f32) * freq).sin();
                if pos {
                    (v.abs() + 0.2) * (scale * 0.5)
                } else {
                    v * scale
                }
            })
            .collect()
    };
    let vr = spec.voc_root;
    w.add_f32(
        &format!("{vr}.conv_pre.weight"),
        vec![4, 16, 3],
        &mk_w(4 * 16 * 3, 0.13, 0.09, 0),
    );
    w.add_f32(&format!("{vr}.conv_pre.bias"), vec![4], &[bias; 4]);
    w.add_f32(
        &format!("{vr}.ups.0.weight"),
        vec![4, 4, 4],
        &mk_w(4 * 4 * 4, 0.21, 0.12, 1),
    );
    w.add_f32(&format!("{vr}.ups.0.bias"), vec![4], &[bias; 4]);

    let (alpha_v, beta_v) = if pos { (0.1_f32, 0.5_f32) } else { (0.2, 0.2) };
    for k in 0..3 {
        let cw = mk_w(4 * 4 * 3, 0.17, 0.08, k);
        w.add_f32(
            &format!("{vr}.resblocks.0.convs1.{k}.weight"),
            vec![4, 4, 3],
            &cw,
        );
        w.add_f32(
            &format!("{vr}.resblocks.0.convs2.{k}.weight"),
            vec![4, 4, 3],
            &cw,
        );
        for act in ["acts1", "acts2"] {
            w.add_f32(
                &format!("{vr}.resblocks.0.{act}.{k}.act.alpha"),
                vec![4],
                &[alpha_v; 4],
            );
            w.add_f32(
                &format!("{vr}.resblocks.0.{act}.{k}.act.beta"),
                vec![4],
                &[beta_v; 4],
            );
        }
    }
    if spec.with_act_post {
        w.add_f32(&format!("{vr}.act_post.act.alpha"), vec![4], &[alpha_v; 4]);
        w.add_f32(&format!("{vr}.act_post.act.beta"), vec![4], &[beta_v; 4]);
    }
    w.add(
        &format!("{vr}.conv_post.weight"),
        "F32",
        vec![2, 4, 3],
        f32_bytes(&mk_w(2 * 4 * 3, 0.19, 0.15, 3)),
    );
    w.add_f32(&format!("{vr}.conv_post.bias"), vec![2], &[bias; 2]);

    let path = dir.path().join(spec.name);
    w.finish(&path);
    path
}
