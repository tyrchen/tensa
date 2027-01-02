//! Synthetic Wan 2.1 Causal 3D VAE checkpoint builder, RGB frame helpers, and NCTHW utilities.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use tensa_wan::core::{RgbFrame, WanVaeConfig, WanVaeVersion};

use super::ckpt::{OwnedTensor, bf16_t, det_ones, det_vec, write_st_map};

pub fn add_conv(
    map: &mut BTreeMap<String, OwnedTensor>,
    prefix: &str,
    shape: Vec<usize>,
    seed: u64,
    weight_scale: f32,
) {
    let total: usize = shape.iter().product();
    let c_out = shape[0];
    map.insert(
        format!("{prefix}.weight"),
        bf16_t(shape, &det_vec(seed, total, weight_scale)),
    );
    map.insert(
        format!("{prefix}.bias"),
        bf16_t(vec![c_out], &det_vec(seed + 1, c_out, 0.01)),
    );
}

pub fn add_res_block(
    map: &mut BTreeMap<String, OwnedTensor>,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    seed: u64,
    weight_scale: f32,
) {
    map.insert(
        format!("{prefix}.residual.0.gamma"),
        bf16_t(vec![c_in], &det_ones(seed, c_in, 0.05)),
    );
    add_conv(
        map,
        &format!("{prefix}.residual.2"),
        vec![c_out, c_in, 3, 3, 3],
        seed + 2,
        weight_scale,
    );
    map.insert(
        format!("{prefix}.residual.3.gamma"),
        bf16_t(vec![c_out], &det_ones(seed + 1, c_out, 0.05)),
    );
    add_conv(
        map,
        &format!("{prefix}.residual.6"),
        vec![c_out, c_out, 3, 3, 3],
        seed + 4,
        weight_scale,
    );
    if c_in != c_out {
        add_conv(
            map,
            &format!("{prefix}.shortcut"),
            vec![c_out, c_in, 1, 1, 1],
            seed + 6,
            weight_scale,
        );
    }
}

pub fn add_attn_block(
    map: &mut BTreeMap<String, OwnedTensor>,
    prefix: &str,
    c: usize,
    seed: u64,
    weight_scale: f32,
) {
    map.insert(
        format!("{prefix}.norm.gamma"),
        bf16_t(vec![c], &det_ones(seed, c, 0.05)),
    );
    add_conv(
        map,
        &format!("{prefix}.to_qkv"),
        vec![3 * c, c, 1, 1],
        seed + 2,
        weight_scale,
    );
    add_conv(
        map,
        &format!("{prefix}.proj"),
        vec![c, c, 1, 1],
        seed + 4,
        weight_scale,
    );
}

/// Writes a complete tiny Wan 2.1 Causal 3D VAE (`c_lo=4, c_hi=8, z_dim=4`) safetensors file.
pub fn write_tiny_wan21_vae(
    path: &Path,
    init_seed: u64,
    weight_scale: f32,
    latents_mean: Vec<f32>,
) -> Result<WanVaeConfig, Box<dyn std::error::Error>> {
    let (c_lo, c_hi, z_dim) = (4usize, 8usize, 4usize);
    let cfg = WanVaeConfig {
        version: WanVaeVersion::Wan21,
        z_dim,
        base_dim: c_lo,
        decoder_base_dim: c_lo,
        dim_mult: [1, 2, 2, 2],
        num_res_blocks: 2,
        spatial_scale: 8,
        temporal_scale: 4,
        patch_size: 1,
        latents_mean,
        latents_std: vec![1.5, 2.0, 1.25, 1.75],
    };

    let mut t = BTreeMap::new();
    let mut seed = init_seed;
    let mut ns = || {
        seed += 10;
        seed
    };

    add_conv(
        &mut t,
        "conv1",
        vec![2 * z_dim, 2 * z_dim, 1, 1, 1],
        ns(),
        weight_scale,
    );
    add_conv(
        &mut t,
        "conv2",
        vec![z_dim, z_dim, 1, 1, 1],
        ns(),
        weight_scale,
    );

    // Encoder
    add_conv(
        &mut t,
        "encoder.conv1",
        vec![c_lo, 3, 3, 3, 3],
        ns(),
        weight_scale,
    );
    add_res_block(
        &mut t,
        "encoder.downsamples.0",
        c_lo,
        c_lo,
        ns(),
        weight_scale,
    );
    add_res_block(
        &mut t,
        "encoder.downsamples.1",
        c_lo,
        c_lo,
        ns(),
        weight_scale,
    );
    add_conv(
        &mut t,
        "encoder.downsamples.2.resample.1",
        vec![c_lo, c_lo, 3, 3],
        ns(),
        weight_scale,
    );
    add_res_block(
        &mut t,
        "encoder.downsamples.3",
        c_lo,
        c_hi,
        ns(),
        weight_scale,
    );
    add_res_block(
        &mut t,
        "encoder.downsamples.4",
        c_hi,
        c_hi,
        ns(),
        weight_scale,
    );
    for idx in [5usize, 8] {
        add_conv(
            &mut t,
            &format!("encoder.downsamples.{idx}.resample.1"),
            vec![c_hi, c_hi, 3, 3],
            ns(),
            weight_scale,
        );
        add_conv(
            &mut t,
            &format!("encoder.downsamples.{idx}.time_conv"),
            vec![c_hi, c_hi, 3, 1, 1],
            ns(),
            weight_scale,
        );
        add_res_block(
            &mut t,
            &format!("encoder.downsamples.{}", idx + 1),
            c_hi,
            c_hi,
            ns(),
            weight_scale,
        );
        add_res_block(
            &mut t,
            &format!("encoder.downsamples.{}", idx + 2),
            c_hi,
            c_hi,
            ns(),
            weight_scale,
        );
    }
    add_res_block(&mut t, "encoder.middle.0", c_hi, c_hi, ns(), weight_scale);
    add_attn_block(&mut t, "encoder.middle.1", c_hi, ns(), weight_scale);
    add_res_block(&mut t, "encoder.middle.2", c_hi, c_hi, ns(), weight_scale);
    t.insert(
        "encoder.head.0.gamma".to_owned(),
        bf16_t(vec![c_hi], &vec![1.0; c_hi]),
    );
    add_conv(
        &mut t,
        "encoder.head.2",
        vec![2 * z_dim, c_hi, 3, 3, 3],
        ns(),
        weight_scale,
    );

    // Decoder
    add_conv(
        &mut t,
        "decoder.conv1",
        vec![c_hi, z_dim, 3, 3, 3],
        ns(),
        weight_scale,
    );
    add_res_block(&mut t, "decoder.middle.0", c_hi, c_hi, ns(), weight_scale);
    add_attn_block(&mut t, "decoder.middle.1", c_hi, ns(), weight_scale);
    add_res_block(&mut t, "decoder.middle.2", c_hi, c_hi, ns(), weight_scale);
    for stage in [0usize, 4] {
        for off in 0..3 {
            add_res_block(
                &mut t,
                &format!("decoder.upsamples.{}", stage + off),
                c_hi,
                c_hi,
                ns(),
                weight_scale,
            );
        }
        add_conv(
            &mut t,
            &format!("decoder.upsamples.{}.resample.1", stage + 3),
            vec![c_hi, c_hi, 3, 3],
            ns(),
            weight_scale,
        );
        add_conv(
            &mut t,
            &format!("decoder.upsamples.{}.time_conv", stage + 3),
            vec![2 * c_hi, c_hi, 3, 1, 1],
            ns(),
            weight_scale,
        );
    }
    add_res_block(
        &mut t,
        "decoder.upsamples.8",
        c_hi,
        c_lo,
        ns(),
        weight_scale,
    );
    add_res_block(
        &mut t,
        "decoder.upsamples.9",
        c_lo,
        c_lo,
        ns(),
        weight_scale,
    );
    add_res_block(
        &mut t,
        "decoder.upsamples.10",
        c_lo,
        c_lo,
        ns(),
        weight_scale,
    );
    add_conv(
        &mut t,
        "decoder.upsamples.11.resample.1",
        vec![c_lo, c_lo, 3, 3],
        ns(),
        weight_scale,
    );
    for idx in 12..=14 {
        add_res_block(
            &mut t,
            &format!("decoder.upsamples.{idx}"),
            c_lo,
            c_lo,
            ns(),
            weight_scale,
        );
    }
    t.insert(
        "decoder.head.0.gamma".to_owned(),
        bf16_t(vec![c_lo], &vec![1.0; c_lo]),
    );
    add_conv(
        &mut t,
        "decoder.head.2",
        vec![3, c_lo, 3, 3, 3],
        ns(),
        weight_scale,
    );

    write_st_map(path, &t)?;
    Ok(cfg)
}

pub fn synthetic_frames(
    num_frames: usize,
    w: usize,
    h: usize,
    seed: u8,
) -> Result<Vec<RgbFrame>, Box<dyn std::error::Error>> {
    let mut out = Vec::with_capacity(num_frames);
    for f in 0..num_frames {
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let r = seed.wrapping_add((f * 31 + x * 7) as u8);
                let g = seed.wrapping_add((f * 17 + y * 11) as u8);
                let b = seed.wrapping_add((f * 13 + x * 5 + y * 3) as u8);
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
        out.push(RgbFrame::new(w, h, rgb)?);
    }
    Ok(out)
}

pub fn extract_ncthw_t_prefix(
    src: &[f32],
    c: usize,
    t_full: usize,
    t_sub: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let mut sub = Vec::with_capacity(c * t_sub * h * w);
    for ci in 0..c {
        for ti in 0..t_sub {
            for hi in 0..h {
                for wi in 0..w {
                    sub.push(src[((ci * t_full + ti) * h + hi) * w + wi]);
                }
            }
        }
    }
    sub
}

pub fn perturb_ncthw_t(
    buf: &mut [f32],
    c: usize,
    t_len: usize,
    ti: usize,
    h: usize,
    w: usize,
    f: impl Fn(f32) -> f32,
) {
    for ci in 0..c {
        for hi in 0..h {
            for wi in 0..w {
                let idx = ((ci * t_len + ti) * h + hi) * w + wi;
                buf[idx] = f(buf[idx]);
            }
        }
    }
}
