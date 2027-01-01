//! Unit and GPU-vs-FP32-reference parity tests for [`super::AutoencoderKlDecoder`].
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

use std::{collections::BTreeMap, path::Path};

use safetensors::{Dtype, serialize, tensor::TensorView};

use super::*;

type TensorMap = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn put_tensor(
    map: &mut TensorMap,
    seed: &mut u64,
    name: String,
    shape: Vec<usize>,
    scale: f32,
    bias_one: bool,
) {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
            let d = (u * 2.0 - 1.0) * scale;
            if bias_one { 1.0 + d } else { d }
        })
        .collect();
    map.insert(name, (shape, vals));
}

fn put_resnet(map: &mut TensorMap, seed: &mut u64, p: &str, ic: usize, oc: usize) {
    put_tensor(map, seed, format!("{p}.norm1.weight"), vec![ic], 0.05, true);
    put_tensor(map, seed, format!("{p}.norm1.bias"), vec![ic], 0.02, false);
    put_tensor(
        map,
        seed,
        format!("{p}.conv1.weight"),
        vec![oc, ic, 3, 3],
        0.06,
        false,
    );
    put_tensor(map, seed, format!("{p}.conv1.bias"), vec![oc], 0.02, false);
    put_tensor(map, seed, format!("{p}.norm2.weight"), vec![oc], 0.05, true);
    put_tensor(map, seed, format!("{p}.norm2.bias"), vec![oc], 0.02, false);
    put_tensor(
        map,
        seed,
        format!("{p}.conv2.weight"),
        vec![oc, oc, 3, 3],
        0.06,
        false,
    );
    put_tensor(map, seed, format!("{p}.conv2.bias"), vec![oc], 0.02, false);
    if ic != oc {
        put_tensor(
            map,
            seed,
            format!("{p}.conv_shortcut.weight"),
            vec![oc, ic, 1, 1],
            0.08,
            false,
        );
        put_tensor(
            map,
            seed,
            format!("{p}.conv_shortcut.bias"),
            vec![oc],
            0.02,
            false,
        );
    }
}

fn synth_tiny_vae(dir: &Path, cfg: &AutoencoderKlConfig) -> TensorMap {
    let mut seed = 0x517C_C1B7_u64;
    let mut t = TensorMap::new();
    let c_top = *cfg.block_out_channels.last().unwrap();
    let c_bot = cfg.block_out_channels[0];
    put_tensor(
        &mut t,
        &mut seed,
        "decoder.conv_in.weight".into(),
        vec![c_top, cfg.latent_channels, 3, 3],
        0.08,
        false,
    );
    put_tensor(
        &mut t,
        &mut seed,
        "decoder.conv_in.bias".into(),
        vec![c_top],
        0.02,
        false,
    );
    put_resnet(
        &mut t,
        &mut seed,
        "decoder.mid_block.resnets.0",
        c_top,
        c_top,
    );
    let ap = "decoder.mid_block.attentions.0";
    put_tensor(
        &mut t,
        &mut seed,
        format!("{ap}.group_norm.weight"),
        vec![c_top],
        0.05,
        true,
    );
    put_tensor(
        &mut t,
        &mut seed,
        format!("{ap}.group_norm.bias"),
        vec![c_top],
        0.02,
        false,
    );
    for k in ["to_q", "to_k", "to_v", "to_out.0"] {
        put_tensor(
            &mut t,
            &mut seed,
            format!("{ap}.{k}.weight"),
            vec![c_top, c_top],
            0.08,
            false,
        );
        put_tensor(
            &mut t,
            &mut seed,
            format!("{ap}.{k}.bias"),
            vec![c_top],
            0.02,
            false,
        );
    }
    put_resnet(
        &mut t,
        &mut seed,
        "decoder.mid_block.resnets.1",
        c_top,
        c_top,
    );

    let mut prev = c_top;
    let nb = cfg.block_out_channels.len();
    for (i, &oc) in cfg.block_out_channels.iter().rev().enumerate() {
        for r in 0..=cfg.layers_per_block {
            put_resnet(
                &mut t,
                &mut seed,
                &format!("decoder.up_blocks.{i}.resnets.{r}"),
                prev,
                oc,
            );
            prev = oc;
        }
        if i + 1 < nb {
            let up = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
            put_tensor(
                &mut t,
                &mut seed,
                format!("{up}.weight"),
                vec![oc, oc, 3, 3],
                0.06,
                false,
            );
            put_tensor(
                &mut t,
                &mut seed,
                format!("{up}.bias"),
                vec![oc],
                0.02,
                false,
            );
        }
    }
    put_tensor(
        &mut t,
        &mut seed,
        "decoder.conv_norm_out.weight".into(),
        vec![c_bot],
        0.05,
        true,
    );
    put_tensor(
        &mut t,
        &mut seed,
        "decoder.conv_norm_out.bias".into(),
        vec![c_bot],
        0.02,
        false,
    );
    put_tensor(
        &mut t,
        &mut seed,
        "decoder.conv_out.weight".into(),
        vec![cfg.out_channels, c_bot, 3, 3],
        0.08,
        false,
    );
    put_tensor(
        &mut t,
        &mut seed,
        "decoder.conv_out.bias".into(),
        vec![cfg.out_channels],
        0.02,
        false,
    );

    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(cfg).unwrap(),
    )
    .unwrap();
    let raw: BTreeMap<String, (Vec<usize>, Vec<u8>)> = t
        .iter()
        .map(|(k, (s, v))| {
            (
                k.clone(),
                (s.clone(), v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            )
        })
        .collect();
    let views: Vec<(String, TensorView<'_>)> = raw
        .iter()
        .map(|(k, (s, b))| {
            (
                k.clone(),
                TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
            )
        })
        .collect();
    std::fs::write(
        dir.join("diffusion_pytorch_model.safetensors"),
        serialize(views, None).unwrap(),
    )
    .unwrap();
    t
}

fn ref_gn(x: &[f32], c: usize, hw: usize, g: usize, w: &[f32], b: &[f32], silu: bool) -> Vec<f32> {
    let gs = c / g;
    let mut out = vec![0.0_f32; c * hw];
    for gi in 0..g {
        let (c0, n) = (gi * gs, (gs * hw) as f64);
        let mean = ((c0..c0 + gs)
            .flat_map(|ch| (0..hw).map(move |i| f64::from(x[ch * hw + i])))
            .sum::<f64>()
            / n) as f32;
        let var = ((c0..c0 + gs)
            .flat_map(|ch| (0..hw).map(move |i| f64::from(x[ch * hw + i] - mean).powi(2)))
            .sum::<f64>()
            / n) as f32;
        let inv = (var + VAE_GROUP_NORM_EPS).sqrt().recip();
        for ch in c0..c0 + gs {
            for i in 0..hw {
                let mut v = (x[ch * hw + i] - mean) * inv * w[ch] + b[ch];
                if silu {
                    v /= 1.0 + (-v).exp();
                }
                out[ch * hw + i] = v;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_conv(
    x: &[f32],
    wm: &[f32],
    bm: &[f32],
    ci: usize,
    co: usize,
    h: usize,
    w: usize,
    k: usize,
    pad: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; co * h * w];
    for oc in 0..co {
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = bm[oc];
                for ic in 0..ci {
                    for ky in 0..k {
                        let iy = (oy + ky) as isize - pad as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..k {
                            let ix = (ox + kx) as isize - pad as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            acc = x[(ic * h + iy as usize) * w + ix as usize]
                                .mul_add(wm[((oc * ci + ic) * k + ky) * k + kx], acc);
                        }
                    }
                }
                out[(oc * h + oy) * w + ox] = acc;
            }
        }
    }
    out
}

fn ref_decode(
    latent: &[f32],
    lh: usize,
    lw: usize,
    cfg: &AutoencoderKlConfig,
    t: &TensorMap,
) -> Vec<f32> {
    let z: Vec<f32> = latent
        .iter()
        .map(|&v| v / cfg.scaling_factor + cfg.shift_factor)
        .collect();
    let c_top = *cfg.block_out_channels.last().unwrap();
    let (mut h, mut w) = (lh, lw);
    let mut x = ref_conv(
        &z,
        &t["decoder.conv_in.weight"].1,
        &t["decoder.conv_in.bias"].1,
        cfg.latent_channels,
        c_top,
        h,
        w,
        3,
        1,
    );
    let run_res = |inp: &[f32], p: &str, ic: usize, oc: usize, ch_h: usize, ch_w: usize| {
        let n1 = ref_gn(
            inp,
            ic,
            ch_h * ch_w,
            cfg.norm_num_groups,
            &t[&format!("{p}.norm1.weight")].1,
            &t[&format!("{p}.norm1.bias")].1,
            true,
        );
        let c1 = ref_conv(
            &n1,
            &t[&format!("{p}.conv1.weight")].1,
            &t[&format!("{p}.conv1.bias")].1,
            ic,
            oc,
            ch_h,
            ch_w,
            3,
            1,
        );
        let n2 = ref_gn(
            &c1,
            oc,
            ch_h * ch_w,
            cfg.norm_num_groups,
            &t[&format!("{p}.norm2.weight")].1,
            &t[&format!("{p}.norm2.bias")].1,
            true,
        );
        let c2 = ref_conv(
            &n2,
            &t[&format!("{p}.conv2.weight")].1,
            &t[&format!("{p}.conv2.bias")].1,
            oc,
            oc,
            ch_h,
            ch_w,
            3,
            1,
        );
        let skip = if ic != oc {
            ref_conv(
                inp,
                &t[&format!("{p}.conv_shortcut.weight")].1,
                &t[&format!("{p}.conv_shortcut.bias")].1,
                ic,
                oc,
                ch_h,
                ch_w,
                1,
                0,
            )
        } else {
            inp.to_vec()
        };
        skip.iter().zip(&c2).map(|(a, b)| a + b).collect::<Vec<_>>()
    };
    x = run_res(&x, "decoder.mid_block.resnets.0", c_top, c_top, h, w);
    {
        let (hw, c, p) = (h * w, c_top, "decoder.mid_block.attentions.0");
        let gn = ref_gn(
            &x,
            c,
            hw,
            cfg.norm_num_groups,
            &t[&format!("{p}.group_norm.weight")].1,
            &t[&format!("{p}.group_norm.bias")].1,
            false,
        );
        let mut nhwc = vec![0.0_f32; hw * c];
        for ch in 0..c {
            for pos in 0..hw {
                nhwc[pos * c + ch] = gn[ch * hw + pos];
            }
        }
        let lin = |k: &str, inp: &[f32]| -> Vec<f32> {
            let (wm, bm) = (
                &t[&format!("{p}.{k}.weight")].1,
                &t[&format!("{p}.{k}.bias")].1,
            );
            (0..hw)
                .flat_map(|pos| {
                    (0..c).map(move |oc| {
                        (0..c).fold(bm[oc], |a, ic| {
                            inp[pos * c + ic].mul_add(wm[oc * c + ic], a)
                        })
                    })
                })
                .collect()
        };
        let (q, k, v) = (lin("to_q", &nhwc), lin("to_k", &nhwc), lin("to_v", &nhwc));
        let sc = (c as f32).sqrt().recip();
        let mut att = vec![0.0_f32; hw * c];
        for qi in 0..hw {
            let mut scores: Vec<f32> = (0..hw)
                .map(|ki| (0..c).fold(0.0_f32, |a, d| q[qi * c + d].mul_add(k[ki * c + d], a)) * sc)
                .collect();
            let ms = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let den: f32 = scores
                .iter_mut()
                .map(|s| {
                    *s = (*s - ms).exp();
                    *s
                })
                .sum();
            for ki in 0..hw {
                let pw = scores[ki] / den;
                for d in 0..c {
                    att[qi * c + d] = pw.mul_add(v[ki * c + d], att[qi * c + d]);
                }
            }
        }
        let o = lin("to_out.0", &att);
        for ch in 0..c {
            for pos in 0..hw {
                x[ch * hw + pos] += o[pos * c + ch];
            }
        }
    }
    x = run_res(&x, "decoder.mid_block.resnets.1", c_top, c_top, h, w);

    let mut prev = c_top;
    let nb = cfg.block_out_channels.len();
    for (i, &oc) in cfg.block_out_channels.iter().rev().enumerate() {
        for r in 0..=cfg.layers_per_block {
            x = run_res(
                &x,
                &format!("decoder.up_blocks.{i}.resnets.{r}"),
                prev,
                oc,
                h,
                w,
            );
            prev = oc;
        }
        if i + 1 < nb {
            let (h2, w2) = (h * 2, w * 2);
            let mut up = vec![0.0_f32; oc * h2 * w2];
            for ch in 0..oc {
                for y in 0..h2 {
                    for xp in 0..w2 {
                        up[(ch * h2 + y) * w2 + xp] = x[(ch * h + y / 2) * w + xp / 2];
                    }
                }
            }
            (h, w) = (h2, w2);
            let p = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
            x = ref_conv(
                &up,
                &t[&format!("{p}.weight")].1,
                &t[&format!("{p}.bias")].1,
                oc,
                oc,
                h,
                w,
                3,
                1,
            );
        }
    }
    let c_bot = cfg.block_out_channels[0];
    let xn = ref_gn(
        &x,
        c_bot,
        h * w,
        cfg.norm_num_groups,
        &t["decoder.conv_norm_out.weight"].1,
        &t["decoder.conv_norm_out.bias"].1,
        true,
    );
    ref_conv(
        &xn,
        &t["decoder.conv_out.weight"].1,
        &t["decoder.conv_out.bias"].1,
        c_bot,
        cfg.out_channels,
        h,
        w,
        3,
        1,
    )
}

#[test]
fn config_parses_diffusers_json_and_null_shift_factor() {
    let cfg = AutoencoderKlConfig::from_json_str(
        r#"{"block_out_channels":[128,256,512,512],"latent_channels":16,"layers_per_block":2,"norm_num_groups":32,"out_channels":3,"scaling_factor":0.3611,"shift_factor":0.1159}"#,
    )
    .unwrap();
    assert_eq!((cfg.latent_channels, cfg.spatial_scale_factor()), (16, 8));
    assert!((cfg.shift_factor - 0.1159).abs() < 1e-6);

    let sdxl = AutoencoderKlConfig::from_json_str(
        r#"{"block_out_channels":[128,256,512,512],"latent_channels":4,"layers_per_block":2,"norm_num_groups":32,"scaling_factor":0.13025,"shift_factor":null}"#,
    )
    .unwrap();
    assert_eq!((sdxl.latent_channels, sdxl.shift_factor), (4, 0.0));
}

#[cfg(any(feature = "cuda", target_os = "macos"))]
fn verify_gpu_parity<B: VisionBackend>(dev: Arc<B>) {
    let cfg = AutoencoderKlConfig {
        latent_channels: 16,
        out_channels: 3,
        block_out_channels: vec![8, 8, 16, 16],
        layers_per_block: 2,
        norm_num_groups: 4,
        scaling_factor: DEFAULT_VAE_SCALING_FACTOR,
        shift_factor: DEFAULT_VAE_SHIFT_FACTOR,
        mid_block_add_attention: true,
        use_post_quant_conv: false,
    };
    let dir = tempfile::tempdir().unwrap();
    let tensors = synth_tiny_vae(dir.path(), &cfg);
    let dec = AutoencoderKlDecoder::load_from_dir(dev, dir.path()).expect("load vae");

    let latent: Vec<f32> = (0..16 * 4 * 4)
        .map(|i| ((i as f32) * 0.13).sin() * 0.5)
        .collect();
    let gpu_out = dec
        .decode_latent_to_nchw_f32(&latent, 4, 4)
        .expect("gpu decode");
    let ref_out = ref_decode(&latent, 4, 4, &cfg, &tensors);
    assert_eq!(gpu_out.len(), 3 * 32 * 32);
    let max_err = gpu_out
        .iter()
        .zip(&ref_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    // CUDA SM80+ Tensor Core Conv2d uses TF32 (10-bit mantissa) across 16+ ResNet/Attn layers;
    // Metal runs full 23-bit FP32.
    let max_tol = if cfg!(feature = "cuda") { 5e-3 } else { 1e-3 };
    assert!(
        max_err < max_tol,
        "GPU vs FP32 ref max_err={max_err} (tol={max_tol})"
    );

    let (w, h, rgb) = dec.decode_latent_to_rgb8(&latent, 4, 4).expect("rgb8");
    assert_eq!((w, h, rgb.len()), (32, 32, 32 * 32 * 3));

    let tiled = dec.with_tiling(32, 8).expect("enable tiling");
    let big: Vec<f32> = (0..16 * 6 * 6)
        .map(|i| ((i as f32) * 0.09).cos() * 0.4)
        .collect();
    let tiled_out = tiled
        .decode_latent_to_nchw_f32(&big, 6, 6)
        .expect("tiled decode");
    assert_eq!(tiled_out.len(), 3 * 48 * 48);
    assert!(tiled_out.iter().all(|v| v.is_finite()));
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn autoencoder_kl_metal_matches_fp32_reference_16ch_4x4_to_32x32_and_tiled() {
    verify_gpu_parity(Arc::new(tensa_metal::MetalContext::new().expect("metal")));
}

#[cfg(feature = "cuda")]
#[test]
fn autoencoder_kl_cuda_matches_fp32_reference_16ch_4x4_to_32x32_and_tiled() {
    if let Ok(ctx) = tensa_cuda::CudaContext::with_ordinal(0) {
        verify_gpu_parity(Arc::new(ctx));
    }
}
