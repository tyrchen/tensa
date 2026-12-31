//! Parity and invariant tests for CosyVoice 3.0 shared `tensa-ops` audio primitives and
//! portable `CampPlus` speaker encoder (`clade:PLAN-120` Phase 1, `clade:DES-526` §3.2).
#![forbid(unsafe_code)]

use std::collections::HashMap;

use tensa_ops::{CAMP_EMB_DIM, CAMP_FEAT_DIM, CampPlus, CampTensor, campplus_fbank};

struct DualCampMaps {
    pt: HashMap<String, CampTensor>,
    mlx: HashMap<String, CampTensor>,
}

impl DualCampMaps {
    fn new() -> Self {
        Self {
            pt: HashMap::new(),
            mlx: HashMap::new(),
        }
    }

    fn add_bn(&mut self, pt_pfx: &str, mlx_pfx: &str, ch: usize, affine: bool) {
        let mean = vec![0.01_f32; ch];
        let var = vec![1.0_f32; ch];
        self.pt.insert(
            format!("{pt_pfx}.running_mean"),
            CampTensor {
                shape: vec![ch],
                data: mean.clone(),
            },
        );
        self.pt.insert(
            format!("{pt_pfx}.running_var"),
            CampTensor {
                shape: vec![ch],
                data: var.clone(),
            },
        );
        self.mlx.insert(
            format!("{mlx_pfx}.running_mean"),
            CampTensor {
                shape: vec![ch],
                data: mean,
            },
        );
        self.mlx.insert(
            format!("{mlx_pfx}.running_var"),
            CampTensor {
                shape: vec![ch],
                data: var,
            },
        );
        if affine {
            let w: Vec<f32> = (0..ch).map(|i| 0.9 + (i % 5) as f32 * 0.02).collect();
            let b: Vec<f32> = (0..ch).map(|i| -0.02 + (i % 3) as f32 * 0.01).collect();
            self.pt.insert(
                format!("{pt_pfx}.weight"),
                CampTensor {
                    shape: vec![ch],
                    data: w.clone(),
                },
            );
            self.pt.insert(
                format!("{pt_pfx}.bias"),
                CampTensor {
                    shape: vec![ch],
                    data: b.clone(),
                },
            );
            self.mlx.insert(
                format!("{mlx_pfx}.weight"),
                CampTensor {
                    shape: vec![ch],
                    data: w,
                },
            );
            self.mlx.insert(
                format!("{mlx_pfx}.bias"),
                CampTensor {
                    shape: vec![ch],
                    data: b,
                },
            );
        }
    }

    fn add_conv2d(&mut self, pt_k: &str, mlx_k: &str, co: usize, ci: usize, kh: usize, kw: usize) {
        let mut pt = vec![0.0_f32; co * ci * kh * kw];
        let mut mlx = vec![0.0_f32; co * kh * kw * ci];
        for o in 0..co {
            for i in 0..ci {
                for r in 0..kh {
                    for c in 0..kw {
                        let v = (((o * 17 + i * 7 + r * 3 + c) % 19) as f32 - 9.0) * 0.003;
                        pt[((o * ci + i) * kh + r) * kw + c] = v;
                        mlx[((o * kh + r) * kw + c) * ci + i] = v;
                    }
                }
            }
        }
        self.pt.insert(
            pt_k.to_owned(),
            CampTensor {
                shape: vec![co, ci, kh, kw],
                data: pt,
            },
        );
        self.mlx.insert(
            mlx_k.to_owned(),
            CampTensor {
                shape: vec![co, kh, kw, ci],
                data: mlx,
            },
        );
    }

    fn add_conv1d(&mut self, pt_k: &str, mlx_k: &str, co: usize, ci: usize, k: usize) {
        let mut pt = vec![0.0_f32; co * ci * k];
        let mut mlx = vec![0.0_f32; co * k * ci];
        for o in 0..co {
            for i in 0..ci {
                for ki in 0..k {
                    let v = (((o * 13 + i * 5 + ki * 11) % 23) as f32 - 11.0) * 0.002;
                    pt[(o * ci + i) * k + ki] = v;
                    mlx[(o * k + ki) * ci + i] = v;
                }
            }
        }
        self.pt.insert(
            pt_k.to_owned(),
            CampTensor {
                shape: vec![co, ci, k],
                data: pt,
            },
        );
        self.mlx.insert(
            mlx_k.to_owned(),
            CampTensor {
                shape: vec![co, k, ci],
                data: mlx,
            },
        );
    }

    fn add_bias(&mut self, pt_k: &str, mlx_k: &str, len: usize) {
        let b: Vec<f32> = (0..len).map(|i| (i as f32 % 7.0 - 3.0) * 0.005).collect();
        self.pt.insert(
            pt_k.to_owned(),
            CampTensor {
                shape: vec![len],
                data: b.clone(),
            },
        );
        self.mlx.insert(
            mlx_k.to_owned(),
            CampTensor {
                shape: vec![len],
                data: b,
            },
        );
    }
}

#[test]
fn campplus_fbank_validates_bounds_and_normalizes_mean() {
    assert!(campplus_fbank(&[0.0_f32; 399]).is_err());
    assert!(campplus_fbank(&[f32::NAN; 400]).is_err());

    let audio: Vec<f32> = (0..16_000)
        .map(|i| (i as f32 * 0.05).sin() * 0.2 + (i as f32 * 0.13).cos() * 0.1)
        .collect();
    let fb = campplus_fbank(&audio).expect("valid 1s audio");
    assert_eq!(fb.num_frames, 98);
    assert_eq!(fb.num_mels, CAMP_FEAT_DIM);
    assert_eq!(fb.data.len(), 98 * CAMP_FEAT_DIM);

    for m in 0..CAMP_FEAT_DIM {
        let mean: f32 = (0..fb.num_frames)
            .map(|t| fb.data[t * CAMP_FEAT_DIM + m])
            .sum::<f32>()
            / (fb.num_frames as f32);
        assert!(mean.abs() < 1e-4, "mel bin {m} mean {mean} not zero");
    }
}

#[test]
fn campplus_synthetic_mlx_and_pytorch_layout_parity() {
    let mut maps = DualCampMaps::new();
    maps.add_conv2d(
        "head.conv1.weight",
        "campplus.head.conv1.weight",
        32,
        1,
        3,
        3,
    );
    maps.add_bn("head.bn1", "campplus.head.bn1", 32, true);
    for (name, stride) in [
        ("layer1.0", 2),
        ("layer1.1", 1),
        ("layer2.0", 2),
        ("layer2.1", 1),
    ] {
        maps.add_conv2d(
            &format!("head.{name}.conv1.weight"),
            &format!("campplus.head.{name}.conv1.weight"),
            32,
            32,
            3,
            3,
        );
        maps.add_bn(
            &format!("head.{name}.bn1"),
            &format!("campplus.head.{name}.bn1"),
            32,
            true,
        );
        maps.add_conv2d(
            &format!("head.{name}.conv2.weight"),
            &format!("campplus.head.{name}.conv2.weight"),
            32,
            32,
            3,
            3,
        );
        maps.add_bn(
            &format!("head.{name}.bn2"),
            &format!("campplus.head.{name}.bn2"),
            32,
            true,
        );
        if stride > 1 {
            maps.add_conv2d(
                &format!("head.{name}.shortcut.0.weight"),
                &format!("campplus.head.{name}.shortcut.0.weight"),
                32,
                32,
                1,
                1,
            );
            maps.add_bn(
                &format!("head.{name}.shortcut.1"),
                &format!("campplus.head.{name}.shortcut.1"),
                32,
                true,
            );
        }
    }
    maps.add_conv2d(
        "head.conv2.weight",
        "campplus.head.conv2.weight",
        32,
        32,
        3,
        3,
    );
    maps.add_bn("head.bn2", "campplus.head.bn2", 32, true);
    maps.add_conv1d(
        "xvector.tdnn.linear.weight",
        "campplus.tdnn.linear.weight",
        128,
        320,
        5,
    );
    maps.add_bn(
        "xvector.tdnn.nonlinear.batchnorm",
        "campplus.tdnn.nonlinear.0",
        128,
        true,
    );

    let mut ch = 128;
    for (bi, &num_layers) in [12usize, 24, 16].iter().enumerate() {
        for li in 0..num_layers {
            let pt = format!("xvector.block{}.tdnnd{}", bi + 1, li + 1);
            let mlx = format!("campplus.blocks.{bi}.layers.{li}");
            maps.add_bn(
                &format!("{pt}.nonlinear1.batchnorm"),
                &format!("{mlx}.nonlinear1.0"),
                ch,
                true,
            );
            maps.add_conv1d(
                &format!("{pt}.linear1.weight"),
                &format!("{mlx}.linear1.weight"),
                128,
                ch,
                1,
            );
            maps.add_bn(
                &format!("{pt}.nonlinear2.batchnorm"),
                &format!("{mlx}.nonlinear2.0"),
                128,
                true,
            );
            maps.add_conv1d(
                &format!("{pt}.cam_layer.linear_local.weight"),
                &format!("{mlx}.cam_layer.linear_local.weight"),
                32,
                128,
                3,
            );
            maps.add_conv1d(
                &format!("{pt}.cam_layer.linear1.weight"),
                &format!("{mlx}.cam_layer.linear1.weight"),
                64,
                128,
                1,
            );
            maps.add_bias(
                &format!("{pt}.cam_layer.linear1.bias"),
                &format!("{mlx}.cam_layer.linear1.bias"),
                64,
            );
            maps.add_conv1d(
                &format!("{pt}.cam_layer.linear2.weight"),
                &format!("{mlx}.cam_layer.linear2.weight"),
                32,
                64,
                1,
            );
            maps.add_bias(
                &format!("{pt}.cam_layer.linear2.bias"),
                &format!("{mlx}.cam_layer.linear2.bias"),
                32,
            );
            ch += 32;
        }
        let out_ch = ch / 2;
        maps.add_bn(
            &format!("xvector.transit{}.nonlinear.batchnorm", bi + 1),
            &format!("campplus.transits.{bi}.nonlinear.0"),
            ch,
            true,
        );
        maps.add_conv1d(
            &format!("xvector.transit{}.linear.weight", bi + 1),
            &format!("campplus.transits.{bi}.linear.weight"),
            out_ch,
            ch,
            1,
        );
        ch = out_ch;
    }
    maps.add_bn(
        "xvector.out_nonlinear.batchnorm",
        "campplus.out_nonlinear.0",
        ch,
        true,
    );
    maps.add_conv1d(
        "xvector.dense.linear.weight",
        "campplus.dense.linear.weight",
        CAMP_EMB_DIM,
        ch * 2,
        1,
    );
    maps.add_bn(
        "xvector.dense.nonlinear.batchnorm",
        "campplus.dense.nonlinear.0",
        CAMP_EMB_DIM,
        false,
    );

    let pt_model = CampPlus::from_tensors(&maps.pt).expect("load pt layout");
    let mlx_model = CampPlus::from_tensors(&maps.mlx).expect("load mlx layout");

    let fbank: Vec<f32> = (0..12 * CAMP_FEAT_DIM)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let emb_pt = CampPlus::l2_normalize(&pt_model.forward_fbank(&fbank, 12).expect("pt forward"));
    let emb_mlx =
        CampPlus::l2_normalize(&mlx_model.forward_fbank(&fbank, 12).expect("mlx forward"));

    let norm_sq: f32 = emb_pt.iter().map(|v| v * v).sum();
    assert!(
        (norm_sq - 1.0).abs() < 1e-5,
        "expected unit norm, got {norm_sq}"
    );
    for i in 0..CAMP_EMB_DIM {
        assert!(
            (emb_pt[i] - emb_mlx[i]).abs() < 1e-6,
            "pt/mlx mismatch at {i}: {} vs {}",
            emb_pt[i],
            emb_mlx[i]
        );
    }
}

#[cfg(target_os = "macos")]
mod metal_parity {
    use std::sync::Arc;

    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
    use tensa_metal::MetalContext;
    use tensa_ops::{
        ActivationDType, AudioInferAdaLnZeroParams, AudioInferCausalConv1dParams,
        AudioInferChunkCausalSdpaParams, AudioInferConv1dIm2ColParams, AudioInferDitQkvCacheParams,
        AudioInferFlashChunkSdpaParams, AudioInferGemmOutToCtParams, AudioInferGemmParams,
        AudioInferNsfSineParams, AudioInferReflectPad1Params, SharedAudioInferOps,
        metal::SharedOpsLibrary,
    };

    fn make_ops() -> Result<(Arc<MetalContext>, SharedAudioInferOps<MetalContext>)> {
        let ctx = Arc::new(MetalContext::new()?);
        let lib = SharedOpsLibrary::load(Arc::clone(&ctx))?;
        let ops = SharedAudioInferOps::from_library(lib.library(), ActivationDType::Bf16)?;
        Ok((ctx, ops))
    }

    fn f32_to_bytes(src: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() * 4);
        for &v in src {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32(raw: &[u8]) -> Vec<f32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn metal_adaln_zero_mode0_and_mode1_match_cpu() -> Result<()> {
        let (ctx, ops) = make_ops()?;
        let rows = 4usize;
        let dim = 64usize;
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i * 7 % 31) as f32 - 15.0) * 0.1)
            .collect();
        let scale: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.03).sin() * 0.25).collect();
        let shift: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.05).cos() * 0.15).collect();
        let eps = 1e-6_f32;

        let bx = ctx.device_buffer_from_slice(&f32_to_bytes(&x))?;
        let bs = ctx.device_buffer_from_slice(&f32_to_bytes(&scale))?;
        let bsh = ctx.device_buffer_from_slice(&f32_to_bytes(&shift))?;
        let by = ctx.alloc_buffer(rows * dim * 4, Placement::Host)?;

        let mut batch = ctx.begin_batch()?;
        ops.adaln_zero_f32(
            &mut batch,
            bx.view(),
            bs.view(),
            bsh.view(),
            by.view(),
            AudioInferAdaLnZeroParams {
                rows: rows as u32,
                dim: dim as u32,
                eps,
                mode: 0,
            },
        )?;
        batch.commit_and_wait()?;
        let got = bytes_to_f32(by.as_bytes()?);

        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let mean: f32 = row.iter().sum::<f32>() / (dim as f32);
            let var: f32 = row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (dim as f32);
            let inv_std = 1.0 / (var + eps).sqrt();
            for d in 0..dim {
                let want = (row[d] - mean) * inv_std * (1.0 + scale[d]) + shift[d];
                assert!(
                    (got[r * dim + d] - want).abs() < 1e-4,
                    "adaln mode0 mismatch at ({r},{d}): {} vs {want}",
                    got[r * dim + d]
                );
            }
        }

        let residual: Vec<f32> = (0..rows * dim).map(|i| (i as f32) * 0.01).collect();
        let bres = ctx.device_buffer_from_slice(&f32_to_bytes(&residual))?;
        let mut batch2 = ctx.begin_batch()?;
        ops.adaln_zero_f32(
            &mut batch2,
            bx.view(),
            bs.view(),
            bres.view(),
            by.view(),
            AudioInferAdaLnZeroParams {
                rows: rows as u32,
                dim: dim as u32,
                eps,
                mode: 1,
            },
        )?;
        batch2.commit_and_wait()?;
        let got2 = bytes_to_f32(by.as_bytes()?);
        for r in 0..rows {
            for (d, &sc) in scale.iter().enumerate().take(dim) {
                let idx = r * dim + d;
                let want = residual[idx] + sc * x[idx];
                assert!((got2[idx] - want).abs() < 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    fn metal_causal_conv1d_left_right_and_grouped_match_cpu() -> Result<()> {
        let (ctx, ops) = make_ops()?;
        let c_in = 8usize;
        let c_out = 8usize;
        let groups = 4usize;
        let seq_len = 11usize;
        let k = 5usize;
        let dilation = 2usize;
        let cache_len = (k - 1) * dilation;
        let x: Vec<f32> = (0..c_in * seq_len)
            .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.1)
            .collect();
        let cache: Vec<f32> = (0..c_in * cache_len)
            .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.1)
            .collect();
        let w: Vec<f32> = (0..c_out * (c_in / groups) * k)
            .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.05)
            .collect();
        let bias: Vec<f32> = (0..c_out).map(|i| i as f32 * 0.02).collect();

        let bx = ctx.device_buffer_from_slice(&f32_to_bytes(&x))?;
        let bc = ctx.device_buffer_from_slice(&f32_to_bytes(&cache))?;
        let bw = ctx.device_buffer_from_slice(&f32_to_bytes(&w))?;
        let bb = ctx.device_buffer_from_slice(&f32_to_bytes(&bias))?;
        let by = ctx.alloc_buffer(c_out * seq_len * 4, Placement::Host)?;

        for right_pad in [0u32, 1u32] {
            let mut batch = ctx.begin_batch()?;
            ops.causal_conv1d_step_f32(
                &mut batch,
                bx.view(),
                bc.view(),
                bw.view(),
                bb.view(),
                by.view(),
                AudioInferCausalConv1dParams {
                    c_in: c_in as u32,
                    c_out: c_out as u32,
                    seq_len: seq_len as u32,
                    kernel_size: k as u32,
                    dilation: dilation as u32,
                    groups: groups as u32,
                    cache_len: cache_len as u32,
                    right_pad,
                    has_bias: 1,
                },
            )?;
            batch.commit_and_wait()?;
            let got = bytes_to_f32(by.as_bytes()?);

            let cin_pg = c_in / groups;
            let cout_pg = c_out / groups;
            let span = ((k - 1) * dilation) as isize;
            for oc in 0..c_out {
                let g = oc / cout_pg;
                for t in 0..seq_len {
                    let mut acc = bias[oc];
                    for ic_rel in 0..cin_pg {
                        let ic = g * cin_pg + ic_rel;
                        for ki in 0..k {
                            let sample = if right_pad == 0 {
                                let pos = t as isize + (ki * dilation) as isize - span;
                                if pos >= 0 && (pos as usize) < seq_len {
                                    x[ic * seq_len + pos as usize]
                                } else if pos < 0 {
                                    cache[ic * cache_len + (cache_len as isize + pos) as usize]
                                } else {
                                    0.0
                                }
                            } else {
                                let pos = t + ki * dilation;
                                if pos < seq_len {
                                    x[ic * seq_len + pos]
                                } else if pos - seq_len < cache_len {
                                    cache[ic * cache_len + (pos - seq_len)]
                                } else {
                                    0.0
                                }
                            };
                            acc += sample * w[(oc * cin_pg + ic_rel) * k + ki];
                        }
                    }
                    assert!(
                        (got[oc * seq_len + t] - acc).abs() < 1e-4,
                        "causal_conv1d right_pad={right_pad} mismatch at ({oc},{t})"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn metal_nsf_sine_source_and_chunk_causal_sdpa_match_cpu() -> Result<()> {
        let (ctx, ops) = make_ops()?;

        let n_frames = 4usize;
        let upsample_scale = 8usize;
        let n_harmonics = 9usize;
        let total = n_frames * upsample_scale;
        let f0 = vec![0.0_f32, 220.0, 240.0, 5.0];
        let phase: Vec<f32> = (0..n_frames * n_harmonics)
            .map(|i| i as f32 * 0.3)
            .collect();
        let noise: Vec<f32> = (0..total * n_harmonics)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let bf0 = ctx.device_buffer_from_slice(&f32_to_bytes(&f0))?;
        let bp = ctx.device_buffer_from_slice(&f32_to_bytes(&phase))?;
        let bn = ctx.device_buffer_from_slice(&f32_to_bytes(&noise))?;
        let bsine = ctx.alloc_buffer(total * n_harmonics * 4, Placement::Host)?;
        let buv = ctx.alloc_buffer(total * 4, Placement::Host)?;

        let mut batch = ctx.begin_batch()?;
        ops.nsf_sine_source_f32(
            &mut batch,
            bf0.view(),
            bp.view(),
            bn.view(),
            bsine.view(),
            buv.view(),
            AudioInferNsfSineParams {
                n_frames: n_frames as u32,
                upsample_scale: upsample_scale as u32,
                n_harmonics: n_harmonics as u32,
                sample_rate: 24_000.0,
                sine_amp: 0.1,
                noise_std: 0.003,
                voiced_threshold: 10.0,
                pad: 0,
            },
        )?;
        batch.commit_and_wait()?;
        let got_sine = bytes_to_f32(bsine.as_bytes()?);
        let got_uv = bytes_to_f32(buv.as_bytes()?);
        for s in 0..total {
            let fr = s / upsample_scale;
            let sub = s - fr * upsample_scale;
            let f0_cur = f0[fr];
            let f0_next = f0[(fr + 1).min(n_frames - 1)];
            let inv_up = 1.0_f32 / (upsample_scale as f32);
            let f0_interp = f0_cur + (f0_next - f0_cur) * (sub as f32 * inv_up);
            let uv = if f0_interp > 10.0 { 1.0_f32 } else { 0.0_f32 };
            assert!((got_uv[s] - uv).abs() < 1e-6);
            let n_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0);
            let sub_p1 = (sub + 1) as f32;
            let sum_f0 =
                sub_p1 * f0_cur + (f0_next - f0_cur) * (0.5 * sub as f32 * sub_p1 * inv_up);
            for h in 0..n_harmonics {
                let inst_phase = phase[fr * n_harmonics + h]
                    + std::f32::consts::TAU * ((h + 1) as f32) * (sum_f0 / 24_000.0);
                let want = inst_phase.sin() * 0.1 * uv + n_amp * noise[s * n_harmonics + h];
                assert!((got_sine[s * n_harmonics + h] - want).abs() < 1e-4);
            }
        }
        // Confirm voiced frame oscillates across samples (not a flat frame staircase).
        let voiced_s0 = got_sine[upsample_scale * n_harmonics];
        let voiced_s1 = got_sine[(upsample_scale + 1) * n_harmonics];
        assert!(
            (voiced_s0 - voiced_s1).abs() > 1e-3,
            "NSF harmonic sine must advance phase per sample within a voiced frame"
        );

        // Chunk-causal SDPA (streaming chunk_size=4, seq_len=10, B=2, H=4, D=64)
        let (b, h, t, d) = (2usize, 4usize, 10usize, 64usize);
        let n = b * h * t * d;
        let q: Vec<f32> = (0..n)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
            .collect();
        let k: Vec<f32> = (0..n).map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.05).collect();
        let v: Vec<f32> = (0..n).map(|i| ((i * 3 % 17) as f32 - 8.0) * 0.05).collect();
        let bq = ctx.device_buffer_from_slice(&f32_to_bytes(&q))?;
        let bk = ctx.device_buffer_from_slice(&f32_to_bytes(&k))?;
        let bv = ctx.device_buffer_from_slice(&f32_to_bytes(&v))?;
        let bo = ctx.alloc_buffer(n * 4, Placement::Host)?;
        let scale = 1.0_f32 / (d as f32).sqrt();

        let mut batch2 = ctx.begin_batch()?;
        ops.chunk_causal_sdpa_f32(
            &mut batch2,
            bq.view(),
            bk.view(),
            bv.view(),
            bo.view(),
            AudioInferChunkCausalSdpaParams {
                batch: b as u32,
                seq_len: t as u32,
                n_heads: h as u32,
                head_dim: d as u32,
                chunk_size: 4,
                num_left_chunks: -1,
                scale,
                pad: 0,
            },
        )?;
        batch2.commit_and_wait()?;
        let got_o = bytes_to_f32(bo.as_bytes()?);

        for bi in 0..b {
            for hi in 0..h {
                let hb = (bi * h + hi) * t * d;
                for ti in 0..t {
                    let max_k = ((ti / 4 + 1) * 4).min(t);
                    let mut scores = Vec::with_capacity(max_k);
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..max_k {
                        let mut dot = 0.0_f32;
                        for di in 0..d {
                            dot += q[hb + ti * d + di] * k[hb + ki * d + di];
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for di in 0..d {
                        let mut want = 0.0_f32;
                        for (ki, &e) in exps.iter().enumerate() {
                            want += (e / denom) * v[hb + ki * d + di];
                        }
                        assert!(
                            (got_o[hb + ti * d + di] - want).abs() < 1e-4,
                            "chunk_causal_sdpa mismatch at ({bi},{hi},{ti},{di})"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn f32_to_bf16_bytes(src: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() * 2);
        for &v in src {
            let bits = v.to_bits();
            let rounding = 0x7FFF_u32 + ((bits >> 16) & 1);
            let bf = ((bits.wrapping_add(rounding)) >> 16) as u16;
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    }

    fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect()
    }

    #[test]
    fn metal_reflect_pad_conv1d_im2col_and_flash_sdpa_cache_parity() -> Result<()> {
        let (ctx, ops) = make_ops()?;

        // 1. reflect_pad_left_1_ct_f32
        let (c, t) = (3usize, 5usize);
        let x: Vec<f32> = (0..c * t).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let bx = ctx.device_buffer_from_slice(&f32_to_bytes(&x))?;
        let by = ctx.alloc_buffer(c * (t + 1) * 4, Placement::Host)?;
        let mut b1 = ctx.begin_batch()?;
        ops.reflect_pad_left_1_ct_f32(
            &mut b1,
            bx.view(),
            by.view(),
            AudioInferReflectPad1Params {
                channels: c as u32,
                seq_len: t as u32,
            },
        )?;
        b1.commit_and_wait()?;
        let got_pad = bytes_to_f32(by.as_bytes()?);
        for ci in 0..c {
            assert!((got_pad[ci * (t + 1)] - x[ci * t + 1]).abs() < 1e-6);
            for ti in 0..t {
                assert!((got_pad[ci * (t + 1) + ti + 1] - x[ci * t + ti]).abs() < 1e-6);
            }
        }

        // 2. conv1d_im2col + BF16 GEMM + gemm_out_to_ct_f32 (tiled over T with causal cache)
        let (c_in, c_out, seq_len, k, dilation) = (8usize, 12usize, 20usize, 3usize, 2usize);
        let cache_len = (k - 1) * dilation;
        let k_eff = c_in * k;
        let x2: Vec<f32> = (0..c_in * seq_len)
            .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.1)
            .collect();
        let cache2: Vec<f32> = (0..c_in * cache_len)
            .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
            .collect();
        let w2: Vec<f32> = (0..c_out * k_eff)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.05)
            .collect();
        let bias2: Vec<f32> = (0..c_out).map(|i| (i as f32 - 5.0) * 0.03).collect();
        let bx2 = ctx.device_buffer_from_slice(&f32_to_bytes(&x2))?;
        let bc2 = ctx.device_buffer_from_slice(&f32_to_bytes(&cache2))?;
        let bw2 = ctx.device_buffer_from_slice(&f32_to_bf16_bytes(&w2))?;
        let bb2 = ctx.device_buffer_from_slice(&f32_to_bytes(&bias2))?;
        let tile = 7usize;
        let bcol = ctx.alloc_buffer(tile * k_eff * 2, Placement::Device)?;
        let by_act = ctx.alloc_buffer(tile * c_out * 2, Placement::Device)?;
        let bdummy_bias = ctx.alloc_buffer(c_out * 2, Placement::Device)?;
        let by_ct = ctx.alloc_buffer(c_out * seq_len * 4, Placement::Host)?;

        let mut b2 = ctx.begin_batch()?;
        let mut t_start = 0usize;
        while t_start < seq_len {
            let t_count = tile.min(seq_len - t_start);
            ops.conv1d_im2col_f32_to_act(
                &mut b2,
                bx2.view(),
                bc2.view(),
                bcol.view(),
                AudioInferConv1dIm2ColParams {
                    c_in: c_in as u32,
                    seq_len: seq_len as u32,
                    t_start: t_start as u32,
                    t_count: t_count as u32,
                    cache_len: cache_len as u32,
                    kernel_size: k as u32,
                    dilation: dilation as u32,
                    right_pad: 0,
                },
            )?;
            ops.gemm_tiled(
                &mut b2,
                bcol.view(),
                bw2.view(),
                bdummy_bias.view(),
                by_act.view(),
                AudioInferGemmParams {
                    m: t_count as u32,
                    n: c_out as u32,
                    k: k_eff as u32,
                    has_bias: 0,
                    apply_gelu: 0,
                    add_residual: 0,
                },
            )?;
            ops.gemm_out_to_ct_f32(
                &mut b2,
                by_act.view(),
                bb2.view(),
                by_ct.view(),
                AudioInferGemmOutToCtParams {
                    c_out: c_out as u32,
                    seq_len: seq_len as u32,
                    t_start: t_start as u32,
                    t_count: t_count as u32,
                    has_bias: 1,
                    pad: 0,
                },
            )?;
            t_start += t_count;
        }
        b2.commit_and_wait()?;
        let got_conv = bytes_to_f32(by_ct.as_bytes()?);
        let span = ((k - 1) * dilation) as isize;
        for oc in 0..c_out {
            for ti in 0..seq_len {
                let mut acc = bias2[oc];
                for ic in 0..c_in {
                    for ki in 0..k {
                        let pos = ti as isize + (ki * dilation) as isize - span;
                        let sample = if pos >= 0 {
                            x2[ic * seq_len + pos as usize]
                        } else {
                            cache2[ic * cache_len + (cache_len as isize + pos) as usize]
                        };
                        acc += sample * w2[(oc * c_in + ic) * k + ki];
                    }
                }
                assert!(
                    (got_conv[oc * seq_len + ti] - acc).abs() < 2e-2,
                    "im2col+GEMM conv1d mismatch at ({oc},{ti}): got {} want {acc}",
                    got_conv[oc * seq_len + ti]
                );
            }
        }

        // 3. Flash chunk-causal SDPA: incremental 2-chunk KV cache matches single-shot full pass!
        let (batch, n_heads, head_dim, chunk_size) = (2usize, 4usize, 64usize, 8usize);
        let full_t = 24usize;
        let inner = n_heads * head_dim;
        let qkv_f32: Vec<f32> = (0..batch * full_t * 3 * inner)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.04)
            .collect();
        let b_qkv_full = ctx.device_buffer_from_slice(&f32_to_bf16_bytes(&qkv_f32))?;
        let b_q_full =
            ctx.alloc_buffer(batch * n_heads * full_t * head_dim * 2, Placement::Host)?;
        let b_k_full =
            ctx.alloc_buffer(batch * n_heads * full_t * head_dim * 2, Placement::Host)?;
        let b_v_full =
            ctx.alloc_buffer(batch * n_heads * full_t * head_dim * 2, Placement::Device)?;
        let b_out_full = ctx.alloc_buffer(batch * full_t * inner * 2, Placement::Host)?;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let mut bf = ctx.begin_batch()?;
        ops.dit_qkv_rope_act_to_cache(
            &mut bf,
            b_qkv_full.view(),
            b_q_full.view(),
            b_k_full.view(),
            b_v_full.view(),
            AudioInferDitQkvCacheParams {
                batch: batch as u32,
                q_len: full_t as u32,
                kv_stride: full_t as u32,
                q_offset: 0,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                rope_theta: 10_000.0,
                pad: 0,
            },
        )?;
        ops.chunk_causal_flash_sdpa_act(
            &mut bf,
            b_q_full.view(),
            b_k_full.view(),
            b_v_full.view(),
            b_out_full.view(),
            AudioInferFlashChunkSdpaParams {
                batch: batch as u32,
                q_len: full_t as u32,
                kv_len: full_t as u32,
                kv_stride: full_t as u32,
                q_offset: 0,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                chunk_size: chunk_size as u32,
                num_left_chunks: -1,
                scale,
            },
        )?;
        bf.commit_and_wait()?;
        let out_full = bf16_bytes_to_f32(b_out_full.as_bytes()?);
        // Verify upstream FunAudioLLM/CosyVoice (`DiT/modules.py::AttnProcessor`) partial RoPE:
        // only head 0 is rotated while heads 1..n_heads pass through unrotated.
        let q_full = bf16_bytes_to_f32(b_q_full.as_bytes()?);
        let k_full = bf16_bytes_to_f32(b_k_full.as_bytes()?);
        for bi in 0..batch {
            for ti in 1..full_t {
                for hi in 0..n_heads {
                    let bh = bi * n_heads + hi;
                    let src_base = (bi * full_t + ti) * 3 * inner + hi * head_dim;
                    let dst_base = (bh * full_t + ti) * head_dim;
                    for pair in 0..(head_dim / 2) {
                        let d0 = 2 * pair;
                        let d1 = d0 + 1;
                        let q0 = qkv_f32[src_base + d0];
                        let q1 = qkv_f32[src_base + d1];
                        let k0 = qkv_f32[src_base + inner + d0];
                        let k1 = qkv_f32[src_base + inner + d1];
                        let (want_q0, want_q1, want_k0, want_k1) = if hi == 0 {
                            let freq = 10_000.0_f32.powf(-(d0 as f32) / (head_dim as f32));
                            let (s, c) = ((ti as f32) * freq).sin_cos();
                            (
                                q0 * c - q1 * s,
                                q0 * s + q1 * c,
                                k0 * c - k1 * s,
                                k0 * s + k1 * c,
                            )
                        } else {
                            (q0, q1, k0, k1)
                        };
                        assert!(
                            (q_full[dst_base + d0] - want_q0).abs() < 2e-2
                                && (q_full[dst_base + d1] - want_q1).abs() < 2e-2
                                && (k_full[dst_base + d0] - want_k0).abs() < 2e-2
                                && (k_full[dst_base + d1] - want_k1).abs() < 2e-2,
                            "DiT head-{hi} RoPE mismatch at b={bi},t={ti},pair={pair}"
                        );
                    }
                }
            }
        }

        // Now run 2 incremental steps: [0..16) then [16..24) reusing the SAME KV cache buffer!
        let split = 16usize;
        let kv_stride = 32usize;
        let b_k_inc = ctx.alloc_buffer(
            batch * n_heads * kv_stride * head_dim * 2,
            Placement::Device,
        )?;
        let b_v_inc = ctx.alloc_buffer(
            batch * n_heads * kv_stride * head_dim * 2,
            Placement::Device,
        )?;
        let mut qkv_p1 = Vec::with_capacity(batch * split * 3 * inner);
        let mut qkv_p2 = Vec::with_capacity(batch * (full_t - split) * 3 * inner);
        for bi in 0..batch {
            let b_off = bi * full_t * 3 * inner;
            qkv_p1.extend_from_slice(&qkv_f32[b_off..b_off + split * 3 * inner]);
            qkv_p2
                .extend_from_slice(&qkv_f32[b_off + split * 3 * inner..b_off + full_t * 3 * inner]);
        }
        let b_qkv_p1 = ctx.device_buffer_from_slice(&f32_to_bf16_bytes(&qkv_p1))?;
        let b_qkv_p2 = ctx.device_buffer_from_slice(&f32_to_bf16_bytes(&qkv_p2))?;
        let b_q_p1 = ctx.alloc_buffer(batch * n_heads * split * head_dim * 2, Placement::Device)?;
        let b_q_p2 = ctx.alloc_buffer(
            batch * n_heads * (full_t - split) * head_dim * 2,
            Placement::Device,
        )?;
        let b_out_p1 = ctx.alloc_buffer(batch * split * inner * 2, Placement::Host)?;
        let b_out_p2 = ctx.alloc_buffer(batch * (full_t - split) * inner * 2, Placement::Host)?;

        let mut bi_batch = ctx.begin_batch()?;
        ops.dit_qkv_rope_act_to_cache(
            &mut bi_batch,
            b_qkv_p1.view(),
            b_q_p1.view(),
            b_k_inc.view(),
            b_v_inc.view(),
            AudioInferDitQkvCacheParams {
                batch: batch as u32,
                q_len: split as u32,
                kv_stride: kv_stride as u32,
                q_offset: 0,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                rope_theta: 10_000.0,
                pad: 0,
            },
        )?;
        ops.chunk_causal_flash_sdpa_act(
            &mut bi_batch,
            b_q_p1.view(),
            b_k_inc.view(),
            b_v_inc.view(),
            b_out_p1.view(),
            AudioInferFlashChunkSdpaParams {
                batch: batch as u32,
                q_len: split as u32,
                kv_len: split as u32,
                kv_stride: kv_stride as u32,
                q_offset: 0,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                chunk_size: chunk_size as u32,
                num_left_chunks: -1,
                scale,
            },
        )?;
        ops.dit_qkv_rope_act_to_cache(
            &mut bi_batch,
            b_qkv_p2.view(),
            b_q_p2.view(),
            b_k_inc.view(),
            b_v_inc.view(),
            AudioInferDitQkvCacheParams {
                batch: batch as u32,
                q_len: (full_t - split) as u32,
                kv_stride: kv_stride as u32,
                q_offset: split as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                rope_theta: 10_000.0,
                pad: 0,
            },
        )?;
        ops.chunk_causal_flash_sdpa_act(
            &mut bi_batch,
            b_q_p2.view(),
            b_k_inc.view(),
            b_v_inc.view(),
            b_out_p2.view(),
            AudioInferFlashChunkSdpaParams {
                batch: batch as u32,
                q_len: (full_t - split) as u32,
                kv_len: full_t as u32,
                kv_stride: kv_stride as u32,
                q_offset: split as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                chunk_size: chunk_size as u32,
                num_left_chunks: -1,
                scale,
            },
        )?;
        bi_batch.commit_and_wait()?;

        let out_p2 = bf16_bytes_to_f32(b_out_p2.as_bytes()?);
        for bi in 0..batch {
            for ti in 0..(full_t - split) {
                for di in 0..inner {
                    let want = out_full[(bi * full_t + split + ti) * inner + di];
                    let got = out_p2[(bi * (full_t - split) + ti) * inner + di];
                    assert!(
                        (got - want).abs() < 1e-4,
                        "flash_sdpa KV-cache parity mismatch at ({bi},{ti},{di}): got {got} want \
                         {want}"
                    );
                }
            }
        }
        Ok(())
    }
}
