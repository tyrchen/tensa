//! Portable `CAMPPlus` speaker encoder shared across `tensa` TTS models (`clade:DES-526`).
//!
//! Encodes 16 kHz Kaldi Povey filterbank features (`[T, 80]`, produced by
//! [`super::fbank::campplus_fbank`]) into L2-normalized 192-dim speaker embeddings via:
//! - `FCM` 2D ResNet front-end (`conv1` -> 4 `BasicResBlock`s -> `conv2` -> flatten `[T, 320]`)
//! - Initial `TDNN` (`Conv1d(320 -> 128, k=5, stride=2, pad=2)`)
//! - 3 `CAMDenseTDNNBlock` stages (`[12, 24, 16]` layers, growth=32, 100-frame + global context
//!   pooling)
//! - Unbiased `StatsPool(ddof=1)` + final `DenseLayer(512*2 -> 192)` + eval BatchNorm.
//!
//! Accepts both PyTorch/IndexTTS (`head.*` / `xvector.*`) and MLX/CosyVoice3 (`campplus.*`)
//! weight conventions via an in-memory weight map, with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use tensa_core::{BackendError, Result};

use super::fbank::{CAMP_FBANK_NUM_MELS, campplus_fbank};

/// Input filterbank dimension (`80`).
pub const CAMP_FEAT_DIM: usize = CAMP_FBANK_NUM_MELS;
/// Output speaker embedding dimension (`192`).
pub const CAMP_EMB_DIM: usize = 192;
/// `FCM` 2D channel count (`32`).
pub const CAMP_M_CHANNELS: usize = 32;
/// `FCM` flattened output channel count (`32 * (80 / 8) = 320`).
pub const CAMP_FCM_OUT_CHANNELS: usize = CAMP_M_CHANNELS * (CAMP_FEAT_DIM / 8);
/// Dense TDNN growth rate (`32`).
pub const CAMP_GROWTH_RATE: usize = 32;
/// Bottleneck width (`4 * 32 = 128`).
pub const CAMP_BN_CHANNELS: usize = 4 * CAMP_GROWTH_RATE;
/// Initial `TDNN` channel count (`128`).
pub const CAMP_INIT_CHANNELS: usize = 128;
/// Layer counts across the 3 dense TDNN stages.
pub const CAMP_BLOCK_LAYERS: [usize; 3] = [12, 24, 16];
/// Kernel sizes across the 3 dense TDNN stages.
pub const CAMP_BLOCK_KERNELS: [usize; 3] = [3, 3, 3];
/// Dilations across the 3 dense TDNN stages.
pub const CAMP_BLOCK_DILATIONS: [usize; 3] = [1, 2, 2];
/// Eval BatchNorm epsilon (`1e-5`).
pub const CAMP_BN_EPS: f64 = 1e-5;
/// Segment pooling window in frames (`100`).
pub const CAMP_SEG_LEN: usize = 100;

/// Single FP32 tensor entry passed to [`CampPlus::from_tensors`].
#[derive(Debug, Clone)]
pub struct CampTensor {
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Row-major `f32` values.
    pub data: Vec<f32>,
}

/// Pre-folded eval-mode `BatchNorm`: `y = x * scale + shift` (+ optional ReLU).
#[derive(Debug, Clone)]
struct EvalBatchNorm {
    scale: Vec<f32>,
    shift: Vec<f32>,
    apply_relu: bool,
}

impl EvalBatchNorm {
    fn from_map(
        map: &HashMap<String, CampTensor>,
        prefixes: &[String],
        channels: usize,
        has_affine: bool,
        apply_relu: bool,
    ) -> Result<Self> {
        let pfx = prefixes
            .iter()
            .find(|p| map.contains_key(&format!("{p}.running_mean")))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CampPlus::EvalBatchNorm",
                reason: format!("missing BatchNorm running_mean under {:?}", prefixes),
            })?;
        let mean = get_1d(map, &format!("{pfx}.running_mean"), channels)?;
        let var = get_1d(map, &format!("{pfx}.running_var"), channels)?;
        let (w_opt, b_opt) = if has_affine {
            (
                Some(get_1d(map, &format!("{pfx}.weight"), channels)?),
                Some(get_1d(map, &format!("{pfx}.bias"), channels)?),
            )
        } else {
            (None, None)
        };

        let mut scale = Vec::with_capacity(channels);
        let mut shift = Vec::with_capacity(channels);
        for c in 0..channels {
            let m = f64::from(mean[c]);
            let v = f64::from(var[c]);
            let inv_std = 1.0 / (v + CAMP_BN_EPS).sqrt();
            let w = w_opt.map_or(1.0, |s| f64::from(s[c]));
            let b = b_opt.map_or(0.0, |s| f64::from(s[c]));
            let sc = w * inv_std;
            let sh = b - m * sc;
            #[allow(clippy::cast_possible_truncation)]
            {
                scale.push(sc as f32);
                shift.push(sh as f32);
            }
        }
        Ok(Self {
            scale,
            shift,
            apply_relu,
        })
    }

    /// Applies folded BatchNorm in-place over `[rows, C]` (last-dim channel layout).
    fn apply_last_dim(&self, data: &mut [f32]) {
        let c = self.scale.len();
        for row in data.chunks_exact_mut(c) {
            for ((v, &sc), &sh) in row.iter_mut().zip(&self.scale).zip(&self.shift) {
                let y = (*v).mul_add(sc, sh);
                *v = if self.apply_relu { y.max(0.0) } else { y };
            }
        }
    }
}

#[derive(Debug, Clone)]
struct BasicResBlock {
    conv1: Vec<f32>, // [C_out, C_in, 3, 3]
    bn1: EvalBatchNorm,
    conv2: Vec<f32>, // [C_out, C_in, 3, 3]
    bn2: EvalBatchNorm,
    shortcut: Option<(Vec<f32>, EvalBatchNorm)>, // [C_out, C_in, 1, 1]
    stride: usize,
}

impl BasicResBlock {
    fn from_map(
        map: &HashMap<String, CampTensor>,
        pt_prefix: &str,
        mlx_prefix: &str,
        channels: usize,
        stride: usize,
    ) -> Result<Self> {
        let conv1 = get_conv2d(
            map,
            &[
                format!("{pt_prefix}.conv1.weight"),
                format!("{mlx_prefix}.conv1.weight"),
            ],
            channels,
            channels,
            3,
            3,
        )?;
        let bn1 = EvalBatchNorm::from_map(
            map,
            &[format!("{pt_prefix}.bn1"), format!("{mlx_prefix}.bn1")],
            channels,
            true,
            true,
        )?;
        let conv2 = get_conv2d(
            map,
            &[
                format!("{pt_prefix}.conv2.weight"),
                format!("{mlx_prefix}.conv2.weight"),
            ],
            channels,
            channels,
            3,
            3,
        )?;
        let bn2 = EvalBatchNorm::from_map(
            map,
            &[format!("{pt_prefix}.bn2"), format!("{mlx_prefix}.bn2")],
            channels,
            true,
            false,
        )?;
        let shortcut = if stride == 1 {
            None
        } else {
            let sc_w = get_conv2d(
                map,
                &[
                    format!("{pt_prefix}.shortcut.0.weight"),
                    format!("{mlx_prefix}.shortcut.0.weight"),
                ],
                channels,
                channels,
                1,
                1,
            )?;
            let sc_bn = EvalBatchNorm::from_map(
                map,
                &[
                    format!("{pt_prefix}.shortcut.1"),
                    format!("{mlx_prefix}.shortcut.1"),
                ],
                channels,
                true,
                false,
            )?;
            Some((sc_w, sc_bn))
        };
        Ok(Self {
            conv1,
            bn1,
            conv2,
            bn2,
            shortcut,
            stride,
        })
    }

    /// Input `[H, W, C]`, returns `(out[H_out, W, C], H_out)`.
    fn forward(&self, x: &[f32], h_in: usize, w_in: usize) -> (Vec<f32>, usize) {
        let h_out = (h_in + 2 - 3) / self.stride + 1;
        let mut h1 = conv2d_hwc(
            x,
            &self.conv1,
            h_in,
            w_in,
            CAMP_M_CHANNELS,
            CAMP_M_CHANNELS,
            3,
            3,
            self.stride,
            1,
            1,
            1,
        );
        self.bn1.apply_last_dim(&mut h1);
        let mut out = conv2d_hwc(
            &h1,
            &self.conv2,
            h_out,
            w_in,
            CAMP_M_CHANNELS,
            CAMP_M_CHANNELS,
            3,
            3,
            1,
            1,
            1,
            1,
        );
        self.bn2.apply_last_dim(&mut out);

        if let Some((sc_w, sc_bn)) = &self.shortcut {
            let mut sc = conv2d_hwc(
                x,
                sc_w,
                h_in,
                w_in,
                CAMP_M_CHANNELS,
                CAMP_M_CHANNELS,
                1,
                1,
                self.stride,
                1,
                0,
                0,
            );
            sc_bn.apply_last_dim(&mut sc);
            for (o, &s) in out.iter_mut().zip(&sc) {
                *o = (*o + s).max(0.0);
            }
        } else {
            for (o, &xi) in out.iter_mut().zip(x) {
                *o = (*o + xi).max(0.0);
            }
        }
        (out, h_out)
    }
}

#[derive(Debug, Clone)]
struct FcmFrontEnd {
    conv1: Vec<f32>, // [32, 1, 3, 3]
    bn1: EvalBatchNorm,
    blocks: [BasicResBlock; 4],
    conv2: Vec<f32>, // [32, 32, 3, 3]
    bn2: EvalBatchNorm,
}

impl FcmFrontEnd {
    fn from_map(map: &HashMap<String, CampTensor>) -> Result<Self> {
        let conv1 = get_conv2d(
            map,
            &[
                "head.conv1.weight".to_owned(),
                "campplus.head.conv1.weight".to_owned(),
            ],
            CAMP_M_CHANNELS,
            1,
            3,
            3,
        )?;
        let bn1 = EvalBatchNorm::from_map(
            map,
            &["head.bn1".to_owned(), "campplus.head.bn1".to_owned()],
            CAMP_M_CHANNELS,
            true,
            true,
        )?;
        let blocks = [
            BasicResBlock::from_map(map, "head.layer1.0", "campplus.head.layer1.0", 32, 2)?,
            BasicResBlock::from_map(map, "head.layer1.1", "campplus.head.layer1.1", 32, 1)?,
            BasicResBlock::from_map(map, "head.layer2.0", "campplus.head.layer2.0", 32, 2)?,
            BasicResBlock::from_map(map, "head.layer2.1", "campplus.head.layer2.1", 32, 1)?,
        ];
        let conv2 = get_conv2d(
            map,
            &[
                "head.conv2.weight".to_owned(),
                "campplus.head.conv2.weight".to_owned(),
            ],
            CAMP_M_CHANNELS,
            CAMP_M_CHANNELS,
            3,
            3,
        )?;
        let bn2 = EvalBatchNorm::from_map(
            map,
            &["head.bn2".to_owned(), "campplus.head.bn2".to_owned()],
            CAMP_M_CHANNELS,
            true,
            true,
        )?;
        Ok(Self {
            conv1,
            bn1,
            blocks,
            conv2,
            bn2,
        })
    }

    /// Input fbank `[T, 80]` -> output `[T, 320]`.
    fn forward(&self, fbank_t80: &[f32], t: usize) -> Vec<f32> {
        // Transpose [T, 80] -> [H=80, W=T, C=1]
        let mut x = vec![0.0_f32; CAMP_FEAT_DIM * t];
        for ti in 0..t {
            for f in 0..CAMP_FEAT_DIM {
                x[f * t + ti] = fbank_t80[ti * CAMP_FEAT_DIM + f];
            }
        }
        let mut cur = conv2d_hwc(&x, &self.conv1, CAMP_FEAT_DIM, t, 1, 32, 3, 3, 1, 1, 1, 1);
        self.bn1.apply_last_dim(&mut cur);
        let mut h = CAMP_FEAT_DIM;
        for blk in &self.blocks {
            let (next, nh) = blk.forward(&cur, h, t);
            cur = next;
            h = nh;
        }
        let h_final = (h + 2 - 3) / 2 + 1;
        let mut last = conv2d_hwc(&cur, &self.conv2, h, t, 32, 32, 3, 3, 2, 1, 1, 1);
        self.bn2.apply_last_dim(&mut last);

        // Flatten [H_final=10, W=T, C=32] -> [T, C*H_final = 320] (channel-major per PyTorch).
        let mut out = vec![0.0_f32; t * CAMP_FCM_OUT_CHANNELS];
        for ti in 0..t {
            for ci in 0..CAMP_M_CHANNELS {
                for hi in 0..h_final {
                    let src = (hi * t + ti) * CAMP_M_CHANNELS + ci;
                    let dst = ti * CAMP_FCM_OUT_CHANNELS + ci * h_final + hi;
                    out[dst] = last[src];
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct CamLayer {
    linear_local: Vec<f32>, // [out, bn, k]
    linear1_w: Vec<f32>,    // [bn/2, bn]
    linear1_b: Vec<f32>,    // [bn/2]
    linear2_w: Vec<f32>,    // [out, bn/2]
    linear2_b: Vec<f32>,    // [out]
    bn_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    dilation: usize,
}

impl CamLayer {
    fn from_map(
        map: &HashMap<String, CampTensor>,
        pt_pfx: &str,
        mlx_pfx: &str,
        bn_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<Self> {
        let reduced = bn_ch / 2;
        Ok(Self {
            linear_local: get_conv1d(
                map,
                &[
                    format!("{pt_pfx}.linear_local.weight"),
                    format!("{mlx_pfx}.linear_local.weight"),
                ],
                out_ch,
                bn_ch,
                kernel_size,
            )?,
            linear1_w: get_conv1d(
                map,
                &[
                    format!("{pt_pfx}.linear1.weight"),
                    format!("{mlx_pfx}.linear1.weight"),
                ],
                reduced,
                bn_ch,
                1,
            )?,
            linear1_b: get_1d_any(
                map,
                &[
                    format!("{pt_pfx}.linear1.bias"),
                    format!("{mlx_pfx}.linear1.bias"),
                ],
                reduced,
            )?,
            linear2_w: get_conv1d(
                map,
                &[
                    format!("{pt_pfx}.linear2.weight"),
                    format!("{mlx_pfx}.linear2.weight"),
                ],
                out_ch,
                reduced,
                1,
            )?,
            linear2_b: get_1d_any(
                map,
                &[
                    format!("{pt_pfx}.linear2.bias"),
                    format!("{mlx_pfx}.linear2.bias"),
                ],
                out_ch,
            )?,
            bn_ch,
            out_ch,
            kernel_size,
            dilation,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, x_tc: &[f32], t: usize) -> Vec<f32> {
        let pad = ((self.kernel_size - 1) / 2) * self.dilation;
        let mut y_local = conv1d_tc(
            x_tc,
            &self.linear_local,
            t,
            self.bn_ch,
            self.out_ch,
            self.kernel_size,
            1,
            self.dilation,
            pad,
        );

        // Global mean + 100-frame segment mean context pooling
        let mut global_mean = vec![0.0_f32; self.bn_ch];
        for row in x_tc.chunks_exact(self.bn_ch) {
            for (g, &v) in global_mean.iter_mut().zip(row) {
                *g += v;
            }
        }
        let inv_t = 1.0_f32 / (t as f32);
        for g in &mut global_mean {
            *g *= inv_t;
        }

        let mut ctx = vec![0.0_f32; t * self.bn_ch];
        for seg_start in (0..t).step_by(CAMP_SEG_LEN) {
            let seg_end = (seg_start + CAMP_SEG_LEN).min(t);
            let inv_seg = 1.0_f32 / ((seg_end - seg_start) as f32);
            let mut seg_mean = vec![0.0_f32; self.bn_ch];
            for ti in seg_start..seg_end {
                let row = &x_tc[ti * self.bn_ch..(ti + 1) * self.bn_ch];
                for (s, &v) in seg_mean.iter_mut().zip(row) {
                    *s += v;
                }
            }
            for (s, &g) in seg_mean.iter_mut().zip(&global_mean) {
                *s = (*s) * inv_seg + g;
            }
            for ti in seg_start..seg_end {
                ctx[ti * self.bn_ch..(ti + 1) * self.bn_ch].copy_from_slice(&seg_mean);
            }
        }

        let reduced = self.bn_ch / 2;
        let mut mid = linear_tc(
            &ctx,
            &self.linear1_w,
            Some(&self.linear1_b),
            t,
            self.bn_ch,
            reduced,
        );
        for v in &mut mid {
            *v = v.max(0.0);
        }
        let gate = linear_tc(
            &mid,
            &self.linear2_w,
            Some(&self.linear2_b),
            t,
            reduced,
            self.out_ch,
        );
        for (y, &g) in y_local.iter_mut().zip(&gate) {
            let sig = 1.0_f32 / (1.0_f32 + (-g).exp());
            *y *= sig;
        }
        y_local
    }
}

#[derive(Debug, Clone)]
struct CamDenseLayer {
    in_ch: usize,
    bn_ch: usize,
    nonlinear1: EvalBatchNorm,
    linear1_w: Vec<f32>, // [bn_ch, in_ch]
    nonlinear2: EvalBatchNorm,
    cam: CamLayer,
}

impl CamDenseLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_map(
        map: &HashMap<String, CampTensor>,
        pt_pfx: &str,
        mlx_pfx: &str,
        in_ch: usize,
        out_ch: usize,
        bn_ch: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<Self> {
        Ok(Self {
            in_ch,
            bn_ch,
            nonlinear1: EvalBatchNorm::from_map(
                map,
                &[
                    format!("{pt_pfx}.nonlinear1.batchnorm"),
                    format!("{mlx_pfx}.nonlinear1.0"),
                ],
                in_ch,
                true,
                true,
            )?,
            linear1_w: get_conv1d(
                map,
                &[
                    format!("{pt_pfx}.linear1.weight"),
                    format!("{mlx_pfx}.linear1.weight"),
                ],
                bn_ch,
                in_ch,
                1,
            )?,
            nonlinear2: EvalBatchNorm::from_map(
                map,
                &[
                    format!("{pt_pfx}.nonlinear2.batchnorm"),
                    format!("{mlx_pfx}.nonlinear2.0"),
                ],
                bn_ch,
                true,
                true,
            )?,
            cam: CamLayer::from_map(
                map,
                &format!("{pt_pfx}.cam_layer"),
                &format!("{mlx_pfx}.cam_layer"),
                bn_ch,
                out_ch,
                kernel_size,
                dilation,
            )?,
        })
    }

    fn forward(&self, x_tc: &[f32], t: usize) -> Vec<f32> {
        let mut h1 = x_tc.to_vec();
        self.nonlinear1.apply_last_dim(&mut h1);
        let mut h2 = linear_tc(&h1, &self.linear1_w, None, t, self.in_ch, self.bn_ch);
        self.nonlinear2.apply_last_dim(&mut h2);
        self.cam.forward(&h2, t)
    }
}

#[derive(Debug, Clone)]
struct TransitLayer {
    in_ch: usize,
    out_ch: usize,
    nonlinear: EvalBatchNorm,
    linear_w: Vec<f32>,
}

/// Portable `CAMPPlus` speaker encoder producing 192-dim L2-normalized embeddings.
#[derive(Debug, Clone)]
pub struct CampPlus {
    head: FcmFrontEnd,
    tdnn_w: Vec<f32>,
    tdnn_bn: EvalBatchNorm,
    stages: Vec<(Vec<CamDenseLayer>, TransitLayer)>,
    out_bn: EvalBatchNorm,
    final_ch: usize,
    dense_w: Vec<f32>,
    dense_bn: EvalBatchNorm,
}

impl CampPlus {
    /// Constructs a [`CampPlus`] instance from an in-memory FP32 tensor map.
    ///
    /// Accepts both PyTorch/IndexTTS (`head.*`/`xvector.*`) and MLX/CosyVoice3 (`campplus.*`)
    /// tensor names and automatically normalizes Conv1d/Conv2d weight layouts.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if any required tensor is missing or has an invalid
    /// shape.
    pub fn from_tensors(map: &HashMap<String, CampTensor>) -> Result<Self> {
        let head = FcmFrontEnd::from_map(map)?;
        let tdnn_w = get_conv1d(
            map,
            &[
                "xvector.tdnn.linear.weight".to_owned(),
                "campplus.tdnn.linear.weight".to_owned(),
            ],
            CAMP_INIT_CHANNELS,
            CAMP_FCM_OUT_CHANNELS,
            5,
        )?;
        let tdnn_bn = EvalBatchNorm::from_map(
            map,
            &[
                "xvector.tdnn.nonlinear.batchnorm".to_owned(),
                "campplus.tdnn.nonlinear.0".to_owned(),
            ],
            CAMP_INIT_CHANNELS,
            true,
            true,
        )?;

        let mut ch = CAMP_INIT_CHANNELS;
        let mut stages = Vec::with_capacity(CAMP_BLOCK_LAYERS.len());
        for (idx, ((&num_layers, &k), &d)) in CAMP_BLOCK_LAYERS
            .iter()
            .zip(CAMP_BLOCK_KERNELS.iter())
            .zip(CAMP_BLOCK_DILATIONS.iter())
            .enumerate()
        {
            let mut layers = Vec::with_capacity(num_layers);
            for li in 0..num_layers {
                let pt_pfx = format!("xvector.block{}.tdnnd{}", idx + 1, li + 1);
                let mlx_pfx = format!("campplus.blocks.{idx}.layers.{li}");
                layers.push(CamDenseLayer::from_map(
                    map,
                    &pt_pfx,
                    &mlx_pfx,
                    ch,
                    CAMP_GROWTH_RATE,
                    CAMP_BN_CHANNELS,
                    k,
                    d,
                )?);
                ch += CAMP_GROWTH_RATE;
            }
            let out_ch = ch / 2;
            let transit = TransitLayer {
                in_ch: ch,
                out_ch,
                nonlinear: EvalBatchNorm::from_map(
                    map,
                    &[
                        format!("xvector.transit{}.nonlinear.batchnorm", idx + 1),
                        format!("campplus.transits.{idx}.nonlinear.0"),
                    ],
                    ch,
                    true,
                    true,
                )?,
                linear_w: get_conv1d(
                    map,
                    &[
                        format!("xvector.transit{}.linear.weight", idx + 1),
                        format!("campplus.transits.{idx}.linear.weight"),
                    ],
                    out_ch,
                    ch,
                    1,
                )?,
            };
            ch = out_ch;
            stages.push((layers, transit));
        }

        let out_bn = EvalBatchNorm::from_map(
            map,
            &[
                "xvector.out_nonlinear.batchnorm".to_owned(),
                "campplus.out_nonlinear.0".to_owned(),
            ],
            ch,
            true,
            true,
        )?;
        let dense_w = get_conv1d(
            map,
            &[
                "xvector.dense.linear.weight".to_owned(),
                "campplus.dense.linear.weight".to_owned(),
            ],
            CAMP_EMB_DIM,
            ch * 2,
            1,
        )?;
        let dense_bn = EvalBatchNorm::from_map(
            map,
            &[
                "xvector.dense.nonlinear.batchnorm".to_owned(),
                "campplus.dense.nonlinear.0".to_owned(),
            ],
            CAMP_EMB_DIM,
            false,
            false,
        )?;

        Ok(Self {
            head,
            tdnn_w,
            tdnn_bn,
            stages,
            out_bn,
            final_ch: ch,
            dense_w,
            dense_bn,
        })
    }

    /// Extracts a 192-dim speaker embedding directly from 16 kHz mono PCM samples.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `audio_16k` is too short or non-finite.
    pub fn embed_audio_16k(&self, audio_16k: &[f32]) -> Result<[f32; CAMP_EMB_DIM]> {
        let fb = campplus_fbank(audio_16k)?;
        self.forward_fbank(&fb.data, fb.num_frames)
    }

    /// Encodes `[num_frames, 80]` Kaldi filterbank features into a 192-dim speaker embedding.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_frames < 4` or buffer length mismatches.
    #[allow(clippy::cast_precision_loss)]
    pub fn forward_fbank(
        &self,
        fbank_t80: &[f32],
        num_frames: usize,
    ) -> Result<[f32; CAMP_EMB_DIM]> {
        if num_frames < 4 || fbank_t80.len() != num_frames * CAMP_FEAT_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: "CampPlus::forward_fbank",
                reason: format!(
                    "expected [T>=4, 80] fbank, got T={num_frames} len={}",
                    fbank_t80.len()
                ),
            });
        }

        let fcm = self.head.forward(fbank_t80, num_frames);
        let t_tdnn = (num_frames + 4 - 5) / 2 + 1;
        let mut cur = conv1d_tc(
            &fcm,
            &self.tdnn_w,
            num_frames,
            CAMP_FCM_OUT_CHANNELS,
            CAMP_INIT_CHANNELS,
            5,
            2,
            1,
            2,
        );
        self.tdnn_bn.apply_last_dim(&mut cur);

        let mut ch = CAMP_INIT_CHANNELS;
        for (layers, transit) in &self.stages {
            for layer in layers {
                let y = layer.forward(&cur, t_tdnn);
                let next_ch = ch + CAMP_GROWTH_RATE;
                let mut cat = vec![0.0_f32; t_tdnn * next_ch];
                for ti in 0..t_tdnn {
                    let dst = &mut cat[ti * next_ch..(ti + 1) * next_ch];
                    dst[..ch].copy_from_slice(&cur[ti * ch..(ti + 1) * ch]);
                    dst[ch..]
                        .copy_from_slice(&y[ti * CAMP_GROWTH_RATE..(ti + 1) * CAMP_GROWTH_RATE]);
                }
                cur = cat;
                ch = next_ch;
            }
            transit.nonlinear.apply_last_dim(&mut cur);
            cur = linear_tc(
                &cur,
                &transit.linear_w,
                None,
                t_tdnn,
                transit.in_ch,
                transit.out_ch,
            );
            ch = transit.out_ch;
        }

        self.out_bn.apply_last_dim(&mut cur);

        // Unbiased StatsPool (ddof = 1) -> [2 * final_ch]
        let mut stats = vec![0.0_f32; self.final_ch * 2];
        let t_f = t_tdnn as f64;
        let denom = if t_tdnn > 1 { (t_tdnn - 1) as f64 } else { 1.0 };
        for ci in 0..self.final_ch {
            let mut sum = 0.0_f64;
            for ti in 0..t_tdnn {
                sum += f64::from(cur[ti * self.final_ch + ci]);
            }
            let mean = sum / t_f;
            let mut sq = 0.0_f64;
            for ti in 0..t_tdnn {
                let d = f64::from(cur[ti * self.final_ch + ci]) - mean;
                sq += d * d;
            }
            let std = (sq / denom + 1e-12).sqrt();
            #[allow(clippy::cast_possible_truncation)]
            {
                stats[ci] = mean as f32;
                stats[self.final_ch + ci] = std as f32;
            }
        }

        let mut emb = linear_tc(
            &stats,
            &self.dense_w,
            None,
            1,
            self.final_ch * 2,
            CAMP_EMB_DIM,
        );
        self.dense_bn.apply_last_dim(&mut emb);

        let mut out = [0.0_f32; CAMP_EMB_DIM];
        out.copy_from_slice(&emb[..CAMP_EMB_DIM]);
        Ok(out)
    }

    /// Returns an L2-normalized copy of a raw 192-dim speaker embedding.
    #[must_use]
    pub fn l2_normalize(emb: &[f32; CAMP_EMB_DIM]) -> [f32; CAMP_EMB_DIM] {
        let norm_sq: f64 = emb.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = if norm_sq > 1e-24 {
            1.0 / norm_sq.sqrt()
        } else {
            0.0
        };
        let mut out = [0.0_f32; CAMP_EMB_DIM];
        for (dst, &v) in out.iter_mut().zip(emb.iter()) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = (f64::from(v) * inv) as f32;
            }
        }
        out
    }
}

fn get_1d<'a>(map: &'a HashMap<String, CampTensor>, key: &str, len: usize) -> Result<&'a [f32]> {
    let t = map.get(key).ok_or_else(|| BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing tensor {key}"),
    })?;
    if t.shape != [len] || t.data.len() != len {
        return Err(BackendError::InvalidArgs {
            kernel: "CampPlus",
            reason: format!("tensor {key} expected shape [{len}], got {:?}", t.shape),
        });
    }
    Ok(&t.data)
}

fn get_1d_any(map: &HashMap<String, CampTensor>, keys: &[String], len: usize) -> Result<Vec<f32>> {
    for k in keys {
        if let Some(t) = map.get(k) {
            if t.shape == [len] && t.data.len() == len {
                return Ok(t.data.clone());
            }
            return Err(BackendError::InvalidArgs {
                kernel: "CampPlus",
                reason: format!("tensor {k} expected shape [{len}], got {:?}", t.shape),
            });
        }
    }
    Err(BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing 1D tensor from {:?}", keys),
    })
}

/// Loads a Conv1d weight and normalizes to PyTorch `[C_out, C_in, K]` layout.
fn get_conv1d(
    map: &HashMap<String, CampTensor>,
    keys: &[String],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<Vec<f32>> {
    for key in keys {
        if let Some(t) = map.get(key) {
            if t.shape == [c_out, c_in, k] {
                return Ok(t.data.clone());
            }
            if t.shape == [c_out, k, c_in] {
                // MLX [O, K, I] -> [O, I, K]
                let mut out = vec![0.0_f32; c_out * c_in * k];
                for o in 0..c_out {
                    for ki in 0..k {
                        for i in 0..c_in {
                            out[(o * c_in + i) * k + ki] = t.data[(o * k + ki) * c_in + i];
                        }
                    }
                }
                return Ok(out);
            }
            if k == 1 && t.shape == [c_out, c_in] {
                return Ok(t.data.clone());
            }
            return Err(BackendError::InvalidArgs {
                kernel: "CampPlus",
                reason: format!(
                    "tensor {key} expected [{c_out},{c_in},{k}] or [{c_out},{k},{c_in}], got {:?}",
                    t.shape
                ),
            });
        }
    }
    Err(BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing Conv1d tensor from {:?}", keys),
    })
}

/// Loads a Conv2d weight and normalizes to PyTorch `[C_out, C_in, KH, KW]` layout.
fn get_conv2d(
    map: &HashMap<String, CampTensor>,
    keys: &[String],
    c_out: usize,
    c_in: usize,
    kh: usize,
    kw: usize,
) -> Result<Vec<f32>> {
    for key in keys {
        if let Some(t) = map.get(key) {
            if t.shape == [c_out, c_in, kh, kw] {
                return Ok(t.data.clone());
            }
            if t.shape == [c_out, kh, kw, c_in] {
                // MLX [O, KH, KW, I] -> [O, I, KH, KW]
                let mut out = vec![0.0_f32; c_out * c_in * kh * kw];
                for o in 0..c_out {
                    for r in 0..kh {
                        for c in 0..kw {
                            for i in 0..c_in {
                                out[((o * c_in + i) * kh + r) * kw + c] =
                                    t.data[((o * kh + r) * kw + c) * c_in + i];
                            }
                        }
                    }
                }
                return Ok(out);
            }
            return Err(BackendError::InvalidArgs {
                kernel: "CampPlus",
                reason: format!(
                    "tensor {key} expected [{c_out},{c_in},{kh},{kw}] or \
                     [{c_out},{kh},{kw},{c_in}], got {:?}",
                    t.shape
                ),
            });
        }
    }
    Err(BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing Conv2d tensor from {:?}", keys),
    })
}

#[allow(clippy::too_many_arguments)]
fn conv2d_hwc(
    x: &[f32], // [H, W, C_in]
    w: &[f32], // [C_out, C_in, KH, KW]
    h_in: usize,
    w_in: usize,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> Vec<f32> {
    let h_out = (h_in + 2 * pad_h - kh) / stride_h + 1;
    let w_out = (w_in + 2 * pad_w - kw) / stride_w + 1;
    let mut out = vec![0.0_f32; h_out * w_out * c_out];
    for ho in 0..h_out {
        for wo in 0..w_out {
            let dst_base = (ho * w_out + wo) * c_out;
            for oc in 0..c_out {
                let mut acc = 0.0_f32;
                let w_oc = oc * c_in * kh * kw;
                for r in 0..kh {
                    let hi = (ho * stride_h + r).wrapping_sub(pad_h);
                    if hi >= h_in {
                        continue;
                    }
                    for c in 0..kw {
                        let wi = (wo * stride_w + c).wrapping_sub(pad_w);
                        if wi >= w_in {
                            continue;
                        }
                        let x_base = (hi * w_in + wi) * c_in;
                        for ic in 0..c_in {
                            let w_idx = w_oc + (ic * kh + r) * kw + c;
                            acc = x[x_base + ic].mul_add(w[w_idx], acc);
                        }
                    }
                }
                out[dst_base + oc] = acc;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv1d_tc(
    x: &[f32], // [T, C_in]
    w: &[f32], // [C_out, C_in, K]
    t_in: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
) -> Vec<f32> {
    let t_out = (t_in + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
    let mut out = vec![0.0_f32; t_out * c_out];
    for to in 0..t_out {
        let dst_base = to * c_out;
        for oc in 0..c_out {
            let mut acc = 0.0_f32;
            let w_oc = oc * c_in * k;
            for ki in 0..k {
                let ti = (to * stride + ki * dilation).wrapping_sub(pad);
                if ti >= t_in {
                    continue;
                }
                let x_base = ti * c_in;
                for ic in 0..c_in {
                    acc = x[x_base + ic].mul_add(w[w_oc + ic * k + ki], acc);
                }
            }
            out[dst_base + oc] = acc;
        }
    }
    out
}

fn linear_tc(
    x: &[f32],         // [T, C_in]
    w: &[f32],         // [C_out, C_in]
    b: Option<&[f32]>, // [C_out]
    t: usize,
    c_in: usize,
    c_out: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * c_out];
    for ti in 0..t {
        let x_row = &x[ti * c_in..(ti + 1) * c_in];
        let dst = &mut out[ti * c_out..(ti + 1) * c_out];
        for oc in 0..c_out {
            let mut acc = b.map_or(0.0_f32, |bias| bias[oc]);
            let w_row = &w[oc * c_in..(oc + 1) * c_in];
            for (&xv, &wv) in x_row.iter().zip(w_row) {
                acc = xv.mul_add(wv, acc);
            }
            dst[oc] = acc;
        }
    }
    out
}
