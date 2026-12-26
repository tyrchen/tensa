//! `BigVGANv2` neural vocoder (`raw/bigvgan.safetensors`) running on native Apple Metal
//! with fused anti-aliased `Kaiser-Sinc + SnakeBeta` kernels and direct FP32
//! `ConvTranspose1d` / `Conv1d` (no MLX phase-decomposition or 16-channel padding workarounds).
//!
//! Converts `[B, 80, T_mel]` Mel spectrograms into `[B, 1, 256 * T_mel]` (or `[256 * T_mel]`)
//! 22.05 kHz audio waveforms.

use std::{path::Path, sync::Arc};

use crate::{
    core::{
        error::{IndexTtsError, Result},
        models::{
            CoreMetal, FilteredWeights, ModelWeightKind, SafeTensorsLoader, Tensor,
            metal::metal_err,
        },
    },
    metal_runtime::{BufferSlice, CommandBatch, MetalBuffer, ScratchArena, ops::BinaryOp},
};

/// Input Mel channel count (`80`).
pub const BIGVGAN_NUM_MELS: usize = 80;
/// Initial upsampling channel dimension (`1536`).
pub const BIGVGAN_UP_INIT_CH: usize = 1_536;
/// Upsampling stride rates per stage (`[4, 4, 2, 2, 2, 2]`, product = `256`).
pub const BIGVGAN_UP_RATES: [usize; 6] = [4, 4, 2, 2, 2, 2];
/// Upsampling `ConvTranspose1d` kernel sizes per stage (`[8, 8, 4, 4, 4, 4]`).
pub const BIGVGAN_UP_KERNELS: [usize; 6] = [8, 8, 4, 4, 4, 4];
/// AMP residual block kernel sizes (`[3, 7, 11]`).
pub const BIGVGAN_RES_KERNELS: [usize; 3] = [3, 7, 11];
/// AMP residual block dilation factors (`[1, 3, 5]`).
pub const BIGVGAN_RES_DILATIONS: [usize; 3] = [1, 3, 5];
/// Deduplicated Kaiser-Sinc filter tap count (`12`).
pub const BIGVGAN_FILTER_LEN: usize = 12;
/// Total hop length / temporal upsampling factor (`256`).
pub const BIGVGAN_HOP_LENGTH: usize = 256;

const SNAKE_EPS: f32 = 1e-9;

#[derive(Debug, Clone)]
struct Conv1dLayer {
    weight: Arc<MetalBuffer>,
    bias: Option<Arc<MetalBuffer>>,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    padding: i32,
    dilation: usize,
}

#[derive(Debug, Clone)]
struct ConvTranspose1dLayer {
    weight: Arc<MetalBuffer>,
    bias: Arc<MetalBuffer>,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    left_skip: usize,
}

/// Shared 12-tap Kaiser-Sinc filter buffers reused across every stage and channel count.
#[derive(Debug, Clone)]
#[allow(clippy::struct_field_names)]
struct SharedKaiserFilters {
    w_up_even: Arc<MetalBuffer>,
    w_up_odd: Arc<MetalBuffer>,
    w_dn: Arc<MetalBuffer>,
}

impl SharedKaiserFilters {
    fn new(rt: &CoreMetal, base_filter_12: &[f32]) -> Result<Self> {
        let half_len = BIGVGAN_FILTER_LEN / 2;
        let mut up_12 = [0.0_f32; BIGVGAN_FILTER_LEN];
        for (dst, &src) in up_12.iter_mut().zip(base_filter_12.iter().rev()) {
            *dst = 2.0_f32 * src;
        }
        let mut up_even = [0.0_f32; BIGVGAN_FILTER_LEN / 2];
        let mut up_odd = [0.0_f32; BIGVGAN_FILTER_LEN / 2];
        for idx in 0..half_len {
            if let Some(&ev) = up_12.get(2 * idx)
                && let Some(slot) = up_even.get_mut(idx)
            {
                *slot = ev;
            }
            if let Some(&od) = up_12.get(2 * idx + 1)
                && let Some(slot) = up_odd.get_mut(idx)
            {
                *slot = od;
            }
        }
        Ok(Self {
            w_up_even: Arc::new(rt.ctx.buffer_from_slice(&up_even).map_err(metal_err)?),
            w_up_odd: Arc::new(rt.ctx.buffer_from_slice(&up_odd).map_err(metal_err)?),
            w_dn: Arc::new(
                rt.ctx
                    .buffer_from_slice(base_filter_12)
                    .map_err(metal_err)?,
            ),
        })
    }
}

/// Anti-aliased `Activation1d(SnakeBeta)`: fused 2x Kaiser-Sinc upsample + `SnakeBeta` -> 2x
/// Kaiser-Sinc downsample.
#[derive(Debug, Clone)]
struct Activation1d {
    exp_alpha: Arc<MetalBuffer>,
    inv_beta: Arc<MetalBuffer>,
    channels: usize,
}

impl Activation1d {
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        channels: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        let alpha_t = weights
            .tensors
            .get(&format!("{prefix}.act.alpha"))
            .ok_or_else(|| {
                IndexTtsError::weight_load(format!("{prefix}.act.alpha"), "missing alpha")
            })?;
        let beta_t = weights
            .tensors
            .get(&format!("{prefix}.act.beta"))
            .ok_or_else(|| {
                IndexTtsError::weight_load(format!("{prefix}.act.beta"), "missing beta")
            })?;
        if alpha_t.shape != [channels] || beta_t.shape != [channels] {
            return Err(IndexTtsError::weight_load(
                format!("{prefix}.act"),
                format!(
                    "expected [{channels}], got {:?} / {:?}",
                    alpha_t.shape, beta_t.shape
                ),
            ));
        }
        let exp_alpha_vals: Vec<f32> = alpha_t.as_f32()?.iter().map(|&v| v.exp()).collect();
        let inv_beta_vals: Vec<f32> = beta_t
            .as_f32()?
            .iter()
            .map(|&v| 1.0_f32 / (v.exp() + SNAKE_EPS))
            .collect();
        Ok(Self {
            exp_alpha: Arc::new(
                rt.ctx
                    .buffer_from_slice(&exp_alpha_vals)
                    .map_err(metal_err)?,
            ),
            inv_beta: Arc::new(
                rt.ctx
                    .buffer_from_slice(&inv_beta_vals)
                    .map_err(metal_err)?,
            ),
            channels,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        filters: &SharedKaiserFilters,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) {
        rt.audio.kaiser_act1d_f32(
            batch,
            x,
            filters.w_up_even.as_slice(),
            filters.w_up_odd.as_slice(),
            filters.w_dn.as_slice(),
            self.exp_alpha.as_slice(),
            self.inv_beta.as_slice(),
            dst,
            b,
            t,
            self.channels,
        );
    }
}

#[derive(Debug, Clone)]
struct AmpBlock1 {
    branches: Vec<(Activation1d, Conv1dLayer, Activation1d, Conv1dLayer)>,
}

impl AmpBlock1 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        channels: usize,
        kernel_size: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        let k_i32 = kernel_size as i32;
        let mut branches = Vec::with_capacity(BIGVGAN_RES_DILATIONS.len());
        for (idx, &dil) in BIGVGAN_RES_DILATIONS.iter().enumerate() {
            let d_i32 = dil as i32;
            let pad_d = (k_i32 * d_i32 - d_i32) / 2;
            let pad_1 = (k_i32 - 1) / 2;

            let act1 = Activation1d::from_weights(
                weights,
                &format!("{prefix}.activations.{}", 2 * idx),
                channels,
                rt,
            )?;
            let conv1 = Conv1dLayer {
                weight: weights.tensor_metal_shaped(
                    &format!("{prefix}.convs1.{idx}.weight"),
                    &[channels, kernel_size, channels],
                    rt,
                )?,
                bias: Some(weights.tensor_metal_shaped(
                    &format!("{prefix}.convs1.{idx}.bias"),
                    &[channels],
                    rt,
                )?),
                c_in: channels,
                c_out: channels,
                kernel_size,
                padding: pad_d,
                dilation: dil,
            };

            let act2 = Activation1d::from_weights(
                weights,
                &format!("{prefix}.activations.{}", 2 * idx + 1),
                channels,
                rt,
            )?;
            let conv2 = Conv1dLayer {
                weight: weights.tensor_metal_shaped(
                    &format!("{prefix}.convs2.{idx}.weight"),
                    &[channels, kernel_size, channels],
                    rt,
                )?,
                bias: Some(weights.tensor_metal_shaped(
                    &format!("{prefix}.convs2.{idx}.bias"),
                    &[channels],
                    rt,
                )?),
                c_in: channels,
                c_out: channels,
                kernel_size,
                padding: pad_1,
                dilation: 1,
            };

            branches.push((act1, conv1, act2, conv2));
        }

        Ok(Self { branches })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        filters: &SharedKaiserFilters,
        x_in: BufferSlice<'_>,
        h_buf: BufferSlice<'_>,
        xt_a: BufferSlice<'_>,
        xt_b: BufferSlice<'_>,
        b: usize,
        t: usize,
        channels: usize,
    ) {
        let count = b * t * channels;
        rt.ops.copy_f32(batch, x_in, h_buf, count);
        for (act1, conv1, act2, conv2) in &self.branches {
            act1.encode(rt, batch, filters, h_buf, xt_a, b, t);
            rt.audio.conv1d_f32(
                batch,
                xt_a,
                conv1.weight.as_slice(),
                conv1.bias.as_deref().map(MetalBuffer::as_slice),
                xt_b,
                b,
                t,
                t,
                conv1.c_in,
                conv1.c_out,
                conv1.kernel_size,
                1,
                conv1.dilation,
                conv1.padding,
                1,
            );
            act2.encode(rt, batch, filters, xt_b, xt_a, b, t);
            rt.audio.conv1d_f32(
                batch,
                xt_a,
                conv2.weight.as_slice(),
                conv2.bias.as_deref().map(MetalBuffer::as_slice),
                xt_b,
                b,
                t,
                t,
                conv2.c_in,
                conv2.c_out,
                conv2.kernel_size,
                1,
                conv2.dilation,
                conv2.padding,
                1,
            );
            rt.ops
                .binary_f32(batch, h_buf, xt_b, h_buf, count, BinaryOp::Add, 1.0);
        }
    }
}

#[derive(Debug, Clone)]
struct UpsampleStage {
    up: ConvTranspose1dLayer,
    resblocks: Vec<AmpBlock1>,
}

/// `BigVGANv2` neural vocoder (`raw/bigvgan.safetensors`) running on native Apple Metal.
#[derive(Debug, Clone)]
pub struct BigVgan {
    rt: Arc<CoreMetal>,
    filters: SharedKaiserFilters,
    conv_pre: Conv1dLayer,
    stages: Vec<UpsampleStage>,
    act_post: Activation1d,
    conv_post: Conv1dLayer,
}

impl BigVgan {
    /// Constructs a [`BigVgan`] vocoder from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required tensor or Kaiser-Sinc buffer is
    /// missing or malformed.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let filter_tensor = weights.buffers.get("_kaiser_sinc_filter").ok_or_else(|| {
            IndexTtsError::weight_load(
                "raw/bigvgan.safetensors",
                "missing deduplicated `_kaiser_sinc_filter` buffer",
            )
        })?;
        let filter_slice = filter_tensor.as_f32()?;
        if filter_slice.len() != BIGVGAN_FILTER_LEN {
            return Err(IndexTtsError::weight_load(
                "_kaiser_sinc_filter",
                format!(
                    "expected {} filter taps, got {}",
                    BIGVGAN_FILTER_LEN,
                    filter_slice.len()
                ),
            ));
        }
        let filters = SharedKaiserFilters::new(&rt, filter_slice)?;

        let conv_pre = Conv1dLayer {
            weight: weights.tensor_metal_shaped(
                "conv_pre.weight",
                &[BIGVGAN_UP_INIT_CH, 7, BIGVGAN_NUM_MELS],
                &rt,
            )?,
            bias: Some(weights.tensor_metal_shaped("conv_pre.bias", &[BIGVGAN_UP_INIT_CH], &rt)?),
            c_in: BIGVGAN_NUM_MELS,
            c_out: BIGVGAN_UP_INIT_CH,
            kernel_size: 7,
            padding: 3,
            dilation: 1,
        };

        let mut stages = Vec::with_capacity(BIGVGAN_UP_RATES.len());
        let mut ch = BIGVGAN_UP_INIT_CH;
        for (stage_idx, (&rate, &up_k)) in BIGVGAN_UP_RATES
            .iter()
            .zip(BIGVGAN_UP_KERNELS.iter())
            .enumerate()
        {
            let ch_out = ch / 2;
            let up = ConvTranspose1dLayer {
                weight: weights.tensor_metal_shaped(
                    &format!("ups.{stage_idx}.weight"),
                    &[ch_out, up_k, ch],
                    &rt,
                )?,
                bias: weights.tensor_metal_shaped(
                    &format!("ups.{stage_idx}.bias"),
                    &[ch_out],
                    &rt,
                )?,
                c_in: ch,
                c_out: ch_out,
                kernel_size: up_k,
                stride: rate,
                left_skip: (up_k - rate) / 2,
            };

            let mut resblocks = Vec::with_capacity(BIGVGAN_RES_KERNELS.len());
            for (k_idx, &res_k) in BIGVGAN_RES_KERNELS.iter().enumerate() {
                let rb_idx = stage_idx * BIGVGAN_RES_KERNELS.len() + k_idx;
                resblocks.push(AmpBlock1::from_weights(
                    weights,
                    &format!("resblocks.{rb_idx}"),
                    ch_out,
                    res_k,
                    &rt,
                )?);
            }

            stages.push(UpsampleStage { up, resblocks });
            ch = ch_out;
        }

        let act_post = Activation1d::from_weights(weights, "activation_post", ch, &rt)?;
        let post_b = if let Some(b) = weights.tensors.get("conv_post.bias") {
            Some(b.to_metal_buffer(&rt)?)
        } else {
            None
        };
        let conv_post = Conv1dLayer {
            weight: weights.tensor_metal_shaped("conv_post.weight", &[1, 7, ch], &rt)?,
            bias: post_b,
            c_in: ch,
            c_out: 1,
            kernel_size: 7,
            padding: 3,
            dilation: 1,
        };

        Ok(Self {
            rt,
            filters,
            conv_pre,
            stages,
            act_post,
            conv_post,
        })
    }

    /// Loads [`BigVgan`] weights from `raw/bigvgan.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::BigVgan, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of upsampling stages (`6`).
    #[must_use]
    pub fn num_stages(&self) -> usize {
        self.stages.len()
    }

    /// Synthesizes a `[B, 1, 256 * T_mel]` audio waveform tensor from a `[B, 80, T_mel]` Mel
    /// spectrogram using native Metal `ConvTranspose1d` and fused `Kaiser-Sinc + SnakeBeta`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `mel` is not 3D `[B, 80, T_mel]` with `T_mel > 0`,
    /// or [`IndexTtsError::Mlx`] if GPU execution fails.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        if mel.ndim() != 3 || mel.dim(1) != BIGVGAN_NUM_MELS || mel.dim(2) == 0 {
            return Err(IndexTtsError::validation(
                "mel",
                format!("expected [B, 80, T_mel], got shape {:?}", mel.shape()),
            ));
        }
        let b = mel.dim(0);
        let t_mel = mel.dim(2);

        // Peak stage tensor size is at stage 5 (256 * T_mel * 24 = 6144 * T_mel floats).
        // Allocate one reusable ping-pong scratch arena (6 stage-sized slots: ping, pong,
        // up_out, rb_h, xt_a, xt_b — zero 2*T*C up_scratch needed with fused kaiser_act1d_f32!)
        // and execute the entire 6-stage vocoder in ONE single CommandBatch!
        let max_tc = b * t_mel * BIGVGAN_HOP_LENGTH * 24;
        let arena_bytes = (max_tc * 6 * 4).saturating_add(64 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;

        let ping = arena.alloc_f32(max_tc)?;
        let pong = arena.alloc_f32(max_tc)?;
        let up_out_full = arena.alloc_f32(max_tc)?;
        let rb_h_full = arena.alloc_f32(max_tc)?;
        let xt_a_full = arena.alloc_f32(max_tc)?;
        let xt_b_full = arena.alloc_f32(max_tc)?;

        let final_t = t_mel * BIGVGAN_HOP_LENGTH;
        let out_samples = b * final_t;
        let out_buf = self
            .rt
            .ctx
            .alloc_buffer(out_samples * 4)
            .map_err(metal_err)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;

        // 1. Transpose mel [B, 80, T_mel] -> [B, T_mel, 80] and run conv_pre -> ping [B, T_mel,
        //    1536]
        let mel_t = xt_a_full
            .subslice(0, b * t_mel * BIGVGAN_NUM_MELS * 4)
            .map_err(metal_err)?;
        for bi in 0..b {
            let src_off = bi * BIGVGAN_NUM_MELS * t_mel * 4;
            let dst_off = bi * t_mel * BIGVGAN_NUM_MELS * 4;
            let src_sub = mel
                .as_slice()
                .subslice(src_off, BIGVGAN_NUM_MELS * t_mel * 4)
                .map_err(metal_err)?;
            let dst_sub = mel_t
                .subslice(dst_off, BIGVGAN_NUM_MELS * t_mel * 4)
                .map_err(metal_err)?;
            self.rt
                .ops
                .transpose_2d_f32(&batch, src_sub, dst_sub, BIGVGAN_NUM_MELS, t_mel);
        }
        let mut h_cur = ping
            .subslice(0, b * t_mel * BIGVGAN_UP_INIT_CH * 4)
            .map_err(metal_err)?;
        self.rt.audio.conv1d_f32(
            &batch,
            mel_t,
            self.conv_pre.weight.as_slice(),
            self.conv_pre.bias.as_deref().map(MetalBuffer::as_slice),
            h_cur,
            b,
            t_mel,
            t_mel,
            self.conv_pre.c_in,
            self.conv_pre.c_out,
            self.conv_pre.kernel_size,
            1,
            self.conv_pre.dilation,
            self.conv_pre.padding,
            1,
        );

        // 2. Six upsample + 3x AMPBlock1 stages in the same single CommandBatch
        let mut cur_t = t_mel;
        let mut cur_is_ping = true;
        let inv_num_kernels = 1.0_f32 / (BIGVGAN_RES_KERNELS.len() as f32);
        for stage in &self.stages {
            let next_t = cur_t * stage.up.stride;
            let c_out = stage.up.c_out;
            let count = b * next_t * c_out;
            let bytes = count * 4;

            let next_full = if cur_is_ping { pong } else { ping };
            let next_buf = next_full.subslice(0, bytes).map_err(metal_err)?;
            let up_out = up_out_full.subslice(0, bytes).map_err(metal_err)?;
            let rb_h = rb_h_full.subslice(0, bytes).map_err(metal_err)?;
            let xt_a = xt_a_full.subslice(0, bytes).map_err(metal_err)?;
            let xt_b = xt_b_full.subslice(0, bytes).map_err(metal_err)?;

            self.rt.audio.conv_transpose1d_f32(
                &batch,
                h_cur,
                stage.up.weight.as_slice(),
                Some(stage.up.bias.as_slice()),
                up_out,
                b,
                cur_t,
                next_t,
                stage.up.left_skip,
                stage.up.c_in,
                c_out,
                stage.up.kernel_size,
                stage.up.stride,
            );

            for (rb_idx, rb) in stage.resblocks.iter().enumerate() {
                rb.encode(
                    &self.rt,
                    &batch,
                    &self.filters,
                    up_out,
                    rb_h,
                    xt_a,
                    xt_b,
                    b,
                    next_t,
                    c_out,
                );
                if rb_idx == 0 {
                    self.rt.ops.copy_f32(&batch, rb_h, next_buf, count);
                } else {
                    self.rt.ops.binary_f32(
                        &batch,
                        next_buf,
                        rb_h,
                        next_buf,
                        count,
                        BinaryOp::Add,
                        1.0,
                    );
                }
            }
            self.rt
                .ops
                .affine_scalar_f32(&batch, next_buf, next_buf, count, inv_num_kernels, 0.0);

            h_cur = next_buf;
            cur_t = next_t;
            cur_is_ping = !cur_is_ping;
        }

        // 3. Post activation -> conv_post(c -> 1) -> clip(-1, 1)
        let ch = self.act_post.channels;
        let act_out = xt_a_full
            .subslice(0, b * cur_t * ch * 4)
            .map_err(metal_err)?;
        self.act_post
            .encode(&self.rt, &batch, &self.filters, h_cur, act_out, b, cur_t);
        self.rt.audio.conv1d_f32(
            &batch,
            act_out,
            self.conv_post.weight.as_slice(),
            self.conv_post.bias.as_deref().map(MetalBuffer::as_slice),
            out_buf.as_slice(),
            b,
            cur_t,
            cur_t,
            self.conv_post.c_in,
            1,
            self.conv_post.kernel_size,
            1,
            self.conv_post.dilation,
            self.conv_post.padding,
            1,
        );
        self.rt.ops.clip_f32(
            &batch,
            out_buf.as_slice(),
            out_buf.as_slice(),
            out_samples,
            -1.0,
            1.0,
        );
        batch.commit_and_wait().map_err(metal_err)?;

        // Note: [B, T_wav, 1] is memory-identical to [B, 1, T_wav] since C == 1.
        Ok(Tensor::from_f32_buffer(out_buf, vec![b, 1, cur_t]))
    }

    /// Synthesizes a 1D `Vec<f32>` waveform (`256 * T_mel` samples) from a `[1, 80, T_mel]` Mel
    /// spectrogram.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if `mel.dim(0) != 1` or vocoder inference fails.
    pub fn synthesize_1d(&self, mel: &Tensor) -> Result<Vec<f32>> {
        if mel.dim(0) != 1 {
            return Err(IndexTtsError::validation(
                "mel",
                format!("synthesize_1d expects batch size 1, got {}", mel.dim(0)),
            ));
        }
        let wav_3d = self.forward(mel)?;
        wav_3d.to_f32_vec()
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::DEFAULT_MODEL_REPO, dsp::cosine_similarity_and_max_diff, models::resolve_model_dir,
    };

    #[test]
    fn test_should_match_python_reference_cp14_bigvgan_waveform() {
        let Ok(model_dir) = resolve_model_dir(None, DEFAULT_MODEL_REPO) else {
            return;
        };
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_ref.safetensors");
        #[allow(clippy::disallowed_methods)]
        let Ok(bytes) = fs::read(&fixture_path) else {
            return;
        };
        let Ok(st) = SafeTensors::deserialize(&bytes) else {
            return;
        };

        let vocoder_res = BigVgan::load_from_path(model_dir.join("raw/bigvgan.safetensors"));
        assert!(vocoder_res.is_ok());
        let Ok(vocoder) = vocoder_res else {
            return;
        };

        let (mel_shape, mel_data) = extract_f32(&st, "generated_mel");
        let (_, expected_wav) = extract_f32(&st, "wav_f32");
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };
        let Ok(mel_arr) = Tensor::from_f32_slice(&rt, &mel_data, &mel_shape) else {
            return;
        };

        let wav_res = vocoder.synthesize_1d(&mel_arr);
        assert!(wav_res.is_ok());
        let Ok(rust_wav) = wav_res else {
            return;
        };

        assert_eq!(rust_wav.len(), expected_wav.len());
        let (cos, max_diff) = cosine_similarity_and_max_diff(&rust_wav, &expected_wav);
        let snr_db = compute_snr_db(&rust_wav, &expected_wav);
        assert!(
            cos >= 0.999_5,
            "CP-14 wav_f32 cosine similarity {cos} < 0.9995"
        );
        assert!(
            max_diff < 2e-3,
            "CP-14 wav_f32 max_abs_diff {max_diff} >= 2e-3"
        );
        assert!(snr_db > 50.0, "CP-14 wav_f32 SNR {snr_db} dB <= 50.0 dB");
    }

    fn compute_snr_db(test: &[f32], reference: &[f32]) -> f64 {
        let mut sig_pow = 0.0_f64;
        let mut err_pow = 0.0_f64;
        for (&t, &r) in test.iter().zip(reference.iter()) {
            let rf = f64::from(r);
            let d = f64::from(t) - rf;
            sig_pow += rf * rf;
            err_pow += d * d;
        }
        10.0 * (sig_pow / err_pow.max(1e-20)).log10()
    }

    fn extract_f32(st: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<f32>) {
        let Ok(view) = st.tensor(name) else {
            return (Vec::new(), Vec::new());
        };
        let mut out = Vec::with_capacity(view.data().len() / 4);
        for &b in view.data().as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(b));
        }
        (view.shape().to_vec(), out)
    }
}
