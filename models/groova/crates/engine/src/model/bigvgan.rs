//! Native Metal / CUDA 48 kHz 25 Hz stereo BigVGAN v2 (`MSVAE`) waveform decoder with load-time
//! `weight_norm` folding, `im2col + SharedF32Ops` GEMM acceleration, fused `Kaiser-Sinc +
//! SnakeBeta` (`groova_kaiser_act1d_f32`), and tiled / streaming overlap-crop synthesis
//! (`clade:DES-597` §5).

use std::{collections::HashMap, f64::consts::PI, path::Path, sync::Mutex};

use crate::{
    core::{
        config::{GROOVA_FRAME_RATE, MsvaeConfig},
        error::{GroovaError, Result},
        types::StreamAudioChunk,
        wav::encode_stereo_pcm16,
    },
    gpu::{GroovaGpu, SharedBuffer, WeightLoader},
};

const BIGVGAN_FILTER_LEN: usize = 12;
const SNAKE_EPS: f32 = 1e-9;
const DEFAULT_TILED_CHUNK_FRAMES: usize = 750; // 30 s @ 25 Hz
const DEFAULT_OVERLAP_FRAMES: usize = 50; // 2 s @ 25 Hz
/// Threshold above which `Conv1d` dispatches via `im2col + SharedF32Ops` (Metal 4 NAX / CUDA TC).
const IM2COL_GEMM_MIN_CHANNELS: usize = 64;

const STRIP_CKPT_PREFIXES: &[&str] = &[
    "module.",
    "model.",
    "generator.",
    "ema_generator.",
    "ema_model.",
    "online_model.",
];

/// Strips repeated checkpoint wrapper prefixes matching `groova/codec/decoder.py`.
#[must_use]
pub fn strip_ckpt_prefixes(mut key: &str) -> &str {
    loop {
        let mut changed = false;
        for &prefix in STRIP_CKPT_PREFIXES {
            if let Some(rest) = key.strip_prefix(prefix) {
                key = rest;
                changed = true;
            }
        }
        if !changed {
            return key;
        }
    }
}

/// Computes the 12-tap Kaiser-windowed sinc low-pass filter (`cutoff=0.25, half_width=0.3`)
/// matching `groova/codec/resample.py::kaiser_sinc_filter1d`.
#[must_use]
pub fn kaiser_sinc_filter12() -> [f32; BIGVGAN_FILTER_LEN] {
    let cutoff = 0.25_f64;
    let half_width = 0.3_f64;
    let half_size = (BIGVGAN_FILTER_LEN / 2) as f64;
    let delta_f = 4.0 * half_width;
    let a = 2.285 * (half_size - 1.0) * PI * delta_f + 7.95;
    let beta = if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a >= 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    };

    let denom_i0 = bessel_i0(beta);
    let m_minus_1 = (BIGVGAN_FILTER_LEN - 1) as f64;
    let mut vals = [0.0_f64; BIGVGAN_FILTER_LEN];
    let mut sum = 0.0_f64;
    for (i, slot) in vals.iter_mut().enumerate() {
        let x = 2.0 * (i as f64) / m_minus_1 - 1.0;
        let arg = (1.0 - x * x).max(0.0).sqrt() * beta;
        let win = bessel_i0(arg) / denom_i0;
        let t = (i as f64) - half_size + 0.5;
        let arg_s = 2.0 * cutoff * t;
        let sinc = if arg_s.abs() < 1e-12 {
            1.0
        } else {
            (PI * arg_s).sin() / (PI * arg_s)
        };
        let v = 2.0 * cutoff * win * sinc;
        *slot = v;
        sum += v;
    }
    let mut out = [0.0_f32; BIGVGAN_FILTER_LEN];
    for (dst, &v) in out.iter_mut().zip(vals.iter()) {
        #[allow(clippy::cast_possible_truncation)]
        {
            *dst = (v / sum) as f32;
        }
    }
    out
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x2 = 0.25 * x * x;
    for k in 1..=32 {
        let kf = f64::from(k);
        term *= half_x2 / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

#[derive(Debug)]
struct SharedKaiserFilters {
    w_up_even: SharedBuffer,
    w_up_odd: SharedBuffer,
    w_dn: SharedBuffer,
}

impl SharedKaiserFilters {
    fn new(gpu: &GroovaGpu) -> Result<Self> {
        let base = kaiser_sinc_filter12();
        let mut up_12 = [0.0_f32; BIGVGAN_FILTER_LEN];
        for (dst, &src) in up_12.iter_mut().zip(base.iter().rev()) {
            *dst = 2.0 * src;
        }
        let mut even = [0.0_f32; BIGVGAN_FILTER_LEN / 2];
        let mut odd = [0.0_f32; BIGVGAN_FILTER_LEN / 2];
        for i in 0..(BIGVGAN_FILTER_LEN / 2) {
            even[i] = up_12[2 * i];
            odd[i] = up_12[2 * i + 1];
        }
        Ok(Self {
            w_up_even: gpu.buffer_from_slice(&even)?,
            w_up_odd: gpu.buffer_from_slice(&odd)?,
            w_dn: gpu.buffer_from_slice(&base)?,
        })
    }
}

#[derive(Debug)]
struct Conv1dLayer {
    /// Folded weight `[C_out, K, C_in]` FP32.
    weight: SharedBuffer,
    bias: Option<SharedBuffer>,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    padding: i32,
    dilation: usize,
}

impl Conv1dLayer {
    fn byte_len(&self) -> usize {
        self.weight.byte_len() + self.bias.as_ref().map_or(0, SharedBuffer::byte_len)
    }

    fn forward(
        &self,
        gpu: &GroovaGpu,
        batch: &crate::gpu::ScopedBatch,
        x: &SharedBuffer,
        y: &SharedBuffer,
        im2col_buf: &SharedBuffer,
        t_len: usize,
    ) -> Result<()> {
        if self.c_in >= IM2COL_GEMM_MIN_CHANNELS && self.c_out >= IM2COL_GEMM_MIN_CHANNELS {
            let k_c = self.kernel_size * self.c_in;
            gpu.im2col_1d_f32(
                batch,
                x.as_slice(),
                im2col_buf.as_slice(),
                t_len,
                t_len,
                self.c_in,
                self.kernel_size,
                1,
                self.dilation,
                self.padding,
            );
            gpu.matmul_f32(
                batch,
                im2col_buf.as_slice(),
                self.weight.as_slice(),
                self.bias.as_ref().map(SharedBuffer::as_slice),
                y.as_slice(),
                t_len,
                k_c,
                self.c_out,
            )?;
        } else {
            gpu.conv1d_f32(
                batch,
                x.as_slice(),
                self.weight.as_slice(),
                self.bias.as_ref().map(SharedBuffer::as_slice),
                y.as_slice(),
                t_len,
                t_len,
                self.c_in,
                self.c_out,
                self.kernel_size,
                1,
                self.dilation,
                self.padding,
            );
        }
        Ok(())
    }
}

#[derive(Debug)]
struct ConvTranspose1dLayer {
    /// Folded weight `[C_out, K, C_in]` FP32 (unflipped kernel order matching
    /// `groova_conv_transpose1d_*`).
    weight: SharedBuffer,
    bias: Option<SharedBuffer>,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    left_skip: usize,
}

impl ConvTranspose1dLayer {
    fn byte_len(&self) -> usize {
        self.weight.byte_len() + self.bias.as_ref().map_or(0, SharedBuffer::byte_len)
    }
}

#[derive(Debug)]
struct Activation1dLayer {
    exp_alpha: SharedBuffer,
    inv_beta: SharedBuffer,
    channels: usize,
}

impl Activation1dLayer {
    fn byte_len(&self) -> usize {
        self.exp_alpha.byte_len() + self.inv_beta.byte_len()
    }
}

#[derive(Debug)]
struct AmpBlock1 {
    branches: Vec<(
        Activation1dLayer,
        Conv1dLayer,
        Activation1dLayer,
        Conv1dLayer,
    )>,
}

impl AmpBlock1 {
    fn byte_len(&self) -> usize {
        self.branches
            .iter()
            .map(|(a1, c1, a2, c2)| a1.byte_len() + c1.byte_len() + a2.byte_len() + c2.byte_len())
            .sum()
    }
}

#[derive(Debug)]
struct MsvaeWorkspace {
    max_frames: usize,
    im2col_buf: SharedBuffer,
    x_in: SharedBuffer,
    cur_buf: SharedBuffer,
    acc_buf: SharedBuffer,
    up_out: SharedBuffer,
    branch_x: SharedBuffer,
    tmp_a: SharedBuffer,
    tmp_b: SharedBuffer,
    stereo_out: SharedBuffer,
}

/// 48 kHz 25 Hz stereo BigVGAN v2 (`MSVAE`) waveform synthesizer.
#[derive(Debug)]
pub struct MsvaeBigVganDecoder {
    /// Validated MSVAE configuration.
    pub cfg: MsvaeConfig,
    filters: SharedKaiserFilters,
    conv_pre: Conv1dLayer,
    ups: Vec<ConvTranspose1dLayer>,
    resblocks: Vec<AmpBlock1>,
    activation_post: Activation1dLayer,
    conv_post: Conv1dLayer,
    workspace: Mutex<Option<MsvaeWorkspace>>,
}

impl MsvaeBigVganDecoder {
    /// Loads `msvae/model.safetensors`, strips wrapper prefixes, folds `weight_norm`, and uploads
    /// FP32 weights onto `gpu`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing key, shape mismatch, or upload failure.
    pub fn load(path: &Path, cfg: MsvaeConfig, gpu: &GroovaGpu) -> Result<Self> {
        let loader = WeightLoader::open(path, None)?;
        let mut stripped_map: HashMap<String, String> = HashMap::new();
        for raw_key in loader.tensor_names() {
            let clean = strip_ckpt_prefixes(raw_key);
            if clean.starts_with("decoder.")
                && stripped_map
                    .insert(clean.to_owned(), raw_key.to_owned())
                    .is_some()
            {
                return Err(GroovaError::weight(
                    clean,
                    "duplicate MSVAE decoder weight after stripping prefixes",
                ));
            }
        }

        let filters = SharedKaiserFilters::new(gpu)?;
        let conv_pre = load_conv1d(
            &loader,
            &stripped_map,
            gpu,
            "decoder.conv_pre",
            cfg.num_mels,
            cfg.upsample_initial_channel,
            7,
            1,
            true,
        )?;

        let mut ups = Vec::with_capacity(cfg.upsample_rates.len());
        let mut resblocks =
            Vec::with_capacity(cfg.upsample_rates.len() * cfg.resblock_kernel_sizes.len());

        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(cfg.upsample_kernel_sizes.iter())
            .enumerate()
        {
            let c_in = cfg.upsample_initial_channel >> i;
            let c_out = cfg.upsample_initial_channel >> (i + 1);
            ups.push(load_conv_transpose1d(
                &loader,
                &stripped_map,
                gpu,
                &format!("decoder.ups.{i}.0"),
                c_in,
                c_out,
                k,
                u,
            )?);

            for (j, (&rk, dilations)) in cfg
                .resblock_kernel_sizes
                .iter()
                .zip(cfg.resblock_dilation_sizes.iter())
                .enumerate()
            {
                let rb_idx = i * cfg.resblock_kernel_sizes.len() + j;
                let mut branches = Vec::with_capacity(dilations.len());
                for (di, &d) in dilations.iter().enumerate() {
                    let a1 = load_activation1d(
                        &loader,
                        &stripped_map,
                        gpu,
                        &format!("decoder.resblocks.{rb_idx}.activations.{}", di * 2),
                        c_out,
                        cfg.snake_logscale,
                    )?;
                    let c1 = load_conv1d(
                        &loader,
                        &stripped_map,
                        gpu,
                        &format!("decoder.resblocks.{rb_idx}.convs1.{di}"),
                        c_out,
                        c_out,
                        rk,
                        d,
                        true,
                    )?;
                    let a2 = load_activation1d(
                        &loader,
                        &stripped_map,
                        gpu,
                        &format!("decoder.resblocks.{rb_idx}.activations.{}", di * 2 + 1),
                        c_out,
                        cfg.snake_logscale,
                    )?;
                    let c2 = load_conv1d(
                        &loader,
                        &stripped_map,
                        gpu,
                        &format!("decoder.resblocks.{rb_idx}.convs2.{di}"),
                        c_out,
                        c_out,
                        rk,
                        1,
                        true,
                    )?;
                    branches.push((a1, c1, a2, c2));
                }
                resblocks.push(AmpBlock1 { branches });
            }
        }

        let final_ch = cfg.upsample_initial_channel >> cfg.upsample_rates.len();
        let activation_post = load_activation1d(
            &loader,
            &stripped_map,
            gpu,
            "decoder.activation_post",
            final_ch,
            cfg.snake_logscale,
        )?;
        let conv_post = load_conv1d(
            &loader,
            &stripped_map,
            gpu,
            "decoder.conv_post",
            final_ch,
            cfg.out_channels,
            7,
            1,
            cfg.use_bias_at_final,
        )?;

        Ok(Self {
            cfg,
            filters,
            conv_pre,
            ups,
            resblocks,
            activation_post,
            conv_post,
            workspace: Mutex::new(None),
        })
    }

    /// Total GPU weight bytes owned by this BigVGAN v2 decoder.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.conv_pre.byte_len()
            + self
                .ups
                .iter()
                .map(ConvTranspose1dLayer::byte_len)
                .sum::<usize>()
            + self
                .resblocks
                .iter()
                .map(AmpBlock1::byte_len)
                .sum::<usize>()
            + self.activation_post.byte_len()
            + self.conv_post.byte_len()
    }

    /// Synthesizes one contiguous window of latent frames `[T_frames, num_mels]` into planar stereo
    /// `[left, right]` of length `T_frames * hop_length`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on shape mismatch or GPU error.
    pub fn synthesize_window(
        &self,
        gpu: &GroovaGpu,
        latents_td: &[f32],
        t_frames: usize,
    ) -> Result<[Vec<f32>; 2]> {
        if t_frames == 0 {
            return Ok([Vec::new(), Vec::new()]);
        }
        let expected_in = t_frames
            .checked_mul(self.cfg.num_mels)
            .ok_or_else(|| GroovaError::Shape("MSVAE input size overflow".to_owned()))?;
        if latents_td.len() != expected_in {
            return Err(GroovaError::Shape(format!(
                "MSVAE latent len {} != {t_frames} * {}",
                latents_td.len(),
                self.cfg.num_mels
            )));
        }
        let max_k = self
            .cfg
            .resblock_kernel_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(11);
        let num_kernels = self.cfg.resblock_kernel_sizes.len();
        let inv_k = 1.0_f32 / (num_kernels as f32);

        let checked_bytes = |elems: usize| -> Result<usize> {
            elems
                .checked_mul(4)
                .ok_or_else(|| GroovaError::Shape("MSVAE buffer byte size overflow".to_owned()))
        };

        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| GroovaError::Shape("MSVAE workspace mutex poisoned".to_owned()))?;
        let needs_alloc = ws_guard.as_ref().is_none_or(|ws| ws.max_frames < t_frames);
        if needs_alloc {
            let mut max_im2col_elems = t_frames
                .checked_mul(7)
                .and_then(|v| v.checked_mul(self.cfg.num_mels))
                .ok_or_else(|| GroovaError::Shape("MSVAE im2col size overflow".to_owned()))?;
            let mut max_stage_elems = t_frames
                .checked_mul(self.cfg.upsample_initial_channel)
                .ok_or_else(|| GroovaError::Shape("MSVAE stage size overflow".to_owned()))?;
            let mut cur_t = t_frames;
            for (i, &u) in self.cfg.upsample_rates.iter().enumerate() {
                cur_t = cur_t.checked_mul(u).ok_or_else(|| {
                    GroovaError::Shape("MSVAE upsampled length overflow".to_owned())
                })?;
                let ch = self.cfg.upsample_initial_channel >> (i + 1);
                let stage_e = cur_t
                    .checked_mul(ch)
                    .ok_or_else(|| GroovaError::Shape("MSVAE stage size overflow".to_owned()))?;
                max_stage_elems = max_stage_elems.max(stage_e);
                if ch >= IM2COL_GEMM_MIN_CHANNELS {
                    let im_e = cur_t
                        .checked_mul(max_k)
                        .and_then(|v| v.checked_mul(ch))
                        .ok_or_else(|| {
                            GroovaError::Shape("MSVAE im2col size overflow".to_owned())
                        })?;
                    max_im2col_elems = max_im2col_elems.max(im_e);
                }
            }
            let max_stereo = cur_t.checked_mul(self.cfg.out_channels).ok_or_else(|| {
                GroovaError::Shape("MSVAE stereo output size overflow".to_owned())
            })?;
            let stage_bytes = checked_bytes(max_stage_elems)?;
            *ws_guard = Some(MsvaeWorkspace {
                max_frames: t_frames,
                im2col_buf: gpu.alloc_buffer(checked_bytes(max_im2col_elems)?)?,
                x_in: gpu.alloc_buffer(checked_bytes(expected_in)?)?,
                cur_buf: gpu.alloc_buffer(stage_bytes)?,
                acc_buf: gpu.alloc_buffer(stage_bytes)?,
                up_out: gpu.alloc_buffer(stage_bytes)?,
                branch_x: gpu.alloc_buffer(stage_bytes)?,
                tmp_a: gpu.alloc_buffer(stage_bytes)?,
                tmp_b: gpu.alloc_buffer(stage_bytes)?,
                stereo_out: gpu.alloc_buffer(checked_bytes(max_stereo)?)?,
            });
        }
        let Some(ws) = ws_guard.as_mut() else {
            return Err(GroovaError::Shape("MSVAE workspace missing".to_owned()));
        };
        gpu.write_slice(&mut ws.x_in, latents_td)?;
        let mut cur_len = t_frames;

        let batch = gpu.begin_batch()?;
        self.conv_pre
            .forward(gpu, &batch, &ws.x_in, &ws.cur_buf, &ws.im2col_buf, cur_len)?;

        for (stage_idx, up) in self.ups.iter().enumerate() {
            let next_len = cur_len * up.stride;
            gpu.conv_transpose1d_f32(
                &batch,
                ws.cur_buf.as_slice(),
                up.weight.as_slice(),
                up.bias.as_ref().map(SharedBuffer::as_slice),
                ws.up_out.as_slice(),
                cur_len,
                next_len,
                up.left_skip,
                up.c_in,
                up.c_out,
                up.kernel_size,
                up.stride,
            );

            let stage_elems = next_len * up.c_out;
            gpu.zero_f32(&batch, ws.acc_buf.as_slice(), stage_elems);

            for j in 0..num_kernels {
                let rb = &self.resblocks[stage_idx * num_kernels + j];
                gpu.zero_f32(&batch, ws.branch_x.as_slice(), stage_elems);
                gpu.add_scaled_f32(
                    &batch,
                    ws.branch_x.as_slice(),
                    ws.up_out.as_slice(),
                    stage_elems,
                    1.0,
                );

                for (a1, c1, a2, c2) in &rb.branches {
                    gpu.kaiser_act1d_f32(
                        &batch,
                        ws.branch_x.as_slice(),
                        self.filters.w_up_even.as_slice(),
                        self.filters.w_up_odd.as_slice(),
                        self.filters.w_dn.as_slice(),
                        a1.exp_alpha.as_slice(),
                        a1.inv_beta.as_slice(),
                        ws.tmp_a.as_slice(),
                        next_len,
                        a1.channels,
                    );
                    c1.forward(gpu, &batch, &ws.tmp_a, &ws.tmp_b, &ws.im2col_buf, next_len)?;
                    gpu.kaiser_act1d_f32(
                        &batch,
                        ws.tmp_b.as_slice(),
                        self.filters.w_up_even.as_slice(),
                        self.filters.w_up_odd.as_slice(),
                        self.filters.w_dn.as_slice(),
                        a2.exp_alpha.as_slice(),
                        a2.inv_beta.as_slice(),
                        ws.tmp_a.as_slice(),
                        next_len,
                        a2.channels,
                    );
                    c2.forward(gpu, &batch, &ws.tmp_a, &ws.tmp_b, &ws.im2col_buf, next_len)?;
                    gpu.add_scaled_f32(
                        &batch,
                        ws.branch_x.as_slice(),
                        ws.tmp_b.as_slice(),
                        stage_elems,
                        1.0,
                    );
                }
                gpu.add_scaled_f32(
                    &batch,
                    ws.acc_buf.as_slice(),
                    ws.branch_x.as_slice(),
                    stage_elems,
                    inv_k,
                );
            }

            std::mem::swap(&mut ws.cur_buf, &mut ws.acc_buf);
            cur_len = next_len;
        }

        gpu.kaiser_act1d_f32(
            &batch,
            ws.cur_buf.as_slice(),
            self.filters.w_up_even.as_slice(),
            self.filters.w_up_odd.as_slice(),
            self.filters.w_dn.as_slice(),
            self.activation_post.exp_alpha.as_slice(),
            self.activation_post.inv_beta.as_slice(),
            ws.tmp_a.as_slice(),
            cur_len,
            self.activation_post.channels,
        );
        let stereo_elems = cur_len
            .checked_mul(self.cfg.out_channels)
            .ok_or_else(|| GroovaError::Shape("MSVAE stereo output size overflow".to_owned()))?;
        self.conv_post.forward(
            gpu,
            &batch,
            &ws.tmp_a,
            &ws.stereo_out,
            &ws.im2col_buf,
            cur_len,
        )?;
        gpu.final_bound_f32(
            &batch,
            ws.stereo_out.as_slice(),
            stereo_elems,
            self.cfg.use_tanh_at_final,
        );
        batch.commit_and_wait()?;

        let interleaved = gpu.read_f32(&ws.stereo_out, 0, stereo_elems)?;
        let mut left = Vec::with_capacity(cur_len);
        let mut right = Vec::with_capacity(cur_len);
        for pair in interleaved.as_chunks::<2>().0 {
            left.push(pair[0]);
            right.push(pair[1]);
        }
        Ok([left, right])
    }

    /// Full-song tiled decode with bounded overlap (`chunk_size=750`, `overlap=50` matching
    /// `MsvaeDecoder::decode`).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on shape mismatch or GPU failure.
    pub fn decode_tiled(
        &self,
        gpu: &GroovaGpu,
        latents_td: &[f32],
        total_frames: usize,
    ) -> Result<[Vec<f32>; 2]> {
        let d = self.cfg.num_mels;
        let expected_len = total_frames
            .checked_mul(d)
            .ok_or_else(|| GroovaError::Shape("decode_tiled frame count overflow".to_owned()))?;
        if latents_td.len() != expected_len {
            return Err(GroovaError::Shape(format!(
                "decode_tiled latent len {} != {total_frames} * {d}",
                latents_td.len()
            )));
        }
        if total_frames <= DEFAULT_TILED_CHUNK_FRAMES {
            return self.synthesize_window(gpu, latents_td, total_frames);
        }
        let hop = self.cfg.hop_length();
        let stride = DEFAULT_TILED_CHUNK_FRAMES - 2 * DEFAULT_OVERLAP_FRAMES;
        let num_steps = total_frames.div_ceil(stride);

        let mut out_l = Vec::with_capacity(total_frames * hop);
        let mut out_r = Vec::with_capacity(total_frames * hop);
        for i in 0..num_steps {
            let core_start = i * stride;
            let core_end = (core_start + stride).min(total_frames);
            let win_start = core_start.saturating_sub(DEFAULT_OVERLAP_FRAMES);
            let win_end = (core_end + DEFAULT_OVERLAP_FRAMES).min(total_frames);

            let win_frames = win_end - win_start;
            let slice = &latents_td[win_start * d..win_end * d];
            let [wl, wr] = self.synthesize_window(gpu, slice, win_frames)?;
            let trim_start = (core_start - win_start) * hop;
            let trim_end = (core_end - win_start) * hop;
            out_l.extend_from_slice(&wl[trim_start..trim_end]);
            out_r.extend_from_slice(&wr[trim_start..trim_end]);
        }
        Ok([out_l, out_r])
    }
}

/// Stateful overlap-crop streaming decoder matching `MsvaeDecoder::decode_stream`.
#[derive(Debug)]
pub struct StreamingMsvaeState {
    feat_dim: usize,
    core_frames: usize,
    overlap_frames: usize,
    buffer: Vec<f32>,
    buffer_start: usize,
    total_frames: usize,
    core_start: usize,
    chunk_index: usize,
    normalize: bool,
}

impl StreamingMsvaeState {
    /// Creates a new streaming state emitting `chunk_seconds` of stereo audio per chunk with
    /// `overlap_frames` context on both sides.
    #[must_use]
    pub fn new(
        feat_dim: usize,
        chunk_seconds: f32,
        overlap_frames: usize,
        normalize: bool,
    ) -> Self {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let core_frames = ((chunk_seconds * (GROOVA_FRAME_RATE as f32)).round() as usize).max(1);
        Self {
            feat_dim,
            core_frames,
            overlap_frames,
            buffer: Vec::new(),
            buffer_start: 0,
            total_frames: 0,
            core_start: 0,
            chunk_index: 0,
            normalize,
        }
    }

    /// Appends new latent frames `[n_frames, feat_dim]` and emits any ready non-final audio chunks.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on decode or PCM encode failure.
    pub fn push_frames(
        &mut self,
        decoder: &MsvaeBigVganDecoder,
        gpu: &GroovaGpu,
        frames_td: &[f32],
        n_frames: usize,
    ) -> Result<Vec<StreamAudioChunk>> {
        let expected_len = n_frames
            .checked_mul(self.feat_dim)
            .ok_or_else(|| GroovaError::Shape("push_frames size overflow".to_owned()))?;
        if frames_td.len() != expected_len {
            return Err(GroovaError::Shape(format!(
                "push_frames len {} != {n_frames} * {}",
                frames_td.len(),
                self.feat_dim
            )));
        }
        self.buffer.extend_from_slice(frames_td);
        self.total_frames += n_frames;
        let mut emitted = Vec::new();
        while self.total_frames >= self.core_start + self.core_frames + self.overlap_frames {
            let core_end = self.core_start + self.core_frames;
            let chunk = self.decode_core(decoder, gpu, core_end, false)?;
            self.core_start = core_end;
            let keep_start = self.core_start.saturating_sub(self.overlap_frames);
            if keep_start > self.buffer_start {
                let drop_elems = (keep_start - self.buffer_start) * self.feat_dim;
                self.buffer.drain(..drop_elems);
                self.buffer_start = keep_start;
            }
            emitted.push(chunk);
        }
        Ok(emitted)
    }

    /// Flushes all remaining buffered frames as final audio chunk(s).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on decode or PCM encode failure.
    pub fn finish(
        &mut self,
        decoder: &MsvaeBigVganDecoder,
        gpu: &GroovaGpu,
    ) -> Result<Vec<StreamAudioChunk>> {
        let mut emitted = Vec::new();
        while self.core_start < self.total_frames {
            let core_end = (self.core_start + self.core_frames).min(self.total_frames);
            let is_final = core_end == self.total_frames;
            let chunk = self.decode_core(decoder, gpu, core_end, is_final)?;
            self.core_start = core_end;
            emitted.push(chunk);
        }
        Ok(emitted)
    }

    fn decode_core(
        &mut self,
        decoder: &MsvaeBigVganDecoder,
        gpu: &GroovaGpu,
        core_end: usize,
        is_final: bool,
    ) -> Result<StreamAudioChunk> {
        let hop = decoder.cfg.hop_length();
        let win_start = self.core_start.saturating_sub(self.overlap_frames);
        let win_end = (core_end + self.overlap_frames).min(self.total_frames);
        let local_s = (win_start - self.buffer_start) * self.feat_dim;
        let local_e = (win_end - self.buffer_start) * self.feat_dim;
        let [wl, wr] =
            decoder.synthesize_window(gpu, &self.buffer[local_s..local_e], win_end - win_start)?;
        let trim_s = (self.core_start - win_start) * hop;
        let trim_e = (core_end - win_start) * hop;
        let stereo = [wl[trim_s..trim_e].to_vec(), wr[trim_s..trim_e].to_vec()];
        let num_frames = stereo[0].len();
        // Streaming chunks intentionally skip per-chunk peak normalization to avoid loudness
        // jumps across 10 s chunk boundaries (matches official GroovaMusic streaming behavior).
        let _ = self.normalize;
        let pcm16_le = encode_stereo_pcm16(&stereo, false)?;
        let idx = self.chunk_index;
        self.chunk_index += 1;
        Ok(StreamAudioChunk {
            index: idx,
            pcm16_le,
            num_frames,
            is_final,
        })
    }
}

/// Loads and folds PyTorch `weight_norm` (`parametrizations.weight.original0/1`, `weight_g/v`, or
/// raw `weight`) returning the folded FP32 tensor `[dim0, dim1, dim2]`.
fn load_folded_weight_norm(
    loader: &WeightLoader,
    map: &HashMap<String, String>,
    prefix: &str,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let p_g = format!("{prefix}.parametrizations.weight.original0");
    let p_v = format!("{prefix}.parametrizations.weight.original1");
    let leg_g = format!("{prefix}.weight_g");
    let leg_v = format!("{prefix}.weight_v");
    let raw_w = format!("{prefix}.weight");

    let (g_key, v_key) = if let (Some(gk), Some(vk)) = (map.get(&p_g), map.get(&p_v)) {
        (gk, vk)
    } else if let (Some(gk), Some(vk)) = (map.get(&leg_g), map.get(&leg_v)) {
        (gk, vk)
    } else if let Some(wk) = map.get(&raw_w) {
        return loader.read_f32(wk);
    } else {
        return Err(GroovaError::weight(
            prefix,
            "missing BigVGAN conv weight (checked parametrizations.weight.original0/1, \
             weight_g/v, weight)",
        ));
    };

    let (g_vals, g_shape) = loader.read_f32(g_key)?;
    let (v_vals, v_shape) = loader.read_f32(v_key)?;
    if v_shape.len() != 3 {
        return Err(GroovaError::weight(
            prefix,
            format!("expected 3D conv weight_v, got {v_shape:?}"),
        ));
    }
    let d0 = v_shape[0];
    let stride0 = v_shape[1] * v_shape[2];
    if g_vals.len() != d0 {
        return Err(GroovaError::weight(
            prefix,
            format!(
                "weight_g len {} != dim0 ({d0}) (shape {g_shape:?})",
                g_vals.len()
            ),
        ));
    }
    let mut folded = vec![0.0_f32; v_vals.len()];
    for i in 0..d0 {
        let slice = &v_vals[i * stride0..(i + 1) * stride0];
        let norm_sq: f64 = slice.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let inv_norm = 1.0_f64 / norm_sq.sqrt().max(1e-12);
        let scale = f64::from(g_vals[i]) * inv_norm;
        let dst = &mut folded[i * stride0..(i + 1) * stride0];
        for (d_val, &s_val) in dst.iter_mut().zip(slice.iter()) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *d_val = (f64::from(s_val) * scale) as f32;
            }
        }
    }
    Ok((folded, v_shape))
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn load_conv1d(
    loader: &WeightLoader,
    map: &HashMap<String, String>,
    gpu: &GroovaGpu,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    dilation: usize,
    expect_bias: bool,
) -> Result<Conv1dLayer> {
    let (pt_w, shape) = load_folded_weight_norm(loader, map, prefix)?;
    if shape != [c_out, c_in, kernel_size] {
        return Err(GroovaError::weight(
            prefix,
            format!("expected Conv1d [{c_out}, {c_in}, {kernel_size}], got {shape:?}"),
        ));
    }
    // Transpose PyTorch [C_out, C_in, K] -> [C_out, K, C_in]
    let mut w_t = vec![0.0_f32; pt_w.len()];
    for co in 0..c_out {
        for ci in 0..c_in {
            for k in 0..kernel_size {
                w_t[(co * kernel_size + k) * c_in + ci] = pt_w[(co * c_in + ci) * kernel_size + k];
            }
        }
    }
    let bias = if expect_bias {
        let bk = map
            .get(&format!("{prefix}.bias"))
            .ok_or_else(|| GroovaError::weight(format!("{prefix}.bias"), "missing conv bias"))?;
        let (b_vals, b_shape) = loader.read_f32(bk)?;
        if b_shape != [c_out] {
            return Err(GroovaError::weight(
                format!("{prefix}.bias"),
                format!("expected bias [{c_out}], got {b_shape:?}"),
            ));
        }
        Some(gpu.buffer_from_slice(&b_vals)?)
    } else {
        None
    };
    let padding = ((kernel_size * dilation - dilation) / 2) as i32;
    Ok(Conv1dLayer {
        weight: gpu.buffer_from_slice(&w_t)?,
        bias,
        c_in,
        c_out,
        kernel_size,
        padding,
        dilation,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_conv_transpose1d(
    loader: &WeightLoader,
    map: &HashMap<String, String>,
    gpu: &GroovaGpu,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
) -> Result<ConvTranspose1dLayer> {
    let (pt_w, shape) = load_folded_weight_norm(loader, map, prefix)?;
    if shape != [c_in, c_out, kernel_size] {
        return Err(GroovaError::weight(
            prefix,
            format!("expected ConvTranspose1d [{c_in}, {c_out}, {kernel_size}], got {shape:?}"),
        ));
    }
    // Transpose PyTorch [C_in, C_out, K] -> [C_out, K, C_in]
    let mut w_t = vec![0.0_f32; pt_w.len()];
    for ci in 0..c_in {
        for co in 0..c_out {
            for k in 0..kernel_size {
                w_t[(co * kernel_size + k) * c_in + ci] = pt_w[(ci * c_out + co) * kernel_size + k];
            }
        }
    }
    let bias = if let Some(bk) = map.get(&format!("{prefix}.bias")) {
        let (b_vals, b_shape) = loader.read_f32(bk)?;
        if b_shape != [c_out] {
            return Err(GroovaError::weight(
                format!("{prefix}.bias"),
                format!("expected ConvTranspose1d bias [{c_out}], got {b_shape:?}"),
            ));
        }
        Some(gpu.buffer_from_slice(&b_vals)?)
    } else {
        None
    };
    let left_skip = (kernel_size - stride) / 2;
    Ok(ConvTranspose1dLayer {
        weight: gpu.buffer_from_slice(&w_t)?,
        bias,
        c_in,
        c_out,
        kernel_size,
        stride,
        left_skip,
    })
}

fn load_activation1d(
    loader: &WeightLoader,
    map: &HashMap<String, String>,
    gpu: &GroovaGpu,
    prefix: &str,
    channels: usize,
    logscale: bool,
) -> Result<Activation1dLayer> {
    let ak = map.get(&format!("{prefix}.act.alpha")).ok_or_else(|| {
        GroovaError::weight(format!("{prefix}.act.alpha"), "missing SnakeBeta alpha")
    })?;
    let bk = map.get(&format!("{prefix}.act.beta")).ok_or_else(|| {
        GroovaError::weight(format!("{prefix}.act.beta"), "missing SnakeBeta beta")
    })?;
    let (a_vals, a_shape) = loader.read_f32(ak)?;
    let (b_vals, b_shape) = loader.read_f32(bk)?;
    if a_shape != [channels] || b_shape != [channels] {
        return Err(GroovaError::weight(
            prefix,
            format!("SnakeBeta alpha/beta shape {a_shape:?}/{b_shape:?} != [{channels}]"),
        ));
    }
    let exp_alpha: Vec<f32> = if logscale {
        a_vals.iter().map(|&v| v.exp()).collect()
    } else {
        a_vals
    };
    let inv_beta: Vec<f32> = if logscale {
        b_vals
            .iter()
            .map(|&v| 1.0_f32 / (v.exp() + SNAKE_EPS))
            .collect()
    } else {
        b_vals.iter().map(|&v| 1.0_f32 / (v + SNAKE_EPS)).collect()
    };
    Ok(Activation1dLayer {
        exp_alpha: gpu.buffer_from_slice(&exp_alpha)?,
        inv_beta: gpu.buffer_from_slice(&inv_beta)?,
        channels,
    })
}
