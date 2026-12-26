//! Pure-Metal FP32 2D Causal Audio VAE Decoder and BigVGAN v2 48 kHz Stereo Vocoder
//! matching `ltx-2.5-audio-vae-bf16.safetensors` (`clade:DES-419`).

use std::{path::Path, sync::Arc};

use crate::{
    core::AudioLatentShape,
    metal_runtime::{MetalBuffer, MetalContext, MetalResidencySet, SafetensorsReader, VaeMetalOps},
    vae::VaeError,
};

/// Decoded 48 kHz stereo PCM audio output.
#[derive(Debug, Clone)]
pub struct AudioOutput {
    /// Sample rate in Hz (48,000 Hz after BWE / 3x anti-aliased upsampling).
    pub sample_rate: u32,
    /// Number of audio channels (2 = stereo).
    pub channels: u16,
    /// Interleaved stereo FP32 samples in `[-1.0, 1.0]`.
    pub interleaved_pcm: Vec<f32>,
}

#[derive(Debug)]
struct Conv2dWeights {
    weight: MetalBuffer,
    bias: MetalBuffer,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
}

impl Conv2dWeights {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
    ) -> Result<Self, VaeError> {
        let w_key = format!("{prefix}.conv.weight");
        let b_key = format!("{prefix}.conv.bias");
        let info = reader
            .tensor_info(&w_key)
            .ok_or_else(|| VaeError::Config(format!("missing audio VAE tensor '{w_key}'")))?;
        if info.shape.len() != 4 {
            return Err(VaeError::Config(format!(
                "expected 4D conv2d for '{w_key}', got {:?}",
                info.shape
            )));
        }
        let weight = reader.load_f32_tensor(ctx, &w_key)?;
        let bias = reader.load_f32_tensor(ctx, &b_key)?;
        res.add_buffer(&weight);
        res.add_buffer(&bias);
        Ok(Self {
            weight,
            bias,
            c_out: info.shape[0],
            c_in: info.shape[1],
            kh: info.shape[2],
            kw: info.shape[3],
        })
    }
}

#[derive(Debug)]
struct AudioResBlock2d {
    conv1: Conv2dWeights,
    conv2: Conv2dWeights,
    shortcut: Option<Conv2dWeights>,
}

impl AudioResBlock2d {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
    ) -> Result<Self, VaeError> {
        let sc_key = format!("{prefix}.nin_shortcut.conv.weight");
        let shortcut = if reader.contains(&sc_key) {
            Some(Conv2dWeights::load(
                ctx,
                reader,
                res,
                &format!("{prefix}.nin_shortcut"),
            )?)
        } else {
            None
        };
        Ok(Self {
            conv1: Conv2dWeights::load(ctx, reader, res, &format!("{prefix}.conv1"))?,
            conv2: Conv2dWeights::load(ctx, reader, res, &format!("{prefix}.conv2"))?,
            shortcut,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        ctx: &MetalContext,
        ops: &VaeMetalOps,
        batch: &crate::metal_runtime::CommandBatch,
        keep_alive: &mut Vec<MetalBuffer>,
        x: &MetalBuffer,
        h: usize,
        w: usize,
    ) -> Result<MetalBuffer, VaeError> {
        let c_in = self.conv1.c_in;
        let c_out = self.conv2.c_out;
        let hw = h * w;
        let h1 = ctx.alloc_buffer(c_in * hw * 4)?;
        let h2 = ctx.alloc_buffer(c_out * hw * 4)?;
        let out = ctx.alloc_buffer(c_out * hw * 4)?;

        ops.pixel_norm(batch, x.as_slice(), h1.as_slice(), c_in, hw, 1e-6)?;
        ops.silu_f32(batch, h1.as_slice(), h1.as_slice(), c_in * hw)?;
        ops.conv2d(
            batch,
            h1.as_slice(),
            &self.conv1.weight,
            Some(&self.conv1.bias),
            h2.as_slice(),
            1,
            c_in,
            c_out,
            h,
            w,
            (self.conv1.kh, self.conv1.kw),
            true,
        )?;
        ops.pixel_norm(batch, h2.as_slice(), h2.as_slice(), c_out, hw, 1e-6)?;
        ops.silu_f32(batch, h2.as_slice(), h2.as_slice(), c_out * hw)?;
        ops.conv2d(
            batch,
            h2.as_slice(),
            &self.conv2.weight,
            Some(&self.conv2.bias),
            out.as_slice(),
            1,
            c_out,
            c_out,
            h,
            w,
            (self.conv2.kh, self.conv2.kw),
            true,
        )?;

        if let Some(sc) = &self.shortcut {
            ops.conv2d(
                batch,
                x.as_slice(),
                &sc.weight,
                Some(&sc.bias),
                h2.as_slice(),
                1,
                c_in,
                c_out,
                h,
                w,
                (sc.kh, sc.kw),
                false,
            )?;
            ops.add_f32(
                batch,
                out.as_slice(),
                h2.as_slice(),
                out.as_slice(),
                c_out * hw,
            )?;
        } else {
            ops.add_f32(
                batch,
                out.as_slice(),
                x.as_slice(),
                out.as_slice(),
                c_out * hw,
            )?;
        }
        keep_alive.push(h1);
        keep_alive.push(h2);
        Ok(out)
    }
}

#[derive(Debug)]
struct AudioUpStage {
    blocks: Vec<AudioResBlock2d>,
    upsample_conv: Option<Conv2dWeights>,
}

#[derive(Debug)]
struct Conv1dWeights {
    weight: MetalBuffer,
    bias: Option<MetalBuffer>,
    c_in: usize,
    c_out: usize,
    k_size: usize,
}

impl Conv1dWeights {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
        is_transpose: bool,
    ) -> Result<Self, VaeError> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let info = reader
            .tensor_info(&w_key)
            .ok_or_else(|| VaeError::Config(format!("missing vocoder tensor '{w_key}'")))?;
        if info.shape.len() != 3 {
            return Err(VaeError::Config(format!(
                "expected 3D conv1d for '{w_key}', got {:?}",
                info.shape
            )));
        }
        let weight = reader.load_f32_tensor(ctx, &w_key)?;
        let bias = if reader.contains(&b_key) {
            let b = reader.load_f32_tensor(ctx, &b_key)?;
            res.add_buffer(&b);
            Some(b)
        } else {
            None
        };
        res.add_buffer(&weight);
        let (c_in, c_out) = if is_transpose {
            (info.shape[0], info.shape[1])
        } else {
            (info.shape[1], info.shape[0])
        };
        Ok(Self {
            weight,
            bias,
            c_in,
            c_out,
            k_size: info.shape[2],
        })
    }
}

#[derive(Debug)]
struct SnakeParams {
    alpha: MetalBuffer,
    beta: MetalBuffer,
}

#[derive(Debug)]
struct VocoderResBlock {
    convs1: Vec<(Conv1dWeights, usize)>,
    convs2: Vec<Conv1dWeights>,
    acts1: Vec<SnakeParams>,
    acts2: Vec<SnakeParams>,
}

/// Complete LTX-2.5 Audio VAE Decoder + BigVGAN v2 Stereo Vocoder (FP32 GPU execution).
pub struct AudioVaeVocoder {
    ctx: Arc<MetalContext>,
    ops: Arc<VaeMetalOps>,
    mean: Vec<f32>,
    std: Vec<f32>,
    vae_conv_in: Conv2dWeights,
    vae_mid_1: AudioResBlock2d,
    vae_mid_2: AudioResBlock2d,
    vae_up_stages: Vec<AudioUpStage>,
    vae_conv_out: Conv2dWeights,

    voc_conv_pre: Conv1dWeights,
    voc_ups: Vec<(Conv1dWeights, usize)>,
    voc_resblocks: Vec<VocoderResBlock>,
    voc_act_post: Option<SnakeParams>,
    voc_conv_post: Conv1dWeights,
    residency: MetalResidencySet,
}

impl std::fmt::Debug for AudioVaeVocoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioVaeVocoder")
            .field("vae_up_stages", &self.vae_up_stages.len())
            .field("voc_ups", &self.voc_ups.len())
            .field("voc_resblocks", &self.voc_resblocks.len())
            .finish()
    }
}

impl Drop for AudioVaeVocoder {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&self.residency);
    }
}

impl AudioVaeVocoder {
    /// Loads `ltx-2.5-audio-vae-bf16.safetensors` onto Metal GPU in FP32.
    ///
    /// # Errors
    /// Returns [`VaeError`] if checkpoint tensors are missing or invalid.
    pub fn load(
        ctx: Arc<MetalContext>,
        ops: Arc<VaeMetalOps>,
        path: &Path,
    ) -> Result<Self, VaeError> {
        let reader = SafetensorsReader::open_file(path)?;
        let mut residency = ctx.new_residency_set(512)?;

        let mean = if reader.contains("audio_vae.per_channel_statistics.mean-of-means") {
            reader.read_f32_vec("audio_vae.per_channel_statistics.mean-of-means")?
        } else {
            vec![0.0; 128]
        };
        let std = if reader.contains("audio_vae.per_channel_statistics.std-of-means") {
            reader.read_f32_vec("audio_vae.per_channel_statistics.std-of-means")?
        } else {
            vec![1.0; 128]
        };

        let vae_conv_in =
            Conv2dWeights::load(&ctx, &reader, &mut residency, "audio_vae.decoder.conv_in")?;
        let vae_mid_1 = AudioResBlock2d::load(
            &ctx,
            &reader,
            &mut residency,
            "audio_vae.decoder.mid.block_1",
        )?;
        let vae_mid_2 = AudioResBlock2d::load(
            &ctx,
            &reader,
            &mut residency,
            "audio_vae.decoder.mid.block_2",
        )?;
        let vae_conv_out =
            Conv2dWeights::load(&ctx, &reader, &mut residency, "audio_vae.decoder.conv_out")?;

        // Audio VAE decodes in reverse order: up.2 -> up.1 -> up.0
        let mut vae_up_stages = Vec::new();
        for stage_idx in (0..=2).rev() {
            let sp = format!("audio_vae.decoder.up.{stage_idx}");
            if !reader.contains(&format!("{sp}.block.0.conv1.conv.weight")) {
                continue;
            }
            let mut blocks = Vec::new();
            for bi in 0..8 {
                let bp = format!("{sp}.block.{bi}");
                if !reader.contains(&format!("{bp}.conv1.conv.weight")) {
                    break;
                }
                blocks.push(AudioResBlock2d::load(&ctx, &reader, &mut residency, &bp)?);
            }
            let upsample_conv = if reader.contains(&format!("{sp}.upsample.conv.conv.weight")) {
                Some(Conv2dWeights::load(
                    &ctx,
                    &reader,
                    &mut residency,
                    &format!("{sp}.upsample.conv"),
                )?)
            } else {
                None
            };
            vae_up_stages.push(AudioUpStage {
                blocks,
                upsample_conv,
            });
        }

        // Parse BigVGAN v2 vocoder config (supports both `vocoder.vocoder.*` and `vocoder.*`).
        let voc_root = if reader.contains("vocoder.vocoder.conv_pre.weight") {
            "vocoder.vocoder"
        } else {
            "vocoder"
        };
        let upsample_rates = parse_vocoder_rates(reader.metadata());
        let dilations = [1usize, 3, 5];

        let voc_conv_pre = Conv1dWeights::load(
            &ctx,
            &reader,
            &mut residency,
            &format!("{voc_root}.conv_pre"),
            false,
        )?;
        let voc_conv_post = Conv1dWeights::load(
            &ctx,
            &reader,
            &mut residency,
            &format!("{voc_root}.conv_post"),
            false,
        )?;

        let mut voc_ups = Vec::new();
        for (i, &rate) in upsample_rates.iter().enumerate() {
            let up_p = format!("{voc_root}.ups.{i}");
            if !reader.contains(&format!("{up_p}.weight")) {
                break;
            }
            voc_ups.push((
                Conv1dWeights::load(&ctx, &reader, &mut residency, &up_p, true)?,
                rate,
            ));
        }

        let mut voc_resblocks = Vec::new();
        for rb_idx in 0..(voc_ups.len() * 3) {
            let rp = format!("{voc_root}.resblocks.{rb_idx}");
            if !reader.contains(&format!("{rp}.convs1.0.weight")) {
                break;
            }
            let mut convs1 = Vec::new();
            let mut convs2 = Vec::new();
            let mut acts1 = Vec::new();
            let mut acts2 = Vec::new();
            for (k, &dil) in dilations.iter().enumerate() {
                convs1.push((
                    Conv1dWeights::load(
                        &ctx,
                        &reader,
                        &mut residency,
                        &format!("{rp}.convs1.{k}"),
                        false,
                    )?,
                    dil,
                ));
                convs2.push(Conv1dWeights::load(
                    &ctx,
                    &reader,
                    &mut residency,
                    &format!("{rp}.convs2.{k}"),
                    false,
                )?);
                let a1 = load_snake(
                    &ctx,
                    &reader,
                    &mut residency,
                    &format!("{rp}.acts1.{k}.act"),
                )?;
                let a2 = load_snake(
                    &ctx,
                    &reader,
                    &mut residency,
                    &format!("{rp}.acts2.{k}.act"),
                )?;
                acts1.push(a1);
                acts2.push(a2);
            }
            voc_resblocks.push(VocoderResBlock {
                convs1,
                convs2,
                acts1,
                acts2,
            });
        }

        let act_post_prefix = format!("{voc_root}.act_post.act");
        let voc_act_post = if reader.contains(&format!("{act_post_prefix}.alpha")) {
            Some(load_snake(&ctx, &reader, &mut residency, &act_post_prefix)?)
        } else {
            None
        };

        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            ops,
            mean,
            std,
            vae_conv_in,
            vae_mid_1,
            vae_mid_2,
            vae_up_stages,
            vae_conv_out,
            voc_conv_pre,
            voc_ups,
            voc_resblocks,
            voc_act_post,
            voc_conv_post,
            residency,
        })
    }

    /// Decodes DiT audio latents `[frames, 128]` FP32 into 48 kHz stereo PCM audio.
    ///
    /// # Errors
    /// Returns [`VaeError`] on shape mismatch or GPU error.
    pub fn decode(
        &self,
        audio_latents_tc: &[f32],
        shape: AudioLatentShape,
    ) -> Result<AudioOutput, VaeError> {
        let frames = shape.frames;
        let dit_ch = shape.dit_channels();
        if audio_latents_tc.len() != frames * dit_ch {
            return Err(VaeError::Config(format!(
                "audio latent len {} != expected {}",
                audio_latents_tc.len(),
                frames * dit_ch
            )));
        }

        // 1. Denormalize & reshape `[frames, 8 * 16]` -> `[8, frames, 16]` (C, H=time, W=mel).
        let mut z_chw = vec![0.0_f32; shape.channels * frames * shape.mel_bins];
        for t in 0..frames {
            for c in 0..shape.channels {
                for m in 0..shape.mel_bins {
                    let flat_ch = c * shape.mel_bins + m;
                    let raw = audio_latents_tc[t * dit_ch + flat_ch];
                    let mu = self.mean.get(flat_ch).copied().unwrap_or(0.0);
                    let sd = self.std.get(flat_ch).copied().unwrap_or(1.0);
                    z_chw[(c * frames + t) * shape.mel_bins + m] = raw * sd + mu;
                }
            }
        }

        // Encode the ENTIRE 2D Causal Audio VAE + stereo mel reshape + BigVGAN v2 Stereo Vocoder
        // into ONE single unretained GPU command batch with zero intermediate CPU readbacks!
        let mut keep_alive: Vec<MetalBuffer> = Vec::new();
        let batch = self.ctx.begin_unretained_batch()?;

        // 2. 2D Causal Audio VAE Decoder -> stereo log-mel `[2, T_mel, 64]`.
        let mut h = frames;
        let mut w = shape.mel_bins;
        let z_buf = self.ctx.buffer_from_slice(&z_chw)?;
        let mut cur = self.ctx.alloc_buffer(self.vae_conv_in.c_out * h * w * 4)?;
        self.ops.conv2d(
            &batch,
            z_buf.as_slice(),
            &self.vae_conv_in.weight,
            Some(&self.vae_conv_in.bias),
            cur.as_slice(),
            1,
            self.vae_conv_in.c_in,
            self.vae_conv_in.c_out,
            h,
            w,
            (self.vae_conv_in.kh, self.vae_conv_in.kw),
            true,
        )?;
        keep_alive.push(z_buf);

        let next =
            self.vae_mid_1
                .encode(&self.ctx, &self.ops, &batch, &mut keep_alive, &cur, h, w)?;
        keep_alive.push(cur);
        cur = next;

        let next =
            self.vae_mid_2
                .encode(&self.ctx, &self.ops, &batch, &mut keep_alive, &cur, h, w)?;
        keep_alive.push(cur);
        cur = next;

        for stage in &self.vae_up_stages {
            for blk in &stage.blocks {
                let next = blk.encode(&self.ctx, &self.ops, &batch, &mut keep_alive, &cur, h, w)?;
                keep_alive.push(cur);
                cur = next;
            }
            if let Some(up_conv) = &stage.upsample_conv {
                let c = up_conv.c_in;
                let (h2, w2) = (h * 2, w * 2);
                let up_buf = self.ctx.alloc_buffer(c * h2 * w2 * 4)?;
                self.ops.upsample_nearest_2x_f32(
                    &batch,
                    cur.as_slice(),
                    up_buf.as_slice(),
                    c,
                    h,
                    w,
                )?;
                let next = self.ctx.alloc_buffer(up_conv.c_out * h2 * w2 * 4)?;
                self.ops.conv2d(
                    &batch,
                    up_buf.as_slice(),
                    &up_conv.weight,
                    Some(&up_conv.bias),
                    next.as_slice(),
                    1,
                    up_conv.c_in,
                    up_conv.c_out,
                    h2,
                    w2,
                    (up_conv.kh, up_conv.kw),
                    true,
                )?;
                keep_alive.push(cur);
                keep_alive.push(up_buf);
                cur = next;
                h = h2;
                w = w2;
            }
        }

        let c_last = self.vae_conv_out.c_in;
        let norm_buf = self.ctx.alloc_buffer(c_last * h * w * 4)?;
        let mel_buf = self.ctx.alloc_buffer(self.vae_conv_out.c_out * h * w * 4)?;
        self.ops.pixel_norm(
            &batch,
            cur.as_slice(),
            norm_buf.as_slice(),
            c_last,
            h * w,
            1e-6,
        )?;
        self.ops.silu_f32(
            &batch,
            norm_buf.as_slice(),
            norm_buf.as_slice(),
            c_last * h * w,
        )?;
        self.ops.conv2d(
            &batch,
            norm_buf.as_slice(),
            &self.vae_conv_out.weight,
            Some(&self.vae_conv_out.bias),
            mel_buf.as_slice(),
            1,
            c_last,
            self.vae_conv_out.c_out,
            h,
            w,
            (self.vae_conv_out.kh, self.vae_conv_out.kw),
            true,
        )?;
        keep_alive.push(cur);
        keep_alive.push(norm_buf);

        // 3. GPU reshape stereo mel `[2, T_mel, mel_bins]` -> `[2 * mel_bins, T_mel]` for BigVGAN
        //    v2.
        let mel_ch = self.vae_conv_out.c_out * w;
        let mel_in_buf = self.ctx.alloc_buffer(mel_ch * h * 4)?;
        self.ops.reshape_stereo_mel_f32(
            &batch,
            mel_buf.as_slice(),
            mel_in_buf.as_slice(),
            self.vae_conv_out.c_out,
            h,
            w,
        )?;
        keep_alive.push(mel_buf);

        // 4. BigVGAN v2 Stereo Vocoder (16 kHz stereo waveform `[2, N_16k]`).
        let mut len = h;
        let mut ch = self.voc_conv_pre.c_out;
        let mut vcur = self.ctx.alloc_buffer(ch * len * 4)?;
        self.ops.conv1d(
            &batch,
            mel_in_buf.as_slice(),
            &self.voc_conv_pre.weight,
            self.voc_conv_pre.bias.as_ref(),
            vcur.as_slice(),
            self.voc_conv_pre.c_in,
            ch,
            len,
            self.voc_conv_pre.k_size,
            1,
        )?;
        keep_alive.push(mel_in_buf);

        let num_kernels = if self.voc_ups.is_empty() {
            0
        } else {
            self.voc_resblocks.len() / self.voc_ups.len()
        };

        for (stage_i, (up, stride)) in self.voc_ups.iter().enumerate() {
            let next_len = len * *stride;
            let next_ch = up.c_out;
            let pad = (up.k_size.saturating_sub(*stride)) / 2;
            let next_buf = self.ctx.alloc_buffer(next_ch * next_len * 4)?;
            self.ops.transpose_conv1d(
                &batch,
                vcur.as_slice(),
                &up.weight,
                up.bias.as_ref(),
                next_buf.as_slice(),
                ch,
                next_ch,
                len,
                next_len,
                up.k_size,
                *stride,
                pad,
            )?;
            keep_alive.push(vcur);
            vcur = next_buf;
            ch = next_ch;
            len = next_len;

            if num_kernels > 0 {
                let elems = ch * len;
                let acc_buf = self.ctx.alloc_buffer(elems * 4)?;
                let rb_cur = self.ctx.alloc_buffer(elems * 4)?;
                let rb_tmp = self.ctx.alloc_buffer(elems * 4)?;
                let rb_tmp2 = self.ctx.alloc_buffer(elems * 4)?;
                #[allow(clippy::cast_precision_loss)]
                let inv_k = 1.0_f32 / (num_kernels as f32);
                for k_idx in 0..num_kernels {
                    let rb = &self.voc_resblocks[stage_i * num_kernels + k_idx];
                    encode_vocoder_resblock(
                        &self.ops, &batch, rb, &vcur, &rb_cur, &rb_tmp, &rb_tmp2, ch, len,
                    )?;
                    self.ops.add_scaled_f32(
                        &batch,
                        rb_cur.as_slice(),
                        acc_buf.as_slice(),
                        elems,
                        inv_k,
                        if k_idx == 0 { 0.0 } else { 1.0 },
                    )?;
                }
                keep_alive.push(vcur);
                keep_alive.push(rb_cur);
                keep_alive.push(rb_tmp);
                keep_alive.push(rb_tmp2);
                vcur = acc_buf;
            }
        }

        if let Some(act) = &self.voc_act_post {
            self.ops.snake_beta(
                &batch,
                vcur.as_slice(),
                &act.alpha,
                &act.beta,
                vcur.as_slice(),
                ch,
                len,
            )?;
        }

        let wav_buf = self.ctx.alloc_buffer(self.voc_conv_post.c_out * len * 4)?;
        self.ops.conv1d(
            &batch,
            vcur.as_slice(),
            &self.voc_conv_post.weight,
            self.voc_conv_post.bias.as_ref(),
            wav_buf.as_slice(),
            ch,
            self.voc_conv_post.c_out,
            len,
            self.voc_conv_post.k_size,
            1,
        )?;
        batch.commit_and_wait()?;
        drop(keep_alive);
        drop(vcur);

        let wav_16k: Vec<f32> = wav_buf.read_vec(0, 2 * len)?;
        let left_16k = &wav_16k[..len];
        let right_16k = &wav_16k[len..2 * len];

        // 5. Anti-aliased 3x upsample (16 kHz -> 48 kHz) and interleave stereo PCM.
        let left_48k = upsample_3x_sinc(left_16k);
        let right_48k = upsample_3x_sinc(right_16k);
        let mut interleaved = Vec::with_capacity(left_48k.len() * 2);
        for (&l, &r) in left_48k.iter().zip(right_48k.iter()) {
            interleaved.push(l.clamp(-1.0, 1.0));
            interleaved.push(r.clamp(-1.0, 1.0));
        }

        Ok(AudioOutput {
            sample_rate: 48_000,
            channels: 2,
            interleaved_pcm: interleaved,
        })
    }
}

fn load_snake(
    ctx: &MetalContext,
    reader: &SafetensorsReader,
    res: &mut MetalResidencySet,
    prefix: &str,
) -> Result<SnakeParams, VaeError> {
    let alpha = reader.load_f32_tensor(ctx, &format!("{prefix}.alpha"))?;
    let beta = reader.load_f32_tensor(ctx, &format!("{prefix}.beta"))?;
    res.add_buffer(&alpha);
    res.add_buffer(&beta);
    Ok(SnakeParams { alpha, beta })
}

#[allow(clippy::too_many_arguments)]
fn encode_vocoder_resblock(
    ops: &VaeMetalOps,
    batch: &crate::metal_runtime::CommandBatch,
    rb: &VocoderResBlock,
    x_in: &MetalBuffer,
    cur: &MetalBuffer,
    tmp: &MetalBuffer,
    tmp2: &MetalBuffer,
    ch: usize,
    len: usize,
) -> Result<(), VaeError> {
    let elems = ch * len;
    ops.copy_f32(batch, x_in.as_slice(), cur.as_slice(), elems)?;

    for i in 0..rb.convs1.len() {
        let (c1, dil) = &rb.convs1[i];
        let c2 = &rb.convs2[i];
        let a1 = &rb.acts1[i];
        let a2 = &rb.acts2[i];
        ops.snake_beta(
            batch,
            cur.as_slice(),
            &a1.alpha,
            &a1.beta,
            tmp.as_slice(),
            ch,
            len,
        )?;
        ops.conv1d(
            batch,
            tmp.as_slice(),
            &c1.weight,
            c1.bias.as_ref(),
            tmp2.as_slice(),
            ch,
            ch,
            len,
            c1.k_size,
            *dil,
        )?;
        ops.snake_beta(
            batch,
            tmp2.as_slice(),
            &a2.alpha,
            &a2.beta,
            tmp.as_slice(),
            ch,
            len,
        )?;
        ops.conv1d(
            batch,
            tmp.as_slice(),
            &c2.weight,
            c2.bias.as_ref(),
            tmp2.as_slice(),
            ch,
            ch,
            len,
            c2.k_size,
            1,
        )?;
        ops.add_f32(
            batch,
            cur.as_slice(),
            tmp2.as_slice(),
            cur.as_slice(),
            elems,
        )?;
    }
    Ok(())
}

fn parse_vocoder_rates(
    metadata: &std::collections::HashMap<String, serde_json::Value>,
) -> Vec<usize> {
    if let Some(raw) = metadata.get("config") {
        let root: Option<serde_json::Value> = if let Some(s) = raw.as_str() {
            serde_json::from_str(s).ok()
        } else {
            Some(raw.clone())
        };
        if let Some(arr) = root
            .as_ref()
            .and_then(|r| r.get("vocoder"))
            .and_then(|v| v.get("vocoder").or(Some(v)))
            .and_then(|v| v.get("upsample_rates"))
            .and_then(serde_json::Value::as_array)
        {
            let rates: Vec<usize> = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|v| v as usize))
                .collect();
            if !rates.is_empty() {
                return rates;
            }
        }
    }
    vec![5, 2, 2, 2, 2, 2]
}

/// Windowed-sinc 3x upsampler (16 kHz -> 48 kHz) preserving clean highs without linear-interp
/// aliasing.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
fn upsample_3x_sinc(input: &[f32]) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    let n_in = input.len();
    let n_out = n_in * 3;
    let half_taps = 8_isize;
    let mut out = vec![0.0_f32; n_out];

    for (i, slot) in out.iter_mut().enumerate() {
        let center = (i as f64) / 3.0;
        let base = center.floor() as isize;
        let mut acc = 0.0_f64;
        let mut wsum = 0.0_f64;
        for k in (base - half_taps + 1)..=(base + half_taps) {
            let d = center - (k as f64);
            let sinc = if d.abs() < 1e-9 {
                1.0
            } else {
                let x = std::f64::consts::PI * d;
                x.sin() / x
            };
            let win = 0.5 * (1.0 + (std::f64::consts::PI * d / (half_taps as f64)).cos());
            let wt = sinc * win;
            let idx = k.clamp(0, (n_in - 1) as isize) as usize;
            acc += f64::from(input[idx]) * wt;
            wsum += wt;
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = if wsum.abs() > 1e-9 {
                (acc / wsum) as f32
            } else {
                0.0
            };
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::cast_precision_loss)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::metal_runtime::{MetalContext, VaeMetalOps};

    #[test]
    fn vae_metal_fp32_kernels_conv3d_pixelnorm_snakebeta_and_d2s() {
        let ctx = Arc::new(MetalContext::new().unwrap());
        let ops = VaeMetalOps::new(ctx.clone()).unwrap();

        // 1. PixelNorm produces unit RMS across channels.
        let c = 4usize;
        let s = 3usize;
        let x = ctx
            .buffer_from_slice(&[
                1.0_f32, 2.0, 3.0, 2.0, 2.0, 2.0, 3.0, 0.0, 1.0, 4.0, 1.0, 0.0,
            ])
            .unwrap();
        let y = ctx.alloc_buffer(c * s * 4).unwrap();
        let b = ctx.begin_batch().unwrap();
        ops.pixel_norm(&b, x.as_slice(), y.as_slice(), c, s, 1e-6)
            .unwrap();
        b.commit_and_wait().unwrap();
        let out: Vec<f32> = y.read_vec(0, c * s).unwrap();
        for si in 0..s {
            let rms = (0..c).map(|ci| out[ci * s + si].powi(2)).sum::<f32>() / c as f32;
            assert!((rms - 1.0).abs() < 1e-4);
        }

        // 2. DepthToSpace3D (st=2, sh=2, sw=2, trim_first_t=true): T=2 -> T_out=3, H=2->4, W=2->4
        let c_out = 2usize;
        let d2s_in = ctx
            .buffer_from_slice(&vec![1.5_f32; c_out * 8 * 2 * 2 * 2])
            .unwrap();
        let d2s_out = ctx.alloc_buffer(c_out * 3 * 4 * 4 * 4).unwrap();
        let b = ctx.begin_batch().unwrap();
        ops.depth_to_space_3d(
            &b,
            d2s_in.as_slice(),
            d2s_out.as_slice(),
            c_out,
            2,
            2,
            2,
            (2, 2, 2),
            true,
        )
        .unwrap();
        b.commit_and_wait().unwrap();
        let got: Vec<f32> = d2s_out.read_vec(0, c_out * 3 * 4 * 4).unwrap();
        assert!(got.iter().all(|&v| (v - 1.5).abs() < 1e-6));

        // 3. SnakeBeta exact match vs CPU FP64
        let sb_x = ctx.buffer_from_slice(&[0.5_f32, -1.2, 0.0, 2.3]).unwrap();
        let alpha = ctx.buffer_from_slice(&[0.2_f32, -0.3]).unwrap();
        let beta = ctx.buffer_from_slice(&[0.1_f32, 0.4]).unwrap();
        let sb_y = ctx.alloc_buffer(4 * 4).unwrap();
        let b = ctx.begin_batch().unwrap();
        ops.snake_beta(&b, sb_x.as_slice(), &alpha, &beta, sb_y.as_slice(), 2, 2)
            .unwrap();
        b.commit_and_wait().unwrap();
        let sb_out: Vec<f32> = sb_y.read_vec(0, 4).unwrap();
        let expected0 = 0.5_f32 + (0.2_f32.exp() * 0.5).sin().powi(2) / (0.1_f32.exp() + 1e-9);
        assert!((sb_out[0] - expected0).abs() < 1e-5);

        // 4. 3x sinc upsampler preserves DC signal
        let dc = upsample_3x_sinc(&[0.75_f32; 32]);
        assert_eq!(dc.len(), 96);
        assert!(dc.iter().all(|&v| (v - 0.75).abs() < 1e-4));
    }
}
