//! EAR-VAE2 2D `SpecDecoder` on native Apple Metal 3/4 (`clade:DES-438`, `clade:RES-186` §5).
//!
//! Architecture (`width = 128`):
//! 1. `bottleneck_block` (FP32 1D residual `128 -> 8192`) -> reshape `[T, F=8, C=1024]`
//! 2. `pre_split_block` (`1024 -> 2048`, `stride=(1,1)`, `F=8`) -> stereo split `L, R: [T, 8,
//!    1024]`
//! 3. Shared 7-stage `decoder_stream[0..7]` executed sequentially per stereo channel to halve peak
//!    unified memory (`F: 8 -> 16 -> 32 -> 64 -> 128 -> 512 -> 1024 -> 2048`, `T -> 4T`, `C: 1024
//!    -> 1024 -> 512 -> 512 -> 512 -> 256 -> 256 -> 128`)
//! 4. `output_conv` (`128 -> 2`, `7x7`, `pad=3`) -> FP32 centered 4096-pt iSTFT (`hop=480`).

use std::sync::Arc;

use half::f16;

use crate::{
    decoder::{
        error::{DecoderError, DecoderResult},
        istft::CenteredIstft,
    },
    metal_runtime::{
        MetalBuffer, MetalContext, MetalResidencySet, SafetensorsReader, ScratchArena,
        decoder_ops::{
            Conv2dParams, ConvTranspose2dParams, encode_add_f32, encode_bottleneck_to_nhwc_f16,
            encode_conv_transpose2d_phase_f16, encode_conv1d_k1_f32, encode_conv2d_direct_f16,
            encode_f16_to_f32, encode_snake_beta_1d_f32, encode_snake_beta_2d_f16,
            encode_split_stereo_nhwc_f16,
        },
    },
};

/// Single chunk slice descriptor produced by [`compute_decoder_chunks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderChunk {
    /// Inclusive latent start frame fed to the 2D decoder.
    pub start: usize,
    /// Exclusive latent end frame fed to the 2D decoder.
    pub end: usize,
    /// Local frame offset inside `[start..end)` where emitted audio begins.
    pub keep_local_start: usize,
    /// Local frame offset inside `[start..end)` where emitted audio ends.
    pub keep_local_end: usize,
}

/// Computes exact overlapping chunk boundaries matching upstream
/// `acemusic/backend/pytorch/audio_decoder.py:111-137` (`chunk_frames=128, overlap=32, hop=96`).
///
/// # Errors
/// Returns [`DecoderError::Shape`] if `chunk_frames == 0` or `overlap >= chunk_frames`.
pub fn compute_decoder_chunks(
    total_frames: usize,
    chunk_frames: usize,
    chunk_overlap: usize,
) -> DecoderResult<Vec<DecoderChunk>> {
    if chunk_frames == 0 || chunk_overlap >= chunk_frames {
        return Err(DecoderError::Shape(format!(
            "invalid chunk config: chunk_frames={chunk_frames}, chunk_overlap={chunk_overlap}"
        )));
    }
    if total_frames == 0 {
        return Ok(Vec::new());
    }
    if total_frames <= chunk_frames {
        return Ok(vec![DecoderChunk {
            start: 0,
            end: total_frames,
            keep_local_start: 0,
            keep_local_end: total_frames,
        }]);
    }

    let hop = chunk_frames - chunk_overlap;
    let margin = chunk_overlap / 2;
    let mut chunks = Vec::new();
    let mut emitted = 0usize;
    let mut start = 0usize;

    loop {
        let end = (start + chunk_frames).min(total_frames);
        let is_final = end == total_frames;
        let keep_global_end = if is_final {
            total_frames
        } else {
            end.saturating_sub(margin)
        };
        chunks.push(DecoderChunk {
            start,
            end,
            keep_local_start: emitted.saturating_sub(start),
            keep_local_end: keep_global_end.saturating_sub(start),
        });
        emitted = keep_global_end;
        if is_final {
            break;
        }
        let next_start = start + hop;
        start = if next_start + chunk_frames >= total_frames {
            total_frames.saturating_sub(chunk_frames)
        } else {
            next_start
        };
    }
    Ok(chunks)
}

/// Geometry descriptor for one 2D residual upsampling block (`DecoderBlock`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderBlockSpec {
    /// Input channels.
    pub c_in: usize,
    /// Output channels.
    pub c_out: usize,
    /// Input frequency bins.
    pub in_freq: usize,
    /// Time stride (`1` or `2`).
    pub stride_t: usize,
    /// Frequency stride (`1`, `2`, or `4`).
    pub stride_f: usize,
    /// Transposed conv kernel height (time).
    pub k_t: usize,
    /// Transposed conv kernel width (frequency).
    pub k_f: usize,
    /// Transposed conv time padding.
    pub pad_t: usize,
    /// Transposed conv frequency padding.
    pub pad_f: usize,
}

/// Upstream 7-stage `decoder_stream[0..7]` geometry for `width = 128` (`clade:RES-186` §5.1).
pub const EAR_VAE2_STREAM_SPECS: [DecoderBlockSpec; 7] = [
    DecoderBlockSpec {
        c_in: 1_024,
        c_out: 1_024,
        in_freq: 8,
        stride_t: 2,
        stride_f: 2,
        k_t: 4,
        k_f: 4,
        pad_t: 1,
        pad_f: 1,
    },
    DecoderBlockSpec {
        c_in: 1_024,
        c_out: 512,
        in_freq: 16,
        stride_t: 2,
        stride_f: 2,
        k_t: 4,
        k_f: 4,
        pad_t: 1,
        pad_f: 1,
    },
    DecoderBlockSpec {
        c_in: 512,
        c_out: 512,
        in_freq: 32,
        stride_t: 1,
        stride_f: 2,
        k_t: 3,
        k_f: 4,
        pad_t: 1,
        pad_f: 1,
    },
    DecoderBlockSpec {
        c_in: 512,
        c_out: 512,
        in_freq: 64,
        stride_t: 1,
        stride_f: 2,
        k_t: 3,
        k_f: 4,
        pad_t: 1,
        pad_f: 1,
    },
    DecoderBlockSpec {
        c_in: 512,
        c_out: 256,
        in_freq: 128,
        stride_t: 1,
        stride_f: 4,
        k_t: 3,
        k_f: 8,
        pad_t: 1,
        pad_f: 2,
    },
    DecoderBlockSpec {
        c_in: 256,
        c_out: 256,
        in_freq: 512,
        stride_t: 1,
        stride_f: 2,
        k_t: 3,
        k_f: 4,
        pad_t: 1,
        pad_f: 1,
    },
    DecoderBlockSpec {
        c_in: 256,
        c_out: 128,
        in_freq: 1024,
        stride_t: 1,
        stride_f: 2,
        k_t: 3,
        k_f: 4,
        pad_t: 1,
        pad_f: 1,
    },
];

/// GPU weights for one 2D residual upsampling block (`pre_split_block` or `decoder_stream.i`).
#[derive(Debug)]
pub struct DecoderBlockWeights {
    /// Block geometry.
    pub spec: DecoderBlockSpec,
    /// Per-frequency `SnakeBeta` `alpha[in_freq]` (FP32).
    pub act_alpha_f32: MetalBuffer,
    /// Per-frequency `SnakeBeta` `inverse_beta[in_freq]` (FP32).
    pub act_inv_beta_f32: MetalBuffer,
    /// `conv1` `[c_out, 3, 3, c_in]` (FP16) + FP32 bias `[c_out]`.
    pub conv1_weight_f16: MetalBuffer,
    /// `conv1` FP32 bias `[c_out]`.
    pub conv1_bias_f32: MetalBuffer,
    /// `transposed_conv` `[c_out, k_t, k_f, c_out]` (FP16).
    pub tconv_weight_f16: MetalBuffer,
    /// `transposed_conv` FP32 bias `[c_out]`.
    pub tconv_bias_f32: MetalBuffer,
    /// Shortcut `projection` `1x1` `[c_out, 1, 1, c_in]` (FP16).
    pub proj_weight_f16: MetalBuffer,
    /// Shortcut `projection` FP32 bias `[c_out]`.
    pub proj_bias_f32: MetalBuffer,
}

impl DecoderBlockWeights {
    fn add_to_residency(&self, res: &mut MetalResidencySet) {
        res.add_buffer(&self.act_alpha_f32);
        res.add_buffer(&self.act_inv_beta_f32);
        res.add_buffer(&self.conv1_weight_f16);
        res.add_buffer(&self.conv1_bias_f32);
        res.add_buffer(&self.tconv_weight_f16);
        res.add_buffer(&self.tconv_bias_f32);
        res.add_buffer(&self.proj_weight_f16);
        res.add_buffer(&self.proj_bias_f32);
    }
}

/// GPU weights for the 1D FP32 residual bottleneck (`128 -> 2048`).
#[derive(Debug)]
pub struct Bottleneck1dWeights {
    /// `act.alpha[in_ch]` (FP32).
    pub act1_alpha: MetalBuffer,
    /// `act.inverse_beta[in_ch]` (FP32).
    pub act1_inv_beta: MetalBuffer,
    /// `conv1.weight[out_ch, in_ch]` (FP32).
    pub conv1_weight: MetalBuffer,
    /// `conv1.bias[out_ch]` (FP32).
    pub conv1_bias: MetalBuffer,
    /// `act2.alpha[out_ch]` (FP32).
    pub act2_alpha: MetalBuffer,
    /// `act2.inverse_beta[out_ch]` (FP32).
    pub act2_inv_beta: MetalBuffer,
    /// `conv2.weight[out_ch, out_ch]` (FP32).
    pub conv2_weight: MetalBuffer,
    /// `conv2.bias[out_ch]` (FP32).
    pub conv2_bias: MetalBuffer,
    /// `shortcut.weight[out_ch, in_ch]` (FP32).
    pub shortcut_weight: MetalBuffer,
    /// `shortcut.bias[out_ch]` (FP32).
    pub shortcut_bias: MetalBuffer,
    /// Input latent channels (`128`).
    pub in_channels: usize,
    /// Expanded channels (`2048` = `8 * 256`).
    pub out_channels: usize,
}

/// Decoded stereo 48 kHz FP32 audio buffers.
#[derive(Debug, Clone)]
pub struct StereoPcm {
    /// Left channel FP32 samples.
    pub left: Vec<f32>,
    /// Right channel FP32 samples.
    pub right: Vec<f32>,
}

/// Fine-grained progress snapshot emitted during [`SpecDecoder::decode_latents_with_progress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderProgress {
    /// 1-based active chunk index (`1..=total_chunks`).
    pub chunk_index: usize,
    /// Total overlapping decoder chunks for this window.
    pub total_chunks: usize,
    /// Current stereo stream label (`"pre"`, `"L"`, or `"R"`).
    pub channel: &'static str,
    /// 1-based completed stage within the current chunk (`1..=total_stages`).
    pub stage: usize,
    /// Total stages per chunk (`1 + 2 * (stream_blocks + 1)`).
    pub total_stages: usize,
    /// Cumulative completed stage units across all chunks (`1..=total_units`).
    pub completed_units: usize,
    /// Total stage units across all chunks.
    pub total_units: usize,
    /// Estimated latent frames decoded so far within this `decode_latents` call.
    pub decoded_frames: usize,
}

/// Reusable GPU scratch workspace allocated once per [`SpecDecoder::decode_latents_with_progress`]
/// call so multi-chunk decoding avoids repeated ~1 GiB Metal buffer allocation and page-fault
/// stalls.
struct DecoderChunkWorkspace {
    lat_buf: MetalBuffer,
    pre_arena: ScratchArena,
    left_in_buf: MetalBuffer,
    right_in_buf: MetalBuffer,
    ping: MetalBuffer,
    pong: MetalBuffer,
    stream_arena: ScratchArena,
    left_spec_f16: MetalBuffer,
    left_spec_f32: MetalBuffer,
    right_spec_f16: MetalBuffer,
    right_spec_f32: MetalBuffer,
}

/// Resident EAR-VAE2 2D `SpecDecoder` running on native Apple Metal 3/4.
#[derive(Debug)]
pub struct SpecDecoder {
    ctx: Arc<MetalContext>,
    bottleneck: Bottleneck1dWeights,
    pre_split: DecoderBlockWeights,
    stream: Vec<DecoderBlockWeights>,
    output_conv_weight_f16: MetalBuffer,
    output_conv_bias_f32: MetalBuffer,
    output_kernel: usize,
    istft: CenteredIstft,
    chunk_frames: usize,
    chunk_overlap: usize,
    _residency: MetalResidencySet,
}

impl SpecDecoder {
    /// Builds a resident [`SpecDecoder`] from loaded GPU weights and pins them into a
    /// [`MetalResidencySet`].
    ///
    /// # Errors
    /// Returns [`DecoderError`] if iSTFT or residency setup fails.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        ctx: Arc<MetalContext>,
        bottleneck: Bottleneck1dWeights,
        pre_split: DecoderBlockWeights,
        stream: Vec<DecoderBlockWeights>,
        output_conv_weight_f16: MetalBuffer,
        output_conv_bias_f32: MetalBuffer,
        output_kernel: usize,
        fft_size: usize,
        hop_size: usize,
        chunk_frames: usize,
        chunk_overlap: usize,
    ) -> DecoderResult<Self> {
        let istft = CenteredIstft::new(fft_size, hop_size)?;
        let mut residency = ctx.new_residency_set(128)?;
        residency.add_buffer(&bottleneck.act1_alpha);
        residency.add_buffer(&bottleneck.act1_inv_beta);
        residency.add_buffer(&bottleneck.conv1_weight);
        residency.add_buffer(&bottleneck.conv1_bias);
        residency.add_buffer(&bottleneck.act2_alpha);
        residency.add_buffer(&bottleneck.act2_inv_beta);
        residency.add_buffer(&bottleneck.conv2_weight);
        residency.add_buffer(&bottleneck.conv2_bias);
        residency.add_buffer(&bottleneck.shortcut_weight);
        residency.add_buffer(&bottleneck.shortcut_bias);
        pre_split.add_to_residency(&mut residency);
        for blk in &stream {
            blk.add_to_residency(&mut residency);
        }
        residency.add_buffer(&output_conv_weight_f16);
        residency.add_buffer(&output_conv_bias_f32);
        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            bottleneck,
            pre_split,
            stream,
            output_conv_weight_f16,
            output_conv_bias_f32,
            output_kernel,
            istft,
            chunk_frames,
            chunk_overlap,
            _residency: residency,
        })
    }

    /// Loads the folded EAR-VAE2 2D `SpecDecoder` directly from `audio_decoder/weights.safetensors`
    /// (`clade:RES-186` §5, `acemusic/backend/pytorch/audio_decoder.py`).
    ///
    /// Expects the official release bundle format where `weight_norm` and `SnakeBeta`
    /// `alpha`/`inverse_beta` are pre-folded and 2D convolution weights are stored in
    /// `[C_out, K_t, K_f, C_in]` layout matching our Metal kernels with zero permutation.
    ///
    /// # Errors
    /// Returns [`DecoderError`] on missing tensor, shape mismatch, or Metal failure.
    #[allow(clippy::too_many_lines)]
    pub fn from_safetensors(
        ctx: Arc<MetalContext>,
        reader: &SafetensorsReader,
        fft_size: usize,
        hop_size: usize,
        chunk_frames: usize,
        chunk_overlap: usize,
    ) -> DecoderResult<Self> {
        let check_shape = |name: &str, expected: &[usize]| -> DecoderResult<()> {
            let info = reader
                .info(name)
                .ok_or_else(|| DecoderError::Shape(format!("missing decoder tensor '{name}'")))?;
            if info.shape.as_slice() != expected {
                return Err(DecoderError::Shape(format!(
                    "decoder tensor '{name}' shape {:?} != expected {expected:?}",
                    info.shape
                )));
            }
            Ok(())
        };

        let bn_info = reader
            .info("bottleneck_block.conv1.weight")
            .ok_or_else(|| {
                DecoderError::Shape(
                    "missing decoder tensor 'bottleneck_block.conv1.weight'".to_owned(),
                )
            })?;
        let &[bn_out, bn_in] = bn_info.shape.as_slice() else {
            return Err(DecoderError::Shape(format!(
                "invalid bottleneck_block.conv1.weight shape {:?}",
                bn_info.shape
            )));
        };
        check_shape("bottleneck_block.conv2.weight", &[bn_out, bn_out])?;
        check_shape("bottleneck_block.shortcut.weight", &[bn_out, bn_in])?;

        let bottleneck = Bottleneck1dWeights {
            act1_alpha: reader.load_f32_buffer(&ctx, "bottleneck_block.act.alpha")?,
            act1_inv_beta: reader.load_f32_buffer(&ctx, "bottleneck_block.act.inverse_beta")?,
            conv1_weight: reader.load_f32_buffer(&ctx, "bottleneck_block.conv1.weight")?,
            conv1_bias: reader.load_f32_buffer(&ctx, "bottleneck_block.conv1.bias")?,
            act2_alpha: reader.load_f32_buffer(&ctx, "bottleneck_block.act2.alpha")?,
            act2_inv_beta: reader.load_f32_buffer(&ctx, "bottleneck_block.act2.inverse_beta")?,
            conv2_weight: reader.load_f32_buffer(&ctx, "bottleneck_block.conv2.weight")?,
            conv2_bias: reader.load_f32_buffer(&ctx, "bottleneck_block.conv2.bias")?,
            shortcut_weight: reader.load_f32_buffer(&ctx, "bottleneck_block.shortcut.weight")?,
            shortcut_bias: reader.load_f32_buffer(&ctx, "bottleneck_block.shortcut.bias")?,
            in_channels: bn_in,
            out_channels: bn_out,
        };

        let load_block = |prefix: &str,
                          spec: DecoderBlockSpec|
         -> DecoderResult<DecoderBlockWeights> {
            check_shape(&format!("{prefix}.act.alpha"), &[spec.in_freq])?;
            check_shape(
                &format!("{prefix}.conv1.weight"),
                &[spec.c_out, 3, 3, spec.c_in],
            )?;
            check_shape(
                &format!("{prefix}.transposed_conv.weight"),
                &[spec.c_out, spec.k_t, spec.k_f, spec.c_out],
            )?;
            check_shape(
                &format!("{prefix}.projection.weight"),
                &[spec.c_out, spec.c_in],
            )?;
            Ok(DecoderBlockWeights {
                spec,
                act_alpha_f32: reader.load_f32_buffer(&ctx, &format!("{prefix}.act.alpha"))?,
                act_inv_beta_f32: reader
                    .load_f32_buffer(&ctx, &format!("{prefix}.act.inverse_beta"))?,
                conv1_weight_f16: reader
                    .load_f16_buffer(&ctx, &format!("{prefix}.conv1.weight"))?,
                conv1_bias_f32: reader.load_f32_buffer(&ctx, &format!("{prefix}.conv1.bias"))?,
                tconv_weight_f16: reader
                    .load_f16_buffer(&ctx, &format!("{prefix}.transposed_conv.weight"))?,
                tconv_bias_f32: reader
                    .load_f32_buffer(&ctx, &format!("{prefix}.transposed_conv.bias"))?,
                proj_weight_f16: reader
                    .load_f16_buffer(&ctx, &format!("{prefix}.projection.weight"))?,
                proj_bias_f32: reader
                    .load_f32_buffer(&ctx, &format!("{prefix}.projection.bias"))?,
            })
        };

        let pre_split_spec = DecoderBlockSpec {
            c_in: 1_024,
            c_out: 2_048,
            in_freq: 8,
            stride_t: 1,
            stride_f: 1,
            k_t: 3,
            k_f: 3,
            pad_t: 1,
            pad_f: 1,
        };
        let pre_split = load_block("pre_split_block", pre_split_spec)?;

        let mut stream = Vec::with_capacity(EAR_VAE2_STREAM_SPECS.len());
        for (idx, &spec) in EAR_VAE2_STREAM_SPECS.iter().enumerate() {
            stream.push(load_block(&format!("decoder_stream.{idx}"), spec)?);
        }

        let last_c = EAR_VAE2_STREAM_SPECS.last().map_or(128, |spec| spec.c_out);
        check_shape("output_conv.weight", &[2, 7, 7, last_c])?;
        let output_conv_weight_f16 = reader.load_f16_buffer(&ctx, "output_conv.weight")?;
        let output_conv_bias_f32 = reader.load_f32_buffer(&ctx, "output_conv.bias")?;

        Self::from_parts(
            ctx,
            bottleneck,
            pre_split,
            stream,
            output_conv_weight_f16,
            output_conv_bias_f32,
            7,
            fft_size,
            hop_size,
            chunk_frames,
            chunk_overlap,
        )
    }

    /// Decodes a latent sequence `[total_frames, in_channels]` (FP32) into 48 kHz stereo PCM
    /// using overlapping chunks (`chunk_frames=128, chunk_overlap=32`) to keep peak unified memory
    /// constant regardless of song length (up to 10 minutes).
    ///
    /// # Errors
    /// Returns [`DecoderError`] on shape mismatch or Metal/iSTFT execution failure.
    pub fn decode_latents(
        &self,
        latents_f32: &[f32],
        total_frames: usize,
    ) -> DecoderResult<StereoPcm> {
        self.decode_latents_with_progress(latents_f32, total_frames, |_| Ok(()))
    }

    /// Decodes a latent sequence like [`Self::decode_latents`] while invoking `on_progress` after
    /// each chunk pre-split, each stereo `decoder_stream` block, and each channel iSTFT.
    /// Returning an error from `on_progress` aborts decoding promptly (cooperative cancellation).
    ///
    /// # Errors
    /// Returns [`DecoderError`] on shape mismatch, callback cancellation, or Metal/iSTFT failure.
    pub fn decode_latents_with_progress<F>(
        &self,
        latents_f32: &[f32],
        total_frames: usize,
        mut on_progress: F,
    ) -> DecoderResult<StereoPcm>
    where
        F: FnMut(DecoderProgress) -> DecoderResult<()>,
    {
        let in_ch = self.bottleneck.in_channels;
        if latents_f32.len() != total_frames.saturating_mul(in_ch) {
            return Err(DecoderError::Shape(format!(
                "latent len {} != {total_frames} * {in_ch}",
                latents_f32.len()
            )));
        }
        if total_frames == 0 {
            return Ok(StereoPcm {
                left: Vec::new(),
                right: Vec::new(),
            });
        }

        let chunks = compute_decoder_chunks(total_frames, self.chunk_frames, self.chunk_overlap)?;
        let total_chunks = chunks.len();
        let stages_per_chunk = 1 + 2 * (self.stream.len() + 1);
        let total_units = total_chunks.saturating_mul(stages_per_chunk).max(1);
        let time_scale: usize = self.stream.iter().map(|b| b.spec.stride_t).product();
        let samples_per_frame = time_scale * self.istft.hop_size();
        tracing::trace!(
            total_frames,
            num_chunks = total_chunks,
            samples_per_frame,
            "decoding latents through EAR-VAE2 Metal SpecDecoder"
        );
        let mut out_left = Vec::with_capacity(total_frames * samples_per_frame);
        let mut out_right = Vec::with_capacity(total_frames * samples_per_frame);
        let mut emitted_frames = 0usize;
        let max_chunk_frames = chunks
            .iter()
            .map(|c| c.end.saturating_sub(c.start))
            .max()
            .unwrap_or(0);
        let mut ws = self.alloc_chunk_workspace(max_chunk_frames)?;

        for (chunk_idx, chunk) in chunks.into_iter().enumerate() {
            let chunk_len = chunk.end - chunk.start;
            let chunk_keep_frames = chunk.keep_local_end.saturating_sub(chunk.keep_local_start);
            let Some(chunk_latents) = latents_f32.get(chunk.start * in_ch..chunk.end * in_ch)
            else {
                return Err(DecoderError::Shape("chunk slice out of bounds".to_owned()));
            };
            let decoded = self.decode_single_chunk(
                &mut ws,
                chunk_latents,
                chunk_len,
                chunk_idx + 1,
                total_chunks,
                stages_per_chunk,
                total_units,
                emitted_frames,
                chunk_keep_frames,
                &mut on_progress,
            )?;
            let s0 = chunk.keep_local_start * samples_per_frame;
            let s1 = chunk.keep_local_end * samples_per_frame;
            if let (Some(l_slice), Some(r_slice)) =
                (decoded.left.get(s0..s1), decoded.right.get(s0..s1))
            {
                out_left.extend_from_slice(l_slice);
                out_right.extend_from_slice(r_slice);
            }
            emitted_frames = emitted_frames.saturating_add(chunk_keep_frames);
        }
        Ok(StereoPcm {
            left: out_left,
            right: out_right,
        })
    }

    fn alloc_chunk_workspace(&self, max_frames: usize) -> DecoderResult<DecoderChunkWorkspace> {
        let in_ch = self.bottleneck.in_channels;
        let exp_ch = self.bottleneck.out_channels;
        let init_freq = self.pre_split.spec.in_freq;
        let pre_in_ch = self.pre_split.spec.c_in;
        let split_ch = self.pre_split.spec.c_out / 2;
        if pre_in_ch.saturating_mul(init_freq) != exp_ch {
            return Err(DecoderError::Shape(format!(
                "bottleneck out_channels {exp_ch} != pre_split c_in ({pre_in_ch}) * in_freq \
                 ({init_freq})"
            )));
        }

        let half_elems = max_frames * init_freq * split_ch;
        let pre_arena_bytes = (max_frames
            * (in_ch * 4 + exp_ch * 16 + init_freq * self.pre_split.spec.c_out * 10)
            + 64 * 1024)
            .max(4 * 1024 * 1024);

        let mut max_io_bytes = half_elems * 2;
        let mut max_arena_bytes = 1024 * 1024usize;
        let mut final_t = max_frames;
        let mut final_f = init_freq;
        for blk in &self.stream {
            let nt = final_t * blk.spec.stride_t;
            let nf = final_f * blk.spec.stride_f;
            max_io_bytes = max_io_bytes.max(nt * nf * blk.spec.c_out * 2);
            max_arena_bytes = max_arena_bytes
                .max(final_t * final_f * (blk.spec.c_in + blk.spec.c_out * 2) * 2 + 64 * 1024);
            final_t = nt;
            final_f = nf;
        }
        let max_spec_elems = (final_t * final_f * 2).max(1);

        Ok(DecoderChunkWorkspace {
            lat_buf: self.ctx.alloc_buffer((max_frames * in_ch * 4).max(4))?,
            pre_arena: ScratchArena::new(&self.ctx, pre_arena_bytes)?,
            left_in_buf: self.ctx.alloc_buffer((half_elems * 2).max(4))?,
            right_in_buf: self.ctx.alloc_buffer((half_elems * 2).max(4))?,
            ping: self.ctx.alloc_buffer(max_io_bytes.max(4))?,
            pong: self.ctx.alloc_buffer(max_io_bytes.max(4))?,
            stream_arena: ScratchArena::new(&self.ctx, max_arena_bytes)?,
            left_spec_f16: self.ctx.alloc_buffer(max_spec_elems * 2)?,
            left_spec_f32: self.ctx.alloc_buffer(max_spec_elems * 4)?,
            right_spec_f16: self.ctx.alloc_buffer(max_spec_elems * 2)?,
            right_spec_f32: self.ctx.alloc_buffer(max_spec_elems * 4)?,
        })
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn decode_single_chunk<F>(
        &self,
        ws: &mut DecoderChunkWorkspace,
        latents: &[f32],
        frames: usize,
        chunk_index: usize,
        total_chunks: usize,
        stages_per_chunk: usize,
        total_units: usize,
        emitted_frames_before: usize,
        chunk_keep_frames: usize,
        on_progress: &mut F,
    ) -> DecoderResult<StereoPcm>
    where
        F: FnMut(DecoderProgress) -> DecoderResult<()>,
    {
        let in_ch = self.bottleneck.in_channels;
        let exp_ch = self.bottleneck.out_channels;
        let init_freq = self.pre_split.spec.in_freq;
        let pre_in_ch = self.pre_split.spec.c_in;
        let split_ch = self.pre_split.spec.c_out / 2;

        {
            ws.pre_arena.reset();
            ws.lat_buf.write_slice(0, latents)?;
            let pre_out_elems = frames * init_freq * self.pre_split.spec.c_out;
            let bn_act1 = ws.pre_arena.alloc_elems::<f32>(frames * in_ch)?;
            let bn_h1 = ws.pre_arena.alloc_elems::<f32>(frames * exp_ch)?;
            let bn_h2 = ws.pre_arena.alloc_elems::<f32>(frames * exp_ch)?;
            let bn_sc = ws.pre_arena.alloc_elems::<f32>(frames * exp_ch)?;
            let pre_in_f16 = ws.pre_arena.alloc_elems::<f16>(frames * exp_ch)?;
            let pre_out = ws.pre_arena.alloc_elems::<f16>(pre_out_elems)?;

            let batch = self.ctx.begin_unretained_batch()?;
            encode_snake_beta_1d_f32(
                &self.ctx,
                &batch,
                ws.lat_buf.as_slice(),
                self.bottleneck.act1_alpha.as_slice(),
                self.bottleneck.act1_inv_beta.as_slice(),
                bn_act1,
                frames,
                in_ch,
            )?;
            encode_conv1d_k1_f32(
                &self.ctx,
                &batch,
                bn_act1,
                self.bottleneck.conv1_weight.as_slice(),
                Some(self.bottleneck.conv1_bias.as_slice()),
                bn_h1,
                frames,
                in_ch,
                exp_ch,
            )?;
            encode_conv1d_k1_f32(
                &self.ctx,
                &batch,
                ws.lat_buf.as_slice(),
                self.bottleneck.shortcut_weight.as_slice(),
                Some(self.bottleneck.shortcut_bias.as_slice()),
                bn_sc,
                frames,
                in_ch,
                exp_ch,
            )?;
            encode_snake_beta_1d_f32(
                &self.ctx,
                &batch,
                bn_h1,
                self.bottleneck.act2_alpha.as_slice(),
                self.bottleneck.act2_inv_beta.as_slice(),
                bn_h1,
                frames,
                exp_ch,
            )?;
            encode_conv1d_k1_f32(
                &self.ctx,
                &batch,
                bn_h1,
                self.bottleneck.conv2_weight.as_slice(),
                Some(self.bottleneck.conv2_bias.as_slice()),
                bn_h2,
                frames,
                exp_ch,
                exp_ch,
            )?;
            encode_add_f32(&self.ctx, &batch, bn_h2, bn_sc, bn_h2, frames * exp_ch)?;
            // Upstream layout transform: [T, 256, 8] (f32) -> NHWC [T, 8, 256] (f16).
            encode_bottleneck_to_nhwc_f16(
                &self.ctx, &batch, bn_h2, pre_in_f16, frames, pre_in_ch, init_freq,
            )?;

            self.encode_decoder_block(
                &batch,
                &ws.pre_arena,
                &self.pre_split,
                pre_in_f16,
                pre_out,
                frames,
            )?;
            encode_split_stereo_nhwc_f16(
                &self.ctx,
                &batch,
                pre_out,
                ws.left_in_buf.as_slice(),
                ws.right_in_buf.as_slice(),
                frames * init_freq,
                split_ch,
            )?;
            batch.commit_and_wait()?;
        }

        let chunk_base_units = (chunk_index - 1).saturating_mul(stages_per_chunk);
        let report_stage = |stage: usize, channel: &'static str, cb: &mut F| -> DecoderResult<()> {
            let est_chunk_frames =
                chunk_keep_frames.saturating_mul(stage) / stages_per_chunk.max(1);
            cb(DecoderProgress {
                chunk_index,
                total_chunks,
                channel,
                stage,
                total_stages: stages_per_chunk,
                completed_units: chunk_base_units.saturating_add(stage),
                total_units,
                decoded_frames: emitted_frames_before.saturating_add(est_chunk_frames),
            })
        };

        report_stage(1, "pre", on_progress)?;

        let per_ch_stages = self.stream.len() + 1;
        // Pipeline GPU R-channel execution with CPU L-channel iSTFT using pre-faulted reusable
        // workspace buffers:
        // 1) Run L GPU decode and wait for its spectrogram buffer.
        let (left_inflight, cur_t, cur_f) = self.submit_one_stereo_channel_gpu_async(
            &ws.left_in_buf,
            &ws.ping,
            &ws.pong,
            &ws.stream_arena,
            &ws.left_spec_f16,
            &ws.left_spec_f32,
            frames,
            init_freq,
        )?;
        left_inflight.wait()?;
        // 2) Immediately launch R GPU decode asynchronously (reuses ping/pong/arena safely because
        //    L finished; writes into separate right_spec_f16/right_spec_f32).
        let (right_inflight, _rt, _rf) = self.submit_one_stereo_channel_gpu_async(
            &ws.right_in_buf,
            &ws.ping,
            &ws.pong,
            &ws.stream_arena,
            &ws.right_spec_f16,
            &ws.right_spec_f32,
            frames,
            init_freq,
        )?;
        // 3) Run L CPU iSTFT in parallel while GPU executes R channel!
        let spec_elems = cur_t * cur_f * 2;
        let left_host = ws.left_spec_f32.read_vec::<f32>(0, spec_elems)?;
        let left_pcm = self.istft.inverse(&left_host, cur_t, cur_f)?;
        report_stage(1 + per_ch_stages, "L", on_progress)?;
        // 4) Wait for R GPU completion and run R CPU iSTFT.
        right_inflight.wait()?;
        let right_host = ws.right_spec_f32.read_vec::<f32>(0, spec_elems)?;
        let right_pcm = self.istft.inverse(&right_host, cur_t, cur_f)?;
        report_stage(1 + 2 * per_ch_stages, "R", on_progress)?;
        Ok(StereoPcm {
            left: left_pcm,
            right: right_pcm,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_one_stereo_channel_gpu_async(
        &self,
        channel_in: &MetalBuffer,
        ping: &MetalBuffer,
        pong: &MetalBuffer,
        arena: &ScratchArena,
        spec_f16: &MetalBuffer,
        spec_f32: &MetalBuffer,
        init_t: usize,
        init_f: usize,
    ) -> DecoderResult<(crate::metal_runtime::InflightBatch, usize, usize)> {
        let mut cur_t = init_t;
        let mut cur_f = init_f;
        let mut final_t = init_t;
        let mut final_f = init_f;
        for blk in &self.stream {
            final_t *= blk.spec.stride_t;
            final_f *= blk.spec.stride_f;
        }
        let spec_elems = final_t * final_f * 2;
        let last_c = self
            .stream
            .last()
            .map_or(self.pre_split.spec.c_out / 2, |b| b.spec.c_out);

        // Encode all 7 decoder_stream blocks + output_conv + f16->f32 into ONE unretained batch!
        let batch = self.ctx.begin_unretained_batch()?;
        let mut use_ping_out = true;
        let mut last_out_is_ping = false;

        for (blk_idx, blk) in self.stream.iter().enumerate() {
            arena.reset();
            let in_slice = if blk_idx == 0 {
                channel_in.as_slice()
            } else if last_out_is_ping {
                ping.as_slice()
            } else {
                pong.as_slice()
            };
            let out_slice = if use_ping_out {
                ping.as_slice()
            } else {
                pong.as_slice()
            };
            self.encode_decoder_block(&batch, arena, blk, in_slice, out_slice, cur_t)?;
            cur_t *= blk.spec.stride_t;
            cur_f *= blk.spec.stride_f;
            last_out_is_ping = use_ping_out;
            use_ping_out = !use_ping_out;
        }

        let final_in = if self.stream.is_empty() {
            channel_in.as_slice()
        } else if last_out_is_ping {
            ping.as_slice()
        } else {
            pong.as_slice()
        };
        encode_conv2d_direct_f16(
            &self.ctx,
            &batch,
            final_in,
            self.output_conv_weight_f16.as_slice(),
            Some(self.output_conv_bias_f32.as_slice()),
            spec_f16.as_slice(),
            Conv2dParams {
                time_len: cur_t,
                freq_bins: cur_f,
                c_in: last_c,
                c_out: 2,
                k_t: self.output_kernel,
                k_f: self.output_kernel,
                pad_t: self.output_kernel / 2,
                pad_f: self.output_kernel / 2,
            },
        )?;
        encode_f16_to_f32(
            &self.ctx,
            &batch,
            spec_f16.as_slice(),
            spec_f32.as_slice(),
            spec_elems,
        )?;
        let inflight = batch.commit_async();
        Ok((inflight, cur_t, cur_f))
    }

    fn encode_decoder_block(
        &self,
        batch: &crate::metal_runtime::CommandBatch,
        arena: &ScratchArena,
        blk: &DecoderBlockWeights,
        input: crate::metal_runtime::BufferSlice<'_>,
        output: crate::metal_runtime::BufferSlice<'_>,
        cur_t: usize,
    ) -> DecoderResult<()> {
        let s = blk.spec;
        let act1 = arena.alloc_elems::<f16>(cur_t * s.in_freq * s.c_in)?;
        let conv1_out = arena.alloc_elems::<f16>(cur_t * s.in_freq * s.c_out)?;
        let shortcut_proj = arena.alloc_elems::<f16>(cur_t * s.in_freq * s.c_out)?;

        // Main: act -> conv1 (3x3) -> act (reused!) -> transposed_conv + fused nearest shortcut
        encode_snake_beta_2d_f16(
            &self.ctx,
            batch,
            input,
            blk.act_alpha_f32.as_slice(),
            blk.act_inv_beta_f32.as_slice(),
            act1,
            cur_t,
            s.in_freq,
            s.c_in,
        )?;
        // Shortcut: 1x1 projection before upsampling (commutes with nearest-neighbor upsample!)
        encode_conv2d_direct_f16(
            &self.ctx,
            batch,
            input,
            blk.proj_weight_f16.as_slice(),
            Some(blk.proj_bias_f32.as_slice()),
            shortcut_proj,
            Conv2dParams {
                time_len: cur_t,
                freq_bins: s.in_freq,
                c_in: s.c_in,
                c_out: s.c_out,
                k_t: 1,
                k_f: 1,
                pad_t: 0,
                pad_f: 0,
            },
        )?;

        encode_conv2d_direct_f16(
            &self.ctx,
            batch,
            act1,
            blk.conv1_weight_f16.as_slice(),
            Some(blk.conv1_bias_f32.as_slice()),
            conv1_out,
            Conv2dParams {
                time_len: cur_t,
                freq_bins: s.in_freq,
                c_in: s.c_in,
                c_out: s.c_out,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            },
        )?;

        // Upstream reuses `blk.act` (same per-frequency parameters) a second time after `conv1`.
        encode_snake_beta_2d_f16(
            &self.ctx,
            batch,
            conv1_out,
            blk.act_alpha_f32.as_slice(),
            blk.act_inv_beta_f32.as_slice(),
            conv1_out,
            cur_t,
            s.in_freq,
            s.c_out,
        )?;

        encode_conv_transpose2d_phase_f16(
            &self.ctx,
            batch,
            conv1_out,
            blk.tconv_weight_f16.as_slice(),
            Some(blk.tconv_bias_f32.as_slice()),
            Some(shortcut_proj),
            output,
            ConvTranspose2dParams {
                in_t: cur_t,
                in_f: s.in_freq,
                c_in: s.c_out,
                c_out: s.c_out,
                k_t: s.k_t,
                k_f: s.k_f,
                stride_t: s.stride_t,
                stride_f: s.stride_f,
                pad_t: s.pad_t,
                pad_f: s.pad_f,
            },
        )?;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::decoder::mastering::{master_stereo_pcm, write_wav_24bit_stereo};

    #[test]
    fn test_should_compute_upstream_overlapping_decoder_chunks() {
        let chunks = compute_decoder_chunks(260, 128, 32);
        assert!(chunks.is_ok());
        if let Ok(chunks) = chunks {
            assert_eq!(chunks.len(), 3);
            assert_eq!(
                chunks.first().map(|c| (c.start, c.end, c.keep_local_end)),
                Some((0, 128, 112))
            );
            assert_eq!(chunks.last().map(|c| (c.start, c.end)), Some((132, 260)));
            let total_kept: usize = chunks
                .iter()
                .map(|c| c.keep_local_end - c.keep_local_start)
                .sum();
            assert_eq!(total_kept, 260);
        }
    }

    fn f32_buf(ctx: &MetalContext, n: usize, val: f32) -> MetalBuffer {
        ctx.buffer_from_slice(&vec![val; n])
            .unwrap_or_else(|_| unreachable!())
    }

    fn f16_buf(ctx: &MetalContext, n: usize, scale: f32) -> MetalBuffer {
        let v: Vec<f16> = (0..n)
            .map(|i| f16::from_f32(((i % 11) as f32 - 5.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).unwrap_or_else(|_| unreachable!())
    }

    fn synthetic_block(ctx: &MetalContext, spec: DecoderBlockSpec) -> DecoderBlockWeights {
        DecoderBlockWeights {
            spec,
            act_alpha_f32: f32_buf(ctx, spec.in_freq, 1.0),
            act_inv_beta_f32: f32_buf(ctx, spec.in_freq, 0.5),
            conv1_weight_f16: f16_buf(ctx, spec.c_out * 9 * spec.c_in, 0.02),
            conv1_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
            tconv_weight_f16: f16_buf(ctx, spec.c_out * spec.k_t * spec.k_f * spec.c_out, 0.02),
            tconv_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
            proj_weight_f16: f16_buf(ctx, spec.c_out * spec.c_in, 0.02),
            proj_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
        }
    }

    #[test]
    fn test_should_run_synthetic_ear_vae2_metal_decode_to_mastered_wav() {
        let ctx = Arc::new(MetalContext::new().unwrap_or_else(|_| unreachable!()));
        // Mini 2-stage EAR-VAE2: F: 4 -> 8 -> 16 (fft_size=32, hop=8), T: T -> 2T -> 4T
        let bn = Bottleneck1dWeights {
            act1_alpha: f32_buf(&ctx, 8, 1.0),
            act1_inv_beta: f32_buf(&ctx, 8, 0.5),
            conv1_weight: f32_buf(&ctx, 32 * 8, 0.02),
            conv1_bias: f32_buf(&ctx, 32, 0.0),
            act2_alpha: f32_buf(&ctx, 32, 1.0),
            act2_inv_beta: f32_buf(&ctx, 32, 0.5),
            conv2_weight: f32_buf(&ctx, 32 * 32, 0.01),
            conv2_bias: f32_buf(&ctx, 32, 0.0),
            shortcut_weight: f32_buf(&ctx, 32 * 8, 0.02),
            shortcut_bias: f32_buf(&ctx, 32, 0.0),
            in_channels: 8,
            out_channels: 32, // 4 freq * 8 ch
        };
        let pre = synthetic_block(
            &ctx,
            DecoderBlockSpec {
                c_in: 8,
                c_out: 16,
                in_freq: 4,
                stride_t: 1,
                stride_f: 1,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            },
        );
        let stream = vec![
            synthetic_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 8,
                    in_freq: 4,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
            ),
            synthetic_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 4,
                    in_freq: 8,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
            ),
        ];

        let decoder = SpecDecoder::from_parts(
            Arc::clone(&ctx),
            bn,
            pre,
            stream,
            f16_buf(&ctx, 2 * 9 * 4, 0.05),
            f32_buf(&ctx, 2, 0.0),
            3,
            32,
            8,
            4,
            2,
        );
        assert!(decoder.is_ok());
        if let Ok(decoder) = decoder {
            let frames = 6usize;
            let latents: Vec<f32> = (0..frames * 8)
                .map(|i| ((i % 9) as f32 - 4.0) * 0.2)
                .collect();
            let pcm = decoder.decode_latents(&latents, frames);
            assert!(pcm.is_ok());
            if let Ok(pcm) = pcm {
                assert_eq!(pcm.left.len(), frames * 32);
                assert_eq!(pcm.left.len(), pcm.right.len());
                assert!(pcm.left.iter().all(|v| v.is_finite()));

                let (ml, mr) = master_stereo_pcm(&pcm.left, &pcm.right);
                let mut wav = Vec::new();
                assert!(write_wav_24bit_stereo(&mut wav, &ml, &mr).is_ok());
                assert_eq!(wav.get(0..4), Some(b"RIFF".as_slice()));
            }
        }
    }
}
