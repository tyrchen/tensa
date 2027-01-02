//! Pure Apple Metal/CUDA FP32 implementation of asymmetric 16 kHz -> 48 kHz `AudioVAE` V2
//! (causal encoder & sample-rate-conditioned stateful streaming/batch causal decoder,
//! `clade:DES-418`).

mod codec;
mod layers;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use codec::{CausalDecoder, CausalEncoder, StreamingDecoderState};

use crate::{
    core::{
        config::AudioVaeConfig,
        error::{Result, VoxCpmError},
    },
    metal_runtime::{
        AudioVaeOps, BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalError,
        MetalResidencySet, SafetensorsReader,
    },
};

const DEFAULT_VAE_RNG_SEED: u64 = 0x9e37_79b9_7f4a_7c15_u64;

/// Persistent GPU tensor handle stored either in an external input buffer or inside [`VaeRun`].
#[derive(Clone, Copy)]
pub(super) enum TensorRef {
    Input,
    Temp(usize),
}

/// Shared execution context and intra-batch GPU buffer pool for a single AudioVAE [`CommandBatch`].
///
/// Recycles dead intermediates within the serial batch to cut peak unified-memory footprint and
/// page-fault overhead by ~5–6× with zero memory retained after the batch completes.
pub(super) struct VaeRun<'a> {
    pub(super) ops: &'a AudioVaeOps,
    pub(super) batch: CommandBatch,
    input_root: BufferSlice<'a>,
    bufs: Vec<MetalBuffer>,
    free_indices: Vec<usize>,
}

impl<'a> VaeRun<'a> {
    fn begin(ops: &'a AudioVaeOps, input_root: BufferSlice<'a>) -> Result<Self> {
        let batch = ops.ctx().begin_batch()?;
        Ok(Self {
            ops,
            batch,
            input_root,
            bufs: Vec::with_capacity(32),
            free_indices: Vec::with_capacity(16),
        })
    }

    pub(super) fn alloc_f32(&mut self, rows: usize, cols: usize) -> Result<usize> {
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| VoxCpmError::Audio(format!("VAE buffer overflow ({rows}x{cols})")))?;
        // Best-fit reuse from intra-batch free list (within 2x of requested size).
        let mut best = None;
        let mut best_len = usize::MAX;
        for (pos, &idx) in self.free_indices.iter().enumerate() {
            let blen = self.bufs[idx].byte_len();
            if blen >= bytes && blen <= bytes.saturating_mul(2).max(65536) && blen < best_len {
                best_len = blen;
                best = Some(pos);
            }
        }
        if let Some(pos) = best {
            return Ok(self.free_indices.swap_remove(pos));
        }
        let buf = self.ops.ctx().alloc_buffer(bytes)?;
        Ok(self.keep_alive(buf))
    }

    /// Allocates a temporary `[rows, cols]` F32 output buffer, invokes `encode_op`, and returns
    /// its [`TensorRef`].
    pub(super) fn emit_f32<T>(
        &mut self,
        rows: usize,
        cols: usize,
        encode_op: impl FnOnce(&Self, BufferSlice<'_>) -> std::result::Result<T, MetalError>,
    ) -> Result<TensorRef> {
        let idx = self.alloc_f32(rows, cols)?;
        encode_op(self, self.slice(idx))?;
        Ok(TensorRef::Temp(idx))
    }

    /// Retains an owned buffer until this batch completes, returning its slot index.
    pub(super) fn keep_alive(&mut self, buf: MetalBuffer) -> usize {
        let idx = self.bufs.len();
        self.bufs.push(buf);
        idx
    }

    /// Marks a temporary buffer available for reuse by later dispatches in this serial batch.
    pub(super) fn release(&mut self, tref: TensorRef) {
        if let TensorRef::Temp(idx) = tref {
            self.free_indices.push(idx);
        }
    }

    pub(super) fn slice(&self, idx: usize) -> BufferSlice<'_> {
        self.bufs[idx].as_slice()
    }

    pub(super) fn resolve(&self, tref: TensorRef) -> BufferSlice<'_> {
        match tref {
            TensorRef::Input => self.input_root,
            TensorRef::Temp(idx) => self.slice(idx),
        }
    }

    fn finish_read(self, out_ref: TensorRef, count: usize) -> Result<Vec<f32>> {
        self.batch.commit_and_wait()?;
        let out_slice = match out_ref {
            TensorRef::Input => self.input_root,
            TensorRef::Temp(idx) => self.bufs[idx].as_slice(),
        };
        Ok(out_slice.read_vec::<f32>(count)?)
    }
}

/// Shared weight-loading context for AudioVAE layers with automatic residency registration.
pub(super) struct VaeLoader<'a> {
    pub(super) reader: &'a SafetensorsReader,
    pub(super) ctx: &'a MetalContext,
    residency: Option<&'a mut MetalResidencySet>,
}

impl<'a> VaeLoader<'a> {
    fn new(
        reader: &'a SafetensorsReader,
        ctx: &'a MetalContext,
        residency: Option<&'a mut MetalResidencySet>,
    ) -> Self {
        Self {
            reader,
            ctx,
            residency,
        }
    }

    pub(super) fn load_f32(&mut self, key: &str) -> Result<(MetalBuffer, Vec<usize>)> {
        Ok(self
            .reader
            .load_f32_buffer(key, self.ctx, self.residency.as_deref_mut())?)
    }

    pub(super) fn load_conv3d_weight(
        &mut self,
        prefix: &str,
        desc: &str,
    ) -> Result<(MetalBuffer, [usize; 3])> {
        let key = format!("{prefix}.weight");
        let (buf, shape) = self.load_f32(&key)?;
        let [d0, d1, d2] = shape.as_slice() else {
            return Err(VoxCpmError::weight(
                key,
                format!("expected 3D {desc} weight, got {shape:?}"),
            ));
        };
        Ok((buf, [*d0, *d1, *d2]))
    }

    pub(super) fn load_conv_bias(
        &mut self,
        prefix: &str,
        c_out: usize,
        required: bool,
    ) -> Result<Option<MetalBuffer>> {
        let key = format!("{prefix}.bias");
        if !required && !self.reader.contains(&key) {
            return Ok(None);
        }
        let (buf, shape) = self.load_f32(&key)?;
        if shape != [c_out] {
            return Err(VoxCpmError::weight(
                key,
                format!("expected bias [{c_out}], got {shape:?}"),
            ));
        }
        Ok(Some(buf))
    }

    pub(super) fn load_embed_2d(
        &mut self,
        key: &str,
        desc: &str,
    ) -> Result<(MetalBuffer, usize, usize)> {
        let (buf, shape) = self.load_f32(key)?;
        let [rows, cols] = shape.as_slice() else {
            return Err(VoxCpmError::weight(
                key,
                format!("expected 2D {desc}, got {shape:?}"),
            ));
        };
        Ok((buf, *rows, *cols))
    }

    pub(super) fn upload_f32_slice(&mut self, vals: &[f32]) -> Result<MetalBuffer> {
        let buf = self.ctx.buffer_from_slice(vals)?;
        if let Some(res) = self.residency.as_deref_mut() {
            res.add_buffer(&buf);
        }
        Ok(buf)
    }
}

/// Stateful streaming decoder for [`MetalAudioVae`] executing each chunk inside a single Metal
/// `CommandBatch` with exact causal tail buffers across chunks.
#[derive(Debug)]
pub struct MetalStreamingVaeDecoder<'a> {
    vae: &'a MetalAudioVae,
    state: StreamingDecoderState,
    rng_state: u64,
}

impl MetalStreamingVaeDecoder<'_> {
    /// Decodes the next contiguous latent chunk `z_chunk` (`[t_frames, latent_dim]` flattened F32)
    /// into 48 kHz mono PCM samples (`len = t_frames * decode_chunk_size`).
    pub fn decode_chunk(&mut self, z_chunk: &[f32], t_frames: usize) -> Result<Vec<f32>> {
        validate_latent_slice("latent chunk", z_chunk, t_frames, self.vae.latent_dim)?;
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        let in_buf = self.vae.ops.ctx().buffer_from_slice(z_chunk)?;
        self.decode_chunk_buffer(in_buf.as_slice(), t_frames)
    }

    /// Decodes a latent chunk already resident in a GPU `F32` [`BufferSlice`] (`[t_frames,
    /// latent_dim]`) into 48 kHz mono PCM samples.
    pub fn decode_chunk_buffer(
        &mut self,
        z_slice: BufferSlice<'_>,
        t_frames: usize,
    ) -> Result<Vec<f32>> {
        self.vae.run_decode(
            z_slice,
            t_frames,
            Some(&mut self.state),
            &mut self.rng_state,
        )
    }
}

/// Complete VoxCPM2 `AudioVAE` V2 codec running purely on native Apple Metal (FP32).
#[derive(Debug)]
pub struct MetalAudioVae {
    ops: Arc<AudioVaeOps>,
    encoder: CausalEncoder,
    decoder: CausalDecoder,
    /// Encoder hop length in 16 kHz samples (640).
    pub encode_chunk_size: usize,
    /// Decoder hop length in 48 kHz samples (1920).
    pub decode_chunk_size: usize,
    /// Continuous latent dimension (64).
    pub latent_dim: usize,
    /// Encoder input sample rate (16 000 Hz).
    pub encode_sample_rate: u32,
    /// Decoder output sample rate (48 000 Hz).
    pub out_sample_rate: u32,
}

impl MetalAudioVae {
    /// Loads `audio_vae` weights directly from safetensors into unified-memory Metal buffers.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &AudioVaeConfig,
        ops: Arc<AudioVaeOps>,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let mut loader = VaeLoader::new(reader, ops.ctx(), residency);
        let encoder = CausalEncoder::load(&mut loader, &format!("{prefix}.encoder"), config)?;
        let decoder = CausalDecoder::load(&mut loader, &format!("{prefix}.decoder"), config)?;
        Ok(Self {
            ops,
            encoder,
            decoder,
            encode_chunk_size: config.encode_hop_length(),
            decode_chunk_size: config.decode_hop_length(),
            latent_dim: config.latent_dim,
            encode_sample_rate: config.sample_rate,
            out_sample_rate: config.out_sample_rate,
        })
    }

    /// Encodes a 16 kHz mono FP32 waveform into continuous latent frames `(latents_flat,
    /// t_frames)` of logical shape `[t_frames, latent_dim]`.
    pub fn encode(&self, audio_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        if audio_16k.is_empty() {
            return Err(VoxCpmError::Audio("cannot encode empty waveform".into()));
        }
        let rem = audio_16k.len() % self.encode_chunk_size;
        let padded;
        let samples = if rem != 0 {
            let new_len = audio_16k.len() + (self.encode_chunk_size - rem);
            let mut v = Vec::with_capacity(new_len);
            v.extend_from_slice(audio_16k);
            v.resize(new_len, 0.0);
            padded = v;
            padded.as_slice()
        } else {
            audio_16k
        };

        let in_buf = self.ops.ctx().buffer_from_slice(samples)?;
        let mut run = VaeRun::begin(&self.ops, in_buf.as_slice())?;
        let (out_ref, t_frames) = self.encoder.forward(&mut run, samples.len())?;
        let latents = run.finish_read(out_ref, t_frames * self.latent_dim)?;
        Ok((latents, t_frames))
    }

    /// Decodes latent frames `[t_frames, latent_dim]` (flattened F32) into 48 kHz mono PCM.
    pub fn decode(&self, latents: &[f32], t_frames: usize) -> Result<Vec<f32>> {
        validate_latent_slice("latent", latents, t_frames, self.latent_dim)?;
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        let in_buf = self.ops.ctx().buffer_from_slice(latents)?;
        self.decode_buffer(in_buf.as_slice(), t_frames)
    }

    /// Decodes latent frames already resident in a GPU `F32` [`BufferSlice`].
    pub fn decode_buffer(&self, z_slice: BufferSlice<'_>, t_frames: usize) -> Result<Vec<f32>> {
        let mut rng_state = DEFAULT_VAE_RNG_SEED;
        self.run_decode(z_slice, t_frames, None, &mut rng_state)
    }

    fn run_decode(
        &self,
        z_slice: BufferSlice<'_>,
        t_frames: usize,
        state: Option<&mut StreamingDecoderState>,
        rng_state: &mut u64,
    ) -> Result<Vec<f32>> {
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        let mut run = VaeRun::begin(&self.ops, z_slice)?;
        let (out_ref, out_len) = self.decoder.forward(
            &mut run,
            t_frames,
            self.out_sample_rate as i32,
            state,
            rng_state,
        )?;
        run.finish_read(out_ref, out_len)
    }

    /// Creates a stateful [`MetalStreamingVaeDecoder`] that produces chunk-by-chunk waveforms
    /// numerically identical to full-sequence [`Self::decode`].
    #[must_use]
    pub fn streaming_decoder(&self) -> MetalStreamingVaeDecoder<'_> {
        MetalStreamingVaeDecoder {
            vae: self,
            state: StreamingDecoderState::new(self.decoder.num_blocks()),
            rng_state: DEFAULT_VAE_RNG_SEED,
        }
    }
}

fn validate_latent_slice(
    label: &str,
    data: &[f32],
    t_frames: usize,
    latent_dim: usize,
) -> Result<()> {
    let expected = t_frames
        .checked_mul(latent_dim)
        .ok_or_else(|| VoxCpmError::Audio(format!("{label} size overflow")))?;
    if data.len() != expected {
        return Err(VoxCpmError::Audio(format!(
            "{label} length {} != {t_frames} * {latent_dim}",
            data.len()
        )));
    }
    Ok(())
}

pub(super) fn sample_gaussian_f32(count: usize, state: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let next_u = |s: &mut u64| -> f32 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((*s >> 40) as f32) / ((1u32 << 24) as f32)).max(1e-7)
    };
    while out.len() < count {
        let (u1, u2) = (next_u(state), next_u(state));
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let (sin_t, cos_t) = (std::f32::consts::TAU * u2).sin_cos();
        out.push(r * cos_t);
        if out.len() < count {
            out.push(r * sin_t);
        }
    }
    out
}
