//! GPU-resident `CohereAsrV2` model weights, static KV caches, and single-CommandBuffer execution
//! for FastConformer Encoder, Alignment Heads (FP32), and GQA Transformer Decoder
//! (`clade:DES-405`).

mod decoder;
mod encoder;
mod loader;
mod lora;
mod weights;

use std::sync::Arc;

use tensa_ops::{DecodeStepGraph, DecodeStepGraphStats};

use self::weights::{
    AlignmentHeadWeights, DecoderLayerWeights, EncoderLayerWeights, StaticCaches, SubsamplerWeights,
};
use crate::{
    core::Precision,
    engine::config::ModelConfig,
    metal_runtime::{
        DeviceContext, MetalBuffer, MetalContext, MetalOps, MetalResidencySet, ScratchArena,
        WeightMatrix,
    },
};

/// Maximum Mel frames in a single chunk (40 s = 4001 frames; official max_audio_clip_s = 35 s).
const MAX_MEL_FRAMES: usize = 4096;
/// Maximum subsampled encoder frames per chunk (`ceil(4096 / 8) + 2`).
const MAX_ENC_FRAMES: usize = 520;
/// Maximum decoder tokens per chunk (`prompt + max_new_tokens`).
const MAX_DEC_TOKENS: usize = 1024;
/// Maximum concurrent decoder tracks (`2` for lockstep `verbatim + clean` dual decode).
const MAX_DEC_BATCH: usize = 2;

/// Output length of one stride-2, kernel-3, pad-1 subsampling stage.
const fn subsampled_len(x: usize) -> usize {
    (x + 2 - 3) / 2 + 1
}

/// Worst-case bytes one arena allocation occupies (256-byte aligned, 16-byte minimum).
const fn arena_slot(byte_len: usize) -> usize {
    (if byte_len < 16 { 16 } else { byte_len } + 255) & !255
}

/// Scratch arena capacity derived from the model config: the larger of the encoder pass over a
/// maximum-size chunk (with the alignment head) and a batched decoder pass over a maximum-length
/// prompt. A fixed 96 MiB arena overflows on full 35 s chunks (`clade:IDEA-471`).
fn scratch_arena_bytes(config: &ModelConfig) -> usize {
    let enc = &config.encoder_config;
    let dec = &config.decoder_config;
    let (d_enc, d_ff, d_dec, c_sub) = (
        enc.hidden_size,
        enc.intermediate_size,
        dec.hidden_size,
        enc.subsampling_conv_channels,
    );

    let t0 = MAX_MEL_FRAMES;
    let f0 = enc.num_mel_bins;
    let (t1, f1) = (subsampled_len(t0), subsampled_len(f0));
    let (t2, f2) = (subsampled_len(t1), subsampled_len(f1));
    let (t3, f3) = (subsampled_len(t2), subsampled_len(f2));
    let c_align = config.alignment_head_config.hidden_size;
    let encoder = arena_slot(t0 * f0 * 2)
        + arena_slot(c_sub * t1 * f1 * 2)
        + 2 * arena_slot(c_sub * t2 * f2 * 2)
        + 2 * arena_slot(c_sub * t3 * f3 * 2)
        + arena_slot(t3 * c_sub * f3 * 2)
        + 6 * arena_slot(t3 * d_enc * 2)
        + 2 * arena_slot(t3 * d_ff * 2)
        + arena_slot(t3 * 2 * d_enc * 2)
        + arena_slot(t3 * d_dec * 2)
        + 4 * arena_slot(t0 * c_align * 4);

    let seq = MAX_DEC_BATCH * MAX_DEC_TOKENS;
    let kv_dim = dec.num_key_value_heads * dec.head_dim;
    let decoder = 5 * arena_slot(seq * d_dec * 2)
        + 2 * arena_slot(seq * kv_dim * 2)
        + 2 * arena_slot(seq * dec.intermediate_size * 2)
        + arena_slot(MAX_DEC_BATCH * dec.vocab_size * 2);

    encoder.max(decoder)
}

/// Output returned by [`CohereAsrModel::encode_chunk`].
#[derive(Debug)]
pub struct EncodedChunk {
    /// Number of valid subsampled encoder frames.
    pub valid_enc_frames: usize,
    /// Number of valid spectrogram frames (`10 ms`).
    pub valid_mel_frames: usize,
    /// Raw FP32 CTC logits `[valid_enc_frames, ctc_vocab]` (when `with_alignment == true`).
    pub ctc_logits: Option<Vec<f32>>,
    /// Raw FP32 word-boundary logits `[valid_mel_frames, 2]` (when `with_alignment == true`).
    pub boundary_logits: Option<Vec<f32>>,
    /// Encoder + alignment head wall time in milliseconds.
    pub encoder_ms: f64,
}

/// Output returned by [`CohereAsrModel::decode_cached`].
#[derive(Debug)]
pub struct DecodedSequence {
    /// Generated token IDs (excluding the prompt and terminating EOS).
    pub token_ids: Vec<u32>,
    /// Decoder wall time in milliseconds.
    pub decoder_ms: f64,
}

/// Complete GPU-resident `CohereAsrV2` Metal 4 model.
pub struct CohereAsrModel {
    ctx: Arc<MetalContext>,
    ops: MetalOps,
    residency: MetalResidencySet,
    arena: ScratchArena,
    config: ModelConfig,
    precision: Precision,
    load_ms: f64,

    subsampler: SubsamplerWeights,
    encoder_layers: Vec<EncoderLayerWeights>,
    encoder_final_norm: MetalBuffer,
    encoder_bridge: WeightMatrix,

    embed_table: MetalBuffer,
    lm_head: WeightMatrix,
    decoder_layers: Vec<DecoderLayerWeights>,
    decoder_final_norm: MetalBuffer,

    alignment: AlignmentHeadWeights,
    caches: StaticCaches,
    decode_graph: DecodeStepGraph<DeviceContext>,
}

impl std::fmt::Debug for CohereAsrModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereAsrModel")
            .field("device", &self.ctx.device_name())
            .field("precision", &self.precision)
            .field("residency_mib", &self.residency.total_mib())
            .field("enc_layers", &self.encoder_layers.len())
            .field("dec_layers", &self.decoder_layers.len())
            .finish()
    }
}

impl Drop for CohereAsrModel {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&mut self.residency);
    }
}

impl CohereAsrModel {
    /// Zero-update CUDA decode graph capture/replay telemetry counters.
    #[must_use]
    pub const fn decode_graph_stats(&self) -> DecodeStepGraphStats {
        self.decode_graph.stats()
    }

    /// Enables or disables zero-update CUDA decode graph capture/replay.
    pub fn set_decode_graph_enabled(&mut self, enabled: bool) {
        self.decode_graph.set_enabled(enabled);
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Active weight precision.
    #[must_use]
    pub const fn precision(&self) -> Precision {
        self.precision
    }

    /// GPU device name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    /// Embedded AOT `.metallib` size in KiB.
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.ctx.aot_metallib_kb()
    }

    /// Resident GPU memory in MiB (weights + static KV caches + scratch arena).
    #[must_use]
    pub fn residency_mib(&self) -> u64 {
        self.residency.total_mib()
    }

    /// Resident GPU memory in bytes (weights + static KV caches + scratch arena).
    #[must_use]
    pub const fn residency_bytes(&self) -> u64 {
        self.residency.total_bytes()
    }

    /// Underlying shared [`DeviceContext`].
    #[must_use]
    pub fn shared_ctx(&self) -> Arc<DeviceContext> {
        self.ctx.shared_context()
    }

    /// Initial model cold load time in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.load_ms
    }
}
