//! `tensa-groova`: Native Apple Metal 2/3/4 NAX and NVIDIA CUDA (Tensor Core + CUDA Graph)
//! inference engine for GroovaMusic Producer + 48 kHz stereo MSVAE BigVGAN v2
//! (`clade:RFC-174`, `clade:DES-597`, `clade:PLAN-146`).
//!
//! Architecture highlights:
//! - **Fused QKV & GateUp projections** cutting per-layer linear launches from 7 to 4.
//! - **On-the-fly MLX affine Q8 / Q4 quantization + atomic `blake3` `QuantCache`** eliminating
//!   repeated 11.93 GB FP32 reloads.
//! - **Zero-host-sync CFM FlowHead DiT** fusing history noise, inline `cond_free_layers=5`
//!   short-sequence SDPA, CFG-Zero*, and APG momentum projection inside static-address batches
//!   automatically captured as CUDA Graphs / single Metal CommandBuffers.
//! - **48 kHz stereo BigVGAN v2 (`MSVAE`)** with load-time `weight_norm` folding, `im2col +
//!   SharedF32Ops` GEMM acceleration, fused 12-tap `Kaiser-Sinc + SnakeBeta`, and bounded
//!   overlap-crop streaming synthesis.

#![forbid(unsafe_code)]

pub mod core;
pub mod gpu;
pub mod model;

pub use crate::{
    core::{
        GROOVA_AUDIO_CHANNELS, GROOVA_FRAME_RATE, GROOVA_SAMPLE_RATE, GROOVA_SAMPLES_PER_FRAME,
        GenerationOutput, GenerationRequest, GroovaConfig, GroovaError, GroovaTokenizer,
        MsvaeConfig, OdeSolver, Precision, ProgressEvent, ResolvedCheckpoint, Result, StageTimings,
        StreamAudioChunk, encode_stereo_pcm16, encode_stereo_wav_bytes, pcm16_to_wav_bytes,
        types::MAX_INFERENCE_TIMESTEPS, write_stereo_wav_file,
    },
    gpu::{ActiveBackend, GroovaGpu, QuantCache},
    model::{GroovaEngine, MsvaeBigVganDecoder},
};
