//! EAR-VAE2 2D spectrogram audio decoder on native Apple Metal 3/4, strict-FP32 4096-point
//! centered iSTFT, and BS.1770 `-16 LUFS` 24-bit stereo WAV mastering (`clade:DES-438`).

pub mod error;
pub mod istft;
pub mod mastering;
pub mod spec_decoder;

pub use error::{DecoderError, DecoderResult};
pub use istft::{CenteredIstft, EAR_FFT_SIZE, EAR_HOP_SIZE};
pub use mastering::{
    TARGET_LUFS, integrated_loudness_gain, integrated_loudness_lufs, master_stereo_pcm,
    soft_clip_channel_4x, write_wav_24bit_stereo,
};
pub use spec_decoder::{
    Bottleneck1dWeights, DecoderBlockSpec, DecoderBlockWeights, DecoderChunk, DecoderProgress,
    EAR_VAE2_STREAM_SPECS, SpecDecoder, StereoPcm, compute_decoder_chunks,
};
