//! Pure-Rust GPU `Chotu-TTS v0.3` (`LoopedXSASWABlock` predictor + DSP `ConvNeXt-FiLM` vocoder)
//! inference and 3-stage training on `tensa` (Apple Metal & NVIDIA CUDA).
//!
//! Strictly compatible with upstream `KingNish24/chotu-tts` v0.3 (`50` predictor tensors + `59`
//! vocoder tensors, `vocab_size = 179`, 80 Hz native frame rate -> 24 kHz audio), enabling direct
//! warm-start from `chotu_tts_v0_3.pt` and drop-in export to `< 1 MB` streaming INT8 ONNX.
#![forbid(unsafe_code)]

pub mod config;
pub mod dataset;
pub mod features;
pub mod losses;
pub mod predictor;
pub mod train;
pub mod vocoder;

pub use config::{
    BLK_DILATIONS, FEAT_N_BINS, FEAT_N_FFT, FS, HOP_80HZ, N_BAP, N_BINS, N_LATENT, N_MCEP,
    N_POS_FEAT, OLA_TAIL, PredictorConfig, VocoderConfig, WIN_OUT,
};
pub use dataset::{
    ChotuBatch, ChotuSample, CorpusHygieneReport, assert_corpus_hygiene, build_batch,
    compute_feature_stats, frame_positions,
};
#[cfg(feature = "cli")]
pub use dataset::{read_chotu_lance, write_chotu_lance};
pub use features::{
    ExtractedFeatures, FeatureExtractor80Hz, compute_log_energy_80hz, n_frames_80hz,
};
pub use losses::{
    ChotuSpecMelLoss, DiscGenBridgeFn, PredictorLossParts, PredictorLossWeights, delta_std_loss,
    duration_loss, make_unnormalized_mel_fb, masked_bce_logits, masked_l1, masked_mse,
    predictor_loss,
};
pub use predictor::{
    ChotuV03Predictor, LoopedXsaSwaBlock, PredictorOutput, SwiGluFfn, build_expansion_single_host,
};
pub use train::{
    ChotuTrainConfig, lr_scale, run_smoke_test, save_chotu_checkpoint, split_train_val, train_chotu,
};
pub use vocoder::{CausalConvNeXt1dBlockFilm, ChannelNorm1d, ChotuV03Vocoder};
