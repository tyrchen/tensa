//! Training geometry & dual-site LoRA/DoRA/QAT/KD specification for `Qwen3-ASR`
//! (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
//!
//! Pure configuration bridge (zero heavy training dependencies so `tensa-qwen3-asr` stays
//! lightweight for iOS/edge inference while exporting exact `AuT` CNN + windowed `AudioTower` +
//! `Projector` + `Qwen3` decoder specifications for `tensa-lm-train::MultimodalWrapper`).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::config::{AsrAudioConfig, AsrVoiceConfig, asr_feat_out_len};

/// Dual-site training specification derived from [`AsrVoiceConfig`] for `Qwen3-ASR 0.6B/1.7B`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Qwen3AsrDualSiteSpec {
    /// Mel filterbank bins (`128`).
    pub num_mel_bins: usize,
    /// `AuT` 3-layer stride-2 Conv2d hidden channels (`480`).
    pub cnn_channels: usize,
    /// `AudioTower` Transformer hidden width (`896` for 0.6B, `1024` for 1.7B).
    pub encoder_d_model: usize,
    /// `AudioTower` attention heads (`14` for 0.6B, `16` for 1.7B).
    pub encoder_num_heads: usize,
    /// `AudioTower` FFN intermediate width (`3584` for 0.6B, `4096` for 1.7B).
    pub encoder_ffn_dim: usize,
    /// `AudioTower` Transformer layer count (`18` for 0.6B, `24` for 1.7B).
    pub encoder_num_layers: usize,
    /// Post-CNN full-bidirectional attention window size (`win_cnn`, typically `104`).
    pub encoder_window_size: usize,
    /// `Projector` output hidden dimension matching Qwen3 decoder (`1024` or `2048`).
    pub llm_hidden_size: usize,
    /// Qwen3 decoder vocabulary size (`51648` or `151936`).
    pub llm_vocab_size: usize,
    /// Default target linear modules for `AudioTower` LoRA/DoRA adaptation.
    pub encoder_lora_targets: Vec<String>,
    /// Default target linear modules for `Qwen3` decoder LoRA/DoRA adaptation.
    pub llm_lora_targets: Vec<String>,
}

impl Qwen3AsrDualSiteSpec {
    /// Derives exact post-CNN window size (`win_cnn`) from [`AsrAudioConfig`].
    #[must_use]
    pub const fn window_cnn_frames(audio: &AsrAudioConfig) -> usize {
        asr_feat_out_len(audio.n_window_infer)
    }

    /// Builds a [`Qwen3AsrDualSiteSpec`] from a loaded `voice_config.json`.
    #[must_use]
    pub fn from_voice_config(cfg: &AsrVoiceConfig) -> Self {
        Self {
            num_mel_bins: cfg.audio.num_mel_bins,
            cnn_channels: cfg.audio.downsample_hidden_size,
            encoder_d_model: cfg.audio.d_model,
            encoder_num_heads: cfg.audio.encoder_attention_heads,
            encoder_ffn_dim: cfg.audio.encoder_ffn_dim,
            encoder_num_layers: cfg.audio.encoder_layers,
            encoder_window_size: Self::window_cnn_frames(&cfg.audio).max(1),
            llm_hidden_size: cfg.text.hidden_size,
            llm_vocab_size: cfg.text.vocab_size,
            encoder_lora_targets: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "out_proj".to_owned(),
                "fc1".to_owned(),
                "fc2".to_owned(),
            ],
            llm_lora_targets: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "o_proj".to_owned(),
                "gate_proj".to_owned(),
                "up_proj".to_owned(),
                "down_proj".to_owned(),
            ],
        }
    }

    /// Canonical `Qwen3-ASR 0.6B` dual-site specification (`d_model=896, L_enc=18, H_llm=1024`).
    #[must_use]
    pub fn preset_0_6b() -> Self {
        Self {
            num_mel_bins: 128,
            cnn_channels: 480,
            encoder_d_model: 896,
            encoder_num_heads: 14,
            encoder_ffn_dim: 3584,
            encoder_num_layers: 18,
            encoder_window_size: asr_feat_out_len(800),
            llm_hidden_size: 1024,
            llm_vocab_size: 151_936,
            encoder_lora_targets: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "out_proj".to_owned(),
                "fc1".to_owned(),
                "fc2".to_owned(),
            ],
            llm_lora_targets: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "o_proj".to_owned(),
                "gate_proj".to_owned(),
                "up_proj".to_owned(),
                "down_proj".to_owned(),
            ],
        }
    }

    /// Canonical `Qwen3-ASR 1.7B` dual-site specification (`d_model=1024, L_enc=24, H_llm=2048`).
    #[must_use]
    pub fn preset_1_7b() -> Self {
        Self {
            num_mel_bins: 128,
            cnn_channels: 480,
            encoder_d_model: 1024,
            encoder_num_heads: 16,
            encoder_ffn_dim: 4096,
            encoder_num_layers: 24,
            encoder_window_size: asr_feat_out_len(800),
            llm_hidden_size: 2048,
            llm_vocab_size: 151_936,
            encoder_lora_targets: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "out_proj".to_owned(),
                "fc1".to_owned(),
                "fc2".to_owned(),
            ],
            llm_lora_targets: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "o_proj".to_owned(),
                "gate_proj".to_owned(),
                "up_proj".to_owned(),
                "down_proj".to_owned(),
            ],
        }
    }
}
