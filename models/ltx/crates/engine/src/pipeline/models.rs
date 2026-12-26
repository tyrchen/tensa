//! Model path resolution, status inspection, and Hugging Face downloader for `Lightricks/LTX-2.5`.

#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
use std::{
    fs,
    path::{Path, PathBuf},
};

use futures_util::StreamExt as _;
use serde::Serialize;
use tokio::io::AsyncWriteExt as _;

use crate::pipeline::PipelineError;

/// Default Hugging Face repository hosting official LTX-2.5 8-bit checkpoints.
pub const HF_REPO_ID: &str = "Lightricks/LTX-2.5";

/// Relative file paths inside `Lightricks/LTX-2.5`.
pub const GEMMA_REL: &str =
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors";
/// Distilled 22B INT8-ConvRot DiT checkpoint path.
pub const DIT_DISTILLED_REL: &str =
    "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors";
/// Convolutional Video VAE BF16 checkpoint path.
pub const VIDEO_VAE_CONV_REL: &str = "vae/ltx-2.5-video-vae-conv-bf16.safetensors";
/// Audio VAE + BigVGAN v2 Stereo Vocoder BF16 checkpoint path.
pub const AUDIO_VAE_REL: &str = "vae/ltx-2.5-audio-vae-bf16.safetensors";
/// 2x Spatial Latent Upscaler BF16 checkpoint path.
pub const SPATIAL_UPSCALER_REL: &str =
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";

/// Resolved filesystem paths for all 5 LTX-2.5 8-bit components.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    /// Gemma 4 12B INT8-ConvRot text encoder.
    pub gemma: PathBuf,
    /// LTX-2.5 22B Distilled INT8-ConvRot DiT.
    pub dit: PathBuf,
    /// Convolutional Video VAE decoder.
    pub video_vae: PathBuf,
    /// Audio VAE + BigVGAN v2 vocoder.
    pub audio_vae: PathBuf,
    /// x2 Spatial latent upscaler.
    pub spatial_upscaler: PathBuf,
}

/// Readiness status of one model component for CLI & Studio UI.
#[derive(Debug, Clone, Serialize)]
pub struct ModelComponentStatus {
    /// Short component identifier (`gemma`, `dit`, `video_vae`, `audio_vae`, `spatial_upscaler`).
    pub id: String,
    /// Human-readable display label.
    pub label: String,
    /// Relative path inside `Lightricks/LTX-2.5`.
    pub hf_path: String,
    /// Expected full byte size on disk.
    pub expected_bytes: u64,
    /// Current downloaded byte size on disk.
    pub actual_bytes: u64,
    /// Whether the file exists and matches >= 99% of expected size.
    pub ready: bool,
}

/// Returns the default local cache directory for LTX-2.5 weights (`~/.cache/ltx/models/LTX-2.5`).
#[must_use]
pub fn default_models_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("LTX_MODELS_DIR")
        && !env_dir.trim().is_empty()
    {
        return PathBuf::from(env_dir);
    }
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let primary = home.join(".cache/ltx/models/LTX-2.5");
    if primary.exists() {
        return primary;
    }
    let legacy = home.join(".cache/ltfx/models/LTX-2.5");
    if legacy.exists() {
        return legacy;
    }
    primary
}

/// Returns the default directory for generated videos & metadata (`~/.cache/ltx/outputs`).
#[must_use]
pub fn default_outputs_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("LTX_OUTPUTS_DIR")
        && !env_dir.trim().is_empty()
    {
        return PathBuf::from(env_dir);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache/ltx/outputs")
}

/// Manages local model resolution and resumable Hugging Face downloads.
#[derive(Debug, Clone)]
pub struct ModelRegistry {
    root: PathBuf,
}

impl ModelRegistry {
    /// Creates a registry rooted at `root`.
    #[must_use]
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Root models directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves all 5 component file paths under `self.root`.
    #[must_use]
    pub fn paths(&self) -> ModelPaths {
        ModelPaths {
            gemma: self.root.join(GEMMA_REL),
            dit: self.root.join(DIT_DISTILLED_REL),
            video_vae: self.root.join(VIDEO_VAE_CONV_REL),
            audio_vae: self.root.join(AUDIO_VAE_REL),
            spatial_upscaler: self.root.join(SPATIAL_UPSCALER_REL),
        }
    }

    /// Returns readiness status for all 5 components.
    #[must_use]
    pub fn status(&self) -> Vec<ModelComponentStatus> {
        let specs = [
            (
                "gemma",
                "Gemma 4 12B (INT8-ConvRot)",
                GEMMA_REL,
                15_372_969_374u64,
            ),
            (
                "dit",
                "LTX-2.5 22B Distilled DiT (INT8-ConvRot)",
                DIT_DISTILLED_REL,
                21_504_034_224u64,
            ),
            (
                "video_vae",
                "Video VAE Conv Decoder (BF16)",
                VIDEO_VAE_CONV_REL,
                1_452_269_922u64,
            ),
            (
                "audio_vae",
                "Audio VAE + BigVGAN v2 (BF16)",
                AUDIO_VAE_REL,
                364_866_540u64,
            ),
            (
                "spatial_upscaler",
                "Latent Spatial Upscaler x2 (BF16)",
                SPATIAL_UPSCALER_REL,
                995_778_752u64,
            ),
        ];

        specs
            .into_iter()
            .map(|(id, label, rel, expected)| {
                let p = self.root.join(rel);
                let actual = fs::metadata(&p).map_or(0, |m| m.len());
                let ready = actual >= (expected.saturating_mul(99) / 100);
                ModelComponentStatus {
                    id: id.to_owned(),
                    label: label.to_owned(),
                    hf_path: rel.to_owned(),
                    expected_bytes: expected,
                    actual_bytes: actual,
                    ready,
                }
            })
            .collect()
    }

    /// Checks that required files for `two_stage` / `enable_audio` exist and are complete.
    ///
    /// # Errors
    /// Returns [`PipelineError::MissingModel`] listing any incomplete/missing files.
    pub fn ensure_ready(
        &self,
        two_stage: bool,
        enable_audio: bool,
    ) -> Result<ModelPaths, PipelineError> {
        let statuses = self.status();
        let mut missing = Vec::new();
        for s in &statuses {
            let needed = match s.id.as_str() {
                "gemma" | "dit" | "video_vae" => true,
                "audio_vae" => enable_audio,
                "spatial_upscaler" => two_stage,
                _ => false,
            };
            if needed && !s.ready {
                missing.push(format!("{} ({})", s.label, s.hf_path));
            }
        }
        if !missing.is_empty() {
            return Err(PipelineError::MissingModel(format!(
                "missing/incomplete LTX-2.5 weights: {}; run `ltfx download` first",
                missing.join(", ")
            )));
        }
        Ok(self.paths())
    }

    /// Resolves a Hugging Face bearer token from `HF_TOKEN` or `~/.cache/huggingface/token`.
    #[must_use]
    pub fn resolve_hf_token() -> Option<String> {
        if let Ok(tok) = std::env::var("HF_TOKEN")
            && !tok.trim().is_empty()
        {
            return Some(tok.trim().to_owned());
        }
        let path = dirs::home_dir()?.join(".cache/huggingface/token");
        let text = fs::read_to_string(path).ok()?;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    }

    /// Downloads any missing or partially downloaded LTX-2.5 8-bit weights with HTTP Range resume.
    ///
    /// # Errors
    /// Returns [`PipelineError::Download`] on authentication or network failure.
    pub async fn download_missing<F>(&self, mut on_progress: F) -> Result<(), PipelineError>
    where
        F: FnMut(&str, u64, u64),
    {
        let token = Self::resolve_hf_token().ok_or_else(|| {
            PipelineError::Download(
                "HF_TOKEN not set and ~/.cache/huggingface/token not found".to_owned(),
            )
        })?;
        let client = reqwest::Client::new();

        for item in self.status() {
            if item.ready {
                on_progress(&item.id, item.actual_bytes, item.expected_bytes);
                continue;
            }
            let dest = self.root.join(&item.hf_path);
            if let Some(parent) = dest.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let existing = tokio::fs::metadata(&dest).await.map_or(0, |m| m.len());
            let url = format!(
                "https://huggingface.co/{HF_REPO_ID}/resolve/main/{}",
                item.hf_path
            );

            let mut req = client
                .get(&url)
                .header(reqwest::header::AUTHORIZATION, format!("Bearer {token}"));
            if existing > 0 && existing < item.expected_bytes {
                req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
            }

            let resp = req.send().await.map_err(|e| {
                PipelineError::Download(format!("GET {} failed: {e}", item.hf_path))
            })?;
            if !resp.status().is_success() && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT
            {
                return Err(PipelineError::Download(format!(
                    "HTTP {} downloading {} (accept license at https://huggingface.co/{HF_REPO_ID})",
                    resp.status(),
                    item.hf_path
                )));
            }

            let resume = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
            let mut file = if resume {
                tokio::fs::OpenOptions::new()
                    .append(true)
                    .create(true)
                    .open(&dest)
                    .await?
            } else {
                tokio::fs::File::create(&dest).await?
            };

            let mut written = if resume { existing } else { 0 };
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let bytes = chunk
                    .map_err(|e| PipelineError::Download(format!("stream read error: {e}")))?;
                file.write_all(&bytes).await?;
                written = written.saturating_add(bytes.len() as u64);
                on_progress(&item.id, written, item.expected_bytes);
            }
            file.flush().await?;
        }
        Ok(())
    }
}
