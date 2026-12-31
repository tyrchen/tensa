//! Model path resolution, status inspection, and Hugging Face downloader for `Lightricks/LTX-2.5`.

#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::Serialize;
use tensa_core::RepoPath;
use tensa_hub::{
    HubOptions, default_hf_cache_dir, download_exact_files_to_dir, read_hf_token_file,
};
use tensa_model_kit::hub::find_local_model_dir;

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

/// Returns the default local cache directory for LTX-2.5 weights (`~/.cache/ltx/models/LTX-2.5`),
/// also discovering legacy `~/.cache/ltfx/models/LTX-2.5` or standard Hugging Face Hub cache
/// snapshots via [`tensa_model_kit::hub::find_local_model_dir`].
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
    if let Some(cached) = find_local_model_dir(
        HF_REPO_ID,
        &default_hf_cache_dir(),
        "main",
        &[],
        |candidate| {
            ModelRegistry::new(candidate.to_path_buf())
                .ensure_ready(false, false)
                .is_ok()
        },
    ) {
        return cached;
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

    /// Resolves a Hugging Face bearer token from `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or
    /// `~/.cache/huggingface/token` via `tensa-hub`.
    #[must_use]
    pub fn resolve_hf_token() -> Option<String> {
        std::env::var("HF_TOKEN")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(read_hf_token_file)
    }

    /// Downloads any missing or partially downloaded LTX-2.5 8-bit weights with HTTP Range resume
    /// via `tensa-hub` (`clade:RFC-159`).
    ///
    /// # Errors
    /// Returns [`PipelineError::Download`] on authentication or network failure.
    pub async fn download_missing<F>(&self, mut on_progress: F) -> Result<(), PipelineError>
    where
        F: FnMut(&str, u64, u64),
    {
        let mut opts = HubOptions::from_env(None, false);
        if opts.token.is_none() {
            return Err(PipelineError::Download(
                "HF_TOKEN not set and ~/.cache/huggingface/token not found".to_owned(),
            ));
        }
        opts.show_progress = false;

        let statuses = self.status();
        let mut specs: Vec<(&str, RepoPath, u64)> = Vec::new();
        for item in &statuses {
            if item.ready {
                on_progress(&item.id, item.actual_bytes, item.expected_bytes);
                continue;
            }
            let rp = RepoPath::parse(&item.hf_path)
                .map_err(|e| PipelineError::Download(e.to_string()))?;
            specs.push((item.id.as_str(), rp, item.expected_bytes));
        }
        if specs.is_empty() {
            return Ok(());
        }

        download_exact_files_to_dir(HF_REPO_ID, &specs, &self.root, &opts, on_progress)
            .await
            .map_err(|e| {
                PipelineError::Download(format!(
                    "{e} (accept license at https://huggingface.co/{HF_REPO_ID})"
                ))
            })
    }
}
