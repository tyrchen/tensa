//! On-demand `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT) Text-to-Image loader and engine bridge for
//! `POST /v1/images/generations` (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use tensa_core::Backend;
use tensa_qwen3::CausalQwen3;
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tensa_z_image::{
    AutoencoderKlDecoder, LatentVaeDecoder, LinearPreviewVaeDecoder, PrecomputedConditioner,
    Qwen3TextConditioner, ZImageConfig, ZImageError, ZImageGenOptions, ZImagePipeline, ZImageRgb,
};

/// Default model identifier advertised for `Tongyi-MAI/Z-Image-Turbo`.
pub const DEFAULT_Z_IMAGE_MODEL_ID: &str = "z-image-turbo";

/// Official Hugging Face repository for `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT).
pub const Z_IMAGE_TURBO_HF_REPO: &str = "Tongyi-MAI/Z-Image-Turbo";

/// Optimal default Flow-Matching Euler step count for `Z-Image-Turbo`.
pub const Z_IMAGE_DEFAULT_STEPS: usize = 8;

/// Default prompt sequence length limit for the in-process Qwen3 text conditioner.
const DEFAULT_Z_IMAGE_MAX_PROMPT_TOKENS: usize = 512;

/// Default KV slot capacity for the in-process Qwen3 text conditioner.
const DEFAULT_Z_IMAGE_CONDITIONER_KV_SLOTS: usize = 1024;

/// Default prompt token length when using the deterministic offline conditioner fallback.
const DEFAULT_PRECOMPUTED_SEQ_LEN: usize = 16;

/// Validated generation request passed into a [`ZImageEngine`].
#[derive(Debug, Clone)]
pub struct ZImageGenRequest {
    /// Positive prompt text.
    pub prompt: String,
    /// Optional negative prompt used when `options.guidance_scale > 1.0`.
    pub negative_prompt: Option<String>,
    /// Validated `Z-Image-Turbo` S3-DiT generation options.
    pub options: ZImageGenOptions,
}

/// Encoded PNG output produced by [`ZImageEngine::generate_png`].
#[derive(Debug, Clone)]
pub struct ZImageGenerated {
    /// Encoded PNG image bytes.
    pub png_bytes: Vec<u8>,
    /// Output width in pixels.
    pub width: usize,
    /// Output height in pixels.
    pub height: usize,
    /// Actual Euler denoising steps executed.
    pub steps_executed: usize,
    /// Seed used for this generation.
    pub seed: u64,
}

/// Object-safe synchronous backend interface for `Z-Image-Turbo` image generation.
///
/// Implemented by the native GPU [`ZImagePipeline`] loader and pluggable by tests or custom hosts.
pub trait ZImageEngine: fmt::Debug + Send + Sync + 'static {
    /// Generates one PNG image from `request`.
    ///
    /// # Errors
    /// Returns a human-readable error if conditioning, denoising, VAE decoding, or PNG encoding
    /// fails.
    fn generate_png(&self, request: &ZImageGenRequest) -> Result<ZImageGenerated, String>;

    /// Runtime metadata advertised under `/v1/runtime/models`.
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("engine".to_owned(), "z-image-turbo".to_owned())])
    }
}

/// Returns `true` when `model_id` refers to a `Z-Image` / `Z-Image-Turbo` model alias or repo.
#[must_use]
pub fn is_z_image_model_id(model_id: &str) -> bool {
    let lower = model_id.trim().to_ascii_lowercase();
    lower.contains("z-image") || lower.contains("z_image") || lower.contains("zimage")
}

/// Returns `true` when `dir` looks like a local `Tongyi-MAI/Z-Image-Turbo` checkpoint directory.
///
/// Recognizes both standard diffusers layouts (`model_index.json` or `transformer/config.json`)
/// and flat transformer checkpoints (`config.json` containing S3-DiT keys `cap_feat_dim` and
/// `all_patch_size`), while never misclassifying FLUX.1-schnell directories.
#[allow(clippy::disallowed_methods)]
#[must_use]
pub fn is_z_image_dir(dir: &Path) -> bool {
    if !dir.is_dir() || dir.join("flux1-schnell.safetensors").is_file() {
        return false;
    }
    let model_index = dir.join("model_index.json");
    if model_index.is_file()
        && let Ok(text) = std::fs::read_to_string(&model_index)
        && text.to_ascii_lowercase().contains("zimage")
    {
        return true;
    }
    for candidate in [dir.join("transformer/config.json"), dir.join("config.json")] {
        if candidate.is_file()
            && let Ok(text) = std::fs::read_to_string(&candidate)
            && text.contains("\"cap_feat_dim\"")
            && text.contains("\"all_patch_size\"")
        {
            return true;
        }
    }
    false
}

/// Returns `true` when either the descriptor metadata or the resolved checkpoint directory
/// identifies a `Z-Image-Turbo` model.
#[must_use]
pub fn is_z_image_descriptor(desc: &ModelDescriptor, dir: &Path) -> bool {
    is_z_image_dir(dir) || is_z_image_model_id(&desc.id) || is_z_image_model_id(&desc.family)
}

/// Encodes a decoded [`ZImageRgb`] buffer into standard RGB8 PNG bytes.
///
/// # Errors
/// Returns an error if the image dimensions exceed `u32`, pixel buffer size mismatches, or PNG
/// encoding fails.
pub fn rgb_to_png_bytes(rgb: &ZImageRgb) -> Result<Vec<u8>, String> {
    let width =
        u32::try_from(rgb.width).map_err(|_| format!("image width {} exceeds u32", rgb.width))?;
    let height = u32::try_from(rgb.height)
        .map_err(|_| format!("image height {} exceeds u32", rgb.height))?;
    let expected = rgb
        .width
        .checked_mul(rgb.height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "RGB buffer size overflow".to_owned())?;
    if rgb.pixels_rgb.len() != expected {
        return Err(format!(
            "RGB buffer len {} != expected {} ({}x{}x3)",
            rgb.pixels_rgb.len(),
            expected,
            rgb.width,
            rgb.height
        ));
    }
    let mut png = Vec::new();
    let encoder = PngEncoder::new(&mut png);
    encoder
        .write_image(&rgb.pixels_rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("PNG encoding failed: {e}"))?;
    Ok(png)
}

/// Default VAE tile size in output pixels for high-resolution single-GPU low-VRAM safety.
const DEFAULT_Z_IMAGE_VAE_TILE_PX: usize = 512;

/// Default VAE tile overlap in output pixels when tiled decoding is active.
const DEFAULT_Z_IMAGE_VAE_TILE_OVERLAP_PX: usize = 64;

#[derive(Debug)]
struct AutoencoderKlVaeBridge {
    decoder: AutoencoderKlDecoder<tensa::DefaultBackend>,
}

impl LatentVaeDecoder<tensa::DefaultBackend> for AutoencoderKlVaeBridge {
    fn decode_latent_to_rgb(
        &self,
        latent_chw: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> tensa_z_image::Result<ZImageRgb> {
        let (width, height, pixels_rgb) = self
            .decoder
            .decode_latent_to_rgb8(latent_chw, lat_h, lat_w)
            .map_err(|e| {
                ZImageError::InvalidInput(format!("AutoencoderKL VAE decode failed: {e}"))
            })?;
        Ok(ZImageRgb {
            width,
            height,
            pixels_rgb,
        })
    }
}

#[allow(clippy::disallowed_methods)]
fn resolve_vae_dir(model_dir: &Path) -> Option<PathBuf> {
    let vae_dir = model_dir.join("vae");
    if !vae_dir.is_dir() {
        return None;
    }
    let has_named = [
        "diffusion_pytorch_model.safetensors",
        "diffusion_pytorch_model.safetensors.index.json",
        "ae.safetensors",
        "model.safetensors",
        "model.safetensors.index.json",
    ]
    .iter()
    .any(|name| vae_dir.join(name).is_file());
    if has_named {
        return Some(vae_dir);
    }
    let has_any_st = std::fs::read_dir(&vae_dir).ok().is_some_and(|entries| {
        entries.filter_map(Result::ok).any(|e| {
            let p = e.path();
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        })
    });
    has_any_st.then_some(vae_dir)
}

#[derive(Debug)]
struct NativeZImageEngine {
    pipeline: Mutex<ZImagePipeline<tensa::DefaultBackend>>,
    conditioner_kind: &'static str,
    vae_kind: &'static str,
}

impl ZImageEngine for NativeZImageEngine {
    fn generate_png(&self, request: &ZImageGenRequest) -> Result<ZImageGenerated, String> {
        let output = {
            let mut guard = self
                .pipeline
                .lock()
                .map_err(|_| "Z-Image pipeline mutex poisoned".to_owned())?;
            guard
                .generate(
                    &request.prompt,
                    request.negative_prompt.as_deref(),
                    &request.options,
                )
                .map_err(|e| format!("Z-Image generation failed: {e}"))?
        };
        let rgb = output.rgb.ok_or_else(|| {
            "Z-Image pipeline has no VAE decoder attached to produce RGB output".to_owned()
        })?;
        let png_bytes = rgb_to_png_bytes(&rgb)?;
        Ok(ZImageGenerated {
            png_bytes,
            width: output.width,
            height: output.height,
            steps_executed: output.steps_executed,
            seed: request.options.seed,
        })
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("engine".to_owned(), "z-image-turbo".to_owned()),
            ("arch".to_owned(), "s3-dit-6b".to_owned()),
            ("conditioner".to_owned(), self.conditioner_kind.to_owned()),
            ("vae".to_owned(), self.vae_kind.to_owned()),
        ])
    }
}

fn resolve_transformer_paths(model_dir: &Path) -> (PathBuf, Option<PathBuf>) {
    let sub = model_dir.join("transformer");
    if sub.is_dir() {
        let sub_cfg = sub.join("config.json");
        let root_cfg = model_dir.join("config.json");
        let cfg = if sub_cfg.is_file() {
            Some(sub_cfg)
        } else if root_cfg.is_file() {
            Some(root_cfg)
        } else {
            None
        };
        (sub, cfg)
    } else {
        let cfg = model_dir.join("config.json");
        (model_dir.to_path_buf(), cfg.is_file().then_some(cfg))
    }
}

fn load_pipeline_for_backend(
    backend: Arc<tensa::DefaultBackend>,
    model_dir: &Path,
    weights_path: &Path,
    config: ZImageConfig,
    model_id: &str,
) -> RuntimeResult<(ZImagePipeline<tensa::DefaultBackend>, &'static str)> {
    let load_err = |reason: String| RuntimeError::LoadFailed {
        id: model_id.to_owned(),
        reason,
    };

    let text_encoder_dir = [model_dir.join("text_encoder"), model_dir.join("qwen3")]
        .into_iter()
        .find(|p| p.is_dir() && p.join("config.json").is_file());

    let tokenizer_path = [
        model_dir.join("tokenizer/tokenizer.json"),
        model_dir.join("text_encoder/tokenizer.json"),
        model_dir.join("qwen3/tokenizer.json"),
        model_dir.join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());

    if let (Some(te_dir), Some(tok_path)) = (text_encoder_dir, tokenizer_path) {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let causal = CausalQwen3::load_with_metal_context(
            Arc::clone(&backend),
            &te_dir,
            DEFAULT_Z_IMAGE_CONDITIONER_KV_SLOTS,
        )
        .map_err(|e| load_err(format!("failed to load Z-Image Qwen3 text encoder: {e}")))?;

        #[cfg(feature = "cuda")]
        let causal = CausalQwen3::load_with_cuda_context(
            Arc::clone(&backend),
            &te_dir,
            DEFAULT_Z_IMAGE_CONDITIONER_KV_SLOTS,
        )
        .map_err(|e| load_err(format!("failed to load Z-Image Qwen3 text encoder: {e}")))?;

        let conditioner = Arc::new(
            Qwen3TextConditioner::from_tokenizer_file(
                Arc::clone(&backend),
                causal,
                &tok_path,
                DEFAULT_Z_IMAGE_MAX_PROMPT_TOKENS,
                config.cap_feat_dim,
            )
            .map_err(|e| load_err(format!("failed to build Z-Image Qwen3 conditioner: {e}")))?,
        );

        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let pipeline =
            ZImagePipeline::load_with_metal_context(backend, weights_path, config, conditioner)
                .map_err(|e| load_err(format!("failed to load Z-Image Metal pipeline: {e}")))?;

        #[cfg(feature = "cuda")]
        let pipeline =
            ZImagePipeline::load_with_cuda_context(backend, weights_path, config, conditioner)
                .map_err(|e| load_err(format!("failed to load Z-Image CUDA pipeline: {e}")))?;

        return Ok((pipeline, "qwen3"));
    }

    tracing::warn!(
        model_id = %model_id,
        model_dir = %model_dir.display(),
        "Z-Image checkpoint has no `text_encoder/` + `tokenizer.json`; using deterministic \
         precomputed conditioner"
    );
    let conditioner = Arc::new(
        PrecomputedConditioner::deterministic(
            Arc::clone(&backend),
            DEFAULT_PRECOMPUTED_SEQ_LEN,
            config.cap_feat_dim,
        )
        .map_err(|e| {
            load_err(format!(
                "failed to build precomputed Z-Image conditioner: {e}"
            ))
        })?,
    );

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let pipeline =
        ZImagePipeline::load_with_metal_context(backend, weights_path, config, conditioner)
            .map_err(|e| load_err(format!("failed to load Z-Image Metal pipeline: {e}")))?;

    #[cfg(feature = "cuda")]
    let pipeline =
        ZImagePipeline::load_with_cuda_context(backend, weights_path, config, conditioner)
            .map_err(|e| load_err(format!("failed to load Z-Image CUDA pipeline: {e}")))?;

    Ok((pipeline, "precomputed"))
}

/// Resident `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT) image generation model managed by
/// [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedZImage {
    engine: Option<Arc<dyn ZImageEngine>>,
    backend: Option<Arc<tensa::DefaultBackend>>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl LoadedZImage {
    /// Loads a native [`ZImagePipeline`] from `model_dir` onto the shared daemon GPU `backend`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if config parsing, conditioner setup, or weight
    /// loading fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let load_err = |reason: String| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason,
        };
        let (weights_path, cfg_path) = resolve_transformer_paths(&model_dir);
        let config = match cfg_path {
            Some(ref path) => ZImageConfig::from_file(path).map_err(|e| {
                load_err(format!(
                    "failed to parse Z-Image config {}: {e}",
                    path.display()
                ))
            })?,
            None => ZImageConfig::z_image_turbo_6b(),
        };

        let (pipeline, conditioner_kind) = load_pipeline_for_backend(
            Arc::clone(&backend),
            &model_dir,
            &weights_path,
            config,
            &model_id,
        )?;

        let (vae_decoder, vae_bytes, vae_kind): (
            Arc<dyn LatentVaeDecoder<tensa::DefaultBackend>>,
            usize,
            &'static str,
        ) = if let Some(vae_dir) = resolve_vae_dir(&model_dir) {
            let decoder = AutoencoderKlDecoder::load_from_dir(Arc::clone(&backend), &vae_dir)
                .map_err(|e| {
                    load_err(format!(
                        "failed to load Z-Image AutoencoderKL VAE from {}: {e}",
                        vae_dir.display()
                    ))
                })?
                .with_tiling(
                    DEFAULT_Z_IMAGE_VAE_TILE_PX,
                    DEFAULT_Z_IMAGE_VAE_TILE_OVERLAP_PX,
                )
                .map_err(|e| load_err(format!("failed to configure Z-Image VAE tiling: {e}")))?;
            let vae_mem = decoder.total_memory_bytes();
            tracing::info!(
                model_id = %model_id,
                vae_dir = %vae_dir.display(),
                vae_mib = vae_mem / (1024 * 1024),
                "Loaded Z-Image-Turbo 16-channel AutoencoderKL VAE decoder"
            );
            (
                Arc::new(AutoencoderKlVaeBridge { decoder }),
                vae_mem,
                "autoencoder_kl",
            )
        } else {
            tracing::warn!(
                model_id = %model_id,
                model_dir = %model_dir.display(),
                "Z-Image checkpoint has no `vae/` safetensors weights; falling back to \
                 LinearPreviewVaeDecoder"
            );
            (Arc::new(LinearPreviewVaeDecoder), 0, "linear_preview")
        };

        let pipeline = pipeline.with_vae_decoder(vae_decoder);
        let weight_bytes = u64::try_from(
            pipeline
                .transformer()
                .weights()
                .total_memory_bytes()
                .saturating_add(vae_bytes),
        )
        .unwrap_or(estimated_floor_bytes);
        let memory_bytes = weight_bytes.max(estimated_floor_bytes);
        let engine: Arc<dyn ZImageEngine> = Arc::new(NativeZImageEngine {
            pipeline: Mutex::new(pipeline),
            conditioner_kind,
            vae_kind,
        });
        let runtime_metadata = engine.runtime_metadata();

        Ok(Self {
            engine: Some(engine),
            backend: Some(backend),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Image],
            runtime_metadata,
        })
    }

    /// Wraps any custom [`ZImageEngine`] (for custom pipelines or deterministic E2E tests) as a
    /// [`LoadedModel`].
    #[must_use]
    pub fn from_engine(
        model_id: impl Into<String>,
        memory_bytes: u64,
        engine: Arc<dyn ZImageEngine>,
    ) -> Self {
        let runtime_metadata = engine.runtime_metadata();
        Self {
            engine: Some(engine),
            backend: None,
            model_id: model_id.into(),
            memory_bytes,
            capabilities: vec![ModelCapability::Image],
            runtime_metadata,
        }
    }

    /// Clones the underlying [`ZImageEngine`] handle if the model has not been dropped.
    #[must_use]
    pub fn engine(&self) -> Option<Arc<dyn ZImageEngine>> {
        self.engine.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedZImage {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            if let Some(ref backend) = self.backend {
                backend.with_autoreleasepool(|| {
                    drop(engine);
                });
                tracing::info!(
                    model_id = %self.model_id,
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "Z-Image-Turbo pipeline evicted and reclaimed GPU memory"
                );
            } else {
                drop(engine);
            }
        }
    }
}

impl LoadedModel for LoadedZImage {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `Tongyi-MAI/Z-Image-Turbo` sharing a single
/// [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct ZImageLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl ZImageLoader {
    /// Creates a new on-demand `Z-Image-Turbo` loader sharing `backend`.
    #[must_use]
    pub const fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for ZImageLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedZImage::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}
