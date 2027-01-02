//! Composable Vision-Language Model [`BlueprintVlmModel<B>`] unifying [`VisionTower<B>`]
//! (`SigLIP2` / `Qwen-NaViT` / `Pixtral-ViT`) + [`VisionProjector<B>`] +
//! [`BlueprintDecoderModel<B>`] (full 6-format `UnifiedLinearOps` + [`BlueprintLoraOverlay<B>`] +
//! runtime [`KvQuantMode`]) + exact 2D/3D [`tensa_ops::MRoPeSectionSpec`] multi-image prefill.
#![forbid(unsafe_code)]

use std::{fmt, path::Path, sync::Arc};

use half::bf16;
use serde_json::Value;
use tensa_core::Backend;
use tensa_ops::{
    LoadTimeQuantBits, MRoPePositions, MRoPeSectionSpec, MultimodalSpan, build_mrope_3d_positions,
};

use super::{
    config::VisionArchitecture,
    preprocess::{ImagePreprocessor, RawImage},
    tower::{VisionEmbeddings, VisionOpsBackend, VisionProjector, VisionTower},
    weights::detect_projector_kind_from_loader,
};
use crate::{
    blueprint::{
        BlueprintDecoderModel, BlueprintLoraOverlay, BlueprintOpsBackend, BlueprintSession,
        DecoderBlueprint, PosEncodingSpec,
    },
    error::{ModelKitError, Result},
    kv_cache::KvQuantMode,
    sampler::SamplerConfig,
    weight_loader::ModelWeightLoader,
};

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Default maximum images accepted per multimodal request.
pub const DEFAULT_VLM_MAX_IMAGES: usize = 16;
/// Default maximum pixels per single image (`4096 * 4096 = 16_777_216`).
pub const DEFAULT_VLM_MAX_PIXELS_PER_IMAGE: usize = 4096 * 4096;
/// Default maximum decoded RGB8 byte size per single image (`4096 * 4096 * 3 = 48 MiB`).
pub const DEFAULT_VLM_MAX_IMAGE_BYTES: usize = 48 * 1024 * 1024;
/// Default maximum total decoded RGB8 bytes across all images in a single request (`192 MiB`).
pub const DEFAULT_VLM_MAX_TOTAL_IMAGE_BYTES: usize = 192 * 1024 * 1024;

/// Safety bounds enforced on multimodal image batches passed into [`BlueprintVlmModel<B>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VlmInputLimits {
    /// Maximum number of images accepted in one request.
    pub max_images: usize,
    /// Maximum pixel area (`width * height`) allowed for any single image.
    pub max_pixels_per_image: usize,
    /// Maximum decoded RGB8 byte size allowed for any single image.
    pub max_bytes_per_image: usize,
    /// Maximum total decoded RGB8 byte size across all images in a single request.
    pub max_total_bytes: usize,
}

impl Default for VlmInputLimits {
    fn default() -> Self {
        Self {
            max_images: DEFAULT_VLM_MAX_IMAGES,
            max_pixels_per_image: DEFAULT_VLM_MAX_PIXELS_PER_IMAGE,
            max_bytes_per_image: DEFAULT_VLM_MAX_IMAGE_BYTES,
            max_total_bytes: DEFAULT_VLM_MAX_TOTAL_IMAGE_BYTES,
        }
    }
}

impl VlmInputLimits {
    /// Validates a slice of [`RawImage`] inputs against all configured safety bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if count, dimensions, pixel area, or byte size
    /// limits are exceeded.
    pub fn validate_images(&self, images: &[RawImage<'_>]) -> Result<()> {
        if images.len() > self.max_images {
            return Err(ModelKitError::InvalidInput(format!(
                "image count {} exceeds maximum {}",
                images.len(),
                self.max_images
            )));
        }
        let mut total_bytes = 0_usize;
        for (idx, &img) in images.iter().enumerate() {
            let checked = RawImage::new(img.rgb_u8, img.width, img.height)?;
            let pixels = checked
                .width
                .checked_mul(checked.height)
                .ok_or_else(|| ModelKitError::InvalidInput("image pixel count overflow".into()))?;
            if pixels > self.max_pixels_per_image {
                return Err(ModelKitError::InvalidInput(format!(
                    "image[{idx}] pixel count {pixels} ({}x{}) exceeds maximum {}",
                    checked.width, checked.height, self.max_pixels_per_image
                )));
            }
            let bytes = checked.rgb_u8.len();
            if bytes > self.max_bytes_per_image {
                return Err(ModelKitError::InvalidInput(format!(
                    "image[{idx}] decoded RGB size {bytes} bytes exceeds maximum {}",
                    self.max_bytes_per_image
                )));
            }
            total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| {
                ModelKitError::InvalidInput("total decoded image byte count overflow".into())
            })?;
            if total_bytes > self.max_total_bytes {
                return Err(ModelKitError::InvalidInput(format!(
                    "total decoded image bytes {total_bytes} exceeds maximum {}",
                    self.max_total_bytes
                )));
            }
        }
        Ok(())
    }
}

/// Multimodal prompt inputs prepared by [`BlueprintVlmModel::prepare_multimodal_inputs`]:
/// projected visual embeddings, exact visual span boundaries, and 3D `[T, H, W]` mRoPE positions.
pub struct PreparedVlmInputs<B: Backend> {
    /// Device-resident BF16 projected visual tokens `[visual_token_count, llm_hidden_size]`.
    pub visual_embeddings: VisionEmbeddings<B>,
    /// Original multimodal prompt token IDs containing `image_token_id` placeholders.
    pub prompt_tokens: Vec<u32>,
    /// Contiguous visual placeholder spans matched 1-to-1 against `visual_embeddings.grid_thw`.
    pub spans: Vec<MultimodalSpan>,
    /// Exact 3D `[T, H, W]` mRoPE coordinates `[prompt_tokens.len(), 3]` + `rope_delta`.
    pub mrope_positions: MRoPePositions,
    /// Multimodal RoPE section spec to apply to Q/K projections in the decoder.
    pub mrope_spec: MRoPeSectionSpec,
    /// Number of non-visual text tokens in `prompt_tokens`.
    pub text_token_count: usize,
    /// Number of visual placeholder tokens replaced by projected vision embeddings.
    pub visual_token_count: usize,
}

impl<B: Backend> fmt::Debug for PreparedVlmInputs<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedVlmInputs")
            .field("seq_len", &self.prompt_tokens.len())
            .field("text_token_count", &self.text_token_count)
            .field("visual_token_count", &self.visual_token_count)
            .field("spans", &self.spans)
            .field("rope_delta", &self.mrope_positions.rope_delta)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> PreparedVlmInputs<B> {
    /// Merges projected visual embeddings into a host FP32 `[seq_len, llm_hidden_size]` text
    /// embedding matrix by replacing each visual span `[token_start .. token_start + num_tokens)`
    /// in place.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on length mismatch or propagates device read errors.
    pub fn merge_into_text_embeddings(
        &self,
        dev: &B,
        text_embeddings_f32: &[f32],
    ) -> Result<Vec<f32>> {
        let seq_len = self.prompt_tokens.len();
        let h = self.visual_embeddings.hidden_size;
        let expected = seq_len.saturating_mul(h);
        if text_embeddings_f32.len() != expected {
            return Err(ModelKitError::InvalidInput(format!(
                "text_embeddings length mismatch: got {}, expected {expected} ({seq_len}x{h})",
                text_embeddings_f32.len()
            )));
        }
        let vis_f32 = self.visual_embeddings.to_vec_f32(dev)?;
        let mut merged = text_embeddings_f32.to_vec();
        let mut vis_cursor = 0_usize;
        for sp in &self.spans {
            let n_tok = sp.num_tokens().ok_or_else(|| {
                ModelKitError::InvalidInput("visual span token count overflow".to_owned())
            })?;
            let dst_off = sp.token_start.saturating_mul(h);
            let src_off = vis_cursor.saturating_mul(h);
            let len = n_tok.saturating_mul(h);
            merged[dst_off..dst_off + len].copy_from_slice(&vis_f32[src_off..src_off + len]);
            vis_cursor += n_tok;
        }
        Ok(merged)
    }

    /// Merges projected visual embeddings into a host BF16 `[seq_len, llm_hidden_size]` text
    /// embedding slice ready for [`BlueprintSession::prefill_embeds_bf16_with_mrope_logits`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on length mismatch or propagates device read errors.
    pub fn merge_into_text_embeddings_bf16(
        &self,
        dev: &B,
        text_embeddings_bf16: &[bf16],
    ) -> Result<Vec<bf16>> {
        let seq_len = self.prompt_tokens.len();
        let h = self.visual_embeddings.hidden_size;
        let expected = seq_len.saturating_mul(h);
        if text_embeddings_bf16.len() != expected {
            return Err(ModelKitError::InvalidInput(format!(
                "text_embeddings_bf16 length mismatch: got {}, expected {expected} ({seq_len}x{h})",
                text_embeddings_bf16.len()
            )));
        }
        let vis_f32 = self.visual_embeddings.to_vec_f32(dev)?;
        let mut merged = text_embeddings_bf16.to_vec();
        let mut vis_cursor = 0_usize;
        for sp in &self.spans {
            let n_tok = sp.num_tokens().ok_or_else(|| {
                ModelKitError::InvalidInput("visual span token count overflow".to_owned())
            })?;
            let dst_off = sp.token_start.saturating_mul(h);
            let src_off = vis_cursor.saturating_mul(h);
            let len = n_tok.saturating_mul(h);
            for (dst, &val) in merged[dst_off..dst_off + len]
                .iter_mut()
                .zip(&vis_f32[src_off..src_off + len])
            {
                *dst = bf16::from_f32(val);
            }
            vis_cursor += n_tok;
        }
        Ok(merged)
    }
}

/// Composable Vision-Language Model combining a shared [`VisionTower<B>`], a
/// [`VisionProjector<B>`], a declarative [`BlueprintDecoderModel<B>`] (with full 6-format
/// `UnifiedLinearOps`, optional [`BlueprintLoraOverlay<B>`], and configurable [`KvQuantMode`]),
/// and exact 2D/3D [`MRoPeSectionSpec`].
pub struct BlueprintVlmModel<B: Backend> {
    vision_tower: VisionTower<B>,
    projector: VisionProjector<B>,
    decoder: Arc<BlueprintDecoderModel<B>>,
    preprocessor: ImagePreprocessor,
    mrope_spec: MRoPeSectionSpec,
    use_3d_mrope: bool,
    image_token_id: u32,
    kv_mode: KvQuantMode,
    limits: VlmInputLimits,
}

impl<B: Backend> fmt::Debug for BlueprintVlmModel<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintVlmModel")
            .field("vision_arch", &self.vision_tower.config().architecture)
            .field("projector_kind", &self.projector.kind())
            .field("decoder_family", &self.decoder.blueprint().family)
            .field("llm_hidden_size", &self.decoder.blueprint().hidden_size)
            .field("mrope_spec", &self.mrope_spec)
            .field("use_3d_mrope", &self.use_3d_mrope)
            .field("image_token_id", &self.image_token_id)
            .field("kv_mode", &self.kv_mode)
            .finish()
    }
}

impl<B: Backend> BlueprintVlmModel<B> {
    /// Assembles a [`BlueprintVlmModel<B>`] and validates dimension compatibility across the
    /// vision tower, projector, and decoder blueprint.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `vision_tower.hidden_size != projector.in_dim`,
    /// `projector.out_dim != decoder.hidden_size`, or `mrope_spec` is invalid for the decoder's
    /// attention `head_dim`.
    pub fn new(
        vision_tower: VisionTower<B>,
        projector: VisionProjector<B>,
        decoder: Arc<BlueprintDecoderModel<B>>,
        mrope_spec: MRoPeSectionSpec,
        image_token_id: u32,
    ) -> Result<Self> {
        let vis_h = vision_tower.config().hidden_size;
        if projector.in_hidden_size() != vis_h {
            return Err(ModelKitError::InvalidConfig(format!(
                "projector input dim ({}) != vision tower hidden_size ({vis_h})",
                projector.in_hidden_size()
            )));
        }
        let llm_h = decoder.blueprint().hidden_size;
        if projector.out_hidden_size() != llm_h {
            return Err(ModelKitError::InvalidConfig(format!(
                "projector output dim ({}) != decoder hidden_size ({llm_h})",
                projector.out_hidden_size()
            )));
        }
        if let Some(layer0) = decoder.blueprint().layers.first() {
            let head_dim = layer0.token_mixer.head_dim();
            mrope_spec.validate(head_dim)?;
        }
        let preprocessor = ImagePreprocessor::from_vision_config(vision_tower.config())?;
        let use_3d_mrope = vision_tower.config().architecture == VisionArchitecture::QwenNaViT;
        let kv_mode = decoder.kv_mode();
        Ok(Self {
            vision_tower,
            projector,
            decoder,
            preprocessor,
            mrope_spec,
            use_3d_mrope,
            image_token_id,
            kv_mode,
            limits: VlmInputLimits::default(),
        })
    }

    /// Auto-detects and loads a complete VLM checkpoint (`Qwen2.5-VL`, `Qwen2-VL`, `Qwen3-VL`,
    /// `Pixtral` / `Mistral3`, `Gemma3` vision, or generic `SigLIP2` + `DecoderBlueprint`) from
    /// `dir` using an optional pre-loaded `tensa-ops` kernel library (`None` selects the CPU
    /// reference path).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on config, weight, shape, or kernel resolution errors.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir_with_library(
        dev: Arc<B>,
        lib: Option<&B::Library>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
    ) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let meta = std::fs::metadata(&cfg_path).map_err(|e| {
            ModelKitError::InvalidConfig(format!("failed to stat {}: {e}", cfg_path.display()))
        })?;
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(ModelKitError::InvalidConfig(format!(
                "{} exceeds {MAX_CONFIG_BYTES} bytes",
                cfg_path.display()
            )));
        }
        let raw_json = std::fs::read_to_string(&cfg_path).map_err(|e| {
            ModelKitError::InvalidConfig(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let root: Value = serde_json::from_str(&raw_json)
            .map_err(|e| ModelKitError::InvalidConfig(format!("invalid VLM config.json: {e}")))?;

        let vision_tower =
            VisionTower::load_from_dir_with_library(Arc::clone(&dev), lib, dir, default_quant)?;
        let decoder_bp = DecoderBlueprint::from_hf_config_json(&raw_json)?;
        let loader =
            ModelWeightLoader::open_auto(Arc::clone(&dev), dir)?.with_default_quant(default_quant);
        let proj_kind = detect_projector_kind_from_loader(&loader, vision_tower.config());
        let projector = VisionProjector::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            dir,
            proj_kind,
            vision_tower.config().norm,
            vision_tower.config().hidden_size,
            decoder_bp.hidden_size,
            default_quant,
        )?;
        let decoder = Arc::new(
            BlueprintDecoderModel::from_blueprint_and_loader(
                dev,
                lib,
                decoder_bp,
                loader,
                default_quant,
            )?
            .with_kv_mode(kv_mode),
        );

        let (mrope_spec, use_3d_mrope) = infer_vlm_mrope_spec(
            &root,
            vision_tower.config().architecture,
            decoder.blueprint(),
        );
        let image_token_id = infer_image_token_id(&root, vision_tower.config().architecture);

        let mut model = Self::new(vision_tower, projector, decoder, mrope_spec, image_token_id)?;
        model.use_3d_mrope = use_3d_mrope;
        model.kv_mode = kv_mode;
        Ok(model)
    }

    /// Auto-detects and loads a complete VLM checkpoint onto any GPU backend implementing
    /// [`BlueprintOpsBackend`] + [`VisionOpsBackend`] (`MetalContext` or `CudaContext`).
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    pub fn load_from_dir(
        dev: Arc<B>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
    ) -> Result<Self>
    where
        B: BlueprintOpsBackend + VisionOpsBackend + VlmOpsBackend,
    {
        B::load_blueprint_vlm(dev, dir, default_quant, kv_mode)
    }

    /// Overrides the multimodal image safety limits.
    #[must_use]
    pub const fn with_input_limits(mut self, limits: VlmInputLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Overrides the default runtime [`KvQuantMode`] for new sessions.
    #[must_use]
    pub const fn with_kv_mode(mut self, kv_mode: KvQuantMode) -> Self {
        self.kv_mode = kv_mode;
        self
    }

    /// Mounts an optional [`BlueprintLoraOverlay<B>`] onto the underlying decoder (requires
    /// exclusive ownership of the decoder `Arc`, or attach per-session via
    /// [`BlueprintSession::set_lora_overlay`]).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if the decoder is shared or LoRA dimensions
    /// mismatch.
    pub fn with_lora_overlay(
        mut self,
        overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    ) -> Result<Self> {
        let dec = Arc::get_mut(&mut self.decoder).ok_or_else(|| {
            ModelKitError::InvalidInput(
                "cannot mount model-level LoRA on a shared BlueprintVlmModel decoder; use \
                 BlueprintSession::set_lora_overlay instead"
                    .to_owned(),
            )
        })?;
        dec.mount_lora_overlay(overlay)?;
        Ok(self)
    }

    /// Borrows the [`VisionTower<B>`].
    #[must_use]
    pub const fn vision_tower(&self) -> &VisionTower<B> {
        &self.vision_tower
    }

    /// Borrows the [`VisionProjector<B>`].
    #[must_use]
    pub const fn projector(&self) -> &VisionProjector<B> {
        &self.projector
    }

    /// Borrows the underlying [`BlueprintDecoderModel<B>`].
    #[must_use]
    pub const fn decoder(&self) -> &Arc<BlueprintDecoderModel<B>> {
        &self.decoder
    }

    /// Borrows the [`ImagePreprocessor`].
    #[must_use]
    pub const fn preprocessor(&self) -> &ImagePreprocessor {
        &self.preprocessor
    }

    /// Multimodal RoPE specification configured for this VLM.
    #[must_use]
    pub const fn mrope_spec(&self) -> MRoPeSectionSpec {
        self.mrope_spec
    }

    /// Returns `true` when 3D `[T, H, W]` multimodal RoPE is applied during visual prefill
    /// (`Qwen2.5-VL` / `Qwen3-VL`).
    #[must_use]
    pub const fn uses_3d_mrope(&self) -> bool {
        self.use_3d_mrope
    }

    /// Special placeholder token ID marking visual tokens in `prompt_tokens`.
    #[must_use]
    pub const fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    /// Active runtime [`KvQuantMode`] used by newly created sessions.
    #[must_use]
    pub const fn kv_mode(&self) -> KvQuantMode {
        self.kv_mode
    }

    /// Configured multimodal input safety bounds.
    #[must_use]
    pub const fn input_limits(&self) -> VlmInputLimits {
        self.limits
    }

    /// Total resident weight footprint in bytes across vision tower, projector, and decoder.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.vision_tower
            .memory_bytes()
            .saturating_add(self.projector.memory_bytes())
            .saturating_add(self.decoder.memory_bytes())
    }

    /// Creates a [`BlueprintSession<B>`] configured with this VLM's [`KvQuantMode`].
    ///
    /// # Errors
    ///
    /// Propagates session allocation errors from
    /// [`BlueprintDecoderModel::new_session_with_kv_mode`].
    pub fn new_session(
        &self,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
    ) -> Result<BlueprintSession<B>> {
        self.decoder
            .new_session_with_kv_mode(max_seq_len, sampler_config, self.kv_mode)
    }

    /// Creates a [`BlueprintSession<B>`] with an explicit [`KvQuantMode`] override.
    ///
    /// # Errors
    ///
    /// Propagates session allocation errors.
    pub fn new_session_with_kv_mode(
        &self,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
        kv_mode: KvQuantMode,
    ) -> Result<BlueprintSession<B>> {
        self.decoder
            .new_session_with_kv_mode(max_seq_len, sampler_config, kv_mode)
    }

    /// Creates a standard text [`BlueprintSession<B>`] backed by the composed decoder.
    ///
    /// # Errors
    ///
    /// Propagates session allocation errors from
    /// [`BlueprintDecoderModel::new_session_with_kv_mode`].
    pub fn new_text_session(
        &self,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
    ) -> Result<BlueprintSession<B>> {
        self.new_session(max_seq_len, sampler_config)
    }

    /// Computes the exact post-projector visual token count for each raw image without running the
    /// vision transformer (useful for expanding `image_token_id` placeholders in chat prompts).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on limit or resize validation violations.
    pub fn expected_image_token_counts(&self, images: &[RawImage<'_>]) -> Result<Vec<usize>> {
        self.limits.validate_images(images)?;
        let cfg = self.vision_tower.config();
        let merge = cfg.spatial_merge_size.max(1);
        let mut counts = Vec::with_capacity(images.len());
        for &img in images {
            let (th, tw) = self.preprocessor.target_hw(img.height, img.width)?;
            let gh = (th / cfg.patch_size) / merge;
            let gw = (tw / cfg.patch_size) / merge;
            counts.push(gh.saturating_mul(gw).max(1));
        }
        Ok(counts)
    }

    /// Preprocesses `images`, runs `VisionTower -> VisionProjector`, and returns device-resident
    /// BF16 embeddings in the decoder's hidden dimension.
    ///
    /// # Errors
    ///
    /// Propagates limit validation, preprocessing, vision encoding, or projection errors.
    pub fn encode_and_project_images(
        &self,
        images: &[RawImage<'_>],
    ) -> Result<VisionEmbeddings<B>> {
        self.limits.validate_images(images)?;
        let pre = self.preprocessor.preprocess(images)?;
        let raw_vis = self.vision_tower.encode_images(&pre)?;
        self.projector.project(&raw_vis)
    }

    /// Encodes `images` through `VisionTower -> VisionProjector`, matches contiguous
    /// `image_token_id` runs in `prompt_tokens` against each projected image grid, and computes
    /// exact 3D `[T, H, W]` [`MRoPePositions`] + `rope_delta`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if placeholder runs in `prompt_tokens` do not match
    /// the encoded image token counts or safety bounds are violated.
    pub fn prepare_multimodal_inputs(
        &self,
        prompt_tokens: &[u32],
        images: &[RawImage<'_>],
    ) -> Result<PreparedVlmInputs<B>> {
        if prompt_tokens.is_empty() {
            return Err(ModelKitError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        let visual_embeddings = self.encode_and_project_images(images)?;

        let mut raw_runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0_usize;
        while i < prompt_tokens.len() {
            if prompt_tokens[i] == self.image_token_id {
                let start = i;
                while i < prompt_tokens.len() && prompt_tokens[i] == self.image_token_id {
                    i += 1;
                }
                raw_runs.push((start, i - start));
            } else {
                i += 1;
            }
        }
        if raw_runs.len() != visual_embeddings.grid_thw.len() {
            return Err(ModelKitError::InvalidInput(format!(
                "prompt contains {} image placeholder span(s), but {} image(s) were supplied",
                raw_runs.len(),
                visual_embeddings.grid_thw.len()
            )));
        }

        let mut spans = Vec::with_capacity(raw_runs.len());
        let mut visual_token_count = 0_usize;
        for (&(token_start, run_len), &[grid_t, grid_h, grid_w]) in
            raw_runs.iter().zip(&visual_embeddings.grid_thw)
        {
            let expected = grid_t * grid_h * grid_w;
            if run_len != expected {
                return Err(ModelKitError::InvalidInput(format!(
                    "image placeholder span at {token_start} has {run_len} tokens, expected \
                     {expected} for projected grid [{grid_t}, {grid_h}, {grid_w}]"
                )));
            }
            spans.push(MultimodalSpan {
                token_start,
                grid_t,
                grid_h,
                grid_w,
            });
            visual_token_count += expected;
        }

        let mrope_positions = build_mrope_3d_positions(prompt_tokens.len(), &spans, 0)?;
        Ok(PreparedVlmInputs {
            visual_embeddings,
            prompt_tokens: prompt_tokens.to_vec(),
            spans,
            mrope_positions,
            mrope_spec: self.mrope_spec,
            text_token_count: prompt_tokens.len() - visual_token_count,
            visual_token_count,
        })
    }

    /// Prepares a zero-host-bounce [`crate::blueprint::BlueprintBatchPrompt<B>`] for submission
    /// into [`crate::blueprint::BlueprintContinuousBatchEngine<B>`].
    ///
    /// # Errors
    ///
    /// Propagates image validation, vision tower encoding, or span alignment errors.
    pub fn prepare_batch_prompt(
        &self,
        prompt_tokens: &[u32],
        images: &[RawImage<'_>],
    ) -> Result<crate::blueprint::BlueprintBatchPrompt<B>> {
        if images.is_empty() {
            return Ok(crate::blueprint::BlueprintBatchPrompt::Tokens(
                prompt_tokens.to_vec(),
            ));
        }
        let prepared = self.prepare_multimodal_inputs(prompt_tokens, images)?;
        let mut span_tuples = Vec::with_capacity(prepared.spans.len());
        let mut vis_cursor = 0_usize;
        for sp in &prepared.spans {
            let n_tok = sp.num_tokens().ok_or_else(|| {
                ModelKitError::InvalidInput("visual span token count overflow".to_owned())
            })?;
            span_tuples.push((sp.token_start, vis_cursor, n_tok));
            vis_cursor += n_tok;
        }
        let (mrope_positions, mrope_spec) = if self.use_3d_mrope {
            (Some(prepared.mrope_positions), Some(prepared.mrope_spec))
        } else {
            (None, None)
        };
        Ok(crate::blueprint::BlueprintBatchPrompt::VisualSpans {
            prompt_tokens: prompt_tokens.to_vec(),
            visual_buf: Arc::new(prepared.visual_embeddings.hidden_states),
            spans: span_tuples,
            mrope_positions,
            mrope_spec,
        })
    }

    /// Runs end-to-end multimodal prefill (or text-only prefill with prefix reuse when `images` is
    /// empty) into `session`, returning `(last_token_logits, cached_prompt_tokens)`.
    ///
    /// # Errors
    ///
    /// Propagates image validation, vision encoding, embedding merge, or decoder forward errors.
    pub fn prefill_session_logits(
        &self,
        session: &mut BlueprintSession<B>,
        prompt_tokens: &[u32],
        images: &[RawImage<'_>],
    ) -> Result<(Vec<f32>, usize)> {
        if images.is_empty() {
            return session.prefill_with_prefix_reuse_logits(prompt_tokens);
        }
        let prepared = self.prepare_multimodal_inputs(prompt_tokens, images)?;
        let (mrope_pos, mrope_spec) = if self.use_3d_mrope {
            (Some(&prepared.mrope_positions), Some(prepared.mrope_spec))
        } else {
            (None, None)
        };
        let mut span_tuples = Vec::with_capacity(prepared.spans.len());
        let mut vis_cursor = 0_usize;
        for sp in &prepared.spans {
            let n_tok = sp.num_tokens().ok_or_else(|| {
                ModelKitError::InvalidInput("visual span token count overflow".to_owned())
            })?;
            span_tuples.push((sp.token_start, vis_cursor, n_tok));
            vis_cursor += n_tok;
        }
        let logits = session.prefill_tokens_with_visual_spans_logits(
            prompt_tokens,
            &prepared.visual_embeddings.hidden_states,
            &span_tuples,
            mrope_pos,
            mrope_spec,
        )?;
        Ok((logits, 0))
    }
}

fn infer_vlm_mrope_spec(
    root: &Value,
    arch: VisionArchitecture,
    bp: &DecoderBlueprint,
) -> (MRoPeSectionSpec, bool) {
    let (head_dim, theta) = bp.layers.first().map_or((64, 1_000_000.0), |l| {
        let PosEncodingSpec::Rope { theta, .. } = l.pos_encoding;
        (l.token_mixer.head_dim(), theta)
    });
    let half = (head_dim / 2).max(1);
    let model_type = root
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_qwen3_vl = model_type.contains("qwen3");

    let cfg_section = root
        .get("rope_scaling")
        .or_else(|| root.get("text_config").and_then(|t| t.get("rope_scaling")))
        .and_then(|rs| rs.get("mrope_section"))
        .and_then(Value::as_array)
        .and_then(|arr| {
            if arr.len() == 3 {
                let s0 = usize::try_from(arr[0].as_u64()?).ok()?;
                let s1 = usize::try_from(arr[1].as_u64()?).ok()?;
                let s2 = usize::try_from(arr[2].as_u64()?).ok()?;
                if s0 + s1 + s2 == half {
                    return Some([s0, s1, s2]);
                }
            }
            None
        });

    if arch == VisionArchitecture::QwenNaViT {
        let section = cfg_section.unwrap_or_else(|| {
            if half == 64 {
                if is_qwen3_vl {
                    [24, 20, 20]
                } else {
                    [16, 24, 24]
                }
            } else if is_qwen3_vl {
                let s2 = half / 3;
                let s1 = (half + 1) / 3;
                [half - s1 - s2, s1, s2]
            } else {
                let s1 = (half * 3) / 8;
                let s2 = (half * 3) / 8;
                [half - s1 - s2, s1, s2]
            }
        });
        let spec = if is_qwen3_vl {
            MRoPeSectionSpec::qwen3_vl_3d(section, theta)
        } else {
            MRoPeSectionSpec::qwen2_5_vl_3d(section, theta)
        };
        if spec.validate(head_dim).is_ok() {
            return (spec, true);
        }
    }

    (MRoPeSectionSpec::qwen2_5_vl_3d([half, 0, 0], theta), false)
}

fn infer_image_token_id(root: &Value, arch: VisionArchitecture) -> u32 {
    for key in ["image_token_id", "image_token_index", "vision_token_id"] {
        if let Some(id) = root
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
        {
            return id;
        }
    }
    match arch {
        VisionArchitecture::QwenNaViT => 151_655,
        VisionArchitecture::PixtralVit => 10,
        VisionArchitecture::Siglip2 => 262_144,
    }
}

/// Backend extension resolving the shared `tensa-ops` kernel library for
/// [`BlueprintVlmModel::load_from_dir`].
pub trait VlmOpsBackend: Backend {
    /// Loads a [`BlueprintVlmModel<Self>`] from `dir`.
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    fn load_blueprint_vlm(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
    ) -> Result<BlueprintVlmModel<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl VlmOpsBackend for tensa_metal::MetalContext {
    fn load_blueprint_vlm(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
    ) -> Result<BlueprintVlmModel<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintVlmModel::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
            kv_mode,
        )
    }
}

#[cfg(feature = "cuda")]
impl VlmOpsBackend for tensa_cuda::CudaContext {
    fn load_blueprint_vlm(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
    ) -> Result<BlueprintVlmModel<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintVlmModel::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
            kv_mode,
        )
    }
}
