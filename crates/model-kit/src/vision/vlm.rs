//! Composable [`BlueprintVlmModel<B>`] proof-of-concept combining [`VisionTower<B>`] +
//! [`VisionProjector<B>`] + [`BlueprintDecoderModel<B>`] + [`tensa_ops::MRoPeSectionSpec`].
//!
//! Demonstrates encoding images through `VisionTower -> VisionProjector`, computing exact 3D
//! `[T, H, W]` multimodal RoPE positions across interleaved text + visual placeholder spans, and
//! merging visual token embeddings into the LLM sequence without modifying
//! `crates/model-kit/src/blueprint/`.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::Backend;
use tensa_ops::{MRoPePositions, MRoPeSectionSpec, MultimodalSpan, build_mrope_3d_positions};

use super::{
    preprocess::{ImagePreprocessor, RawImage},
    tower::{VisionEmbeddings, VisionProjector, VisionTower},
};
use crate::{
    blueprint::{BlueprintDecoderModel, BlueprintSession},
    error::{ModelKitError, Result},
    sampler::SamplerConfig,
};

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
}

/// Composable Vision-Language Model combining a shared [`VisionTower<B>`], a
/// [`VisionProjector<B>`], a declarative [`BlueprintDecoderModel<B>`], and a 3D
/// [`MRoPeSectionSpec`].
pub struct BlueprintVlmModel<B: Backend> {
    vision_tower: VisionTower<B>,
    projector: VisionProjector<B>,
    decoder: Arc<BlueprintDecoderModel<B>>,
    preprocessor: ImagePreprocessor,
    mrope_spec: MRoPeSectionSpec,
    image_token_id: u32,
}

impl<B: Backend> fmt::Debug for BlueprintVlmModel<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintVlmModel")
            .field("vision_arch", &self.vision_tower.config().architecture)
            .field("projector_kind", &self.projector.kind())
            .field("decoder_family", &self.decoder.blueprint().family)
            .field("llm_hidden_size", &self.decoder.blueprint().hidden_size)
            .field("mrope_spec", &self.mrope_spec)
            .field("image_token_id", &self.image_token_id)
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
        Ok(Self {
            vision_tower,
            projector,
            decoder,
            preprocessor,
            mrope_spec,
            image_token_id,
        })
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

    /// Special placeholder token ID marking visual tokens in `prompt_tokens`.
    #[must_use]
    pub const fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    /// Creates a standard text [`BlueprintSession<B>`] backed by the composed decoder.
    ///
    /// # Errors
    ///
    /// Propagates session allocation errors from [`BlueprintDecoderModel::new_session`].
    pub fn new_text_session(
        &self,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
    ) -> Result<BlueprintSession<B>> {
        self.decoder.new_session(max_seq_len, sampler_config)
    }

    /// Preprocesses `images`, runs `VisionTower -> VisionProjector`, and returns device-resident
    /// BF16 embeddings in the decoder's hidden dimension.
    ///
    /// # Errors
    ///
    /// Propagates preprocessing, vision encoding, or projection errors.
    pub fn encode_and_project_images(
        &self,
        images: &[RawImage<'_>],
    ) -> Result<VisionEmbeddings<B>> {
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
    /// the encoded image token counts, or propagates compute errors.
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

        // Scan contiguous runs of `image_token_id` in prompt_tokens.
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
}
