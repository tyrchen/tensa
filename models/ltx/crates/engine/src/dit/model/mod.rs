//! Pure-Metal LTX-2.5 22B INT8-ConvRot Asymmetric Dual-Stream Diffusion Transformer
//! (`clade:DES-419`).

mod attention;
mod block;
mod forward;
mod modulation;
mod workspace;

#[cfg(test)]
mod tests;

use std::{path::Path, sync::Arc};

use half::bf16;

use self::attention::AttentionModule;
pub use self::workspace::DitWorkspace;
use crate::{
    dit::{DitError, LtxDitConfig, adaln::AdaLayerNormSingle, connector::Embeddings1DConnector},
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, MetalOps, MetalResidencySet, SafetensorsReader,
    },
};

/// Optional per-frame conditioning timestep override for LTX-2.5 I2V / first-last frame
/// conditioning (`VideoConditionByLatentIndex`). Conditioned frames receive `cond_sigma`
/// (typically `sigma * (1.0 - strength)`, i.e. `0.0` at `strength = 1.0`) while unconditioned
/// frames receive the denoising step's `sigma`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameConditioningTimestep {
    /// Whether latent frame `0` (first `H_lat * W_lat` tokens) is conditioned.
    pub first_frame: bool,
    /// Whether latent frame `T_lat - 1` (last `H_lat * W_lat` tokens) is conditioned.
    pub last_frame: bool,
    /// Effective noise sigma for conditioned frame tokens (`0.0` = clean keyframe).
    pub cond_sigma: f64,
}

/// Predicted video & audio velocity tensors returned by a single DiT denoising step.
#[derive(Debug)]
pub struct DitOutput {
    /// Video velocity `[video_tokens, 128]` in FP32 (for precision-safe SDE stepping).
    pub video_velocity: Vec<f32>,
    /// Optional audio velocity `[audio_tokens, 128]` in FP32.
    pub audio_velocity: Option<Vec<f32>>,
}

#[derive(Debug)]
struct AvTransformerBlock {
    attn1: AttentionModule,
    attn2: AttentionModule,
    ff_in: LinearWeight,
    ff_out: LinearWeight,
    scale_shift_table: Vec<f32>,
    prompt_scale_shift_table: Vec<f32>,

    audio_attn1: AttentionModule,
    audio_attn2: AttentionModule,
    audio_ff_in: LinearWeight,
    audio_ff_out: LinearWeight,
    audio_scale_shift_table: Vec<f32>,
    audio_prompt_scale_shift_table: Vec<f32>,

    audio_to_video_attn: AttentionModule,
    video_to_audio_attn: AttentionModule,
    scale_shift_table_a2v_ca_video: Vec<f32>,
    scale_shift_table_a2v_ca_audio: Vec<f32>,
}

/// Complete LTX-2.5 22B Asymmetric Dual-Stream DiT + Video/Audio 1D Connectors owning a
/// dedicated `MTLResidencySet` (~21.5 GiB in INT8-ConvRot) reclaimed immediately on `Drop`.
pub struct LtxDitModel {
    ctx: Arc<MetalContext>,
    ops: Arc<MetalOps>,
    config: LtxDitConfig,

    video_connector: Embeddings1DConnector,
    audio_connector: Embeddings1DConnector,

    patchify_proj: LinearWeight,
    audio_patchify_proj: LinearWeight,
    keyframes_abs_pos_embedding: Option<MetalBuffer>,
    proj_out: LinearWeight,
    audio_proj_out: LinearWeight,
    out_scale_shift_table: Vec<f32>,
    audio_out_scale_shift_table: Vec<f32>,

    adaln_single: AdaLayerNormSingle,
    audio_adaln_single: AdaLayerNormSingle,
    prompt_adaln_single: AdaLayerNormSingle,
    audio_prompt_adaln_single: AdaLayerNormSingle,
    av_ca_video_ss_adaln: AdaLayerNormSingle,
    av_ca_audio_ss_adaln: AdaLayerNormSingle,
    av_ca_a2v_gate_adaln: AdaLayerNormSingle,
    av_ca_v2a_gate_adaln: AdaLayerNormSingle,

    blocks: Vec<AvTransformerBlock>,
    residency: MetalResidencySet,
}

impl std::fmt::Debug for LtxDitModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LtxDitModel")
            .field("layers", &self.blocks.len())
            .field("video_dim", &self.config.video_dim())
            .field("audio_dim", &self.config.audio_dim())
            .field("residency", &self.residency)
            .finish()
    }
}

impl Drop for LtxDitModel {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&self.residency);
    }
}

impl LtxDitModel {
    /// Loads `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` (or dev/BF16)
    /// directly via `pread` into unified-memory GPU buffers and pins them in `MTLResidencySet`.
    ///
    /// # Errors
    /// Returns [`DitError`] on missing/invalid tensors or Metal allocation failure.
    pub fn load(
        ctx: Arc<MetalContext>,
        ops: Arc<MetalOps>,
        checkpoint_path: &Path,
    ) -> Result<Self, DitError> {
        let reader = SafetensorsReader::open_file(checkpoint_path)?;
        let config = LtxDitConfig::from_safetensors_metadata(reader.metadata())?;

        // Support both ComfyUI `model.diffusion_model.` prefix and unprefixed checkpoints.
        let root = if reader.contains("model.diffusion_model.patchify_proj.weight") {
            "model.diffusion_model."
        } else {
            ""
        };

        let mut residency = ctx.new_residency_set(config.num_layers * 80 + 256)?;

        let conn_max_pos = config
            .connector_positional_embedding_max_pos
            .first()
            .copied()
            .unwrap_or(4096.0);
        let video_connector = Embeddings1DConnector::load(
            &ctx,
            &reader,
            &mut residency,
            &format!("{root}video_embeddings_connector"),
            config.connector_num_attention_heads,
            config.connector_attention_head_dim,
            config.connector_num_layers,
            config.connector_num_learnable_registers,
            config.positional_embedding_theta,
            conn_max_pos,
            config.norm_eps,
            config.connector_norm_output,
        )?;
        let audio_connector = Embeddings1DConnector::load(
            &ctx,
            &reader,
            &mut residency,
            &format!("{root}audio_embeddings_connector"),
            config.audio_connector_num_attention_heads,
            config.audio_connector_attention_head_dim,
            config.connector_num_layers,
            config.connector_num_learnable_registers,
            config.positional_embedding_theta,
            conn_max_pos,
            config.norm_eps,
            config.connector_norm_output,
        )?;

        let patchify_proj = reader.load_linear(&ctx, &format!("{root}patchify_proj"))?;
        let audio_patchify_proj =
            reader.load_linear(&ctx, &format!("{root}audio_patchify_proj"))?;
        let kf_key = format!("{root}keyframes_abs_pos_embedding");
        let keyframes_abs_pos_embedding = if reader.contains(&kf_key) {
            let buf = reader.load_bf16_tensor(&ctx, &kf_key)?;
            residency.add_buffer(&buf);
            Some(buf)
        } else {
            None
        };
        let proj_out = reader.load_linear(&ctx, &format!("{root}proj_out"))?;
        let audio_proj_out = reader.load_linear(&ctx, &format!("{root}audio_proj_out"))?;
        patchify_proj.add_to_residency(&mut residency);
        audio_patchify_proj.add_to_residency(&mut residency);
        proj_out.add_to_residency(&mut residency);
        audio_proj_out.add_to_residency(&mut residency);

        let out_scale_shift_table = reader.read_f32_vec(&format!("{root}scale_shift_table"))?;
        let audio_out_scale_shift_table =
            reader.read_f32_vec(&format!("{root}audio_scale_shift_table"))?;

        let adaln_single = AdaLayerNormSingle::load(&reader, &format!("{root}adaln_single"))?;
        let audio_adaln_single =
            AdaLayerNormSingle::load(&reader, &format!("{root}audio_adaln_single"))?;
        let prompt_adaln_single =
            AdaLayerNormSingle::load(&reader, &format!("{root}prompt_adaln_single"))?;
        let audio_prompt_adaln_single =
            AdaLayerNormSingle::load(&reader, &format!("{root}audio_prompt_adaln_single"))?;
        let av_ca_video_ss_adaln = AdaLayerNormSingle::load(
            &reader,
            &format!("{root}av_ca_video_scale_shift_adaln_single"),
        )?;
        let av_ca_audio_ss_adaln = AdaLayerNormSingle::load(
            &reader,
            &format!("{root}av_ca_audio_scale_shift_adaln_single"),
        )?;
        let av_ca_a2v_gate_adaln =
            AdaLayerNormSingle::load(&reader, &format!("{root}av_ca_a2v_gate_adaln_single"))?;
        let av_ca_v2a_gate_adaln =
            AdaLayerNormSingle::load(&reader, &format!("{root}av_ca_v2a_gate_adaln_single"))?;

        // Sequential pread avoids MTLDevice allocation lock contention on APFS/Unified Memory.
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let bp = format!("{root}transformer_blocks.{i}");
            let blk = AvTransformerBlock {
                attn1: AttentionModule::load(
                    &ctx,
                    &reader,
                    &format!("{bp}.attn1"),
                    config.num_attention_heads,
                    config.attention_head_dim,
                )?,
                attn2: AttentionModule::load(
                    &ctx,
                    &reader,
                    &format!("{bp}.attn2"),
                    config.num_attention_heads,
                    config.attention_head_dim,
                )?,
                ff_in: reader.load_linear(&ctx, &format!("{bp}.ff.net.0.proj"))?,
                ff_out: reader.load_linear(&ctx, &format!("{bp}.ff.net.2"))?,
                scale_shift_table: reader.read_f32_vec(&format!("{bp}.scale_shift_table"))?,
                prompt_scale_shift_table: reader
                    .read_f32_vec(&format!("{bp}.prompt_scale_shift_table"))?,
                audio_attn1: AttentionModule::load(
                    &ctx,
                    &reader,
                    &format!("{bp}.audio_attn1"),
                    config.audio_num_attention_heads,
                    config.audio_attention_head_dim,
                )?,
                audio_attn2: AttentionModule::load(
                    &ctx,
                    &reader,
                    &format!("{bp}.audio_attn2"),
                    config.audio_num_attention_heads,
                    config.audio_attention_head_dim,
                )?,
                audio_ff_in: reader.load_linear(&ctx, &format!("{bp}.audio_ff.net.0.proj"))?,
                audio_ff_out: reader.load_linear(&ctx, &format!("{bp}.audio_ff.net.2"))?,
                audio_scale_shift_table: reader
                    .read_f32_vec(&format!("{bp}.audio_scale_shift_table"))?,
                audio_prompt_scale_shift_table: reader
                    .read_f32_vec(&format!("{bp}.audio_prompt_scale_shift_table"))?,
                audio_to_video_attn: AttentionModule::load(
                    &ctx,
                    &reader,
                    &format!("{bp}.audio_to_video_attn"),
                    config.audio_num_attention_heads,
                    config.audio_attention_head_dim,
                )?,
                video_to_audio_attn: AttentionModule::load(
                    &ctx,
                    &reader,
                    &format!("{bp}.video_to_audio_attn"),
                    config.audio_num_attention_heads,
                    config.audio_attention_head_dim,
                )?,
                scale_shift_table_a2v_ca_video: reader
                    .read_f32_vec(&format!("{bp}.scale_shift_table_a2v_ca_video"))?,
                scale_shift_table_a2v_ca_audio: reader
                    .read_f32_vec(&format!("{bp}.scale_shift_table_a2v_ca_audio"))?,
            };
            blk.attn1.add_to_residency(&mut residency);
            blk.attn2.add_to_residency(&mut residency);
            blk.ff_in.add_to_residency(&mut residency);
            blk.ff_out.add_to_residency(&mut residency);
            blk.audio_attn1.add_to_residency(&mut residency);
            blk.audio_attn2.add_to_residency(&mut residency);
            blk.audio_ff_in.add_to_residency(&mut residency);
            blk.audio_ff_out.add_to_residency(&mut residency);
            blk.audio_to_video_attn.add_to_residency(&mut residency);
            blk.video_to_audio_attn.add_to_residency(&mut residency);
            blocks.push(blk);
        }

        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            ops,
            config,
            video_connector,
            audio_connector,
            patchify_proj,
            audio_patchify_proj,
            keyframes_abs_pos_embedding,
            proj_out,
            audio_proj_out,
            out_scale_shift_table,
            audio_out_scale_shift_table,
            adaln_single,
            audio_adaln_single,
            prompt_adaln_single,
            audio_prompt_adaln_single,
            av_ca_video_ss_adaln,
            av_ca_audio_ss_adaln,
            av_ca_a2v_gate_adaln,
            av_ca_v2a_gate_adaln,
            blocks,
            residency,
        })
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &LtxDitConfig {
        &self.config
    }

    /// Total GPU weight bytes pinned in this model's residency set.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.residency.total_bytes() as usize
    }

    /// Runs the 8-layer Video and Audio `Embeddings1DConnector` once per prompt before the
    /// denoising loop.
    ///
    /// # Errors
    /// Returns [`DitError`] on shape mismatch or Metal execution error.
    pub fn prepare_text_contexts(
        &self,
        video_features: &[bf16],
        audio_features: &[bf16],
        attention_mask: &[u32],
    ) -> Result<(MetalBuffer, MetalBuffer), DitError> {
        let v_ctx =
            self.video_connector
                .forward(&self.ctx, &self.ops, video_features, attention_mask)?;
        let a_ctx =
            self.audio_connector
                .forward(&self.ctx, &self.ops, audio_features, attention_mask)?;
        Ok((v_ctx, a_ctx))
    }
}
