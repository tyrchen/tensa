//! Pure-Metal LTX-2.5 22B INT8-ConvRot Asymmetric Dual-Stream Diffusion Transformer
//! (`clade:DES-419`).

use std::{path::Path, sync::Arc};

use half::bf16;

use crate::{
    core::{
        AudioLatentShape, AudioPatchifier, VideoLatentShape, VideoPatchifier,
        precompute_1d_split_rope, precompute_3d_split_rope,
    },
    dit::{
        DitError, LtxDitConfig,
        adaln::{AdaLayerNormSingle, pack_mod_vec},
        connector::Embeddings1DConnector,
    },
    metal_runtime::{
        BufferSlice, CommandBatch, InflightBatch, LinearWeight, MetalBuffer, MetalContext,
        MetalOps, MetalResidencySet, SafetensorsReader, ScratchArena,
    },
};

/// Pre-allocated per-stage DiT GPU workspace caching RoPE tables, persistent latent/hidden
/// buffers, a single reusable modulation pack buffer (zero per-step `MTLBuffer` allocations),
/// and dual ping-pong [`ScratchArena`]s for pipelined async block execution (`clade:DES-421`).
pub struct DitWorkspace {
    video_shape: VideoLatentShape,
    audio_shape: Option<AudioLatentShape>,
    text_len: usize,
    run_audio: bool,
    v_cos: MetalBuffer,
    v_sin: MetalBuffer,
    v_ca_cos: Option<MetalBuffer>,
    v_ca_sin: Option<MetalBuffer>,
    a_cos: Option<MetalBuffer>,
    a_sin: Option<MetalBuffer>,
    vx_in: MetalBuffer,
    vx: MetalBuffer,
    vx_pre_av: MetalBuffer,
    ax_in: Option<MetalBuffer>,
    ax: Option<MetalBuffer>,
    ax_pre_av: Option<MetalBuffer>,
    v_vel_bf16: MetalBuffer,
    a_vel_bf16: Option<MetalBuffer>,
    mod_pack: MetalBuffer,
    patch_arena: ScratchArena,
    arenas: [ScratchArena; 2],
}

impl std::fmt::Debug for DitWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DitWorkspace")
            .field("video_shape", &self.video_shape)
            .field("audio_shape", &self.audio_shape)
            .field("text_len", &self.text_len)
            .field("run_audio", &self.run_audio)
            .finish()
    }
}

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

struct VideoCondModOffsets {
    v_shift_msa: usize,
    v_scale_msa: usize,
    v_gate_msa: usize,
    v_shift_mlp: usize,
    v_scale_mlp: usize,
    v_gate_mlp: usize,
    v_q_shift: usize,
    v_q_scale: usize,
    v_ca_gate: usize,
    v_a2v_sc: usize,
    v_a2v_sh: usize,
    a2v_gate: usize,
    v_v2a_sc: usize,
    v_v2a_sh: usize,
}

struct BlockModOffsets {
    v_shift_msa: usize,
    v_scale_msa: usize,
    v_gate_msa: usize,
    v_shift_mlp: usize,
    v_scale_mlp: usize,
    v_gate_mlp: usize,
    v_q_shift: usize,
    v_q_scale: usize,
    v_ca_gate: usize,
    v_k_shift: usize,
    v_k_scale: usize,
    audio: Option<AudioBlockModOffsets>,
}

struct AudioBlockModOffsets {
    a_shift_msa: usize,
    a_scale_msa: usize,
    a_gate_msa: usize,
    a_shift_mlp: usize,
    a_scale_mlp: usize,
    a_gate_mlp: usize,
    a_q_shift: usize,
    a_q_scale: usize,
    a_ca_gate: usize,
    a_k_shift: usize,
    a_k_scale: usize,
    v_a2v_sc: usize,
    v_a2v_sh: usize,
    a_a2v_sc: usize,
    a_a2v_sh: usize,
    a2v_gate: usize,
    v_v2a_sc: usize,
    v_v2a_sh: usize,
    a_v2a_sc: usize,
    a_v2a_sh: usize,
    v2a_gate: usize,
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
struct AttentionModule {
    to_q: LinearWeight,
    to_k: LinearWeight,
    to_v: LinearWeight,
    to_out: LinearWeight,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    to_gate_logits: Option<LinearWeight>,
    heads: usize,
    head_dim: usize,
}

impl AttentionModule {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        prefix: &str,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, DitError> {
        let gate_key = format!("{prefix}.to_gate_logits.weight");
        let to_gate_logits = if reader.contains(&gate_key) {
            Some(reader.load_linear(ctx, &format!("{prefix}.to_gate_logits"))?)
        } else {
            None
        };
        Ok(Self {
            to_q: reader.load_linear(ctx, &format!("{prefix}.to_q"))?,
            to_k: reader.load_linear(ctx, &format!("{prefix}.to_k"))?,
            to_v: reader.load_linear(ctx, &format!("{prefix}.to_v"))?,
            to_out: reader.load_linear(ctx, &format!("{prefix}.to_out.0"))?,
            q_norm: reader.load_bf16_tensor(ctx, &format!("{prefix}.q_norm.weight"))?,
            k_norm: reader.load_bf16_tensor(ctx, &format!("{prefix}.k_norm.weight"))?,
            to_gate_logits,
            heads,
            head_dim,
        })
    }

    fn add_to_residency(&self, res: &mut MetalResidencySet) {
        self.to_q.add_to_residency(res);
        self.to_k.add_to_residency(res);
        self.to_v.add_to_residency(res);
        self.to_out.add_to_residency(res);
        res.add_buffer(&self.q_norm);
        res.add_buffer(&self.k_norm);
        if let Some(g) = &self.to_gate_logits {
            g.add_to_residency(res);
        }
    }

    /// Dispatches Self-Attention or Cross-Attention with QK-RMSNorm, optional Split-RoPE,
    /// FlashAttention-2, optional Gated Attention, and `to_out`.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    fn forward(
        &self,
        batch: &CommandBatch,
        ops: &MetalOps,
        arena: &ScratchArena,
        q_in: BufferSlice<'_>,
        kv_in: BufferSlice<'_>,
        l_q: usize,
        l_k: usize,
        q_rope: Option<(&MetalBuffer, &MetalBuffer)>,
        k_rope: Option<(&MetalBuffer, &MetalBuffer)>,
        out: BufferSlice<'_>,
        norm_eps: f32,
        is_self: bool,
    ) -> Result<(), DitError> {
        let inner_dim = self.heads * self.head_dim;
        let q_buf = arena.alloc_elems::<bf16>(l_q * inner_dim)?;
        let k_buf = arena.alloc_elems::<bf16>(l_k * inner_dim)?;
        let v_buf = arena.alloc_elems::<bf16>(l_k * inner_dim)?;

        if is_self
            && let Some(g) = self.to_q.convrot_group_size()
            && self.to_k.convrot_group_size() == Some(g)
            && self.to_v.convrot_group_size() == Some(g)
        {
            let rot = arena.alloc_elems::<bf16>(l_q * self.to_q.in_features())?;
            ops.fwht_block(batch, q_in, rot, l_q, self.to_q.in_features(), g)?;
            ops.barrier(batch);
            ops.linear_pre_rotated(batch, rot, &self.to_q, q_buf, l_q)?;
            ops.linear_pre_rotated(batch, rot, &self.to_k, k_buf, l_k)?;
            ops.linear_pre_rotated(batch, rot, &self.to_v, v_buf, l_k)?;
        } else {
            ops.linear(batch, arena, q_in, &self.to_q, q_buf, l_q)?;
            if let Some(g) = self.to_k.convrot_group_size()
                && self.to_v.convrot_group_size() == Some(g)
            {
                let rot_kv = arena.alloc_elems::<bf16>(l_k * self.to_k.in_features())?;
                ops.fwht_block(batch, kv_in, rot_kv, l_k, self.to_k.in_features(), g)?;
                ops.barrier(batch);
                ops.linear_pre_rotated(batch, rot_kv, &self.to_k, k_buf, l_k)?;
                ops.linear_pre_rotated(batch, rot_kv, &self.to_v, v_buf, l_k)?;
            } else {
                ops.linear(batch, arena, kv_in, &self.to_k, k_buf, l_k)?;
                ops.linear(batch, arena, kv_in, &self.to_v, v_buf, l_k)?;
            }
        }
        ops.barrier(batch);

        // Full inner-dim QK-RMSNorm
        ops.rmsnorm(
            batch,
            q_buf,
            Some(self.q_norm.as_slice()),
            q_buf,
            l_q,
            inner_dim,
            norm_eps,
        )?;
        ops.rmsnorm(
            batch,
            k_buf,
            Some(self.k_norm.as_slice()),
            k_buf,
            l_k,
            inner_dim,
            norm_eps,
        )?;
        ops.barrier(batch);

        if let Some((cos, sin)) = q_rope {
            ops.apply_split_rope(
                batch,
                q_buf,
                cos.as_slice(),
                sin.as_slice(),
                l_q,
                self.heads,
                self.head_dim,
            )?;
        }
        if let Some((cos, sin)) = k_rope {
            ops.apply_split_rope(
                batch,
                k_buf,
                cos.as_slice(),
                sin.as_slice(),
                l_k,
                self.heads,
                self.head_dim,
            )?;
        }
        if q_rope.is_some() || k_rope.is_some() {
            ops.barrier(batch);
        }

        let attn_buf = arena.alloc_elems::<bf16>(l_q * inner_dim)?;
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        ops.flash_sdpa(
            batch,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            l_q,
            l_k,
            self.heads,
            self.heads,
            self.head_dim,
            scale,
            false,
        )?;
        ops.barrier(batch);

        if let Some(gate_w) = &self.to_gate_logits {
            let gate_logits = arena.alloc_elems::<bf16>(l_q * self.heads)?;
            ops.linear(batch, arena, q_in, gate_w, gate_logits, l_q)?;
            ops.barrier(batch);
            ops.apply_attn_gate(batch, attn_buf, gate_logits, l_q, self.heads, self.head_dim)?;
            ops.barrier(batch);
        }

        ops.linear(batch, arena, attn_buf, &self.to_out, out, l_q)?;
        Ok(())
    }

    /// Dispatches Self-Attention when `q_rot` has already been produced by fused
    /// `rmsnorm_adaln_fwht`, skipping the redundant `fwht_block` pass.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    fn forward_self_pre_rotated(
        &self,
        batch: &CommandBatch,
        ops: &MetalOps,
        arena: &ScratchArena,
        q_rot: BufferSlice<'_>,
        q_norm_unrot: BufferSlice<'_>,
        seq_len: usize,
        rope: Option<(&MetalBuffer, &MetalBuffer)>,
        out: BufferSlice<'_>,
        norm_eps: f32,
    ) -> Result<(), DitError> {
        let inner_dim = self.heads * self.head_dim;
        let q_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;
        let k_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;
        let v_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;

        ops.linear_pre_rotated(batch, q_rot, &self.to_q, q_buf, seq_len)?;
        ops.linear_pre_rotated(batch, q_rot, &self.to_k, k_buf, seq_len)?;
        ops.linear_pre_rotated(batch, q_rot, &self.to_v, v_buf, seq_len)?;

        ops.rmsnorm(
            batch,
            q_buf,
            Some(self.q_norm.as_slice()),
            q_buf,
            seq_len,
            inner_dim,
            norm_eps,
        )?;
        ops.rmsnorm(
            batch,
            k_buf,
            Some(self.k_norm.as_slice()),
            k_buf,
            seq_len,
            inner_dim,
            norm_eps,
        )?;

        if let Some((cos, sin)) = rope {
            ops.apply_split_rope(
                batch,
                q_buf,
                cos.as_slice(),
                sin.as_slice(),
                seq_len,
                self.heads,
                self.head_dim,
            )?;
            ops.apply_split_rope(
                batch,
                k_buf,
                cos.as_slice(),
                sin.as_slice(),
                seq_len,
                self.heads,
                self.head_dim,
            )?;
        }

        let attn_buf = arena.alloc_elems::<bf16>(seq_len * inner_dim)?;
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        ops.flash_sdpa(
            batch,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            seq_len,
            seq_len,
            self.heads,
            self.heads,
            self.head_dim,
            scale,
            false,
        )?;

        if let Some(gate_w) = &self.to_gate_logits {
            let gate_logits = arena.alloc_elems::<bf16>(seq_len * self.heads)?;
            ops.linear(batch, arena, q_norm_unrot, gate_w, gate_logits, seq_len)?;
            ops.apply_attn_gate(
                batch,
                attn_buf,
                gate_logits,
                seq_len,
                self.heads,
                self.head_dim,
            )?;
        }

        ops.linear(batch, arena, attn_buf, &self.to_out, out, seq_len)?;
        Ok(())
    }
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

    /// Allocates a reusable [`DitWorkspace`] for a full denoising stage (Stage 1 or Stage 2),
    /// precomputing 3D/1D Split-RoPE tables once and pre-allocating activation, modulation-pack,
    /// and dual ping-pong [`ScratchArena`] buffers (`clade:DES-421` P0.3).
    ///
    /// # Errors
    /// Returns [`DitError`] if RoPE shapes or GPU allocations fail.
    pub fn create_workspace(
        &self,
        video_shape: VideoLatentShape,
        audio_shape: Option<AudioLatentShape>,
        text_len: usize,
        frame_rate: f64,
    ) -> Result<DitWorkspace, DitError> {
        let v_tokens = video_shape.num_tokens();
        let v_dim = self.config.video_dim();
        let a_dim = self.config.audio_dim();
        let run_audio = audio_shape.is_some();
        let a_tokens = audio_shape.map_or(0, |s| s.num_tokens());

        let v_positions = VideoPatchifier::new(frame_rate).build_positions(video_shape);
        let v_max = [
            self.config
                .positional_embedding_max_pos
                .first()
                .copied()
                .unwrap_or(20.0),
            self.config
                .positional_embedding_max_pos
                .get(1)
                .copied()
                .unwrap_or(2048.0),
            self.config
                .positional_embedding_max_pos
                .get(2)
                .copied()
                .unwrap_or(2048.0),
        ];
        let v_rope = precompute_3d_split_rope(
            &v_positions,
            self.config.positional_embedding_theta,
            v_max,
            v_dim,
        )?;
        let v_cos = self.ctx.buffer_from_slice(&v_rope.cos)?;
        let v_sin = self.ctx.buffer_from_slice(&v_rope.sin)?;

        let a_max = self
            .config
            .audio_positional_embedding_max_pos
            .first()
            .copied()
            .unwrap_or(20.0);
        let (v_ca_cos, v_ca_sin, a_cos, a_sin) = if let Some(a_sh) = audio_shape {
            let v_t_only: Vec<f64> = v_positions.iter().map(|p| p[0]).collect();
            let v_ca_rope = precompute_1d_split_rope(
                &v_t_only,
                self.config.positional_embedding_theta,
                a_max,
                a_dim,
            )?;
            let a_positions = AudioPatchifier::default().build_positions(a_sh);
            let a_rope = precompute_1d_split_rope(
                &a_positions,
                self.config.positional_embedding_theta,
                a_max,
                a_dim,
            )?;
            (
                Some(self.ctx.buffer_from_slice(&v_ca_rope.cos)?),
                Some(self.ctx.buffer_from_slice(&v_ca_rope.sin)?),
                Some(self.ctx.buffer_from_slice(&a_rope.cos)?),
                Some(self.ctx.buffer_from_slice(&a_rope.sin)?),
            )
        } else {
            (None, None, None, None)
        };

        let vx_in = self
            .ctx
            .alloc_buffer(v_tokens * self.config.in_channels * 2)?;
        let vx = self.ctx.alloc_buffer(v_tokens * v_dim * 2)?;
        let vx_pre_av = self.ctx.alloc_buffer(v_tokens * v_dim * 2)?;
        let v_vel_bf16 = self
            .ctx
            .alloc_buffer(v_tokens * self.config.out_channels * 2)?;

        let (ax_in, ax, ax_pre_av, a_vel_bf16) = if run_audio {
            (
                Some(self.ctx.alloc_buffer(a_tokens * 128 * 2)?),
                Some(self.ctx.alloc_buffer(a_tokens * a_dim * 2)?),
                Some(self.ctx.alloc_buffer(a_tokens * a_dim * 2)?),
                Some(
                    self.ctx
                        .alloc_buffer(a_tokens * self.config.audio_out_channels * 2)?,
                ),
            )
        } else {
            (None, None, None, None)
        };

        // Modulation pack size: per block = 11*v_dim + (if audio: 11*a_dim + 5*v_dim + 5*a_dim)
        // plus optional conditioned-frame video slot (9*v_dim + if audio: 5*v_dim), and final
        // output norm = 2*v_dim (+ 2*v_dim for conditioned slot) + (if audio: 2*a_dim).
        let per_blk_elems = 20 * v_dim
            + if run_audio {
                16 * a_dim + 10 * v_dim
            } else {
                0
            };
        let final_elems = 4 * v_dim + if run_audio { 2 * a_dim } else { 0 };
        let mod_pack_bytes = (self.blocks.len() * per_blk_elems + final_elems) * 2;
        let mod_pack = self.ctx.alloc_buffer(mod_pack_bytes.max(64))?;

        let v_ff = self
            .blocks
            .first()
            .map_or(v_dim * 4, |b| b.ff_in.out_features());
        let a_ff = self
            .blocks
            .first()
            .map_or(a_dim * 4, |b| b.audio_ff_in.out_features());
        let max_ctx_elems = text_len * v_dim * 2;
        let arena_bytes = (v_tokens * (v_dim * 28 + v_ff * 4)
            + a_tokens * (a_dim * 28 + a_ff * 4)
            + max_ctx_elems * 10)
            * 2
            + 32 * 1024 * 1024;
        let arenas = [
            ScratchArena::new(&self.ctx, arena_bytes)?,
            ScratchArena::new(&self.ctx, arena_bytes)?,
        ];
        let patch_arena = ScratchArena::new(&self.ctx, 1024 * 1024)?;

        Ok(DitWorkspace {
            video_shape,
            audio_shape,
            text_len,
            run_audio,
            v_cos,
            v_sin,
            v_ca_cos,
            v_ca_sin,
            a_cos,
            a_sin,
            vx_in,
            vx,
            vx_pre_av,
            ax_in,
            ax,
            ax_pre_av,
            v_vel_bf16,
            a_vel_bf16,
            mod_pack,
            patch_arena,
            arenas,
        })
    }

    /// Executes a single denoising step through all 48 Dual-Stream `BasicAVTransformerBlock`s
    /// using a freshly allocated [`DitWorkspace`]. Prefer [`Self::create_workspace`] +
    /// [`Self::forward_step_with_workspace`] across multi-step denoising loops.
    ///
    /// # Errors
    /// Returns [`DitError`] if shapes disagree or GPU execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &self,
        video_latents: &[f32],
        video_shape: VideoLatentShape,
        audio_latents: Option<&[f32]>,
        audio_shape: Option<AudioLatentShape>,
        video_ctx: &MetalBuffer,
        audio_ctx: Option<&MetalBuffer>,
        text_len: usize,
        sigma: f64,
        frame_rate: f64,
    ) -> Result<DitOutput, DitError> {
        let mut ws = self.create_workspace(
            video_shape,
            if audio_latents.is_some() && audio_ctx.is_some() {
                audio_shape
            } else {
                None
            },
            text_len,
            frame_rate,
        )?;
        self.forward_step_with_workspace(
            &mut ws,
            video_latents,
            audio_latents,
            video_ctx,
            audio_ctx,
            sigma,
        )
    }

    /// Executes a single denoising step reusing a pre-allocated [`DitWorkspace`]:
    /// - Zero per-step `MTLBuffer` allocations (single packed modulation write)
    /// - Cached RoPE tables
    /// - Pipelined async `InflightBatch` submission with dual ping-pong `ScratchArena`s
    ///
    /// # Errors
    /// Returns [`DitError`] if shapes disagree or GPU execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn forward_step_with_workspace(
        &self,
        ws: &mut DitWorkspace,
        video_latents: &[f32],
        audio_latents: Option<&[f32]>,
        video_ctx: &MetalBuffer,
        audio_ctx: Option<&MetalBuffer>,
        sigma: f64,
    ) -> Result<DitOutput, DitError> {
        self.forward_step_with_workspace_conditioned(
            ws,
            video_latents,
            audio_latents,
            video_ctx,
            audio_ctx,
            sigma,
            None,
        )
    }

    /// Executes a single denoising step through all 48 Dual-Stream `BasicAVTransformerBlock`s
    /// with optional per-frame I2V conditioning timestep overrides.
    ///
    /// # Errors
    /// Returns [`DitError`] if shapes disagree or GPU execution fails.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn forward_step_with_workspace_conditioned(
        &self,
        ws: &mut DitWorkspace,
        video_latents: &[f32],
        audio_latents: Option<&[f32]>,
        video_ctx: &MetalBuffer,
        audio_ctx: Option<&MetalBuffer>,
        sigma: f64,
        frame_cond: Option<FrameConditioningTimestep>,
    ) -> Result<DitOutput, DitError> {
        let video_shape = ws.video_shape;
        let v_tokens = video_shape.num_tokens();
        let v_dim = self.config.video_dim();
        let a_dim = self.config.audio_dim();
        let eps = self.config.norm_eps;
        let text_len = ws.text_len;

        if video_latents.len() != v_tokens * self.config.in_channels {
            return Err(DitError::Config(format!(
                "video_latents len {} != expected {}",
                video_latents.len(),
                v_tokens * self.config.in_channels
            )));
        }
        let run_audio = ws.run_audio && audio_latents.is_some() && audio_ctx.is_some();
        let a_tokens = ws.audio_shape.map_or(0, |s| s.num_tokens());
        if run_audio && let Some(a_lat) = audio_latents {
            let expected_a = a_tokens * self.config.audio_out_channels;
            if a_lat.len() != expected_a {
                return Err(DitError::Config(format!(
                    "audio_latents len {} != expected {expected_a}",
                    a_lat.len()
                )));
            }
        }

        // 1. Evaluate AdaLN MLPs on CPU (FP32, < 0.2 ms) and pack ALL 48 blocks + final norm into
        //    ONE contiguous BF16 host buffer -> single write_slice into `ws.mod_pack`.
        let t_scaled = sigma * self.config.timestep_scale_multiplier;
        let t_ca_scaled = sigma * self.config.av_ca_timestep_scale_multiplier;
        let (v_ada_proj, v_t_emb) = self.adaln_single.forward(t_scaled);
        let (v_prompt_ada, _) = self.prompt_adaln_single.forward(t_scaled);
        let (a_ada_proj, a_t_emb) = self.audio_adaln_single.forward(t_scaled);
        let (a_prompt_ada, _) = self.audio_prompt_adaln_single.forward(t_scaled);
        let (av_v_ss_ada, _) = self.av_ca_video_ss_adaln.forward(t_scaled);
        let (av_a_ss_ada, _) = self.av_ca_audio_ss_adaln.forward(t_scaled);
        let (av_a2v_gate_ada, _) = self.av_ca_a2v_gate_adaln.forward(t_ca_scaled);
        let (av_v2a_gate_ada, _) = self.av_ca_v2a_gate_adaln.forward(t_ca_scaled);

        let mut host_pack = Vec::with_capacity(ws.mod_pack.byte_len() / 2);
        let mut blk_offsets = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let v_shift_msa = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                0,
                v_dim,
            );
            let v_scale_msa = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                1,
                v_dim,
            );
            let v_gate_msa = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                2,
                v_dim,
            );
            let v_shift_mlp = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                3,
                v_dim,
            );
            let v_scale_mlp = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                4,
                v_dim,
            );
            let v_gate_mlp = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                5,
                v_dim,
            );
            let v_q_shift = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                6,
                v_dim,
            );
            let v_q_scale = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                7,
                v_dim,
            );
            let v_ca_gate = pack_mod_vec(
                &mut host_pack,
                &blk.scale_shift_table,
                &v_ada_proj,
                8,
                v_dim,
            );
            let v_k_shift = pack_mod_vec(
                &mut host_pack,
                &blk.prompt_scale_shift_table,
                &v_prompt_ada,
                0,
                v_dim,
            );
            let v_k_scale = pack_mod_vec(
                &mut host_pack,
                &blk.prompt_scale_shift_table,
                &v_prompt_ada,
                1,
                v_dim,
            );
            let audio = if run_audio {
                Some(AudioBlockModOffsets {
                    a_shift_msa: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        0,
                        a_dim,
                    ),
                    a_scale_msa: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        1,
                        a_dim,
                    ),
                    a_gate_msa: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        2,
                        a_dim,
                    ),
                    a_shift_mlp: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        3,
                        a_dim,
                    ),
                    a_scale_mlp: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        4,
                        a_dim,
                    ),
                    a_gate_mlp: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        5,
                        a_dim,
                    ),
                    a_q_shift: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        6,
                        a_dim,
                    ),
                    a_q_scale: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        7,
                        a_dim,
                    ),
                    a_ca_gate: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_scale_shift_table,
                        &a_ada_proj,
                        8,
                        a_dim,
                    ),
                    a_k_shift: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_prompt_scale_shift_table,
                        &a_prompt_ada,
                        0,
                        a_dim,
                    ),
                    a_k_scale: pack_mod_vec(
                        &mut host_pack,
                        &blk.audio_prompt_scale_shift_table,
                        &a_prompt_ada,
                        1,
                        a_dim,
                    ),
                    v_a2v_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        0,
                        v_dim,
                    ),
                    v_a2v_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        1,
                        v_dim,
                    ),
                    a_a2v_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        0,
                        a_dim,
                    ),
                    a_a2v_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        1,
                        a_dim,
                    ),
                    a2v_gate: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video[4 * v_dim..],
                        &av_a2v_gate_ada,
                        0,
                        v_dim,
                    ),
                    v_v2a_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        2,
                        v_dim,
                    ),
                    v_v2a_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_video,
                        &av_v_ss_ada,
                        3,
                        v_dim,
                    ),
                    a_v2a_sc: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        2,
                        a_dim,
                    ),
                    a_v2a_sh: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio,
                        &av_a_ss_ada,
                        3,
                        a_dim,
                    ),
                    v2a_gate: pack_mod_vec(
                        &mut host_pack,
                        &blk.scale_shift_table_a2v_ca_audio[4 * a_dim..],
                        &av_v2a_gate_ada,
                        0,
                        a_dim,
                    ),
                })
            } else {
                None
            };
            blk_offsets.push(BlockModOffsets {
                v_shift_msa,
                v_scale_msa,
                v_gate_msa,
                v_shift_mlp,
                v_scale_mlp,
                v_gate_mlp,
                v_q_shift,
                v_q_scale,
                v_ca_gate,
                v_k_shift,
                v_k_scale,
                audio,
            });
        }
        let v_cat = [v_t_emb.as_slice(), v_t_emb.as_slice()].concat();
        let v_out_shift_off = pack_mod_vec(
            &mut host_pack,
            &self.out_scale_shift_table,
            &v_cat,
            0,
            v_dim,
        );
        let v_out_scale_off = pack_mod_vec(
            &mut host_pack,
            &self.out_scale_shift_table,
            &v_cat,
            1,
            v_dim,
        );
        let (a_out_shift_off, a_out_scale_off) = if run_audio {
            let a_cat = [a_t_emb.as_slice(), a_t_emb.as_slice()].concat();
            (
                pack_mod_vec(
                    &mut host_pack,
                    &self.audio_out_scale_shift_table,
                    &a_cat,
                    0,
                    a_dim,
                ),
                pack_mod_vec(
                    &mut host_pack,
                    &self.audio_out_scale_shift_table,
                    &a_cat,
                    1,
                    a_dim,
                ),
            )
        } else {
            (0, 0)
        };

        // Optional conditioned-frame modulation vectors (exact LTX-2 per-token I2V conditioning).
        let active_cond = frame_cond.filter(|c| c.first_frame || c.last_frame);
        let (cond_blk_offsets, cond_v_out_shift_off, cond_v_out_scale_off) =
            if let Some(fc) = active_cond {
                let tc_scaled = fc.cond_sigma * self.config.timestep_scale_multiplier;
                let tc_ca_scaled = fc.cond_sigma * self.config.av_ca_timestep_scale_multiplier;
                let (cv_ada_proj, cv_t_emb) = self.adaln_single.forward(tc_scaled);
                let (cav_v_ss_ada, _) = self.av_ca_video_ss_adaln.forward(tc_scaled);
                let (cav_a2v_gate_ada, _) = self.av_ca_a2v_gate_adaln.forward(tc_ca_scaled);
                let mut c_offs = Vec::with_capacity(self.blocks.len());
                for blk in &self.blocks {
                    let (v_a2v_sc, v_a2v_sh, a2v_gate, v_v2a_sc, v_v2a_sh) = if run_audio {
                        (
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                0,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                1,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video[4 * v_dim..],
                                &cav_a2v_gate_ada,
                                0,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                2,
                                v_dim,
                            ),
                            pack_mod_vec(
                                &mut host_pack,
                                &blk.scale_shift_table_a2v_ca_video,
                                &cav_v_ss_ada,
                                3,
                                v_dim,
                            ),
                        )
                    } else {
                        (0, 0, 0, 0, 0)
                    };
                    c_offs.push(VideoCondModOffsets {
                        v_shift_msa: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            0,
                            v_dim,
                        ),
                        v_scale_msa: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            1,
                            v_dim,
                        ),
                        v_gate_msa: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            2,
                            v_dim,
                        ),
                        v_shift_mlp: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            3,
                            v_dim,
                        ),
                        v_scale_mlp: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            4,
                            v_dim,
                        ),
                        v_gate_mlp: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            5,
                            v_dim,
                        ),
                        v_q_shift: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            6,
                            v_dim,
                        ),
                        v_q_scale: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            7,
                            v_dim,
                        ),
                        v_ca_gate: pack_mod_vec(
                            &mut host_pack,
                            &blk.scale_shift_table,
                            &cv_ada_proj,
                            8,
                            v_dim,
                        ),
                        v_a2v_sc,
                        v_a2v_sh,
                        a2v_gate,
                        v_v2a_sc,
                        v_v2a_sh,
                    });
                }
                let cv_cat = [cv_t_emb.as_slice(), cv_t_emb.as_slice()].concat();
                let cv_out_shift = pack_mod_vec(
                    &mut host_pack,
                    &self.out_scale_shift_table,
                    &cv_cat,
                    0,
                    v_dim,
                );
                let cv_out_scale = pack_mod_vec(
                    &mut host_pack,
                    &self.out_scale_shift_table,
                    &cv_cat,
                    1,
                    v_dim,
                );
                (Some(c_offs), cv_out_shift, cv_out_scale)
            } else {
                (None, v_out_shift_off, v_out_scale_off)
            };

        // Build contiguous `(tok_start, tok_count, is_cond)` video token segments (1 for T2V,
        // 2-3 for I2V first/last frame conditioning).
        let frame_toks = video_shape.height * video_shape.width;
        let mut v_segments: Vec<(usize, usize, bool)> = Vec::with_capacity(3);
        if let Some(fc) = active_cond {
            if video_shape.frames <= 1 {
                v_segments.push((0, v_tokens, true));
            } else {
                let mid_start = if fc.first_frame {
                    v_segments.push((0, frame_toks, true));
                    frame_toks
                } else {
                    0
                };
                let mid_end = if fc.last_frame {
                    v_tokens - frame_toks
                } else {
                    v_tokens
                };
                if mid_end > mid_start {
                    v_segments.push((mid_start, mid_end - mid_start, false));
                }
                if fc.last_frame {
                    v_segments.push((v_tokens - frame_toks, frame_toks, true));
                }
            }
        } else {
            v_segments.push((0, v_tokens, false));
        }

        ws.mod_pack.write_slice(0, &host_pack)?;

        // 2. Patchify input latents to hidden states on GPU (committed asynchronously in FIFO
        //    order).
        let vx_in_bf16: Vec<bf16> = video_latents.iter().map(|&v| bf16::from_f32(v)).collect();
        ws.vx_in.write_slice(0, &vx_in_bf16)?;
        if let (Some(a_lat), Some(ax_in)) = (audio_latents.filter(|_| run_audio), ws.ax_in.as_mut())
        {
            let ax_in_bf16: Vec<bf16> = a_lat.iter().map(|&v| bf16::from_f32(v)).collect();
            ax_in.write_slice(0, &ax_in_bf16)?;
        }

        ws.patch_arena.reset();
        let patch_inflight = {
            let b = self.ctx.begin_unretained_batch()?;
            self.ops.linear(
                &b,
                &ws.patch_arena,
                ws.vx_in.as_slice(),
                &self.patchify_proj,
                ws.vx.as_slice(),
                v_tokens,
            )?;
            if let Some(kf_emb) = &self.keyframes_abs_pos_embedding {
                let first_frame_tokens = video_shape.height * video_shape.width;
                self.ops.barrier(&b);
                self.ops.add_broadcast_row(
                    &b,
                    ws.vx.as_slice(),
                    kf_emb.as_slice(),
                    first_frame_tokens,
                    v_dim,
                )?;
            }
            if let (Some(ax_in), Some(ax_buf)) =
                (ws.ax_in.as_ref().filter(|_| run_audio), ws.ax.as_ref())
            {
                self.ops.linear(
                    &b,
                    &ws.patch_arena,
                    ax_in.as_slice(),
                    &self.audio_patchify_proj,
                    ax_buf.as_slice(),
                    a_tokens,
                )?;
            }
            b.commit_async()
        };

        let v_bytes = v_dim * 2;
        let a_bytes = a_dim * 2;

        // 3. Execute 48 dual-stream blocks with dual ping-pong ScratchArenas & async pipelining.
        let mut inflight: [Option<InflightBatch>; 2] = [None, None];
        for (blk_idx, (blk, mo)) in self.blocks.iter().zip(blk_offsets.iter()).enumerate() {
            let cmo = cond_blk_offsets.as_ref().map(|v| &v[blk_idx]);
            let slot = blk_idx & 1;
            if let Some(prev) = inflight[slot].take() {
                prev.wait()?;
            }
            let arena = &ws.arenas[slot];
            arena.reset();
            let batch = self.ctx.begin_unretained_batch()?;

            // --- Video Self-Attention ---
            let norm_vx = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
            let v_tmp = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
            if let Some(g) = blk.attn1.to_q.convrot_group_size()
                && blk.attn1.to_k.convrot_group_size() == Some(g)
                && blk.attn1.to_v.convrot_group_size() == Some(g)
            {
                let rot_vx = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
                let need_norm = blk.attn1.to_gate_logits.is_some();
                for &(tok0, ntok, is_cond) in &v_segments {
                    let off = tok0 * v_bytes;
                    let len = ntok * v_bytes;
                    let (sc_off, sh_off) = match (is_cond, cmo) {
                        (true, Some(c)) => (c.v_scale_msa, c.v_shift_msa),
                        _ => (mo.v_scale_msa, mo.v_shift_msa),
                    };
                    self.ops.rmsnorm_adaln_fwht(
                        &batch,
                        ws.vx.subslice(off, len)?,
                        ws.mod_pack.subslice(sc_off, v_bytes)?,
                        ws.mod_pack.subslice(sh_off, v_bytes)?,
                        rot_vx.subslice(off, len)?,
                        if need_norm {
                            Some(norm_vx.subslice(off, len)?)
                        } else {
                            None
                        },
                        ntok,
                        v_dim,
                        eps,
                        g,
                        false,
                    )?;
                }
                blk.attn1.forward_self_pre_rotated(
                    &batch,
                    &self.ops,
                    arena,
                    rot_vx,
                    norm_vx,
                    v_tokens,
                    Some((&ws.v_cos, &ws.v_sin)),
                    v_tmp,
                    eps,
                )?;
            } else {
                for &(tok0, ntok, is_cond) in &v_segments {
                    let off = tok0 * v_bytes;
                    let len = ntok * v_bytes;
                    let (sc_off, sh_off) = match (is_cond, cmo) {
                        (true, Some(c)) => (c.v_scale_msa, c.v_shift_msa),
                        _ => (mo.v_scale_msa, mo.v_shift_msa),
                    };
                    self.ops.rmsnorm_adaln(
                        &batch,
                        ws.vx.subslice(off, len)?,
                        ws.mod_pack.subslice(sc_off, v_bytes)?,
                        ws.mod_pack.subslice(sh_off, v_bytes)?,
                        norm_vx.subslice(off, len)?,
                        ntok,
                        v_dim,
                        eps,
                        false,
                    )?;
                }
                blk.attn1.forward(
                    &batch,
                    &self.ops,
                    arena,
                    norm_vx,
                    norm_vx,
                    v_tokens,
                    v_tokens,
                    Some((&ws.v_cos, &ws.v_sin)),
                    Some((&ws.v_cos, &ws.v_sin)),
                    v_tmp,
                    eps,
                    true,
                )?;
            }
            self.ops.barrier(&batch);
            for &(tok0, ntok, is_cond) in &v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let gate_off = match (is_cond, cmo) {
                    (true, Some(c)) => c.v_gate_msa,
                    _ => mo.v_gate_msa,
                };
                self.ops.residual_gate_add(
                    &batch,
                    ws.vx.subslice(off, len)?,
                    v_tmp.subslice(off, len)?,
                    ws.mod_pack.subslice(gate_off, v_bytes)?,
                    ws.vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    false,
                )?;
            }
            self.ops.barrier(&batch);

            // --- Video Text Cross-Attention (with Cross-Attn AdaLN) ---
            for &(tok0, ntok, is_cond) in &v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = match (is_cond, cmo) {
                    (true, Some(c)) => (c.v_q_scale, c.v_q_shift),
                    _ => (mo.v_q_scale, mo.v_q_shift),
                };
                self.ops.rmsnorm_adaln(
                    &batch,
                    ws.vx.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    eps,
                    false,
                )?;
            }
            let v_ctx_mod = arena.alloc_elems::<bf16>(text_len * v_dim)?;
            self.ops.affine_mod(
                &batch,
                video_ctx.as_slice(),
                ws.mod_pack.subslice(mo.v_k_scale, v_bytes)?,
                ws.mod_pack.subslice(mo.v_k_shift, v_bytes)?,
                v_ctx_mod,
                text_len,
                v_dim,
            )?;
            self.ops.barrier(&batch);

            blk.attn2.forward(
                &batch, &self.ops, arena, norm_vx, v_ctx_mod, v_tokens, text_len, None, None,
                v_tmp, eps, false,
            )?;
            self.ops.barrier(&batch);
            for &(tok0, ntok, is_cond) in &v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let gate_off = match (is_cond, cmo) {
                    (true, Some(c)) => c.v_ca_gate,
                    _ => mo.v_ca_gate,
                };
                self.ops.residual_gate_add(
                    &batch,
                    ws.vx.subslice(off, len)?,
                    v_tmp.subslice(off, len)?,
                    ws.mod_pack.subslice(gate_off, v_bytes)?,
                    ws.vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    false,
                )?;
            }
            self.ops.barrier(&batch);

            // --- Audio Self-Attention + Text Cross-Attention + Bidirectional A2V/V2A ---
            if let (
                Some(amo),
                Some(ax_buf),
                Some(ax_snap),
                Some(a_ctx_buf),
                Some(ac),
                Some(as_),
                Some(vcac),
                Some(vcas),
            ) = (
                mo.audio.as_ref(),
                ws.ax.as_ref(),
                ws.ax_pre_av.as_ref(),
                audio_ctx,
                ws.a_cos.as_ref(),
                ws.a_sin.as_ref(),
                ws.v_ca_cos.as_ref(),
                ws.v_ca_sin.as_ref(),
            ) {
                let norm_ax = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
                let a_tmp = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
                if let Some(g) = blk.audio_attn1.to_q.convrot_group_size()
                    && blk.audio_attn1.to_k.convrot_group_size() == Some(g)
                    && blk.audio_attn1.to_v.convrot_group_size() == Some(g)
                {
                    let rot_ax = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
                    let need_norm = blk.audio_attn1.to_gate_logits.is_some();
                    self.ops.rmsnorm_adaln_fwht(
                        &batch,
                        ax_buf.as_slice(),
                        ws.mod_pack.subslice(amo.a_scale_msa, a_bytes)?,
                        ws.mod_pack.subslice(amo.a_shift_msa, a_bytes)?,
                        rot_ax,
                        need_norm.then_some(norm_ax),
                        a_tokens,
                        a_dim,
                        eps,
                        g,
                        false,
                    )?;
                    blk.audio_attn1.forward_self_pre_rotated(
                        &batch,
                        &self.ops,
                        arena,
                        rot_ax,
                        norm_ax,
                        a_tokens,
                        Some((ac, as_)),
                        a_tmp,
                        eps,
                    )?;
                } else {
                    self.ops.rmsnorm_adaln(
                        &batch,
                        ax_buf.as_slice(),
                        ws.mod_pack.subslice(amo.a_scale_msa, a_bytes)?,
                        ws.mod_pack.subslice(amo.a_shift_msa, a_bytes)?,
                        norm_ax,
                        a_tokens,
                        a_dim,
                        eps,
                        false,
                    )?;
                    blk.audio_attn1.forward(
                        &batch,
                        &self.ops,
                        arena,
                        norm_ax,
                        norm_ax,
                        a_tokens,
                        a_tokens,
                        Some((ac, as_)),
                        Some((ac, as_)),
                        a_tmp,
                        eps,
                        true,
                    )?;
                }
                self.ops.barrier(&batch);
                self.ops.residual_gate_add(
                    &batch,
                    ax_buf.as_slice(),
                    a_tmp,
                    ws.mod_pack.subslice(amo.a_gate_msa, a_bytes)?,
                    ax_buf.as_slice(),
                    a_tokens,
                    a_dim,
                    false,
                )?;
                self.ops.barrier(&batch);

                // Audio text cross-attention
                self.ops.rmsnorm_adaln(
                    &batch,
                    ax_buf.as_slice(),
                    ws.mod_pack.subslice(amo.a_q_scale, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_q_shift, a_bytes)?,
                    norm_ax,
                    a_tokens,
                    a_dim,
                    eps,
                    false,
                )?;
                let a_ctx_mod = arena.alloc_elems::<bf16>(text_len * a_dim)?;
                self.ops.affine_mod(
                    &batch,
                    a_ctx_buf.as_slice(),
                    ws.mod_pack.subslice(amo.a_k_scale, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_k_shift, a_bytes)?,
                    a_ctx_mod,
                    text_len,
                    a_dim,
                )?;
                self.ops.barrier(&batch);
                blk.audio_attn2.forward(
                    &batch, &self.ops, arena, norm_ax, a_ctx_mod, a_tokens, text_len, None, None,
                    a_tmp, eps, false,
                )?;
                self.ops.barrier(&batch);
                self.ops.residual_gate_add(
                    &batch,
                    ax_buf.as_slice(),
                    a_tmp,
                    ws.mod_pack.subslice(amo.a_ca_gate, a_bytes)?,
                    ax_buf.as_slice(),
                    a_tokens,
                    a_dim,
                    false,
                )?;
                self.ops.barrier(&batch);

                // Snapshot vx & ax before bidirectional A2V / V2A cross-attention!
                self.ops.scale(
                    &batch,
                    ws.vx.as_slice(),
                    ws.vx_pre_av.as_slice(),
                    v_tokens * v_dim,
                    1.0,
                )?;
                self.ops.scale(
                    &batch,
                    ax_buf.as_slice(),
                    ax_snap.as_slice(),
                    a_tokens * a_dim,
                    1.0,
                )?;
                self.ops.barrier(&batch);

                // A2V Cross-Attention (Q = Video, KV = Audio)
                for &(tok0, ntok, is_cond) in &v_segments {
                    let off = tok0 * v_bytes;
                    let len = ntok * v_bytes;
                    let (sc_off, sh_off) = match (is_cond, cmo) {
                        (true, Some(c)) => (c.v_a2v_sc, c.v_a2v_sh),
                        _ => (amo.v_a2v_sc, amo.v_a2v_sh),
                    };
                    self.ops.rmsnorm_adaln(
                        &batch,
                        ws.vx_pre_av.subslice(off, len)?,
                        ws.mod_pack.subslice(sc_off, v_bytes)?,
                        ws.mod_pack.subslice(sh_off, v_bytes)?,
                        norm_vx.subslice(off, len)?,
                        ntok,
                        v_dim,
                        eps,
                        false,
                    )?;
                }
                self.ops.rmsnorm_adaln(
                    &batch,
                    ax_snap.as_slice(),
                    ws.mod_pack.subslice(amo.a_a2v_sc, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_a2v_sh, a_bytes)?,
                    norm_ax,
                    a_tokens,
                    a_dim,
                    eps,
                    false,
                )?;
                self.ops.barrier(&batch);

                blk.audio_to_video_attn.forward(
                    &batch,
                    &self.ops,
                    arena,
                    norm_vx,
                    norm_ax,
                    v_tokens,
                    a_tokens,
                    Some((vcac, vcas)),
                    Some((ac, as_)),
                    v_tmp,
                    eps,
                    false,
                )?;
                self.ops.barrier(&batch);
                for &(tok0, ntok, is_cond) in &v_segments {
                    let off = tok0 * v_bytes;
                    let len = ntok * v_bytes;
                    let gate_off = match (is_cond, cmo) {
                        (true, Some(c)) => c.a2v_gate,
                        _ => amo.a2v_gate,
                    };
                    self.ops.residual_gate_add(
                        &batch,
                        ws.vx.subslice(off, len)?,
                        v_tmp.subslice(off, len)?,
                        ws.mod_pack.subslice(gate_off, v_bytes)?,
                        ws.vx.subslice(off, len)?,
                        ntok,
                        v_dim,
                        false,
                    )?;
                }

                // V2A Cross-Attention (Q = Audio, KV = Video)
                self.ops.rmsnorm_adaln(
                    &batch,
                    ax_snap.as_slice(),
                    ws.mod_pack.subslice(amo.a_v2a_sc, a_bytes)?,
                    ws.mod_pack.subslice(amo.a_v2a_sh, a_bytes)?,
                    norm_ax,
                    a_tokens,
                    a_dim,
                    eps,
                    false,
                )?;
                for &(tok0, ntok, is_cond) in &v_segments {
                    let off = tok0 * v_bytes;
                    let len = ntok * v_bytes;
                    let (sc_off, sh_off) = match (is_cond, cmo) {
                        (true, Some(c)) => (c.v_v2a_sc, c.v_v2a_sh),
                        _ => (amo.v_v2a_sc, amo.v_v2a_sh),
                    };
                    self.ops.rmsnorm_adaln(
                        &batch,
                        ws.vx_pre_av.subslice(off, len)?,
                        ws.mod_pack.subslice(sc_off, v_bytes)?,
                        ws.mod_pack.subslice(sh_off, v_bytes)?,
                        norm_vx.subslice(off, len)?,
                        ntok,
                        v_dim,
                        eps,
                        false,
                    )?;
                }
                self.ops.barrier(&batch);

                blk.video_to_audio_attn.forward(
                    &batch,
                    &self.ops,
                    arena,
                    norm_ax,
                    norm_vx,
                    a_tokens,
                    v_tokens,
                    Some((ac, as_)),
                    Some((vcac, vcas)),
                    a_tmp,
                    eps,
                    false,
                )?;
                self.ops.barrier(&batch);
                self.ops.residual_gate_add(
                    &batch,
                    ax_buf.as_slice(),
                    a_tmp,
                    ws.mod_pack.subslice(amo.v2a_gate, a_bytes)?,
                    ax_buf.as_slice(),
                    a_tokens,
                    a_dim,
                    false,
                )?;
                self.ops.barrier(&batch);

                // Audio FFN (fuse RMSNorm+AdaLN+FWHT when `audio_ff_in` is ConvRot!)
                let a_ff = blk.audio_ff_in.out_features();
                let a_ff_mid = arena.alloc_elems::<bf16>(a_tokens * a_ff)?;
                if let Some(g) = blk.audio_ff_in.convrot_group_size() {
                    self.ops.rmsnorm_adaln_fwht(
                        &batch,
                        ax_buf.as_slice(),
                        ws.mod_pack.subslice(amo.a_scale_mlp, a_bytes)?,
                        ws.mod_pack.subslice(amo.a_shift_mlp, a_bytes)?,
                        norm_ax,
                        None,
                        a_tokens,
                        a_dim,
                        eps,
                        g,
                        false,
                    )?;
                    self.ops.linear_pre_rotated(
                        &batch,
                        norm_ax,
                        &blk.audio_ff_in,
                        a_ff_mid,
                        a_tokens,
                    )?;
                } else {
                    self.ops.rmsnorm_adaln(
                        &batch,
                        ax_buf.as_slice(),
                        ws.mod_pack.subslice(amo.a_scale_mlp, a_bytes)?,
                        ws.mod_pack.subslice(amo.a_shift_mlp, a_bytes)?,
                        norm_ax,
                        a_tokens,
                        a_dim,
                        eps,
                        false,
                    )?;
                    self.ops.linear(
                        &batch,
                        arena,
                        norm_ax,
                        &blk.audio_ff_in,
                        a_ff_mid,
                        a_tokens,
                    )?;
                }
                self.ops.barrier(&batch);
                if let Some(g) = blk.audio_ff_out.convrot_group_size() {
                    self.ops
                        .gelu_fwht_block(&batch, a_ff_mid, a_ff_mid, a_tokens, a_ff, g)?;
                    self.ops.barrier(&batch);
                    self.ops.linear_pre_rotated(
                        &batch,
                        a_ff_mid,
                        &blk.audio_ff_out,
                        a_tmp,
                        a_tokens,
                    )?;
                } else {
                    self.ops
                        .gelu_approx(&batch, a_ff_mid, a_ff_mid, a_tokens * a_ff)?;
                    self.ops.barrier(&batch);
                    self.ops
                        .linear(&batch, arena, a_ff_mid, &blk.audio_ff_out, a_tmp, a_tokens)?;
                }
                self.ops.barrier(&batch);
                self.ops.residual_gate_add(
                    &batch,
                    ax_buf.as_slice(),
                    a_tmp,
                    ws.mod_pack.subslice(amo.a_gate_mlp, a_bytes)?,
                    ax_buf.as_slice(),
                    a_tokens,
                    a_dim,
                    false,
                )?;
                self.ops.barrier(&batch);
            }

            // --- Video FFN (fuse RMSNorm+AdaLN+FWHT when `ff_in` is ConvRot!) ---
            let v_ff = blk.ff_in.out_features();
            let v_ff_mid = arena.alloc_elems::<bf16>(v_tokens * v_ff)?;
            if let Some(g) = blk.ff_in.convrot_group_size() {
                for &(tok0, ntok, is_cond) in &v_segments {
                    let off = tok0 * v_bytes;
                    let len = ntok * v_bytes;
                    let (sc_off, sh_off) = match (is_cond, cmo) {
                        (true, Some(c)) => (c.v_scale_mlp, c.v_shift_mlp),
                        _ => (mo.v_scale_mlp, mo.v_shift_mlp),
                    };
                    self.ops.rmsnorm_adaln_fwht(
                        &batch,
                        ws.vx.subslice(off, len)?,
                        ws.mod_pack.subslice(sc_off, v_bytes)?,
                        ws.mod_pack.subslice(sh_off, v_bytes)?,
                        norm_vx.subslice(off, len)?,
                        None,
                        ntok,
                        v_dim,
                        eps,
                        g,
                        false,
                    )?;
                }
                self.ops
                    .linear_pre_rotated(&batch, norm_vx, &blk.ff_in, v_ff_mid, v_tokens)?;
            } else {
                for &(tok0, ntok, is_cond) in &v_segments {
                    let off = tok0 * v_bytes;
                    let len = ntok * v_bytes;
                    let (sc_off, sh_off) = match (is_cond, cmo) {
                        (true, Some(c)) => (c.v_scale_mlp, c.v_shift_mlp),
                        _ => (mo.v_scale_mlp, mo.v_shift_mlp),
                    };
                    self.ops.rmsnorm_adaln(
                        &batch,
                        ws.vx.subslice(off, len)?,
                        ws.mod_pack.subslice(sc_off, v_bytes)?,
                        ws.mod_pack.subslice(sh_off, v_bytes)?,
                        norm_vx.subslice(off, len)?,
                        ntok,
                        v_dim,
                        eps,
                        false,
                    )?;
                }
                self.ops
                    .linear(&batch, arena, norm_vx, &blk.ff_in, v_ff_mid, v_tokens)?;
            }
            self.ops.barrier(&batch);
            if let Some(g) = blk.ff_out.convrot_group_size() {
                self.ops
                    .gelu_fwht_block(&batch, v_ff_mid, v_ff_mid, v_tokens, v_ff, g)?;
                self.ops.barrier(&batch);
                self.ops
                    .linear_pre_rotated(&batch, v_ff_mid, &blk.ff_out, v_tmp, v_tokens)?;
            } else {
                self.ops
                    .gelu_approx(&batch, v_ff_mid, v_ff_mid, v_tokens * v_ff)?;
                self.ops.barrier(&batch);
                self.ops
                    .linear(&batch, arena, v_ff_mid, &blk.ff_out, v_tmp, v_tokens)?;
            }
            self.ops.barrier(&batch);
            for &(tok0, ntok, is_cond) in &v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let gate_off = match (is_cond, cmo) {
                    (true, Some(c)) => c.v_gate_mlp,
                    _ => mo.v_gate_mlp,
                };
                self.ops.residual_gate_add(
                    &batch,
                    ws.vx.subslice(off, len)?,
                    v_tmp.subslice(off, len)?,
                    ws.mod_pack.subslice(gate_off, v_bytes)?,
                    ws.vx.subslice(off, len)?,
                    ntok,
                    v_dim,
                    false,
                )?;
            }

            inflight[slot] = Some(batch.commit_async());
        }

        // Wait for patchify and the final two pipelined blocks before final output projection.
        patch_inflight.wait()?;
        for slot in &mut inflight {
            if let Some(prev) = slot.take() {
                prev.wait()?;
            }
        }

        // 4. Final Output Norm (LayerNorm) + AdaLN + `proj_out` -> FP32 velocity.
        {
            let arena = &ws.arenas[0];
            arena.reset();
            let b = self.ctx.begin_unretained_batch()?;
            let norm_v = arena.alloc_elems::<bf16>(v_tokens * v_dim)?;
            for &(tok0, ntok, is_cond) in &v_segments {
                let off = tok0 * v_bytes;
                let len = ntok * v_bytes;
                let (sc_off, sh_off) = if is_cond {
                    (cond_v_out_scale_off, cond_v_out_shift_off)
                } else {
                    (v_out_scale_off, v_out_shift_off)
                };
                self.ops.layernorm_adaln(
                    &b,
                    ws.vx.subslice(off, len)?,
                    ws.mod_pack.subslice(sc_off, v_bytes)?,
                    ws.mod_pack.subslice(sh_off, v_bytes)?,
                    norm_v.subslice(off, len)?,
                    ntok,
                    v_dim,
                    eps,
                )?;
            }
            self.ops.barrier(&b);
            self.ops.linear(
                &b,
                arena,
                norm_v,
                &self.proj_out,
                ws.v_vel_bf16.as_slice(),
                v_tokens,
            )?;

            if run_audio
                && let (Some(ax_buf), Some(a_vel_buf)) = (ws.ax.as_ref(), ws.a_vel_bf16.as_ref())
            {
                let norm_a = arena.alloc_elems::<bf16>(a_tokens * a_dim)?;
                self.ops.layernorm_adaln(
                    &b,
                    ax_buf.as_slice(),
                    ws.mod_pack.subslice(a_out_scale_off, a_bytes)?,
                    ws.mod_pack.subslice(a_out_shift_off, a_bytes)?,
                    norm_a,
                    a_tokens,
                    a_dim,
                    eps,
                )?;
                self.ops.barrier(&b);
                self.ops.linear(
                    &b,
                    arena,
                    norm_a,
                    &self.audio_proj_out,
                    a_vel_buf.as_slice(),
                    a_tokens,
                )?;
            }
            b.commit_and_wait()?;
        }

        let video_velocity: Vec<f32> = ws
            .v_vel_bf16
            .read_vec::<bf16>(0, v_tokens * self.config.out_channels)?
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let audio_velocity = if run_audio {
            match ws.a_vel_bf16.as_ref() {
                Some(buf) => Some(
                    buf.read_vec::<bf16>(0, a_tokens * self.config.audio_out_channels)?
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect(),
                ),
                None => None,
            }
        } else {
            None
        };

        Ok(DitOutput {
            video_velocity,
            audio_velocity,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::cast_precision_loss)]
mod tests {
    use std::{collections::BTreeMap, fs};

    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn synthetic_dual_stream_dit_and_connectors_run_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini_dit.safetensors");

        let v_heads = 2usize;
        let v_hd = 64usize; // v_dim = 128
        let v_dim = v_heads * v_hd;
        let a_heads = 2usize;
        let a_hd = 32usize; // a_dim = 64
        let a_dim = a_heads * a_hd;
        let in_ch = 16usize;
        let num_regs = 4usize;

        let cfg = serde_json::json!({
            "transformer": {
                "num_attention_heads": v_heads,
                "attention_head_dim": v_hd,
                "in_channels": in_ch,
                "out_channels": in_ch,
                "num_layers": 1,
                "cross_attention_dim": v_dim,
                "norm_eps": 1e-6,
                "positional_embedding_theta": 10000.0,
                "positional_embedding_max_pos": [20.0, 2048.0, 2048.0],
                "timestep_scale_multiplier": 1000.0,
                "av_ca_timestep_scale_multiplier": 1000.0,
                "audio_num_attention_heads": a_heads,
                "audio_attention_head_dim": a_hd,
                "audio_out_channels": in_ch,
                "audio_cross_attention_dim": a_dim,
                "audio_positional_embedding_max_pos": [20.0],
                "apply_gated_attention": true,
                "cross_attention_adaln": true,
                "connector_num_layers": 1,
                "connector_num_attention_heads": v_heads,
                "connector_attention_head_dim": v_hd,
                "audio_connector_num_attention_heads": a_heads,
                "audio_connector_attention_head_dim": a_hd,
                "connector_num_learnable_registers": num_regs,
                "connector_positional_embedding_max_pos": [4096.0],
                "connector_norm_output": true,
                "connector_apply_gated_attention": true
            }
        });

        struct Writer {
            payload: Vec<u8>,
            header: BTreeMap<String, serde_json::Value>,
        }
        impl Writer {
            fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
                let start = self.payload.len();
                self.payload.extend_from_slice(&bytes);
                let end = self.payload.len();
                self.header.insert(
                    name.to_owned(),
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
                );
            }
            fn add_bf16_linear(&mut self, prefix: &str, out_f: usize, in_f: usize) {
                self.add(
                    &format!("{prefix}.weight"),
                    "BF16",
                    vec![out_f, in_f],
                    bf16_bytes(&vec![0.01; out_f * in_f]),
                );
                self.add(
                    &format!("{prefix}.bias"),
                    "BF16",
                    vec![out_f],
                    bf16_bytes(&vec![0.0; out_f]),
                );
            }
            fn add_convrot_linear(&mut self, prefix: &str, out_f: usize, in_f: usize, g: usize) {
                let w: Vec<u8> = (0..out_f * in_f)
                    .map(|i| (((i * 7 + 3) % 13) as i8 - 6) as u8)
                    .collect();
                let s = f32_bytes(&vec![0.005; out_f]);
                let cq = format!(
                    r#"{{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":{g}}}"#
                )
                .into_bytes();
                self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w);
                self.add(&format!("{prefix}.weight_scale"), "F32", vec![out_f, 1], s);
                self.add(&format!("{prefix}.comfy_quant"), "U8", vec![cq.len()], cq);
                self.add(
                    &format!("{prefix}.bias"),
                    "BF16",
                    vec![out_f],
                    bf16_bytes(&vec![0.0; out_f]),
                );
            }
            fn add_adaln(&mut self, prefix: &str, dim: usize, mult: usize) {
                self.add_bf16_linear(&format!("{prefix}.emb.timestep_embedder.linear_1"), dim, 64);
                self.add_bf16_linear(
                    &format!("{prefix}.emb.timestep_embedder.linear_2"),
                    dim,
                    dim,
                );
                self.add_bf16_linear(&format!("{prefix}.linear"), dim * mult, dim);
            }
            #[allow(clippy::too_many_arguments)]
            fn add_attn(
                &mut self,
                prefix: &str,
                q_in: usize,
                kv_in: usize,
                inner: usize,
                out_dim: usize,
                heads: usize,
                g: usize,
            ) {
                self.add_convrot_linear(&format!("{prefix}.to_q"), inner, q_in, g);
                self.add_convrot_linear(&format!("{prefix}.to_k"), inner, kv_in, g);
                self.add_convrot_linear(&format!("{prefix}.to_v"), inner, kv_in, g);
                self.add_convrot_linear(&format!("{prefix}.to_out.0"), out_dim, inner, g);
                self.add(
                    &format!("{prefix}.q_norm.weight"),
                    "BF16",
                    vec![inner],
                    bf16_bytes(&vec![1.0; inner]),
                );
                self.add(
                    &format!("{prefix}.k_norm.weight"),
                    "BF16",
                    vec![inner],
                    bf16_bytes(&vec![1.0; inner]),
                );
                self.add_bf16_linear(&format!("{prefix}.to_gate_logits"), heads, q_in);
            }
        }

        let mut w = Writer {
            payload: Vec::new(),
            header: BTreeMap::new(),
        };
        w.header.insert(
            "__metadata__".to_owned(),
            serde_json::json!({"config": cfg.to_string()}),
        );
        let p = "model.diffusion_model.";

        // Connectors
        w.add(
            &format!("{p}video_embeddings_connector.learnable_registers"),
            "BF16",
            vec![num_regs, v_dim],
            bf16_bytes(&vec![0.1; num_regs * v_dim]),
        );
        w.add_attn(
            &format!("{p}video_embeddings_connector.transformer_1d_blocks.0.attn1"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            64,
        );
        w.add_convrot_linear(
            &format!("{p}video_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj"),
            v_dim * 2,
            v_dim,
            64,
        );
        w.add_convrot_linear(
            &format!("{p}video_embeddings_connector.transformer_1d_blocks.0.ff.net.2"),
            v_dim,
            v_dim * 2,
            64,
        );

        w.add(
            &format!("{p}audio_embeddings_connector.learnable_registers"),
            "BF16",
            vec![num_regs, a_dim],
            bf16_bytes(&vec![0.1; num_regs * a_dim]),
        );
        w.add_attn(
            &format!("{p}audio_embeddings_connector.transformer_1d_blocks.0.attn1"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            64,
        );
        w.add_convrot_linear(
            &format!("{p}audio_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj"),
            a_dim * 2,
            a_dim,
            64,
        );
        w.add_convrot_linear(
            &format!("{p}audio_embeddings_connector.transformer_1d_blocks.0.ff.net.2"),
            a_dim,
            a_dim * 2,
            64,
        );

        // Top-level proj & AdaLN
        w.add_bf16_linear(&format!("{p}patchify_proj"), v_dim, in_ch);
        w.add_bf16_linear(&format!("{p}audio_patchify_proj"), a_dim, in_ch);
        w.add_bf16_linear(&format!("{p}proj_out"), in_ch, v_dim);
        w.add_bf16_linear(&format!("{p}audio_proj_out"), in_ch, a_dim);
        w.add(
            &format!("{p}scale_shift_table"),
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.0; 2 * v_dim]),
        );
        w.add(
            &format!("{p}audio_scale_shift_table"),
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.0; 2 * a_dim]),
        );

        w.add_adaln(&format!("{p}adaln_single"), v_dim, 9);
        w.add_adaln(&format!("{p}audio_adaln_single"), a_dim, 9);
        w.add_adaln(&format!("{p}prompt_adaln_single"), v_dim, 2);
        w.add_adaln(&format!("{p}audio_prompt_adaln_single"), a_dim, 2);
        w.add_adaln(
            &format!("{p}av_ca_video_scale_shift_adaln_single"),
            v_dim,
            4,
        );
        w.add_adaln(
            &format!("{p}av_ca_audio_scale_shift_adaln_single"),
            a_dim,
            4,
        );
        w.add_adaln(&format!("{p}av_ca_a2v_gate_adaln_single"), v_dim, 1);
        w.add_adaln(&format!("{p}av_ca_v2a_gate_adaln_single"), a_dim, 1);

        // Block 0
        let b0 = format!("{p}transformer_blocks.0");
        w.add_attn(
            &format!("{b0}.attn1"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            64,
        );
        w.add_attn(
            &format!("{b0}.attn2"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            64,
        );
        w.add_convrot_linear(&format!("{b0}.ff.net.0.proj"), v_dim * 2, v_dim, 64);
        w.add_convrot_linear(&format!("{b0}.ff.net.2"), v_dim, v_dim * 2, 64);
        w.add(
            &format!("{b0}.scale_shift_table"),
            "F32",
            vec![9, v_dim],
            f32_bytes(&vec![0.0; 9 * v_dim]),
        );
        w.add(
            &format!("{b0}.prompt_scale_shift_table"),
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.0; 2 * v_dim]),
        );

        w.add_attn(
            &format!("{b0}.audio_attn1"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            64,
        );
        w.add_attn(
            &format!("{b0}.audio_attn2"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            64,
        );
        w.add_convrot_linear(&format!("{b0}.audio_ff.net.0.proj"), a_dim * 2, a_dim, 64);
        w.add_convrot_linear(&format!("{b0}.audio_ff.net.2"), a_dim, a_dim * 2, 64);
        w.add(
            &format!("{b0}.audio_scale_shift_table"),
            "F32",
            vec![9, a_dim],
            f32_bytes(&vec![0.0; 9 * a_dim]),
        );
        w.add(
            &format!("{b0}.audio_prompt_scale_shift_table"),
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.0; 2 * a_dim]),
        );

        w.add_attn(
            &format!("{b0}.audio_to_video_attn"),
            v_dim,
            a_dim,
            a_dim,
            v_dim,
            a_heads,
            64,
        );
        w.add_attn(
            &format!("{b0}.video_to_audio_attn"),
            a_dim,
            v_dim,
            a_dim,
            a_dim,
            a_heads,
            64,
        );
        w.add(
            &format!("{b0}.scale_shift_table_a2v_ca_video"),
            "F32",
            vec![5, v_dim],
            f32_bytes(&vec![0.0; 5 * v_dim]),
        );
        w.add(
            &format!("{b0}.scale_shift_table_a2v_ca_audio"),
            "F32",
            vec![5, a_dim],
            f32_bytes(&vec![0.0; 5 * a_dim]),
        );

        let hdr_json = serde_json::to_vec(&w.header).unwrap();
        let mut file = Vec::with_capacity(8 + hdr_json.len() + w.payload.len());
        file.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        file.extend_from_slice(&hdr_json);
        file.extend_from_slice(&w.payload);
        #[allow(clippy::disallowed_methods)]
        fs::write(&path, file).unwrap();

        let ctx = Arc::new(MetalContext::new().unwrap());
        let ops = Arc::new(MetalOps::new(ctx.clone()).unwrap());
        let dit = LtxDitModel::load(ctx, ops, &path).unwrap();

        let text_len = 8usize;
        let mask = [0u32, 0, 1, 1, 1, 1, 1, 1];
        let v_feat = vec![bf16::from_f32(0.2); text_len * v_dim];
        let a_feat = vec![bf16::from_f32(-0.15); text_len * a_dim];
        let (v_ctx, a_ctx) = dit.prepare_text_contexts(&v_feat, &a_feat, &mask).unwrap();

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: in_ch,
            frames: 2,
            height: 2,
            width: 4,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 6,
            mel_bins: 8,
        };
        let v_lat = vec![0.1_f32; v_shape.num_tokens() * in_ch];
        let a_lat = vec![-0.1_f32; a_shape.num_tokens() * in_ch];

        let out = dit
            .forward_step(
                &v_lat,
                v_shape,
                Some(&a_lat),
                Some(a_shape),
                &v_ctx,
                Some(&a_ctx),
                text_len,
                0.909_375,
                24.0,
            )
            .unwrap();
        assert_eq!(out.video_velocity.len(), v_shape.num_tokens() * in_ch);
        assert!(out.video_velocity.iter().all(|v| v.is_finite()));
        let a_vel = out.audio_velocity.unwrap();
        assert_eq!(a_vel.len(), a_shape.num_tokens() * in_ch);
        assert!(a_vel.iter().all(|v| v.is_finite()));
    }
}
