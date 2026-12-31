use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, Placement, Qwen4Kernels, SafetensorsRepo, VisionAttnParams,
    VisionGemmEpilogue, VisionGemmParams, VisionNormParams, VisionPosInterpParams,
    VisionRope2dParams,
};

use super::{
    MAX_CACHED_SCRATCH_PATCHES, Qwen4VisionTower, VisionBlock, VisionMerger, VisionScratch,
    detect_vision_prefix, load_bf16_buf, normalize_patch_embed_weight, read_tensor_as_bf16_vec,
};
use crate::engine::{
    config::VisionConfig,
    error::{EngineError, Result},
    mrope::compute_vision_grid_metadata,
    vision_preprocess::PreparedQwen4Image,
};

impl<B: Backend> Qwen4VisionTower<B> {
    /// Loads `vision_tower.*` / `model.visual.*` from an already-opened [`SafetensorsRepo`].
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if weights are missing, malformed, or GPU allocation fails.
    #[allow(clippy::cast_precision_loss)]
    pub fn load(ctx: &B, repo: &SafetensorsRepo, vcfg: &VisionConfig) -> Result<Self> {
        let pfx = detect_vision_prefix(repo).ok_or_else(|| {
            EngineError::InvalidConfig(
                "missing vision_tower.patch_embed.proj.weight in checkpoint".to_owned(),
            )
        })?;
        let mut memory_bytes = 0_usize;

        let (pe_shape, pe_raw) =
            read_tensor_as_bf16_vec(repo, &format!("{pfx}.patch_embed.proj.weight"))?;
        let pe_norm = normalize_patch_embed_weight(&pe_shape, &pe_raw, vcfg)?;
        let patch_embed_w = ctx.buffer_from_slice(&pe_norm)?;
        memory_bytes += patch_embed_w.len_bytes();
        let patch_embed_b = load_bf16_buf(
            ctx,
            repo,
            &format!("{pfx}.patch_embed.proj.bias"),
            &mut memory_bytes,
        )?;
        let pos_embed = load_bf16_buf(
            ctx,
            repo,
            &format!("{pfx}.pos_embed.weight"),
            &mut memory_bytes,
        )?;

        let spatial_dim = (vcfg.head_dim() / 2) as usize;
        let theta = vcfg.rope_theta();
        let inv_freq_host: Vec<f32> = (0..spatial_dim / 2)
            .map(|i| 1.0_f32 / theta.powf((2 * i) as f32 / (spatial_dim as f32)))
            .collect();
        let inv_freq = ctx.buffer_from_slice(&inv_freq_host)?;
        memory_bytes += inv_freq.len_bytes();

        let mut blocks = Vec::with_capacity(vcfg.depth);
        for l in 0..vcfg.depth {
            let bp = format!("{pfx}.blocks.{l}");
            blocks.push(VisionBlock {
                norm1_w: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.norm1.weight"),
                    &mut memory_bytes,
                )?,
                norm1_b: load_bf16_buf(ctx, repo, &format!("{bp}.norm1.bias"), &mut memory_bytes)?,
                norm2_w: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.norm2.weight"),
                    &mut memory_bytes,
                )?,
                norm2_b: load_bf16_buf(ctx, repo, &format!("{bp}.norm2.bias"), &mut memory_bytes)?,
                qkv_w: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.attn.qkv.weight"),
                    &mut memory_bytes,
                )?,
                qkv_b: load_bf16_buf(ctx, repo, &format!("{bp}.attn.qkv.bias"), &mut memory_bytes)?,
                proj_w: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.attn.proj.weight"),
                    &mut memory_bytes,
                )?,
                proj_b: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.attn.proj.bias"),
                    &mut memory_bytes,
                )?,
                fc1_w: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.mlp.linear_fc1.weight"),
                    &mut memory_bytes,
                )?,
                fc1_b: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.mlp.linear_fc1.bias"),
                    &mut memory_bytes,
                )?,
                fc2_w: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.mlp.linear_fc2.weight"),
                    &mut memory_bytes,
                )?,
                fc2_b: load_bf16_buf(
                    ctx,
                    repo,
                    &format!("{bp}.mlp.linear_fc2.bias"),
                    &mut memory_bytes,
                )?,
            });
        }

        let mp = format!("{pfx}.merger");
        let merger = VisionMerger {
            norm_w: load_bf16_buf(ctx, repo, &format!("{mp}.norm.weight"), &mut memory_bytes)?,
            norm_b: load_bf16_buf(ctx, repo, &format!("{mp}.norm.bias"), &mut memory_bytes)?,
            fc1_w: load_bf16_buf(
                ctx,
                repo,
                &format!("{mp}.linear_fc1.weight"),
                &mut memory_bytes,
            )?,
            fc1_b: load_bf16_buf(
                ctx,
                repo,
                &format!("{mp}.linear_fc1.bias"),
                &mut memory_bytes,
            )?,
            fc2_w: load_bf16_buf(
                ctx,
                repo,
                &format!("{mp}.linear_fc2.weight"),
                &mut memory_bytes,
            )?,
            fc2_b: load_bf16_buf(
                ctx,
                repo,
                &format!("{mp}.linear_fc2.bias"),
                &mut memory_bytes,
            )?,
        };

        Ok(Self {
            config: vcfg.clone(),
            patch_embed_w,
            patch_embed_b,
            pos_embed,
            inv_freq,
            blocks,
            merger,
            memory_bytes,
            cached_scratch: Mutex::new(None),
        })
    }

    /// Total GPU memory occupied by vision tower weights in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Returns the loaded [`VisionConfig`].
    #[must_use]
    pub const fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Encodes a batch of one or more preprocessed images into a contiguous GPU BF16 buffer
    /// `[sum(num_vision_tokens), out_hidden_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if `images` is empty, dimensions are invalid, or GPU execution
    /// fails.
    pub fn encode_images(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        images: &[PreparedQwen4Image],
    ) -> Result<B::Buffer> {
        self.encode_images_with_quantum(ctx, pipes, images, self.blocks.len(), || {})
    }

    /// Encodes a packed batch of images, optionally splitting the 27 ViT layers into cooperative
    /// command batches of `layers_per_quantum` layers and invoking `on_quantum` between commits so
    /// concurrent decode sessions are not starved (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates validation and GPU backend errors.
    pub fn encode_images_with_quantum<F: FnMut()>(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        on_quantum: F,
    ) -> Result<B::Buffer> {
        let Some(buf) = self.encode_images_with_quantum_cancellable(
            ctx,
            pipes,
            images,
            layers_per_quantum,
            None,
            on_quantum,
        )?
        else {
            return Err(EngineError::InvalidInput(
                "vision encoding cancelled unexpectedly".to_owned(),
            ));
        };
        Ok(buf)
    }

    /// Cancellable variant of [`Self::encode_images_with_quantum`] checking `cancel` before start
    /// and between layer quanta, returning `Ok(None)` immediately on cancellation.
    ///
    /// # Errors
    ///
    /// Propagates validation and GPU backend errors.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn encode_images_with_quantum_cancellable<F: FnMut()>(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        cancel: Option<&AtomicBool>,
        mut on_quantum: F,
    ) -> Result<Option<B::Buffer>> {
        if images.is_empty() {
            return Err(EngineError::InvalidInput(
                "encode_images requires at least one image".to_owned(),
            ));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None);
        }

        let grids_thw: Vec<[u32; 3]> = images
            .iter()
            .map(|im| [im.grid_t, im.grid_h, im.grid_w])
            .collect();
        let meta = compute_vision_grid_metadata(
            &grids_thw,
            self.config.num_grid_per_side(),
            self.config.spatial_merge_size,
        )?;
        let total_patches = meta.total_patches;
        let total_merged = meta.total_merged_tokens;

        let patch_dim = (self.config.in_channels
            * self.config.temporal_patch_size
            * self.config.patch_size
            * self.config.patch_size) as usize;
        let patches_buf = if images.len() == 1 {
            // Single-image fast path: zero-copy upload straight from `PreparedQwen4Image`.
            ctx.buffer_from_slice(&images[0].patches_bf16)?
        } else {
            let mut packed_patches = Vec::with_capacity(total_patches * patch_dim);
            for im in images {
                packed_patches.extend_from_slice(&im.patches_bf16);
            }
            ctx.buffer_from_slice(&packed_patches)?
        };
        let idx_buf = ctx.buffer_from_slice(&meta.interp_indices)?;
        let w_buf = ctx.buffer_from_slice(&meta.interp_weights)?;
        let pos_hw_buf = ctx.buffer_from_slice(&meta.pos_hw)?;
        let cu_buf = ctx.buffer_from_slice(&meta.cu_seqlens)?;

        // Reuse cached GPU scratch up to `MAX_CACHED_SCRATCH_PATCHES` to eliminate per-request
        // Metal buffer allocation/deallocation churn; fall back to transient scratch on huge
        // multi-image bursts.
        let mut pooled_scratch = if total_patches <= MAX_CACHED_SCRATCH_PATCHES {
            self.cached_scratch
                .lock()
                .ok()
                .and_then(|mut g| g.take())
                .filter(|s| s.capacity_patches >= total_patches)
        } else {
            None
        };
        let scratch = match pooled_scratch.take() {
            Some(s) => s,
            None => VisionScratch::allocate(ctx, &self.config, total_patches)?,
        };
        let out_dim = self.config.out_hidden_size as usize;
        let out_buf = ctx.alloc_buffer(total_merged * out_dim * 2, Placement::Host)?;

        let n_u32 = u32::try_from(total_patches)
            .map_err(|_| EngineError::InvalidInput("total_patches exceeds u32".to_owned()))?;
        let d = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let num_heads = self.config.num_heads;
        let head_dim = self.config.head_dim();
        let num_imgs = u32::try_from(meta.cu_seqlens.len().saturating_sub(1))
            .map_err(|_| EngineError::InvalidInput("num_imgs exceeds u32".to_owned()))?;
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let quantum = layers_per_quantum.max(1);

        // Stage 1: Patch Embed + 4-tap Bilinear PosEmbed Add -> `scratch.hidden_a`.
        let mut batch = ctx.begin_batch()?;
        pipes.vision_bf16_gemm_bias(
            &mut batch,
            patches_buf.view(),
            self.patch_embed_w.view(),
            self.patch_embed_b.view(),
            scratch.dummy_res.view(),
            scratch.hidden_a.view(),
            VisionGemmParams {
                m: n_u32,
                n: d,
                k: patch_dim as u32,
                epilogue: VisionGemmEpilogue::None as u32,
            },
        )?;
        batch.barrier()?;
        pipes.vision_pos_interp_add(
            &mut batch,
            scratch.hidden_a.view(),
            self.pos_embed.view(),
            idx_buf.view(),
            w_buf.view(),
            VisionPosInterpParams {
                n: n_u32,
                d,
                table_len: self.config.num_position_embeddings as u32,
                _pad0: 0,
            },
        )?;
        batch.barrier()?;

        // Stage 2: 27 ViT Blocks (`hidden_a` -> `hidden_b` after attn -> `hidden_a` after MLP).
        for (l_idx, blk) in self.blocks.iter().enumerate() {
            let h_in = &scratch.hidden_a;
            let h_mid = &scratch.hidden_b;

            // 2a. norm1 -> QKV -> 2D Axial RoPE -> Packed Bidir FlashAttn -> proj + residual
            pipes.vision_layernorm(
                &mut batch,
                h_in.view(),
                blk.norm1_w.view(),
                blk.norm1_b.view(),
                scratch.norm.view(),
                VisionNormParams {
                    n: n_u32,
                    d,
                    eps: 1e-6,
                    _pad0: 0,
                },
            )?;
            batch.barrier()?;
            pipes.vision_bf16_gemm_bias(
                &mut batch,
                scratch.norm.view(),
                blk.qkv_w.view(),
                blk.qkv_b.view(),
                scratch.dummy_res.view(),
                scratch.qkv.view(),
                VisionGemmParams {
                    m: n_u32,
                    n: 3 * d,
                    k: d,
                    epilogue: VisionGemmEpilogue::None as u32,
                },
            )?;
            batch.barrier()?;
            pipes.vision_qkv_rope2d_split(
                &mut batch,
                scratch.qkv.view(),
                pos_hw_buf.view(),
                self.inv_freq.view(),
                scratch.q.view(),
                scratch.k.view(),
                scratch.v.view(),
                VisionRope2dParams {
                    n: n_u32,
                    num_heads,
                    head_dim,
                    _pad0: 0,
                },
            )?;
            batch.barrier()?;
            pipes.vision_bidir_flash_attn(
                &mut batch,
                scratch.q.view(),
                scratch.k.view(),
                scratch.v.view(),
                cu_buf.view(),
                scratch.attn_out.view(),
                VisionAttnParams {
                    n: n_u32,
                    num_imgs,
                    num_heads,
                    head_dim,
                    scale: attn_scale,
                    _pad0: 0,
                },
            )?;
            batch.barrier()?;
            pipes.vision_bf16_gemm_bias(
                &mut batch,
                scratch.attn_out.view(),
                blk.proj_w.view(),
                blk.proj_b.view(),
                h_in.view(),
                h_mid.view(),
                VisionGemmParams {
                    m: n_u32,
                    n: d,
                    k: d,
                    epilogue: VisionGemmEpilogue::ResidualAdd as u32,
                },
            )?;
            batch.barrier()?;

            // 2b. norm2 -> fc1 + gelu_tanh -> fc2 + residual -> back into `h_in`
            pipes.vision_layernorm(
                &mut batch,
                h_mid.view(),
                blk.norm2_w.view(),
                blk.norm2_b.view(),
                scratch.norm.view(),
                VisionNormParams {
                    n: n_u32,
                    d,
                    eps: 1e-6,
                    _pad0: 0,
                },
            )?;
            batch.barrier()?;
            pipes.vision_bf16_gemm_bias(
                &mut batch,
                scratch.norm.view(),
                blk.fc1_w.view(),
                blk.fc1_b.view(),
                scratch.dummy_res.view(),
                scratch.mlp_inter.view(),
                VisionGemmParams {
                    m: n_u32,
                    n: inter,
                    k: d,
                    epilogue: VisionGemmEpilogue::GeluTanh as u32,
                },
            )?;
            batch.barrier()?;
            pipes.vision_bf16_gemm_bias(
                &mut batch,
                scratch.mlp_inter.view(),
                blk.fc2_w.view(),
                blk.fc2_b.view(),
                h_mid.view(),
                h_in.view(),
                VisionGemmParams {
                    m: n_u32,
                    n: d,
                    k: inter,
                    epilogue: VisionGemmEpilogue::ResidualAdd as u32,
                },
            )?;
            batch.barrier()?;

            // Cooperative yield and cancellation check between layer quanta when requested.
            let is_last = l_idx + 1 == self.blocks.len();
            if !is_last && (l_idx + 1).is_multiple_of(quantum) {
                batch.commit_and_wait()?;
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    if scratch.capacity_patches <= MAX_CACHED_SCRATCH_PATCHES
                        && let Ok(mut guard) = self.cached_scratch.lock()
                    {
                        *guard = Some(scratch);
                    }
                    return Ok(None);
                }
                on_quantum();
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    if scratch.capacity_patches <= MAX_CACHED_SCRATCH_PATCHES
                        && let Ok(mut guard) = self.cached_scratch.lock()
                    {
                        *guard = Some(scratch);
                    }
                    return Ok(None);
                }
                batch = ctx.begin_batch()?;
            }
        }

        // Stage 3: Spatial Merger (`use_postshuffle_norm = false`):
        // LayerNorm on `[total_patches, 1152]` -> zero-copy view as `[total_merged, 4608]`
        // -> fc1 + exact erf GELU -> fc2 (`[total_merged, 2048]`).
        let final_h = &scratch.hidden_a;
        pipes.vision_layernorm(
            &mut batch,
            final_h.view(),
            self.merger.norm_w.view(),
            self.merger.norm_b.view(),
            scratch.norm.view(),
            VisionNormParams {
                n: n_u32,
                d,
                eps: 1e-6,
                _pad0: 0,
            },
        )?;
        batch.barrier()?;

        let merged_u32 = u32::try_from(total_merged)
            .map_err(|_| EngineError::InvalidInput("total_merged exceeds u32".to_owned()))?;
        let merger_d = self.config.merger_hidden_size();
        pipes.vision_bf16_gemm_bias(
            &mut batch,
            scratch.norm.view(),
            self.merger.fc1_w.view(),
            self.merger.fc1_b.view(),
            scratch.dummy_res.view(),
            scratch.merger_fc1.view(),
            VisionGemmParams {
                m: merged_u32,
                n: merger_d,
                k: merger_d,
                epilogue: VisionGemmEpilogue::GeluErf as u32,
            },
        )?;
        batch.barrier()?;
        pipes.vision_bf16_gemm_bias(
            &mut batch,
            scratch.merger_fc1.view(),
            self.merger.fc2_w.view(),
            self.merger.fc2_b.view(),
            scratch.dummy_res.view(),
            out_buf.view(),
            VisionGemmParams {
                m: merged_u32,
                n: self.config.out_hidden_size,
                k: merger_d,
                epilogue: VisionGemmEpilogue::None as u32,
            },
        )?;
        batch.commit_and_wait()?;
        if scratch.capacity_patches <= MAX_CACHED_SCRATCH_PATCHES
            && let Ok(mut guard) = self.cached_scratch.lock()
        {
            *guard = Some(scratch);
        }
        Ok(Some(out_buf))
    }
}
