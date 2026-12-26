//! Native GPU Qwen4 Vision Tower (`vision_tower` + 2×2 Spatial Merger), on-demand lazy loader,
//! transient scratch management, and multimodal prefill chunk descriptors (`clade:DES-508`).
//!
//! Matches HuggingFace `transformers` `Qwen4MoeVisionModel` bit-for-bit across Apple Metal and
//! NVIDIA CUDA:
//! - Automatic MLX (`[O, T, Ph, Pw, C]`) / HF PyTorch (`[O, C, T, Ph, Pw]`) `patch_embed.proj`
//!   weight layout normalization at load time.
//! - 4-tap bilinear (`align_corners=True`) `pos_embed` resampling over the 48×48 learned grid.
//! - 27 full-attention ViT blocks with 2D Axial RoPE (`head_dim=72`, `theta=10000`), packed
//!   `cu_seqlens` Bidirectional FlashAttention-2, `gelu_pytorch_tanh` MLP, and fused bias/residual
//!   epilogues.
//! - Pre-shuffle `LayerNorm(1152)` -> 2×2 spatial merge (`4608`) -> `linear_fc1` -> exact `erf`
//!   GELU -> `linear_fc2` (`2048`).
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use half::{bf16, f16};
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, Placement, Qwen4Kernels, SafetensorsRepo, VisionAttnParams,
    VisionGemmEpilogue, VisionGemmParams, VisionNormParams, VisionPosInterpParams,
    VisionRope2dParams,
};

use crate::{
    core::{ImageSpanMeta, SamplingParams, VisionLoadPolicy},
    engine::{
        cache::{ModelCache, Scratch},
        config::VisionConfig,
        error::{EngineError, Result},
        model::{GenReport, Qwen4Model},
        mrope::{MropePositions, compute_mrope_positions, compute_vision_grid_metadata},
        mtp::{GrammarDriver, MaskAction, SamplingConfig},
        session::{StreamSession, StreamStepOutcome},
        vision_preprocess::PreparedQwen4Image,
    },
};

/// Upper bound of patch rows kept in the reusable per-tower [`VisionScratch`] (`4096` patches =
/// `1024x1024` / `1024` merged visual tokens, ~120 MiB). Larger multi-image bursts use transient
/// scratch and free immediately after encoding so idle VRAM never bloats.
const MAX_CACHED_SCRATCH_PATCHES: usize = 4096;

/// GPU activation scratch for one packed ViT forward pass (`clade:DES-508`).
struct VisionScratch<B: Backend> {
    capacity_patches: usize,
    hidden_a: B::Buffer,
    hidden_b: B::Buffer,
    norm: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    mlp_inter: B::Buffer,
    merger_fc1: B::Buffer,
    dummy_res: B::Buffer,
}

impl<B: Backend> VisionScratch<B> {
    fn allocate(ctx: &B, cfg: &VisionConfig, total_patches: usize) -> Result<Self> {
        let d = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let merger_d = cfg.merger_hidden_size() as usize;
        let merge_sq = (cfg.spatial_merge_size as usize) * (cfg.spatial_merge_size as usize);
        let merged_n = total_patches.div_ceil(merge_sq).max(1);

        Ok(Self {
            capacity_patches: total_patches,
            hidden_a: ctx.alloc_buffer(total_patches * d * 2, Placement::DeviceUntracked)?,
            hidden_b: ctx.alloc_buffer(total_patches * d * 2, Placement::DeviceUntracked)?,
            norm: ctx.alloc_buffer(total_patches * d * 2, Placement::DeviceUntracked)?,
            qkv: ctx.alloc_buffer(total_patches * 3 * d * 2, Placement::DeviceUntracked)?,
            q: ctx.alloc_buffer(total_patches * d * 2, Placement::DeviceUntracked)?,
            k: ctx.alloc_buffer(total_patches * d * 2, Placement::DeviceUntracked)?,
            v: ctx.alloc_buffer(total_patches * d * 2, Placement::DeviceUntracked)?,
            attn_out: ctx.alloc_buffer(total_patches * d * 2, Placement::DeviceUntracked)?,
            mlp_inter: ctx.alloc_buffer(total_patches * inter * 2, Placement::DeviceUntracked)?,
            merger_fc1: ctx.alloc_buffer(merged_n * merger_d * 2, Placement::DeviceUntracked)?,
            dummy_res: ctx.alloc_zeroed_buffer(16, Placement::DeviceUntracked)?,
        })
    }
}

struct VisionBlock<B: Backend> {
    norm1_w: B::Buffer,
    norm1_b: B::Buffer,
    norm2_w: B::Buffer,
    norm2_b: B::Buffer,
    qkv_w: B::Buffer,
    qkv_b: B::Buffer,
    proj_w: B::Buffer,
    proj_b: B::Buffer,
    fc1_w: B::Buffer,
    fc1_b: B::Buffer,
    fc2_w: B::Buffer,
    fc2_b: B::Buffer,
}

struct VisionMerger<B: Backend> {
    norm_w: B::Buffer,
    norm_b: B::Buffer,
    fc1_w: B::Buffer,
    fc1_b: B::Buffer,
    fc2_w: B::Buffer,
    fc2_b: B::Buffer,
}

/// Resident GPU Qwen4 Vision Tower (`vision_tower` + `merger`, `clade:DES-508`).
pub struct Qwen4VisionTower<B: Backend> {
    config: VisionConfig,
    /// Normalized patch embedding linear weight `[hidden_size, C * T * Ph * Pw]` (BF16).
    patch_embed_w: B::Buffer,
    patch_embed_b: B::Buffer,
    /// Learned 2D position embedding table `[num_position_embeddings, hidden_size]` (BF16).
    pos_embed: B::Buffer,
    /// Precomputed 2D axial RoPE inverse frequencies `[head_dim / 4]` (`f32`).
    inv_freq: B::Buffer,
    blocks: Vec<VisionBlock<B>>,
    merger: VisionMerger<B>,
    memory_bytes: usize,
    cached_scratch: Mutex<Option<VisionScratch<B>>>,
}

impl<B: Backend> std::fmt::Debug for Qwen4VisionTower<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4VisionTower")
            .field("depth", &self.blocks.len())
            .field("hidden_size", &self.config.hidden_size)
            .field("out_hidden_size", &self.config.out_hidden_size)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

/// Detects the vision tensor prefix inside a safetensors checkpoint (`vision_tower`,
/// `model.visual`, or `visual`), returning `None` for text-only checkpoints.
#[must_use]
pub fn detect_vision_prefix(repo: &SafetensorsRepo) -> Option<&'static str> {
    for pfx in ["vision_tower", "model.visual", "visual"] {
        if repo
            .meta(&format!("{pfx}.patch_embed.proj.weight"))
            .is_some()
        {
            return Some(pfx);
        }
    }
    None
}

fn read_tensor_as_bf16_vec(repo: &SafetensorsRepo, name: &str) -> Result<(Vec<usize>, Vec<bf16>)> {
    let (meta, raw) = repo.read_vec(name)?;
    let shape = meta.shape.clone();
    let dtype = meta.dtype_str();
    let vals: Vec<bf16> = match dtype {
        "BF16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect(),
        "F16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(f16::from_le_bytes(b).to_f32()))
            .collect(),
        "F32" => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(f32::from_le_bytes(b)))
            .collect(),
        other => {
            return Err(EngineError::InvalidConfig(format!(
                "unsupported vision tensor dtype {other} for `{name}`"
            )));
        }
    };
    Ok((shape, vals))
}

fn load_bf16_buf<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    name: &str,
    total_bytes: &mut usize,
) -> Result<B::Buffer> {
    let buf = repo.load_bf16_converting(ctx, name)?;
    *total_bytes += buf.len_bytes();
    Ok(buf)
}

/// Normalizes `patch_embed.proj.weight` from either MLX `[O, T, Ph, Pw, C]` or HuggingFace PyTorch
/// `[O, C, T, Ph, Pw]` into a contiguous linear matrix `[O, C * T * Ph * Pw]` matching
/// [`crate::engine::vision_preprocess::PreparedQwen4Image::patches_bf16`].
///
/// # Errors
///
/// Returns [`EngineError::InvalidConfig`] if the tensor shape does not match `vcfg`.
pub fn normalize_patch_embed_weight(
    shape: &[usize],
    vals: &[bf16],
    vcfg: &VisionConfig,
) -> Result<Vec<bf16>> {
    let o = vcfg.hidden_size as usize;
    let c = vcfg.in_channels as usize;
    let t = vcfg.temporal_patch_size as usize;
    let ph = vcfg.patch_size as usize;
    let pw = vcfg.patch_size as usize;
    let k = c * t * ph * pw;

    if shape == [o, c, t, ph, pw] || shape == [o, k] {
        // Already in PyTorch `[O, C, T, Ph, Pw]` linear order.
        if vals.len() != o * k {
            return Err(EngineError::InvalidConfig(format!(
                "patch_embed weight length {} != expected {}",
                vals.len(),
                o * k
            )));
        }
        return Ok(vals.to_vec());
    }
    if shape == [o, t, ph, pw, c] {
        // MLX Conv3d channels-last layout `[O, T, Ph, Pw, C]` -> `[O, C, T, Ph, Pw]`.
        if vals.len() != o * k {
            return Err(EngineError::InvalidConfig(format!(
                "MLX patch_embed weight length {} != expected {}",
                vals.len(),
                o * k
            )));
        }
        let mut out = vec![bf16::ZERO; o * k];
        for oc in 0..o {
            let src_o = oc * k;
            let dst_o = oc * k;
            for ti in 0..t {
                for yi in 0..ph {
                    for xi in 0..pw {
                        let mlx_spatial = ((ti * ph + yi) * pw + xi) * c;
                        let pt_spatial = (ti * ph + yi) * pw + xi;
                        for ci in 0..c {
                            let dst_idx = dst_o + ci * (t * ph * pw) + pt_spatial;
                            out[dst_idx] = vals[src_o + mlx_spatial + ci];
                        }
                    }
                }
            }
        }
        return Ok(out);
    }
    Err(EngineError::InvalidConfig(format!(
        "unexpected patch_embed.proj.weight shape {shape:?} (expected [{o}, {c}, {t}, {ph}, {pw}] \
         or [{o}, {t}, {ph}, {pw}, {c}])"
    )))
}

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

/// On-demand lazy wrapper around [`Qwen4VisionTower`] supporting `Lazy`, `Eager`, and `Off`
/// policies (`clade:DES-508`). Text-only workloads incur 0 bytes of GPU vision memory in `Lazy`
/// mode.
pub(crate) enum LazyVisionTower<B: Backend> {
    Disabled,
    Available {
        model_dir: PathBuf,
        config: VisionConfig,
        loaded: Mutex<Option<Arc<Qwen4VisionTower<B>>>>,
    },
}

impl<B: Backend> std::fmt::Debug for LazyVisionTower<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => f.write_str("LazyVisionTower::Disabled"),
            Self::Available { config, loaded, .. } => {
                let bytes = loaded
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().map(|t| t.memory_bytes()))
                    .unwrap_or(0);
                f.debug_struct("LazyVisionTower::Available")
                    .field("depth", &config.depth)
                    .field("loaded_bytes", &bytes)
                    .finish()
            }
        }
    }
}

impl<B: Backend> LazyVisionTower<B> {
    pub(crate) fn init(
        ctx: &B,
        model_dir: &Path,
        repo: &SafetensorsRepo,
        vcfg: Option<&VisionConfig>,
        policy: VisionLoadPolicy,
    ) -> Result<Self> {
        if policy == VisionLoadPolicy::Off {
            return Ok(Self::Disabled);
        }
        let Some(cfg) = vcfg else {
            return Ok(Self::Disabled);
        };
        if detect_vision_prefix(repo).is_none() {
            return Ok(Self::Disabled);
        }
        let initial = if policy == VisionLoadPolicy::Eager {
            Some(Arc::new(Qwen4VisionTower::load(ctx, repo, cfg)?))
        } else {
            None
        };
        Ok(Self::Available {
            model_dir: model_dir.to_path_buf(),
            config: cfg.clone(),
            loaded: Mutex::new(initial),
        })
    }

    #[must_use]
    pub(crate) const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    #[must_use]
    pub(crate) const fn config(&self) -> Option<&VisionConfig> {
        match self {
            Self::Disabled => None,
            Self::Available { config, .. } => Some(config),
        }
    }

    #[must_use]
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Disabled => 0,
            Self::Available { loaded, .. } => loaded
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|t| t.memory_bytes()))
                .unwrap_or(0),
        }
    }

    pub(crate) fn get_or_load(&self, ctx: &B) -> Result<Arc<Qwen4VisionTower<B>>> {
        let Self::Available {
            model_dir,
            config,
            loaded,
        } = self
        else {
            return Err(EngineError::InvalidInput(
                "loaded Qwen4 checkpoint does not have vision support enabled".to_owned(),
            ));
        };
        let mut guard = loaded
            .lock()
            .map_err(|_| EngineError::InvalidConfig("vision tower mutex poisoned".to_owned()))?;
        if let Some(ref tower) = *guard {
            return Ok(Arc::clone(tower));
        }
        let repo = SafetensorsRepo::open(model_dir)?;
        let tower = Arc::new(Qwen4VisionTower::load(ctx, &repo, config)?);
        tracing::info!(
            vision_mib = format!("{:.2}", (tower.memory_bytes() as f64) / (1024.0 * 1024.0)),
            depth = config.depth,
            "lazily loaded Qwen4 Vision Tower onto GPU"
        );
        *guard = Some(Arc::clone(&tower));
        Ok(tower)
    }

    /// Unloads a lazily loaded vision tower to reclaim ~852 MiB of GPU memory when idle.
    pub(crate) fn unload(&self) {
        if let Self::Available { loaded, .. } = self
            && let Ok(mut guard) = loaded.lock()
        {
            *guard = None;
        }
    }
}

/// GPU views bound to QSA attention and sparse indexer during one multimodal chunk prefill
/// (`clade:DES-508`).
pub(crate) struct MultimodalQsaView<'a, B: Backend> {
    /// `[3, S]` i32 3D `(T, H, W)` coordinates for this chunk.
    pub(crate) pos_ids_3d: B::View<'a>,
    /// `[max(new_blocks, 1), 3]` i32 group-start `(T, H, W)` coordinates for every newly completed
    /// `r`-token QSA indexer block in this chunk.
    pub(crate) block_pos0: B::View<'a>,
}

impl<B: Backend> Clone for MultimodalQsaView<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for MultimodalQsaView<'_, B> {}

/// GPU views bound to `encode_forward_with_verify_tree` during one multimodal prefill chunk
/// (`clade:DES-508`).
pub(crate) struct MultimodalChunkInput<'a, B: Backend> {
    /// Optional `(visual_embeds_slice [M, D], local_slot_indices [M], num_vis)` to scatter into
    /// `h_stream` after `embedding_tile`.
    pub(crate) vis_scatter: Option<(B::View<'a>, B::View<'a>, u32)>,
    /// 3D Interleaved MRoPE coordinates for all QSA layers and indexers in this chunk.
    pub(crate) qsa: MultimodalQsaView<'a, B>,
}

impl<B: Backend> Clone for MultimodalChunkInput<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for MultimodalChunkInput<'_, B> {}

/// Computes the exact group-start `(T, H, W)` coordinates for every `r`-token QSA indexer block
/// completed during a chunk `[chunk_start..chunk_start + s)` starting at KV `prev_offset`, and
/// returns `(block_pos0_flat, next_pending_pos_0)` (`clade:DES-508`).
///
/// Matches HuggingFace `Qwen4MoeTextQSAIndexer` ("Retain group-start M-RoPE across decoding
/// steps") across arbitrary chunk boundaries.
#[must_use]
pub fn compute_chunk_block_pos0(
    mrope: &MropePositions,
    chunk_start: usize,
    s: usize,
    prev_offset: u32,
    r: u32,
    prev_pending_pos_0: [i32; 3],
) -> (Vec<i32>, [i32; 3]) {
    let r_u = r.max(1) as usize;
    let prev_off = prev_offset as usize;
    let new_off = prev_off + s;
    let prev_blocks = prev_off / r_u;
    let new_blocks = new_off / r_u;
    let completed = new_blocks.saturating_sub(prev_blocks);

    let mut block_pos0 = Vec::with_capacity(completed.max(1) * 3);
    for b_rel in 0..completed {
        let first_global = (prev_blocks + b_rel) * r_u;
        let p3 = if first_global < prev_off {
            prev_pending_pos_0
        } else {
            let local = first_global - prev_off;
            mrope
                .at(chunk_start + local)
                .unwrap_or([first_global as i32; 3])
        };
        block_pos0.extend_from_slice(&p3);
    }
    if block_pos0.is_empty() {
        block_pos0.extend_from_slice(&[0, 0, 0]);
    }

    let tail_start = new_blocks * r_u;
    let next_pending_pos_0 = if tail_start == new_off {
        [0, 0, 0]
    } else if tail_start < prev_off {
        prev_pending_pos_0
    } else {
        let local = tail_start - prev_off;
        mrope
            .at(chunk_start + local)
            .unwrap_or([tail_start as i32; 3])
    };

    (block_pos0, next_pending_pos_0)
}

impl<B: Backend> Qwen4Model<B> {
    /// Returns `true` when this checkpoint includes Qwen4's embedded ViT (`vision_tower`) and
    /// vision support was not disabled by `VisionLoadPolicy::Off` (`clade:DES-508`).
    #[must_use]
    pub fn supports_vision(&self) -> bool {
        self.vision.is_available()
    }

    /// Returns the parsed [`VisionConfig`] when vision support is available.
    #[must_use]
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.config()
    }

    /// Returns the GPU memory currently resident for the Vision Tower (`0` until the first
    /// multimodal request under [`VisionLoadPolicy::Lazy`]).
    #[must_use]
    pub fn vision_memory_bytes(&self) -> usize {
        self.vision.memory_bytes()
    }

    /// Releases a lazily loaded Vision Tower from GPU memory (~852 MiB reclaimed).
    pub fn unload_vision_tower(&self) {
        self.vision.unload();
    }

    /// Encodes one or more preprocessed images into a contiguous GPU BF16 buffer
    /// `[sum(num_vision_tokens), hidden_size]`, lazily loading `vision_tower` on first use.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if vision is unavailable or GPU encoding fails.
    pub fn encode_images(&self, images: &[PreparedQwen4Image]) -> Result<B::Buffer> {
        let tower = self.vision.get_or_load(&self.ctx)?;
        tower.encode_images(&self.ctx, &self.pipes, images)
    }

    /// Encodes a batch of images with cooperative layer quanta (`on_quantum` runs between GPU
    /// commits so concurrent text decode sessions are not starved).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if vision is unavailable or GPU encoding fails.
    pub fn encode_images_with_quantum<F: FnMut()>(
        &self,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        on_quantum: F,
    ) -> Result<B::Buffer> {
        let tower = self.vision.get_or_load(&self.ctx)?;
        tower.encode_images_with_quantum(
            &self.ctx,
            &self.pipes,
            images,
            layers_per_quantum,
            on_quantum,
        )
    }

    /// Cancellable variant of [`Self::encode_images_with_quantum`] returning `Ok(None)` if
    /// `cancel` triggers before or between ViT layer quanta.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if vision is unavailable or GPU encoding fails.
    pub fn encode_images_with_quantum_cancellable<F: FnMut()>(
        &self,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        cancel: Option<&AtomicBool>,
        on_quantum: F,
    ) -> Result<Option<B::Buffer>> {
        let tower = self.vision.get_or_load(&self.ctx)?;
        tower.encode_images_with_quantum_cancellable(
            &self.ctx,
            &self.pipes,
            images,
            layers_per_quantum,
            cancel,
            on_quantum,
        )
    }

    /// Encodes one or more preprocessed images and returns the merged BF16 visual embeddings on
    /// host (`[sum(num_vision_tokens) * hidden_size]`) for Vision Embedding LRU caching.
    ///
    /// # Errors
    ///
    /// Propagates vision encoding or device-to-host read errors.
    pub fn encode_images_bf16_host(&self, images: &[PreparedQwen4Image]) -> Result<Vec<bf16>> {
        let buf = self.encode_images(images)?;
        let n_elems = buf.len_bytes() / 2;
        let mut out = vec![bf16::ZERO; n_elems];
        buf.read_into(&mut out)?;
        Ok(out)
    }

    /// Prefills a multimodal token sequence (`token_ids[start_offset..]`) with pre-encoded BF16
    /// visual embeddings (`visual_embeds_bf16`, matching `image_spans` in order), using exact 3D
    /// Interleaved MRoPE and group-start QSA sparse indexer coordinates, and samples the first
    /// output token (`clade:DES-508`).
    ///
    /// Supports both fresh prompts (`cache.processed_tokens == 0`) and prefix-cached continuations
    /// (`cache.processed_tokens > 0`, slicing only `token_ids[cached..]` while preserving exact
    /// global MRoPE positions).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on mismatched image spans, capacity overflow, or GPU errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn prefill_with_visual_embeds(
        &self,
        cache: &mut ModelCache<B>,
        full_token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        visual_embeds_bf16: &[bf16],
        sampling: &SamplingParams,
        chunk_size: usize,
    ) -> Result<(u32, f64)> {
        let (tok_opt, secs) = self.prefill_with_visual_embeds_with_grammar(
            cache,
            full_token_ids,
            image_spans,
            visual_embeds_bf16,
            sampling,
            chunk_size,
            Option::<&mut ()>::None,
        )?;
        Ok((tok_opt.unwrap_or(0), secs))
    }

    /// Grammar-aware variant of [`Self::prefill_with_visual_embeds`] (`clade:DES-508`).
    ///
    /// Applies `grammar.next_mask()` before sampling the first token on the final prefill chunk
    /// and commits the sampled first token into `grammar` (unless EOS, `max_tokens == 0`, or the
    /// grammar already terminated with `MaskAction::Stop`, in which case `Ok((None, secs))` is
    /// returned). Rejects paged KV caches with an explicit error instead of silently ignoring
    /// 3D MRoPE coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on paged KV cache, mismatched image spans, grammar errors,
    /// capacity overflow, or GPU errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn prefill_with_visual_embeds_with_grammar<G: GrammarDriver>(
        &self,
        cache: &mut ModelCache<B>,
        full_token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        visual_embeds_bf16: &[bf16],
        sampling: &SamplingParams,
        chunk_size: usize,
        grammar: Option<&mut G>,
    ) -> Result<(Option<u32>, f64)> {
        let (outcome, secs) = self.prefill_with_visual_embeds_controlled(
            cache,
            full_token_ids,
            image_spans,
            visual_embeds_bf16,
            sampling,
            chunk_size,
            grammar,
            None,
            || {},
        )?;
        match outcome {
            MultimodalPrefillOutcome::FirstToken(tok) => Ok((Some(tok), secs)),
            MultimodalPrefillOutcome::GrammarStopped | MultimodalPrefillOutcome::Cancelled => {
                Ok((None, secs))
            }
        }
    }

    /// Full actor-controlled multimodal prefill (`clade:DES-508`): applies grammar masking +
    /// first-token commit, seeds and applies prompt sampling penalty history, checks `cancel`
    /// before every chunk, and invokes `on_chunk_yield` between chunks so concurrent decode
    /// sessions are never starved.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on paged KV cache, mismatched image spans, grammar errors,
    /// capacity overflow, or GPU errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn prefill_with_visual_embeds_controlled<G: GrammarDriver, F: FnMut()>(
        &self,
        cache: &mut ModelCache<B>,
        full_token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        visual_embeds_bf16: &[bf16],
        sampling: &SamplingParams,
        chunk_size: usize,
        mut grammar: Option<&mut G>,
        cancel: Option<&AtomicBool>,
        mut on_chunk_yield: F,
    ) -> Result<(MultimodalPrefillOutcome, f64)> {
        let t0 = Instant::now();
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok((
                MultimodalPrefillOutcome::Cancelled,
                t0.elapsed().as_secs_f64(),
            ));
        }
        if cache.is_paged() {
            return Err(EngineError::InvalidInput(
                "multimodal prefill requires a contiguous QSA cache; paged KV caches are not \
                 supported for vision sessions"
                    .to_owned(),
            ));
        }
        let tc = &self.config.text_config;
        let d = tc.hidden_size as usize;
        let merge = self.vision.config().map_or(2_u32, |c| c.spatial_merge_size);

        let expected_vis_tokens: usize = image_spans.iter().map(|s| s.num_tokens).sum();
        if visual_embeds_bf16.len() != expected_vis_tokens * d {
            return Err(EngineError::InvalidInput(format!(
                "visual_embeds_bf16 length {} != expected {} ({expected_vis_tokens} * {d})",
                visual_embeds_bf16.len(),
                expected_vis_tokens * d
            )));
        }

        let cached_prefix = cache.processed_tokens as usize;
        if cached_prefix >= full_token_ids.len() {
            return Err(EngineError::InvalidInput(format!(
                "cached_prefix={cached_prefix} >= full_token_ids.len()={}",
                full_token_ids.len()
            )));
        }
        cache.flush_dirty_gdn(&self.ctx)?;
        let required_ctx = u32::try_from(full_token_ids.len() + sampling.max_tokens.min(4096))
            .map_err(|_| EngineError::InvalidInput("prompt length exceeds u32".to_owned()))?;
        cache.ensure_capacity(&self.ctx, &self.pipes, tc, required_ctx)?;

        let mrope = compute_mrope_positions(full_token_ids.len(), image_spans, merge, 0)?;

        // Map each global token index inside an image span -> its row index in
        // `visual_embeds_bf16`.
        let mut span_vis_offsets = Vec::with_capacity(image_spans.len());
        let mut acc_vis = 0_usize;
        for sp in image_spans {
            span_vis_offsets.push(acc_vis);
            acc_vis += sp.num_tokens;
        }

        let new_len = full_token_ids.len() - cached_prefix;
        let chunk_cap = chunk_size.clamp(1, 512).min(new_len);
        let active_vocab = self
            .vocab_map
            .as_ref()
            .map_or(tc.vocab_size, |vm| vm.active_vocab);
        let prefill_scratch = Scratch::with_max_ctx_and_vocab(
            &*self.ctx,
            tc,
            chunk_cap as u32,
            cache.max_ctx,
            active_vocab,
        )?;
        let out_tok_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let samp_cfg = SamplingConfig::from_sampling_params(sampling);
        let step_seed = (samp_cfg.seed as u32) ^ 0xA5A5_1357;
        let r = tc.indexer_compress_ratio.max(1);
        let hc_d = tc.hc_count * tc.hidden_size;

        // Prime `cache.mtp_layer` & `cache.last_h` with exact shifted 3D Interleaved MRoPE when
        // MTP is loaded so multimodal decode immediately unlocks K=2/3 speculative decoding
        // (`clade:DES-508`).
        let mut use_mtp = self.mtp.is_some();
        let mut had_prev = false;
        let mut mtp_pending_pos_0 = [0_i32; 3];
        let mut prev_h: Option<B::Buffer> = None;
        if use_mtp {
            if cached_prefix == 0 {
                if cache.mtp_layer.is_none() {
                    cache.mtp_layer = Some(cache.new_mtp_layer(&*self.ctx, tc)?);
                }
                prev_h = Some(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
                );
            } else {
                let mtp_aligned = cache
                    .mtp_layer
                    .as_ref()
                    .and_then(crate::engine::cache::LayerCache::qsa_offset)
                    == Some(u32::try_from(cached_prefix - 1).unwrap_or(0));
                if mtp_aligned && cache.last_h.is_some() {
                    prev_h = cache.last_h.take();
                    had_prev = true;
                    let mtp_off = u32::try_from(cached_prefix - 1).unwrap_or(0);
                    let group_start = ((mtp_off / r) * r) as usize;
                    let sl = mrope.seq_len;
                    mtp_pending_pos_0 = [
                        mrope.positions_3d[group_start],
                        mrope.positions_3d[sl + group_start],
                        mrope.positions_3d[2 * sl + group_start],
                    ];
                } else {
                    cache.mtp_layer = None;
                    cache.last_h = None;
                    use_mtp = false;
                }
            }
        }
        let prefill_h = if use_mtp {
            Some(
                self.ctx
                    .alloc_buffer(chunk_cap * (hc_d as usize) * 2, Placement::DeviceUntracked)?,
            )
        } else {
            None
        };

        let mut grammar_stopped_at_zero = false;
        let mut offset_in_full = cached_prefix;
        while offset_in_full < full_token_ids.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok((
                    MultimodalPrefillOutcome::Cancelled,
                    t0.elapsed().as_secs_f64(),
                ));
            }
            let end = (offset_in_full + chunk_cap).min(full_token_ids.len());
            let s = end - offset_in_full;
            let is_last = end == full_token_ids.len();

            let chunk_ids: Vec<i32> = full_token_ids[offset_in_full..end]
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0))
                .collect();
            let ids_buf = self.ctx.buffer_from_slice(&chunk_ids)?;

            // Collect visual embeddings intersecting `[offset_in_full..end)`.
            let mut chunk_vis_rows: Vec<bf16> = Vec::new();
            let mut chunk_vis_slots: Vec<u32> = Vec::new();
            for (sp, &vis_base) in image_spans.iter().zip(span_vis_offsets.iter()) {
                let sp_start = sp.token_start;
                let sp_end = sp.token_start + sp.num_tokens;
                let ov_start = sp_start.max(offset_in_full);
                let ov_end = sp_end.min(end);
                if ov_start < ov_end {
                    let count = ov_end - ov_start;
                    let src_row_start = vis_base + (ov_start - sp_start);
                    chunk_vis_rows.extend_from_slice(
                        &visual_embeds_bf16[src_row_start * d..(src_row_start + count) * d],
                    );
                    for g_pos in ov_start..ov_end {
                        chunk_vis_slots.push((g_pos - offset_in_full) as u32);
                    }
                }
            }

            let pos_3d_slice = mrope.slice_chunk(offset_in_full, end)?;
            let pos_3d_buf = self.ctx.buffer_from_slice(&pos_3d_slice)?;
            let (block_pos0, next_pending_pos_0) = compute_chunk_block_pos0(
                &mrope,
                offset_in_full,
                s,
                cache.processed_tokens,
                r,
                cache.pending_pos_0,
            );
            let block_pos0_buf = self.ctx.buffer_from_slice(&block_pos0)?;

            let vis_buf_opt = if chunk_vis_slots.is_empty() {
                None
            } else {
                Some((
                    self.ctx.buffer_from_slice(&chunk_vis_rows)?,
                    self.ctx.buffer_from_slice(&chunk_vis_slots)?,
                    chunk_vis_slots.len() as u32,
                ))
            };

            // Pre-allocate MTP chunk MRoPE buffers before `batch` so they live past
            // `commit_and_wait`.
            let mtp_prev_bufs = if use_mtp && had_prev {
                let prev_idx = offset_in_full - 1;
                let mtp_off = cache
                    .mtp_layer
                    .as_ref()
                    .and_then(crate::engine::cache::LayerCache::qsa_offset)
                    .unwrap_or(0);
                let p3 = mrope.slice_chunk(prev_idx, prev_idx + 1)?;
                let (bp0, next_p0) =
                    compute_chunk_block_pos0(&mrope, prev_idx, 1, mtp_off, r, mtp_pending_pos_0);
                mtp_pending_pos_0 = next_p0;
                Some((
                    self.ctx.buffer_from_slice(&p3)?,
                    self.ctx.buffer_from_slice(&bp0)?,
                ))
            } else {
                None
            };
            let mtp_shift_bufs = if use_mtp && s > 1 {
                let mtp_off = cache
                    .mtp_layer
                    .as_ref()
                    .and_then(crate::engine::cache::LayerCache::qsa_offset)
                    .unwrap_or(0)
                    + u32::from(had_prev);
                let p3 = mrope.slice_chunk(offset_in_full, end - 1)?;
                let (bp0, next_p0) = compute_chunk_block_pos0(
                    &mrope,
                    offset_in_full,
                    s - 1,
                    mtp_off,
                    r,
                    mtp_pending_pos_0,
                );
                mtp_pending_pos_0 = next_p0;
                Some((
                    self.ctx.buffer_from_slice(&p3)?,
                    self.ctx.buffer_from_slice(&bp0)?,
                ))
            } else {
                None
            };

            let gmask_buf = if is_last {
                if let Some(drv) = grammar.as_deref_mut() {
                    match drv.next_mask().map_err(EngineError::InvalidInput)? {
                        MaskAction::Unconstrained => None,
                        MaskAction::Bitmask(words) => {
                            let mw = u32::try_from(words.len()).unwrap_or(0);
                            Some((self.ctx.buffer_from_slice(&words)?, mw))
                        }
                        MaskAction::Stop => {
                            grammar_stopped_at_zero = true;
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let pen_bufs = if is_last && !grammar_stopped_at_zero && samp_cfg.has_penalties() {
                let mut freq_map: HashMap<u32, u32> = HashMap::new();
                for &id in full_token_ids {
                    let entry = freq_map.entry(id).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
                self.build_penalty_bufs(&freq_map)?
            } else {
                None
            };

            let mut batch = self.ctx.begin_batch()?;
            let mm = MultimodalChunkInput {
                vis_scatter: vis_buf_opt
                    .as_ref()
                    .map(|(eb, sb, n)| (eb.view(), sb.view(), *n)),
                qsa: MultimodalQsaView {
                    pos_ids_3d: pos_3d_buf.view(),
                    block_pos0: block_pos0_buf.view(),
                },
            };
            self.encode_forward_multimodal_chunk(
                &mut batch,
                ids_buf.view(),
                s as u32,
                cache,
                &prefill_scratch,
                prefill_h.as_ref().map(B::Buffer::view),
                out_tok_buf.view(),
                None,
                samp_cfg,
                step_seed,
                pen_bufs
                    .as_ref()
                    .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                gmask_buf.as_ref().map(|(b, w)| (b.view(), *w)),
                true,
                is_last && !grammar_stopped_at_zero,
                None,
                mm,
            )?;
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(ph_prev)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h.as_ref(),
                prev_h.as_ref(),
            ) {
                if let Some((ref p3b, ref bp0b)) = mtp_prev_bufs {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step_nvme_with_mrope(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        ph_prev.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                        None,
                        0,
                        (None, [0, 0, 0]),
                        Some(MultimodalQsaView {
                            pos_ids_3d: p3b.view(),
                            block_pos0: bp0b.view(),
                        }),
                    )?;
                }
                if let Some((ref p3b, ref bp0b)) = mtp_shift_bufs {
                    let cs_m1 = (s - 1) as u32;
                    let h_prefix = ph.slice(0, (s - 1) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, (s - 1) * 4)?;
                    mtp.encode_step_nvme_with_mrope(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs_m1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                        None,
                        0,
                        (None, [0, 0, 0]),
                        Some(MultimodalQsaView {
                            pos_ids_3d: p3b.view(),
                            block_pos0: bp0b.view(),
                        }),
                    )?;
                }
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    ph.view(),
                    ph_prev.view(),
                    ((s - 1) as u32) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev = true;
            }
            batch.commit_and_wait()?;
            cache.pending_pos_0 = next_pending_pos_0;
            offset_in_full = end;
            if !is_last {
                on_chunk_yield();
            }
        }

        cache.last_h = prev_h.take();
        cache.rope_delta = mrope.rope_delta;
        cache.pending_pos_0_block = if !cache.processed_tokens.is_multiple_of(r) {
            Some(cache.processed_tokens / r)
        } else {
            None
        };
        cache.mtp_pending_pos_0 = mtp_pending_pos_0;
        cache.mtp_pending_pos_0_block = cache
            .mtp_layer
            .as_ref()
            .and_then(crate::engine::cache::LayerCache::qsa_offset)
            .filter(|off| !off.is_multiple_of(r))
            .map(|off| off / r);

        if grammar_stopped_at_zero {
            return Ok((
                MultimodalPrefillOutcome::GrammarStopped,
                t0.elapsed().as_secs_f64(),
            ));
        }
        let mut first_tok = [0_u32; 1];
        out_tok_buf.read_into(&mut first_tok)?;
        if sampling.max_tokens > 0
            && let Some(drv) = grammar
            && !self.config.all_eos_token_ids().contains(&first_tok[0])
        {
            drv.commit_token(first_tok[0])
                .map_err(EngineError::InvalidInput)?;
        }
        Ok((
            MultimodalPrefillOutcome::FirstToken(first_tok[0]),
            t0.elapsed().as_secs_f64(),
        ))
    }

    /// End-to-end greedy multimodal generation helper (`encode_images` ->
    /// `prefill_with_visual_embeds` -> 1D offset-aware decode loop, `clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates vision encoding, prefill, or decode errors.
    pub fn generate_with_images_greedy(
        &self,
        token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        images: &[PreparedQwen4Image],
        max_new_tokens: usize,
    ) -> Result<GenReport> {
        let t_start = Instant::now();
        let vis_embeds = if images.is_empty() {
            Vec::new()
        } else {
            self.encode_images_bf16_host(images)?
        };
        let tc = &self.config.text_config;
        let eos_ids = self.config.all_eos_token_ids();
        let max_ctx = u32::try_from(token_ids.len() + max_new_tokens + 64)
            .map_err(|_| EngineError::InvalidInput("context length exceeds u32".to_owned()))?;
        let mut cache = self.new_contiguous_cache(max_ctx)?;
        let sampling = SamplingParams {
            max_tokens: max_new_tokens.max(1),
            ..Default::default()
        };

        let (first_tok, _) = self.prefill_with_visual_embeds(
            &mut cache,
            token_ids,
            image_spans,
            &vis_embeds,
            &sampling,
            256,
        )?;
        let ttft_secs = t_start.elapsed().as_secs_f64();

        // When MTP is loaded and primed, drive `StreamSession` so multimodal decode runs at full
        // K=3 speculative MTP speed with `cache.rope_delta` applied across all QSA + MTP layers!
        if self.mtp.is_some() && cache.mtp_layer.is_some() && cache.last_h.is_some() {
            let cancel = AtomicBool::new(false);
            let mut emitted = Vec::with_capacity(max_new_tokens);
            let (mut session, outcome) = StreamSession::from_batched_prefill(
                self,
                token_ids,
                first_tok,
                ttft_secs,
                &sampling,
                &eos_ids,
                true,
                3,
                &cancel,
                |tok| {
                    emitted.push(tok);
                    true
                },
            )?;
            if let StreamStepOutcome::Finished(stats) = outcome {
                return Ok(GenReport {
                    token_ids: stats.generated_ids,
                    prompt_tokens: token_ids.len(),
                    ttft_secs,
                    decode_secs: stats.decode_secs,
                    mean_encode_us: 0.0,
                });
            }
            loop {
                match session.step(
                    self,
                    &mut cache,
                    &cancel,
                    max_new_tokens.max(1),
                    Option::<&mut ()>::None,
                    |_, _| {},
                    |tok| {
                        emitted.push(tok);
                        true
                    },
                )? {
                    StreamStepOutcome::Continue => {}
                    StreamStepOutcome::Finished(stats) => {
                        return Ok(GenReport {
                            token_ids: stats.generated_ids,
                            prompt_tokens: token_ids.len(),
                            ttft_secs,
                            decode_secs: stats.decode_secs,
                            mean_encode_us: 0.0,
                        });
                    }
                }
            }
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: token_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }
        generated.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: token_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        let active_vocab = self
            .vocab_map
            .as_ref()
            .map_or(tc.vocab_size, |vm| vm.active_vocab);
        let decode_scratch =
            Scratch::with_max_ctx_and_vocab(&*self.ctx, tc, 1, cache.max_ctx, active_vocab)?;
        let mut in_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let out_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let samp_cfg = SamplingConfig::from_sampling_params(&sampling);

        let decode_start = Instant::now();
        let mut encode_total_us = 0.0_f64;
        let mut last_tok = first_tok;
        for step in 1..max_new_tokens {
            let enc_t0 = Instant::now();
            in_buf.write_slice(&[i32::try_from(last_tok).unwrap_or(0)])?;
            let mut batch = self.ctx.begin_batch()?;
            self.encode_forward_core(
                &mut batch,
                in_buf.view(),
                1,
                &mut cache,
                &decode_scratch,
                None,
                None,
                out_buf.view(),
                None,
                samp_cfg,
                step as u32,
                None,
                None,
                true,
            )?;
            encode_total_us += enc_t0.elapsed().as_secs_f64() * 1e6;
            batch.commit_and_wait()?;
            let mut next = [0_u32; 1];
            out_buf.read_into(&mut next)?;
            last_tok = next[0];
            generated.push(last_tok);
            if eos_ids.contains(&last_tok) {
                break;
            }
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();
        let decode_steps = generated.len().saturating_sub(1).max(1);
        Ok(GenReport {
            token_ids: generated,
            prompt_tokens: token_ids.len(),
            ttft_secs,
            decode_secs,
            mean_encode_us: encode_total_us / (decode_steps as f64),
        })
    }
}

/// Result of [`Qwen4Model::prefill_with_visual_embeds_controlled`] (`clade:DES-508`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultimodalPrefillOutcome {
    /// Prefill completed and sampled the first output token (already committed to grammar).
    FirstToken(u32),
    /// Grammar terminated before emitting any output token (`MaskAction::Stop`).
    GrammarStopped,
    /// Request cancellation flag fired before or between prefill chunks.
    Cancelled,
}

/// Default memory budget (`128 MiB`) for [`VisionEmbedCache`] (holds ~32 1024x1024 images).
pub const DEFAULT_VISION_EMBED_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Cache key identifying one preprocessed image's merged visual embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisionEmbedKey {
    /// BLAKE3 digest of raw image bytes.
    pub digest: [u8; 32],
    /// Patch grid height (`target_h / patch_size`).
    pub grid_h: u32,
    /// Patch grid width (`target_w / patch_size`).
    pub grid_w: u32,
}

#[derive(Debug)]
struct VisionEmbedEntry {
    key: VisionEmbedKey,
    embeds: Arc<Vec<bf16>>,
    bytes: usize,
}

/// Bounded LRU cache of post-merger BF16 visual embeddings (`[num_vision_tokens * hidden_size]`),
/// skipping the 27-layer ViT on repeated multi-turn questions about the same image even when the
/// system prompt changes (`clade:DES-508`).
#[derive(Debug)]
pub struct VisionEmbedCache {
    max_bytes: usize,
    total_bytes: usize,
    entries: VecDeque<VisionEmbedEntry>,
}

impl VisionEmbedCache {
    /// Creates a new bounded LRU cache with capacity `max_bytes` (`0` disables caching).
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    /// Looks up cached embeddings by `(digest, grid_h, grid_w)` and promotes hits to MRU.
    #[must_use]
    pub fn get(&mut self, key: VisionEmbedKey) -> Option<Arc<Vec<bf16>>> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        let entry = self.entries.remove(pos)?;
        let out = Arc::clone(&entry.embeds);
        self.entries.push_back(entry);
        Some(out)
    }

    /// Inserts or refreshes one image's BF16 embeddings, evicting LRU entries to stay within
    /// `max_bytes`.
    pub fn insert(&mut self, key: VisionEmbedKey, embeds: Arc<Vec<bf16>>) {
        let bytes = embeds.len().saturating_mul(2);
        if self.max_bytes == 0 || bytes == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while self.total_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(victim) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(victim.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries
            .push_back(VisionEmbedEntry { key, embeds, bytes });
    }

    /// Resolves embeddings for a slice of images using the LRU cache, batch-encoding only cache
    /// misses through `model.encode_images_with_quantum`, and returns the concatenated BF16 vector
    /// ready for [`Qwen4Model::prefill_with_visual_embeds`].
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors for uncached images.
    pub fn resolve_or_encode<B: Backend>(
        &mut self,
        model: &Qwen4Model<B>,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
    ) -> Result<Vec<bf16>> {
        let Some(v) =
            self.resolve_or_encode_with_yield(model, images, layers_per_quantum, None, || {})?
        else {
            return Err(EngineError::InvalidInput(
                "vision embedding resolution cancelled unexpectedly".to_owned(),
            ));
        };
        Ok(v)
    }

    /// Cancellable, cooperatively yielding variant of [`Self::resolve_or_encode`]
    /// (`clade:DES-508`).
    ///
    /// Returns `Ok(None)` immediately if `cancel` fires before or between ViT layer quanta, and
    /// invokes `on_quantum` between layer quanta so concurrent decode sessions keep streaming.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors for uncached images.
    pub fn resolve_or_encode_with_yield<B: Backend, F: FnMut()>(
        &mut self,
        model: &Qwen4Model<B>,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        cancel: Option<&AtomicBool>,
        on_quantum: F,
    ) -> Result<Option<Vec<bf16>>> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        let d = model.config().text_config.hidden_size as usize;
        let total_tokens: usize = images.iter().map(|im| im.num_vision_tokens).sum();
        let mut resolved: Vec<Option<Arc<Vec<bf16>>>> = Vec::with_capacity(images.len());
        let mut miss_indices = Vec::new();
        let mut miss_images = Vec::new();

        for (idx, im) in images.iter().enumerate() {
            let key = VisionEmbedKey {
                digest: im.digest,
                grid_h: im.grid_h,
                grid_w: im.grid_w,
            };
            if let Some(hit) = self.get(key) {
                resolved.push(Some(hit));
            } else {
                resolved.push(None);
                miss_indices.push(idx);
                miss_images.push(im.clone());
            }
        }

        if !miss_images.is_empty() {
            let Some(buf) = model.encode_images_with_quantum_cancellable(
                &miss_images,
                layers_per_quantum,
                cancel,
                on_quantum,
            )?
            else {
                return Ok(None);
            };
            let mut packed = vec![bf16::ZERO; buf.len_bytes() / 2];
            buf.read_into(&mut packed)?;

            let mut off = 0_usize;
            for (&orig_idx, im) in miss_indices.iter().zip(miss_images.iter()) {
                let len = im.num_vision_tokens * d;
                let slice = Arc::new(packed[off..off + len].to_vec());
                off += len;
                let key = VisionEmbedKey {
                    digest: im.digest,
                    grid_h: im.grid_h,
                    grid_w: im.grid_w,
                };
                self.insert(key, Arc::clone(&slice));
                resolved[orig_idx] = Some(slice);
            }
        }

        let mut out = Vec::with_capacity(total_tokens * d);
        for embs in resolved.into_iter().flatten() {
            out.extend_from_slice(&embs);
        }
        Ok(Some(out))
    }

    /// Current cached byte usage.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of cached images.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no images are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::{compute_chunk_block_pos0, normalize_patch_embed_weight};
    use crate::{
        core::ImageSpanMeta,
        engine::{config::VisionConfig, mrope::compute_mrope_positions},
    };

    #[test]
    fn test_should_transpose_mlx_patch_embed_to_pytorch_order() {
        let vcfg: VisionConfig = serde_json::from_str(
            r#"{"hidden_size": 2, "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2}"#,
        )
        .expect("cfg");
        // Shape MLX: [O=2, T=2, Ph=2, Pw=2, C=3] -> 48 elements
        let mut mlx = Vec::with_capacity(48);
        for o in 0..2 {
            for t in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        for c in 0..3 {
                            let val = (o * 100 + c * 10 + t * 4 + y * 2 + x) as f32;
                            mlx.push(bf16::from_f32(val));
                        }
                    }
                }
            }
        }
        let norm = normalize_patch_embed_weight(&[2, 2, 2, 2, 3], &mlx, &vcfg).expect("norm");
        // Check PyTorch order [O=2, C=3, T=2, Ph=2, Pw=2]
        for o in 0..2 {
            for c in 0..3 {
                for t in 0..2 {
                    for y in 0..2 {
                        for x in 0..2 {
                            let idx = (((o * 3 + c) * 2 + t) * 2 + y) * 2 + x;
                            let expected = (o * 100 + c * 10 + t * 4 + y * 2 + x) as f32;
                            assert_eq!(norm[idx], bf16::from_f32(expected));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_track_group_start_mrope_across_chunk_boundaries() {
        // Text(2) + Image(grid 1x4x4 -> 4 tokens at idx 2..6) + Text(4) -> total 10 tokens.
        // Split across chunk0=[0..5) and chunk1=[5..10) so block1=[4..8) straddles the chunk
        // boundary AND starts inside the image at idx 4!
        let spans = vec![ImageSpanMeta {
            token_start: 2,
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [7; 32],
        }];
        let mrope = compute_mrope_positions(10, &spans, 2, 0).expect("mrope");
        // Token 4 is inside image at (t=2, h=3, w=2)
        assert_eq!(mrope.at(4), Some([2, 3, 2]));

        let (bp0, pend0) = compute_chunk_block_pos0(&mrope, 0, 5, 0, 4, [0, 0, 0]);
        // Chunk 0 completes block 0 (starts at idx 0 -> [0, 0, 0]), pending block starts at idx 4
        // -> [2, 3, 2]
        assert_eq!(bp0, vec![0, 0, 0]);
        assert_eq!(pend0, [2, 3, 2]);

        let (bp1, pend1) = compute_chunk_block_pos0(&mrope, 5, 5, 5, 4, pend0);
        // Chunk 1 completes block 1 (starts at idx 4 -> [2, 3, 2])!
        // Pending tail is tokens [8, 9] starting at idx 8 (text pos 6 -> [6, 6, 6]).
        assert_eq!(bp1, vec![2, 3, 2]);
        assert_eq!(pend1, mrope.at(8).expect("idx 8"));
    }
}
