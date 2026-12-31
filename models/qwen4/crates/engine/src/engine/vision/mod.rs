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
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use half::{bf16, f16};
use tensa_qwen4_backend::{Backend, DeviceBuffer, GgufRepo, Placement, SafetensorsRepo};

use crate::{
    core::VisionLoadPolicy,
    engine::{
        config::VisionConfig,
        error::{EngineError, Result},
        mrope::MropePositions,
    },
};

/// Upper bound of patch rows kept in the reusable per-tower [`VisionScratch`] (`4096` patches =
/// `1024x1024` / `1024` merged visual tokens, ~120 MiB). Larger multi-image bursts use transient
/// scratch and free immediately after encoding so idle VRAM never bloats.
pub(super) const MAX_CACHED_SCRATCH_PATCHES: usize = 4096;

/// GPU activation scratch for one packed ViT forward pass (`clade:DES-508`).
pub(super) struct VisionScratch<B: Backend> {
    pub(super) capacity_patches: usize,
    pub(super) hidden_a: B::Buffer,
    pub(super) hidden_b: B::Buffer,
    pub(super) norm: B::Buffer,
    pub(super) qkv: B::Buffer,
    pub(super) q: B::Buffer,
    pub(super) k: B::Buffer,
    pub(super) v: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) mlp_inter: B::Buffer,
    pub(super) merger_fc1: B::Buffer,
    pub(super) dummy_res: B::Buffer,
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

pub(super) struct VisionBlock<B: Backend> {
    pub(super) norm1_w: B::Buffer,
    pub(super) norm1_b: B::Buffer,
    pub(super) norm2_w: B::Buffer,
    pub(super) norm2_b: B::Buffer,
    pub(super) qkv_w: B::Buffer,
    pub(super) qkv_b: B::Buffer,
    pub(super) proj_w: B::Buffer,
    pub(super) proj_b: B::Buffer,
    pub(super) fc1_w: B::Buffer,
    pub(super) fc1_b: B::Buffer,
    pub(super) fc2_w: B::Buffer,
    pub(super) fc2_b: B::Buffer,
}

pub(super) struct VisionMerger<B: Backend> {
    pub(super) norm_w: B::Buffer,
    pub(super) norm_b: B::Buffer,
    pub(super) fc1_w: B::Buffer,
    pub(super) fc1_b: B::Buffer,
    pub(super) fc2_w: B::Buffer,
    pub(super) fc2_b: B::Buffer,
}

/// Resident GPU Qwen4 Vision Tower (`vision_tower` + `merger`, `clade:DES-508`).
pub struct Qwen4VisionTower<B: Backend> {
    pub(super) config: VisionConfig,
    /// Normalized patch embedding linear weight `[hidden_size, C * T * Ph * Pw]` (BF16).
    pub(super) patch_embed_w: B::Buffer,
    pub(super) patch_embed_b: B::Buffer,
    /// Learned 2D position embedding table `[num_position_embeddings, hidden_size]` (BF16).
    pub(super) pos_embed: B::Buffer,
    /// Precomputed 2D axial RoPE inverse frequencies `[head_dim / 4]` (`f32`).
    pub(super) inv_freq: B::Buffer,
    pub(super) blocks: Vec<VisionBlock<B>>,
    pub(super) merger: VisionMerger<B>,
    pub(super) memory_bytes: usize,
    pub(super) cached_scratch: Mutex<Option<VisionScratch<B>>>,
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

pub(super) fn read_tensor_as_bf16_vec(
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<(Vec<usize>, Vec<bf16>)> {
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

pub(super) fn load_bf16_buf<B: Backend>(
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

#[derive(Debug, Clone)]
pub(crate) enum VisionTowerSource {
    Safetensors(PathBuf),
    Gguf(PathBuf),
}

/// On-demand lazy wrapper around [`Qwen4VisionTower`] supporting `Lazy`, `Eager`, and `Off`
/// policies (`clade:DES-508`). Text-only workloads incur 0 bytes of GPU vision memory in `Lazy`
/// mode.
pub(crate) enum LazyVisionTower<B: Backend> {
    Disabled,
    Available {
        source: VisionTowerSource,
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
            source: VisionTowerSource::Safetensors(model_dir.to_path_buf()),
            config: cfg.clone(),
            loaded: Mutex::new(initial),
        })
    }

    pub(crate) fn init_gguf(ctx: &B, mmproj_path: &Path, policy: VisionLoadPolicy) -> Result<Self> {
        if policy == VisionLoadPolicy::Off {
            return Ok(Self::Disabled);
        }
        let repo = GgufRepo::open_file(mmproj_path)?;
        let cfg = crate::engine::gguf_loader::load_gguf_mmproj_vision_config(&repo)?;
        let initial = if policy == VisionLoadPolicy::Eager {
            Some(Arc::new(Qwen4VisionTower::load_from_gguf(
                ctx, &repo, &cfg,
            )?))
        } else {
            None
        };
        Ok(Self::Available {
            source: VisionTowerSource::Gguf(mmproj_path.to_path_buf()),
            config: cfg,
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
            source,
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
        let tower = match source {
            VisionTowerSource::Safetensors(model_dir) => {
                let repo = SafetensorsRepo::open(model_dir)?;
                Arc::new(Qwen4VisionTower::load(ctx, &repo, config)?)
            }
            VisionTowerSource::Gguf(mmproj_path) => {
                let repo = GgufRepo::open_file(mmproj_path)?;
                Arc::new(Qwen4VisionTower::load_from_gguf(ctx, &repo, config)?)
            }
        };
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

mod embed_cache;
mod prefill;
mod tower;

pub use embed_cache::{DEFAULT_VISION_EMBED_CACHE_BYTES, VisionEmbedCache, VisionEmbedKey};
