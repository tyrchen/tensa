//! Concrete static-dispatch [`VisionTower<B>`] (`Siglip2 | QwenNaViT | PixtralVit`),
//! [`VisionProjector<B>`], [`VisionEmbeddings<B>`], and [`VisionOpsBackend`].
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::Path,
    sync::{Arc, Mutex},
};

use half::bf16;
use tensa_core::{Backend, DeviceKind};
use tensa_ops::LoadTimeQuantBits;

use super::{
    config::{VisionArchitecture, VisionNormKind, VisionProjectorKind, VisionTowerConfig},
    cpu_exec::{forward_projector_cpu, forward_vision_cpu, read_bf16_buf},
    exec::{
        ProjectorScratch, VisionGpuOps, VisionScratch, forward_projector_gpu, forward_vision_gpu,
    },
    preprocess::PreprocessedImages,
    weights::{VisionProjectorWeights, VisionTowerWeights},
};
use crate::{
    error::{ModelKitError, Result},
    weight_loader::ModelWeightLoader,
};

/// Device-resident BF16 visual token embeddings returned by [`VisionTower::encode_images`] or
/// [`VisionProjector::project`].
pub struct VisionEmbeddings<B: Backend> {
    /// Device-resident BF16 buffer `[num_tokens, hidden_size]`.
    pub hidden_states: B::Buffer,
    /// Number of visual tokens (`total_patches` before spatial merge, `total_patches / m^2`
    /// after).
    pub num_tokens: usize,
    /// Feature dimension per visual token.
    pub hidden_size: usize,
    /// Per-image `[t, grid_h, grid_w]` grid descriptors (updated to merged grids after spatial
    /// merge projection).
    pub grid_thw: Vec<[usize; 3]>,
    /// Cumulative per-image/frame token lengths `[num_frames + 1]`.
    pub cu_seqlens: Vec<u32>,
}

impl<B: Backend> fmt::Debug for VisionEmbeddings<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionEmbeddings")
            .field("num_tokens", &self.num_tokens)
            .field("hidden_size", &self.hidden_size)
            .field("grid_thw", &self.grid_thw)
            .field("cu_seqlens", &self.cu_seqlens)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> VisionEmbeddings<B> {
    /// Reads the device-resident BF16 `[num_tokens, hidden_size]` embeddings back to host FP32.
    ///
    /// # Errors
    ///
    /// Propagates device read errors.
    pub fn to_vec_f32(&self, dev: &B) -> Result<Vec<f32>> {
        read_bf16_buf(dev, &self.hidden_states, self.num_tokens * self.hidden_size)
    }
}

enum VisionExecState<B: Backend> {
    Gpu {
        ops: VisionGpuOps<B>,
        scratch: Mutex<VisionScratch<B>>,
    },
    Cpu,
}

impl<B: Backend> fmt::Debug for VisionExecState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu { .. } => f.write_str("VisionExecState::Gpu"),
            Self::Cpu => f.write_str("VisionExecState::Cpu"),
        }
    }
}

struct VisionTowerCore<B: Backend> {
    dev: Arc<B>,
    config: VisionTowerConfig,
    weights: VisionTowerWeights<B>,
    exec: VisionExecState<B>,
}

impl<B: Backend> fmt::Debug for VisionTowerCore<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionTowerCore")
            .field("device", &self.dev.device_name())
            .field("architecture", &self.config.architecture)
            .field("layers", &self.config.num_hidden_layers)
            .field("hidden_size", &self.config.hidden_size)
            .field("memory_bytes", &self.weights.memory_bytes)
            .field("exec", &self.exec)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> VisionTowerCore<B> {
    fn load(
        dev: Arc<B>,
        lib: Option<&B::Library>,
        dir: &Path,
        config: VisionTowerConfig,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let loader =
            ModelWeightLoader::open_auto(Arc::clone(&dev), dir)?.with_default_quant(default_quant);
        let weights = VisionTowerWeights::load(&loader, &config, default_quant)?;
        let exec = match lib {
            Some(library) => {
                let ops = VisionGpuOps::from_library(dev.as_ref(), library)?;
                let init_cap = (config.image_size / config.patch_size.max(1))
                    .pow(2)
                    .clamp(64, 1024);
                let scratch = VisionScratch::allocate(dev.as_ref(), &config, init_cap)?;
                VisionExecState::Gpu {
                    ops,
                    scratch: Mutex::new(scratch),
                }
            }
            None => {
                if dev.caps().kind != DeviceKind::Cpu {
                    return Err(ModelKitError::InvalidConfig(
                        "GPU backend requires a loaded tensa-ops kernel library; call \
                         VisionTower::load_from_dir or pass Some(lib)"
                            .to_owned(),
                    ));
                }
                VisionExecState::Cpu
            }
        };
        Ok(Self {
            dev,
            config,
            weights,
            exec,
        })
    }

    fn encode_images(&self, preprocessed: &PreprocessedImages) -> Result<VisionEmbeddings<B>> {
        let hidden_states = match &self.exec {
            VisionExecState::Gpu { ops, scratch } => {
                let mut guard = scratch.lock().map_err(|_| {
                    ModelKitError::InvalidInput("vision scratch mutex poisoned".to_owned())
                })?;
                forward_vision_gpu(
                    self.dev.as_ref(),
                    ops,
                    &self.config,
                    &self.weights,
                    &mut guard,
                    preprocessed,
                )?
            }
            VisionExecState::Cpu => {
                let out_bf16 = forward_vision_cpu(
                    self.dev.as_ref(),
                    &self.config,
                    &self.weights,
                    preprocessed,
                )?;
                let bits: Vec<u16> = out_bf16.iter().map(|v| v.to_bits()).collect();
                self.dev.device_buffer_from_slice(&bits)?
            }
        };
        Ok(VisionEmbeddings {
            hidden_states,
            num_tokens: preprocessed.total_patches,
            hidden_size: self.config.hidden_size,
            grid_thw: preprocessed.grid_thw.clone(),
            cu_seqlens: preprocessed.cu_seqlens.clone(),
        })
    }
}

/// Concrete SigLIP / SigLIP2 Vision Transformer tower (`siglip_vision_model` / PaliGemma /
/// Gemma 3-4 / InternVL).
#[derive(Debug)]
pub struct Siglip2Tower<B: Backend>(VisionTowerCore<B>);

/// Concrete Qwen2.5-VL / Qwen3-VL / DeepSeek-OCR NaViT dynamic-resolution Vision Transformer
/// tower with 2D RoPE and `cu_seqlens` varlen bidirectional attention.
#[derive(Debug)]
pub struct QwenNaViTTower<B: Backend>(VisionTowerCore<B>);

/// Concrete Pixtral / Mistral-Vision ViT tower with 2D Pixtral RoPE, Pre-RMSNorm, SwiGLU, and
/// block-diagonal multi-image bidirectional attention.
#[derive(Debug)]
pub struct PixtralVitTower<B: Backend>(VisionTowerCore<B>);

impl<B: Backend> Siglip2Tower<B> {
    /// Encodes `preprocessed` images into device-resident BF16 visual embeddings.
    ///
    /// # Errors
    ///
    /// Propagates validation or compute errors.
    pub fn encode_images(&self, preprocessed: &PreprocessedImages) -> Result<VisionEmbeddings<B>> {
        self.0.encode_images(preprocessed)
    }

    /// Borrows the tower configuration.
    #[must_use]
    pub const fn config(&self) -> &VisionTowerConfig {
        &self.0.config
    }

    /// Total weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.0.weights.memory_bytes
    }
}

impl<B: Backend> QwenNaViTTower<B> {
    /// Encodes `preprocessed` images into device-resident BF16 visual embeddings.
    ///
    /// # Errors
    ///
    /// Propagates validation or compute errors.
    pub fn encode_images(&self, preprocessed: &PreprocessedImages) -> Result<VisionEmbeddings<B>> {
        self.0.encode_images(preprocessed)
    }

    /// Borrows the tower configuration.
    #[must_use]
    pub const fn config(&self) -> &VisionTowerConfig {
        &self.0.config
    }

    /// Total weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.0.weights.memory_bytes
    }
}

impl<B: Backend> PixtralVitTower<B> {
    /// Encodes `preprocessed` images into device-resident BF16 visual embeddings.
    ///
    /// # Errors
    ///
    /// Propagates validation or compute errors.
    pub fn encode_images(&self, preprocessed: &PreprocessedImages) -> Result<VisionEmbeddings<B>> {
        self.0.encode_images(preprocessed)
    }

    /// Borrows the tower configuration.
    #[must_use]
    pub const fn config(&self) -> &VisionTowerConfig {
        &self.0.config
    }

    /// Total weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.0.weights.memory_bytes
    }
}

/// Static-dispatch shared Vision Transformer tower covering `SigLIP2`, `Qwen-NaViT`, and
/// `Pixtral-ViT` with zero `Box<dyn ...>` overhead and zero custom shaders.
#[derive(Debug)]
#[non_exhaustive]
pub enum VisionTower<B: Backend> {
    /// SigLIP / SigLIP2 tower.
    Siglip2(Siglip2Tower<B>),
    /// Qwen2.5-VL / Qwen3-VL NaViT tower.
    QwenNaViT(QwenNaViTTower<B>),
    /// Pixtral-ViT tower.
    PixtralVit(PixtralVitTower<B>),
}

impl<B: Backend> VisionTower<B> {
    /// Loads a [`VisionTower<B>`] from `dir` using an optional pre-loaded `tensa-ops` kernel
    /// library (`None` selects the safe CPU reference path for `DeviceKind::Cpu`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on config, weight, library, or allocation failures.
    pub fn load_from_dir_with_library(
        dev: Arc<B>,
        lib: Option<&B::Library>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let config = VisionTowerConfig::from_dir(dir)?;
        let arch = config.architecture;
        let core = VisionTowerCore::load(dev, lib, dir, config, default_quant)?;
        Ok(match arch {
            VisionArchitecture::Siglip2 => Self::Siglip2(Siglip2Tower(core)),
            VisionArchitecture::QwenNaViT => Self::QwenNaViT(QwenNaViTTower(core)),
            VisionArchitecture::PixtralVit => Self::PixtralVit(PixtralVitTower(core)),
        })
    }

    /// Loads a [`VisionTower<B>`] from `dir` onto any backend implementing [`VisionOpsBackend`]
    /// (`MetalContext` or `CudaContext`).
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    pub fn load_from_dir(dev: Arc<B>, dir: &Path, default_quant: LoadTimeQuantBits) -> Result<Self>
    where
        B: VisionOpsBackend,
    {
        B::load_vision_tower(dev, dir, default_quant)
    }

    /// Encodes `preprocessed` images into device-resident BF16 visual embeddings.
    ///
    /// # Errors
    ///
    /// Propagates validation or compute errors.
    pub fn encode_images(&self, preprocessed: &PreprocessedImages) -> Result<VisionEmbeddings<B>> {
        match self {
            Self::Siglip2(t) => t.encode_images(preprocessed),
            Self::QwenNaViT(t) => t.encode_images(preprocessed),
            Self::PixtralVit(t) => t.encode_images(preprocessed),
        }
    }

    /// Borrows the parsed [`VisionTowerConfig`].
    #[must_use]
    pub const fn config(&self) -> &VisionTowerConfig {
        match self {
            Self::Siglip2(t) => &t.0.config,
            Self::QwenNaViT(t) => &t.0.config,
            Self::PixtralVit(t) => &t.0.config,
        }
    }

    /// Borrows the compute backend device.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        match self {
            Self::Siglip2(t) => &t.0.dev,
            Self::QwenNaViT(t) => &t.0.dev,
            Self::PixtralVit(t) => &t.0.dev,
        }
    }

    /// Total weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        match self {
            Self::Siglip2(t) => t.memory_bytes(),
            Self::QwenNaViT(t) => t.memory_bytes(),
            Self::PixtralVit(t) => t.memory_bytes(),
        }
    }
}

enum ProjectorExecState<B: Backend> {
    Gpu {
        ops: VisionGpuOps<B>,
        scratch: Mutex<ProjectorScratch<B>>,
    },
    Cpu,
}

impl<B: Backend> fmt::Debug for ProjectorExecState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu { .. } => f.write_str("ProjectorExecState::Gpu"),
            Self::Cpu => f.write_str("ProjectorExecState::Cpu"),
        }
    }
}

/// Multimodal projector mapping vision tower hidden states (`Linear`, `Mlp2Layer`, or
/// `SpatialMergeMlp`) into the target LLM hidden dimension.
pub struct VisionProjector<B: Backend> {
    dev: Arc<B>,
    kind: VisionProjectorKind,
    weights: VisionProjectorWeights<B>,
    exec: ProjectorExecState<B>,
}

impl<B: Backend> fmt::Debug for VisionProjector<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionProjector")
            .field("device", &self.dev.device_name())
            .field("kind", &self.kind)
            .field("in_dim", &self.in_hidden_size())
            .field("out_dim", &self.out_hidden_size())
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> VisionProjector<B> {
    /// Loads a [`VisionProjector<B>`] from `dir` using an optional pre-loaded `tensa-ops` kernel
    /// library (`None` selects the CPU reference path for `DeviceKind::Cpu`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing/mismatched weights, invalid config, or allocation
    /// failure.
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_dir_with_library(
        dev: Arc<B>,
        lib: Option<&B::Library>,
        dir: &Path,
        kind: VisionProjectorKind,
        norm_kind: VisionNormKind,
        in_hidden_size: usize,
        out_hidden_size: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let loader =
            ModelWeightLoader::open_auto(Arc::clone(&dev), dir)?.with_default_quant(default_quant);
        let weights = VisionProjectorWeights::load(
            &loader,
            kind,
            norm_kind,
            in_hidden_size,
            out_hidden_size,
            default_quant,
        )?;
        let exec = match lib {
            Some(library) => {
                let ops = VisionGpuOps::from_library(dev.as_ref(), library)?;
                let scratch = ProjectorScratch::allocate(
                    dev.as_ref(),
                    weights.in_hidden_size(),
                    weights.mid_hidden_size(),
                    weights.out_hidden_size(),
                    256,
                )?;
                ProjectorExecState::Gpu {
                    ops,
                    scratch: Mutex::new(scratch),
                }
            }
            None => {
                if dev.caps().kind != DeviceKind::Cpu {
                    return Err(ModelKitError::InvalidConfig(
                        "GPU backend requires a loaded tensa-ops kernel library; call \
                         VisionProjector::load_from_dir or pass Some(lib)"
                            .to_owned(),
                    ));
                }
                ProjectorExecState::Cpu
            }
        };
        Ok(Self {
            dev,
            kind,
            weights,
            exec,
        })
    }

    /// Loads a [`VisionProjector<B>`] from `dir` onto any backend implementing
    /// [`VisionOpsBackend`].
    ///
    /// # Errors
    ///
    /// Propagates library loading, config, or weight loading errors.
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_dir(
        dev: Arc<B>,
        dir: &Path,
        kind: VisionProjectorKind,
        norm_kind: VisionNormKind,
        in_hidden_size: usize,
        out_hidden_size: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self>
    where
        B: VisionOpsBackend,
    {
        B::load_vision_projector(
            dev,
            dir,
            kind,
            norm_kind,
            in_hidden_size,
            out_hidden_size,
            default_quant,
        )
    }

    /// Projector architecture variant.
    #[must_use]
    pub const fn kind(&self) -> VisionProjectorKind {
        self.kind
    }

    /// Vision input hidden dimension per patch.
    #[must_use]
    pub fn in_hidden_size(&self) -> usize {
        self.weights.in_hidden_size()
    }

    /// Projected LLM output hidden dimension per token.
    #[must_use]
    pub fn out_hidden_size(&self) -> usize {
        self.weights.out_hidden_size()
    }

    /// Total weight footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes()
    }

    /// Projects device-resident [`VisionEmbeddings<B>`] into the LLM hidden dimension (also
    /// performing spatial merging and updating `grid_thw` / `cu_seqlens` when configured with
    /// [`VisionProjectorKind::SpatialMergeMlp`]).
    ///
    /// # Errors
    ///
    /// Propagates shape mismatch or compute errors.
    pub fn project(&self, embeddings: &VisionEmbeddings<B>) -> Result<VisionEmbeddings<B>> {
        if embeddings.hidden_size != self.in_hidden_size() {
            return Err(ModelKitError::InvalidInput(format!(
                "projector input hidden_size mismatch: got {}, expected {}",
                embeddings.hidden_size,
                self.in_hidden_size()
            )));
        }
        let (hidden_states, out_tokens) = match &self.exec {
            ProjectorExecState::Gpu { ops, scratch } => {
                let mut guard = scratch.lock().map_err(|_| {
                    ModelKitError::InvalidInput("projector scratch mutex poisoned".to_owned())
                })?;
                forward_projector_gpu(
                    self.dev.as_ref(),
                    ops,
                    &self.weights,
                    &mut guard,
                    &embeddings.hidden_states,
                    embeddings.num_tokens,
                )?
            }
            ProjectorExecState::Cpu => {
                let mut bytes = vec![0_u8; embeddings.num_tokens * embeddings.hidden_size * 2];
                self.dev
                    .read_device_bytes_at(&embeddings.hidden_states, 0, &mut bytes)?;
                let in_bf16: Vec<bf16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16::from_bits(u16::from_le_bytes(c)))
                    .collect();
                let (out_bf16, out_tok) = forward_projector_cpu(
                    self.dev.as_ref(),
                    &self.weights,
                    &in_bf16,
                    embeddings.num_tokens,
                )?;
                let bits: Vec<u16> = out_bf16.iter().map(|v| v.to_bits()).collect();
                (self.dev.device_buffer_from_slice(&bits)?, out_tok)
            }
        };

        let merge = match self.kind {
            VisionProjectorKind::SpatialMergeMlp {
                spatial_merge_size, ..
            } => spatial_merge_size,
            VisionProjectorKind::Linear | VisionProjectorKind::Mlp2Layer { .. } => 1,
        };
        let mut grid_thw = Vec::with_capacity(embeddings.grid_thw.len());
        let mut cu_seqlens = Vec::with_capacity(embeddings.grid_thw.len() + 1);
        cu_seqlens.push(0_u32);
        let mut running = 0_u32;
        for &[t, gh, gw] in &embeddings.grid_thw {
            let mh = gh / merge;
            let mw = gw / merge;
            grid_thw.push([t, mh, mw]);
            running = running.saturating_add(u32::try_from(t * mh * mw).unwrap_or(0));
            cu_seqlens.push(running);
        }

        Ok(VisionEmbeddings {
            hidden_states,
            num_tokens: out_tokens,
            hidden_size: self.out_hidden_size(),
            grid_thw,
            cu_seqlens,
        })
    }
}

/// Backend extension resolving the shared `tensa-ops` kernel library for
/// [`VisionTower::load_from_dir`] and [`VisionProjector::load_from_dir`].
pub trait VisionOpsBackend: Backend {
    /// Loads a [`VisionTower<Self>`] from `dir`.
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    fn load_vision_tower(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<VisionTower<Self>>;

    /// Loads a [`VisionProjector<Self>`] from `dir`.
    ///
    /// # Errors
    ///
    /// Propagates library loading, config, or weight loading errors.
    #[allow(clippy::too_many_arguments)]
    fn load_vision_projector(
        dev: Arc<Self>,
        dir: &Path,
        kind: VisionProjectorKind,
        norm_kind: VisionNormKind,
        in_hidden_size: usize,
        out_hidden_size: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<VisionProjector<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl VisionOpsBackend for tensa_metal::MetalContext {
    fn load_vision_tower(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<VisionTower<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        VisionTower::load_from_dir_with_library(dev, Some(lib.library()), dir, default_quant)
    }

    fn load_vision_projector(
        dev: Arc<Self>,
        dir: &Path,
        kind: VisionProjectorKind,
        norm_kind: VisionNormKind,
        in_hidden_size: usize,
        out_hidden_size: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<VisionProjector<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        VisionProjector::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            kind,
            norm_kind,
            in_hidden_size,
            out_hidden_size,
            default_quant,
        )
    }
}

#[cfg(feature = "cuda")]
impl VisionOpsBackend for tensa_cuda::CudaContext {
    fn load_vision_tower(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<VisionTower<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        VisionTower::load_from_dir_with_library(dev, Some(lib.library()), dir, default_quant)
    }

    fn load_vision_projector(
        dev: Arc<Self>,
        dir: &Path,
        kind: VisionProjectorKind,
        norm_kind: VisionNormKind,
        in_hidden_size: usize,
        out_hidden_size: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<VisionProjector<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        VisionProjector::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            kind,
            norm_kind,
            in_hidden_size,
            out_hidden_size,
            default_quant,
        )
    }
}
