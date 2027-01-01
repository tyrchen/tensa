//! Multi-format S3-DiT weight representation and auto-detecting checkpoint loader
//! (`clade:RFC-176`, `clade:DES-604`).
//!
//! Uses [`tensa_model_kit::ModelWeightLoader::open_auto`] to transparently load:
//! - Dense BF16 / F16 / F32 SafeTensors (plus MLX affine Q4/Q8 triplets)
//! - 2D Block-FP8 (`128x128` `F8_E4M3` + `scale_inv`) SafeTensors
//! - Native packed GGUF (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`)
#![forbid(unsafe_code)]

use std::{fmt, path::Path, sync::Arc};

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{
    Backend, BackendError, BlockFp8Weight, CommandList, DEFAULT_FP8_BLOCK_SIZE, DeviceBuffer,
};
use tensa_model_kit::{ModelWeightLoader, WeightSource};
use tensa_ops::{GgufWeight, SharedLinearWeight};

use crate::{
    config::ZImageConfig,
    error::{Result, ZImageError},
    ops::ZImageOps,
};

/// Multi-format 2D linear projection weight `[out_dim, in_dim]` supporting dense/MLX/Marlin,
/// 2D Block-FP8 (`128x128`), and native packed GGUF blocks with a single unified matmul dispatch.
pub enum ZImageLinear<B: Backend> {
    /// Dense BF16, MLX affine quantized (`Q4`–`Q8`), or CUDA Marlin tile-repacked weight.
    Dense(SharedLinearWeight<B>),
    /// 2D block-scaled FP8 (`F8_E4M3`) weight with per-block `scale_inv` grid.
    BlockFp8(BlockFp8Weight<B>),
    /// Native packed GGUF quantized weight (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_XS`, etc.).
    Gguf(GgufWeight<B>),
}

impl<B: Backend> fmt::Debug for ZImageLinear<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dense(w) => f.debug_tuple("ZImageLinear::Dense").field(w).finish(),
            Self::BlockFp8(w) => f.debug_tuple("ZImageLinear::BlockFp8").field(w).finish(),
            Self::Gguf(w) => f.debug_tuple("ZImageLinear::Gguf").field(w).finish(),
        }
    }
}

impl<B: Backend> ZImageLinear<B> {
    /// Logical `(out_dim, in_dim)` matrix dimensions.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        match self {
            Self::Dense(w) => w.dims(),
            Self::BlockFp8(w) => (w.out_dim as usize, w.in_dim as usize),
            Self::Gguf(w) => (w.out_dim as usize, w.in_dim as usize),
        }
    }

    /// Device memory bytes occupied by this linear projection weight.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Dense(w) => w.memory_bytes(),
            Self::BlockFp8(w) => w.memory_bytes(),
            Self::Gguf(w) => w.memory_bytes(),
        }
    }

    /// Encodes `out_bf16[m, out_dim] = x_bf16[m, in_dim] @ W^T (+ optional bias)` onto `enc`,
    /// dispatching cleanly through [`crate::ops::ZImageOps`] across CPU, Metal, and CUDA.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::Backend`] on unsupported weight/backend combinations or dispatch
    /// failures.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_matmul(
        &self,
        ops: &ZImageOps<B>,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        bias: Option<B::View<'_>>,
        out_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let (out_dim, _in_dim) = self.dims();
        let mut need_post_bias = bias.is_some();

        match self {
            Self::Dense(SharedLinearWeight::Bf16 {
                buf,
                out_dim: n,
                in_dim: k,
            }) => {
                ops.train.bf16_gemm_nt(
                    enc,
                    x_bf16,
                    buf.view(),
                    bias.map(B::reborrow),
                    B::reborrow(ops.dummy_bias_view()),
                    B::reborrow(out_bf16),
                    m,
                    *n,
                    *k,
                    ops.is_cuda(),
                )?;
                need_post_bias = false;
            }
            Self::Dense(SharedLinearWeight::Quant(q)) => {
                if let Some(qops) = &ops.quant {
                    let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
                        kernel: "ZImageLinear::encode_matmul",
                        reason: format!("m ({m}) exceeds u32::MAX"),
                    })?;
                    qops.linear_affine_quantized(
                        enc,
                        x_bf16,
                        q.as_view(),
                        B::reborrow(out_bf16),
                        m_u,
                    )?;
                } else {
                    ops.train.qmm_nt_bf16(
                        enc,
                        x_bf16,
                        q.as_view(),
                        B::reborrow(out_bf16),
                        m,
                        1.0,
                        0.0,
                    )?;
                }
            }
            Self::Dense(SharedLinearWeight::Marlin(mw)) => {
                let qops = ops
                    .quant
                    .as_ref()
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: "ZImageLinear::encode_matmul",
                        reason: "Marlin quantized weight requires SharedQuantOps on GPU".to_owned(),
                    })?;
                let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
                    kernel: "ZImageLinear::encode_matmul",
                    reason: format!("m ({m}) exceeds u32::MAX"),
                })?;
                qops.linear_marlin_affine(enc, x_bf16, mw.as_view(), B::reborrow(out_bf16), m_u)?;
            }
            Self::Dense(SharedLinearWeight::BlockFp8 { weight }) => {
                ops.gguf.linear_block_fp8_bf16(
                    enc,
                    x_bf16,
                    weight.as_view(),
                    B::reborrow(out_bf16),
                    m,
                )?;
            }
            Self::Dense(SharedLinearWeight::Gguf { weight }) => {
                ops.gguf.linear_gguf_bf16(
                    enc,
                    x_bf16,
                    weight.as_view(),
                    B::reborrow(out_bf16),
                    m,
                )?;
            }
            Self::Dense(SharedLinearWeight::NvFp4 { .. }) => {
                return Err(BackendError::InvalidArgs {
                    kernel: "ZImageLinear::encode_matmul",
                    reason: "NVFP4 weights are not supported by ZImageLinear::encode_matmul"
                        .to_owned(),
                }
                .into());
            }
            Self::BlockFp8(w) => {
                ops.gguf.linear_block_fp8_bf16(
                    enc,
                    x_bf16,
                    w.as_view(),
                    B::reborrow(out_bf16),
                    m,
                )?;
            }
            Self::Gguf(w) => {
                ops.gguf
                    .linear_gguf_bf16(enc, x_bf16, w.as_view(), B::reborrow(out_bf16), m)?;
            }
        }

        if need_post_bias && let Some(b) = bias {
            enc.barrier()?;
            ops.train.bias_add_rows_bf16(enc, out_bf16, b, m, out_dim)?;
        }
        Ok(())
    }
}

/// A [`ZImageLinear<B>`] paired with its optional 1D `[out_dim]` BF16 bias buffer.
#[derive(Debug)]
pub struct ZImageLinearLayer<B: Backend> {
    /// Underlying multi-format 2D projection weight.
    pub linear: ZImageLinear<B>,
    /// Optional 1D BF16 bias `[out_dim]`.
    pub bias: Option<B::Buffer>,
}

impl<B: Backend> ZImageLinearLayer<B> {
    /// Encodes `out = x @ W^T + bias` using [`ZImageLinear::encode_matmul`].
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn encode(
        &self,
        ops: &ZImageOps<B>,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        self.linear.encode_matmul(
            ops,
            enc,
            x_bf16,
            self.bias.as_ref().map(DeviceBuffer::view),
            out_bf16,
            m,
        )
    }

    /// Logical `(out_dim, in_dim)` dimensions.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        self.linear.dims()
    }

    /// Device memory bytes occupied by weight and optional bias.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.linear
            .memory_bytes()
            .saturating_add(self.bias.as_ref().map_or(0, DeviceBuffer::len_bytes))
    }
}

/// Number of `[dim]` modulation chunks emitted by a transformer block's `adaLN_modulation`
/// projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaLnChunks {
    /// Official `Z-Image-Turbo` 4-chunk layout: `[scale_msa, gate_msa, scale_mlp, gate_mlp]`
    /// (with zero shift).
    Four,
    /// Standard DiT 6-chunk layout: `[shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
    /// gate_mlp]`.
    Six,
}

impl AdaLnChunks {
    /// Number of `[dim]` slices emitted.
    #[must_use]
    pub const fn count(self) -> usize {
        match self {
            Self::Four => 4,
            Self::Six => 6,
        }
    }
}

/// Block-level AdaLN modulation linear projection (`adaln_embed_dim -> {4, 6} * dim`).
#[derive(Debug)]
pub struct ZImageAdaLnModulation<B: Backend> {
    /// Linear projection from `SiLU(t_emb)` to concatenated modulation vectors.
    pub proj: ZImageLinearLayer<B>,
    /// Chunk layout (`Four` or `Six`).
    pub chunks: AdaLnChunks,
}

impl<B: Backend> ZImageAdaLnModulation<B> {
    /// Device memory bytes occupied by this modulation projection.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.proj.memory_bytes()
    }
}

/// Two-layer sinusoidal timestep embedder (`freq_dim -> mid_dim -> adaln_embed_dim`).
#[derive(Debug)]
pub struct ZImageTimestepEmbedderWeights<B: Backend> {
    /// First linear projection `[mid_dim, freq_dim]`.
    pub mlp0: ZImageLinearLayer<B>,
    /// Second linear projection `[adaln_embed_dim, mid_dim]`.
    pub mlp2: ZImageLinearLayer<B>,
    /// Sinusoidal input embedding width.
    pub freq_dim: usize,
    /// Hidden width between `mlp0` and `mlp2`.
    pub mid_dim: usize,
    /// Output AdaLN conditioning width.
    pub out_dim: usize,
}

impl<B: Backend> ZImageTimestepEmbedderWeights<B> {
    /// Total device bytes occupied by timestep embedder weights.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.mlp0
            .memory_bytes()
            .saturating_add(self.mlp2.memory_bytes())
    }
}

/// Caption feature embedder (`RMSNorm(cap_feat_dim)` -> `Linear(cap_feat_dim -> dim)`).
#[derive(Debug)]
pub struct ZImageCaptionEmbedderWeights<B: Backend> {
    /// Optional pre-projection RMSNorm weight `[cap_feat_dim]`.
    pub norm: Option<B::Buffer>,
    /// Projection `[dim, cap_feat_dim]`.
    pub proj: ZImageLinearLayer<B>,
}

impl<B: Backend> ZImageCaptionEmbedderWeights<B> {
    /// Total device bytes occupied by caption embedder weights.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.proj
            .memory_bytes()
            .saturating_add(self.norm.as_ref().map_or(0, DeviceBuffer::len_bytes))
    }
}

/// Weights for one S3-DiT transformer block (`noise_refiner`, `context_refiner`, or main
/// `layers`).
#[derive(Debug)]
pub struct ZImageBlockWeights<B: Backend> {
    /// Optional AdaLN modulation projection (`Some` for `noise_refiner` and `layers`; `None` for
    /// unmodulated `context_refiner` blocks).
    pub adaln_modulation: Option<ZImageAdaLnModulation<B>>,
    /// Pre-attention RMSNorm weight `[dim]`.
    pub attention_norm1: B::Buffer,
    /// Optional post-attention Sandwich RMSNorm weight `[dim]`.
    pub attention_norm2: Option<B::Buffer>,
    /// Pre-FFN RMSNorm weight `[dim]`.
    pub ffn_norm1: B::Buffer,
    /// Optional post-FFN Sandwich RMSNorm weight `[dim]`.
    pub ffn_norm2: Option<B::Buffer>,
    /// Query projection `[n_heads * head_dim, dim]`.
    pub to_q: ZImageLinearLayer<B>,
    /// Key projection `[n_kv_heads * head_dim, dim]`.
    pub to_k: ZImageLinearLayer<B>,
    /// Value projection `[n_kv_heads * head_dim, dim]`.
    pub to_v: ZImageLinearLayer<B>,
    /// Attention output projection `[dim, n_heads * head_dim]`.
    pub to_out: ZImageLinearLayer<B>,
    /// Optional per-head Query RMSNorm weight `[head_dim]` (when `config.qk_norm`).
    pub norm_q: Option<B::Buffer>,
    /// Optional per-head Key RMSNorm weight `[head_dim]` (when `config.qk_norm`).
    pub norm_k: Option<B::Buffer>,
    /// SwiGLU gate projection `w1` (`[ffn_hidden_dim, dim]`).
    pub ffn_w1: ZImageLinearLayer<B>,
    /// SwiGLU up projection `w3` (`[ffn_hidden_dim, dim]`).
    pub ffn_w3: ZImageLinearLayer<B>,
    /// SwiGLU down projection `w2` (`[dim, ffn_hidden_dim]`).
    pub ffn_w2: ZImageLinearLayer<B>,
}

impl<B: Backend> ZImageBlockWeights<B> {
    /// Total device bytes occupied by this transformer block.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = self
            .adaln_modulation
            .as_ref()
            .map_or(0, ZImageAdaLnModulation::memory_bytes);
        total = total.saturating_add(self.attention_norm1.len_bytes());
        total = total.saturating_add(
            self.attention_norm2
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes),
        );
        total = total.saturating_add(self.ffn_norm1.len_bytes());
        total = total.saturating_add(self.ffn_norm2.as_ref().map_or(0, DeviceBuffer::len_bytes));
        total = total.saturating_add(self.to_q.memory_bytes());
        total = total.saturating_add(self.to_k.memory_bytes());
        total = total.saturating_add(self.to_v.memory_bytes());
        total = total.saturating_add(self.to_out.memory_bytes());
        total = total.saturating_add(self.norm_q.as_ref().map_or(0, DeviceBuffer::len_bytes));
        total = total.saturating_add(self.norm_k.as_ref().map_or(0, DeviceBuffer::len_bytes));
        total = total.saturating_add(self.ffn_w1.memory_bytes());
        total = total.saturating_add(self.ffn_w3.memory_bytes());
        total = total.saturating_add(self.ffn_w2.memory_bytes());
        total
    }
}

/// Final AdaLN + unpatchify projection head (`dim -> in_channels * patch_size^2`).
#[derive(Debug)]
pub struct ZImageFinalLayerWeights<B: Backend> {
    /// AdaLN modulation projection (`adaln_embed_dim -> dim` or `2 * dim`).
    pub adaln_modulation: ZImageLinearLayer<B>,
    /// `true` when `adaln_modulation` outputs `[shift, scale]` (`2 * dim`); `false` for
    /// scale-only `[scale]` (`dim`, Z-Image-Turbo default).
    pub has_shift: bool,
    /// Unpatchify output linear `[patch_dim, dim]`.
    pub linear: ZImageLinearLayer<B>,
}

impl<B: Backend> ZImageFinalLayerWeights<B> {
    /// Total device bytes occupied by final-layer weights.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.adaln_modulation
            .memory_bytes()
            .saturating_add(self.linear.memory_bytes())
    }
}

/// Complete device-resident weights for the `Tongyi-MAI/Z-Image-Turbo` S3-DiT backbone.
#[derive(Debug)]
pub struct ZImageTransformerWeights<B: Backend> {
    /// Validated architectural configuration.
    pub config: ZImageConfig,
    /// Timestep sinusoidal MLP embedder.
    pub t_embedder: ZImageTimestepEmbedderWeights<B>,
    /// Caption feature embedder (`cap_feat_dim -> dim`).
    pub cap_embedder: ZImageCaptionEmbedderWeights<B>,
    /// Patchified latent embedder (`patch_dim -> dim`).
    pub x_embedder: ZImageLinearLayer<B>,
    /// Image-patch refiner blocks (`n_refiner_layers`, AdaLN modulated).
    pub noise_refiner: Vec<ZImageBlockWeights<B>>,
    /// Text-context refiner blocks (`n_refiner_layers`, unmodulated).
    pub context_refiner: Vec<ZImageBlockWeights<B>>,
    /// Unified single-stream S3-DiT blocks (`n_layers`, AdaLN modulated).
    pub layers: Vec<ZImageBlockWeights<B>>,
    /// Final AdaLN + unpatchify projection head.
    pub final_layer: ZImageFinalLayerWeights<B>,
}

impl<B: Backend> ZImageTransformerWeights<B> {
    /// Opens a SafeTensors (BF16/F16/F32/Block-FP8/MLX-affine) or GGUF checkpoint at `path` via
    /// [`ModelWeightLoader::open_auto`] and loads all S3-DiT transformer weights onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on config validation failure, missing/mismatched tensors, or GPU
    /// allocation failure.
    pub fn load(dev: Arc<B>, path: &Path, config: ZImageConfig) -> Result<Self> {
        let loader = ModelWeightLoader::open_auto(dev, path)?;
        Self::load_from_loader(&loader, config)
    }

    /// Loads all S3-DiT transformer weights from an already-opened [`ModelWeightLoader<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on config validation failure, missing/mismatched tensors, or GPU
    /// upload failure.
    pub fn load_from_loader(loader: &ModelWeightLoader<B>, config: ZImageConfig) -> Result<Self> {
        config.validate()?;
        let dim = config.dim;
        let patch_dim = config.patch_dim()?;
        let ffn_dim = config.ffn_hidden_dim()?;
        let freq_dim = config.timestep_freq_dim();
        let mid_dim = config.timestep_mid_dim();
        let adaln_dim = config.adaln_embed_dim();
        let patch_key = format!("{}-{}", config.patch_size(), config.f_patch_size());

        let t_mlp0 = load_linear_candidates(
            loader,
            &["t_embedder.mlp.0", "time_embedder.mlp.0"],
            mid_dim,
            freq_dim,
        )?;
        let t_mlp2 = load_linear_candidates(
            loader,
            &["t_embedder.mlp.2", "time_embedder.mlp.2"],
            adaln_dim,
            mid_dim,
        )?;
        let t_embedder = ZImageTimestepEmbedderWeights {
            mlp0: t_mlp0,
            mlp2: t_mlp2,
            freq_dim,
            mid_dim,
            out_dim: adaln_dim,
        };

        let cap_norm =
            load_optional_norm_bf16(loader, "cap_embedder.0.weight", config.cap_feat_dim)?;
        let cap_proj = load_linear_candidates(
            loader,
            &["cap_embedder.1", "cap_embedder"],
            dim,
            config.cap_feat_dim,
        )?;
        let cap_embedder = ZImageCaptionEmbedderWeights {
            norm: cap_norm,
            proj: cap_proj,
        };

        let x_embed_key = format!("all_x_embedder.{patch_key}");
        let x_embedder = load_linear_candidates(
            loader,
            &[x_embed_key.as_str(), "x_embedder"],
            dim,
            patch_dim,
        )?;

        let mut noise_refiner = Vec::with_capacity(config.n_refiner_layers);
        for i in 0..config.n_refiner_layers {
            let prefix = format!("noise_refiner.{i}");
            noise_refiner.push(load_block(
                loader, &prefix, &config, ffn_dim, adaln_dim, true,
            )?);
        }

        let mut context_refiner = Vec::with_capacity(config.n_refiner_layers);
        for i in 0..config.n_refiner_layers {
            let prefix = format!("context_refiner.{i}");
            context_refiner.push(load_block(
                loader, &prefix, &config, ffn_dim, adaln_dim, false,
            )?);
        }

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let prefix = format!("layers.{i}");
            layers.push(load_block(
                loader, &prefix, &config, ffn_dim, adaln_dim, true,
            )?);
        }

        let final_prefix = format!("all_final_layer.{patch_key}");
        let final_layer = load_final_layer(loader, &final_prefix, dim, adaln_dim, patch_dim)?;

        Ok(Self {
            config,
            t_embedder,
            cap_embedder,
            x_embedder,
            noise_refiner,
            context_refiner,
            layers,
            final_layer,
        })
    }

    /// Total device memory footprint across all loaded S3-DiT tensors.
    #[must_use]
    pub fn total_memory_bytes(&self) -> usize {
        let mut total = self.t_embedder.memory_bytes();
        total = total.saturating_add(self.cap_embedder.memory_bytes());
        total = total.saturating_add(self.x_embedder.memory_bytes());
        for b in &self.noise_refiner {
            total = total.saturating_add(b.memory_bytes());
        }
        for b in &self.context_refiner {
            total = total.saturating_add(b.memory_bytes());
        }
        for b in &self.layers {
            total = total.saturating_add(b.memory_bytes());
        }
        total.saturating_add(self.final_layer.memory_bytes())
    }
}

fn load_unit_norm_bf16<B: Backend>(dev: &B, dim: usize) -> Result<B::Buffer> {
    let ones = vec![bf16::ONE; dim];
    Ok(dev.device_buffer_from_slice(&ones)?)
}

fn load_optional_norm_bf16<B: Backend>(
    loader: &ModelWeightLoader<B>,
    name: &str,
    dim: usize,
) -> Result<Option<B::Buffer>> {
    if !loader.contains(name) {
        return Ok(None);
    }
    Ok(Some(loader.load_norm_bf16(name, dim, false)?))
}

fn load_norm_or_unit<B: Backend>(
    loader: &ModelWeightLoader<B>,
    candidates: &[&str],
    dim: usize,
) -> Result<B::Buffer> {
    for &key in candidates {
        if loader.contains(key) {
            return Ok(loader.load_norm_bf16(key, dim, false)?);
        }
    }
    load_unit_norm_bf16(loader.dev().as_ref(), dim)
}

fn infer_fp8_block_size(dim: usize, scale_dim: usize) -> Result<usize> {
    if scale_dim == 0 || dim == 0 {
        return Err(ZImageError::InvalidConfig(format!(
            "invalid Block-FP8 dims: dim={dim}, scale_dim={scale_dim}"
        )));
    }
    let default_bs = DEFAULT_FP8_BLOCK_SIZE as usize;
    if dim.div_ceil(default_bs) == scale_dim {
        return Ok(default_bs);
    }
    let bs = dim.div_ceil(scale_dim);
    if bs == 0 || dim.div_ceil(bs) != scale_dim {
        return Err(ZImageError::InvalidConfig(format!(
            "cannot infer Block-FP8 block size for dim={dim}, scale_dim={scale_dim}"
        )));
    }
    Ok(bs)
}

fn load_linear_with_prefix<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<ZImageLinearLayer<B>> {
    let weight_key = format!("{prefix}.weight");
    let bias_key = format!("{prefix}.bias");
    let bias = loader.load_optional_bias_bf16(&bias_key, out_dim)?;

    let linear = match loader.source() {
        WeightSource::Gguf(repo) => {
            let resolved = if repo.contains(&weight_key) {
                weight_key.as_str()
            } else {
                prefix
            };
            if let Some(info) = repo.meta(resolved)
                && info.ggml_type.has_fused_gpu_kernel()
            {
                ZImageLinear::Gguf(loader.load_gguf_weight(resolved, out_dim, in_dim)?)
            } else {
                ZImageLinear::Dense(loader.load_linear_bf16(resolved, out_dim, in_dim)?)
            }
        }
        WeightSource::Safetensors(_) => {
            let fp8_scale_inv = format!("{prefix}.weight_scale_inv");
            let fp8_scale_alt = format!("{prefix}.scale_inv");
            let scale_key = if loader.contains(&fp8_scale_inv) {
                Some(fp8_scale_inv)
            } else if loader.contains(&fp8_scale_alt) {
                Some(fp8_scale_alt)
            } else {
                None
            };

            if let Some(meta) = loader.meta(&weight_key)
                && meta.dtype == StDtype::F8_E4M3
                && let Some(sk) = scale_key
            {
                let scale_shape = loader.tensor_shape(&sk).ok_or_else(|| {
                    ZImageError::InvalidInput(format!("missing shape for FP8 scale tensor '{sk}'"))
                })?;
                let (block_n, block_k) = match scale_shape.as_slice() {
                    [sn, sk_dim] => (
                        infer_fp8_block_size(out_dim, *sn)?,
                        infer_fp8_block_size(in_dim, *sk_dim)?,
                    ),
                    _ => {
                        return Err(ZImageError::InvalidInput(format!(
                            "Block-FP8 scale '{sk}' must be 2D, got {scale_shape:?}"
                        )));
                    }
                };
                ZImageLinear::BlockFp8(loader.load_block_fp8_weight(
                    &weight_key,
                    &sk,
                    out_dim,
                    in_dim,
                    block_n,
                    block_k,
                )?)
            } else {
                ZImageLinear::Dense(loader.load_linear(prefix, out_dim, in_dim, None, None)?)
            }
        }
        _ => ZImageLinear::Dense(loader.load_linear(prefix, out_dim, in_dim, None, None)?),
    };

    Ok(ZImageLinearLayer { linear, bias })
}

fn resolve_linear_prefix<'a, B: Backend>(
    loader: &ModelWeightLoader<B>,
    candidates: &[&'a str],
) -> Result<&'a str> {
    for &prefix in candidates {
        let w = format!("{prefix}.weight");
        if loader.contains(&w) || loader.contains(prefix) {
            return Ok(prefix);
        }
    }
    Err(ZImageError::InvalidInput(format!(
        "none of the candidate linear prefixes exist in checkpoint: {}",
        candidates.join(" | ")
    )))
}

fn load_linear_candidates<B: Backend>(
    loader: &ModelWeightLoader<B>,
    candidates: &[&str],
    out_dim: usize,
    in_dim: usize,
) -> Result<ZImageLinearLayer<B>> {
    let prefix = resolve_linear_prefix(loader, candidates)?;
    load_linear_with_prefix(loader, prefix, out_dim, in_dim)
}

fn load_block<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix: &str,
    config: &ZImageConfig,
    ffn_dim: usize,
    adaln_dim: usize,
    modulated: bool,
) -> Result<ZImageBlockWeights<B>> {
    let dim = config.dim;
    let head_dim = config.head_dim();
    let q_dim = config
        .n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| ZImageError::InvalidConfig("q_dim overflow".to_owned()))?;
    let kv_dim = config
        .n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| ZImageError::InvalidConfig("kv_dim overflow".to_owned()))?;

    let adaln_modulation = if modulated {
        let c0 = format!("{prefix}.adaLN_modulation.0");
        let c1 = format!("{prefix}.adaLN_modulation.1");
        let c2 = format!("{prefix}.adaLN_modulation");
        let resolved = resolve_linear_prefix(loader, &[c0.as_str(), c1.as_str(), c2.as_str()])?;
        let w_key = format!("{resolved}.weight");
        let shape = loader
            .tensor_shape(&w_key)
            .or_else(|| loader.tensor_shape(resolved))
            .ok_or_else(|| {
                ZImageError::InvalidInput(format!("missing shape for AdaLN '{resolved}'"))
            })?;
        let out_rows = shape.first().copied().unwrap_or(0);
        let four_dim = dim
            .checked_mul(4)
            .ok_or_else(|| ZImageError::InvalidConfig("4 * dim overflow".to_owned()))?;
        let six_dim = dim
            .checked_mul(6)
            .ok_or_else(|| ZImageError::InvalidConfig("6 * dim overflow".to_owned()))?;
        let chunks = if out_rows == four_dim {
            AdaLnChunks::Four
        } else if out_rows == six_dim {
            AdaLnChunks::Six
        } else {
            return Err(ZImageError::InvalidInput(format!(
                "AdaLN '{resolved}' output rows ({out_rows}) must be 4*dim ({four_dim}) or 6*dim \
                 ({six_dim})"
            )));
        };
        let proj = load_linear_with_prefix(loader, resolved, out_rows, adaln_dim)?;
        Some(ZImageAdaLnModulation { proj, chunks })
    } else {
        None
    };

    let attn_n1 = format!("{prefix}.attention_norm1.weight");
    let attn_n2 = format!("{prefix}.attention_norm2.weight");
    let ffn_n1 = format!("{prefix}.ffn_norm1.weight");
    let ffn_n2 = format!("{prefix}.ffn_norm2.weight");

    let attention_norm1 = load_norm_or_unit(loader, &[attn_n1.as_str()], dim)?;
    let attention_norm2 = load_optional_norm_bf16(loader, &attn_n2, dim)?;
    let ffn_norm1 = load_norm_or_unit(loader, &[ffn_n1.as_str()], dim)?;
    let ffn_norm2 = load_optional_norm_bf16(loader, &ffn_n2, dim)?;

    let to_q = load_linear_candidates(loader, &[&format!("{prefix}.attention.to_q")], q_dim, dim)?;
    let to_k = load_linear_candidates(loader, &[&format!("{prefix}.attention.to_k")], kv_dim, dim)?;
    let to_v = load_linear_candidates(loader, &[&format!("{prefix}.attention.to_v")], kv_dim, dim)?;
    let to_out = load_linear_candidates(
        loader,
        &[
            &format!("{prefix}.attention.to_out.0"),
            &format!("{prefix}.attention.to_out"),
        ],
        dim,
        q_dim,
    )?;

    let (norm_q, norm_k) = if config.qk_norm {
        let qk_q_key = format!("{prefix}.attention.norm_q.weight");
        let qk_k_key = format!("{prefix}.attention.norm_k.weight");
        (
            Some(load_norm_or_unit(loader, &[qk_q_key.as_str()], head_dim)?),
            Some(load_norm_or_unit(loader, &[qk_k_key.as_str()], head_dim)?),
        )
    } else {
        (None, None)
    };

    let ffn_w1 = load_linear_candidates(
        loader,
        &[&format!("{prefix}.feed_forward.w1")],
        ffn_dim,
        dim,
    )?;
    let ffn_w3 = load_linear_candidates(
        loader,
        &[&format!("{prefix}.feed_forward.w3")],
        ffn_dim,
        dim,
    )?;
    let ffn_w2 = load_linear_candidates(
        loader,
        &[&format!("{prefix}.feed_forward.w2")],
        dim,
        ffn_dim,
    )?;

    Ok(ZImageBlockWeights {
        adaln_modulation,
        attention_norm1,
        attention_norm2,
        ffn_norm1,
        ffn_norm2,
        to_q,
        to_k,
        to_v,
        to_out,
        norm_q,
        norm_k,
        ffn_w1,
        ffn_w3,
        ffn_w2,
    })
}

fn load_final_layer<B: Backend>(
    loader: &ModelWeightLoader<B>,
    primary_prefix: &str,
    dim: usize,
    adaln_dim: usize,
    patch_dim: usize,
) -> Result<ZImageFinalLayerWeights<B>> {
    let mod_c0 = format!("{primary_prefix}.adaLN_modulation.1");
    let mod_c1 = format!("{primary_prefix}.adaLN_modulation.0");
    let mod_c2 = format!("{primary_prefix}.adaLN_modulation");
    let mod_f0 = "final_layer.adaLN_modulation.1";
    let mod_f1 = "final_layer.adaLN_modulation.0";
    let mod_f2 = "final_layer.adaLN_modulation";
    let mod_prefix = resolve_linear_prefix(
        loader,
        &[
            mod_c0.as_str(),
            mod_c1.as_str(),
            mod_c2.as_str(),
            mod_f0,
            mod_f1,
            mod_f2,
        ],
    )?;
    let mod_w_key = format!("{mod_prefix}.weight");
    let shape = loader
        .tensor_shape(&mod_w_key)
        .or_else(|| loader.tensor_shape(mod_prefix))
        .ok_or_else(|| {
            ZImageError::InvalidInput(format!("missing shape for final AdaLN '{mod_prefix}'"))
        })?;
    let out_rows = shape.first().copied().unwrap_or(0);
    let two_dim = dim
        .checked_mul(2)
        .ok_or_else(|| ZImageError::InvalidConfig("2 * dim overflow".to_owned()))?;
    let has_shift = if out_rows == dim {
        false
    } else if out_rows == two_dim {
        true
    } else {
        return Err(ZImageError::InvalidInput(format!(
            "final AdaLN '{mod_prefix}' output rows ({out_rows}) must be dim ({dim}) or 2*dim \
             ({two_dim})"
        )));
    };
    let adaln_modulation = load_linear_with_prefix(loader, mod_prefix, out_rows, adaln_dim)?;

    let lin_c0 = format!("{primary_prefix}.linear");
    let linear = load_linear_candidates(
        loader,
        &[lin_c0.as_str(), "final_layer.linear"],
        patch_dim,
        dim,
    )?;

    Ok(ZImageFinalLayerWeights {
        adaln_modulation,
        has_shift,
        linear,
    })
}
