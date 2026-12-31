//! Weight-loading helpers for [`crate::vae::GpuStreamingCausalVae3d`].
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::SafetensorsRepo;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{GpuLinear, MovieRollGpu, SharedBuffer},
};

/// 3x3x3 causal convolution stored as a BF16 `[c_out, 27 * c_in]` [`GpuLinear`], with optional
/// per-output-channel OCP FP8 E4M3 weights + scales for SM89+/SM120 Tensor Core decoding
/// (`clade:DES-592` §5).
#[derive(Debug)]
pub(crate) struct GpuCausalConv3d {
    pub(crate) c_in: usize,
    pub(crate) c_out: usize,
    pub(crate) linear: GpuLinear,
    /// Optional `(w_fp8_u8, w_scales_f32)` on SM89+/SM120 when `c_in % 64 == 0 && c_out % 2 == 0`.
    #[cfg(feature = "cuda")]
    pub(crate) fp8_weights: Option<(SharedBuffer, SharedBuffer)>,
    /// Sequential index into [`crate::vae::DecoderStreamState::conv_caches`] (`None` for encoder).
    pub(crate) cache_idx: Option<usize>,
}

/// 1x1x1 pointwise convolution stored as a BF16 `[c_out, c_in]` [`GpuLinear`].
#[derive(Debug)]
pub(crate) struct GpuPointwiseConv3d {
    pub(crate) linear: GpuLinear,
}

#[derive(Debug)]
pub(crate) struct GpuResnetBlock {
    pub(crate) c_in: usize,
    pub(crate) c_out: usize,
    pub(crate) norm1: SharedBuffer,
    pub(crate) conv1: GpuCausalConv3d,
    pub(crate) norm2: SharedBuffer,
    pub(crate) conv2: GpuCausalConv3d,
    pub(crate) nin_shortcut: Option<GpuPointwiseConv3d>,
}

#[derive(Debug)]
pub(crate) struct GpuCausalAttnBlock {
    pub(crate) c_dim: usize,
    pub(crate) norm: SharedBuffer,
    pub(crate) q: GpuPointwiseConv3d,
    pub(crate) k: GpuPointwiseConv3d,
    pub(crate) v: GpuPointwiseConv3d,
    pub(crate) proj_out: GpuPointwiseConv3d,
}

pub(crate) fn has_norm_key(repo: &SafetensorsRepo, prefix: &str) -> bool {
    repo.contains(&format!("{prefix}.gamma")) || repo.contains(&format!("{prefix}.weight"))
}

pub(crate) fn has_conv_key(repo: &SafetensorsRepo, prefix: &str) -> bool {
    repo.contains(&format!("{prefix}.conv.weight")) || repo.contains(&format!("{prefix}.weight"))
}

pub(crate) fn load_norm(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
) -> Result<SharedBuffer> {
    let key = if repo.contains(&format!("{prefix}.gamma")) {
        format!("{prefix}.gamma")
    } else {
        format!("{prefix}.weight")
    };
    gpu.load_bf16_tensor(repo, &key)
}

pub(crate) fn load_conv3d(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
    cache_idx: Option<usize>,
) -> Result<GpuCausalConv3d> {
    let (w_key, b_key) = if repo.contains(&format!("{prefix}.conv.weight")) {
        (
            format!("{prefix}.conv.weight"),
            format!("{prefix}.conv.bias"),
        )
    } else {
        (format!("{prefix}.weight"), format!("{prefix}.bias"))
    };
    let meta = repo
        .meta(&w_key)
        .ok_or_else(|| MovieRollError::Weight(format!("missing VAE conv `{w_key}`")))?;
    if meta.shape.len() != 5 {
        return Err(MovieRollError::Weight(format!(
            "expected 5D Conv3d weight for `{w_key}`, got {:?}",
            meta.shape
        )));
    }
    let c_out = meta.shape[0];
    let c_in = meta.shape[1];
    let kt = meta.shape[2];
    let kh = meta.shape[3];
    let kw = meta.shape[4];
    if (kt, kh, kw) != (3, 3, 3) {
        return Err(MovieRollError::Weight(format!(
            "expected 3x3x3 kernel for `{w_key}`, got ({kt},{kh},{kw})"
        )));
    }

    let w_f32 = repo.load_f32_vec(&w_key)?;
    let mut perm = vec![0u16; c_out * 27 * c_in];
    for oc in 0..c_out {
        for ci in 0..c_in {
            for k in 0..27 {
                let src = ((oc * c_in + ci) * 27) + k;
                let dst = (oc * 27 + k) * c_in + ci;
                if let (Some(&v), Some(slot)) = (w_f32.get(src), perm.get_mut(dst)) {
                    *slot = bf16::from_f32(v).to_bits();
                }
            }
        }
    }
    let w_bytes: Vec<u8> = perm.iter().flat_map(|u| u.to_le_bytes()).collect();
    let bias_bytes = if repo.contains(&b_key) {
        let b_f32 = repo.load_f32_vec(&b_key)?;
        let bytes: Vec<u8> = b_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        Some(bytes)
    } else {
        None
    };
    let linear =
        GpuLinear::from_bf16_bytes(gpu, c_out, 27 * c_in, &w_bytes, bias_bytes.as_deref())?;
    #[cfg(feature = "cuda")]
    let fp8_weights = if gpu.supports_cuda_fp8_tensor_cores()
        && c_in.is_multiple_of(64)
        && c_out.is_multiple_of(2)
    {
        let row_len = 27 * c_in;
        let mut w_fp8 = vec![0u8; c_out * row_len];
        let mut scales = vec![0.0_f32; c_out];
        for (oc, scale_slot) in scales.iter_mut().enumerate() {
            let mut row_max = 0.0_f32;
            for ci in 0..c_in {
                for k in 0..27 {
                    let src = ((oc * c_in + ci) * 27) + k;
                    let v = w_f32.get(src).copied().unwrap_or(0.0).abs();
                    if v > row_max {
                        row_max = v;
                    }
                }
            }
            let sc = if row_max <= 1e-12 {
                0.0_f32
            } else {
                row_max / tensa_core::F8E4M3_MAX
            };
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            *scale_slot = sc;
            for ci in 0..c_in {
                for k in 0..27 {
                    let src = ((oc * c_in + ci) * 27) + k;
                    let dst = (oc * 27 + k) * c_in + ci;
                    let v = w_f32.get(src).copied().unwrap_or(0.0);
                    if let Some(slot) = w_fp8.get_mut(dst) {
                        *slot = tensa_core::f32_to_f8e4m3(v * inv);
                    }
                }
            }
        }
        let w_buf = gpu.buffer_from_slice(&w_fp8)?;
        let s_buf = gpu.buffer_from_slice(&scales)?;
        Some((w_buf, s_buf))
    } else {
        None
    };
    Ok(GpuCausalConv3d {
        c_in,
        c_out,
        linear,
        #[cfg(feature = "cuda")]
        fp8_weights,
        cache_idx,
    })
}

pub(crate) fn load_pointwise_conv3d(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
) -> Result<GpuPointwiseConv3d> {
    let base = if repo.contains(&format!("{prefix}.conv.weight")) {
        format!("{prefix}.conv")
    } else {
        prefix.to_owned()
    };
    let w_key = format!("{base}.weight");
    let meta = repo
        .meta(&w_key)
        .ok_or_else(|| MovieRollError::Weight(format!("missing pointwise conv `{w_key}`")))?;
    let c_out = meta.shape.first().copied().unwrap_or(0);
    let c_in = meta.shape.get(1).copied().unwrap_or(0);
    let linear = gpu.load_gpu_linear_from_repo(repo, &base, c_out, c_in, false)?;
    Ok(GpuPointwiseConv3d { linear })
}

pub(crate) fn load_resnet(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
    next_cache: &mut dyn FnMut() -> Option<usize>,
) -> Result<GpuResnetBlock> {
    let norm1 = load_norm(gpu, repo, &format!("{prefix}.norm1"))?;
    let conv1 = load_conv3d(gpu, repo, &format!("{prefix}.conv1"), next_cache())?;
    let norm2 = load_norm(gpu, repo, &format!("{prefix}.norm2"))?;
    let conv2 = load_conv3d(gpu, repo, &format!("{prefix}.conv2"), next_cache())?;
    let nin_shortcut = if has_conv_key(repo, &format!("{prefix}.nin_shortcut")) {
        Some(load_pointwise_conv3d(
            gpu,
            repo,
            &format!("{prefix}.nin_shortcut"),
        )?)
    } else {
        None
    };
    if nin_shortcut.is_none() && conv1.c_in != conv2.c_out {
        return Err(MovieRollError::Weight(format!(
            "VAE resnet `{prefix}` changes channels ({} -> {}) without `nin_shortcut`",
            conv1.c_in, conv2.c_out
        )));
    }
    Ok(GpuResnetBlock {
        c_in: conv1.c_in,
        c_out: conv2.c_out,
        norm1,
        conv1,
        norm2,
        conv2,
        nin_shortcut,
    })
}

pub(crate) fn load_attn(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
) -> Result<GpuCausalAttnBlock> {
    let norm = load_norm(gpu, repo, &format!("{prefix}.norm"))?;
    let q = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.q"))?;
    let k = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.k"))?;
    let v = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.v"))?;
    let proj_out = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.proj_out"))?;
    let c_dim = q.linear.in_features;
    if c_dim == 0 || c_dim > 1024 {
        return Err(MovieRollError::InvalidConfig(format!(
            "VAE attention `{prefix}` c_dim ({c_dim}) must be in 1..=1024"
        )));
    }
    Ok(GpuCausalAttnBlock {
        c_dim,
        norm,
        q,
        k,
        v,
        proj_out,
    })
}
