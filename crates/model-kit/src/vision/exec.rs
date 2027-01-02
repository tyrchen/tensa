//! Single-batch zero-sync GPU (`tensa-ops`) execution engine for [`super::VisionTower`] and
//! [`super::VisionProjector`].
//!
//! Uses pre-allocated reusable scratch buffers, concrete static dispatch (zero `Box<dyn ...>`),
//! zero D2H syncs inside the ViT block loop, and zero custom vision shaders — reusing
//! `SharedDenseBf16Ops`, `SharedQuantOps`, `SharedInferOps`, `SharedDiffusionOps`, and
//! `SharedMRoPeOps` directly.
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{
    Backend, BatchOptions, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement,
};
use tensa_ops::{
    ActivationDType, InferPagedAttnParams, MRoPeSectionSpec, SharedDenseBf16Ops,
    SharedDiffusionOps, SharedGgufOps, SharedInferOps, SharedLinearWeight, SharedMRoPeOps,
    SharedNvfpOps, SharedQuantOps, UnifiedLinearOps, build_vit_2d_positions,
};

use super::{
    config::{VisionArchitecture, VisionNormKind, VisionProjectorActivation, VisionTowerConfig},
    cpu_exec::interpolate_pos_embed_bf16,
    preprocess::PreprocessedImages,
    weights::{
        VisionLinear, VisionMlpWeights, VisionNormWeights, VisionProjectorWeights,
        VisionTowerWeights,
    },
};
use crate::error::{ModelKitError, Result};

/// Pre-compiled `tensa-ops` compute pipelines shared by [`super::VisionTower`] and
/// [`super::VisionProjector`].
pub(crate) struct VisionGpuOps<B: Backend> {
    pub(crate) dense: SharedDenseBf16Ops<B>,
    pub(crate) quant: SharedQuantOps<B>,
    pub(crate) infer: SharedInferOps<B>,
    pub(crate) diffusion: SharedDiffusionOps<B>,
    pub(crate) mrope: SharedMRoPeOps<B>,
    pub(crate) gguf: Option<SharedGgufOps<B>>,
    pub(crate) nvfp: Option<SharedNvfpOps<B>>,
    pub(crate) geglu_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for VisionGpuOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionGpuOps")
            .field("has_gguf", &self.gguf.is_some())
            .field("has_nvfp", &self.nvfp.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> VisionGpuOps<B> {
    pub(crate) fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        Ok(Self {
            dense: SharedDenseBf16Ops::from_library(dev, lib)?,
            quant: SharedQuantOps::from_library(dev, lib)?,
            infer: SharedInferOps::from_library(lib, ActivationDType::Bf16)?,
            diffusion: SharedDiffusionOps::from_library(lib)?,
            mrope: SharedMRoPeOps::from_library(lib)?,
            gguf: SharedGgufOps::from_library(lib).ok(),
            nvfp: SharedNvfpOps::from_library(dev, lib).ok(),
            geglu_bf16: lib.kernel("geglu_bf16")?,
        })
    }

    #[inline]
    pub(crate) fn unified_linear_ops(&self) -> UnifiedLinearOps<'_, B> {
        let mut uops = UnifiedLinearOps::new(&self.dense, &self.quant).with_infer(&self.infer);
        if let Some(ref g) = self.gguf {
            uops = uops.with_gguf(g);
        }
        if let Some(ref n) = self.nvfp {
            uops = uops.with_nvfp(n);
        }
        uops
    }

    pub(crate) fn linear_with_bias(
        &self,
        batch: &mut B::Batch,
        proj: &VisionLinear<B>,
        x: B::View<'_>,
        y: B::View<'_>,
        ones: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        let (out_dim, in_dim) = proj.weight.dims();
        if let (SharedLinearWeight::Bf16 { buf, .. }, Some(bias)) = (&proj.weight, &proj.bias) {
            self.dense.linear_bf16(
                batch,
                x,
                buf.view(),
                Some(bias.view()),
                y,
                m,
                in_dim,
                out_dim,
                true,
            )?;
            return Ok(());
        }
        let uops = self.unified_linear_ops();
        proj.weight
            .encode_forward_bf16(batch, &uops, x, B::reborrow(y), m)?;
        if let Some(ref b) = proj.bias {
            let ones_bytes = m.saturating_mul(out_dim).saturating_mul(2);
            self.diffusion.gated_residual_add_bf16(
                batch,
                B::reborrow(y),
                ones.subslice(0, ones_bytes)?,
                b.view(),
                y,
                m,
                out_dim,
                true,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_norm(
        &self,
        batch: &mut B::Batch,
        norm: &VisionNormWeights<B>,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        dim: usize,
        is_rmsnorm: bool,
        eps: f32,
    ) -> Result<()> {
        if is_rmsnorm && !norm.has_bias {
            self.dense
                .rmsnorm_bf16(batch, x, norm.weight.view(), y, rows, dim, eps)?;
        } else {
            self.diffusion.adaln_modulate_bf16(
                batch,
                x,
                norm.bias.view(),
                norm.scale_minus_one.view(),
                y,
                rows,
                dim,
                true,
                is_rmsnorm,
                eps,
            )?;
        }
        Ok(())
    }

    pub(crate) fn gelu_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        ones: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = u32::try_from(count)
            .map_err(|_| ModelKitError::InvalidInput("gelu count exceeds u32::MAX".into()))?;
        let ones_bytes = count.saturating_mul(2);
        batch.set_kernel(&self.geglu_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, ones.subslice(0, ones_bytes)?)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
        Ok(())
    }
}

/// Reusable pre-allocated GPU scratch arena for [`super::VisionTower`].
pub(crate) struct VisionScratch<B: Backend> {
    cap_patches: usize,
    patch_in: B::Buffer,
    pos_embed_tmp: B::Buffer,
    rope_pos3: B::Buffer,
    attn_slots: B::Buffer,
    attn_lens: B::Buffer,
    h: B::Buffer,
    norm_buf: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    proj_out: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    ones: B::Buffer,
}

impl<B: Backend> fmt::Debug for VisionScratch<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionScratch")
            .field("cap_patches", &self.cap_patches)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> VisionScratch<B> {
    pub(crate) fn allocate(dev: &B, cfg: &VisionTowerConfig, cap_patches: usize) -> Result<Self> {
        let cap = cap_patches.max(64);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let patch_dim = cfg.patch_dim();
        let p_bytes = cap.saturating_mul(patch_dim).saturating_mul(2).max(64);
        let h_bytes = cap.saturating_mul(h).saturating_mul(2).max(64);
        let i_bytes = cap.saturating_mul(inter).saturating_mul(2).max(64);
        let max_ones = cap.saturating_mul(h.max(inter)).max(32);
        let ones_bits = vec![bf16::from_f32(1.0).to_bits(); max_ones];

        Ok(Self {
            cap_patches: cap,
            patch_in: dev.alloc_buffer(p_bytes, Placement::Host)?,
            pos_embed_tmp: dev.alloc_buffer(h_bytes, Placement::Host)?,
            rope_pos3: dev.alloc_buffer(cap.saturating_mul(12).max(64), Placement::Host)?,
            attn_slots: dev.alloc_buffer(cap.saturating_mul(4).max(64), Placement::Host)?,
            attn_lens: dev.alloc_buffer(cap.saturating_mul(4).max(64), Placement::Host)?,
            h: dev.alloc_buffer(h_bytes, Placement::Device)?,
            norm_buf: dev.alloc_buffer(h_bytes, Placement::Device)?,
            q: dev.alloc_buffer(h_bytes, Placement::Device)?,
            k: dev.alloc_buffer(h_bytes, Placement::Device)?,
            v: dev.alloc_buffer(h_bytes, Placement::Device)?,
            attn_out: dev.alloc_buffer(h_bytes, Placement::Device)?,
            proj_out: dev.alloc_buffer(h_bytes, Placement::Device)?,
            gate: dev.alloc_buffer(i_bytes, Placement::Device)?,
            up: dev.alloc_buffer(i_bytes, Placement::Device)?,
            ones: dev.device_buffer_from_slice(&ones_bits)?,
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &VisionTowerConfig,
        total_patches: usize,
    ) -> Result<()> {
        if total_patches <= self.cap_patches {
            return Ok(());
        }
        let next = total_patches.next_power_of_two().max(self.cap_patches * 2);
        *self = Self::allocate(dev, cfg, next)?;
        Ok(())
    }
}

/// Reusable pre-allocated GPU scratch arena for [`super::VisionProjector`].
pub(crate) struct ProjectorScratch<B: Backend> {
    cap_tokens: usize,
    norm_buf: B::Buffer,
    mid_buf: B::Buffer,
    ones: B::Buffer,
}

impl<B: Backend> fmt::Debug for ProjectorScratch<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProjectorScratch")
            .field("cap_tokens", &self.cap_tokens)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> ProjectorScratch<B> {
    pub(crate) fn allocate(
        dev: &B,
        in_dim: usize,
        mid_dim: usize,
        out_dim: usize,
        cap_tokens: usize,
    ) -> Result<Self> {
        let cap = cap_tokens.max(64);
        let max_d = in_dim.max(mid_dim).max(out_dim);
        let norm_bytes = cap.saturating_mul(in_dim).saturating_mul(2).max(64);
        let mid_bytes = cap.saturating_mul(mid_dim).saturating_mul(2).max(64);
        let ones_bits = vec![bf16::from_f32(1.0).to_bits(); cap.saturating_mul(max_d).max(32)];
        Ok(Self {
            cap_tokens: cap,
            norm_buf: dev.alloc_buffer(norm_bytes, Placement::Device)?,
            mid_buf: dev.alloc_buffer(mid_bytes, Placement::Device)?,
            ones: dev.device_buffer_from_slice(&ones_bits)?,
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        dev: &B,
        in_dim: usize,
        mid_dim: usize,
        out_dim: usize,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.cap_tokens {
            return Ok(());
        }
        let next = tokens.next_power_of_two().max(self.cap_tokens * 2);
        *self = Self::allocate(dev, in_dim, mid_dim, out_dim, next)?;
        Ok(())
    }
}

/// Runs the complete vision transformer forward pass in a single GPU batch with zero D2H syncs
/// inside the block loop, returning a device-resident BF16 `[total_patches, hidden_size]` buffer.
pub(crate) fn forward_vision_gpu<B: Backend>(
    dev: &B,
    ops: &VisionGpuOps<B>,
    cfg: &VisionTowerConfig,
    weights: &VisionTowerWeights<B>,
    scratch: &mut VisionScratch<B>,
    input: &PreprocessedImages,
) -> Result<B::Buffer> {
    let n = input.total_patches;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let patch_dim = cfg.patch_dim();
    if n == 0 {
        return Err(ModelKitError::InvalidInput(
            "preprocessed images contain zero patches".to_owned(),
        ));
    }
    if input.patch_dim != patch_dim {
        return Err(ModelKitError::InvalidInput(format!(
            "patch_dim mismatch: input has {}, tower expects {patch_dim}",
            input.patch_dim
        )));
    }
    scratch.ensure_capacity(dev, cfg, n)?;

    let patch_bits: Vec<u16> = input
        .patches_f32
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    dev.write_device_slice(&mut scratch.patch_in, &patch_bits)?;

    // Determine whether learned pos_embed can be added directly from resident table or needs
    // 4-tap bilinear interpolation for dynamic resolution / multi-image packing.
    let use_interp_pos = if let Some(ref pe) = weights.pos_embed {
        let block_major =
            cfg.architecture == VisionArchitecture::QwenNaViT && cfg.spatial_merge_size > 1;
        let is_exact_native = !block_major
            && input.grid_thw.len() == 1
            && input.grid_thw[0] == [1, pe.base_side, pe.base_side];
        if is_exact_native {
            false
        } else {
            let interp = interpolate_pos_embed_bf16(
                pe,
                &input.grid_thw,
                cfg.spatial_merge_size,
                block_major,
            )?;
            let bits: Vec<u16> = interp.iter().map(|v| v.to_bits()).collect();
            dev.write_device_slice(&mut scratch.pos_embed_tmp, &bits)?;
            true
        }
    } else {
        false
    };

    // Upload 2D RoPE coordinates once before the single GPU batch.
    let rope_spec = if let Some(theta) = cfg.rope_theta {
        let (spec, merge) = match cfg.architecture {
            VisionArchitecture::QwenNaViT => (
                MRoPeSectionSpec::vit_2d(cfg.head_dim, theta),
                cfg.spatial_merge_size,
            ),
            VisionArchitecture::PixtralVit => {
                (MRoPeSectionSpec::pixtral_2d(cfg.head_dim, theta), 1)
            }
            VisionArchitecture::Siglip2 => (MRoPeSectionSpec::vit_2d(cfg.head_dim, theta), 1),
        };
        let pos_ids = build_vit_2d_positions(&input.grid_thw, merge)?;
        dev.write_device_slice(&mut scratch.rope_pos3, &pos_ids)?;
        Some(spec)
    } else {
        None
    };

    // Prepare O(N) varlen bidirectional attention slot/len tables across all segments in
    // cu_seqlens.
    let mut max_seg_len = 0_usize;
    let mut lens = vec![0_u32; n];
    for win in input.cu_seqlens.windows(2) {
        let start = win[0] as usize;
        let end = win[1] as usize;
        let seg_len = end.saturating_sub(start);
        max_seg_len = max_seg_len.max(seg_len);
        let seg_u32 = u32::try_from(seg_len)
            .map_err(|_| ModelKitError::InvalidInput("segment length exceeds u32".into()))?;
        for slot in &mut lens[start..end] {
            *slot = seg_u32;
        }
    }
    let slots: Vec<u32> = (0..max_seg_len)
        .map(|i| u32::try_from(i).unwrap_or(0))
        .collect();
    dev.write_device_slice(&mut scratch.attn_slots, &slots)?;
    dev.write_device_slice(&mut scratch.attn_lens, &lens)?;

    let p_bytes = n.saturating_mul(patch_dim).saturating_mul(2);
    let h_bytes = n.saturating_mul(h).saturating_mul(2);
    let i_bytes = n.saturating_mul(inter).saturating_mul(2);
    let h_elems = n.saturating_mul(h);
    let i_elems = n.saturating_mul(inter);
    let n_heads_u32 = u32::try_from(cfg.num_attention_heads)
        .map_err(|_| ModelKitError::InvalidConfig("num_attention_heads exceeds u32".into()))?;
    let head_dim_u32 = u32::try_from(cfg.head_dim)
        .map_err(|_| ModelKitError::InvalidConfig("head_dim exceeds u32".into()))?;
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0_f32 / (cfg.head_dim as f32).sqrt();
    let is_rms = cfg.norm.is_rmsnorm();
    let norm_eps = cfg.norm.eps();

    let out_buf = dev.alloc_buffer(h_bytes.max(64), Placement::Device)?;

    // Single GPU command batch for the entire ViT forward pass (zero D2H syncs inside blocks).
    let mut batch = dev.begin(BatchOptions::default())?;

    ops.linear_with_bias(
        &mut batch,
        &weights.patch_embed,
        scratch.patch_in.slice(0, p_bytes)?,
        scratch.h.slice(0, h_bytes)?,
        scratch.ones.view(),
        n,
    )?;

    if let Some(ref pe) = weights.pos_embed {
        let pe_view = if use_interp_pos {
            scratch.pos_embed_tmp.slice(0, h_bytes)?
        } else {
            pe.device_bf16.slice(0, h_bytes)?
        };
        ops.dense.add_scaled_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            pe_view,
            scratch.h.slice(0, h_bytes)?,
            1.0,
            h_elems,
        )?;
    }

    if let Some(ref pn) = weights.pre_norm {
        ops.apply_norm(
            &mut batch,
            pn,
            scratch.h.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            n,
            h,
            is_rms,
            norm_eps,
        )?;
    }

    for blk in &weights.blocks {
        ops.apply_norm(
            &mut batch,
            &blk.norm1,
            scratch.h.slice(0, h_bytes)?,
            scratch.norm_buf.slice(0, h_bytes)?,
            n,
            h,
            is_rms,
            norm_eps,
        )?;
        let norm_view = scratch.norm_buf.slice(0, h_bytes)?;

        ops.linear_with_bias(
            &mut batch,
            &blk.q_proj,
            norm_view,
            scratch.q.slice(0, h_bytes)?,
            scratch.ones.view(),
            n,
        )?;
        ops.linear_with_bias(
            &mut batch,
            &blk.k_proj,
            norm_view,
            scratch.k.slice(0, h_bytes)?,
            scratch.ones.view(),
            n,
        )?;
        ops.linear_with_bias(
            &mut batch,
            &blk.v_proj,
            norm_view,
            scratch.v.slice(0, h_bytes)?,
            scratch.ones.view(),
            n,
        )?;

        if let Some(spec) = rope_spec {
            let pos_view = scratch.rope_pos3.slice(0, n.saturating_mul(12))?;
            ops.mrope.encode_mrope_bf16(
                &mut batch,
                scratch.q.slice(0, h_bytes)?,
                pos_view,
                scratch.q.slice(0, h_bytes)?,
                n,
                cfg.num_attention_heads,
                cfg.head_dim,
                spec,
            )?;
            ops.mrope.encode_mrope_bf16(
                &mut batch,
                scratch.k.slice(0, h_bytes)?,
                pos_view,
                scratch.k.slice(0, h_bytes)?,
                n,
                cfg.num_attention_heads,
                cfg.head_dim,
                spec,
            )?;
        }

        // Varlen cu_seqlens / block-diagonal bidirectional multi-image self-attention.
        for win in input.cu_seqlens.windows(2) {
            let start = win[0] as usize;
            let end = win[1] as usize;
            let seg_len = end.saturating_sub(start);
            if seg_len == 0 {
                continue;
            }
            let off_b = start.saturating_mul(h).saturating_mul(2);
            let len_b = seg_len.saturating_mul(h).saturating_mul(2);
            let seg_u32 = u32::try_from(seg_len)
                .map_err(|_| ModelKitError::InvalidInput("segment length exceeds u32".into()))?;
            ops.infer.paged_gqa_attn(
                &mut batch,
                scratch.q.slice(off_b, len_b)?,
                scratch.k.slice(off_b, len_b)?,
                scratch.v.slice(off_b, len_b)?,
                scratch.attn_slots.slice(0, seg_len.saturating_mul(4))?,
                scratch
                    .attn_lens
                    .slice(start.saturating_mul(4), seg_len.saturating_mul(4))?,
                scratch.attn_out.slice(off_b, len_b)?,
                InferPagedAttnParams {
                    m: seg_u32,
                    n_heads: n_heads_u32,
                    n_kv: n_heads_u32,
                    head_dim: head_dim_u32,
                    max_seq_stride: 0,
                    scale,
                },
            )?;
        }

        ops.linear_with_bias(
            &mut batch,
            &blk.o_proj,
            scratch.attn_out.slice(0, h_bytes)?,
            scratch.proj_out.slice(0, h_bytes)?,
            scratch.ones.view(),
            n,
        )?;
        ops.dense.add_scaled_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            scratch.proj_out.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            1.0,
            h_elems,
        )?;

        ops.apply_norm(
            &mut batch,
            &blk.norm2,
            scratch.h.slice(0, h_bytes)?,
            scratch.norm_buf.slice(0, h_bytes)?,
            n,
            h,
            is_rms,
            norm_eps,
        )?;
        let mlp_in = scratch.norm_buf.slice(0, h_bytes)?;

        match &blk.mlp {
            VisionMlpWeights::Gelu { fc1, fc2 } => {
                ops.linear_with_bias(
                    &mut batch,
                    fc1,
                    mlp_in,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.ones.view(),
                    n,
                )?;
                ops.gelu_bf16(
                    &mut batch,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.ones.view(),
                    scratch.gate.slice(0, i_bytes)?,
                    i_elems,
                )?;
                ops.linear_with_bias(
                    &mut batch,
                    fc2,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.proj_out.slice(0, h_bytes)?,
                    scratch.ones.view(),
                    n,
                )?;
            }
            VisionMlpWeights::SwiGlu {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                ops.linear_with_bias(
                    &mut batch,
                    gate_proj,
                    mlp_in,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.ones.view(),
                    n,
                )?;
                ops.linear_with_bias(
                    &mut batch,
                    up_proj,
                    mlp_in,
                    scratch.up.slice(0, i_bytes)?,
                    scratch.ones.view(),
                    n,
                )?;
                ops.dense.swiglu_bf16(
                    &mut batch,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.up.slice(0, i_bytes)?,
                    scratch.gate.slice(0, i_bytes)?,
                    i_elems,
                )?;
                ops.linear_with_bias(
                    &mut batch,
                    down_proj,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.proj_out.slice(0, h_bytes)?,
                    scratch.ones.view(),
                    n,
                )?;
            }
        }

        ops.dense.add_scaled_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            scratch.proj_out.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            1.0,
            h_elems,
        )?;
    }

    if let Some(ref pn) = weights.post_norm {
        ops.apply_norm(
            &mut batch,
            pn,
            scratch.h.slice(0, h_bytes)?,
            out_buf.slice(0, h_bytes)?,
            n,
            h,
            is_rms,
            norm_eps,
        )?;
    } else {
        ops.dense.add_scaled_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            out_buf.slice(0, h_bytes)?,
            0.0,
            h_elems,
        )?;
    }

    batch.commit_and_wait()?;
    Ok(out_buf)
}

/// Runs [`super::VisionProjector`] directly on a device-resident BF16 vision buffer in a single
/// GPU batch, returning `(out_buf, out_tokens)`.
pub(crate) fn forward_projector_gpu<B: Backend>(
    dev: &B,
    ops: &VisionGpuOps<B>,
    weights: &VisionProjectorWeights<B>,
    scratch: &mut ProjectorScratch<B>,
    input_buf: &B::Buffer,
    num_tokens: usize,
) -> Result<(B::Buffer, usize)> {
    if num_tokens == 0 {
        return Err(ModelKitError::InvalidInput(
            "projector input must have num_tokens > 0".to_owned(),
        ));
    }
    let in_dim = weights.in_hidden_size();
    let mid_dim = weights.mid_hidden_size();
    let out_dim = weights.out_hidden_size();
    scratch.ensure_capacity(dev, in_dim, mid_dim, out_dim, num_tokens)?;

    let in_bytes = num_tokens.saturating_mul(in_dim).saturating_mul(2);
    let mut batch = dev.begin(BatchOptions::default())?;

    let (out_buf, out_tokens) = match weights {
        VisionProjectorWeights::Linear { proj } => {
            let out_bytes = num_tokens.saturating_mul(out_dim).saturating_mul(2);
            let out_buf = dev.alloc_buffer(out_bytes.max(64), Placement::Device)?;
            ops.linear_with_bias(
                &mut batch,
                proj,
                input_buf.slice(0, in_bytes)?,
                out_buf.slice(0, out_bytes)?,
                scratch.ones.view(),
                num_tokens,
            )?;
            (out_buf, num_tokens)
        }
        VisionProjectorWeights::Mlp2Layer {
            fc1,
            fc2,
            activation,
        } => {
            let mid_bytes = num_tokens.saturating_mul(mid_dim).saturating_mul(2);
            let out_bytes = num_tokens.saturating_mul(out_dim).saturating_mul(2);
            let out_buf = dev.alloc_buffer(out_bytes.max(64), Placement::Device)?;
            ops.linear_with_bias(
                &mut batch,
                fc1,
                input_buf.slice(0, in_bytes)?,
                scratch.mid_buf.slice(0, mid_bytes)?,
                scratch.ones.view(),
                num_tokens,
            )?;
            apply_proj_act_gpu(
                ops,
                &mut batch,
                scratch.mid_buf.slice(0, mid_bytes)?,
                scratch.ones.view(),
                num_tokens.saturating_mul(mid_dim),
                *activation,
            )?;
            ops.linear_with_bias(
                &mut batch,
                fc2,
                scratch.mid_buf.slice(0, mid_bytes)?,
                out_buf.slice(0, out_bytes)?,
                scratch.ones.view(),
                num_tokens,
            )?;
            (out_buf, num_tokens)
        }
        VisionProjectorWeights::SpatialMergeMlp {
            norm,
            norm_kind,
            post_shuffle_norm,
            fc1,
            fc2,
            spatial_merge_size,
            activation,
        } => {
            let m2 = spatial_merge_size * spatial_merge_size;
            if !num_tokens.is_multiple_of(m2) {
                return Err(ModelKitError::InvalidInput(format!(
                    "SpatialMergeMlp input tokens ({num_tokens}) not divisible by merge^2 ({m2})"
                )));
            }
            let merged_tokens = num_tokens / m2;
            let merged_in_dim = in_dim * m2;
            let mid_bytes = merged_tokens.saturating_mul(mid_dim).saturating_mul(2);
            let out_bytes = merged_tokens.saturating_mul(out_dim).saturating_mul(2);
            let out_buf = dev.alloc_buffer(out_bytes.max(64), Placement::Device)?;

            let fc1_in = if let Some(n) = norm {
                let is_rms = matches!(norm_kind, VisionNormKind::RmsNorm { .. });
                let eps = norm_kind.eps();
                if *post_shuffle_norm {
                    ops.apply_norm(
                        &mut batch,
                        n,
                        input_buf.slice(0, in_bytes)?,
                        scratch.norm_buf.slice(0, in_bytes)?,
                        merged_tokens,
                        merged_in_dim,
                        is_rms,
                        eps,
                    )?;
                } else {
                    ops.apply_norm(
                        &mut batch,
                        n,
                        input_buf.slice(0, in_bytes)?,
                        scratch.norm_buf.slice(0, in_bytes)?,
                        num_tokens,
                        in_dim,
                        is_rms,
                        eps,
                    )?;
                }
                scratch.norm_buf.slice(0, in_bytes)?
            } else {
                input_buf.slice(0, in_bytes)?
            };

            // Zero-copy 2x2 spatial merge: patches are already in block-major order so [N, H]
            // has the exact byte layout of [N / m^2, H * m^2].
            ops.linear_with_bias(
                &mut batch,
                fc1,
                fc1_in,
                scratch.mid_buf.slice(0, mid_bytes)?,
                scratch.ones.view(),
                merged_tokens,
            )?;
            apply_proj_act_gpu(
                ops,
                &mut batch,
                scratch.mid_buf.slice(0, mid_bytes)?,
                scratch.ones.view(),
                merged_tokens.saturating_mul(mid_dim),
                *activation,
            )?;
            ops.linear_with_bias(
                &mut batch,
                fc2,
                scratch.mid_buf.slice(0, mid_bytes)?,
                out_buf.slice(0, out_bytes)?,
                scratch.ones.view(),
                merged_tokens,
            )?;
            (out_buf, merged_tokens)
        }
    };

    batch.commit_and_wait()?;
    Ok((out_buf, out_tokens))
}

fn apply_proj_act_gpu<B: Backend>(
    ops: &VisionGpuOps<B>,
    batch: &mut B::Batch,
    buf: B::View<'_>,
    ones: B::View<'_>,
    count: usize,
    act: VisionProjectorActivation,
) -> Result<()> {
    match act {
        VisionProjectorActivation::Gelu => ops.gelu_bf16(batch, buf, ones, buf, count),
        VisionProjectorActivation::Silu => {
            ops.dense.silu_bf16(batch, buf, buf, count)?;
            Ok(())
        }
    }
}
