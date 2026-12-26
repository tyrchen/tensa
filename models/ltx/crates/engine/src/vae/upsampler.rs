//! Pure-Metal FP32 `SpatialLatentUpsampler` (x2 spatial resolution in latent space) matching
//! `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` (`clade:DES-419`).

use std::{path::Path, sync::Arc};

use crate::{
    core::VideoLatentShape,
    metal_runtime::{MetalBuffer, MetalContext, MetalResidencySet, SafetensorsReader, VaeMetalOps},
    vae::VaeError,
};

#[derive(Debug)]
struct Conv3dLayer {
    weight: MetalBuffer,
    bias: MetalBuffer,
    c_in: usize,
    c_out: usize,
}

impl Conv3dLayer {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
    ) -> Result<Self, VaeError> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let info = reader
            .tensor_info(&w_key)
            .ok_or_else(|| VaeError::Config(format!("missing '{w_key}'")))?;
        if info.shape.len() != 5 {
            return Err(VaeError::Config(format!(
                "expected 5D conv3d weight for '{w_key}', got {:?}",
                info.shape
            )));
        }
        let weight = reader.load_f32_tensor(ctx, &w_key)?;
        let bias = reader.load_f32_tensor(ctx, &b_key)?;
        res.add_buffer(&weight);
        res.add_buffer(&bias);
        Ok(Self {
            weight,
            bias,
            c_out: info.shape[0],
            c_in: info.shape[1],
        })
    }
}

#[derive(Debug)]
struct GroupNormLayer {
    weight: MetalBuffer,
    bias: MetalBuffer,
    num_groups: usize,
}

impl GroupNormLayer {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, VaeError> {
        let weight = reader.load_f32_tensor(ctx, &format!("{prefix}.weight"))?;
        let bias = reader.load_f32_tensor(ctx, &format!("{prefix}.bias"))?;
        res.add_buffer(&weight);
        res.add_buffer(&bias);
        let num_groups = if channels.is_multiple_of(32) { 32 } else { 1 };
        Ok(Self {
            weight,
            bias,
            num_groups,
        })
    }
}

#[derive(Debug)]
struct ResBlock3d {
    conv1: Conv3dLayer,
    norm1: GroupNormLayer,
    conv2: Conv3dLayer,
    norm2: GroupNormLayer,
}

impl ResBlock3d {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
    ) -> Result<Self, VaeError> {
        let conv1 = Conv3dLayer::load(ctx, reader, res, &format!("{prefix}.conv1"))?;
        let norm1 =
            GroupNormLayer::load(ctx, reader, res, &format!("{prefix}.norm1"), conv1.c_out)?;
        let conv2 = Conv3dLayer::load(ctx, reader, res, &format!("{prefix}.conv2"))?;
        let norm2 =
            GroupNormLayer::load(ctx, reader, res, &format!("{prefix}.norm2"), conv2.c_out)?;
        Ok(Self {
            conv1,
            norm1,
            conv2,
            norm2,
        })
    }

    fn forward(
        &self,
        ctx: &MetalContext,
        ops: &VaeMetalOps,
        x: &MetalBuffer,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<MetalBuffer, VaeError> {
        let c = self.conv1.c_out;
        let spatial = t * h * w;
        let elems = c * spatial;
        let h1 = ctx.alloc_buffer(elems * 4)?;
        let h2 = ctx.alloc_buffer(elems * 4)?;
        let b = ctx.begin_batch()?;
        ops.conv3d(
            &b,
            x.as_slice(),
            &self.conv1.weight,
            Some(&self.conv1.bias),
            h1.as_slice(),
            self.conv1.c_in,
            self.conv1.c_out,
            t,
            h,
            w,
            (3, 3, 3),
            false,
        )?;
        ops.barrier(&b);
        ops.group_norm(
            &b,
            h1.as_slice(),
            &self.norm1.weight,
            &self.norm1.bias,
            h1.as_slice(),
            c,
            spatial,
            self.norm1.num_groups,
            1e-5,
        )?;
        ops.barrier(&b);
        ops.silu_f32(&b, h1.as_slice(), h1.as_slice(), elems)?;
        ops.barrier(&b);
        ops.conv3d(
            &b,
            h1.as_slice(),
            &self.conv2.weight,
            Some(&self.conv2.bias),
            h2.as_slice(),
            self.conv2.c_in,
            self.conv2.c_out,
            t,
            h,
            w,
            (3, 3, 3),
            false,
        )?;
        ops.barrier(&b);
        ops.group_norm(
            &b,
            h2.as_slice(),
            &self.norm2.weight,
            &self.norm2.bias,
            h2.as_slice(),
            c,
            spatial,
            self.norm2.num_groups,
            1e-5,
        )?;
        ops.barrier(&b);
        ops.add_f32(&b, h2.as_slice(), x.as_slice(), h2.as_slice(), elems)?;
        ops.barrier(&b);
        ops.silu_f32(&b, h2.as_slice(), h2.as_slice(), elems)?;
        b.commit_and_wait()?;
        Ok(h2)
    }
}

/// 2x Spatial Latent Upsampler for Stage-1 -> Stage-2 refinement.
pub struct SpatialLatentUpsampler {
    ctx: Arc<MetalContext>,
    ops: Arc<VaeMetalOps>,
    in_channels: usize,
    mid_channels: usize,
    initial_conv: Conv3dLayer,
    initial_norm: GroupNormLayer,
    res_blocks: Vec<ResBlock3d>,
    upsample_conv_w: MetalBuffer,
    upsample_conv_b: MetalBuffer,
    post_res_blocks: Vec<ResBlock3d>,
    final_conv: Conv3dLayer,
    residency: MetalResidencySet,
}

impl std::fmt::Debug for SpatialLatentUpsampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpatialLatentUpsampler")
            .field("in_channels", &self.in_channels)
            .field("mid_channels", &self.mid_channels)
            .field("blocks_per_stage", &self.res_blocks.len())
            .finish()
    }
}

impl Drop for SpatialLatentUpsampler {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&self.residency);
    }
}

impl SpatialLatentUpsampler {
    /// Loads `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` onto Metal GPU.
    ///
    /// # Errors
    /// Returns [`VaeError`] if tensors are missing or invalid.
    pub fn load(
        ctx: Arc<MetalContext>,
        ops: Arc<VaeMetalOps>,
        path: &Path,
    ) -> Result<Self, VaeError> {
        let reader = SafetensorsReader::open_file(path)?;
        let mut residency = ctx.new_residency_set(128)?;

        let initial_conv = Conv3dLayer::load(&ctx, &reader, &mut residency, "initial_conv")?;
        let in_channels = initial_conv.c_in;
        let mid_channels = initial_conv.c_out;
        let initial_norm =
            GroupNormLayer::load(&ctx, &reader, &mut residency, "initial_norm", mid_channels)?;

        let mut res_blocks = Vec::new();
        for i in 0..16 {
            let p = format!("res_blocks.{i}");
            if !reader.contains(&format!("{p}.conv1.weight")) {
                break;
            }
            res_blocks.push(ResBlock3d::load(&ctx, &reader, &mut residency, &p)?);
        }

        let upsample_conv_w = reader.load_f32_tensor(&ctx, "upsampler.0.weight")?;
        let upsample_conv_b = reader.load_f32_tensor(&ctx, "upsampler.0.bias")?;
        residency.add_buffer(&upsample_conv_w);
        residency.add_buffer(&upsample_conv_b);

        let mut post_res_blocks = Vec::new();
        for i in 0..16 {
            let p = format!("post_upsample_res_blocks.{i}");
            if !reader.contains(&format!("{p}.conv1.weight")) {
                break;
            }
            post_res_blocks.push(ResBlock3d::load(&ctx, &reader, &mut residency, &p)?);
        }

        let final_conv = Conv3dLayer::load(&ctx, &reader, &mut residency, "final_conv")?;

        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            ops,
            in_channels,
            mid_channels,
            initial_conv,
            initial_norm,
            res_blocks,
            upsample_conv_w,
            upsample_conv_b,
            post_res_blocks,
            final_conv,
            residency,
        })
    }

    /// Upsamples Stage-1 video latent `[C, T, H, W]` (FP32) to `[C, T, 2*H, 2*W]` (FP32).
    ///
    /// # Errors
    /// Returns [`VaeError`] on shape mismatch or Metal execution error.
    pub fn upsample(
        &self,
        latent_cthw: &[f32],
        shape: VideoLatentShape,
    ) -> Result<(Vec<f32>, VideoLatentShape), VaeError> {
        let (c, t, h, w) = (shape.channels, shape.frames, shape.height, shape.width);
        if c != self.in_channels || latent_cthw.len() != c * t * h * w {
            return Err(VaeError::Config(format!(
                "upsampler input mismatch: len={} for [{c},{t},{h},{w}]",
                latent_cthw.len()
            )));
        }

        let x_in = self.ctx.buffer_from_slice(latent_cthw)?;
        let spatial1 = t * h * w;
        let mid_elems1 = self.mid_channels * spatial1;
        let mut cur = self.ctx.alloc_buffer(mid_elems1 * 4)?;

        {
            let b = self.ctx.begin_batch()?;
            self.ops.conv3d(
                &b,
                x_in.as_slice(),
                &self.initial_conv.weight,
                Some(&self.initial_conv.bias),
                cur.as_slice(),
                self.in_channels,
                self.mid_channels,
                t,
                h,
                w,
                (3, 3, 3),
                false,
            )?;
            self.ops.barrier(&b);
            self.ops.group_norm(
                &b,
                cur.as_slice(),
                &self.initial_norm.weight,
                &self.initial_norm.bias,
                cur.as_slice(),
                self.mid_channels,
                spatial1,
                self.initial_norm.num_groups,
                1e-5,
            )?;
            self.ops.barrier(&b);
            self.ops
                .silu_f32(&b, cur.as_slice(), cur.as_slice(), mid_elems1)?;
            b.commit_and_wait()?;
        }

        for blk in &self.res_blocks {
            cur = blk.forward(&self.ctx, &self.ops, &cur, t, h, w)?;
        }

        // Per-frame 2D conv (`[mid_c, T, H, W]` -> permute to `[T, mid_c, H, W]`, conv2d -> `[T,
        // 4*mid_c, H, W]`, back to `[4*mid_c, T, H, W]` -> DepthToSpace(1, 2, 2) -> `[mid_c, T, 2H,
        // 2W]`).
        let cur_host: Vec<f32> = cur.read_vec(0, mid_elems1)?;
        let mut tchw = vec![0.0_f32; mid_elems1];
        for ci in 0..self.mid_channels {
            for ti in 0..t {
                let src = (ci * t + ti) * (h * w);
                let dst = (ti * self.mid_channels + ci) * (h * w);
                tchw[dst..dst + h * w].copy_from_slice(&cur_host[src..src + h * w]);
            }
        }
        let tchw_buf = self.ctx.buffer_from_slice(&tchw)?;
        let up_tchw_buf = self
            .ctx
            .alloc_buffer(t * (self.mid_channels * 4) * h * w * 4)?;
        {
            let b = self.ctx.begin_batch()?;
            self.ops.conv2d(
                &b,
                tchw_buf.as_slice(),
                &self.upsample_conv_w,
                Some(&self.upsample_conv_b),
                up_tchw_buf.as_slice(),
                t,
                self.mid_channels,
                self.mid_channels * 4,
                h,
                w,
                (3, 3),
                false,
            )?;
            b.commit_and_wait()?;
        }

        let up_tchw: Vec<f32> = up_tchw_buf.read_vec(0, t * self.mid_channels * 4 * h * w)?;
        let mut up_cthw = vec![0.0_f32; self.mid_channels * 4 * spatial1];
        for ti in 0..t {
            for ci in 0..(self.mid_channels * 4) {
                let src = (ti * self.mid_channels * 4 + ci) * (h * w);
                let dst = (ci * t + ti) * (h * w);
                up_cthw[dst..dst + h * w].copy_from_slice(&up_tchw[src..src + h * w]);
            }
        }
        let up_cthw_buf = self.ctx.buffer_from_slice(&up_cthw)?;
        let (h2, w2) = (h * 2, w * 2);
        let cur2 = self.ctx.alloc_buffer(self.mid_channels * t * h2 * w2 * 4)?;
        {
            let b = self.ctx.begin_batch()?;
            self.ops.depth_to_space_3d(
                &b,
                up_cthw_buf.as_slice(),
                cur2.as_slice(),
                self.mid_channels,
                t,
                h,
                w,
                (1, 2, 2),
                false,
            )?;
            b.commit_and_wait()?;
        }

        let mut cur_hi = cur2;
        for blk in &self.post_res_blocks {
            cur_hi = blk.forward(&self.ctx, &self.ops, &cur_hi, t, h2, w2)?;
        }

        let out_buf = self.ctx.alloc_buffer(self.in_channels * t * h2 * w2 * 4)?;
        {
            let b = self.ctx.begin_batch()?;
            self.ops.conv3d(
                &b,
                cur_hi.as_slice(),
                &self.final_conv.weight,
                Some(&self.final_conv.bias),
                out_buf.as_slice(),
                self.mid_channels,
                self.in_channels,
                t,
                h2,
                w2,
                (3, 3, 3),
                false,
            )?;
            b.commit_and_wait()?;
        }

        let out_shape = VideoLatentShape {
            batch: shape.batch,
            channels: self.in_channels,
            frames: t,
            height: h2,
            width: w2,
        };
        Ok((out_buf.read_vec(0, out_shape.numel())?, out_shape))
    }
}
