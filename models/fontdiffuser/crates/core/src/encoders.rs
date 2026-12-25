//! Pure-Rust GPU `ContentEncoder` and `StyleEncoder` for FontDiffuser (`clade:DES-491`).

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{SharedVisionOps, VisionActivation};

use crate::{
    error::Result,
    weights::{GpuConv2d, WeightStore},
};

/// Shared 2-conv + 1x1-shortcut residual downsampling block (`DBlock` in CG-GAN / FontDiffuser).
#[derive(Debug)]
struct GpuDBlock<B: Backend> {
    conv1: GpuConv2d<B>,
    conv2: GpuConv2d<B>,
    conv_sc: GpuConv2d<B>,
    preactivation: bool,
}

impl<B: Backend> GpuDBlock<B> {
    fn load(dev: &B, store: &WeightStore, prefix: &str, preactivation: bool) -> Result<Self> {
        Ok(Self {
            conv1: GpuConv2d::load_sn(dev, store, &format!("{prefix}.conv1"), 1, 1)?,
            conv2: GpuConv2d::load_sn(dev, store, &format!("{prefix}.conv2"), 1, 1)?,
            conv_sc: GpuConv2d::load_sn(dev, store, &format!("{prefix}.conv_sc"), 1, 0)?,
            preactivation,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        dev: &B,
        ops: &SharedVisionOps<B>,
        x: &B::Buffer,
        batch: usize,
        h: usize,
        w: usize,
        col_buf: &B::Buffer,
        gemm_buf: &B::Buffer,
    ) -> Result<(B::Buffer, usize, usize)> {
        let c_in = self.conv1.c_in;
        let c_out = self.conv2.c_out;
        let hw = h * w;
        let h_out = h / 2;
        let w_out = w / 2;
        let hw_out = h_out * w_out;

        let act_x = if self.preactivation {
            let buf = dev.alloc_buffer(batch * c_in * hw * 4, Placement::Device)?;
            let mut b = dev.begin_batch()?;
            ops.activation_f32(
                &mut b,
                x.view(),
                buf.view(),
                batch * c_in * hw,
                VisionActivation::Relu,
            )?;
            b.commit_and_wait()?;
            Some(buf)
        } else {
            None
        };

        let h1 = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let h2 = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let h_down = dev.alloc_buffer(batch * c_out * hw_out * 4, Placement::Device)?;
        let sc_out = dev.alloc_buffer(batch * c_out * hw_out * 4, Placement::Device)?;
        let out = dev.alloc_buffer(batch * c_out * hw_out * 4, Placement::Device)?;

        // Main branch: conv1 -> relu -> conv2 -> avg_pool2d(2)
        let mut cmd = dev.begin_batch()?;
        let x_in_view = act_x.as_ref().map_or_else(|| x.view(), DeviceBuffer::view);
        self.conv1.forward(
            ops,
            &mut cmd,
            x_in_view,
            h1.view(),
            col_buf.view(),
            gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::Relu,
        )?;
        self.conv2.forward(
            ops,
            &mut cmd,
            h1.view(),
            h2.view(),
            col_buf.view(),
            gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ops.avg_pool2d_2x2_f32(&mut cmd, h2.view(), h_down.view(), batch, c_out, h, w)?;

        // Shortcut branch depends on `preactivation` (keep temp buffers alive past
        // commit_and_wait):
        // - preactivation == true : conv_sc(x) -> avg_pool2d(2)
        // - preactivation == false: avg_pool2d(2)(x) -> conv_sc
        let _sc_tmp = if self.preactivation {
            let sc_hi = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
            self.conv_sc.forward(
                ops,
                &mut cmd,
                x.view(),
                sc_hi.view(),
                col_buf.view(),
                gemm_buf.view(),
                batch,
                h,
                w,
                VisionActivation::None,
            )?;
            ops.avg_pool2d_2x2_f32(&mut cmd, sc_hi.view(), sc_out.view(), batch, c_out, h, w)?;
            sc_hi
        } else {
            let x_down = dev.alloc_buffer(batch * c_in * hw_out * 4, Placement::Device)?;
            ops.avg_pool2d_2x2_f32(&mut cmd, x.view(), x_down.view(), batch, c_in, h, w)?;
            self.conv_sc.forward(
                ops,
                &mut cmd,
                x_down.view(),
                sc_out.view(),
                col_buf.view(),
                gemm_buf.view(),
                batch,
                h_out,
                w_out,
                VisionActivation::None,
            )?;
            x_down
        };

        ops.add_scaled_f32(
            &mut cmd,
            h_down.view(),
            sc_out.view(),
            out.view(),
            batch * c_out * hw_out,
            1.0,
            1.0,
        )?;
        cmd.commit_and_wait()?;
        drop(_sc_tmp);
        Ok((out, h_out, w_out))
    }
}

/// FontDiffuser 3-stage `ContentEncoder` (`96 -> 48 -> 24 -> 12`, channels `3 -> 64 -> 128 ->
/// 256`).
#[derive(Debug)]
pub struct ContentEncoder<B: Backend> {
    blocks: Vec<GpuDBlock<B>>,
}

/// Multi-scale feature pyramid emitted by [`ContentEncoder::forward`].
#[derive(Debug)]
pub struct ContentFeatures<B: Backend> {
    /// Ordered feature list `[x_in(3,96), b0(64,48), b1(128,24), b2(256,12), b2_final(256,12)]`
    /// matching `c_res.append(cf)` in `s9_common.py` (`index 1 -> 64@48, index 2 -> 128@24, index
    /// 3 -> 256@12`).
    pub pyramid: Vec<(B::Buffer, usize, usize, usize)>,
}

impl<B: Backend> ContentEncoder<B> {
    /// Loads `content.blocks.{0,1,2}.0` onto `dev`.
    ///
    /// # Errors
    ///
    /// Propagates missing tensor or GPU upload errors.
    pub fn load(dev: &B, store: &WeightStore) -> Result<Self> {
        let mut blocks = Vec::with_capacity(3);
        for i in 0..3 {
            blocks.push(GpuDBlock::load(
                dev,
                store,
                &format!("content.blocks.{i}.0"),
                i > 0,
            )?);
        }
        Ok(Self { blocks })
    }

    /// Runs `ContentEncoder` on NCHW `x: [B, 3, 96, 96]` and returns the 4-level residual pyramid
    /// (`[0]: 3@96`, `[1]: 64@48`, `[2]: 128@24`, `[3]: 256@12`, `[4]: 256@12` alias).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &B,
        ops: &SharedVisionOps<B>,
        x: &B::Buffer,
        batch: usize,
        res: usize,
        col_buf: &B::Buffer,
        gemm_buf: &B::Buffer,
    ) -> Result<ContentFeatures<B>> {
        // Copy input so pyramid owns all buffers cleanly.
        let n_in = batch * 3 * res * res;
        let x_copy = dev.alloc_buffer(n_in * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        ops.add_scaled_f32(&mut cmd, x.view(), x.view(), x_copy.view(), n_in, 1.0, 0.0)?;
        cmd.commit_and_wait()?;

        let mut pyramid = Vec::with_capacity(5);
        pyramid.push((x_copy, 3, res, res));

        let mut cur_h = res;
        let mut cur_w = res;
        for blk in &self.blocks {
            let (prev_buf, _, _, _) = pyramid.last().ok_or_else(|| {
                crate::error::FontDiffuserError::InvalidArg("empty pyramid".to_owned())
            })?;
            let (next_buf, nh, nw) =
                blk.forward(dev, ops, prev_buf, batch, cur_h, cur_w, col_buf, gemm_buf)?;
            cur_h = nh;
            cur_w = nw;
            pyramid.push((next_buf, blk.conv2.c_out, cur_h, cur_w));
        }

        // In Python: `residual_features` holds `[x, b0, b1, b2]` and caller appends `cf (= b2)`.
        let (last_buf, lc, lh, lw) = pyramid.last().ok_or_else(|| {
            crate::error::FontDiffuserError::InvalidArg("empty pyramid".to_owned())
        })?;
        let n_last = batch * (*lc) * (*lh) * (*lw);
        let cf_copy = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let mut cmd2 = dev.begin_batch()?;
        ops.add_scaled_f32(
            &mut cmd2,
            last_buf.view(),
            last_buf.view(),
            cf_copy.view(),
            n_last,
            1.0,
            0.0,
        )?;
        cmd2.commit_and_wait()?;
        pyramid.push((cf_copy, *lc, *lh, *lw));

        Ok(ContentFeatures { pyramid })
    }
}

/// FontDiffuser 5-stage `StyleEncoder` (`96 -> 48 -> 24 -> 12 -> 6 -> 3`, output `[B, 1024, 3,
/// 3]`).
#[derive(Debug)]
pub struct StyleEncoder<B: Backend> {
    blocks: Vec<GpuDBlock<B>>,
    final_conv: GpuConv2d<B>,
}

impl<B: Backend> StyleEncoder<B> {
    /// Loads `style.blocks.{0..4}.0` and `style.blocks.5.2` (1x1 conv after InstanceNorm2d+ReLU).
    ///
    /// # Errors
    ///
    /// Propagates missing tensor or GPU upload errors.
    pub fn load(dev: &B, store: &WeightStore) -> Result<Self> {
        let mut blocks = Vec::with_capacity(5);
        for i in 0..5 {
            blocks.push(GpuDBlock::load(
                dev,
                store,
                &format!("style.blocks.{i}.0"),
                i > 0,
            )?);
        }
        let final_conv = GpuConv2d::load(dev, store, "style.blocks.5.2", 1, 0)?;
        Ok(Self { blocks, final_conv })
    }

    /// Runs `StyleEncoder` on NCHW `x: [B, 3, 96, 96]` and returns `style_emd: [B, 1024, 3, 3]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &B,
        ops: &SharedVisionOps<B>,
        x: &B::Buffer,
        batch: usize,
        res: usize,
        col_buf: &B::Buffer,
        gemm_buf: &B::Buffer,
    ) -> Result<(B::Buffer, usize, usize, usize)> {
        let mut cur_buf: Option<B::Buffer> = None;
        let mut h = res;
        let mut w = res;
        let mut c = 3_usize;

        for blk in &self.blocks {
            let inp = cur_buf.as_ref().unwrap_or(x);
            let (next_buf, nh, nw) = blk.forward(dev, ops, inp, batch, h, w, col_buf, gemm_buf)?;
            cur_buf = Some(next_buf);
            h = nh;
            w = nw;
            c = blk.conv2.c_out;
        }
        let feat = cur_buf.ok_or_else(|| {
            crate::error::FontDiffuserError::InvalidArg("style encoder has no blocks".to_owned())
        })?;

        // FontDiffuser's `StyleEncoder.forward` appends `last_layer` (`InstanceNorm2d -> ReLU ->
        // Conv1x1`) to `self.blocks`, executes it inside the `for blocklist in self.blocks` loop,
        // and then invokes `h = self.blocks[-1](h)` a second time. Apply `last_layer` twice for
        // exact checkpoint parity.
        let norm_buf = dev.alloc_buffer(batch * c * h * w * 4, Placement::Device)?;
        let mid_buf = dev.alloc_buffer(batch * c * h * w * 4, Placement::Device)?;
        let out_buf = dev.alloc_buffer(batch * c * h * w * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        for pass in 0..2 {
            let src = if pass == 0 {
                feat.view()
            } else {
                mid_buf.view()
            };
            let dst = if pass == 0 {
                mid_buf.view()
            } else {
                out_buf.view()
            };
            ops.group_norm_f32(
                &mut cmd,
                src,
                None,
                None,
                norm_buf.view(),
                batch,
                c,
                h * w,
                c, // InstanceNorm2d == GroupNorm with num_groups == channels, affine == false
                1e-5,
                VisionActivation::Relu,
            )?;
            self.final_conv.forward(
                ops,
                &mut cmd,
                norm_buf.view(),
                dst,
                col_buf.view(),
                gemm_buf.view(),
                batch,
                h,
                w,
                VisionActivation::None,
            )?;
        }
        cmd.commit_and_wait()?;
        Ok((out_buf, c, h, w))
    }
}
