//! Differentiable `StyleEncoder` with Rank-`r` LoRA forward & backward (`clade:DES-491`).

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{SharedVisionOps, SharedVisionTrainOps, VisionActivation};

use crate::{
    error::Result,
    train::lora::{LoraBank, TrainConv2d, TrainScratch},
    weights::WeightStore,
};

#[derive(Debug)]
struct TrainDBlock<B: Backend> {
    conv1: TrainConv2d<B>,
    conv2: TrainConv2d<B>,
    conv_sc: TrainConv2d<B>,
    preactivation: bool,
}

#[derive(Debug)]
struct DBlockTape<B: Backend> {
    x_in: B::Buffer,
    act_x: Option<B::Buffer>,
    c1_pre_relu: B::Buffer,
    h1: B::Buffer,
    sc_x_down: Option<B::Buffer>,
    h: usize,
    w: usize,
}

impl<B: Backend> TrainDBlock<B> {
    fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        preactivation: bool,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        Ok(Self {
            conv1: TrainConv2d::load_sn(
                dev,
                store,
                bank,
                &format!("{prefix}.conv1"),
                1,
                1,
                rank,
                alpha,
            )?,
            conv2: TrainConv2d::load_sn(
                dev,
                store,
                bank,
                &format!("{prefix}.conv2"),
                1,
                1,
                rank,
                alpha,
            )?,
            conv_sc: TrainConv2d::load_sn(
                dev,
                store,
                bank,
                &format!("{prefix}.conv_sc"),
                1,
                0,
                rank,
                alpha,
            )?,
            preactivation,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        dev: &B,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        x: B::Buffer,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<(B::Buffer, DBlockTape<B>, usize, usize)> {
        let c_in = self.conv1.base.c_in;
        let c_out = self.conv2.base.c_out;
        let hw = h * w;
        let h_out = h / 2;
        let w_out = w / 2;
        let hw_out = h_out * w_out;

        let act_x = if self.preactivation {
            Some(dev.alloc_buffer(batch * c_in * hw * 4, Placement::Device)?)
        } else {
            None
        };
        let c1_pre_relu = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let h1 = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let h2 = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let h_down = dev.alloc_buffer(batch * c_out * hw_out * 4, Placement::Device)?;
        let sc_out = dev.alloc_buffer(batch * c_out * hw_out * 4, Placement::Device)?;
        let out = dev.alloc_buffer(batch * c_out * hw_out * 4, Placement::Device)?;
        let sc_x_down = if !self.preactivation {
            Some(dev.alloc_buffer(batch * c_in * hw_out * 4, Placement::Device)?)
        } else {
            None
        };
        let sc_hi = if self.preactivation {
            Some(dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?)
        } else {
            None
        };

        let mut cmd = dev.begin_batch()?;
        if let Some(ref ax) = act_x {
            fwd.activation_f32(
                &mut cmd,
                x.view(),
                ax.view(),
                batch * c_in * hw,
                VisionActivation::Relu,
            )?;
        }
        let x_in_view = act_x.as_ref().map_or_else(|| x.view(), DeviceBuffer::view);
        self.conv1.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            x_in_view,
            c1_pre_relu.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        fwd.activation_f32(
            &mut cmd,
            c1_pre_relu.view(),
            h1.view(),
            batch * c_out * hw,
            VisionActivation::Relu,
        )?;
        self.conv2.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            h1.view(),
            h2.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        fwd.avg_pool2d_2x2_f32(&mut cmd, h2.view(), h_down.view(), batch, c_out, h, w)?;

        if let Some(ref sh) = sc_hi {
            self.conv_sc.forward(
                fwd,
                vtrain,
                bank,
                scratch,
                &mut cmd,
                x.view(),
                sh.view(),
                batch,
                h,
                w,
                VisionActivation::None,
            )?;
            fwd.avg_pool2d_2x2_f32(&mut cmd, sh.view(), sc_out.view(), batch, c_out, h, w)?;
        } else if let Some(ref xd) = sc_x_down {
            fwd.avg_pool2d_2x2_f32(&mut cmd, x.view(), xd.view(), batch, c_in, h, w)?;
            self.conv_sc.forward(
                fwd,
                vtrain,
                bank,
                scratch,
                &mut cmd,
                xd.view(),
                sc_out.view(),
                batch,
                h_out,
                w_out,
                VisionActivation::None,
            )?;
        }

        fwd.add_scaled_f32(
            &mut cmd,
            h_down.view(),
            sc_out.view(),
            out.view(),
            batch * c_out * hw_out,
            1.0,
            1.0,
        )?;
        cmd.commit_and_wait()?;
        drop(h2);
        drop(h_down);
        drop(sc_out);
        drop(sc_hi);

        Ok((
            out,
            DBlockTape {
                x_in: x,
                act_x,
                c1_pre_relu,
                h1,
                sc_x_down,
                h,
                w,
            },
            h_out,
            w_out,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        dev: &B,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        tape: &DBlockTape<B>,
        dout: &B::Buffer,
        batch: usize,
        need_dx: bool,
    ) -> Result<Option<B::Buffer>> {
        let c_in = self.conv1.base.c_in;
        let c_out = self.conv2.base.c_out;
        let h = tape.h;
        let w = tape.w;
        let hw = h * w;
        let h_out = h / 2;
        let w_out = w / 2;

        let dh2 = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let dh1 = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let dc1 = dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?;
        let dx_main = dev.alloc_buffer(batch * c_in * hw * 4, Placement::Device)?;
        let dx_out = if need_dx {
            Some(dev.alloc_buffer(batch * c_in * hw * 4, Placement::Device)?)
        } else {
            None
        };
        let d_sc_hi = if self.preactivation {
            Some(dev.alloc_buffer(batch * c_out * hw * 4, Placement::Device)?)
        } else {
            None
        };
        let d_sc_xd = if !self.preactivation {
            Some(dev.alloc_buffer(batch * c_in * h_out * w_out * 4, Placement::Device)?)
        } else {
            None
        };

        let mut cmd = dev.begin_batch()?;
        // Main branch backward: avg_pool2d -> conv2 -> relu -> conv1 -> (optional relu)
        vtrain.avg_pool2d_2x2_bwd_f32(
            &mut cmd,
            dout.view(),
            dh2.view(),
            batch,
            c_out,
            h,
            w,
            0.0,
        )?;
        self.conv2.backward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            tape.h1.view(),
            dh2.view(),
            dh1.view(),
            batch,
            h,
            w,
            0.0,
        )?;
        vtrain.activation_bwd_f32(
            &mut cmd,
            tape.c1_pre_relu.view(),
            dh1.view(),
            dc1.view(),
            batch * c_out * hw,
            VisionActivation::Relu,
            0.0,
        )?;
        let x_in_view = tape
            .act_x
            .as_ref()
            .map_or_else(|| tape.x_in.view(), DeviceBuffer::view);
        self.conv1.backward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            x_in_view,
            dc1.view(),
            dx_main.view(),
            batch,
            h,
            w,
            0.0,
        )?;
        if let Some(ref dx) = dx_out {
            if self.preactivation {
                vtrain.activation_bwd_f32(
                    &mut cmd,
                    tape.x_in.view(),
                    dx_main.view(),
                    dx.view(),
                    batch * c_in * hw,
                    VisionActivation::Relu,
                    0.0,
                )?;
            } else {
                fwd.add_scaled_f32(
                    &mut cmd,
                    dx_main.view(),
                    dx_main.view(),
                    dx.view(),
                    batch * c_in * hw,
                    1.0,
                    0.0,
                )?;
            }
        }

        // Shortcut branch backward
        if let Some(ref dsh) = d_sc_hi {
            vtrain.avg_pool2d_2x2_bwd_f32(
                &mut cmd,
                dout.view(),
                dsh.view(),
                batch,
                c_out,
                h,
                w,
                0.0,
            )?;
            let target_dx = dx_out.as_ref().unwrap_or(&dx_main);
            let beta = if dx_out.is_some() { 1.0 } else { 0.0 };
            self.conv_sc.backward(
                fwd,
                vtrain,
                bank,
                scratch,
                &mut cmd,
                tape.x_in.view(),
                dsh.view(),
                target_dx.view(),
                batch,
                h,
                w,
                beta,
            )?;
        } else if let (Some(xd), Some(dxd)) = (&tape.sc_x_down, &d_sc_xd) {
            self.conv_sc.backward(
                fwd,
                vtrain,
                bank,
                scratch,
                &mut cmd,
                xd.view(),
                dout.view(),
                dxd.view(),
                batch,
                h_out,
                w_out,
                0.0,
            )?;
            if let Some(ref dx) = dx_out {
                vtrain.avg_pool2d_2x2_bwd_f32(
                    &mut cmd,
                    dxd.view(),
                    dx.view(),
                    batch,
                    c_in,
                    h,
                    w,
                    1.0,
                )?;
            }
        }
        cmd.commit_and_wait()?;
        drop(dh2);
        drop(dh1);
        drop(dc1);
        drop(dx_main);
        drop(d_sc_hi);
        drop(d_sc_xd);
        Ok(dx_out)
    }
}

/// Saved forward activations for [`TrainableStyleEncoder::backward`].
#[derive(Debug)]
pub struct StyleEncTape<B: Backend> {
    block_tapes: Vec<DBlockTape<B>>,
    /// Input to pass 0 of `last_layer` (`[B, 1024, 3, 3]`).
    last_in_0: B::Buffer,
    last_norm_0: B::Buffer,
    last_relu_0: B::Buffer,
    /// Input to pass 1 of `last_layer` (`[B, 1024, 3, 3]`).
    last_in_1: B::Buffer,
    last_norm_1: B::Buffer,
    last_relu_1: B::Buffer,
    out_c: usize,
    out_h: usize,
    out_w: usize,
}

/// Differentiable 5-stage `StyleEncoder` with Rank-`r` LoRA adapters (14 trainable pairs).
#[derive(Debug)]
pub struct TrainableStyleEncoder<B: Backend> {
    blocks: Vec<TrainDBlock<B>>,
    final_conv: TrainConv2d<B>,
}

impl<B: Backend> TrainableStyleEncoder<B> {
    /// Loads `style.blocks.{0..4}.0` and `style.blocks.5.2` with LoRA adapters registered in
    /// `bank`.
    ///
    /// # Errors
    ///
    /// Propagates missing tensor or GPU upload errors.
    pub fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let mut blocks = Vec::with_capacity(5);
        for i in 0..5 {
            blocks.push(TrainDBlock::load(
                dev,
                store,
                bank,
                &format!("style.blocks.{i}.0"),
                i > 0,
                rank,
                alpha,
            )?);
        }
        let final_conv =
            TrainConv2d::load(dev, store, bank, "style.blocks.5.2", 1, 0, rank, alpha)?;
        Ok(Self { blocks, final_conv })
    }

    /// Runs differentiable forward on `x: [B, 3, 96, 96]`, returning `style_hid: [B, 9, 1024]`
    /// (already permuted NHWC for UNet cross-attention) and [`StyleEncTape`].
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &B,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        x: &B::Buffer,
        batch: usize,
        res: usize,
    ) -> Result<(B::Buffer, StyleEncTape<B>)> {
        // Clone input so block 0 tape owns its buffer cleanly.
        let n0 = batch * 3 * res * res;
        let mut cur = dev.alloc_buffer(n0 * 4, Placement::Device)?;
        let mut cmd0 = dev.begin_batch()?;
        fwd.add_scaled_f32(&mut cmd0, x.view(), x.view(), cur.view(), n0, 1.0, 0.0)?;
        cmd0.commit_and_wait()?;

        let mut block_tapes = Vec::with_capacity(self.blocks.len());
        let mut h = res;
        let mut w = res;
        let mut c = 3_usize;
        for blk in &self.blocks {
            let (next, bt, nh, nw) =
                blk.forward(dev, fwd, vtrain, bank, scratch, cur, batch, h, w)?;
            cur = next;
            h = nh;
            w = nw;
            c = blk.conv2.base.c_out;
            block_tapes.push(bt);
        }

        let hw = h * w;
        let n_last = batch * c * hw;
        let last_norm_0 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let last_relu_0 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let last_in_1 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let last_norm_1 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let last_relu_1 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let out_nchw = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let out_nhwc = dev.alloc_buffer(n_last * 4, Placement::Device)?;

        let mut cmd = dev.begin_batch()?;
        // Pass 0
        fwd.group_norm_f32(
            &mut cmd,
            cur.view(),
            None,
            None,
            last_norm_0.view(),
            batch,
            c,
            hw,
            c,
            1e-5,
            VisionActivation::None,
        )?;
        fwd.activation_f32(
            &mut cmd,
            last_norm_0.view(),
            last_relu_0.view(),
            n_last,
            VisionActivation::Relu,
        )?;
        self.final_conv.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            last_relu_0.view(),
            last_in_1.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        // Pass 1 (exact FontDiffuser 2-pass last_layer)
        fwd.group_norm_f32(
            &mut cmd,
            last_in_1.view(),
            None,
            None,
            last_norm_1.view(),
            batch,
            c,
            hw,
            c,
            1e-5,
            VisionActivation::None,
        )?;
        fwd.activation_f32(
            &mut cmd,
            last_norm_1.view(),
            last_relu_1.view(),
            n_last,
            VisionActivation::Relu,
        )?;
        self.final_conv.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            last_relu_1.view(),
            out_nchw.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        fwd.nchw_to_nhwc_f32(&mut cmd, out_nchw.view(), out_nhwc.view(), batch, c, hw)?;
        cmd.commit_and_wait()?;
        drop(out_nchw);

        Ok((
            out_nhwc,
            StyleEncTape {
                block_tapes,
                last_in_0: cur,
                last_norm_0,
                last_relu_0,
                last_in_1,
                last_norm_1,
                last_relu_1,
                out_c: c,
                out_h: h,
                out_w: w,
            },
        ))
    }

    /// Backpropagates `d_style_hid: [B, 9, 1024]` through the 2-pass `last_layer` and all 5
    /// `DBlock`s, accumulating gradients into all 14 StyleEncoder LoRA adapters in `bank`.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        dev: &B,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        tape: &StyleEncTape<B>,
        d_style_hid_nhwc: &B::Buffer,
        batch: usize,
    ) -> Result<()> {
        let c = tape.out_c;
        let h = tape.out_h;
        let w = tape.out_w;
        let hw = h * w;
        let n_last = batch * c * hw;

        let d_out_nchw = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let d_relu_1 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let d_norm_1 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let d_in_1 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let d_relu_0 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let d_norm_0 = dev.alloc_buffer(n_last * 4, Placement::Device)?;
        let mut d_cur = dev.alloc_buffer(n_last * 4, Placement::Device)?;

        let mut cmd = dev.begin_batch()?;
        fwd.nhwc_to_nchw_f32(
            &mut cmd,
            d_style_hid_nhwc.view(),
            d_out_nchw.view(),
            batch,
            c,
            hw,
            VisionActivation::None,
        )?;
        // Pass 1 backward
        self.final_conv.backward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            tape.last_relu_1.view(),
            d_out_nchw.view(),
            d_relu_1.view(),
            batch,
            h,
            w,
            0.0,
        )?;
        vtrain.activation_bwd_f32(
            &mut cmd,
            tape.last_norm_1.view(),
            d_relu_1.view(),
            d_norm_1.view(),
            n_last,
            VisionActivation::Relu,
            0.0,
        )?;
        vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.last_in_1.view(),
            d_norm_1.view(),
            None,
            d_in_1.view(),
            batch,
            c,
            hw,
            c,
            1e-5,
            0.0,
        )?;
        // Pass 0 backward
        self.final_conv.backward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            tape.last_relu_0.view(),
            d_in_1.view(),
            d_relu_0.view(),
            batch,
            h,
            w,
            0.0,
        )?;
        vtrain.activation_bwd_f32(
            &mut cmd,
            tape.last_norm_0.view(),
            d_relu_0.view(),
            d_norm_0.view(),
            n_last,
            VisionActivation::Relu,
            0.0,
        )?;
        vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.last_in_0.view(),
            d_norm_0.view(),
            None,
            d_cur.view(),
            batch,
            c,
            hw,
            c,
            1e-5,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        drop(d_out_nchw);
        drop(d_relu_1);
        drop(d_norm_1);
        drop(d_in_1);
        drop(d_relu_0);
        drop(d_norm_0);

        for i in (0..self.blocks.len()).rev() {
            let need_dx = i > 0;
            if let Some(next_d) = self.blocks[i].backward(
                dev,
                fwd,
                vtrain,
                bank,
                scratch,
                &tape.block_tapes[i],
                &d_cur,
                batch,
                need_dx,
            )? {
                d_cur = next_d;
            }
        }
        Ok(())
    }
}
