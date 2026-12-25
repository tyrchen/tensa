//! Differentiable `FontDiffuserUNet` with Rank-`r` LoRA forward & backward (`clade:DES-491`).
//!
//! Mirrors `src/unet.rs` layer-for-layer while maintaining an exact activation tape and computing
//! exact FP32 gradients for all 279 eligible UNet LoRA adapters plus `d_style_hid` for
//! [`crate::train::style_enc::TrainableStyleEncoder::backward`].

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{ChannelModMode, SharedVisionOps, SharedVisionTrainOps, VisionActivation};

use crate::{
    error::{FontDiffuserError, Result},
    train::lora::{LoraBank, TrainConv2d, TrainLinear, TrainScratch, read_host_f32_slice},
    weights::{GpuConv2d, GpuGroupNorm, GpuLayerNorm, WeightStore},
};

struct TapeCtx<'a, B: Backend> {
    dev: &'a B,
    fwd: &'a SharedVisionOps<B>,
    vtrain: &'a SharedVisionTrainOps<B>,
    bank: &'a LoraBank<B>,
    scratch: &'a TrainScratch<B>,
}

impl<'a, B: Backend> TapeCtx<'a, B> {
    fn alloc_dev(&self, f32_len: usize) -> Result<B::Buffer> {
        Ok(self.dev.alloc_buffer(f32_len * 4, Placement::Device)?)
    }

    fn alloc_zero_dev(&self, f32_len: usize) -> Result<B::Buffer> {
        let zeros = vec![0.0_f32; f32_len];
        WeightStore::upload_slice(self.dev, &zeros)
    }

    fn clone_buf(&self, src: &B::Buffer, f32_len: usize) -> Result<B::Buffer> {
        let dst = self.alloc_dev(f32_len)?;
        let mut cmd = self.dev.begin_batch()?;
        self.fwd.add_scaled_f32(
            &mut cmd,
            src.view(),
            src.view(),
            dst.view(),
            f32_len,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        Ok(dst)
    }
}

// ============================================================================
// 1. TrainResnetBlock2D
// ============================================================================
#[derive(Debug)]
struct TrainResnetBlock2D<B: Backend> {
    norm1: GpuGroupNorm<B>,
    conv1: TrainConv2d<B>,
    time_emb_proj: TrainLinear<B>,
    norm2: GpuGroupNorm<B>,
    conv2: TrainConv2d<B>,
    conv_shortcut: Option<TrainConv2d<B>>,
    in_channels: usize,
    out_channels: usize,
}

#[derive(Debug)]
struct ResnetTape<B: Backend> {
    x: B::Buffer,
    gn1: B::Buffer,
    act1: B::Buffer,
    temb: B::Buffer,
    temb_act: B::Buffer,
    h_pre_gn2: B::Buffer,
    gn2: B::Buffer,
    act2: B::Buffer,
    h: usize,
    w: usize,
}

impl<B: Backend> TrainResnetBlock2D<B> {
    #[allow(clippy::too_many_arguments)]
    fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        groups: usize,
        eps: f32,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let sc_key = format!("{prefix}.conv_shortcut.weight");
        let conv_shortcut = if store.contains(&sc_key) {
            Some(TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.conv_shortcut"),
                1,
                0,
                rank,
                alpha,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm1"), groups, eps)?,
            conv1: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.conv1"),
                1,
                1,
                rank,
                alpha,
            )?,
            time_emb_proj: TrainLinear::load(
                dev,
                store,
                bank,
                &format!("{prefix}.time_emb_proj"),
                rank,
                alpha,
            )?,
            norm2: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm2"), groups, eps)?,
            conv2: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.conv2"),
                1,
                1,
                rank,
                alpha,
            )?,
            conv_shortcut,
            in_channels: in_c,
            out_channels: out_c,
        })
    }

    fn forward(
        &self,
        ctx: &TapeCtx<'_, B>,
        x: B::Buffer,
        temb: &B::Buffer,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<(B::Buffer, ResnetTape<B>)> {
        let hw = h * w;
        let n_in = batch * self.in_channels * hw;
        let n_out = batch * self.out_channels * hw;
        let t_dim = self.time_emb_proj.base.in_features;

        let gn1 = ctx.alloc_dev(n_in)?;
        let act1 = ctx.alloc_dev(n_in)?;
        let c1 = ctx.alloc_dev(n_out)?;
        let temb_saved = ctx.clone_buf(temb, batch * t_dim)?;
        let temb_act = ctx.alloc_dev(batch * t_dim)?;
        let tproj = ctx.alloc_dev(batch * self.out_channels)?;
        let h_pre_gn2 = ctx.alloc_dev(n_out)?;
        let gn2 = ctx.alloc_dev(n_out)?;
        let act2 = ctx.alloc_dev(n_out)?;
        let c2 = ctx.alloc_dev(n_out)?;
        let out = ctx.alloc_dev(n_out)?;
        let sc_buf = if self.conv_shortcut.is_some() {
            Some(ctx.alloc_dev(n_out)?)
        } else {
            None
        };

        let mut cmd = ctx.dev.begin_batch()?;
        self.norm1.forward(
            ctx.fwd,
            &mut cmd,
            x.view(),
            gn1.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        ctx.fwd.activation_f32(
            &mut cmd,
            gn1.view(),
            act1.view(),
            n_in,
            VisionActivation::Silu,
        )?;
        self.conv1.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            act1.view(),
            c1.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.fwd.activation_f32(
            &mut cmd,
            temb_saved.view(),
            temb_act.view(),
            batch * t_dim,
            VisionActivation::Silu,
        )?;
        self.time_emb_proj.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            temb_act.view(),
            tproj.view(),
            batch,
        )?;
        ctx.fwd.channel_modulate_f32(
            &mut cmd,
            c1.view(),
            tproj.view(),
            h_pre_gn2.view(),
            batch,
            self.out_channels,
            hw,
            ChannelModMode::AddBias,
            VisionActivation::None,
        )?;
        self.norm2.forward(
            ctx.fwd,
            &mut cmd,
            h_pre_gn2.view(),
            gn2.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        ctx.fwd.activation_f32(
            &mut cmd,
            gn2.view(),
            act2.view(),
            n_out,
            VisionActivation::Silu,
        )?;
        self.conv2.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            act2.view(),
            c2.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        if let (Some(sc), Some(sb)) = (&self.conv_shortcut, &sc_buf) {
            sc.forward(
                ctx.fwd,
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                x.view(),
                sb.view(),
                batch,
                h,
                w,
                VisionActivation::None,
            )?;
            ctx.fwd
                .add_scaled_f32(&mut cmd, c2.view(), sb.view(), out.view(), n_out, 1.0, 1.0)?;
        } else {
            ctx.fwd
                .add_scaled_f32(&mut cmd, c2.view(), x.view(), out.view(), n_out, 1.0, 1.0)?;
        }
        cmd.commit_and_wait()?;
        drop(c1);
        drop(tproj);
        drop(c2);
        drop(sc_buf);

        Ok((
            out,
            ResnetTape {
                x,
                gn1,
                act1,
                temb: temb_saved,
                temb_act,
                h_pre_gn2,
                gn2,
                act2,
                h,
                w,
            },
        ))
    }

    fn backward(
        &self,
        ctx: &TapeCtx<'_, B>,
        tape: &ResnetTape<B>,
        dout: &B::Buffer,
        d_temb: &B::Buffer,
        batch: usize,
    ) -> Result<B::Buffer> {
        let hw = tape.h * tape.w;
        let n_in = batch * self.in_channels * hw;
        let n_out = batch * self.out_channels * hw;
        let t_dim = self.time_emb_proj.base.in_features;

        let d_act2 = ctx.alloc_dev(n_out)?;
        let d_gn2 = ctx.alloc_dev(n_out)?;
        let d_pre_gn2 = ctx.alloc_dev(n_out)?;
        let d_c1 = ctx.alloc_dev(n_out)?;
        let d_tproj = ctx.alloc_dev(batch * self.out_channels)?;
        let d_temb_act = ctx.alloc_dev(batch * t_dim)?;
        let d_act1 = ctx.alloc_dev(n_in)?;
        let d_gn1 = ctx.alloc_dev(n_in)?;
        let dx = ctx.alloc_dev(n_in)?;

        let mut cmd = ctx.dev.begin_batch()?;
        // conv2 -> silu -> norm2
        self.conv2.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.act2.view(),
            dout.view(),
            d_act2.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.vtrain.activation_bwd_f32(
            &mut cmd,
            tape.gn2.view(),
            d_act2.view(),
            d_gn2.view(),
            n_out,
            VisionActivation::Silu,
            0.0,
        )?;
        ctx.vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.h_pre_gn2.view(),
            d_gn2.view(),
            Some(self.norm2.weight.view()),
            d_pre_gn2.view(),
            batch,
            self.out_channels,
            hw,
            self.norm2.num_groups,
            self.norm2.eps,
            0.0,
        )?;
        // Add-mode channel_modulate backward: d_c1 = d_pre_gn2, d_tproj = sum_hw(d_pre_gn2)
        ctx.vtrain.channel_modulate_bwd_f32(
            &mut cmd,
            tape.h_pre_gn2.view(),
            d_tproj.view(), // unused in Add mode
            d_pre_gn2.view(),
            d_c1.view(),
            d_tproj.view(),
            batch,
            self.out_channels,
            hw,
            ChannelModMode::AddBias,
        )?;
        // time_emb_proj -> silu -> accumulate into d_temb
        self.time_emb_proj.backward(
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.temb_act.view(),
            d_tproj.view(),
            d_temb_act.view(),
            batch,
            0.0,
        )?;
        ctx.vtrain.activation_bwd_f32(
            &mut cmd,
            tape.temb.view(),
            d_temb_act.view(),
            d_temb.view(),
            batch * t_dim,
            VisionActivation::Silu,
            1.0, // accumulate into shared d_temb
        )?;
        // conv1 -> silu -> norm1
        self.conv1.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.act1.view(),
            d_c1.view(),
            d_act1.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.vtrain.activation_bwd_f32(
            &mut cmd,
            tape.gn1.view(),
            d_act1.view(),
            d_gn1.view(),
            n_in,
            VisionActivation::Silu,
            0.0,
        )?;
        ctx.vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.x.view(),
            d_gn1.view(),
            Some(self.norm1.weight.view()),
            dx.view(),
            batch,
            self.in_channels,
            hw,
            self.norm1.num_groups,
            self.norm1.eps,
            0.0,
        )?;
        // Shortcut branch accumulates onto dx
        if let Some(ref sc) = self.conv_shortcut {
            sc.backward(
                ctx.fwd,
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                tape.x.view(),
                dout.view(),
                dx.view(),
                batch,
                tape.h,
                tape.w,
                1.0,
            )?;
        } else {
            ctx.fwd
                .add_scaled_f32(&mut cmd, dx.view(), dout.view(), dx.view(), n_in, 1.0, 1.0)?;
        }
        cmd.commit_and_wait()?;
        Ok(dx)
    }
}

// ============================================================================
// 2. TrainCrossAttention & TrainFeedForwardGeGlu
// ============================================================================
#[derive(Debug)]
struct TrainCrossAttention<B: Backend> {
    to_q: TrainLinear<B>,
    to_k: TrainLinear<B>,
    to_v: TrainLinear<B>,
    to_out: TrainLinear<B>,
    heads: usize,
    head_dim: usize,
    scale: f32,
}

#[derive(Debug)]
struct AttnTape<B: Backend> {
    x_q: B::Buffer,
    ctx_kv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    sdpa_out: B::Buffer,
    q_len: usize,
    k_len: usize,
}

impl<B: Backend> TrainCrossAttention<B> {
    fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        heads: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let to_q = TrainLinear::load(dev, store, bank, &format!("{prefix}.to_q"), rank, alpha)?;
        let to_k = TrainLinear::load(dev, store, bank, &format!("{prefix}.to_k"), rank, alpha)?;
        let to_v = TrainLinear::load(dev, store, bank, &format!("{prefix}.to_v"), rank, alpha)?;
        let to_out =
            TrainLinear::load(dev, store, bank, &format!("{prefix}.to_out.0"), rank, alpha)?;
        let inner = to_q.base.out_features;
        let head_dim = inner / heads;
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &TapeCtx<'_, B>,
        x_q: &B::Buffer,
        ctx_kv: &B::Buffer,
        batch: usize,
        q_len: usize,
        k_len: usize,
    ) -> Result<(B::Buffer, AttnTape<B>)> {
        let inner = self.heads * self.head_dim;
        let q_rows = batch * q_len;
        let k_rows = batch * k_len;
        let x_q_saved = ctx.clone_buf(x_q, q_rows * self.to_q.base.in_features)?;
        let ctx_kv_saved = ctx.clone_buf(ctx_kv, k_rows * self.to_k.base.in_features)?;

        let q = ctx.alloc_dev(q_rows * inner)?;
        let k = ctx.alloc_dev(k_rows * inner)?;
        let v = ctx.alloc_dev(k_rows * inner)?;
        let sdpa_out = ctx.alloc_dev(q_rows * inner)?;
        let out = ctx.alloc_dev(q_rows * self.to_out.base.out_features)?;

        let mut cmd = ctx.dev.begin_batch()?;
        self.to_q.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            x_q_saved.view(),
            q.view(),
            q_rows,
        )?;
        self.to_k.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            ctx_kv_saved.view(),
            k.view(),
            k_rows,
        )?;
        self.to_v.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            ctx_kv_saved.view(),
            v.view(),
            k_rows,
        )?;
        ctx.fwd.mha_sdpa_f32(
            &mut cmd,
            q.view(),
            k.view(),
            v.view(),
            sdpa_out.view(),
            batch,
            self.heads,
            q_len,
            k_len,
            self.head_dim,
            self.scale,
        )?;
        self.to_out.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            sdpa_out.view(),
            out.view(),
            q_rows,
        )?;
        cmd.commit_and_wait()?;

        Ok((
            out,
            AttnTape {
                x_q: x_q_saved,
                ctx_kv: ctx_kv_saved,
                q,
                k,
                v,
                sdpa_out,
                q_len,
                k_len,
            },
        ))
    }

    /// Backpropagates `dout` -> `(dx_q, optional d_ctx_kv)`.
    /// When `is_self_attn == true`, `d_k` and `d_v` accumulate directly into `dx_q`.
    /// When `accum_ctx_grad` is `Some(buf)`, `d_k` and `d_v` accumulate into `buf` (`beta = 1.0`).
    fn backward(
        &self,
        ctx: &TapeCtx<'_, B>,
        tape: &AttnTape<B>,
        dout: &B::Buffer,
        batch: usize,
        is_self_attn: bool,
        accum_ctx_grad: Option<&B::Buffer>,
    ) -> Result<(B::Buffer, Option<B::Buffer>)> {
        let inner = self.heads * self.head_dim;
        let q_rows = batch * tape.q_len;
        let k_rows = batch * tape.k_len;

        let d_sdpa = ctx.alloc_dev(q_rows * inner)?;
        let dq = ctx.alloc_dev(q_rows * inner)?;
        let dk = ctx.alloc_dev(k_rows * inner)?;
        let dv = ctx.alloc_dev(k_rows * inner)?;
        let dx_q = ctx.alloc_dev(q_rows * self.to_q.base.in_features)?;
        let owned_dctx = if !is_self_attn && accum_ctx_grad.is_none() {
            Some(ctx.alloc_dev(k_rows * self.to_k.base.in_features)?)
        } else {
            None
        };

        let mut cmd = ctx.dev.begin_batch()?;
        self.to_out.backward(
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.sdpa_out.view(),
            dout.view(),
            d_sdpa.view(),
            q_rows,
            0.0,
        )?;
        ctx.vtrain.mha_sdpa_bwd_f32(
            &mut cmd,
            tape.q.view(),
            tape.k.view(),
            tape.v.view(),
            tape.sdpa_out.view(),
            d_sdpa.view(),
            dq.view(),
            dk.view(),
            dv.view(),
            ctx.scratch.sdpa_lse.view(),
            ctx.scratch.sdpa_delta.view(),
            batch,
            self.heads,
            tape.q_len,
            tape.k_len,
            self.head_dim,
            self.scale,
        )?;
        self.to_q.backward(
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.x_q.view(),
            dq.view(),
            dx_q.view(),
            q_rows,
            0.0,
        )?;

        if is_self_attn {
            self.to_k.backward(
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                tape.ctx_kv.view(),
                dk.view(),
                dx_q.view(),
                k_rows,
                1.0,
            )?;
            self.to_v.backward(
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                tape.ctx_kv.view(),
                dv.view(),
                dx_q.view(),
                k_rows,
                1.0,
            )?;
        } else if let Some(ext_buf) = accum_ctx_grad {
            self.to_k.backward(
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                tape.ctx_kv.view(),
                dk.view(),
                ext_buf.view(),
                k_rows,
                1.0,
            )?;
            self.to_v.backward(
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                tape.ctx_kv.view(),
                dv.view(),
                ext_buf.view(),
                k_rows,
                1.0,
            )?;
        } else if let Some(ref own) = owned_dctx {
            self.to_k.backward(
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                tape.ctx_kv.view(),
                dk.view(),
                own.view(),
                k_rows,
                0.0,
            )?;
            self.to_v.backward(
                ctx.vtrain,
                ctx.bank,
                ctx.scratch,
                &mut cmd,
                tape.ctx_kv.view(),
                dv.view(),
                own.view(),
                k_rows,
                1.0,
            )?;
        }
        cmd.commit_and_wait()?;
        Ok((dx_q, owned_dctx))
    }
}

#[derive(Debug)]
struct TrainFeedForwardGeGlu<B: Backend> {
    proj_in: TrainLinear<B>,
    proj_out: TrainLinear<B>,
}

#[derive(Debug)]
struct FfTape<B: Backend> {
    x: B::Buffer,
    h1: B::Buffer,
    h2: B::Buffer,
    rows: usize,
}

impl<B: Backend> TrainFeedForwardGeGlu<B> {
    fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        Ok(Self {
            proj_in: TrainLinear::load(
                dev,
                store,
                bank,
                &format!("{prefix}.net.0.proj"),
                rank,
                alpha,
            )?,
            proj_out: TrainLinear::load(dev, store, bank, &format!("{prefix}.net.2"), rank, alpha)?,
        })
    }

    fn forward(
        &self,
        ctx: &TapeCtx<'_, B>,
        x: &B::Buffer,
        rows: usize,
    ) -> Result<(B::Buffer, FfTape<B>)> {
        let half_dim = self.proj_in.base.out_features / 2;
        let x_saved = ctx.clone_buf(x, rows * self.proj_in.base.in_features)?;
        let h1 = ctx.alloc_dev(rows * self.proj_in.base.out_features)?;
        let h2 = ctx.alloc_dev(rows * half_dim)?;
        let out = ctx.alloc_dev(rows * self.proj_out.base.out_features)?;

        let mut cmd = ctx.dev.begin_batch()?;
        self.proj_in.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            x_saved.view(),
            h1.view(),
            rows,
        )?;
        ctx.fwd
            .geglu_f32(&mut cmd, h1.view(), h2.view(), rows, half_dim)?;
        self.proj_out.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            h2.view(),
            out.view(),
            rows,
        )?;
        cmd.commit_and_wait()?;
        Ok((
            out,
            FfTape {
                x: x_saved,
                h1,
                h2,
                rows,
            },
        ))
    }

    fn backward(
        &self,
        ctx: &TapeCtx<'_, B>,
        tape: &FfTape<B>,
        dout: &B::Buffer,
    ) -> Result<B::Buffer> {
        let half_dim = self.proj_in.base.out_features / 2;
        let dh2 = ctx.alloc_dev(tape.rows * half_dim)?;
        let dh1 = ctx.alloc_dev(tape.rows * self.proj_in.base.out_features)?;
        let dx = ctx.alloc_dev(tape.rows * self.proj_in.base.in_features)?;

        let mut cmd = ctx.dev.begin_batch()?;
        self.proj_out.backward(
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.h2.view(),
            dout.view(),
            dh2.view(),
            tape.rows,
            0.0,
        )?;
        ctx.vtrain.geglu_bwd_f32(
            &mut cmd,
            tape.h1.view(),
            dh2.view(),
            dh1.view(),
            tape.rows,
            half_dim,
        )?;
        self.proj_in.backward(
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.x.view(),
            dh1.view(),
            dx.view(),
            tape.rows,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        Ok(dx)
    }
}

// ============================================================================
// 3. TrainSpatialTransformer
// ============================================================================
#[derive(Debug)]
struct TrainSpatialTransformer<B: Backend> {
    norm: GpuGroupNorm<B>,
    proj_in: TrainConv2d<B>,
    norm1: GpuLayerNorm<B>,
    attn1: TrainCrossAttention<B>,
    norm2: GpuLayerNorm<B>,
    attn2: TrainCrossAttention<B>,
    norm3: GpuLayerNorm<B>,
    ff: TrainFeedForwardGeGlu<B>,
    proj_out: TrainConv2d<B>,
}

#[derive(Debug)]
struct SpatialTape<B: Backend> {
    x: B::Buffer,
    gn: B::Buffer,
    seq: B::Buffer,
    attn1: AttnTape<B>,
    seq2: B::Buffer,
    attn2: AttnTape<B>,
    seq3: B::Buffer,
    ff: FfTape<B>,
    nchw_out: B::Buffer,
    h: usize,
    w: usize,
}

impl<B: Backend> TrainSpatialTransformer<B> {
    #[allow(clippy::too_many_arguments)]
    fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        heads: usize,
        groups: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let blk = format!("{prefix}.transformer_blocks.0");
        Ok(Self {
            norm: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm"), groups, 1e-6)?,
            proj_in: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.proj_in"),
                1,
                0,
                rank,
                alpha,
            )?,
            norm1: GpuLayerNorm::load(dev, store, &format!("{blk}.norm1"))?,
            attn1: TrainCrossAttention::load(
                dev,
                store,
                bank,
                &format!("{blk}.attn1"),
                heads,
                rank,
                alpha,
            )?,
            norm2: GpuLayerNorm::load(dev, store, &format!("{blk}.norm2"))?,
            attn2: TrainCrossAttention::load(
                dev,
                store,
                bank,
                &format!("{blk}.attn2"),
                heads,
                rank,
                alpha,
            )?,
            norm3: GpuLayerNorm::load(dev, store, &format!("{blk}.norm3"))?,
            ff: TrainFeedForwardGeGlu::load(dev, store, bank, &format!("{blk}.ff"), rank, alpha)?,
            proj_out: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.proj_out"),
                1,
                0,
                rank,
                alpha,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &TapeCtx<'_, B>,
        x: B::Buffer,
        style_ctx: &B::Buffer,
        ctx_len: usize,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<(B::Buffer, SpatialTape<B>)> {
        let c = self.proj_in.base.c_in;
        let hw = h * w;
        let n = batch * c * hw;
        let rows = batch * hw;

        let gn = ctx.alloc_dev(n)?;
        let pin = ctx.alloc_dev(n)?;
        let seq = ctx.alloc_dev(n)?;
        let ln1 = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        self.norm.forward(
            ctx.fwd,
            &mut cmd,
            x.view(),
            gn.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.proj_in.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            gn.view(),
            pin.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.fwd
            .nchw_to_nhwc_f32(&mut cmd, pin.view(), seq.view(), batch, c, hw)?;
        self.norm1
            .forward(ctx.fwd, &mut cmd, seq.view(), ln1.view(), rows)?;
        cmd.commit_and_wait()?;
        drop(pin);

        let (a1, attn1_tape) = self.attn1.forward(ctx, &ln1, &ln1, batch, hw, hw)?;
        drop(ln1);
        let seq2 = ctx.alloc_dev(n)?;
        let ln2 = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.fwd
            .add_scaled_f32(&mut cmd, seq.view(), a1.view(), seq2.view(), n, 1.0, 1.0)?;
        self.norm2
            .forward(ctx.fwd, &mut cmd, seq2.view(), ln2.view(), rows)?;
        cmd.commit_and_wait()?;
        drop(a1);

        let (a2, attn2_tape) = self
            .attn2
            .forward(ctx, &ln2, style_ctx, batch, hw, ctx_len)?;
        drop(ln2);
        let seq3 = ctx.alloc_dev(n)?;
        let ln3 = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.fwd
            .add_scaled_f32(&mut cmd, seq2.view(), a2.view(), seq3.view(), n, 1.0, 1.0)?;
        self.norm3
            .forward(ctx.fwd, &mut cmd, seq3.view(), ln3.view(), rows)?;
        cmd.commit_and_wait()?;
        drop(a2);

        let (ff_out, ff_tape) = self.ff.forward(ctx, &ln3, rows)?;
        drop(ln3);
        let seq4 = ctx.alloc_dev(n)?;
        let nchw_out = ctx.alloc_dev(n)?;
        let pout = ctx.alloc_dev(n)?;
        let out = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            seq3.view(),
            ff_out.view(),
            seq4.view(),
            n,
            1.0,
            1.0,
        )?;
        ctx.fwd.nhwc_to_nchw_f32(
            &mut cmd,
            seq4.view(),
            nchw_out.view(),
            batch,
            c,
            hw,
            VisionActivation::None,
        )?;
        self.proj_out.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            nchw_out.view(),
            pout.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.fwd
            .add_scaled_f32(&mut cmd, pout.view(), x.view(), out.view(), n, 1.0, 1.0)?;
        cmd.commit_and_wait()?;
        drop(ff_out);
        drop(seq4);
        drop(pout);

        Ok((
            out,
            SpatialTape {
                x,
                gn,
                seq,
                attn1: attn1_tape,
                seq2,
                attn2: attn2_tape,
                seq3,
                ff: ff_tape,
                nchw_out,
                h,
                w,
            },
        ))
    }

    fn backward(
        &self,
        ctx: &TapeCtx<'_, B>,
        tape: &SpatialTape<B>,
        dout: &B::Buffer,
        d_style_hid: &B::Buffer,
        batch: usize,
    ) -> Result<B::Buffer> {
        let c = self.proj_in.base.c_in;
        let hw = tape.h * tape.w;
        let n = batch * c * hw;
        let rows = batch * hw;

        // proj_out bwd -> nchw_to_nhwc -> d_seq4
        let d_nchw_out = ctx.alloc_dev(n)?;
        let d_seq4 = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        self.proj_out.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.nchw_out.view(),
            dout.view(),
            d_nchw_out.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.fwd
            .nchw_to_nhwc_f32(&mut cmd, d_nchw_out.view(), d_seq4.view(), batch, c, hw)?;
        cmd.commit_and_wait()?;
        drop(d_nchw_out);

        // FF + norm3 + residual -> d_seq3
        let d_ln3 = self.ff.backward(ctx, &tape.ff, &d_seq4)?;
        let d_seq3 = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.vtrain.layernorm_bwd_f32(
            &mut cmd,
            tape.seq3.view(),
            d_ln3.view(),
            Some(self.norm3.weight.view()),
            d_seq3.view(),
            rows,
            c,
            1e-5,
            0.0,
        )?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            d_seq3.view(),
            d_seq4.view(),
            d_seq3.view(),
            n,
            1.0,
            1.0,
        )?;
        cmd.commit_and_wait()?;
        drop(d_seq4);
        drop(d_ln3);

        // Cross-attention (accumulates into d_style_hid!) + norm2 + residual -> d_seq2
        let (d_ln2, _) =
            self.attn2
                .backward(ctx, &tape.attn2, &d_seq3, batch, false, Some(d_style_hid))?;
        let d_seq2 = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.vtrain.layernorm_bwd_f32(
            &mut cmd,
            tape.seq2.view(),
            d_ln2.view(),
            Some(self.norm2.weight.view()),
            d_seq2.view(),
            rows,
            c,
            1e-5,
            0.0,
        )?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            d_seq2.view(),
            d_seq3.view(),
            d_seq2.view(),
            n,
            1.0,
            1.0,
        )?;
        cmd.commit_and_wait()?;
        drop(d_seq3);
        drop(d_ln2);

        // Self-attention + norm1 + residual -> d_seq
        let (d_ln1, _) = self
            .attn1
            .backward(ctx, &tape.attn1, &d_seq2, batch, true, None)?;
        let d_seq = ctx.alloc_dev(n)?;
        let d_pin = ctx.alloc_dev(n)?;
        let d_gn = ctx.alloc_dev(n)?;
        let dx = ctx.alloc_dev(n)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.vtrain.layernorm_bwd_f32(
            &mut cmd,
            tape.seq.view(),
            d_ln1.view(),
            Some(self.norm1.weight.view()),
            d_seq.view(),
            rows,
            c,
            1e-5,
            0.0,
        )?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            d_seq.view(),
            d_seq2.view(),
            d_seq.view(),
            n,
            1.0,
            1.0,
        )?;
        ctx.fwd.nhwc_to_nchw_f32(
            &mut cmd,
            d_seq.view(),
            d_pin.view(),
            batch,
            c,
            hw,
            VisionActivation::None,
        )?;
        self.proj_in.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.gn.view(),
            d_pin.view(),
            d_gn.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.x.view(),
            d_gn.view(),
            Some(self.norm.weight.view()),
            dx.view(),
            batch,
            c,
            hw,
            self.norm.num_groups,
            self.norm.eps,
            0.0,
        )?;
        // Residual from outer `+ x`
        ctx.fwd
            .add_scaled_f32(&mut cmd, dx.view(), dout.view(), dx.view(), n, 1.0, 1.0)?;
        cmd.commit_and_wait()?;
        Ok(dx)
    }
}

// ============================================================================
// 4. TrainChannelAttnBlock (MCA content attention)
// ============================================================================
#[derive(Debug)]
struct TrainChannelAttnBlock<B: Backend> {
    norm1: GpuGroupNorm<B>,
    conv1: TrainConv2d<B>,
    se_fc0: TrainLinear<B>,
    se_fc2: TrainLinear<B>,
    norm3: GpuGroupNorm<B>,
    down_channel: TrainConv2d<B>,
}

#[derive(Debug)]
struct ChannelAttnTape<B: Backend> {
    cat: B::Buffer,
    gn1: B::Buffer,
    act1: B::Buffer,
    c1: B::Buffer,
    se_pool: B::Buffer,
    se_fc0_out: B::Buffer,
    se_act: B::Buffer,
    se_fc2_out: B::Buffer,
    se_sig: B::Buffer,
    post_se_sum: B::Buffer,
    gn3: B::Buffer,
    act3: B::Buffer,
    c_x: usize,
    c_content: usize,
    h: usize,
    w: usize,
}

impl<B: Backend> TrainChannelAttnBlock<B> {
    fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        groups: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        Ok(Self {
            norm1: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm1"), groups, 1e-6)?,
            conv1: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.conv1"),
                1,
                0,
                rank,
                alpha,
            )?,
            se_fc0: TrainLinear::load(
                dev,
                store,
                bank,
                &format!("{prefix}.se_channel_attn.fc.0"),
                rank,
                alpha,
            )?,
            se_fc2: TrainLinear::load(
                dev,
                store,
                bank,
                &format!("{prefix}.se_channel_attn.fc.2"),
                rank,
                alpha,
            )?,
            norm3: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm3"), groups, 1e-6)?,
            down_channel: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.down_channel"),
                1,
                0,
                rank,
                alpha,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &TapeCtx<'_, B>,
        x: &B::Buffer,
        c_x: usize,
        content_feat: &B::Buffer,
        c_content: usize,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<(B::Buffer, ChannelAttnTape<B>)> {
        let c_cat = c_x + c_content;
        let hw = h * w;
        let n_cat = batch * c_cat * hw;
        let n_out = batch * self.down_channel.base.c_out * hw;
        let mid_c = self.se_fc0.base.out_features;

        let cat = ctx.alloc_dev(n_cat)?;
        let gn1 = ctx.alloc_dev(n_cat)?;
        let act1 = ctx.alloc_dev(n_cat)?;
        let c1 = ctx.alloc_dev(n_cat)?;
        let se_pool = ctx.alloc_dev(batch * c_cat)?;
        let se_fc0_out = ctx.alloc_dev(batch * mid_c)?;
        let se_act = ctx.alloc_dev(batch * mid_c)?;
        let se_fc2_out = ctx.alloc_dev(batch * c_cat)?;
        let se_sig = ctx.alloc_dev(batch * c_cat)?;
        let scaled = ctx.alloc_dev(n_cat)?;
        let post_se_sum = ctx.alloc_dev(n_cat)?;
        let gn3 = ctx.alloc_dev(n_cat)?;
        let act3 = ctx.alloc_dev(n_cat)?;
        let out = ctx.alloc_dev(n_out)?;

        let mut cmd = ctx.dev.begin_batch()?;
        ctx.fwd.concat_channels_f32(
            &mut cmd,
            x.view(),
            content_feat.view(),
            cat.view(),
            batch,
            c_x,
            c_content,
            hw,
        )?;
        self.norm1.forward(
            ctx.fwd,
            &mut cmd,
            cat.view(),
            gn1.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        ctx.fwd.activation_f32(
            &mut cmd,
            gn1.view(),
            act1.view(),
            n_cat,
            VisionActivation::Silu,
        )?;
        self.conv1.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            act1.view(),
            c1.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.fwd.adaptive_avg_pool2d_1x1_f32(
            &mut cmd,
            c1.view(),
            se_pool.view(),
            batch * c_cat,
            hw,
        )?;
        self.se_fc0.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            se_pool.view(),
            se_fc0_out.view(),
            batch,
        )?;
        ctx.fwd.activation_f32(
            &mut cmd,
            se_fc0_out.view(),
            se_act.view(),
            batch * mid_c,
            VisionActivation::Silu,
        )?;
        self.se_fc2.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            se_act.view(),
            se_fc2_out.view(),
            batch,
        )?;
        ctx.fwd.activation_f32(
            &mut cmd,
            se_fc2_out.view(),
            se_sig.view(),
            batch * c_cat,
            VisionActivation::Sigmoid,
        )?;
        ctx.fwd.channel_modulate_f32(
            &mut cmd,
            c1.view(),
            se_sig.view(),
            scaled.view(),
            batch,
            c_cat,
            hw,
            ChannelModMode::MulScale,
            VisionActivation::None,
        )?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            scaled.view(),
            cat.view(),
            post_se_sum.view(),
            n_cat,
            1.0,
            1.0,
        )?;
        self.norm3.forward(
            ctx.fwd,
            &mut cmd,
            post_se_sum.view(),
            gn3.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        ctx.fwd.activation_f32(
            &mut cmd,
            gn3.view(),
            act3.view(),
            n_cat,
            VisionActivation::Silu,
        )?;
        self.down_channel.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            act3.view(),
            out.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;
        drop(scaled);

        Ok((
            out,
            ChannelAttnTape {
                cat,
                gn1,
                act1,
                c1,
                se_pool,
                se_fc0_out,
                se_act,
                se_fc2_out,
                se_sig,
                post_se_sum,
                gn3,
                act3,
                c_x,
                c_content,
                h,
                w,
            },
        ))
    }

    fn backward(
        &self,
        ctx: &TapeCtx<'_, B>,
        tape: &ChannelAttnTape<B>,
        dout: &B::Buffer,
        batch: usize,
    ) -> Result<B::Buffer> {
        let c_cat = tape.c_x + tape.c_content;
        let hw = tape.h * tape.w;
        let n_cat = batch * c_cat * hw;
        let mid_c = self.se_fc0.base.out_features;

        let d_act3 = ctx.alloc_dev(n_cat)?;
        let d_gn3 = ctx.alloc_dev(n_cat)?;
        let d_post = ctx.alloc_dev(n_cat)?;
        let d_c1 = ctx.alloc_dev(n_cat)?;
        let d_se_sig = ctx.alloc_dev(batch * c_cat)?;
        let d_se_fc2 = ctx.alloc_dev(batch * c_cat)?;
        let d_se_act = ctx.alloc_dev(batch * mid_c)?;
        let d_se_fc0 = ctx.alloc_dev(batch * mid_c)?;
        let d_se_pool = ctx.alloc_dev(batch * c_cat)?;
        let d_act1 = ctx.alloc_dev(n_cat)?;
        let d_gn1 = ctx.alloc_dev(n_cat)?;
        let d_cat = ctx.alloc_dev(n_cat)?;
        let dx = ctx.alloc_dev(batch * tape.c_x * hw)?;
        let d_content_discard = ctx.alloc_dev(batch * tape.c_content * hw)?;

        let mut cmd = ctx.dev.begin_batch()?;
        self.down_channel.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.act3.view(),
            dout.view(),
            d_act3.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.vtrain.activation_bwd_f32(
            &mut cmd,
            tape.gn3.view(),
            d_act3.view(),
            d_gn3.view(),
            n_cat,
            VisionActivation::Silu,
            0.0,
        )?;
        ctx.vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.post_se_sum.view(),
            d_gn3.view(),
            Some(self.norm3.weight.view()),
            d_post.view(),
            batch,
            c_cat,
            hw,
            self.norm3.num_groups,
            self.norm3.eps,
            0.0,
        )?;
        // Scale channel_modulate backward -> d_c1 + d_se_sig
        ctx.vtrain.channel_modulate_bwd_f32(
            &mut cmd,
            tape.c1.view(),
            tape.se_sig.view(),
            d_post.view(),
            d_c1.view(),
            d_se_sig.view(),
            batch,
            c_cat,
            hw,
            ChannelModMode::MulScale,
        )?;
        // SE MLP backward -> accumulates into d_c1 (`beta = 1.0`)
        ctx.vtrain.activation_bwd_f32(
            &mut cmd,
            tape.se_fc2_out.view(),
            d_se_sig.view(),
            d_se_fc2.view(),
            batch * c_cat,
            VisionActivation::Sigmoid,
            0.0,
        )?;
        self.se_fc2.backward(
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.se_act.view(),
            d_se_fc2.view(),
            d_se_act.view(),
            batch,
            0.0,
        )?;
        ctx.vtrain.activation_bwd_f32(
            &mut cmd,
            tape.se_fc0_out.view(),
            d_se_act.view(),
            d_se_fc0.view(),
            batch * mid_c,
            VisionActivation::Silu,
            0.0,
        )?;
        self.se_fc0.backward(
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.se_pool.view(),
            d_se_fc0.view(),
            d_se_pool.view(),
            batch,
            0.0,
        )?;
        ctx.vtrain.adaptive_avg_pool2d_1x1_bwd_f32(
            &mut cmd,
            d_se_pool.view(),
            d_c1.view(),
            batch * c_cat,
            hw,
            1.0,
        )?;
        // conv1 -> silu -> norm1 + residual from `post_se_sum = scaled + cat`
        self.conv1.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.act1.view(),
            d_c1.view(),
            d_act1.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.vtrain.activation_bwd_f32(
            &mut cmd,
            tape.gn1.view(),
            d_act1.view(),
            d_gn1.view(),
            n_cat,
            VisionActivation::Silu,
            0.0,
        )?;
        ctx.vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.cat.view(),
            d_gn1.view(),
            Some(self.norm1.weight.view()),
            d_cat.view(),
            batch,
            c_cat,
            hw,
            self.norm1.num_groups,
            self.norm1.eps,
            0.0,
        )?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            d_cat.view(),
            d_post.view(),
            d_cat.view(),
            n_cat,
            1.0,
            1.0,
        )?;
        ctx.vtrain.split_channels_f32(
            &mut cmd,
            d_cat.view(),
            dx.view(),
            d_content_discard.view(),
            batch,
            tape.c_x,
            tape.c_content,
            hw,
            0.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        Ok(dx)
    }
}

// ============================================================================
// 5. TrainOffsetRefStrucInter (RSI deformable offset predictor)
// ============================================================================
#[derive(Debug)]
struct TrainOffsetRefStrucInter<B: Backend> {
    gnorm_s: GpuGroupNorm<B>,
    style_proj_in: TrainConv2d<B>,
    ln_s: GpuLayerNorm<B>,
    gnorm_c: GpuGroupNorm<B>,
    content_proj_in: TrainConv2d<B>,
    ln_c: GpuLayerNorm<B>,
    cross_attn: TrainCrossAttention<B>,
    ln_ff: GpuLayerNorm<B>,
    ff: TrainFeedForwardGeGlu<B>,
    gnorm_out: GpuGroupNorm<B>,
    proj_out: TrainConv2d<B>,
}

#[derive(Debug)]
struct OffsetTape<B: Backend> {
    res_h: B::Buffer,
    s1: B::Buffer,
    s_seq: B::Buffer,
    c1: B::Buffer,
    c_seq: B::Buffer,
    attn_out: B::Buffer,
    attn_tape: AttnTape<B>,
    ff_tape: FfTape<B>,
    nchw: B::Buffer,
    gn_out: B::Buffer,
    h: usize,
    w: usize,
}

impl<B: Backend> TrainOffsetRefStrucInter<B> {
    #[allow(clippy::too_many_arguments)]
    fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        heads: usize,
        groups: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        Ok(Self {
            gnorm_s: GpuGroupNorm::load(dev, store, &format!("{prefix}.gnorm_s"), groups, 1e-6)?,
            style_proj_in: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.style_proj_in"),
                1,
                0,
                rank,
                alpha,
            )?,
            ln_s: GpuLayerNorm::load(dev, store, &format!("{prefix}.ln_s"))?,
            gnorm_c: GpuGroupNorm::load(dev, store, &format!("{prefix}.gnorm_c"), groups, 1e-6)?,
            content_proj_in: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.content_proj_in"),
                1,
                0,
                rank,
                alpha,
            )?,
            ln_c: GpuLayerNorm::load(dev, store, &format!("{prefix}.ln_c"))?,
            cross_attn: TrainCrossAttention::load(
                dev,
                store,
                bank,
                &format!("{prefix}.cross_attention"),
                heads,
                rank,
                alpha,
            )?,
            ln_ff: GpuLayerNorm::load(dev, store, &format!("{prefix}.ln_ff"))?,
            ff: TrainFeedForwardGeGlu::load(
                dev,
                store,
                bank,
                &format!("{prefix}.ff"),
                rank,
                alpha,
            )?,
            gnorm_out: GpuGroupNorm::load(
                dev,
                store,
                &format!("{prefix}.gnorm_out"),
                groups,
                1e-6,
            )?,
            proj_out: TrainConv2d::load(
                dev,
                store,
                bank,
                &format!("{prefix}.proj_out"),
                1,
                0,
                rank,
                alpha,
            )?,
        })
    }

    fn forward(
        &self,
        ctx: &TapeCtx<'_, B>,
        res_h: &B::Buffer,
        style_c: &B::Buffer,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<(B::Buffer, OffsetTape<B>, f64)> {
        let cs = self.style_proj_in.base.c_in;
        let cc = self.content_proj_in.base.c_in;
        let hw = h * w;
        let rows = batch * hw;
        let ns = batch * cs * hw;
        let nc = batch * cc * hw;

        let res_h_saved = ctx.clone_buf(res_h, nc)?;
        let s1 = ctx.alloc_dev(ns)?;
        let s2 = ctx.alloc_dev(ns)?;
        let s_seq = ctx.alloc_dev(ns)?;
        let s_ln = ctx.alloc_dev(ns)?;
        let c1 = ctx.alloc_dev(nc)?;
        let c2 = ctx.alloc_dev(nc)?;
        let c_seq = ctx.alloc_dev(nc)?;
        let c_ln = ctx.alloc_dev(nc)?;

        let mut cmd = ctx.dev.begin_batch()?;
        self.gnorm_s.forward(
            ctx.fwd,
            &mut cmd,
            style_c.view(),
            s1.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.style_proj_in.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            s1.view(),
            s2.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.fwd
            .nchw_to_nhwc_f32(&mut cmd, s2.view(), s_seq.view(), batch, cs, hw)?;
        self.ln_s
            .forward(ctx.fwd, &mut cmd, s_seq.view(), s_ln.view(), rows)?;

        self.gnorm_c.forward(
            ctx.fwd,
            &mut cmd,
            res_h_saved.view(),
            c1.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.content_proj_in.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            c1.view(),
            c2.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.fwd
            .nchw_to_nhwc_f32(&mut cmd, c2.view(), c_seq.view(), batch, cc, hw)?;
        self.ln_c
            .forward(ctx.fwd, &mut cmd, c_seq.view(), c_ln.view(), rows)?;
        cmd.commit_and_wait()?;
        drop(s2);
        drop(c2);

        let (attn_out, attn_tape) = self.cross_attn.forward(ctx, &s_ln, &c_ln, batch, hw, hw)?;
        drop(s_ln);
        drop(c_ln);
        let ff_in = ctx.alloc_dev(ns)?;
        let mut cmd = ctx.dev.begin_batch()?;
        self.ln_ff
            .forward(ctx.fwd, &mut cmd, attn_out.view(), ff_in.view(), rows)?;
        cmd.commit_and_wait()?;

        let (ff_out, ff_tape) = self.ff.forward(ctx, &ff_in, rows)?;
        drop(ff_in);

        let sum = ctx.alloc_dev(ns)?;
        let nchw = ctx.alloc_dev(ns)?;
        let gn_out = ctx.alloc_dev(ns)?;
        let n_off = batch * 18 * hw;
        let offset_out = ctx.dev.alloc_buffer(n_off * 4, Placement::Host)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            attn_out.view(),
            ff_out.view(),
            sum.view(),
            ns,
            1.0,
            1.0,
        )?;
        ctx.fwd.nhwc_to_nchw_f32(
            &mut cmd,
            sum.view(),
            nchw.view(),
            batch,
            cs,
            hw,
            VisionActivation::None,
        )?;
        self.gnorm_out.forward(
            ctx.fwd,
            &mut cmd,
            nchw.view(),
            gn_out.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.proj_out.forward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            gn_out.view(),
            offset_out.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;
        drop(ff_out);
        drop(sum);

        let off_host = read_host_f32_slice::<B>(&offset_out, n_off)?;
        let off_l1_mean =
            off_host.iter().map(|&v| f64::from(v.abs())).sum::<f64>() / (n_off.max(1) as f64);

        Ok((
            offset_out,
            OffsetTape {
                res_h: res_h_saved,
                s1,
                s_seq,
                c1,
                c_seq,
                attn_out,
                attn_tape,
                ff_tape,
                nchw,
                gn_out,
                h,
                w,
            },
            off_l1_mean,
        ))
    }

    /// Backpropagates `d_offset` through `OffsetRefStrucInter`, accumulating gradient into
    /// `d_res_h` (`beta = 1.0`).
    fn backward(
        &self,
        ctx: &TapeCtx<'_, B>,
        tape: &OffsetTape<B>,
        d_offset: &B::Buffer,
        d_res_h: &B::Buffer,
        batch: usize,
    ) -> Result<()> {
        let cs = self.style_proj_in.base.c_in;
        let cc = self.content_proj_in.base.c_in;
        let hw = tape.h * tape.w;
        let rows = batch * hw;
        let ns = batch * cs * hw;
        let nc = batch * cc * hw;

        let d_gn_out = ctx.alloc_dev(ns)?;
        let d_nchw = ctx.alloc_dev(ns)?;
        let d_sum = ctx.alloc_dev(ns)?;
        let mut cmd = ctx.dev.begin_batch()?;
        self.proj_out.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.gn_out.view(),
            d_offset.view(),
            d_gn_out.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.nchw.view(),
            d_gn_out.view(),
            Some(self.gnorm_out.weight.view()),
            d_nchw.view(),
            batch,
            cs,
            hw,
            self.gnorm_out.num_groups,
            self.gnorm_out.eps,
            0.0,
        )?;
        ctx.fwd
            .nchw_to_nhwc_f32(&mut cmd, d_nchw.view(), d_sum.view(), batch, cs, hw)?;
        cmd.commit_and_wait()?;
        drop(d_gn_out);
        drop(d_nchw);

        let d_ff_in = self.ff.backward(ctx, &tape.ff_tape, &d_sum)?;
        let d_attn = ctx.alloc_dev(ns)?;
        let mut cmd = ctx.dev.begin_batch()?;
        ctx.vtrain.layernorm_bwd_f32(
            &mut cmd,
            tape.attn_out.view(),
            d_ff_in.view(),
            Some(self.ln_ff.weight.view()),
            d_attn.view(),
            rows,
            cs,
            1e-5,
            0.0,
        )?;
        ctx.fwd.add_scaled_f32(
            &mut cmd,
            d_attn.view(),
            d_sum.view(),
            d_attn.view(),
            ns,
            1.0,
            1.0,
        )?;
        cmd.commit_and_wait()?;
        drop(d_ff_in);
        drop(d_sum);

        let (d_s_ln, opt_d_c_ln) =
            self.cross_attn
                .backward(ctx, &tape.attn_tape, &d_attn, batch, false, None)?;
        let d_c_ln = opt_d_c_ln.ok_or_else(|| {
            FontDiffuserError::InvalidArg("missing d_c_ln in OffsetRefStrucInter".to_owned())
        })?;
        drop(d_attn);

        // Style branch: ln_s -> style_proj_in (updates style_proj_in LoRA; d_style_c discarded)
        let d_s_seq = ctx.alloc_dev(ns)?;
        let d_s2 = ctx.alloc_dev(ns)?;
        let d_s1_discard = ctx.alloc_dev(ns)?;
        // Content branch: ln_c -> content_proj_in -> gnorm_c -> accumulates into d_res_h
        let d_c_seq = ctx.alloc_dev(nc)?;
        let d_c2 = ctx.alloc_dev(nc)?;
        let d_c1 = ctx.alloc_dev(nc)?;

        let mut cmd = ctx.dev.begin_batch()?;
        ctx.vtrain.layernorm_bwd_f32(
            &mut cmd,
            tape.s_seq.view(),
            d_s_ln.view(),
            Some(self.ln_s.weight.view()),
            d_s_seq.view(),
            rows,
            cs,
            1e-5,
            0.0,
        )?;
        ctx.fwd.nhwc_to_nchw_f32(
            &mut cmd,
            d_s_seq.view(),
            d_s2.view(),
            batch,
            cs,
            hw,
            VisionActivation::None,
        )?;
        self.style_proj_in.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.s1.view(),
            d_s2.view(),
            d_s1_discard.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;

        ctx.vtrain.layernorm_bwd_f32(
            &mut cmd,
            tape.c_seq.view(),
            d_c_ln.view(),
            Some(self.ln_c.weight.view()),
            d_c_seq.view(),
            rows,
            cc,
            1e-5,
            0.0,
        )?;
        ctx.fwd.nhwc_to_nchw_f32(
            &mut cmd,
            d_c_seq.view(),
            d_c2.view(),
            batch,
            cc,
            hw,
            VisionActivation::None,
        )?;
        self.content_proj_in.backward(
            ctx.fwd,
            ctx.vtrain,
            ctx.bank,
            ctx.scratch,
            &mut cmd,
            tape.c1.view(),
            d_c2.view(),
            d_c1.view(),
            batch,
            tape.h,
            tape.w,
            0.0,
        )?;
        ctx.vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.res_h.view(),
            d_c1.view(),
            Some(self.gnorm_c.weight.view()),
            d_res_h.view(),
            batch,
            cc,
            hw,
            self.gnorm_c.num_groups,
            self.gnorm_c.eps,
            1.0, // accumulate onto existing d_res_h from deform_conv2d_3x3_bwd
        )?;
        cmd.commit_and_wait()?;
        Ok(())
    }
}

// ============================================================================
// 6. Down / Mid / Up blocks + TrainableUNet
// ============================================================================
#[derive(Debug)]
struct TrainDownPlain<B: Backend> {
    resnets: Vec<TrainResnetBlock2D<B>>,
    downsample: Option<TrainConv2d<B>>,
}

#[derive(Debug)]
struct TrainDownMca<B: Backend> {
    content_attns: Vec<TrainChannelAttnBlock<B>>,
    resnets: Vec<TrainResnetBlock2D<B>>,
    style_attns: Vec<TrainSpatialTransformer<B>>,
    downsample: Option<TrainConv2d<B>>,
    content_index: usize,
}

#[derive(Debug)]
enum TrainDownKind<B: Backend> {
    Plain(TrainDownPlain<B>),
    Mca(TrainDownMca<B>),
}

#[derive(Debug)]
struct TrainMidMca<B: Backend> {
    resnet0: TrainResnetBlock2D<B>,
    content_attn: TrainChannelAttnBlock<B>,
    resnet1: TrainResnetBlock2D<B>,
    style_attn: TrainSpatialTransformer<B>,
}

#[derive(Debug)]
struct TrainUpPlain<B: Backend> {
    resnets: Vec<TrainResnetBlock2D<B>>,
    upsample: Option<TrainConv2d<B>>,
}

#[derive(Debug)]
struct TrainUpRsi<B: Backend> {
    sc_offsets: Vec<TrainOffsetRefStrucInter<B>>,
    dcn_deforms: Vec<GpuConv2d<B>>,
    resnets: Vec<TrainResnetBlock2D<B>>,
    attns: Vec<TrainSpatialTransformer<B>>,
    upsample: Option<TrainConv2d<B>>,
    style_struct_idx: usize,
}

#[derive(Debug)]
enum TrainUpKind<B: Backend> {
    Plain(TrainUpPlain<B>),
    Rsi(TrainUpRsi<B>),
}

#[derive(Debug)]
struct DownPlainTape<B: Backend> {
    resnets: Vec<ResnetTape<B>>,
    ds_in: Option<(B::Buffer, usize, usize, usize)>,
}

#[derive(Debug)]
struct DownMcaTape<B: Backend> {
    layers: Vec<(ChannelAttnTape<B>, ResnetTape<B>, SpatialTape<B>)>,
    ds_in: Option<(B::Buffer, usize, usize, usize)>,
}

#[derive(Debug)]
enum DownTape<B: Backend> {
    Plain(DownPlainTape<B>),
    Mca(DownMcaTape<B>),
}

#[derive(Debug)]
struct UpPlainTape<B: Backend> {
    layers: Vec<(ResnetTape<B>, usize, usize)>, // (rn_tape, cur_c, skip_c)
    up_conv_in: Option<(B::Buffer, usize, usize, usize)>, // (up_nearest_out, c, nh, nw)
}

#[derive(Debug)]
struct UpRsiLayerTape<B: Backend> {
    skip_buf: B::Buffer,
    skip_c: usize,
    cur_c: usize,
    offset_buf: B::Buffer,
    offset_tape: OffsetTape<B>,
    rn_tape: ResnetTape<B>,
    attn_tape: SpatialTape<B>,
    h: usize,
    w: usize,
}

#[derive(Debug)]
struct UpRsiTape<B: Backend> {
    layers: Vec<UpRsiLayerTape<B>>,
    up_conv_in: Option<(B::Buffer, usize, usize, usize)>,
}

#[derive(Debug)]
enum UpTape<B: Backend> {
    Plain(UpPlainTape<B>),
    Rsi(UpRsiTape<B>),
}

/// Complete activation tape saved by [`TrainableUNet::forward`] and consumed by
/// [`TrainableUNet::backward`].
#[derive(Debug)]
pub struct UNetTape<B: Backend> {
    t_sin: B::Buffer,
    t_lin1: B::Buffer,
    t_silu: B::Buffer,
    down_tapes: Vec<DownTape<B>>,
    mid_rn0: ResnetTape<B>,
    mid_ca: ChannelAttnTape<B>,
    mid_rn1: ResnetTape<B>,
    mid_sa: SpatialTape<B>,
    up_tapes: Vec<UpTape<B>>,
    post_in: B::Buffer,
    post_gn: B::Buffer,
    post_act: B::Buffer,
    res: usize,
    batch: usize,
}

/// Complete differentiable FontDiffuser UNet (`78.71M` frozen base + `279` Rank-`r` LoRA pairs).
#[derive(Debug)]
pub struct TrainableUNet<B: Backend> {
    conv_in: TrainConv2d<B>,
    time_linear_1: TrainLinear<B>,
    time_linear_2: TrainLinear<B>,
    down_blocks: Vec<TrainDownKind<B>>,
    mid_block: TrainMidMca<B>,
    up_blocks: Vec<TrainUpKind<B>>,
    conv_norm_out: GpuGroupNorm<B>,
    conv_out: TrainConv2d<B>,
}

impl<B: Backend> TrainableUNet<B> {
    /// Loads all `unet.*` base weights and registers all 279 eligible Rank-`r` LoRA adapters in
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
        let chs = [64_usize, 128, 256, 512];
        let groups = 32_usize;
        let eps = 1e-5_f32;
        let heads = 1_usize;

        let conv_in = TrainConv2d::load(dev, store, bank, "unet.conv_in", 1, 1, rank, alpha)?;
        let time_linear_1 = TrainLinear::load(
            dev,
            store,
            bank,
            "unet.time_embedding.linear_1",
            rank,
            alpha,
        )?;
        let time_linear_2 = TrainLinear::load(
            dev,
            store,
            bank,
            "unet.time_embedding.linear_2",
            rank,
            alpha,
        )?;

        let mut down_blocks = Vec::with_capacity(4);
        let mut prev_c = chs[0];
        for (i, &out_c) in chs.iter().enumerate() {
            let is_final = i == 3;
            let pfx = format!("unet.down_blocks.{i}");
            let ds = if is_final {
                None
            } else {
                Some(TrainConv2d::load(
                    dev,
                    store,
                    bank,
                    &format!("{pfx}.downsamplers.0.conv"),
                    2,
                    1,
                    rank,
                    alpha,
                )?)
            };
            if i == 1 || i == 2 {
                let mut ca = Vec::with_capacity(2);
                let mut rs = Vec::with_capacity(2);
                let mut sa = Vec::with_capacity(2);
                for l in 0..2 {
                    let in_c = if l == 0 { prev_c } else { out_c };
                    ca.push(TrainChannelAttnBlock::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.content_attentions.{l}"),
                        groups,
                        rank,
                        alpha,
                    )?);
                    rs.push(TrainResnetBlock2D::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.resnets.{l}"),
                        in_c,
                        out_c,
                        groups,
                        eps,
                        rank,
                        alpha,
                    )?);
                    sa.push(TrainSpatialTransformer::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.style_attentions.{l}"),
                        heads,
                        groups,
                        rank,
                        alpha,
                    )?);
                }
                down_blocks.push(TrainDownKind::Mca(TrainDownMca {
                    content_attns: ca,
                    resnets: rs,
                    style_attns: sa,
                    downsample: ds,
                    content_index: i,
                }));
            } else {
                let mut rs = Vec::with_capacity(2);
                for l in 0..2 {
                    let in_c = if l == 0 { prev_c } else { out_c };
                    rs.push(TrainResnetBlock2D::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.resnets.{l}"),
                        in_c,
                        out_c,
                        groups,
                        eps,
                        rank,
                        alpha,
                    )?);
                }
                down_blocks.push(TrainDownKind::Plain(TrainDownPlain {
                    resnets: rs,
                    downsample: ds,
                }));
            }
            prev_c = out_c;
        }

        let mid_block = TrainMidMca {
            resnet0: TrainResnetBlock2D::load(
                dev,
                store,
                bank,
                "unet.mid_block.resnets.0",
                512,
                512,
                groups,
                eps,
                rank,
                alpha,
            )?,
            content_attn: TrainChannelAttnBlock::load(
                dev,
                store,
                bank,
                "unet.mid_block.content_attentions.0",
                groups,
                rank,
                alpha,
            )?,
            resnet1: TrainResnetBlock2D::load(
                dev,
                store,
                bank,
                "unet.mid_block.resnets.1",
                512,
                512,
                groups,
                eps,
                rank,
                alpha,
            )?,
            style_attn: TrainSpatialTransformer::load(
                dev,
                store,
                bank,
                "unet.mid_block.style_attentions.0",
                heads,
                groups,
                rank,
                alpha,
            )?,
        };

        let rev_chs = [512_usize, 256, 128, 64];
        let mut up_blocks = Vec::with_capacity(4);
        let mut prev_out = rev_chs[0];
        for (i, &out_c) in rev_chs.iter().enumerate() {
            let in_c = rev_chs[(i + 1).min(3)];
            let is_final = i == 3;
            let pfx = format!("unet.up_blocks.{i}");
            let up = if is_final {
                None
            } else {
                Some(TrainConv2d::load(
                    dev,
                    store,
                    bank,
                    &format!("{pfx}.upsamplers.0.conv"),
                    1,
                    1,
                    rank,
                    alpha,
                )?)
            };
            if i == 1 || i == 2 {
                let mut sc_offs = Vec::with_capacity(3);
                let mut dcns = Vec::with_capacity(3);
                let mut rs = Vec::with_capacity(3);
                let mut attns = Vec::with_capacity(3);
                for l in 0..3 {
                    let res_skip_c = if l == 2 { in_c } else { out_c };
                    let resnet_in = if l == 0 { prev_out } else { out_c };
                    sc_offs.push(TrainOffsetRefStrucInter::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.sc_interpreter_offsets.{l}"),
                        heads,
                        groups,
                        rank,
                        alpha,
                    )?);
                    dcns.push(GpuConv2d::load(
                        dev,
                        store,
                        &format!("{pfx}.dcn_deforms.{l}"),
                        1,
                        1,
                    )?);
                    rs.push(TrainResnetBlock2D::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.resnets.{l}"),
                        resnet_in + res_skip_c,
                        out_c,
                        groups,
                        eps,
                        rank,
                        alpha,
                    )?);
                    attns.push(TrainSpatialTransformer::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.attentions.{l}"),
                        heads,
                        groups,
                        rank,
                        alpha,
                    )?);
                }
                up_blocks.push(TrainUpKind::Rsi(TrainUpRsi {
                    sc_offsets: sc_offs,
                    dcn_deforms: dcns,
                    resnets: rs,
                    attns,
                    upsample: up,
                    style_struct_idx: 3 - i,
                }));
            } else {
                let mut rs = Vec::with_capacity(3);
                for l in 0..3 {
                    let res_skip_c = if l == 2 { in_c } else { out_c };
                    let resnet_in = if l == 0 { prev_out } else { out_c };
                    rs.push(TrainResnetBlock2D::load(
                        dev,
                        store,
                        bank,
                        &format!("{pfx}.resnets.{l}"),
                        resnet_in + res_skip_c,
                        out_c,
                        groups,
                        eps,
                        rank,
                        alpha,
                    )?);
                }
                up_blocks.push(TrainUpKind::Plain(TrainUpPlain {
                    resnets: rs,
                    upsample: up,
                }));
            }
            prev_out = out_c;
        }

        let conv_norm_out = GpuGroupNorm::load(dev, store, "unet.conv_norm_out", groups, eps)?;
        let conv_out = TrainConv2d::load(dev, store, bank, "unet.conv_out", 1, 1, rank, alpha)?;

        Ok(Self {
            conv_in,
            time_linear_1,
            time_linear_2,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
        })
    }

    /// Runs differentiable UNet forward on noisy sample `x: [B, 3, res, res]` with per-item
    /// discrete timesteps `timesteps: &[f32]` (length `B`).
    /// Returns `(eps_pred: [B, 3, res, res], offset_out_sum: f64, UNetTape<B>)`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &B,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        x: &B::Buffer,
        timesteps: &[f32],
        style_hid: &B::Buffer,
        content_pyr: &[(B::Buffer, usize, usize, usize)],
        style_struct_pyr: &[(B::Buffer, usize, usize, usize)],
        res: usize,
    ) -> Result<(B::Buffer, f64, UNetTape<B>)> {
        let batch = timesteps.len();
        let ctx = TapeCtx {
            dev,
            fwd,
            vtrain,
            bank,
            scratch,
        };

        // 1. Per-item sinusoidal time embedding `[B, 64] -> [B, 256]`
        let t_sin_cpu = compute_batched_sinusoidal_temb(timesteps, 64);
        let t_sin = WeightStore::upload_slice(dev, &t_sin_cpu)?;
        let t_lin1 = ctx.alloc_dev(batch * 256)?;
        let t_silu = ctx.alloc_dev(batch * 256)?;
        let temb = ctx.alloc_dev(batch * 256)?;
        let mut cur = ctx.alloc_dev(batch * 64 * res * res)?;

        let mut cmd = dev.begin_batch()?;
        self.time_linear_1.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            t_sin.view(),
            t_lin1.view(),
            batch,
        )?;
        fwd.activation_f32(
            &mut cmd,
            t_lin1.view(),
            t_silu.view(),
            batch * 256,
            VisionActivation::Silu,
        )?;
        self.time_linear_2.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            t_silu.view(),
            temb.view(),
            batch,
        )?;
        self.conv_in.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            x.view(),
            cur.view(),
            batch,
            res,
            res,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;

        let mut cur_c = 64_usize;
        let mut cur_h = res;
        let mut cur_w = res;
        let mut skips: Vec<(B::Buffer, usize)> = Vec::with_capacity(12);
        skips.push((ctx.clone_buf(&cur, batch * cur_c * cur_h * cur_w)?, cur_c));

        // 2. Down blocks
        let mut down_tapes = Vec::with_capacity(4);
        for blk in &self.down_blocks {
            match blk {
                TrainDownKind::Plain(db) => {
                    let mut rn_tapes = Vec::with_capacity(db.resnets.len());
                    for rn in &db.resnets {
                        let (next, rnt) = rn.forward(&ctx, cur, &temb, batch, cur_h, cur_w)?;
                        cur = next;
                        cur_c = rn.out_channels;
                        rn_tapes.push(rnt);
                        skips.push((ctx.clone_buf(&cur, batch * cur_c * cur_h * cur_w)?, cur_c));
                    }
                    let ds_in = if let Some(ds) = &db.downsample {
                        let nh = cur_h / 2;
                        let nw = cur_w / 2;
                        let next = ctx.alloc_dev(batch * ds.base.c_out * nh * nw)?;
                        let mut cmd = dev.begin_batch()?;
                        ds.forward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            cur.view(),
                            next.view(),
                            batch,
                            cur_h,
                            cur_w,
                            VisionActivation::None,
                        )?;
                        cmd.commit_and_wait()?;
                        let saved = (cur, cur_c, cur_h, cur_w);
                        cur = next;
                        cur_c = ds.base.c_out;
                        cur_h = nh;
                        cur_w = nw;
                        skips.push((ctx.clone_buf(&cur, batch * cur_c * cur_h * cur_w)?, cur_c));
                        Some(saved)
                    } else {
                        None
                    };
                    down_tapes.push(DownTape::Plain(DownPlainTape {
                        resnets: rn_tapes,
                        ds_in,
                    }));
                }
                TrainDownKind::Mca(mca) => {
                    let (ref cf_buf, cf_c, _, _) = content_pyr[mca.content_index];
                    let mut layers = Vec::with_capacity(mca.resnets.len());
                    for ((ca, rn), sa) in mca
                        .content_attns
                        .iter()
                        .zip(mca.resnets.iter())
                        .zip(mca.style_attns.iter())
                    {
                        let (ca_out, cat) =
                            ca.forward(&ctx, &cur, cur_c, cf_buf, cf_c, batch, cur_h, cur_w)?;
                        drop(cur);
                        let (rn_out, rnt) = rn.forward(&ctx, ca_out, &temb, batch, cur_h, cur_w)?;
                        cur_c = rn.out_channels;
                        let (sa_out, sat) =
                            sa.forward(&ctx, rn_out, style_hid, 9, batch, cur_h, cur_w)?;
                        cur = sa_out;
                        layers.push((cat, rnt, sat));
                        skips.push((ctx.clone_buf(&cur, batch * cur_c * cur_h * cur_w)?, cur_c));
                    }
                    let ds_in = if let Some(ds) = &mca.downsample {
                        let nh = cur_h / 2;
                        let nw = cur_w / 2;
                        let next = ctx.alloc_dev(batch * ds.base.c_out * nh * nw)?;
                        let mut cmd = dev.begin_batch()?;
                        ds.forward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            cur.view(),
                            next.view(),
                            batch,
                            cur_h,
                            cur_w,
                            VisionActivation::None,
                        )?;
                        cmd.commit_and_wait()?;
                        let saved = (cur, cur_c, cur_h, cur_w);
                        cur = next;
                        cur_c = ds.base.c_out;
                        cur_h = nh;
                        cur_w = nw;
                        skips.push((ctx.clone_buf(&cur, batch * cur_c * cur_h * cur_w)?, cur_c));
                        Some(saved)
                    } else {
                        None
                    };
                    down_tapes.push(DownTape::Mca(DownMcaTape { layers, ds_in }));
                }
            }
        }

        // 3. Mid block
        let (ref mid_cf, mid_cf_c, _, _) = content_pyr[3];
        let (m0, mid_rn0) = self
            .mid_block
            .resnet0
            .forward(&ctx, cur, &temb, batch, cur_h, cur_w)?;
        let (mc, mid_ca) = self
            .mid_block
            .content_attn
            .forward(&ctx, &m0, cur_c, mid_cf, mid_cf_c, batch, cur_h, cur_w)?;
        drop(m0);
        let (m1, mid_rn1) = self
            .mid_block
            .resnet1
            .forward(&ctx, mc, &temb, batch, cur_h, cur_w)?;
        let (ms, mid_sa) = self
            .mid_block
            .style_attn
            .forward(&ctx, m1, style_hid, 9, batch, cur_h, cur_w)?;
        cur = ms;

        // 4. Up blocks
        let mut up_tapes = Vec::with_capacity(4);
        let mut offset_out_sum = 0.0_f64;
        for blk in &self.up_blocks {
            match blk {
                TrainUpKind::Plain(ub) => {
                    let mut layers = Vec::with_capacity(ub.resnets.len());
                    for rn in &ub.resnets {
                        let (skip_buf, skip_c) = skips.pop().ok_or_else(|| {
                            FontDiffuserError::InvalidArg("UNet skip stack underflow".to_owned())
                        })?;
                        let cat = ctx.alloc_dev(batch * (cur_c + skip_c) * cur_h * cur_w)?;
                        let mut cmd = dev.begin_batch()?;
                        fwd.concat_channels_f32(
                            &mut cmd,
                            cur.view(),
                            skip_buf.view(),
                            cat.view(),
                            batch,
                            cur_c,
                            skip_c,
                            cur_h * cur_w,
                        )?;
                        cmd.commit_and_wait()?;
                        drop(cur);
                        drop(skip_buf);
                        let prev_cur_c = cur_c;
                        let (next, rnt) = rn.forward(&ctx, cat, &temb, batch, cur_h, cur_w)?;
                        cur = next;
                        cur_c = rn.out_channels;
                        layers.push((rnt, prev_cur_c, skip_c));
                    }
                    let up_conv_in = if let Some(up_conv) = &ub.upsample {
                        let nh = cur_h * 2;
                        let nw = cur_w * 2;
                        let up_near = ctx.alloc_dev(batch * cur_c * nh * nw)?;
                        let next = ctx.alloc_dev(batch * up_conv.base.c_out * nh * nw)?;
                        let mut cmd = dev.begin_batch()?;
                        fwd.upsample_nearest_f32(
                            &mut cmd,
                            cur.view(),
                            up_near.view(),
                            batch * cur_c,
                            cur_h,
                            cur_w,
                            nh,
                            nw,
                        )?;
                        up_conv.forward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            up_near.view(),
                            next.view(),
                            batch,
                            nh,
                            nw,
                            VisionActivation::None,
                        )?;
                        cmd.commit_and_wait()?;
                        drop(cur);
                        cur = next;
                        let saved = (up_near, cur_c, nh, nw);
                        cur_h = nh;
                        cur_w = nw;
                        Some(saved)
                    } else {
                        None
                    };
                    up_tapes.push(UpTape::Plain(UpPlainTape { layers, up_conv_in }));
                }
                TrainUpKind::Rsi(rsi) => {
                    let (ref sc_feat, _, _, _) = style_struct_pyr[rsi.style_struct_idx];
                    let mut layers = Vec::with_capacity(rsi.resnets.len());
                    let mut block_off_sum = 0.0_f64;
                    for (((sc_off, dcn), rn), attn) in rsi
                        .sc_offsets
                        .iter()
                        .zip(rsi.dcn_deforms.iter())
                        .zip(rsi.resnets.iter())
                        .zip(rsi.attns.iter())
                    {
                        let (skip_buf, skip_c) = skips.pop().ok_or_else(|| {
                            FontDiffuserError::InvalidArg(
                                "UNet RSI skip stack underflow".to_owned(),
                            )
                        })?;
                        let (offset_buf, offset_tape, off_l1) =
                            sc_off.forward(&ctx, &skip_buf, sc_feat, batch, cur_h, cur_w)?;
                        block_off_sum += off_l1;

                        let deformed = ctx.alloc_dev(batch * skip_c * cur_h * cur_w)?;
                        let cat = ctx.alloc_dev(batch * (cur_c + skip_c) * cur_h * cur_w)?;
                        let mut cmd = dev.begin_batch()?;
                        fwd.deform_conv2d_3x3_nchw_f32(
                            &mut cmd,
                            skip_buf.view(),
                            offset_buf.view(),
                            dcn.weight.view(),
                            dcn.bias.as_ref().map(DeviceBuffer::view),
                            deformed.view(),
                            scratch.col.view(),
                            scratch.gemm.view(),
                            batch,
                            skip_c,
                            skip_c,
                            cur_h,
                            cur_w,
                        )?;
                        fwd.concat_channels_f32(
                            &mut cmd,
                            cur.view(),
                            deformed.view(),
                            cat.view(),
                            batch,
                            cur_c,
                            skip_c,
                            cur_h * cur_w,
                        )?;
                        cmd.commit_and_wait()?;
                        drop(cur);
                        drop(deformed);

                        let prev_cur_c = cur_c;
                        let (rn_out, rn_tape) =
                            rn.forward(&ctx, cat, &temb, batch, cur_h, cur_w)?;
                        cur_c = rn.out_channels;
                        let (attn_out, attn_tape) =
                            attn.forward(&ctx, rn_out, style_hid, 9, batch, cur_h, cur_w)?;
                        cur = attn_out;
                        layers.push(UpRsiLayerTape {
                            skip_buf,
                            skip_c,
                            cur_c: prev_cur_c,
                            offset_buf,
                            offset_tape,
                            rn_tape,
                            attn_tape,
                            h: cur_h,
                            w: cur_w,
                        });
                    }
                    offset_out_sum += block_off_sum / (rsi.resnets.len() as f64);

                    let up_conv_in = if let Some(up_conv) = &rsi.upsample {
                        let nh = cur_h * 2;
                        let nw = cur_w * 2;
                        let up_near = ctx.alloc_dev(batch * cur_c * nh * nw)?;
                        let next = ctx.alloc_dev(batch * up_conv.base.c_out * nh * nw)?;
                        let mut cmd = dev.begin_batch()?;
                        fwd.upsample_nearest_f32(
                            &mut cmd,
                            cur.view(),
                            up_near.view(),
                            batch * cur_c,
                            cur_h,
                            cur_w,
                            nh,
                            nw,
                        )?;
                        up_conv.forward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            up_near.view(),
                            next.view(),
                            batch,
                            nh,
                            nw,
                            VisionActivation::None,
                        )?;
                        cmd.commit_and_wait()?;
                        drop(cur);
                        cur = next;
                        let saved = (up_near, cur_c, nh, nw);
                        cur_h = nh;
                        cur_w = nw;
                        Some(saved)
                    } else {
                        None
                    };
                    up_tapes.push(UpTape::Rsi(UpRsiTape { layers, up_conv_in }));
                }
            }
        }

        // 5. Post-process: conv_norm_out -> SiLU -> conv_out (64 -> 3)
        let n_post = batch * 64 * cur_h * cur_w;
        let post_gn = ctx.alloc_dev(n_post)?;
        let post_act = ctx.alloc_dev(n_post)?;
        let eps_pred = ctx.alloc_dev(batch * 3 * cur_h * cur_w)?;
        let mut cmd = dev.begin_batch()?;
        self.conv_norm_out.forward(
            fwd,
            &mut cmd,
            cur.view(),
            post_gn.view(),
            batch,
            cur_h * cur_w,
            VisionActivation::None,
        )?;
        fwd.activation_f32(
            &mut cmd,
            post_gn.view(),
            post_act.view(),
            n_post,
            VisionActivation::Silu,
        )?;
        self.conv_out.forward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            post_act.view(),
            eps_pred.view(),
            batch,
            cur_h,
            cur_w,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;
        drop(temb);

        Ok((
            eps_pred,
            offset_out_sum,
            UNetTape {
                t_sin,
                t_lin1,
                t_silu,
                down_tapes,
                mid_rn0,
                mid_ca,
                mid_rn1,
                mid_sa,
                up_tapes,
                post_in: cur,
                post_gn,
                post_act,
                res,
                batch,
            },
        ))
    }

    /// Backpropagates `d_eps: [B, 3, res, res]` and the offset L1 loss weight (`0.25` in Stage 9)
    /// through the entire UNet, accumulating gradients into all 279 UNet LoRA adapters and
    /// returning `d_style_hid: [B, 9, 1024]` for
    /// [`crate::train::style_enc::TrainableStyleEncoder::backward`].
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
        tape: &UNetTape<B>,
        d_eps: &B::Buffer,
        offset_loss_weight: f32,
    ) -> Result<B::Buffer> {
        let batch = tape.batch;
        let res = tape.res;
        let ctx = TapeCtx {
            dev,
            fwd,
            vtrain,
            bank,
            scratch,
        };

        let d_temb = ctx.alloc_zero_dev(batch * 256)?;
        let d_style_hid = ctx.alloc_zero_dev(batch * 9 * 1024)?;

        // 5. Post-process backward
        let n_post = batch * 64 * res * res;
        let d_post_act = ctx.alloc_dev(n_post)?;
        let d_post_gn = ctx.alloc_dev(n_post)?;
        let mut d_cur = ctx.alloc_dev(n_post)?;
        let mut cmd = dev.begin_batch()?;
        self.conv_out.backward(
            fwd,
            vtrain,
            bank,
            scratch,
            &mut cmd,
            tape.post_act.view(),
            d_eps.view(),
            d_post_act.view(),
            batch,
            res,
            res,
            0.0,
        )?;
        vtrain.activation_bwd_f32(
            &mut cmd,
            tape.post_gn.view(),
            d_post_act.view(),
            d_post_gn.view(),
            n_post,
            VisionActivation::Silu,
            0.0,
        )?;
        vtrain.group_norm_bwd_f32(
            &mut cmd,
            tape.post_in.view(),
            d_post_gn.view(),
            Some(self.conv_norm_out.weight.view()),
            d_cur.view(),
            batch,
            64,
            res * res,
            self.conv_norm_out.num_groups,
            self.conv_norm_out.eps,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        drop(d_post_act);
        drop(d_post_gn);

        // 4. Up blocks backward (reverse order -> pushes d_skips in forward pop order)
        let mut d_skips: Vec<(B::Buffer, usize)> = Vec::with_capacity(12);
        for (blk, bt) in self.up_blocks.iter().zip(tape.up_tapes.iter()).rev() {
            match (blk, bt) {
                (TrainUpKind::Plain(ub), UpTape::Plain(ut)) => {
                    if let (Some(up_conv), Some((up_in, uc, nh, nw))) =
                        (&ub.upsample, &ut.up_conv_in)
                    {
                        let d_up_near = ctx.alloc_dev(batch * (*uc) * (*nh) * (*nw))?;
                        let d_prev = ctx.alloc_dev(batch * (*uc) * (*nh / 2) * (*nw / 2))?;
                        let mut cmd = dev.begin_batch()?;
                        up_conv.backward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            up_in.view(),
                            d_cur.view(),
                            d_up_near.view(),
                            batch,
                            *nh,
                            *nw,
                            0.0,
                        )?;
                        vtrain.upsample_nearest_bwd_f32(
                            &mut cmd,
                            d_up_near.view(),
                            d_prev.view(),
                            batch * (*uc),
                            *nh / 2,
                            *nw / 2,
                            *nh,
                            *nw,
                            0.0,
                        )?;
                        cmd.commit_and_wait()?;
                        d_cur = d_prev;
                    }
                    for (rn, (rnt, prev_cur_c, skip_c)) in
                        ub.resnets.iter().zip(ut.layers.iter()).rev()
                    {
                        let d_cat = rn.backward(&ctx, rnt, &d_cur, &d_temb, batch)?;
                        let hw = rnt.h * rnt.w;
                        let d_next_cur = ctx.alloc_dev(batch * (*prev_cur_c) * hw)?;
                        let d_skip = ctx.alloc_dev(batch * (*skip_c) * hw)?;
                        let mut cmd = dev.begin_batch()?;
                        vtrain.split_channels_f32(
                            &mut cmd,
                            d_cat.view(),
                            d_next_cur.view(),
                            d_skip.view(),
                            batch,
                            *prev_cur_c,
                            *skip_c,
                            hw,
                            0.0,
                            0.0,
                        )?;
                        cmd.commit_and_wait()?;
                        d_cur = d_next_cur;
                        d_skips.push((d_skip, batch * (*skip_c) * hw));
                    }
                }
                (TrainUpKind::Rsi(rsi), UpTape::Rsi(ut)) => {
                    if let (Some(up_conv), Some((up_in, uc, nh, nw))) =
                        (&rsi.upsample, &ut.up_conv_in)
                    {
                        let d_up_near = ctx.alloc_dev(batch * (*uc) * (*nh) * (*nw))?;
                        let d_prev = ctx.alloc_dev(batch * (*uc) * (*nh / 2) * (*nw / 2))?;
                        let mut cmd = dev.begin_batch()?;
                        up_conv.backward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            up_in.view(),
                            d_cur.view(),
                            d_up_near.view(),
                            batch,
                            *nh,
                            *nw,
                            0.0,
                        )?;
                        vtrain.upsample_nearest_bwd_f32(
                            &mut cmd,
                            d_up_near.view(),
                            d_prev.view(),
                            batch * (*uc),
                            *nh / 2,
                            *nw / 2,
                            *nh,
                            *nw,
                            0.0,
                        )?;
                        cmd.commit_and_wait()?;
                        d_cur = d_prev;
                    }
                    let num_layers = rsi.resnets.len() as f32;
                    for (((sc_off, dcn), (rn, attn)), lt) in rsi
                        .sc_offsets
                        .iter()
                        .zip(rsi.dcn_deforms.iter())
                        .zip(rsi.resnets.iter().zip(rsi.attns.iter()))
                        .zip(ut.layers.iter())
                        .rev()
                    {
                        let d_rn_out =
                            attn.backward(&ctx, &lt.attn_tape, &d_cur, &d_style_hid, batch)?;
                        let d_cat = rn.backward(&ctx, &lt.rn_tape, &d_rn_out, &d_temb, batch)?;
                        let hw = lt.h * lt.w;
                        let n_skip = batch * lt.skip_c * hw;
                        let d_next_cur = ctx.alloc_dev(batch * lt.cur_c * hw)?;
                        let d_deformed = ctx.alloc_dev(n_skip)?;
                        let d_skip = ctx.alloc_zero_dev(n_skip)?;
                        let n_off = batch * 18 * hw;
                        let d_offset = ctx.alloc_dev(n_off)?;
                        let l1_scale = offset_loss_weight / num_layers / (n_off.max(1) as f32);

                        let mut cmd = dev.begin_batch()?;
                        vtrain.split_channels_f32(
                            &mut cmd,
                            d_cat.view(),
                            d_next_cur.view(),
                            d_deformed.view(),
                            batch,
                            lt.cur_c,
                            lt.skip_c,
                            hw,
                            0.0,
                            0.0,
                        )?;
                        vtrain.deform_conv2d_3x3_bwd_nchw_f32(
                            fwd,
                            &mut cmd,
                            lt.skip_buf.view(),
                            lt.offset_buf.view(),
                            dcn.weight.view(),
                            d_deformed.view(),
                            d_skip.view(),
                            d_offset.view(),
                            scratch.gemm.view(),
                            scratch.dcol.view(),
                            batch,
                            lt.skip_c,
                            lt.skip_c,
                            lt.h,
                            lt.w,
                            l1_scale,
                        )?;
                        cmd.commit_and_wait()?;
                        sc_off.backward(&ctx, &lt.offset_tape, &d_offset, &d_skip, batch)?;
                        d_cur = d_next_cur;
                        d_skips.push((d_skip, n_skip));
                    }
                }
                _ => {
                    return Err(FontDiffuserError::InvalidArg(
                        "mismatched UNet up block tape".to_owned(),
                    ));
                }
            }
        }

        // 3. Mid block backward
        let d_m1 =
            self.mid_block
                .style_attn
                .backward(&ctx, &tape.mid_sa, &d_cur, &d_style_hid, batch)?;
        let d_mc = self
            .mid_block
            .resnet1
            .backward(&ctx, &tape.mid_rn1, &d_m1, &d_temb, batch)?;
        let d_m0 = self
            .mid_block
            .content_attn
            .backward(&ctx, &tape.mid_ca, &d_mc, batch)?;
        d_cur = self
            .mid_block
            .resnet0
            .backward(&ctx, &tape.mid_rn0, &d_m0, &d_temb, batch)?;

        // NOTE: `d_skips` was pushed in reverse up-block order; because up-blocks popped skips
        // from the top of the forward stack, `d_skips[0]` corresponds to the VERY FIRST skip
        // pushed (`conv_in`), and `d_skips.last()` corresponds to the LAST skip pushed (bottom of
        // down_blocks)! So popping from `d_skips` while traversing `down_blocks` in reverse aligns
        // 1-to-1 with every forward skip push!
        let add_skip = |d_cur: &B::Buffer, d_skips: &mut Vec<(B::Buffer, usize)>| -> Result<()> {
            let (d_sk, n_sk) = d_skips.pop().ok_or_else(|| {
                FontDiffuserError::InvalidArg("UNet backward d_skips underflow".to_owned())
            })?;
            let mut cmd = dev.begin_batch()?;
            fwd.add_scaled_f32(
                &mut cmd,
                d_cur.view(),
                d_sk.view(),
                d_cur.view(),
                n_sk,
                1.0,
                1.0,
            )?;
            cmd.commit_and_wait()?;
            Ok(())
        };

        // 2. Down blocks backward (reverse)
        for (blk, bt) in self.down_blocks.iter().zip(tape.down_tapes.iter()).rev() {
            match (blk, bt) {
                (TrainDownKind::Plain(db), DownTape::Plain(dt)) => {
                    if let (Some(ds), Some((ds_in, c_in, h_in, w_in))) = (&db.downsample, &dt.ds_in)
                    {
                        add_skip(&d_cur, &mut d_skips)?;
                        let d_prev = ctx.alloc_dev(batch * (*c_in) * (*h_in) * (*w_in))?;
                        let mut cmd = dev.begin_batch()?;
                        ds.backward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            ds_in.view(),
                            d_cur.view(),
                            d_prev.view(),
                            batch,
                            *h_in,
                            *w_in,
                            0.0,
                        )?;
                        cmd.commit_and_wait()?;
                        d_cur = d_prev;
                    }
                    for (rn, rnt) in db.resnets.iter().zip(dt.resnets.iter()).rev() {
                        add_skip(&d_cur, &mut d_skips)?;
                        d_cur = rn.backward(&ctx, rnt, &d_cur, &d_temb, batch)?;
                    }
                }
                (TrainDownKind::Mca(mca), DownTape::Mca(dt)) => {
                    if let (Some(ds), Some((ds_in, c_in, h_in, w_in))) =
                        (&mca.downsample, &dt.ds_in)
                    {
                        add_skip(&d_cur, &mut d_skips)?;
                        let d_prev = ctx.alloc_dev(batch * (*c_in) * (*h_in) * (*w_in))?;
                        let mut cmd = dev.begin_batch()?;
                        ds.backward(
                            fwd,
                            vtrain,
                            bank,
                            scratch,
                            &mut cmd,
                            ds_in.view(),
                            d_cur.view(),
                            d_prev.view(),
                            batch,
                            *h_in,
                            *w_in,
                            0.0,
                        )?;
                        cmd.commit_and_wait()?;
                        d_cur = d_prev;
                    }
                    for (((ca, rn), sa), (cat, rnt, sat)) in mca
                        .content_attns
                        .iter()
                        .zip(mca.resnets.iter())
                        .zip(mca.style_attns.iter())
                        .zip(dt.layers.iter())
                        .rev()
                    {
                        add_skip(&d_cur, &mut d_skips)?;
                        let d_rn = sa.backward(&ctx, sat, &d_cur, &d_style_hid, batch)?;
                        let d_ca = rn.backward(&ctx, rnt, &d_rn, &d_temb, batch)?;
                        d_cur = ca.backward(&ctx, cat, &d_ca, batch)?;
                    }
                }
                _ => {
                    return Err(FontDiffuserError::InvalidArg(
                        "mismatched UNet down block tape".to_owned(),
                    ));
                }
            }
        }
        // Final skip from conv_in (`conv_in` has c_in=3 < 32 so no LoRA; pop to verify balance).
        let _ = d_skips.pop();

        // 1. Time embedding MLP backward (`time_linear_2 -> silu -> time_linear_1`)
        let d_t_silu = ctx.alloc_dev(batch * 256)?;
        let d_t_lin1 = ctx.alloc_dev(batch * 256)?;
        let d_t_sin_discard = ctx.alloc_dev(batch * 64)?;
        let mut cmd = dev.begin_batch()?;
        self.time_linear_2.backward(
            vtrain,
            bank,
            scratch,
            &mut cmd,
            tape.t_silu.view(),
            d_temb.view(),
            d_t_silu.view(),
            batch,
            0.0,
        )?;
        vtrain.activation_bwd_f32(
            &mut cmd,
            tape.t_lin1.view(),
            d_t_silu.view(),
            d_t_lin1.view(),
            batch * 256,
            VisionActivation::Silu,
            0.0,
        )?;
        self.time_linear_1.backward(
            vtrain,
            bank,
            scratch,
            &mut cmd,
            tape.t_sin.view(),
            d_t_lin1.view(),
            d_t_sin_discard.view(),
            batch,
            0.0,
        )?;
        cmd.commit_and_wait()?;

        Ok(d_style_hid)
    }
}

fn compute_batched_sinusoidal_temb(timesteps: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0_f64;
    let mut out = Vec::with_capacity(timesteps.len() * dim);
    for &t in timesteps {
        let base = out.len();
        out.resize(base + dim, 0.0_f32);
        for i in 0..half {
            let exponent = -max_period.ln() * (i as f64) / (half as f64);
            let arg = f64::from(t) * exponent.exp();
            out[base + i] = arg.cos() as f32;
            out[base + half + i] = arg.sin() as f32;
        }
    }
    out
}
