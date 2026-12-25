//! Pure-Rust GPU `FontDiffuserUNet` (`DownBlock2D`, `MCADownBlock2D`, `UNetMidMCABlock2D`,
//! `StyleRSIUpBlock2D` with `DeformConv2d`, `UpBlock2D`, `clade:DES-491`).
//!
//! Encodes the entire UNet denoising step into a **single GPU command batch** (1 submit per step,
//! keeping all intermediate buffers alive in a step-scoped pool until `commit_and_wait`).

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{ChannelModMode, SharedVisionOps, VisionActivation};

use crate::{
    error::{FontDiffuserError, Result},
    weights::{GpuConv2d, GpuGroupNorm, GpuLayerNorm, GpuLinear, WeightStore},
};

struct StepCtx<'a, B: Backend> {
    dev: &'a B,
    ops: &'a SharedVisionOps<B>,
    cmd: B::Batch,
    keep_alive: Vec<B::Buffer>,
    col_buf: &'a B::Buffer,
    gemm_buf: &'a B::Buffer,
}

impl<'a, B: Backend> StepCtx<'a, B> {
    fn new(
        dev: &'a B,
        ops: &'a SharedVisionOps<B>,
        col_buf: &'a B::Buffer,
        gemm_buf: &'a B::Buffer,
    ) -> Result<Self> {
        Ok(Self {
            dev,
            ops,
            cmd: dev.begin_batch()?,
            keep_alive: Vec::with_capacity(256),
            col_buf,
            gemm_buf,
        })
    }

    fn alloc_dev(&mut self, f32_len: usize) -> Result<usize> {
        let buf = self.dev.alloc_buffer(f32_len * 4, Placement::Device)?;
        let idx = self.keep_alive.len();
        self.keep_alive.push(buf);
        Ok(idx)
    }

    fn push_buf(&mut self, buf: B::Buffer) -> usize {
        let idx = self.keep_alive.len();
        self.keep_alive.push(buf);
        idx
    }

    fn finish(self) -> Result<()> {
        self.cmd.commit_and_wait()?;
        drop(self.keep_alive);
        Ok(())
    }
}

#[derive(Debug)]
struct ResnetBlock2D<B: Backend> {
    norm1: GpuGroupNorm<B>,
    conv1: GpuConv2d<B>,
    time_emb_proj: GpuLinear<B>,
    norm2: GpuGroupNorm<B>,
    conv2: GpuConv2d<B>,
    conv_shortcut: Option<GpuConv2d<B>>,
    out_channels: usize,
}

impl<B: Backend> ResnetBlock2D<B> {
    fn load(
        dev: &B,
        store: &WeightStore,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
        groups: usize,
        eps: f32,
    ) -> Result<Self> {
        let conv_shortcut = if in_ch != out_ch {
            Some(GpuConv2d::load(
                dev,
                store,
                &format!("{prefix}.conv_shortcut"),
                1,
                0,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm1"), groups, eps)?,
            conv1: GpuConv2d::load(dev, store, &format!("{prefix}.conv1"), 1, 1)?,
            time_emb_proj: GpuLinear::load(dev, store, &format!("{prefix}.time_emb_proj"))?,
            norm2: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm2"), groups, eps)?,
            conv2: GpuConv2d::load(dev, store, &format!("{prefix}.conv2"), 1, 1)?,
            conv_shortcut,
            out_channels: out_ch,
        })
    }

    fn forward(
        &self,
        ctx: &mut StepCtx<'_, B>,
        x: usize,
        temb: usize,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<usize> {
        let hw = h * w;
        let n_in = batch * self.conv1.c_in * hw;
        let n_out = batch * self.out_channels * hw;

        let h1 = ctx.alloc_dev(n_in)?;
        let h2 = ctx.alloc_dev(n_out)?;
        let t_act = ctx.alloc_dev(batch * self.time_emb_proj.in_features)?;
        let t_proj = ctx.alloc_dev(batch * self.out_channels)?;
        let h3 = ctx.alloc_dev(n_out)?;
        let h4 = ctx.alloc_dev(n_out)?;
        let out = ctx.alloc_dev(n_out)?;

        self.norm1.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[x].view(),
            ctx.keep_alive[h1].view(),
            batch,
            hw,
            VisionActivation::Silu,
        )?;
        self.conv1.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[h1].view(),
            ctx.keep_alive[h2].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.ops.activation_f32(
            &mut ctx.cmd,
            ctx.keep_alive[temb].view(),
            ctx.keep_alive[t_act].view(),
            batch * self.time_emb_proj.in_features,
            VisionActivation::Silu,
        )?;
        self.time_emb_proj.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[t_act].view(),
            ctx.keep_alive[t_proj].view(),
            batch,
        )?;
        ctx.ops.channel_modulate_f32(
            &mut ctx.cmd,
            ctx.keep_alive[h2].view(),
            ctx.keep_alive[t_proj].view(),
            ctx.keep_alive[h3].view(),
            batch,
            self.out_channels,
            hw,
            ChannelModMode::AddBias,
            VisionActivation::None,
        )?;
        self.norm2.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[h3].view(),
            ctx.keep_alive[h2].view(),
            batch,
            hw,
            VisionActivation::Silu,
        )?;
        self.conv2.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[h2].view(),
            ctx.keep_alive[h4].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        if let Some(sc) = &self.conv_shortcut {
            sc.forward(
                ctx.ops,
                &mut ctx.cmd,
                ctx.keep_alive[x].view(),
                ctx.keep_alive[h3].view(),
                ctx.col_buf.view(),
                ctx.gemm_buf.view(),
                batch,
                h,
                w,
                VisionActivation::None,
            )?;
            ctx.ops.add_scaled_f32(
                &mut ctx.cmd,
                ctx.keep_alive[h3].view(),
                ctx.keep_alive[h4].view(),
                ctx.keep_alive[out].view(),
                n_out,
                1.0,
                1.0,
            )?;
        } else {
            ctx.ops.add_scaled_f32(
                &mut ctx.cmd,
                ctx.keep_alive[x].view(),
                ctx.keep_alive[h4].view(),
                ctx.keep_alive[out].view(),
                n_out,
                1.0,
                1.0,
            )?;
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct CrossAttention<B: Backend> {
    to_q: GpuLinear<B>,
    to_k: GpuLinear<B>,
    to_v: GpuLinear<B>,
    to_out: GpuLinear<B>,
    heads: usize,
    head_dim: usize,
}

impl<B: Backend> CrossAttention<B> {
    fn load(dev: &B, store: &WeightStore, prefix: &str, heads: usize) -> Result<Self> {
        let to_q = GpuLinear::load(dev, store, &format!("{prefix}.to_q"))?;
        let to_k = GpuLinear::load(dev, store, &format!("{prefix}.to_k"))?;
        let to_v = GpuLinear::load(dev, store, &format!("{prefix}.to_v"))?;
        let to_out = GpuLinear::load(dev, store, &format!("{prefix}.to_out.0"))?;
        let head_dim = to_q.out_features / heads;
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            heads,
            head_dim,
        })
    }

    fn forward_ext(
        &self,
        ctx: &mut StepCtx<'_, B>,
        x: usize,
        context_view: B::View<'_>,
        batch: usize,
        q_len: usize,
        k_len: usize,
    ) -> Result<usize> {
        let inner = self.heads * self.head_dim;
        let q = ctx.alloc_dev(batch * q_len * inner)?;
        let k = ctx.alloc_dev(batch * k_len * inner)?;
        let v = ctx.alloc_dev(batch * k_len * inner)?;
        let attn_out = ctx.alloc_dev(batch * q_len * inner)?;
        let out = ctx.alloc_dev(batch * q_len * self.to_out.out_features)?;
        let scale = (self.head_dim as f32).powf(-0.5);

        self.to_q.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[x].view(),
            ctx.keep_alive[q].view(),
            batch * q_len,
        )?;
        self.to_k.forward(
            ctx.ops,
            &mut ctx.cmd,
            context_view,
            ctx.keep_alive[k].view(),
            batch * k_len,
        )?;
        self.to_v.forward(
            ctx.ops,
            &mut ctx.cmd,
            context_view,
            ctx.keep_alive[v].view(),
            batch * k_len,
        )?;
        ctx.ops.mha_sdpa_f32(
            &mut ctx.cmd,
            ctx.keep_alive[q].view(),
            ctx.keep_alive[k].view(),
            ctx.keep_alive[v].view(),
            ctx.keep_alive[attn_out].view(),
            batch,
            self.heads,
            q_len,
            k_len,
            self.head_dim,
            scale,
        )?;
        self.to_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[attn_out].view(),
            ctx.keep_alive[out].view(),
            batch * q_len,
        )?;
        Ok(out)
    }

    fn forward_idx(
        &self,
        ctx: &mut StepCtx<'_, B>,
        x: usize,
        context: usize,
        batch: usize,
        q_len: usize,
        k_len: usize,
    ) -> Result<usize> {
        let inner = self.heads * self.head_dim;
        let q = ctx.alloc_dev(batch * q_len * inner)?;
        let k = ctx.alloc_dev(batch * k_len * inner)?;
        let v = ctx.alloc_dev(batch * k_len * inner)?;
        let attn_out = ctx.alloc_dev(batch * q_len * inner)?;
        let out = ctx.alloc_dev(batch * q_len * self.to_out.out_features)?;
        let scale = (self.head_dim as f32).powf(-0.5);

        self.to_q.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[x].view(),
            ctx.keep_alive[q].view(),
            batch * q_len,
        )?;
        self.to_k.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[context].view(),
            ctx.keep_alive[k].view(),
            batch * k_len,
        )?;
        self.to_v.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[context].view(),
            ctx.keep_alive[v].view(),
            batch * k_len,
        )?;
        ctx.ops.mha_sdpa_f32(
            &mut ctx.cmd,
            ctx.keep_alive[q].view(),
            ctx.keep_alive[k].view(),
            ctx.keep_alive[v].view(),
            ctx.keep_alive[attn_out].view(),
            batch,
            self.heads,
            q_len,
            k_len,
            self.head_dim,
            scale,
        )?;
        self.to_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[attn_out].view(),
            ctx.keep_alive[out].view(),
            batch * q_len,
        )?;
        Ok(out)
    }
}

#[derive(Debug)]
struct FeedForwardGeGlu<B: Backend> {
    proj_in: GpuLinear<B>,
    proj_out: GpuLinear<B>,
}

impl<B: Backend> FeedForwardGeGlu<B> {
    fn load(dev: &B, store: &WeightStore, prefix: &str) -> Result<Self> {
        Ok(Self {
            proj_in: GpuLinear::load(dev, store, &format!("{prefix}.net.0.proj"))?,
            proj_out: GpuLinear::load(dev, store, &format!("{prefix}.net.2"))?,
        })
    }

    fn forward(&self, ctx: &mut StepCtx<'_, B>, x: usize, rows: usize) -> Result<usize> {
        let half_dim = self.proj_in.out_features / 2;
        let h1 = ctx.alloc_dev(rows * self.proj_in.out_features)?;
        let h2 = ctx.alloc_dev(rows * half_dim)?;
        let out = ctx.alloc_dev(rows * self.proj_out.out_features)?;

        self.proj_in.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[x].view(),
            ctx.keep_alive[h1].view(),
            rows,
        )?;
        ctx.ops.geglu_f32(
            &mut ctx.cmd,
            ctx.keep_alive[h1].view(),
            ctx.keep_alive[h2].view(),
            rows,
            half_dim,
        )?;
        self.proj_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[h2].view(),
            ctx.keep_alive[out].view(),
            rows,
        )?;
        Ok(out)
    }
}

#[derive(Debug)]
struct SpatialTransformer<B: Backend> {
    norm: GpuGroupNorm<B>,
    proj_in: GpuConv2d<B>,
    norm1: GpuLayerNorm<B>,
    attn1: CrossAttention<B>,
    norm2: GpuLayerNorm<B>,
    attn2: CrossAttention<B>,
    norm3: GpuLayerNorm<B>,
    ff: FeedForwardGeGlu<B>,
    proj_out: GpuConv2d<B>,
}

impl<B: Backend> SpatialTransformer<B> {
    fn load(
        dev: &B,
        store: &WeightStore,
        prefix: &str,
        heads: usize,
        groups: usize,
    ) -> Result<Self> {
        let blk = format!("{prefix}.transformer_blocks.0");
        Ok(Self {
            norm: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm"), groups, 1e-6)?,
            proj_in: GpuConv2d::load(dev, store, &format!("{prefix}.proj_in"), 1, 0)?,
            norm1: GpuLayerNorm::load(dev, store, &format!("{blk}.norm1"))?,
            attn1: CrossAttention::load(dev, store, &format!("{blk}.attn1"), heads)?,
            norm2: GpuLayerNorm::load(dev, store, &format!("{blk}.norm2"))?,
            attn2: CrossAttention::load(dev, store, &format!("{blk}.attn2"), heads)?,
            norm3: GpuLayerNorm::load(dev, store, &format!("{blk}.norm3"))?,
            ff: FeedForwardGeGlu::load(dev, store, &format!("{blk}.ff"))?,
            proj_out: GpuConv2d::load(dev, store, &format!("{prefix}.proj_out"), 1, 0)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &mut StepCtx<'_, B>,
        x: usize,
        style_ctx: &B::Buffer,
        ctx_len: usize,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<usize> {
        let c = self.proj_in.c_in;
        let hw = h * w;
        let n = batch * c * hw;
        let rows = batch * hw;

        let gn = ctx.alloc_dev(n)?;
        let pin = ctx.alloc_dev(n)?;
        let seq = ctx.alloc_dev(n)?;
        let ln1 = ctx.alloc_dev(n)?;

        self.norm.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[x].view(),
            ctx.keep_alive[gn].view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.proj_in.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[gn].view(),
            ctx.keep_alive[pin].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.ops.nchw_to_nhwc_f32(
            &mut ctx.cmd,
            ctx.keep_alive[pin].view(),
            ctx.keep_alive[seq].view(),
            batch,
            c,
            hw,
        )?;
        self.norm1.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[seq].view(),
            ctx.keep_alive[ln1].view(),
            rows,
        )?;

        // Self-attention
        let a1 = self.attn1.forward_idx(ctx, ln1, ln1, batch, hw, hw)?;
        let seq2 = ctx.alloc_dev(n)?;
        let ln2 = ctx.alloc_dev(n)?;
        ctx.ops.add_scaled_f32(
            &mut ctx.cmd,
            ctx.keep_alive[seq].view(),
            ctx.keep_alive[a1].view(),
            ctx.keep_alive[seq2].view(),
            n,
            1.0,
            1.0,
        )?;
        self.norm2.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[seq2].view(),
            ctx.keep_alive[ln2].view(),
            rows,
        )?;

        // Cross-attention with style context
        let a2 = self
            .attn2
            .forward_ext(ctx, ln2, style_ctx.view(), batch, hw, ctx_len)?;
        let seq3 = ctx.alloc_dev(n)?;
        let ln3 = ctx.alloc_dev(n)?;
        ctx.ops.add_scaled_f32(
            &mut ctx.cmd,
            ctx.keep_alive[seq2].view(),
            ctx.keep_alive[a2].view(),
            ctx.keep_alive[seq3].view(),
            n,
            1.0,
            1.0,
        )?;
        self.norm3.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[seq3].view(),
            ctx.keep_alive[ln3].view(),
            rows,
        )?;

        // FeedForward GeGLU + proj_out + residual
        let ff_out = self.ff.forward(ctx, ln3, rows)?;
        let seq4 = ctx.alloc_dev(n)?;
        let nchw_out = ctx.alloc_dev(n)?;
        let pout = ctx.alloc_dev(n)?;
        let out = ctx.alloc_dev(n)?;
        ctx.ops.add_scaled_f32(
            &mut ctx.cmd,
            ctx.keep_alive[seq3].view(),
            ctx.keep_alive[ff_out].view(),
            ctx.keep_alive[seq4].view(),
            n,
            1.0,
            1.0,
        )?;
        ctx.ops.nhwc_to_nchw_f32(
            &mut ctx.cmd,
            ctx.keep_alive[seq4].view(),
            ctx.keep_alive[nchw_out].view(),
            batch,
            c,
            hw,
            VisionActivation::None,
        )?;
        self.proj_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[nchw_out].view(),
            ctx.keep_alive[pout].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.ops.add_scaled_f32(
            &mut ctx.cmd,
            ctx.keep_alive[pout].view(),
            ctx.keep_alive[x].view(),
            ctx.keep_alive[out].view(),
            n,
            1.0,
            1.0,
        )?;
        Ok(out)
    }
}

#[derive(Debug)]
struct ChannelAttnBlock<B: Backend> {
    norm1: GpuGroupNorm<B>,
    conv1: GpuConv2d<B>,
    se_fc0: GpuLinear<B>,
    se_fc2: GpuLinear<B>,
    norm3: GpuGroupNorm<B>,
    down_channel: GpuConv2d<B>,
}

impl<B: Backend> ChannelAttnBlock<B> {
    fn load(dev: &B, store: &WeightStore, prefix: &str, groups: usize) -> Result<Self> {
        Ok(Self {
            norm1: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm1"), groups, 1e-6)?,
            conv1: GpuConv2d::load(dev, store, &format!("{prefix}.conv1"), 1, 0)?,
            se_fc0: GpuLinear::load(dev, store, &format!("{prefix}.se_channel_attn.fc.0"))?,
            se_fc2: GpuLinear::load(dev, store, &format!("{prefix}.se_channel_attn.fc.2"))?,
            norm3: GpuGroupNorm::load(dev, store, &format!("{prefix}.norm3"), groups, 1e-6)?,
            down_channel: GpuConv2d::load(dev, store, &format!("{prefix}.down_channel"), 1, 0)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &mut StepCtx<'_, B>,
        x: usize,
        c_x: usize,
        content_feat: &B::Buffer,
        c_content: usize,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<usize> {
        let c_cat = c_x + c_content;
        let hw = h * w;
        let n_cat = batch * c_cat * hw;
        let n_out = batch * self.down_channel.c_out * hw;

        let cat = ctx.alloc_dev(n_cat)?;
        let t1 = ctx.alloc_dev(n_cat)?;
        let t2 = ctx.alloc_dev(n_cat)?;
        let se_pool = ctx.alloc_dev(batch * c_cat)?;
        let se_mid = ctx.alloc_dev(batch * self.se_fc0.out_features)?;
        let se_w = ctx.alloc_dev(batch * c_cat)?;
        let out = ctx.alloc_dev(n_out)?;

        ctx.ops.concat_channels_f32(
            &mut ctx.cmd,
            ctx.keep_alive[x].view(),
            content_feat.view(),
            ctx.keep_alive[cat].view(),
            batch,
            c_x,
            c_content,
            hw,
        )?;
        self.norm1.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[cat].view(),
            ctx.keep_alive[t1].view(),
            batch,
            hw,
            VisionActivation::Silu,
        )?;
        self.conv1.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[t1].view(),
            ctx.keep_alive[t2].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.ops.adaptive_avg_pool2d_1x1_f32(
            &mut ctx.cmd,
            ctx.keep_alive[t2].view(),
            ctx.keep_alive[se_pool].view(),
            batch * c_cat,
            hw,
        )?;
        self.se_fc0.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[se_pool].view(),
            ctx.keep_alive[se_mid].view(),
            batch,
        )?;
        ctx.ops.activation_f32(
            &mut ctx.cmd,
            ctx.keep_alive[se_mid].view(),
            ctx.keep_alive[se_mid].view(),
            batch * self.se_fc0.out_features,
            VisionActivation::Silu,
        )?;
        self.se_fc2.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[se_mid].view(),
            ctx.keep_alive[se_w].view(),
            batch,
        )?;
        ctx.ops.activation_f32(
            &mut ctx.cmd,
            ctx.keep_alive[se_w].view(),
            ctx.keep_alive[se_w].view(),
            batch * c_cat,
            VisionActivation::Sigmoid,
        )?;
        ctx.ops.channel_modulate_f32(
            &mut ctx.cmd,
            ctx.keep_alive[t2].view(),
            ctx.keep_alive[se_w].view(),
            ctx.keep_alive[t1].view(),
            batch,
            c_cat,
            hw,
            ChannelModMode::MulScale,
            VisionActivation::None,
        )?;
        ctx.ops.add_scaled_f32(
            &mut ctx.cmd,
            ctx.keep_alive[t1].view(),
            ctx.keep_alive[cat].view(),
            ctx.keep_alive[t2].view(),
            n_cat,
            1.0,
            1.0,
        )?;
        self.norm3.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[t2].view(),
            ctx.keep_alive[t1].view(),
            batch,
            hw,
            VisionActivation::Silu,
        )?;
        self.down_channel.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[t1].view(),
            ctx.keep_alive[out].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        Ok(out)
    }
}

#[derive(Debug)]
struct OffsetRefStrucInter<B: Backend> {
    gnorm_s: GpuGroupNorm<B>,
    style_proj_in: GpuConv2d<B>,
    ln_s: GpuLayerNorm<B>,
    gnorm_c: GpuGroupNorm<B>,
    content_proj_in: GpuConv2d<B>,
    ln_c: GpuLayerNorm<B>,
    cross_attn: CrossAttention<B>,
    ln_ff: GpuLayerNorm<B>,
    ff: FeedForwardGeGlu<B>,
    gnorm_out: GpuGroupNorm<B>,
    proj_out: GpuConv2d<B>,
}

impl<B: Backend> OffsetRefStrucInter<B> {
    fn load(
        dev: &B,
        store: &WeightStore,
        prefix: &str,
        heads: usize,
        groups: usize,
    ) -> Result<Self> {
        Ok(Self {
            gnorm_s: GpuGroupNorm::load(dev, store, &format!("{prefix}.gnorm_s"), groups, 1e-6)?,
            style_proj_in: GpuConv2d::load(dev, store, &format!("{prefix}.style_proj_in"), 1, 0)?,
            ln_s: GpuLayerNorm::load(dev, store, &format!("{prefix}.ln_s"))?,
            gnorm_c: GpuGroupNorm::load(dev, store, &format!("{prefix}.gnorm_c"), groups, 1e-6)?,
            content_proj_in: GpuConv2d::load(
                dev,
                store,
                &format!("{prefix}.content_proj_in"),
                1,
                0,
            )?,
            ln_c: GpuLayerNorm::load(dev, store, &format!("{prefix}.ln_c"))?,
            cross_attn: CrossAttention::load(
                dev,
                store,
                &format!("{prefix}.cross_attention"),
                heads,
            )?,
            ln_ff: GpuLayerNorm::load(dev, store, &format!("{prefix}.ln_ff"))?,
            ff: FeedForwardGeGlu::load(dev, store, &format!("{prefix}.ff"))?,
            gnorm_out: GpuGroupNorm::load(
                dev,
                store,
                &format!("{prefix}.gnorm_out"),
                groups,
                1e-6,
            )?,
            proj_out: GpuConv2d::load(dev, store, &format!("{prefix}.proj_out"), 1, 0)?,
        })
    }

    fn forward(
        &self,
        ctx: &mut StepCtx<'_, B>,
        res_h: usize,
        style_c: &B::Buffer,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<usize> {
        let cs = self.style_proj_in.c_in;
        let cc = self.content_proj_in.c_in;
        let hw = h * w;
        let rows = batch * hw;
        let ns = batch * cs * hw;
        let nc = batch * cc * hw;

        let s1 = ctx.alloc_dev(ns)?;
        let s2 = ctx.alloc_dev(ns)?;
        let s_seq = ctx.alloc_dev(ns)?;
        let s_ln = ctx.alloc_dev(ns)?;

        let c1 = ctx.alloc_dev(nc)?;
        let c2 = ctx.alloc_dev(nc)?;
        let c_seq = ctx.alloc_dev(nc)?;
        let c_ln = ctx.alloc_dev(nc)?;

        self.gnorm_s.forward(
            ctx.ops,
            &mut ctx.cmd,
            style_c.view(),
            ctx.keep_alive[s1].view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.style_proj_in.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[s1].view(),
            ctx.keep_alive[s2].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.ops.nchw_to_nhwc_f32(
            &mut ctx.cmd,
            ctx.keep_alive[s2].view(),
            ctx.keep_alive[s_seq].view(),
            batch,
            cs,
            hw,
        )?;
        self.ln_s.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[s_seq].view(),
            ctx.keep_alive[s_ln].view(),
            rows,
        )?;

        self.gnorm_c.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[res_h].view(),
            ctx.keep_alive[c1].view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.content_proj_in.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[c1].view(),
            ctx.keep_alive[c2].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        ctx.ops.nchw_to_nhwc_f32(
            &mut ctx.cmd,
            ctx.keep_alive[c2].view(),
            ctx.keep_alive[c_seq].view(),
            batch,
            cc,
            hw,
        )?;
        self.ln_c.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[c_seq].view(),
            ctx.keep_alive[c_ln].view(),
            rows,
        )?;

        let attn = self
            .cross_attn
            .forward_idx(ctx, s_ln, c_ln, batch, hw, hw)?;
        let ff_in = ctx.alloc_dev(ns)?;
        self.ln_ff.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[attn].view(),
            ctx.keep_alive[ff_in].view(),
            rows,
        )?;
        let ff_out = self.ff.forward(ctx, ff_in, rows)?;

        let sum = ctx.alloc_dev(ns)?;
        let nchw = ctx.alloc_dev(ns)?;
        let gn_out = ctx.alloc_dev(ns)?;
        let offset_out = ctx.alloc_dev(batch * 18 * hw)?;

        ctx.ops.add_scaled_f32(
            &mut ctx.cmd,
            ctx.keep_alive[attn].view(),
            ctx.keep_alive[ff_out].view(),
            ctx.keep_alive[sum].view(),
            ns,
            1.0,
            1.0,
        )?;
        ctx.ops.nhwc_to_nchw_f32(
            &mut ctx.cmd,
            ctx.keep_alive[sum].view(),
            ctx.keep_alive[nchw].view(),
            batch,
            cs,
            hw,
            VisionActivation::None,
        )?;
        self.gnorm_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[nchw].view(),
            ctx.keep_alive[gn_out].view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        self.proj_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[gn_out].view(),
            ctx.keep_alive[offset_out].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        Ok(offset_out)
    }
}

#[derive(Debug)]
struct DownBlock2D<B: Backend> {
    resnets: Vec<ResnetBlock2D<B>>,
    downsample: Option<GpuConv2d<B>>,
}

#[derive(Debug)]
struct McaDownBlock2D<B: Backend> {
    content_attns: Vec<ChannelAttnBlock<B>>,
    resnets: Vec<ResnetBlock2D<B>>,
    style_attns: Vec<SpatialTransformer<B>>,
    downsample: Option<GpuConv2d<B>>,
    content_index: usize,
}

#[derive(Debug)]
enum DownBlockKind<B: Backend> {
    Plain(DownBlock2D<B>),
    Mca(McaDownBlock2D<B>),
}

#[derive(Debug)]
struct MidMcaBlock<B: Backend> {
    resnet0: ResnetBlock2D<B>,
    content_attn: ChannelAttnBlock<B>,
    resnet1: ResnetBlock2D<B>,
    style_attn: SpatialTransformer<B>,
}

#[derive(Debug)]
struct UpBlock2D<B: Backend> {
    resnets: Vec<ResnetBlock2D<B>>,
    upsample: Option<GpuConv2d<B>>,
}

#[derive(Debug)]
struct StyleRsiUpBlock2D<B: Backend> {
    sc_offsets: Vec<OffsetRefStrucInter<B>>,
    dcn_deforms: Vec<GpuConv2d<B>>,
    resnets: Vec<ResnetBlock2D<B>>,
    attns: Vec<SpatialTransformer<B>>,
    upsample: Option<GpuConv2d<B>>,
    style_struct_idx: usize,
}

#[derive(Debug)]
enum UpBlockKind<B: Backend> {
    Plain(UpBlock2D<B>),
    Rsi(StyleRsiUpBlock2D<B>),
}

/// Complete FontDiffuser UNet (`78.71M` params) running natively on `SharedVisionOps<B>`.
#[derive(Debug)]
pub struct FontDiffuserUNet<B: Backend> {
    conv_in: GpuConv2d<B>,
    time_linear_1: GpuLinear<B>,
    time_linear_2: GpuLinear<B>,
    down_blocks: Vec<DownBlockKind<B>>,
    mid_block: MidMcaBlock<B>,
    up_blocks: Vec<UpBlockKind<B>>,
    conv_norm_out: GpuGroupNorm<B>,
    conv_out: GpuConv2d<B>,
}

impl<B: Backend> FontDiffuserUNet<B> {
    /// Loads all `unet.*` weights onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns an error if any tensor is missing or fails GPU upload.
    pub fn load(dev: &B, store: &WeightStore) -> Result<Self> {
        let chs = [64_usize, 128, 256, 512];
        let groups = 32_usize;
        let eps = 1e-5_f32;
        let heads = 1_usize;

        let conv_in = GpuConv2d::load(dev, store, "unet.conv_in", 1, 1)?;
        let time_linear_1 = GpuLinear::load(dev, store, "unet.time_embedding.linear_1")?;
        let time_linear_2 = GpuLinear::load(dev, store, "unet.time_embedding.linear_2")?;

        let mut down_blocks = Vec::with_capacity(4);
        let mut prev_c = chs[0];
        for (i, &out_c) in chs.iter().enumerate() {
            let is_final = i == 3;
            let pfx = format!("unet.down_blocks.{i}");
            let ds = if is_final {
                None
            } else {
                Some(GpuConv2d::load(
                    dev,
                    store,
                    &format!("{pfx}.downsamplers.0.conv"),
                    2,
                    1,
                )?)
            };
            if i == 1 || i == 2 {
                let mut ca = Vec::with_capacity(2);
                let mut rs = Vec::with_capacity(2);
                let mut sa = Vec::with_capacity(2);
                for l in 0..2 {
                    let in_c = if l == 0 { prev_c } else { out_c };
                    ca.push(ChannelAttnBlock::load(
                        dev,
                        store,
                        &format!("{pfx}.content_attentions.{l}"),
                        groups,
                    )?);
                    rs.push(ResnetBlock2D::load(
                        dev,
                        store,
                        &format!("{pfx}.resnets.{l}"),
                        in_c,
                        out_c,
                        groups,
                        eps,
                    )?);
                    sa.push(SpatialTransformer::load(
                        dev,
                        store,
                        &format!("{pfx}.style_attentions.{l}"),
                        heads,
                        groups,
                    )?);
                }
                down_blocks.push(DownBlockKind::Mca(McaDownBlock2D {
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
                    rs.push(ResnetBlock2D::load(
                        dev,
                        store,
                        &format!("{pfx}.resnets.{l}"),
                        in_c,
                        out_c,
                        groups,
                        eps,
                    )?);
                }
                down_blocks.push(DownBlockKind::Plain(DownBlock2D {
                    resnets: rs,
                    downsample: ds,
                }));
            }
            prev_c = out_c;
        }

        let mid_block = MidMcaBlock {
            resnet0: ResnetBlock2D::load(
                dev,
                store,
                "unet.mid_block.resnets.0",
                512,
                512,
                groups,
                eps,
            )?,
            content_attn: ChannelAttnBlock::load(
                dev,
                store,
                "unet.mid_block.content_attentions.0",
                groups,
            )?,
            resnet1: ResnetBlock2D::load(
                dev,
                store,
                "unet.mid_block.resnets.1",
                512,
                512,
                groups,
                eps,
            )?,
            style_attn: SpatialTransformer::load(
                dev,
                store,
                "unet.mid_block.style_attentions.0",
                heads,
                groups,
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
                Some(GpuConv2d::load(
                    dev,
                    store,
                    &format!("{pfx}.upsamplers.0.conv"),
                    1,
                    1,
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
                    sc_offs.push(OffsetRefStrucInter::load(
                        dev,
                        store,
                        &format!("{pfx}.sc_interpreter_offsets.{l}"),
                        heads,
                        groups,
                    )?);
                    dcns.push(GpuConv2d::load(
                        dev,
                        store,
                        &format!("{pfx}.dcn_deforms.{l}"),
                        1,
                        1,
                    )?);
                    rs.push(ResnetBlock2D::load(
                        dev,
                        store,
                        &format!("{pfx}.resnets.{l}"),
                        resnet_in + res_skip_c,
                        out_c,
                        groups,
                        eps,
                    )?);
                    attns.push(SpatialTransformer::load(
                        dev,
                        store,
                        &format!("{pfx}.attentions.{l}"),
                        heads,
                        groups,
                    )?);
                }
                let style_struct_idx = 3 - i;
                up_blocks.push(UpBlockKind::Rsi(StyleRsiUpBlock2D {
                    sc_offsets: sc_offs,
                    dcn_deforms: dcns,
                    resnets: rs,
                    attns,
                    upsample: up,
                    style_struct_idx,
                }));
            } else {
                let mut rs = Vec::with_capacity(3);
                for l in 0..3 {
                    let res_skip_c = if l == 2 { in_c } else { out_c };
                    let resnet_in = if l == 0 { prev_out } else { out_c };
                    rs.push(ResnetBlock2D::load(
                        dev,
                        store,
                        &format!("{pfx}.resnets.{l}"),
                        resnet_in + res_skip_c,
                        out_c,
                        groups,
                        eps,
                    )?);
                }
                up_blocks.push(UpBlockKind::Plain(UpBlock2D {
                    resnets: rs,
                    upsample: up,
                }));
            }
            prev_out = out_c;
        }

        let conv_norm_out = GpuGroupNorm::load(dev, store, "unet.conv_norm_out", groups, eps)?;
        let conv_out = GpuConv2d::load(dev, store, "unet.conv_out", 1, 1)?;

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

    /// Runs one complete UNet denoising step in a **single GPU CommandBatch** (zero mid-step sync).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &B,
        ops: &SharedVisionOps<B>,
        sample: &B::Buffer,
        timestep: f32,
        style_hid: &B::Buffer,
        content_pyr: &[(B::Buffer, usize, usize, usize)],
        style_struct_pyr: &[(B::Buffer, usize, usize, usize)],
        batch: usize,
        res: usize,
        col_buf: &B::Buffer,
        gemm_buf: &B::Buffer,
    ) -> Result<B::Buffer> {
        let mut ctx = StepCtx::new(dev, ops, col_buf, gemm_buf)?;

        // 1. Sinusoidal timestep embedding -> MLP(64 -> 256 -> 256)
        let t_sin = compute_sinusoidal_temb(timestep, batch, 64);
        let t_sin_idx = ctx.push_buf(WeightStore::upload_slice(dev, &t_sin)?);
        let t_mid = ctx.alloc_dev(batch * 256)?;
        let temb = ctx.alloc_dev(batch * 256)?;
        self.time_linear_1.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[t_sin_idx].view(),
            ctx.keep_alive[t_mid].view(),
            batch,
        )?;
        ctx.ops.activation_f32(
            &mut ctx.cmd,
            ctx.keep_alive[t_mid].view(),
            ctx.keep_alive[t_mid].view(),
            batch * 256,
            VisionActivation::Silu,
        )?;
        self.time_linear_2.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[t_mid].view(),
            ctx.keep_alive[temb].view(),
            batch,
        )?;

        // 2. conv_in (3 -> 64)
        let mut cur = ctx.alloc_dev(batch * 64 * res * res)?;
        self.conv_in.forward(
            ctx.ops,
            &mut ctx.cmd,
            sample.view(),
            ctx.keep_alive[cur].view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            res,
            res,
            VisionActivation::None,
        )?;

        // 3. Down blocks (collects 12 skip indices with zero GPU copies!)
        let mut skips: Vec<(usize, usize)> = Vec::with_capacity(12);
        skips.push((cur, 64));
        let mut cur_c = 64_usize;
        let mut cur_h = res;
        let mut cur_w = res;

        for blk in &self.down_blocks {
            match blk {
                DownBlockKind::Plain(db) => {
                    for rn in &db.resnets {
                        cur = rn.forward(&mut ctx, cur, temb, batch, cur_h, cur_w)?;
                        cur_c = rn.out_channels;
                        skips.push((cur, cur_c));
                    }
                    if let Some(ds) = &db.downsample {
                        let nh = cur_h / 2;
                        let nw = cur_w / 2;
                        let next = ctx.alloc_dev(batch * ds.c_out * nh * nw)?;
                        ds.forward(
                            ctx.ops,
                            &mut ctx.cmd,
                            ctx.keep_alive[cur].view(),
                            ctx.keep_alive[next].view(),
                            ctx.col_buf.view(),
                            ctx.gemm_buf.view(),
                            batch,
                            cur_h,
                            cur_w,
                            VisionActivation::None,
                        )?;
                        cur = next;
                        cur_c = ds.c_out;
                        cur_h = nh;
                        cur_w = nw;
                        skips.push((cur, cur_c));
                    }
                }
                DownBlockKind::Mca(mca) => {
                    let (ref cf_buf, cf_c, _, _) = content_pyr[mca.content_index];
                    for ((ca, rn), sa) in mca
                        .content_attns
                        .iter()
                        .zip(mca.resnets.iter())
                        .zip(mca.style_attns.iter())
                    {
                        cur =
                            ca.forward(&mut ctx, cur, cur_c, cf_buf, cf_c, batch, cur_h, cur_w)?;
                        cur = rn.forward(&mut ctx, cur, temb, batch, cur_h, cur_w)?;
                        cur_c = rn.out_channels;
                        cur = sa.forward(&mut ctx, cur, style_hid, 9, batch, cur_h, cur_w)?;
                        skips.push((cur, cur_c));
                    }
                    if let Some(ds) = &mca.downsample {
                        let nh = cur_h / 2;
                        let nw = cur_w / 2;
                        let next = ctx.alloc_dev(batch * ds.c_out * nh * nw)?;
                        ds.forward(
                            ctx.ops,
                            &mut ctx.cmd,
                            ctx.keep_alive[cur].view(),
                            ctx.keep_alive[next].view(),
                            ctx.col_buf.view(),
                            ctx.gemm_buf.view(),
                            batch,
                            cur_h,
                            cur_w,
                            VisionActivation::None,
                        )?;
                        cur = next;
                        cur_c = ds.c_out;
                        cur_h = nh;
                        cur_w = nw;
                        skips.push((cur, cur_c));
                    }
                }
            }
        }

        // 4. Mid block
        let (ref mid_cf, mid_cf_c, _, _) = content_pyr[3];
        cur = self
            .mid_block
            .resnet0
            .forward(&mut ctx, cur, temb, batch, cur_h, cur_w)?;
        cur = self
            .mid_block
            .content_attn
            .forward(&mut ctx, cur, cur_c, mid_cf, mid_cf_c, batch, cur_h, cur_w)?;
        cur = self
            .mid_block
            .resnet1
            .forward(&mut ctx, cur, temb, batch, cur_h, cur_w)?;
        cur = self
            .mid_block
            .style_attn
            .forward(&mut ctx, cur, style_hid, 9, batch, cur_h, cur_w)?;

        // 5. Up blocks
        for blk in &self.up_blocks {
            match blk {
                UpBlockKind::Plain(ub) => {
                    for rn in &ub.resnets {
                        let (skip_idx, skip_c) = skips.pop().ok_or_else(|| {
                            FontDiffuserError::InvalidArg("UNet skip stack underflow".to_owned())
                        })?;
                        let cat = ctx.alloc_dev(batch * (cur_c + skip_c) * cur_h * cur_w)?;
                        ctx.ops.concat_channels_f32(
                            &mut ctx.cmd,
                            ctx.keep_alive[cur].view(),
                            ctx.keep_alive[skip_idx].view(),
                            ctx.keep_alive[cat].view(),
                            batch,
                            cur_c,
                            skip_c,
                            cur_h * cur_w,
                        )?;
                        cur = rn.forward(&mut ctx, cat, temb, batch, cur_h, cur_w)?;
                        cur_c = rn.out_channels;
                    }
                    if let Some(up_conv) = &ub.upsample {
                        let (next, nh, nw) =
                            upsample_2x_conv(&mut ctx, cur, up_conv, batch, cur_c, cur_h, cur_w)?;
                        cur = next;
                        cur_h = nh;
                        cur_w = nw;
                    }
                }
                UpBlockKind::Rsi(rsi) => {
                    let (ref sc_feat, _, _, _) = style_struct_pyr[rsi.style_struct_idx];
                    for (((sc_off, dcn), rn), attn) in rsi
                        .sc_offsets
                        .iter()
                        .zip(rsi.dcn_deforms.iter())
                        .zip(rsi.resnets.iter())
                        .zip(rsi.attns.iter())
                    {
                        let (skip_idx, skip_c) = skips.pop().ok_or_else(|| {
                            FontDiffuserError::InvalidArg(
                                "UNet RSI skip stack underflow".to_owned(),
                            )
                        })?;
                        let offset =
                            sc_off.forward(&mut ctx, skip_idx, sc_feat, batch, cur_h, cur_w)?;
                        let deformed = ctx.alloc_dev(batch * skip_c * cur_h * cur_w)?;
                        let cat = ctx.alloc_dev(batch * (cur_c + skip_c) * cur_h * cur_w)?;
                        ctx.ops.deform_conv2d_3x3_nchw_f32(
                            &mut ctx.cmd,
                            ctx.keep_alive[skip_idx].view(),
                            ctx.keep_alive[offset].view(),
                            dcn.weight.view(),
                            dcn.bias.as_ref().map(DeviceBuffer::view),
                            ctx.keep_alive[deformed].view(),
                            ctx.col_buf.view(),
                            ctx.gemm_buf.view(),
                            batch,
                            skip_c,
                            skip_c,
                            cur_h,
                            cur_w,
                        )?;
                        ctx.ops.concat_channels_f32(
                            &mut ctx.cmd,
                            ctx.keep_alive[cur].view(),
                            ctx.keep_alive[deformed].view(),
                            ctx.keep_alive[cat].view(),
                            batch,
                            cur_c,
                            skip_c,
                            cur_h * cur_w,
                        )?;
                        cur = rn.forward(&mut ctx, cat, temb, batch, cur_h, cur_w)?;
                        cur_c = rn.out_channels;
                        cur = attn.forward(&mut ctx, cur, style_hid, 9, batch, cur_h, cur_w)?;
                    }
                    if let Some(up_conv) = &rsi.upsample {
                        let (next, nh, nw) =
                            upsample_2x_conv(&mut ctx, cur, up_conv, batch, cur_c, cur_h, cur_w)?;
                        cur = next;
                        cur_h = nh;
                        cur_w = nw;
                    }
                }
            }
        }

        // 6. Post-process: conv_norm_out -> SiLU -> conv_out (64 -> 3)
        let norm_out = ctx.alloc_dev(batch * 64 * cur_h * cur_w)?;
        let out = dev.alloc_buffer(batch * 3 * cur_h * cur_w * 4, Placement::Host)?;
        self.conv_norm_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[cur].view(),
            ctx.keep_alive[norm_out].view(),
            batch,
            cur_h * cur_w,
            VisionActivation::Silu,
        )?;
        self.conv_out.forward(
            ctx.ops,
            &mut ctx.cmd,
            ctx.keep_alive[norm_out].view(),
            out.view(),
            ctx.col_buf.view(),
            ctx.gemm_buf.view(),
            batch,
            cur_h,
            cur_w,
            VisionActivation::None,
        )?;
        ctx.finish()?;
        Ok(out)
    }
}

fn upsample_2x_conv<B: Backend>(
    ctx: &mut StepCtx<'_, B>,
    x: usize,
    conv: &GpuConv2d<B>,
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Result<(usize, usize, usize)> {
    let nh = h * 2;
    let nw = w * 2;
    let up = ctx.alloc_dev(batch * c * nh * nw)?;
    let out = ctx.alloc_dev(batch * conv.c_out * nh * nw)?;
    ctx.ops.upsample_nearest_f32(
        &mut ctx.cmd,
        ctx.keep_alive[x].view(),
        ctx.keep_alive[up].view(),
        batch * c,
        h,
        w,
        nh,
        nw,
    )?;
    conv.forward(
        ctx.ops,
        &mut ctx.cmd,
        ctx.keep_alive[up].view(),
        ctx.keep_alive[out].view(),
        ctx.col_buf.view(),
        ctx.gemm_buf.view(),
        batch,
        nh,
        nw,
        VisionActivation::None,
    )?;
    Ok((out, nh, nw))
}

fn compute_sinusoidal_temb(timestep: f32, batch: usize, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0_f64;
    let mut single = vec![0.0_f32; dim];
    for i in 0..half {
        let exponent = -max_period.ln() * (i as f64) / (half as f64);
        let arg = f64::from(timestep) * exponent.exp();
        single[i] = arg.cos() as f32;
        single[half + i] = arg.sin() as f32;
    }
    let mut out = Vec::with_capacity(batch * dim);
    for _ in 0..batch {
        out.extend_from_slice(&single);
    }
    out
}
