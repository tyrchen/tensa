//! Pure-Rust GPU `UniversalBladeSR512` (96px -> 512px style-conditioned SDF super-resolution,
//! `clade:DES-491`).

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{ChannelModMode, SharedVisionOps, VisionActivation};

use crate::{
    error::Result,
    weights::{GpuConv2d, GpuGroupNorm, GpuLinear, WeightStore},
};

#[derive(Debug)]
struct StyleFiLMResBlock<B: Backend> {
    conv1: GpuConv2d<B>,
    gn1: GpuGroupNorm<B>,
    conv2: GpuConv2d<B>,
    gn2: GpuGroupNorm<B>,
    film: GpuLinear<B>,
}

impl<B: Backend> StyleFiLMResBlock<B> {
    fn load(dev: &B, store: &WeightStore, prefix: &str) -> Result<Self> {
        Ok(Self {
            conv1: GpuConv2d::load(dev, store, &format!("{prefix}.conv1"), 1, 1)?,
            gn1: GpuGroupNorm::load(dev, store, &format!("{prefix}.gn1"), 8, 1e-5)?,
            conv2: GpuConv2d::load(dev, store, &format!("{prefix}.conv2"), 1, 1)?,
            gn2: GpuGroupNorm::load(dev, store, &format!("{prefix}.gn2"), 8, 1e-5)?,
            film: GpuLinear::load(dev, store, &format!("{prefix}.film"))?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        dev: &B,
        ops: &SharedVisionOps<B>,
        x: &B::Buffer,
        z: &B::Buffer,
        batch: usize,
        h: usize,
        w: usize,
        col_buf: &B::Buffer,
        gemm_buf: &B::Buffer,
    ) -> Result<B::Buffer> {
        let c = self.conv1.c_out;
        let hw = h * w;
        let n = batch * c * hw;

        let t1 = dev.alloc_buffer(n * 4, Placement::Device)?;
        let t2 = dev.alloc_buffer(n * 4, Placement::Device)?;
        let film_out = dev.alloc_buffer(batch * 2 * c * 4, Placement::Device)?;
        let out = dev.alloc_buffer(n * 4, Placement::Device)?;

        let mut cmd = dev.begin_batch()?;
        self.film
            .forward(ops, &mut cmd, z.view(), film_out.view(), batch)?;
        self.conv1.forward(
            ops,
            &mut cmd,
            x.view(),
            t1.view(),
            col_buf.view(),
            gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        self.gn1.forward(
            ops,
            &mut cmd,
            t1.view(),
            t2.view(),
            batch,
            hw,
            VisionActivation::Silu,
        )?;
        self.conv2.forward(
            ops,
            &mut cmd,
            t2.view(),
            t1.view(),
            col_buf.view(),
            gemm_buf.view(),
            batch,
            h,
            w,
            VisionActivation::None,
        )?;
        self.gn2.forward(
            ops,
            &mut cmd,
            t1.view(),
            t2.view(),
            batch,
            hw,
            VisionActivation::None,
        )?;
        ops.channel_modulate_f32(
            &mut cmd,
            t2.view(),
            film_out.view(),
            t1.view(),
            batch,
            c,
            hw,
            ChannelModMode::Film,
            VisionActivation::None,
        )?;
        ops.add_scaled_f32(&mut cmd, t1.view(), x.view(), out.view(), n, 1.0, 1.0)?;
        ops.activation_f32(&mut cmd, out.view(), out.view(), n, VisionActivation::Silu)?;
        cmd.commit_and_wait()?;
        Ok(out)
    }
}

/// Style-conditioned 96px -> 512px normalized SDF super-resolution network (`3.01M` params).
#[derive(Debug)]
pub struct UniversalBladeSR512<B: Backend> {
    // SRStyleEncoder
    se_conv0: GpuConv2d<B>,
    se_conv2: GpuConv2d<B>,
    se_gn3: GpuGroupNorm<B>,
    se_conv5: GpuConv2d<B>,
    se_gn6: GpuGroupNorm<B>,
    se_fc10: GpuLinear<B>,
    se_fc12: GpuLinear<B>,
    // U-Net + 2x PixelShuffle head
    in_conv: GpuConv2d<B>,
    e1a: StyleFiLMResBlock<B>,
    e1b: StyleFiLMResBlock<B>,
    d1_conv: GpuConv2d<B>,
    e2a: StyleFiLMResBlock<B>,
    e2b: StyleFiLMResBlock<B>,
    d2_conv: GpuConv2d<B>,
    e3a: StyleFiLMResBlock<B>,
    e3b: StyleFiLMResBlock<B>,
    u2_conv: GpuConv2d<B>,
    u2_rb: StyleFiLMResBlock<B>,
    u1_conv: GpuConv2d<B>,
    u1_rb: StyleFiLMResBlock<B>,
    hr256_conv: GpuConv2d<B>,
    hr256_rb: StyleFiLMResBlock<B>,
    hr512_conv: GpuConv2d<B>,
    hr512_rb: StyleFiLMResBlock<B>,
    out_conv: GpuConv2d<B>,
}

impl<B: Backend> UniversalBladeSR512<B> {
    /// Loads all `sr512.*` weights onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns an error if any tensor is missing or fails GPU upload.
    pub fn load(dev: &B, store: &WeightStore) -> Result<Self> {
        Ok(Self {
            se_conv0: GpuConv2d::load(dev, store, "sr512.style_enc.net.0", 2, 1)?,
            se_conv2: GpuConv2d::load(dev, store, "sr512.style_enc.net.2", 2, 1)?,
            se_gn3: GpuGroupNorm::load(dev, store, "sr512.style_enc.net.3", 8, 1e-5)?,
            se_conv5: GpuConv2d::load(dev, store, "sr512.style_enc.net.5", 2, 1)?,
            se_gn6: GpuGroupNorm::load(dev, store, "sr512.style_enc.net.6", 8, 1e-5)?,
            se_fc10: GpuLinear::load(dev, store, "sr512.style_enc.net.10")?,
            se_fc12: GpuLinear::load(dev, store, "sr512.style_enc.net.12")?,
            in_conv: GpuConv2d::load(dev, store, "sr512.in_conv.0", 1, 1)?,
            e1a: StyleFiLMResBlock::load(dev, store, "sr512.e1a")?,
            e1b: StyleFiLMResBlock::load(dev, store, "sr512.e1b")?,
            d1_conv: GpuConv2d::load(dev, store, "sr512.d1_conv.0", 2, 1)?,
            e2a: StyleFiLMResBlock::load(dev, store, "sr512.e2a")?,
            e2b: StyleFiLMResBlock::load(dev, store, "sr512.e2b")?,
            d2_conv: GpuConv2d::load(dev, store, "sr512.d2_conv.0", 2, 1)?,
            e3a: StyleFiLMResBlock::load(dev, store, "sr512.e3a")?,
            e3b: StyleFiLMResBlock::load(dev, store, "sr512.e3b")?,
            u2_conv: GpuConv2d::load(dev, store, "sr512.u2_conv.0", 1, 1)?,
            u2_rb: StyleFiLMResBlock::load(dev, store, "sr512.u2_rb")?,
            u1_conv: GpuConv2d::load(dev, store, "sr512.u1_conv.0", 1, 1)?,
            u1_rb: StyleFiLMResBlock::load(dev, store, "sr512.u1_rb")?,
            hr256_conv: GpuConv2d::load(dev, store, "sr512.hr256_up.0", 1, 1)?,
            hr256_rb: StyleFiLMResBlock::load(dev, store, "sr512.hr256_rb")?,
            hr512_conv: GpuConv2d::load(dev, store, "sr512.hr512_up.0", 1, 1)?,
            hr512_rb: StyleFiLMResBlock::load(dev, store, "sr512.hr512_rb")?,
            out_conv: GpuConv2d::load(dev, store, "sr512.out_conv", 1, 1)?,
        })
    }

    /// Encodes `refs: [N, 1, 96, 96]` (float `[0, 1]`) into a mean style embedding `[1, 128]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    pub fn encode_style_mean(
        &self,
        dev: &B,
        ops: &SharedVisionOps<B>,
        refs_01: &[f32],
        n_refs: usize,
        res: usize,
    ) -> Result<Vec<f32>> {
        let col_buf = dev.alloc_buffer(n_refs * 48 * 48 * 32 * 9 * 4, Placement::Device)?;
        let gemm_buf = dev.alloc_buffer(n_refs * 48 * 48 * 64 * 4, Placement::Device)?;

        let x_buf = WeightStore::upload_slice(dev, refs_01)?;
        let h1 = dev.alloc_buffer(n_refs * 32 * (res / 2) * (res / 2) * 4, Placement::Device)?;
        let h2 = dev.alloc_buffer(n_refs * 64 * (res / 4) * (res / 4) * 4, Placement::Device)?;
        let h2n = dev.alloc_buffer(n_refs * 64 * (res / 4) * (res / 4) * 4, Placement::Device)?;
        let h3 = dev.alloc_buffer(n_refs * 128 * (res / 8) * (res / 8) * 4, Placement::Device)?;
        let h3n = dev.alloc_buffer(n_refs * 128 * (res / 8) * (res / 8) * 4, Placement::Device)?;
        let pooled = dev.alloc_buffer(n_refs * 128 * 4, Placement::Device)?;
        let fc1 = dev.alloc_buffer(n_refs * 128 * 4, Placement::Device)?;
        let fc2 = dev.alloc_buffer(n_refs * 128 * 4, Placement::Host)?;

        let mut cmd = dev.begin_batch()?;
        let (h1h, h1w) = self.se_conv0.forward(
            ops,
            &mut cmd,
            x_buf.view(),
            h1.view(),
            col_buf.view(),
            gemm_buf.view(),
            n_refs,
            res,
            res,
            VisionActivation::Silu,
        )?;
        let (h2h, h2w) = self.se_conv2.forward(
            ops,
            &mut cmd,
            h1.view(),
            h2.view(),
            col_buf.view(),
            gemm_buf.view(),
            n_refs,
            h1h,
            h1w,
            VisionActivation::None,
        )?;
        self.se_gn3.forward(
            ops,
            &mut cmd,
            h2.view(),
            h2n.view(),
            n_refs,
            h2h * h2w,
            VisionActivation::Silu,
        )?;
        let (h3h, h3w) = self.se_conv5.forward(
            ops,
            &mut cmd,
            h2n.view(),
            h3.view(),
            col_buf.view(),
            gemm_buf.view(),
            n_refs,
            h2h,
            h2w,
            VisionActivation::None,
        )?;
        self.se_gn6.forward(
            ops,
            &mut cmd,
            h3.view(),
            h3n.view(),
            n_refs,
            h3h * h3w,
            VisionActivation::Silu,
        )?;
        ops.adaptive_avg_pool2d_1x1_f32(
            &mut cmd,
            h3n.view(),
            pooled.view(),
            n_refs * 128,
            h3h * h3w,
        )?;
        self.se_fc10
            .forward(ops, &mut cmd, pooled.view(), fc1.view(), n_refs)?;
        ops.activation_f32(
            &mut cmd,
            fc1.view(),
            fc1.view(),
            n_refs * 128,
            VisionActivation::Silu,
        )?;
        self.se_fc12
            .forward(ops, &mut cmd, fc1.view(), fc2.view(), n_refs)?;
        cmd.commit_and_wait()?;

        let raw = fc2.as_bytes()?;
        let vals: Vec<f32> = raw[..n_refs * 128 * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let mut mean = vec![0.0_f32; 128];
        let inv = 1.0 / (n_refs as f32);
        for i in 0..n_refs {
            for d in 0..128 {
                mean[d] += vals[i * 128 + d] * inv;
            }
        }
        Ok(mean)
    }

    /// Super-resolves a single 96×96 glyph (`[0, 1]` float, `9216` elements) with precomputed
    /// `style_emb: [128]` into a 512×512 normalized SDF in `[-1, 1]` (`262_144` elements).
    ///
    /// Running per-glyph keeps peak GPU scratch memory under ~180 MiB even at 512×512.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or dispatch errors.
    pub fn forward_single(
        &self,
        dev: &B,
        ops: &SharedVisionOps<B>,
        low96_01: &[f32],
        style_emb_128: &[f32],
    ) -> Result<Vec<f32>> {
        let b = 1_usize;
        // Max col: hr512_up is 256x256 * (48*9) = 28.3M f32; hr512_rb is 512x512 * (24*9) = 56.6M
        // f32 (~226 MB).
        let col_buf = dev.alloc_buffer(512 * 512 * 24 * 9 * 4, Placement::Device)?;
        // Max gemm out: hr256_up is 128x128 * 192 = 3.1M; hr512_up is 256x256 * 96 = 6.3M; hr512_rb
        // is 512x512 * 24 = 6.3M.
        let gemm_buf = dev.alloc_buffer(512 * 512 * 24 * 4, Placement::Device)?;

        let x96 = WeightStore::upload_slice(dev, low96_01)?;
        let z = WeightStore::upload_slice(dev, style_emb_128)?;

        // 96 -> 128 bicubic clamped [0, 1]
        let x128 = dev.alloc_buffer(128 * 128 * 4, Placement::Device)?;
        let f0 = dev.alloc_buffer(48 * 128 * 128 * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        ops.upsample_bicubic_f32(&mut cmd, x96.view(), x128.view(), 1, 96, 96, 128, 128, true)?;
        self.in_conv.forward(
            ops,
            &mut cmd,
            x128.view(),
            f0.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            128,
            128,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;

        let f1a = self
            .e1a
            .forward(dev, ops, &f0, &z, b, 128, 128, &col_buf, &gemm_buf)?;
        let f1 = self
            .e1b
            .forward(dev, ops, &f1a, &z, b, 128, 128, &col_buf, &gemm_buf)?;

        let d1 = dev.alloc_buffer(96 * 64 * 64 * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        self.d1_conv.forward(
            ops,
            &mut cmd,
            f1.view(),
            d1.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            128,
            128,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;
        let f2a = self
            .e2a
            .forward(dev, ops, &d1, &z, b, 64, 64, &col_buf, &gemm_buf)?;
        let f2 = self
            .e2b
            .forward(dev, ops, &f2a, &z, b, 64, 64, &col_buf, &gemm_buf)?;

        let d2 = dev.alloc_buffer(192 * 32 * 32 * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        self.d2_conv.forward(
            ops,
            &mut cmd,
            f2.view(),
            d2.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            64,
            64,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;
        let f3a = self
            .e3a
            .forward(dev, ops, &d2, &z, b, 32, 32, &col_buf, &gemm_buf)?;
        let f3 = self
            .e3b
            .forward(dev, ops, &f3a, &z, b, 32, 32, &col_buf, &gemm_buf)?;

        // Up to 64x64
        let f3_up = dev.alloc_buffer(192 * 64 * 64 * 4, Placement::Device)?;
        let cat2 = dev.alloc_buffer(288 * 64 * 64 * 4, Placement::Device)?;
        let u2_in = dev.alloc_buffer(96 * 64 * 64 * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        ops.upsample_bilinear_f32(
            &mut cmd,
            f3.view(),
            f3_up.view(),
            192,
            32,
            32,
            64,
            64,
            false,
        )?;
        ops.concat_channels_f32(
            &mut cmd,
            f3_up.view(),
            f2.view(),
            cat2.view(),
            b,
            192,
            96,
            64 * 64,
        )?;
        self.u2_conv.forward(
            ops,
            &mut cmd,
            cat2.view(),
            u2_in.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            64,
            64,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;
        let u2 = self
            .u2_rb
            .forward(dev, ops, &u2_in, &z, b, 64, 64, &col_buf, &gemm_buf)?;

        // Up to 128x128
        let u2_up = dev.alloc_buffer(96 * 128 * 128 * 4, Placement::Device)?;
        let cat1 = dev.alloc_buffer(144 * 128 * 128 * 4, Placement::Device)?;
        let u1_in = dev.alloc_buffer(48 * 128 * 128 * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        ops.upsample_bilinear_f32(
            &mut cmd,
            u2.view(),
            u2_up.view(),
            96,
            64,
            64,
            128,
            128,
            false,
        )?;
        ops.concat_channels_f32(
            &mut cmd,
            u2_up.view(),
            f1.view(),
            cat1.view(),
            b,
            96,
            48,
            128 * 128,
        )?;
        self.u1_conv.forward(
            ops,
            &mut cmd,
            cat1.view(),
            u1_in.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            128,
            128,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;
        let u1 = self
            .u1_rb
            .forward(dev, ops, &u1_in, &z, b, 128, 128, &col_buf, &gemm_buf)?;

        // PixelShuffle 128 -> 256
        let ps256_pre = dev.alloc_buffer(192 * 128 * 128 * 4, Placement::Device)?;
        let ps256 = dev.alloc_buffer(48 * 256 * 256 * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        self.hr256_conv.forward(
            ops,
            &mut cmd,
            u1.view(),
            ps256_pre.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            128,
            128,
            VisionActivation::None,
        )?;
        ops.pixel_shuffle_2x_f32(
            &mut cmd,
            ps256_pre.view(),
            ps256.view(),
            b,
            48,
            128,
            128,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;
        let h256 = self
            .hr256_rb
            .forward(dev, ops, &ps256, &z, b, 256, 256, &col_buf, &gemm_buf)?;

        // PixelShuffle 256 -> 512
        let ps512_pre = dev.alloc_buffer(96 * 256 * 256 * 4, Placement::Device)?;
        let ps512 = dev.alloc_buffer(24 * 512 * 512 * 4, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        self.hr512_conv.forward(
            ops,
            &mut cmd,
            h256.view(),
            ps512_pre.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            256,
            256,
            VisionActivation::None,
        )?;
        ops.pixel_shuffle_2x_f32(
            &mut cmd,
            ps512_pre.view(),
            ps512.view(),
            b,
            24,
            256,
            256,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;
        let h512 = self
            .hr512_rb
            .forward(dev, ops, &ps512, &z, b, 512, 512, &col_buf, &gemm_buf)?;

        let out_host = dev.alloc_buffer(512 * 512 * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        self.out_conv.forward(
            ops,
            &mut cmd,
            h512.view(),
            out_host.view(),
            col_buf.view(),
            gemm_buf.view(),
            b,
            512,
            512,
            VisionActivation::Tanh,
        )?;
        cmd.commit_and_wait()?;

        let raw = out_host.as_bytes()?;
        Ok(raw[..512 * 512 * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect())
    }
}
