//! Single-frame I2V anchor encoder (`encode_anchor_image_mode`) for [`GpuStreamingCausalVae3d`].
#![forbid(unsafe_code)]

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, SharedBuffer},
    vae::{
        RgbFrame,
        causal_3d::{
            GpuDownsampleDcae, GpuStreamingCausalVae3d, im2col_buf_bytes, ops::AttnScratch,
        },
        weights::{GpuCausalAttnBlock, GpuCausalConv3d, GpuResnetBlock},
    },
};

impl GpuStreamingCausalVae3d {
    fn run_causal_conv3d_sync(
        &self,
        conv: &GpuCausalConv3d,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<SharedBuffer> {
        let rows = t * h * w;
        let cols = self
            .gpu
            .alloc_buffer(im2col_buf_bytes(rows, conv.c_in, 65_536))?;
        let out = self.gpu.alloc_buffer(rows * conv.c_out * 2)?;
        let mut keep = Vec::new();
        let batch = self.gpu.begin_batch()?;
        self.encode_causal_conv3d(
            &batch,
            conv,
            BufferSlice::whole(x),
            BufferSlice::whole(&out),
            None,
            &cols,
            (t, h, w),
            None,
            &mut keep,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_resnet_sync(
        &self,
        blk: &GpuResnetBlock,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<SharedBuffer> {
        let rows = t * h * w;
        let max_c = blk.c_in.max(blk.c_out);
        let tmp = self.gpu.alloc_buffer(rows * max_c * 2)?;
        let out = self.gpu.alloc_buffer(rows * blk.c_out * 2)?;
        let cols = self
            .gpu
            .alloc_buffer(im2col_buf_bytes(rows, max_c, 65_536))?;
        let mut keep = Vec::new();
        let batch = self.gpu.begin_batch()?;
        self.encode_resnet(
            &batch,
            blk,
            x,
            &out,
            &tmp,
            &cols,
            (t, h, w),
            None,
            &mut keep,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_attn_sync(
        &self,
        attn: &GpuCausalAttnBlock,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<SharedBuffer> {
        let hw = h * w;
        let rows = t * hw;
        let c = attn.c_dim;
        let bytes = rows * c * 2;
        let k_pad = rows.next_multiple_of(8);
        let tmp = self.gpu.alloc_buffer(bytes)?;
        let q = self.gpu.alloc_buffer(bytes)?;
        let k = self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?;
        let v = self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?;
        let scores = self.gpu.alloc_buffer(hw * k_pad * 2)?;
        let out = self.gpu.alloc_buffer(bytes)?;
        let scratch = AttnScratch {
            tmp: &tmp,
            q: &q,
            k: &k,
            v: &v,
            scores: &scores,
        };
        let mut keep = Vec::new();
        let batch = self.gpu.begin_batch()?;
        self.encode_attn_block(&batch, attn, x, &out, &scratch, (t, h, w), None, &mut keep)?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_downsample_2d(
        &self,
        ds: &GpuDownsampleDcae,
        x: &SharedBuffer,
        h_in: usize,
        w_in: usize,
    ) -> Result<SharedBuffer> {
        let conv_out = self.run_causal_conv3d_sync(&ds.conv, x, 1, h_in, w_in)?;
        let rows_out = (h_in / 2) * (w_in / 2);
        let out = self.gpu.alloc_buffer(rows_out * ds.c_out * 2)?;
        let batch = self.gpu.begin_batch()?;
        self.gpu.vae_downsample_2d_shortcut_bf16(
            &batch,
            BufferSlice::whole(&conv_out),
            BufferSlice::whole(x),
            BufferSlice::whole(&out),
            h_in,
            w_in,
            ds.c_in,
            ds.conv.c_out,
            ds.c_out,
            self.config.downsample_match_channel,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    pub(super) fn encode_anchor_image_mode_impl(
        &self,
        image: &RgbFrame,
        target_width: usize,
        target_height: usize,
    ) -> Result<Vec<f32>> {
        let Some(ref enc) = self.encoder else {
            return Err(MovieRollError::Weight(
                "VAE checkpoint does not contain encoder weights required for I2V".to_owned(),
            ));
        };
        let s = self.config.ffactor_spatial;
        if image.width == 0
            || image.height == 0
            || target_width == 0
            || target_height == 0
            || !target_width.is_multiple_of(s)
            || !target_height.is_multiple_of(s)
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "invalid I2V image ({}x{}) or target resolution ({target_width}x{target_height}) \
                 for spatial factor {s}",
                image.width, image.height
            )));
        }

        let mut rgb_norm = vec![0.0_f32; target_height * target_width * 3];
        for y in 0..target_height {
            let sy = (y * image.height) / target_height;
            for x in 0..target_width {
                let sx = (x * image.width) / target_width;
                let src = (sy.min(image.height - 1) * image.width + sx.min(image.width - 1)) * 3;
                let dst = (y * target_width + x) * 3;
                for ch in 0..3 {
                    let px = image.rgb.get(src + ch).copied().unwrap_or(0);
                    if let Some(slot) = rgb_norm.get_mut(dst + ch) {
                        *slot = f32::from(px) / 127.5 - 1.0;
                    }
                }
            }
        }

        let (mut h_cur, mut w_cur) = (target_height, target_width);
        let x0 = self.gpu.buffer_from_f32_as_bf16(&rgb_norm)?;
        let mut cur = self.run_causal_conv3d_sync(&enc.conv_in, &x0, 1, h_cur, w_cur)?;
        for stage in &enc.stages {
            for blk in &stage.blocks {
                cur = self.run_resnet_sync(blk, &cur, 1, h_cur, w_cur)?;
            }
            if let Some(ref ds) = stage.downsample {
                cur = self.run_downsample_2d(ds, &cur, h_cur, w_cur)?;
                h_cur /= 2;
                w_cur /= 2;
            }
        }
        cur = self.run_resnet_sync(&enc.mid_block_1, &cur, 1, h_cur, w_cur)?;
        cur = self.run_attn_sync(&enc.mid_attn_1, &cur, 1, h_cur, w_cur)?;
        cur = self.run_resnet_sync(&enc.mid_block_2, &cur, 1, h_cur, w_cur)?;

        let rows = h_cur * w_cur;
        let c_last = enc.conv_out.c_in;
        let norm_out = self.gpu.alloc_buffer(rows * c_last * 2)?;
        {
            let batch = self.gpu.begin_batch()?;
            self.gpu.vae_rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&cur),
                BufferSlice::whole(&enc.norm_out),
                BufferSlice::whole(&norm_out),
                rows,
                c_last,
                true,
            )?;
            batch.commit_and_wait()?;
        }
        let conv_out = self.run_causal_conv3d_sync(&enc.conv_out, &norm_out, 1, h_cur, w_cur)?;

        let cur_host = self.gpu.read_bf16_as_f32(&cur, rows * c_last)?;
        let out_ch = enc.conv_out.c_out;
        let conv_host = self.gpu.read_bf16_as_f32(&conv_out, rows * out_ch)?;
        let z_ch = self.config.latent_channels;
        let group = (c_last / out_ch.max(1)).max(1);
        let shift = self.config.shift_factor.unwrap_or(0.0);
        let scale = self.config.scaling_factor;

        let mut latents = vec![0.0_f32; rows * z_ch];
        for r in 0..rows {
            for c in 0..z_ch {
                let g_sum: f32 = (0..group)
                    .map(|g| {
                        cur_host
                            .get(r * c_last + c * group + g)
                            .copied()
                            .unwrap_or(0.0)
                    })
                    .sum();
                let mean =
                    conv_host.get(r * out_ch + c).copied().unwrap_or(0.0) + g_sum / (group as f32);
                if let Some(slot) = latents.get_mut(r * z_ch + c) {
                    *slot = (mean - shift) * scale;
                }
            }
        }
        Ok(latents)
    }
}
