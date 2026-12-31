//! Streaming GPU caches and scratch buffers for `Code2Wav`.

use std::fmt;

use tensa_core::{Backend, DeviceBuffer, Placement};

use super::weights::Code2WavWeights;
use crate::{config::Code2WavConfig, error::Result};

/// Double-buffered GPU causal convolution cache slot (O(1) swap, zero GPU copies).
pub(super) struct DoubleBuf<B: Backend> {
    a: B::Buffer,
    b: B::Buffer,
    flip: bool,
    pub(super) elems: usize,
}

impl<B: Backend> DoubleBuf<B> {
    pub(super) fn new(dev: &B, elems: usize) -> Result<Self> {
        let bytes = elems.max(1) * 4;
        Ok(Self {
            a: dev.alloc_zeroed_buffer(bytes, Placement::Device)?,
            b: dev.alloc_zeroed_buffer(bytes, Placement::Device)?,
            flip: false,
            elems,
        })
    }

    pub(super) fn views(&self) -> (B::View<'_>, B::View<'_>) {
        if self.flip {
            (self.b.view(), self.a.view())
        } else {
            (self.a.view(), self.b.view())
        }
    }

    pub(super) fn swap(&mut self) {
        self.flip = !self.flip;
    }

    pub(super) fn reset(&mut self, dev: &B) -> Result<()> {
        let bytes = self.elems.max(1) * 4;
        self.a = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
        self.b = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
        self.flip = false;
        Ok(())
    }
}

pub(super) struct SwKvLayer<B: Backend> {
    pub(super) k_pool: B::Buffer,
    pub(super) v_pool: B::Buffer,
}

/// Streaming GPU state across consecutive 80 ms Code2Wav frames (zero allocations per frame).
pub struct Code2WavStreamState<B: Backend> {
    pub(super) ring_cap: usize,
    pub(super) sw_kv: Vec<SwKvLayer<B>>,
    pub(super) conv_caches: Vec<DoubleBuf<B>>,
    pub(super) transconv_overlaps: Vec<DoubleBuf<B>>,
    pub(super) frame_index: usize,
}

impl<B: Backend> fmt::Debug for Code2WavStreamState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Code2WavStreamState")
            .field("ring_cap", &self.ring_cap)
            .field("frame_index", &self.frame_index)
            .field("conv_caches", &self.conv_caches.len())
            .field("transconv_overlaps", &self.transconv_overlaps.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Code2WavStreamState<B> {
    /// Allocates streaming causal state matching `weights` up to `max_step_frames` per call.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, weights: &Code2WavWeights<B>, max_step_frames: usize) -> Result<Self> {
        let cfg = &weights.cfg;
        let ring_cap = cfg.sliding_window + max_step_frames.max(1);
        let kv_bytes = ring_cap * cfg.num_key_value_heads * cfg.head_dim * 2;
        let mut sw_kv = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            sw_kv.push(SwKvLayer {
                k_pool: dev.alloc_zeroed_buffer(kv_bytes, Placement::Device)?,
                v_pool: dev.alloc_zeroed_buffer(kv_bytes, Placement::Device)?,
            });
        }

        let mut conv_caches = Vec::new();
        conv_caches.push(DoubleBuf::new(
            dev,
            weights.pre_conv.c_in * weights.pre_conv.pad_len(),
        )?);
        for (_, cn) in &weights.upsample {
            conv_caches.push(DoubleBuf::new(dev, cn.dwconv.c_in * cn.dwconv.pad_len())?);
        }
        conv_caches.push(DoubleBuf::new(
            dev,
            weights.init_conv.c_in * weights.init_conv.pad_len(),
        )?);
        for blk in &weights.decoder_blocks {
            for ru in &blk.res_units {
                conv_caches.push(DoubleBuf::new(dev, ru.conv1.c_in * ru.conv1.pad_len())?);
            }
        }
        conv_caches.push(DoubleBuf::new(
            dev,
            weights.final_conv.c_in * weights.final_conv.pad_len(),
        )?);

        let mut transconv_overlaps = Vec::with_capacity(weights.decoder_blocks.len());
        for blk in &weights.decoder_blocks {
            transconv_overlaps.push(DoubleBuf::new(
                dev,
                blk.transconv.c_out * blk.transconv.right_pad(),
            )?);
        }

        Ok(Self {
            ring_cap,
            sw_kv,
            conv_caches,
            transconv_overlaps,
            frame_index: 0,
        })
    }

    /// Number of 12.5 Hz frames decoded so far.
    #[must_use]
    pub const fn frame_index(&self) -> usize {
        self.frame_index
    }

    /// Resets all streaming caches to zero (e.g., on barge-in `<listen>` or new utterance).
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer reset errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        for c in &mut self.conv_caches {
            c.reset(dev)?;
        }
        for o in &mut self.transconv_overlaps {
            o.reset(dev)?;
        }
        self.frame_index = 0;
        Ok(())
    }
}

pub(super) struct Code2WavScratch<B: Backend> {
    pub(super) max_frames: usize,
    pub(super) rvq_in: B::Buffer,
    // Pre-Transformer scratch
    pub(super) pt_btd: B::Buffer,
    pub(super) pt_h: B::Buffer,
    pub(super) pt_norm: B::Buffer,
    pub(super) pt_qkv: B::Buffer,
    pub(super) pt_q_bf16: B::Buffer,
    pub(super) pt_k_bf16: B::Buffer,
    pub(super) pt_v_bf16: B::Buffer,
    pub(super) pt_q_rot: B::Buffer,
    pub(super) pt_attn_bf16: B::Buffer,
    pub(super) pt_attn_f32: B::Buffer,
    pub(super) pt_proj: B::Buffer,
    pub(super) pt_ffn_gate: B::Buffer,
    pub(super) pt_ffn_up: B::Buffer,
    pub(super) pt_ffn_mid: B::Buffer,
    pub(super) pt_out_btd: B::Buffer,
    pub(super) pt_out_bf16: B::Buffer,
    pub(super) slot_tables: B::Buffer,
    pub(super) seq_lens: B::Buffer,
    // ConvNeXt + BigVGAN ping-pong FP32 channel-major buffers
    pub(super) ct_a: B::Buffer,
    pub(super) ct_b: B::Buffer,
    pub(super) ct_res: B::Buffer,
    pub(super) cn_btd: B::Buffer,
    pub(super) cn_ln: B::Buffer,
    pub(super) cn_pw1_f32: B::Buffer,
    pub(super) cn_pw1_bf16: B::Buffer,
    pub(super) cn_pw2_f32: B::Buffer,
    pub(super) cn_out_bf16: B::Buffer,
    pub(super) zero_bf16: B::Buffer,
    pub(super) conv_col_bf16: B::Buffer,
    pub(super) conv_out_bf16: B::Buffer,
    pub(super) wav_out: B::Buffer,
}

impl<B: Backend> Code2WavScratch<B> {
    pub(super) fn new(dev: &B, cfg: &Code2WavConfig, max_frames: usize) -> Result<Self> {
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let up_mult: usize = cfg.upsampling_ratios.iter().product();
        let max_up_t = max_frames * up_mult;
        // Max intermediate [C, T] and im2col [T, C * 7] across upsample & BigVGAN stages
        let mut max_ct_elems = (cfg.codebook_dim.max(cfg.latent_dim)) * max_up_t;
        let mut max_col_elems = cfg.latent_dim * 7 * max_up_t;
        let mut cur_t = max_up_t;
        let mut max_gemm_out_elems = max_ct_elems;
        max_ct_elems = max_ct_elems.max(cfg.decoder_dim * cur_t);
        for (i, &r) in cfg.upsample_rates.iter().enumerate() {
            let out_d = cfg.decoder_dim >> (i + 1);
            // TransConv GEMM output `[cur_t, (2 * r) * out_d]`
            max_gemm_out_elems = max_gemm_out_elems.max(cur_t * (2 * r) * out_d);
            cur_t *= r;
            max_ct_elems = max_ct_elems.max(out_d * cur_t);
            max_gemm_out_elems = max_gemm_out_elems.max(out_d * cur_t);
            max_col_elems = max_col_elems.max(out_d * 7 * cur_t);
        }
        let max_wav_samples = max_frames * cfg.total_upsample();

        Ok(Self {
            max_frames,
            rvq_in: dev.alloc_zeroed_buffer(cfg.codebook_dim * max_frames * 4, Placement::Host)?,
            pt_btd: dev.alloc_zeroed_buffer(max_frames * cfg.latent_dim * 4, Placement::Device)?,
            pt_h: dev.alloc_zeroed_buffer(max_frames * cfg.hidden_size * 4, Placement::Device)?,
            pt_norm: dev
                .alloc_zeroed_buffer(max_frames * cfg.hidden_size * 4, Placement::Device)?,
            pt_qkv: dev
                .alloc_zeroed_buffer(max_frames * (q_w + 2 * kv_w) * 4, Placement::Device)?,
            pt_q_bf16: dev.alloc_zeroed_buffer(max_frames * q_w * 2, Placement::Device)?,
            pt_k_bf16: dev.alloc_zeroed_buffer(max_frames * kv_w * 2, Placement::Device)?,
            pt_v_bf16: dev.alloc_zeroed_buffer(max_frames * kv_w * 2, Placement::Device)?,
            pt_q_rot: dev.alloc_zeroed_buffer(max_frames * q_w * 2, Placement::Device)?,
            pt_attn_bf16: dev.alloc_zeroed_buffer(max_frames * q_w * 2, Placement::Device)?,
            pt_attn_f32: dev.alloc_zeroed_buffer(max_frames * q_w * 4, Placement::Device)?,
            pt_proj: dev
                .alloc_zeroed_buffer(max_frames * cfg.hidden_size * 4, Placement::Device)?,
            pt_ffn_gate: dev
                .alloc_zeroed_buffer(max_frames * cfg.intermediate_size * 4, Placement::Device)?,
            pt_ffn_up: dev
                .alloc_zeroed_buffer(max_frames * cfg.intermediate_size * 4, Placement::Device)?,
            pt_ffn_mid: dev
                .alloc_zeroed_buffer(max_frames * cfg.intermediate_size * 4, Placement::Device)?,
            pt_out_btd: dev
                .alloc_zeroed_buffer(max_frames * cfg.latent_dim * 4, Placement::Device)?,
            pt_out_bf16: dev
                .alloc_zeroed_buffer(max_frames * cfg.latent_dim * 2, Placement::Device)?,
            slot_tables: dev
                .alloc_zeroed_buffer(max_frames * cfg.sliding_window * 4, Placement::Host)?,
            seq_lens: dev.alloc_zeroed_buffer(max_frames * 4, Placement::Host)?,
            ct_a: dev.alloc_zeroed_buffer(max_ct_elems * 4, Placement::Device)?,
            ct_b: dev.alloc_zeroed_buffer(max_ct_elems * 4, Placement::Device)?,
            ct_res: dev.alloc_zeroed_buffer(max_ct_elems * 4, Placement::Device)?,
            cn_btd: dev.alloc_zeroed_buffer(max_up_t * cfg.latent_dim * 4, Placement::Device)?,
            cn_ln: dev.alloc_zeroed_buffer(max_up_t * cfg.latent_dim * 4, Placement::Device)?,
            cn_pw1_f32: dev
                .alloc_zeroed_buffer(max_up_t * 4 * cfg.latent_dim * 4, Placement::Device)?,
            cn_pw1_bf16: dev
                .alloc_zeroed_buffer(max_up_t * 4 * cfg.latent_dim * 2, Placement::Device)?,
            cn_pw2_f32: dev
                .alloc_zeroed_buffer(max_up_t * cfg.latent_dim * 4, Placement::Device)?,
            cn_out_bf16: dev
                .alloc_zeroed_buffer(max_up_t * cfg.latent_dim * 2, Placement::Device)?,
            zero_bf16: dev.alloc_zeroed_buffer(4 * cfg.latent_dim * 2, Placement::Device)?,
            conv_col_bf16: dev.alloc_zeroed_buffer(max_col_elems.max(64) * 2, Placement::Device)?,
            conv_out_bf16: dev
                .alloc_zeroed_buffer(max_gemm_out_elems.max(64) * 2, Placement::Device)?,
            wav_out: dev.alloc_zeroed_buffer(max_wav_samples * 4, Placement::Host)?,
        })
    }
}
