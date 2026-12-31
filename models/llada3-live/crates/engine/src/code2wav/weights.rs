//! Weight data structures and host SplitRVQ decoding for the `Code2Wav` neural vocoder.

use tensa_core::{Backend, DeviceBuffer};

use crate::config::Code2WavConfig;

/// FP32 CausalConv1d weights (`[c_out, c_in / groups, k]` + optional `[c_out]` bias).
#[derive(Debug)]
pub struct CausalConv1dWeights<B: Backend> {
    /// Input channels.
    pub c_in: usize,
    /// Output channels.
    pub c_out: usize,
    /// Kernel width.
    pub kernel_size: usize,
    /// Temporal dilation factor.
    pub dilation: usize,
    /// Group count.
    pub groups: usize,
    /// Convolution kernel `[c_out, c_in / groups, kernel_size]` FP32.
    pub weight: B::Buffer,
    /// Optional BF16 mirror `[c_out, c_in * kernel_size]` for Metal 4 NAX / CUDA Tensor Core
    /// `im2col + GEMM` acceleration on heavy BigVGAN convolutions (`groups == 1`).
    pub weight_bf16: Option<B::Buffer>,
    /// Optional bias `[c_out]` FP32.
    pub bias: Option<B::Buffer>,
}

impl<B: Backend> CausalConv1dWeights<B> {
    /// Causal left-padding length `(kernel_size - 1) * dilation`.
    #[must_use]
    pub const fn pad_len(&self) -> usize {
        (self.kernel_size - 1) * self.dilation
    }

    /// Total GPU bytes held by this convolution.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.weight.len_bytes()
            + self.weight_bf16.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// FP32 CausalTransConv1d weights (`[c_in, c_out, k]` + optional `[c_out]` bias).
#[derive(Debug)]
pub struct CausalTransConv1dWeights<B: Backend> {
    /// Input channels.
    pub c_in: usize,
    /// Output channels.
    pub c_out: usize,
    /// Kernel width.
    pub kernel_size: usize,
    /// Upsampling stride.
    pub stride: usize,
    /// Transposed convolution kernel `[c_in, c_out, kernel_size]` FP32.
    pub weight: B::Buffer,
    /// Optional reshaped BF16 mirror `[kernel_size * c_out, c_in]` for Metal 4 NAX / CUDA Tensor
    /// Core `GEMM + col2im` acceleration.
    pub weight_bf16: Option<B::Buffer>,
    /// Optional bias `[c_out]` FP32.
    pub bias: Option<B::Buffer>,
}

impl<B: Backend> CausalTransConv1dWeights<B> {
    /// Causal right-pad overlap length `kernel_size - stride`.
    #[must_use]
    pub const fn right_pad(&self) -> usize {
        self.kernel_size.saturating_sub(self.stride)
    }

    /// Total GPU bytes held by this transposed convolution.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.weight.len_bytes()
            + self.weight_bf16.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// FP32 SnakeBeta parameters (`alpha[C]`, `beta[C]` in log-scale).
#[derive(Debug)]
pub struct SnakeBetaWeights<B: Backend> {
    /// Channel count.
    pub channels: usize,
    /// Log-frequency parameter `[channels]` FP32.
    pub alpha: B::Buffer,
    /// Log-amplitude parameter `[channels]` FP32.
    pub beta: B::Buffer,
}

impl<B: Backend> SnakeBetaWeights<B> {
    /// Total GPU bytes held by this activation.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.alpha.len_bytes() + self.beta.len_bytes()
    }
}

/// FP32 BigVGAN residual unit (`SnakeBeta -> Conv1d(k=7, dil) -> SnakeBeta -> Conv1d(k=1)`).
#[derive(Debug)]
pub struct BigVganResUnitWeights<B: Backend> {
    /// Leading SnakeBeta activation.
    pub act1: SnakeBetaWeights<B>,
    /// Dilated causal 1D convolution (`k=7, dil in {1,3,9}`).
    pub conv1: CausalConv1dWeights<B>,
    /// Mid SnakeBeta activation.
    pub act2: SnakeBetaWeights<B>,
    /// Pointwise 1D convolution (`k=1`).
    pub conv2: CausalConv1dWeights<B>,
}

/// FP32 BigVGAN upsampling block (`SnakeBeta -> CausalTransConv1d -> 3x ResidualUnit`).
#[derive(Debug)]
pub struct BigVganBlockWeights<B: Backend> {
    /// Leading SnakeBeta activation.
    pub snake: SnakeBetaWeights<B>,
    /// Causal transposed upsampling convolution.
    pub transconv: CausalTransConv1dWeights<B>,
    /// Three dilated residual units (`dil = 1, 3, 9`).
    pub res_units: Vec<BigVganResUnitWeights<B>>,
}

/// FP32 ConvNeXt upsampling block (`dwconv(k=7, g=dim) + LN + pwconv1 + GELU + pwconv2 + gamma`).
#[derive(Debug)]
pub struct ConvNeXtWeights<B: Backend> {
    /// Depthwise causal conv (`k=7, groups=latent_dim`).
    pub dwconv: CausalConv1dWeights<B>,
    /// LayerNorm scale `[latent_dim]` FP32.
    pub norm_w: B::Buffer,
    /// LayerNorm bias `[latent_dim]` FP32.
    pub norm_b: B::Buffer,
    /// Pointwise expansion `[4*latent_dim, latent_dim]` FP32.
    pub pwconv1_w: B::Buffer,
    /// Pointwise expansion bias `[4*latent_dim]` FP32.
    pub pwconv1_b: B::Buffer,
    /// Pointwise projection `[latent_dim, 4*latent_dim]` FP32.
    pub pwconv2_w: B::Buffer,
    /// Pointwise projection bias `[latent_dim]` FP32.
    pub pwconv2_b: B::Buffer,
    /// Residual LayerScale gamma `[latent_dim]` FP32.
    pub gamma: B::Buffer,
}

/// FP32 Pre-Transformer decoder layer (`sw=72`, LayerScale).
#[derive(Debug)]
pub struct PreTransformerLayerWeights<B: Backend> {
    /// Input RMSNorm `[hidden]` FP32.
    pub input_norm: B::Buffer,
    /// Stacked `[q_proj; k_proj; v_proj]` `[q_w + 2*kv_w, hidden]` FP32.
    pub qkv_w: B::Buffer,
    /// Output projection `[hidden, q_w]` FP32.
    pub o_w: B::Buffer,
    /// Attention LayerScale `[hidden]` FP32.
    pub attn_scale: B::Buffer,
    /// Post-attention RMSNorm `[hidden]` FP32.
    pub post_norm: B::Buffer,
    /// SwiGLU gate projection `[inter, hidden]` FP32.
    pub gate_w: B::Buffer,
    /// SwiGLU up projection `[inter, hidden]` FP32.
    pub up_w: B::Buffer,
    /// SwiGLU down projection `[hidden, inter]` FP32.
    pub down_w: B::Buffer,
    /// MLP LayerScale `[hidden]` FP32.
    pub mlp_scale: B::Buffer,
}

/// Host-side SplitRVQ codebook tables (tiny ~20 MiB FP32; decoded in ~15 us per 80 ms frame).
#[derive(Debug)]
pub struct SplitRvqHostWeights {
    /// Quantizer latent dimension (`codebook_dim / 2`, e.g. `256`).
    pub vq_dim: usize,
    /// Output projection dimension (`codebook_dim`, e.g. `512`).
    pub out_dim: usize,
    /// Leading semantic codebook tables (`num_semantic_quantizers` x `[bins, vq_dim]`).
    pub first_codebooks: Vec<Vec<f32>>,
    /// Semantic output projection `[out_dim, vq_dim]`.
    pub first_out_proj: Vec<f32>,
    /// Remaining acoustic codebook tables (`num_quantizers - num_semantic_quantizers` x `[bins,
    /// vq_dim]`).
    pub rest_codebooks: Vec<Vec<f32>>,
    /// Acoustic output projection `[out_dim, vq_dim]`.
    pub rest_out_proj: Vec<f32>,
}

impl SplitRvqHostWeights {
    /// Decodes `codes` (`[num_frames, num_quantizers]` row-major) into `[out_dim, num_frames]`
    /// FP32 channel-major latent tensor.
    #[must_use]
    pub fn decode_frames(
        &self,
        codes: &[u32],
        num_frames: usize,
        num_quantizers: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim * num_frames];
        let mut sum_first = vec![0.0_f32; self.vq_dim];
        let mut sum_rest = vec![0.0_f32; self.vq_dim];
        let n_sem = self.first_codebooks.len();

        for t in 0..num_frames {
            sum_first.fill(0.0);
            sum_rest.fill(0.0);
            let row = &codes[t * num_quantizers..(t + 1) * num_quantizers];
            for (q, cb) in self.first_codebooks.iter().enumerate() {
                let bins = cb.len() / self.vq_dim;
                let idx = (row[q] as usize).min(bins.saturating_sub(1));
                let emb = &cb[idx * self.vq_dim..(idx + 1) * self.vq_dim];
                for (acc, &v) in sum_first.iter_mut().zip(emb.iter()) {
                    *acc += v;
                }
            }
            for (k, cb) in self.rest_codebooks.iter().enumerate() {
                let q = n_sem + k;
                if q >= row.len() {
                    break;
                }
                let bins = cb.len() / self.vq_dim;
                let idx = (row[q] as usize).min(bins.saturating_sub(1));
                let emb = &cb[idx * self.vq_dim..(idx + 1) * self.vq_dim];
                for (acc, &v) in sum_rest.iter_mut().zip(emb.iter()) {
                    *acc += v;
                }
            }

            for oc in 0..self.out_dim {
                let w1 = &self.first_out_proj[oc * self.vq_dim..(oc + 1) * self.vq_dim];
                let w2 = &self.rest_out_proj[oc * self.vq_dim..(oc + 1) * self.vq_dim];
                let mut acc = 0.0_f32;
                for d in 0..self.vq_dim {
                    acc = sum_first[d].mul_add(w1[d], acc);
                    acc = sum_rest[d].mul_add(w2[d], acc);
                }
                out[oc * num_frames + t] = acc;
            }
        }
        out
    }

    fn memory_bytes(&self) -> usize {
        let first: usize = self.first_codebooks.iter().map(Vec::len).sum();
        let rest: usize = self.rest_codebooks.iter().map(Vec::len).sum();
        (first + rest + self.first_out_proj.len() + self.rest_out_proj.len()) * 4
    }
}

/// Complete FP32 weights for the 12 Hz -> 24 kHz `Code2Wav` streaming vocoder.
#[derive(Debug)]
pub struct Code2WavWeights<B: Backend> {
    /// Validated decoder hyperparameters.
    pub cfg: Code2WavConfig,
    /// Host SplitRVQ codebook tables.
    pub quantizer: SplitRvqHostWeights,
    /// Initial causal conv `pre_conv(codebook_dim -> latent_dim, k=3)`.
    pub pre_conv: CausalConv1dWeights<B>,
    /// Pre-Transformer input projection `[hidden, latent_dim]` + bias.
    pub pt_in_w: B::Buffer,
    /// Pre-Transformer input projection bias `[hidden]`.
    pub pt_in_b: B::Buffer,
    /// 8-layer Sliding-Window Pre-Transformer.
    pub pt_layers: Vec<PreTransformerLayerWeights<B>>,
    /// Pre-Transformer final RMSNorm `[hidden]`.
    pub pt_norm: B::Buffer,
    /// Pre-Transformer output projection `[latent_dim, hidden]` + bias.
    pub pt_out_w: B::Buffer,
    /// Pre-Transformer output projection bias `[latent_dim]`.
    pub pt_out_b: B::Buffer,
    /// Upsample stages (`CausalTransConv1d + ConvNeXtBlock`).
    pub upsample: Vec<(CausalTransConv1dWeights<B>, ConvNeXtWeights<B>)>,
    /// BigVGAN initial causal conv (`latent_dim -> decoder_dim, k=7`).
    pub init_conv: CausalConv1dWeights<B>,
    /// BigVGAN upsampling blocks (`upsample_rates.len()`).
    pub decoder_blocks: Vec<BigVganBlockWeights<B>>,
    /// Final SnakeBeta activation.
    pub final_snake: SnakeBetaWeights<B>,
    /// Final causal waveform conv (`out_dim -> 1, k=7`).
    pub final_conv: CausalConv1dWeights<B>,
}

impl<B: Backend> Code2WavWeights<B> {
    /// Total parameter footprint in bytes (host SplitRVQ + GPU FP32 buffers).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.quantizer.memory_bytes()
            + self.pre_conv.memory_bytes()
            + self.pt_in_w.len_bytes()
            + self.pt_in_b.len_bytes()
            + self.pt_norm.len_bytes()
            + self.pt_out_w.len_bytes()
            + self.pt_out_b.len_bytes()
            + self.init_conv.memory_bytes()
            + self.final_snake.memory_bytes()
            + self.final_conv.memory_bytes();
        for l in &self.pt_layers {
            total += l.input_norm.len_bytes()
                + l.qkv_w.len_bytes()
                + l.o_w.len_bytes()
                + l.attn_scale.len_bytes()
                + l.post_norm.len_bytes()
                + l.gate_w.len_bytes()
                + l.up_w.len_bytes()
                + l.down_w.len_bytes()
                + l.mlp_scale.len_bytes();
        }
        for (tc, cn) in &self.upsample {
            total += tc.memory_bytes()
                + cn.dwconv.memory_bytes()
                + cn.norm_w.len_bytes()
                + cn.norm_b.len_bytes()
                + cn.pwconv1_w.len_bytes()
                + cn.pwconv1_b.len_bytes()
                + cn.pwconv2_w.len_bytes()
                + cn.pwconv2_b.len_bytes()
                + cn.gamma.len_bytes();
        }
        for blk in &self.decoder_blocks {
            total += blk.snake.memory_bytes() + blk.transconv.memory_bytes();
            for ru in &blk.res_units {
                total += ru.act1.memory_bytes()
                    + ru.conv1.memory_bytes()
                    + ru.act2.memory_bytes()
                    + ru.conv2.memory_bytes();
            }
        }
        total
    }
}
