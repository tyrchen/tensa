//! Native Metal / CUDA 12 Hz -> 24 kHz causal streaming `Code2Wav` neural vocoder
//! (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
//!
//! Executes SplitRVQ -> `pre_conv(k=3)` -> 8-layer Sliding-Window Pre-Transformer (`sw=72`,
//! LayerScale) -> 2x `(CausalTransConv(2,2) + ConvNeXt(k=7))` -> 4-stage Causal BigVGAN
//! (`SnakeBeta` + overlap-add `CausalTransConv1d` + 3x dilated `CausalConv1d` residual units) ->
//! `final_conv(k=7)` in a single GPU submission with exact streaming-vs-batch parity (`< 1e-4`).
#![forbid(unsafe_code)]

use std::{fmt, path::Path, sync::Arc};

use half::bf16;
use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_ops::{
    AudioInferAdaLnZeroParams, AudioInferAddCtParams, AudioInferBiasActParams,
    AudioInferBtdBctParams, AudioInferCacheExtractParams, AudioInferCausalConv1dParams,
    AudioInferCausalTransConv1dParams, AudioInferConv1dIm2ColParams, AudioInferElemActParams,
    AudioInferGemmOutToCtParams, AudioInferSnakeBetaParams, InferPagedAttnParams, MlaRopeLayout,
};

use crate::{
    config::{Code2WavConfig, Llada3TalkerRootConfig},
    error::{Llada3Error, Result},
    ops::Llada3Ops,
    weights::{DetRng, TensorSource, read_f32_bytes, read_f32_bytes_shape},
};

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

    /// Loads `speech_decoder.*` FP32 weights from a single-file or sharded `talker/` checkpoint
    /// directory via `SafetensorsRepo`.
    ///
    /// # Errors
    ///
    /// Propagates I/O, safetensors, shape, validation, or GPU upload errors.
    pub fn load_from_dir(dev: &B, talker_dir: &Path) -> Result<Self> {
        let root = Llada3TalkerRootConfig::load_from_dir(talker_dir)?;
        let repo = SafetensorsRepo::open(talker_dir)?;
        Self::from_source(dev, root.decoder_config, &repo, "speech_decoder")
    }

    /// Parses Code2Wav weights from an already-mapped safetensors view under `prefix`.
    ///
    /// # Errors
    ///
    /// Propagates missing tensor, shape, or GPU upload errors.
    pub fn from_safetensors(
        dev: &B,
        cfg: Code2WavConfig,
        st: &SafeTensors<'_>,
        prefix: &str,
    ) -> Result<Self> {
        Self::from_source(dev, cfg, st, prefix)
    }

    fn from_source<S: TensorSource>(
        dev: &B,
        cfg: Code2WavConfig,
        st: &S,
        prefix: &str,
    ) -> Result<Self> {
        cfg.validate()?;
        let vq_dim = cfg.codebook_dim / 2;
        let load_cb = |p: &str| -> Result<Vec<f32>> {
            let sum = bytes_to_f32(&read_f32_bytes(
                st,
                &format!("{p}._codebook.embedding_sum"),
            )?);
            let usage = bytes_to_f32(&read_f32_bytes(
                st,
                &format!("{p}._codebook.cluster_usage"),
            )?);
            let expected_sum =
                usage
                    .len()
                    .checked_mul(vq_dim)
                    .ok_or_else(|| Llada3Error::Safetensors {
                        name: format!("{p}._codebook.embedding_sum"),
                        reason: "codebook element count overflow".to_owned(),
                    })?;
            if sum.len() != expected_sum {
                return Err(Llada3Error::Safetensors {
                    name: format!("{p}._codebook.embedding_sum"),
                    reason: format!(
                        "codebook shape mismatch: embedding_sum len {} != usage.len() {} * vq_dim \
                         {vq_dim}",
                        sum.len(),
                        usage.len()
                    ),
                });
            }
            let mut emb = Vec::with_capacity(sum.len());
            for (row_idx, &u) in usage.iter().enumerate() {
                let denom = u.max(1e-5);
                for d in 0..vq_dim {
                    emb.push(sum[row_idx * vq_dim + d] / denom);
                }
            }
            Ok(emb)
        };

        let mut first_codebooks = Vec::with_capacity(cfg.num_semantic_quantizers);
        for q in 0..cfg.num_semantic_quantizers {
            first_codebooks.push(load_cb(&format!(
                "{prefix}.quantizer.rvq_first.vq.layers.{q}"
            ))?);
        }
        let first_out_proj = bytes_to_f32(&read_f32_bytes(
            st,
            &format!("{prefix}.quantizer.rvq_first.output_proj.weight"),
        )?);

        let n_rest = cfg.num_quantizers - cfg.num_semantic_quantizers;
        let mut rest_codebooks = Vec::with_capacity(n_rest);
        for q in 0..n_rest {
            rest_codebooks.push(load_cb(&format!(
                "{prefix}.quantizer.rvq_rest.vq.layers.{q}"
            ))?);
        }
        let rest_out_proj = bytes_to_f32(&read_f32_bytes(
            st,
            &format!("{prefix}.quantizer.rvq_rest.output_proj.weight"),
        )?);

        let quantizer = SplitRvqHostWeights {
            vq_dim,
            out_dim: cfg.codebook_dim,
            first_codebooks,
            first_out_proj,
            rest_codebooks,
            rest_out_proj,
        };

        let pre_conv = load_conv1d(
            dev,
            st,
            &format!("{prefix}.pre_conv.conv"),
            cfg.codebook_dim,
            cfg.latent_dim,
            3,
            1,
            1,
        )?;

        let pt = format!("{prefix}.pre_transformer");
        let pt_in_w =
            dev.device_buffer_from_slice(&read_f32_bytes(st, &format!("{pt}.input_proj.weight"))?)?;
        let pt_in_b =
            dev.device_buffer_from_slice(&read_f32_bytes(st, &format!("{pt}.input_proj.bias"))?)?;
        let pt_norm =
            dev.device_buffer_from_slice(&read_f32_bytes(st, &format!("{pt}.norm.weight"))?)?;
        let pt_out_w = dev
            .device_buffer_from_slice(&read_f32_bytes(st, &format!("{pt}.output_proj.weight"))?)?;
        let pt_out_b =
            dev.device_buffer_from_slice(&read_f32_bytes(st, &format!("{pt}.output_proj.bias"))?)?;

        let mut pt_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            let lp = format!("{pt}.layers.{idx}");
            let mut qkv = read_f32_bytes(st, &format!("{lp}.self_attn.q_proj.weight"))?;
            qkv.extend_from_slice(&read_f32_bytes(
                st,
                &format!("{lp}.self_attn.k_proj.weight"),
            )?);
            qkv.extend_from_slice(&read_f32_bytes(
                st,
                &format!("{lp}.self_attn.v_proj.weight"),
            )?);
            pt_layers.push(PreTransformerLayerWeights {
                input_norm: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.input_layernorm.weight"),
                )?)?,
                qkv_w: dev.device_buffer_from_slice(&qkv)?,
                o_w: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.self_attn.o_proj.weight"),
                )?)?,
                attn_scale: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.self_attn_layer_scale.scale"),
                )?)?,
                post_norm: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?)?,
                gate_w: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.mlp.gate_proj.weight"),
                )?)?,
                up_w: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.mlp.up_proj.weight"),
                )?)?,
                down_w: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.mlp.down_proj.weight"),
                )?)?,
                mlp_scale: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{lp}.mlp_layer_scale.scale"),
                )?)?,
            });
        }

        let mut upsample = Vec::with_capacity(cfg.upsampling_ratios.len());
        for (i, &factor) in cfg.upsampling_ratios.iter().enumerate() {
            let up_p = format!("{prefix}.upsample.{i}");
            let tc = load_transconv1d(
                dev,
                st,
                &format!("{up_p}.0.conv"),
                cfg.latent_dim,
                cfg.latent_dim,
                factor,
                factor,
            )?;
            let cn = ConvNeXtWeights {
                dwconv: load_conv1d(
                    dev,
                    st,
                    &format!("{up_p}.1.dwconv.conv"),
                    cfg.latent_dim,
                    cfg.latent_dim,
                    7,
                    1,
                    cfg.latent_dim,
                )?,
                norm_w: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{up_p}.1.norm.weight"),
                )?)?,
                norm_b: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{up_p}.1.norm.bias"),
                )?)?,
                pwconv1_w: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{up_p}.1.pwconv1.weight"),
                )?)?,
                pwconv1_b: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{up_p}.1.pwconv1.bias"),
                )?)?,
                pwconv2_w: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{up_p}.1.pwconv2.weight"),
                )?)?,
                pwconv2_b: dev.device_buffer_from_slice(&read_f32_bytes(
                    st,
                    &format!("{up_p}.1.pwconv2.bias"),
                )?)?,
                gamma: dev
                    .device_buffer_from_slice(&read_f32_bytes(st, &format!("{up_p}.1.gamma"))?)?,
            };
            upsample.push((tc, cn));
        }

        let init_conv = load_conv1d(
            dev,
            st,
            &format!("{prefix}.decoder.0.conv"),
            cfg.latent_dim,
            cfg.decoder_dim,
            7,
            1,
            1,
        )?;

        let mut decoder_blocks = Vec::with_capacity(cfg.upsample_rates.len());
        for (i, &rate) in cfg.upsample_rates.iter().enumerate() {
            let in_d = cfg.decoder_dim >> i;
            let out_d = cfg.decoder_dim >> (i + 1);
            let bp = format!("{prefix}.decoder.{}.block", i + 1);
            let snake = load_snake(dev, st, &format!("{bp}.0"), in_d)?;
            let transconv = load_transconv1d(
                dev,
                st,
                &format!("{bp}.1.conv"),
                in_d,
                out_d,
                2 * rate,
                rate,
            )?;
            let mut res_units = Vec::with_capacity(3);
            for (ru_idx, &dil) in [1usize, 3, 9].iter().enumerate() {
                let rp = format!("{bp}.{}", 2 + ru_idx);
                res_units.push(BigVganResUnitWeights {
                    act1: load_snake(dev, st, &format!("{rp}.act1"), out_d)?,
                    conv1: load_conv1d(
                        dev,
                        st,
                        &format!("{rp}.conv1.conv"),
                        out_d,
                        out_d,
                        7,
                        dil,
                        1,
                    )?,
                    act2: load_snake(dev, st, &format!("{rp}.act2"), out_d)?,
                    conv2: load_conv1d(
                        dev,
                        st,
                        &format!("{rp}.conv2.conv"),
                        out_d,
                        out_d,
                        1,
                        1,
                        1,
                    )?,
                });
            }
            decoder_blocks.push(BigVganBlockWeights {
                snake,
                transconv,
                res_units,
            });
        }

        let final_dim = cfg.decoder_dim >> cfg.upsample_rates.len();
        let final_snake_idx = 1 + cfg.upsample_rates.len();
        let final_snake = load_snake(
            dev,
            st,
            &format!("{prefix}.decoder.{final_snake_idx}"),
            final_dim,
        )?;
        let final_conv = load_conv1d(
            dev,
            st,
            &format!("{prefix}.decoder.{}.conv", final_snake_idx + 1),
            final_dim,
            1,
            7,
            1,
            1,
        )?;

        Ok(Self {
            cfg,
            quantizer,
            pre_conv,
            pt_in_w,
            pt_in_b,
            pt_layers,
            pt_norm,
            pt_out_w,
            pt_out_b,
            upsample,
            init_conv,
            decoder_blocks,
            final_snake,
            final_conv,
        })
    }

    /// Generates deterministic synthetic FP32 Code2Wav weights for parity tests and benchmarks.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn synthetic(dev: &B, cfg: Code2WavConfig, seed: u64) -> Result<Self> {
        cfg.validate()?;
        let mut rng = DetRng::new(seed.wrapping_add(0xC0DE_2A01));
        let vq_dim = cfg.codebook_dim / 2;

        let mut first_codebooks = Vec::with_capacity(cfg.num_semantic_quantizers);
        for _ in 0..cfg.num_semantic_quantizers {
            first_codebooks.push(rng.f32_vec(cfg.codebook_size * vq_dim, 0.1));
        }
        let first_out_proj = rng.f32_vec(cfg.codebook_dim * vq_dim, 0.05);
        let n_rest = cfg.num_quantizers - cfg.num_semantic_quantizers;
        let mut rest_codebooks = Vec::with_capacity(n_rest);
        for _ in 0..n_rest {
            rest_codebooks.push(rng.f32_vec(cfg.codebook_size * vq_dim, 0.1));
        }
        let rest_out_proj = rng.f32_vec(cfg.codebook_dim * vq_dim, 0.05);
        let quantizer = SplitRvqHostWeights {
            vq_dim,
            out_dim: cfg.codebook_dim,
            first_codebooks,
            first_out_proj,
            rest_codebooks,
            rest_out_proj,
        };

        let ones_f32 = |n: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        let pre_conv = synth_conv1d(dev, cfg.codebook_dim, cfg.latent_dim, 3, 1, 1, &mut rng)?;
        let pt_in_w =
            dev.device_buffer_from_slice(&rng.f32(cfg.hidden_size * cfg.latent_dim, 0.04))?;
        let pt_in_b = dev.device_buffer_from_slice(&rng.f32(cfg.hidden_size, 0.01))?;
        let pt_norm = dev.device_buffer_from_slice(&ones_f32(cfg.hidden_size, 1.0))?;
        let pt_out_w =
            dev.device_buffer_from_slice(&rng.f32(cfg.latent_dim * cfg.hidden_size, 0.04))?;
        let pt_out_b = dev.device_buffer_from_slice(&rng.f32(cfg.latent_dim, 0.01))?;

        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let mut pt_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            pt_layers.push(PreTransformerLayerWeights {
                input_norm: dev.device_buffer_from_slice(&ones_f32(cfg.hidden_size, 1.0))?,
                qkv_w: dev
                    .device_buffer_from_slice(&rng.f32((q_w + 2 * kv_w) * cfg.hidden_size, 0.04))?,
                o_w: dev.device_buffer_from_slice(&rng.f32(cfg.hidden_size * q_w, 0.04))?,
                attn_scale: dev.device_buffer_from_slice(&ones_f32(cfg.hidden_size, 0.05))?,
                post_norm: dev.device_buffer_from_slice(&ones_f32(cfg.hidden_size, 1.0))?,
                gate_w: dev.device_buffer_from_slice(
                    &rng.f32(cfg.intermediate_size * cfg.hidden_size, 0.04),
                )?,
                up_w: dev.device_buffer_from_slice(
                    &rng.f32(cfg.intermediate_size * cfg.hidden_size, 0.04),
                )?,
                down_w: dev.device_buffer_from_slice(
                    &rng.f32(cfg.hidden_size * cfg.intermediate_size, 0.04),
                )?,
                mlp_scale: dev.device_buffer_from_slice(&ones_f32(cfg.hidden_size, 0.05))?,
            });
        }

        let mut upsample = Vec::with_capacity(cfg.upsampling_ratios.len());
        for &factor in &cfg.upsampling_ratios {
            let tc = synth_transconv1d(
                dev,
                cfg.latent_dim,
                cfg.latent_dim,
                factor,
                factor,
                &mut rng,
            )?;
            let cn = ConvNeXtWeights {
                dwconv: synth_conv1d(
                    dev,
                    cfg.latent_dim,
                    cfg.latent_dim,
                    7,
                    1,
                    cfg.latent_dim,
                    &mut rng,
                )?,
                norm_w: dev.device_buffer_from_slice(&ones_f32(cfg.latent_dim, 1.0))?,
                norm_b: dev.device_buffer_from_slice(&rng.f32(cfg.latent_dim, 0.01))?,
                pwconv1_w: dev.device_buffer_from_slice(
                    &rng.f32(4 * cfg.latent_dim * cfg.latent_dim, 0.03),
                )?,
                pwconv1_b: dev.device_buffer_from_slice(&rng.f32(4 * cfg.latent_dim, 0.01))?,
                pwconv2_w: dev.device_buffer_from_slice(
                    &rng.f32(cfg.latent_dim * 4 * cfg.latent_dim, 0.03),
                )?,
                pwconv2_b: dev.device_buffer_from_slice(&rng.f32(cfg.latent_dim, 0.01))?,
                gamma: dev.device_buffer_from_slice(&ones_f32(cfg.latent_dim, 0.05))?,
            };
            upsample.push((tc, cn));
        }

        let init_conv = synth_conv1d(dev, cfg.latent_dim, cfg.decoder_dim, 7, 1, 1, &mut rng)?;
        let mut decoder_blocks = Vec::with_capacity(cfg.upsample_rates.len());
        for (i, &rate) in cfg.upsample_rates.iter().enumerate() {
            let in_d = cfg.decoder_dim >> i;
            let out_d = cfg.decoder_dim >> (i + 1);
            let snake = synth_snake(dev, in_d, &mut rng)?;
            let transconv = synth_transconv1d(dev, in_d, out_d, 2 * rate, rate, &mut rng)?;
            let mut res_units = Vec::with_capacity(3);
            for &dil in &[1usize, 3, 9] {
                res_units.push(BigVganResUnitWeights {
                    act1: synth_snake(dev, out_d, &mut rng)?,
                    conv1: synth_conv1d(dev, out_d, out_d, 7, dil, 1, &mut rng)?,
                    act2: synth_snake(dev, out_d, &mut rng)?,
                    conv2: synth_conv1d(dev, out_d, out_d, 1, 1, 1, &mut rng)?,
                });
            }
            decoder_blocks.push(BigVganBlockWeights {
                snake,
                transconv,
                res_units,
            });
        }
        let final_dim = cfg.decoder_dim >> cfg.upsample_rates.len();
        let final_snake = synth_snake(dev, final_dim, &mut rng)?;
        let final_conv = synth_conv1d(dev, final_dim, 1, 7, 1, 1, &mut rng)?;

        Ok(Self {
            cfg,
            quantizer,
            pre_conv,
            pt_in_w,
            pt_in_b,
            pt_layers,
            pt_norm,
            pt_out_w,
            pt_out_b,
            upsample,
            init_conv,
            decoder_blocks,
            final_snake,
            final_conv,
        })
    }
}

/// Double-buffered GPU causal convolution cache slot (O(1) swap, zero GPU copies).
struct DoubleBuf<B: Backend> {
    a: B::Buffer,
    b: B::Buffer,
    flip: bool,
    elems: usize,
}

impl<B: Backend> DoubleBuf<B> {
    fn new(dev: &B, elems: usize) -> Result<Self> {
        let bytes = elems.max(1) * 4;
        Ok(Self {
            a: dev.alloc_zeroed_buffer(bytes, Placement::Device)?,
            b: dev.alloc_zeroed_buffer(bytes, Placement::Device)?,
            flip: false,
            elems,
        })
    }

    fn views(&self) -> (B::View<'_>, B::View<'_>) {
        if self.flip {
            (self.b.view(), self.a.view())
        } else {
            (self.a.view(), self.b.view())
        }
    }

    fn swap(&mut self) {
        self.flip = !self.flip;
    }

    fn reset(&mut self, dev: &B) -> Result<()> {
        let bytes = self.elems.max(1) * 4;
        self.a = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
        self.b = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
        self.flip = false;
        Ok(())
    }
}

struct SwKvLayer<B: Backend> {
    k_pool: B::Buffer,
    v_pool: B::Buffer,
}

/// Streaming GPU state across consecutive 80 ms Code2Wav frames (zero allocations per frame).
pub struct Code2WavStreamState<B: Backend> {
    ring_cap: usize,
    sw_kv: Vec<SwKvLayer<B>>,
    conv_caches: Vec<DoubleBuf<B>>,
    transconv_overlaps: Vec<DoubleBuf<B>>,
    frame_index: usize,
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

struct Code2WavScratch<B: Backend> {
    max_frames: usize,
    rvq_in: B::Buffer,
    // Pre-Transformer scratch
    pt_btd: B::Buffer,
    pt_h: B::Buffer,
    pt_norm: B::Buffer,
    pt_qkv: B::Buffer,
    pt_q_bf16: B::Buffer,
    pt_k_bf16: B::Buffer,
    pt_v_bf16: B::Buffer,
    pt_q_rot: B::Buffer,
    pt_attn_bf16: B::Buffer,
    pt_attn_f32: B::Buffer,
    pt_proj: B::Buffer,
    pt_ffn_gate: B::Buffer,
    pt_ffn_up: B::Buffer,
    pt_ffn_mid: B::Buffer,
    pt_out_btd: B::Buffer,
    pt_out_bf16: B::Buffer,
    slot_tables: B::Buffer,
    seq_lens: B::Buffer,
    // ConvNeXt + BigVGAN ping-pong FP32 channel-major buffers
    ct_a: B::Buffer,
    ct_b: B::Buffer,
    ct_res: B::Buffer,
    cn_btd: B::Buffer,
    cn_ln: B::Buffer,
    cn_pw1_f32: B::Buffer,
    cn_pw1_bf16: B::Buffer,
    cn_pw2_f32: B::Buffer,
    cn_out_bf16: B::Buffer,
    zero_bf16: B::Buffer,
    conv_col_bf16: B::Buffer,
    conv_out_bf16: B::Buffer,
    wav_out: B::Buffer,
}

impl<B: Backend> Code2WavScratch<B> {
    fn new(dev: &B, cfg: &Code2WavConfig, max_frames: usize) -> Result<Self> {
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

/// GPU-accelerated 12 Hz -> 24 kHz causal streaming `Code2Wav` neural vocoder.
pub struct Code2WavDecoder<B: Backend> {
    dev: Arc<B>,
    ops: Arc<Llada3Ops<B>>,
    weights: Arc<Code2WavWeights<B>>,
    scratch: Code2WavScratch<B>,
}

impl<B: Backend> fmt::Debug for Code2WavDecoder<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Code2WavDecoder")
            .field("max_frames", &self.scratch.max_frames)
            .field("total_upsample", &self.weights.cfg.total_upsample())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Code2WavDecoder<B> {
    /// Creates a new streaming Code2Wav decoder supporting up to `max_step_frames` per call.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(
        dev: Arc<B>,
        ops: Arc<Llada3Ops<B>>,
        weights: impl Into<Arc<Code2WavWeights<B>>>,
        max_step_frames: usize,
    ) -> Result<Self> {
        let weights = weights.into();
        let max_f = max_step_frames.max(1);
        let scratch = Code2WavScratch::new(dev.as_ref(), &weights.cfg, max_f)?;
        Ok(Self {
            dev,
            ops,
            weights,
            scratch,
        })
    }

    /// Returns the Code2Wav configuration.
    #[must_use]
    pub fn config(&self) -> &Code2WavConfig {
        &self.weights.cfg
    }

    /// Returns the underlying Code2Wav weights.
    #[must_use]
    pub fn weights(&self) -> &Code2WavWeights<B> {
        &self.weights
    }

    /// Allocates a fresh streaming state bound to this decoder.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn create_state(&self) -> Result<Code2WavStreamState<B>> {
        Code2WavStreamState::new(self.dev.as_ref(), &self.weights, self.scratch.max_frames)
    }

    /// Decodes `num_frames` acoustic frames (`codes` of length `num_frames * num_quantizers`)
    /// causally into `num_frames * total_upsample` FP32 PCM samples clamped to `[-1.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on shape mismatch or propagates GPU errors.
    pub fn decode_step(
        &mut self,
        codes: &[u32],
        num_frames: usize,
        state: &mut Code2WavStreamState<B>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.weights.cfg;
        if num_frames == 0 || num_frames > self.scratch.max_frames {
            return Err(Llada3Error::invalid_arg(
                "num_frames",
                format!("must be in 1..={}", self.scratch.max_frames),
            ));
        }
        let expected_codes = num_frames * cfg.num_quantizers;
        if codes.len() != expected_codes {
            return Err(Llada3Error::invalid_arg(
                "codes",
                format!("expected {expected_codes} codes, got {}", codes.len()),
            ));
        }

        // 1. Host SplitRVQ decode -> upload [codebook_dim, T] FP32
        let rvq = self
            .weights
            .quantizer
            .decode_frames(codes, num_frames, cfg.num_quantizers);
        let mut rvq_bytes = Vec::with_capacity(rvq.len() * 4);
        for v in rvq {
            rvq_bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.scratch.rvq_in.write_slice(&rvq_bytes)?;

        // Prepare sliding-window slot tables for Pre-Transformer (`sw = cfg.sliding_window`)
        let sw = cfg.sliding_window;
        let ring = state.ring_cap;
        let mut slot_bytes = vec![0u8; num_frames * sw * 4];
        let mut len_bytes = Vec::with_capacity(num_frames * 4);
        for qi in 0..num_frames {
            let pos = state.frame_index + qi;
            let win_start = pos.saturating_sub(sw - 1);
            let win_len = pos - win_start + 1;
            len_bytes.extend_from_slice(&(win_len as u32).to_le_bytes());
            for (j, k_pos) in (win_start..=pos).enumerate() {
                let slot = (k_pos % ring) as u32;
                let off = (qi * sw + j) * 4;
                slot_bytes[off..off + 4].copy_from_slice(&slot.to_le_bytes());
            }
        }
        self.scratch.slot_tables.write_slice(&slot_bytes)?;
        self.scratch.seq_lens.write_slice(&len_bytes)?;

        // 2. Single GPU CommandList: pre_conv -> 8L Pre-Transformer -> Upsample+ConvNeXt -> BigVGAN
        let mut batch = self.dev.begin_batch()?;
        let mut conv_idx = 0usize;

        // 2a. pre_conv: rvq_in [codebook_dim, T] -> ct_a [latent_dim, T]
        Self::encode_causal_conv1d(
            &self.ops,
            &self.scratch,
            &self.weights.pre_conv,
            self.scratch
                .rvq_in
                .slice(0, cfg.codebook_dim * num_frames * 4)?,
            self.scratch
                .ct_a
                .slice(0, cfg.latent_dim * num_frames * 4)?,
            &mut state.conv_caches[conv_idx],
            num_frames,
            state.frame_index > 0,
            &mut batch,
        )?;
        conv_idx += 1;

        // Transpose ct_a [latent_dim, T] -> pt_btd [T, latent_dim]
        self.ops.audio.elem_act_f32(
            &mut batch,
            self.ops.dummy_view(),
            self.scratch
                .pt_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            AudioInferElemActParams {
                count: (num_frames * cfg.latent_dim) as u32,
                mode: 4,
                alpha: 0.0,
                pad: 0,
            },
        )?;
        batch.barrier()?;
        self.ops.audio.bct_add_to_btd_f32(
            &mut batch,
            self.scratch
                .ct_a
                .slice(0, cfg.latent_dim * num_frames * 4)?,
            self.scratch
                .pt_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            AudioInferBtdBctParams {
                batch: 1,
                seq_len: num_frames as u32,
                channels: cfg.latent_dim as u32,
                pad: 0,
            },
        )?;
        batch.barrier()?;

        // 2b. 8-layer Sliding-Window Pre-Transformer
        Self::encode_pre_transformer(
            &self.ops,
            &self.weights,
            &self.scratch,
            state,
            num_frames,
            &mut batch,
        )?;

        // Convert pt_out_btd [T, latent_dim] -> ct_a [latent_dim, T]
        self.ops.f32_to_bf16(
            &mut batch,
            self.scratch
                .pt_out_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            self.scratch
                .pt_out_bf16
                .slice(0, num_frames * cfg.latent_dim * 2)?,
            num_frames * cfg.latent_dim,
        )?;
        batch.barrier()?;
        self.ops.audio.btd_act_to_f32_bct(
            &mut batch,
            self.scratch
                .pt_out_bf16
                .slice(0, num_frames * cfg.latent_dim * 2)?,
            self.scratch
                .pt_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            self.scratch
                .ct_a
                .slice(0, cfg.latent_dim * num_frames * 4)?,
            AudioInferBtdBctParams {
                batch: 1,
                seq_len: num_frames as u32,
                channels: cfg.latent_dim as u32,
                pad: 0,
            },
        )?;
        batch.barrier()?;

        // 2c. Upsample stages: 2x (CausalTransConv1d + ConvNeXtBlock)
        let mut cur_t = num_frames;
        let has_prev = state.frame_index > 0;
        for (tc, cn) in &self.weights.upsample {
            let next_t = cur_t * tc.stride;
            let bias_v = tc
                .bias
                .as_ref()
                .map_or_else(|| self.ops.dummy_view(), DeviceBuffer::view);
            self.ops.audio.causal_transconv1d_step_f32(
                &mut batch,
                self.scratch.ct_a.slice(0, tc.c_in * cur_t * 4)?,
                tc.weight.view(),
                bias_v,
                self.ops.dummy_view(),
                self.scratch.ct_b.slice(0, tc.c_out * next_t * 4)?,
                self.ops.dummy_view(),
                AudioInferCausalTransConv1dParams {
                    c_in: tc.c_in as u32,
                    c_out: tc.c_out as u32,
                    t_in: cur_t as u32,
                    kernel_size: tc.kernel_size as u32,
                    stride: tc.stride as u32,
                    right_pad: tc.right_pad() as u32,
                    has_bias: u32::from(tc.bias.is_some()),
                    pad0: 0,
                },
            )?;
            batch.barrier()?;

            // ConvNeXt residual: inp = ct_b; dwconv -> ct_a -> BTD -> LN -> pw1 -> GELU -> pw2 ->
            // gamma * x + inp -> ct_a
            Self::encode_causal_conv1d(
                &self.ops,
                &self.scratch,
                &cn.dwconv,
                self.scratch.ct_b.slice(0, cfg.latent_dim * next_t * 4)?,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                &mut state.conv_caches[conv_idx],
                next_t,
                has_prev,
                &mut batch,
            )?;
            conv_idx += 1;

            // Transpose dwconv out ct_a [C, T] -> cn_btd [T, C]
            self.ops.audio.elem_act_f32(
                &mut batch,
                self.ops.dummy_view(),
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferElemActParams {
                    count: (next_t * cfg.latent_dim) as u32,
                    mode: 4,
                    alpha: 0.0,
                    pad: 0,
                },
            )?;
            batch.barrier()?;
            self.ops.audio.bct_add_to_btd_f32(
                &mut batch,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferBtdBctParams {
                    batch: 1,
                    seq_len: next_t as u32,
                    channels: cfg.latent_dim as u32,
                    pad: 0,
                },
            )?;
            batch.barrier()?;

            // LayerNorm -> pwconv1 -> GELU -> pwconv2
            self.ops.layernorm_f32(
                &mut batch,
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                cn.norm_w.view(),
                cn.norm_b.view(),
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                next_t,
                cfg.latent_dim,
                1e-6,
            )?;
            batch.barrier()?;
            self.ops.linear_f32(
                &mut batch,
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                cn.pwconv1_w.view(),
                Some(cn.pwconv1_b.view()),
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                next_t,
                cfg.latent_dim,
                4 * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.f32_to_bf16(
                &mut batch,
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                self.scratch
                    .cn_pw1_bf16
                    .slice(0, next_t * 4 * cfg.latent_dim * 2)?,
                next_t * 4 * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.audio.add_bias_act(
                &mut batch,
                self.scratch
                    .cn_pw1_bf16
                    .slice(0, next_t * 4 * cfg.latent_dim * 2)?,
                self.scratch.zero_bf16.view(),
                self.ops.dummy_view(),
                AudioInferBiasActParams {
                    m: next_t as u32,
                    n: (4 * cfg.latent_dim) as u32,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
            self.ops.bf16_to_f32(
                &mut batch,
                self.scratch
                    .cn_pw1_bf16
                    .slice(0, next_t * 4 * cfg.latent_dim * 2)?,
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                next_t * 4 * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.linear_f32(
                &mut batch,
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                cn.pwconv2_w.view(),
                Some(cn.pwconv2_b.view()),
                self.scratch
                    .cn_pw2_f32
                    .slice(0, next_t * cfg.latent_dim * 4)?,
                next_t,
                4 * cfg.latent_dim,
                cfg.latent_dim,
            )?;
            batch.barrier()?;

            // gamma * pwconv2_out + 0 -> transpose back to ct_a + residual ct_b
            self.ops.audio.elem_act_f32(
                &mut batch,
                self.ops.dummy_view(),
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferElemActParams {
                    count: (next_t * cfg.latent_dim) as u32,
                    mode: 4,
                    alpha: 0.0,
                    pad: 0,
                },
            )?;
            batch.barrier()?;
            self.ops.audio.adaln_zero_f32(
                &mut batch,
                self.scratch
                    .cn_pw2_f32
                    .slice(0, next_t * cfg.latent_dim * 4)?,
                cn.gamma.view(),
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferAdaLnZeroParams {
                    rows: next_t as u32,
                    dim: cfg.latent_dim as u32,
                    eps: 1e-6,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
            self.ops.f32_to_bf16(
                &mut batch,
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                self.scratch
                    .cn_out_bf16
                    .slice(0, next_t * cfg.latent_dim * 2)?,
                next_t * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.audio.btd_act_to_f32_bct(
                &mut batch,
                self.scratch
                    .cn_out_bf16
                    .slice(0, next_t * cfg.latent_dim * 2)?,
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                AudioInferBtdBctParams {
                    batch: 1,
                    seq_len: next_t as u32,
                    channels: cfg.latent_dim as u32,
                    pad: 0,
                },
            )?;
            batch.barrier()?;
            self.ops.audio.add_ct_f32(
                &mut batch,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                self.scratch.ct_b.slice(0, cfg.latent_dim * next_t * 4)?,
                AudioInferAddCtParams {
                    channels: cfg.latent_dim as u32,
                    dst_t: next_t as u32,
                    src_t: next_t as u32,
                    copy_t: next_t as u32,
                },
            )?;
            batch.barrier()?;
            cur_t = next_t;
        }

        // 2d. BigVGAN init_conv: ct_a [latent_dim, cur_t] -> ct_b [decoder_dim, cur_t]
        Self::encode_causal_conv1d(
            &self.ops,
            &self.scratch,
            &self.weights.init_conv,
            self.scratch.ct_a.slice(0, cfg.latent_dim * cur_t * 4)?,
            self.scratch.ct_b.slice(0, cfg.decoder_dim * cur_t * 4)?,
            &mut state.conv_caches[conv_idx],
            cur_t,
            has_prev,
            &mut batch,
        )?;
        conv_idx += 1;

        // Current active tensor is in `ct_b` (`cur_c = decoder_dim, cur_t`).
        // 2e. 4 BigVGAN blocks
        for (blk_idx, blk) in self.weights.decoder_blocks.iter().enumerate() {
            let in_c = blk.transconv.c_in;
            let out_c = blk.transconv.c_out;
            // SnakeBeta: ct_b -> ct_a
            self.ops.audio.snake_beta_f32(
                &mut batch,
                self.scratch.ct_b.slice(0, in_c * cur_t * 4)?,
                blk.snake.alpha.view(),
                blk.snake.beta.view(),
                self.scratch.ct_a.slice(0, in_c * cur_t * 4)?,
                AudioInferSnakeBetaParams {
                    channels: in_c as u32,
                    seq_len: cur_t as u32,
                    log_scale: 1,
                    pad0: 0,
                },
            )?;
            batch.barrier()?;

            // CausalTransConv1d with double-buffered overlap-add: ct_a -> ct_b
            // Uses Metal 4 NAX / CUDA Tensor Core GEMM + col2im when `weight_bf16` is present.
            let next_t = cur_t * blk.transconv.stride;
            let bias_v = blk
                .transconv
                .bias
                .as_ref()
                .map_or_else(|| self.ops.dummy_view(), DeviceBuffer::view);
            {
                let (ov_in, ov_out) = state.transconv_overlaps[blk_idx].views();
                let tc_params = AudioInferCausalTransConv1dParams {
                    c_in: in_c as u32,
                    c_out: out_c as u32,
                    t_in: cur_t as u32,
                    kernel_size: blk.transconv.kernel_size as u32,
                    stride: blk.transconv.stride as u32,
                    right_pad: blk.transconv.right_pad() as u32,
                    has_bias: u32::from(blk.transconv.bias.is_some()),
                    pad0: 0,
                };
                if let Some(ref w_bf16) = blk.transconv.weight_bf16
                    && cur_t >= 4
                {
                    let x_bf16_bytes = cur_t * in_c * 2;
                    let z_cols = blk.transconv.kernel_size * out_c;
                    let z_bytes = cur_t * z_cols * 2;
                    self.ops.audio.conv1d_im2col_f32_to_act(
                        &mut batch,
                        self.scratch.ct_a.slice(0, in_c * cur_t * 4)?,
                        self.ops.dummy_view(),
                        self.scratch.conv_col_bf16.slice(0, x_bf16_bytes)?,
                        AudioInferConv1dIm2ColParams {
                            c_in: in_c as u32,
                            seq_len: cur_t as u32,
                            t_start: 0,
                            t_count: cur_t as u32,
                            cache_len: 0,
                            kernel_size: 1,
                            dilation: 1,
                            right_pad: 0,
                        },
                    )?;
                    batch.barrier()?;
                    self.ops.linear_bf16(
                        &mut batch,
                        self.scratch.conv_col_bf16.slice(0, x_bf16_bytes)?,
                        w_bf16.view(),
                        self.scratch.conv_out_bf16.slice(0, z_bytes)?,
                        cur_t,
                        in_c,
                        z_cols,
                    )?;
                    batch.barrier()?;
                    self.ops.audio.transconv1d_col2im(
                        &mut batch,
                        self.scratch.conv_out_bf16.slice(0, z_bytes)?,
                        bias_v,
                        ov_in,
                        self.scratch.ct_b.slice(0, out_c * next_t * 4)?,
                        ov_out,
                        tc_params,
                    )?;
                } else {
                    self.ops.audio.causal_transconv1d_step_f32(
                        &mut batch,
                        self.scratch.ct_a.slice(0, in_c * cur_t * 4)?,
                        blk.transconv.weight.view(),
                        bias_v,
                        ov_in,
                        self.scratch.ct_b.slice(0, out_c * next_t * 4)?,
                        ov_out,
                        tc_params,
                    )?;
                }
            }
            batch.barrier()?;
            cur_t = next_t;

            // 3 dilated residual units (input/output in `ct_b`)
            for ru in &blk.res_units {
                // Save residual in `ct_res`? No, SnakeBeta reads ct_b -> ct_a, conv1 ct_a ->
                // ct_res, act2 ct_res -> ct_a, conv2 ct_a -> ct_res, ct_b += ct_res! ZERO extra
                // residual copy!
                self.ops.audio.snake_beta_f32(
                    &mut batch,
                    self.scratch.ct_b.slice(0, out_c * cur_t * 4)?,
                    ru.act1.alpha.view(),
                    ru.act1.beta.view(),
                    self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                    AudioInferSnakeBetaParams {
                        channels: out_c as u32,
                        seq_len: cur_t as u32,
                        log_scale: 1,
                        pad0: 0,
                    },
                )?;
                batch.barrier()?;
                Self::encode_causal_conv1d(
                    &self.ops,
                    &self.scratch,
                    &ru.conv1,
                    self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                    self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                    &mut state.conv_caches[conv_idx],
                    cur_t,
                    has_prev,
                    &mut batch,
                )?;
                conv_idx += 1;
                self.ops.audio.snake_beta_f32(
                    &mut batch,
                    self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                    ru.act2.alpha.view(),
                    ru.act2.beta.view(),
                    self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                    AudioInferSnakeBetaParams {
                        channels: out_c as u32,
                        seq_len: cur_t as u32,
                        log_scale: 1,
                        pad0: 0,
                    },
                )?;
                batch.barrier()?;
                // conv2 has k=1 (use Metal 4 NAX / CUDA Tensor Core GEMM when weight_bf16 present)
                let c2_bias = ru
                    .conv2
                    .bias
                    .as_ref()
                    .map_or_else(|| self.ops.dummy_view(), DeviceBuffer::view);
                if let Some(ref w_bf16) = ru.conv2.weight_bf16
                    && cur_t >= 4
                {
                    let col_bytes = cur_t * out_c * 2;
                    let out_bytes = cur_t * out_c * 2;
                    self.ops.audio.conv1d_im2col_f32_to_act(
                        &mut batch,
                        self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                        self.ops.dummy_view(),
                        self.scratch.conv_col_bf16.slice(0, col_bytes)?,
                        AudioInferConv1dIm2ColParams {
                            c_in: out_c as u32,
                            seq_len: cur_t as u32,
                            t_start: 0,
                            t_count: cur_t as u32,
                            cache_len: 0,
                            kernel_size: 1,
                            dilation: 1,
                            right_pad: 0,
                        },
                    )?;
                    batch.barrier()?;
                    self.ops.linear_bf16(
                        &mut batch,
                        self.scratch.conv_col_bf16.slice(0, col_bytes)?,
                        w_bf16.view(),
                        self.scratch.conv_out_bf16.slice(0, out_bytes)?,
                        cur_t,
                        out_c,
                        out_c,
                    )?;
                    batch.barrier()?;
                    self.ops.audio.gemm_out_to_ct_f32(
                        &mut batch,
                        self.scratch.conv_out_bf16.slice(0, out_bytes)?,
                        c2_bias,
                        self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                        AudioInferGemmOutToCtParams {
                            c_out: out_c as u32,
                            seq_len: cur_t as u32,
                            t_start: 0,
                            t_count: cur_t as u32,
                            has_bias: u32::from(ru.conv2.bias.is_some()),
                            pad: 0,
                        },
                    )?;
                } else {
                    self.ops.audio.causal_conv1d_step_f32(
                        &mut batch,
                        self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                        self.ops.dummy_view(),
                        ru.conv2.weight.view(),
                        c2_bias,
                        self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                        AudioInferCausalConv1dParams {
                            c_in: out_c as u32,
                            c_out: out_c as u32,
                            seq_len: cur_t as u32,
                            kernel_size: 1,
                            dilation: 1,
                            groups: 1,
                            cache_len: 0,
                            right_pad: 0,
                            has_bias: u32::from(ru.conv2.bias.is_some()),
                        },
                    )?;
                }
                batch.barrier()?;
                self.ops.audio.add_ct_f32(
                    &mut batch,
                    self.scratch.ct_b.slice(0, out_c * cur_t * 4)?,
                    self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                    AudioInferAddCtParams {
                        channels: out_c as u32,
                        dst_t: cur_t as u32,
                        src_t: cur_t as u32,
                        copy_t: cur_t as u32,
                    },
                )?;
                batch.barrier()?;
            }
        }

        // 2f. Final SnakeBeta + final_conv -> wav_out [cur_t]
        let final_c = self.weights.final_snake.channels;
        self.ops.audio.snake_beta_f32(
            &mut batch,
            self.scratch.ct_b.slice(0, final_c * cur_t * 4)?,
            self.weights.final_snake.alpha.view(),
            self.weights.final_snake.beta.view(),
            self.scratch.ct_a.slice(0, final_c * cur_t * 4)?,
            AudioInferSnakeBetaParams {
                channels: final_c as u32,
                seq_len: cur_t as u32,
                log_scale: 1,
                pad0: 0,
            },
        )?;
        batch.barrier()?;
        Self::encode_causal_conv1d(
            &self.ops,
            &self.scratch,
            &self.weights.final_conv,
            self.scratch.ct_a.slice(0, final_c * cur_t * 4)?,
            self.scratch.wav_out.slice(0, cur_t * 4)?,
            &mut state.conv_caches[conv_idx],
            cur_t,
            has_prev,
            &mut batch,
        )?;
        batch.commit_and_wait()?;

        // Commit double-buffered state flips atomically ONLY after GPU execution succeeds.
        for c in &mut state.conv_caches {
            if c.elems > 0 {
                c.swap();
            }
        }
        for o in &mut state.transconv_overlaps {
            if o.elems > 0 {
                o.swap();
            }
        }
        state.frame_index += num_frames;

        // Read back waveform & clamp to [-1.0, 1.0]
        let mut raw = vec![0u8; cur_t * 4];
        self.dev
            .read_device_bytes_at(&self.scratch.wav_out, 0, &mut raw)?;
        let wav = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b).clamp(-1.0, 1.0))
            .collect();
        Ok(wav)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_causal_conv1d(
        ops: &Llada3Ops<B>,
        scratch: &Code2WavScratch<B>,
        conv: &CausalConv1dWeights<B>,
        x_view: B::View<'_>,
        y_view: B::View<'_>,
        cache_slot: &mut DoubleBuf<B>,
        seq_len: usize,
        has_prev: bool,
        batch: &mut B::Batch,
    ) -> Result<()> {
        let pad = conv.pad_len();
        let bias_v = conv
            .bias
            .as_ref()
            .map_or_else(|| ops.dummy_view(), DeviceBuffer::view);
        {
            let (prev_cache, next_cache) = cache_slot.views();
            let cache_v = if pad > 0 {
                B::reborrow(prev_cache)
            } else {
                ops.dummy_view()
            };
            if let Some(ref w_bf16) = conv.weight_bf16
                && conv.groups == 1
                && seq_len >= 4
            {
                let k_eff = conv.c_in * conv.kernel_size;
                let col_bytes = seq_len * k_eff * 2;
                let out_bytes = seq_len * conv.c_out * 2;
                ops.audio.conv1d_im2col_f32_to_act(
                    batch,
                    B::reborrow(x_view),
                    cache_v,
                    scratch.conv_col_bf16.slice(0, col_bytes)?,
                    AudioInferConv1dIm2ColParams {
                        c_in: conv.c_in as u32,
                        seq_len: seq_len as u32,
                        t_start: 0,
                        t_count: seq_len as u32,
                        cache_len: pad as u32,
                        kernel_size: conv.kernel_size as u32,
                        dilation: conv.dilation as u32,
                        right_pad: 0,
                    },
                )?;
                batch.barrier()?;
                ops.linear_bf16(
                    batch,
                    scratch.conv_col_bf16.slice(0, col_bytes)?,
                    w_bf16.view(),
                    scratch.conv_out_bf16.slice(0, out_bytes)?,
                    seq_len,
                    k_eff,
                    conv.c_out,
                )?;
                batch.barrier()?;
                ops.audio.gemm_out_to_ct_f32(
                    batch,
                    scratch.conv_out_bf16.slice(0, out_bytes)?,
                    bias_v,
                    y_view,
                    AudioInferGemmOutToCtParams {
                        c_out: conv.c_out as u32,
                        seq_len: seq_len as u32,
                        t_start: 0,
                        t_count: seq_len as u32,
                        has_bias: u32::from(conv.bias.is_some()),
                        pad: 0,
                    },
                )?;
            } else {
                ops.audio.causal_conv1d_step_f32(
                    batch,
                    B::reborrow(x_view),
                    cache_v,
                    conv.weight.view(),
                    bias_v,
                    y_view,
                    AudioInferCausalConv1dParams {
                        c_in: conv.c_in as u32,
                        c_out: conv.c_out as u32,
                        seq_len: seq_len as u32,
                        kernel_size: conv.kernel_size as u32,
                        dilation: conv.dilation as u32,
                        groups: conv.groups as u32,
                        cache_len: pad as u32,
                        right_pad: 0,
                        has_bias: u32::from(conv.bias.is_some()),
                    },
                )?;
            }
            if pad > 0 {
                ops.audio.extract_conv_cache_f32(
                    batch,
                    x_view,
                    prev_cache,
                    next_cache,
                    AudioInferCacheExtractParams {
                        c_in: conv.c_in as u32,
                        seq_len: seq_len as u32,
                        commit_len: seq_len as u32,
                        cache_len: pad as u32,
                        has_prev: u32::from(has_prev),
                        pad: 0,
                    },
                )?;
            }
        }
        batch.barrier()?;
        Ok(())
    }

    fn encode_pre_transformer(
        ops: &Llada3Ops<B>,
        w: &Code2WavWeights<B>,
        s: &Code2WavScratch<B>,
        state: &Code2WavStreamState<B>,
        num_frames: usize,
        batch: &mut B::Batch,
    ) -> Result<()> {
        let cfg = &w.cfg;
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_w = q_w + 2 * kv_w;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let ring = state.ring_cap;

        ops.linear_f32(
            batch,
            s.pt_btd.slice(0, num_frames * cfg.latent_dim * 4)?,
            w.pt_in_w.view(),
            Some(w.pt_in_b.view()),
            s.pt_h.slice(0, num_frames * h * 4)?,
            num_frames,
            cfg.latent_dim,
            h,
        )?;
        batch.barrier()?;

        for (layer_idx, layer) in w.pt_layers.iter().enumerate() {
            ops.rmsnorm_f32(
                batch,
                s.pt_h.slice(0, num_frames * h * 4)?,
                layer.input_norm.view(),
                s.pt_norm.slice(0, num_frames * h * 4)?,
                num_frames,
                h,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_f32(
                batch,
                s.pt_norm.slice(0, num_frames * h * 4)?,
                layer.qkv_w.view(),
                None,
                s.pt_qkv.slice(0, num_frames * qkv_w * 4)?,
                num_frames,
                h,
                qkv_w,
            )?;
            batch.barrier()?;

            // Cast Q/K/V slices to BF16, apply half-split RoPE, write circular KV slots
            for t in 0..num_frames {
                let row_b = t * qkv_w * 4;
                ops.f32_to_bf16(
                    batch,
                    s.pt_qkv.slice(row_b, q_w * 4)?,
                    s.pt_q_bf16.slice(t * q_w * 2, q_w * 2)?,
                    q_w,
                )?;
                ops.f32_to_bf16(
                    batch,
                    s.pt_qkv.slice(row_b + q_w * 4, kv_w * 4)?,
                    s.pt_k_bf16.slice(t * kv_w * 2, kv_w * 2)?,
                    kv_w,
                )?;
                let slot = (state.frame_index + t) % ring;
                ops.f32_to_bf16(
                    batch,
                    s.pt_qkv.slice(row_b + (q_w + kv_w) * 4, kv_w * 4)?,
                    state.sw_kv[layer_idx]
                        .v_pool
                        .slice(slot * kv_w * 2, kv_w * 2)?,
                    kv_w,
                )?;
            }
            batch.barrier()?;

            ops.mla.rope_bf16(
                batch,
                s.pt_q_bf16.slice(0, num_frames * q_w * 2)?,
                s.pt_q_rot.slice(0, num_frames * q_w * 2)?,
                num_frames,
                cfg.num_attention_heads,
                cfg.head_dim,
                state.frame_index,
                MlaRopeLayout::SplitToSplit,
                cfg.rope_theta,
            )?;
            ops.mla.rope_bf16(
                batch,
                s.pt_k_bf16.slice(0, num_frames * kv_w * 2)?,
                s.pt_v_bf16.slice(0, num_frames * kv_w * 2)?,
                num_frames,
                cfg.num_key_value_heads,
                cfg.head_dim,
                state.frame_index,
                MlaRopeLayout::SplitToSplit,
                cfg.rope_theta,
            )?;
            batch.barrier()?;

            for t in 0..num_frames {
                let slot = (state.frame_index + t) % ring;
                ops.infer.copy(
                    batch,
                    s.pt_v_bf16.slice(t * kv_w * 2, kv_w * 2)?,
                    state.sw_kv[layer_idx]
                        .k_pool
                        .slice(slot * kv_w * 2, kv_w * 2)?,
                    kv_w as u32,
                )?;
            }
            batch.barrier()?;

            ops.infer.paged_gqa_attn(
                batch,
                s.pt_q_rot.slice(0, num_frames * q_w * 2)?,
                state.sw_kv[layer_idx].k_pool.view(),
                state.sw_kv[layer_idx].v_pool.view(),
                s.slot_tables
                    .slice(0, num_frames * cfg.sliding_window * 4)?,
                s.seq_lens.slice(0, num_frames * 4)?,
                s.pt_attn_bf16.slice(0, num_frames * q_w * 2)?,
                InferPagedAttnParams {
                    m: num_frames as u32,
                    n_heads: cfg.num_attention_heads as u32,
                    n_kv: cfg.num_key_value_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    max_seq_stride: cfg.sliding_window as u32,
                    scale,
                },
            )?;
            batch.barrier()?;
            ops.bf16_to_f32(
                batch,
                s.pt_attn_bf16.slice(0, num_frames * q_w * 2)?,
                s.pt_attn_f32.slice(0, num_frames * q_w * 4)?,
                num_frames * q_w,
            )?;
            batch.barrier()?;

            ops.linear_f32(
                batch,
                s.pt_attn_f32.slice(0, num_frames * q_w * 4)?,
                layer.o_w.view(),
                None,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                num_frames,
                q_w,
                h,
            )?;
            batch.barrier()?;
            // LayerScale residual: pt_h = pt_h + attn_scale * pt_proj
            ops.audio.adaln_zero_f32(
                batch,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                layer.attn_scale.view(),
                s.pt_h.slice(0, num_frames * h * 4)?,
                s.pt_norm.slice(0, num_frames * h * 4)?,
                AudioInferAdaLnZeroParams {
                    rows: num_frames as u32,
                    dim: h as u32,
                    eps: cfg.rms_norm_eps,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
            // Copy pt_norm -> pt_h (via zero + add) or use pt_norm directly as input to post_norm
            ops.rmsnorm_f32(
                batch,
                s.pt_norm.slice(0, num_frames * h * 4)?,
                layer.post_norm.view(),
                s.pt_h.slice(0, num_frames * h * 4)?,
                num_frames,
                h,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_f32(
                batch,
                s.pt_h.slice(0, num_frames * h * 4)?,
                layer.gate_w.view(),
                None,
                s.pt_ffn_gate
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                num_frames,
                h,
                cfg.intermediate_size,
            )?;
            ops.linear_f32(
                batch,
                s.pt_h.slice(0, num_frames * h * 4)?,
                layer.up_w.view(),
                None,
                s.pt_ffn_up
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                num_frames,
                h,
                cfg.intermediate_size,
            )?;
            batch.barrier()?;
            ops.swiglu_f32(
                batch,
                s.pt_ffn_gate
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                s.pt_ffn_up
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                s.pt_ffn_mid
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                num_frames * cfg.intermediate_size,
            )?;
            batch.barrier()?;
            ops.linear_f32(
                batch,
                s.pt_ffn_mid
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                layer.down_w.view(),
                None,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                num_frames,
                cfg.intermediate_size,
                h,
            )?;
            batch.barrier()?;
            // LayerScale residual: pt_h = pt_norm + mlp_scale * pt_proj
            ops.audio.adaln_zero_f32(
                batch,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                layer.mlp_scale.view(),
                s.pt_norm.slice(0, num_frames * h * 4)?,
                s.pt_h.slice(0, num_frames * h * 4)?,
                AudioInferAdaLnZeroParams {
                    rows: num_frames as u32,
                    dim: h as u32,
                    eps: cfg.rms_norm_eps,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
        }

        ops.rmsnorm_f32(
            batch,
            s.pt_h.slice(0, num_frames * h * 4)?,
            w.pt_norm.view(),
            s.pt_norm.slice(0, num_frames * h * 4)?,
            num_frames,
            h,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.linear_f32(
            batch,
            s.pt_norm.slice(0, num_frames * h * 4)?,
            w.pt_out_w.view(),
            Some(w.pt_out_b.view()),
            s.pt_out_btd.slice(0, num_frames * cfg.latent_dim * 4)?,
            num_frames,
            h,
            cfg.latent_dim,
        )?;
        batch.barrier()?;
        Ok(())
    }
}

fn bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn load_conv1d<B: Backend, S: TensorSource>(
    dev: &B,
    st: &S,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    dilation: usize,
    groups: usize,
) -> Result<CausalConv1dWeights<B>> {
    let w_f32_bytes = read_f32_bytes_shape(
        st,
        &format!("{prefix}.weight"),
        &[c_out, c_in / groups, kernel_size],
    )?;
    let weight = dev.device_buffer_from_slice(&w_f32_bytes)?;
    let weight_bf16 = if groups == 1 && c_out >= 16 && c_in * kernel_size >= 32 {
        Some(dev.device_buffer_from_slice(&f32_bytes_to_bf16(&w_f32_bytes))?)
    } else {
        None
    };
    let bias = read_f32_bytes_shape(st, &format!("{prefix}.bias"), &[c_out])
        .ok()
        .map(|b| dev.device_buffer_from_slice(&b))
        .transpose()?;
    Ok(CausalConv1dWeights {
        c_in,
        c_out,
        kernel_size,
        dilation,
        groups,
        weight,
        weight_bf16,
        bias,
    })
}

fn load_transconv1d<B: Backend, S: TensorSource>(
    dev: &B,
    st: &S,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
) -> Result<CausalTransConv1dWeights<B>> {
    let w_f32_bytes =
        read_f32_bytes_shape(st, &format!("{prefix}.weight"), &[c_in, c_out, kernel_size])?;
    let weight = dev.device_buffer_from_slice(&w_f32_bytes)?;
    let weight_bf16 = if c_in >= 16 && c_out >= 16 {
        Some(dev.device_buffer_from_slice(&reshape_transconv_to_bf16(
            &w_f32_bytes,
            c_in,
            c_out,
            kernel_size,
        ))?)
    } else {
        None
    };
    let bias = read_f32_bytes_shape(st, &format!("{prefix}.bias"), &[c_out])
        .ok()
        .map(|b| dev.device_buffer_from_slice(&b))
        .transpose()?;
    Ok(CausalTransConv1dWeights {
        c_in,
        c_out,
        kernel_size,
        stride,
        weight,
        weight_bf16,
        bias,
    })
}

fn load_snake<B: Backend, S: TensorSource>(
    dev: &B,
    st: &S,
    prefix: &str,
    channels: usize,
) -> Result<SnakeBetaWeights<B>> {
    Ok(SnakeBetaWeights {
        channels,
        alpha: dev.device_buffer_from_slice(&read_f32_bytes_shape(
            st,
            &format!("{prefix}.alpha"),
            &[channels],
        )?)?,
        beta: dev.device_buffer_from_slice(&read_f32_bytes_shape(
            st,
            &format!("{prefix}.beta"),
            &[channels],
        )?)?,
    })
}

fn synth_conv1d<B: Backend>(
    dev: &B,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    dilation: usize,
    groups: usize,
    rng: &mut DetRng,
) -> Result<CausalConv1dWeights<B>> {
    let w_elems = c_out * (c_in / groups) * kernel_size;
    let w_f32_bytes = rng.f32(w_elems, 0.03);
    let weight_bf16 = if groups == 1 && c_out >= 16 && c_in * kernel_size >= 32 {
        Some(dev.device_buffer_from_slice(&f32_bytes_to_bf16(&w_f32_bytes))?)
    } else {
        None
    };
    Ok(CausalConv1dWeights {
        c_in,
        c_out,
        kernel_size,
        dilation,
        groups,
        weight: dev.device_buffer_from_slice(&w_f32_bytes)?,
        weight_bf16,
        bias: Some(dev.device_buffer_from_slice(&rng.f32(c_out, 0.005))?),
    })
}

fn f32_bytes_to_bf16(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    for &b in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(b);
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn synth_transconv1d<B: Backend>(
    dev: &B,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    rng: &mut DetRng,
) -> Result<CausalTransConv1dWeights<B>> {
    let w_elems = c_in * c_out * kernel_size;
    let w_f32_bytes = rng.f32(w_elems, 0.03);
    let weight_bf16 = if c_in >= 16 && c_out >= 16 {
        Some(dev.device_buffer_from_slice(&reshape_transconv_to_bf16(
            &w_f32_bytes,
            c_in,
            c_out,
            kernel_size,
        ))?)
    } else {
        None
    };
    Ok(CausalTransConv1dWeights {
        c_in,
        c_out,
        kernel_size,
        stride,
        weight: dev.device_buffer_from_slice(&w_f32_bytes)?,
        weight_bf16,
        bias: Some(dev.device_buffer_from_slice(&rng.f32(c_out, 0.005))?),
    })
}

/// Reshapes transposed conv weight `[c_in, c_out, k]` FP32 into `[k * c_out, c_in]` BF16 for
/// Tensor Core / NAX GEMM (`Z[t_in, k * c_out] = X[t_in, c_in] @ W_mat^T`).
fn reshape_transconv_to_bf16(
    raw_f32: &[u8],
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
) -> Vec<u8> {
    let src = bytes_to_f32(raw_f32);
    let mut out = vec![0u8; kernel_size * c_out * c_in * 2];
    for k in 0..kernel_size {
        for oc in 0..c_out {
            let dst_row = (k * c_out + oc) * c_in;
            for ic in 0..c_in {
                let v = src[(ic * c_out + oc) * kernel_size + k];
                let off = (dst_row + ic) * 2;
                out[off..off + 2].copy_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
    }
    out
}

fn synth_snake<B: Backend>(
    dev: &B,
    channels: usize,
    rng: &mut DetRng,
) -> Result<SnakeBetaWeights<B>> {
    Ok(SnakeBetaWeights {
        channels,
        alpha: dev.device_buffer_from_slice(&rng.f32(channels, 0.2))?,
        beta: dev.device_buffer_from_slice(&rng.f32(channels, 0.2))?,
    })
}
