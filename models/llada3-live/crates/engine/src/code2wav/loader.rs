//! Checkpoint loading and synthetic weight generation for [`Code2WavWeights`].

use std::path::Path;

use half::bf16;
use safetensors::SafeTensors;
use tensa_core::{Backend, SafetensorsRepo};

use super::weights::{
    BigVganBlockWeights, BigVganResUnitWeights, CausalConv1dWeights, CausalTransConv1dWeights,
    Code2WavWeights, ConvNeXtWeights, PreTransformerLayerWeights, SnakeBetaWeights,
    SplitRvqHostWeights,
};
use crate::{
    config::{Code2WavConfig, Llada3TalkerRootConfig},
    error::{Llada3Error, Result},
    weights::{DetRng, TensorSource, read_f32_bytes, read_f32_bytes_shape},
};

impl<B: Backend> Code2WavWeights<B> {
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
