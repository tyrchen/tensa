//! Shared GPU context, deterministic weight buffer, and synthetic mini-model builders
//! (`LoopedQwen35Model`, `TextEncoder`, `DitModel`, `SpecDecoder`) for macOS Metal & CUDA tests.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::too_many_arguments
)]

use std::sync::Arc;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use std::sync::OnceLock;

use half::{bf16, f16};
use tensa_ace_music::{
    core::{LoopDepth, WeightPrecision},
    decoder::{Bottleneck1dWeights, DecoderBlockSpec, DecoderBlockWeights, SpecDecoder},
    dit::{
        AudioRefinerWeights, DitFullAttnLayer, DitGdnLayer, DitLayer, DitModel, DitProjections,
        DitTowerConfig, TextAttnWeights, TextEncoder, TextEncoderConfig, TextEncoderLayer,
        TextGdnWeights, TextLayerMixer,
    },
    lm::{
        FullAttnLayerWeights, GdnLayerWeights, LoopBoundaryWeights, LoopedQwen35Config,
        LoopedQwen35Model, PhysicalLayerWeights,
    },
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, quantize_bf16_to_int4_g32,
        quantize_bf16_to_int8_g32,
    },
};

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub fn shared_ctx() -> Arc<MetalContext> {
    static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
    Arc::clone(CTX.get_or_init(|| Arc::new(MetalContext::new().expect("MetalContext"))))
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub fn ctx_default() -> &'static MetalContext {
    static CTX: OnceLock<MetalContext> = OnceLock::new();
    CTX.get_or_init(|| MetalContext::new().expect("MetalContext::new"))
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub fn ctx_metal3() -> &'static MetalContext {
    static CTX_M3: OnceLock<MetalContext> = OnceLock::new();
    CTX_M3.get_or_init(|| MetalContext::new_metal3().expect("MetalContext::new_metal3"))
}

#[cfg(feature = "cuda")]
pub fn try_cuda_ctx() -> Option<Arc<MetalContext>> {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Arc::new(c),
        Err(tensa_core::BackendError::NoDevice) => return None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    };
    Some(Arc::new(
        MetalContext::from_shared(cuda).expect("ace-music MetalContext::from_shared"),
    ))
}

pub fn f32_buf(ctx: &MetalContext, n: usize, val: f32) -> MetalBuffer {
    ctx.buffer_from_slice(&vec![val; n]).expect("f32 buf")
}

pub fn f16_buf(ctx: &MetalContext, n: usize, salt: usize, scale: f32) -> MetalBuffer {
    let v: Vec<f16> = (0..n)
        .map(|i| f16::from_f32((((i * 5 + salt * 7) % 13) as f32 - 6.0) * scale))
        .collect();
    ctx.buffer_from_slice(&v).expect("f16 buf")
}

fn det_bf16_buf_with(
    ctx: &MetalContext,
    len: usize,
    salt: usize,
    scale: f32,
    mul: usize,
    modulus: usize,
    center: f32,
) -> MetalBuffer {
    let vals: Vec<bf16> = (0..len)
        .map(|i| bf16::from_f32((((i * mul + salt * 7) % modulus) as f32 - center) * scale))
        .collect();
    ctx.buffer_from_slice(&vals).expect("bf16 buf")
}

pub fn det_bf16_buf(ctx: &MetalContext, len: usize, salt: usize, scale: f32) -> MetalBuffer {
    det_bf16_buf_with(ctx, len, salt, scale, 11, 23, 11.0)
}

fn det_bf16_buf_lm(ctx: &MetalContext, len: usize, salt: usize, scale: f32) -> MetalBuffer {
    det_bf16_buf_with(ctx, len, salt, scale, 13, 29, 14.0)
}

pub fn det_linear(
    ctx: &MetalContext,
    out_f: usize,
    in_f: usize,
    salt: usize,
    precision: WeightPrecision,
) -> LinearWeight {
    let vals: Vec<bf16> = (0..out_f * in_f)
        .map(|i| bf16::from_f32((((i * 7 + salt * 5) % 19) as f32 - 9.0) * 0.02))
        .collect();
    match precision {
        WeightPrecision::Int8 if in_f.is_multiple_of(32) => {
            quantize_bf16_to_int8_g32(ctx, &vals, out_f, in_f, None).expect("q8")
        }
        WeightPrecision::Int4 if in_f.is_multiple_of(32) => {
            quantize_bf16_to_int4_g32(ctx, &vals, out_f, in_f, None).expect("q4")
        }
        _ => LinearWeight::Bf16 {
            weight: ctx.buffer_from_slice(&vals).expect("w"),
            bias: None,
            in_features: in_f,
            out_features: out_f,
        },
    }
}

pub fn det_linear_bf16(ctx: &MetalContext, out_f: usize, in_f: usize, salt: usize) -> LinearWeight {
    det_linear(ctx, out_f, in_f, salt, WeightPrecision::Bf16)
}

pub fn mini_lm_cfg(depth: LoopDepth, max_seq_len: usize) -> LoopedQwen35Config {
    LoopedQwen35Config {
        hidden_size: 32,
        intermediate_size: 64,
        num_physical_layers: 6,
        core_start: 2,
        core_end: 4,
        full_attention_interval: 2,
        num_q_heads: 2,
        num_kv_heads: 1,
        head_dim: 32,
        rotary_dim: 16,
        rope_theta: 10_000_000.0,
        gdn_num_k_heads: 1,
        gdn_num_v_heads: 1,
        gdn_head_k_dim: 32,
        gdn_head_v_dim: 32,
        gdn_conv_kernel: 4,
        vocab_size: 64,
        rms_norm_eps: 1e-6,
        max_seq_len,
        loop_depth: depth,
    }
}

pub fn mini_lm_cfg_4layer(depth: LoopDepth) -> LoopedQwen35Config {
    LoopedQwen35Config {
        num_physical_layers: 4,
        core_start: 1,
        core_end: 3,
        ..mini_lm_cfg(depth, 48)
    }
}

pub fn build_mini_lm(
    ctx: Arc<MetalContext>,
    cfg: LoopedQwen35Config,
    precision: WeightPrecision,
    ortho_eps: Option<f32>,
) -> LoopedQwen35Model {
    let conv_dim = cfg.gdn_conv_dim();
    let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
    let q_tot = cfg.num_q_heads * cfg.head_dim;
    let kv_tot = cfg.num_kv_heads * cfg.head_dim;

    let mut layers = Vec::with_capacity(cfg.num_physical_layers);
    for i in 0..cfg.num_physical_layers {
        if cfg.is_full_attention(i) {
            layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                input_layernorm: det_bf16_buf_lm(&ctx, cfg.hidden_size, i + 1, 0.01),
                q_proj: det_linear(&ctx, 2 * q_tot, cfg.hidden_size, i + 2, precision),
                k_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 3, precision),
                v_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 4, precision),
                q_norm: det_bf16_buf_lm(&ctx, cfg.head_dim, i + 5, 0.01),
                k_norm: det_bf16_buf_lm(&ctx, cfg.head_dim, i + 6, 0.01),
                o_proj: det_linear(&ctx, cfg.hidden_size, q_tot, i + 7, precision),
                post_layernorm: det_bf16_buf_lm(&ctx, cfg.hidden_size, i + 8, 0.01),
                mlp_gate_up: det_linear(
                    &ctx,
                    2 * cfg.intermediate_size,
                    cfg.hidden_size,
                    i + 9,
                    precision,
                ),
                mlp_down: det_linear(
                    &ctx,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    i + 10,
                    precision,
                ),
            }));
        } else {
            layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                input_layernorm: det_bf16_buf_lm(&ctx, cfg.hidden_size, i + 11, 0.01),
                in_proj_qkv: det_linear(&ctx, conv_dim, cfg.hidden_size, i + 12, precision),
                in_proj_z: det_linear(&ctx, val_dim, cfg.hidden_size, i + 13, precision),
                in_proj_b: det_linear_bf16(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 14),
                in_proj_a: det_linear_bf16(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 15),
                conv1d_weight: det_bf16_buf_lm(&ctx, conv_dim * cfg.gdn_conv_kernel, i + 16, 0.04),
                a_log_f32: f32_buf(&ctx, cfg.gdn_num_v_heads, -1.0),
                dt_bias_f32: f32_buf(&ctx, cfg.gdn_num_v_heads, 0.1),
                norm_weight: ctx
                    .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                    .expect("norm"),
                out_proj: det_linear(&ctx, cfg.hidden_size, val_dim, i + 17, precision),
                post_layernorm: det_bf16_buf_lm(&ctx, cfg.hidden_size, i + 18, 0.01),
                mlp_gate_up: det_linear(
                    &ctx,
                    2 * cfg.intermediate_size,
                    cfg.hidden_size,
                    i + 19,
                    precision,
                ),
                mlp_down: det_linear(
                    &ctx,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    i + 20,
                    precision,
                ),
            }));
        }
    }

    let loop_boundary = LoopBoundaryWeights {
        projection: det_linear_bf16(&ctx, cfg.hidden_size, cfg.hidden_size, 99),
        scale_f32: f32_buf(&ctx, cfg.hidden_size, 0.5),
        decay_f32: f32_buf(&ctx, cfg.hidden_size, 0.7),
        initial_state: det_bf16_buf_lm(&ctx, cfg.max_seq_len * cfg.hidden_size, 101, 0.01),
        ortho_eps,
    };

    LoopedQwen35Model::from_parts(
        Arc::clone(&ctx),
        cfg,
        det_bf16_buf_lm(&ctx, cfg.vocab_size * cfg.hidden_size, 103, 0.04),
        layers,
        loop_boundary,
        det_bf16_buf_lm(&ctx, cfg.hidden_size, 107, 0.01),
    )
    .expect("from_parts")
}

pub fn build_mini_text_encoder(ctx: Arc<MetalContext>, vocab_size: usize) -> TextEncoder {
    let cfg = TextEncoderConfig {
        vocab_size,
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 32,
        rope_dim: 8,
        rope_theta: 10_000.0,
        gdn_num_v_heads: 2,
        gdn_num_k_heads: 2,
        gdn_head_dim: 32,
        conv_kernel: 4,
        rms_norm_eps: 1e-6,
    };
    let qkv_dim = (2 * cfg.gdn_num_k_heads + cfg.gdn_num_v_heads) * cfg.gdn_head_dim;
    let v_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
    let gdn = TextEncoderLayer {
        input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 1, 0.01),
        post_attention_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 2, 0.01),
        mixer: TextLayerMixer::Gdn(TextGdnWeights {
            in_proj_qkv: det_linear_bf16(&ctx, qkv_dim, cfg.hidden_size, 3),
            in_proj_z: det_linear_bf16(&ctx, v_dim, cfg.hidden_size, 4),
            in_proj_a: det_linear_bf16(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, 5),
            in_proj_b: det_linear_bf16(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, 6),
            conv1d_weight: det_bf16_buf(&ctx, qkv_dim * cfg.conv_kernel, 7, 0.02),
            a_log: f32_buf(&ctx, cfg.gdn_num_v_heads, -0.5),
            dt_bias: f32_buf(&ctx, cfg.gdn_num_v_heads, 0.1),
            norm_weight: ctx
                .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_dim])
                .expect("norm"),
            out_proj: det_linear_bf16(&ctx, cfg.hidden_size, v_dim, 8),
        }),
        gate_proj: det_linear_bf16(&ctx, cfg.intermediate_size, cfg.hidden_size, 9),
        up_proj: det_linear_bf16(&ctx, cfg.intermediate_size, cfg.hidden_size, 10),
        down_proj: det_linear_bf16(&ctx, cfg.hidden_size, cfg.intermediate_size, 11),
    };
    let attn = TextEncoderLayer {
        input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 12, 0.01),
        post_attention_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 13, 0.01),
        mixer: TextLayerMixer::FullAttn(TextAttnWeights {
            q_proj: det_linear_bf16(&ctx, cfg.num_heads * 2 * cfg.head_dim, cfg.hidden_size, 14),
            k_proj: det_linear_bf16(&ctx, cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, 15),
            v_proj: det_linear_bf16(&ctx, cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, 16),
            o_proj: det_linear_bf16(&ctx, cfg.hidden_size, cfg.num_heads * cfg.head_dim, 17),
            q_norm: det_bf16_buf(&ctx, cfg.head_dim, 18, 0.01),
            k_norm: det_bf16_buf(&ctx, cfg.head_dim, 19, 0.01),
        }),
        gate_proj: det_linear_bf16(&ctx, cfg.intermediate_size, cfg.hidden_size, 20),
        up_proj: det_linear_bf16(&ctx, cfg.intermediate_size, cfg.hidden_size, 21),
        down_proj: det_linear_bf16(&ctx, cfg.hidden_size, cfg.intermediate_size, 22),
    };
    let embed = det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 23, 0.05);
    let final_norm = det_bf16_buf(&ctx, cfg.hidden_size, 24, 0.01);
    TextEncoder::new(ctx, cfg, embed, vec![gdn, attn], final_norm).expect("mini text encoder")
}

pub fn mini_dit_cfg(latent_channels: usize) -> DitTowerConfig {
    DitTowerConfig {
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 4,
        full_attention_interval: 4,
        latent_channels,
        timestep_dim: 32,
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: 32,
        rotary_dim: 16,
        rope_theta: 10_000_000.0,
        gdn_num_k_heads: 1,
        gdn_num_v_heads: 1,
        gdn_head_k_dim: 32,
        gdn_head_v_dim: 32,
        gdn_conv_kernel: 4,
        refiner_slots: 4,
        rms_norm_eps: 1e-6,
    }
}

pub fn build_mini_dit_with(
    ctx: Arc<MetalContext>,
    cfg: DitTowerConfig,
    precision: WeightPrecision,
    refiner_scale: f32,
    music_vocab_size: usize,
) -> DitModel {
    let conv_dim = cfg.gdn_conv_dim();
    let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
    let q_tot = cfg.num_q_heads * cfg.head_dim;
    let kv_tot = cfg.num_kv_heads * cfg.head_dim;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let refiner = (i >= 2).then(|| AudioRefinerWeights {
            key: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 50, 0.03),
            value: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 60, 0.03),
            scale: refiner_scale,
        });
        if cfg.is_full_attention(i) {
            layers.push(DitLayer::FullAttn(DitFullAttnLayer {
                input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 1, 0.01),
                q_proj: det_linear(&ctx, 2 * q_tot, cfg.hidden_size, i + 2, precision),
                k_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 3, precision),
                v_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 4, precision),
                q_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 5, 0.01),
                k_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 6, 0.01),
                o_proj: det_linear(&ctx, cfg.hidden_size, q_tot, i + 7, precision),
                refiner,
                post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 8, 0.01),
                mlp_gate_up: det_linear(
                    &ctx,
                    2 * cfg.intermediate_size,
                    cfg.hidden_size,
                    i + 9,
                    precision,
                ),
                mlp_down: det_linear(
                    &ctx,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    i + 10,
                    precision,
                ),
            }));
        } else {
            layers.push(DitLayer::Gdn(DitGdnLayer {
                input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 11, 0.01),
                in_proj_qkv: det_linear(&ctx, conv_dim, cfg.hidden_size, i + 12, precision),
                in_proj_z: det_linear(&ctx, val_dim, cfg.hidden_size, i + 13, precision),
                in_proj_b: det_linear_bf16(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 14),
                in_proj_a: det_linear_bf16(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 15),
                conv1d_weight: det_bf16_buf(&ctx, conv_dim * cfg.gdn_conv_kernel, i + 16, 0.04),
                a_log_f32: f32_buf(&ctx, cfg.gdn_num_v_heads, -1.0),
                dt_bias_f32: f32_buf(&ctx, cfg.gdn_num_v_heads, 0.2),
                norm_weight: ctx
                    .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                    .expect("norm"),
                out_proj: det_linear(&ctx, cfg.hidden_size, val_dim, i + 17, precision),
                refiner,
                post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 18, 0.01),
                mlp_gate_up: det_linear(
                    &ctx,
                    2 * cfg.intermediate_size,
                    cfg.hidden_size,
                    i + 19,
                    precision,
                ),
                mlp_down: det_linear(
                    &ctx,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    i + 20,
                    precision,
                ),
            }));
        }
    }

    let proj = DitProjections {
        target_proj: det_linear_bf16(&ctx, cfg.hidden_size, cfg.latent_channels, 70),
        src_proj: det_linear_bf16(&ctx, cfg.hidden_size, cfg.latent_channels, 71),
        proj_in: det_linear(&ctx, cfg.hidden_size, 4 * cfg.hidden_size, 72, precision),
        music_token_embed: det_bf16_buf(&ctx, music_vocab_size * 16, 73, 0.05),
        music_vocab_size,
        music_embed_dim: 16,
        music_token_proj: det_linear_bf16(&ctx, cfg.hidden_size, 16, 74),
        mask_embed: det_bf16_buf(&ctx, 2 * cfg.hidden_size, 75, 0.02),
        time_embed: det_bf16_buf(&ctx, 16 * cfg.hidden_size, 76, 0.02),
        time_embed_rows: 16,
        silence_frame: vec![bf16::ZERO; cfg.latent_channels],
        t_mlp_0: det_linear_bf16(&ctx, cfg.hidden_size, cfg.timestep_dim, 77),
        t_mlp_2: det_linear_bf16(&ctx, cfg.hidden_size, cfg.hidden_size, 78),
        null_vocal_token: vec![bf16::from_f32(0.1); cfg.hidden_size],
        final_norm: det_bf16_buf(&ctx, cfg.hidden_size, 79, 0.01),
        proj_out: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 80, precision),
        flow_head: det_linear_bf16(&ctx, cfg.latent_channels, cfg.hidden_size, 81),
    };
    DitModel::from_parts(ctx, cfg, proj, layers).expect("mini dit")
}

pub fn mini_bottleneck(
    ctx: &MetalContext,
    in_channels: usize,
    out_channels: usize,
) -> Bottleneck1dWeights {
    Bottleneck1dWeights {
        act1_alpha: f32_buf(ctx, in_channels, 1.0),
        act1_inv_beta: f32_buf(ctx, in_channels, 0.5),
        conv1_weight: f32_buf(ctx, out_channels * in_channels, 0.02),
        conv1_bias: f32_buf(ctx, out_channels, 0.0),
        act2_alpha: f32_buf(ctx, out_channels, 1.0),
        act2_inv_beta: f32_buf(ctx, out_channels, 0.5),
        conv2_weight: f32_buf(ctx, out_channels * out_channels, 0.01),
        conv2_bias: f32_buf(ctx, out_channels, 0.0),
        shortcut_weight: f32_buf(ctx, out_channels * in_channels, 0.02),
        shortcut_bias: f32_buf(ctx, out_channels, 0.0),
        in_channels,
        out_channels,
    }
}

pub fn mini_decoder_block(
    ctx: &MetalContext,
    spec: DecoderBlockSpec,
    salt: usize,
    scale: f32,
) -> DecoderBlockWeights {
    DecoderBlockWeights {
        spec,
        act_alpha_f32: f32_buf(ctx, spec.in_freq, 1.0),
        act_inv_beta_f32: f32_buf(ctx, spec.in_freq, 0.5),
        conv1_weight_f16: f16_buf(ctx, spec.c_out * 9 * spec.c_in, salt + 1, scale),
        conv1_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
        tconv_weight_f16: f16_buf(
            ctx,
            spec.c_out * spec.k_t * spec.k_f * spec.c_out,
            salt + 2,
            scale,
        ),
        tconv_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
        proj_weight_f16: f16_buf(ctx, spec.c_out * spec.c_in, salt + 3, scale),
        proj_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
    }
}

pub fn mini_decoder_stream_blocks(ctx: &MetalContext, scale: f32) -> Vec<DecoderBlockWeights> {
    vec![
        mini_decoder_block(
            ctx,
            DecoderBlockSpec {
                c_in: 8,
                c_out: 8,
                in_freq: 4,
                stride_t: 2,
                stride_f: 2,
                k_t: 4,
                k_f: 4,
                pad_t: 1,
                pad_f: 1,
            },
            20,
            scale,
        ),
        mini_decoder_block(
            ctx,
            DecoderBlockSpec {
                c_in: 8,
                c_out: 4,
                in_freq: 8,
                stride_t: 2,
                stride_f: 2,
                k_t: 4,
                k_f: 4,
                pad_t: 1,
                pad_f: 1,
            },
            30,
            scale,
        ),
    ]
}

pub fn build_mini_decoder(
    ctx: Arc<MetalContext>,
    in_channels: usize,
    bn_out: usize,
    chunk_frames: usize,
    chunk_overlap: usize,
) -> SpecDecoder {
    let bn = mini_bottleneck(&ctx, in_channels, bn_out);
    let pre = mini_decoder_block(
        &ctx,
        DecoderBlockSpec {
            c_in: 8,
            c_out: 16,
            in_freq: 4,
            stride_t: 1,
            stride_f: 1,
            k_t: 3,
            k_f: 3,
            pad_t: 1,
            pad_f: 1,
        },
        10,
        0.015,
    );
    let stream = mini_decoder_stream_blocks(&ctx, 0.015);
    let out_w = f16_buf(&ctx, 2 * 9 * 4, 40, 0.04);
    let out_b = f32_buf(&ctx, 2, 0.0);
    SpecDecoder::from_parts(
        ctx,
        bn,
        pre,
        stream,
        out_w,
        out_b,
        3,
        32,
        8,
        chunk_frames,
        chunk_overlap,
    )
    .expect("mini decoder")
}
