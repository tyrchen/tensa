//! Safetensors checkpoint loader and on-load quantization for [`LoopedQwen35Model`].

use std::sync::Arc;

use half::bf16;
use rayon::prelude::*;

use super::{
    EmbedTable, FullAttnLayerWeights, GdnLayerWeights, LoopBoundaryWeights, LoopedQwen35Config,
    LoopedQwen35Model, PhysicalLayerWeights,
};
use crate::{
    core::WeightPrecision,
    lm::error::{LmError, LmResult},
    metal_runtime::{LinearWeight, MetalContext, QUANT_GROUP_SIZE, SafetensorsReader},
};

impl LoopedQwen35Model {
    /// Loads a `LoopedQwen35Model` directly from safetensors shards (`lm/*.safetensors`) and the
    /// loop boundary checkpoint (`lm/loop/weights.safetensors`), optionally quantizing 2D linear
    /// projections on-load into group-32 INT8/INT4 (`clade:DES-438`).
    ///
    /// # Errors
    /// Returns [`LmError`] on missing/non-finite weights, shape mismatch, or Metal failure.
    #[allow(clippy::too_many_lines)]
    pub fn from_safetensors(
        ctx: Arc<MetalContext>,
        lm_reader: &SafetensorsReader,
        loop_reader: &SafetensorsReader,
        loop_initial_state: Option<&SafetensorsReader>,
        cfg: LoopedQwen35Config,
        precision: WeightPrecision,
        ortho_eps: Option<f32>,
    ) -> LmResult<Self> {
        let root = if lm_reader.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if lm_reader.contains("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        };

        let embed_name = format!("{root}.embed_tokens.weight");
        let embed_tokens = if lm_reader.is_mlx_int4(&embed_name)
            || (precision == WeightPrecision::Int4
                && cfg.hidden_size.is_multiple_of(QUANT_GROUP_SIZE))
        {
            match lm_reader.load_linear_flex(
                &ctx,
                &embed_name,
                None,
                false,
                WeightPrecision::Int4,
            )? {
                LinearWeight::Int4G32 {
                    packed,
                    scales,
                    q_biases,
                    ..
                } => EmbedTable::Int4G32 {
                    packed,
                    scales,
                    q_biases,
                },
                LinearWeight::Bf16 { weight, .. } => EmbedTable::Bf16(weight),
                other => {
                    return Err(LmError::Config(format!(
                        "unexpected embed_tokens weight format: {other:?}"
                    )));
                }
            }
        } else {
            EmbedTable::Bf16(lm_reader.load_bf16_buffer(&ctx, &embed_name)?)
        };
        let final_norm = lm_reader.load_bf16_buffer(&ctx, &format!("{root}.norm.weight"))?;

        let mut layers = Vec::with_capacity(cfg.num_physical_layers);
        for i in 0..cfg.num_physical_layers {
            let lp = format!("{root}.layers.{i}");
            let input_layernorm =
                lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.input_layernorm.weight"))?;
            let post_layernorm = lm_reader
                .load_bf16_buffer(&ctx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let mlp_gate_up = lm_reader.load_stacked_linear_flex(
                &ctx,
                &format!("{lp}.mlp.gate_proj.weight"),
                &format!("{lp}.mlp.up_proj.weight"),
                precision,
            )?;
            let mlp_down = lm_reader.load_linear_flex(
                &ctx,
                &format!("{lp}.mlp.down_proj.weight"),
                None,
                false,
                precision,
            )?;

            if cfg.is_full_attention(i) {
                let q_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let k_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let v_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let o_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let q_norm =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.q_norm.weight"))?;
                let k_norm =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.k_norm.weight"))?;
                layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                    input_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    post_layernorm,
                    mlp_gate_up,
                    mlp_down,
                }));
            } else {
                let in_proj_qkv = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    None,
                    false,
                    precision,
                )?;
                let in_proj_z = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_z.weight"),
                    None,
                    false,
                    precision,
                )?;
                let in_proj_b = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let in_proj_a = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let conv1d_weight =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.conv1d.weight"))?;
                let a_log_f32 =
                    lm_reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.A_log"))?;
                let dt_bias_f32 =
                    lm_reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.dt_bias"))?;
                let norm_weight =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.norm.weight"))?;
                let out_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.out_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                    input_layernorm,
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv1d_weight,
                    a_log_f32,
                    dt_bias_f32,
                    norm_weight,
                    out_proj,
                    post_layernorm,
                    mlp_gate_up,
                    mlp_down,
                }));
            }
        }

        // Loop boundary weights (`lm/loop/weights.safetensors`)
        let projection = loop_reader.load_linear_flex(
            &ctx,
            "projection.weight",
            None,
            false,
            WeightPrecision::Bf16,
        )?;
        let log_a = loop_reader.load_f32_vec("log_a")?;
        let dt_bias = loop_reader.load_f32_vec("dt_bias")?;
        if log_a.len() != cfg.hidden_size || dt_bias.len() != cfg.hidden_size {
            return Err(LmError::Config(format!(
                "loop boundary log_a ({}) / dt_bias ({}) != hidden_size ({})",
                log_a.len(),
                dt_bias.len(),
                cfg.hidden_size
            )));
        }
        if log_a.iter().any(|v| !v.is_finite()) || dt_bias.iter().any(|v| !v.is_finite()) {
            return Err(LmError::Config(
                "loop boundary contains non-finite log_a or dt_bias".to_owned(),
            ));
        }

        let mut scale_vec = Vec::with_capacity(cfg.hidden_size);
        let mut decay_vec = Vec::with_capacity(cfg.hidden_size);
        for (&la, &db) in log_a.iter().zip(dt_bias.iter()) {
            // Numerically stable softplus(db)
            #[allow(clippy::cast_possible_truncation)]
            let sp = if db > 20.0 {
                db
            } else {
                f64::from(db).exp().ln_1p() as f32
            };
            #[allow(clippy::cast_possible_truncation)]
            let dec = (-f64::from(sp) * f64::from(la).exp()).exp() as f32;
            scale_vec.push(sp);
            decay_vec.push(dec);
        }
        let scale_f32 = ctx.buffer_from_slice(&scale_vec)?;
        let decay_f32 = ctx.buffer_from_slice(&decay_vec)?;

        let initial_state = if let Some(init_reader) = loop_initial_state
            && init_reader.contains("initial_state")
        {
            init_reader.load_bf16_buffer(&ctx, "initial_state")?
        } else {
            // Deterministic seeded initial loop state `[max_seq_len, hidden_size]` ~ N(0,
            // 1/sqrt(H)) computed in parallel via O(1) SplitMix64 state indexing (bit-identical).
            let total_init = cfg.max_seq_len.saturating_mul(cfg.hidden_size);
            #[allow(clippy::cast_precision_loss)]
            let inv_sqrt_h = 1.0f64 / (cfg.hidden_size as f64).sqrt();
            let mix_u01 = |step: u64| -> f64 {
                let mut z = 42u64.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                #[allow(clippy::cast_precision_loss)]
                let u = ((z >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
                u
            };
            let mut init_vals = vec![bf16::ZERO; total_init];
            init_vals
                .par_chunks_mut(2)
                .enumerate()
                .for_each(|(pair_idx, dst)| {
                    let s0 = (pair_idx as u64) * 2 + 1;
                    let u1 = mix_u01(s0).max(1e-12);
                    let u2 = mix_u01(s0 + 1);
                    let r = (-2.0 * u1.ln()).sqrt() * inv_sqrt_h;
                    let theta = 2.0 * std::f64::consts::PI * u2;
                    #[allow(clippy::cast_possible_truncation)]
                    if let Some(first) = dst.first_mut() {
                        *first = bf16::from_f32((r * theta.cos()) as f32);
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    if let Some(second) = dst.get_mut(1) {
                        *second = bf16::from_f32((r * theta.sin()) as f32);
                    }
                });
            ctx.buffer_from_slice(&init_vals)?
        };

        let loop_boundary = LoopBoundaryWeights {
            projection,
            scale_f32,
            decay_f32,
            initial_state,
            ortho_eps,
        };
        Self::from_parts_embed(ctx, cfg, embed_tokens, layers, loop_boundary, final_norm)
    }
}
