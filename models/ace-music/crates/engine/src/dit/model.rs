//! 2B Flow-Matching `DiT` model on native Apple Metal 3/4 (`clade:DES-438`, `clade:RES-186` §4).
//!
//! Key architectural invariants enforced here:
//! - In-Context timestep token (sinusoid dim 256, `max_period = 10000` in FP32 -> 2-layer `SiLU`
//!   MLP)
//! - 24-layer bidirectional Qwen3.5 tower where **odd-indexed GDN layers scan in reverse**
//! - Mandatory **Layers 18–23 Audio Refiner**: GDN taps post-conv1d+SiLU query BEFORE L2 norm
//!   (un-reversed on odd layers); Full Attention taps post-RoPE normalized query; unmasked SDPA
//!   against `[16, H]` refiner K/V scaled by `refiner_scale`, added only to audio slice
//!   `[audio_start..)`
//! - Causal text encoders (`prompt_encoder`, `lyrics_encoder`) operate strictly in BF16 activations
//!   (never FP16, avoiding the ~22,400 `SwiGLU` overflow documented in `clade:RES-186` §6.2).

use std::sync::Arc;

use half::bf16;

use crate::{
    core::{WINDOW_FRAMES, WeightPrecision},
    dit::{
        error::{DitError, DitResult},
        noise::seeded_noise,
        solver::{
            DEFAULT_AB3_STEPS, OverlapContinuation, integrate_ab3, integrate_ab3_with_progress,
        },
    },
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, MetalResidencySet, SafetensorsReader,
        ScratchArena,
        dit_ops::{
            encode_dit_concat4_bf16, encode_dit_extract_gdn_audio_q_bf16,
            encode_dit_refiner_add_bf16, encode_dit_reverse_rows_bf16, encode_dit_reverse_rows_f32,
        },
        gdn_attn::{
            CausalConv1dParams, GdnScanParams, SdpaParams, encode_causal_conv1d_silu_bf16,
            encode_gdn_chunkwise_wy_f32, encode_partial_rope_bf16, encode_sdpa_gqa_gated_bf16,
            encode_split_q_gate_bf16, gdn_wy_scratch_bytes,
        },
        ops::{
            encode_add_bf16, encode_add_rmsnorm_offset_bf16, encode_bf16_to_f32,
            encode_embed_lookup_bf16, encode_linear, encode_rmsnorm_gated_bf16,
            encode_rmsnorm_offset_bf16, encode_swiglu_bf16, encode_swiglu_split_bf16,
        },
    },
};

/// Formats the exact upstream `prompt_encoder` text conditioning string (`clade:RES-186` §4.1).
#[must_use]
pub fn format_dit_prompt_text(
    caption: &str,
    bpm: Option<u16>,
    timesignature: Option<&str>,
    keyscale: Option<&str>,
    duration_secs: u16,
) -> String {
    let bpm_str = bpm.map_or_else(|| "N/A".to_owned(), |v| v.to_string());
    let ts_str = timesignature.unwrap_or("N/A");
    let key_str = keyscale.unwrap_or("N/A");
    format!(
        "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# \
         Caption\n{caption}\n\n# Metas\n- bpm: {bpm_str}\n- timesignature: {ts_str}\n- keyscale: \
         {key_str}\n- duration: {duration_secs} seconds\n<|endoftext|>\n"
    )
}

/// Formats the exact upstream `lyrics_encoder` text conditioning string (`clade:RES-186` §4.1).
#[must_use]
pub fn format_dit_lyrics_text(language: Option<&str>, lyrics: &str) -> String {
    let lang = language.unwrap_or("zxx");
    format!("# Languages\n{lang}\n\n# Lyric\n{lyrics}<|endoftext|>\n")
}

/// Computes the 256-dim FP32 sinusoid timestep embedding (`max_period = 10000`, `[cos, sin]`).
#[must_use]
pub fn sinusoid_timestep_f32(t: f32, dim: usize) -> Vec<bf16> {
    let half = dim / 2;
    let mut out = vec![bf16::ZERO; dim];
    let log_max = 10_000.0f64.ln();
    for j in 0..half {
        #[allow(clippy::cast_precision_loss)]
        let freq = (-log_max * (j as f64) / (half as f64)).exp();
        let arg = f64::from(t) * freq;
        #[allow(clippy::cast_possible_truncation)]
        if let Some(slot) = out.get_mut(j) {
            *slot = bf16::from_f32(arg.cos() as f32);
        }
        #[allow(clippy::cast_possible_truncation)]
        if let Some(slot) = out.get_mut(j + half) {
            *slot = bf16::from_f32(arg.sin() as f32);
        }
    }
    out
}

/// Architectural configuration for the 2B Flow-Matching `DiT` tower.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DitTowerConfig {
    /// Hidden size (`2048`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size (`6144`).
    pub intermediate_size: usize,
    /// Number of transformer layers (`24`).
    pub num_layers: usize,
    /// Full attention interval (`4`: layers 3, 7, 11, 15, 19, 23).
    pub full_attention_interval: usize,
    /// Latent channels (`128`).
    pub latent_channels: usize,
    /// Timestep sinusoid dimension (`256`).
    pub timestep_dim: usize,
    /// Full attention query heads (`8`).
    pub num_q_heads: usize,
    /// Full attention KV heads (`2`).
    pub num_kv_heads: usize,
    /// Full attention head dimension (`256`).
    pub head_dim: usize,
    /// Partial `NeoX` `RoPE` dimension (`64`).
    pub rotary_dim: usize,
    /// `RoPE` base theta (`1e7`).
    pub rope_theta: f32,
    /// GDN key heads (`16`).
    pub gdn_num_k_heads: usize,
    /// GDN value heads (`16`).
    pub gdn_num_v_heads: usize,
    /// GDN key head dim (`128`).
    pub gdn_head_k_dim: usize,
    /// GDN value head dim (`128`).
    pub gdn_head_v_dim: usize,
    /// GDN conv kernel (`4`).
    pub gdn_conv_kernel: usize,
    /// Number of Audio Refiner slots (`16`).
    pub refiner_slots: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
}

impl DitTowerConfig {
    /// Exact upstream `ACE-Music-V1-Flash` 2B `DiT` configuration (`clade:RES-186` §4).
    #[must_use]
    pub const fn flash_2b() -> Self {
        Self {
            hidden_size: 2_048,
            intermediate_size: 6_144,
            num_layers: 24,
            full_attention_interval: 4,
            latent_channels: 128,
            timestep_dim: 256,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            gdn_num_k_heads: 16,
            gdn_num_v_heads: 16,
            gdn_head_k_dim: 128,
            gdn_head_v_dim: 128,
            gdn_conv_kernel: 4,
            refiner_slots: 16,
            rms_norm_eps: 1e-6,
        }
    }

    /// Whether layer `idx` uses non-causal full attention.
    #[must_use]
    pub const fn is_full_attention(&self, idx: usize) -> bool {
        self.full_attention_interval > 0 && (idx + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Total GDN conv channels (`2 * H_k * D_k + H_v * D_v`).
    #[must_use]
    pub const fn gdn_conv_dim(&self) -> usize {
        self.gdn_num_k_heads * self.gdn_head_k_dim * 2 + self.gdn_num_v_heads * self.gdn_head_v_dim
    }
}

/// Optional per-layer Audio Refiner weights (`model.transformer.layers.{18..23}.refiner_*`).
#[derive(Debug)]
pub struct AudioRefinerWeights {
    /// `refiner_key` `[16, H]` (BF16).
    pub key: MetalBuffer,
    /// `refiner_value` `[16, H]` (BF16).
    pub value: MetalBuffer,
    /// Scalar FP32 multiplier `refiner_scale`.
    pub scale: f32,
}

/// One bidirectional `DiT` GDN layer (even layers scan forward; odd layers scan in reverse).
#[derive(Debug)]
pub struct DitGdnLayer {
    /// Zero-centered `input_layernorm` (`1 + w`).
    pub input_layernorm: MetalBuffer,
    /// `in_proj_qkv` `[conv_dim, H]`.
    pub in_proj_qkv: LinearWeight,
    /// `in_proj_z` `[val_dim, H]`.
    pub in_proj_z: LinearWeight,
    /// `in_proj_b` `[num_v_heads, H]`.
    pub in_proj_b: LinearWeight,
    /// `in_proj_a` `[num_v_heads, H]`.
    pub in_proj_a: LinearWeight,
    /// Causal depthwise Conv1d `[conv_dim, K]` (BF16).
    pub conv1d_weight: MetalBuffer,
    /// `A_log` `[num_v_heads]` (FP32).
    pub a_log_f32: MetalBuffer,
    /// `dt_bias` `[num_v_heads]` (FP32).
    pub dt_bias_f32: MetalBuffer,
    /// Plain `linear_attn.norm` `[head_v_dim]` (BF16).
    pub norm_weight: MetalBuffer,
    /// `out_proj` `[H, val_dim]`.
    pub out_proj: LinearWeight,
    /// Optional Audio Refiner (layers 18, 20, 21, 22).
    pub refiner: Option<AudioRefinerWeights>,
    /// Zero-centered `post_attention_layernorm` (`1 + w`).
    pub post_layernorm: MetalBuffer,
    /// Stacked `mlp.gate_proj` + `mlp.up_proj` `[2 * intermediate, H]`.
    pub mlp_gate_up: LinearWeight,
    /// `mlp.down_proj`.
    pub mlp_down: LinearWeight,
}

/// One non-causal `DiT` Full Attention layer.
#[derive(Debug)]
pub struct DitFullAttnLayer {
    /// Zero-centered `input_layernorm` (`1 + w`).
    pub input_layernorm: MetalBuffer,
    /// Output-gated `q_proj` `[2 * H_q * D, H]`.
    pub q_proj: LinearWeight,
    /// `k_proj` `[H_kv * D, H]`.
    pub k_proj: LinearWeight,
    /// `v_proj` `[H_kv * D, H]`.
    pub v_proj: LinearWeight,
    /// Zero-centered `q_norm` (`1 + w`).
    pub q_norm: MetalBuffer,
    /// Zero-centered `k_norm` (`1 + w`).
    pub k_norm: MetalBuffer,
    /// `o_proj` `[H, H_q * D]`.
    pub o_proj: LinearWeight,
    /// Optional Audio Refiner (layers 19, 23).
    pub refiner: Option<AudioRefinerWeights>,
    /// Zero-centered `post_attention_layernorm` (`1 + w`).
    pub post_layernorm: MetalBuffer,
    /// Stacked `mlp.gate_proj` + `mlp.up_proj` `[2 * intermediate, H]`.
    pub mlp_gate_up: LinearWeight,
    /// `mlp.down_proj`.
    pub mlp_down: LinearWeight,
}

/// Physical layer of the `DiT` tower.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "fixed layer Vec kept inline for cache locality"
)]
pub enum DitLayer {
    /// GDN layer.
    Gdn(DitGdnLayer),
    /// Non-causal Full Attention layer.
    FullAttn(DitFullAttnLayer),
}

/// Input/output projections and conditioning tables for [`DitModel`].
#[derive(Debug)]
pub struct DitProjections {
    /// `target_proj`: `[H, latent_channels]`.
    pub target_proj: LinearWeight,
    /// `src_proj`: `[H, latent_channels]`.
    pub src_proj: LinearWeight,
    /// `proj_in`: `[H, 4 * H]`.
    pub proj_in: LinearWeight,
    /// `ace_music_token_embed`: `[vocab, tok_dim]` (BF16).
    pub music_token_embed: MetalBuffer,
    /// Number of rows in `music_token_embed`.
    pub music_vocab_size: usize,
    /// Embedding dim of `music_token_embed`.
    pub music_embed_dim: usize,
    /// `ace_music_token_proj`: `[H, tok_dim]`.
    pub music_token_proj: LinearWeight,
    /// `mask_embed`: `[2, H]` (BF16).
    pub mask_embed: MetalBuffer,
    /// `time_embed`: `[time_rows, H]` (BF16).
    pub time_embed: MetalBuffer,
    /// Number of rows in `time_embed`.
    pub time_embed_rows: usize,
    /// `silence_latents[0]`: `[latent_channels]` (BF16).
    pub silence_frame: Vec<bf16>,
    /// `t_embed.mlp.0`: `[H, timestep_dim]`.
    pub t_mlp_0: LinearWeight,
    /// `t_embed.mlp.2`: `[H, H]`.
    pub t_mlp_2: LinearWeight,
    /// `vocal_ref_encoder.null_token`: `[H]` (BF16).
    pub null_vocal_token: Vec<bf16>,
    /// `final_norm`: `[H]` (zero-centered `1 + w`).
    pub final_norm: MetalBuffer,
    /// `proj_out`: `[H, H]`.
    pub proj_out: LinearWeight,
    /// `flow_head`: `[latent_channels, H]`.
    pub flow_head: LinearWeight,
}

/// Resident 2B Flow-Matching `DiT` running on native Apple Metal 3/4.
#[derive(Debug)]
pub struct DitModel {
    ctx: Arc<MetalContext>,
    cfg: DitTowerConfig,
    proj: DitProjections,
    layers: Vec<DitLayer>,
    _residency: MetalResidencySet,
}

impl DitModel {
    /// Assembles a resident [`DitModel`] and pins its GPU buffers into a [`MetalResidencySet`].
    ///
    /// # Errors
    /// Returns [`DitError::Shape`] on layer count mismatch or residency creation error.
    pub fn from_parts(
        ctx: Arc<MetalContext>,
        cfg: DitTowerConfig,
        proj: DitProjections,
        layers: Vec<DitLayer>,
    ) -> DitResult<Self> {
        if layers.len() != cfg.num_layers {
            return Err(DitError::Shape(format!(
                "expected {} DiT layers, got {}",
                cfg.num_layers,
                layers.len()
            )));
        }
        let mut residency = ctx.new_residency_set(512)?;
        proj.target_proj.add_to_residency(&mut residency);
        proj.src_proj.add_to_residency(&mut residency);
        proj.proj_in.add_to_residency(&mut residency);
        residency.add_buffer(&proj.music_token_embed);
        proj.music_token_proj.add_to_residency(&mut residency);
        residency.add_buffer(&proj.mask_embed);
        residency.add_buffer(&proj.time_embed);
        proj.t_mlp_0.add_to_residency(&mut residency);
        proj.t_mlp_2.add_to_residency(&mut residency);
        residency.add_buffer(&proj.final_norm);
        proj.proj_out.add_to_residency(&mut residency);
        proj.flow_head.add_to_residency(&mut residency);
        for layer in &layers {
            match layer {
                DitLayer::Gdn(g) => {
                    residency.add_buffer(&g.input_layernorm);
                    g.in_proj_qkv.add_to_residency(&mut residency);
                    g.in_proj_z.add_to_residency(&mut residency);
                    g.in_proj_b.add_to_residency(&mut residency);
                    g.in_proj_a.add_to_residency(&mut residency);
                    residency.add_buffer(&g.conv1d_weight);
                    residency.add_buffer(&g.a_log_f32);
                    residency.add_buffer(&g.dt_bias_f32);
                    residency.add_buffer(&g.norm_weight);
                    g.out_proj.add_to_residency(&mut residency);
                    if let Some(r) = &g.refiner {
                        residency.add_buffer(&r.key);
                        residency.add_buffer(&r.value);
                    }
                    residency.add_buffer(&g.post_layernorm);
                    g.mlp_gate_up.add_to_residency(&mut residency);
                    g.mlp_down.add_to_residency(&mut residency);
                }
                DitLayer::FullAttn(a) => {
                    residency.add_buffer(&a.input_layernorm);
                    a.q_proj.add_to_residency(&mut residency);
                    a.k_proj.add_to_residency(&mut residency);
                    a.v_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&a.q_norm);
                    residency.add_buffer(&a.k_norm);
                    a.o_proj.add_to_residency(&mut residency);
                    if let Some(r) = &a.refiner {
                        residency.add_buffer(&r.key);
                        residency.add_buffer(&r.value);
                    }
                    residency.add_buffer(&a.post_layernorm);
                    a.mlp_gate_up.add_to_residency(&mut residency);
                    a.mlp_down.add_to_residency(&mut residency);
                }
            }
        }
        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            cfg,
            proj,
            layers,
            _residency: residency,
        })
    }

    /// Loads the 2B Flow-Matching `DiT` backbone from `dit/weights.safetensors`, validating
    /// mandatory Layers 18–23 Audio Refiner weights (`clade:RES-186` §4.2).
    ///
    /// # Errors
    /// Returns [`DitError`] on missing tensor, missing/non-finite refiner weights, or GPU error.
    #[allow(clippy::too_many_lines)]
    pub fn from_safetensors(
        ctx: Arc<MetalContext>,
        reader: &SafetensorsReader,
        cfg: DitTowerConfig,
        precision: WeightPrecision,
    ) -> DitResult<Self> {
        let target_proj = reader.load_linear_flex(
            &ctx,
            "model.target_proj.weight",
            Some("model.target_proj.bias"),
            false,
            WeightPrecision::Bf16,
        )?;
        let src_proj = reader.load_linear_flex(
            &ctx,
            "model.src_proj.weight",
            Some("model.src_proj.bias"),
            false,
            WeightPrecision::Bf16,
        )?;
        let proj_in = reader.load_linear_flex(
            &ctx,
            "model.proj_in.weight",
            Some("model.proj_in.bias"),
            false,
            precision,
        )?;
        let proj_out = reader.load_linear_flex(
            &ctx,
            "model.proj_out.weight",
            Some("model.proj_out.bias"),
            true,
            precision,
        )?;
        let flow_head = reader.load_linear_flex(
            &ctx,
            "model.flow_head.weight",
            Some("model.flow_head.bias"),
            false,
            WeightPrecision::Bf16,
        )?;
        let t_mlp_0 = reader.load_linear_flex(
            &ctx,
            "model.t_embed.mlp.0.weight",
            Some("model.t_embed.mlp.0.bias"),
            false,
            WeightPrecision::Bf16,
        )?;
        let t_mlp_2 = reader.load_linear_flex(
            &ctx,
            "model.t_embed.mlp.2.weight",
            Some("model.t_embed.mlp.2.bias"),
            false,
            WeightPrecision::Bf16,
        )?;

        let music_info = reader
            .info("model.embeddings.ace_music_token_embed.weight")
            .ok_or_else(|| {
                DitError::Shape("missing model.embeddings.ace_music_token_embed.weight".to_owned())
            })?;
        let &[music_vocab_size, music_embed_dim] = music_info.shape.as_slice() else {
            return Err(DitError::Shape(format!(
                "invalid ace_music_token_embed shape {:?}",
                music_info.shape
            )));
        };
        let music_token_embed =
            reader.load_bf16_buffer(&ctx, "model.embeddings.ace_music_token_embed.weight")?;
        let music_token_proj = reader.load_linear_flex(
            &ctx,
            "model.embeddings.ace_music_token_proj.weight",
            None,
            false,
            WeightPrecision::Bf16,
        )?;
        let mask_embed = reader.load_bf16_buffer(&ctx, "model.embeddings.mask_embed.weight")?;
        let time_info = reader
            .info("model.embeddings.time_embed.weight")
            .ok_or_else(|| {
                DitError::Shape("missing model.embeddings.time_embed.weight".to_owned())
            })?;
        let time_embed_rows = time_info.shape.first().copied().unwrap_or(0);
        let time_embed = reader.load_bf16_buffer(&ctx, "model.embeddings.time_embed.weight")?;

        let silence_all = reader.load_f32_vec("silence_latents")?;
        if silence_all.is_empty() || !silence_all.len().is_multiple_of(cfg.latent_channels) {
            return Err(DitError::Shape(format!(
                "silence_latents len {} must be a positive multiple of latent_channels {}",
                silence_all.len(),
                cfg.latent_channels
            )));
        }
        let silence_frame: Vec<bf16> = silence_all.into_iter().map(bf16::from_f32).collect();
        let null_vocal_f32 = reader.load_f32_vec("model.vocal_ref_encoder.null_token")?;
        if null_vocal_f32.len() != cfg.hidden_size {
            return Err(DitError::Shape(format!(
                "null_vocal_token len {} != hidden_size {}",
                null_vocal_f32.len(),
                cfg.hidden_size
            )));
        }
        let null_vocal_token: Vec<bf16> = null_vocal_f32.into_iter().map(bf16::from_f32).collect();
        let final_norm = reader.load_bf16_buffer(&ctx, "model.final_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let lp = format!("model.transformer.layers.{i}");
            let input_layernorm =
                reader.load_bf16_buffer(&ctx, &format!("{lp}.input_layernorm.weight"))?;
            let post_layernorm =
                reader.load_bf16_buffer(&ctx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let mlp_gate_up = reader.load_stacked_linear_flex(
                &ctx,
                &format!("{lp}.mlp.gate_proj.weight"),
                &format!("{lp}.mlp.up_proj.weight"),
                precision,
            )?;
            let mlp_down = reader.load_linear_flex(
                &ctx,
                &format!("{lp}.mlp.down_proj.weight"),
                None,
                false,
                precision,
            )?;

            // Layers 18..24 MUST provide finite Audio Refiner weights (`clade:RES-186` §4.2).
            let refiner = if i >= 18 && cfg.num_layers == 24 {
                let rk = format!("{lp}.refiner_key");
                let rv = format!("{lp}.refiner_value");
                let rs = format!("{lp}.refiner_scale");
                if !reader.contains(&rk) || !reader.contains(&rv) || !reader.contains(&rs) {
                    return Err(DitError::MissingRefiner(i));
                }
                let scale_vec = reader.load_f32_vec(&rs)?;
                let scale = scale_vec
                    .first()
                    .copied()
                    .filter(|v| v.is_finite())
                    .ok_or(DitError::MissingRefiner(i))?;
                Some(AudioRefinerWeights {
                    key: reader.load_bf16_buffer(&ctx, &rk)?,
                    value: reader.load_bf16_buffer(&ctx, &rv)?,
                    scale,
                })
            } else {
                None
            };

            if cfg.is_full_attention(i) {
                let q_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let k_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let v_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let o_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let q_norm =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.q_norm.weight"))?;
                let k_norm =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.k_norm.weight"))?;
                layers.push(DitLayer::FullAttn(DitFullAttnLayer {
                    input_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    refiner,
                    post_layernorm,
                    mlp_gate_up,
                    mlp_down,
                }));
            } else {
                let in_proj_qkv = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    None,
                    false,
                    precision,
                )?;
                let in_proj_z = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_z.weight"),
                    None,
                    false,
                    precision,
                )?;
                let in_proj_b = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let in_proj_a = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let conv1d_weight =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.conv1d.weight"))?;
                let a_log_f32 = reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.A_log"))?;
                let dt_bias_f32 =
                    reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.dt_bias"))?;
                let norm_weight =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.norm.weight"))?;
                let out_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.out_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                layers.push(DitLayer::Gdn(DitGdnLayer {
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
                    refiner,
                    post_layernorm,
                    mlp_gate_up,
                    mlp_down,
                }));
            }
        }

        let proj = DitProjections {
            target_proj,
            src_proj,
            proj_in,
            music_token_embed,
            music_vocab_size,
            music_embed_dim,
            music_token_proj,
            mask_embed,
            time_embed,
            time_embed_rows,
            silence_frame,
            t_mlp_0,
            t_mlp_2,
            null_vocal_token,
            final_norm,
            proj_out,
            flow_head,
        };
        Self::from_parts(ctx, cfg, proj, layers)
    }

    /// Evaluates one velocity prediction `v(x_t, t)` for `frames` audio frames conditioned on
    /// `prefix_cond` (`[prefix_len, H]` projected prompt+lyrics embeddings) and `music_tokens`.
    ///
    /// Executes all 24 layers + Audio Refiner in a single GPU `CommandBatch`.
    ///
    /// # Errors
    /// Returns [`DitError`] on shape mismatch or GPU failure.
    pub fn predict_velocity(
        &self,
        x_t_f32: &[f32],
        t: f32,
        music_tokens: &[u32],
        prefix_cond: &[bf16],
        prefix_len: usize,
    ) -> DitResult<Vec<f32>> {
        let mut ws = self.prepare_window_workspace(music_tokens, prefix_cond, prefix_len)?;
        self.predict_velocity_with_workspace(&mut ws, x_t_f32, t)
    }

    #[allow(clippy::too_many_lines)]
    fn prepare_window_workspace(
        &self,
        music_tokens: &[u32],
        prefix_cond: &[bf16],
        prefix_len: usize,
    ) -> DitResult<DitWindowWorkspace> {
        let frames = music_tokens.len();
        let ch = self.cfg.latent_channels;
        let h = self.cfg.hidden_size;
        if prefix_cond.len() != prefix_len.saturating_mul(h) {
            return Err(DitError::Shape(format!(
                "prefix_cond len {} != {prefix_len} * {h}",
                prefix_cond.len()
            )));
        }

        let audio_start = prefix_len + 2; // prefix + null_vocal(1) + t_embed(1)
        let total_seq = audio_start + frames;
        let conv_dim = self.cfg.gdn_conv_dim();
        let val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let q_tot = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_tot = self.cfg.num_kv_heads * self.cfg.head_dim;

        let silence_frames = self.proj.silence_frame.len() / ch;
        if silence_frames == 0 || !self.proj.silence_frame.len().is_multiple_of(ch) {
            return Err(DitError::Shape(format!(
                "invalid silence_frame buffer length {} for ch={ch}",
                self.proj.silence_frame.len()
            )));
        }
        let mut src_bf16 = Vec::with_capacity(frames * ch);
        for i in 0..frames {
            let s_idx = i % silence_frames;
            if let Some(row) = self.proj.silence_frame.get(s_idx * ch..(s_idx + 1) * ch) {
                src_bf16.extend_from_slice(row);
            }
        }
        let mask_ids = vec![1u32; frames];
        let time_ids: Vec<u32> = (0..frames)
            .map(|i| {
                if i.is_multiple_of(5) {
                    #[allow(clippy::cast_possible_truncation)]
                    let m = (i / 5 + 1).min(self.proj.time_embed_rows.saturating_sub(1)) as u32;
                    m
                } else {
                    0
                }
            })
            .collect();

        let src_buf = self.ctx.buffer_from_slice(&src_bf16)?;
        let mask_id_buf = self.ctx.buffer_from_slice(&mask_ids)?;
        let time_id_buf = self.ctx.buffer_from_slice(&time_ids)?;
        let tok_id_buf = self.ctx.buffer_from_slice(music_tokens)?;
        let tok_emb_buf = self
            .ctx
            .alloc_buffer(frames * self.proj.music_embed_dim * 2)?;

        let src_h = self.ctx.alloc_buffer(frames * h * 2)?;
        let mask_h = self.ctx.alloc_buffer(frames * h * 2)?;
        let time_h = self.ctx.alloc_buffer(frames * h * 2)?;
        let tok_h = self.ctx.alloc_buffer(frames * h * 2)?;

        // Precompute static conditioning projections ONCE for all 16 NFE steps in this window!
        let init_batch = self.ctx.begin_unretained_batch()?;
        encode_linear(
            &self.ctx,
            &init_batch,
            src_buf.as_slice(),
            &self.proj.src_proj,
            src_h.as_slice(),
            frames,
        )?;
        encode_embed_lookup_bf16(
            &self.ctx,
            &init_batch,
            self.proj.mask_embed.as_slice(),
            mask_id_buf.as_slice(),
            mask_h.as_slice(),
            frames,
            h,
            2,
        )?;
        encode_embed_lookup_bf16(
            &self.ctx,
            &init_batch,
            self.proj.time_embed.as_slice(),
            time_id_buf.as_slice(),
            time_h.as_slice(),
            frames,
            h,
            self.proj.time_embed_rows,
        )?;
        encode_embed_lookup_bf16(
            &self.ctx,
            &init_batch,
            self.proj.music_token_embed.as_slice(),
            tok_id_buf.as_slice(),
            tok_emb_buf.as_slice(),
            frames,
            self.proj.music_embed_dim,
            self.proj.music_vocab_size,
        )?;
        encode_linear(
            &self.ctx,
            &init_batch,
            tok_emb_buf.as_slice(),
            &self.proj.music_token_proj,
            tok_h.as_slice(),
            frames,
        )?;
        init_batch.commit_and_wait()?;

        let mut prefix_and_vocal = vec![bf16::ZERO; (prefix_len + 1) * h];
        if let Some(dst) = prefix_and_vocal.get_mut(..prefix_len * h) {
            dst.copy_from_slice(prefix_cond);
        }
        if let Some(dst) = prefix_and_vocal.get_mut(prefix_len * h..(prefix_len + 1) * h) {
            dst.copy_from_slice(&self.proj.null_vocal_token);
        }

        let x_buf = self.ctx.alloc_buffer(frames * ch * 2)?;
        let t_sin_buf = self.ctx.alloc_buffer(self.cfg.timestep_dim * 2)?;
        let seq_buf = self.ctx.alloc_buffer(total_seq * h * 2)?;
        let gdn_state = self.ctx.buffer_from_slice(&vec![
            0.0f32;
            self.cfg.gdn_num_v_heads
                * self.cfg.gdn_head_k_dim
                * self.cfg.gdn_head_v_dim
        ])?;
        let conv_dummy = self
            .ctx
            .alloc_buffer((self.cfg.gdn_conv_kernel - 1) * conv_dim * 2)?;
        let ones_h = self.ctx.buffer_from_slice(&vec![bf16::ONE; h])?;

        let align256 = |bytes: usize| -> usize { bytes.saturating_add(255) & !255 };
        let wy_bytes = gdn_wy_scratch_bytes(
            total_seq,
            self.cfg.gdn_num_v_heads,
            self.cfg.gdn_head_k_dim,
            self.cfg.gdn_head_v_dim,
        );
        let arena_bytes = [
            align256(frames * h * 2) * 2,
            align256(frames * 4 * h * 2),
            align256(h * 2),
            align256(total_seq * h * 2) * 2,
            align256(total_seq * conv_dim * 2) * 2,
            align256(total_seq * val_dim * 2) * 2,
            align256(total_seq * self.cfg.gdn_num_v_heads * 2) * 4,
            align256(total_seq * val_dim * 4) * 2,
            align256(wy_bytes),
            align256(total_seq * 2 * q_tot * 2),
            align256(total_seq * q_tot * 2) * 3,
            align256(total_seq * kv_tot * 2) * 2,
            align256(frames * h * 2) * 3,
            align256(total_seq * 2 * self.cfg.intermediate_size * 2),
            align256(total_seq * self.cfg.intermediate_size * 2),
            align256(frames * ch * 2),
            align256(frames * ch * 4),
            1024 * 1024,
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add)
        .max(32 * 1024 * 1024);
        let arena = ScratchArena::new(&self.ctx, arena_bytes)?;

        Ok(DitWindowWorkspace {
            frames,
            prefix_len,
            audio_start,
            total_seq,
            prefix_and_vocal,
            src_h,
            mask_h,
            time_h,
            tok_h,
            x_buf,
            t_sin_buf,
            seq_buf,
            gdn_state,
            conv_dummy,
            ones_h,
            arena,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn predict_velocity_with_workspace(
        &self,
        ws: &mut DitWindowWorkspace,
        x_t_f32: &[f32],
        t: f32,
    ) -> DitResult<Vec<f32>> {
        let frames = ws.frames;
        let prefix_len = ws.prefix_len;
        let audio_start = ws.audio_start;
        let total_seq = ws.total_seq;
        let ch = self.cfg.latent_channels;
        let h = self.cfg.hidden_size;
        if x_t_f32.len() != frames.saturating_mul(ch) {
            return Err(DitError::Shape(format!(
                "x_t len {} != {frames} * {ch}",
                x_t_f32.len()
            )));
        }

        let conv_dim = self.cfg.gdn_conv_dim();
        let val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let q_tot = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_tot = self.cfg.num_kv_heads * self.cfg.head_dim;

        let x_bf16: Vec<bf16> = x_t_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let t_sin = sinusoid_timestep_f32(t, self.cfg.timestep_dim);
        ws.x_buf.write_slice(0, &x_bf16)?;
        ws.t_sin_buf.write_slice(0, &t_sin)?;
        ws.seq_buf.write_slice(0, &ws.prefix_and_vocal)?;

        ws.arena.reset();
        let target_h = ws.arena.alloc_elems::<bf16>(frames * h)?;
        let concat_4h = ws.arena.alloc_elems::<bf16>(frames * 4 * h)?;
        let t_h1 = ws.arena.alloc_elems::<bf16>(h)?;

        let norm_buf = ws.arena.alloc_elems::<bf16>(total_seq * h)?;
        let mixer_out = ws.arena.alloc_elems::<bf16>(total_seq * h)?;
        let qkv_buf = ws.arena.alloc_elems::<bf16>(total_seq * conv_dim)?;
        let mixed_buf = ws.arena.alloc_elems::<bf16>(total_seq * conv_dim)?;
        let z_buf = ws.arena.alloc_elems::<bf16>(total_seq * val_dim)?;
        let b_buf = ws
            .arena
            .alloc_elems::<bf16>(total_seq * self.cfg.gdn_num_v_heads)?;
        let a_buf = ws
            .arena
            .alloc_elems::<bf16>(total_seq * self.cfg.gdn_num_v_heads)?;
        let b_rev = ws
            .arena
            .alloc_elems::<bf16>(total_seq * self.cfg.gdn_num_v_heads)?;
        let a_rev = ws
            .arena
            .alloc_elems::<bf16>(total_seq * self.cfg.gdn_num_v_heads)?;
        let gdn_y_f32 = ws.arena.alloc_elems::<f32>(total_seq * val_dim)?;
        let gdn_y_unrev = ws.arena.alloc_elems::<f32>(total_seq * val_dim)?;
        let gdn_normed = ws.arena.alloc_elems::<bf16>(total_seq * val_dim)?;
        let wy_scratch = if total_seq >= 32 {
            let need = gdn_wy_scratch_bytes(
                total_seq,
                self.cfg.gdn_num_v_heads,
                self.cfg.gdn_head_k_dim,
                self.cfg.gdn_head_v_dim,
            );
            ws.arena.alloc(need).ok()
        } else {
            None
        };

        let q_gate_buf = ws.arena.alloc_elems::<bf16>(total_seq * 2 * q_tot)?;
        let q_buf = ws.arena.alloc_elems::<bf16>(total_seq * q_tot)?;
        let gate_buf = ws.arena.alloc_elems::<bf16>(total_seq * q_tot)?;
        let k_buf = ws.arena.alloc_elems::<bf16>(total_seq * kv_tot)?;
        let v_buf = ws.arena.alloc_elems::<bf16>(total_seq * kv_tot)?;
        let attn_out = ws.arena.alloc_elems::<bf16>(total_seq * q_tot)?;

        let ref_q_buf = ws.arena.alloc_elems::<bf16>(frames * h)?;
        let ref_delta = ws.arena.alloc_elems::<bf16>(frames * h)?;

        let mlp_gate_up = ws
            .arena
            .alloc_elems::<bf16>(total_seq * 2 * self.cfg.intermediate_size)?;
        let mlp_act = ws
            .arena
            .alloc_elems::<bf16>(total_seq * self.cfg.intermediate_size)?;

        let audio_proj_out = ws.arena.alloc_elems::<bf16>(frames * h)?;
        let flow_out_bf16 = ws.arena.alloc_elems::<bf16>(frames * ch)?;
        let flow_out_f32 = ws.arena.alloc_elems::<f32>(frames * ch)?;

        let t_slot = ws.seq_buf.subslice((prefix_len + 1) * h * 2, h * 2)?;
        let audio_slot = ws.seq_buf.subslice(audio_start * h * 2, frames * h * 2)?;

        let batch = self.ctx.begin_unretained_batch()?;

        // 1) Timestep MLP + Audio In-Context Packing (static src/mask/time/tok already
        //    precomputed!)
        encode_linear(
            &self.ctx,
            &batch,
            ws.t_sin_buf.as_slice(),
            &self.proj.t_mlp_0,
            t_h1,
            1,
        )?;
        encode_linear(
            &self.ctx,
            &batch,
            ws.x_buf.as_slice(),
            &self.proj.target_proj,
            target_h,
            frames,
        )?;
        encode_swiglu_bf16(&self.ctx, &batch, t_h1, ws.ones_h.as_slice(), t_h1, h)?;
        encode_dit_concat4_bf16(
            &self.ctx,
            &batch,
            target_h,
            ws.src_h.as_slice(),
            ws.mask_h.as_slice(),
            ws.time_h.as_slice(),
            concat_4h,
            frames,
            h,
        )?;
        encode_linear(&self.ctx, &batch, t_h1, &self.proj.t_mlp_2, t_slot, 1)?;
        encode_linear(
            &self.ctx,
            &batch,
            concat_4h,
            &self.proj.proj_in,
            audio_slot,
            frames,
        )?;
        encode_add_bf16(
            &self.ctx,
            &batch,
            audio_slot,
            ws.tok_h.as_slice(),
            audio_slot,
            frames * h,
        )?;

        // 2) 24-layer bidirectional tower (serial unretained batch, Chunkwise WY GDN, fused
        //    add+norm & gate+up)
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            match layer {
                DitLayer::Gdn(g) => {
                    let is_odd_reverse = layer_idx % 2 == 1;
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        ws.seq_buf.as_slice(),
                        g.input_layernorm.as_slice(),
                        norm_buf,
                        total_seq,
                        h,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &g.in_proj_qkv,
                        qkv_buf,
                        total_seq,
                    )?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_z, z_buf, total_seq)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_b, b_buf, total_seq)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_a, a_buf, total_seq)?;

                    encode_causal_conv1d_silu_bf16(
                        &self.ctx,
                        &batch,
                        qkv_buf,
                        g.conv1d_weight.as_slice(),
                        ws.conv_dummy.as_slice(),
                        mixed_buf,
                        CausalConv1dParams {
                            seq_len: total_seq,
                            channels: conv_dim,
                            kernel_size: self.cfg.gdn_conv_kernel,
                            has_state: false,
                            update_state: false,
                            reverse: is_odd_reverse,
                        },
                    )?;
                    let (b_scan, a_scan) = if is_odd_reverse {
                        encode_dit_reverse_rows_bf16(
                            &self.ctx,
                            &batch,
                            b_buf,
                            b_rev,
                            total_seq,
                            self.cfg.gdn_num_v_heads,
                        )?;
                        encode_dit_reverse_rows_bf16(
                            &self.ctx,
                            &batch,
                            a_buf,
                            a_rev,
                            total_seq,
                            self.cfg.gdn_num_v_heads,
                        )?;
                        (b_rev, a_rev)
                    } else {
                        (b_buf, a_buf)
                    };

                    encode_gdn_chunkwise_wy_f32(
                        &self.ctx,
                        &batch,
                        mixed_buf,
                        b_scan,
                        a_scan,
                        g.a_log_f32.as_slice(),
                        g.dt_bias_f32.as_slice(),
                        ws.gdn_state.as_slice(),
                        gdn_y_f32,
                        wy_scratch,
                        GdnScanParams {
                            seq_len: total_seq,
                            commit_len: 0,
                            num_k_heads: self.cfg.gdn_num_k_heads,
                            num_v_heads: self.cfg.gdn_num_v_heads,
                            head_k_dim: self.cfg.gdn_head_k_dim,
                            head_v_dim: self.cfg.gdn_head_v_dim,
                        },
                    )?;

                    let y_for_norm = if is_odd_reverse {
                        encode_dit_reverse_rows_f32(
                            &self.ctx,
                            &batch,
                            gdn_y_f32,
                            gdn_y_unrev,
                            total_seq,
                            val_dim,
                        )?;
                        gdn_y_unrev
                    } else {
                        gdn_y_f32
                    };

                    encode_rmsnorm_gated_bf16(
                        &self.ctx,
                        &batch,
                        y_for_norm,
                        z_buf,
                        g.norm_weight.as_slice(),
                        gdn_normed,
                        total_seq * self.cfg.gdn_num_v_heads,
                        self.cfg.gdn_head_v_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_linear(
                        &self.ctx,
                        &batch,
                        gdn_normed,
                        &g.out_proj,
                        mixer_out,
                        total_seq,
                    )?;

                    if let Some(refiner) = &g.refiner {
                        let q_dim = self.cfg.gdn_num_k_heads * self.cfg.gdn_head_k_dim;
                        encode_dit_extract_gdn_audio_q_bf16(
                            &self.ctx,
                            &batch,
                            mixed_buf,
                            ref_q_buf,
                            total_seq,
                            conv_dim,
                            q_dim,
                            audio_start,
                            frames,
                            is_odd_reverse,
                        )?;
                        #[allow(clippy::cast_precision_loss)]
                        let ref_scale = 1.0f32 / (self.cfg.gdn_head_k_dim as f32).sqrt();
                        encode_sdpa_gqa_gated_bf16(
                            &self.ctx,
                            &batch,
                            ref_q_buf,
                            refiner.key.as_slice(),
                            refiner.value.as_slice(),
                            None,
                            ref_delta,
                            SdpaParams {
                                l_q: frames,
                                l_k: self.cfg.refiner_slots,
                                num_q_heads: self.cfg.gdn_num_k_heads,
                                num_kv_heads: self.cfg.gdn_num_k_heads,
                                head_dim: self.cfg.gdn_head_k_dim,
                                scale: ref_scale,
                                is_causal: false,
                                q_offset: 0,
                            },
                        )?;
                        encode_dit_refiner_add_bf16(
                            &self.ctx,
                            &batch,
                            mixer_out,
                            ref_delta,
                            audio_start,
                            frames,
                            h,
                            refiner.scale,
                        )?;
                    }

                    encode_add_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        ws.seq_buf.as_slice(),
                        mixer_out,
                        g.post_layernorm.as_slice(),
                        ws.seq_buf.as_slice(),
                        norm_buf,
                        total_seq,
                        h,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &g.mlp_gate_up,
                        mlp_gate_up,
                        total_seq,
                    )?;
                    encode_swiglu_split_bf16(
                        &self.ctx,
                        &batch,
                        mlp_gate_up,
                        mlp_act,
                        total_seq,
                        self.cfg.intermediate_size,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        mlp_act,
                        &g.mlp_down,
                        mixer_out,
                        total_seq,
                    )?;
                    encode_add_bf16(
                        &self.ctx,
                        &batch,
                        ws.seq_buf.as_slice(),
                        mixer_out,
                        ws.seq_buf.as_slice(),
                        total_seq * h,
                    )?;
                }
                DitLayer::FullAttn(a) => {
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        ws.seq_buf.as_slice(),
                        a.input_layernorm.as_slice(),
                        norm_buf,
                        total_seq,
                        h,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_linear(
                        &self.ctx, &batch, norm_buf, &a.q_proj, q_gate_buf, total_seq,
                    )?;
                    encode_linear(&self.ctx, &batch, norm_buf, &a.k_proj, k_buf, total_seq)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &a.v_proj, v_buf, total_seq)?;

                    encode_split_q_gate_bf16(
                        &self.ctx,
                        &batch,
                        q_gate_buf,
                        q_buf,
                        gate_buf,
                        total_seq,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                    )?;

                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        q_buf,
                        a.q_norm.as_slice(),
                        q_buf,
                        total_seq * self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        k_buf,
                        a.k_norm.as_slice(),
                        k_buf,
                        total_seq * self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_partial_rope_bf16(
                        &self.ctx,
                        &batch,
                        q_buf,
                        total_seq,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rotary_dim,
                        0,
                        self.cfg.rope_theta,
                    )?;
                    encode_partial_rope_bf16(
                        &self.ctx,
                        &batch,
                        k_buf,
                        total_seq,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.rotary_dim,
                        0,
                        self.cfg.rope_theta,
                    )?;

                    #[allow(clippy::cast_precision_loss)]
                    let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
                    encode_sdpa_gqa_gated_bf16(
                        &self.ctx,
                        &batch,
                        q_buf,
                        k_buf,
                        v_buf,
                        Some(gate_buf),
                        attn_out,
                        SdpaParams {
                            l_q: total_seq,
                            l_k: total_seq,
                            num_q_heads: self.cfg.num_q_heads,
                            num_kv_heads: self.cfg.num_kv_heads,
                            head_dim: self.cfg.head_dim,
                            scale,
                            is_causal: false,
                            q_offset: 0,
                        },
                    )?;

                    encode_linear(&self.ctx, &batch, attn_out, &a.o_proj, mixer_out, total_seq)?;

                    if let Some(refiner) = &a.refiner {
                        encode_dit_extract_gdn_audio_q_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            ref_q_buf,
                            total_seq,
                            q_tot,
                            q_tot,
                            audio_start,
                            frames,
                            false,
                        )?;
                        encode_sdpa_gqa_gated_bf16(
                            &self.ctx,
                            &batch,
                            ref_q_buf,
                            refiner.key.as_slice(),
                            refiner.value.as_slice(),
                            None,
                            ref_delta,
                            SdpaParams {
                                l_q: frames,
                                l_k: self.cfg.refiner_slots,
                                num_q_heads: self.cfg.num_q_heads,
                                num_kv_heads: self.cfg.num_q_heads,
                                head_dim: self.cfg.head_dim,
                                scale,
                                is_causal: false,
                                q_offset: 0,
                            },
                        )?;
                        encode_dit_refiner_add_bf16(
                            &self.ctx,
                            &batch,
                            mixer_out,
                            ref_delta,
                            audio_start,
                            frames,
                            h,
                            refiner.scale,
                        )?;
                    }

                    encode_add_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        ws.seq_buf.as_slice(),
                        mixer_out,
                        a.post_layernorm.as_slice(),
                        ws.seq_buf.as_slice(),
                        norm_buf,
                        total_seq,
                        h,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &a.mlp_gate_up,
                        mlp_gate_up,
                        total_seq,
                    )?;
                    encode_swiglu_split_bf16(
                        &self.ctx,
                        &batch,
                        mlp_gate_up,
                        mlp_act,
                        total_seq,
                        self.cfg.intermediate_size,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        mlp_act,
                        &a.mlp_down,
                        mixer_out,
                        total_seq,
                    )?;
                    encode_add_bf16(
                        &self.ctx,
                        &batch,
                        ws.seq_buf.as_slice(),
                        mixer_out,
                        ws.seq_buf.as_slice(),
                        total_seq * h,
                    )?;
                }
            }
        }

        // 3) Output head on audio slice only: final_norm -> proj_out -> flow_head -> FP32
        encode_rmsnorm_offset_bf16(
            &self.ctx,
            &batch,
            audio_slot,
            self.proj.final_norm.as_slice(),
            audio_slot,
            frames,
            h,
            self.cfg.rms_norm_eps,
        )?;
        encode_linear(
            &self.ctx,
            &batch,
            audio_slot,
            &self.proj.proj_out,
            audio_proj_out,
            frames,
        )?;
        encode_linear(
            &self.ctx,
            &batch,
            audio_proj_out,
            &self.proj.flow_head,
            flow_out_bf16,
            frames,
        )?;
        encode_bf16_to_f32(&self.ctx, &batch, flow_out_bf16, flow_out_f32, frames * ch)?;
        batch.commit_and_wait()?;

        Ok(flow_out_f32.read_vec::<f32>(frames * ch)?)
    }

    /// Generates an audio latent window `[frames, latent_channels]` using Threefry2x32 noise and
    /// the 15-step (16-NFE) AB3 flow-matching ODE solver.
    ///
    /// # Errors
    /// Returns [`DitError`] on invalid inputs or GPU failure.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_window(
        &self,
        music_tokens: &[u32],
        prefix_cond: &[bf16],
        prefix_len: usize,
        seed: u64,
        steps: Option<usize>,
        shift: f32,
        full_context: bool,
        continuation: Option<OverlapContinuation<'_>>,
    ) -> DitResult<Vec<f32>> {
        self.generate_window_with_progress(
            music_tokens,
            prefix_cond,
            prefix_len,
            seed,
            steps,
            shift,
            full_context,
            continuation,
            |_, _| Ok(()),
        )
    }

    /// Generates an audio latent window `[frames, latent_channels]` like [`Self::generate_window`]
    /// while invoking `on_step(completed_step, total_steps)` after each ODE step (`1..=steps`).
    ///
    /// # Errors
    /// Returns [`DitError`] on invalid inputs, cancellation via `on_step`, or GPU failure.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_window_with_progress<P>(
        &self,
        music_tokens: &[u32],
        prefix_cond: &[bf16],
        prefix_len: usize,
        seed: u64,
        steps: Option<usize>,
        shift: f32,
        full_context: bool,
        continuation: Option<OverlapContinuation<'_>>,
        on_step: P,
    ) -> DitResult<Vec<f32>>
    where
        P: FnMut(usize, usize) -> DitResult<()>,
    {
        let frames = music_tokens.len();
        let ch = self.cfg.latent_channels;
        // Upstream `dit.py:324, 330`: streaming windows draw noise with `WINDOW_FRAMES` (768) rows
        // and slice `..frames`, matching Threefry2x32's `c_hi = idx + half` counter.
        let noise_rows = if full_context || frames > WINDOW_FRAMES {
            frames
        } else {
            WINDOW_FRAMES
        };
        let full_noise = seeded_noise(noise_rows, seed);
        let init_noise = if full_noise.len() >= frames * ch {
            full_noise
                .get(..frames * ch)
                .map_or_default(ToOwned::to_owned)
        } else {
            return Err(DitError::Shape(
                "noise buffer shorter than frames*ch".to_owned(),
            ));
        };
        let n_steps = steps.unwrap_or(DEFAULT_AB3_STEPS);
        tracing::trace!(
            frames,
            n_steps,
            shift,
            "running DiT AB3 flow-matching window"
        );

        let mut ws = self.prepare_window_workspace(music_tokens, prefix_cond, prefix_len)?;
        let _ = integrate_ab3::<fn(&[f32], f32) -> DitResult<Vec<f32>>>;
        integrate_ab3_with_progress(
            &init_noise,
            n_steps,
            shift,
            continuation,
            |x_t, t| self.predict_velocity_with_workspace(&mut ws, x_t, t),
            on_step,
        )
    }
}

/// Pre-allocated per-window DiT workspace reused across all 16 AB3 ODE NFE steps so static
/// conditioning (`src_h`, `mask_h`, `time_h`, `tok_h`) and scratch arenas are allocated once.
struct DitWindowWorkspace {
    frames: usize,
    prefix_len: usize,
    audio_start: usize,
    total_seq: usize,
    prefix_and_vocal: Vec<bf16>,
    src_h: MetalBuffer,
    mask_h: MetalBuffer,
    time_h: MetalBuffer,
    tok_h: MetalBuffer,
    x_buf: MetalBuffer,
    t_sin_buf: MetalBuffer,
    seq_buf: MetalBuffer,
    gdn_state: MetalBuffer,
    conv_dummy: MetalBuffer,
    ones_h: MetalBuffer,
    arena: ScratchArena,
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
mod tests {
    use super::*;

    fn bf16_buf(ctx: &MetalContext, n: usize, scale: f32) -> MetalBuffer {
        let v: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).unwrap_or_else(|_| unreachable!())
    }

    fn linear(ctx: &MetalContext, out_f: usize, in_f: usize) -> LinearWeight {
        LinearWeight::Bf16 {
            weight: bf16_buf(ctx, out_f * in_f, 0.015),
            bias: None,
            in_features: in_f,
            out_features: out_f,
        }
    }

    #[test]
    fn test_should_format_upstream_dit_text_encoder_prompts() {
        let p = format_dit_prompt_text("Warm piano", Some(110), Some("4"), Some("C major"), 120);
        assert!(p.contains("- bpm: 110\n"));
        assert!(p.contains("- duration: 120 seconds\n<|endoftext|>\n"));
        let l = format_dit_lyrics_text(None, "[Instrumental]");
        assert!(l.starts_with("# Languages\nzxx\n"));
        assert!(l.ends_with("<|endoftext|>\n"));
    }

    #[test]
    fn test_should_run_synthetic_dit_ab3_window_with_refiner_on_metal() {
        let ctx = Arc::new(MetalContext::new().unwrap_or_else(|_| unreachable!()));
        // Mini 4-layer DiT (layers 0,1,2 GDN with odd layer 1 reversed + layer 3 FullAttn;
        // layers 2 & 3 carry Audio Refiner!)
        let cfg = DitTowerConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 4,
            full_attention_interval: 4,
            latent_channels: 16,
            timestep_dim: 32,
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000_000.0,
            gdn_num_k_heads: 2,
            gdn_num_v_heads: 2,
            gdn_head_k_dim: 32,
            gdn_head_v_dim: 32,
            gdn_conv_kernel: 4,
            refiner_slots: 4,
            rms_norm_eps: 1e-6,
        };
        let conv_dim = cfg.gdn_conv_dim();
        let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
        let q_tot = cfg.num_q_heads * cfg.head_dim;
        let kv_tot = cfg.num_kv_heads * cfg.head_dim;

        let mut layers = Vec::new();
        for i in 0..cfg.num_layers {
            let refiner = if i >= 2 {
                Some(AudioRefinerWeights {
                    key: bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, 0.02),
                    value: bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, 0.02),
                    scale: 0.25,
                })
            } else {
                None
            };
            if cfg.is_full_attention(i) {
                layers.push(DitLayer::FullAttn(DitFullAttnLayer {
                    input_layernorm: bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    q_proj: linear(&ctx, 2 * q_tot, cfg.hidden_size),
                    k_proj: linear(&ctx, kv_tot, cfg.hidden_size),
                    v_proj: linear(&ctx, kv_tot, cfg.hidden_size),
                    q_norm: bf16_buf(&ctx, cfg.head_dim, 0.01),
                    k_norm: bf16_buf(&ctx, cfg.head_dim, 0.01),
                    o_proj: linear(&ctx, cfg.hidden_size, q_tot),
                    refiner,
                    post_layernorm: bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    mlp_gate_up: linear(&ctx, 2 * cfg.intermediate_size, cfg.hidden_size),
                    mlp_down: linear(&ctx, cfg.hidden_size, cfg.intermediate_size),
                }));
            } else {
                layers.push(DitLayer::Gdn(DitGdnLayer {
                    input_layernorm: bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    in_proj_qkv: linear(&ctx, conv_dim, cfg.hidden_size),
                    in_proj_z: linear(&ctx, val_dim, cfg.hidden_size),
                    in_proj_b: linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size),
                    in_proj_a: linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size),
                    conv1d_weight: bf16_buf(&ctx, conv_dim * cfg.gdn_conv_kernel, 0.05),
                    a_log_f32: ctx
                        .buffer_from_slice(&vec![-1.0f32; cfg.gdn_num_v_heads])
                        .unwrap_or_else(|_| unreachable!()),
                    dt_bias_f32: ctx
                        .buffer_from_slice(&vec![0.2f32; cfg.gdn_num_v_heads])
                        .unwrap_or_else(|_| unreachable!()),
                    norm_weight: ctx
                        .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                        .unwrap_or_else(|_| unreachable!()),
                    out_proj: linear(&ctx, cfg.hidden_size, val_dim),
                    refiner,
                    post_layernorm: bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    mlp_gate_up: linear(&ctx, 2 * cfg.intermediate_size, cfg.hidden_size),
                    mlp_down: linear(&ctx, cfg.hidden_size, cfg.intermediate_size),
                }));
            }
        }

        let proj = DitProjections {
            target_proj: linear(&ctx, cfg.hidden_size, cfg.latent_channels),
            src_proj: linear(&ctx, cfg.hidden_size, cfg.latent_channels),
            proj_in: linear(&ctx, cfg.hidden_size, 4 * cfg.hidden_size),
            music_token_embed: bf16_buf(&ctx, 64 * 32, 0.02),
            music_vocab_size: 64,
            music_embed_dim: 32,
            music_token_proj: linear(&ctx, cfg.hidden_size, 32),
            mask_embed: bf16_buf(&ctx, 2 * cfg.hidden_size, 0.02),
            time_embed: bf16_buf(&ctx, 16 * cfg.hidden_size, 0.02),
            time_embed_rows: 16,
            silence_frame: vec![bf16::ZERO; cfg.latent_channels],
            t_mlp_0: linear(&ctx, cfg.hidden_size, cfg.timestep_dim),
            t_mlp_2: linear(&ctx, cfg.hidden_size, cfg.hidden_size),
            null_vocal_token: vec![bf16::from_f32(0.1); cfg.hidden_size],
            final_norm: bf16_buf(&ctx, cfg.hidden_size, 0.01),
            proj_out: linear(&ctx, cfg.hidden_size, cfg.hidden_size),
            flow_head: linear(&ctx, cfg.latent_channels, cfg.hidden_size),
        };

        let model = DitModel::from_parts(ctx, cfg, proj, layers);
        assert!(model.is_ok());
        if let Ok(model) = model {
            let tokens = vec![1u32, 5, 12, 3, 8, 2];
            let prefix = vec![bf16::from_f32(0.05); 3 * cfg.hidden_size];
            let out = model.generate_window(&tokens, &prefix, 3, 42, Some(3), 1.0, false, None);
            assert!(out.is_ok());
            if let Ok(latents) = out {
                assert_eq!(latents.len(), tokens.len() * cfg.latent_channels);
                assert!(latents.iter().all(|v| v.is_finite()));
            }
        }
    }
}
