//! GGUF header metadata compiler for [`super::DecoderBlueprint`] (enables zero-`config.json`
//! loading of standard GGUF checkpoints across Llama, Mistral, Qwen2/3/3-MoE, Mixtral, GLM-4,
//! and Gemma 2/3).
#![forbid(unsafe_code)]

use tensa_core::GgufRepo;

use super::spec::{
    ChannelMixerSpec, DecoderBlueprint, DecoderFamily, LayerBlueprint, MoeRouterSpec, NormSpec,
    PosEncodingSpec, TokenMixerSpec,
};
use crate::{
    error::{ModelKitError, Result},
    transformer::NormPlacement,
};

fn req_usize(repo: &GgufRepo, arch: &str, suffix: &str) -> Result<usize> {
    let key = format!("{arch}.{suffix}");
    let val = repo
        .get_u64(&key)
        .ok_or_else(|| ModelKitError::InvalidConfig(format!("GGUF missing metadata `{key}`")))?;
    usize::try_from(val)
        .map_err(|_| ModelKitError::InvalidConfig(format!("GGUF `{key}` exceeds usize")))
}

fn opt_usize(repo: &GgufRepo, arch: &str, suffix: &str) -> Option<usize> {
    let key = format!("{arch}.{suffix}");
    repo.get_u64(&key).and_then(|v| usize::try_from(v).ok())
}

fn opt_f32(repo: &GgufRepo, arch: &str, suffix: &str) -> Option<f32> {
    let key = format!("{arch}.{suffix}");
    repo.get_f32(&key)
}

/// Compiles a [`DecoderBlueprint`] directly from parsed [`GgufRepo`] header metadata without
/// requiring a sidecar Hugging Face `config.json`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidConfig`] on unsupported `general.architecture`, missing
/// required geometry keys, or failed blueprint validation.
pub(crate) fn from_gguf_repo(repo: &GgufRepo) -> Result<DecoderBlueprint> {
    let arch_raw = repo.architecture().ok_or_else(|| {
        ModelKitError::InvalidConfig("GGUF missing `general.architecture` metadata".to_owned())
    })?;
    let arch = arch_raw.trim().to_ascii_lowercase();
    let family = match arch.as_str() {
        "llama" => DecoderFamily::Llama,
        "mistral" => DecoderFamily::Mistral,
        "qwen2" => DecoderFamily::Qwen2,
        "qwen3" => DecoderFamily::Qwen3,
        "qwen3moe" | "qwen2moe" => DecoderFamily::Qwen3Moe,
        "mixtral" => DecoderFamily::Mixtral,
        "glm4" | "chatglm" => DecoderFamily::Glm4,
        "gemma2" => DecoderFamily::Gemma2,
        "gemma3" => DecoderFamily::Gemma3,
        other => {
            return Err(ModelKitError::InvalidConfig(format!(
                "unsupported GGUF decoder architecture `{other}`"
            )));
        }
    };

    let hidden_size = req_usize(repo, &arch, "embedding_length")?;
    let num_layers = req_usize(repo, &arch, "block_count")?;
    let num_heads = req_usize(repo, &arch, "attention.head_count")?;
    let num_kv_heads = opt_usize(repo, &arch, "attention.head_count_kv").unwrap_or(num_heads);
    let head_dim = opt_usize(repo, &arch, "attention.key_length")
        .unwrap_or_else(|| hidden_size.checked_div(num_heads).unwrap_or(0));
    let max_position_embeddings = opt_usize(repo, &arch, "context_length").unwrap_or(32_768);
    let vocab_size = opt_usize(repo, &arch, "vocab_size")
        .or_else(|| {
            repo.meta("token_embd.weight")
                .and_then(|m| m.row_major_shape().first().copied())
        })
        .ok_or_else(|| {
            ModelKitError::InvalidConfig("GGUF missing vocab_size and token_embd.weight".to_owned())
        })?;
    let eps = opt_f32(repo, &arch, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
    let rope_theta = opt_f32(repo, &arch, "rope.freq_base").unwrap_or(match family {
        DecoderFamily::Qwen2 | DecoderFamily::Qwen3 | DecoderFamily::Qwen3Moe => 1_000_000.0,
        _ => 10_000.0,
    });
    let rope_dim_count = opt_usize(repo, &arch, "rope.dimension_count");
    let partial_rotary_factor = match rope_dim_count {
        Some(rd) if head_dim > 0 && rd < head_dim => {
            #[allow(clippy::cast_precision_loss)]
            {
                (rd as f32) / (head_dim as f32)
            }
        }
        _ if family == DecoderFamily::Glm4 => 0.5,
        _ => 1.0,
    };
    let interleaved = family == DecoderFamily::Glm4;

    let is_gemma = matches!(family, DecoderFamily::Gemma2 | DecoderFamily::Gemma3);
    let norm = if is_gemma {
        NormSpec::RmsNormPlusOne { eps }
    } else {
        NormSpec::RmsNorm { eps }
    };
    let norm_placement = if is_gemma {
        NormPlacement::PreAndPostNorm
    } else {
        NormPlacement::PreNorm
    };
    #[allow(clippy::cast_precision_loss)]
    let embed_scale = if is_gemma {
        (hidden_size as f32).sqrt()
    } else {
        1.0
    };
    #[allow(clippy::cast_precision_loss)]
    let attn_scale = 1.0 / (head_dim.max(1) as f32).sqrt();
    let sliding_window = opt_usize(repo, &arch, "attention.sliding_window");
    let final_logit_softcap = opt_f32(repo, &arch, "final_logit_softcapping");
    let attn_logit_softcap = opt_f32(repo, &arch, "attn_logit_softcapping");

    let qk_norm = matches!(
        family,
        DecoderFamily::Qwen3 | DecoderFamily::Qwen3Moe | DecoderFamily::Gemma3
    ) || repo.contains("blk.0.attn_q_norm.weight");
    let qkv_bias = matches!(family, DecoderFamily::Qwen2 | DecoderFamily::Glm4)
        || repo.contains("blk.0.attn_q.bias");
    let o_bias = repo.contains("blk.0.attn_output.bias");

    let dense_inter = opt_usize(repo, &arch, "feed_forward_length").unwrap_or(hidden_size * 4);
    let num_experts = opt_usize(repo, &arch, "expert_count");
    let top_k = opt_usize(repo, &arch, "expert_used_count").unwrap_or(2);
    let moe_inter = opt_usize(repo, &arch, "expert_feed_forward_length").unwrap_or(dense_inter);
    let shared_inter = opt_usize(repo, &arch, "expert_shared_feed_forward_length");

    let mut layers = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        let use_sliding = match (family, sliding_window) {
            (DecoderFamily::Gemma2, Some(w)) if layer_idx.is_multiple_of(2) => Some(w),
            (DecoderFamily::Gemma3, Some(w)) if !(layer_idx + 1).is_multiple_of(6) => Some(w),
            (DecoderFamily::Mistral | DecoderFamily::Mixtral, Some(w)) => Some(w),
            _ => None,
        };
        let token_mixer = match use_sliding {
            Some(window_size) => TokenMixerSpec::SlidingWindow {
                num_heads,
                num_kv_heads,
                head_dim,
                window_size,
                qkv_bias,
                o_bias,
                qk_norm,
                attn_scale,
                attn_logit_softcap,
            },
            None => TokenMixerSpec::Gqa {
                num_heads,
                num_kv_heads,
                head_dim,
                qkv_bias,
                o_bias,
                qk_norm,
                attn_scale,
                attn_logit_softcap,
            },
        };
        let is_moe_layer = num_experts.is_some_and(|e| e > 0)
            && repo.contains(&format!("blk.{layer_idx}.ffn_gate_inp.weight"));
        let channel_mixer = if is_moe_layer {
            ChannelMixerSpec::SparseMoe {
                num_experts: num_experts.unwrap_or(0),
                top_k,
                expert_intermediate_size: moe_inter,
                shared_expert_intermediate_size: shared_inter,
                router: MoeRouterSpec::Softmax {
                    norm_topk_prob: true,
                },
            }
        } else if is_gemma {
            ChannelMixerSpec::DenseGeGlu {
                intermediate_size: dense_inter,
            }
        } else {
            ChannelMixerSpec::DenseSwiGlu {
                intermediate_size: dense_inter,
            }
        };
        layers.push(LayerBlueprint {
            layer_idx,
            norm,
            norm_placement,
            pos_encoding: PosEncodingSpec::Rope {
                theta: rope_theta,
                partial_rotary_factor,
                interleaved,
            },
            token_mixer,
            channel_mixer,
        });
    }

    let tie_word_embeddings = !repo.contains("output.weight") && !repo.contains("lm_head.weight");
    let bos_token_id = repo.get_u32("tokenizer.ggml.bos_token_id");
    let mut eos_token_ids = Vec::new();
    if let Some(eos) = repo.get_u32("tokenizer.ggml.eos_token_id") {
        eos_token_ids.push(eos);
    }

    let bp = DecoderBlueprint {
        family,
        model_type: arch,
        vocab_size,
        hidden_size,
        max_position_embeddings,
        embed_scale,
        final_norm: norm,
        tie_word_embeddings,
        final_logit_softcap,
        bos_token_id,
        eos_token_ids,
        layers,
    };
    bp.validate()?;
    Ok(bp)
}
