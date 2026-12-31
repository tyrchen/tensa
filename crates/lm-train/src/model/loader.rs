//! HuggingFace checkpoint loading for [`CausalLmModel`] in BF16 or fused Q4/Q8 QLoRA precision.
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use half::bf16;
use tensa_core::DeviceKind;
use tensa_ops::TrainBackend;
use tokenizers::Tokenizer;

use super::{
    CausalLmModel,
    sharded::{ShardedSafeTensors, upload_bf16_bytes, upload_bf16_scaled, upload_norm_bf16},
    weights::{BaseQuantMode, CausalDecoderLayer},
};
use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
    template::ChatTemplate,
};

impl<B: TrainBackend> CausalLmModel<B> {
    /// Loads a HuggingFace dense Causal LM checkpoint (`qwen2` / `qwen3` / `llama` / `mistral`)
    /// from `model_dir` in BF16 or fused Q4/Q8 QLoRA precision.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing/invalid config, tokenizer, or safetensors weights.
    pub fn load_with_quant(
        dev: Arc<B>,
        model_dir: &Path,
        quant_mode: BaseQuantMode,
    ) -> Result<Self> {
        let config = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
        let base_est = crate::plan::estimate_training_plan(
            &config,
            &crate::plan::TrainPlanRequest {
                mode: crate::plan::TrainPlanMode::Sft,
                quant: quant_mode,
                rank: 0,
                targets: Vec::new(),
                layer_range: None,
                optim_8bit: false,
                num_examples: 1,
                epochs: 1,
                batch_size: 1,
                micro_batch: 1,
                max_seq_len: 128,
                group_size: 1,
                cartridge_slots: 0,
                router_layers: 0,
                local_vram_budget_bytes: 0,
            },
        )
        .map_or(0, |p| p.base_model_bytes as u64);
        let _load_reservation = tensa_core::SafetensorsRepo::preflight_bytes(
            dev.as_ref(),
            base_est,
            "lm-train::CausalLmModel::load_with_quant",
        )?;
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer =
            Tokenizer::from_file(&tok_path).map_err(|e| LmTrainError::Tokenizer(e.to_string()))?;
        let chat_template = ChatTemplate::load_from_dir(model_dir);
        let ops = dev.load_train_ops()?;
        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        let dummy_bias = dev.device_buffer_from_slice(&[bf16::ZERO; 4])?;

        let st = ShardedSafeTensors::open(model_dir)?;
        let d = config.hidden_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let hd = config.head_dim;
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;
        let unit_offset = config.rmsnorm_unit_offset();
        let embed_scale = config.embed_scale();

        let model_prefix = if st.contains("language_model.model.embed_tokens.weight")
            || st.is_mlx_quantized("language_model.model.embed_tokens")
        {
            "language_model.model"
        } else {
            "model"
        };
        let lm_head_prefix = if model_prefix == "language_model.model"
            && (st.contains("language_model.lm_head.weight")
                || st.is_mlx_quantized("language_model.lm_head"))
        {
            "language_model.lm_head"
        } else {
            "lm_head"
        };

        let embed_bytes =
            st.load_bf16_or_dequant_mlx(&format!("{model_prefix}.embed_tokens"), vocab, d)?;
        let embed_tokens = if (embed_scale - 1.0).abs() > f32::EPSILON {
            upload_bf16_scaled(dev.as_ref(), &embed_bytes, embed_scale)?
        } else {
            upload_bf16_bytes(dev.as_ref(), &embed_bytes)?
        };
        let norm_bytes = st.load_bf16_bytes(&format!("{model_prefix}.norm.weight"), &[d])?;
        let final_norm = upload_norm_bf16(dev.as_ref(), &norm_bytes, unit_offset)?;

        let lm_head = if !config.tie_word_embeddings
            && (st.contains(&format!("{lm_head_prefix}.weight"))
                || st.is_mlx_quantized(lm_head_prefix))
        {
            let lh_bytes = st.load_bf16_or_dequant_mlx(lm_head_prefix, vocab, d)?;
            Some(upload_bf16_bytes(dev.as_ref(), &lh_bytes)?)
        } else if (embed_scale - 1.0).abs() > f32::EPSILON {
            // Keep unscaled tied weights for `lm_head` while `embed_tokens` stays pre-scaled by
            // `sqrt(hidden_size)` for Gemma families.
            Some(upload_bf16_bytes(dev.as_ref(), &embed_bytes)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let n_layers = config.num_hidden_layers;
        for l in 0..n_layers {
            let p = format!("{model_prefix}.layers.{l}");
            let input_layernorm = upload_norm_bf16(
                dev.as_ref(),
                &st.load_bf16_bytes(&format!("{p}.input_layernorm.weight"), &[d])?,
                unit_offset,
            )?;
            let q_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.q_proj"),
                q_dim,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "q_proj"),
            )?;
            let k_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "k_proj"),
            )?;
            let v_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "v_proj"),
            )?;
            let o_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.o_proj"),
                d,
                q_dim,
                quant_mode.resolve_for_layer(l, n_layers, "o_proj"),
            )?;

            let q_bias_name = format!("{p}.self_attn.q_proj.bias");
            let q_bias = if st.contains(&q_bias_name) {
                Some(upload_bf16_bytes(
                    dev.as_ref(),
                    &st.load_bf16_bytes(&q_bias_name, &[q_dim])?,
                )?)
            } else {
                None
            };
            let k_bias_name = format!("{p}.self_attn.k_proj.bias");
            let k_bias = if st.contains(&k_bias_name) {
                Some(upload_bf16_bytes(
                    dev.as_ref(),
                    &st.load_bf16_bytes(&k_bias_name, &[kv_dim])?,
                )?)
            } else {
                None
            };
            let v_bias_name = format!("{p}.self_attn.v_proj.bias");
            let v_bias = if st.contains(&v_bias_name) {
                Some(upload_bf16_bytes(
                    dev.as_ref(),
                    &st.load_bf16_bytes(&v_bias_name, &[kv_dim])?,
                )?)
            } else {
                None
            };

            let q_norm_candidates = [
                format!("{p}.self_attn.q_norm.weight"),
                format!("{p}.self_attn.query_layernorm.weight"),
            ];
            let q_norm = if let Some(name) = q_norm_candidates.iter().find(|n| st.contains(n)) {
                Some(upload_norm_bf16(
                    dev.as_ref(),
                    &st.load_bf16_bytes(name, &[hd])?,
                    unit_offset,
                )?)
            } else {
                None
            };
            let k_norm_candidates = [
                format!("{p}.self_attn.k_norm.weight"),
                format!("{p}.self_attn.key_layernorm.weight"),
            ];
            let k_norm = if let Some(name) = k_norm_candidates.iter().find(|n| st.contains(n)) {
                Some(upload_norm_bf16(
                    dev.as_ref(),
                    &st.load_bf16_bytes(name, &[hd])?,
                    unit_offset,
                )?)
            } else {
                None
            };

            let pre_ffn_name = format!("{p}.pre_feedforward_layernorm.weight");
            let post_ffn_name = format!("{p}.post_feedforward_layernorm.weight");
            let post_attn_name = format!("{p}.post_attention_layernorm.weight");
            let (post_attention_subnorm, post_attention_layernorm, post_feedforward_layernorm) =
                if st.contains(&pre_ffn_name) {
                    let sub = Some(upload_norm_bf16(
                        dev.as_ref(),
                        &st.load_bf16_bytes(&post_attn_name, &[d])?,
                        unit_offset,
                    )?);
                    let pre_ffn = upload_norm_bf16(
                        dev.as_ref(),
                        &st.load_bf16_bytes(&pre_ffn_name, &[d])?,
                        unit_offset,
                    )?;
                    let post_ffn = if st.contains(&post_ffn_name) {
                        Some(upload_norm_bf16(
                            dev.as_ref(),
                            &st.load_bf16_bytes(&post_ffn_name, &[d])?,
                            unit_offset,
                        )?)
                    } else {
                        None
                    };
                    (sub, pre_ffn, post_ffn)
                } else {
                    let pre_ffn = upload_norm_bf16(
                        dev.as_ref(),
                        &st.load_bf16_bytes(&post_attn_name, &[d])?,
                        unit_offset,
                    )?;
                    (None, pre_ffn, None)
                };

            let gate_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.mlp.gate_proj"),
                inter,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "gate_proj"),
            )?;
            let up_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.mlp.up_proj"),
                inter,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "up_proj"),
            )?;
            let down_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.mlp.down_proj"),
                d,
                inter,
                quant_mode.resolve_for_layer(l, n_layers, "down_proj"),
            )?;

            layers.push(CausalDecoderLayer {
                input_layernorm,
                q_proj,
                q_bias,
                q_norm,
                k_proj,
                k_bias,
                k_norm,
                v_proj,
                v_bias,
                o_proj,
                post_attention_subnorm,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
                post_feedforward_layernorm,
            });
        }

        Ok(Self {
            dev,
            ops,
            is_cuda,
            dummy_bias,
            config,
            tokenizer,
            chat_template,
            source_dir: Some(model_dir.to_path_buf()),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Loads a BF16 dense Causal LM checkpoint from `model_dir`.
    ///
    /// # Errors
    ///
    /// Propagates model loading errors.
    pub fn load(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        Self::load_with_quant(dev, model_dir, BaseQuantMode::Bf16)
    }
}
