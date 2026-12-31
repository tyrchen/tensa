//! Zero-overhead offline in-place PEFT LoRA adapter fusion onto a BF16 [`CausalLmModel`].
#![forbid(unsafe_code)]

use std::path::Path;

use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::TrainBackend;

use super::{
    CausalLmModel,
    sharded::{decode_bf16_bytes, upload_bf16_bytes},
};
use crate::error::{LmTrainError, Result};

impl<B: TrainBackend> CausalLmModel<B> {
    /// Fuses a standard HuggingFace PEFT LoRA adapter (`adapter_config.json` +
    /// `adapter_model.safetensors`, optional BLAKE3 check via `manifest.json`) in-place into this
    /// BF16 base model in ONE GPU command batch (0% inference overhead).
    ///
    /// Returns the number of fused `(lora_A, lora_B)` projection pairs.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid adapter files, checksum mismatch, shape mismatch, or
    /// quantized base weights.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn apply_peft_adapter(&self, adapter_dir: &Path) -> Result<usize> {
        let cfg_text = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
        let cfg_val: serde_json::Value = serde_json::from_str(&cfg_text)?;
        let rank_u64 = cfg_val
            .get("r")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                LmTrainError::Config("adapter_config.json missing positive integer `r`".to_owned())
            })?;
        let rank = usize::try_from(rank_u64).map_err(|_| {
            LmTrainError::Config(format!("adapter_config.json rank overflow: {rank_u64}"))
        })?;
        if rank == 0 || rank > 4096 {
            return Err(LmTrainError::Config(format!(
                "adapter_config.json rank must be in 1..=4096, got {rank}"
            )));
        }
        #[allow(clippy::cast_possible_truncation)]
        let alpha = cfg_val
            .get("lora_alpha")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| {
                LmTrainError::Config("adapter_config.json missing numeric `lora_alpha`".to_owned())
            })?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "adapter_config.json `lora_alpha` must be finite and > 0, got {alpha}"
            )));
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = alpha / (rank as f32);

        let st_bytes = std::fs::read(adapter_dir.join("adapter_model.safetensors"))?;
        let manifest_path = adapter_dir.join("manifest.json");
        if manifest_path.is_file() {
            let m_text = std::fs::read_to_string(&manifest_path)?;
            let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
            if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
                let actual = blake3::hash(&st_bytes).to_hex().to_string();
                if actual != expected {
                    return Err(LmTrainError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;

        struct MergeItem<'a, B: Backend> {
            dst: &'a B::Buffer,
            byte_offset: usize,
            byte_len: usize,
            out_dim: usize,
            in_dim: usize,
            a_buf: B::Buffer,
            b_buf: B::Buffer,
        }

        fn find_pair(st: &SafeTensors<'_>, layer: usize, sub: &str) -> Option<(String, String)> {
            let prefixes = [
                format!("base_model.model.language_model.model.layers.{layer}.{sub}"),
                format!("language_model.model.layers.{layer}.{sub}"),
                format!("base_model.model.model.layers.{layer}.{sub}"),
                format!("model.layers.{layer}.{sub}"),
                format!("layers.{layer}.{sub}"),
            ];
            for p in prefixes {
                let a = format!("{p}.lora_A.weight");
                let b = format!("{p}.lora_B.weight");
                if st.tensor(&a).is_ok() && st.tensor(&b).is_ok() {
                    return Some((a, b));
                }
            }
            None
        }

        #[allow(clippy::too_many_arguments)]
        fn enqueue<'a, B: Backend>(
            items: &mut Vec<MergeItem<'a, B>>,
            dev: &B,
            st: &SafeTensors<'_>,
            rank: usize,
            dst: &'a B::Buffer,
            byte_offset: usize,
            layer: usize,
            sub: &str,
            out_dim: usize,
            in_dim: usize,
        ) -> Result<()> {
            if let Some((a_name, b_name)) = find_pair(st, layer, sub) {
                let a_bytes = decode_bf16_bytes(st, &a_name, &[rank, in_dim])?;
                let b_bytes = decode_bf16_bytes(st, &b_name, &[out_dim, rank])?;
                items.push(MergeItem {
                    dst,
                    byte_offset,
                    byte_len: out_dim * in_dim * 2,
                    out_dim,
                    in_dim,
                    a_buf: upload_bf16_bytes(dev, &a_bytes)?,
                    b_buf: upload_bf16_bytes(dev, &b_bytes)?,
                });
            }
            Ok(())
        }

        let dev = self.dev.as_ref();
        let d = self.config.hidden_size;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let mut items: Vec<MergeItem<'_, B>> = Vec::new();

        for (l, layer) in self.layers.iter().enumerate() {
            if find_pair(&st, l, "self_attn.q_proj").is_some() {
                let w = layer.q_proj.as_bf16(&format!("layers.{l}.q_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.q_proj",
                    q_dim,
                    d,
                )?;
            }
            if find_pair(&st, l, "self_attn.k_proj").is_some() {
                let w = layer.k_proj.as_bf16(&format!("layers.{l}.k_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.k_proj",
                    kv_dim,
                    d,
                )?;
            }
            if find_pair(&st, l, "self_attn.v_proj").is_some() {
                let w = layer.v_proj.as_bf16(&format!("layers.{l}.v_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.v_proj",
                    kv_dim,
                    d,
                )?;
            }
            if find_pair(&st, l, "self_attn.o_proj").is_some() {
                let w = layer.o_proj.as_bf16(&format!("layers.{l}.o_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.o_proj",
                    d,
                    q_dim,
                )?;
            }
            if find_pair(&st, l, "mlp.gate_proj").is_some() {
                let w = layer.gate_proj.as_bf16(&format!("layers.{l}.gate_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "mlp.gate_proj",
                    inter,
                    d,
                )?;
            }
            if find_pair(&st, l, "mlp.up_proj").is_some() {
                let w = layer.up_proj.as_bf16(&format!("layers.{l}.up_proj"))?;
                enqueue(&mut items, dev, &st, rank, w, 0, l, "mlp.up_proj", inter, d)?;
            }
            if find_pair(&st, l, "mlp.down_proj").is_some() {
                let w = layer.down_proj.as_bf16(&format!("layers.{l}.down_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "mlp.down_proj",
                    d,
                    inter,
                )?;
            }
        }

        if items.is_empty() {
            return Err(LmTrainError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: "no matching LoRA tensors found for this Causal LM".to_owned(),
            });
        }

        let mut batch = dev.begin_batch()?;
        for item in &items {
            let dst_view = item.dst.slice(item.byte_offset, item.byte_len)?;
            self.ops.bf16_gemm_nn(
                &mut batch,
                item.b_buf.view(),
                item.a_buf.view(),
                dst_view,
                item.out_dim,
                rank,
                item.in_dim,
                scale,
                1.0,
                false,
            )?;
        }
        batch.commit_and_wait()?;
        Ok(items.len())
    }
}
