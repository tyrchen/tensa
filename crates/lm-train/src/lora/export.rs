//! In-memory LoRA snapshots, atomic full-state checkpoints, and PEFT adapter import/export.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::Backend;
use tensa_ops::ADAMW_Q8_BLOCK_SIZE;

use super::{AdamState, CausalLoraTrainer, LayerLora, LoraAdapterSnapshot};
use crate::{
    checkpoint::{TrainingResumeMeta, write_atomic_dir},
    error::{LmTrainError, Result},
    model::decode_bf16_bytes,
};

impl<B: Backend> CausalLoraTrainer<B> {
    /// Captures an in-memory host snapshot of all current FP32 LoRA adapter weights (`0` extra GPU
    /// VRAM) for later rollback or multi-policy comparison.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback errors.
    pub fn snapshot(&self) -> Result<LoraAdapterSnapshot> {
        let mut weights = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a = self.read_f32_vec(&p.a_f32, p.rank * p.in_dim)?;
            let b = self.read_f32_vec(&p.b_f32, p.out_dim * p.rank)?;
            weights.insert(p.key(), (a, b));
        }
        let step = self.read_device_step()?;
        Ok(LoraAdapterSnapshot { step, weights })
    }

    /// Restores LoRA adapter weights (both FP32 masters and BF16 compute buffers) from `snap`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Weight`] if the snapshot is missing any active adapter key or has
    /// mismatched tensor lengths.
    pub fn restore_snapshot(&mut self, snap: &LoraAdapterSnapshot) -> Result<()> {
        self.invalidate_step_graphs();
        let dev = self.model.dev.as_ref();
        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let key = p.key();
            let Some((a_f32, b_f32)) = snap.weights.get(&key) else {
                return Err(LmTrainError::Weight {
                    name: key,
                    reason: "snapshot missing adapter key".to_owned(),
                });
            };
            if a_f32.len() != p.rank * p.in_dim || b_f32.len() != p.out_dim * p.rank {
                return Err(LmTrainError::Weight {
                    name: key,
                    reason: "snapshot tensor length mismatch".to_owned(),
                });
            }
            let a_bf16: Vec<bf16> = a_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let b_bf16: Vec<bf16> = b_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            p.a_f32 = dev.device_buffer_from_slice(a_f32)?;
            p.a_bf16 = Arc::new(dev.device_buffer_from_slice(&a_bf16)?);
            p.b_f32 = dev.device_buffer_from_slice(b_f32)?;
            p.b_bf16 = Arc::new(dev.device_buffer_from_slice(&b_bf16)?);
        }
        self.invalidate_step_graphs();
        self.bump_adapter_revision();
        self.write_device_step(snap.step)?;
        Ok(())
    }

    /// Captures a host-RAM snapshot of every AdamW moment buffer (`m`, `v` in FP32 or Q8) so
    /// zero-side-effect pre-flight probes and LR finders can restore exact optimizer state
    /// (`clade:DES-560` §2).
    ///
    /// # Errors
    /// Propagates GPU readback errors.
    pub fn snapshot_optimizer_state(&self) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut raw = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let k = p.key();
            let a_n = p.rank * p.in_dim;
            let b_n = p.out_dim * p.rank;
            for (tag, opt, n) in [("a", &p.a_opt, a_n), ("b", &p.b_opt, b_n)] {
                match opt {
                    AdamState::Fp32 { m, v } => {
                        raw.insert(format!("{k}.{tag}_m"), self.read_gpu_bytes(m, n * 4)?);
                        raw.insert(format!("{k}.{tag}_v"), self.read_gpu_bytes(v, n * 4)?);
                    }
                    AdamState::Q8 {
                        m_q8,
                        m_abs,
                        v_q8,
                        v_abs,
                    } => {
                        let blocks = n.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                        raw.insert(format!("{k}.{tag}_m_q8"), self.read_gpu_bytes(m_q8, n)?);
                        raw.insert(
                            format!("{k}.{tag}_m_abs"),
                            self.read_gpu_bytes(m_abs, blocks * 4)?,
                        );
                        raw.insert(format!("{k}.{tag}_v_q8"), self.read_gpu_bytes(v_q8, n)?);
                        raw.insert(
                            format!("{k}.{tag}_v_abs"),
                            self.read_gpu_bytes(v_abs, blocks * 4)?,
                        );
                    }
                }
            }
        }
        Ok(raw)
    }

    /// Restores AdamW optimizer moment buffers previously captured by
    /// [`Self::snapshot_optimizer_state`].
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] on missing keys or propagates GPU upload errors.
    pub fn restore_optimizer_state(&mut self, snap: &BTreeMap<String, Vec<u8>>) -> Result<()> {
        let dev = self.model.dev.as_ref();
        let get = |key: String| -> Result<&[u8]> {
            snap.get(&key)
                .map(Vec::as_slice)
                .ok_or_else(|| LmTrainError::Weight {
                    name: key,
                    reason: "optimizer state snapshot missing buffer".to_owned(),
                })
        };
        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let k = p.key();
            for (tag, opt) in [("a", &mut p.a_opt), ("b", &mut p.b_opt)] {
                match opt {
                    AdamState::Fp32 { m, v } => {
                        dev.write_device_bytes_at(m, 0, get(format!("{k}.{tag}_m"))?)?;
                        dev.write_device_bytes_at(v, 0, get(format!("{k}.{tag}_v"))?)?;
                    }
                    AdamState::Q8 {
                        m_q8,
                        m_abs,
                        v_q8,
                        v_abs,
                    } => {
                        dev.write_device_bytes_at(m_q8, 0, get(format!("{k}.{tag}_m_q8"))?)?;
                        dev.write_device_bytes_at(m_abs, 0, get(format!("{k}.{tag}_m_abs"))?)?;
                        dev.write_device_bytes_at(v_q8, 0, get(format!("{k}.{tag}_v_q8"))?)?;
                        dev.write_device_bytes_at(v_abs, 0, get(format!("{k}.{tag}_v_abs"))?)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Atomically persists the FULL resumable training state (`trainer_state.safetensors` +
    /// `state_meta.json`): FP32 master LoRA weights + complete FP32 or 8-bit AdamW optimizer
    /// states + step + epoch + data cursor + RNG state, verified by BLAKE3.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback, serialization, or filesystem errors.
    pub fn save_state(
        &self,
        out_dir: &Path,
        epoch: usize,
        data_cursor: usize,
        rng_state: u64,
    ) -> Result<TrainingResumeMeta> {
        let mut raw: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let k = p.key();
            let a_n = p.rank * p.in_dim;
            let b_n = p.out_dim * p.rank;
            raw.insert(
                format!("{k}.a_f32"),
                (
                    StDtype::F32,
                    vec![p.rank, p.in_dim],
                    self.read_gpu_bytes(&p.a_f32, a_n * 4)?,
                ),
            );
            raw.insert(
                format!("{k}.b_f32"),
                (
                    StDtype::F32,
                    vec![p.out_dim, p.rank],
                    self.read_gpu_bytes(&p.b_f32, b_n * 4)?,
                ),
            );
            for (tag, opt, n) in [("a", &p.a_opt, a_n), ("b", &p.b_opt, b_n)] {
                match opt {
                    AdamState::Fp32 { m, v } => {
                        raw.insert(
                            format!("{k}.{tag}_m_f32"),
                            (StDtype::F32, vec![n], self.read_gpu_bytes(m, n * 4)?),
                        );
                        raw.insert(
                            format!("{k}.{tag}_v_f32"),
                            (StDtype::F32, vec![n], self.read_gpu_bytes(v, n * 4)?),
                        );
                    }
                    AdamState::Q8 {
                        m_q8,
                        m_abs,
                        v_q8,
                        v_abs,
                    } => {
                        let blocks = n.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                        raw.insert(
                            format!("{k}.{tag}_m_q8"),
                            (StDtype::U8, vec![n], self.read_gpu_bytes(m_q8, n)?),
                        );
                        raw.insert(
                            format!("{k}.{tag}_m_abs"),
                            (
                                StDtype::F32,
                                vec![blocks],
                                self.read_gpu_bytes(m_abs, blocks * 4)?,
                            ),
                        );
                        raw.insert(
                            format!("{k}.{tag}_v_q8"),
                            (StDtype::U8, vec![n], self.read_gpu_bytes(v_q8, n)?),
                        );
                        raw.insert(
                            format!("{k}.{tag}_v_abs"),
                            (
                                StDtype::F32,
                                vec![blocks],
                                self.read_gpu_bytes(v_abs, blocks * 4)?,
                            ),
                        );
                    }
                }
            }
        }

        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, (dtype, shape, bytes)) in &raw {
            let v = TensorView::new(*dtype, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.insert(name.clone(), v);
        }
        let st_bytes = safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
            name: "trainer_state.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let state_blake3 = blake3::hash(&st_bytes).to_hex().to_string();
        let step = self.read_device_step()?;
        let meta = TrainingResumeMeta {
            schema: "tensa.train_state/1".to_owned(),
            step,
            epoch,
            data_cursor,
            rng_state,
            optimizer_8bit: self.config.optimizer_8bit,
            rank: self.config.rank,
            alpha: self.config.alpha,
            state_blake3,
        };
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        write_atomic_dir(
            out_dir,
            &[
                ("trainer_state.safetensors", &st_bytes),
                ("state_meta.json", &meta_bytes),
            ],
        )?;
        Ok(meta)
    }

    /// Restores full resumable training state (LoRA masters + BF16 copies + FP32/8-bit AdamW
    /// states + step) from a directory written by [`Self::save_state`], verifying BLAKE3 integrity.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing files, checksum mismatch, or config incompatibility.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn load_state(&mut self, ckpt_dir: &Path) -> Result<TrainingResumeMeta> {
        let meta_text = std::fs::read_to_string(ckpt_dir.join("state_meta.json"))?;
        let meta: TrainingResumeMeta = serde_json::from_str(&meta_text)?;
        if meta.schema != "tensa.train_state/1" {
            return Err(LmTrainError::Config(format!(
                "unsupported train state schema `{}`",
                meta.schema
            )));
        }
        if meta.optimizer_8bit != self.config.optimizer_8bit {
            return Err(LmTrainError::Config(format!(
                "checkpoint optimizer_8bit ({}) != active trainer ({})",
                meta.optimizer_8bit, self.config.optimizer_8bit
            )));
        }
        if meta.rank != self.config.rank {
            return Err(LmTrainError::Config(format!(
                "checkpoint rank ({}) != active trainer ({})",
                meta.rank, self.config.rank
            )));
        }
        let st_bytes = std::fs::read(ckpt_dir.join("trainer_state.safetensors"))?;
        let actual_hash = blake3::hash(&st_bytes).to_hex().to_string();
        if actual_hash != meta.state_blake3 {
            return Err(LmTrainError::Weight {
                name: "trainer_state.safetensors".to_owned(),
                reason: format!(
                    "BLAKE3 checksum mismatch: expected {}, got {actual_hash}",
                    meta.state_blake3
                ),
            });
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "trainer_state.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        self.invalidate_step_graphs();
        let dev = self.model.dev.as_ref();

        let load_f32 = |name: &str, expected_n: usize| -> Result<Vec<f32>> {
            let v = st.tensor(name).map_err(|e| LmTrainError::Weight {
                name: name.to_owned(),
                reason: e.to_string(),
            })?;
            if v.dtype() != StDtype::F32 || v.data().len() != expected_n * 4 {
                return Err(LmTrainError::Weight {
                    name: name.to_owned(),
                    reason: format!("expected {expected_n} f32 elements"),
                });
            }
            Ok(v.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        };
        let load_u8_padded = |name: &str, expected_n: usize| -> Result<Vec<u8>> {
            let v = st.tensor(name).map_err(|e| LmTrainError::Weight {
                name: name.to_owned(),
                reason: e.to_string(),
            })?;
            if v.dtype() != StDtype::U8 || v.data().len() != expected_n {
                return Err(LmTrainError::Weight {
                    name: name.to_owned(),
                    reason: format!("expected {expected_n} u8 elements"),
                });
            }
            let padded = expected_n.next_multiple_of(4);
            let mut buf = Vec::with_capacity(padded);
            buf.extend_from_slice(v.data());
            buf.resize(padded, 0);
            Ok(buf)
        };

        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let k = p.key();
            let a_n = p.rank * p.in_dim;
            let b_n = p.out_dim * p.rank;
            let a_vals = load_f32(&format!("{k}.a_f32"), a_n)?;
            let b_vals = load_f32(&format!("{k}.b_f32"), b_n)?;
            let a_bf16: Vec<bf16> = a_vals.iter().map(|&x| bf16::from_f32(x)).collect();
            let b_bf16: Vec<bf16> = b_vals.iter().map(|&x| bf16::from_f32(x)).collect();
            p.a_f32 = dev.device_buffer_from_slice(&a_vals)?;
            p.a_bf16 = Arc::new(dev.device_buffer_from_slice(&a_bf16)?);
            p.b_f32 = dev.device_buffer_from_slice(&b_vals)?;
            p.b_bf16 = Arc::new(dev.device_buffer_from_slice(&b_bf16)?);

            for (tag, opt, n) in [("a", &mut p.a_opt, a_n), ("b", &mut p.b_opt, b_n)] {
                match opt {
                    AdamState::Fp32 { m, v } => {
                        *m = dev
                            .device_buffer_from_slice(&load_f32(&format!("{k}.{tag}_m_f32"), n)?)?;
                        *v = dev
                            .device_buffer_from_slice(&load_f32(&format!("{k}.{tag}_v_f32"), n)?)?;
                    }
                    AdamState::Q8 {
                        m_q8,
                        m_abs,
                        v_q8,
                        v_abs,
                    } => {
                        let blocks = n.div_ceil(ADAMW_Q8_BLOCK_SIZE);
                        *m_q8 = dev.device_buffer_from_slice(&load_u8_padded(
                            &format!("{k}.{tag}_m_q8"),
                            n,
                        )?)?;
                        *m_abs = dev.device_buffer_from_slice(&load_f32(
                            &format!("{k}.{tag}_m_abs"),
                            blocks,
                        )?)?;
                        *v_q8 = dev.device_buffer_from_slice(&load_u8_padded(
                            &format!("{k}.{tag}_v_q8"),
                            n,
                        )?)?;
                        *v_abs = dev.device_buffer_from_slice(&load_f32(
                            &format!("{k}.{tag}_v_abs"),
                            blocks,
                        )?)?;
                    }
                }
            }
        }
        self.invalidate_step_graphs();
        self.bump_adapter_revision();
        self.write_device_step(meta.step)?;
        self.zero_grad()?;
        Ok(meta)
    }

    /// Exports trained LoRA adapters in standard HuggingFace PEFT + `tensa.artifact/1` format
    /// (`adapter_model.safetensors`, `adapter_config.json`, `manifest.json`) atomically.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback, serialization, or filesystem errors.
    pub fn export_peft(&self, out_dir: &Path, prompt_digest: &str) -> Result<()> {
        let mut raw_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_bytes = self.read_gpu_bytes(&p.a_bf16, p.rank * p.in_dim * 2)?;
            let b_bytes = self.read_gpu_bytes(&p.b_bf16, p.out_dim * p.rank * 2)?;
            let prefix = format!(
                "base_model.model.model.layers.{}.{}",
                p.layer,
                p.target.layer_subpath()
            );
            raw_tensors.insert(
                format!("{prefix}.lora_A.weight"),
                (vec![p.rank, p.in_dim], a_bytes),
            );
            raw_tensors.insert(
                format!("{prefix}.lora_B.weight"),
                (vec![p.out_dim, p.rank], b_bytes),
            );
        }

        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, (shape, bytes)) in &raw_tensors {
            let view = TensorView::new(StDtype::BF16, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.insert(name.clone(), view);
        }
        let st_bytes = safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();

        let target_modules: Vec<&str> = self
            .config
            .targets
            .iter()
            .map(|t| t.peft_module_name())
            .collect();
        let base_model_path = self.model.source_dir().map(|p| p.display().to_string());
        let system_prompt = self
            .model
            .chat_template()
            .system_prompt()
            .map(str::to_owned);
        let mut adapter_cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.config.rank,
            "lora_alpha": self.config.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": target_modules,
            "inference_mode": true,
        });
        if let (Some(obj), Some(base)) = (adapter_cfg.as_object_mut(), base_model_path.as_ref()) {
            obj.insert(
                "base_model_name_or_path".to_owned(),
                serde_json::Value::String(base.clone()),
            );
        }
        let step = self.read_device_step()?;
        let mut manifest = serde_json::json!({
            "schema": "tensa.artifact/1",
            "kind": "causal_lm_lora_adapter",
            "model_type": self.model.config.model_type,
            "adapter_file": "adapter_model.safetensors",
            "adapter_blake3": blake3_hex,
            "prompt_sha256": prompt_digest,
            "rank": self.config.rank,
            "alpha": self.config.alpha,
            "layer_range": self.config.layer_range,
            "trainable_params": self.trainable_param_count(),
            "step": step,
        });
        if let Some(obj) = manifest.as_object_mut() {
            if let Some(base) = base_model_path {
                obj.insert("base_model".to_owned(), serde_json::Value::String(base));
            }
            if let Some(sys) = system_prompt {
                obj.insert("system_prompt".to_owned(), serde_json::Value::String(sys));
            }
        }

        let cfg_bytes = serde_json::to_vec_pretty(&adapter_cfg)?;
        let man_bytes = serde_json::to_vec_pretty(&manifest)?;
        let base_model_ref = self.model.source_dir().map(|p| p.display().to_string());
        let tok_json_path = self.model.source_dir().map(|p| p.join("tokenizer.json"));
        write_atomic_dir(
            out_dir,
            &[
                ("adapter_model.safetensors", &st_bytes),
                ("adapter_config.json", &cfg_bytes),
                ("manifest.json", &man_bytes),
            ],
        )?;
        let _ = crate::artifact::seal_artifact_dir(
            out_dir,
            &crate::artifact::SealArtifactParams {
                kind: crate::artifact::ArtifactKind::PeftLora,
                model_type: &self.model.config.model_type,
                base_model_id: base_model_ref.as_deref(),
                base_model_revision: None,
                chat_template: self.model.chat_template(),
                tokenizer: Some(self.model.tokenizer()),
                tokenizer_json_path: tok_json_path.as_deref(),
                step,
                trainable_params: Some(self.trainable_param_count() as u64),
                eval_summary: None,
            },
        )?;
        Ok(())
    }

    /// Reads optional `(base_model, system_prompt)` metadata from an exported PEFT adapter
    /// directory (`manifest.json` and `adapter_config.json`).
    #[allow(clippy::disallowed_methods)]
    #[must_use]
    pub fn read_peft_metadata(adapter_dir: &Path) -> (Option<String>, Option<String>) {
        read_peft_adapter_metadata(adapter_dir)
    }

    /// Loads LoRA weights from a PEFT directory into FP32 masters and synced BF16 buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing files, checksum mismatch, or shape mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn load_peft(&mut self, adapter_dir: &Path) -> Result<()> {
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
        self.invalidate_step_graphs();
        let dev = self.model.dev.as_ref();
        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let prefix = format!(
                "base_model.model.model.layers.{}.{}",
                p.layer,
                p.target.layer_subpath()
            );
            let a_bytes =
                decode_bf16_bytes(&st, &format!("{prefix}.lora_A.weight"), &[p.rank, p.in_dim])?;
            let b_bytes = decode_bf16_bytes(
                &st,
                &format!("{prefix}.lora_B.weight"),
                &[p.out_dim, p.rank],
            )?;
            let a_bf16: Vec<bf16> = a_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b))
                .collect();
            let b_bf16: Vec<bf16> = b_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b))
                .collect();
            let a_f32: Vec<f32> = a_bf16.iter().map(|v| v.to_f32()).collect();
            let b_f32: Vec<f32> = b_bf16.iter().map(|v| v.to_f32()).collect();
            p.a_f32 = dev.device_buffer_from_slice(&a_f32)?;
            p.a_bf16 = Arc::new(dev.device_buffer_from_slice(&a_bf16)?);
            p.b_f32 = dev.device_buffer_from_slice(&b_f32)?;
            p.b_bf16 = Arc::new(dev.device_buffer_from_slice(&b_bf16)?);
        }
        self.invalidate_step_graphs();
        self.bump_adapter_revision();
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal GPU forward / recompute / backward encoders
    // -----------------------------------------------------------------------
}

/// Reads optional `(base_model, system_prompt)` metadata from an exported PEFT adapter
/// directory (`manifest.json` and `adapter_config.json`).
#[allow(clippy::disallowed_methods)]
#[must_use]
pub fn read_peft_adapter_metadata(adapter_dir: &Path) -> (Option<String>, Option<String>) {
    let mut base_model: Option<String> = None;
    let mut system_prompt: Option<String> = None;

    if let Ok(text) = std::fs::read_to_string(adapter_dir.join("manifest.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        base_model = val
            .get("base_model")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        system_prompt = val
            .get("system_prompt")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }

    if base_model.is_none()
        && let Ok(text) = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        base_model = val
            .get("base_model_name_or_path")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }

    (base_model, system_prompt)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod peft_meta_tests {
    use super::*;

    #[test]
    fn test_should_read_peft_adapter_metadata_from_manifest_and_config() {
        let dir = tempfile::tempdir().expect("tmp");
        std::fs::write(
            dir.path().join("manifest.json"),
            serde_json::json!({
                "base_model": "/models/qwen3-1.7b",
                "system_prompt": "Return strict JSON."
            })
            .to_string(),
        )
        .expect("write manifest");
        let (base, sys) = read_peft_adapter_metadata(dir.path());
        assert_eq!(base.as_deref(), Some("/models/qwen3-1.7b"));
        assert_eq!(sys.as_deref(), Some("Return strict JSON."));

        // Fallback to standard HF `adapter_config.json` (`base_model_name_or_path`) when
        // `manifest.json` is absent.
        let hf_dir = tempfile::tempdir().expect("tmp2");
        std::fs::write(
            hf_dir.path().join("adapter_config.json"),
            serde_json::json!({
                "r": 8,
                "lora_alpha": 16.0,
                "base_model_name_or_path": "Qwen/Qwen3-1.7B"
            })
            .to_string(),
        )
        .expect("write adapter_config");
        let (hf_base, hf_sys) = read_peft_adapter_metadata(hf_dir.path());
        assert_eq!(hf_base.as_deref(), Some("Qwen/Qwen3-1.7B"));
        assert_eq!(hf_sys, None);
    }
}
