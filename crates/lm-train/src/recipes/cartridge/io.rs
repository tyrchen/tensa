//! Atomic BLAKE3-verified Safetensors export and reload for [`CartridgeTrainer`].
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::Backend;

use super::CartridgeTrainer;
use crate::{
    checkpoint::write_atomic_dir,
    error::{LmTrainError, Result},
};

impl<B: Backend> CartridgeTrainer<B> {
    /// Atomically exports the trained Context Cartridge (`cartridge.safetensors` +
    /// `cartridge_config.json`) with BLAKE3 integrity verification (`< 2 MiB` typical).
    ///
    /// # Errors
    ///
    /// Propagates serialization or filesystem errors.
    pub fn export(&self, out_dir: &Path, context_digest: &str) -> Result<()> {
        let d = self.model.config().hidden_size;
        let mut bf_bytes = Vec::with_capacity(self.prefix_f32.len() * 2);
        for &v in &self.prefix_f32 {
            bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        views.insert(
            "prefix_embeddings".to_owned(),
            TensorView::new(StDtype::BF16, vec![self.config.num_slots, d], &bf_bytes).map_err(
                |e| LmTrainError::Weight {
                    name: "prefix_embeddings".to_owned(),
                    reason: e.to_string(),
                },
            )?,
        );
        let st_bytes = safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
            name: "cartridge.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        let meta = serde_json::json!({
            "schema": "tensa.context_cartridge/1",
            "modelType": self.model.config().model_type,
            "numSlots": self.config.num_slots,
            "hiddenSize": d,
            "step": self.step,
            "contextSha256": context_digest,
            "artifactBytes": st_bytes.len(),
            "weightsBlake3": blake3_hex,
        });
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        write_atomic_dir(
            out_dir,
            &[
                ("cartridge.safetensors", &st_bytes),
                ("cartridge_config.json", &meta_bytes),
            ],
        )
    }

    /// Loads previously exported cartridge prefix weights into this trainer, verifying BLAKE3.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing files, checksum mismatch, or shape mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn load_cartridge(&mut self, dir: &Path) -> Result<()> {
        let meta_text = std::fs::read_to_string(dir.join("cartridge_config.json"))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_text)?;
        let st_bytes = std::fs::read(dir.join("cartridge.safetensors"))?;
        if let Some(expected) = meta.get("weightsBlake3").and_then(|v| v.as_str()) {
            let actual = blake3::hash(&st_bytes).to_hex().to_string();
            if actual != expected {
                return Err(LmTrainError::Weight {
                    name: "cartridge.safetensors".to_owned(),
                    reason: format!("BLAKE3 checksum mismatch: expected {expected}, got {actual}"),
                });
            }
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "cartridge.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let t = st
            .tensor("prefix_embeddings")
            .map_err(|e| LmTrainError::Weight {
                name: "prefix_embeddings".to_owned(),
                reason: e.to_string(),
            })?;
        if t.dtype() != StDtype::BF16
            || t.shape() != [self.config.num_slots, self.model.config().hidden_size]
        {
            return Err(LmTrainError::Weight {
                name: "prefix_embeddings".to_owned(),
                reason: format!("unexpected cartridge shape {:?}", t.shape()),
            });
        }
        let vals: Vec<f32> = t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        self.set_prefix_weights(&vals)
    }
}
