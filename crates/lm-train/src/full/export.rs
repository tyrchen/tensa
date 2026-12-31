//! Checkpointing (`save_state` / `load_state`), in-memory snapshots (`snapshot` /
//! `restore_snapshot`), sharded HuggingFace Safetensors export, and bit-exact MLX-affine
//! quantized export for [`super::CausalFullTrainer`] (`clade:DES-545` §4.2, `clade:PLAN-125`
//! PR-2.1).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::{Backend, CommandList, DeviceBuffer, quantize_bf16_mlx_affine};

use super::{CausalFullTrainer, state::FullWeightSnapshot};
use crate::{
    checkpoint::{TrainingResumeMeta, write_atomic_dir, write_atomic_dir_with},
    error::{LmTrainError, Result},
    lora::AdamState,
};

const HF_METADATA_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
];

const MAX_SHARD_BYTES: usize = 4 * 1024 * 1024 * 1024;

impl<B: Backend> CausalFullTrainer<B> {
    /// Captures an in-memory FP32 master-weight snapshot for zero-drift rollback or best-val
    /// retention (`clade:DES-545` §4.2).
    ///
    /// # Errors
    /// Propagates device readback errors.
    pub fn snapshot(&self) -> Result<FullWeightSnapshot> {
        let dev = self.model.dev.as_ref();
        let mut weights = BTreeMap::new();
        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, _| {
            if err.is_some() {
                return;
            }
            let mut raw = vec![0u8; p.count * 4];
            if let Err(e) = dev.read_device_bytes_at(&p.param_f32, 0, &mut raw) {
                err = Some(e.into());
                return;
            }
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            weights.insert(p.name.clone(), (p.shape.clone(), vals));
        });
        if let Some(e) = err {
            return Err(e);
        }
        let step = self.read_device_step()?;
        Ok(FullWeightSnapshot { step, weights })
    }

    /// Restores FP32 master weights from `snap` and synchronizes BF16 model weights on device.
    /// Pre-validates every parameter before mutating any device buffer so partial errors cannot
    /// corrupt live model state.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on missing/mismatched tensors or propagates device upload
    /// errors.
    pub fn restore_snapshot(&mut self, snap: &FullWeightSnapshot) -> Result<()> {
        let mut check_err: Option<LmTrainError> = None;
        self.visit_params(|p, _| {
            if check_err.is_some() {
                return;
            }
            let Some((shape, vals)) = snap.weights.get(&p.name) else {
                check_err = Some(LmTrainError::Config(format!(
                    "snapshot missing parameter '{}'",
                    p.name
                )));
                return;
            };
            if shape != &p.shape || vals.len() != p.count {
                check_err = Some(LmTrainError::Config(format!(
                    "snapshot shape mismatch for '{}': expected {:?}, got {shape:?}",
                    p.name, p.shape
                )));
            }
        });
        if let Some(e) = check_err {
            return Err(e);
        }

        let dev = std::sync::Arc::clone(&self.model.dev);
        let mut err: Option<LmTrainError> = None;
        self.visit_params_mut(|p, bf16_buf| {
            if err.is_some() {
                return;
            }
            let Some((_, vals)) = snap.weights.get(&p.name) else {
                return;
            };
            let raw_f32: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let raw_bf16: Vec<u8> = vals
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect();
            if let Err(e) = dev.write_device_bytes_at(&mut p.param_f32, 0, &raw_f32) {
                err = Some(e.into());
                return;
            }
            if let Err(e) = dev.write_device_bytes_at(bf16_buf, 0, &raw_bf16) {
                err = Some(e.into());
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        self.invalidate_step_graphs();
        self.write_device_step(snap.step)?;
        Ok(())
    }

    /// Atomically persists full training state (`trainer_state.safetensors` containing FP32 master
    /// weights + FP32/Q8 AdamW optimizer moments + `resume_meta.json` with BLAKE3 integrity
    /// digest) (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1).
    ///
    /// # Errors
    /// Propagates readback, serialization, or filesystem errors.
    pub fn save_state(
        &self,
        out_dir: &Path,
        epoch: usize,
        data_cursor: usize,
        rng_state: u64,
    ) -> Result<TrainingResumeMeta> {
        let dev = self.model.dev.as_ref();
        let mut owned: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut err: Option<LmTrainError> = None;

        self.visit_params(|p, _| {
            if err.is_some() {
                return;
            }
            let mut read_buf = |key: String,
                                dtype: StDtype,
                                shape: Vec<usize>,
                                buf: &B::Buffer,
                                exact_bytes: usize| {
                let mut raw = vec![0u8; buf.len_bytes()];
                if let Err(e) = dev.read_device_bytes_at(buf, 0, &mut raw) {
                    err = Some(e.into());
                    return;
                }
                raw.truncate(exact_bytes);
                owned.insert(key, (dtype, shape, raw));
            };
            read_buf(
                format!("param.{}", p.name),
                StDtype::F32,
                p.shape.clone(),
                &p.param_f32,
                p.count * 4,
            );
            match &p.opt {
                AdamState::Fp32 { m, v } => {
                    read_buf(
                        format!("opt_m.{}", p.name),
                        StDtype::F32,
                        p.shape.clone(),
                        m,
                        p.count * 4,
                    );
                    read_buf(
                        format!("opt_v.{}", p.name),
                        StDtype::F32,
                        p.shape.clone(),
                        v,
                        p.count * 4,
                    );
                }
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => {
                    let nb = m_abs.len_bytes() / 4;
                    read_buf(
                        format!("opt_mq8.{}", p.name),
                        StDtype::I8,
                        vec![p.count],
                        m_q8,
                        p.count,
                    );
                    read_buf(
                        format!("opt_mabs.{}", p.name),
                        StDtype::F32,
                        vec![nb],
                        m_abs,
                        nb * 4,
                    );
                    read_buf(
                        format!("opt_vq8.{}", p.name),
                        StDtype::U8,
                        vec![p.count],
                        v_q8,
                        p.count,
                    );
                    read_buf(
                        format!("opt_vabs.{}", p.name),
                        StDtype::F32,
                        vec![nb],
                        v_abs,
                        nb * 4,
                    );
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }

        let mut views = Vec::with_capacity(owned.len());
        for (k, (dtype, shape, bytes)) in &owned {
            let tv = TensorView::new(*dtype, shape.clone(), bytes)
                .map_err(|e| LmTrainError::InvalidInput(format!("state view {k}: {e}")))?;
            views.push((k.as_str(), tv));
        }
        let state_bytes = safetensors::serialize(views, None)
            .map_err(|e| LmTrainError::InvalidInput(format!("state serialize: {e}")))?;
        let digest = blake3::hash(&state_bytes).to_hex().to_string();
        let eff_step = self.read_device_step()?;

        let meta = TrainingResumeMeta {
            schema: "tensa.full_train_state/1".to_owned(),
            step: eff_step,
            epoch,
            data_cursor,
            rng_state,
            optimizer_8bit: self.config.optimizer_8bit,
            rank: 0,
            alpha: 0.0,
            state_blake3: digest,
        };
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        write_atomic_dir(
            out_dir,
            &[
                ("trainer_state.safetensors", &state_bytes),
                ("resume_meta.json", &meta_bytes),
            ],
        )?;
        Ok(meta)
    }

    /// Verifies BLAKE3 integrity and restores full FP32 master weights, BF16 model weights, and
    /// optimizer moment states from a directory saved by [`Self::save_state`].
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on checksum mismatch, optimizer mode mismatch, or missing
    /// tensors.
    #[allow(clippy::disallowed_methods)]
    pub fn load_state(&mut self, state_dir: &Path) -> Result<TrainingResumeMeta> {
        let meta_bytes = std::fs::read(state_dir.join("resume_meta.json"))?;
        let meta: TrainingResumeMeta = serde_json::from_slice(&meta_bytes)?;
        if meta.schema != "tensa.full_train_state/1" {
            return Err(LmTrainError::Config(format!(
                "unsupported full trainer state schema '{}' (expected 'tensa.full_train_state/1')",
                meta.schema
            )));
        }
        if meta.optimizer_8bit != self.config.optimizer_8bit {
            return Err(LmTrainError::Config(format!(
                "resume optimizer_8bit mismatch: checkpoint={}, trainer={}",
                meta.optimizer_8bit, self.config.optimizer_8bit
            )));
        }
        let state_bytes = std::fs::read(state_dir.join("trainer_state.safetensors"))?;
        let actual_digest = blake3::hash(&state_bytes).to_hex().to_string();
        if actual_digest != meta.state_blake3 {
            return Err(LmTrainError::Config(format!(
                "trainer_state.safetensors BLAKE3 mismatch: expected {}, got {actual_digest}",
                meta.state_blake3
            )));
        }
        let st = SafeTensors::deserialize(&state_bytes)
            .map_err(|e| LmTrainError::InvalidInput(format!("state deserialize: {e}")))?;

        let dev = std::sync::Arc::clone(&self.model.dev);
        let mut err: Option<LmTrainError> = None;

        self.visit_params_mut(|p, _| {
            if err.is_some() {
                return;
            }
            let mut upload = |key: &str, buf: &mut B::Buffer, exact_bytes: usize| {
                let tv = match st.tensor(key) {
                    Ok(t) => t,
                    Err(e) => {
                        err = Some(LmTrainError::Config(format!(
                            "missing state tensor {key}: {e}"
                        )));
                        return;
                    }
                };
                if tv.data().len() != exact_bytes || exact_bytes > buf.len_bytes() {
                    err = Some(LmTrainError::Config(format!(
                        "state tensor {key} byte len {} != expected {exact_bytes} (buf={})",
                        tv.data().len(),
                        buf.len_bytes()
                    )));
                    return;
                }
                if exact_bytes == buf.len_bytes() {
                    if let Err(e) = dev.write_device_bytes_at(buf, 0, tv.data()) {
                        err = Some(e.into());
                    }
                } else {
                    let mut padded = vec![0u8; buf.len_bytes()];
                    padded[..exact_bytes].copy_from_slice(tv.data());
                    if let Err(e) = dev.write_device_bytes_at(buf, 0, &padded) {
                        err = Some(e.into());
                    }
                }
            };
            let name = p.name.clone();
            let count = p.count;
            upload(&format!("param.{name}"), &mut p.param_f32, count * 4);
            match &mut p.opt {
                AdamState::Fp32 { m, v } => {
                    upload(&format!("opt_m.{name}"), m, count * 4);
                    upload(&format!("opt_v.{name}"), v, count * 4);
                }
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => {
                    let nb_bytes = m_abs.len_bytes();
                    upload(&format!("opt_mq8.{name}"), m_q8, count);
                    upload(&format!("opt_mabs.{name}"), m_abs, nb_bytes);
                    upload(&format!("opt_vq8.{name}"), v_q8, count);
                    upload(&format!("opt_vabs.{name}"), v_abs, nb_bytes);
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }

        // Synchronize restored FP32 master weights into live BF16 model buffers on device.
        let ops = &self.model.ops;
        let mut batch = dev.begin_batch()?;
        let mut sync_err: Option<LmTrainError> = None;
        self.visit_params(|p, bf16_buf| {
            if sync_err.is_some() {
                return;
            }
            if let Err(e) =
                ops.f32_to_bf16(&mut batch, p.param_f32.view(), bf16_buf.view(), p.count)
            {
                sync_err = Some(e.into());
            }
        });
        if let Some(e) = sync_err {
            return Err(e);
        }
        batch.commit_and_wait()?;
        self.invalidate_step_graphs();
        self.write_device_step(meta.step)?;
        self.zero_grad()?;
        Ok(meta)
    }

    /// Exports all current BF16 weights into a single-file `model.safetensors` inside `out_dir`
    /// (preserving backward-compatible API). For large models (`> 4 GiB`) or metadata copying,
    /// prefer [`Self::export_safetensors_sharded`].
    ///
    /// # Errors
    /// Propagates readback, serialization, or filesystem errors.
    pub fn export_safetensors(&self, out_dir: &Path) -> Result<()> {
        let owned = self.collect_bf16_export_tensors()?;
        let mut views = Vec::with_capacity(owned.len());
        for (name, (shape, bytes)) in &owned {
            let tv = TensorView::new(StDtype::BF16, shape.clone(), bytes)
                .map_err(|e| LmTrainError::InvalidInput(format!("safetensors view {name}: {e}")))?;
            views.push((name.as_str(), tv));
        }
        let serialized = safetensors::serialize(views, None)
            .map_err(|e| LmTrainError::InvalidInput(format!("safetensors serialize: {e}")))?;
        write_atomic_dir(out_dir, &[("model.safetensors", &serialized)])?;
        let base_id = self.model.source_dir().map(|p| p.display().to_string());
        let tok_path = self.model.source_dir().map(|p| p.join("tokenizer.json"));
        let _ = crate::artifact::seal_artifact_dir(
            out_dir,
            &crate::artifact::SealArtifactParams {
                kind: crate::artifact::ArtifactKind::FullWeights,
                model_type: &self.model.config.model_type,
                base_model_id: base_id.as_deref(),
                base_model_revision: None,
                chat_template: self.model.chat_template(),
                tokenizer: Some(self.model.tokenizer()),
                tokenizer_json_path: tok_path.as_deref(),
                step: self.step,
                trainable_params: Some(self.trainable_param_count() as u64),
                eval_summary: None,
            },
        )?;
        Ok(())
    }

    /// Exports all BF16 weights with automatic 4 GiB sharding (`model.safetensors.index.json`
    /// when multi-shard) and copies HuggingFace `config.json` / tokenizer metadata from
    /// `source_model_dir` if provided (`clade:DES-545` §4.2).
    ///
    /// # Errors
    /// Propagates readback, serialization, or filesystem errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_safetensors_sharded(
        &self,
        out_dir: &Path,
        source_model_dir: Option<&Path>,
    ) -> Result<usize> {
        let owned = self.collect_bf16_export_tensors()?;
        let total_bytes: usize = owned.values().map(|(_, b)| b.len()).sum();
        let mut shards_written = 0usize;

        write_atomic_dir_with(out_dir, |stage| {
            if total_bytes <= MAX_SHARD_BYTES {
                let mut views = Vec::with_capacity(owned.len());
                for (name, (shape, bytes)) in &owned {
                    let tv = TensorView::new(StDtype::BF16, shape.clone(), bytes).map_err(|e| {
                        LmTrainError::InvalidInput(format!("safetensors view {name}: {e}"))
                    })?;
                    views.push((name.as_str(), tv));
                }
                let ser = safetensors::serialize(views, None).map_err(|e| {
                    LmTrainError::InvalidInput(format!("safetensors serialize: {e}"))
                })?;
                std::fs::write(stage.join("model.safetensors"), ser)?;
                shards_written = 1;
            } else {
                type ExportEntry<'a> = (&'a String, &'a (Vec<usize>, Vec<u8>));
                let entries: Vec<ExportEntry<'_>> = owned.iter().collect();
                let mut chunks: Vec<Vec<usize>> = vec![Vec::new()];
                let mut cur = 0usize;
                for (idx, (_, (_, b))) in entries.iter().enumerate() {
                    if cur > 0 && cur + b.len() > MAX_SHARD_BYTES {
                        chunks.push(Vec::new());
                        cur = 0;
                    }
                    if let Some(last) = chunks.last_mut() {
                        last.push(idx);
                    }
                    cur += b.len();
                }
                let n_shards = chunks.len();
                let mut weight_map = BTreeMap::new();
                for (si, idxs) in chunks.iter().enumerate() {
                    let fname = format!("model-{:05}-of-{:05}.safetensors", si + 1, n_shards);
                    let mut views = Vec::with_capacity(idxs.len());
                    for &i in idxs {
                        let (name, (shape, bytes)) = entries[i];
                        let tv =
                            TensorView::new(StDtype::BF16, shape.clone(), bytes).map_err(|e| {
                                LmTrainError::InvalidInput(format!("safetensors view {name}: {e}"))
                            })?;
                        views.push((name.as_str(), tv));
                        weight_map.insert(name.clone(), fname.clone());
                    }
                    let ser = safetensors::serialize(views, None).map_err(|e| {
                        LmTrainError::InvalidInput(format!("safetensors serialize {fname}: {e}"))
                    })?;
                    std::fs::write(stage.join(&fname), ser)?;
                }
                let idx_json = serde_json::json!({
                    "metadata": { "total_size": total_bytes },
                    "weight_map": weight_map,
                });
                std::fs::write(
                    stage.join("model.safetensors.index.json"),
                    serde_json::to_vec_pretty(&idx_json)?,
                )?;
                shards_written = n_shards;
            }

            if let Some(src_dir) = source_model_dir {
                for &meta_name in HF_METADATA_FILES {
                    let src = src_dir.join(meta_name);
                    if src.is_file() {
                        std::fs::copy(&src, stage.join(meta_name))?;
                    }
                }
            }
            let base_id = source_model_dir
                .or_else(|| self.model.source_dir())
                .map(|p| p.display().to_string());
            let tok_path = source_model_dir
                .or_else(|| self.model.source_dir())
                .map(|p| p.join("tokenizer.json"));
            let _ = crate::artifact::seal_artifact_dir(
                stage,
                &crate::artifact::SealArtifactParams {
                    kind: crate::artifact::ArtifactKind::FullWeights,
                    model_type: &self.model.config.model_type,
                    base_model_id: base_id.as_deref(),
                    base_model_revision: None,
                    chat_template: self.model.chat_template(),
                    tokenizer: Some(self.model.tokenizer()),
                    tokenizer_json_path: tok_path.as_deref(),
                    step: self.step,
                    trainable_params: Some(self.trainable_param_count() as u64),
                    eval_summary: None,
                },
            )?;
            Ok(())
        })?;
        Ok(shards_written)
    }

    /// Exports MLX-affine quantized weights bit-exact with [`CausalFullConfig::qat`]
    /// (`clade:DES-545` D2 & §4.2): any 2D weight matched by `config.qat` with `bits ∈ {4, 8}` is
    /// packed via `quantize_bf16_mlx_affine` into `(weight, scales, biases)` U32/BF16 tensors,
    /// while non-quantized tensors stay in BF16.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if `config.qat` is `None` or on quantization/I/O failure.
    #[allow(clippy::disallowed_methods)]
    pub fn export_quantized_mlx_safetensors(
        &self,
        out_dir: &Path,
        source_model_dir: Option<&Path>,
    ) -> Result<usize> {
        let recipe = self.config.qat.as_ref().ok_or_else(|| {
            LmTrainError::Config(
                "export_quantized_mlx_safetensors requires config.qat to be configured".to_owned(),
            )
        })?;
        let raw_bf16 = self.collect_bf16_export_tensors()?;
        let mut out_tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut quantized_modules = 0usize;
        let mut uniform_quant: Option<(u32, u32)> = None;
        let mut mixed_quant = false;

        for (name, (shape, bytes)) in raw_bf16 {
            // Skip frozen embeddings that were never fake-quantized during training.
            if self.embed.is_none() && name == "model.embed_tokens.weight" {
                out_tensors.insert(name, (StDtype::BF16, shape, bytes));
                continue;
            }
            let last_dim = shape.last().copied().unwrap_or(0);
            let spec_opt = recipe.resolve_for_param(
                &name,
                shape.len(),
                last_dim,
                self.step.max(recipe.warmup_steps),
            );
            if let Some(spec) = spec_opt
                && shape.len() == 2
            {
                if spec.scheme != crate::composable::QatSchemeConfig::MlxAffine {
                    return Err(LmTrainError::Config(format!(
                        "export_quantized_mlx_safetensors requires MlxAffine scheme for `{name}`, \
                         got {:?}",
                        spec.scheme
                    )));
                }
                if !matches!(spec.bits, 4 | 8) {
                    return Err(LmTrainError::Config(format!(
                        "export_quantized_mlx_safetensors supports 4-bit or 8-bit packing, got \
                         {}-bit for `{name}`",
                        spec.bits
                    )));
                }
                let (rows, cols) = (shape[0], shape[1]);
                let (packed, scales, biases) =
                    quantize_bf16_mlx_affine(&bytes, rows, cols, spec.bits, spec.group_size)?;
                let ng = cols / (spec.group_size as usize);
                let packed_cols = packed.len() / (rows * 4);
                let scales_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                let biases_bytes: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
                let stem = name.strip_suffix(".weight").unwrap_or(&name);
                out_tensors.insert(
                    name.clone(),
                    (StDtype::U32, vec![rows, packed_cols], packed),
                );
                out_tensors.insert(
                    format!("{stem}.scales"),
                    (StDtype::BF16, vec![rows, ng], scales_bytes),
                );
                out_tensors.insert(
                    format!("{stem}.biases"),
                    (StDtype::BF16, vec![rows, ng], biases_bytes),
                );
                match uniform_quant {
                    None => uniform_quant = Some((spec.bits, spec.group_size)),
                    Some(prev) if prev != (spec.bits, spec.group_size) => mixed_quant = true,
                    Some(_) => {}
                }
                quantized_modules += 1;
            } else {
                out_tensors.insert(name, (StDtype::BF16, shape, bytes));
            }
        }
        if quantized_modules == 0 {
            return Err(LmTrainError::Config(
                "export_quantized_mlx_safetensors matched 0 quantizable 2D modules under \
                 config.qat"
                    .to_owned(),
            ));
        }

        let total_bytes: usize = out_tensors.values().map(|(_, _, b)| b.len()).sum();
        write_atomic_dir_with(out_dir, |stage| {
            if total_bytes <= MAX_SHARD_BYTES {
                let mut views = Vec::with_capacity(out_tensors.len());
                for (name, (dtype, shape, bytes)) in &out_tensors {
                    let tv = TensorView::new(*dtype, shape.clone(), bytes).map_err(|e| {
                        LmTrainError::InvalidInput(format!(
                            "quantized safetensors view {name}: {e}"
                        ))
                    })?;
                    views.push((name.as_str(), tv));
                }
                let ser = safetensors::serialize(views, None).map_err(|e| {
                    LmTrainError::InvalidInput(format!("quantized safetensors serialize: {e}"))
                })?;
                std::fs::write(stage.join("model.safetensors"), ser)?;
            } else {
                type QuantEntry<'a> = (&'a String, &'a (StDtype, Vec<usize>, Vec<u8>));
                let entries: Vec<QuantEntry<'_>> = out_tensors.iter().collect();
                let mut chunks: Vec<Vec<usize>> = vec![Vec::new()];
                let mut cur = 0usize;
                for (idx, (_, (_, _, b))) in entries.iter().enumerate() {
                    if cur > 0 && cur + b.len() > MAX_SHARD_BYTES {
                        chunks.push(Vec::new());
                        cur = 0;
                    }
                    if let Some(last) = chunks.last_mut() {
                        last.push(idx);
                    }
                    cur += b.len();
                }
                let n_shards = chunks.len();
                let mut weight_map = BTreeMap::new();
                for (si, idxs) in chunks.iter().enumerate() {
                    let fname = format!("model-{:05}-of-{:05}.safetensors", si + 1, n_shards);
                    let mut views = Vec::with_capacity(idxs.len());
                    for &i in idxs {
                        let (name, (dtype, shape, bytes)) = entries[i];
                        let tv = TensorView::new(*dtype, shape.clone(), bytes).map_err(|e| {
                            LmTrainError::InvalidInput(format!(
                                "quantized safetensors view {name}: {e}"
                            ))
                        })?;
                        views.push((name.as_str(), tv));
                        weight_map.insert(name.clone(), fname.clone());
                    }
                    let ser = safetensors::serialize(views, None).map_err(|e| {
                        LmTrainError::InvalidInput(format!(
                            "quantized safetensors serialize {fname}: {e}"
                        ))
                    })?;
                    std::fs::write(stage.join(&fname), ser)?;
                }
                let idx_json = serde_json::json!({
                    "metadata": { "total_size": total_bytes },
                    "weight_map": weight_map,
                });
                std::fs::write(
                    stage.join("model.safetensors.index.json"),
                    serde_json::to_vec_pretty(&idx_json)?,
                )?;
            }

            if let Some(src_dir) = source_model_dir {
                for &meta_name in HF_METADATA_FILES {
                    let src = src_dir.join(meta_name);
                    if src.is_file() {
                        if meta_name == "config.json"
                            && !mixed_quant
                            && let Some((bits, group_size)) = uniform_quant
                            && let Ok(text) = std::fs::read_to_string(&src)
                            && let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&text)
                            && let Some(obj) = val.as_object_mut()
                        {
                            obj.insert(
                                "quantization".to_owned(),
                                serde_json::json!({
                                    "bits": bits,
                                    "group_size": group_size,
                                }),
                            );
                            std::fs::write(
                                stage.join("config.json"),
                                serde_json::to_vec_pretty(&val)?,
                            )?;
                            continue;
                        }
                        std::fs::copy(&src, stage.join(meta_name))?;
                    }
                }
            }
            let base_id = source_model_dir
                .or_else(|| self.model.source_dir())
                .map(|p| p.display().to_string());
            let tok_path = source_model_dir
                .or_else(|| self.model.source_dir())
                .map(|p| p.join("tokenizer.json"));
            let _ = crate::artifact::seal_artifact_dir(
                stage,
                &crate::artifact::SealArtifactParams {
                    kind: crate::artifact::ArtifactKind::QuantizedQat,
                    model_type: &self.model.config.model_type,
                    base_model_id: base_id.as_deref(),
                    base_model_revision: None,
                    chat_template: self.model.chat_template(),
                    tokenizer: Some(self.model.tokenizer()),
                    tokenizer_json_path: tok_path.as_deref(),
                    step: self.step,
                    trainable_params: Some(self.trainable_param_count() as u64),
                    eval_summary: None,
                },
            )?;
            Ok(())
        })?;
        Ok(quantized_modules)
    }

    #[allow(clippy::type_complexity)]
    fn collect_bf16_export_tensors(&self) -> Result<BTreeMap<String, (Vec<usize>, Vec<u8>)>> {
        let dev = self.model.dev.as_ref();
        let unit_offset = self.model.config.rmsnorm_unit_offset();
        let mut owned_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

        if self.embed.is_none() {
            let d = self.model.config.hidden_size;
            let v = self.model.config.vocab_size;
            let mut raw = vec![0_u8; v * d * 2];
            dev.read_device_bytes_at(&self.model.embed_tokens, 0, &mut raw)?;
            owned_tensors.insert("model.embed_tokens.weight".to_owned(), (vec![v, d], raw));
        }

        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, bf16_buf| {
            if err.is_some() {
                return;
            }
            // Export from clean FP32 master weights (so active QAT fake-quantized BF16 scratch
            // never corrupts clean BF16 export).
            let mut raw_f32 = vec![0_u8; p.count * 4];
            let res = dev.read_device_bytes_at(&p.param_f32, 0, &mut raw_f32);
            if let Err(e) = res {
                let _ = bf16_buf;
                err = Some(e.into());
                return;
            }
            let mut raw_bf16 = Vec::with_capacity(p.count * 2);
            for chunk in raw_f32.as_chunks::<4>().0 {
                let mut v = f32::from_le_bytes(*chunk);
                if unit_offset && p.is_rmsnorm_weight {
                    v -= 1.0;
                }
                raw_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            owned_tensors.insert(p.name.clone(), (p.shape.clone(), raw_bf16));
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(owned_tensors)
    }
}
