//! LoRA weight merging, HuggingFace PEFT safetensors export/import, and offline adapter loading.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};

use super::{
    config::LoraTarget,
    state::{LayerLora, expect_bf16_weight},
    trainer::LoraTrainer,
};
use crate::{
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    model::{AttnProj, StrandsDeciderModel},
};

impl<B: StrandsDeciderBackend> LoraTrainer<B> {
    /// Merges all active LoRA adapters directly into the base model's BF16 GPU weights in-place:
    /// `W' = W + (alpha / rank) * B @ A` (`clade:RES-233`, P3 zero-overhead deployment).
    ///
    /// Executes all adapter merges across all layers in a single GPU command batch (< 2 ms) with
    /// zero extra weight allocations. After merging, plain
    /// [`StrandsDeciderModel::forward_token_ids`] inference produces the exact LoRA-adapted
    /// predictions with **0% runtime adapter overhead**.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::Config`] if any adapted base weight is quantized (`Q4`/`Q8`)
    /// rather than `BaseQuantMode::Bf16`, or propagates GPU execution errors.
    pub fn merge_into_base_bf16(&self) -> Result<usize> {
        let dev = self.model.dev.as_ref();
        let train = self.model.kernels.train_ops();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let scale = self.config.scale();

        fn expect_bf16<'a, B: Backend>(
            lw: &'a crate::model::LinearWeight<B>,
            name: &str,
        ) -> Result<&'a B::Buffer> {
            match lw {
                crate::model::LinearWeight::Bf16(buf) => Ok(buf),
                crate::model::LinearWeight::Quant(_)
                | crate::model::LinearWeight::Mixed(_)
                | crate::model::LinearWeight::Marlin(_) => {
                    Err(StrandsDeciderError::Config(format!(
                        "cannot merge LoRA in-place into quantized base weight '{name}'; load \
                         model with BaseQuantMode::Bf16 to merge"
                    )))
                }
            }
        }

        let mut batch = dev.begin_batch()?;
        let mut merged = 0_usize;

        for (l, (layer, lora)) in self.model.layers.iter().zip(self.layers.iter()).enumerate() {
            let hd = layer.head_dim;
            let kv_h = layer.kv_heads;
            let q_dim = n_heads * hd;
            let kv_dim = kv_h * hd;
            let inter = layer.inter_dim;

            match &layer.attn_proj {
                AttnProj::FusedQkv { qkv_proj, .. } => {
                    if lora.q.is_some() || lora.k.is_some() || lora.v.is_some() {
                        let w = expect_bf16(qkv_proj, &format!("layers.{l}.qkv_proj"))?;
                        for (lp_opt, row_off) in
                            [(&lora.q, 0), (&lora.k, q_dim), (&lora.v, q_dim + kv_dim)]
                        {
                            if let Some(lp) = lp_opt {
                                let dst = w.slice(row_off * d * 2, lp.out_dim * d * 2)?;
                                train.bf16_gemm_nn(
                                    &mut batch,
                                    lp.b_bf16.view(),
                                    lp.a_bf16.view(),
                                    dst,
                                    lp.out_dim,
                                    lp.rank,
                                    lp.in_dim,
                                    scale,
                                    1.0,
                                    false,
                                )?;
                                merged += 1;
                            }
                        }
                    }
                }
                AttnProj::SharedQOnly { q_proj } => {
                    if let Some(lp) = &lora.q {
                        let w = expect_bf16(q_proj, &format!("layers.{l}.q_proj"))?;
                        train.bf16_gemm_nn(
                            &mut batch,
                            lp.b_bf16.view(),
                            lp.a_bf16.view(),
                            w.view(),
                            lp.out_dim,
                            lp.rank,
                            lp.in_dim,
                            scale,
                            1.0,
                            false,
                        )?;
                        merged += 1;
                    }
                }
            }

            if let Some(lp) = &lora.o {
                let w = expect_bf16(&layer.o_proj, &format!("layers.{l}.o_proj"))?;
                train.bf16_gemm_nn(
                    &mut batch,
                    lp.b_bf16.view(),
                    lp.a_bf16.view(),
                    w.view(),
                    lp.out_dim,
                    lp.rank,
                    lp.in_dim,
                    scale,
                    1.0,
                    false,
                )?;
                merged += 1;
            }

            if lora.gate.is_some() || lora.up.is_some() {
                let w = expect_bf16(&layer.gate_up_proj, &format!("layers.{l}.gate_up_proj"))?;
                for (lp_opt, row_off) in [(&lora.gate, 0), (&lora.up, inter)] {
                    if let Some(lp) = lp_opt {
                        let dst = w.slice(row_off * d * 2, lp.out_dim * d * 2)?;
                        train.bf16_gemm_nn(
                            &mut batch,
                            lp.b_bf16.view(),
                            lp.a_bf16.view(),
                            dst,
                            lp.out_dim,
                            lp.rank,
                            lp.in_dim,
                            scale,
                            1.0,
                            false,
                        )?;
                        merged += 1;
                    }
                }
            }

            if let Some(lp) = &lora.down {
                let w = expect_bf16(&layer.down_proj, &format!("layers.{l}.down_proj"))?;
                train.bf16_gemm_nn(
                    &mut batch,
                    lp.b_bf16.view(),
                    lp.a_bf16.view(),
                    w.view(),
                    lp.out_dim,
                    lp.rank,
                    lp.in_dim,
                    scale,
                    1.0,
                    false,
                )?;
                merged += 1;
            }
        }

        batch.commit_and_wait()?;
        self.model.clear_state_kv_cache();
        Ok(merged)
    }

    /// Exports the trained LoRA adapter in standard HuggingFace PEFT + `tensa.artifact/1` format:
    /// `adapter_model.safetensors`, `adapter_config.json`, and `manifest.json`.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on GPU readback, serialization, or filesystem errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_peft(&self, out_dir: &Path, prompt_sha256: &str) -> Result<()> {
        std::fs::create_dir_all(out_dir)?;

        let mut raw_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_bytes = self.read_bf16_matrix_bytes(&p.a_bf16, p.rank, p.in_dim)?;
            let b_bytes = self.read_bf16_matrix_bytes(&p.b_bf16, p.out_dim, p.rank)?;
            let prefix = format!(
                "base_model.model.model.language_model.layers.{}.{}",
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
                StrandsDeciderError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.insert(name.clone(), view);
        }
        let st_bytes =
            safetensors::serialize(&views, None).map_err(|e| StrandsDeciderError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: e.to_string(),
            })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        std::fs::write(out_dir.join("adapter_model.safetensors"), &st_bytes)?;

        let target_modules: Vec<&str> = self
            .config
            .targets
            .iter()
            .map(|t| t.peft_module_name())
            .collect();
        let adapter_cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.config.rank,
            "lora_alpha": self.config.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": target_modules,
            "inference_mode": true,
        });
        std::fs::write(
            out_dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&adapter_cfg)?,
        )?;

        let manifest = serde_json::json!({
            "schema": "tensa.artifact/1",
            "kind": "lora_adapter",
            "model_type": self.model.config.model_type,
            "adapter_file": "adapter_model.safetensors",
            "adapter_blake3": blake3_hex,
            "prompt_sha256": prompt_sha256,
            "rank": self.config.rank,
            "alpha": self.config.alpha,
            "layer_range": self.config.layer_range,
            "trainable_params": self.trainable_param_count(),
            "step": self.step,
        });
        std::fs::write(
            out_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        Ok(())
    }

    /// Loads LoRA weights from a PEFT / `tensa.artifact/1` directory into FP32 masters and synced
    /// BF16 compute buffers, verifying BLAKE3 checksum when `manifest.json` is present.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on checksum mismatch, missing tensor, or shape mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn load_peft(&mut self, adapter_dir: &Path) -> Result<()> {
        let st_bytes = std::fs::read(adapter_dir.join("adapter_model.safetensors"))?;
        let manifest_path = adapter_dir.join("manifest.json");
        if manifest_path.exists() {
            let m_text = std::fs::read_to_string(&manifest_path)?;
            let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
            if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
                let actual = blake3::hash(&st_bytes).to_hex().to_string();
                if actual != expected {
                    return Err(StrandsDeciderError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }

        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| StrandsDeciderError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let dev = self.model.dev.as_ref();

        for p in self.layers.iter_mut().flat_map(LayerLora::iter_mut) {
            let prefix = format!(
                "base_model.model.model.language_model.layers.{}.{}",
                p.layer,
                p.target.layer_subpath()
            );
            let a_name = format!("{prefix}.lora_A.weight");
            let b_name = format!("{prefix}.lora_B.weight");
            let (a_f32, a_bf16) = decode_peft_tensor(&st, &a_name, &[p.rank, p.in_dim])?;
            let (b_f32, b_bf16) = decode_peft_tensor(&st, &b_name, &[p.out_dim, p.rank])?;
            p.a_f32 = dev.device_buffer_from_slice(&a_f32)?;
            p.a_bf16 = dev.device_buffer_from_slice(&a_bf16)?;
            p.b_f32 = dev.device_buffer_from_slice(&b_f32)?;
            p.b_bf16 = dev.device_buffer_from_slice(&b_bf16)?;
        }
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn read_bf16_matrix_bytes(
        &self,
        buf: &B::Buffer,
        rows: usize,
        cols_bf16: usize,
    ) -> Result<Vec<u8>> {
        let len_bytes = rows * cols_bf16 * 2;
        if let Ok(slice) = buf.as_bytes() {
            return Ok(slice[..len_bytes].to_vec());
        }
        let dev = self.model.dev.as_ref();
        let staging = dev.alloc_buffer(len_bytes, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        self.model.kernels.scatter_rows(
            &mut batch,
            buf.view(),
            staging.view(),
            rows as u32,
            cols_bf16 as u32,
            0,
        )?;
        batch.commit_and_wait()?;
        Ok(staging.as_bytes()?[..len_bytes].to_vec())
    }
}

fn decode_peft_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<(Vec<f32>, Vec<bf16>)> {
    let view = st.tensor(name).map_err(|e| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    if view.shape() != expected_shape {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("expected shape {expected_shape:?}, got {:?}", view.shape()),
        });
    }
    match view.dtype() {
        StDtype::BF16 => {
            let mut f32_out = Vec::with_capacity(view.data().len() / 2);
            let mut bf16_out = Vec::with_capacity(view.data().len() / 2);
            for &b in view.data().as_chunks::<2>().0 {
                let v = bf16::from_le_bytes(b);
                f32_out.push(v.to_f32());
                bf16_out.push(v);
            }
            Ok((f32_out, bf16_out))
        }
        StDtype::F16 => {
            let mut f32_out = Vec::with_capacity(view.data().len() / 2);
            let mut bf16_out = Vec::with_capacity(view.data().len() / 2);
            for &b in view.data().as_chunks::<2>().0 {
                let v = half::f16::from_le_bytes(b).to_f32();
                f32_out.push(v);
                bf16_out.push(bf16::from_f32(v));
            }
            Ok((f32_out, bf16_out))
        }
        StDtype::F32 => {
            let mut f32_out = Vec::with_capacity(view.data().len() / 4);
            let mut bf16_out = Vec::with_capacity(view.data().len() / 4);
            for &b in view.data().as_chunks::<4>().0 {
                let v = f32::from_le_bytes(b);
                f32_out.push(v);
                bf16_out.push(bf16::from_f32(v));
            }
            Ok((f32_out, bf16_out))
        }
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported LoRA tensor dtype {other:?}"),
        }),
    }
}

/// Candidate HuggingFace PEFT / native tensor key prefixes for a layer projection.
fn find_peft_pair_names(
    st: &SafeTensors<'_>,
    layer: usize,
    target: LoraTarget,
) -> Option<(String, String)> {
    let sub = target.layer_subpath();
    let prefixes = [
        format!("base_model.model.model.language_model.layers.{layer}.{sub}"),
        format!("base_model.model.model.layers.{layer}.{sub}"),
        format!("model.language_model.layers.{layer}.{sub}"),
        format!("model.layers.{layer}.{sub}"),
        format!("layers.{layer}.{sub}"),
    ];
    for prefix in prefixes {
        let a = format!("{prefix}.lora_A.weight");
        let b = format!("{prefix}.lora_B.weight");
        if st.tensor(&a).is_ok() && st.tensor(&b).is_ok() {
            return Some((a, b));
        }
    }
    None
}

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    /// Loads a standard HuggingFace PEFT / `tensa.artifact/1` LoRA adapter directory
    /// (`adapter_config.json` + `adapter_model.safetensors`, plus optional `manifest.json`
    /// BLAKE3 checksum) and fuses every adapter weight `W += (alpha / r) * B @ A` directly into
    /// the model's resident BF16 GPU weights in ONE GPU command batch (`clade:RES-233`, P3).
    ///
    /// After merging, normal inference (`decide`, `forward_token_ids`) runs at 0% LoRA latency
    /// and 0% extra VRAM overhead. Returns the number of merged `(A, B)` projection adapters.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if the adapter files are missing, corrupted, invalid,
    /// incompatible with the model's shapes, or if the model was loaded with quantized base
    /// weights.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn apply_peft_adapter(&self, adapter_dir: &Path) -> Result<usize> {
        let cfg_text = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
        let cfg_val: serde_json::Value = serde_json::from_str(&cfg_text)?;
        let rank_u64 = cfg_val
            .get("r")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                StrandsDeciderError::Config(
                    "adapter_config.json missing positive integer field `r`".to_owned(),
                )
            })?;
        let rank = usize::try_from(rank_u64).map_err(|_| {
            StrandsDeciderError::Config(format!("adapter_config.json rank overflow: {rank_u64}"))
        })?;
        if rank == 0 || rank > 4096 {
            return Err(StrandsDeciderError::Config(format!(
                "adapter_config.json rank `r` must be in 1..=4096, got {rank}"
            )));
        }
        #[allow(clippy::cast_possible_truncation)]
        let alpha = cfg_val
            .get("lora_alpha")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| {
                StrandsDeciderError::Config(
                    "adapter_config.json missing numeric field `lora_alpha`".to_owned(),
                )
            })?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(StrandsDeciderError::Config(format!(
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
                    return Err(StrandsDeciderError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }

        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| StrandsDeciderError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;

        let dev = self.dev.as_ref();
        let train = self.kernels.train_ops();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;

        struct MergeOp<'a, B: Backend> {
            dst_buf: &'a B::Buffer,
            dst_byte_offset: usize,
            dst_byte_len: usize,
            out_dim: usize,
            in_dim: usize,
            a_buf: B::Buffer,
            b_buf: B::Buffer,
        }

        #[allow(clippy::too_many_arguments)]
        fn push_merge_op<'a, B: Backend>(
            ops: &mut Vec<MergeOp<'a, B>>,
            dev: &B,
            st: &SafeTensors<'_>,
            rank: usize,
            dst_buf: &'a B::Buffer,
            dst_byte_offset: usize,
            layer: usize,
            target: LoraTarget,
            out_dim: usize,
            in_dim: usize,
        ) -> Result<()> {
            if let Some((a_name, b_name)) = find_peft_pair_names(st, layer, target) {
                let (_, a_bf16) = decode_peft_tensor(st, &a_name, &[rank, in_dim])?;
                let (_, b_bf16) = decode_peft_tensor(st, &b_name, &[out_dim, rank])?;
                let a_buf = dev.device_buffer_from_slice(&a_bf16)?;
                let b_buf = dev.device_buffer_from_slice(&b_bf16)?;
                ops.push(MergeOp {
                    dst_buf,
                    dst_byte_offset,
                    dst_byte_len: out_dim * in_dim * 2,
                    out_dim,
                    in_dim,
                    a_buf,
                    b_buf,
                });
            }
            Ok(())
        }

        let mut ops: Vec<MergeOp<'_, B>> = Vec::new();

        for (l, layer) in self.layers.iter().enumerate() {
            let hd = layer.head_dim;
            let kv_h = layer.kv_heads;
            let q_dim = n_heads * hd;
            let kv_dim = kv_h * hd;
            let inter = layer.inter_dim;

            match &layer.attn_proj {
                AttnProj::FusedQkv {
                    qkv_proj, k_eq_v, ..
                } => {
                    let has_any = find_peft_pair_names(&st, l, LoraTarget::QProj).is_some()
                        || find_peft_pair_names(&st, l, LoraTarget::KProj).is_some()
                        || (!*k_eq_v && find_peft_pair_names(&st, l, LoraTarget::VProj).is_some());
                    if has_any {
                        let w = expect_bf16_weight(qkv_proj, &format!("layers.{l}.qkv_proj"))?;
                        push_merge_op(
                            &mut ops,
                            dev,
                            &st,
                            rank,
                            w,
                            0,
                            l,
                            LoraTarget::QProj,
                            q_dim,
                            d,
                        )?;
                        push_merge_op(
                            &mut ops,
                            dev,
                            &st,
                            rank,
                            w,
                            q_dim * d * 2,
                            l,
                            LoraTarget::KProj,
                            kv_dim,
                            d,
                        )?;
                        if !*k_eq_v {
                            push_merge_op(
                                &mut ops,
                                dev,
                                &st,
                                rank,
                                w,
                                (q_dim + kv_dim) * d * 2,
                                l,
                                LoraTarget::VProj,
                                kv_dim,
                                d,
                            )?;
                        }
                    }
                }
                AttnProj::SharedQOnly { q_proj } => {
                    if find_peft_pair_names(&st, l, LoraTarget::QProj).is_some() {
                        let w = expect_bf16_weight(q_proj, &format!("layers.{l}.q_proj"))?;
                        push_merge_op(
                            &mut ops,
                            dev,
                            &st,
                            rank,
                            w,
                            0,
                            l,
                            LoraTarget::QProj,
                            q_dim,
                            d,
                        )?;
                    }
                }
            }

            if find_peft_pair_names(&st, l, LoraTarget::OProj).is_some() {
                let w = expect_bf16_weight(&layer.o_proj, &format!("layers.{l}.o_proj"))?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    LoraTarget::OProj,
                    d,
                    q_dim,
                )?;
            }

            if find_peft_pair_names(&st, l, LoraTarget::GateProj).is_some()
                || find_peft_pair_names(&st, l, LoraTarget::UpProj).is_some()
            {
                let w =
                    expect_bf16_weight(&layer.gate_up_proj, &format!("layers.{l}.gate_up_proj"))?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    LoraTarget::GateProj,
                    inter,
                    d,
                )?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    inter * d * 2,
                    l,
                    LoraTarget::UpProj,
                    inter,
                    d,
                )?;
            }

            if find_peft_pair_names(&st, l, LoraTarget::DownProj).is_some() {
                let w = expect_bf16_weight(&layer.down_proj, &format!("layers.{l}.down_proj"))?;
                push_merge_op(
                    &mut ops,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    LoraTarget::DownProj,
                    d,
                    inter,
                )?;
            }
        }

        if ops.is_empty() {
            return Err(StrandsDeciderError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: "no matching LoRA adapter tensors found for this model".to_owned(),
            });
        }

        let mut batch = dev.begin_batch()?;
        for op in &ops {
            let dst = op.dst_buf.slice(op.dst_byte_offset, op.dst_byte_len)?;
            train.bf16_gemm_nn(
                &mut batch,
                op.b_buf.view(),
                op.a_buf.view(),
                dst,
                op.out_dim,
                rank,
                op.in_dim,
                scale,
                1.0,
                false,
            )?;
        }
        batch.commit_and_wait()?;
        self.clear_state_kv_cache();
        Ok(ops.len())
    }

    /// Loads a BF16 Strands Decider v2 base checkpoint from `model_dir` and immediately fuses a
    /// PEFT LoRA adapter from `adapter_dir` in-place on GPU (`clade:RES-233`, P3).
    ///
    /// # Errors
    ///
    /// Propagates model loading or PEFT adapter validation/merge errors.
    pub fn load_with_peft_adapter(
        dev: Arc<B>,
        model_dir: &Path,
        adapter_dir: &Path,
    ) -> Result<Self> {
        let model = Self::load(dev, model_dir)?;
        let _merged = model.apply_peft_adapter(adapter_dir)?;
        Ok(model)
    }
}
