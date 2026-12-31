use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_autograd::{FusedGroupQatSteFn, Variable, rms_norm, rope_1d, sdpa_general, swiglu};
use tensa_core::{
    DType, DeviceKind,
    amp::{AutocastGuard, AutocastPolicy},
};
use tensa_nn::{Embedding, Parameter};
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    config::{RerankerConfig, RerankerExportReport},
    data::TokenizedRerankerGroup,
    map_ag, map_nn, map_t,
};
use crate::{
    asr_train::decode_safetensor_to_f32,
    checkpoint::write_atomic_dir_with,
    error::{LmTrainError, Result},
};

#[derive(Debug)]
struct BidirectionalEncoderBlock<B: PrimBackend> {
    input_layernorm: Parameter<B>,
    q_proj: Parameter<B>,
    k_proj: Parameter<B>,
    v_proj: Parameter<B>,
    o_proj: Parameter<B>,
    q_norm: Option<Parameter<B>>,
    k_norm: Option<Parameter<B>>,
    post_attention_layernorm: Parameter<B>,
    gate_proj: Parameter<B>,
    up_proj: Parameter<B>,
    down_proj: Parameter<B>,
}

/// Generic Bidirectional Cross-Encoder Listwise Reranker built on Qwen3-compatible Transformer
/// blocks with batched unmasked bidirectional SDPA, BF16 autocast on GPU, cached QAT/RoPE state,
/// single-op candidate-slot marker pooling, and a scalar FP32 linear head.
#[derive(Debug)]
pub struct BidirectionalRerankerModel<B: PrimBackend + TrainBackend> {
    cfg: RerankerConfig,
    embed_tokens: Embedding<B>,
    layers: Vec<BidirectionalEncoderBlock<B>>,
    final_norm: Parameter<B>,
    score_head_w: Parameter<B>,
    score_head_b: Parameter<B>,
    qat_ops: Option<Arc<SharedQatOps<B>>>,
    qat_active: AtomicBool,
    rope_cos_f32: Tensor<B>,
    rope_sin_f32: Tensor<B>,
    rope_cos_bf16: Option<Tensor<B>>,
    rope_sin_bf16: Option<Tensor<B>>,
}

impl<B: PrimBackend + TrainBackend> BidirectionalRerankerModel<B> {
    /// Constructs a freshly initialized [`BidirectionalRerankerModel`].
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid config or allocation errors.
    pub fn new(dev: &Device<B>, cfg: RerankerConfig) -> Result<Self> {
        cfg.validate()?;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let embed_tokens = Embedding::new(dev, cfg.vocab_size, d).map_err(map_nn)?;
        let mk_linear = |out_d: usize, in_d: usize| -> Result<Parameter<B>> {
            let scale = (1.0 / (in_d.max(1) as f32)).sqrt() * 0.5;
            let t = Tensor::randn(dev, [out_d, in_d])
                .map_err(map_t)?
                .mul_scalar(scale)
                .map_err(map_t)?;
            Ok(Parameter::new(t))
        };
        let mk_ones = |n: usize| -> Result<Parameter<B>> {
            Ok(Parameter::new(
                Tensor::ones(dev, [n], DType::F32).map_err(map_t)?,
            ))
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layers.push(BidirectionalEncoderBlock {
                input_layernorm: mk_ones(d)?,
                q_proj: mk_linear(q_dim, d)?,
                k_proj: mk_linear(kv_dim, d)?,
                v_proj: mk_linear(kv_dim, d)?,
                o_proj: mk_linear(d, q_dim)?,
                q_norm: cfg.has_qk_norm.then(|| mk_ones(cfg.head_dim)).transpose()?,
                k_norm: cfg.has_qk_norm.then(|| mk_ones(cfg.head_dim)).transpose()?,
                post_attention_layernorm: mk_ones(d)?,
                gate_proj: mk_linear(inter, d)?,
                up_proj: mk_linear(inter, d)?,
                down_proj: mk_linear(d, inter)?,
            });
        }

        let final_norm = mk_ones(d)?;
        let score_head_w = mk_linear(1, d)?;
        let score_head_b = Parameter::new(Tensor::zeros(dev, [1], DType::F32).map_err(map_t)?);
        let qat_ops = if cfg.qat_bits.is_some() {
            Some(Arc::new(dev.backend().load_qat_ops()?))
        } else {
            None
        };
        let (rope_cos_f32, rope_sin_f32) =
            build_rope_cos_sin(dev, cfg.max_seq_len.max(16), cfg.head_dim, cfg.rope_theta)?;
        let use_bf16 = dev.backend().caps().kind != DeviceKind::Cpu;
        let (rope_cos_bf16, rope_sin_bf16) = if use_bf16 {
            (
                Some(rope_cos_f32.to_dtype(DType::BF16).map_err(map_t)?),
                Some(rope_sin_f32.to_dtype(DType::BF16).map_err(map_t)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            final_norm,
            score_head_w,
            score_head_b,
            qat_ops,
            qat_active: AtomicBool::new(true),
            rope_cos_f32,
            rope_sin_f32,
            rope_cos_bf16,
            rope_sin_bf16,
        })
    }

    /// Returns the model's [`RerankerConfig`].
    #[must_use]
    pub const fn config(&self) -> &RerankerConfig {
        &self.cfg
    }

    /// Toggles whether Group-STE QAT fake-quantization is active during forward/backward passes.
    pub fn set_qat_active(&self, active: bool) {
        self.qat_active.store(active, Ordering::Relaxed);
    }

    fn apply_linear(&self, x: &Variable<B>, w: &Parameter<B>) -> Result<Variable<B>> {
        let w_var = if self.qat_active.load(Ordering::Relaxed)
            && let (Some(bits), Some(qat_ops)) = (self.cfg.qat_bits, self.qat_ops.as_ref())
        {
            FusedGroupQatSteFn::apply(
                Arc::clone(qat_ops),
                &w.var(),
                bits,
                self.cfg.qat_group_size,
                QatScheme::MlxAffine,
                true,
            )
            .map_err(map_ag)?
        } else {
            w.var()
        };
        x.linear(&w_var, None).map_err(map_ag)
    }

    fn rope_slice(
        &self,
        dev: &Device<B>,
        seq_len: usize,
        use_bf16: bool,
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        let cached_len = self.rope_cos_f32.dims()[2];
        if seq_len <= cached_len {
            if use_bf16 && let (Some(cb), Some(sb)) = (&self.rope_cos_bf16, &self.rope_sin_bf16) {
                return Ok((
                    cb.narrow(2, 0, seq_len).map_err(map_t)?,
                    sb.narrow(2, 0, seq_len).map_err(map_t)?,
                ));
            }
            return Ok((
                self.rope_cos_f32.narrow(2, 0, seq_len).map_err(map_t)?,
                self.rope_sin_f32.narrow(2, 0, seq_len).map_err(map_t)?,
            ));
        }
        let (c, s) = build_rope_cos_sin(dev, seq_len, self.cfg.head_dim, self.cfg.rope_theta)?;
        if use_bf16 {
            Ok((
                c.to_dtype(DType::BF16).map_err(map_t)?,
                s.to_dtype(DType::BF16).map_err(map_t)?,
            ))
        } else {
            Ok((c, s))
        }
    }

    /// Collects all named [`Parameter`]s using canonical HuggingFace/Qwen3 keys plus
    /// `score_head.*`.
    #[must_use]
    pub fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        out.insert(
            "model.embed_tokens.weight".to_owned(),
            self.embed_tokens.weight.clone(),
        );
        for (l, blk) in self.layers.iter().enumerate() {
            let pfx = format!("model.layers.{l}");
            out.insert(
                format!("{pfx}.input_layernorm.weight"),
                blk.input_layernorm.clone(),
            );
            out.insert(format!("{pfx}.self_attn.q_proj.weight"), blk.q_proj.clone());
            out.insert(format!("{pfx}.self_attn.k_proj.weight"), blk.k_proj.clone());
            out.insert(format!("{pfx}.self_attn.v_proj.weight"), blk.v_proj.clone());
            out.insert(format!("{pfx}.self_attn.o_proj.weight"), blk.o_proj.clone());
            if let Some(ref qn) = blk.q_norm {
                out.insert(format!("{pfx}.self_attn.q_norm.weight"), qn.clone());
            }
            if let Some(ref kn) = blk.k_norm {
                out.insert(format!("{pfx}.self_attn.k_norm.weight"), kn.clone());
            }
            out.insert(
                format!("{pfx}.post_attention_layernorm.weight"),
                blk.post_attention_layernorm.clone(),
            );
            out.insert(format!("{pfx}.mlp.gate_proj.weight"), blk.gate_proj.clone());
            out.insert(format!("{pfx}.mlp.up_proj.weight"), blk.up_proj.clone());
            out.insert(format!("{pfx}.mlp.down_proj.weight"), blk.down_proj.clone());
        }
        out.insert("model.norm.weight".to_owned(), self.final_norm.clone());
        out.insert("score_head.weight".to_owned(), self.score_head_w.clone());
        out.insert("score_head.bias".to_owned(), self.score_head_b.clone());
        out
    }

    /// Returns total scalar parameter count.
    #[must_use]
    pub fn total_parameters(&self) -> usize {
        self.named_parameters().values().map(Parameter::numel).sum()
    }

    /// Scores one packed bidirectional candidate group, returning `[K]` scalar FP32 candidate
    /// logits.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on empty sequence or out-of-bounds slot positions.
    pub fn forward_group(
        &self,
        group: &TokenizedRerankerGroup,
        base_score_weight: f32,
    ) -> Result<Variable<B>> {
        let k = group.slot_positions.len();
        self.forward_batch(&[group], base_score_weight)?
            .reshape([k])
            .map_err(map_ag)
    }

    /// Scores a batch of `B` packed bidirectional candidate groups in a single GPU forward pass,
    /// returning `[B, k_max]` FP32 candidate logits.
    ///
    /// Runs the transformer encoder stack in BF16 autocast on GPU backends (keeping master
    /// weights, RMSNorm, SDPA softmax, and the scalar scoring head in FP32), caches RoPE/QAT
    /// state across batches, and gathers all `[B * k_max]` candidate marker slots in a single
    /// `index_select` op with zero per-sample CPU readbacks.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on empty batch, empty sequences, or out-of-bounds
    /// candidate slot positions.
    pub fn forward_batch(
        &self,
        groups: &[&TokenizedRerankerGroup],
        base_score_weight: f32,
    ) -> Result<Variable<B>> {
        if groups.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "reranker forward_batch requires at least 1 group".to_owned(),
            ));
        }
        let b = groups.len();
        let mut s_max = 0_usize;
        let mut s_min = usize::MAX;
        let mut k_max = 0_usize;
        for g in groups {
            let s = g.token_ids.len();
            let k = g.slot_positions.len();
            if s == 0 || k < 2 {
                return Err(LmTrainError::InvalidInput(
                    "reranker group requires non-empty token_ids and >= 2 candidate slots"
                        .to_owned(),
                ));
            }
            for &pos in &g.slot_positions {
                if pos >= s {
                    return Err(LmTrainError::InvalidInput(format!(
                        "reranker slot_position {pos} >= seq_len {s}"
                    )));
                }
            }
            s_max = s_max.max(s);
            s_min = s_min.min(s);
            k_max = k_max.max(k);
        }

        let dev = self.embed_tokens.weight.data().device().clone();
        let use_bf16 = dev.backend().caps().kind != DeviceKind::Cpu;
        let max_tok_id = (self.cfg.vocab_size - 1) as u32;
        let mut ids_i32 = vec![0_i32; b * s_max];
        let mut flat_slots = vec![0_i32; b * k_max];
        for (bi, g) in groups.iter().enumerate() {
            let row_off = bi * s_max;
            for (ti, &id) in g.token_ids.iter().enumerate() {
                ids_i32[row_off + ti] = id.min(max_tok_id) as i32;
            }
            let slot_off = bi * k_max;
            for (ci, &pos) in g.slot_positions.iter().enumerate() {
                flat_slots[slot_off + ci] = (row_off + pos) as i32;
            }
            for ci in g.slot_positions.len()..k_max {
                flat_slots[slot_off + ci] = row_off as i32;
            }
        }

        let attn_bias = if s_min < s_max {
            let mut mask = vec![0.0_f32; b * s_max];
            for (bi, g) in groups.iter().enumerate() {
                let row_off = bi * s_max;
                for ti in g.token_ids.len()..s_max {
                    mask[row_off + ti] = -1e9_f32;
                }
            }
            let mask_t = Tensor::from_slice_f32(&dev, &mask, [b, 1, 1, s_max]).map_err(map_t)?;
            Some(Variable::constant(mask_t))
        } else {
            None
        };

        let ids_t = Tensor::from_slice_i32(&dev, &ids_i32, [b, s_max]).map_err(map_t)?;
        let (cos, sin) = self.rope_slice(&dev, s_max, use_bf16)?;
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;

        let final_h_f32 = {
            let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
            let mut h = self.embed_tokens.forward(&ids_t).map_err(map_nn)?; // [B, S_max, D]
            if use_bf16 && h.dtype() != DType::BF16 {
                h = h.to_dtype(DType::BF16).map_err(map_ag)?;
            }

            for blk in &self.layers {
                let norm1 = rms_norm(&h, Some(&blk.input_layernorm.var()), self.cfg.rms_norm_eps)
                    .map_err(map_ag)?;
                let q = self
                    .apply_linear(&norm1, &blk.q_proj)?
                    .reshape([b, s_max, hq, hd])
                    .map_err(map_ag)?;
                let k_raw = self
                    .apply_linear(&norm1, &blk.k_proj)?
                    .reshape([b, s_max, hkv, hd])
                    .map_err(map_ag)?;
                let v_raw = self
                    .apply_linear(&norm1, &blk.v_proj)?
                    .reshape([b, s_max, hkv, hd])
                    .map_err(map_ag)?;

                let q = if let Some(ref qn) = blk.q_norm {
                    rms_norm(&q, Some(&qn.var()), self.cfg.rms_norm_eps).map_err(map_ag)?
                } else {
                    q
                };
                let k_raw = if let Some(ref kn) = blk.k_norm {
                    rms_norm(&k_raw, Some(&kn.var()), self.cfg.rms_norm_eps).map_err(map_ag)?
                } else {
                    k_raw
                };

                let q_bhsd = rope_1d(&q.permute(&[0, 2, 1, 3]).map_err(map_ag)?, &cos, &sin)
                    .map_err(map_ag)?;
                let k_bhsd = rope_1d(&k_raw.permute(&[0, 2, 1, 3]).map_err(map_ag)?, &cos, &sin)
                    .map_err(map_ag)?;
                let v_bhsd = v_raw.permute(&[0, 2, 1, 3]).map_err(map_ag)?;

                // Batched unmasked bidirectional self-attention (`is_causal = false`, native GQA).
                let ctx = sdpa_general(&q_bhsd, &k_bhsd, &v_bhsd, attn_bias.as_ref(), false, None)
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?
                    .reshape([b, s_max, hq * hd])
                    .map_err(map_ag)?;
                let attn_out = self.apply_linear(&ctx, &blk.o_proj)?;
                h = h.add(&attn_out).map_err(map_ag)?;

                let norm2 = rms_norm(
                    &h,
                    Some(&blk.post_attention_layernorm.var()),
                    self.cfg.rms_norm_eps,
                )
                .map_err(map_ag)?;
                let gate = self.apply_linear(&norm2, &blk.gate_proj)?;
                let up = self.apply_linear(&norm2, &blk.up_proj)?;
                let mlp =
                    self.apply_linear(&swiglu(&gate, &up).map_err(map_ag)?, &blk.down_proj)?;
                h = h.add(&mlp).map_err(map_ag)?;
            }

            let normed = rms_norm(&h, Some(&self.final_norm.var()), self.cfg.rms_norm_eps)
                .map_err(map_ag)?;
            if normed.dtype() != DType::F32 {
                normed.to_dtype(DType::F32).map_err(map_ag)?
            } else {
                normed
            }
        };

        // Single-op batched candidate-slot marker pooling: `[B * S_max, D] -> [B * k_max, D]`.
        let flat_h = final_h_f32
            .reshape([b * s_max, self.cfg.hidden_size])
            .map_err(map_ag)?;
        let slot_idx_t = Tensor::from_slice_i32(&dev, &flat_slots, [b * k_max]).map_err(map_t)?;
        let pooled = flat_h.index_select(0, &slot_idx_t).map_err(map_ag)?;

        let raw_scores = pooled
            .linear(&self.score_head_w.var(), Some(&self.score_head_b.var()))
            .map_err(map_ag)?
            .reshape([b, k_max])
            .map_err(map_ag)?;

        let has_base = base_score_weight != 0.0 && groups.iter().any(|g| g.base_scores.is_some());
        if has_base {
            let mut scaled = vec![0.0_f32; b * k_max];
            for (bi, g) in groups.iter().enumerate() {
                if let Some(ref bs) = g.base_scores {
                    for (ci, &v) in bs.iter().take(k_max).enumerate() {
                        scaled[bi * k_max + ci] = v * base_score_weight;
                    }
                }
            }
            let bs_t = Tensor::from_slice_f32(&dev, &scaled, [b, k_max]).map_err(map_t)?;
            raw_scores.add(&Variable::constant(bs_t)).map_err(map_ag)
        } else {
            Ok(raw_scores)
        }
    }

    /// Initializes matching backbone tensors (`model.embed_tokens.weight`, `model.layers.{0..L}.*`,
    /// `model.norm.weight`) from a pretrained HuggingFace Safetensors directory.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] on shape mismatch or corrupt files.
    #[allow(clippy::disallowed_methods)]
    pub fn load_pretrained_backbone(&self, model_dir: &Path) -> Result<usize> {
        self.load_safetensors_dir(model_dir, false)
    }

    /// Loads all reranker tensors strictly from an exported reranker directory
    /// (`model.safetensors`), verifying that every parameter in this model is restored with exact
    /// shape.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] if any parameter is missing or mismatched.
    #[allow(clippy::disallowed_methods)]
    pub fn load_safetensors_strict(&self, dir: &Path) -> Result<usize> {
        self.load_safetensors_dir(dir, true)
    }

    #[allow(clippy::disallowed_methods)]
    fn load_safetensors_dir(&self, dir: &Path, strict: bool) -> Result<usize> {
        let mut files = Vec::new();
        let single = dir.join("model.safetensors");
        if single.is_file() {
            files.push(single);
        } else if dir.is_dir() {
            for entry in std::fs::read_dir(dir)?.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                {
                    files.push(p);
                }
            }
            files.sort();
        }
        if files.is_empty() {
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: "no .safetensors file found".to_owned(),
            });
        }

        let named = self.named_parameters();
        let mut matched = BTreeMap::<String, bool>::new();
        for file_path in &files {
            let raw = std::fs::read(file_path)?;
            let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
                name: file_path.display().to_string(),
                reason: e.to_string(),
            })?;
            for (name, param) in &named {
                let Ok(tv) = st.tensor(name) else {
                    continue;
                };
                let expected = param.data().dims().to_vec();
                if tv.shape() != expected.as_slice() {
                    return Err(LmTrainError::Weight {
                        name: name.clone(),
                        reason: format!(
                            "shape mismatch: file {:?} vs model {expected:?}",
                            tv.shape()
                        ),
                    });
                }
                let f32_vals = decode_safetensor_to_f32(name, &tv)?;
                let dev = param.data().device().clone();
                let new_t = Tensor::from_slice_f32(&dev, &f32_vals, expected).map_err(map_t)?;
                param.set_data(new_t);
                matched.insert(name.clone(), true);
            }
        }
        if strict && matched.len() != named.len() {
            let missing: Vec<&str> = named
                .keys()
                .filter(|k| !matched.contains_key(*k))
                .map(String::as_str)
                .collect();
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: format!("strict reranker reload missing tensors: {missing:?}"),
            });
        }
        Ok(matched.len())
    }

    /// Exports unwrapped `model.safetensors` + `reranker_config.json` atomically to `out_dir`.
    ///
    /// # Errors
    /// Propagates serialization or filesystem errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_safetensors(&self, out_dir: &Path) -> Result<RerankerExportReport> {
        let named = self.named_parameters();
        let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(named.len());
        let mut total_params = 0_usize;
        for (name, param) in &named {
            let t = param.data();
            let shape = t.dims().to_vec();
            let vals = t.to_vec_f32().map_err(map_t)?;
            total_params += vals.len();
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            raw_bufs.push((name.clone(), shape, bytes));
        }

        let mut views = Vec::with_capacity(raw_bufs.len());
        for (name, shape, bytes) in &raw_bufs {
            let tv = TensorView::new(StDtype::F32, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.push((name.as_str(), tv));
        }
        let st_bytes = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
            name: "model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        let tensor_count = raw_bufs.len();
        let cfg_bytes = serde_json::to_vec_pretty(&self.cfg)?;

        write_atomic_dir_with(out_dir, |staging| {
            std::fs::write(staging.join("model.safetensors"), &st_bytes)?;
            std::fs::write(staging.join("reranker_config.json"), &cfg_bytes)?;
            Ok(())
        })?;

        Ok(RerankerExportReport {
            tensor_count,
            total_params,
            blake3_hex,
        })
    }
}

#[allow(clippy::cast_precision_loss)]
fn build_rope_cos_sin<B: PrimBackend>(
    dev: &Device<B>,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
) -> Result<(Tensor<B>, Tensor<B>)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64));
            let angle = (pos as f64) * freq;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
    }
    let cos = Tensor::from_slice_f32(dev, &cos_v, [1, 1, seq_len, half]).map_err(map_t)?;
    let sin = Tensor::from_slice_f32(dev, &sin_v, [1, 1, seq_len, half]).map_err(map_t)?;
    Ok((cos, sin))
}
