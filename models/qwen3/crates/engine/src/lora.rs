//! Multi-LoRA sidecar loader packing per-layer low-rank `(lora_A, lora_B)` FP16 matrices into one
//! contiguous GPU buffer per adapter via [`tensa_core::SafetensorsRepo`] and
//! [`tensa_core::UnifiedArenaBuilder`] (`clade:DES-509`).

use std::path::Path;

use tensa_core::{Backend, SafetensorsRepo, UnifiedArenaBuilder};

use crate::{
    error::{Qwen3Error, Result},
    weights::{Qwen3Config, WeightSpan},
};

/// One low-rank `(A [rank, in_dim], B [out_dim, rank])` FP16 projection inside an adapter arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoraPair {
    /// `lora_A` `[rank, in_dim]` in FP16.
    pub a_mat: WeightSpan,
    /// `lora_B` `[out_dim, rank]` in FP16.
    pub b_mat: WeightSpan,
    /// Adapter rank `R`.
    pub rank: u32,
    /// Input hidden dimension `K`.
    pub in_dim: u32,
    /// Output projection dimension `N`.
    pub out_dim: u32,
}

/// Optional per-projection `LoRA` pairs for one Transformer layer.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LoraLayer {
    /// Query projection (`q_proj`).
    pub q: Option<LoraPair>,
    /// Key projection (`k_proj`).
    pub k: Option<LoraPair>,
    /// Value projection (`v_proj`).
    pub v: Option<LoraPair>,
    /// Output projection (`o_proj`).
    pub o: Option<LoraPair>,
    /// MLP gate projection (`gate_proj`).
    pub gate: Option<LoraPair>,
    /// MLP up projection (`up_proj`).
    pub up: Option<LoraPair>,
    /// MLP down projection (`down_proj`).
    pub down: Option<LoraPair>,
}

impl LoraLayer {
    /// Returns `true` if either `gate` or `up` carries a `LoRA` delta on this layer.
    #[must_use]
    pub const fn has_gate_or_up(&self) -> bool {
        self.gate.is_some() || self.up.is_some()
    }
}

/// Hot-mounted low-rank adapter backed by one contiguous FP16 GPU buffer.
#[derive(Debug)]
pub struct LoraAdapter<B: Backend> {
    /// Unique adapter identifier.
    pub id: String,
    /// Unified FP16 GPU buffer holding all `lora_A` and `lora_B` weights for this adapter.
    pub arena: B::Buffer,
    /// Per-layer projection spans (`len == num_hidden_layers`).
    pub layers: Vec<LoraLayer>,
}

impl<B: Backend> LoraAdapter<B> {
    /// Maximum `LoRA` rank across all projections in this adapter (`0` if empty).
    #[must_use]
    pub fn max_rank(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|l| [l.q, l.k, l.v, l.o, l.gate, l.up, l.down])
            .flatten()
            .map(|p| p.rank as usize)
            .max()
            .unwrap_or(0)
    }

    /// Returns `true` if any layer attaches a `gate_proj` or `up_proj` `LoRA`.
    #[must_use]
    pub fn has_any_gate_or_up(&self) -> bool {
        self.layers.iter().any(LoraLayer::has_gate_or_up)
    }

    /// Validates that every layer's projection pairs match the target model configuration's
    /// `(in_dim, out_dim)` dimensions and layer count.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3Error::Weights`] if the layer count or any `(in_dim, out_dim)` mismatches
    /// `cfg`.
    pub fn validate_against_config(&self, cfg: &Qwen3Config) -> Result<()> {
        if self.layers.len() != cfg.num_hidden_layers {
            return Err(Qwen3Error::Weights(format!(
                "LoRA adapter `{}` has {} layers, expected {}",
                self.id,
                self.layers.len(),
                cfg.num_hidden_layers
            )));
        }
        let head_dim = cfg.effective_head_dim();
        let h = u32::try_from(cfg.hidden_size)
            .map_err(|_| Qwen3Error::Weights("hidden_size overflow".to_owned()))?;
        let inter = u32::try_from(cfg.intermediate_size)
            .map_err(|_| Qwen3Error::Weights("intermediate_size overflow".to_owned()))?;
        let q_dim = u32::try_from(cfg.num_attention_heads * head_dim)
            .map_err(|_| Qwen3Error::Weights("q_dim overflow".to_owned()))?;
        let kv_dim = u32::try_from(cfg.num_key_value_heads * head_dim)
            .map_err(|_| Qwen3Error::Weights("kv_dim overflow".to_owned()))?;

        for (idx, layer) in self.layers.iter().enumerate() {
            for (proj, pair, exp_in, exp_out) in [
                ("self_attn.q_proj", layer.q, h, q_dim),
                ("self_attn.k_proj", layer.k, h, kv_dim),
                ("self_attn.v_proj", layer.v, h, kv_dim),
                ("self_attn.o_proj", layer.o, q_dim, h),
                ("mlp.gate_proj", layer.gate, h, inter),
                ("mlp.up_proj", layer.up, h, inter),
                ("mlp.down_proj", layer.down, inter, h),
            ] {
                if let Some(p) = pair
                    && (p.in_dim != exp_in || p.out_dim != exp_out)
                {
                    return Err(Qwen3Error::Weights(format!(
                        "LoRA adapter `{}` layer {idx} `{proj}` dimension mismatch: got ({}x{}), \
                         expected ({exp_in}x{exp_out})",
                        self.id, p.in_dim, p.out_dim
                    )));
                }
            }
        }
        Ok(())
    }
}

fn find_tensor_name(repo: &SafetensorsRepo, candidates: &[String]) -> Option<String> {
    candidates.iter().find(|n| repo.contains(n)).cloned()
}

fn take_lora_pair(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    layer_prefix: &str,
    proj: &str,
) -> Result<Option<LoraPair>> {
    let a_candidates = [
        format!("{layer_prefix}.{proj}.lora_A"),
        format!("{layer_prefix}.{proj}.lora_A.weight"),
        format!("base_model.model.{layer_prefix}.{proj}.lora_A.weight"),
        format!("base_model.model.{layer_prefix}.{proj}.lora_A"),
    ];
    let b_candidates = [
        format!("{layer_prefix}.{proj}.lora_B"),
        format!("{layer_prefix}.{proj}.lora_B.weight"),
        format!("base_model.model.{layer_prefix}.{proj}.lora_B.weight"),
        format!("base_model.model.{layer_prefix}.{proj}.lora_B"),
    ];

    let (Some(a_name), Some(b_name)) = (
        find_tensor_name(repo, &a_candidates),
        find_tensor_name(repo, &b_candidates),
    ) else {
        return Ok(None);
    };
    let a_shape = repo
        .meta(&a_name)
        .map(|m| m.shape.clone())
        .ok_or_else(|| Qwen3Error::Weights(format!("missing tensor `{a_name}`")))?;
    let b_shape = repo
        .meta(&b_name)
        .map(|m| m.shape.clone())
        .ok_or_else(|| Qwen3Error::Weights(format!("missing tensor `{b_name}`")))?;

    if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] != b_shape[1] {
        return Err(Qwen3Error::Weights(format!(
            "invalid LoRA shapes for `{layer_prefix}.{proj}`: A={a_shape:?}, B={b_shape:?}"
        )));
    }
    let rank = u32::try_from(a_shape[0])
        .map_err(|_| Qwen3Error::Weights("LoRA rank overflow".to_owned()))?;
    let in_dim = u32::try_from(a_shape[1])
        .map_err(|_| Qwen3Error::Weights("LoRA in_dim overflow".to_owned()))?;
    let out_dim = u32::try_from(b_shape[0])
        .map_err(|_| Qwen3Error::Weights("LoRA out_dim overflow".to_owned()))?;
    if rank == 0 {
        return Ok(None);
    }

    let a_mat = builder
        .push_tensors_as_f16(repo, &[a_name.as_str()])?
        .into();
    let b_mat = builder
        .push_tensors_as_f16(repo, &[b_name.as_str()])?
        .into();
    Ok(Some(LoraPair {
        a_mat,
        b_mat,
        rank,
        in_dim,
        out_dim,
    }))
}

/// Loads a `.safetensors` Multi-LoRA adapter into one contiguous FP16 GPU buffer via direct
/// `pread`.
///
/// # Errors
///
/// Returns [`Qwen3Error`] if the file cannot be read/parsed, shapes mismatch, or zero layers
/// match `0..num_hidden_layers`.
pub fn load_lora_adapter<B: Backend>(
    dev: &B,
    id: &str,
    path: &Path,
    num_hidden_layers: usize,
) -> Result<LoraAdapter<B>> {
    let repo = SafetensorsRepo::open_file(path)
        .map_err(|e| Qwen3Error::Weights(format!("invalid LoRA {}: {e}", path.display())))?;

    let mut builder = UnifiedArenaBuilder::new();
    let mut layers = Vec::with_capacity(num_hidden_layers);
    let mut loaded_any = false;

    for idx in 0..num_hidden_layers {
        let prefix = format!("model.layers.{idx}");
        let q = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.q_proj")?;
        let k = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.k_proj")?;
        let v = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.v_proj")?;
        let o = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.o_proj")?;
        let gate = take_lora_pair(&mut builder, &repo, &prefix, "mlp.gate_proj")?;
        let up = take_lora_pair(&mut builder, &repo, &prefix, "mlp.up_proj")?;
        let down = take_lora_pair(&mut builder, &repo, &prefix, "mlp.down_proj")?;

        if q.is_some()
            || k.is_some()
            || v.is_some()
            || o.is_some()
            || gate.is_some()
            || up.is_some()
            || down.is_some()
        {
            loaded_any = true;
        }
        layers.push(LoraLayer {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
        });
    }

    if !loaded_any {
        return Err(Qwen3Error::Weights(format!(
            "LoRA adapter `{id}` at {} matched 0 layers (expected 0..{num_hidden_layers})",
            path.display()
        )));
    }
    let (arena, _) = builder.build(dev, Some(&repo))?;
    Ok(LoraAdapter {
        id: id.to_owned(),
        arena,
        layers,
    })
}
