//! `#![forbid(unsafe_code)]` Dynamic LoRA Hot-Mount Adapter Runtime (`clade:DES-478` V5-P4).
//!
//! Loads HuggingFace PEFT / `tensa train` LoRA checkpoints (`adapter_config.json` +
//! `adapter_model.safetensors`) into tiny BF16 GPU buffers and attaches them onto an already-loaded
//! [`crate::engine::Qwen4Model`] without touching the 4-bit base weights or rebuilding
//! `MTLResidencySet`.
//!
//! Supports both standalone projections (`o_proj`, `out_proj`, `shared_down`) and sub-slices of
//! fused projections (`q_proj`, `k_proj`, `v_proj` inside `qsa.in_proj`; `gate_proj`, `up_proj`
//! inside `mlp.shared_gate_up`). When no adapter is attached, forward paths pay zero GPU launches
//! and zero extra barriers.

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
};

use serde::Deserialize;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, DeviceView, LoraParams, Placement, Qwen4Kernels,
    SafetensorsRepo,
};

use crate::engine::error::{EngineError, Result};

/// Row chunk size for the shared FP32 LoRA intermediate buffer `mid[chunk_s, max_rank]`.
/// Keeps scratch memory tiny (e.g. `64 * 64 * 4 = 16 KiB`) while supporting arbitrarily long
/// prefills (`S >> 64`) via sequential view slicing.
const LORA_MID_CHUNK_S: u32 = 64;

/// Subset of Qwen4 linear projections addressable by a PEFT / `tensa train` LoRA adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LoraTargetModule {
    /// QSA query projection slice (`col_offset = 0` inside `qsa.in_proj`).
    QsaQ,
    /// QSA key projection slice (`col_offset = qsa.splits[0]` inside `qsa.in_proj`).
    QsaK,
    /// QSA value projection slice (`col_offset = qsa.splits[1]` inside `qsa.in_proj`).
    QsaV,
    /// Full fused QSA input projection (`col_offset = 0` on `qsa.in_proj`).
    QsaInProj,
    /// QSA output projection (`qsa.o_proj`).
    QsaO,
    /// Full fused GDN input projection (`gdn.in_proj`).
    GdnInProj,
    /// GDN output projection (`gdn.out_proj`).
    GdnOutProj,
    /// Shared MoE expert gate projection (`col_offset = 0` inside `mlp.shared_gate_up`).
    SharedGate,
    /// Shared MoE expert up projection (`col_offset = shared_dim` inside `mlp.shared_gate_up`).
    SharedUp,
    /// Shared MoE expert down projection (`mlp.shared_down`).
    SharedDown,
}

/// Parsed subset of HuggingFace PEFT `adapter_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct LoraConfig {
    /// Default LoRA rank `r` (may be overridden per tensor shape in the safetensors header).
    #[serde(default = "default_lora_rank")]
    pub r: u32,
    /// Scaling numerator (`scale = lora_alpha / r`).
    #[serde(default = "default_lora_alpha")]
    pub lora_alpha: f32,
}

const fn default_lora_rank() -> u32 {
    16
}

const fn default_lora_alpha() -> f32 {
    16.0
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            r: default_lora_rank(),
            lora_alpha: default_lora_alpha(),
        }
    }
}

/// One `(A, B)` low-rank pair loaded on GPU in BF16.
#[derive(Debug)]
pub struct LoraMatrixPair<B: Backend> {
    /// Down-projection matrix `A` of shape `[rank, in_dim]` in BF16.
    pub a: B::Buffer,
    /// Up-projection matrix `B` of shape `[out_dim, rank]` in BF16.
    pub b: B::Buffer,
    /// Input width `K`.
    pub in_dim: u32,
    /// Output width `N`.
    pub out_dim: u32,
    /// Low-rank bottleneck `R`.
    pub rank: u32,
    /// Effective scale (`lora_alpha / rank`).
    pub scale: f32,
}

/// Complete LoRA adapter loaded onto GPU backend `B`, ready for hot-mount onto a
/// [`crate::engine::Qwen4Model`].
#[derive(Debug)]
pub struct LoraAdapter<B: Backend> {
    /// Human-readable adapter label (usually directory name).
    pub name: String,
    /// Parsed PEFT config.
    pub config: LoraConfig,
    /// Loaded `(layer_idx, target_module) -> (A, B)` pairs.
    pub pairs: BTreeMap<(usize, LoraTargetModule), Arc<LoraMatrixPair<B>>>,
    /// Reusable FP32 intermediate buffer of shape `[LORA_MID_CHUNK_S, max_rank]`.
    pub mid_buf: Arc<B::Buffer>,
    /// Maximum rank across all loaded pairs (at least `1`).
    pub max_rank: u32,
}

impl<B: Backend> LoraAdapter<B> {
    /// Loads a PEFT / `tensa train` LoRA directory containing `adapter_config.json` (optional;
    /// falls back to `r` inferred from tensor shapes and `scale = 1.0`) and
    /// `adapter_model.safetensors` (or `lora.safetensors` / `model.safetensors`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the safetensors file is missing, contains malformed tensor
    /// shapes, or has zero recognized Qwen4 LoRA pairs.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(ctx: &B, adapter_dir: &Path) -> Result<Self> {
        let cfg_path = adapter_dir.join("adapter_config.json");
        let config: LoraConfig = if cfg_path.exists() {
            let text = std::fs::read_to_string(&cfg_path).map_err(|e| {
                EngineError::InvalidConfig(format!("failed to read {}: {e}", cfg_path.display()))
            })?;
            serde_json::from_str(&text).map_err(|e| {
                EngineError::InvalidConfig(format!("invalid {}: {e}", cfg_path.display()))
            })?
        } else {
            LoraConfig::default()
        };

        let weights_path = [
            "adapter_model.safetensors",
            "lora.safetensors",
            "model.safetensors",
        ]
        .into_iter()
        .map(|f| adapter_dir.join(f))
        .find(|p| p.exists())
        .ok_or_else(|| {
            EngineError::InvalidConfig(format!(
                "no adapter_model.safetensors / lora.safetensors / model.safetensors in {}",
                adapter_dir.display()
            ))
        })?;

        let repo = SafetensorsRepo::open_file(&weights_path)?;
        let mut a_names: HashMap<(usize, LoraTargetModule), String> = HashMap::new();
        let mut b_names: HashMap<(usize, LoraTargetModule), String> = HashMap::new();

        for name in repo.tensor_names() {
            if let Some((layer_idx, target, is_a)) = parse_lora_tensor_name(name) {
                if is_a {
                    a_names.insert((layer_idx, target), name.to_owned());
                } else {
                    b_names.insert((layer_idx, target), name.to_owned());
                }
            }
        }

        let mut pairs = BTreeMap::new();
        let mut max_rank = 1_u32;

        for (key, a_name) in &a_names {
            let Some(b_name) = b_names.get(key) else {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA tensor `{a_name}` has no matching lora_B partner"
                )));
            };
            let a_meta = repo.meta(a_name).ok_or_else(|| {
                EngineError::InvalidConfig(format!("missing metadata for `{a_name}`"))
            })?;
            let b_meta = repo.meta(b_name).ok_or_else(|| {
                EngineError::InvalidConfig(format!("missing metadata for `{b_name}`"))
            })?;
            if a_meta.shape.len() != 2 || b_meta.shape.len() != 2 {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA tensors `{a_name}` / `{b_name}` must be 2D"
                )));
            }
            let rank = u32::try_from(a_meta.shape[0]).map_err(|_| {
                EngineError::InvalidConfig(format!("LoRA rank overflow in `{a_name}`"))
            })?;
            let in_dim = u32::try_from(a_meta.shape[1]).map_err(|_| {
                EngineError::InvalidConfig(format!("LoRA in_dim overflow in `{a_name}`"))
            })?;
            let out_dim = u32::try_from(b_meta.shape[0]).map_err(|_| {
                EngineError::InvalidConfig(format!("LoRA out_dim overflow in `{b_name}`"))
            })?;
            let b_rank = u32::try_from(b_meta.shape[1]).map_err(|_| {
                EngineError::InvalidConfig(format!("LoRA rank overflow in `{b_name}`"))
            })?;
            if rank == 0 || rank != b_rank {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA rank mismatch between `{a_name}` ({rank}) and `{b_name}` ({b_rank})"
                )));
            }
            let scale = if cfg_path.exists() {
                config.lora_alpha / (rank as f32)
            } else {
                1.0
            };
            let a = repo.load_bf16_converting(ctx, a_name)?;
            let b = repo.load_bf16_converting(ctx, b_name)?;
            max_rank = max_rank.max(rank);
            pairs.insert(
                *key,
                Arc::new(LoraMatrixPair {
                    a,
                    b,
                    in_dim,
                    out_dim,
                    rank,
                    scale,
                }),
            );
        }

        if pairs.is_empty() {
            return Err(EngineError::InvalidConfig(format!(
                "no recognized Qwen4 LoRA (lora_A/lora_B) pairs found in {}",
                weights_path.display()
            )));
        }

        let mid_bytes = (LORA_MID_CHUNK_S as usize)
            .saturating_mul(max_rank as usize)
            .saturating_mul(4);
        let mid_buf = Arc::new(ctx.alloc_zeroed_buffer(mid_bytes, Placement::Device)?);
        let name = adapter_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("lora")
            .to_owned();

        Ok(Self {
            name,
            config,
            pairs,
            mid_buf,
            max_rank,
        })
    }

    /// Number of loaded `(A, B)` projection pairs.
    #[must_use]
    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    /// Total GPU memory footprint of the loaded LoRA BF16 weights + scratch buffer in bytes.
    #[must_use]
    pub fn gpu_bytes(&self) -> usize {
        let weights: usize = self
            .pairs
            .values()
            .map(|p| p.a.len_bytes() + p.b.len_bytes())
            .sum();
        weights + self.mid_buf.len_bytes()
    }
}

/// One bound slice attached to a base projection output buffer (`y[s, col_offset..+out_dim]`).
#[derive(Debug, Clone)]
pub(crate) struct LoraBoundSlice<B: Backend> {
    pub(crate) pair: Arc<LoraMatrixPair<B>>,
    pub(crate) col_offset: u32,
}

/// Runtime hook stored on a layer's projection (`Qsa`, `Gdn`, or `Moe` shared MLP).
/// Holds 1 or more non-overlapping column slices and the adapter's shared FP32 `mid_buf`.
#[derive(Debug, Clone)]
pub(crate) struct LoraProjectionHook<B: Backend> {
    pub(crate) slices: Vec<LoraBoundSlice<B>>,
    pub(crate) mid_buf: Arc<B::Buffer>,
}

impl<B: Backend> LoraProjectionHook<B> {
    /// Applies every bound LoRA slice in-place onto `y[s, out_stride]` after the base matmul.
    ///
    /// Caller must ensure `y` already holds the completed base projection output (this method
    /// inserts the necessary barrier before reading `y` / writing `mid_buf`, and leaves a final
    /// barrier when finished so downstream consumers see the updated `y`).
    pub(crate) fn encode_apply(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        s: u32,
        out_stride: u32,
    ) -> Result<()> {
        if s == 0 || self.slices.is_empty() {
            return Ok(());
        }
        for slice in &self.slices {
            let p = &slice.pair;
            let in_row_bytes = (p.in_dim as usize) * 2;
            let out_row_bytes = (out_stride as usize) * 2;
            let mut row = 0_u32;
            while row < s {
                let chunk = (s - row).min(LORA_MID_CHUNK_S);
                let x_sub = x.subslice(
                    (row as usize) * in_row_bytes,
                    (chunk as usize) * in_row_bytes,
                )?;
                let y_sub = y.subslice(
                    (row as usize) * out_row_bytes,
                    (chunk as usize) * out_row_bytes,
                )?;
                let mid_bytes = (chunk as usize) * (p.rank as usize) * 4;
                let mid_sub = self.mid_buf.view().subslice(0, mid_bytes)?;
                let params = LoraParams {
                    s: chunk,
                    in_dim: p.in_dim,
                    rank: p.rank,
                    out_dim: p.out_dim,
                    out_stride,
                    col_offset: slice.col_offset,
                    scale: p.scale,
                    _pad0: 0,
                };
                pipes.lora_project_a_bf16(batch, x_sub, p.a.view(), mid_sub, params)?;
                batch.barrier()?;
                pipes.lora_add_b_bf16(batch, mid_sub, p.b.view(), y_sub, params)?;
                batch.barrier()?;
                row += chunk;
            }
        }
        Ok(())
    }
}

/// Parses a PEFT / `tensa train` tensor name into `(layer_idx, LoraTargetModule, is_lora_a)`.
#[must_use]
pub fn parse_lora_tensor_name(name: &str) -> Option<(usize, LoraTargetModule, bool)> {
    let layers_pos = name.find("layers.")?;
    let after_layers = &name[layers_pos + "layers.".len()..];
    let dot_pos = after_layers.find('.')?;
    let layer_idx: usize = after_layers[..dot_pos].parse().ok()?;
    let rest = &after_layers[dot_pos + 1..];

    let (module_path, is_a) = if let Some(prefix) = rest
        .strip_suffix(".lora_A.weight")
        .or_else(|| rest.strip_suffix(".lora_a.weight"))
        .or_else(|| rest.strip_suffix(".lora_A.default.weight"))
        .or_else(|| rest.strip_suffix(".lora_a.default.weight"))
    {
        (prefix, true)
    } else {
        let prefix = rest
            .strip_suffix(".lora_B.weight")
            .or_else(|| rest.strip_suffix(".lora_b.weight"))
            .or_else(|| rest.strip_suffix(".lora_B.default.weight"))
            .or_else(|| rest.strip_suffix(".lora_b.default.weight"))?;
        (prefix, false)
    };

    let target = match module_path {
        "self_attn.q_proj" | "q_proj" => LoraTargetModule::QsaQ,
        "self_attn.k_proj" | "k_proj" => LoraTargetModule::QsaK,
        "self_attn.v_proj" | "v_proj" => LoraTargetModule::QsaV,
        "self_attn.in_proj" => LoraTargetModule::QsaInProj,
        "self_attn.o_proj" | "o_proj" => LoraTargetModule::QsaO,
        "linear_attn.in_proj" | "linear_attn.in_proj_qkv" | "linear_attn.in_proj_qkvz" => {
            LoraTargetModule::GdnInProj
        }
        "linear_attn.out_proj" | "out_proj" => LoraTargetModule::GdnOutProj,
        "mlp.shared_expert.gate_proj" | "mlp.gate_proj" | "gate_proj" => {
            LoraTargetModule::SharedGate
        }
        "mlp.shared_expert.up_proj" | "mlp.up_proj" | "up_proj" => LoraTargetModule::SharedUp,
        "mlp.shared_expert.down_proj" | "mlp.down_proj" | "down_proj" => {
            LoraTargetModule::SharedDown
        }
        _ => return None,
    };

    Some((layer_idx, target, is_a))
}

/// Reads optional `TENSA_LORA_DIR` environment variable.
#[must_use]
pub fn lora_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var("TENSA_LORA_DIR")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_peft_and_tensa_lora_tensor_names() {
        assert_eq!(
            parse_lora_tensor_name(
                "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
            ),
            Some((3, LoraTargetModule::QsaQ, true))
        );
        assert_eq!(
            parse_lora_tensor_name("model.layers.7.self_attn.o_proj.lora_B.default.weight"),
            Some((7, LoraTargetModule::QsaO, false))
        );
        assert_eq!(
            parse_lora_tensor_name("layers.0.linear_attn.out_proj.lora_a.weight"),
            Some((0, LoraTargetModule::GdnOutProj, true))
        );
        assert_eq!(
            parse_lora_tensor_name(
                "language_model.model.layers.12.mlp.shared_expert.down_proj.lora_B.weight"
            ),
            Some((12, LoraTargetModule::SharedDown, false))
        );
        assert_eq!(parse_lora_tensor_name("model.embed_tokens.weight"), None);
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_load_peft_dir_and_apply_lora_hook_on_metal() {
        use half::bf16;

        let tmp = std::env::temp_dir().join(format!("tensa_v5_lora_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir");

        // Build a minimal valid PEFT safetensors file with one QSA q_proj and one k_proj pair.
        let in_dim = 16_usize;
        let rank = 4_usize;
        let q_out = 8_usize;
        let k_out = 8_usize;
        let out_stride = 24_usize;

        let a_q: Vec<f32> = (0..rank * in_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let b_q: Vec<f32> = (0..q_out * rank)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
            .collect();
        let a_k: Vec<f32> = (0..rank * in_dim)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.04)
            .collect();
        let b_k: Vec<f32> = (0..k_out * rank)
            .map(|i| ((i % 6) as f32 - 2.5) * 0.04)
            .collect();

        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let b_aq = to_bytes(&a_q);
        let b_bq = to_bytes(&b_q);
        let b_ak = to_bytes(&a_k);
        let b_bk = to_bytes(&b_k);

        let mut payload = Vec::new();
        let mut header_entries = Vec::new();
        for (name, shape, bytes) in [
            (
                "model.layers.3.self_attn.q_proj.lora_A.weight",
                [rank, in_dim],
                &b_aq,
            ),
            (
                "model.layers.3.self_attn.q_proj.lora_B.weight",
                [q_out, rank],
                &b_bq,
            ),
            (
                "model.layers.3.self_attn.k_proj.lora_A.weight",
                [rank, in_dim],
                &b_ak,
            ),
            (
                "model.layers.3.self_attn.k_proj.lora_B.weight",
                [k_out, rank],
                &b_bk,
            ),
        ] {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{start},\
                 {end}]}}",
                shape[0], shape[1]
            ));
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let header_bytes = header_json.as_bytes();
        let mut st_file = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        st_file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(header_bytes);
        st_file.extend_from_slice(&payload);

        std::fs::write(tmp.join("adapter_model.safetensors"), &st_file).expect("write st");
        std::fs::write(
            tmp.join("adapter_config.json"),
            r#"{"r": 4, "lora_alpha": 8.0}"#,
        )
        .expect("write cfg");

        let ctx = crate::engine::DefaultBackend::open().expect("metal");
        let pipes = Qwen4Kernels::load(&ctx).expect("kernels");
        let adapter = LoraAdapter::from_dir(&ctx, &tmp).expect("load adapter");
        assert_eq!(adapter.pair_count(), 2);
        assert!(adapter.gpu_bytes() > 0);

        let q_pair = adapter
            .pairs
            .get(&(3, LoraTargetModule::QsaQ))
            .expect("q_proj")
            .clone();
        let k_pair = adapter
            .pairs
            .get(&(3, LoraTargetModule::QsaK))
            .expect("k_proj")
            .clone();
        assert!((q_pair.scale - 2.0).abs() < 1e-6);

        let hook = LoraProjectionHook {
            slices: vec![
                LoraBoundSlice {
                    pair: q_pair,
                    col_offset: 0,
                },
                LoraBoundSlice {
                    pair: k_pair,
                    col_offset: q_out as u32,
                },
            ],
            mid_buf: adapter.mid_buf.clone(),
        };

        // Exercise S = 70 (> LORA_MID_CHUNK_S = 64) to verify multi-chunk sliding window!
        let s = 70_usize;
        let x: Vec<bf16> = (0..s * in_dim)
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.1))
            .collect();
        let y_init: Vec<bf16> = (0..s * out_stride)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05))
            .collect();

        let x_buf = ctx.buffer_from_slice(&x).expect("x");
        let y_buf = ctx.buffer_from_slice(&y_init).expect("y");
        let mut batch = ctx.begin_batch().expect("batch");
        hook.encode_apply(
            &pipes,
            &mut batch,
            x_buf.view(),
            y_buf.view(),
            s as u32,
            out_stride as u32,
        )
        .expect("apply hook");
        batch.commit_and_wait().expect("commit");

        let y_gpu: Vec<bf16> = y_buf.to_vec().expect("read y");
        // Verify tail untouched columns (16..24) stayed bit-identical and slices shifted
        // accurately.
        let mut max_err = 0.0_f32;
        for row in 0..s {
            for col in (q_out + k_out)..out_stride {
                let off = row * out_stride + col;
                assert_eq!(y_gpu[off].to_bits(), y_init[off].to_bits());
            }
            for col in 0..q_out {
                let mut delta = 0.0_f32;
                for r in 0..rank {
                    let mut m = 0.0_f32;
                    for k in 0..in_dim {
                        m += x[row * in_dim + k].to_f32()
                            * bf16::from_f32(a_q[r * in_dim + k]).to_f32();
                    }
                    delta += m * bf16::from_f32(b_q[col * rank + r]).to_f32();
                }
                let off = row * out_stride + col;
                let expected = y_init[off].to_f32() + 2.0 * delta;
                max_err = max_err.max((y_gpu[off].to_f32() - expected).abs());
            }
        }
        assert!(max_err < 0.02, "multi-chunk LoRA hook max_err={max_err}");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
