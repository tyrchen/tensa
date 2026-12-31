use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use tracing::{info, warn};

use super::VoxCpm2Model;
use crate::{
    core::error::{Result, VoxCpmError},
    metal_runtime::{LoraWeights, MetalContext, SafetensorsReader},
};

impl VoxCpm2Model {
    /// Load and attach OpenBMB VoxCPM2 LoRA adapter weights from a checkpoint directory
    /// (containing `lora_weights.safetensors` and optional `lora_config.json`) or a direct
    /// `.safetensors` file.
    #[allow(clippy::disallowed_methods)]
    pub fn load_lora(&mut self, lora_path: impl AsRef<Path>) -> Result<usize> {
        let (weights_path, config_path) = resolve_lora_paths(lora_path.as_ref())?;
        let alpha_override = load_lora_alpha(config_path.as_deref())?;

        let reader = SafetensorsReader::open_file(&weights_path)?;
        let mut adapters = build_lora_adapters(&reader, &self.ctx, alpha_override)?;
        let total_pairs = adapters.len();

        // Validate every matching adapter's dimensions BEFORE detaching any active LoRA.
        let mut matched = 0usize;
        matched += self.base_lm.validate_lora("base_lm", &adapters)?;
        matched += self.residual_lm.validate_lora("residual_lm", &adapters)?;
        matched += self.feat_decoder.validate_lora("feat_decoder", &adapters)?;
        for (name, proj) in [
            ("enc_to_lm_proj", &self.enc_to_lm_proj),
            ("lm_to_dit_proj", &self.lm_to_dit_proj),
            ("res_to_dit_proj", &self.res_to_dit_proj),
            ("fusion_concat_proj", &self.fusion_concat_proj),
        ] {
            if let Some(adapter) = adapters.get(name) {
                proj.validate_lora(name, adapter)?;
                matched += 1;
            }
        }
        if matched == 0 {
            return Err(VoxCpmError::Weight {
                key: weights_path.display().to_string(),
                message: format!(
                    "no matching VoxCPM2 LoRA target layers found in checkpoint ({total_pairs} \
                     LoRA pairs parsed)"
                ),
            });
        }

        self.unload_lora();

        let mut applied = 0usize;
        applied += self.base_lm.apply_lora("base_lm", &mut adapters)?;
        applied += self.residual_lm.apply_lora("residual_lm", &mut adapters)?;
        applied += self
            .feat_decoder
            .apply_lora("feat_decoder", &mut adapters)?;

        for (name, proj) in [
            ("enc_to_lm_proj", &mut self.enc_to_lm_proj),
            ("lm_to_dit_proj", &mut self.lm_to_dit_proj),
            ("res_to_dit_proj", &mut self.res_to_dit_proj),
            ("fusion_concat_proj", &mut self.fusion_concat_proj),
        ] {
            if let Some(adapter) = adapters.remove(name) {
                proj.set_lora(Some(adapter))?;
                applied += 1;
            }
        }

        if !adapters.is_empty() {
            warn!(
                skipped = adapters.len(),
                "some LoRA adapter keys did not match VoxCPM2 target modules"
            );
        }

        info!(
            path = %weights_path.display(),
            applied_layers = applied,
            skipped_layers = adapters.len(),
            "loaded VoxCPM2 LoRA adapter"
        );
        Ok(applied)
    }

    /// Detach all active LoRA adapters, restoring the base VoxCPM2 weights cleanly.
    pub fn unload_lora(&mut self) {
        self.base_lm.clear_lora();
        self.residual_lm.clear_lora();
        self.feat_decoder.clear_lora();
        let _ = self.enc_to_lm_proj.set_lora(None);
        let _ = self.lm_to_dit_proj.set_lora(None);
        let _ = self.res_to_dit_proj.set_lora(None);
        let _ = self.fusion_concat_proj.set_lora(None);
    }
}

/// Minimal LoRA config schema compatible with OpenBMB `lora_config.json`.
#[derive(Debug, Deserialize)]
struct LoraConfigFile {
    #[serde(default)]
    lora_config: Option<LoraHyperparams>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    lora_alpha: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct LoraHyperparams {
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    lora_alpha: Option<f32>,
}

#[allow(clippy::disallowed_methods)]
fn resolve_lora_paths(path: &Path) -> Result<(PathBuf, Option<PathBuf>)> {
    if path.is_dir() {
        let weights = path.join("lora_weights.safetensors");
        if !weights.is_file() {
            return Err(VoxCpmError::Config(format!(
                "missing lora_weights.safetensors in LoRA directory {}",
                path.display()
            )));
        }
        let cfg = path.join("lora_config.json");
        let cfg_opt = cfg.is_file().then_some(cfg);
        return Ok((weights, cfg_opt));
    }
    if path.is_file() {
        let cfg_opt = path
            .parent()
            .map(|p| p.join("lora_config.json"))
            .filter(|p| p.is_file());
        return Ok((path.to_path_buf(), cfg_opt));
    }
    Err(VoxCpmError::InvalidInput(format!(
        "LoRA checkpoint path '{}' does not exist",
        path.display()
    )))
}

#[allow(clippy::disallowed_methods)]
fn load_lora_alpha(config_path: Option<&Path>) -> Result<Option<f32>> {
    let Some(path) = config_path else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(path).map_err(|e| VoxCpmError::io_path(path, e))?;
    let parsed: LoraConfigFile = serde_json::from_str(&raw)
        .map_err(|e| VoxCpmError::Config(format!("invalid {}: {e}", path.display())))?;
    let alpha = parsed
        .lora_config
        .and_then(|c| c.alpha.or(c.lora_alpha))
        .or(parsed.alpha)
        .or(parsed.lora_alpha);
    Ok(alpha)
}

pub(super) fn parse_lora_key(raw_key: &str) -> Option<(String, bool)> {
    let normalized = raw_key.replace("._orig_mod.", ".");
    for (suffix, is_a) in [
        (".lora_A.weight", true),
        (".lora_A", true),
        (".lora_a.weight", true),
        (".lora_a", true),
        (".lora_B.weight", false),
        (".lora_B", false),
        (".lora_b.weight", false),
        (".lora_b", false),
    ] {
        if let Some(prefix) = normalized.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_a));
        }
    }
    None
}

fn build_lora_adapters(
    reader: &SafetensorsReader,
    ctx: &MetalContext,
    alpha_override: Option<f32>,
) -> Result<HashMap<String, LoraWeights>> {
    let mut pairs: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    for key in reader.keys() {
        if let Some((prefix, is_a)) = parse_lora_key(key) {
            let entry = pairs.entry(prefix).or_insert((None, None));
            if is_a {
                entry.0 = Some(key.to_owned());
            } else {
                entry.1 = Some(key.to_owned());
            }
        }
    }

    let mut adapters = HashMap::with_capacity(pairs.len());
    for (prefix, (a_opt, b_opt)) in pairs {
        let (Some(a_key), Some(b_key)) = (a_opt, b_opt) else {
            return Err(VoxCpmError::weight(
                prefix,
                "incomplete LoRA pair (expected both lora_A and lora_B)",
            ));
        };
        let (lora_a, a_shape) = reader.load_bf16_buffer(&a_key, ctx, None)?;
        let (lora_b, b_shape) = reader.load_bf16_buffer(&b_key, ctx, None)?;
        if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] == 0 || a_shape[0] != b_shape[1] {
            return Err(VoxCpmError::weight(
                prefix,
                format!(
                    "incompatible LoRA shapes: lora_A={a_shape:?}, lora_B={b_shape:?} (expected \
                     [r, in] and [out, r])"
                ),
            ));
        }
        let rank = a_shape[0];
        let in_features = a_shape[1];
        let out_features = b_shape[0];
        let alpha = alpha_override.unwrap_or((rank as f32) * 2.0);
        let scale = alpha / (rank as f32);
        adapters.insert(
            prefix,
            LoraWeights {
                lora_a,
                lora_b,
                rank,
                in_features,
                out_features,
                scale,
            },
        );
    }
    Ok(adapters)
}
