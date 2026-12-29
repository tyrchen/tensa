//! Per-module mixed-precision Group-STE QAT recipes and regex/glob parameter-group policies
//! (`clade:DES-545` §4.1–4.2, `clade:PLAN-125` PR-2.1).
//!
//! 100% generic rule-based configuration with zero domain-specific module names hardcoded.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_ops::QatScheme;

use crate::error::{LmTrainError, Result};

/// Quantization specification for a single module matched by [`QatRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct QatModuleSpec {
    /// Quantization scheme (`mlxAffine` or `symmetric`).
    #[serde(default)]
    pub scheme: QatSchemeConfig,
    /// Bit width (`2`, `3`, `4`, `6`, or `8`).
    pub bits: u32,
    /// Elements per quantization group (`32`, `64`, or `128`).
    pub group_size: u32,
}

/// Serializable quantization scheme mirroring [`tensa_ops::QatScheme`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum QatSchemeConfig {
    /// Bit-exact MLX-affine quantization (BF16 scale/bias + exact zero point).
    #[default]
    MlxAffine,
    /// Symmetric signed quantization (`q ∈ [-qmax, qmax]`).
    Symmetric,
}

impl From<QatSchemeConfig> for QatScheme {
    fn from(value: QatSchemeConfig) -> Self {
        match value {
            QatSchemeConfig::MlxAffine => Self::MlxAffine,
            QatSchemeConfig::Symmetric => Self::Symmetric,
        }
    }
}

impl QatModuleSpec {
    /// Convenience constructor for MLX-affine `bits`-bit, `group_size` QAT (e.g., 4-bit gs=64).
    #[must_use]
    pub const fn mlx_affine(bits: u32, group_size: u32) -> Self {
        Self {
            scheme: QatSchemeConfig::MlxAffine,
            bits,
            group_size,
        }
    }

    /// Convenience constructor for symmetric signed QAT.
    #[must_use]
    pub const fn symmetric(bits: u32, group_size: u32) -> Self {
        Self {
            scheme: QatSchemeConfig::Symmetric,
            bits,
            group_size,
        }
    }

    /// Validates bit width and group size against `tensa-ops` Group-STE kernel contracts.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on unsupported `bits` or `group_size`.
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.bits, 2 | 3 | 4 | 6 | 8) {
            return Err(LmTrainError::Config(format!(
                "QatModuleSpec unsupported bits={} (expected 2, 3, 4, 6, or 8)",
                self.bits
            )));
        }
        if !matches!(self.group_size, 32 | 64 | 128) {
            return Err(LmTrainError::Config(format!(
                "QatModuleSpec unsupported group_size={} (expected 32, 64, or 128)",
                self.group_size
            )));
        }
        Ok(())
    }
}

/// Action taken when a [`QatModuleRule`] matches a parameter name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "action", deny_unknown_fields)]
pub enum QatRuleAction {
    /// Apply the specified Group-STE fake quantization to matching weights.
    Quantize {
        /// Scheme, bit-width, and group size to apply.
        #[serde(flatten)]
        spec: QatModuleSpec,
    },
    /// Exclude matching weights from fake quantization (keep full precision / BF16).
    Skip,
}

/// Pattern-matched override rule inside [`QatRecipe`].
///
/// Note: `deny_unknown_fields` is intentionally omitted on this struct because `serde` rejects
/// flattened fields (`#[serde(flatten)]`) when `deny_unknown_fields` is present on the outer
/// container; unknown-field validation is enforced by the inner [`QatModuleSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QatModuleRule {
    /// Glob pattern matched against canonical parameter name (e.g. `*embed*`, `*lm_head*`,
    /// `model.layers.0.*`, `*down_proj*`).
    pub pattern: String,
    /// Action (`quantize` with specific bits/group_size, or `skip`).
    #[serde(flatten)]
    pub action: QatRuleAction,
}

/// Per-module mixed-precision Group-STE QAT recipe (`clade:DES-545` §4.1).
///
/// Rules are evaluated in order; the **last** matching rule wins so specific overrides can follow
/// broader defaults. If no rule matches, [`Self::default_scheme`] is applied.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct QatRecipe {
    /// Default QAT quantization applied to 2D linear weights not overridden by [`Self::rules`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_scheme: Option<QatModuleSpec>,
    /// Ordered list of glob overrides (last matching rule wins).
    pub rules: Vec<QatModuleRule>,
    /// Number of initial optimizer steps during which fake quantization stays disabled to
    /// stabilize early updates (`0` = active from step 0).
    pub warmup_steps: u64,
    /// When `true`, STE backward zeroes gradients for weights outside `[q_lo, q_hi]`.
    pub clip_grad_outside_range: bool,
}

impl QatRecipe {
    /// Validates the default scheme and all override rules.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid bit-width, group size, or empty pattern.
    pub fn validate(&self) -> Result<()> {
        if let Some(ref spec) = self.default_scheme {
            spec.validate()?;
        }
        for (i, r) in self.rules.iter().enumerate() {
            if r.pattern.trim().is_empty() {
                return Err(LmTrainError::Config(format!(
                    "QatRecipe rule {i} has empty pattern"
                )));
            }
            if let QatRuleAction::Quantize { ref spec } = r.action {
                spec.validate()?;
            }
        }
        Ok(())
    }

    /// Resolves the active [`QatModuleSpec`] for `param_name` at optimizer `step`, returning
    /// `None` during warmup, for non-2D parameters, or when skipped by a rule.
    #[must_use]
    pub fn resolve_for_param(
        &self,
        param_name: &str,
        rank: usize,
        last_dim: usize,
        step: u64,
    ) -> Option<QatModuleSpec> {
        if step < self.warmup_steps || rank < 2 {
            return None;
        }
        let mut active = self.default_scheme;
        for rule in &self.rules {
            if glob_match(&rule.pattern, param_name) {
                active = match &rule.action {
                    QatRuleAction::Quantize { spec } => Some(*spec),
                    QatRuleAction::Skip => None,
                };
            }
        }
        active.filter(|spec| last_dim > 0 && last_dim.is_multiple_of(spec.group_size as usize))
    }
}

/// Declarative per-module optimizer parameter-group override (`lr_scale` and optional
/// `weight_decay` / `freeze`) (`clade:DES-545` §4.2, §5.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ParamGroupRule {
    /// Glob pattern matched against canonical parameter name (e.g., `*embed*`,
    /// `model.layers.12.*`, `*projector*`).
    pub pattern: String,
    /// Relative learning rate multiplier (`1.0` = base LR, `0.0` = effectively frozen).
    #[serde(default = "default_lr_scale")]
    pub lr_scale: f32,
    /// Optional explicit weight decay override (`None` inherits 2D decay / 1D no-decay default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_decay: Option<f32>,
    /// When `true`, parameter is excluded from updates (`requires_grad = false`).
    #[serde(default)]
    pub freeze: bool,
}

const fn default_lr_scale() -> f32 {
    1.0
}

impl ParamGroupRule {
    /// Validates rule pattern and numeric bounds.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid pattern, negative/non-finite `lr_scale`, or
    /// negative/non-finite `weight_decay`.
    pub fn validate(&self) -> Result<()> {
        if self.pattern.trim().is_empty() {
            return Err(LmTrainError::Config(
                "ParamGroupRule pattern cannot be empty".to_owned(),
            ));
        }
        if !self.lr_scale.is_finite() || self.lr_scale < 0.0 {
            return Err(LmTrainError::Config(format!(
                "ParamGroupRule '{}' lr_scale must be finite >= 0, got {}",
                self.pattern, self.lr_scale
            )));
        }
        if let Some(wd) = self.weight_decay
            && (!wd.is_finite() || wd < 0.0)
        {
            return Err(LmTrainError::Config(format!(
                "ParamGroupRule '{}' weight_decay must be finite >= 0, got {wd}",
                self.pattern
            )));
        }
        Ok(())
    }
}

/// Effective optimizer policy resolved for one parameter from [`ParamGroupRule`]s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedParamGroupPolicy {
    /// Relative learning rate multiplier.
    pub lr_scale: f32,
    /// Decoupled weight decay for this parameter.
    pub weight_decay: f32,
    /// Whether updates are frozen.
    pub freeze: bool,
}

impl ResolvedParamGroupPolicy {
    /// Evaluates `rules` in order (last matching rule wins) against `param_name`.
    #[must_use]
    pub fn resolve(param_name: &str, default_weight_decay: f32, rules: &[ParamGroupRule]) -> Self {
        let mut policy = Self {
            lr_scale: 1.0,
            weight_decay: default_weight_decay,
            freeze: false,
        };
        for rule in rules {
            if glob_match(&rule.pattern, param_name) {
                policy.lr_scale = rule.lr_scale;
                if let Some(wd) = rule.weight_decay {
                    policy.weight_decay = wd;
                }
                policy.freeze = rule.freeze;
            }
        }
        policy
    }
}

/// Linear-time wildcard glob matcher supporting `*` (0+ chars) and `?` (single char).
/// Guaranteed `O(|pattern| * |text|)` with zero regex compilation or ReDoS exposure.
#[must_use]
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_resolve_qat_recipe_and_param_group_rules() -> Result<()> {
        let recipe = QatRecipe {
            default_scheme: Some(QatModuleSpec::mlx_affine(4, 64)),
            rules: vec![
                QatModuleRule {
                    pattern: "*embed*".to_owned(),
                    action: QatRuleAction::Skip,
                },
                QatModuleRule {
                    pattern: "*lm_head*".to_owned(),
                    action: QatRuleAction::Quantize {
                        spec: QatModuleSpec::mlx_affine(8, 64),
                    },
                },
            ],
            warmup_steps: 5,
            clip_grad_outside_range: true,
        };
        recipe.validate()?;
        // Warmup disables QAT for steps < 5.
        assert!(
            recipe
                .resolve_for_param("model.layers.0.self_attn.q_proj.weight", 2, 1024, 3)
                .is_none()
        );
        // Active after warmup.
        assert_eq!(
            recipe.resolve_for_param("model.layers.0.self_attn.q_proj.weight", 2, 1024, 5),
            Some(QatModuleSpec::mlx_affine(4, 64))
        );
        // Skip rule applies to embeddings.
        assert!(
            recipe
                .resolve_for_param("model.embed_tokens.weight", 2, 1024, 10)
                .is_none()
        );
        // Mixed precision override for lm_head.
        assert_eq!(
            recipe.resolve_for_param("lm_head.weight", 2, 1024, 10),
            Some(QatModuleSpec::mlx_affine(8, 64))
        );
        // Non-2D norms are never quantized.
        assert!(
            recipe
                .resolve_for_param("model.layers.0.input_layernorm.weight", 1, 1024, 10)
                .is_none()
        );

        let pg_rules = vec![ParamGroupRule {
            pattern: "model.layers.12.*".to_owned(),
            lr_scale: 3.0,
            weight_decay: Some(0.0),
            freeze: false,
        }];
        pg_rules[0].validate()?;
        let p = ResolvedParamGroupPolicy::resolve(
            "model.layers.12.mlp.down_proj.weight",
            0.01,
            &pg_rules,
        );
        assert!((p.lr_scale - 3.0).abs() < 1e-6);
        assert_eq!(p.weight_decay, 0.0);
        assert!(!p.freeze);
        Ok(())
    }

    #[test]
    fn test_should_roundtrip_qat_recipe_with_flattened_rules_via_serde_json() -> Result<()> {
        let raw = r#"{
            "defaultScheme": { "scheme": "mlxAffine", "bits": 4, "groupSize": 64 },
            "rules": [
                { "pattern": "*embed*", "action": "skip" },
                { "pattern": "*lm_head*", "action": "quantize", "scheme": "mlxAffine", "bits": 8, "groupSize": 64 }
            ],
            "warmupSteps": 5,
            "clipGradOutsideRange": true
        }"#;
        let parsed: QatRecipe = serde_json::from_str(raw)?;
        parsed.validate()?;
        assert_eq!(parsed.rules.len(), 2);
        assert_eq!(parsed.rules[0].pattern, "*embed*");
        assert_eq!(parsed.rules[0].action, QatRuleAction::Skip);
        assert_eq!(parsed.rules[1].pattern, "*lm_head*");
        assert_eq!(
            parsed.rules[1].action,
            QatRuleAction::Quantize {
                spec: QatModuleSpec::mlx_affine(8, 64),
            }
        );

        let serialized = serde_json::to_string(&parsed)?;
        let roundtripped: QatRecipe = serde_json::from_str(&serialized)?;
        assert_eq!(roundtripped, parsed);

        // Also verify deserialization via `serde_json::Value` (matching
        // `TrainRecipeV2::load_from_path`).
        let as_value: serde_json::Value = serde_json::from_str(raw)?;
        let from_val: QatRecipe = serde_json::from_value(as_value)?;
        assert_eq!(from_val, parsed);
        Ok(())
    }
}
