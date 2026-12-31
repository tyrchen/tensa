//! Dense Causal LM model loader (`qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`,
//! `gemma3`) with BF16 / Q8 / Q4 frozen base weights and zero-overhead offline PEFT adapter fusion
//! (`clade:RES-233`, Stage A).
#![forbid(unsafe_code)]

mod loader;
mod peft_merge;
mod sharded;
mod weights;

use std::{path::Path, sync::Arc};

pub(crate) use sharded::decode_bf16_bytes;
use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::SharedTrainOps;
use tokenizers::Tokenizer;
pub use weights::{
    BaseQuantMode, CausalDecoderLayer, LinearWeight, should_keep_bf16_for_dynamic_q4,
};

use crate::{config::CausalLmConfig, template::ChatTemplate};

/// GPU-resident frozen base dense Causal LM shared across training, reference scoring, and
/// autoregressive rollout generation with zero weight duplication.
pub struct CausalLmModel<B: Backend> {
    /// Shared GPU backend context.
    pub dev: Arc<B>,
    /// Pre-compiled backend-neutral `tensa-ops` forward/backward/optimizer kernels.
    pub ops: SharedTrainOps<B>,
    /// Whether `dev` is NVIDIA CUDA (`true`) or Apple Metal (`false`).
    pub is_cuda: bool,
    /// Small 4-byte dummy buffer passed as bias when a linear projection has no bias.
    pub dummy_bias: B::Buffer,
    /// Validated HuggingFace model architecture configuration.
    pub config: CausalLmConfig,
    /// Loaded HuggingFace tokenizer (`tokenizer.json`).
    pub tokenizer: Tokenizer,
    /// Native Jinja chat template loaded from `chat_template.jinja` or `tokenizer_config.json`
    /// (falls back to ChatML when absent).
    pub chat_template: ChatTemplate,
    /// Local HuggingFace checkpoint directory this model was loaded from (persisted in PEFT
    /// `adapter_config.json` / `manifest.json` so `tensa chat --adapter <dir>` auto-resolves).
    pub source_dir: Option<std::path::PathBuf>,
    /// Token embedding table `[vocab_size, hidden_size]` in BF16.
    pub embed_tokens: B::Buffer,
    /// Decoder layers `0..num_hidden_layers`.
    pub layers: Vec<CausalDecoderLayer<B>>,
    /// Final RMSNorm weight `[hidden_size]` in BF16.
    pub final_norm: B::Buffer,
    /// Untied `lm_head.weight` `[vocab_size, hidden_size]` in BF16 (`None` when tied to
    /// `embed_tokens`).
    pub lm_head: Option<B::Buffer>,
}

impl<B: Backend> std::fmt::Debug for CausalLmModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalLmModel")
            .field("family", &self.config.family)
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.hidden_size)
            .field("vocab_size", &self.config.vocab_size)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalLmModel<B> {
    /// Returns the LM-head BF16 weight buffer (`lm_head` or tied `embed_tokens`).
    #[must_use]
    pub fn lm_head_weight(&self) -> &B::Buffer {
        self.lm_head.as_ref().unwrap_or(&self.embed_tokens)
    }

    /// Model architecture configuration.
    #[must_use]
    pub const fn config(&self) -> &CausalLmConfig {
        &self.config
    }

    /// Tokenizer associated with this checkpoint.
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Native chat template associated with this checkpoint.
    #[must_use]
    pub const fn chat_template(&self) -> &ChatTemplate {
        &self.chat_template
    }

    /// Local checkpoint directory this model was loaded from, if available.
    #[must_use]
    pub fn source_dir(&self) -> Option<&Path> {
        self.source_dir.as_deref()
    }

    /// Returns this model with an optional default system prompt attached to its [`ChatTemplate`].
    #[must_use]
    pub fn with_system_prompt(mut self, system: Option<&str>) -> Self {
        self.chat_template = self.chat_template.with_system_prompt(system);
        self
    }

    /// Total GPU weight memory in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let layer_bytes: usize = self
            .layers
            .iter()
            .map(CausalDecoderLayer::memory_bytes)
            .sum();
        self.embed_tokens.len_bytes()
            + layer_bytes
            + self.final_norm.len_bytes()
            + self.lm_head.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }

    /// GPU memory occupied by transformer linear projection weights (`q/k/v/o/gate_up/down`).
    #[must_use]
    pub fn linear_memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(CausalDecoderLayer::linear_memory_bytes)
            .sum()
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod security_tests {
    use super::sharded::ShardedSafeTensors;

    #[test]
    fn test_should_reject_traversal_shard_pointing_to_valid_outside_safetensors() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("outside.safetensors");
        // Minimal valid safetensors file (`{}` header).
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&2_u64.to_le_bytes());
        st_bytes.extend_from_slice(b"{}");
        std::fs::write(&outside, &st_bytes).unwrap();

        let model_dir = tmp.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(
            model_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"../outside.safetensors"}}"#,
        )
        .unwrap();

        let err = match ShardedSafeTensors::open(&model_dir) {
            Ok(_) => panic!("traversal shard must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("must be a plain file name"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_dynamic_q4_protects_boundary_layers_and_down_proj() {
        use super::{BaseQuantMode, should_keep_bf16_for_dynamic_q4};

        let n = 28;
        // Layer 0 and Layer N-1 stay BF16 across all projections.
        assert!(should_keep_bf16_for_dynamic_q4(0, n, "q_proj"));
        assert!(should_keep_bf16_for_dynamic_q4(n - 1, n, "gate_proj"));
        // Middle-layer down_proj stays BF16; other projections quantize to Q4.
        assert!(should_keep_bf16_for_dynamic_q4(10, n, "down_proj"));
        assert!(!should_keep_bf16_for_dynamic_q4(10, n, "q_proj"));
        assert!(!should_keep_bf16_for_dynamic_q4(10, n, "up_proj"));
        assert!(!should_keep_bf16_for_dynamic_q4(10, n, "o_proj"));

        let dq4 = BaseQuantMode::DynamicQ4 { group_size: 64 };
        assert_eq!(dq4.resolve_for_layer(0, n, "q_proj"), BaseQuantMode::Bf16);
        assert_eq!(
            dq4.resolve_for_layer(10, n, "down_proj"),
            BaseQuantMode::Bf16
        );
        assert_eq!(
            dq4.resolve_for_layer(10, n, "q_proj"),
            BaseQuantMode::Q4 { group_size: 64 }
        );
        // Edge cases: 0-layer, 1-layer, and usize::MAX must never overflow.
        assert!(should_keep_bf16_for_dynamic_q4(0, 0, "q_proj"));
        assert!(should_keep_bf16_for_dynamic_q4(0, 1, "q_proj"));
        assert!(should_keep_bf16_for_dynamic_q4(usize::MAX, 4, "q_proj"));
    }
}
