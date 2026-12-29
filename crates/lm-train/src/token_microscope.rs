//! Token Loss-Mask Color Microscope (`clade:DES-560` §1, `clade:PLAN-131` Phase 3.1).
//!
//! Renders an SFT conversation through the model's exact [`ChatTemplate`] and [`Tokenizer`],
//! returning per-token supervision, masking, truncation, and EOS diagnostics so users catch
//! silent template or truncation bugs before burning GPU compute.
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use crate::{
    config::CausalLmConfig,
    data::ChatMessage,
    error::{LmTrainError, Result},
    template::ChatTemplate,
};

const MAX_DISPLAY_TOKENS: usize = 8_192;

/// One token rendered by the Token Loss-Mask Microscope.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TokenMaskSpan {
    /// 0-based position in the untruncated tokenized sequence.
    pub position: usize,
    /// Vocabulary token ID.
    pub token_id: u32,
    /// Human-readable decoded token text (preserving special tokens).
    pub text: String,
    /// `true` when this token contributes to cross-entropy training loss (green).
    pub supervised: bool,
    /// `true` when this token falls beyond `max_seq_len` and would be dropped (red).
    pub truncated: bool,
    /// `true` when `token_id` matches the model's EOS token ID.
    pub is_eos: bool,
}

/// Complete per-token supervision & truncation diagnostic for one SFT example.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenMaskInspection {
    /// Per-token spans (capped at `8,192` tokens for UI safety; `total_tokens` reflects true
    /// size).
    pub tokens: Vec<TokenMaskSpan>,
    /// True untruncated sequence length in tokens.
    pub total_tokens: usize,
    /// Number of tokens retained within `max_seq_len`.
    pub kept_tokens: usize,
    /// Supervised tokens retained within `max_seq_len`.
    pub supervised_tokens: usize,
    /// Prompt/masked tokens retained within `max_seq_len`.
    pub masked_tokens: usize,
    /// Tokens dropped because `total_tokens > max_seq_len`.
    pub truncated_tokens: usize,
    /// Fraction of kept tokens that are supervised (`0.0..=1.0`).
    pub supervised_ratio: f64,
    /// Whether an EOS token exists anywhere in the untruncated sequence.
    pub eos_present: bool,
    /// Whether at least one EOS token is retained and supervised within `max_seq_len`.
    pub eos_supervised: bool,
    /// Whether an EOS token existed in the full sequence but was cut off by `max_seq_len`.
    pub eos_truncated: bool,
    /// Actionable human-readable warnings (e.g. `EOS_TRUNCATED`, `ZERO_SUPERVISED_TOKENS`).
    pub warnings: Vec<String>,
}

/// Inspects exact per-token loss masking, truncation, and EOS supervision for `messages`.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if `max_seq_len < 2` or `messages` is empty, or
/// propagates tokenization/template errors.
#[allow(clippy::cast_precision_loss)]
pub fn inspect_token_loss_mask(
    messages: &[ChatMessage],
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_ids: &[u32],
    max_seq_len: usize,
) -> Result<TokenMaskInspection> {
    if max_seq_len < 2 {
        return Err(LmTrainError::InvalidInput(
            "max_seq_len must be >= 2 for token mask inspection".to_owned(),
        ));
    }
    if messages.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "messages must not be empty".to_owned(),
        ));
    }

    // Tokenize with an effectively untruncated ceiling so we can mark exact truncated tokens.
    let full = template.tokenize_messages_with_mask(tokenizer, messages, usize::MAX)?;
    let total_tokens = full.input_ids.len();
    let kept_tokens = total_tokens.min(max_seq_len);
    let truncated_tokens = total_tokens.saturating_sub(max_seq_len);

    // Next-token prediction: `targets[t]` is predicted from position `t`, corresponding to
    // `input_ids[t + 1]` (or trailing EOS at `t = len - 1`).
    let mut supervised_flags = vec![false; total_tokens];
    for (i, flag) in supervised_flags.iter_mut().enumerate() {
        if i > 0 && full.targets.get(i - 1).copied() != Some(CCE_IGNORE_INDEX) {
            *flag = true;
        }
    }
    let trailing_target_is_eos = total_tokens > 0
        && full
            .targets
            .last()
            .copied()
            .is_some_and(|t| t != CCE_IGNORE_INDEX && eos_ids.contains(&t));
    let trailing_eos_supervised = trailing_target_is_eos && total_tokens <= max_seq_len;
    let trailing_eos_truncated = trailing_target_is_eos && total_tokens > max_seq_len;

    let mut supervised_tokens = 0_usize;
    let mut masked_tokens = 0_usize;
    let mut eos_present = trailing_target_is_eos;
    let mut eos_supervised = trailing_eos_supervised;
    let mut eos_truncated = trailing_eos_truncated;

    let display_cap = total_tokens.min(MAX_DISPLAY_TOKENS);
    let mut tokens = Vec::with_capacity(display_cap);

    for i in 0..total_tokens {
        let tid = full.input_ids[i];
        let truncated = i >= max_seq_len;
        let supervised = !truncated && supervised_flags[i];
        let is_eos = eos_ids.contains(&tid);

        if is_eos {
            eos_present = true;
            if truncated {
                eos_truncated = true;
            } else if supervised {
                eos_supervised = true;
            }
        }
        if !truncated {
            if supervised {
                supervised_tokens += 1;
            } else {
                masked_tokens += 1;
            }
        }
        if i < display_cap {
            let text = tokenizer
                .decode(&[tid], false)
                .unwrap_or_else(|_| format!("<tok:{tid}>"));
            tokens.push(TokenMaskSpan {
                position: i,
                token_id: tid,
                text,
                supervised,
                truncated,
                is_eos,
            });
        }
    }

    let supervised_ratio = if kept_tokens == 0 {
        0.0
    } else {
        (supervised_tokens as f64) / (kept_tokens as f64)
    };

    let mut warnings = Vec::new();
    if supervised_tokens == 0 && !trailing_eos_supervised {
        warnings.push(
            "ZERO_SUPERVISED_TOKENS: No assistant tokens are supervised within max_seq_len — \
             training loss will be zero or NaN. Increase max_seq_len or verify assistant role."
                .to_owned(),
        );
    } else if supervised_ratio < 0.05 {
        warnings.push(format!(
            "LOW_SUPERVISED_RATIO: Only {:.1}% of kept tokens ({supervised_tokens}/{kept_tokens}) \
             are supervised — prompt dominates compute.",
            supervised_ratio * 100.0
        ));
    }
    if eos_truncated {
        warnings.push(format!(
            "EOS_TRUNCATED: {truncated_tokens} trailing token(s) including EOS were cut off by \
             max_seq_len={max_seq_len} — the model may fail to learn when to stop generating."
        ));
    } else if truncated_tokens > 0 {
        warnings.push(format!(
            "TRUNCATED: {truncated_tokens} trailing token(s) exceed max_seq_len={max_seq_len}."
        ));
    }
    if !eos_ids.is_empty() && !eos_present {
        warnings.push(
            "EOS_MISSING: Sequence contains no EOS stop token after chat template rendering."
                .to_owned(),
        );
    }

    Ok(TokenMaskInspection {
        tokens,
        total_tokens,
        kept_tokens,
        supervised_tokens,
        masked_tokens,
        truncated_tokens,
        supervised_ratio,
        eos_present,
        eos_supervised,
        eos_truncated,
        warnings,
    })
}

/// Loads `config.json`, `tokenizer.json`, and the model's [`ChatTemplate`] from `model_dir` and
/// runs [`inspect_token_loss_mask`].
///
/// # Errors
/// Propagates model config, tokenizer, or inspection errors.
#[allow(clippy::disallowed_methods)]
pub fn inspect_token_loss_mask_from_model_dir(
    model_dir: &Path,
    messages: &[ChatMessage],
    max_seq_len: usize,
) -> Result<TokenMaskInspection> {
    let cfg = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let tok_path = model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
        LmTrainError::Tokenizer(format!(
            "failed to load tokenizer `{}`: {e}",
            tok_path.display()
        ))
    })?;
    let template = ChatTemplate::load_from_dir(model_dir);
    let mut eos_ids = cfg.eos_token_ids.clone();
    if !template.eos_token().is_empty()
        && let Some(tid) = tokenizer.token_to_id(template.eos_token())
        && !eos_ids.contains(&tid)
    {
        eos_ids.push(tid);
    }
    inspect_token_loss_mask(messages, &tokenizer, &template, &eos_ids, max_seq_len)
}

#[cfg(test)]
mod tests {
    use tokenizers::{
        AddedToken, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace,
    };

    use super::*;

    fn test_tokenizer() -> Tokenizer {
        let words = [
            "<|im_start|>",
            "<|im_end|>",
            "<|unk|>",
            "system",
            "user",
            "assistant",
            "hello",
            "world",
            "answer",
            "one",
            "two",
            "three",
            "four",
            "five",
        ];
        let vocab = words
            .iter()
            .enumerate()
            .map(|(i, w)| ((*w).to_owned(), i as u32))
            .collect();
        let wl = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<|unk|>".to_owned())
            .build()
            .expect("wordlevel");
        let mut tok = Tokenizer::new(wl);
        tok.with_pre_tokenizer(Some(Whitespace));
        let _ = tok.add_special_tokens([
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
        ]);
        tok
    }

    #[test]
    fn test_token_microscope_masks_prompt_supervises_assistant_and_flags_truncation() {
        let tok = test_tokenizer();
        let template = ChatTemplate::fallback_chatml();
        // `<|im_end|>` is id 1 (distinct from `<|unk|>` id 2).
        let eos_ids = [1_u32];
        let msgs = vec![
            ChatMessage {
                role: "user".to_owned(),
                content: "hello world".to_owned(),
            },
            ChatMessage {
                role: "assistant".to_owned(),
                content: "answer one two three four five".to_owned(),
            },
        ];

        // 1. Untruncated: prompt tokens masked, assistant tokens + `<|im_end|>` EOS supervised.
        let ok = inspect_token_loss_mask(&msgs, &tok, &template, &eos_ids, 64).expect("inspect ok");
        assert_eq!(ok.truncated_tokens, 0);
        assert!(ok.masked_tokens > 0);
        assert!(ok.supervised_tokens > 0);
        assert!(ok.eos_present);
        assert!(ok.eos_supervised);
        assert!(!ok.eos_truncated);

        // 2. Truncated at small max_seq_len: trailing tokens flagged red + EOS_TRUNCATED warning.
        let cut =
            inspect_token_loss_mask(&msgs, &tok, &template, &eos_ids, 6).expect("inspect cut");
        assert!(cut.truncated_tokens > 0);
        assert!(cut.eos_truncated);
        assert!(cut.tokens.iter().any(|t| t.truncated));
        assert!(
            cut.warnings.iter().any(|w| w.contains("EOS_TRUNCATED")),
            "expected EOS_TRUNCATED warning, got {:?}",
            cut.warnings
        );
    }
}
