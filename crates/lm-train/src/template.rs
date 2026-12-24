//! Native HuggingFace Jinja `chat_template` renderer (`minijinja`) with exact multi-turn
//! assistant-only loss masking for SFT and identical prompt rendering for inference.
//!
//! Automatically loads `chat_template.jinja` or `tokenizer_config.json` (`chat_template`,
//! `bos_token`, `eos_token`) from any HuggingFace checkpoint directory (Qwen2/3, Llama 3,
//! Mistral, DeepSeek-R1, Gemma), falling back cleanly to ChatML when no template is present.
#![forbid(unsafe_code)]

use std::path::Path;

use minijinja::{Environment, context};
use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use crate::{
    data::{CausalExample, ChatMessage},
    error::{LmTrainError, Result},
};

const MAX_TEMPLATE_BYTES: u64 = 512 * 1024;

/// Default ChatML fallback template used when a checkpoint does not ship a `chat_template`.
const FALLBACK_CHATML_TEMPLATE: &str = "\
{%- for message in messages -%}
<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{%- endif -%}";

/// Loaded HuggingFace Jinja chat template with BOS/EOS special token strings.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: String,
    bos_token: String,
    eos_token: String,
    is_fallback: bool,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self::fallback_chatml()
    }
}

impl ChatTemplate {
    /// Returns the built-in ChatML fallback template.
    #[must_use]
    pub fn fallback_chatml() -> Self {
        Self {
            source: FALLBACK_CHATML_TEMPLATE.to_owned(),
            bos_token: String::new(),
            eos_token: "<|im_end|>".to_owned(),
            is_fallback: true,
        }
    }

    /// Constructs a [`ChatTemplate`] directly from a Jinja source string and special tokens.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if the Jinja syntax is invalid.
    pub fn from_source(
        source: impl Into<String>,
        bos_token: impl Into<String>,
        eos_token: impl Into<String>,
    ) -> Result<Self> {
        let src = source.into();
        let tmpl = Self {
            source: src,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
            is_fallback: false,
        };
        // Validate syntax eagerly.
        let _ = tmpl.build_env()?;
        Ok(tmpl)
    }

    /// Loads the native chat template from a HuggingFace checkpoint directory
    /// (`chat_template.jinja` or `tokenizer_config.json`), falling back to ChatML if neither
    /// defines a template.
    #[allow(clippy::disallowed_methods)]
    #[must_use]
    pub fn load_from_dir(model_dir: &Path) -> Self {
        let mut bos_token = String::new();
        let mut eos_token = String::new();
        let mut json_template: Option<String> = None;

        let tok_cfg_path = model_dir.join("tokenizer_config.json");
        if let Ok(meta) = std::fs::metadata(&tok_cfg_path)
            && meta.is_file()
            && meta.len() <= MAX_TEMPLATE_BYTES * 4
            && let Ok(text) = std::fs::read_to_string(&tok_cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        {
            bos_token = extract_special_token(&val, "bos_token");
            eos_token = extract_special_token(&val, "eos_token");
            json_template = extract_chat_template(&val);
        }

        let jinja_path = model_dir.join("chat_template.jinja");
        let file_template = std::fs::metadata(&jinja_path)
            .ok()
            .filter(|m| m.is_file() && m.len() <= MAX_TEMPLATE_BYTES)
            .and_then(|_| std::fs::read_to_string(&jinja_path).ok())
            .filter(|s| !s.trim().is_empty());

        if let Some(src) = file_template.or(json_template) {
            match Self::from_source(src, bos_token, eos_token) {
                Ok(parsed) => return parsed,
                Err(err) => {
                    tracing::warn!(
                        dir = %model_dir.display(),
                        error = %err,
                        "failed to compile model chat_template; falling back to ChatML"
                    );
                }
            }
        }
        Self::fallback_chatml()
    }

    /// Whether this instance is using the ChatML fallback rather than a model-provided template.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        self.is_fallback
    }

    /// Renders `messages` with `add_generation_prompt` using `minijinja` + Python compatibility.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on template evaluation failure.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        let env = self.build_env()?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| LmTrainError::Config(format!("chat_template compile error: {e}")))?;
        let msgs_val = minijinja::Value::from_iter(messages.iter().map(|m| {
            context! {
                role => m.role.as_str(),
                content => m.content.as_str(),
            }
        }));
        tmpl.render(context! {
            messages => msgs_val,
            add_generation_prompt => add_generation_prompt,
            bos_token => self.bos_token.as_str(),
            eos_token => self.eos_token.as_str(),
        })
        .map_err(|e| LmTrainError::Config(format!("chat_template render error: {e}")))
    }

    /// Renders an inference prompt (with `add_generation_prompt = true`) and tokenizes it.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on empty messages, render error, or tokenizer error.
    pub fn encode_generation_prompt(
        &self,
        tokenizer: &Tokenizer,
        messages: &[ChatMessage],
    ) -> Result<Vec<u32>> {
        if messages.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "messages must not be empty".to_owned(),
            ));
        }
        let rendered = self.render(messages, true)?;
        let enc = tokenizer
            .encode(rendered.as_str(), false)
            .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?;
        let ids = enc.get_ids().to_vec();
        if ids.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "rendered prompt tokenized to 0 tokens".to_owned(),
            ));
        }
        Ok(ids)
    }

    /// Renders and tokenizes a multi-turn conversation using this native template, computing an
    /// exact assistant-only loss mask via incremental prefix rendering diffs (works across
    /// Qwen, Llama 3, Mistral, DeepSeek, and ChatML without hardcoding any special tokens).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] if there are no assistant turns, rendering fails, or `< 2` tokens
    /// remain.
    pub fn tokenize_messages_with_mask(
        &self,
        tokenizer: &Tokenizer,
        messages: &[ChatMessage],
        max_seq_len: usize,
    ) -> Result<CausalExample> {
        if messages.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "chat messages list must not be empty".to_owned(),
            ));
        }

        let full_text = self.render(messages, false)?;
        let full_enc = tokenizer
            .encode(full_text.as_str(), false)
            .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?;
        let mut input_ids = full_enc.get_ids().to_vec();
        let full_len = input_ids.len();
        if full_len < 2 {
            return Err(LmTrainError::InvalidInput(
                "rendered conversation has fewer than 2 tokens".to_owned(),
            ));
        }

        let mut is_assistant = vec![false; full_len];
        let mut any_assistant = false;

        for (idx, msg) in messages.iter().enumerate() {
            if msg.role != "assistant" {
                continue;
            }
            any_assistant = true;
            // Prefix right before assistant content starts (`messages[..idx]` with generation
            // prompt enabled) vs prefix right after assistant turn ends (`messages[..=idx]`).
            let before_text = self.render(&messages[..idx], true)?;
            let after_text = self.render(&messages[..=idx], false)?;
            let before_ids = tokenizer
                .encode(before_text.as_str(), false)
                .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?
                .get_ids()
                .to_vec();
            let after_ids = tokenizer
                .encode(after_text.as_str(), false)
                .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?
                .get_ids()
                .to_vec();

            // Longest common prefix between `before_ids` and `input_ids` marks the exact start
            // token of this assistant turn's completion.
            let start = common_prefix_len(&before_ids, &input_ids);
            let end = common_prefix_len(&after_ids, &input_ids).max(start);
            for slot in is_assistant.iter_mut().take(end.min(full_len)).skip(start) {
                *slot = true;
            }
        }

        if !any_assistant {
            return Err(LmTrainError::InvalidInput(
                "chat messages must include at least one `assistant` turn".to_owned(),
            ));
        }

        if max_seq_len >= 2 && input_ids.len() > max_seq_len {
            input_ids.truncate(max_seq_len);
            is_assistant.truncate(max_seq_len);
        }
        let s = input_ids.len();
        if s < 2 {
            return Err(LmTrainError::InvalidInput(
                "rendered conversation must contain at least 2 tokens".to_owned(),
            ));
        }

        let mut targets = vec![CCE_IGNORE_INDEX; s];
        for t in 0..(s - 1) {
            if is_assistant.get(t + 1).copied().unwrap_or(false)
                && let Some(&next_tok) = input_ids.get(t + 1)
                && let Some(slot) = targets.get_mut(t)
            {
                *slot = next_tok;
            }
        }
        if targets.iter().all(|&t| t == CCE_IGNORE_INDEX) {
            return Err(LmTrainError::InvalidInput(
                "no supervised assistant tokens remained after truncation".to_owned(),
            ));
        }

        Ok(CausalExample { input_ids, targets })
    }

    fn build_env(&self) -> Result<Environment<'_>> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        env.add_template("chat", &self.source)
            .map_err(|e| LmTrainError::Config(format!("invalid chat_template syntax: {e}")))?;
        Ok(env)
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn extract_special_token(val: &serde_json::Value, key: &str) -> String {
    match val.get(key) {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Object(obj)) => obj
            .get("content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        _ => String::new(),
    }
}

fn extract_chat_template(val: &serde_json::Value) -> Option<String> {
    match val.get("chat_template") {
        Some(serde_json::Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .find_map(|item| {
                if item.get("name").and_then(serde_json::Value::as_str) == Some("default") {
                    item.get("template")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned)
                } else {
                    None
                }
            })
            .or_else(|| {
                arr.first()
                    .and_then(|item| item.get("template"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            }),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use tokenizers::models::wordlevel::WordLevel;

    use super::*;

    fn test_tokenizer() -> Tokenizer {
        let words = [
            "<unk>",
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|im_start|>",
            "<|im_end|>",
            "[INST]",
            "[/INST]",
            "system",
            "user",
            "assistant",
            "hello",
            "world",
            "answer",
            "42",
            "bye",
        ];
        let vocab = words
            .iter()
            .enumerate()
            .map(|(i, w)| ((*w).to_owned(), i as u32))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_owned())
            .build()
            .expect("wordlevel");
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::whitespace::WhitespaceSplit,
        ));
        tok
    }

    #[test]
    fn test_should_render_and_mask_llama3_native_chat_template_accurately() {
        let llama3 = "\
{{ bos_token }} {% for message in messages %}<|start_header_id|> {{ message.role }} \
                      <|end_header_id|> {{ message.content }} <|eot_id|> {% endfor %}{% if \
                      add_generation_prompt %}<|start_header_id|> assistant <|end_header_id|>{% \
                      endif %}";
        let tmpl = ChatTemplate::from_source(llama3, "<|begin_of_text|>", "<|eot_id|>")
            .expect("compile llama3");
        let tok = test_tokenizer();
        let msgs = vec![
            ChatMessage {
                role: "user".to_owned(),
                content: "hello world".to_owned(),
            },
            ChatMessage {
                role: "assistant".to_owned(),
                content: "answer 42".to_owned(),
            },
        ];

        let prompt_ids = tmpl
            .encode_generation_prompt(&tok, &msgs[..1])
            .expect("gen prompt");
        let rendered_prompt = tok.decode(&prompt_ids, false).expect("decode");
        assert!(rendered_prompt.contains("<|begin_of_text|>"));
        assert!(rendered_prompt.ends_with("<|end_header_id|>"));

        let ex = tmpl
            .tokenize_messages_with_mask(&tok, &msgs, 128)
            .expect("mask");
        // Supervised target tokens must be exactly: `answer`, `42`, `<|eot_id|>`
        let supervised: Vec<u32> = ex
            .targets
            .iter()
            .copied()
            .filter(|&t| t != CCE_IGNORE_INDEX)
            .collect();
        let expected_ids: Vec<u32> = tok
            .encode("answer 42 <|eot_id|>", false)
            .expect("enc")
            .get_ids()
            .to_vec();
        assert_eq!(supervised, expected_ids);
    }

    #[test]
    fn test_should_load_template_from_tokenizer_config_and_fallback_cleanly() {
        let tmp = tempfile::tempdir().expect("tmp");
        // Empty dir falls back to ChatML
        let fb = ChatTemplate::load_from_dir(tmp.path());
        assert!(fb.is_fallback());

        // `tokenizer_config.json` with Mistral-style template
        std::fs::write(
            tmp.path().join("tokenizer_config.json"),
            serde_json::json!({
                "bos_token": {"content": "<s>"},
                "eos_token": "</s>",
                "chat_template": "{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% else %} {{ m.content }}</s>{% endif %}{% endfor %}"
            })
            .to_string(),
        )
        .expect("write");

        let loaded = ChatTemplate::load_from_dir(tmp.path());
        assert!(!loaded.is_fallback());
        let rendered = loaded
            .render(
                &[ChatMessage {
                    role: "user".to_owned(),
                    content: "hello".to_owned(),
                }],
                true,
            )
            .expect("render");
        assert_eq!(rendered, "[INST] hello [/INST]");
    }
}
