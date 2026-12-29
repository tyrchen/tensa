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
    default_system: Option<String>,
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
            default_system: None,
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
            default_system: None,
        };
        // Validate syntax eagerly.
        let _ = tmpl.build_env()?;
        Ok(tmpl)
    }

    /// Returns a cloned template configured with an optional default system prompt prepended to
    /// conversations that do not already begin with a `"system"` message.
    #[must_use]
    pub fn with_system_prompt(&self, system: Option<&str>) -> Self {
        let mut cloned = self.clone();
        cloned.default_system = system
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        cloned
    }

    /// Returns the configured default system prompt, if any.
    #[must_use]
    pub fn system_prompt(&self) -> Option<&str> {
        self.default_system.as_deref()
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

    /// Raw Jinja template source string.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Configured BOS special token string (may be empty).
    #[must_use]
    pub fn bos_token(&self) -> &str {
        &self.bos_token
    }

    /// Configured EOS special token string (may be empty).
    #[must_use]
    pub fn eos_token(&self) -> &str {
        &self.eos_token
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
        let with_sys = self.effective_messages(messages);
        let msgs_val = minijinja::Value::from_iter(with_sys.iter().map(|m| {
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

    fn effective_messages<'a>(
        &self,
        messages: &'a [ChatMessage],
    ) -> std::borrow::Cow<'a, [ChatMessage]> {
        if let Some(ref sys) = self.default_system
            && !messages.first().is_some_and(|m| m.role == "system")
        {
            let mut out = Vec::with_capacity(messages.len() + 1);
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: sys.clone(),
            });
            out.extend_from_slice(messages);
            return std::borrow::Cow::Owned(out);
        }
        std::borrow::Cow::Borrowed(messages)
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

        let effective = self.effective_messages(messages);
        let messages = effective.as_ref();

        let Some(last_asst_idx) = messages.iter().rposition(|m| m.role == "assistant") else {
            return Err(LmTrainError::InvalidInput(
                "chat messages must include at least one `assistant` turn".to_owned(),
            ));
        };

        let raw_full_text = self.render(messages, false)?;
        let mut aligned_final_turn = false;
        let full_text = if last_asst_idx + 1 == messages.len() {
            let before_last = self.render(&messages[..last_asst_idx], true)?;
            if !before_last.is_empty() && !raw_full_text.starts_with(&before_last) {
                // Reasoning templates (e.g. DeepSeek-R1) inject an opening tag such as
                // `<think>\n` when `add_generation_prompt=true` while omitting it (or stripping
                // prior `<think>...</think>`) when `add_generation_prompt=false`. Aligning the
                // final supervised turn to start right after `before_last` guarantees exact
                // train/serve parity across `tensa eval`, `tensa serve`, Studio Live Chat, and
                // external PEFT engines (vLLM / HuggingFace).
                let lcp = common_prefix_bytes(&before_last, &raw_full_text);
                let extra_gen_suffix = &before_last[lcp..];
                let rendered_tail = &raw_full_text[lcp..];
                let raw_content = messages[last_asst_idx].content.as_str();
                let turn_suffix = if let Some(rest) = rendered_tail.strip_prefix(raw_content) {
                    rest
                } else if let Some((_, after_think)) = raw_content.rsplit_once("</think>")
                    && let Some(rest) = rendered_tail.strip_prefix(after_think)
                {
                    rest
                } else if !self.eos_token.is_empty() && raw_full_text.ends_with(&self.eos_token) {
                    self.eos_token.as_str()
                } else {
                    ""
                };
                let completion_body = raw_content
                    .strip_prefix(extra_gen_suffix)
                    .unwrap_or(raw_content);
                aligned_final_turn = true;
                format!("{before_last}{completion_body}{turn_suffix}")
            } else {
                raw_full_text
            }
        } else {
            raw_full_text
        };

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

        for (idx, msg) in messages.iter().enumerate() {
            if msg.role != "assistant" {
                continue;
            }
            // Prefix right before assistant content starts (`messages[..idx]` with generation
            // prompt enabled) vs prefix right after assistant turn ends (`messages[..=idx]`).
            let before_text = self.render(&messages[..idx], true)?;
            let before_ids = tokenizer
                .encode(before_text.as_str(), false)
                .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?
                .get_ids()
                .to_vec();

            // Longest common prefix between `before_ids` and `input_ids` marks the exact start
            // token of this assistant turn's completion.
            let start = common_prefix_len(&before_ids, &input_ids);
            let end = if aligned_final_turn && idx == last_asst_idx {
                full_len
            } else {
                let after_text = self.render(&messages[..=idx], false)?;
                let after_ids = tokenizer
                    .encode(after_text.as_str(), false)
                    .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?
                    .get_ids()
                    .to_vec();
                common_prefix_len(&after_ids, &input_ids).max(start)
            };
            for slot in is_assistant.iter_mut().take(end.min(full_len)).skip(start) {
                *slot = true;
            }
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

fn common_prefix_bytes(a: &str, b: &str) -> usize {
    let mut len = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca == cb {
            len += ca.len_utf8();
        } else {
            break;
        }
    }
    len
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
            "<think>",
            "</think>",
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

    #[test]
    fn test_should_align_deepseek_r1_think_generation_prompt_in_sft_mask() {
        // Mirrors DeepSeek-R1's official Jinja template:
        // - `add_generation_prompt=true` appends `<think> ` after the assistant header
        // - `add_generation_prompt=false` strips prior `</think>` and omits `<think> `
        let r1 = "\
{{ bos_token }} {% for message in messages %}{% if message.role == 'user' %}[INST] {{ \
                  message.content }} [/INST] {% else %}{% set c = message.content %}{% if \
                  '</think>' in c %}{% set c = c.split('</think>')[-1] %}{% endif %}assistant {{ \
                  c }} <|eot_id|>{% endif %}{% endfor %}{% if add_generation_prompt %}assistant \
                  <think> {% endif %}";
        let tmpl =
            ChatTemplate::from_source(r1, "<|begin_of_text|>", "<|eot_id|>").expect("compile r1");
        let tok = test_tokenizer();

        // Case 1: direct non-CoT answer (e.g. JSON classification SFT)
        let direct_msgs = vec![
            ChatMessage {
                role: "user".to_owned(),
                content: "hello world".to_owned(),
            },
            ChatMessage {
                role: "assistant".to_owned(),
                content: "answer 42".to_owned(),
            },
        ];
        let gen_prompt = tmpl
            .encode_generation_prompt(&tok, &direct_msgs[..1])
            .expect("gen prompt");
        let direct_ex = tmpl
            .tokenize_messages_with_mask(&tok, &direct_msgs, 128)
            .expect("direct mask");
        let first_sup = direct_ex
            .targets
            .iter()
            .position(|&t| t != CCE_IGNORE_INDEX)
            .expect("has supervised");
        // Prompt prefix during training MUST match `encode_generation_prompt` token-for-token!
        assert_eq!(&direct_ex.input_ids[..=first_sup], gen_prompt.as_slice());
        let direct_sup: Vec<u32> = direct_ex
            .targets
            .iter()
            .copied()
            .filter(|&t| t != CCE_IGNORE_INDEX)
            .collect();
        let expected_direct: Vec<u32> = tok
            .encode("answer 42 <|eot_id|>", false)
            .expect("enc")
            .get_ids()
            .to_vec();
        assert_eq!(direct_sup, expected_direct);

        // Case 2: reasoning CoT answer preserves `<think> ... </think>` tokens instead of
        // letting DeepSeek-R1's history-stripping branch delete them.
        let cot_msgs = vec![
            ChatMessage {
                role: "user".to_owned(),
                content: "hello world".to_owned(),
            },
            ChatMessage {
                role: "assistant".to_owned(),
                content: "<think> bye </think> answer 42".to_owned(),
            },
        ];
        let cot_ex = tmpl
            .tokenize_messages_with_mask(&tok, &cot_msgs, 128)
            .expect("cot mask");
        let cot_first_sup = cot_ex
            .targets
            .iter()
            .position(|&t| t != CCE_IGNORE_INDEX)
            .expect("has supervised");
        assert_eq!(&cot_ex.input_ids[..=cot_first_sup], gen_prompt.as_slice());
        let cot_sup: Vec<u32> = cot_ex
            .targets
            .iter()
            .copied()
            .filter(|&t| t != CCE_IGNORE_INDEX)
            .collect();
        let expected_cot: Vec<u32> = tok
            .encode("bye </think> answer 42 <|eot_id|>", false)
            .expect("enc")
            .get_ids()
            .to_vec();
        assert_eq!(cot_sup, expected_cot);
    }

    #[test]
    fn test_should_prepend_default_system_prompt_consistently() {
        let tmpl = ChatTemplate::fallback_chatml().with_system_prompt(Some("hello world"));
        let msgs = [
            ChatMessage {
                role: "user".to_owned(),
                content: "bye".to_owned(),
            },
            ChatMessage {
                role: "assistant".to_owned(),
                content: "answer 42".to_owned(),
            },
        ];
        let prompt = tmpl.render(&msgs[..1], true).expect("render prompt");
        assert!(prompt.starts_with("<|im_start|>system\nhello world<|im_end|>"));

        // Explicit system message in `msgs` must not be duplicated.
        let with_explicit = [
            ChatMessage {
                role: "system".to_owned(),
                content: "world".to_owned(),
            },
            ChatMessage {
                role: "user".to_owned(),
                content: "bye".to_owned(),
            },
        ];
        let rendered_explicit = tmpl.render(&with_explicit, true).expect("render explicit");
        assert_eq!(rendered_explicit.matches("<|im_start|>system").count(), 1);
        assert!(rendered_explicit.contains("<|im_start|>system\nworld<|im_end|>"));
    }
}
