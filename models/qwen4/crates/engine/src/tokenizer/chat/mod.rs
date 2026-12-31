//! Zero-Python Qwen4 tokenizer and `minijinja` chat template renderer.
//!
//! Runs once at startup on the synchronous setup path when loading `tokenizer.json` and
//! `chat_template.jinja`.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{collections::HashMap, fmt, path::Path, sync::Arc};

use minijinja::{Environment, Value, context, value::Serde};
use tokenizers::{DecoderWrapper, Tokenizer};

use crate::{
    core::{ChatMessage, ImageSpanMeta, MultimodalChatMessage, ReasoningEffort, ToolDefinition},
    tokenizer::error::{Result, TokenizerError},
};

/// Minimal fallback Qwen4 chat template used only when `chat_template.jinja` is absent on disk.
const FALLBACK_QWEN4_TEMPLATE: &str = r#"{%- set effort = reasoning_effort | default('high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- set role = 'system' if message.role == 'developer' else message.role -%}
    {{- '<|im_start|>' + role + '\n' + (message.content | default('')) + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}"#;

/// Encoded chat prompt together with exact message-boundary prefix-cache checkpoint offsets.
#[derive(Debug, Clone)]
pub struct EncodedChatPrompt {
    /// Complete prompt token IDs ready for prefill.
    pub token_ids: Vec<u32>,
    /// Strictly ascending token offsets inside `token_ids` where reusable prefix checkpoints
    /// should be forked (e.g., `system+tools` boundary and pre-generation message boundary
    /// right before `<|im_start|>assistant\n<think>`).
    pub checkpoint_offsets: Vec<usize>,
}

/// Per-image expansion descriptor passed to [`expand_image_placeholders`] (`clade:DES-508`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePlaceholderSpec {
    /// Number of merged `<|image_pad|>` tokens to expand (`grid_t * (grid_h/merge) *
    /// (grid_w/merge)`).
    pub num_tokens: usize,
    /// Temporal patch grid size (`1` for static images).
    pub grid_t: u32,
    /// Spatial patch grid height before merge (`target_h / patch_size`).
    pub grid_h: u32,
    /// Spatial patch grid width before merge (`target_w / patch_size`).
    pub grid_w: u32,
    /// BLAKE3 digest of the raw image payload.
    pub digest: [u8; 32],
}

/// Encoded multimodal chat prompt with expanded `<|image_pad|>` runs and exact image span
/// metadata (`clade:DES-508`).
#[derive(Debug, Clone)]
pub struct EncodedMultimodalPrompt {
    /// Expanded token IDs ready for multimodal prefill.
    pub token_ids: Vec<u32>,
    /// Prefix-cache checkpoint offsets adjusted for expansion (guaranteed never to fall inside an
    /// image span).
    pub checkpoint_offsets: Vec<usize>,
    /// Ordered metadata of each expanded image span inside `token_ids`.
    pub image_spans: Vec<ImageSpanMeta>,
}

/// Expands every single `image_token_id` placeholder inside `raw_ids` into the exact number of
/// consecutive `image_token_id` tokens specified by `specs`, adjusting `checkpoint_offsets` and
/// returning the resulting [`EncodedMultimodalPrompt`] (`clade:DES-508`).
///
/// # Errors
///
/// Returns [`TokenizerError::Tokenizer`] if the number of `image_token_id` placeholders in
/// `raw_ids` does not match `specs.len()`, or if any spec has `num_tokens == 0`.
pub fn expand_image_placeholders(
    raw_ids: &[u32],
    raw_checkpoints: &[usize],
    image_token_id: u32,
    specs: &[ImagePlaceholderSpec],
) -> Result<EncodedMultimodalPrompt> {
    let mut extra_tokens = 0_usize;
    for spec in specs {
        if spec.num_tokens == 0 {
            return Err(TokenizerError::Tokenizer(
                "image placeholder expansion requires num_tokens >= 1".to_owned(),
            ));
        }
        extra_tokens = extra_tokens
            .checked_add(spec.num_tokens - 1)
            .ok_or_else(|| TokenizerError::Tokenizer("expanded token count overflow".to_owned()))?;
    }

    let total_cap = raw_ids
        .len()
        .checked_add(extra_tokens)
        .ok_or_else(|| TokenizerError::Tokenizer("expanded token capacity overflow".to_owned()))?;
    let mut expanded = Vec::with_capacity(total_cap);
    let mut image_spans = Vec::with_capacity(specs.len());
    // `old_to_new[i]` is the start offset in `expanded` corresponding to raw index `i`.
    let mut old_to_new = Vec::with_capacity(raw_ids.len() + 1);
    let mut img_idx = 0_usize;

    for &tok in raw_ids {
        old_to_new.push(expanded.len());
        if tok == image_token_id {
            let Some(spec) = specs.get(img_idx) else {
                return Err(TokenizerError::Tokenizer(format!(
                    "found more <|image_pad|> placeholders than image specs ({})",
                    specs.len()
                )));
            };
            let token_start = expanded.len();
            expanded.resize(token_start + spec.num_tokens, image_token_id);
            image_spans.push(ImageSpanMeta {
                token_start,
                num_tokens: spec.num_tokens,
                grid_t: spec.grid_t,
                grid_h: spec.grid_h,
                grid_w: spec.grid_w,
                digest: spec.digest,
            });
            img_idx += 1;
        } else {
            expanded.push(tok);
        }
    }
    old_to_new.push(expanded.len());

    if img_idx != specs.len() {
        return Err(TokenizerError::Tokenizer(format!(
            "image placeholder count mismatch: template emitted {img_idx}, expected {}",
            specs.len()
        )));
    }

    let mut checkpoint_offsets = Vec::with_capacity(raw_checkpoints.len());
    for &cp in raw_checkpoints {
        if let Some(&mapped) = old_to_new.get(cp)
            && mapped > 0
            && mapped < expanded.len()
            && checkpoint_offsets.last().copied() != Some(mapped)
        {
            // Never place a prefix checkpoint strictly inside an expanded image span.
            let inside_span = image_spans
                .iter()
                .any(|sp| mapped > sp.token_start && mapped < sp.token_start + sp.num_tokens);
            if !inside_span {
                checkpoint_offsets.push(mapped);
            }
        }
    }

    Ok(EncodedMultimodalPrompt {
        token_ids: expanded,
        checkpoint_offsets,
        image_spans,
    })
}

/// Thread-safe Qwen4 tokenizer + compiled Jinja chat template engine.
#[derive(Clone)]
pub struct Qwen4Tokenizer {
    inner: Arc<Tokenizer>,
    /// Optional twin tokenizer with `"added_tokens": []` used to encode untrusted message text
    /// segments strictly as literal BPE subwords so user/tool payloads can never inject control
    /// tokens like `<|im_end|>` or `<tool_call>` (`clade:REV-57` H4).
    literal_inner: Option<Arc<Tokenizer>>,
    jinja: Arc<Environment<'static>>,
    vocab_size: usize,
    is_byte_level: bool,
}

impl fmt::Debug for Qwen4Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Tokenizer")
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

/// Returns `true` when the trailing message is an assistant prefill (Anthropic / OpenAI
/// `continue_final_message` pattern: last message has `role == "assistant"`, no tool calls, and
/// non-empty `content` or `reasoning_content`).
#[must_use]
pub fn is_assistant_prefill(messages: &[ChatMessage]) -> bool {
    let Some(last) = messages.last() else {
        return false;
    };
    last.role == "assistant"
        && last.tool_calls.is_empty()
        && (!last.content.is_empty()
            || last
                .reasoning_content
                .as_deref()
                .is_some_and(|r| !r.is_empty()))
}

/// Returns `true` when the trailing message is an assistant prefill that already includes final
/// response `content` (meaning `<think>...</think>` has already closed and the stream parser
/// should emit subsequent tokens directly as visible text).
#[must_use]
pub fn assistant_prefill_has_content(messages: &[ChatMessage]) -> bool {
    is_assistant_prefill(messages) && messages.last().is_some_and(|last| !last.content.is_empty())
}

impl Qwen4Tokenizer {
    /// Loads `tokenizer.json` and an optional `chat_template.jinja` file from disk.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] if `tokenizer.json` cannot be loaded or the Jinja template
    /// fails to compile.
    pub fn from_files(tokenizer_path: &Path, chat_template_path: Option<&Path>) -> Result<Self> {
        let raw_bytes = std::fs::read(tokenizer_path)
            .map_err(|e| TokenizerError::Tokenizer(format!("{}: {e}", tokenizer_path.display())))?;
        let raw_template = match chat_template_path {
            Some(path) if path.is_file() => {
                std::fs::read_to_string(path).map_err(|source| TokenizerError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
            }
            _ => FALLBACK_QWEN4_TEMPLATE.to_owned(),
        };
        let stripped = strip_added_tokens_json(&raw_bytes);
        let (tok_res, literal_inner, env_res) = std::thread::scope(|scope| {
            let literal_handle = stripped
                .as_deref()
                .map(|bytes| scope.spawn(move || Tokenizer::from_bytes(bytes).ok().map(Arc::new)));
            let tok_handle = scope.spawn(|| {
                Tokenizer::from_bytes(&raw_bytes).map_err(|e| {
                    TokenizerError::Tokenizer(format!("{}: {e}", tokenizer_path.display()))
                })
            });
            let env_res = compile_chat_template(&raw_template);
            let tok_res = tok_handle.join().unwrap_or_else(|_| {
                Err(TokenizerError::Tokenizer(format!(
                    "{}: tokenizer builder thread panicked",
                    tokenizer_path.display()
                )))
            });
            let literal_inner = literal_handle.and_then(|h| h.join().ok()).flatten();
            (tok_res, literal_inner, env_res)
        });
        let tokenizer = tok_res?;
        let env = env_res?;
        let vocab_size = tokenizer.get_vocab_size(true);
        let is_byte_level = matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_)));
        Ok(Self {
            inner: Arc::new(tokenizer),
            literal_inner,
            jinja: Arc::new(env),
            vocab_size,
            is_byte_level,
        })
    }

    /// Loads a [`Qwen4Tokenizer`] from a checkpoint directory or direct tokenizer/GGUF file path.
    ///
    /// Prefers `tokenizer.json` when present; when `tokenizer.json` is absent and a `.gguf`
    /// checkpoint file is present (or `path` itself is a `.gguf` file), synthesizes the tokenizer
    /// directly from GGUF `tokenizer.ggml.*` header metadata (`clade:RFC-176`, `clade:DES-604`).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] if neither `tokenizer.json` nor a valid GGUF tokenizer can be
    /// loaded, or if the chat template fails to compile.
    pub fn from_dir(path: &Path) -> Result<Self> {
        if path.is_file() {
            let sibling_tmpl = path
                .parent()
                .map(|p| p.join("chat_template.jinja"))
                .filter(|p| p.is_file());
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                let repo = tensa_qwen4_backend::GgufRepo::open_file(path)
                    .map_err(|e| TokenizerError::Tokenizer(format!("{}: {e}", path.display())))?;
                return Self::from_gguf_repo(&repo, sibling_tmpl.as_deref());
            }
            return Self::from_files(path, sibling_tmpl.as_deref());
        }

        let tmpl_path = path.join("chat_template.jinja");
        let tmpl_opt = tmpl_path.is_file().then_some(tmpl_path);
        let tok_json = path.join("tokenizer.json");
        if tok_json.is_file() {
            return Self::from_files(&tok_json, tmpl_opt.as_deref());
        }

        if let Ok(companions) = crate::engine::gguf_loader::discover_gguf_files(path)
            && let Some(first_shard) = companions.main_shards.first()
        {
            let repo = tensa_qwen4_backend::GgufRepo::open_file(first_shard).map_err(|e| {
                TokenizerError::Tokenizer(format!("{}: {e}", first_shard.display()))
            })?;
            return Self::from_gguf_repo(&repo, tmpl_opt.as_deref());
        }

        Err(TokenizerError::Tokenizer(format!(
            "neither tokenizer.json nor a .gguf checkpoint found in {}",
            path.display()
        )))
    }

    /// Builds a [`Qwen4Tokenizer`] directly from an opened [`tensa_qwen4_backend::GgufRepo`],
    /// resolving the chat template from `chat_template_path` -> `tokenizer.chat_template` GGUF
    /// metadata -> [`FALLBACK_QWEN4_TEMPLATE`].
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] if GGUF tokenizer synthesis or Jinja compilation fails.
    pub fn from_gguf_repo(
        repo: &tensa_qwen4_backend::GgufRepo,
        chat_template_path: Option<&Path>,
    ) -> Result<Self> {
        let tokenizer = crate::tokenizer::gguf_tokenizer::tokenizer_from_gguf(repo)?;
        let raw_template = match chat_template_path {
            Some(path) if path.is_file() => {
                std::fs::read_to_string(path).map_err(|source| TokenizerError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
            }
            _ => repo
                .get_str("tokenizer.chat_template")
                .map_or_else(|| FALLBACK_QWEN4_TEMPLATE.to_owned(), str::to_owned),
        };
        Self::from_parts(tokenizer, &raw_template)
    }

    /// Constructs a [`Qwen4Tokenizer`] from an already-loaded HF [`Tokenizer`] and Jinja source.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Template`] if the Jinja template fails to compile.
    pub fn from_parts(tokenizer: Tokenizer, raw_template: &str) -> Result<Self> {
        let env = compile_chat_template(raw_template)?;
        let vocab_size = tokenizer.get_vocab_size(true);
        let is_byte_level = matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_)));
        let literal_inner = build_literal_tokenizer(&tokenizer).map(Arc::new);
        Ok(Self {
            inner: Arc::new(tokenizer),
            literal_inner,
            jinja: Arc::new(env),
            vocab_size,
            is_byte_level,
        })
    }

    /// Returns the total vocabulary size including added/special tokens.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns a reference to the underlying HuggingFace [`Tokenizer`].
    #[must_use]
    pub fn hf_tokenizer(&self) -> &Tokenizer {
        &self.inner
    }

    /// Renders a Qwen4 chat conversation via `chat_template.jinja`.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Template`] on template evaluation failure.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let tmpl = self.jinja.get_template("chat")?;
        let tools_val = if tools.is_empty() {
            Value::UNDEFINED
        } else {
            Value::from(Serde(tools))
        };
        let rendered = tmpl.render(context! {
            messages => Value::from(Serde(messages)),
            tools => tools_val,
            enable_thinking => effort.thinking_enabled(),
            reasoning_effort => effort.as_template_str(),
            preserve_thinking => true,
            add_generation_prompt => add_generation_prompt,
        })?;
        Ok(rendered)
    }

    /// Renders a chat continuation (`state_id` follow-up) containing ONLY the new messages (and
    /// optional assistant generation prompt), stripping the duplicate leading system/tools header
    /// emitted by `chat_template.jinja` (`clade:REV-57` C3 / Decision 1).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Template`] on template evaluation failure.
    pub fn render_chat_continuation(
        &self,
        new_messages: &[ChatMessage],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let header = self.render_chat(&[], &[], effort, false)?;
        let full = self.render_chat(new_messages, &[], effort, add_generation_prompt)?;
        Ok(full.strip_prefix(&header).unwrap_or(&full).to_owned())
    }

    /// Encodes `text` into token IDs (`add_special_tokens = false` since chat templates emit
    /// explicit `<|im_start|>` / `<|im_end|>` control tokens).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Tokenizer`] if encoding fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encodes `text` strictly as literal subwords without matching added/special control tokens
    /// (`clade:REV-57` H4 anti-injection).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Tokenizer`] if encoding fails.
    pub fn encode_literal(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self.literal_inner.as_deref().unwrap_or(&self.inner);
        let enc = tok
            .encode(text, false)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Renders a chat prompt and tokenizes it directly into token IDs with injection-proof
    /// segmented encoding (template control tags use special tokens; untrusted message text is
    /// encoded strictly literally via `encode_literal`, fixing `clade:REV-57` H4).
    ///
    /// # Errors
    ///
    /// Propagates template or encoding errors.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        if self.literal_inner.is_none() || messages.is_empty() {
            let rendered = self.render_chat(messages, tools, effort, add_generation_prompt)?;
            return self.encode(&rendered);
        }
        let (sanitized, prefix, payloads) = substitute_message_sentinels(messages);
        let rendered = self.render_chat(&sanitized, tools, effort, add_generation_prompt)?;
        self.encode_segmented(&rendered, &prefix, &payloads)
    }

    /// Renders and encodes a full chat prompt along with exact prefix-cache checkpoint offsets
    /// at the `system+tools` boundary and the pre-generation message boundary (before
    /// `<|im_start|>assistant\n<think>`), enabling high-hit-rate multi-turn prefix caching
    /// even in thinking modes (`clade:REV-57` C2) while enforcing `H4` anti-injection.
    ///
    /// # Errors
    ///
    /// Propagates template or encoding errors.
    pub fn encode_chat_with_checkpoints(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<EncodedChatPrompt> {
        // Native Assistant Message Prefill: when the trailing message is an assistant turn without
        // tool calls and `add_generation_prompt` is requested, render `messages[..n-1]` with the
        // assistant opening tag and append the partial assistant text literally WITHOUT
        // `<|im_end|>`. This preserves PrefixCache alignment and lets the model continue
        // byte-for-byte.
        if add_generation_prompt && is_assistant_prefill(messages) {
            let split = messages.len().saturating_sub(1);
            let prefix_msgs = messages.get(..split).unwrap_or_default();
            let last = messages.get(split);
            let mut base = self.encode_chat_with_checkpoints(prefix_msgs, tools, effort, true)?;
            if let Some(prefill) = last {
                if effort.thinking_enabled() {
                    if let Some(ref reasoning) = prefill.reasoning_content
                        && !reasoning.is_empty()
                    {
                        base.token_ids.extend(self.encode_literal(reasoning)?);
                    }
                    if !prefill.content.is_empty() {
                        base.token_ids.extend(self.encode("</think>\n\n")?);
                        base.token_ids
                            .extend(self.encode_literal(&prefill.content)?);
                    }
                } else if !prefill.content.is_empty() {
                    base.token_ids
                        .extend(self.encode_literal(&prefill.content)?);
                }
            }
            return Ok(base);
        }

        let (sanitized, prefix, payloads) = if self.literal_inner.is_some() && !messages.is_empty()
        {
            let (s, p, m) = substitute_message_sentinels(messages);
            (Some(s), p, m)
        } else {
            (None, String::new(), HashMap::new())
        };
        let render_msgs: &[ChatMessage] = sanitized.as_deref().unwrap_or(messages);
        let header_msgs = if render_msgs.first().is_some_and(|m| m.role == "system") {
            &render_msgs[..1]
        } else {
            &[]
        };

        let header_str = self.render_chat(header_msgs, tools, effort, false)?;
        let pre_gen_str = self.render_chat(render_msgs, tools, effort, false)?;
        let full_str = if add_generation_prompt {
            self.render_chat(render_msgs, tools, effort, true)?
        } else {
            pre_gen_str.clone()
        };

        let header_ids = self.encode_segmented(&header_str, &prefix, &payloads)?;
        let pre_gen_ids = self.encode_segmented(&pre_gen_str, &prefix, &payloads)?;
        let token_ids = if add_generation_prompt {
            self.encode_segmented(&full_str, &prefix, &payloads)?
        } else {
            pre_gen_ids.clone()
        };

        let mut checkpoint_offsets = Vec::with_capacity(2);
        if !header_ids.is_empty()
            && header_ids.len() < token_ids.len()
            && token_ids.get(..header_ids.len()) == Some(header_ids.as_slice())
        {
            checkpoint_offsets.push(header_ids.len());
        }
        // For non-thinking long-context prompts (>= 16K), skip the redundant `pre_gen` checkpoint
        // 6 tokens before generation so we don't trigger a 1.8–3.6 GB CoW copy of the entire KV
        // buffer right before token 0; thinking mode always checkpoints `pre_gen` (C2).
        let keep_pre_gen = effort.thinking_enabled() || pre_gen_ids.len() < 16_384;
        if keep_pre_gen
            && !pre_gen_ids.is_empty()
            && pre_gen_ids.len() < token_ids.len()
            && token_ids.get(..pre_gen_ids.len()) == Some(pre_gen_ids.as_slice())
            && checkpoint_offsets.last().copied() != Some(pre_gen_ids.len())
        {
            checkpoint_offsets.push(pre_gen_ids.len());
        }

        Ok(EncodedChatPrompt {
            token_ids,
            checkpoint_offsets,
        })
    }

    /// Renders and encodes a multimodal chat conversation, keeping full `H4` anti-injection
    /// sentinel isolation for every untrusted text segment while allowing `chat_template.jinja`
    /// to emit trusted `<|vision_start|><|image_pad|><|vision_end|>` control spans, then expands
    /// each `<|image_pad|>` according to `image_specs` (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates template/tokenizer errors or placeholder-count mismatches.
    pub fn encode_multimodal_chat_with_checkpoints(
        &self,
        messages: &[MultimodalChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
        image_token_id: u32,
        image_specs: &[ImagePlaceholderSpec],
    ) -> Result<EncodedMultimodalPrompt> {
        let any_images =
            !image_specs.is_empty() || messages.iter().any(MultimodalChatMessage::has_images);
        if !any_images {
            let plain: Vec<ChatMessage> = messages
                .iter()
                .map(MultimodalChatMessage::to_plain_text_message)
                .collect();
            let base =
                self.encode_chat_with_checkpoints(&plain, tools, effort, add_generation_prompt)?;
            return Ok(EncodedMultimodalPrompt {
                token_ids: base.token_ids,
                checkpoint_offsets: base.checkpoint_offsets,
                image_spans: Vec::new(),
            });
        }

        let (sanitized_json, prefix, payloads) =
            build_multimodal_jinja_messages(messages, self.literal_inner.is_some());
        let header_slice = if messages.first().is_some_and(|m| m.role == "system") {
            &sanitized_json[..1]
        } else {
            &[]
        };

        let render_json = |msgs: &[serde_json::Value], add_gen: bool| -> Result<String> {
            let tmpl = self.jinja.get_template("chat")?;
            let tools_val = if tools.is_empty() {
                Value::UNDEFINED
            } else {
                Value::from(Serde(tools))
            };
            let rendered = tmpl.render(context! {
                messages => Value::from(Serde(msgs)),
                tools => tools_val,
                enable_thinking => effort.thinking_enabled(),
                reasoning_effort => effort.as_template_str(),
                preserve_thinking => true,
                add_generation_prompt => add_gen,
            })?;
            Ok(rendered)
        };

        let header_str = render_json(header_slice, false)?;
        let pre_gen_str = render_json(&sanitized_json, false)?;
        let full_str = if add_generation_prompt {
            render_json(&sanitized_json, true)?
        } else {
            pre_gen_str.clone()
        };

        let header_ids = self.encode_segmented(&header_str, &prefix, &payloads)?;
        let pre_gen_ids = self.encode_segmented(&pre_gen_str, &prefix, &payloads)?;
        let raw_ids = if add_generation_prompt {
            self.encode_segmented(&full_str, &prefix, &payloads)?
        } else {
            pre_gen_ids.clone()
        };

        let mut raw_checkpoints = Vec::with_capacity(2);
        if !header_ids.is_empty()
            && header_ids.len() < raw_ids.len()
            && raw_ids.get(..header_ids.len()) == Some(header_ids.as_slice())
        {
            raw_checkpoints.push(header_ids.len());
        }
        let keep_pre_gen = effort.thinking_enabled() || pre_gen_ids.len() < 16_384;
        if keep_pre_gen
            && !pre_gen_ids.is_empty()
            && pre_gen_ids.len() < raw_ids.len()
            && raw_ids.get(..pre_gen_ids.len()) == Some(pre_gen_ids.as_slice())
            && raw_checkpoints.last().copied() != Some(pre_gen_ids.len())
        {
            raw_checkpoints.push(pre_gen_ids.len());
        }

        expand_image_placeholders(&raw_ids, &raw_checkpoints, image_token_id, image_specs)
    }

    /// Renders and encodes ONLY the incremental messages for a `/v1/state/*` continuation
    /// without duplicating the leading system/tools header (`clade:REV-57` C3) while enforcing
    /// `H4` anti-injection.
    ///
    /// # Errors
    ///
    /// Propagates template or encoding errors.
    pub fn encode_chat_continuation(
        &self,
        new_messages: &[ChatMessage],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        if self.literal_inner.is_none() || new_messages.is_empty() {
            let rendered =
                self.render_chat_continuation(new_messages, effort, add_generation_prompt)?;
            return self.encode(&rendered);
        }
        let (sanitized, prefix, payloads) = substitute_message_sentinels(new_messages);
        let rendered = self.render_chat_continuation(&sanitized, effort, add_generation_prompt)?;
        self.encode_segmented(&rendered, &prefix, &payloads)
    }

    fn encode_segmented(
        &self,
        rendered: &str,
        prefix: &str,
        payloads: &HashMap<String, String>,
    ) -> Result<Vec<u32>> {
        if prefix.is_empty() || payloads.is_empty() || self.literal_inner.is_none() {
            return self.encode(rendered);
        }
        let mut out = Vec::new();
        let mut rest = rendered;
        while let Some(pos) = rest.find(prefix) {
            let trusted = &rest[..pos];
            if !trusted.is_empty() {
                out.extend(self.encode(trusted)?);
            }
            let after_prefix = &rest[pos..];
            if let Some(end_rel) = after_prefix.find('»') {
                let end = end_rel + '»'.len_utf8();
                let sentinel = &after_prefix[..end];
                if let Some(raw_payload) = payloads.get(sentinel) {
                    if !raw_payload.is_empty() {
                        out.extend(self.encode_literal(raw_payload)?);
                    }
                    rest = &after_prefix[end..];
                    continue;
                }
            }
            // Fallback if sentinel marker was somehow altered: encode literally.
            out.extend(self.encode_literal(&after_prefix[..prefix.len()])?);
            rest = &after_prefix[prefix.len()..];
        }
        if !rest.is_empty() {
            out.extend(self.encode(rest)?);
        }
        Ok(out)
    }

    /// Looks up a single vocabulary / special token ID by exact text (e.g. `</think>` or
    /// `<|im_end|>`).
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Encodes the assistant message-end delimiter (`<|im_end|>\n`) used to finalize saved
    /// `/v1/state/*` snapshots cleanly to a message boundary (`clade:REV-57` Decision 1).
    ///
    /// # Errors
    ///
    /// Propagates tokenizer encoding errors.
    pub fn message_end_tokens(&self) -> Result<Vec<u32>> {
        if self.token_id("<|im_end|>").is_none() {
            return Ok(Vec::new());
        }
        self.encode("<|im_end|>\n")
    }

    /// Decodes a sequence of token IDs into UTF-8 text.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Tokenizer`] on decode failure.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))
    }
}

mod decoder;
#[cfg(test)]
mod tests;

pub use decoder::IncrementalDecoder;
#[cfg(test)]
use decoder::strip_hf_generation_tags;
use decoder::{
    build_literal_tokenizer, build_multimodal_jinja_messages, compile_chat_template,
    strip_added_tokens_json, substitute_message_sentinels,
};
