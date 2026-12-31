use std::collections::HashMap;

use minijinja::{Environment, Error as JinjaError, ErrorKind};
use tokenizers::Tokenizer;
use uuid::Uuid;

use super::Qwen4Tokenizer;
use crate::{
    core::{ChatMessage, MultimodalChatMessage, MultimodalPart},
    tokenizer::error::Result,
};

/// Strictly `O(1)` incremental UTF-8-safe BPE token-to-string decoder.
///
/// Decodes only the active 1..=4 token sliding window instead of re-decoding the full sequence,
/// eliminating `O(N^2)` CPU overhead on long reasoning responses while guaranteeing multi-byte
/// UTF-8 sequences split across tokens never emit spurious `U+FFFD` replacement characters.
#[derive(Debug)]
pub struct IncrementalDecoder {
    tokenizer: Qwen4Tokenizer,
    /// Previous committed token used as a spacing anchor for non-ByteLevel decoders (e.g.
    /// WordLevel / Metaspace). Unused on Qwen4's `ByteLevel` BPE decoder.
    anchor: Option<u32>,
    /// Cached UTF-8 byte length of `decode([anchor])`.
    anchor_bytes: usize,
    /// Unemitted tokens awaiting UTF-8 continuation bytes (typically 0..=3 tokens).
    pending: Vec<u32>,
    /// Reusable scratch buffer `[anchor?, ...pending]` to avoid per-token Vec allocations.
    scratch: Vec<u32>,
}

/// Hard cap on buffered incomplete tokens to prevent unbounded growth on malformed byte streams.
const MAX_PENDING_UTF8_TOKENS: usize = 16;

impl IncrementalDecoder {
    /// Creates a new `O(1)` incremental decoder backed by `tokenizer`.
    #[must_use]
    pub fn new(tokenizer: Qwen4Tokenizer) -> Self {
        Self {
            tokenizer,
            anchor: None,
            anchor_bytes: 0,
            pending: Vec::with_capacity(8),
            scratch: Vec::with_capacity(10),
        }
    }

    /// Pushes one generated token ID and returns the newly completed valid UTF-8 delta (empty if
    /// waiting for continuation bytes of a multi-byte UTF-8 sequence).
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn push(&mut self, token_id: u32) -> Result<String> {
        self.push_batch(&[token_id])
    }

    /// Pushes a burst of generated token IDs (e.g., 2–3 Lightning MTP accepted tokens) and
    /// decodes the entire burst in a single `O(batch)` call.
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn push_batch(&mut self, token_ids: &[u32]) -> Result<String> {
        if token_ids.is_empty() {
            return Ok(String::new());
        }
        self.pending.extend_from_slice(token_ids);

        if self.tokenizer.is_byte_level {
            let decoded = self.tokenizer.decode(&self.pending, false)?;
            if decoded.ends_with('\u{FFFD}') {
                // Emit the longest completed valid UTF-8 prefix (scanning back at most 3 trailing
                // tokens) and keep only the incomplete trailing codepoint tokens in `pending`.
                let len = self.pending.len();
                let min_split = len.saturating_sub(3);
                for split in (min_split..len).rev() {
                    if split == 0 {
                        break;
                    }
                    let prefix = self.tokenizer.decode(&self.pending[..split], false)?;
                    if !prefix.ends_with('\u{FFFD}') {
                        self.pending.drain(..split);
                        return Ok(prefix);
                    }
                }
                if self.pending.len() < MAX_PENDING_UTF8_TOKENS {
                    return Ok(String::new());
                }
            }
            self.pending.clear();
            return Ok(decoded);
        }

        self.scratch.clear();
        if let Some(a) = self.anchor {
            self.scratch.push(a);
        }
        self.scratch.extend_from_slice(&self.pending);

        let decoded = self.tokenizer.decode(&self.scratch, false)?;
        if decoded.ends_with('\u{FFFD}') {
            let len = self.pending.len();
            let min_split = len.saturating_sub(3);
            for split in (min_split..len).rev() {
                if split == 0 {
                    break;
                }
                self.scratch.clear();
                if let Some(a) = self.anchor {
                    self.scratch.push(a);
                }
                self.scratch.extend_from_slice(&self.pending[..split]);
                let prefix = self.tokenizer.decode(&self.scratch, false)?;
                if !prefix.ends_with('\u{FFFD}') {
                    let delta = prefix
                        .get(self.anchor_bytes..)
                        .unwrap_or_default()
                        .to_owned();
                    let last = self.pending[split - 1];
                    self.anchor = Some(last);
                    self.anchor_bytes = self.tokenizer.decode(&[last], false)?.len();
                    self.pending.drain(..split);
                    return Ok(delta);
                }
            }
            if self.pending.len() < MAX_PENDING_UTF8_TOKENS {
                return Ok(String::new());
            }
        }
        let delta = decoded
            .get(self.anchor_bytes..)
            .unwrap_or_default()
            .to_owned();
        if let Some(&last) = self.pending.last() {
            self.anchor = Some(last);
            self.anchor_bytes = self.tokenizer.decode(&[last], false)?.len();
        }
        self.pending.clear();
        Ok(delta)
    }

    /// Flushes any trailing buffered characters at end-of-stream.
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn finish(&mut self) -> Result<String> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        if self.tokenizer.is_byte_level {
            let decoded = self.tokenizer.decode(&self.pending, false)?;
            self.pending.clear();
            return Ok(decoded);
        }
        self.scratch.clear();
        if let Some(a) = self.anchor {
            self.scratch.push(a);
        }
        self.scratch.extend_from_slice(&self.pending);
        let decoded = self.tokenizer.decode(&self.scratch, false)?;
        let delta = decoded
            .get(self.anchor_bytes..)
            .unwrap_or_default()
            .to_owned();
        self.pending.clear();
        Ok(delta)
    }
}

pub(super) fn compile_chat_template(raw_template: &str) -> Result<Environment<'static>> {
    let cleaned = strip_hf_generation_tags(raw_template);
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", raise_exception);
    env.add_template_owned("chat".to_owned(), cleaned)?;
    Ok(env)
}

fn skip_json_ws(raw: &[u8], mut i: usize) -> usize {
    while let Some(&b) = raw.get(i) {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn skip_json_string(raw: &[u8], start: usize) -> Option<usize> {
    if raw.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    while let Some(&b) = raw.get(i) {
        match b {
            b'\\' => i = i.checked_add(2)?,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

fn skip_json_value(raw: &[u8], start: usize) -> Option<usize> {
    let i = skip_json_ws(raw, start);
    let &first = raw.get(i)?;
    match first {
        b'"' => skip_json_string(raw, i),
        b'{' | b'[' => {
            let mut depth = 0_usize;
            let mut pos = i;
            while let Some(&b) = raw.get(pos) {
                match b {
                    b'"' => pos = skip_json_string(raw, pos)?,
                    b'{' | b'[' => {
                        depth = depth.checked_add(1)?;
                        pos += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        pos += 1;
                        if depth == 0 {
                            return Some(pos);
                        }
                    }
                    _ => pos += 1,
                }
            }
            None
        }
        _ => {
            let mut pos = i;
            while let Some(&b) = raw.get(pos) {
                if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                    break;
                }
                pos += 1;
            }
            (pos > i).then_some(pos)
        }
    }
}

fn is_added_tokens_key(raw: &[u8], start: usize, end: usize) -> bool {
    let Some(slice) = raw.get(start..end) else {
        return false;
    };
    if slice == br#""added_tokens""# {
        return true;
    }
    if slice.contains(&b'\\') {
        return serde_json::from_slice::<String>(slice)
            .is_ok_and(|decoded| decoded == "added_tokens");
    }
    false
}

/// Zero-parse top-level JSON splicer that replaces a non-empty top-level `"added_tokens": [...]`
/// array with `"added_tokens": []`, avoiding full `serde_json::Value` deserialization of the
/// multi-megabyte `"model"` vocabulary/merges payload.
///
/// Returns `None` when `"added_tokens"` is absent, not an array, or already empty (`[]`).
pub(super) fn strip_added_tokens_json(raw: &[u8]) -> Option<Vec<u8>> {
    let mut i = skip_json_ws(raw, 0);
    if raw.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_json_ws(raw, i + 1);
    while raw.get(i) == Some(&b'"') {
        let key_start = i;
        let key_end = skip_json_string(raw, key_start)?;
        i = skip_json_ws(raw, key_end);
        if raw.get(i) != Some(&b':') {
            return None;
        }
        let val_start = skip_json_ws(raw, i + 1);
        if is_added_tokens_key(raw, key_start, key_end) {
            if raw.get(val_start) != Some(&b'[') {
                return None;
            }
            let val_end = skip_json_value(raw, val_start)?;
            let inner_first = skip_json_ws(raw, val_start + 1);
            if inner_first + 1 == val_end && raw.get(inner_first) == Some(&b']') {
                return None;
            }
            let mut out = Vec::with_capacity(raw.len().saturating_sub(val_end - val_start) + 2);
            out.extend_from_slice(raw.get(..val_start)?);
            out.extend_from_slice(b"[]");
            out.extend_from_slice(raw.get(val_end..)?);
            return Some(out);
        }
        i = skip_json_ws(raw, skip_json_value(raw, val_start)?);
        match raw.get(i) {
            Some(&b',') => i = skip_json_ws(raw, i + 1),
            _ => break,
        }
    }
    None
}

/// Builds a twin `Tokenizer` with `"added_tokens": []` so message payloads can be encoded strictly
/// as literal BPE subwords without ever matching special control tokens (`clade:REV-57` H4).
/// Returns `None` if the source tokenizer has no added tokens (nothing to strip).
pub(super) fn build_literal_tokenizer(tokenizer: &Tokenizer) -> Option<Tokenizer> {
    let raw_json = tokenizer.to_string(false).ok()?;
    let stripped_bytes = strip_added_tokens_json(raw_json.as_bytes())?;
    Tokenizer::from_bytes(&stripped_bytes).ok()
}

/// Substitutes untrusted message text fields with unique per-call sentinel markers so Jinja
/// template control tokens stay trusted while message data is tokenized strictly literally
/// (`clade:REV-57` H4).
pub(super) fn substitute_message_sentinels(
    messages: &[ChatMessage],
) -> (Vec<ChatMessage>, String, HashMap<String, String>) {
    let nonce = Uuid::new_v4().simple().to_string();
    let prefix = format!("«Q4S:{nonce}:");
    let mut payloads = HashMap::new();
    let mut next_id = 0_usize;
    let mut alloc = |text: String| -> String {
        let key = format!("{prefix}{next_id}»");
        next_id += 1;
        payloads.insert(key.clone(), text);
        key
    };

    let mut sanitized = Vec::with_capacity(messages.len());
    for m in messages {
        let mut cloned = m.clone();
        if m.role == "assistant" {
            // Qwen4's Jinja template applies `| trim` to assistant `content` & `reasoning_content`
            // and checks `if not reasoning`. Mirror that exact logic before substituting sentinels.
            let c_trimmed = m.content.trim();
            cloned.content = if c_trimmed.is_empty() {
                String::new()
            } else {
                alloc(c_trimmed.to_owned())
            };
            cloned.reasoning_content = m.reasoning_content.as_deref().and_then(|r| {
                let r_trimmed = r.trim();
                if r_trimmed.is_empty() {
                    None
                } else {
                    Some(alloc(r_trimmed.to_owned()))
                }
            });
            for tc in &mut cloned.tool_calls {
                if let Some(obj) = tc.function.arguments.as_object_mut() {
                    for val in obj.values_mut() {
                        if let serde_json::Value::String(s) = val
                            && !s.is_empty()
                        {
                            *s = alloc(std::mem::take(s));
                        }
                    }
                }
            }
        } else if !m.content.is_empty() {
            cloned.content = alloc(m.content.clone());
        }
        sanitized.push(cloned);
    }

    (sanitized, prefix, payloads)
}

pub(super) fn build_multimodal_jinja_messages(
    messages: &[MultimodalChatMessage],
    use_sentinels: bool,
) -> (Vec<serde_json::Value>, String, HashMap<String, String>) {
    let prefix = if use_sentinels {
        format!("«Q4L_{}_", Uuid::new_v4().simple())
    } else {
        String::new()
    };
    let mut payloads = HashMap::new();
    let mut next_id = 0_usize;
    let mut alloc = |text: String| -> String {
        if !use_sentinels || text.is_empty() {
            return text;
        }
        let key = format!("{prefix}{next_id}»");
        next_id += 1;
        payloads.insert(key.clone(), text);
        key
    };

    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let mut obj = serde_json::Map::new();
        obj.insert("role".to_owned(), serde_json::Value::String(m.role.clone()));
        if m.has_images() {
            let mut items = Vec::with_capacity(m.parts.len());
            for part in &m.parts {
                match part {
                    MultimodalPart::Image => {
                        items.push(serde_json::json!({ "type": "image" }));
                    }
                    MultimodalPart::Text { text } => {
                        if !text.is_empty() {
                            items.push(serde_json::json!({
                                "type": "text",
                                "text": alloc(text.clone()),
                            }));
                        }
                    }
                }
            }
            obj.insert("content".to_owned(), serde_json::Value::Array(items));
        } else {
            let mut joined = String::new();
            for part in &m.parts {
                if let MultimodalPart::Text { text } = part {
                    joined.push_str(text);
                }
            }
            let content_val = if m.role == "assistant" {
                let trimmed = joined.trim();
                if trimmed.is_empty() {
                    String::new()
                } else {
                    alloc(trimmed.to_owned())
                }
            } else {
                alloc(joined)
            };
            obj.insert("content".to_owned(), serde_json::Value::String(content_val));
        }
        if let Some(ref r) = m.reasoning_content {
            let r_trimmed = if m.role == "assistant" {
                r.trim()
            } else {
                r.as_str()
            };
            if !r_trimmed.is_empty() {
                obj.insert(
                    "reasoning_content".to_owned(),
                    serde_json::Value::String(alloc(r_trimmed.to_owned())),
                );
            }
        }
        if !m.tool_calls.is_empty() {
            let mut tcs = m.tool_calls.clone();
            if use_sentinels {
                for tc in &mut tcs {
                    if let Some(map) = tc.function.arguments.as_object_mut() {
                        for val in map.values_mut() {
                            if let serde_json::Value::String(s) = val
                                && !s.is_empty()
                            {
                                *s = alloc(std::mem::take(s));
                            }
                        }
                    }
                }
            }
            if let Ok(v) = serde_json::to_value(tcs) {
                obj.insert("tool_calls".to_owned(), v);
            }
        }
        if let Some(ref tcid) = m.tool_call_id {
            obj.insert(
                "tool_call_id".to_owned(),
                serde_json::Value::String(tcid.clone()),
            );
        }
        out.push(serde_json::Value::Object(obj));
    }

    (out, prefix, payloads)
}

/// Strips HuggingFace `{%- generation -%}` / `{%- endgeneration -%}` assistant-mask markers that
/// standard Jinja2 / `minijinja` do not execute during inference rendering.
pub(super) fn strip_hf_generation_tags(src: &str) -> String {
    let mut out = src.replace("{%- generation -%}", "");
    out = out.replace("{% generation %}", "");
    out = out.replace("{%- endgeneration -%}", "");
    out = out.replace("{% endgeneration %}", "");
    out
}

fn raise_exception(msg: String) -> std::result::Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
}
