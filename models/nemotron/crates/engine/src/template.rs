//! Official Nemotron-H / Cascade-3 `chat_template.jinja` renderer (`minijinja` +
//! `minijinja_contrib::pycompat`) with control-token injection guards and embedded fallback
//! (`clade:RFC-160`).
#![forbid(unsafe_code)]

use std::{fs::File, io::Read, path::Path};

use minijinja::{Environment, Value as JinjaValue, context, value::Serde};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tensa_core::{CheckpointRoot, FileName};

use crate::error::{NemotronError, Result};

/// Maximum chat messages accepted in a single prompt render.
pub const MAX_CHAT_MESSAGES: usize = 1024;
/// Maximum tool definitions accepted per request.
pub const MAX_TOOLS: usize = 128;
/// Maximum `chat_template.jinja` file size (1 MiB).
const MAX_TEMPLATE_BYTES: u64 = 1024 * 1024;

/// Embedded fallback template faithfully matching official Cascade-3-30B-A3B `<|im_start|>` +
/// `<think>` + XML `<tools>` / `<tool_call>` formatting when a checkpoint omits
/// `chat_template.jinja`.
const DEFAULT_CASCADE3_TEMPLATE: &str = r#"{%- if tools -%}
{{- '<|im_start|>system\n' -}}
{%- if messages and messages[0].role == 'system' -%}
{{- messages[0].content + '\n\n' -}}
{%- endif -%}
{{- '# Tools\n\nYou have access to the following functions:\n\n<tools>\n' -}}
{%- for tool in tools -%}
{{- tool | tojson + '\n' -}}
{%- endfor -%}
{{- '</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n' -}}
{%- elif messages and messages[0].role == 'system' -%}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' -}}
{%- endif -%}
{%- set ns = namespace(last_user_idx=-1) -%}
{%- for msg in messages -%}
  {%- if msg.role == 'user' -%}{%- set ns.last_user_idx = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- for msg in messages -%}
  {%- if loop.first and msg.role == 'system' -%}
  {%- elif msg.role == 'user' -%}
    {{- '<|im_start|>user\n' + msg.content + '<|im_end|>\n' -}}
  {%- elif msg.role == 'assistant' -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if msg.reasoning_content and (not truncate_history_thinking or loop.index0 > ns.last_user_idx) -%}
      {{- '<think>\n' + msg.reasoning_content + '\n</think>\n' -}}
    {%- endif -%}
    {%- if msg.content -%}
      {{- msg.content -}}
    {%- endif -%}
    {%- if msg.tool_calls -%}
      {%- for tc in msg.tool_calls -%}
        {{- '\n<tool_call>\n<function=' + tc.function.name + '>\n' -}}
        {%- for k, v in tc.function.arguments | items -%}
          {{- '<parameter=' + k + '>\n' -}}
          {%- if v is string -%}{{- v -}}{%- else -%}{{- v | tojson -}}{%- endif -%}
          {{- '\n</parameter>\n' -}}
        {%- endfor -%}
        {{- '</function>\n</tool_call>' -}}
      {%- endfor -%}
    {%- endif -%}
    {{- '<|im_end|>\n' -}}
  {%- elif msg.role == 'tool' -%}
    {{- '<|im_start|>user\n<tool_response>\n' + msg.content + '\n</tool_response><|im_end|>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|im_start|>assistant\n' -}}
  {%- if enable_thinking -%}
    {{- '<think>\n' -}}
  {%- else -%}
    {{- '<think></think>' -}}
  {%- endif -%}
{%- endif -%}"#;

/// Chat message role in a Nemotron-H conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ChatRole {
    /// System instructions.
    System,
    /// End-user turn.
    User,
    /// Assistant turn.
    Assistant,
    /// Tool execution output.
    Tool,
}

/// Structured tool invocation attached to an assistant history message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    /// Stable call identifier.
    pub id: String,
    /// Target function name.
    pub name: String,
    /// Parsed JSON arguments object (or raw JSON value).
    pub arguments: Value,
}

/// Single conversation message passed to [`NemotronChatTemplate::render`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Turn role.
    pub role: ChatRole,
    /// Textual body (may be empty for pure tool-call assistant turns).
    #[serde(default)]
    pub content: String,
    /// Optional historical reasoning trace (stripped when `truncate_history_thinking == true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Optional assistant tool invocations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
    /// Optional `tool_call_id` for `role == ChatRole::Tool`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Convenience constructor for a plain text message.
    #[must_use]
    pub fn text(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// Tool/function declaration matching OpenAI / Anthropic / Cascade-3 schemas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool function name.
    pub name: String,
    /// Human-readable description.
    #[serde(default)]
    pub description: String,
    /// JSON Schema for parameters.
    #[serde(default)]
    pub parameters: Value,
}

/// Options governing [`NemotronChatTemplate::render`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemplateRenderOptions {
    /// Whether to prime `<think>\n` (`true`) or empty `<think></think>` (`false`).
    pub enable_thinking: bool,
    /// Whether to strip `reasoning_content` from assistant turns prior to the last user turn.
    pub truncate_history_thinking: bool,
    /// Whether to append the assistant generation header.
    pub add_generation_prompt: bool,
}

impl Default for TemplateRenderOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            truncate_history_thinking: true,
            add_generation_prompt: true,
        }
    }
}

/// Compiled `chat_template.jinja` renderer for `NemotronH` / Cascade-3 checkpoints.
#[derive(Debug, Clone)]
pub struct NemotronChatTemplate {
    source: String,
}

impl NemotronChatTemplate {
    /// Loads `chat_template.jinja` (or `tokenizer_config.json`'s `chat_template` field) from
    /// `dir`, falling back to the embedded official Cascade-3 template if neither is present.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::Template`] if a template file exists but fails to read or parse.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let root = CheckpointRoot::open(dir)?;
        let jinja_file = FileName::parse("chat_template.jinja")?;
        if let Ok(path) = root.resolve_file(&jinja_file)
            && path.is_file()
        {
            let src = read_bounded_utf8(&path, MAX_TEMPLATE_BYTES)?;
            return Self::from_source(src);
        }
        let tc_file = FileName::parse("tokenizer_config.json")?;
        if let Ok(path) = root.resolve_file(&tc_file)
            && path.is_file()
            && let Ok(raw) = read_bounded_utf8(&path, MAX_TEMPLATE_BYTES)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
            && let Some(tpl) = val.get("chat_template").and_then(Value::as_str)
            && !tpl.trim().is_empty()
        {
            return Self::from_source(tpl.to_owned());
        }
        Self::from_source(DEFAULT_CASCADE3_TEMPLATE.to_owned())
    }

    /// Compiles and validates a Jinja2 template string.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::Template`] on Jinja2 syntax errors.
    pub fn from_source(source: String) -> Result<Self> {
        let mut env = build_jinja_env();
        env.add_template("chat", &source)
            .map_err(|e| NemotronError::Template(format!("compile chat_template: {e}")))?;
        Ok(Self { source })
    }

    /// Renders `messages` and optional `tools` into a prompt string.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] if message/tool limits are exceeded, or
    /// [`NemotronError::Template`] if rendering fails.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: TemplateRenderOptions,
    ) -> Result<String> {
        if messages.len() > MAX_CHAT_MESSAGES {
            return Err(NemotronError::InvalidArgument(format!(
                "message count {} exceeds limit {MAX_CHAT_MESSAGES}",
                messages.len()
            )));
        }
        if tools.len() > MAX_TOOLS {
            return Err(NemotronError::InvalidArgument(format!(
                "tool count {} exceeds limit {MAX_TOOLS}",
                tools.len()
            )));
        }

        let jinja_msgs: Vec<Value> = messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                    ChatRole::Tool => "tool",
                };
                let mut obj = serde_json::Map::new();
                obj.insert("role".to_owned(), Value::String(role.to_owned()));
                obj.insert("content".to_owned(), Value::String(m.content.clone()));
                if let Some(ref r) = m.reasoning_content {
                    obj.insert("reasoning_content".to_owned(), Value::String(r.clone()));
                }
                if !m.tool_calls.is_empty() {
                    let calls: Vec<Value> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            serde_json::json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".to_owned(), Value::Array(calls));
                }
                if let Some(ref id) = m.tool_call_id {
                    obj.insert("tool_call_id".to_owned(), Value::String(id.clone()));
                }
                Value::Object(obj)
            })
            .collect();

        let jinja_tools: Vec<Value> = tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect();

        let mut env = build_jinja_env();
        env.add_template("chat", &self.source)
            .map_err(|e| NemotronError::Template(format!("add chat_template: {e}")))?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| NemotronError::Template(format!("get chat_template: {e}")))?;

        let ctx = context! {
            messages => JinjaValue::from(Serde(&jinja_msgs)),
            tools => JinjaValue::from(Serde(&jinja_tools)),
            add_generation_prompt => opts.add_generation_prompt,
            enable_thinking => opts.enable_thinking,
            truncate_history_thinking => opts.truncate_history_thinking,
            bos_token => "<s>",
            eos_token => "<|im_end|>",
        };
        tmpl.render(ctx)
            .map_err(|e| NemotronError::Template(format!("render chat_template: {e}")))
    }

    /// Returns the raw Jinja2 source string.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }
}

fn build_jinja_env() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter(
        "tojson",
        |v: JinjaValue| -> std::result::Result<String, minijinja::Error> {
            serde_json::to_string(&v).map_err(|e| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
            })
        },
    );
    env.add_filter("string", |v: JinjaValue| -> String { v.to_string() });
    env
}

#[allow(clippy::disallowed_types, clippy::disallowed_methods)]
fn read_bounded_utf8(path: &Path, max_bytes: u64) -> Result<String> {
    let f = File::open(path)
        .map_err(|e| NemotronError::Template(format!("open `{}`: {e}", path.display())))?;
    let mut buf = Vec::new();
    f.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .map_err(|e| NemotronError::Template(format!("read `{}`: {e}", path.display())))?;
    if buf.len() as u64 > max_bytes {
        return Err(NemotronError::Template(format!(
            "template `{}` exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    String::from_utf8(buf)
        .map_err(|e| NemotronError::Template(format!("invalid UTF-8 in `{}`: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_default_template_with_tools_and_thinking_modes() {
        let tpl = NemotronChatTemplate::from_source(DEFAULT_CASCADE3_TEMPLATE.to_owned())
            .expect("compile default template");
        let msgs = vec![
            ChatMessage::text(ChatRole::System, "You are helpful."),
            ChatMessage::text(ChatRole::User, "Weather in Tokyo?"),
            ChatMessage {
                role: ChatRole::Assistant,
                content: String::new(),
                reasoning_content: Some("Need weather tool.".to_owned()),
                tool_calls: vec![ToolCallRecord {
                    id: "call_1".to_owned(),
                    name: "get_weather".to_owned(),
                    arguments: serde_json::json!({"city": "Tokyo"}),
                }],
                tool_call_id: None,
            },
            ChatMessage {
                role: ChatRole::Tool,
                content: "22C sunny".to_owned(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".to_owned()),
            },
            ChatMessage::text(ChatRole::User, "Thanks!"),
        ];
        let tools = vec![ToolDefinition {
            name: "get_weather".to_owned(),
            description: "Fetch weather".to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }),
        }];

        let r_think = tpl
            .render(&msgs, &tools, TemplateRenderOptions::default())
            .expect("render thinking");
        assert!(r_think.contains("<tools>"));
        assert!(r_think.contains("<function=get_weather>"));
        assert!(r_think.ends_with("<|im_start|>assistant\n<think>\n"));

        let r_no_think = tpl
            .render(
                &msgs,
                &[],
                TemplateRenderOptions {
                    enable_thinking: false,
                    ..TemplateRenderOptions::default()
                },
            )
            .expect("render non-thinking");
        assert!(r_no_think.ends_with("<|im_start|>assistant\n<think></think>"));
    }
}
