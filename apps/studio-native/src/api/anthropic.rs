//! `/v1/messages` (the Anthropic Messages API the server serves): the request
//! the web Studio sends, and what each streamed event means for the reply.

use std::collections::HashMap;

use serde_json::{Value, json};

use super::{
    dto::{ChatMessage, Role, ToolCall},
    sse::{SseEvent, StreamRequest},
    stream::{RequestOptions, StreamEvent, frame, json_schema, kind, number, piece, text},
};

/// A `tool_use` block being streamed: named when it starts, its arguments
/// arriving as pieces of JSON until the block stops.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveTool {
    id: String,
    name: String,
    json: String,
}

/// Reads the `/v1/messages` stream: the web Studio's handler, keeping the
/// tool calls that span several events by their block index.
#[derive(Debug, Default)]
pub struct Reducer {
    /// The `tool_use` blocks being streamed, by block index.
    active: HashMap<usize, ActiveTool>,
}

impl Reducer {
    /// Reads one event; what it means for the reply. An event that means
    /// nothing here reads as nothing.
    #[must_use]
    pub fn push(&mut self, event: &SseEvent) -> Vec<StreamEvent> {
        let parsed = frame(event);
        let frame: Value = match parsed {
            Ok(frame) => frame,
            Err(event) => return vec![event],
        };
        match kind(&frame, event) {
            "error" => vec![StreamEvent::Failed(
                text(&frame, &["error", "message"])
                    .unwrap_or("Anthropic stream error")
                    .to_owned(),
            )],
            "message_start" => vec![StreamEvent::Started {
                input_tokens: number(&frame, &["message", "usage", "input_tokens"]),
                cached_tokens: number(&frame, &["message", "usage", "cache_read_input_tokens"]),
            }],
            "content_block_start" => match text(&frame, &["content_block", "type"]) {
                Some("tool_use") => {
                    let content_block = &frame["content_block"];
                    let name = content_block["name"].as_str().unwrap_or_default();
                    if name.is_empty() {
                        Vec::new()
                    } else {
                        let index = block_index(&frame);
                        self.active.insert(
                            index,
                            ActiveTool {
                                id: content_block["id"].as_str().unwrap_or_default().to_owned(),
                                name: name.to_owned(),
                                json: String::new(),
                            },
                        );
                        Vec::new()
                    }
                }
                _ => Vec::new(),
            },
            "content_block_delta" => match text(&frame, &["delta", "type"]).unwrap_or_default() {
                "thinking_delta" => piece(true, text(&frame, &["delta", "thinking"])),
                "text_delta" => piece(false, text(&frame, &["delta", "text"])),
                "input_json_delta" => {
                    let index = block_index(&frame);
                    let partial = text(&frame, &["delta", "partial_json"]).unwrap_or_default();
                    if let Some(tool) = self.active.get_mut(&index) {
                        tool.json.push_str(partial);
                    }
                    Vec::new()
                }
                _ => Vec::new(),
            },
            "content_block_stop" => self
                .active
                .remove(&block_index(&frame))
                .map_or_else(Vec::new, |tool| vec![StreamEvent::ToolCall(tool.done())]),
            "message_delta" => {
                let mut events = Vec::new();
                let input_tokens = number(&frame, &["usage", "input_tokens"]);
                let cached_tokens = number(&frame, &["usage", "cache_read_input_tokens"]);
                if input_tokens > 0 || cached_tokens > 0 {
                    events.push(StreamEvent::Started {
                        input_tokens,
                        cached_tokens,
                    });
                }
                events.push(StreamEvent::Finished {
                    output_tokens: number(&frame, &["usage", "output_tokens"]),
                    stop_reason: text(&frame, &["delta", "stop_reason"]).map(str::to_owned),
                    state_id: text(&frame, &["state_id"]).map(str::to_owned),
                    response_id: None,
                });
                events
            }
            "message_stop" => {
                // A block that never said stop still made its call: it goes
                // out as it stands, before the reply ends.
                let mut events: Vec<StreamEvent> = self
                    .active
                    .drain()
                    .map(|(_, tool)| StreamEvent::ToolCall(tool.done()))
                    .collect();
                events.push(StreamEvent::Done);
                events
            }
            _ => Vec::new(),
        }
    }
}

/// The block an event is about: its `index`, else the first.
fn block_index(frame: &Value) -> usize {
    usize::try_from(frame["index"].as_u64().unwrap_or_default()).unwrap_or_default()
}

impl ActiveTool {
    /// The call as the web Studio records it: with the arguments it
    /// gathered, or `{}` when none came.
    fn done(self) -> ToolCall {
        ToolCall {
            id: self.id,
            name: self.name,
            arguments: if self.json.is_empty() {
                "{}".to_owned()
            } else {
                self.json
            },
        }
    }
}

/// Makes the request for `history`: an assistant message that thought
/// aloud or called a tool goes as content blocks; a user message as its text.
#[must_use]
pub fn build_request(
    url: &str,
    headers: Vec<(String, String)>,
    history: &[ChatMessage],
    options: &RequestOptions,
) -> StreamRequest {
    let messages: Vec<Value> = history
        .iter()
        .map(|message| match message.role {
            Role::Assistant => {
                let mut blocks = Vec::new();
                if let Some(reasoning) =
                    (!message.reasoning.is_empty()).then_some(message.reasoning.as_str())
                {
                    blocks.push(json!({ "type": "thinking", "thinking": reasoning }));
                }
                if !message.content.is_empty() {
                    blocks.push(json!({ "type": "text", "text": message.content }));
                }
                for call in message.tool_calls.iter().flatten() {
                    let input = serde_json::from_str::<Value>(&call.arguments)
                        .unwrap_or_else(|_| json!({ "raw": call.arguments }));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": input,
                    }));
                }
                json!({ "role": "assistant", "content": blocks })
            }
            Role::User => json!({ "role": "user", "content": message.content }),
        })
        .collect();
    let thinking = match options.reasoning_effort {
        super::dto::ReasoningEffort::Auto => None,
        super::dto::ReasoningEffort::Off => Some(json!({ "type": "disabled" })),
        super::dto::ReasoningEffort::Low => {
            Some(json!({ "type": "enabled", "budget_tokens": 2048 }))
        }
        super::dto::ReasoningEffort::High => {
            Some(json!({ "type": "enabled", "budget_tokens": 8192 }))
        }
        super::dto::ReasoningEffort::Xhigh => {
            Some(json!({ "type": "enabled", "budget_tokens": 16384 }))
        }
    };
    let mut payload = json!({
        "model": options.model,
        "messages": messages,
        "max_tokens": options.max_tokens,
        "temperature": options.temperature,
        "top_p": options.top_p,
        "stream": true,
        "save_state": options.save_state,
    });
    if !options.prefill
        && let Some(system) = options
            .system
            .as_deref()
            .map(str::trim)
            .filter(|system| !system.is_empty())
    {
        payload["system"] = json!(system);
    }
    if let Some(thinking) = thinking {
        payload["thinking"] = thinking;
    }
    if let Some(schema) = json_schema(options) {
        payload["output_config"] = json!({ "format": { "type": "json_schema", "schema": schema } });
    }
    if let Some(state_id) = options.base_state_id.as_deref() {
        payload["state_id"] = json!(state_id);
    }
    let mut headers = headers;
    headers.push(("anthropic-version".to_owned(), "2023-06-01".to_owned()));
    // The web Studio's drawer says "Bearer / x-api-key if configured": the
    // key goes under both names.
    if let Some(key) = bearer_key(&headers) {
        headers.push(("x-api-key".to_owned(), key));
    }
    StreamRequest::post(url, headers, payload.to_string())
}

/// The key the headers bear, when one is set.
fn bearer_key(headers: &[(String, String)]) -> Option<String> {
    headers.iter().find_map(|(name, value)| {
        name.eq_ignore_ascii_case("Authorization")
            .then(|| value.strip_prefix("Bearer ").map(str::to_owned))
            .flatten()
            .filter(|key| !key.trim().is_empty())
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{super::dto::ReasoningEffort as Effort, *};

    fn sse(event: &str, data: &str) -> SseEvent {
        SseEvent {
            event: Some(event.to_owned()),
            data: data.to_owned(),
            id: None,
        }
    }

    fn read(events: &[SseEvent]) -> Vec<StreamEvent> {
        let mut reducer = Reducer::default();
        events
            .iter()
            .flat_map(|event| reducer.push(event))
            .collect()
    }

    #[test]
    fn test_should_read_a_whole_reply_from_its_events() {
        let events = [
            sse(
                "message_start",
                r#"{"type":"message_start","message":{"usage":{"input_tokens":12,"cache_read_input_tokens":3}}}"#,
            ),
            sse(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}"#,
            ),
            sse(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think."}}"#,
            ),
            sse(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}"#,
            ),
            sse(
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7},"state_id":"s1"}"#,
            ),
            sse("message_stop", r#"{"type":"message_stop"}"#),
        ];
        assert_eq!(
            read(&events),
            vec![
                StreamEvent::Started {
                    input_tokens: 12,
                    cached_tokens: 3
                },
                StreamEvent::Thinking("Let me ".to_owned()),
                StreamEvent::Thinking("think.".to_owned()),
                StreamEvent::Text("Hello".to_owned()),
                StreamEvent::Finished {
                    output_tokens: 7,
                    stop_reason: Some("end_turn".to_owned()),
                    state_id: Some("s1".to_owned()),
                    response_id: None,
                },
                StreamEvent::Done,
            ]
        );
    }

    #[test]
    fn test_should_gather_a_tool_calls_arguments_across_its_deltas() {
        let events = [
            sse(
                "content_block_start",
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather"}}"#,
            ),
            sse(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}"#,
            ),
            sse(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":" \"Paris\"}"}}"#,
            ),
            sse(
                "content_block_stop",
                r#"{"type":"content_block_stop","index":2}"#,
            ),
            sse("message_stop", r#"{"type":"message_stop"}"#),
        ];
        assert_eq!(
            read(&events),
            vec![
                StreamEvent::ToolCall(ToolCall {
                    id: "toolu_1".to_owned(),
                    name: "get_weather".to_owned(),
                    arguments: r#"{"city": "Paris"}"#.to_owned(),
                }),
                StreamEvent::Done,
            ]
        );
        // A delta for a block that never started is nothing to call.
        assert_eq!(
            read(&[sse(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":5,"delta":{"type":"input_json_delta","partial_json":"{"}}"#,
            )]),
            Vec::new()
        );
    }

    #[test]
    fn test_should_take_a_tool_block_that_never_said_stop_when_the_message_ends() {
        let events = [
            sse(
                "content_block_start",
                r#"{"type":"content_block_start","content_block":{"type":"tool_use","id":"toolu_2","name":"lookup"}}"#,
            ),
            sse("message_stop", r#"{"type":"message_stop"}"#),
        ];
        // No index: the first block; no arguments: `{}`.
        assert_eq!(
            read(&events),
            vec![
                StreamEvent::ToolCall(ToolCall {
                    id: "toolu_2".to_owned(),
                    name: "lookup".to_owned(),
                    arguments: "{}".to_owned(),
                }),
                StreamEvent::Done,
            ]
        );
    }

    #[test]
    fn test_should_read_an_error_event_and_a_malformed_frame() {
        assert_eq!(
            read(&[sse(
                "error",
                r#"{"type":"error","error":{"message":"busy"}}"#
            )]),
            vec![StreamEvent::Failed("busy".to_owned())]
        );
        assert!(matches!(
            read(&[sse("", "not json")]).as_slice(),
            [StreamEvent::Failed(_)]
        ));
    }

    fn options(effort: Effort) -> RequestOptions {
        RequestOptions {
            model: "qwen4-instant".to_owned(),
            max_tokens: 4096,
            temperature: 0.2,
            top_p: 0.9,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            system: Some(" Be brief. ".to_owned()),
            reasoning_effort: effort,
            save_state: false,
            json_schema: None,
            base_state_id: Some("s0".to_owned()),
            prefill: false,
        }
    }

    #[test]
    fn test_should_build_the_request_with_blocks_headers_thinking_and_state() {
        let request = build_request(
            "http://127.0.0.1:8420/v1/messages",
            vec![("Authorization".to_owned(), "Bearer k".to_owned())],
            &[
                ChatMessage::new("u".to_owned(), Role::User, "Hi"),
                ChatMessage {
                    reasoning: "thinking...".to_owned(),
                    tool_calls: Some(vec![ToolCall {
                        id: "toolu_9".to_owned(),
                        name: "f".to_owned(),
                        arguments: r#"{"a":1}"#.to_owned(),
                    }]),
                    ..ChatMessage::new("a".to_owned(), Role::Assistant, "Hello")
                },
            ],
            &options(Effort::Low),
        );
        assert_eq!(request.method, "POST");
        let body: Value = serde_json::from_str(request.body.as_deref().unwrap()).unwrap();
        assert_eq!(body["system"], "Be brief.");
        assert_eq!(body["stream"], true);
        assert_eq!(body["thinking"]["budget_tokens"], 2048);
        assert_eq!(body["state_id"], "s0");
        assert_eq!(body["messages"][1]["content"][0]["type"], "thinking");
        assert_eq!(body["messages"][1]["content"][1]["text"], "Hello");
        assert_eq!(body["messages"][1]["content"][2]["type"], "tool_use");
        assert_eq!(body["messages"][1]["content"][2]["input"]["a"], 1);
        let header = |name: &str| {
            request
                .headers
                .iter()
                .find(|(header, _)| header == name)
                .map(|(_, value)| value.as_str())
        };
        assert_eq!(header("anthropic-version"), Some("2023-06-01"));
        assert_eq!(header("Authorization"), Some("Bearer k"));
        assert_eq!(header("x-api-key"), Some("k"));
    }

    #[test]
    fn test_should_send_no_key_headers_without_a_key() {
        let request = build_request(
            "http://127.0.0.1:8420/v1/messages",
            Vec::new(),
            &[],
            &options(Effort::Auto),
        );
        assert!(!request.headers.iter().any(|(name, _)| name == "x-api-key"));
    }

    #[test]
    fn test_should_map_every_reasoning_effort_to_its_thinking_budget() {
        let headers = Vec::new();
        let messages = [];
        let budget = |effort| {
            let request = build_request(
                "http://127.0.0.1:8420/v1/messages",
                headers.clone(),
                &messages,
                &options(effort),
            );
            let body: Value = serde_json::from_str(request.body.as_deref().unwrap()).unwrap();
            body["thinking"].clone()
        };
        assert_eq!(budget(Effort::Auto), Value::Null);
        assert_eq!(budget(Effort::Off), json!({ "type": "disabled" }));
        assert_eq!(budget(Effort::High)["budget_tokens"], 8192);
        assert_eq!(budget(Effort::Xhigh)["budget_tokens"], 16384);
    }

    #[test]
    fn test_should_capture_input_and_cached_tokens_from_message_delta() {
        let mut reducer = Reducer::default();
        let ev = SseEvent {
            event: Some("message_delta".to_owned()),
            data: r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":42,"cache_read_input_tokens":18,"output_tokens":9}}"#.to_owned(),
            id: None,
        };
        let events = reducer.push(&ev);
        assert_eq!(
            events,
            vec![
                StreamEvent::Started {
                    input_tokens: 42,
                    cached_tokens: 18,
                },
                StreamEvent::Finished {
                    output_tokens: 9,
                    stop_reason: Some("end_turn".to_owned()),
                    state_id: None,
                    response_id: None,
                },
            ]
        );
    }
}
