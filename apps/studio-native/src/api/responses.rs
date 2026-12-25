//! `/v1/responses` (the `OpenAI` Responses API the server serves): the request
//! the web Studio sends, and what each streamed event means for the reply.

use serde_json::{Value, json};

use super::{
    dto::{ChatMessage, ReasoningEffort, ToolCall},
    sse::{SseEvent, StreamRequest},
    stream::{RequestOptions, StreamEvent, frame, json_schema, kind, number, piece},
};

/// Makes the request for `history`: each message an input item, the system
/// prompt as `instructions`, a saved state as `previous_response_id`.
#[must_use]
pub fn build_request(
    url: &str,
    headers: Vec<(String, String)>,
    history: &[ChatMessage],
    options: &RequestOptions,
) -> StreamRequest {
    let input: Vec<Value> = history
        .iter()
        .map(|message| {
            json!({
                "type": "message",
                "role": message.role,
                "content": message.content,
            })
        })
        .collect();
    let mut payload = json!({
        "model": options.model,
        "input": input,
        "temperature": options.temperature,
        "top_p": options.top_p,
        "max_output_tokens": options.max_tokens,
        "presence_penalty": options.presence_penalty,
        "frequency_penalty": options.frequency_penalty,
        "stream": true,
        "store": true,
    });
    if !options.prefill
        && let Some(system) = options
            .system
            .as_deref()
            .map(str::trim)
            .filter(|system| !system.is_empty())
    {
        payload["instructions"] = json!(system);
    }
    if options.reasoning_effort != ReasoningEffort::Auto {
        payload["reasoning"] = json!({ "effort": options.reasoning_effort });
    }
    if let Some(schema) = json_schema(options) {
        payload["text"] = json!({
            "format": { "type": "json_schema", "name": "custom_output", "schema": schema },
        });
    }
    if let Some(state_id) = options.base_state_id.as_deref() {
        payload["previous_response_id"] = json!(state_id);
    }
    StreamRequest::post(url, headers, payload.to_string())
}

/// Reads one event: reasoning and text deltas, the tool calls it made, and
/// the completed response with its usage, which also ends the reply.
#[must_use]
pub fn reduce(event: &SseEvent) -> Vec<StreamEvent> {
    if event.data.trim() == "[DONE]" {
        return vec![StreamEvent::Done];
    }
    let parsed = frame(event);
    let frame = match parsed {
        Ok(frame) => frame,
        Err(event) => return vec![event],
    };
    let frame: Value = frame;
    match kind(&frame, event) {
        "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
            piece(true, frame["delta"].as_str())
        }
        "response.output_text.delta" => piece(false, frame["delta"].as_str()),
        "response.output_item.done" => match &frame["item"] {
            item if item["type"] == "function_call"
                && item["name"].as_str().is_some_and(|name| !name.is_empty()) =>
            {
                vec![StreamEvent::ToolCall(ToolCall {
                    id: item["call_id"].as_str().unwrap_or_default().to_owned(),
                    name: item["name"].as_str().unwrap_or_default().to_owned(),
                    arguments: item["arguments"]
                        .as_str()
                        .filter(|arguments| !arguments.is_empty())
                        .unwrap_or("{}")
                        .to_owned(),
                })]
            }
            _ => Vec::new(),
        },
        "response.completed" | "response.incomplete" => {
            let response = &frame["response"];
            vec![
                StreamEvent::Finished {
                    output_tokens: number(response, &["usage", "output_tokens"]),
                    stop_reason: response["status"].as_str().map(str::to_owned),
                    state_id: response["state_id"].as_str().map(str::to_owned),
                    response_id: response["id"].as_str().map(str::to_owned),
                },
                StreamEvent::Started {
                    input_tokens: number(response, &["usage", "input_tokens"]),
                    cached_tokens: number(
                        response,
                        &["usage", "input_tokens_details", "cached_tokens"],
                    ),
                },
                StreamEvent::Done,
            ]
        }
        "response.failed" => vec![StreamEvent::Failed(
            frame["response"]["error"]["message"]
                .as_str()
                .or_else(|| frame["error"]["message"].as_str())
                .unwrap_or("Response failed")
                .to_owned(),
        )],
        "error" => vec![StreamEvent::Failed(
            frame["error"]["message"]
                .as_str()
                .unwrap_or("Response stream error")
                .to_owned(),
        )],
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn event(name: &str, data: &str) -> SseEvent {
        SseEvent {
            event: Some(name.to_owned()),
            data: data.to_owned(),
            id: None,
        }
    }

    #[test]
    fn test_should_read_a_reply_and_end_on_the_completed_response() {
        let events = [
            event(
                "response.created",
                r#"{"type":"response.created","response":{"id":"r1"}}"#,
            ),
            event(
                "response.reasoning_text.delta",
                r#"{"type":"response.reasoning_text.delta","delta":"hmm"}"#,
            ),
            event(
                "response.output_text.delta",
                r#"{"type":"response.output_text.delta","delta":"Hi"}"#,
            ),
            event(
                "response.completed",
                r#"{"type":"response.completed","response":{"id":"r1","status":"completed","state_id":"s2","usage":{"input_tokens":4,"output_tokens":6,"input_tokens_details":{"cached_tokens":2}}}}"#,
            ),
        ];
        let reduced: Vec<StreamEvent> = events.iter().flat_map(reduce).collect();
        assert_eq!(
            reduced,
            vec![
                StreamEvent::Thinking("hmm".to_owned()),
                StreamEvent::Text("Hi".to_owned()),
                StreamEvent::Finished {
                    output_tokens: 6,
                    stop_reason: Some("completed".to_owned()),
                    state_id: Some("s2".to_owned()),
                    response_id: Some("r1".to_owned()),
                },
                StreamEvent::Started {
                    input_tokens: 4,
                    cached_tokens: 2
                },
                StreamEvent::Done,
            ]
        );
    }

    #[test]
    fn test_should_build_the_request_with_instructions_effort_and_previous_response() {
        let request = build_request(
            "http://127.0.0.1:8420/v1/responses",
            Vec::new(),
            &[ChatMessage::new(
                "u".to_owned(),
                super::super::dto::Role::User,
                "Hi",
            )],
            &RequestOptions {
                model: "qwen4-instant".to_owned(),
                max_tokens: 1024,
                temperature: 0.2,
                top_p: 0.9,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                system: Some("Be brief.".to_owned()),
                reasoning_effort: ReasoningEffort::Low,
                save_state: false,
                json_schema: None,
                base_state_id: Some("resp_1".to_owned()),
                prefill: false,
            },
        );
        let body: Value = serde_json::from_str(request.body.as_deref().unwrap()).unwrap();
        assert_eq!(body["input"][0]["type"], "message");
        assert_eq!(body["instructions"], "Be brief.");
        assert_eq!(body["reasoning"]["effort"], "low");
        assert_eq!(body["previous_response_id"], "resp_1");
        assert_eq!(body["max_output_tokens"], 1024);
    }

    #[test]
    fn test_should_read_a_tool_call_from_its_finished_output_item() {
        let events = [
            event(
                "response.output_item.done",
                r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"fc_7","name":"lookup","arguments":"{\"k\":1}"}}"#,
            ),
            // A message item is not a call; a call without arguments says `{}`.
            event(
                "response.output_item.done",
                r#"{"type":"response.output_item.done","item":{"type":"message"}}"#,
            ),
            event(
                "response.output_item.done",
                r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"fc_8","name":"ping"}}"#,
            ),
        ];
        let reduced: Vec<StreamEvent> = events.iter().flat_map(reduce).collect();
        assert_eq!(
            reduced,
            vec![
                StreamEvent::ToolCall(ToolCall {
                    id: "fc_7".to_owned(),
                    name: "lookup".to_owned(),
                    arguments: r#"{"k":1}"#.to_owned(),
                }),
                StreamEvent::ToolCall(ToolCall {
                    id: "fc_8".to_owned(),
                    name: "ping".to_owned(),
                    arguments: "{}".to_owned(),
                }),
            ]
        );
    }

    #[test]
    fn test_should_read_a_failed_response() {
        assert_eq!(
            reduce(&event(
                "response.failed",
                r#"{"type":"response.failed","response":{"error":{"message":"boom"}}}"#
            )),
            vec![StreamEvent::Failed("boom".to_owned())]
        );
    }
}
