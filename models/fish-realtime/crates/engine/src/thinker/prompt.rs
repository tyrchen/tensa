//! Multimodal ChatML prompt builder for Fish Audio Realtime1-Mini Thinker (`clade:RFC-134`).
//!
//! Matches `fishaudio/realtime1-mini-thinker/chat_template.jinja` and injects exact
//! `<|audio_start|> + N * <|audio_pad|> + <|audio_end|>` token spans for raw 16 kHz caller turns.

use tokenizers::Tokenizer;

use crate::{
    audio_encoder::{feat_extract_output_len, frames_available},
    thinker::{
        error::{FishThinkerError, Result},
        parser::ParsedToolCall,
    },
};

/// Default Fish/Qwen3.5 `<|audio_start|>` token ID.
pub const AUDIO_START_TOKEN_ID: u32 = 248_070;
/// Default Fish/Qwen3.5 `<|audio_end|>` token ID.
pub const AUDIO_END_TOKEN_ID: u32 = 248_071;

/// One turn in a multimodal Fish Thinker conversation.
#[derive(Debug, Clone)]
pub enum ThinkerMessage {
    /// System instructions.
    System(String),
    /// Pure text user turn.
    UserText(String),
    /// Caller audio turn (`16 kHz` mono PCM) with optional trailing text prompt.
    UserAudio {
        /// 16 kHz mono float32 PCM waveform.
        pcm_16k: Vec<f32>,
        /// Optional text accompanying the audio clip.
        text_suffix: Option<String>,
    },
    /// Assistant turn (committed with exact heard transcript after playout or barge-in).
    Assistant {
        /// Spoken / text content heard by caller.
        content: String,
        /// Optional reasoning trace (kept only for tool-calling continuation within a turn).
        reasoning: Option<String>,
        /// Optional structured tool calls made during this turn.
        tool_calls: Vec<ParsedToolCall>,
    },
    /// Tool execution output returned to Thinker.
    ToolResult {
        /// Serialized tool result payload.
        content: String,
    },
}

/// Tokenized multimodal prompt ready for [`crate::thinker::FishThinkerModel::generate_stream`].
#[derive(Debug, Clone)]
pub struct RenderedThinkerPrompt {
    /// Complete token ID sequence containing `audio_pad_token_id` placeholders.
    pub token_ids: Vec<u32>,
    /// Ordered 16 kHz mono audio waveforms corresponding 1:1 to audio blocks in `token_ids`.
    pub audio_clips_16k: Vec<Vec<f32>>,
    /// `true` when the generation prompt ended with `<think>\n` (parser starts in Thinking mode).
    pub starts_in_thinking: bool,
}

/// Renders a multi-turn [`ThinkerMessage`] history and tool schemas into exact Fish Thinker token
/// IDs and ordered 16 kHz audio clips.
///
/// # Errors
///
/// Returns [`FishThinkerError::Tokenizer`] if tokenization fails.
pub fn render_thinker_prompt(
    tokenizer: &Tokenizer,
    messages: &[ThinkerMessage],
    tools: &[serde_json::Value],
    audio_pad_token_id: u32,
    enable_thinking: bool,
) -> Result<RenderedThinkerPrompt> {
    let audio_start_id = tokenizer
        .token_to_id("<|audio_start|>")
        .unwrap_or(AUDIO_START_TOKEN_ID);
    let audio_end_id = tokenizer
        .token_to_id("<|audio_end|>")
        .unwrap_or(AUDIO_END_TOKEN_ID);

    let encode_str = |text: &str, dst: &mut Vec<u32>| -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let enc = tokenizer
            .encode(text, false)
            .map_err(|e| FishThinkerError::Tokenizer(e.to_string()))?;
        dst.extend_from_slice(enc.get_ids());
        Ok(())
    };

    let mut token_ids = Vec::with_capacity(512);
    let mut audio_clips_16k = Vec::new();

    // 1. System prompt (+ optional `# Tools` block matching `chat_template.jinja`).
    let system_text = match messages.first() {
        Some(ThinkerMessage::System(s)) => Some(s.trim()),
        _ => None,
    };
    if !tools.is_empty() {
        let mut sys = String::from(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>",
        );
        for tool in tools {
            sys.push('\n');
            sys.push_str(&tool.to_string());
        }
        sys.push_str(
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format \
             with NO suffix:\n\n<tool_call>\n<function=example_function_name>\\
             n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\\
             n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner \
             <function=...></function> block must be nested within <tool_call></tool_call> XML \
             tags\n- Required parameters MUST be specified\n- You may provide optional reasoning \
             for your function call in natural language BEFORE the function call, but NOT \
             after\n- If there is no function call available, answer the question like normal \
             with your current knowledge and do not tell the user about function \
             calls\n</IMPORTANT>",
        );
        if let Some(s) = system_text
            && !s.is_empty()
        {
            sys.push_str("\n\n");
            sys.push_str(s);
        }
        sys.push_str("<|im_end|>\n");
        encode_str(&sys, &mut token_ids)?;
    } else if let Some(s) = system_text {
        encode_str(
            &format!("<|im_start|>system\n{s}<|im_end|>\n"),
            &mut token_ids,
        )?;
    }

    // 2. Render conversation turns.
    let mut prev_was_tool = false;
    for (idx, msg) in messages.iter().enumerate() {
        let next_is_tool = matches!(
            messages.get(idx + 1),
            Some(ThinkerMessage::ToolResult { .. })
        );
        match msg {
            ThinkerMessage::System(_) => {}
            ThinkerMessage::UserText(text) => {
                encode_str(
                    &format!("<|im_start|>user\n{}<|im_end|>\n", text.trim()),
                    &mut token_ids,
                )?;
                prev_was_tool = false;
            }
            ThinkerMessage::UserAudio {
                pcm_16k,
                text_suffix,
            } => {
                encode_str("<|im_start|>user\n", &mut token_ids)?;
                let n_audio = feat_extract_output_len(frames_available(pcm_16k.len()));
                if n_audio > 0 {
                    token_ids.push(audio_start_id);
                    token_ids.extend(std::iter::repeat_n(audio_pad_token_id, n_audio));
                    token_ids.push(audio_end_id);
                    audio_clips_16k.push(pcm_16k.clone());
                }
                if let Some(suffix) = text_suffix
                    && !suffix.trim().is_empty()
                {
                    if n_audio > 0 {
                        encode_str("\n", &mut token_ids)?;
                    }
                    encode_str(suffix.trim(), &mut token_ids)?;
                }
                encode_str("<|im_end|>\n", &mut token_ids)?;
                prev_was_tool = false;
            }
            ThinkerMessage::Assistant {
                content,
                reasoning,
                tool_calls,
            } => {
                let mut turn = String::from("<|im_start|>assistant\n");
                if let Some(r) = reasoning
                    && !r.trim().is_empty()
                {
                    turn.push_str("<think>\n");
                    turn.push_str(r.trim());
                    turn.push_str("\n</think>\n\n");
                }
                turn.push_str(content.trim());
                for (ci, call) in tool_calls.iter().enumerate() {
                    if ci == 0 && !content.trim().is_empty() {
                        turn.push_str("\n\n");
                    } else if ci > 0 {
                        turn.push('\n');
                    }
                    turn.push_str("<tool_call>\n<function=");
                    turn.push_str(&call.name);
                    turn.push_str(">\n");
                    if let Some(obj) = call.arguments.as_object() {
                        for (k, v) in obj {
                            turn.push_str("<parameter=");
                            turn.push_str(k);
                            turn.push_str(">\n");
                            if let Some(s) = v.as_str() {
                                turn.push_str(s);
                            } else {
                                turn.push_str(&v.to_string());
                            }
                            turn.push_str("\n</parameter>\n");
                        }
                    }
                    turn.push_str("</function>\n</tool_call>");
                }
                turn.push_str("<|im_end|>\n");
                encode_str(&turn, &mut token_ids)?;
                prev_was_tool = false;
            }
            ThinkerMessage::ToolResult { content } => {
                if !prev_was_tool {
                    encode_str("<|im_start|>user", &mut token_ids)?;
                }
                encode_str(
                    &format!("\n<tool_response>\n{}\n</tool_response>", content.trim()),
                    &mut token_ids,
                )?;
                if !next_is_tool {
                    encode_str("<|im_end|>\n", &mut token_ids)?;
                }
                prev_was_tool = true;
            }
        }
    }

    // 3. Generation prompt (`<|im_start|>assistant\n<think>\n` or empty think block).
    if enable_thinking {
        encode_str("<|im_start|>assistant\n<think>\n", &mut token_ids)?;
    } else {
        encode_str(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            &mut token_ids,
        )?;
    }

    Ok(RenderedThinkerPrompt {
        token_ids,
        audio_clips_16k,
        starts_in_thinking: enable_thinking,
    })
}
