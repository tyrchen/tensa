#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::collections::HashMap;

use serde_json::json;
use tensa_qwen4::{
    core::ToolCall,
    tokenizer::{
        GuidanceFactory, ImagePlaceholderSpec, IncrementalDecoder, Qwen4Tokenizer, StreamDelta,
        StreamEventParser,
    },
};

pub const TOK_IM_START: u32 = 256;
pub const TOK_IM_END: u32 = 257;
pub const TOK_THINK_START: u32 = 258;
pub const TOK_THINK_END: u32 = 259;
pub const TOK_TOOL_START: u32 = 260;
pub const TOK_TOOL_END: u32 = 261;
pub const TOK_VISION_START: u32 = 262;
pub const TOK_IMAGE_PAD: u32 = 263;
pub const TOK_VISION_END: u32 = 264;
pub const TOK_EOS: u32 = 265;

pub const STD_SPECIALS: &[(u32, &str)] = &[
    (TOK_IM_START, "<|im_start|>"),
    (TOK_IM_END, "<|im_end|>"),
    (TOK_THINK_START, "<think>"),
    (TOK_THINK_END, "</think>"),
    (TOK_TOOL_START, "<tool_call>"),
    (TOK_TOOL_END, "</tool_call>"),
    (TOK_VISION_START, "<|vision_start|>"),
    (TOK_IMAGE_PAD, "<|image_pad|>"),
    (TOK_VISION_END, "<|vision_end|>"),
    (TOK_EOS, "<|endoftext|>"),
];

pub const DEEP_SPECIALS: &[(u32, &str)] = &[
    (256, "<|im_start|>"),
    (257, "<|im_end|>"),
    (258, "<think>"),
    (259, "</think>"),
    (260, "<tool_call>"),
    (261, "</tool_call>"),
    (262, "<|endoftext|>"),
];

pub const LIFECYCLE_SPECIALS: &[(u32, &str)] = &[
    (256, "<|im_start|>"),
    (257, "<|im_end|>"),
    (258, "<think>"),
    (259, "</think>"),
    (260, "<tool_call>"),
    (261, "</tool_call>"),
    (262, "<|vision_start|>"),
    (263, "<|vision_end|>"),
    (264, "<|image_pad|>"),
    (265, "<|endoftext|>"),
];

pub const MULTIMODAL_CHAT_TEMPLATE: &str = r#"{%- set effort = reasoning_effort | default('high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
{{- '\nTools:' -}}
{%- for t in tools -%}
{{- ' ' + t.function.name -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- set role = 'system' if message.role == 'developer' else message.role -%}
    {{- '<|im_start|>' + role + '\n' -}}
    {%- if message.reasoning_content -%}
        {{- '<think>' + message.reasoning_content + '</think>' -}}
    {%- endif -%}
    {%- if message.content is iterable and message.content is not string -%}
        {%- for part in message.content -%}
            {%- if part.type == 'image' -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif part.type == 'text' -%}
                {{- part.text -}}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {{- message.content | default('') -}}
    {%- endif -%}
    {%- if message.tool_calls -%}
        {%- for tc in message.tool_calls -%}
            {{- '<tool_call><function=' + tc.function.name + '>' -}}
            {%- for k, v in tc.function.arguments | items -%}
                {{- '<parameter=' + k + '>' + (v | string) + '</parameter>' -}}
            {%- endfor -%}
            {{- '</function></tool_call>' -}}
        {%- endfor -%}
    {%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- generation -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
    {%- endgeneration -%}
{%- endif -%}"#;

/// Official GPT-2 / Qwen ByteLevel byte-to-unicode mapping so synthetic BPE tokenizers encode
/// arbitrary UTF-8 losslessly without `[UNK]`.
pub fn gpt2_byte_to_unicode() -> HashMap<u8, char> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0_u32;
    for b in 0_u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter()
        .zip(cs)
        .map(|(b, c)| (b, char::from_u32(c).expect("valid unicode scalar")))
        .collect()
}

/// Builds a synthetic ByteLevel BPE `tokenizer.json` with optional added special tokens, extra
/// whole-word vocab entries, and extra byte-pair merges.
pub fn build_bytelevel_bpe_json(
    specials: &[(u32, &str)],
    extra_words: &[(&str, u32)],
    extra_merges: &[(&[u8], &[u8])],
) -> Vec<u8> {
    let b2u = gpt2_byte_to_unicode();
    let bytes_to_bpe = |bs: &[u8]| -> String { bs.iter().map(|b| b2u[b]).collect() };

    let mut vocab = serde_json::Map::new();
    for b in 0_u8..=255 {
        vocab.insert(b2u[&b].to_string(), json!(u32::from(b)));
    }
    let mut next_id = 256_u32;
    for &(word, id) in extra_words {
        vocab.insert(bytes_to_bpe(word.as_bytes()), json!(id));
        next_id = next_id.max(id + 1);
    }

    let mut added_tokens = Vec::with_capacity(specials.len());
    for &(id, tok) in specials {
        vocab.insert(tok.to_owned(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
        next_id = next_id.max(id + 1);
    }

    let mut merges = Vec::with_capacity(extra_merges.len());
    for &(left, right) in extra_merges {
        let l = bytes_to_bpe(left);
        let r = bytes_to_bpe(right);
        let combined = format!("{l}{r}");
        if !vocab.contains_key(&combined) {
            vocab.insert(combined, json!(next_id));
            next_id += 1;
        }
        merges.push(json!([l, r]));
    }

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": merges
        }
    });
    serde_json::to_vec(&tok_json).expect("serialize bpe json")
}

pub fn build_tokenizer_from_bytes(bytes: &[u8], template: &str) -> Qwen4Tokenizer {
    let hf = tokenizers::Tokenizer::from_bytes(bytes).expect("parse hf tokenizer");
    Qwen4Tokenizer::from_parts(hf, template).expect("build Qwen4Tokenizer")
}

pub fn build_std_tokenizer(template: &str) -> Qwen4Tokenizer {
    let bytes = build_bytelevel_bpe_json(STD_SPECIALS, &[], &[]);
    build_tokenizer_from_bytes(&bytes, template)
}

/// Writes `tok_bytes` to a temporary `tokenizer.json` and constructs both a `Qwen4Tokenizer`
/// (with default template) and a `GuidanceFactory`.
pub fn build_guidance_env(
    tok_bytes: &[u8],
    eos: Option<u32>,
) -> (tempfile::TempDir, Qwen4Tokenizer, GuidanceFactory) {
    let dir = tempfile::tempdir().expect("tempdir guidance");
    let tok_path = dir.path().join("tokenizer.json");
    std::fs::write(&tok_path, tok_bytes).expect("write tokenizer.json");
    let tok = Qwen4Tokenizer::from_files(&tok_path, None).expect("load tokenizer");
    let factory =
        GuidanceFactory::from_tokenizer_file(&tok_path, eos).expect("build GuidanceFactory");
    (dir, tok, factory)
}

pub fn mask_allows(mask_words: &[u32], tid: u32) -> bool {
    let word = (tid as usize) >> 5;
    let bit = tid & 31;
    mask_words.get(word).is_some_and(|&w| ((w >> bit) & 1) != 0)
}

pub fn img_spec(
    num_tokens: usize,
    grid_h: u32,
    grid_w: u32,
    digest_byte: u8,
) -> ImagePlaceholderSpec {
    ImagePlaceholderSpec {
        num_tokens,
        grid_t: 1,
        grid_h,
        grid_w,
        digest: [digest_byte; 32],
    }
}

pub fn stream_decode_1tok(tok: &Qwen4Tokenizer, ids: &[u32], forbid_mid_fffd: bool) -> String {
    let mut dec = IncrementalDecoder::new(tok.clone());
    let mut out = String::new();
    for &id in ids {
        let delta = dec.push(id).expect("push");
        if forbid_mid_fffd {
            assert!(
                !delta.contains('\u{FFFD}'),
                "spurious mid-stream U+FFFD emitted: {delta:?}"
            );
        }
        out.push_str(&delta);
    }
    out.push_str(&dec.finish().expect("finish"));
    out
}

pub fn stream_decode_bursts(tok: &Qwen4Tokenizer, ids: &[u32], burst: usize) -> String {
    let mut dec = IncrementalDecoder::new(tok.clone());
    let mut out = String::new();
    for chunk in ids.chunks(burst.max(1)) {
        let delta = dec.push_batch(chunk).expect("push_batch");
        assert!(
            !delta.contains('\u{FFFD}'),
            "spurious U+FFFD in burst={burst}: {delta:?}"
        );
        out.push_str(&delta);
    }
    out.push_str(&dec.finish().expect("finish"));
    out
}

pub fn drain_parser_chunks(
    parser: &mut StreamEventParser,
    input: &str,
    chunk_chars: usize,
) -> (String, String, Vec<ToolCall>, Option<String>) {
    let mut thinking = String::new();
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut stop = None;

    let chars: Vec<char> = input.chars().collect();
    for group in chars.chunks(chunk_chars.max(1)) {
        let s: String = group.iter().collect();
        let step = parser.push(&s);
        for d in step.deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => text.push_str(&t),
                StreamDelta::ToolCall(tc) => calls.push(tc),
            }
        }
        if step.hit_stop_sequence {
            stop = step.matched_stop_sequence;
            break;
        }
    }
    let fin = parser.finish();
    for d in fin.deltas {
        match d {
            StreamDelta::Thinking(t) => thinking.push_str(&t),
            StreamDelta::Text(t) => text.push_str(&t),
            StreamDelta::ToolCall(tc) => calls.push(tc),
        }
    }
    if stop.is_none() {
        stop = parser.matched_stop_sequence().map(str::to_owned);
    }
    (thinking, text, calls, stop)
}
