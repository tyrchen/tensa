//! Direct GGUF embedded BPE tokenizer synthesis (`clade:RFC-176`, `clade:DES-604`).
//!
//! Builds a HuggingFace [`tokenizers::Tokenizer`] directly from a [`GgufRepo`]'s
//! `tokenizer.ggml.{model, pre, tokens, merges, token_type, bos_token_id, eos_token_id,
//! unknown_token_id}` metadata so GGUF checkpoints run end-to-end with zero external
//! `tokenizer.json` file dependency.
#![forbid(unsafe_code)]

use std::collections::HashSet;

use tensa_qwen4_backend::{GgufRepo, GgufValue};
use tokenizers::{
    AddedToken, DecoderWrapper, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer,
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{BPE, Merges, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel as ByteLevelPreTokenizer,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

use crate::tokenizer::error::{Result, TokenizerError};

/// Official Qwen2 / Qwen3 / Qwen4 regex pre-tokenization pattern.
const QWEN2_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GGUF `LLAMA_TOKEN_TYPE_CONTROL` (`3`): special control token (e.g. `<|im_start|>`,
/// `<|im_end|>`).
const GGUF_TOKEN_TYPE_CONTROL: u32 = 3;
/// GGUF `LLAMA_TOKEN_TYPE_USER_DEFINED` (`4`): added non-special token (e.g. `<tool_call>`).
const GGUF_TOKEN_TYPE_USER_DEFINED: u32 = 4;

/// Synthesizes a [`tokenizers::Tokenizer`] directly from a [`GgufRepo`]'s embedded
/// `tokenizer.ggml.*` header metadata.
///
/// Supports `gpt2`, `qwen2`, and `bpe` byte-level BPE models. Control tokens (`token_type == 3`)
/// plus `bos_token_id` / `eos_token_id` are registered as special [`AddedToken`]s while preserving
/// their exact GGUF vocabulary indices.
///
/// # Errors
///
/// Returns [`TokenizerError::Tokenizer`] if required metadata is missing, uses an unsupported
/// tokenizer model type, or contains malformed vocabulary/merge entries.
pub fn tokenizer_from_gguf(repo: &GgufRepo) -> Result<Tokenizer> {
    let model_kind = repo.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
    if !matches!(model_kind, "gpt2" | "qwen2" | "bpe") {
        return Err(TokenizerError::Tokenizer(format!(
            "unsupported GGUF tokenizer.ggml.model `{model_kind}` (expected `gpt2`, `qwen2`, or \
             `bpe`)"
        )));
    }

    let raw_tokens = repo
        .metadata()
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_array)
        .ok_or_else(|| {
            TokenizerError::Tokenizer(
                "GGUF checkpoint is missing `tokenizer.ggml.tokens` string array".to_owned(),
            )
        })?;
    if raw_tokens.is_empty() {
        return Err(TokenizerError::Tokenizer(
            "GGUF `tokenizer.ggml.tokens` array is empty".to_owned(),
        ));
    }

    let mut tokens: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut vocab = Vocab::with_capacity(raw_tokens.len());
    for (idx, val) in raw_tokens.iter().enumerate() {
        let Some(tok_str) = val.as_str() else {
            return Err(TokenizerError::Tokenizer(format!(
                "GGUF `tokenizer.ggml.tokens[{idx}]` is not a UTF-8 string"
            )));
        };
        let id = u32::try_from(idx).map_err(|_| {
            TokenizerError::Tokenizer(format!(
                "GGUF vocabulary size {} exceeds u32::MAX",
                raw_tokens.len()
            ))
        })?;
        tokens.push(tok_str.to_owned());
        vocab.entry(tok_str.to_owned()).or_insert(id);
    }

    let merges = parse_gguf_merges(repo)?;

    let mut builder = BPE::builder().vocab_and_merges(vocab, merges);
    if let Some(unk_id) = repo.get_u32("tokenizer.ggml.unknown_token_id")
        && let Some(unk_tok) = tokens.get(unk_id as usize)
    {
        builder = builder.unk_token(unk_tok.clone());
    }
    let bpe = builder
        .build()
        .map_err(|e| TokenizerError::Tokenizer(format!("failed to build GGUF BPE model: {e}")))?;

    let mut tokenizer = Tokenizer::new(bpe);

    let pre_kind = repo.get_str("tokenizer.ggml.pre");
    let use_qwen_split = matches!(pre_kind, Some("qwen2" | "qwen3" | "qwen4" | "qwen4exp"))
        || model_kind == "qwen2"
        || (pre_kind.is_none()
            && matches!(
                repo.architecture(),
                Some("qwen2" | "qwen3" | "qwen4" | "qwen4exp")
            ));

    if use_qwen_split {
        let split = Split::new(
            SplitPattern::Regex(QWEN2_SPLIT_PATTERN.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| {
            TokenizerError::Tokenizer(format!("failed to build Qwen2 split pre-tokenizer: {e}"))
        })?;
        let pre = Sequence::new(vec![
            PreTokenizerWrapper::Split(split),
            PreTokenizerWrapper::ByteLevel(ByteLevelPreTokenizer::new(false, false, false)),
        ]);
        tokenizer.with_pre_tokenizer(Some(pre));
        tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevelDecoder::new(
            false, false, false,
        ))));
    } else {
        tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::ByteLevel(
            ByteLevelPreTokenizer::new(false, true, true),
        )));
        tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevelDecoder::new(
            false, true, true,
        ))));
    }

    let (specials, user_defined) = collect_gguf_added_tokens(repo, &tokens)?;
    if !specials.is_empty() {
        tokenizer.add_special_tokens(specials).map_err(|e| {
            TokenizerError::Tokenizer(format!("failed to register GGUF special tokens: {e}"))
        })?;
    }
    if !user_defined.is_empty() {
        tokenizer.add_tokens(user_defined).map_err(|e| {
            TokenizerError::Tokenizer(format!("failed to register GGUF user tokens: {e}"))
        })?;
    }

    Ok(tokenizer)
}

fn parse_gguf_merges(repo: &GgufRepo) -> Result<Merges> {
    let Some(raw_merges) = repo.metadata().get("tokenizer.ggml.merges") else {
        return Ok(Vec::new());
    };
    let Some(items) = raw_merges.as_array() else {
        return Err(TokenizerError::Tokenizer(
            "GGUF `tokenizer.ggml.merges` is not an array".to_owned(),
        ));
    };
    let mut merges: Merges = Vec::with_capacity(items.len());
    for (idx, val) in items.iter().enumerate() {
        let Some(entry) = val.as_str() else {
            return Err(TokenizerError::Tokenizer(format!(
                "GGUF `tokenizer.ggml.merges[{idx}]` is not a UTF-8 string"
            )));
        };
        let Some((left, right)) = entry.split_once(' ') else {
            return Err(TokenizerError::Tokenizer(format!(
                "malformed GGUF merge entry at index {idx}: missing space delimiter"
            )));
        };
        if left.is_empty() || right.is_empty() || right.contains(' ') {
            return Err(TokenizerError::Tokenizer(format!(
                "malformed GGUF merge entry at index {idx}: expected two non-empty tokens"
            )));
        }
        merges.push((left.to_owned(), right.to_owned()));
    }
    Ok(merges)
}

fn collect_gguf_added_tokens(
    repo: &GgufRepo,
    tokens: &[String],
) -> Result<(Vec<AddedToken>, Vec<AddedToken>)> {
    let mut specials = Vec::new();
    let mut user_defined = Vec::new();
    let mut seen_special = HashSet::new();
    let mut seen_user = HashSet::new();

    if let Some(raw_types) = repo.metadata().get("tokenizer.ggml.token_type") {
        let Some(type_arr) = raw_types.as_array() else {
            return Err(TokenizerError::Tokenizer(
                "GGUF `tokenizer.ggml.token_type` is not an array".to_owned(),
            ));
        };
        if type_arr.len() != tokens.len() {
            return Err(TokenizerError::Tokenizer(format!(
                "GGUF `tokenizer.ggml.token_type` length {} != `tokenizer.ggml.tokens` length {}",
                type_arr.len(),
                tokens.len()
            )));
        }
        for (idx, val) in type_arr.iter().enumerate() {
            let Some(ty) = val.as_u32() else {
                return Err(TokenizerError::Tokenizer(format!(
                    "GGUF `tokenizer.ggml.token_type[{idx}]` is not a non-negative integer"
                )));
            };
            let Some(tok) = tokens.get(idx) else {
                continue;
            };
            if tok.is_empty() {
                continue;
            }
            if ty == GGUF_TOKEN_TYPE_CONTROL {
                if seen_special.insert(tok.clone()) {
                    specials.push(AddedToken::from(tok.clone(), true).normalized(false));
                }
            } else if ty == GGUF_TOKEN_TYPE_USER_DEFINED && seen_user.insert(tok.clone()) {
                user_defined.push(AddedToken::from(tok.clone(), false).normalized(false));
            }
        }
    }

    // Ensure explicit BOS/EOS token IDs are always registered as special tokens even when
    // `tokenizer.ggml.token_type` is omitted.
    for key in ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"] {
        if let Some(id) = repo.get_u32(key)
            && let Some(tok) = tokens.get(id as usize)
            && !tok.is_empty()
            && seen_special.insert(tok.clone())
        {
            specials.push(AddedToken::from(tok.clone(), true).normalized(false));
        }
    }

    Ok((specials, user_defined))
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
mod tests {
    use std::{io::Write as _, path::Path};

    use tensa_qwen4_backend::GgufRepo;

    use super::*;
    use crate::tokenizer::Qwen4Tokenizer;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[allow(clippy::too_many_arguments)]
    fn write_tokenizer_gguf(
        path: &Path,
        arch: &str,
        model: &str,
        tokens: &[&str],
        merges: &[&str],
        token_types: Option<&[u32]>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
        chat_template: Option<&str>,
    ) {
        let mut kv_count = 4_u64;
        if token_types.is_some() {
            kv_count += 1;
        }
        if bos_id.is_some() {
            kv_count += 1;
        }
        if eos_id.is_some() {
            kv_count += 1;
        }
        if chat_template.is_some() {
            kv_count += 1;
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes()); // 0 tensors
        buf.extend_from_slice(&kv_count.to_le_bytes());

        // general.architecture
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut buf, arch);

        // tokenizer.ggml.model
        push_str(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut buf, model);

        // tokenizer.ggml.tokens (array of string: type 9, elem 8)
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9_u32.to_le_bytes());
        buf.extend_from_slice(&8_u32.to_le_bytes());
        buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in tokens {
            push_str(&mut buf, t);
        }

        // tokenizer.ggml.merges (array of string: type 9, elem 8)
        push_str(&mut buf, "tokenizer.ggml.merges");
        buf.extend_from_slice(&9_u32.to_le_bytes());
        buf.extend_from_slice(&8_u32.to_le_bytes());
        buf.extend_from_slice(&(merges.len() as u64).to_le_bytes());
        for m in merges {
            push_str(&mut buf, m);
        }

        if let Some(types) = token_types {
            push_str(&mut buf, "tokenizer.ggml.token_type");
            buf.extend_from_slice(&9_u32.to_le_bytes());
            buf.extend_from_slice(&5_u32.to_le_bytes()); // I32 (matches llama.cpp)
            buf.extend_from_slice(&(types.len() as u64).to_le_bytes());
            for &ty in types {
                buf.extend_from_slice(&(ty as i32).to_le_bytes());
            }
        }
        if let Some(bos) = bos_id {
            push_str(&mut buf, "tokenizer.ggml.bos_token_id");
            buf.extend_from_slice(&4_u32.to_le_bytes());
            buf.extend_from_slice(&bos.to_le_bytes());
        }
        if let Some(eos) = eos_id {
            push_str(&mut buf, "tokenizer.ggml.eos_token_id");
            buf.extend_from_slice(&4_u32.to_le_bytes());
            buf.extend_from_slice(&eos.to_le_bytes());
        }
        if let Some(tmpl) = chat_template {
            push_str(&mut buf, "tokenizer.chat_template");
            buf.extend_from_slice(&8_u32.to_le_bytes());
            push_str(&mut buf, tmpl);
        }

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let mut f = std::fs::File::create(path).expect("create synthetic tokenizer gguf");
        f.write_all(&buf).expect("write gguf");
    }

    fn build_gpt2_byte_vocab() -> Vec<String> {
        let mut bs: Vec<u32> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(u32::from(b));
        }
        for b in 0xA1_u8..=0xAC_u8 {
            bs.push(u32::from(b));
        }
        for b in 0xAE_u8..=0xFF_u8 {
            bs.push(u32::from(b));
        }
        let mut cs = bs.clone();
        let mut n = 0_u32;
        for b in 0_u32..256 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut map = vec![String::new(); 256];
        for (b, c) in bs.into_iter().zip(cs) {
            let ch = char::from_u32(c).expect("valid unicode scalar");
            map[b as usize] = ch.to_string();
        }
        map
    }

    #[test]
    fn test_should_roundtrip_bpe_and_handle_special_tokens_from_synthetic_gguf() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf_path = dir.path().join("qwen4-test.gguf");

        let merges = [
            "h e",
            "he l",
            "hel l",
            "hell o",
            "\u{0120} w",
            "\u{0120}w o",
            "\u{0120}wo r",
            "\u{0120}wor l",
            "\u{0120}worl d",
        ];
        let mut full_vocab = build_gpt2_byte_vocab();
        for tok in [
            "he",
            "hel",
            "hell",
            "hello",
            "\u{0120}w",
            "\u{0120}wo",
            "\u{0120}wor",
            "\u{0120}worl",
            "\u{0120}world",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
        ] {
            full_vocab.push(tok.to_owned());
        }
        let mut full_types = vec![1_u32; full_vocab.len()];
        let eos_id = (full_vocab.len() - 3) as u32;
        let im_start_id = (full_vocab.len() - 2) as u32;
        let im_end_id = (full_vocab.len() - 1) as u32;
        full_types[eos_id as usize] = GGUF_TOKEN_TYPE_CONTROL;
        full_types[im_start_id as usize] = GGUF_TOKEN_TYPE_CONTROL;
        full_types[im_end_id as usize] = GGUF_TOKEN_TYPE_CONTROL;

        let full_ref: Vec<&str> = full_vocab.iter().map(String::as_str).collect();
        write_tokenizer_gguf(
            &gguf_path,
            "qwen4exp",
            "gpt2",
            &full_ref,
            &merges,
            Some(&full_types),
            None,
            Some(eos_id),
            None,
        );

        let repo = GgufRepo::open_file(&gguf_path).expect("open synthetic gguf");
        let hf_tok = tokenizer_from_gguf(&repo).expect("synthesize tokenizer from gguf");

        // Exact special token IDs preserved
        assert_eq!(hf_tok.token_to_id("<|im_start|>"), Some(im_start_id));
        assert_eq!(hf_tok.token_to_id("<|im_end|>"), Some(im_end_id));
        assert_eq!(hf_tok.token_to_id("<|endoftext|>"), Some(eos_id));

        // BPE merges applied: "hello world" -> exactly 2 merged tokens ["hello", "Ġworld"]
        let enc = hf_tok.encode("hello world", false).expect("encode");
        assert_eq!(enc.get_ids().len(), 2);
        assert_eq!(
            hf_tok.decode(enc.get_ids(), false).expect("decode"),
            "hello world"
        );

        // Special token recognition + skip_special_tokens roundtrip
        let with_ctrl = hf_tok
            .encode("<|im_start|>hello world<|im_end|>", false)
            .expect("encode with ctrl");
        assert_eq!(with_ctrl.get_ids().first(), Some(&im_start_id));
        assert_eq!(with_ctrl.get_ids().last(), Some(&im_end_id));
        assert_eq!(with_ctrl.get_ids().len(), 4);
        assert_eq!(
            hf_tok
                .decode(with_ctrl.get_ids(), true)
                .expect("decode skip special"),
            "hello world"
        );
        assert_eq!(
            hf_tok
                .decode(with_ctrl.get_ids(), false)
                .expect("decode keep special"),
            "<|im_start|>hello world<|im_end|>"
        );

        // Qwen4Tokenizer::from_dir auto-fallback on BOTH directory and direct `.gguf` file
        let qtok_dir = Qwen4Tokenizer::from_dir(dir.path()).expect("from_dir gguf fallback");
        assert_eq!(qtok_dir.token_id("<|im_start|>"), Some(im_start_id));
        let ids_dir = qtok_dir
            .encode("<|im_start|>hello world<|im_end|>")
            .expect("qtok encode");
        assert_eq!(ids_dir, with_ctrl.get_ids());

        let qtok_file = Qwen4Tokenizer::from_dir(&gguf_path).expect("from_dir direct gguf file");
        assert_eq!(qtok_file.vocab_size(), full_vocab.len());

        // When tokenizer.json IS present in the same directory, `from_dir` must prefer it.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "json_preferred": 1},
                "unk_token": "<unk>"
            }
        });
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_vec(&tok_json).expect("json"),
        )
        .expect("write tokenizer.json");
        let qtok_pref = Qwen4Tokenizer::from_dir(dir.path()).expect("prefer tokenizer.json");
        assert_eq!(qtok_pref.vocab_size(), 2);
        assert_eq!(qtok_pref.token_id("json_preferred"), Some(1));
    }

    #[test]
    fn test_should_reject_malformed_merges_and_unsupported_gguf_tokenizer_model() {
        let dir = tempfile::tempdir().expect("tempdir");

        // Unsupported model kind ("llama" SPM)
        let bad_model = dir.path().join("spm.gguf");
        write_tokenizer_gguf(
            &bad_model,
            "llama",
            "llama",
            &["<unk>", "a"],
            &[],
            None,
            None,
            None,
            None,
        );
        let repo = GgufRepo::open_file(&bad_model).expect("open");
        assert!(tokenizer_from_gguf(&repo).is_err());

        // Malformed merge missing space delimiter
        let bad_merge = dir.path().join("bad_merge.gguf");
        write_tokenizer_gguf(
            &bad_merge,
            "qwen4exp",
            "gpt2",
            &["a", "b", "ab"],
            &["ab_no_space"],
            None,
            None,
            None,
            None,
        );
        let repo = GgufRepo::open_file(&bad_merge).expect("open");
        assert!(tokenizer_from_gguf(&repo).is_err());
    }
}
