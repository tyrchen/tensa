//! HuggingFace `tokenizer.json` and `vocab.json` + `merges.txt` + `tokenizer_config.json`
//! ByteLevel BPE tokenizer loading for `Qwen3-ASR` (`AuT`) training.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

use serde::Deserialize;
use tokenizers::{
    AddedToken, DecoderWrapper, NormalizerWrapper, PreTokenizerWrapper, SplitDelimiterBehavior,
    Tokenizer,
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{BPE, Merges, Vocab},
    normalizers::unicode::NFC,
    pre_tokenizers::{
        byte_level::ByteLevel as ByteLevelPreTokenizer,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

use crate::error::{LmTrainError, Result};

/// Official Qwen2 / Qwen3 regex pre-tokenization pattern.
const QWEN_BPE_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Canonical Qwen3-ASR special & control token IDs registered as fallback when `vocab.json` +
/// `merges.txt` are loaded without a complete `added_tokens_decoder` entry.
const CANONICAL_QWEN3_ASR_ADDED_TOKENS: &[(u32, &str, bool)] = &[
    (151_643, "<|endoftext|>", true),
    (151_644, "<|im_start|>", true),
    (151_645, "<|im_end|>", true),
    (151_669, "<|audio_start|>", true),
    (151_670, "<|audio_end|>", true),
    (151_676, "<|audio_pad|>", true),
    (151_704, "<asr_text>", false),
];

#[derive(Debug, Deserialize)]
struct AddedTokenEntryJson {
    content: String,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Default, Deserialize)]
struct TokenizerConfigJson {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntryJson>,
}

/// Loads a HuggingFace [`Tokenizer`] from `model_dir`:
/// 1. Uses `tokenizer.json` when present (failing fast on parse errors).
/// 2. Otherwise constructs a ByteLevel BPE [`Tokenizer`] directly from `vocab.json` + `merges.txt`
///    and optional `tokenizer_config.json` (`added_tokens_decoder`) / `added_tokens.json` (matching
///    real HF `Qwen/Qwen3-ASR-0.6B` and `1.7B` repos), failing fast on any malformed file.
/// 3. Returns `Ok(None)` only when neither `tokenizer.json` nor `vocab.json`/`merges.txt` exists
///    (emitting a loud warning if `config.json` looks like a full-vocab model).
///
/// # Errors
/// Returns [`LmTrainError::Config`] if tokenizer files exist in `model_dir` but fail to parse or
/// assemble cleanly.
#[allow(clippy::disallowed_methods)]
pub fn load_asr_tokenizer_from_dir(model_dir: &Path) -> Result<Option<Tokenizer>> {
    let tok_json = model_dir.join("tokenizer.json");
    if tok_json.is_file() {
        let tok = Tokenizer::from_file(&tok_json).map_err(|e| {
            LmTrainError::Config(format!("failed to load `{}`: {e}", tok_json.display()))
        })?;
        return Ok(Some(tok));
    }

    let vocab_path = model_dir.join("vocab.json");
    let merges_path = model_dir.join("merges.txt");
    match (vocab_path.is_file(), merges_path.is_file()) {
        (true, true) => {
            let tok = build_qwen_bpe_tokenizer_from_files(model_dir, &vocab_path, &merges_path)?;
            Ok(Some(tok))
        }
        (true, false) | (false, true) => Err(LmTrainError::Config(format!(
            "incomplete BPE tokenizer in `{}`: found vocab.json={} merges.txt={} (both are \
             required)",
            model_dir.display(),
            vocab_path.is_file(),
            merges_path.is_file()
        ))),
        (false, false) => {
            warn_if_real_model_missing_tokenizer(model_dir);
            Ok(None)
        }
    }
}

#[allow(clippy::disallowed_methods)]
fn warn_if_real_model_missing_tokenizer(model_dir: &Path) {
    let cfg_path = model_dir.join("config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        let vocab_sz = val
            .pointer("/thinker_config/text_config/vocab_size")
            .or_else(|| val.pointer("/text_config/vocab_size"))
            .or_else(|| val.get("vocab_size"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        if vocab_sz >= 50_000 {
            tracing::warn!(
                model_dir = %model_dir.display(),
                vocab_size = vocab_sz,
                "ASR model directory has no tokenizer.json or vocab.json+merges.txt; falling back \
                 to UTF-8 byte token IDs"
            );
        }
    }
}

#[allow(clippy::disallowed_methods)]
fn build_qwen_bpe_tokenizer_from_files(
    model_dir: &Path,
    vocab_path: &Path,
    merges_path: &Path,
) -> Result<Tokenizer> {
    let vocab_raw = std::fs::read_to_string(vocab_path).map_err(|e| {
        LmTrainError::Config(format!("failed to read `{}`: {e}", vocab_path.display()))
    })?;
    let mut vocab: Vocab = serde_json::from_str(&vocab_raw).map_err(|e| {
        LmTrainError::Config(format!("invalid JSON in `{}`: {e}", vocab_path.display()))
    })?;
    if vocab.is_empty() {
        return Err(LmTrainError::Config(format!(
            "`{}` contains an empty vocabulary",
            vocab_path.display()
        )));
    }

    let merges_raw = std::fs::read_to_string(merges_path).map_err(|e| {
        LmTrainError::Config(format!("failed to read `{}`: {e}", merges_path.display()))
    })?;
    let merges = parse_merges_txt(&merges_raw, merges_path)?;

    let added_entries = collect_added_tokens(model_dir, &vocab)?;

    // Insert every added/special token into `vocab` at its exact numeric ID BEFORE constructing
    // `BPE` so `tokenizers::AddedVocabulary` preserves sparse HF IDs (e.g. 151644..151704).
    for (&id, entry) in &added_entries {
        if let Some(&existing) = vocab.get(&entry.content) {
            if existing != id {
                return Err(LmTrainError::Config(format!(
                    "token `{}` has conflicting IDs: vocab.json={existing} vs \
                     added_tokens_decoder={id}",
                    entry.content
                )));
            }
        } else {
            vocab.insert(entry.content.clone(), id);
        }
    }

    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(false)
        .build()
        .map_err(|e| {
            LmTrainError::Config(format!(
                "failed to build BPE model from `{}` + `{}`: {e}",
                vocab_path.display(),
                merges_path.display()
            ))
        })?;

    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::NFC(NFC)))
        .map_err(|e| LmTrainError::Config(format!("failed to attach NFC normalizer: {e}")))?;
    let split = Split::new(
        SplitPattern::Regex(QWEN_BPE_SPLIT_PATTERN.to_owned()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| LmTrainError::Config(format!("failed to build Qwen BPE split regex: {e}")))?;
    let pre = Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(ByteLevelPreTokenizer::new(false, false, false)),
    ]);
    tokenizer.with_pre_tokenizer(Some(pre));
    tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevelDecoder::new(
        false, false, false,
    ))));

    let mut specials = Vec::new();
    let mut normals = Vec::new();
    for entry in added_entries.values() {
        let tok = AddedToken::from(entry.content.clone(), entry.special)
            .single_word(entry.single_word)
            .lstrip(entry.lstrip)
            .rstrip(entry.rstrip)
            .normalized(entry.normalized);
        if entry.special {
            specials.push(tok);
        } else {
            normals.push(tok);
        }
    }
    if !specials.is_empty() {
        tokenizer.add_special_tokens(specials).map_err(|e| {
            LmTrainError::Config(format!("failed to register BPE special tokens: {e}"))
        })?;
    }
    if !normals.is_empty() {
        tokenizer.add_tokens(normals).map_err(|e| {
            LmTrainError::Config(format!("failed to register BPE added tokens: {e}"))
        })?;
    }

    // Sanity check: every registered added token MUST resolve to its exact numeric ID.
    for (&expected_id, entry) in &added_entries {
        let actual = tokenizer.token_to_id(&entry.content);
        if actual != Some(expected_id) {
            return Err(LmTrainError::Config(format!(
                "BPE added token `{}` resolved to {actual:?}, expected Some({expected_id})",
                entry.content
            )));
        }
    }

    Ok(tokenizer)
}

fn parse_merges_txt(raw: &str, path: &Path) -> Result<Merges> {
    let mut merges = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() || trimmed.starts_with("#version:") {
            continue;
        }
        let Some((left, right)) = trimmed.split_once(' ') else {
            return Err(LmTrainError::Config(format!(
                "malformed BPE merge at `{}` line {}: missing space separator",
                path.display(),
                idx + 1
            )));
        };
        if left.is_empty() || right.is_empty() || right.contains(' ') {
            return Err(LmTrainError::Config(format!(
                "malformed BPE merge at `{}` line {}: expected exactly 2 tokens",
                path.display(),
                idx + 1
            )));
        }
        merges.push((left.to_owned(), right.to_owned()));
    }
    Ok(merges)
}

#[allow(clippy::disallowed_methods)]
fn collect_added_tokens(
    model_dir: &Path,
    base_vocab: &Vocab,
) -> Result<BTreeMap<u32, AddedTokenEntryJson>> {
    let mut added: BTreeMap<u32, AddedTokenEntryJson> = BTreeMap::new();

    let tok_cfg_path = model_dir.join("tokenizer_config.json");
    if tok_cfg_path.is_file() {
        let raw = std::fs::read_to_string(&tok_cfg_path).map_err(|e| {
            LmTrainError::Config(format!("failed to read `{}`: {e}", tok_cfg_path.display()))
        })?;
        let parsed: TokenizerConfigJson = serde_json::from_str(&raw).map_err(|e| {
            LmTrainError::Config(format!("invalid JSON in `{}`: {e}", tok_cfg_path.display()))
        })?;
        for (id_str, entry) in parsed.added_tokens_decoder {
            let id = id_str.parse::<u32>().map_err(|e| {
                LmTrainError::Config(format!(
                    "non-numeric added_tokens_decoder key `{id_str}` in `{}`: {e}",
                    tok_cfg_path.display()
                ))
            })?;
            if !entry.content.is_empty() {
                added.insert(id, entry);
            }
        }
    }

    let added_json_path = model_dir.join("added_tokens.json");
    if added_json_path.is_file() {
        let raw = std::fs::read_to_string(&added_json_path).map_err(|e| {
            LmTrainError::Config(format!(
                "failed to read `{}`: {e}",
                added_json_path.display()
            ))
        })?;
        let parsed: HashMap<String, u32> = serde_json::from_str(&raw).map_err(|e| {
            LmTrainError::Config(format!(
                "invalid JSON in `{}`: {e}",
                added_json_path.display()
            ))
        })?;
        for (content, id) in parsed {
            if !content.is_empty() {
                added.entry(id).or_insert(AddedTokenEntryJson {
                    special: content.starts_with("<|") && content.ends_with("|>"),
                    content,
                    lstrip: false,
                    normalized: false,
                    rstrip: false,
                    single_word: false,
                });
            }
        }
    }

    // Ensure canonical Qwen3-ASR special tokens are registered when absent from config files and
    // non-colliding with existing vocab IDs.
    let existing_contents: HashMap<String, u32> = added
        .iter()
        .map(|(&id, e)| (e.content.clone(), id))
        .collect();
    let max_base_id = base_vocab.values().copied().max().unwrap_or(0);
    for &(id, content, special) in CANONICAL_QWEN3_ASR_ADDED_TOKENS {
        if existing_contents.contains_key(content) || added.contains_key(&id) {
            continue;
        }
        let id_unused_in_base = id > max_base_id && !base_vocab.contains_key(content);
        if id_unused_in_base {
            added.insert(
                id,
                AddedTokenEntryJson {
                    content: content.to_owned(),
                    lstrip: false,
                    normalized: false,
                    rstrip: false,
                    single_word: false,
                    special,
                },
            );
        }
    }

    Ok(added)
}
