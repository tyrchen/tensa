//! Load-time output-vocabulary compaction & model load options (`clade:DES-399`).
//!
//! Preserves original token IDs throughout `embed_tokens`, the 12.23 GiB Layer-1 PLE n-gram hash
//! table, Lightning MTP speculative loops, Prompt Lookup, and `llguidance` bitmasks by compacting
//! ONLY the output-head rows (`lm_head` + 3-bit `draft_lm_head`) and remapping winning compact
//! indices back to original token IDs directly on GPU inside `gpu_argmax_bf16_native` /
//! `gpu_sample_top_p_native`.

use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
};

use serde_json::Value;
use tensa_qwen4_backend::Backend;

use crate::{
    core::{
        AnePrefillPolicy, DEFAULT_PAGED_KV_THRESHOLD, DenseBits, LmHeadBits, PagedKvPolicy,
        PleBits, VisionLoadPolicy, VocabFilter,
    },
    engine::{
        cache::GdnStateDtype,
        dflash2::DFlash2WeightFormat,
        error::{EngineError, Result},
        paged_kv::QsaKvMode,
    },
};

/// Complete load-time optimization and pruning configuration for [`crate::engine::Qwen4Model`]
/// (`clade:DES-399`).
#[derive(Debug, Clone)]
pub struct ModelLoadOptions {
    /// Load-time bit-width policy for 8-bit dense projections (`native` | `6` | `4`).
    pub dense_bits: DenseBits,
    /// Output-head language vocabulary filter (`all` | `zh-en`).
    pub vocab_filter: VocabFilter,
    /// Load-time GPU compression policy for `lm_head` (`native` | `4`).
    pub lm_head_bits: LmHeadBits,
    /// Load-time GPU compression policy for the Layer-1 PLE n-gram table (`native` | `3`).
    pub ple_bits: PleBits,
    /// Whether to pin the Layer-1 PLE table inside the backend residency set (default: `true`).
    pub ple_resident: bool,
    /// Load Layer-1 PLE n-gram rows on demand via direct `pread` instead of loading the 12.23 GiB
    /// table into GPU memory (default: `false`; also honors `TENSA_PLE_DISK=1`).
    pub ple_disk: bool,
    /// Optional explicit path to `tokenizer.json` (used when `vocab_filter != VocabFilter::All`).
    pub tokenizer_path: Option<PathBuf>,
    /// Whether to load the embedded 1-layer Lightning MTP head when present (default: `true`).
    pub include_mtp: bool,
    /// Storage precision for Gated DeltaNet recurrent states (`Fp32` lossless default; `Fp16`
    /// opt-in half-bandwidth mode on CUDA SM80+).
    pub gdn_state_dtype: GdnStateDtype,
    /// Activation policy for 1M-context paged QSA KV (`Auto` enables `PagedQ4Nvme` above
    /// `paged_kv_threshold`, keeping `<= 32K` on lossless contiguous BF16 + continuous batching).
    pub paged_kv_policy: PagedKvPolicy,
    /// Token threshold above which `PagedKvPolicy::Auto` activates paged KV (default: `32,768`).
    pub paged_kv_threshold: u32,
    /// Storage mode used when paged KV is active (default: `PagedQ4Nvme`).
    pub paged_kv_mode: QsaKvMode,
    /// Hot-pool token capacity per QSA layer when paged KV is active (default: `16_384`).
    pub paged_kv_hot_tokens: u32,
    /// Optional NVMe cold-page spill directory for `QsaKvMode::PagedQ4Nvme`.
    pub paged_kv_spill_dir: Option<PathBuf>,
    /// Optional persistent directory for named NVMe KV snapshots (`save` / `load`).
    pub kv_snapshot_dir: Option<PathBuf>,
    /// Optional bounded SLRU GPU Slab Expert Cache budget in MiB (`None` = full-resident default;
    /// also honors `TENSA_EXPERT_CACHE_MIB`).
    pub expert_cache_mib: Option<usize>,
    /// Optional local DFlash2 speculative draft checkpoint directory (also honors
    /// `TENSA_DFLASH2_DIR`).
    pub dflash2_dir: Option<PathBuf>,
    /// Weight format for on-load DFlash2 draft projections (also honors `TENSA_DFLASH2_FORMAT`).
    pub dflash2_format: DFlash2WeightFormat,
    /// Optional PEFT / `tensa train` LoRA adapter directory to hot-mount after loading base
    /// weights (also honors `TENSA_LORA_DIR`, `clade:DES-478` V5-P4).
    pub lora_dir: Option<PathBuf>,
    /// Loading policy for Qwen4's embedded 27-layer ViT (`vision_tower`, `clade:DES-508`).
    /// Defaults to [`VisionLoadPolicy::Lazy`] (0 MiB GPU memory on text-only workloads).
    pub vision_policy: VisionLoadPolicy,
    /// Apple Neural Engine heterogeneous prefill policy (`auto` | `fp16` | `int8` | `off`,
    /// default: `auto`; also honors `TENSA_ANE_PREFILL`).
    pub ane_prefill: AnePrefillPolicy,
    /// Eagerly page in GPU weight residency and resident ANE handles at startup so the first
    /// request avoids cold `IOAccelerator` page-table wiring stalls (default: `true`; opt out via
    /// `TENSA_STARTUP_PAGE_IN=0`).
    pub startup_page_in: bool,
}

impl Default for ModelLoadOptions {
    fn default() -> Self {
        Self {
            dense_bits: DenseBits::Native,
            vocab_filter: VocabFilter::All,
            lm_head_bits: LmHeadBits::Native,
            ple_bits: PleBits::Native,
            ple_resident: true,
            ple_disk: false,
            tokenizer_path: None,
            include_mtp: true,
            gdn_state_dtype: GdnStateDtype::Fp32,
            paged_kv_policy: PagedKvPolicy::Auto,
            paged_kv_threshold: DEFAULT_PAGED_KV_THRESHOLD,
            paged_kv_mode: QsaKvMode::PagedQ4Nvme,
            paged_kv_hot_tokens: 16_384,
            paged_kv_spill_dir: None,
            kv_snapshot_dir: None,
            expert_cache_mib: None,
            dflash2_dir: None,
            dflash2_format: DFlash2WeightFormat::from_env(),
            lora_dir: None,
            vision_policy: VisionLoadPolicy::Lazy,
            ane_prefill: AnePrefillPolicy::Auto,
            startup_page_in: true,
        }
    }
}

/// Bidirectional GPU/CPU mapping between compacted output-head rows (`0..active_vocab`) and
/// original model token IDs (`0..full_vocab`).
#[derive(Debug)]
pub struct VocabProjectionMap<B: Backend> {
    /// GPU table mapping compact row index -> original `token_id` (`[active_vocab]`, `u32`).
    pub compact_to_orig: B::Buffer,
    /// GPU table mapping original `token_id` -> compact row index or `-1` (`[full_vocab]`, `i32`).
    pub orig_to_compact: B::Buffer,
    /// Host copy of `orig_to_compact` for O(1) repetition/presence penalty remapping.
    pub orig_to_compact_host: Vec<i32>,
    /// Number of retained output rows (`<= full_vocab`).
    pub active_vocab: u32,
    /// Original full model vocabulary size (e.g. `248,320`).
    pub full_vocab: u32,
}

impl<B: Backend> VocabProjectionMap<B> {
    /// Builds GPU & host bidirectional maps from a sorted list of kept original token IDs.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if `keep_orig_ids` is empty or GPU allocation fails.
    pub fn from_keep_ids(ctx: &B, keep_orig_ids: &[u32], full_vocab: u32) -> Result<Self> {
        if keep_orig_ids.is_empty() {
            return Err(EngineError::InvalidConfig(
                "vocab filter retained 0 tokens".to_owned(),
            ));
        }
        let mut orig_to_compact_host = vec![-1_i32; full_vocab as usize];
        for (compact_idx, &orig_id) in keep_orig_ids.iter().enumerate() {
            if let Some(slot) = orig_to_compact_host.get_mut(orig_id as usize) {
                *slot = i32::try_from(compact_idx).unwrap_or(-1);
            }
        }
        let compact_to_orig = ctx.buffer_from_slice(keep_orig_ids)?;
        let orig_to_compact = ctx.buffer_from_slice(&orig_to_compact_host)?;
        let active_vocab = u32::try_from(keep_orig_ids.len())
            .map_err(|_| EngineError::InvalidConfig("active_vocab exceeds u32::MAX".to_owned()))?;
        Ok(Self {
            compact_to_orig,
            orig_to_compact,
            orig_to_compact_host,
            active_vocab,
            full_vocab,
        })
    }

    /// Maps an original `token_id` to its compact row index, or `None` if pruned.
    #[must_use]
    pub fn orig_to_compact(&self, orig_id: u32) -> Option<u32> {
        let mapped = *self.orig_to_compact_host.get(orig_id as usize)?;
        u32::try_from(mapped).ok()
    }
}

/// Builds the inverse GPT-2 byte-level BPE `char -> byte` lookup table.
fn build_gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(u32::from(b'!')..=u32::from(b'~'));
    bs.extend(0x00A1_u32..=0x00AC_u32);
    bs.extend(0x00AE_u32..=0x00FF_u32);
    let mut cs = bs.clone();
    let mut n = 0_u32;
    for b in 0_u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let (Ok(byte), Some(ch)) = (u8::try_from(b), char::from_u32(c)) {
            map.insert(ch, byte);
        }
    }
    map
}

#[inline]
fn is_cjk_char(c: char) -> bool {
    let o = u32::from(c);
    (0x4E00..=0x9FFF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0x3000..=0x303F).contains(&o)
        || (0xFF00..=0xFFEF).contains(&o)
        || (0x20000..=0x2FA1F).contains(&o)
}

#[inline]
fn is_allowed_zh_en_token(tok_str: &str, u2b: &HashMap<char, u8>) -> bool {
    let mut raw = Vec::with_capacity(tok_str.len());
    for ch in tok_str.chars() {
        let Some(&b) = u2b.get(&ch) else {
            // Non-GPT2 special glyph (e.g. control / custom token): keep safely.
            return true;
        };
        raw.push(b);
    }
    // Always keep incomplete UTF-8 byte fragments so byte-level fallback remains 100% lossless!
    let Ok(text) = std::str::from_utf8(&raw) else {
        return true;
    };
    if text.is_ascii() {
        return true;
    }
    for c in text.chars() {
        if c.is_ascii() || is_cjk_char(c) {
            continue;
        }
        // Keep universal non-alphabetic characters (punctuation, symbols, math, whitespace,
        // numbers, emoji) and filter out other natural-language scripts (Cyrillic, Arabic,
        // Hebrew, Hangul, Kana, Indic, Thai, Greek, Latin-extended accented letters, etc.).
        if c.is_alphabetic() {
            return false;
        }
    }
    true
}

/// Parses `tokenizer.json` and returns the sorted list of original token IDs to retain under
/// [`VocabFilter::ZhEn`] (English/ASCII/Code + Chinese CJK + Symbols/Emoji + Byte-fallback +
/// all `added_tokens` + `extra_required_ids`).
///
/// # Errors
///
/// Returns [`EngineError`] if `tokenizer_path` cannot be read or parsed as HuggingFace
/// `tokenizer.json`.
#[allow(clippy::disallowed_methods)] // Runs synchronously during one-time model load off Tokio threads.
pub fn build_zh_en_vocab_keep_ids(
    tokenizer_path: &Path,
    full_vocab: u32,
    extra_required_ids: &[u32],
) -> Result<Vec<u32>> {
    let raw = std::fs::read_to_string(tokenizer_path).map_err(|e| {
        EngineError::InvalidConfig(format!(
            "failed to read tokenizer.json at `{}` for --vocab-filter zh-en: {e}",
            tokenizer_path.display()
        ))
    })?;
    let json: Value = serde_json::from_str(&raw).map_err(|e| {
        EngineError::InvalidConfig(format!(
            "failed to parse tokenizer.json at `{}`: {e}",
            tokenizer_path.display()
        ))
    })?;

    let u2b = build_gpt2_unicode_to_byte();
    let mut keep = BTreeSet::new();

    // Always retain EOS / required special IDs.
    for &id in extra_required_ids {
        if id < full_vocab {
            keep.insert(id);
        }
    }

    // Always retain all `added_tokens` (chat delimiters, <think>, tool tags, etc.).
    if let Some(added) = json.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            if let Some(id) = entry.get("id").and_then(Value::as_u64)
                && let Ok(id32) = u32::try_from(id)
                && id32 < full_vocab
            {
                keep.insert(id32);
            }
        }
    }

    // Filter primary BPE vocabulary.
    let vocab_obj = json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .ok_or_else(|| {
            EngineError::InvalidConfig(format!(
                "tokenizer.json at `{}` missing `model.vocab` object",
                tokenizer_path.display()
            ))
        })?;

    for (tok_str, val) in vocab_obj {
        let Some(id) = val.as_u64().and_then(|v| u32::try_from(v).ok()) else {
            continue;
        };
        if id >= full_vocab {
            continue;
        }
        if is_allowed_zh_en_token(tok_str, &u2b) {
            keep.insert(id);
        }
    }

    Ok(keep.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_classify_zh_en_tokens_and_preserve_byte_fallbacks() {
        let u2b = build_gpt2_unicode_to_byte();
        // ASCII / code
        assert!(is_allowed_zh_en_token("fn", &u2b));
        assert!(is_allowed_zh_en_token("ĠHello_World123", &u2b));
        // Raw single high-bit UTF-8 lead byte (byte fallback must be preserved!)
        assert!(is_allowed_zh_en_token("ä", &u2b)); // byte 0xE4 (incomplete UTF-8)
        // Chinese UTF-8 encoded in GPT-2 byte-level BPE ("中" = E4 B8 AD -> ä¸Ń)
        let b2u: HashMap<u8, char> = u2b.iter().map(|(&c, &b)| (b, c)).collect();
        let encode_bpe = |s: &str| -> String { s.as_bytes().iter().map(|b| b2u[b]).collect() };
        assert!(is_allowed_zh_en_token(&encode_bpe("人工智能"), &u2b));
        assert!(is_allowed_zh_en_token(&encode_bpe("你好，世界！"), &u2b));
        assert!(is_allowed_zh_en_token(&encode_bpe("🚀✨"), &u2b));
        // Other scripts must be pruned
        assert!(!is_allowed_zh_en_token(&encode_bpe("Привет"), &u2b)); // Cyrillic
        assert!(!is_allowed_zh_en_token(&encode_bpe("مرحبا"), &u2b)); // Arabic
        assert!(!is_allowed_zh_en_token(&encode_bpe("안녕하세요"), &u2b)); // Hangul
        assert!(!is_allowed_zh_en_token(&encode_bpe("こんにちは"), &u2b)); // Hiragana
        assert!(!is_allowed_zh_en_token(&encode_bpe("สวัสดี"), &u2b)); // Thai
        assert!(!is_allowed_zh_en_token(&encode_bpe("über"), &u2b)); // Latin-ext accented
    }
}
