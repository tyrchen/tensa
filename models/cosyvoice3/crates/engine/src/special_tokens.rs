//! Official Fun-CosyVoice 3.0 extended special-token table (`151646..=151923`) and
//! tokenizer-level matcher (`FunAudioLLM/CosyVoice` `CosyVoice3Tokenizer`).
//!
//! Community Qwen2 `tokenizer.json` snapshots (including
//! `mlx-community/Fun-CosyVoice3-0.5B-2512-8bit`) ship only the 151,646 base Qwen2 tokens
//! (`0..=151645`), while upstream `CosyVoice3Tokenizer` registers 278 additional special tokens at
//! runtime starting at `151646` (`<|endofprompt|>`) through `151923` (`[ǜ]`), covering:
//! - Structural delimiters (`<|endofprompt|>`, `<|endofsystem|>`)
//! - Paralinguistic / prosody tags (`[breath]`, `[laughter]`, `<strong>`, `</strong>`, etc.)
//! - 96 English CMU ARPAbet phoneme tokens (`[AA]` .. `[ZH]`)
//! - 164 Mandarin Pinyin initial & tone-marked final tokens (`[a]` .. `[ǜ]`)
//!
//! Numeric-tone Pinyin aliases such as `[ing2]` or `[ang2]` are also normalized to their canonical
//! tone-marked tokens (`[íng]`, `[áng]`) when matched.
#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::OnceLock};

use tokenizers::Tokenizer;

use crate::error::{CosyVoice3Error, Result};

/// Exact ordered 278 `additional_special_tokens` added after `<|im_end|>` (`151645`) by upstream
/// `FunAudioLLM/CosyVoice` (`cosyvoice/tokenizer/tokenizer.py::CosyVoice3Tokenizer`).
///
/// Index `i` corresponds to token ID `endofprompt_token_id + i` (`151646 + i` on real checkpoints).
pub const COSYVOICE3_SPECIAL_TOKENS: [&str; 278] = [
    "<|endofprompt|>",
    "[breath]",
    "<strong>",
    "</strong>",
    "[noise]",
    "[laughter]",
    "[cough]",
    "[clucking]",
    "[accent]",
    "[quick_breath]",
    "<laughter>",
    "</laughter>",
    "[hissing]",
    "[sigh]",
    "[vocalized-noise]",
    "[lipsmack]",
    "[mn]",
    "<|endofsystem|>",
    // English CMU ARPAbet phonemes (96 tokens)
    "[AA]",
    "[AA0]",
    "[AA1]",
    "[AA2]",
    "[AE]",
    "[AE0]",
    "[AE1]",
    "[AE2]",
    "[AH]",
    "[AH0]",
    "[AH1]",
    "[AH2]",
    "[AO]",
    "[AO0]",
    "[AO1]",
    "[AO2]",
    "[AW]",
    "[AW0]",
    "[AW1]",
    "[AW2]",
    "[AY]",
    "[AY0]",
    "[AY1]",
    "[AY2]",
    "[B]",
    "[CH]",
    "[D]",
    "[DH]",
    "[EH]",
    "[EH0]",
    "[EH1]",
    "[EH2]",
    "[ER]",
    "[ER0]",
    "[ER1]",
    "[ER2]",
    "[EY]",
    "[EY0]",
    "[EY1]",
    "[EY2]",
    "[F]",
    "[G]",
    "[HH]",
    "[IH]",
    "[IH0]",
    "[IH1]",
    "[IH2]",
    "[IY]",
    "[IY0]",
    "[IY1]",
    "[IY2]",
    "[JH]",
    "[K]",
    "[L]",
    "[M]",
    "[N]",
    "[NG]",
    "[OW]",
    "[OW0]",
    "[OW1]",
    "[OW2]",
    "[OY]",
    "[OY0]",
    "[OY1]",
    "[OY2]",
    "[P]",
    "[R]",
    "[S]",
    "[SH]",
    "[T]",
    "[TH]",
    "[UH]",
    "[UH0]",
    "[UH1]",
    "[UH2]",
    "[UW]",
    "[UW0]",
    "[UW1]",
    "[UW2]",
    "[V]",
    "[W]",
    "[Y]",
    "[Z]",
    "[ZH]",
    // Mandarin Pinyin initials and tone-marked finals (164 tokens)
    "[a]",
    "[ai]",
    "[an]",
    "[ang]",
    "[ao]",
    "[b]",
    "[c]",
    "[ch]",
    "[d]",
    "[e]",
    "[ei]",
    "[en]",
    "[eng]",
    "[f]",
    "[g]",
    "[h]",
    "[i]",
    "[ian]",
    "[in]",
    "[ing]",
    "[iu]",
    "[ià]",
    "[iàn]",
    "[iàng]",
    "[iào]",
    "[iá]",
    "[ián]",
    "[iáng]",
    "[iáo]",
    "[iè]",
    "[ié]",
    "[iòng]",
    "[ióng]",
    "[iù]",
    "[iú]",
    "[iā]",
    "[iān]",
    "[iāng]",
    "[iāo]",
    "[iē]",
    "[iě]",
    "[iōng]",
    "[iū]",
    "[iǎ]",
    "[iǎn]",
    "[iǎng]",
    "[iǎo]",
    "[iǒng]",
    "[iǔ]",
    "[j]",
    "[k]",
    "[l]",
    "[m]",
    "[n]",
    "[o]",
    "[ong]",
    "[ou]",
    "[p]",
    "[q]",
    "[r]",
    "[s]",
    "[sh]",
    "[t]",
    "[u]",
    "[uang]",
    "[ue]",
    "[un]",
    "[uo]",
    "[uà]",
    "[uài]",
    "[uàn]",
    "[uàng]",
    "[uá]",
    "[uái]",
    "[uán]",
    "[uáng]",
    "[uè]",
    "[ué]",
    "[uì]",
    "[uí]",
    "[uò]",
    "[uó]",
    "[uā]",
    "[uāi]",
    "[uān]",
    "[uāng]",
    "[uē]",
    "[uě]",
    "[uī]",
    "[uō]",
    "[uǎ]",
    "[uǎi]",
    "[uǎn]",
    "[uǎng]",
    "[uǐ]",
    "[uǒ]",
    "[vè]",
    "[w]",
    "[x]",
    "[y]",
    "[z]",
    "[zh]",
    "[à]",
    "[ài]",
    "[àn]",
    "[àng]",
    "[ào]",
    "[á]",
    "[ái]",
    "[án]",
    "[áng]",
    "[áo]",
    "[è]",
    "[èi]",
    "[èn]",
    "[èng]",
    "[èr]",
    "[é]",
    "[éi]",
    "[én]",
    "[éng]",
    "[ér]",
    "[ì]",
    "[ìn]",
    "[ìng]",
    "[í]",
    "[ín]",
    "[íng]",
    "[ò]",
    "[òng]",
    "[òu]",
    "[ó]",
    "[óng]",
    "[óu]",
    "[ù]",
    "[ùn]",
    "[ú]",
    "[ún]",
    "[ā]",
    "[āi]",
    "[ān]",
    "[āng]",
    "[āo]",
    "[ē]",
    "[ēi]",
    "[ēn]",
    "[ēng]",
    "[ě]",
    "[ěi]",
    "[ěn]",
    "[ěng]",
    "[ěr]",
    "[ī]",
    "[īn]",
    "[īng]",
    "[ō]",
    "[ōng]",
    "[ōu]",
    "[ū]",
    "[ūn]",
    "[ǎ]",
    "[ǎi]",
    "[ǎn]",
    "[ǎng]",
    "[ǎo]",
    "[ǐ]",
    "[ǐn]",
    "[ǐng]",
    "[ǒ]",
    "[ǒng]",
    "[ǒu]",
    "[ǔ]",
    "[ǔn]",
    "[ǘ]",
    "[ǚ]",
    "[ǜ]",
];

fn special_token_map() -> &'static HashMap<&'static str, u32> {
    static MAP: OnceLock<HashMap<&'static str, u32>> = OnceLock::new();
    MAP.get_or_init(|| {
        COSYVOICE3_SPECIAL_TOKENS
            .iter()
            .enumerate()
            .map(|(i, &tok)| (tok, i as u32))
            .collect()
    })
}

fn tone_mark(vowel: char, tone: u8) -> Option<char> {
    let idx = usize::from(tone.checked_sub(1)?);
    let table: [char; 4] = match vowel {
        'a' => ['ā', 'á', 'ǎ', 'à'],
        'e' => ['ē', 'é', 'ě', 'è'],
        'i' => ['ī', 'í', 'ǐ', 'ì'],
        'o' => ['ō', 'ó', 'ǒ', 'ò'],
        'u' => ['ū', 'ú', 'ǔ', 'ù'],
        'v' | 'ü' => ['ǖ', 'ǘ', 'ǚ', 'ǜ'],
        _ => return None,
    };
    table.get(idx).copied()
}

/// Converts ASCII numeric-tone Pinyin bracket tags (e.g. `[ing2]` -> `[íng]`, `[ang2]` -> `[áng]`,
/// `[i3]` -> `[ǐ]`, `[v4]` -> `[ǜ]`, `[ve4]` -> `[vè]`) to CosyVoice3's canonical Unicode tag.
fn canonicalize_numeric_pinyin_tag(tag: &str) -> Option<String> {
    let inner = tag.strip_prefix('[')?.strip_suffix(']')?;
    if inner.len() < 2 || inner.len() > 6 {
        return None;
    }
    let last = inner.as_bytes().last().copied()?;
    if !matches!(last, b'1'..=b'4') {
        return None;
    }
    let tone = last - b'0';
    let stem = &inner[..inner.len() - 1];
    // Only lowercase ASCII pinyin finals (avoid colliding with uppercase CMU `[AA1]` etc.)
    if !stem.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    if stem == "ve" && tone == 4 {
        return Some("[vè]".to_owned());
    }
    // Standard Mandarin Pinyin tone placement: a > e > o (in ou) > last vowel among i/o/u/v.
    let target_pos = stem
        .find('a')
        .or_else(|| stem.find('e'))
        .or_else(|| stem.find("ou"))
        .or_else(|| stem.rfind(['i', 'o', 'u', 'v']))?;
    let vowel = stem[target_pos..].chars().next()?;
    let marked = tone_mark(vowel, tone)?;
    let mut out = String::with_capacity(inner.len() + 4);
    out.push('[');
    out.push_str(&stem[..target_pos]);
    out.push(marked);
    out.push_str(&stem[target_pos + vowel.len_utf8()..]);
    out.push(']');
    Some(out)
}

/// Looks up a CosyVoice3 special-token offset (`0..278`, where `0` is `<|endofprompt|>`).
///
/// Accepts both exact upstream tags (`[íng]`, `[breath]`, `[AA1]`, `<strong>`) and convenient
/// numeric-tone Pinyin aliases (`[ing2]` -> `[íng]`, `[ang2]` -> `[áng]`, `[i3]` -> `[ǐ]`).
#[must_use]
pub fn lookup_special_token_offset(tag: &str) -> Option<u32> {
    let map = special_token_map();
    if let Some(&off) = map.get(tag) {
        return Some(off);
    }
    let canonical = canonicalize_numeric_pinyin_tag(tag)?;
    map.get(canonical.as_str()).copied()
}

/// Checks if `rest` starts with a recognized CosyVoice3 special token and returns `(byte_len,
/// offset)`.
fn match_special_token_prefix(rest: &str) -> Option<(usize, u32)> {
    if rest.starts_with('<') {
        for tag in [
            "<|endofprompt|>",
            "<|endofsystem|>",
            "<strong>",
            "</strong>",
            "<laughter>",
            "</laughter>",
        ] {
            if rest.starts_with(tag) {
                return lookup_special_token_offset(tag).map(|off| (tag.len(), off));
            }
        }
        return None;
    }
    if rest.starts_with('[')
        && let Some(close) = rest.find(']')
        && (2..=24).contains(&close)
    {
        let candidate = &rest[..=close];
        return lookup_special_token_offset(candidate).map(|off| (candidate.len(), off));
    }
    None
}

/// Encodes `text` using the base Qwen2 `tokenizer`, mapping every official CosyVoice3 special
/// token (structural delimiters, paralinguistic tags, CMU phonemes, and Pinyin initials/finals) to
/// its exact ID `endofprompt_token_id + offset` whenever that ID lies within `vocab_size`.
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Tokenizer`] if the underlying BPE tokenizer fails.
pub fn encode_with_special_tokens(
    tokenizer: &Tokenizer,
    text: &str,
    endofprompt_token_id: u32,
    vocab_size: usize,
) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    let mut plain_start = 0usize;
    let mut cursor = 0usize;

    let has_extended_table = (endofprompt_token_id as usize)
        .saturating_add(COSYVOICE3_SPECIAL_TOKENS.len())
        <= vocab_size;
    while cursor < text.len() {
        let rest = &text[cursor..];
        if (rest.starts_with('<') || rest.starts_with('['))
            && let Some((span_len, off)) = match_special_token_prefix(rest)
        {
            let allow = off == 0 || has_extended_table;
            if allow {
                let token_id = endofprompt_token_id.saturating_add(off);
                if cursor > plain_start {
                    let enc = tokenizer
                        .encode(&text[plain_start..cursor], false)
                        .map_err(|e| CosyVoice3Error::Tokenizer(format!("encode failed: {e}")))?;
                    out.extend_from_slice(enc.get_ids());
                }
                out.push(token_id);
                cursor += span_len;
                plain_start = cursor;
                continue;
            }
        }
        let ch_len = rest.chars().next().map_or(1, char::len_utf8);
        cursor += ch_len;
    }

    if plain_start < text.len() {
        let enc = tokenizer
            .encode(&text[plain_start..], false)
            .map_err(|e| CosyVoice3Error::Tokenizer(format!("encode failed: {e}")))?;
        out.extend_from_slice(enc.get_ids());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_token_ids_match_upstream_cosyvoice3_offsets() {
        assert_eq!(COSYVOICE3_SPECIAL_TOKENS.len(), 278);
        assert_eq!(lookup_special_token_offset("<|endofprompt|>"), Some(0));
        assert_eq!(lookup_special_token_offset("[breath]"), Some(1));
        assert_eq!(lookup_special_token_offset("<strong>"), Some(2));
        assert_eq!(lookup_special_token_offset("</strong>"), Some(3));
        assert_eq!(lookup_special_token_offset("[laughter]"), Some(5));
        assert_eq!(lookup_special_token_offset("[ǜ]"), Some(277));
        assert_eq!(151_646 + 277, 151_923);
    }

    #[test]
    fn numeric_pinyin_aliases_map_to_canonical_tone_marked_tokens() {
        assert_eq!(
            lookup_special_token_offset("[ing2]"),
            lookup_special_token_offset("[íng]")
        );
        assert_eq!(
            lookup_special_token_offset("[ang2]"),
            lookup_special_token_offset("[áng]")
        );
        assert_eq!(
            lookup_special_token_offset("[i3]"),
            lookup_special_token_offset("[ǐ]")
        );
        assert_eq!(
            lookup_special_token_offset("[v4]"),
            lookup_special_token_offset("[ǜ]")
        );
        assert_eq!(
            lookup_special_token_offset("[ve4]"),
            lookup_special_token_offset("[vè]")
        );
        assert_eq!(
            lookup_special_token_offset("[uo3]"),
            lookup_special_token_offset("[uǒ]")
        );
        // Uppercase CMU phonemes with digits must stay exact and never collide.
        assert!(lookup_special_token_offset("[AA1]").is_some());
        assert_ne!(
            lookup_special_token_offset("[AA1]"),
            lookup_special_token_offset("[a1]")
        );
        assert_eq!(lookup_special_token_offset("[unknown99]"), None);
    }
}
