//! VoxCPM2 tokenizer wrapping HuggingFace `tokenizers` with OpenBMB CJK character splitting.

use std::path::Path;

use tokenizers::Tokenizer;

use crate::core::error::{Result, VoxCpmError};

/// VoxCPM2 text tokenizer with OpenBMB's multi-character Chinese token splitting rule.
#[derive(Debug, Clone)]
pub struct VoxCpmTokenizer {
    inner: Tokenizer,
}

impl VoxCpmTokenizer {
    /// Load `tokenizer.json` from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = Tokenizer::from_file(path).map_err(|e| {
            VoxCpmError::Tokenizer(format!("failed to load {}: {e}", path.display()))
        })?;
        Ok(Self { inner })
    }

    /// Encode text into token IDs without adding BOS/EOS special tokens, splitting
    /// multi-character CJK tokens into single Han characters to match OpenBMB VoxCPM2.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| VoxCpmError::Tokenizer(format!("tokenization failed: {e}")))?;

        let tokens = encoding.get_tokens();
        let ids = encoding.get_ids();
        let mut out = Vec::with_capacity(tokens.len());

        for (tok, &orig_id) in tokens.iter().zip(ids.iter()) {
            let clean = tok.replace('▁', "");
            if is_multichar_cjk(&clean) {
                let mut split_ids = Vec::with_capacity(clean.chars().count());
                let mut all_found = true;
                let mut buf = [0u8; 4];
                for ch in clean.chars() {
                    let s = ch.encode_utf8(&mut buf);
                    if let Some(id) = self.inner.token_to_id(s) {
                        split_ids.push(id as i32);
                    } else {
                        all_found = false;
                        break;
                    }
                }
                if all_found {
                    out.extend(split_ids);
                    continue;
                }
            }
            out.push(orig_id as i32);
        }

        Ok(out)
    }
}

/// Returns `true` when `s` has at least two characters and every character is in the
/// CJK Unified Ideographs block (`U+4E00..=U+9FFF`), matching OpenBMB VoxCPM2.
fn is_multichar_cjk(s: &str) -> bool {
    let mut count = 0usize;
    for ch in s.chars() {
        if !('\u{4e00}'..='\u{9fff}').contains(&ch) {
            return false;
        }
        count += 1;
    }
    count >= 2
}

#[cfg(test)]
mod tests {
    use super::is_multichar_cjk;

    #[test]
    fn test_should_detect_multichar_cjk_tokens() {
        assert!(is_multichar_cjk("你好"));
        assert!(is_multichar_cjk("人工智能"));
        assert!(!is_multichar_cjk("你"));
        assert!(!is_multichar_cjk("hello"));
        assert!(!is_multichar_cjk("你好!"));
        assert!(!is_multichar_cjk(""));
    }
}
