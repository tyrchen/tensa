//! Low-latency bilingual sentence chunker bridging Thinker text deltas to VoxCPM2
//! (`clade:RFC-134`).

/// Incremental sentence chunker that emits complete speakable clauses/sentences as soon as a
/// boundary arrives, minimizing Time-To-First-Audio (TTFA).
#[derive(Debug, Clone)]
pub struct SentenceChunker {
    buf: String,
    min_soft_chars: usize,
    max_chunk_chars: usize,
}

impl Default for SentenceChunker {
    fn default() -> Self {
        Self::new(14, 160)
    }
}

impl SentenceChunker {
    /// Creates a new sentence chunker.
    #[must_use]
    pub const fn new(min_soft_chars: usize, max_chunk_chars: usize) -> Self {
        Self {
            buf: String::new(),
            min_soft_chars,
            max_chunk_chars,
        }
    }

    /// Feeds a speakable text delta and returns zero or more ready sentences to synthesize.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while let Some(split_byte) = self.find_split_point() {
            let chunk: String = self.buf.drain(..split_byte).collect();
            let trimmed = chunk.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
        }
        out
    }

    /// Flushes any trailing buffered text at end of generation.
    pub fn flush(&mut self) -> Option<String> {
        let trimmed = self.buf.trim().to_owned();
        self.buf.clear();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Clears buffered text on cancellation/barge-in.
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    fn find_split_point(&self) -> Option<usize> {
        let mut char_count = 0_usize;
        let bytes = self.buf.as_bytes();
        for (byte_idx, ch) in self.buf.char_indices() {
            char_count += 1;
            let end_idx = byte_idx + ch.len_utf8();
            if is_strong_boundary(ch) {
                // Avoid splitting decimal numbers like `3.5` or version numbers like `v3.14`.
                // When `.` follows an ASCII digit at the very end of the streaming buffer, wait
                // for one lookahead byte (or `flush()`) while normal sentence-ending `.` after
                // words still flushes immediately for low-latency TTS.
                if ch == '.'
                    && ((end_idx < bytes.len() && bytes[end_idx].is_ascii_alphanumeric())
                        || (end_idx == bytes.len()
                            && byte_idx > 0
                            && bytes[byte_idx - 1].is_ascii_digit()))
                {
                    continue;
                }
                return Some(end_idx);
            }
            if is_soft_boundary(ch) && char_count >= self.min_soft_chars {
                return Some(end_idx);
            }
            if char_count >= self.max_chunk_chars {
                return Some(end_idx);
            }
        }
        None
    }
}

const fn is_strong_boundary(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '!' | '?' | '.' | '\n')
}

const fn is_soft_boundary(ch: char) -> bool {
    matches!(ch, '，' | '；' | '：' | ',' | ';' | ':')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_split_bilingual_sentences_without_breaking_decimals() {
        let mut c = SentenceChunker::default();
        assert!(c.push("Version 3.5 is ").is_empty());
        let s1 = c.push("ready! 接下来我们测试一下");
        assert_eq!(s1, vec!["Version 3.5 is ready!"]);
        let s2 = c.push("中文分句效果，看看延迟低不低。");
        assert_eq!(
            s2,
            vec!["接下来我们测试一下中文分句效果，", "看看延迟低不低。"]
        );
        assert_eq!(c.flush(), None);
    }
}
