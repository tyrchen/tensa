//! Pure-Rust `F5-TTS` pinyin/character tokenizer matching `SWivid/F5-TTS` `vocab.txt` and
//! `convert_char_to_pinyin`, with Chinese-context number/percent/year text normalization.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{collections::HashMap, fs, path::Path};

use pinyin::ToPinyin;
use tensa_audio_train::{AudioTrainError, Result};

/// `F5-TTS` character / pinyin vocabulary mapper.
#[derive(Debug, Clone)]
pub struct F5Tokenizer {
    vocab: HashMap<String, i32>,
    vocab_size: usize,
}

fn is_cjk(c: char) -> bool {
    ('\u{3100}'..='\u{9fff}').contains(&c)
}

fn normalize_char(c: char) -> char {
    match c {
        ';' => ',',
        '“' | '”' => '"',
        '‘' | '’' => '\'',
        '\u{FF21}'..='\u{FF3A}' | '\u{FF41}'..='\u{FF5A}' => {
            char::from_u32(c as u32 - 0xFEE0).unwrap_or(c)
        }
        _ => c,
    }
}

const CN_DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

fn digits_by_digit_zh(s: &str) -> String {
    s.chars()
        .map(|c| c.to_digit(10).map_or(c, |d| CN_DIGITS[d as usize]))
        .collect()
}

fn int_under_10000_zh(n: u64, omit_leading_one_ten: bool) -> String {
    if n == 0 {
        return "零".to_owned();
    }
    let units = [(1000, '千'), (100, '百'), (10, '十'), (1, '\0')];
    let mut rem = n;
    let mut out = String::new();
    let mut need_zero = false;
    for &(u, sym) in &units {
        let d = (rem / u) as usize;
        rem %= u;
        if d > 0 {
            if need_zero && !out.is_empty() {
                out.push('零');
            }
            need_zero = false;
            if !(u == 10 && d == 1 && out.is_empty() && omit_leading_one_ten) {
                out.push(CN_DIGITS[d]);
            }
            if sym != '\0' {
                out.push(sym);
            }
        } else if !out.is_empty() {
            need_zero = true;
        }
    }
    out
}

fn integer_zh(s: &str) -> String {
    let trimmed = s.trim_start_matches('0');
    if trimmed.is_empty() {
        return "零".to_owned();
    }
    if trimmed.len() > 12 {
        return digits_by_digit_zh(s);
    }
    let Ok(n) = trimmed.parse::<u64>() else {
        return digits_by_digit_zh(s);
    };
    if n < 10_000 {
        return int_under_10000_zh(n, true);
    }
    let yi = n / 100_000_000;
    let wan = (n % 100_000_000) / 10_000;
    let rem = n % 10_000;
    let mut out = String::new();
    if yi > 0 {
        out.push_str(&int_under_10000_zh(yi, true));
        out.push('亿');
    }
    if wan > 0 {
        if yi > 0 && wan < 1000 {
            out.push('零');
        }
        out.push_str(&int_under_10000_zh(wan, out.is_empty()));
        out.push('万');
    } else if yi > 0 && rem > 0 {
        out.push('零');
    }
    if rem > 0 {
        if !out.is_empty() && rem < 1000 && !out.ends_with('零') {
            out.push('零');
        }
        out.push_str(&int_under_10000_zh(rem, out.is_empty()));
    }
    out
}

fn number_to_zh(int_part: &str, frac_part: Option<&str>) -> String {
    let mut out = integer_zh(int_part);
    if let Some(frac) = frac_part
        && !frac.is_empty()
    {
        out.push('点');
        out.push_str(&digits_by_digit_zh(frac));
    }
    out
}

/// Normalizes Arabic years (`2026年`), percentages (`32.5%`), decimals (`2.0`), and integers
/// (`324`) into natural Mandarin words when the sentence contains Chinese characters. Pure
/// non-Chinese sentences are returned untouched.
#[must_use]
pub fn normalize_zh_numbers(raw: &str) -> String {
    if !raw.chars().any(is_cjk) {
        return raw.to_owned();
    }
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(raw.len() * 2);
    let mut i = 0;
    while i < n {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            let int_s: String = chars[start..i].iter().collect();
            let mut frac_s: Option<String> = None;
            if i + 1 < n && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                i += 1;
                let fstart = i;
                while i < n && chars[i].is_ascii_digit() {
                    i += 1;
                }
                frac_s = Some(chars[fstart..i].iter().collect());
            }
            let is_percent = i < n && (chars[i] == '%' || chars[i] == '％');
            if is_percent {
                i += 1;
                out.push_str("百分之");
                out.push_str(&number_to_zh(&int_s, frac_s.as_deref()));
            } else if frac_s.is_none() && int_s.len() == 4 && i < n && chars[i] == '年' {
                out.push_str(&digits_by_digit_zh(&int_s));
            } else {
                out.push_str(&number_to_zh(&int_s, frac_s.as_deref()));
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn cjk_to_f5_pinyin(c: char) -> Option<String> {
    c.to_pinyin().map(|p| {
        let mut s = p.with_tone_num_end().replace('ü', "v");
        // SWivid/F5-TTS uses pypinyin Style.TONE3 without '5' for neutral tone
        // (vocab.txt stores "de", "le", "ba", etc., not "de5").
        if s.ends_with('5') {
            s.pop();
        }
        s
    })
}

/// High-frequency Mandarin polyphone phrase overrides (`pinyin` crate is single-char only).
const POLYPHONE_OVERRIDES: &[(&str, &[&str])] = &[
    ("重写", &["chong2", "xie3"]),
    ("重新", &["chong2", "xin1"]),
    ("重复", &["chong2", "fu4"]),
    ("重启", &["chong2", "qi3"]),
    ("重构", &["chong2", "gou4"]),
    ("重建", &["chong2", "jian4"]),
    ("重试", &["chong2", "shi4"]),
    ("重来", &["chong2", "lai2"]),
    ("重叠", &["chong2", "die2"]),
    ("银行", &["yin2", "hang2"]),
    ("行业", &["hang2", "ye4"]),
    ("并行", &["bing4", "xing2"]),
    ("运行", &["yun4", "xing2"]),
    ("执行", &["zhi2", "xing2"]),
    ("性能", &["xing4", "neng2"]),
    ("了解", &["liao3", "jie3"]),
    ("处理", &["chu3", "li3"]),
    ("增长", &["zeng1", "zhang3"]),
    ("长度", &["chang2", "du4"]),
    ("调整", &["tiao2", "zheng3"]),
    ("调度", &["diao4", "du4"]),
    ("音乐", &["yin1", "yue4"]),
    ("快乐", &["kuai4", "le4"]),
    ("觉得", &["jue2", "de"]),
    ("可以", &["ke3", "yi3"]),
];

/// Converts raw Chinese/English text into the exact token string sequence expected by `F5-TTS`
/// (`convert_char_to_pinyin`): normalizes Chinese-context numerals, resolves common Mandarin
/// polyphone phrases, precedes each CJK syllable with `" "`, and emits standard lowercase `TONE3`
/// pinyin without fabricating rare cross-word sandhi tokens (such as `wo2`), while keeping
/// ASCII/Latin text and punctuation character-wise.
#[must_use]
pub fn text_to_f5_tokens(raw: &str) -> Vec<String> {
    let normalized = normalize_zh_numbers(raw);
    let chars: Vec<char> = normalized.chars().map(normalize_char).collect();

    let mut out = Vec::with_capacity(chars.len() * 2);
    let mut prev_was_cjk = false;
    let mut i = 0;
    while i < chars.len() {
        let mut matched = false;
        for &(phrase, pys) in POLYPHONE_OVERRIDES {
            let plen = pys.len();
            if i + plen <= chars.len()
                && phrase
                    .chars()
                    .zip(chars[i..i + plen].iter())
                    .all(|(a, &b)| a == b)
            {
                for &py in pys {
                    out.push(" ".to_owned());
                    out.push(py.to_owned());
                }
                i += plen;
                prev_was_cjk = true;
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }

        let c = chars[i];
        if is_cjk(c)
            && let Some(p) = cjk_to_f5_pinyin(c)
        {
            out.push(" ".to_owned());
            out.push(p);
            prev_was_cjk = true;
        } else {
            if prev_was_cjk && c.is_ascii_alphanumeric() {
                out.push(" ".to_owned());
            }
            out.push(c.to_string());
            prev_was_cjk = false;
        }
        i += 1;
    }
    out
}

impl F5Tokenizer {
    /// Loads `F5TTS_v1_Base/vocab.txt`.
    ///
    /// # Errors
    /// Propagates file I/O or empty-vocab errors.
    pub fn load(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let mut vocab = HashMap::new();
        for (i, line) in content.lines().enumerate() {
            vocab.insert(line.to_owned(), i as i32);
        }
        if vocab.is_empty() {
            return Err(AudioTrainError::InvalidArg(format!(
                "empty F5 vocab: {}",
                path.display()
            )));
        }
        let vocab_size = vocab.len();
        Ok(Self { vocab, vocab_size })
    }

    /// Number of entries in `vocab.txt` (`2545` for `F5TTS_v1_Base`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Encodes raw text into raw `vocab.txt` indices (`0..vocab_size`; `DiT` adds `+1` internally
    /// so `0` is reserved as the filler token), matching `SWivid/F5-TTS` `list_str_to_idx`.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let tokens = text_to_f5_tokens(text);
        let mut ids = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let id = self.vocab.get(&tok).copied().unwrap_or(0);
            ids.push(id);
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_convert_bilingual_text_to_pinyin_tokens() {
        let toks = text_to_f5_tokens("你好，我也想重写女绿 CPU");
        assert!(toks.contains(&"ni3".to_owned()));
        assert!(toks.contains(&"hao3".to_owned()));
        assert!(toks.contains(&"wo3".to_owned()));
        assert!(toks.contains(&"ye3".to_owned()));
        assert!(toks.contains(&"chong2".to_owned()));
        assert!(toks.contains(&"xie3".to_owned()));
        assert!(toks.contains(&"nv3".to_owned()));
        assert!(toks.contains(&"lv4".to_owned()));
        assert!(toks.contains(&"C".to_owned()));
        assert!(!toks.contains(&"wo2".to_owned()));
        assert!(!toks.iter().any(|t| t.ends_with('5')));
    }

    #[test]
    fn test_should_normalize_chinese_context_numbers_without_touching_english() {
        assert_eq!(
            normalize_zh_numbers("2026年，版本2.0的性能提升了32.5%，总共包含324个优化项目。"),
            "二零二六年，版本二点零的性能提升了百分之三十二点五，总共包含三百二十四个优化项目。"
        );
        assert_eq!(
            normalize_zh_numbers("Apple Silicon 2.0 delivers 50% speedup in 2026."),
            "Apple Silicon 2.0 delivers 50% speedup in 2026."
        );
    }
}
