"""Bilingual Chinese + English IPA frontend strictly targeting Chotu-TTS v0.3 vocab.json (179 tokens).

Features:
- Preserves English IPA via `misaki.en` (exact Kokoro/Chotu v0.3 convention).
- Uses `misaki.zh` + `jieba` word segmentation for Mandarin polyphones.
- Applies deterministic Mandarin tone sandhi: 3rd-tone sandhi, 一 (yi) sandhi, 不 (bu) sandhi,
  and common neutral-tone second syllables.
- Normalizes Arabic numerals/percentages in Chinese context to spoken Mandarin.
- Maps uppercase acronyms in Chinese context (CPU, GPU, API, PR, AI, ONNX, ...) to natural
  Mandarin 1st-tone letter readings.
"""
from __future__ import annotations

import json
import logging
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.getLogger("jieba").setLevel(logging.ERROR)

import jieba
import uccharan
from misaki import zh

_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9'’\-\.]*(?:\s+[A-Za-z][A-Za-z0-9'’\-\.]*)*")
_ACRONYM = re.compile(r"^[A-Z]{2,5}$")
_SPELL_ACRONYMS = {
    "AI", "API", "ASR", "CI", "CD", "CLI", "CPU", "CSS", "CSV", "DB", "DNS",
    "FPS", "GPU", "HTML", "HTTP", "HTTPS", "ID", "IO", "LLM", "ML", "OS",
    "PDF", "PNG", "PR", "QA", "QPS", "RGB", "RPC", "RTF", "RTT", "SDK",
    "SQL", "SSH", "SSL", "TCP", "TLS", "TPS", "TTS", "UDP", "UI", "URI",
    "URL", "UTF", "UX", "WAV", "XML",
}


_TECH_IPA = {
    "JSON": "ʤˈAsᵊn",
    "ONNX": "ˈɑnɪks",
    "CUDA": "kˈudə",
    "WASM": "wˈɑzᵊm",
    "YAML": "jˈæmᵊl",
    "INT": "ˈɪnt",
    "UINT": "jˈuˌɪnt",
    "NUMPY": "nˈʌmpˌI",
    "PYTORCH": "pˈItˌɔɹʧ",
    "PYTHON": "pˈIθˌɑn",
    "GITHUB": "ɡˈɪthˌʌb",
    "GITLAB": "ɡˈɪtlˌæb",
    "RUST": "ɹˈʌst",
    "LINUX": "lˈɪnəks",
    "DOCKER": "dˈɑkɚ",
    "MACOS": "mˈækˌOˌɛs",
    "IOS": "ˈIˌOˌɛs",
    "LORA": "lˈɔɹə",
    "DORA": "dˈɔɹə",
    "GGUF": "ʤˈiʤˌijˌuˌɛf",
    "SAFETENSORS": "sˈAftˌɛnsɚz",
    "KUBERNETES": "kˌubɚnˈɛtiz",
    "TENSA": "tˈɛnsə",
    "TENSOR": "tˈɛnsɚ",
    "QWEN": "ʧwˈɛn",
    "LLAMA": "lˈɑmə",
    "DEEPSEEK": "dˈipsˌik",
    "GEMINI": "ʤˈɛmənˌI",
    "CLAUDE": "klˈɔd",
    "OPENAI": "ˈOpənˌAˌI",
    "AWS": "ˈAdˌʌbᵊljˌuˌɛs",
    "GCP": "ʤˈisˌipˌi",
    "GRPC": "ʤˈiˌɑɹpˌisˌi",
    "OAUTH": "ˈOˌɔθ",
    "JWT": "ʤˈAdˌʌbᵊljˌutˌi",
    "SIMD": "sˈɪmdˌi",
    "WEBGPU": "wˈɛbʤˌipˌijˌu",
    "TYPESCRIPT": "tˈIpskɹˌɪpt",
    "JAVASCRIPT": "ʤˈɑvəskɹˌɪpt",
    "POSTGRES": "pˈOstɡɹˌɛs",
    "REDIS": "ɹˈɛdɪs",
    "KAFKA": "kˈɑfkə",
    "FASTAPI": "fˈæstˌApˌiˌI",
    "NEXTJS": "nˈɛkstʤˌAˌɛs",
}
_ALNUM_SPLIT = re.compile(r"^([A-Za-z]{1,6})(\d+)$")


def _demote_stress(ipa: str) -> str:
    return ipa.replace("ˈ", "ˌ")


def _join_compact_en(parts: list[str]) -> str:
    """Join short sub-tokens into one prosodic word without internal spaces."""
    clean = [p.strip() for p in parts if p and p.strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0]
    return clean[0] + "".join(_demote_stress(p) for p in clean[1:])


def _is_letter_acronym(tok: str) -> bool:
    if not _ACRONYM.match(tok):
        return False
    if tok in _TECH_IPA:
        return False
    if tok in _SPELL_ACRONYMS:
        return True
    # Spell out all-consonant uppercase abbreviations (e.g. PR, GPU, SQL, CLI),
    # while letting pronounceable words like JSON, ONNX, CUDA, WASM go to English G2P.
    return not any(c in "AEIOU" for c in tok)
_CJK = re.compile(r"[\u4e00-\u9fff]")
_PUNCT = str.maketrans({
    "，": ",", "。": ".", "？": "?", "！": "!", "、": ",",
    "；": ";", "：": ":", "（": "(", "）": ")", "《": "“", "》": "”",
})
_TONES = set("→↗↓↘")
_SYL_WITH_TONE = re.compile(r"[^\s→↗↓↘]+[→↗↓↘](?:[nŋ](?![aeiouəɤɨyʊɑɛɔjw])|ɻ)?")

# Pure Kokoro-compatible English letter names (with stress so single letters like M5/FP32 stay crisp).
_EN_LETTERS = {
    "A": "ˈA", "B": "bˈi", "C": "sˈi", "D": "dˈi", "E": "ˈi",
    "F": "ˈɛf", "G": "ʤˈi", "H": "ˈAʧ", "I": "ˈI", "J": "ʤˈA",
    "K": "kˈA", "L": "ˈɛl", "M": "ˈɛm", "N": "ˈɛn", "O": "ˈO",
    "P": "pˈi", "Q": "kjˈu", "R": "ˈɑɹ", "S": "ˈɛs", "T": "tˈi",
    "U": "jˈu", "V": "vˈi", "W": "dˈʌbᵊljˌu", "X": "ˈɛks", "Y": "wˈI", "Z": "zˈi",
}

_NEUTRAL_SECOND = {
    "认识", "知道", "时候", "朋友", "东西", "事情", "地方", "什么", "怎么",
    "喜欢", "明白", "告诉", "意思", "关系", "便宜", "清楚", "舒服", "麻烦",
    "客气", "玻璃", "衣服", "眼睛", "耳朵", "头发", "名字", "声音", "太阳",
    "月亮", "先生", "学生", "医生", "我们", "你们", "他们", "她们", "它们",
}
_YI_KEEP_FIRST = {"第一", "第二", "第三", "统一", "之一", "唯一", "单一", "一一"}
_CN_DIGITS = "零一二三四五六七八九"


def _int_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n >= 100_000_000:
        hi, lo = divmod(n, 100_000_000)
        return _int_zh(hi) + "亿" + (("" if lo == 0 else ("零" if lo < 10_000_000 else "") + _int_zh(lo)))
    if n >= 10_000:
        hi, lo = divmod(n, 10_000)
        return _int_zh(hi) + "万" + (("" if lo == 0 else ("零" if lo < 1_000 else "") + _int_zh(lo)))
    units = [(1000, "千"), (100, "百"), (10, "十"), (1, "")]
    out, need_zero = [], False
    for u, sym in units:
        d, n = divmod(n, u)
        if d:
            if need_zero and out:
                out.append("零")
            need_zero = False
            if not (u == 10 and d == 1 and not out):
                out.append(_CN_DIGITS[d])
            if sym:
                out.append(sym)
        elif out:
            need_zero = True
    return "".join(out)


def normalize_zh_numbers(text: str) -> str:
    """Normalize percentages, years, decimals, and integers inside Chinese text."""
    if not _CJK.search(text):
        return text

    def _pct(m: re.Match[str]) -> str:
        val = m.group(1)
        if "." in val:
            a, b = val.split(".", 1)
            return "百分之" + _int_zh(int(a)) + "点" + "".join(_CN_DIGITS[int(c)] for c in b)
        return "百分之" + _int_zh(int(val))

    text = re.sub(r"(\d+(?:\.\d+)?)%", _pct, text)
    text = re.sub(
        r"(\d{4})年",
        lambda m: "".join(_CN_DIGITS[int(c)] for c in m.group(1)) + "年",
        text,
    )

    def _num(m: re.Match[str]) -> str:
        s = m.group(0)
        if "." in s:
            a, b = s.split(".", 1)
            return _int_zh(int(a)) + "点" + "".join(_CN_DIGITS[int(c)] for c in b)
        if len(s) > 8 or (len(s) > 1 and s[0] == "0"):
            return "".join(_CN_DIGITS[int(c)] for c in s)
        return _int_zh(int(s))

    return re.sub(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])", _num, text)


def _char_tone(ph: str) -> str:
    for c in ph:
        if c in _TONES:
            return c
    return ""


def _set_tone(ph: str, tone: str) -> str:
    if any(c in _TONES for c in ph):
        return re.sub(r"[→↗↓↘]", tone, ph, count=1)
    if not tone:
        return ph
    if ph and ph[-1] in ("n", "ŋ"):
        return ph[:-1] + tone + ph[-1]
    return ph + tone


class BilingualFrontend:
    """Deterministic bilingual ZH+EN IPA frontend strictly using Chotu-TTS v0.3 vocab.json."""

    def __init__(self, vocab_path: str | Path) -> None:
        self.vocab: dict[str, int] = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.zh = zh.ZHG2P()

    def _en_ipa(self, text: str, british: bool = False) -> str:
        lang = "en-gb" if british else "en-us"
        return uccharan.phonemize(text, lang, profile="kokoro")

    def _zh_raw(self, s: str) -> str:
        r = self.zh(s)
        return r[0] if isinstance(r, tuple) else r

    def _split_word_syllables(self, word: str, raw: str) -> list[tuple[str, str]]:
        if len(word) == 1:
            return [(word, raw)]
        matches = list(_SYL_WITH_TONE.finditer(raw))
        syls: list[str] = []
        pos = 0
        for m in matches:
            if m.start() > pos:
                gap = raw[pos : m.start()].strip()
                if gap:
                    syls.append(gap)
            syls.append(m.group())
            pos = m.end()
        if pos < len(raw):
            rem = raw[pos:].strip()
            if rem:
                syls.append(rem)
        if len(syls) == len(word):
            return list(zip(word, syls))
        return [(ch, self._zh_raw(ch).strip()) for ch in word]

    def _zh_sandhi_tokens(self, text: str) -> list[tuple[str, str]]:
        """Return list of `(surface_unit, ipa_str)` for Chinese/punctuation segments."""
        clauses = re.split(r"([，。？！、；：（）《》,.?!;:])", text)
        units: list[tuple[str, str]] = []
        for clause in clauses:
            if not clause:
                continue
            if not _CJK.search(clause):
                p = clause.translate(_PUNCT).strip()
                if p:
                    units.append((p, p))
                continue
            words = [w for w in jieba.cut(clause) if w.strip()]
            entries: list[list[object]] = []
            for wi, w in enumerate(words):
                if not _CJK.search(w):
                    entries.append([wi, w, w])
                    continue
                raw_w = self._zh_raw(w).strip()
                pairs = self._split_word_syllables(w, raw_w)
                if w in _NEUTRAL_SECOND and len(pairs) == 2:
                    pairs[1] = (pairs[1][0], _set_tone(pairs[1][1], ""))
                for ch, ph in pairs:
                    entries.append([wi, ch, ph])

            n = len(entries)
            for i in range(n - 1):
                if entries[i][1] == "不" and _char_tone(str(entries[i + 1][2])) == "↘":
                    entries[i][2] = _set_tone(str(entries[i][2]), "↗")
            for i in range(n - 1):
                if entries[i][1] == "一":
                    w = words[int(entries[i][0])]
                    if w in _YI_KEEP_FIRST:
                        continue
                    nxt_t = _char_tone(str(entries[i + 1][2]))
                    if nxt_t == "↘":
                        entries[i][2] = _set_tone(str(entries[i][2]), "↗")
                    elif nxt_t in ("→", "↗", "↓"):
                        entries[i][2] = _set_tone(str(entries[i][2]), "↘")
            i = 0
            while i < n:
                if _char_tone(str(entries[i][2])) != "↓":
                    i += 1
                    continue
                j = i
                while j < n and _char_tone(str(entries[j][2])) == "↓":
                    j += 1
                run_len = j - i
                if run_len == 2:
                    entries[i][2] = _set_tone(str(entries[i][2]), "↗")
                elif run_len >= 3:
                    # Respect jieba word boundaries on 4+ consecutive 3rd tones (e.g. 小雨伞 | 摆好
                    # -> 小↗雨↗伞↓ 摆↗好↓) instead of flattening every syllable into a monotone rising run.
                    for k in range(i, j - 1):
                        if (
                            run_len == 3
                            and k == i
                            and entries[i][0] != entries[i + 1][0]
                            and entries[i + 1][0] == entries[i + 2][0]
                        ):
                            continue
                        if (
                            run_len >= 4
                            and k > i
                            and k + 2 < j
                            and entries[k][0] != entries[k + 1][0]
                            and entries[k][0] == entries[k - 1][0]
                            and entries[k + 1][0] == entries[k + 2][0]
                        ):
                            continue
                        entries[k][2] = _set_tone(str(entries[k][2]), "↗")
                i = j

            for _, ch, ph in entries:
                units.append((str(ch), str(ph)))
        return units

    def units_and_ipa(self, text: str, british: bool = False) -> list[tuple[str, str]]:
        """Return aligned `(surface_unit, ipa_str)` pairs for alignment + G2P."""
        text = normalize_zh_numbers(" ".join(text.strip().split()))
        if not text:
            return []
        if not _CJK.search(text):
            ipa = self._en_ipa(text, british=british)
            return [(text, ipa)]
        units: list[tuple[str, str]] = []
        pos = 0
        for m in _LATIN.finditer(text):
            if m.start() > pos:
                units.extend(self._zh_sandhi_tokens(text[pos : m.start()]))
            span = m.group()
            tail = ""
            while span and span[-1] in ".-":
                tail = span[-1] + tail
                span = span[:-1]
            for tok in span.split():
                up = tok.upper()
                m_alnum = _ALNUM_SPLIT.match(tok)
                if up in _TECH_IPA:
                    ipa = _TECH_IPA[up]
                elif m_alnum:
                    pfx, num = m_alnum.group(1).upper(), m_alnum.group(2)
                    num_ipa = _join_compact_en(
                        self._en_ipa(num, british=False).replace("T", "t").split()
                    )
                    if pfx in _TECH_IPA:
                        pfx_ipa = _TECH_IPA[pfx]
                    elif len(pfx) == 1 or (
                        len(pfx) <= 3
                        and (pfx in _SPELL_ACRONYMS or not any(c in "AEIOU" for c in pfx))
                    ):
                        pfx_ipa = _join_compact_en([_EN_LETTERS[c] for c in pfx])
                    else:
                        pfx_ipa = _join_compact_en(self._en_ipa(pfx.lower(), british=False).split())
                    # Join short alnum compounds like INT8 / M5 / FP32 compactly so final stops
                    # (e.g. 't' in INT8) release cleanly into the digit vowel without glottal drop.
                    if pfx in ("INT", "UINT") or len(pfx) <= 2:
                        ipa = _join_compact_en([pfx_ipa, num_ipa])
                    else:
                        ipa = f"{pfx_ipa} {num_ipa}".strip()
                elif _is_letter_acronym(tok):
                    ipa = _join_compact_en([_EN_LETTERS[c] for c in tok])
                else:
                    ipa = self._en_ipa(tok, british=False)
                units.append((tok, ipa))
            if tail:
                p = tail.replace("-", " ").strip()
                if p:
                    units.append((p, p))
            pos = m.end()
        if pos < len(text):
            units.extend(self._zh_sandhi_tokens(text[pos:]))
        return units

    def phonemes(self, text: str, british: bool = False) -> str:
        units = self.units_and_ipa(text, british=british)
        if not units:
            return ""
        if not _CJK.search(text):
            return units[0][1]
        parts: list[str] = []
        for idx, (surf, ipa) in enumerate(units):
            if surf in ",.?!;:":
                # Keep punctuation compact (no trailing space) to match Chinese training alignments.
                parts.append(surf)
            else:
                if parts and not parts[-1].endswith(" ") and parts[-1] not in ",.?!;:":
                    # Insert space only at Latin/EN word boundaries (never after punctuation).
                    prev_is_lat = bool(re.search(r"[A-Za-z]", units[idx - 1][0]))
                    cur_is_lat = bool(re.search(r"[A-Za-z]", surf))
                    if prev_is_lat or cur_is_lat:
                        parts.append(" ")
                parts.append(ipa)
        s = "".join(parts).translate(_PUNCT)
        s = re.sub(r"\s+([,.?!;:])", r"\1", s)
        return re.sub(r"\s+", " ", s).strip()

    def ids(self, text: str, british: bool = False) -> list[int]:
        ipa = self.phonemes(text, british=british)
        return [0] + [self.vocab[c] for c in ipa if c in self.vocab] + [0]
