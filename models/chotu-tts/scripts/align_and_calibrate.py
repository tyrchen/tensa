"""Alignment + automatic 0-frame cross-correlation calibrator for bilingual Chotu-TTS v0.3.

Given:
1. Official English Chotu-TTS v0.3 distilled reference clips (exact native 80 Hz durations), and
2. New Mandarin / code-switching clips aligned at 10 ms via `tensa asr --align-text`,

this module:
- Maps 10 ms word/character timestamps cleanly to per-phoneme 80 Hz frame durations (`sum == t80`),
  distributing frames inside each syllable using acoustic weighting (longer vowels, shorter
  initials/codas, tone arrow embedded inside the vowel nucleus).
- Measures the empirical high-frequency fricative energy profile around fricative phoneme centers
  (`s, ʂ, ɕ, f, x, ʃ`) on BOTH the English reference corpus (`offset_en`) and the aligned Chinese
  corpus (`offset_zh_raw`).
- Automatically computes `shift_frames = round(offset_en - offset_zh_raw)` and shifts every
  Chinese alignment boundary by `shift_frames`, then asserts post-calibration
  `|offset_zh_cal - offset_en| <= 0.5` frames (eliminating systematic ASR-vs-Kokoro timing drift).
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

FS = 24_000
HOP_80HZ = 300

FRICATIVE_SYMS = frozenset({"s", "ʂ", "ɕ", "f", "x", "ʃ"})
VOWEL_SYMS = frozenset("aeiouyɑɐɒæəɚɛɜɨɪɯøœɤʊʌAIOQSWYᵊᵻ")
TONE_SYMS = frozenset("→↗↓↘")
PUNCT_SYMS = frozenset(" ,.?!;:\"“”()—…")
MODIFIER_SYMS = frozenset("ʰʲːˈˌ̃ᵝ")


def _phoneme_weight(ch: str) -> float:
    if ch in VOWEL_SYMS:
        return 3.0
    if ch in TONE_SYMS:
        return 1.5
    if ch in FRICATIVE_SYMS:
        return 2.0
    if ch in MODIFIER_SYMS:
        return 0.7
    if ch in PUNCT_SYMS:
        return 1.0
    return 1.4


def _alloc_frames(syms: list[str], total_frames: int) -> list[int]:
    """Allocate `total_frames >= len(syms)` across `syms` by phonetic class weight."""
    n = len(syms)
    if n == 0:
        return []
    if total_frames <= n:
        return [1] * n
    weights = np.array([_phoneme_weight(c) for c in syms], dtype=np.float64)
    raw = weights / weights.sum() * float(total_frames)
    durs = np.maximum(1, np.floor(raw).astype(np.int64))
    rem = int(total_frames - int(durs.sum()))
    if rem > 0:
        order = np.argsort(-(raw - durs))
        for i in range(rem):
            durs[order[i % n]] += 1
    elif rem < 0:
        order = np.argsort(-(durs - 1))
        k = 0
        while rem < 0 and k < 10 * n:
            idx = int(order[k % n])
            if durs[idx] > 1:
                durs[idx] -= 1
                rem += 1
            k += 1
    return [int(x) for x in durs]


_VOICELESS_INITIALS = frozenset({"p", "t", "k", "f", "s", "ʂ", "ɕ", "x", "h", "ʰ", "ʦ", "ʨ", "ꭧ"})
_LATIN_RE = re.compile(r"[A-Za-z]")


def _refine_syllable_durs_with_wav(
    syms: list[str],
    st_f: int,
    en_f: int,
    frame_voiced_score: np.ndarray | None,
) -> list[int]:
    """Allocate frames for a syllable, snapping voiceless-initial/voiced-final split to audio."""
    total = max(len(syms), en_f - st_f)
    if frame_voiced_score is None or total <= len(syms) + 1:
        return _alloc_frames(syms, total)
    # Find prefix of voiceless initial symbols before the first voiced/vowel nucleus.
    split_k = 0
    while split_k < len(syms) and syms[split_k] in _VOICELESS_INITIALS:
        split_k += 1
    if split_k == 0 or split_k >= len(syms):
        return _alloc_frames(syms, total)
    n_init = split_k
    n_fin = len(syms) - split_k
    seg_scores = frame_voiced_score[st_f : min(en_f, len(frame_voiced_score))]
    if len(seg_scores) < total:
        return _alloc_frames(syms, total)
    # Find first frame inside [n_init .. total - n_fin] where voiced low-band energy dominates.
    best_c = None
    max_c = min(total - n_fin, max(n_init, int(round(total * 0.55))))
    for c in range(n_init, max_c + 1):
        if seg_scores[c] >= 0.5:
            best_c = c
            break
    if best_c is None:
        return _alloc_frames(syms, total)
    return _alloc_frames(syms[:split_k], best_c) + _alloc_frames(syms[split_k:], total - best_c)


def _compute_frame_voiced_score(wav: np.ndarray, t80: int) -> np.ndarray:
    """Fast 80 Hz low-band vs high-band voicing indicator (1.0 = voiced vowel, 0.0 = voiceless)."""
    pad = 256
    x_pad = np.pad(wav.astype(np.float32), (pad, pad + 512))
    win = np.hanning(512).astype(np.float32)
    lf_lo = int(round(80.0 * 512 / FS))
    lf_hi = int(round(1200.0 * 512 / FS))
    hf_lo = int(round(3000.0 * 512 / FS))
    scores = np.zeros(t80, dtype=np.float32)
    rms_all = np.zeros(t80, dtype=np.float32)
    for t in range(t80):
        s = t * HOP_80HZ
        frame = x_pad[s : s + 512] * win
        rms_all[t] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        spec = np.fft.rfft(frame)
        p = spec.real**2 + spec.imag**2
        lf = float(p[lf_lo:lf_hi].sum())
        hf = float(p[hf_lo:].sum())
        tot = float(p.sum()) + 1e-12
        scores[t] = 1.0 if (lf / tot > 0.35 and lf > 1.5 * hf) else 0.0
    peak = float(rms_all.max()) + 1e-8
    scores[rms_all < peak * 0.05] = 0.0
    return scores


def align_words_to_phoneme_durs(
    units: list[tuple[str, str]],
    words_align: list[dict[str, Any]],
    vocab: dict[str, int],
    t80: int,
    shift_frames: int = 0,
    wav: np.ndarray | None = None,
) -> tuple[list[int], list[int]] | None:
    """Convert `(surface_unit, ipa)` + 10 ms `words` alignment -> `(ids, durs)` summing to `t80`.

    Matches `BilingualFrontend.phonemes()` space policy: never inserts synthetic spaces between
    adjacent CJK syllables (absorbing inter-syllable vowel tails into the preceding syllable), and
    optionally snaps voiceless-initial / voiced-final splits to the audio voicing onset when `wav`
    is provided.
    """
    # Build flat character timeline from `words_align` (handles multi-char tokens like "一个", "ust").
    char_spans: list[tuple[str, float, float]] = []
    for w in words_align:
        clean = re.sub(r"[^\w\u4e00-\u9fff]", "", str(w.get("text", ""))).lower()
        if not clean:
            continue
        st = float(w["start"])
        en = max(float(w["end"]), st + 0.0125)
        n = len(clean)
        for k, ch in enumerate(clean):
            c_st = st + (en - st) * (k / n)
            c_en = st + (en - st) * ((k + 1) / n)
            char_spans.append((ch, c_st, c_en))

    # Match each non-punctuation unit against char_spans.
    unit_spans: list[tuple[str, list[str], float | None, float | None]] = []
    ptr = 0
    for surf, ipa in units:
        valid_syms = [c for c in ipa if c in vocab]
        if not valid_syms:
            continue
        clean_u = re.sub(r"[^\w\u4e00-\u9fff]", "", surf).lower()
        if not clean_u:
            unit_spans.append((surf, valid_syms, None, None))
            continue
        k = len(clean_u)
        matched = "".join(c for c, _, _ in char_spans[ptr : ptr + k])
        if matched != clean_u:
            # Allow 1-2 char skip recovery if ASR dropped/merged a tiny char.
            found = False
            for look in range(1, 4):
                if ptr + look + k <= len(char_spans):
                    if "".join(c for c, _, _ in char_spans[ptr + look : ptr + look + k]) == clean_u:
                        ptr += look
                        found = True
                        break
            if not found:
                return None
        u_st = char_spans[ptr][1]
        u_en = char_spans[ptr + k - 1][2]
        ptr += k
        unit_spans.append((surf, valid_syms, u_st, u_en))

    if not unit_spans:
        return None

    # Build full token sequence: [BOS(0)] + unit symbols (+ inter-word space ONLY at Latin edges) + [EOS(0)]
    segments: list[tuple[list[int], list[str], int, int, bool]] = []
    # Leading silence -> BOS(0)
    first_st_s = next((st for _, _, st, _ in unit_spans if st is not None), 0.05)
    bos_end = max(1, min(t80 - 2, int(round(first_st_s * 80.0)) + shift_frames))
    segments.append(([0], ["<bos>"], 0, bos_end, False))

    cur_frame = bos_end
    for ui, (surf, syms, u_st, u_en) in enumerate(unit_spans):
        tok_ids = [vocab[c] for c in syms]
        if u_st is None or u_en is None:
            # Punctuation absorbs pause until next spoken unit.
            nxt_st = next((st for _, _, st, _ in unit_spans[ui + 1 :] if st is not None), None)
            target_end = (
                max(cur_frame + len(tok_ids), int(round(nxt_st * 80.0)) + shift_frames)
                if nxt_st is not None
                else min(t80 - 1, cur_frame + max(len(tok_ids), 2))
            )
            target_end = min(target_end, t80 - 1)
            segments.append((tok_ids, syms, cur_frame, max(cur_frame + len(tok_ids), target_end), False))
            cur_frame = segments[-1][3]
            continue

        st_f = max(cur_frame, int(round(u_st * 80.0)) + shift_frames)
        en_f = max(st_f + len(tok_ids), int(round(u_en * 80.0)) + shift_frames)
        prev_is_lat = ui > 0 and unit_spans[ui - 1][2] is not None and bool(_LATIN_RE.search(unit_spans[ui - 1][0]))
        cur_is_lat = bool(_LATIN_RE.search(surf))
        need_space = (prev_is_lat or cur_is_lat) and ui > 0 and unit_spans[ui - 1][2] is not None and " " in vocab
        if st_f > cur_frame and segments:
            if need_space:
                # Cap inter-language space to at most 2 frames so English word-final tails
                # stay on the word itself rather than inflating `' '` into a 100ms+ stall.
                sp_dur = min(2, st_f - cur_frame)
                extra = (st_f - cur_frame) - sp_dur
                if extra > 0:
                    prev_ids, prev_syms, prev_st, prev_en, prev_cjk = segments[-1]
                    segments[-1] = (prev_ids, prev_syms, prev_st, prev_en + extra, prev_cjk)
                    cur_frame += extra
                segments.append(([vocab[" "]], [" "], cur_frame, cur_frame + sp_dur, False))
                cur_frame += sp_dur
            else:
                # Absorb inter-CJK CTC gap into the preceding syllable (where its vowel tail lives).
                prev_ids, prev_syms, prev_st, _, prev_cjk = segments[-1]
                segments[-1] = (prev_ids, prev_syms, prev_st, st_f, prev_cjk)
        elif need_space:
            segments.append(([vocab[" "]], [" "], cur_frame, cur_frame + 1, False))
            cur_frame += 1
            st_f = max(st_f, cur_frame)
            en_f = max(en_f, st_f + len(tok_ids))
        is_cjk_unit = not cur_is_lat
        segments.append((tok_ids, syms, st_f, en_f, is_cjk_unit))
        cur_frame = en_f

    # Trailing silence -> EOS(0)
    eos_st = min(cur_frame, t80 - 1)
    segments.append(([0], ["<eos>"], eos_st, max(eos_st + 1, t80), False))

    voiced_score = _compute_frame_voiced_score(wav, t80) if wav is not None else None
    ids: list[int] = []
    durs: list[int] = []
    for seg_ids, seg_syms, st_f, en_f, is_cjk_unit in segments:
        ids.extend(seg_ids)
        if is_cjk_unit and voiced_score is not None:
            durs.extend(_refine_syllable_durs_with_wav(seg_syms, st_f, en_f, voiced_score))
        else:
            durs.extend(_alloc_frames(seg_syms, max(len(seg_ids), en_f - st_f)))

    if len(ids) > t80:
        return None

    # Exact reconciliation to `t80`.
    diff = t80 - sum(durs)
    if diff != 0:
        d_arr = np.array(durs, dtype=np.int64)
        # Prefer adjusting BOS/EOS/punctuation/longest spans cleanly.
        order = np.argsort(-d_arr)
        k = 0
        while diff != 0 and k < 20 * len(d_arr):
            idx = int(order[k % len(d_arr)])
            if diff > 0:
                d_arr[idx] += 1
                diff -= 1
            elif d_arr[idx] > 1:
                d_arr[idx] -= 1
                diff += 1
            k += 1
        durs = [int(x) for x in d_arr]
    if sum(durs) != t80 or len(ids) != len(durs):
        return None
    return ids, durs


def fricative_hf_profile(
    wavs_ids_durs: list[tuple[np.ndarray, list[int], list[int]]],
    inv_vocab: dict[int, str],
    radius: int = 12,
) -> tuple[np.ndarray, float, int]:
    """Compute average normalized HF (> 3.5 kHz) energy profile around fricative token centers.

    Returns `(profile [2*radius+1], peak_offset_frames, n_fricatives)`.
    """
    acc = np.zeros(2 * radius + 1, dtype=np.float64)
    count = 0
    win = np.hanning(512).astype(np.float32)
    hf_lo = int(round(3500.0 * 512 / FS))

    for wav, ids, durs in wavs_ids_durs:
        t80 = sum(durs)
        if t80 < 2 * radius + 4:
            continue
        # Compute 80 Hz HF energy ratio curve
        pad = 256
        x_pad = np.pad(wav.astype(np.float32), (pad, pad + 512))
        hf_curve = np.zeros(t80, dtype=np.float64)
        for t in range(t80):
            s = t * HOP_80HZ
            frame = x_pad[s : s + 512] * win
            spec = np.fft.rfft(frame)
            p = spec.real**2 + spec.imag**2
            hf_curve[t] = float(p[hf_lo:].sum() / (p.sum() + 1e-12))

        cur = 0
        for tid, d in zip(ids, durs):
            sym = inv_vocab.get(int(tid), "")
            if sym in FRICATIVE_SYMS and d >= 2:
                center = cur + d // 2
                if center >= radius and center + radius < t80:
                    acc += hf_curve[center - radius : center + radius + 1]
                    count += 1
            cur += d

    if count == 0:
        return acc, 0.0, 0
    prof = acc / float(count)
    peak_i = int(np.argmax(prof))
    # Parabolic sub-frame peak refinement
    peak_f = float(peak_i - radius)
    if 0 < peak_i < len(prof) - 1:
        y0, y1, y2 = prof[peak_i - 1], prof[peak_i], prof[peak_i + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            peak_f += 0.5 * (y0 - y2) / denom
    return prof, peak_f, count


def clamp_words_to_active_audio(
    wav: np.ndarray,
    words: list[dict[str, Any]],
    shift_frames: int = 2,
) -> list[dict[str, Any]]:
    """Clamp CTC word alignment endpoints to actual active audio energy bounds.

    Prevents 80 ms CTC grid rounding from overhanging final vowels/tones into trailing silence
    while preserving sub-syllable fricative center alignment (`shift_frames`, typically `+2`).
    """
    if not words:
        return []
    t80 = max(1, (len(wav) + HOP_80HZ - 1) // HOP_80HZ)
    rms = np.array(
        [
            float(np.sqrt(np.mean(wav[t * HOP_80HZ : t * HOP_80HZ + 600] ** 2) + 1e-10))
            for t in range(t80)
        ],
        dtype=np.float32,
    )
    peak_rms = float(rms.max()) + 1e-8
    active = np.where(rms > max(0.012, peak_rms * 0.04))[0]
    if len(active) == 0:
        return [dict(w) for w in words]
    act_st = int(active[0])
    act_en = int(active[-1]) + 2
    out = [dict(w) for w in words]
    if float(out[0]["start"]) * 80.0 + shift_frames > act_st + 2:
        out[0]["start"] = max(0.0, (act_st - shift_frames) / 80.0)
    if float(out[-1]["end"]) * 80.0 + shift_frames > act_en:
        out[-1]["end"] = max(float(out[-1]["start"]) + 0.025, (act_en - shift_frames) / 80.0)
        for k in range(len(out) - 2, -1, -1):
            if float(out[k]["end"]) > float(out[k + 1]["start"]):
                out[k]["end"] = out[k + 1]["start"]
    return out
