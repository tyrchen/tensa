"""True phoneme-level neural CTC Viterbi forced aligner for bilingual Chotu-TTS v0.3.

Uses `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (which natively models Mandarin Chinese `cmn`
initials, aspirated stops/affricates, apical vowels, diphthongs, codas, and English IPA at
20 ms / 50 Hz resolution) to align EVERY individual phoneme of `BilingualFrontend.phonemes()`
directly against the waveform, eliminating character-level CTC jitter and heuristic duration
splitting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

FS = 24_000
HOP_80HZ = 300
TONE_SYMS = frozenset("→↗↓↘")
STRESS_SYMS = frozenset("ˈˌ")
PUNCT_SYMS = frozenset(",.?!;:—…()“”\"")
VOWEL_SYMS = frozenset("aeiouyɑɐɒæəɚɛɜɨɪɯøœɤʊʌAIOQSWYᵊᵻ")


@dataclass
class AlignAtom:
    """One acoustic alignment unit mapping back to 1..N Chotu vocab token IDs."""

    chotu_syms: list[str]
    chotu_ids: list[int]
    espeak_ids: list[int]  # empty => silence / pause atom (uses CTC blank)
    is_pause: bool = False
    is_space: bool = False


def _build_espeak_groups(espeak_vocab: dict[str, int]) -> dict[str, list[int]]:
    """Map every Chotu IPA symbol / digraph to its matching espeak-CTC emission class."""

    def ids_matching(exact: tuple[str, ...] = (), prefixes: tuple[str, ...] = ()) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for k, idx in espeak_vocab.items():
            if idx <= 3:
                continue
            if k in exact or any(k.startswith(p) for p in prefixes):
                if idx not in seen:
                    seen.add(idx)
                    out.append(idx)
        return out

    groups: dict[str, list[int]] = {
        # --- Mandarin & English consonants (including aspirated digraphs) ---
        "p": ids_matching(("p", "pː", "pʲ", "b")),
        "pʰ": ids_matching(("ph", "pʰ", "p")),
        "t": ids_matching(("t", "tː", "tʲ", "t̪", "d")),
        "tʰ": ids_matching(("th", "tʰ", "t")),
        "k": ids_matching(("k", "kː", "kʲ", "ɡ")),
        "kʰ": ids_matching(("kh", "kʰ", "kʰː", "k", "x")),
        "b": ids_matching(("b", "bː", "bʲ", "p")),
        "d": ids_matching(("d", "dː", "dʲ", "d̪", "t")),
        "ɡ": ids_matching(("ɡ", "ɡː", "ɡʲ", "k")),
        "f": ids_matching(("f", "fʲ", "v")),
        "v": ids_matching(("v", "vʲ", "f", "ʋ")),
        "s": ids_matching(("s", "s̪", "sʲ", "s̪ː")),
        "z": ids_matching(("z", "s", "dzː")),
        "ʂ": ids_matching(("ʂ", "s.", "ʂʲ", "ʃ")),
        "ɕ": ids_matching(("ɕ", "ɕʲ", "ʃ", "sʲ", "ç")),
        "ʃ": ids_matching(("ʃ", "ʂ", "ɕ", "s.")),
        "ʒ": ids_matching(("ʒ", "ʒʲ", "ʑ", "ʐ", "ʃ")),
        "x": ids_matching(("x", "xʲ", "h", "χ", "kʰ")),
        "h": ids_matching(("h", "x", "ħ")),
        "θ": ids_matching(("θ", "s", "f")),
        "ð": ids_matching(("ð", "d", "z")),
        "m": ids_matching(("m", "mʲ")),
        "n": ids_matching(("n", "nʲ", "n̩", "ɲ")),
        "ŋ": ids_matching(("ŋ", "n"), ("onɡ",)),
        "l": ids_matching(("l", "lː", "l̩", "ɫ", "ɭ", "ʎ")),
        "ɹ": ids_matching(("ɹ", "r", "ɻ", "ʐ", "ɾ", "ɚ")),
        "ɻ": ids_matching(("ɻ", "ʐ", "ɹ", "r", "ɚ"), ("ər",)),
        "w": ids_matching(("w", "u", "u5", "u2", "uɜ", "v"), ("uo", "ua", "ue", "uə")),
        "j": ids_matching(("j", "i", "i5", "i2", "iɜ", "ʝ"), ("iɛ", "iɑ", "io", "ja", "ju")),
        "ɥ": ids_matching(("y", "y5", "y2", "yɜ", "j", "w"), ("yɛ", "yə", "yu", "yæ")),
        "ʦ": ids_matching(("ts", "tsʲ", "tsː", "s")),
        "ʦʰ": ids_matching(("tsh", "ts", "s")),
        "ʨ": ids_matching(("tɕ", "tɕʲ", "dʑ", "tʃ", "ɕ")),
        "ʨʰ": ids_matching(("tɕh", "tɕ", "tʃʰ", "ɕ")),
        "ꭧ": ids_matching(("ts.", "tʃ", "ʈ", "ʂ")),
        "ꭧʰ": ids_matching(("ts.h", "tʃʰ", "ʈʰ", "ts.", "ʂ")),
        "ʧ": ids_matching(("tʃ", "tʃʰ", "tʃː", "tS", "tɕ")),
        "ʤ": ids_matching(("dʒ", "dʒː", "dʒʲ", "dZ", "dʑ")),
        "T": ids_matching(("ɾ", "t", "d")),
        "D": ids_matching(("ɾ", "d", "t")),
        # --- Vowels & Diphthongs (matching Mandarin toned variants + English) ---
        "a": ids_matching(("a", "aː", "ɑ", "ɑː", "ɐ", "æ", "ä"), ("a", "ɑ")),
        "ɑ": ids_matching(("ɑ", "ɑː", "a", "aː", "ɒ", "ɔ"), ("ɑ", "a")),
        "æ": ids_matching(("æ", "æː", "ɛ", "a"), ("æ", "a")),
        "e": ids_matching(("e", "eː", "e̞", "ɛ", "eɪ"), ("ei", "e")),
        "ɛ": ids_matching(("ɛ", "ɛː", "e", "æ"), ("iɛ", "yɛ", "ɛ", "e")),
        "ə": ids_matching(("ə", "ɐ", "ɜ", "ʌ", "ɤ"), ("ə", "uə", "yə")),
        "ɤ": ids_matching(("ə", "əɜ", "ə5", "ə2", "ə1", "ə4", "ʌ", "o", "o5", "oɜ", "ɵ", "ɯ")),
        "ɜ": ids_matching(("ɜ", "ɜː", "ə", "ɚ"), ("ər", "ə")),
        "ɚ": ids_matching(("ɚ", "ɜ", "ɹ", "ɻ"), ("ər",)),
        "i": ids_matching(("i", "iː", "ɪ"), ("i", "ei", "ai")),
        "ɪ": ids_matching(("ɪ", "ɪː", "i", "ᵻ", "e")),
        "ɨ": ids_matching(("ɨ", "ɨː", "i.", "i.5", "i.2", "i.ɜ", "i.1", "i.4", "i̪5", "i̪2", "i̪ɜ", "i̪1", "i̪4", "i", "ə")),
        "o": ids_matching(("o", "oː", "o̞", "ɔ", "oʊ"), ("o", "uo", "ou", "io")),
        "ɔ": ids_matching(("ɔ", "ɔː", "o", "ɑ", "ɒ"), ("ɔ", "o")),
        "u": ids_matching(("u", "uː", "ʊ", "u."), ("u", "ou", "ɑu")),
        "ʊ": ids_matching(("ʊ", "ʊː", "u", "o"), ("u", "onɡ")),
        "y": ids_matching(("y", "yː", "i", "u"), ("y",)),
        "ʌ": ids_matching(("ʌ", "ə", "ɐ", "a", "ɑ")),
        # Kokoro compact English diphthong symbols
        "A": ids_matching(("eɪ", "e", "eː", "ɛ", "i"), ("ei",)),
        "I": ids_matching(("aɪ", "ai", "a", "ɑ", "i"), ("ai",)),
        "O": ids_matching(("oʊ", "əʊ", "o", "oː", "ɔ"), ("ou", "o")),
        "W": ids_matching(("aʊ", "au", "a", "ɑ", "u"), ("ɑu",)),
        "Q": ids_matching(("ɔɪ", "oɪ", "ɔ", "o", "i")),
        "ᵊ": ids_matching(("ə", "ɐ", "ɪ", "əl")),
        "ᵻ": ids_matching(("ᵻ", "ɪ", "ə", "i")),
    }
    return groups


def _tokenize_to_atoms(
    ipa: str,
    chotu_vocab: dict[str, int],
    espeak_groups: dict[str, list[int]],
) -> list[AlignAtom]:
    """Convert a Chotu IPA string into acoustic AlignAtoms (reversibly matching `fe.ids()`)."""
    raw_syms = [c for c in ipa if c in chotu_vocab]
    atoms: list[AlignAtom] = [AlignAtom(["<bos>"], [0], [], is_pause=True)]
    i = 0
    n = len(raw_syms)
    while i < n:
        c = raw_syms[i]
        if c == " ":
            atoms.append(AlignAtom([" "], [chotu_vocab[" "]], [], is_pause=True, is_space=True))
            i += 1
            continue
        if c in PUNCT_SYMS:
            atoms.append(AlignAtom([c], [chotu_vocab[c]], [], is_pause=True))
            i += 1
            continue
        # Stress mark ˈ/ˌ attaches to the following phoneme!
        prefix_syms: list[str] = []
        while i < n and raw_syms[i] in STRESS_SYMS:
            prefix_syms.append(raw_syms[i])
            i += 1
        if i >= n:
            if prefix_syms:
                atoms[-1].chotu_syms.extend(prefix_syms)
                atoms[-1].chotu_ids.extend(chotu_vocab[s] for s in prefix_syms)
            break
        c = raw_syms[i]
        # Aspirated Mandarin digraph (e.g. pʰ, tʰ, kʰ, ʨʰ, ʦʰ, ꭧʰ)
        if i + 1 < n and raw_syms[i + 1] == "ʰ" and f"{c}ʰ" in espeak_groups:
            syms = prefix_syms + [c, "ʰ"]
            e_ids = espeak_groups[f"{c}ʰ"]
            i += 2
        else:
            syms = prefix_syms + [c]
            e_ids = espeak_groups.get(c, [])
            i += 1
        # Attach immediately following Mandarin tone arrow (→ ↗ ↓ ↘) to the vowel atom!
        while i < n and raw_syms[i] in TONE_SYMS:
            syms.append(raw_syms[i])
            i += 1
        atoms.append(AlignAtom(syms, [chotu_vocab[s] for s in syms], e_ids, is_pause=False))
    atoms.append(AlignAtom(["<eos>"], [0], [], is_pause=True))
    return atoms


def _alloc_atom_durs(syms: list[str], total_frames: int) -> list[int]:
    """Split an atom's acoustic frame span across its 1..3 Chotu tokens (e.g. ˈ + vowel + tone)."""
    n = len(syms)
    if n == 1:
        return [max(1, total_frames)]
    if total_frames <= n:
        return [1] * n
    weights = []
    for s in syms:
        if s in STRESS_SYMS:
            weights.append(0.7)
        elif s == "ʰ":
            weights.append(0.8)
        elif s in TONE_SYMS:
            weights.append(1.5)
        elif s in VOWEL_SYMS:
            weights.append(3.0)
        else:
            weights.append(1.6)
    w = np.array(weights, dtype=np.float64)
    raw = w / w.sum() * float(total_frames)
    durs = np.maximum(1, np.floor(raw).astype(np.int64))
    rem = int(total_frames - int(durs.sum()))
    if rem > 0:
        order = np.argsort(-(raw - durs))
        for k in range(rem):
            durs[order[k % n]] += 1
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


class NeuralPhonemeAligner:
    """50 Hz neural IPA CTC Viterbi forced aligner -> exact 80 Hz Chotu phoneme durations."""

    def __init__(self, chotu_vocab_path: str | Path, device: str | None = None) -> None:
        import json

        self.chotu_vocab: dict[str, int] = json.loads(Path(chotu_vocab_path).read_text(encoding="utf-8"))
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        mid = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
        self.feat_ext = Wav2Vec2FeatureExtractor.from_pretrained(mid)
        self.model = Wav2Vec2ForCTC.from_pretrained(mid).to(self.device).eval()
        vocab_file = hf_hub_download(mid, "vocab.json")
        self.espeak_vocab: dict[str, int] = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
        self.blank_id: int = int(self.model.config.pad_token_id or 0)
        self.espeak_groups = _build_espeak_groups(self.espeak_vocab)

    @torch.no_grad()
    def _log_probs_50hz(self, wav_24k: np.ndarray) -> np.ndarray:
        wav_16k = resample_poly(wav_24k.astype(np.float32), 2, 3).astype(np.float32)
        inp = self.feat_ext(wav_16k, sampling_rate=16_000, return_tensors="pt").input_values.to(self.device)
        logits = self.model(inp).logits[0]  # [T50, V]
        logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        return logp

    def align_ipa(
        self,
        wav_24k: np.ndarray,
        ipa: str,
        shift_frames: int = 0,
    ) -> tuple[list[int], list[int]] | None:
        """Align `ipa` to `wav_24k` at 80 Hz, returning `(ids, durs)` with `sum(durs) == t80`."""
        t80 = max(1, int(math.ceil(len(wav_24k) / HOP_80HZ)))
        atoms = _tokenize_to_atoms(ipa, self.chotu_vocab, self.espeak_groups)
        total_chotu_tokens = sum(len(a.chotu_ids) for a in atoms)
        if total_chotu_tokens < 4 or total_chotu_tokens > t80:
            return None

        # Non-pause acoustic atoms enter CTC Viterbi; pause atoms sit between them and absorb blanks!
        acoustic_indices = [idx for idx, a in enumerate(atoms) if not a.is_pause and a.espeak_ids]
        m = len(acoustic_indices)
        if m == 0:
            return None

        logp = self._log_probs_50hz(wav_24k)  # [T50, V]
        t50 = logp.shape[0]
        if t50 < m:
            return None

        # Precompute per-acoustic-atom emission log-prob: logsumexp over its espeak equivalence class.
        blank_lp = logp[:, self.blank_id]  # [T50]
        emit_lp = np.empty((m, t50), dtype=np.float32)
        for j, a_idx in enumerate(acoustic_indices):
            e_ids = atoms[a_idx].espeak_ids
            if len(e_ids) == 1:
                emit_lp[j] = logp[:, e_ids[0]]
            else:
                sub = logp[:, e_ids]
                mx = sub.max(axis=1)
                emit_lp[j] = mx + np.log(np.exp(sub - mx[:, None]).sum(axis=1) + 1e-12)

        # Standard CTC Viterbi over expanded state sequence S = [b, a0, b, a1, ..., a_{m-1}, b]
        # Length L = 2*m + 1; even states = blank, odd states 2*j+1 = acoustic atom j.
        L = 2 * m + 1
        neg_inf = -1e9
        dp = np.full((t50, L), neg_inf, dtype=np.float32)
        bp = np.zeros((t50, L), dtype=np.int16)

        dp[0, 0] = blank_lp[0]
        dp[0, 1] = emit_lp[0, 0]

        for t in range(1, t50):
            prev = dp[t - 1]
            # Vectorized transition for all L states
            stay = prev.copy()
            step1 = np.full(L, neg_inf, dtype=np.float32)
            step1[1:] = prev[:-1]
            step2 = np.full(L, neg_inf, dtype=np.float32)
            # Only odd states >= 3 can skip the intermediate blank (standard CTC rule)
            step2[3::2] = prev[1:-2:2]

            best = stay
            src = np.arange(L, dtype=np.int16)
            m1 = step1 > best
            best = np.where(m1, step1, best)
            src = np.where(m1, np.maximum(0, np.arange(L, dtype=np.int16) - 1), src)
            m2 = step2 > best
            best = np.where(m2, step2, best)
            src = np.where(m2, np.maximum(0, np.arange(L, dtype=np.int16) - 2), src)

            em = np.empty(L, dtype=np.float32)
            em[0::2] = blank_lp[t]
            em[1::2] = emit_lp[:, t]
            dp[t] = best + em
            bp[t] = src

        end_state = L - 1 if dp[t50 - 1, L - 1] >= dp[t50 - 1, L - 2] else L - 2
        if dp[t50 - 1, end_state] <= neg_inf * 0.5:
            return None

        path = np.empty(t50, dtype=np.int32)
        s = end_state
        for t in range(t50 - 1, -1, -1):
            path[t] = s
            s = int(bp[t, s])

        # Extract start & end frame (at 50 Hz) for each acoustic atom j = 0..m-1
        scale_50_to_80 = float(t80) / float(t50)
        ac_spans_80: list[tuple[int, int]] = []
        for j in range(m):
            st_code = 2 * j + 1
            hits = np.nonzero(path == st_code)[0]
            if len(hits) == 0:
                return None
            # CTC peaks are narrow (~1-2 frames); extend each phoneme span cleanly to midpoint
            # of its blank gap ONLY when there is no pause atom between j and j+1.
            s50 = int(hits[0])
            e50 = int(hits[-1]) + 1
            ac_spans_80.append((s50, e50))

        # Map exact 50 Hz CTC spans -> 80 Hz contiguous boundaries for all atoms (acoustic + pauses)
        atom_durs: list[int] = [1] * len(atoms)
        # Compute 80 Hz center/onset for every acoustic atom
        ac_pos_map = {a_idx: j for j, a_idx in enumerate(acoustic_indices)}

        # Build start/end in 80 Hz for every acoustic atom; absorb inter-phoneme blank into
        # preceding acoustic atom UNLESS a pause/punctuation atom sits between them!
        seg_starts = [0] * len(atoms)
        seg_ends = [0] * len(atoms)

        first_ac_idx = acoustic_indices[0]
        first_s80 = max(1, min(t80 - total_chotu_tokens, int(round(ac_spans_80[0][0] * scale_50_to_80)) + shift_frames))
        # Assign BOS(0)
        seg_starts[0] = 0
        seg_ends[0] = first_s80
        cur_f = first_s80

        for j, a_idx in enumerate(acoustic_indices):
            s50, e50 = ac_spans_80[j]
            st80 = max(cur_f, int(round(s50 * scale_50_to_80)) + shift_frames)
            en80 = max(st80 + len(atoms[a_idx].chotu_ids), int(round(e50 * scale_50_to_80)) + shift_frames)

            # Look ahead to next acoustic atom to claim non-pause inter-phoneme blank cleanly!
            if j + 1 < m:
                nxt_a_idx = acoustic_indices[j + 1]
                nxt_s50, _ = ac_spans_80[j + 1]
                nxt_st80 = max(en80, int(round(nxt_s50 * scale_50_to_80)) + shift_frames)
                between = list(range(a_idx + 1, nxt_a_idx))
                if not between:
                    # Adjacent acoustic phonemes: phoneme j runs continuously until phoneme j+1 starts!
                    en80 = max(en80, nxt_st80)
                    seg_starts[a_idx] = st80
                    seg_ends[a_idx] = en80
                    cur_f = en80
                else:
                    # Pause/punctuation/space atom(s) sit between j and j+1
                    has_punct = any(not atoms[b].is_space for b in between)
                    if has_punct:
                        # Punctuation absorbs the real acoustic silence gap between e50 and nxt_s50!
                        # Give phoneme j a tiny natural release (~2 frames) if gap is large.
                        gap = max(0, nxt_st80 - en80)
                        rel = min(2, max(0, gap - len(between)))
                        en80 += rel
                        seg_starts[a_idx] = st80
                        seg_ends[a_idx] = en80
                        cur_f = en80
                        rem_gap = max(len(between), nxt_st80 - cur_f)
                        # Distribute silence gap across punctuation/pause atoms
                        for bi, b_idx in enumerate(between):
                            if atoms[b_idx].is_space:
                                d = 1
                            elif bi == len(between) - 1:
                                d = max(1, nxt_st80 - cur_f)
                            else:
                                d = max(1, rem_gap // len(between))
                            seg_starts[b_idx] = cur_f
                            seg_ends[b_idx] = cur_f + d
                            cur_f += d
                    else:
                        # Space-only boundary between ZH/EN words: cap space to <= 2 frames,
                        # keeping word-final release on the preceding phoneme!
                        gap = max(0, nxt_st80 - en80)
                        sp_dur = min(2, max(1, gap))
                        en80 = max(en80, nxt_st80 - sp_dur)
                        seg_starts[a_idx] = st80
                        seg_ends[a_idx] = en80
                        cur_f = en80
                        for b_idx in between:
                            seg_starts[b_idx] = cur_f
                            seg_ends[b_idx] = cur_f + sp_dur
                            cur_f += sp_dur
            else:
                # Last acoustic atom before trailing punct/EOS
                seg_starts[a_idx] = st80
                seg_ends[a_idx] = en80
                cur_f = en80
                for b_idx in range(a_idx + 1, len(atoms) - 1):
                    seg_starts[b_idx] = cur_f
                    seg_ends[b_idx] = cur_f + 2
                    cur_f += 2

        # Trailing silence -> EOS(0)
        seg_starts[-1] = min(cur_f, t80 - 1)
        seg_ends[-1] = max(seg_starts[-1] + 1, t80)

        # Acoustic voicing snap at voiceless-consonant -> vowel boundaries (eliminates the ~1-2f
        # CTC emission lag between stop/fricative release and vowel voicing onset).
        from align_and_calibrate import _VOICELESS_INITIALS, _compute_frame_voiced_score

        vscore = _compute_frame_voiced_score(wav_24k, t80)
        for idx in range(1, len(atoms) - 2):
            a_cur, a_nxt = atoms[idx], atoms[idx + 1]
            if a_cur.is_pause or a_nxt.is_pause:
                continue
            cur_vl = all(s in _VOICELESS_INITIALS or s in STRESS_SYMS for s in a_cur.chotu_syms)
            nxt_vw = any(s in VOWEL_SYMS for s in a_nxt.chotu_syms)
            if not (cur_vl and nxt_vw):
                continue
            s0 = seg_starts[idx]
            e1 = seg_ends[idx + 1]
            min_cur = len(a_cur.chotu_ids)
            min_nxt = len(a_nxt.chotu_ids)
            if e1 - s0 <= min_cur + min_nxt:
                continue
            lo = max(s0 + min_cur, seg_ends[idx] - 3)
            hi = min(e1 - min_nxt, seg_ends[idx] + 2)
            # Snap boundary to first voiced frame inside [lo..=hi]
            for c in range(lo, hi + 1):
                if c < len(vscore) and vscore[c] >= 0.5:
                    seg_ends[idx] = c
                    seg_starts[idx + 1] = c
                    break

        ids: list[int] = []
        durs: list[int] = []
        for idx, atom in enumerate(atoms):
            span = max(len(atom.chotu_ids), seg_ends[idx] - seg_starts[idx])
            ids.extend(atom.chotu_ids)
            durs.extend(_alloc_atom_durs(atom.chotu_syms, span))

        if len(ids) > t80:
            return None

        # Exact reconciliation so sum(durs) == t80
        diff = t80 - sum(durs)
        if diff != 0:
            d_arr = np.array(durs, dtype=np.int64)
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
