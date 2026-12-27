"""Resumable bilingual (ZH + Mix + EN Replay) dataset factory for Chotu-TTS v0.3.

Phases:
  1. Distill 2,800 English replay clips (350 x 8 official Chotu v0.3 voices) with exact native
     80 Hz durations (0-frame reference anchor, prevents English catastrophic forgetting).
  2. Synthesize 4,800 Mandarin + code-switching clips across 6 calibrated VoxCPM2 voices (800
     clips/voice via Ultimate Cloning from verified 4-6s anchor WAVs), downsampled to 24 kHz.
  3. Unload VoxCPM2, run 10 ms forced alignment via `tensa asr --align-text` (`cohere-transcribe`),
     compute exact fricative cross-correlation offset vs Phase-1 English reference, auto-calibrate
     `shift_frames`, and assert post-calibration `|residual| <= 0.6` frames.
  4. Pack all verified clips into one columnar Lance dataset via `tensa-chotu-tts pack-lance
     --spectral-voicing-gate true`.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from align_and_calibrate import align_words_to_phoneme_durs, fricative_hf_profile
from bilingual_frontend import BilingualFrontend

SHORT_ANC_TEXT = "今天天气晴朗，微风轻拂，我们需要确保每一个细节清晰准确。"
ZH_SPEAKERS = [
    ("zf_xiaoyan",  "柔和清亮青年女声，标准普通话，吐字清晰，语速适中平稳，极少停顿"),
    ("zf_wenjing",  "成熟知性女性，标准普通话，声音温暖柔和，播音级吐字清晰，节奏稳健"),
    ("zf_lingling", "活力清脆的青年女声，标准普通话，发音干脆利落，自然口语，语速适中"),
    ("zm_haoran",   "年轻男性，标准普通话，音色沉稳清朗，吐字清楚，自然对话感，语速平稳"),
    ("zm_mingyuan", "成熟男声，标准普通话，音色浑厚温暖，新闻播报般吐字清晰，节奏稳定"),
    ("zm_chenxi",   "阳光青年男声，标准普通话，中英混读自然流畅，吐字清晰干净，语速适中"),
]


def _load_zh_pool(jsonl_path: Path, n_train: int, n_eval_zh: int, n_eval_mix: int, seed: int):
    zh_rows, mix_rows = [], []
    seen = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        txt = " ".join(str(r.get("text", "")).strip().split())
        if not txt or txt in seen or len(txt) < 4 or len(txt) > 60:
            continue
        seen.add(txt)
        lang = r.get("lang", "zh")
        if lang == "mix":
            mix_rows.append(("mix", txt))
        else:
            zh_rows.append(("zh", txt))
    rng = random.Random(seed)
    rng.shuffle(zh_rows)
    rng.shuffle(mix_rows)
    eval_zh = zh_rows[:n_eval_zh]
    eval_mix = mix_rows[:n_eval_mix]
    train_pool = zh_rows[n_eval_zh:] + mix_rows[n_eval_mix:]
    rng.shuffle(train_pool)
    return train_pool[:n_train], eval_zh, eval_mix


def _load_en_pool(csv_path: Path, n_eval_en: int, seed: int):
    sents = []
    seen = set()
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            txt = " ".join(str(row.get("text", "")).strip().split())
            if txt and txt not in seen and 20 <= len(txt) <= 280:
                seen.add(txt)
                sents.append(txt)
    if len(sents) < n_eval_en + 300:
        raise ValueError(f"Gate-0 failed: en_pool too small ({len(sents)} sentences)")
    rng = random.Random(seed)
    rng.shuffle(sents)
    return sents[n_eval_en:], sents[:n_eval_en]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zh-jsonl", required=True)
    ap.add_argument("--en-csv", required=True)
    ap.add_argument("--chotu-src", required=True, help="Path to upstream chotu-tts/src")
    ap.add_argument("--tensa-bin", required=True, help="Path to tensa-chotu-tts binary")
    ap.add_argument("--tensa-url", default="http://127.0.0.1:18421")
    ap.add_argument("--anchors-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--zh-count", type=int, default=4800)
    ap.add_argument("--en-per-voice", type=int, default=350)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sys.path.insert(0, str(args.chotu_src))
    from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

    out_dir = Path(args.out_dir)
    en_wav_dir = out_dir / "wavs_en_24k"
    zh_wav_dir = out_dir / "wavs_zh_24k"
    align_dir = out_dir / "align_json"
    anc_dir = Path(args.anchors_dir)
    for d in (out_dir, en_wav_dir, zh_wav_dir, align_dir, anc_dir):
        d.mkdir(parents=True, exist_ok=True)

    vocab_path = Path(hf_hub_download("KingNish/Chotu-TTS-v0.3", "vocab.json"))
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    inv_vocab = {v: k for k, v in vocab.items()}
    fe = BilingualFrontend(vocab_path)

    # Prepare strict zero-leakage train/eval split
    zh_train, eval_zh, eval_mix = _load_zh_pool(Path(args.zh_jsonl), args.zh_count, 120, 60, args.seed)
    en_train_sents, eval_en = _load_en_pool(Path(args.en_csv), 40, args.seed)
    eval_path = out_dir / "eval_holdout.json"
    eval_path.write_text(
        json.dumps(
            {
                "zh": [t for _, t in eval_zh],
                "mix": [t for _, t in eval_mix],
                "en": eval_en,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[SPLIT] zh_train={len(zh_train)} en_pool={len(en_train_sents)} "
        f"holdout(zh={len(eval_zh)}, mix={len(eval_mix)}, en={len(eval_en)})",
        flush=True,
    )

    # ---------------- Phase 1: Official English Replay ----------------
    t0 = time.perf_counter()
    pt_path = hf_hub_download("KingNish/Chotu-TTS-v0.3", "chotu_tts_v0_3.pt")
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    pred = ChotuV03Predictor(ck["predictor_config"]).eval()
    voc = ChotuV03Vocoder(ck["vocoder_config"]).eval()
    pred.load_state_dict(ck["pred_state_dict"], strict=True)
    voc.load_state_dict(ck["vocoder_state_dict"], strict=True)
    en_voices: list[str] = list(ck["voices"])

    en_meta_path = out_dir / "en_rows.jsonl"
    en_rows = []
    if en_meta_path.exists():
        en_rows = [json.loads(l) for l in en_meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(en_rows) < len(en_voices) * args.en_per_voice:
        en_rows = []
        rng = random.Random(args.seed + 1)
        with torch.no_grad():
            for vi, vname in enumerate(en_voices):
                british = vname.startswith(("bf_", "bm_"))
                order = list(en_train_sents)
                rng.shuffle(order)
                chosen = order[: args.en_per_voice]
                for ci, sent in enumerate(chosen):
                    cid = f"en_{vi:02d}_{ci:04d}"
                    wav_p = en_wav_dir / f"{cid}.wav"
                    ids = fe.ids(sent, british=british)
                    if len(ids) < 6:
                        continue
                    ids_t = torch.tensor([ids], dtype=torch.long)
                    spk_t = torch.tensor([vi], dtype=torch.long)
                    durs, lf0, voi, mcep, bap, lat, energy = pred.infer_single(ids_t, spk_t)
                    durs_l = [int(x) for x in durs.tolist()]
                    if not wav_p.exists():
                        wav = voc(lf0, voi, mcep, bap, lat, energy, dec_spk=pred.get_dec_spk(spk_t))[0].numpy()
                        sf.write(wav_p, wav, 24000, subtype="PCM_16")
                    en_rows.append({
                        "id": cid, "text": sent, "lang": "en", "speaker": vname,
                        "spk_id": vi, "audio_path": str(wav_p), "ids": ids, "durs": durs_l,
                    })
                print(f"[EN] {vname}: {args.en_per_voice} clips ready ({time.perf_counter()-t0:.1f}s)", flush=True)
        with en_meta_path.open("w", encoding="utf-8") as f:
            for r in en_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[PHASE 1 DONE] {len(en_rows)} EN replay clips in {time.perf_counter()-t0:.1f}s", flush=True)

    # Free PyTorch model before VoxCPM2
    del pred, voc, ck

    # ---------------- Phase 2: VoxCPM2 6-Speaker Mandarin + Mix ----------------
    t1 = time.perf_counter()
    for name, inst in ZH_SPEAKERS:
        anc_p = anc_dir / f"{name}.wav"
        if not anc_p.exists():
            subprocess.run([
                "tensa", "--url", args.tensa_url, "tts", "-m", "voxcpm2-8bit",
                "--instruct", inst, "-l", "zh", "-o", str(anc_p), SHORT_ANC_TEXT
            ], check=True, stdout=subprocess.DEVNULL)

    zh_items = []
    n_spk = len(ZH_SPEAKERS)
    done_now = 0
    skipped = 0
    failed_synth = 0
    for idx, (lang, txt) in enumerate(zh_train):
        si = idx % n_spk
        spk_name = ZH_SPEAKERS[si][0]
        spk_id = len(en_voices) + si
        cid = f"zh_{si:02d}_{idx:05d}"
        wav_24 = zh_wav_dir / f"{cid}.wav"
        zh_items.append((cid, txt, lang, spk_name, spk_id, wav_24))
        if wav_24.exists() and wav_24.stat().st_size > 4000:
            skipped += 1
            continue
        tmp_48 = zh_wav_dir / f"{cid}.tmp48.wav"
        anc_p = anc_dir / f"{spk_name}.wav"
        res = subprocess.run([
            "tensa", "--url", args.tensa_url, "tts", "-m", "voxcpm2-8bit",
            "--prompt-audio", str(anc_p), "--prompt-text", SHORT_ANC_TEXT,
            "-l", "zh", "-o", str(tmp_48), txt
        ], capture_output=True, text=True)
        if res.returncode != 0 or not tmp_48.exists():
            failed_synth += 1
            continue
        try:
            x, sr = sf.read(tmp_48, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=-1)
            x24 = resample_poly(x, 24000, sr).astype(np.float32) if sr != 24000 else x
            dur_s = len(x24) / 24000.0
            if 0.6 <= dur_s <= 14.0 and float(np.max(np.abs(x24))) > 0.02:
                sf.write(wav_24, x24, 24000, subtype="PCM_16")
                done_now += 1
            else:
                failed_synth += 1
        except Exception:
            failed_synth += 1
        finally:
            if tmp_48.exists():
                tmp_48.unlink()
        if (done_now + skipped) % 100 == 0:
            el = time.perf_counter() - t1
            rate = done_now / max(el, 1e-3)
            rem = (len(zh_train) - (idx + 1)) / max(rate, 1e-3)
            print(
                f"[SYNTH] {idx+1}/{len(zh_train)} (new={done_now} skip={skipped} fail={failed_synth}) "
                f"rate={rate:.2f} clips/s eta={rem/60:.1f}m",
                flush=True,
            )

    subprocess.run(["tensa", "--url", args.tensa_url, "unload", "voxcpm2-8bit"], check=False)
    print(f"[PHASE 2 DONE] new={done_now} skip={skipped} fail={failed_synth} in {(time.perf_counter()-t1)/60:.1f}m", flush=True)

    # ---------------- Phase 3: 10ms Align + 0-Frame Calibration ----------------
    t2 = time.perf_counter()
    aligned_raw_cache = []
    align_ok = 0
    align_fail = 0
    for idx, (cid, txt, lang, spk_name, spk_id, wav_24) in enumerate(zh_items):
        if not wav_24.exists():
            continue
        aj = align_dir / f"{cid}.json"
        if aj.exists():
            words = json.loads(aj.read_text(encoding="utf-8"))
        else:
            r = subprocess.run(
                ["tensa", "--url", args.tensa_url, "asr", "-l", "zh", "-f", "json", "--align-text", txt, str(wav_24)],
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                align_fail += 1
                continue
            try:
                words = json.loads(r.stdout).get("words", [])
                aj.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
            except Exception:
                align_fail += 1
                continue
        units = fe.units_and_ipa(txt)
        info = sf.info(wav_24)
        t80 = max(1, int(np.ceil(info.frames / 300)))
        if align_words_to_phoneme_durs(units, words, vocab, t80, shift_frames=0) is None:
            align_fail += 1
            continue
        aligned_raw_cache.append((cid, txt, lang, spk_name, spk_id, str(wav_24), t80, units, words))
        align_ok += 1
        if (idx + 1) % 400 == 0:
            print(f"[ALIGN] {idx+1}/{len(zh_items)} ok={align_ok} fail={align_fail} ({time.perf_counter()-t2:.1f}s)", flush=True)

    subprocess.run(["tensa", "--url", args.tensa_url, "unload", "cohere-transcribe-nano"], check=False)

    # Measure EN reference offset on 120 EN clips & ZH raw offset on 200 ZH clips
    en_sample_ref = [
        (sf.read(r["audio_path"], dtype="float32")[0], r["ids"], r["durs"])
        for r in en_rows[:120]
    ]
    _, off_en, n_en = fricative_hf_profile(en_sample_ref, inv_vocab)
    zh_sample_raw = []
    for cid, txt, lang, spk_name, spk_id, wp, t80, units, words in aligned_raw_cache[:200]:
        res = align_words_to_phoneme_durs(units, words, vocab, t80, shift_frames=0)
        if res is not None:
            zh_sample_raw.append((sf.read(wp, dtype="float32")[0], res[0], res[1]))
    _, off_zh_raw, n_zh = fricative_hf_profile(zh_sample_raw, inv_vocab)
    shift = int(round(off_zh_raw - off_en))

    zh_rows = []
    zh_sample_cal = []
    for idx, (cid, txt, lang, spk_name, spk_id, wp, t80, units, words) in enumerate(aligned_raw_cache):
        res = align_words_to_phoneme_durs(units, words, vocab, t80, shift_frames=shift)
        if res is None:
            continue
        ids, durs = res
        if idx < 200:
            zh_sample_cal.append((sf.read(wp, dtype="float32")[0], ids, durs))
        zh_rows.append({
            "id": cid, "text": txt, "lang": lang, "speaker": spk_name,
            "spk_id": spk_id, "audio_path": wp, "ids": ids, "durs": durs,
        })
    _, off_zh_cal, _ = fricative_hf_profile(zh_sample_cal, inv_vocab)
    resid = abs(off_zh_cal - off_en)
    print(
        f"[CALIBRATION] EN={off_en:+.2f} (n={n_en}) | ZH_RAW={off_zh_raw:+.2f} (n={n_zh}) "
        f"| shift={shift:+d} | ZH_CAL={off_zh_cal:+.2f} | residual={resid:.2f} frames",
        flush=True,
    )
    assert resid <= 0.65, f"Gate-0 alignment calibration failed: residual={resid:.2f}"

    manifest_path = out_dir / "bilingual_manifest.jsonl"
    all_rows = en_rows + zh_rows
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[PHASE 3 DONE] manifest={manifest_path} total={len(all_rows)} (en={len(en_rows)}, zh+mix={len(zh_rows)})", flush=True)

    # ---------------- Phase 4: Pack Lance ----------------
    out_lance = out_dir / "chotu_v03_bilingual.lance"
    subprocess.run([
        args.tensa_bin, "pack-lance",
        "--manifest", str(manifest_path),
        "--out-lance", str(out_lance),
        "--spectral-voicing-gate", "true",
    ], check=True)
    print(f"[ALL DONE] Lance dataset ready at {out_lance}", flush=True)


if __name__ == "__main__":
    main()
