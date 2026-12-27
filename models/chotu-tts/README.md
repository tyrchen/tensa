# `tensa-chotu-tts` — Pure-Rust GPU Chotu-TTS v0.3

Strictly upstream-compatible pure-Rust implementation of **Chotu-TTS v0.3** (`KingNish24/chotu-tts`) on `tensa` (Apple Metal & NVIDIA CUDA), covering:

- **`ChotuV03Predictor`** (`50` state tensors): 4-loop weight-tied **XSA-SWA** encoder & FiLM decoder with 2 pinned NoPE attention sinks, half-split RoPE, SwiGLU FFN, duration head, and 6-feature phoneme-to-frame expansion (`vocab_size = 179`, 80 Hz native).
- **`ChotuV03Vocoder`** (`59` state tensors): Causal dilated ConvNeXt-FiLM backbone (pure-GPU 7-tap depthwise conv + unfolded GEMM stem) + closed-form band-limited glottal impulse + minimum-phase mel-cepstral envelope + 5-band aperiodic noise + differentiable 512-pt `rfft`/`irfft` + Sqrt-Hann OLA (`24 kHz`).
- **Bit-exact upstream parity**: Loads official `chotu_tts_v0_3.pt` (converted to `.safetensors`) with exact duration match (`durs_exact = true`), `max_lf0_diff < 1e-6`, and waveform correlation `> 0.999999`.
- **Zero-diff bilingual expansion**: Official `vocab.json` (`179` tokens) already includes Mandarin IPA symbols and tone arrows (`→ ↗ ↓ ↘`). Expanding `voice_table` for additional speakers leaves the exported streaming INT8-MIN ONNX graph shape and `< 1.00 MB` footprint unchanged (voices live externally in `voices/*.bin`).
- **3-stage training + Lance datasets**:
  - `pack-lance`: Pure-Rust 80 Hz feature extraction (`mcep[48]`, `bap[5]`, `log_f0`, `voicing`, `energy`) using **two-pass utterance-anchored YIN (CMNDF)** with optional spectral voicing gating (`--spectral-voicing-gate true`), optional teacher feature distillation (`--teacher-features` for exact lossless `mcep/bap/log_f0/voicing/energy/latent` transfer from a pretrained checkpoint), and fixed energy normalization (`--energy-mean`/`--energy-std`), stored in columnar Lance format.
  - `train --stage 1|2|3`: Stage 1 (duration path), Stage 2 (acoustic decoder with direct Mel-weighted spectral envelope L1 `--w-env`, temporal-delta envelope L1 `--w-denv`, dedicated low-order cepstral `c0..c5` `delta_std_loss` `--w-low-mcep`, bounded non-teacher latent regularization `--w-latent-non-teacher`, and teacher latent distillation), Stage 3 (optional end-to-end predictor + vocoder with HiFi-GAN MPD/MRD bounded LSGAN + unnormalized `peak = 1.0` 80-band Mel / center-padded Multi-Res STFT + WeSpeaker WSS + optional UTMOS22 evaluation, supporting `--freeze-vocoder`, `--balanced-lang`, and `--detach-lf0 true`).
  - Note on bilingual capacity & frozen vocoder: The official pretrained `ChotuV03Vocoder` generalizes across Mandarin and English without fine-tuning (`mcep` `c0..c2` accuracy is the primary determinant of metallic-free timbre). Keeping the speaker budget compact (e.g., 8 official EN voices + 2 flagship ZH voices = `10` speakers) inside the 16-dim `dec_film` bottleneck and training Stage 2 with `--w-env 1.5 --w-denv 0.75 --w-low-mcep 3.5` matches single-speaker Chinese fidelity while preserving full English quality.
  - Drop-in export bridge ([scripts/export_to_upstream_pt.py](scripts/export_to_upstream_pt.py)) back into upstream `training/export_onnx.py` for streaming INT8 (`1.25 MB` official `int8_mm` default, or `0.992 MB` `int8_min`) ONNX (`~200× RT` on CPU).

## Quickstart

```bash
# Gate-3 self-contained smoke test (data hygiene, Stage 1/3 autograd, safetensors round-trip)
cargo run --release -p tensa-chotu-tts -- smoke-test

# PyTorch forward parity check against official chotu_tts_v0_3.safetensors
cargo run --release -p tensa-chotu-tts -- parity \
  --weights chotu_tts_v0_3.safetensors \
  --golden golden.json

# Pack an aligned bilingual JSONL manifest into a columnar Lance dataset
cargo run --release -p tensa-chotu-tts -- pack-lance \
  --manifest bilingual_manifest.jsonl \
  --out-lance chotu_v03_bilingual.lance \
  --spectral-voicing-gate true

# Stage 1: duration path (10 speakers = 8 official EN + 2 flagship ZH)
cargo run --release -p tensa-chotu-tts -- train \
  --lance chotu_v03_bilingual.lance \
  --stage 1 --steps 3000 --batch-size 16 --crop-frames 96 --num-speakers 10 \
  --balanced-lang true \
  --init-weights chotu_tts_v0_3_init10.safetensors \
  --out-dir runs/s1

# Stage 2: full predictor adaptation with frozen pretrained vocoder
cargo run --release -p tensa-chotu-tts -- train \
  --lance chotu_v03_bilingual.lance \
  --stage 2 --steps 20000 --batch-size 16 --crop-frames 96 --num-speakers 10 \
  --lr 8e-5 --balanced-lang true --unfreeze-all true \
  --w-env 1.5 --w-denv 0.75 --w-low-mcep 3.5 --w-latent-non-teacher 0.02 \
  --init-weights runs/s1/checkpoints/v03_s1_latest.safetensors \
  --out-dir runs/s2
```

## Verified Parity & Drop-In Export

| Check | Measured Result |
| --- | --- |
| Official `chotu_tts_v0_3.pt` PyTorch parity (56,100 samples) | `durs_exact = true`, `max_lf0_diff = 9.54e-7`, `max_wav_diff = 7.55e-4`, `wav_corr = 0.99999984` |
| Gate-3 `smoke-test` (Apple M5 Pro Metal 4.1 vs NVIDIA T4 CUDA 13.0) | `s1_loss = 2.414830`, `s3_loss = 32.48909` (matching to `1e-6`) |
| Exported `chotu_v0_3_stream_int8.onnx` (official `int8_mm` default) | `1.25 MB`, 10 external `voices/*.bin` (`896 B` each), 0-byte `vocab.json` diff, **`177–240×` RT**, `TTFA = 2.3–3.4 ms` |
| Exported `chotu_v0_3_stream_int8_min.onnx` (sub-1 MB tier) | `992,497 bytes (0.992 MB)`, **`178–219×` RT**, `TTFA = 2.3–2.4 ms` |
