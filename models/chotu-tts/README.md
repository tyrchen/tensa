# `tensa-chotu-tts` — Pure-Rust GPU Chotu-TTS v0.3

Strictly upstream-compatible pure-Rust implementation of **Chotu-TTS v0.3** (`KingNish24/chotu-tts`) on `tensa` (Apple Metal & NVIDIA CUDA), covering:

- **`ChotuV03Predictor`** (`50` state tensors): 4-loop weight-tied **XSA-SWA** encoder & FiLM decoder with 2 pinned NoPE attention sinks, half-split RoPE, SwiGLU FFN, duration head, and 6-feature phoneme-to-frame expansion (`vocab_size = 179`, 80 Hz native).
- **`ChotuV03Vocoder`** (`59` state tensors): Causal dilated ConvNeXt-FiLM backbone (pure-GPU 7-tap depthwise conv + unfolded GEMM stem) + closed-form band-limited glottal impulse + minimum-phase mel-cepstral envelope + 5-band aperiodic noise + differentiable 512-pt `rfft`/`irfft` + Sqrt-Hann OLA (`24 kHz`).
- **Bit-exact upstream parity**: Loads official `chotu_tts_v0_3.pt` (converted to `.safetensors`) with exact duration match (`durs_exact = true`), `max_lf0_diff < 1e-6`, and waveform correlation `> 0.999999`.
- **Zero-diff bilingual expansion**: Official `vocab.json` (`179` tokens) already includes Mandarin IPA symbols and tone arrows (`→ ↗ ↓ ↘`). Expanding `voice_table` for additional speakers leaves the exported streaming INT8-MIN ONNX graph shape and `< 1.00 MB` footprint unchanged (voices live externally in `voices/*.bin`).
- **3-stage training + Lance datasets**:
  - `pack-lance`: Pure-Rust 80 Hz feature extraction (`mcep[48]`, `bap[5]`, `log_f0`, `voicing`, `energy`) with an optional **spectral-ratio voicing gate** for unvoiced fricatives, stored in columnar Lance format.
  - `train --stage 1|2|3`: Stage 1 (duration path), Stage 2 (acoustic decoder), Stage 3 (end-to-end predictor + vocoder + HiFi-GAN MPD/MRD + Multi-Res STFT/Mel + WeSpeaker WSS + optional UTMOS22 evaluation), with `--detach-lf0 true` to protect tonal F0 contours from GAN/spectral gradient drift.
  - Drop-in export bridge ([scripts/export_to_upstream_pt.py](scripts/export_to_upstream_pt.py)) back into upstream `training/export_onnx.py` for `< 1 MB` streaming INT8 ONNX (`~200× RT` on CPU).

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

# 3-stage training (add `--features cuda` on NVIDIA GPUs)
# Stage 1: duration path
cargo run --release -p tensa-chotu-tts -- train \
  --lance chotu_v03_bilingual.lance \
  --stage 1 --steps 3000 --batch-size 16 --crop-frames 96 --num-speakers 14 \
  --init-weights chotu_tts_v0_3.safetensors \
  --out-dir runs/s1

# Stage 2: full predictor adaptation (unfreeze emb/encoder/voice_table for new languages/speakers)
cargo run --release -p tensa-chotu-tts -- train \
  --lance chotu_v03_bilingual.lance \
  --stage 2 --steps 10000 --batch-size 16 --crop-frames 96 --num-speakers 14 \
  --unfreeze-all true \
  --init-weights runs/s1/checkpoints/v03_s1_latest.safetensors \
  --out-dir runs/s2

# Stage 3: end-to-end predictor + vocoder with HiFi-GAN MPD/MRD, Multi-Res STFT/Mel, WeSpeaker WSS
cargo run --release -p tensa-chotu-tts -- train \
  --lance chotu_v03_bilingual.lance \
  --stage 3 --steps 12000 --batch-size 8 --crop-frames 64 --num-speakers 14 \
  --lr 1e-4 --lr-voc-mult 0.25 --lr-d 2e-4 --detach-lf0 true --unfreeze-all true \
  --balanced-lang true \
  --init-weights runs/s2/checkpoints/v03_s2_latest.safetensors \
  --wespeaker wespeaker_resnet34.safetensors \
  --utmos utmos22_strong.safetensors \
  --out-dir runs/s3

# Optional Stage 3b polish: relax L1 predictor anchor (`--w-pred 0.35`) and raise vocoder LR
# (`--lr-voc-mult 0.6`) so GAN + Mel + Spec + WeSpeaker sharpen consonants and the 32-dim latent
cargo run --release -p tensa-chotu-tts -- train \
  --lance chotu_v03_bilingual.lance \
  --stage 3 --steps 12000 --batch-size 8 --crop-frames 64 --num-speakers 14 \
  --lr 8e-5 --lr-voc-mult 0.6 --w-pred 0.35 --w-mel 20.0 --w-spec 1.5 --w-wss 2.5 \
  --detach-lf0 true --unfreeze-all true --balanced-lang true \
  --init-weights runs/s3/checkpoints/v03_s3_latest.safetensors \
  --wespeaker wespeaker_resnet34.safetensors \
  --utmos utmos22_strong.safetensors \
  --out-dir runs/s3b
```

## Verified Parity & Drop-In Export

| Check | Measured Result |
| --- | --- |
| Official `chotu_tts_v0_3.pt` PyTorch parity (56,100 samples) | `durs_exact = true`, `max_lf0_diff = 9.54e-7`, `max_wav_diff = 7.55e-4`, `wav_corr = 0.99999984` |
| Gate-3 `smoke-test` (Apple M5 Pro Metal 4.1 vs NVIDIA T4 CUDA 13.0) | `s1_loss = 2.414830`, `s3_loss = 32.48909` (matching to `1e-6`) |
| Exported `chotu_v0_3_stream_int8_min.onnx` (via upstream `export_onnx.py`) | `992,425 bytes (0.992 MB)`, 14 external `voices/*.bin` (`896 B` each), 0-byte `vocab.json` diff |
| CPU streaming throughput (2 threads, chunk=8, lookahead=8) | `TTFA = 2.2–2.6 ms`, **`234×` RT** |
