# `tensa-f5-tts`: Pure-Rust GPU F5-TTS v1 Inference & LoRA Fine-Tuning

Pure-Rust, zero-Python implementation of [`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS) (`F5TTS_v1_Base`, 335M Diffusion Transformer with OT-CFM + `Vocos-mel-24khz`) on **`tensa`** — running natively on **Apple Silicon (Metal 4 NAX)** and **NVIDIA CUDA (`--features cuda`)** with **`Lance`** multimodal datasets.

---

## Architecture: What Lives in `tensa` Core vs. the `f5-tts` Model Plugin

To keep `tensa` clean and reusable across Diffusion, Audio, Vision, and LLM workloads, generic primitives live in core crates while F5-specific wiring lives in this model plugin:

| Layer | Crate | Reusable Primitives |
|---|---|---|
| **Core Tensor & Kernels** | `tensa-tensor` | Native **Metal 4 NAX BF16 GEMM** (`linear_nt_bias` / `linear_nt_bias_gelu` with `DType::BF16` weights + FP32 accumulation), fused zero-transpose **`rope_interleaved_bshd`** (Metal/CUDA/CPU), single-pass fused **`grouped_conv1d_btc`** (with fused Mish), FlashAttention-2 **`sdpa_bshd`** (Metal 4 NAX), fused **`adaln_mod_fwd` / `gate_add_fwd`** |
| **Core Autograd** | `tensa-autograd` | Differentiable `rope_interleaved_bshd`, `mish`, `sdpa_bshd`, `adaln_modulate`, `gate_residual_add`, `gelu_mlp_bias`, `layer_norm` |
| **Core NN Modules** | `tensa-nn` | **`LoraLinear` & `LoraConfig`** (with zero-overhead `merge_into_base()` / reversible `unmerge_from_base()`), **`GlobalResponseNorm` (GRN)**, **`ConvNeXtV2Block`**, **`SinusoidalTimeEmbedding`** |
| **Core Audio & Data** | `tensa-audio-train`, `tensa-data` | `Vocos24k` vocoder + 100-bin Log-Mel extractor, `Utmos22`, `LanceAudioDataset` |
| **Model Plugin** | `models/f5-tts` (`tensa-f5-tts`) | `F5DiT` (exact `SWivid/F5-TTS` weight loader, 3-in-1 fused QKV cache, Sway + EPSS ODE sampler, span-infilling OT-CFM loss), `F5Tokenizer` (pinyin + bilingual text normalization), and CLI (`smoke-test`, `pack-lance`, `infer`, `train-lora`) |

---

## Prerequisites & Pretrained Weights

Download the official pretrained weights (`model_1250000.safetensors`, `vocab.txt`) and `charactr/vocos-mel-24khz` vocoder once:

```bash
mkdir -p ~/.cache/tensa/models/f5-tts-v1-base ~/.cache/tensa/models/vocos-mel-24khz

# F5-TTS v1 Base (1.3 GB FP32; ~680 MB in BF16 inference mode)
curl -L -o ~/.cache/tensa/models/f5-tts-v1-base/model_1250000.safetensors \
  https://huggingface.co/SWivid/F5-TTS/resolve/main/F5TTS_v1_Base/model_1250000.safetensors
curl -L -o ~/.cache/tensa/models/f5-tts-v1-base/vocab.txt \
  https://huggingface.co/SWivid/F5-TTS/resolve/main/F5TTS_v1_Base/vocab.txt

# Vocos 24 kHz neural vocoder (52 MB)
curl -L -o ~/.cache/tensa/models/vocos-mel-24khz/model.safetensors \
  https://huggingface.co/charactr/vocos-mel-24khz/resolve/main/model.safetensors
```

Build the release binary:

```bash
# Apple Silicon (Metal 4 NAX)
cargo build --release -p tensa-f5-tts

# NVIDIA GPU (CUDA)
cargo build --release -p tensa-f5-tts --features cuda
```

Run the built-in GPU self-test (verifies frozen base weights, LoRA gradient flow, save/load round-trip, and merged-inference parity):

```bash
target/release/tensa-f5-tts smoke-test
# Optional: benchmark a full 335M F5-TTS v1 Base step (FP32 vs BF16-weights)
target/release/tensa-f5-tts smoke-test --bench-seq 1000
```

---

## Quick Start: Zero-Shot Voice Cloning Inference

By default, `infer` automatically folds any LoRA adapter into base weights, fuses QKV into a single 3-in-1 GEMM, converts frozen linear weights to `BF16` (with FP32 accumulation), and runs 16-step **EPSS** + Sway Euler ODE sampling:

```bash
target/release/tensa-f5-tts infer \
  --model ~/.cache/tensa/models/f5-tts-v1-base/model_1250000.safetensors \
  --vocab ~/.cache/tensa/models/f5-tts-v1-base/vocab.txt \
  --vocos ~/.cache/tensa/models/vocos-mel-24khz/model.safetensors \
  --ref-wav /path/to/ref_voice.wav \
  --ref-text "Exact transcript of your 3-6 second reference clip." \
  --text "Hello! Today we are running F5-TTS natively on tensa." \
  --out-dir ./outputs \
  --steps 16 --epss true --cfg 2.0 --sway -1.0
```

- Pass `--steps 32` for maximum quality (default `16` with `--epss true` is faster than real time on Apple M5 Pro and matches 32-step intelligibility).
- Pass `--fp32` to keep linear weights in FP32 instead of mixed BF16 weights + FP32 accumulation.
- Pass `--eval-json prompts.json` (`[{"id": "clip1", "text": "..."}]`) for batch synthesis with cached reference audio.

---

## How to Fine-Tune Your Own Voice with LoRA (Pure Rust + Lance)

Zero-shot cloning works out of the box, and fine-tuning a lightweight **19 MB LoRA adapter** (`rank=16, alpha=32`, 5.05M trainable parameters on all 22 DiT blocks) locks in your exact timbre, pitch contour, speaking cadence, and bilingual pronunciation without hurting the 100k-hour pretrained naturalness.

### Step 1: Prepare 5–30 Minutes of Clean Audio + Transcripts

Collect **100–400 clean clips** (each 2–12 seconds, mono or stereo WAV at any sample rate; clean microphone recording with minimal reverb) and create a JSON array or JSONL manifest (`manifest.jsonl`):

```json
{"id": "clip_0001", "wav": "/abs/path/to/0001.wav", "text": "Your exact transcript for clip one."}
{"id": "clip_0002", "wav": "/abs/path/to/0002.wav", "text": "支持纯中文、纯英文或中英混读文本。"}
```

> **Data tips**:
> - Transcript accuracy matters more than dataset size — avoid noisy ASR transcripts with wrong characters.
> - For bilingual voices, include both languages (e.g. ~60–70% primary language + ~30–40% secondary language).

### Step 2: Pack into a Canonical 24 kHz `Lance` Dataset

`pack-lance` resamples all WAVs to 24 kHz mono, normalizes PCM16, tags languages (`zh` / `en` / `mix`), and writes a single reusable `LanceAudioDataset`:

```bash
target/release/tensa-f5-tts pack-lance \
  --manifest /path/to/manifest.jsonl \
  --speaker my_voice \
  --out-lance ./my_voice.lance
```

Multiple `--manifest` flags and `--extra-clip "id|/path/to/clip.wav|exact transcript"` can be combined in one command.

### Step 3: Train a LoRA Adapter (`train-lora`)

All 335M base parameters are frozen automatically; only the 5.05M LoRA parameters (`to_q`, `to_k`, `to_v`, `to_out`, `ff.0`, `ff.2` across 22 layers) are updated with Voicebox/F5 span-infilling OT-CFM (`frac_lengths in [0.7, 1.0]`, CFG dropout `0.3 / 0.2`), length-bucketed batching, cosine LR decay, and EMA shadow weights:

```bash
target/release/tensa-f5-tts train-lora \
  --model ~/.cache/tensa/models/f5-tts-v1-base/model_1250000.safetensors \
  --vocab ~/.cache/tensa/models/f5-tts-v1-base/vocab.txt \
  --vocos ~/.cache/tensa/models/vocos-mel-24khz/model.safetensors \
  --lance ./my_voice.lance \
  --out-dir ./lora_run \
  --rank 16 --alpha 32 \
  --steps 400 --batch-size 2 --grad-accum 2 \
  --lr 6e-5 --warmup 30 --weight-decay 0.01 --ema-decay 0.992 \
  --eval-every 200 \
  --ref-wav /path/to/ref_voice.wav \
  --ref-text "Exact transcript of your reference clip." \
  --eval-json ./eval_prompts.json
```

**Recommended training budget**:
- **150–400 clean clips**: `300–500` steps with `lr=5e-5..8e-5`, `rank=16, alpha=32`, `ema_decay=0.992`.
- **Wall time**: ~25–30 min for 400 steps on an Apple M5 Pro (Metal 4) or ~8–12 min on an NVIDIA L4/A100 (`--features cuda`).
- **Output**: Compact **19 MB** EMA LoRA checkpoint at `./lora_run/lora_latest.safetensors` (plus periodic checkpoints and rendered evaluation WAVs).

### Step 4: Run Fast Inference with Your LoRA Adapter

Pass `--lora ./lora_run/lora_latest.safetensors` to `infer`. The adapter is folded directly into the base weights before sampling, adding **zero** inference latency:

```bash
target/release/tensa-f5-tts infer \
  --model ~/.cache/tensa/models/f5-tts-v1-base/model_1250000.safetensors \
  --vocab ~/.cache/tensa/models/f5-tts-v1-base/vocab.txt \
  --vocos ~/.cache/tensa/models/vocos-mel-24khz/model.safetensors \
  --lora ./lora_run/lora_latest.safetensors \
  --lora-rank 16 --lora-alpha 32 \
  --ref-wav /path/to/ref_voice.wav \
  --ref-text "Exact transcript of your reference clip." \
  --text "Your custom voice now speaks natively in pure Rust." \
  --out-dir ./outputs_lora \
  --steps 16 --epss true
```

---

## Performance Benchmarks (Apple M5 Pro, Metal 4.1 NAX)

Measured on a 10-clip bilingual evaluation set (60.5 s total audio, 6.6 s reference prompt, `B=2` CFG):

| Configuration | Weight Footprint | Single Step (`S=1000, B=2`) | 10-Clip Wall Time | Mean RTF | Speedup |
|---|---:|---:|---:|---:|---:|
| Unfused FP32 baseline (32 steps) | 1.37 GB | ~1,150 ms | ~395 s | 6.52× | 1.0× |
| Fused FP32 NAX + EPSS 16 steps | 1.37 GB | 219 ms (profile) | 74.4 s | 1.23× | 5.3× |
| **Fused BF16-weights NAX + Fused Conv1d + EPSS 16 steps (default)** | **~680 MB** | **135 ms (profile) / 187 ms (e2e)** | **46.3 s** | **0.76× (faster than real time)** | **8.5×** |

> Tip: Using a concise 3–4 s reference prompt reduces `S` further and pushes RTF into the `0.45×–0.55×` range.
