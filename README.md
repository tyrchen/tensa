<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/tensa/">Docs &amp; Overview</a> · <a href="https://tyrchen.github.io/tensa/inference.html">Inference Hub</a> · <a href="https://tyrchen.github.io/tensa/training.html">Native Training</a> · <a href="https://tyrchen.github.io/tensa/api.html">API &amp; CLI</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM75–SM90%2B-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**One pure-Rust, zero-Python, zero-PyTorch native GPU platform for both multimodal inference (12 model families) and post-training (SFT, DPO, generative GRPO, Model Router, Context Cartridge, and a 7-primitive HTTP/SSE Trainer API) — running natively on Apple Silicon (Metal 2/3/4 NAX) and NVIDIA GPUs (CUDA SM75–SM90+ Tensor Cores) behind a single `tensa` binary.**

`tensa` boots at **0.00 GiB GPU memory**, loads models on demand with automatic TTL/LRU reclamation back to `0.00 GiB`, serves drop-in OpenAI / Anthropic / Realtime / Decide / Trainer APIs (`http://127.0.0.1:8420`) with an embedded 10-tab React 19 Studio UI, and compiles with `#![forbid(unsafe_code)]` across every model, training, runtime, server, and CLI crate.

---

## What `tensa` Does

| Workload | What's Included | Measured Hardware Numbers | Guide |
| :--- | :--- | :--- | :--- |
| **Inference** | **12 model families**: LLMs (`Qwen4-35B-A3B` with **DFlash2 `W<=8` tree verify**, **Metal 4.1 NAX FlashAttention & W4A8/MXFP4/3-bit MoE**, **Split-KV FlashDecoding**, **3-tier L1→L3 NVMe Q8 PrefixCache**, **`--ple-disk`**, **dynamic LoRA hot-mount**, & **multi-agent governance**; **`Gemma 4` Dense `E2B`/`E4B`/`12B`/`31B` + Vision Tower** with BF16/Q8/Q4, true ring sliding-window KV, native thinking/tool-calling & multi-model chat routing), Full-Duplex Realtime Voice (`Fish Realtime1-Mini`), System-1 Vision/Text Routing (`Strands Decider v2`), ASR (`Cohere Transcribe 2.0` + word CTC scores), 48 kHz TTS (`VoxCPM2`, `IndexTTS-2.5`), Stereo Music (`ACE-Music`), Video (`LTX-2.5`, `Wan 2.2 FP8`), Image (`FLUX.1-schnell`), Image→SVG (`Unlimited-SVG`) | A100-80GB `Qwen4` HTTP/SSE **`265.9 tok/s`** solo (`2.10×` vLLM) & **`2,431.6 tok/s`** `B=32` Distinct (`1.23×` vLLM); M5 Pro **`159–162 tok/s`** sampled DFlash2 (`1.74×–2.08×`), W4A8 NAX **`36.0 TOPS`** (`-19%` TTFT), **`8.54 GiB`** wired RAM with `--ple-disk` + SLRU (`-73.2%`), **`Gemma 4` E2B** **`6,596.7 tok/s`** BF16 prefill & **`85.9 tok/s`** Q4 decode; **1M context** in **`456.2 MiB`** KV + **`291.7 ms`** cold reload (`9,268×`) | [Inference Guide](docs/guides/inference.md) · [Web Docs ↗](https://tyrchen.github.io/tensa/inference.html) |
| **Training** | **Causal LM** (`qwen2` / `qwen3` / `llama` / `mistral` / `gemma` / `gemma2` / `gemma3`): **2-flag `train auto`**, **SFT**, **zero-copy DPO**, **generative GRPO / RLOO / Dr. GRPO**, **single-GPU `train sweep`**, **multi-stage `--init-adapter` with zero-VRAM SFT ref-snapshot KL anchoring**, **unified `--system`**, **NEFTune**, & **step-level `--eval-every-steps` / `--save-every-steps`**; **Zero-Python Data**: native **Parquet**, zero-copy `mmap` `.tok.safetensors`, **`hf:` pull & `tensa push`**, `data synth` / `inspect` (leakage + distribution shift + cleaner) / `pack`; **Offline `tensa eval`** (`--baseline-report` reuse, CI quality gates, position-swapped LLM-as-a-Judge, `--export-failures`); **Model Router**, **Context Cartridge**, **ASR LoRA**, **zero-flag `tensa chat --adapter`**, **4-step Guided Fine-Tuning Studio**, & **HTTP Training API** | **`1.00 MiB`** Apple CCE (151k/262k vocab, no full `[S, V]` logits); 1.5B Q4 QLoRA + 8-bit AdamW Packed SFT up to **`1,189 tok/s`** on M5 Pro & **`298 tok/s`** on T4 (**`2.06×`**) in **`1.84–2.04 GiB`** VRAM; **`0.9991–0.9999`** cosine parity vs PyTorch 2.11 FP64 autograd; real Text-to-SQL SFT+GRPO **`0% → 90%`** executable SQL (`62%` exact, **`4.28×`** faster); **`48 KiB`** 1.5B Context Cartridge | [Training Guide](docs/guides/training.md) · [Web Docs ↗](https://tyrchen.github.io/tensa/training.html) |

---

## Quick Start

### 1. Install Prebuilt Binary (macOS Apple Silicon & Linux CUDA)

```bash
curl -fsSL https://tyrchen.github.io/tensa/install.sh | sh
tensa hardware
tensa serve --open
```

### 2. Inference in 3 Commands

```bash
# LLM chat & reasoning (Qwen4-35B-A3B or native Gemma 4 Dense + Vision)
tensa chat "Explain Rust's borrow checker in two sentences."
tensa chat --model gemma4 "Summarize this architecture in three bullet points."

# 48 kHz speech synthesis & 10 ms ASR
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa asr hello.wav --dual

# System-1 structured decision & multimodal vision routing
tensa decide -s "Refund requested for damaged item" --noul "Needs escalation?" --choice "Route=billing,support,shipping"
```

### 3. Zero-PyTorch Training from Idea, Parquet, or HuggingFace

```bash
# Audit lengths, truncation, duplicates & train/eval leakage (0 GPU)
tensa data inspect --data train.parquet --eval-data val.parquet --model qwen3-1.7b --fix-out clean.jsonl

# Two-flag smart training (auto-detects SFT/DPO/GRPO/ASR, pulls HF Parquet, auto-sizes max_seq_len, early-stops)
tensa train auto --data hf:tatsu-lab/alpaca --out ./alpaca-lora --system "You are a concise, accurate assistant." --push-to-hub your-org/alpaca-lora

# Chat immediately with your trained adapter (auto-loads base model & system prompt, zero server needed)
tensa chat --adapter ./alpaca-lora "Explain Rust ownership in two sentences."

# Reproducible YAML recipes, single-GPU grid sweep (zero base-model reload), and CI-gated offline evaluation
tensa train init --out train.yaml
tensa train sweep --config train.yaml
tensa eval --model qwen3-1.7b --data test.parquet --adapter v1=./alpaca-lora --metric json-keys:category,priority --min-pass-rate 0.9 --max-regressions 0 --judge gpt-4o-mini --export-failures ./failures.jsonl
```

Or launch `tensa serve --open` and open **Fine-Tune Studio** for the guided 4-step workflow (paste CSV / AI generate / HuggingFace Parquet → live error curves → one-click mount & multi-turn chat → offline merge or Hub publish).

---

## Documentation

| Topic | Markdown Guide | Web Docs |
| :--- | :--- | :--- |
| **Inference (12 Model Families, CLI, Studio)** | [docs/guides/inference.md](docs/guides/inference.md) | [tyrchen.github.io/tensa/inference.html](https://tyrchen.github.io/tensa/inference.html) |
| **Native GPU Training & HTTP Training API** | [docs/guides/training.md](docs/guides/training.md) | [tyrchen.github.io/tensa/training.html](https://tyrchen.github.io/tensa/training.html) |
| **CLI & HTTP/SSE/WebSocket Reference** | [Inference](docs/guides/inference.md#http--sse--websocket-api-examples) · [Training](docs/guides/training.md#interactive-7-primitive-httpsse-trainer-api-v1trainsessions) | [tyrchen.github.io/tensa/api.html](https://tyrchen.github.io/tensa/api.html) |
| **Hardware Benchmarks (Inference & Training)** | [docs/guides/benchmarks.md](docs/guides/benchmarks.md) · [benchmarks/](benchmarks/README.md) | [Inference Benchmarks](https://tyrchen.github.io/tensa/inference.html) · [Training Parity](https://tyrchen.github.io/tensa/training.html#verification) |
| **Architecture & Build from Source** | [docs/guides/architecture.md](docs/guides/architecture.md) | [Overview](https://tyrchen.github.io/tensa/) |

---

## Workspace Overview

```text
tensa/
├── crates/   # core, metal, metal-build, cuda, ops (infer+train kernels), lm-train, runtime, server, tensa
├── models/   # qwen4, gemma4, fish-realtime, strands-decider, cohere-asr, voxcpm, index-tts, ace-music, ltx, wan, flux-schnell, unlimited-svg
├── apps/     # cli (single `tensa` binary), studio (embedded React 19 UI), studio-native (optional macOS NSH client)
└── docs/     # Documentation guides and web docs
```

See [docs/guides/architecture.md](docs/guides/architecture.md) for the full crate breakdown and source build instructions on macOS Apple Silicon and Linux CUDA.

---

## License

MIT + NO CLAUDE (`MITNC-1.0`) — see [LICENSE](LICENSE).

Copyright © 2025–2026 Tyr Chen
