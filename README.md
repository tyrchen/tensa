<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/tensa/">Docs &amp; Overview</a> · <a href="https://tyrchen.github.io/tensa/inference.html">Inference Hub</a> · <a href="https://tyrchen.github.io/tensa/training.html">Native Training</a> · <a href="https://tyrchen.github.io/tensa/api.html">API &amp; CLI</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM75–SM90%2B-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**One pure-Rust, zero-Python, zero-PyTorch native GPU platform for both multimodal inference (11 model families) and post-training (SFT, DPO, generative GRPO, Model Router, Context Cartridge, and a 7-primitive HTTP/SSE Trainer API) — running natively on Apple Silicon (Metal 2/3/4 NAX) and NVIDIA GPUs (CUDA SM75–SM90+ Tensor Cores) behind a single `tensa` binary.**

`tensa` boots at **0.00 GiB GPU memory**, loads models on demand with automatic TTL/LRU reclamation back to `0.00 GiB`, serves drop-in OpenAI / Anthropic / Realtime / Decide / Trainer APIs (`http://127.0.0.1:8420`) with an embedded 9-tab React 19 Studio UI, and compiles with `#![forbid(unsafe_code)]` across every model, training, runtime, server, and CLI crate.

---

## Two Pillars in One Binary

| Pillar | What `tensa` Runs | Headline Real-Hardware Numbers | Deep Dive |
| :--- | :--- | :--- | :--- |
| **Multimodal Inference** | **11 model families**: LLM (`Qwen4-35B-A3B`), Full-Duplex Realtime Voice (`Fish Realtime1-Mini`), System-1 Vision/Text Routing (`Strands Decider v2`), ASR (`Cohere Transcribe 2.0`), 48 kHz TTS (`VoxCPM2`, `IndexTTS-2.5`), Stereo Music (`ACE-Music`), Video (`LTX-2.5`, `Wan 2.2 FP8`), Image (`FLUX.1-schnell`), Image→SVG (`Unlimited-SVG`) | A100-80GB `Qwen4` HTTP/SSE **`265.9 tok/s`** solo (`2.10×` vLLM) & **`2,431.6 tok/s`** `B=32` Distinct (`1.23×` vLLM); M5 Pro **`132.2 tok/s`** solo (`3.86×` `mlx-vlm`); **1M context** in flat **`456.2 MiB`** KV + **`291.7 ms`** cold reload (`9,268×`) | [Inference Guide](docs/guides/inference.md) · [Inference Pages ↗](https://tyrchen.github.io/tensa/inference.html) |
| **Zero-PyTorch Training** | **Causal LM** (`qwen2` / `qwen3` / `llama` / `mistral`): **SFT**, **zero-copy DPO**, **generative GRPO / RLOO / Dr. GRPO**; **Lightweight Recipes**: **Model Router** (truncated depth) & **Context Cartridge** (K-slot soft prefix + Top-K KL); **Strands Decider** LoRA/Head/RL; **7-Primitive HTTP/SSE Trainer API** (`/v1/train/sessions/*`); **`--plan`** static VRAM estimator & **`colt`** cloud orchestration | **`1.00 MiB`** Apple CCE (151k/262k vocab, zero `[S, V]` logits); 1.5B Q4 QLoRA + 8-bit AdamW Packed SFT **`478–536 tok/s`** on M5 Pro (**`2.96×`**) & **`298 tok/s`** on T4 (**`2.06×`**) at **`1.84 GiB`** VRAM; **`0.9991–0.9999`** cosine parity vs PyTorch 2.11 FP64 autograd; **`48 KiB`** 1.5B Context Cartridge | [Training Guide](docs/guides/training.md) · [Training Pages ↗](https://tyrchen.github.io/tensa/training.html) |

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
# LLM chat & reasoning (Qwen4-35B-A3B)
tensa chat "Explain Rust's borrow checker in two sentences."

# 48 kHz speech synthesis & 10 ms ASR
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa asr hello.wav --dual

# System-1 structured decision & multimodal vision routing
tensa decide -s "Refund requested for damaged item" --noul "Needs escalation?" --choice "Route=billing,support,shipping"
```

### 3. Zero-PyTorch Training in 3 Commands

```bash
# Static VRAM, step & hardware planner (0 GPU allocation, instant)
tensa train sft --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft --quant q4 --rank 16 --optim-8bit --plan

# Full-sequence Q4 QLoRA + 8-bit AdamW + LoRA+ + Packed Varlen SFT with atomic --resume
tensa train sft --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft --quant q4 --rank 16 --lora-plus 4.0 --optim-8bit --epochs 3 --batch 4 --micro-batch 4

# Single-process zero-copy generative GRPO / RLOO (or train router / cartridge / dpo)
tensa train grpo --model deepseek-r1-1.5b --data prompts.jsonl --out ./peft_grpo --algo rloo --group-size 4 --quant q4 --optim-8bit
```

---

## Documentation Map

All CLI commands across `README.md`, `README.zh-CN.md`, `docs/guides/*.md`, and `docs/*.html` are automatically verified against `clap` by `cargo test -p tensa-cli`.

| Topic | Repository Guide (Markdown) | Interactive Multi-Page Site (GitHub Pages) |
| :--- | :--- | :--- |
| **Platform Overview** | [README.md](README.md) · [README.zh-CN.md](README.zh-CN.md) | [tyrchen.github.io/tensa/](https://tyrchen.github.io/tensa/) |
| **Multimodal Inference (11 Families, CLI, Studio)** | [docs/guides/inference.md](docs/guides/inference.md) | [tyrchen.github.io/tensa/inference.html](https://tyrchen.github.io/tensa/inference.html) |
| **Zero-PyTorch Native Training & 7-Primitive API** | [docs/guides/training.md](docs/guides/training.md) | [tyrchen.github.io/tensa/training.html](https://tyrchen.github.io/tensa/training.html) |
| **Unified CLI & HTTP/SSE API Reference** | [Inference](docs/guides/inference.md#http--sse--websocket-api-examples) · [Training](docs/guides/training.md#interactive-7-primitive-httpsse-trainer-api-v1trainsessions) | [tyrchen.github.io/tensa/api.html](https://tyrchen.github.io/tensa/api.html) |
| **Hardware Benchmarks (Inference + Training)** | [docs/guides/benchmarks.md](docs/guides/benchmarks.md) · [benchmarks/](benchmarks/README.md) | [Inference Charts](https://tyrchen.github.io/tensa/inference.html) · [Training Parity](https://tyrchen.github.io/tensa/training.html#verification) |
| **Architecture & Build from Source** | [docs/guides/architecture.md](docs/guides/architecture.md) | [Architecture Overview](https://tyrchen.github.io/tensa/#architecture) |

---

## Workspace Overview

```text
tensa/
├── crates/   # core, metal, metal-build, cuda, ops (infer+train kernels), lm-train, runtime, server, tensa
├── models/   # qwen4, fish-realtime, strands-decider, cohere-asr, voxcpm, index-tts, ace-music, ltx, wan, flux-schnell, unlimited-svg
├── apps/     # cli (single `tensa` binary), studio (embedded React 19 UI), studio-native (optional macOS NSH client)
└── docs/     # Multi-page GitHub Pages site (`index.html`, `inference.html`, `training.html`, `api.html`) & guides/
```

See [docs/guides/architecture.md](docs/guides/architecture.md) for the full crate breakdown and source build instructions on macOS Apple Silicon and Linux CUDA.

---

## License

MIT + NO CLAUDE (`MITNC-1.0`) — see [LICENSE](LICENSE).

Copyright © 2025–2026 Tyr Chen
