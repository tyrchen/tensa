<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/tensa/">Docs &amp; Overview</a> · <a href="https://tyrchen.github.io/tensa/inference.html">Inference Hub</a> · <a href="https://tyrchen.github.io/tensa/training.html">Native Training</a> · <a href="https://tyrchen.github.io/tensa/benchmarks.html">Benchmarks</a> · <a href="https://tyrchen.github.io/tensa/api.html">API &amp; CLI</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![CLI Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=CLI%20release)](https://github.com/tyrchen/tensa/releases)
[![tensa crate](https://img.shields.io/crates/v/tensa?color=orange&label=tensa%20crate)](https://crates.io/crates/tensa)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM75–SM90%2B-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**One pure-Rust, zero-PyTorch native GPU platform for both multimodal inference (24 model families) and post-training (SFT, DPO, generative GRPO, Model Router, Context Cartridge, an embedded PocketPy v2.2.1 zero-compile Python 3 scripting runtime via `tensa run`, and a 7-primitive HTTP/SSE Trainer API) — running natively on Apple Silicon (macOS Metal 2/3/4 NAX & iOS Metal 3.1) and NVIDIA GPUs (CUDA SM75–SM90+ Tensor Cores) behind a single `tensa` binary.**

`tensa` boots at **0.00 GiB GPU memory**, enforces live OS/GPU memory guardrails with a cross-process `flock` reservation ledger, default Unix-socket singleton daemon & zero-copy `mmap` weight sharing (preventing unified-memory hard reboots and CUDA OOM), loads models on demand with automatic TTL/LRU/pressure reclamation back to `0.00 GiB`, serves drop-in OpenAI / Anthropic / Realtime / Decide / Trainer APIs (`http://127.0.0.1:8420`) with an embedded 10-tab React 19 Studio UI, and compiles with `#![forbid(unsafe_code)]` across every model, training, runtime, server, and CLI crate.

---

## What `tensa` Does

| Workload | What's Included | Measured Hardware Numbers | Guide |
| :--- | :--- | :--- | :--- |
| **Inference** | **24 model families**: LLMs (`Qwen4-35B-A3B` with **native GGUF v3 loader**, **native multimodal vision** (`61.7 ms` 512×512 Metal 4 NAX ViT, `80.7–91.8 tok/s` multimodal MTP), **DFlash2 `W<=8` tree verify**, **Metal 4.1 NAX FlashAttention & W4A8/MXFP4/3-bit MoE**, **Split-KV FlashDecoding**, **3-tier L1→L3 NVMe Q8 PrefixCache**, **`--ple-disk`**, **dynamic LoRA hot-mount**, & **multi-agent governance**; **`MLA-LM`** absorbed MLA + DeepSeekMoE (`tensa-mla-lm` for DeepSeek-V2/V3/Moonlight); **`Nemotron-H` (`Cascade-3-30B-A3B`) hybrid Mamba-2 + ReLU² MoE + NoPE GQA** (`tensa-nemotron` with BF16/MLX-4bit/ModelOpt NVFP4, Metal 4.1 NAX + CUDA SM75–SM90+ Tensor Core & CUDA Graphs, zero-replay hybrid Mamba-2 speculative decoding, & turn-boundary `PrefixCache`); **`Qwen3` quantized causal, Embedding & Reranker engines** (`tensa-qwen3` with Multi-LoRA, linear KV prefix cache, PLD `argmax`, & `POST /v1/rerank`); **`Gemma 4` Dense `E2B`/`E4B`/`12B`/`31B` + Vision Tower** with BF16/Q8/Q4, true ring sliding-window KV, native thinking/tool-calling, **shared `tensa-guidance` (`llguidance`) constrained JSON Schema decoding** across Qwen4 & Gemma 4, & multi-model chat routing; **`Inkling-2` looped MoE + Vision + MTP**), **PagedAttention + Continuous Batching (`max_num_seqs=1024`, vectorized FP8 KV) + Radix Prefix Cache + `tensa batch-infer`**, Multimodal Embeddings (`EmbeddingGemma 2` via `POST /v1/embeddings`), Full-Duplex Realtime Speech-to-Speech (`Fish Realtime1-Mini`, **`LLaDA3.0-Live`**), System-1 Vision/Text Routing (`Strands Decider v2`), ASR (`Cohere Transcribe 2.0` + word CTC scores; `Qwen3-ASR` via `tensa-qwen3-asr` with L1/L2 audio cache, Dual-Path LoRA, & sparse logit biasing), TTS (`VoxCPM2`, `IndexTTS-2.5`, **`Fun-CosyVoice 3.0`** bi-streaming, **`F5-TTS v1`** + hot-swappable LoRA voices), Stereo Music (`ACE-Music`, **`GroovaMusic`**), Video (`LTX-2.5`, `Wan 2.2 FP8`, **`MovieRoll`** streaming long-form video), Image (`FLUX.1-schnell`, **`Z-Image-Turbo`** 6B S3-DiT), Image→SVG (`Unlimited-SVG`), plus reusable **`tensa-model-kit`** (declarative Blueprint LM/Encoder, 6-format `SharedLinearWeight` + LoRA overlay, `VisionTower` + 2D/3D mRoPE, quantized `UnifiedKvCache`, `WeightSource`, DiT toolkit), zero-dependency **`tensa-cpu-kernels`** (`pulp` + `wasm32` SIMD128/Relaxed-SIMD), and **iOS/macOS/CUDA FP16/BF16 inference & audio-frontend ops** (`tensa-ops` `SharedInferOps` / `SharedAudioInferOps` with feature-trimmed 1.0 MB iOS Metal 3.1 `.metallib`, optional `cpu` backend for zero `faer`/`libc++` linkage on GPU-only apps, and `UnifiedArenaBuilder`) | **NVIDIA A100-40GB (`2027-01-01` vs `vLLM 0.36.0`)**: `Qwen3-1.7B` BF16 **`8.81 s`** startup (**`16.96×`** vLLM `149.4 s`), **`3.74 GiB → 0.00 GiB`** VRAM (**`4.79×`** smaller), **`254.9 tok/s`** `B=1` decode (**`1.11×`** vLLM), **`873.1`** `B=4` (`1.003×`) & `94%–98%` parity through `B=32` (`5,438.8 tok/s`), `batch-infer` FP8 KV **`11,643.2 tok/s`** (`+3.8%` vs BF16 KV); **`Nemotron-30B-A3B-NVFP4`** **`33.3 ms`** warm 2.9K TTFT (`5.20×`) & **`1,524.5 tok/s`** `B=16` Distinct (**`+10.6%`** vs vLLM; **`1,966.9`** Same); **A100-80GB**: `Qwen4` HTTP/SSE **`265.9 tok/s`** solo (`2.10×` vLLM) & **`2,431.6 tok/s`** `B=32` Distinct (`1.23×` vLLM); **M5 Pro**: **`159–162 tok/s`** DFlash2, **`Nemotron-H`** **`1,351.5 tok/s`** prefill / **`82.5–91.0 tok/s`** decode, **Qwen4 Vision** **`61.7 ms`** ViT / **`91.8 tok/s`** MTP, **`8.54 GiB`** with `--ple-disk`, **`Gemma 4` E2B** **`6,596.7 tok/s`** BF16 prefill & **`85.9 tok/s`** Q4 decode; **1M context** in **`456.2 MiB`** KV + **`291.7 ms`** reload (`9,268×`) | [Inference Guide](docs/guides/inference.md) · [Web Docs ↗](https://tyrchen.github.io/tensa/inference.html) |
| **Training** | **Universal Single-Device Training Stack (`cargo add tensa`) + Embedded Python 3 Scripting (`tensa run`)**: 8D strided `Tensor`, arbitrary-order `Variable` autograd (`create_graph = true`), shape-polymorphic `tensa-graph` JIT fusion, `tensa-nn` / `tensa-optim` (9 optimizers, 16+ losses incl. CTC & WGAN-GP), `tensa-data` (Parquet, JSONL, optional **Lance**), `tensa-audio-train` (Mel/MultiRes-STFT, HiFi-GAN MPD+MRD, fused GPU CTC & Pruned/Full RNN-T/TDT sequence losses, 4D-VQ/4D-RVQ STE QAT, UTMOS22 MOS, `audio-verify`), `tensa-vision-train` (2D DiT/UNet Flow Matching, VAE+GAN, Audio CTC ASR, PDE PINN, MAML), `tensa-import` (PyTorch `torch.export` ATen IR), **Embedded PocketPy v2.2.1 Zero-Compile Python Scripting** (`tensa-script` + `tensa run`: zero CPython/NumPy/PyTorch install, `tensa.Module`, `autocast("bf16"\|"fp16"\|"fp8")`, `tensa.checkpoint`, `tensa.StepRunner` whole-step zero-sync CUDA Graph, `@tensa.compile`, in-process 7-primitive `tensa.Session`, sandboxed `py:`/`py-expr:` GRPO verifiers, IDE `--emit-stubs tensa.pyi`, split `--read-dir`/`--write-dir`/`--max-vram-mb` sandbox), plus **Causal LM Post-Training** (`tensa-lm-train`: 2-flag `train auto`, SFT, DPO, GRPO/RLOO, `train sweep`, `tensa eval`, 4-step Guided Studio, HTTP Training API) | **NVIDIA A100-40GB (`2027-01-01` vs `PyTorch 2.14.1+cu130`)**: `Qwen3-1.7B` SFT BF16 LoRA **`9,388.0 tok/s`** (`4.65 GiB`, **`6.03×`** vs PyTorch+PEFT) & Q4 QLoRA **`7,880.8 tok/s`** (`2.79 GiB`, **`6.86×`** vs bnb NF4); **Universal CUDA 8/9 wins** (8-Op JIT **`1,626.2 GB/s`** **`19.67×`**, Cold start **`4.35×`**, PINN **`3.40×`**, Transformer 4L **`1.84×–3.38×`**, DiT 4L **`3.23×`**, Audio CTC **`2.81×`**); **Audio CUDA 5/5 wins** (MultiRes-STFT **`15.20×`**, AdaIN1d **`5.14×`**, GEMM NT **`3.79×–4.53×`**, Disc D+G **`1.73×`**); **RFC-164 Ops**: E2E BF16 Transformer Layer CUDA Graph **`191.6 TF`** (**`1.47×`** Eager / **`1.15×`** `torch.compile`), BF16 GEMM **`272.1 TF`** (`87.2%` A100 TC peak, **`1.20×`**), QAT **`22.2×`**, GradNorm **`6.84×`** (`1,355 GB/s`), Adaptive CCE **`1.14×`** (`173.4 TF`), Mamba-2 SSD **`186×`**, Qwen4 GDN **`264×`**; `Qwen2.5-3B` Q4 QLoRA **`8,568.2 tok/s`** & H100 `sm_90a` WGMMA UNet LoRA **`1.25×–1.60×`** vs PyTorch+cuDNN; **Apple M5 Pro Metal 4 NAX**: **9/9 Metal** (`1.09×–18.0×`, `7.31 TF` FP32 / `15.78 TF` BF16), **5/5 Audio**, **6/6 CPU**, **-43%–57% peak RAM** | [Training Guide](docs/guides/training.md) · [Benchmarks ↗](https://tyrchen.github.io/tensa/benchmarks.html) |

---

## Quick Start

### 1. Install Prebuilt Binary (macOS Apple Silicon & Linux CUDA)

```bash
curl -fsSL https://tyrchen.github.io/tensa/install.sh | sh
tensa hardware
tensa serve --open
```

> **Versioning**: Prebuilt `tensa` CLI releases use CalVer (`vYYYY.M.PATCH`, e.g. `v2027.1.0`); individual `tensa-*` Rust library crates on crates.io follow independent per-crate SemVer.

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

### 4. Zero-Compile Python 3 Training & Scripting (`tensa run`, Embedded PocketPy v2.2.1)

Write custom training loops, `tensa.Module` networks, mixed-precision (`bf16`/`fp16`/`fp8`) + activation checkpointing + whole-step zero-sync CUDA Graph (`tensa.StepRunner`), `@tensa.compile` fused kernels, in-process 7-primitive `tensa.Session` RL loops, and sandboxed `py:` GRPO reward verifiers in Python 3 syntax — **with zero CPython, zero NumPy, zero PyTorch, and zero Rust compilation**.

```bash
# Run a zero-sync BF16 + activation-checkpointed tensa.Module training script directly on Metal or CUDA
tensa run --device auto --stats crates/script/examples/amp_checkpoint_module.py

# Sandbox file access (read-only weights/data, write-only checkpoints) + cap VRAM & audit GPU-CPU syncs
tensa run --read-dir ./models --write-dir ./runs --max-vram-mb 8192 --audit-sync train.py

# Generate complete IDE type stubs (Pyright / Pylance / mypy) for the embedded tensa module
tensa run --emit-stubs tensa.pyi

# Use in-process sandboxed Python reward verifiers directly inside GRPO (no subprocess fork overhead)
tensa train grpo --model qwen3-1.7b --data prompts.jsonl --out ./peft_grpo --reward py:./reward.py
```

---

## Ecosystem & Community Extensions

`tensa` exposes stable, zero-fork Rust extension contracts (`PrefillAccelerator` / `PrefillAcceleratorFactory`, `TensaHost`, `ModelAdapter`, and `StudioPanelDescriptor`) so hardware accelerators, custom model backends, and Studio panels can be built and shipped independently out-of-tree.

| Extension | Maintainer | Target Hardware / Use Case | Highlights |
| :--- | :--- | :--- | :--- |
| [**`tensa-ane`**](https://github.com/hubertshelley/tensa-ane) | [@hubertshelley](https://github.com/hubertshelley) (Hubert Shelley) | **Pre-M5 Apple Silicon Macs (M1 / M2 / M3 / M4)** · `Qwen4-35B-A3B` long-prompt prefill & concurrent serving | Direct ANE (`_ANEInMemoryModel`) + zero-copy `IOSurface` ↔ `MTLBuffer` prefill (**`~1,030–1,141 tok/s`** at 4K, **`2.15×`** native Metal, **`~984 tok/s`** at 8K on M2 Max, `cos = 0.998`), dual-lane ANE∥GPU scheduler, Lightning MTP `K=3`, and live `/studio/ext/ane` Studio panel |

> [!TIP]
> **On an M1–M4 Mac and want extreme `Qwen4-35B-A3B` prefill performance?**
> While M5+ Apple Silicon unlocks native Metal 4 NAX tensor acceleration in upstream `tensa`, earlier M-series Macs without NAX can use [**`tensa-ane`**](https://github.com/hubertshelley/tensa-ane) to offload `S=1024` prefill super-windows directly onto the Apple Neural Engine while keeping GPU lanes free for low-latency short prompts and streaming decodes.

### Spotlight: `tensa-ane` by [@hubertshelley](https://github.com/hubertshelley)

Special thanks to **Hubert Shelley ([@hubertshelley](https://github.com/hubertshelley))** for pioneering the zero-copy `IOSurface` Direct ANE + Metal prefill architecture ([#249](https://github.com/tyrchen/tensa/pull/249)), helping shape `tensa`'s pluggable `PrefillAccelerator` and `TensaHost` extension contracts ([#252](https://github.com/tyrchen/tensa/pull/252), [#260](https://github.com/tyrchen/tensa/pull/260)), and maintaining [`tensa-ane`](https://github.com/hubertshelley/tensa-ane) cleanly out-of-tree against unmodified upstream `tensa`. Because `tensa-ane` directly targets private `AppleNeuralEngine.framework` SPIs, keeping it as an independent community plugin lets pre-M5 Mac users opt into maximum ANE throughput while upstream `tensa` stays 100% public-API and `#![forbid(unsafe_code)]`.

*Building a hardware plugin, custom `ModelAdapter`, or Studio extension on top of `tensa`? Open a PR to add it to this table.*

---

## Documentation

| Topic | Markdown Guide | Web Docs |
| :--- | :--- | :--- |
| **Inference (24 Model Families, CLI, Studio)** | [docs/guides/inference.md](docs/guides/inference.md) | [tyrchen.github.io/tensa/inference.html](https://tyrchen.github.io/tensa/inference.html) |
| **Native GPU Training & HTTP Training API** | [docs/guides/training.md](docs/guides/training.md) | [tyrchen.github.io/tensa/training.html](https://tyrchen.github.io/tensa/training.html) |
| **CLI & HTTP/SSE/WebSocket Reference** | [Inference](docs/guides/inference.md#http--sse--websocket-api-examples) · [Training](docs/guides/training.md#interactive-7-primitive-httpsse-trainer-api-v1trainsessions) | [tyrchen.github.io/tensa/api.html](https://tyrchen.github.io/tensa/api.html) |
| **Hardware Benchmarks (Inference & Training)** | [docs/guides/benchmarks.md](docs/guides/benchmarks.md) · [benchmarks/](benchmarks/README.md) | [Tensa vs vLLM & PyTorch Benchmarks](https://tyrchen.github.io/tensa/benchmarks.html) · [Inference Benchmarks](https://tyrchen.github.io/tensa/inference.html) |
| **Architecture & Build from Source** | [docs/guides/architecture.md](docs/guides/architecture.md) | [Overview](https://tyrchen.github.io/tensa/) |

---

## Workspace Overview

```text
tensa/
├── crates/   # core, hub, guidance, cpu, metal, metal-build, cuda, ops, tensor, autograd, graph, nn, optim, data, audio-train, lm-train, vision-train, import, pocketpy-sys, script, runtime, server (pure host), server-builtins, studio, tensa
├── models/   # qwen4, qwen3, qwen3-asr, gemma4, inkling2, nemotron, embedding-gemma2, fish-realtime, strands-decider, cohere-asr, voxcpm, index-tts, cosyvoice3, f5-tts, ace-music, ltx, wan, flux-schnell, unlimited-svg (all unified tensa-* crates)
├── apps/     # cli (single `tensa` binary), studio (embedded React 19 UI)
└── docs/     # Documentation guides and web docs
```

See [docs/guides/architecture.md](docs/guides/architecture.md) for the full crate breakdown and source build instructions on macOS Apple Silicon and Linux CUDA.

---

## License

MIT + NO CLAUDE (`MITNC-1.0`) — see [LICENSE](LICENSE).

Copyright © 2025–2026 Tyr Chen
