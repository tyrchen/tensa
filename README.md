<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/tensa/">Interactive Multi-Tab Benchmarks</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM80%2B%20Tensor%20Cores-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**One pure-Rust, zero-Python, zero-MLX native GPU inference platform for 10 multimodal model families — running on Apple Silicon (Metal 2/3/4 NAX) and NVIDIA GPUs (CUDA SM80+ Tensor Cores), unified behind a single `tensa` CLI, on-demand GPU memory manager, OpenAI/Anthropic/Realtime/Decide API server, and embedded 9-tab Tensa Studio UI.**

`tensa` boots at **0.00 GiB GPU memory**, loads any of its **10 multimodal model families on demand**, shares one GPU device context (`MetalContext` on macOS, `CudaContext` on Linux) and one shared operator kernel library (`tensa-ops`), evicts idle models automatically by TTL or LRU memory budget (reclaiming GPU memory back to `0.00 GiB`), and serves every modality over standard HTTP/SSE/WebSocket endpoints (`http://127.0.0.1:8420`) and an embedded React 19 Studio UI.

---

## Supported Model Families

All 10 model families run natively on **both Apple Metal (Metal 2/3/4 NAX)** and **NVIDIA CUDA (NVRTC + SM80+ Tensor Cores + CUDA Graphs)** with `#![forbid(unsafe_code)]` across every model, runtime, server, and CLI crate.

| Model Family | Capability | Default Checkpoint | Key Features |
| :--- | :--- | :--- | :--- |
| **`qwen4`** | **LLM / Reasoning / Code** | `Qwen4-35B-A3B-oQ4e-mtp` | 40-layer hybrid GDN+QSA+HC+PLE+MoE, lossless greedy & stochastic (`temp>0`) single-graph Batched MTP (`K∈{0,1,2}`), Per-Row INT8 GDN state (`-74.6%`), **1M-context `PagedQ4Nvme` KV (`456.2 MiB` flat RAM+VRAM)** + **Persistent NVMe KV Snapshots (`291.7 ms` 1M cold reload, `9,268×` vs prefill)**, Fork/Join dual-branch MoE CUDA Graph, 1-step CPU-GPU overlap, `llguidance` GPU JSON Schema, 6.51 ms `/v1/state/fork` |
| **`fish-realtime`** | **Full-Duplex Realtime Voice** | `realtime1-mini-atd` + `thinker-mlx-4bit` + `VoxCPM2` | End-to-end speech-to-speech voice agent skipping ASR: 320 ms streaming Audio Turn Detection (`ATD`, 26/26 100% parity), 35B-A3B speech-in reasoning + native XML tool calling (`Thinker`), duplex barge-in + `VoxCPM2` 48 kHz streaming TTS, OpenAI Realtime GA WebSocket (`/v1/realtime`) |
| **`strands-decider`** | **System-1 Decision & Routing** | `strands-decider-E2B-gemma4-v2-2611` | Native Gemma 4 E2B/E4B/12B/31B structured decision, routing, guardrails & scoring (`noul`/`choice`/`score`) with Gemma 4 `vision_tower` multimodal image input, KV-Shared exact tail slicing, zero-copy multi-question shared-prefix SDPA, Metal 4 NAX & CUDA SM80 FlashAttention-2 (490/490 golden parity) |
| **`cohere-asr`** | **Speech Recognition (ASR)** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer encoder + autoregressive decoder, 10 ms forced alignment, single-encode dual-track verbatim/clean filler diff |
| **`voxcpm`** | **Zero-Shot TTS (48 kHz)** | `mlx-community/VoxCPM2-8bit` | Streaming 48 kHz neural speech synthesis, natural-language voice design (`--instruct`), zero-shot & continuation voice cloning |
| **`index-tts`** | **Expressive TTS + Cloning** | `yunfengwang/IndexTTS-2.5-mlx` | 8-class emotion control (`[[emo=...]]` director scripts), `.itts_voice` profiles, GPT + CFM DiT + implicit-GEMM BigVGANv2 vocoder |
| **`ace-music`** | **Music & Lyrics Generation** | `ACE-Music-V1-Flash` | Full-song 48 kHz stereo music generation from prompt/lyrics, curated style presets, LM + DiT + Stereo Audio VAE |
| **`ltx`** | **Joint Audio-Video Generation** | `LTX-2.5` (`22B` INT8) | Synchronized video + 48 kHz stereo AAC diffusion, Gemma text encoder, INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`flux-schnell`** | **Text-to-Image + LoRA** | `black-forest-labs/FLUX.1-schnell` | 4-step rectified-flow text-to-image generation with runtime LoRA loading and OpenAI `/v1/images/generations` endpoint |
| **`unlimited-svg`** | **Image-to-SVG Vectorization** | `baidu/Unlimited-SVG` (`Q8`) | DeepEncoder (SAM-ViT-B + CLIP-L-14) + 64-expert top-6 MoE LLM producing clean semantic multi-layer `<svg>` with live SSE streaming |

---

## Highlights

- **Single `tensa` CLI & Zero-Idle On-Demand Model Lifecycle**: Start `tensa serve` with **0.00 GiB** allocated. Models load automatically on first request (`singleflight` coalesced), stay warm with configurable TTL (`--keep-alive-s`), and unload explicitly (`tensa unload --all`) or via LRU eviction under your GPU memory budget — verified on both Apple M5 Pro and NVIDIA A100 to reclaim back to `0.00 GiB`. Non-`serve` CLI commands stay clean and quiet by default (`--verbose` or `RUST_LOG=info` enables diagnostic logs).
- **Dual-GPU Native Kernels (`tensa-metal` + `tensa-cuda` + `tensa-ops`)**:
  - **Apple Silicon**: AOT-compiled Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) + Metal 3.2 portable fallback, tight `BM=8/16` batched kernels, `MTLResidencySet` weight wiring, direct-`pread` safetensors loading.
  - **NVIDIA CUDA**: Runtime NVRTC compilation (zero CUDA toolkit needed to build), **249+ CUDA kernels** across `tensa-ops` and all 7 models featuring SM80+ `lop3.b32 + fma.rn.bf16x2` vectorized 4-bit dequant, split-queue hybrid persistent Marlin MoE + Fork/Join dual-branch CUDA Graph (**90.2% A100-80GB HBM2e peak** on `bf16_gemv`, up to **4,392 tok/s** pure engine at `B=128`), 3-stage `cp.async` pipelining, `ldmatrix.x4` double buffering, `mma.sync.aligned.m16n8k16`, implicit-GEMM tiled `Conv1d`/`ConvTranspose1d`, and 100% constant indirect slot-table **CUDA Graph DAG replay**.
- **Open-Closed Plugin Architecture**: Every modality registers as a self-contained `CapabilityPlugin` (`crates/server/src/plugin.rs`) on top of the backend-neutral `ModelRuntime<B>` (`crates/core/src/model_runtime.rs`), so adding a new model family requires zero changes to `tensa-core`, `tensa-runtime`, or `tensa-server`.
- **Embedded 9-Tab Tensa Studio UI**: Single-binary React 19 + Tailwind CSS v4 studio (`apps/studio`, embedded via `rust-embed`) with dedicated workspaces for **Chat**, **Realtime** (full-duplex voice agent), **Decide** (text + multi-image System-1 probability bars), **Speech (TTS)**, **Transcribe (ASR)**, **Music**, **Video**, **SVG**, and **Runtime** (live GPU residency & unload controls), plus light/dark theme toggle.
- **Drop-In API Compatibility** (default bind `127.0.0.1:8420`):
  - **OpenAI**: `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/images/generations`, `/v1/realtime` (OpenAI Realtime GA WebSocket), `/v1/models`
  - **Anthropic (Claude Code ready)**: `/v1/messages` (`thinking`, `redacted_thinking`, `signature_delta`), `/v1/messages/count_tokens`
  - **Agent & Multimodal Media**: `/v1/decide` (Strands System-1 text + image), `/v1/realtime/chat`, `/v1/atd/session` (WS), `/v1/music/generations`, `/v1/videos/generations`, `/v1/svg/vectorize`, `/v1/svg/trace/stream`, `/v1/jobs/{id}` (SSE progress + cancel), `/v1/artifacts/{id}` (zero-copy async file streaming), `/v1/state/snapshot`, `/v1/state/{id}/save`, `/v1/state/load`, `/v1/state/saved`, `/v1/state/fork`, `/v1/runtime/status`, `/v1/runtime/models`, `/v1/runtime/models/load`, `/v1/runtime/models/unload`.

---

## Performance Benchmarks (Strict Apples-to-Apples Cohorts)

Browse per-model interactive charts and usage guides on the **[Multi-Tab Tensa GitHub Pages](https://tyrchen.github.io/tensa/#models-hub)**. Every figure below is **directly measured on real hardware** and archived in [`benchmarks/results/`](benchmarks/README.md).

> **How to read our benchmark cohorts (zero mixed methodologies):**
> - **Strictly labeled hardware cohorts:** All 7 core models and all competitors (`vLLM`, `Ollama`, `faster-whisper`, `PyTorch Whisper`) are measured on **NVIDIA A100-SXM4-80GB (`2,039 GB/s`)**; the two newest models (`Fish Realtime1-Mini` and `Strands Decider v2`) are measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition (G4 96 GB, SM 12.0)** and explicitly tagged `[G4 Blackwell]`; every Apple Silicon figure is measured strictly on **Apple M5 Pro 64 GB (`307 GB/s`)**. Zero unlabeled GPU SKU mixing anywhere.
> - **Protocol never mixes:** End-to-end **HTTP/SSE** (`tensa serve`, including tokenization, prefill, scheduling, and streaming) is always kept separate from **Pure Engine** (128-step decode-loop ceiling).
> - **Workload never mixes:** **Distinct** means `B` independent prompts hitting diverse MoE experts (realistic multi-user serving); **SamePrompt** means `B` concurrent copies of one prompt (shared-prefix burst). Competitor baselines use the exact same 32 prompts and workload type.

### 1. All Model Families — Verified End-to-End Real-Hardware Overview

All verified models ran end-to-end through the single unified Rust binary with zero-leak GPU memory reclamation (`-> 0.00 GiB`) via `tensa unload --all`:

| Model Family | Warm Workload | Apple M5 Pro 64 GB (Metal 4 NAX) | NVIDIA CUDA (`A100-80GB` / `G4 Blackwell`) | Resident → Unload VRAM |
| :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B-A3B`** | HTTP/SSE `B=1` / Concurrent | **`132.2`** (`B=1` MTP) · **`258.9`** (`B=8` HTTP, `254.4` `temp=0.7`) | **`265.9`** (`B=1`, `2.10×` vLLM) · **`2,431.6`** Distinct (`1.23×` vLLM; `2,270.5` `t0.7`) · **`3,503.1`** Same (`1.60×` vLLM; `4,030.0` burst) (`B=32`, A100) | `31.9–32.9 GiB -> 0.00 GiB` |
| **`Fish Realtime1-Mini`** | ATD 320 ms chunks + Thinker 4-bit speech-in | ATD **`63.31 ms`** (**`5.05× RT`**, 26/26 100%) · Thinker TTFT **`336.4 ms`**, **`107.2 tok/s`** | `[G4 Blackwell]` ATD **`14.15 ms`** (**`22.61× RT`**, `3.96×` vs H200 PyTorch 56 ms, 26/26) · Thinker TTFT **`134.7 ms`**, **`296.9 tok/s`** | `9.06` / `19.40 GiB -> 0.00 GiB` |
| **`Strands Decider v2`** (`E2B`) | Text + Vision Tower structured routing | Text **`32.80 ms`** (1q) · **`256.28 ms`** (30q, `8.54 ms/q`) · Image **`125.85 ms`** (1q, **2.30×**) · **`217.99 ms`** (10q) | `[G4 Blackwell]` Text **`9.03 ms`** (1q, **13.6×** vs R0) · **`39.54 ms`** (30q, **`1.32 ms/q`**, `68.2k tok/s`) · Image **`29.98 ms`** (1q) · **`44.98 ms`** (10q, 490/490) | `8.94 GiB -> 0.00 GiB` |
| **`Cohere Transcribe 2.0 Nano`** | Dual-track verbatim + clean ASR | **`48.4–50.5 ms`** (`99–103× RT`, BF16 eng) · **`43.2 ms`** (`116×`, Q4) · `130.7×` (9.97 s) | **`74.8 ms`** dual (`77.0× RT`, `2.09×` `faster-whisper`) · `77.1 ms` single (`5.76 s` WAV) | `1.17–1.57 GiB -> 0.00 GiB` |
| **`VoxCPM2-8bit`** | 48 kHz TTS synthesis (4.6–7.2 s) | **`1.06–1.64 s`** (**`4.36–4.42× RT`**, `1.44×` vs `mlx-audio`) | **`4.40× RT`** (`1.17 s` / `5.12 s` audio, `+11%` vs prior `3.96×`) | `3.06–3.57 GiB -> 0.00 GiB` |
| **`IndexTTS-2.5`** | Zero-shot voice clone + BigVGANv2 | **`1.99 s`** / `6.40 s` audio (**`3.21× RT`**, `3.52×` speedup) | **`3.65× RT`** (`1.40 s` / `5.12 s` audio, **`3.44×`** speedup vs prior `5.19 s`) | `2.15–3.59 GiB -> 0.00 GiB` |
| **`ACE-Music-V1-Flash`** | 48 kHz stereo song generation | **`6.21–6.47 s`** / `10 s` stereo (**`1.55–1.61× RT`**, `4.0×` speedup) | **`1.49× RT`** (`20.11 s` / `30 s`) · `7.25 s` (`10 s`) · `12.07 s` (`15 s`, **`4.06×`**) | `7.10–7.26 GiB -> 0.00 GiB` |
| **`LTX-2.5`** (`22B INT8`) | Joint video + 48 kHz stereo AAC | Metal 4 NAX (23/23 GPU kernel & DiT/VAE tests verified) | **`14.9 s`** (`draft 25f`) · **`29.7 s`** (`balanced 49f`) | `37.1 GiB -> 0.00 GiB` |
| **`Unlimited-SVG`** (`Q8` / `Q4`) | DeepEncoder + 64-expert MoE SVG | **`2.60 s`** Q8 (`276.4 tok/s`) · **`2.18 s`** Q4 (`368.4 tok/s`) | **`1.66 s`** Q8 CLI e2e (**`1.94×`** speedup vs prior `3.22 s`) | `5.03–5.74 GiB -> 0.00 GiB` |

---

### 2. Cohort A — Unified NVIDIA A100-SXM4-80GB (`2,039 GB/s`): Single-Host Head-to-Head vs `vLLM 0.35.0` & `Ollama 0.40.22`

Source: [`2026-12-14-a100-80gb-unified-shootout.json`](benchmarks/results/2026-12-14-a100-80gb-unified-shootout.json). Every row below ran on the **exact same NVIDIA A100-SXM4-80GB** using the **exact same 32 distinct prompts** and same-prompt burst over live OpenAI `/v1/chat/completions` HTTP/SSE (`256 tokens`, thinking disabled), comparing both **Greedy (`temp=0`)** and **Stochastic (`temp=0.7, top_p=0.95`)** sampling.

#### A1. Full OpenAI HTTP/SSE Matrix (`tensa serve` vs `vllm serve 0.35.0` & `Ollama 0.40.22`)

| Exact Same-Workload Comparison (A100-80GB HTTP/SSE, `256t`) | **`tensa serve`** 4b Marlin + INT8 GDN *(Greedy / `temp=0.7`)* | **`vllm serve 0.35.0`** `AWQ-INT4` *(Greedy / `temp=0.7`)* | Same-Host Speedup |
| :--- | ---: | ---: | :--- |
| **Warm-Cache Startup Time** | **`20.35 s`** (`19.9 s` lossless 8b, incl. repack) | `141.1 s` (weights + graph capture) | **`tensa` 6.9–7.1× faster** |
| **Resident VRAM → After Unload** | **`31.9 GiB -> 0.00 GiB`** (`32.9` 8b, `0` alloc) | `70.2 GiB` (permanently locked) | **`tensa` saves 38.3 GiB & frees 100%** |
| **Solo `B = 1`** *(Ollama `0.40.22`: `98.0 tok/s`)* | **`259.5`** / **`242.1 tok/s`** *(8b: `265.9 / 232.4`)* | `126.8` / `124.9 tok/s` | **`tensa` 2.05× / 1.94×** (`2.65×` Ollama) |
| **Distinct `B = 4`** | **`581.5`** / **`519.6 tok/s`** *(8b: `597.9 / 537.8`)* | `430.1` / `423.4 tok/s` | **`tensa` 1.35× / 1.23×** (`1.39×` 8b) |
| **Distinct `B = 8`** | **`1,138.0`** / **`1,044.2 tok/s`** *(8b: `1,148.8 / 988.3`)* | `706.8` / `699.2 tok/s` | **`tensa` 1.61× / 1.49×** (`1.63×` 8b) |
| **Distinct `B = 16`** | **`1,715.7`** / **`1,524.9 tok/s`** *(8b: `1,725.2 / 1,481.6`)* | `1,201.1` / `1,182.1 tok/s` | **`tensa` 1.43× / 1.29×** (`1.44×` 8b) |
| **Distinct `B = 32`** *(warm burst: `2,573.6 / 2,475.2`)* | **`2,431.6`** / **`2,270.5 tok/s`** *(8b: `2,388.5 / 2,119.4`)* | `1,972.8` / `1,945.0 tok/s` | **`tensa` 1.23× / 1.17×** (`1.30× / 1.27×` burst) |
| **SamePrompt `B = 8`** | **`1,617.6`** / **`1,290.5 tok/s`** *(8b: `1,455.5 / 1,316.3`)* | `742.4` / `725.7 tok/s` | **`tensa` 2.18× / 1.78×** |
| **SamePrompt `B = 16`** | **`2,375.6`** / **`2,106.0 tok/s`** *(8b: `2,392.1 / 1,895.7`)* | `1,302.8` / `1,258.6 tok/s` | **`tensa` 1.82× / 1.67×** |
| **SamePrompt `B = 32`** *(warm burst: `4,030.0`)* | **`3,503.1`** / **`2,885.0 tok/s`** *(8b: `3,487.9 / 2,791.0`)* | `2,195.8` / `2,096.2 tok/s` | **`tensa` 1.60× / 1.38×** (`1.84×` burst) |

#### A2. Pure Engine Decode Ceiling (`m5_batched_decode_bench`, Lossless 8b + INT8 GDN + 1-Step Overlap, `B = 1..128`)

| Batch Size (A100-80GB, `2,039 GB/s`) | Non-MTP Distinct | MTP `K=1/2` Distinct *(Greedy / `temp=0.7`)* | MTP `K=1` SamePrompt *(Greedy / `temp=0.7`)* | Roofline Highlights |
| :--- | ---: | ---: | ---: | :--- |
| **`B = 1 / 2 / 4`** | **`187.4` / `301.5` / `435.4`** | `B=2`: **`389.8`** (`K=2`) · `B=4`: **`639.9`** (`K=2`) | — | `B=1` `5.34 ms/step` (`step1=EXACT`) |
| **`B = 8`** | **`755.9 tok/s`** (`10.58 ms`) | **`998.8`** (`K=2`, 4b `1,016.7`) / **`913.2`** (`K=1`) | **`1,366.7 tok/s`** (`11.11 ms/cyc`, `EXACT`) | Stochastic `temp=0.7` within 3.5% of greedy |
| **`B = 16`** | **`1,139.4 tok/s`** (`14.04 ms`) | **`1,479.6`** (`4b: 1,492.6`) / **`1,431.1 tok/s`** | **`1,971.1`** / **`1,766.6 tok/s`** | `81.3%` Distinct / `90.8%` SamePrompt accept |
| **`B = 32`** | **`1,782.1 tok/s`** (`17.96 ms`) | **`3,256.8`** (`4b K=2`, `22.95 ms`) / **`2,960.7`** (`8b K=2`) | **`3,049.6`** / **`2,555.7 tok/s`** | RFC-132 `K=2` Distinct hits **3,257 tok/s (`1.65×` vLLM)** (`0` spills) |
| **`B = 64`** | **`2,699.4 tok/s`** (`23.71 ms`) | **`3,088.5`** (`4b: 3,154.3`) / **`2,935.2 tok/s`** | **`3,912.0`** / **`3,484.9 tok/s`** | Breaks **3,154 tok/s Distinct** (`--dense-bits 4`) |
| **`B = 128`** | **`3,662.0 tok/s`** (`34.95 ms`) | **`3,794.0`** / **`3,598.0 tok/s`** | **`4,392.2`** / **`4,101.4 tok/s`** | **4,392 tok/s Peak** (`15.23 MiB/session` INT8 GDN) |

---

### 3. Cohort B — Apple M5 Pro 64 GB (`307 GB/s`, Metal 4 NAX): Exact Same-Weight Benchmarks

Sources: [`2026-12-14-m5-pro-qwen4-rfc129.json`](benchmarks/results/2026-12-14-m5-pro-qwen4-rfc129.json) and [`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json). All LLM rows use the **exact same `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` weights**:

| Protocol & Workload (Apple M5 Pro 64 GB) | Engine / Configuration | Measured Throughput | Notes |
| :--- | :--- | ---: | :--- |
| **HTTP/SSE `B = 1` Solo (`256t`)** | **`tensa 0.1.0`** (Metal 4 NAX, MTP `K=2` / no-MTP) | **`132.2`** / **`89.5 tok/s`** | **3.86× / 2.62× faster** than `mlx-vlm`; `5.22 s` load; `19.6 GiB` compact |
| **HTTP/SSE `B = 1` Solo (`256t`)** | **Prior Rust+MLX 0.32.5** / **`mlx-vlm 0.8.4`** | `99.4 tok/s` / `31.9–34.2 tok/s` | `mlx-vlm`: `7.07 s` load, `34.92 GiB` peak RAM |
| **HTTP/SSE `B = 4 / 8` Distinct (`128t`)** | **`tensa serve`** (lossless 8b + INT8 GDN, Greedy / `temp=0.7`) | **`190.5 / 258.9`** · `temp=0.7`: **`178.2 / 254.4 tok/s`** | Lossless stochastic Batched MTP within `1.7%` of greedy at `B=8` (`0.00 GiB` unload) |
| **Pure Engine `B = 1 / 4 / 8` Non-MTP** | **`tensa`** (lossless 8b + INT8 GDN + 1-Step Overlap) | **`78.1 / 194.1 / 251.6 tok/s`** *(Distinct)* | Lossless 8b dense surpasses prior 4-bit dense (`237.3`) by `+6.0%` |
| **Pure Engine `B = 2 / 4 / 8` MTP `K=1`** | **`tensa`** (lossless 8b + INT8 GDN, Greedy / `temp=0.7`) | **`164.1 / 213.8 / 315.2`** · `temp=0.7`: **`167.3 / 214.6 / 310.1`** | SamePrompt (`dense_bits=4`): **`203.4 / 270.7 / 370.6 tok/s`** (**4.33×** vs `B=1`) |

---

### 4. Same-Host Multimodal Shootouts & Deep-Optimization Gains

Sources: [`2026-12-14-a100-80gb-unified-shootout.json`](benchmarks/results/2026-12-14-a100-80gb-unified-shootout.json), [`2026-12-14-a100-80gb-multimodal-opt.json`](benchmarks/results/2026-12-14-a100-80gb-multimodal-opt.json), [`2026-12-14-m5-pro-metal-multimodal-opt.json`](benchmarks/results/2026-12-14-m5-pro-metal-multimodal-opt.json), and [`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json).

| Modality & Hardware Cohort | `tensa 0.1.0` (Optimized) | Same-Host Baseline(s) / Prior | Notes |
| :--- | :--- | :--- | :--- |
| **ASR — NVIDIA A100-80GB (Exact `5.76 s` WAV)** | **`74.8 ms` (`77.0× RT`)** Dual · **`77.1 ms` (`74.7×`)** Single | `faster-whisper 1.2.1`: `156.1 ms` (`beam=1`), `204.9 ms` (`beam=5`) · PyTorch Whisper bf16: `181.2 ms` | **`2.09×` faster than `faster-whisper` (`2.74×` beam=5)** & **`2.42×` faster than PyTorch** |
| **ASR — Apple M5 Pro (`5.0 s` / `9.97 s` engine)** | **`48.4–50.5 ms` (`99–103× RT`)** BF16 Dual · **`43.2 ms` (`116×`)** Q4 Dual | Prior `tensa` BF16 Dual: `128.1 ms` (`39×`) · `whisper.cpp` Metal (`5.76 s`): `262.8 ms` (`21.9×`) | `2,116 tok/s` decoder (`3.65×`); `9.97 s` `filler_en.wav` in **`76.3 ms` (`130.7× RT`)** |
| **48 kHz TTS — M5 Pro & A100-80GB (`VoxCPM2-8bit`)** | M5 Pro: **`4.36–4.42× RT`** (`0.65 s` cold+1st) · A100-80GB: **`4.40× RT`** (`1.17 s` / `5.12 s`) | M5 `mlx-audio 0.6.10`: `2.36–3.08× RT` (`2.00 s` load) · prior A100-80GB: `3.96× RT` | **`tensa` beats `mlx-audio` by 1.44×** (`2.15×` vs prior M5); `0.00 GiB` unload |
| **Voice Clone — M5 Pro & A100-80GB (`IndexTTS-2.5`)** | M5 Pro: **`1.99 s` (`3.21× RT`)** · A100-80GB: **`1.40 s` (`3.65× RT`)** | Prior M5: `7.01 s` (`0.91×`) · Prior A100-80GB: `5.19 s` (`1.06×`) | **`3.52×` on M5 Pro & `3.44×` on A100-80GB** — CFM DiT `5.21×`, BigVGANv2 `7.05×` |
| **48 kHz Music — M5 Pro & A100-80GB (`ACE-Music-V1-Flash`)** | M5 Pro `10 s`: **`6.21 s` (`1.61× RT`)** · A100-80GB `15 s` / `30 s`: **`12.07 s` (`1.24×`)** / **`20.11 s` (`1.49× RT`)** | Prior M5 `10 s`: `25.00 s` (`0.40×`) · Prior A100-80GB `15 s` / `30 s`: `49.02 s` / `79.56 s` (`0.31–0.38×`) | **`4.03×` on M5 Pro & `3.96–4.06×` on A100-80GB** — faster than realtime on both! |
| **Image→SVG — M5 Pro & A100-80GB (`Unlimited-SVG`)** | M5 Pro: **`2.60 s` (Q8)** / **`2.18 s` (Q4)** · A100-80GB Q8: **`1.66 s`** (CLI e2e) | Prior M5 Q8: `8.14 s` · Prior A100-80GB Q8: `3.22 s` (exact same `364 B` output) | **`3.13–3.73×` on M5 Pro & `1.94×` on A100-80GB** — Vision Tower `6.46×`, Prefill `7.49×` |

**Shared `tensa-ops` CUDA Kernel Micro-Benchmarks (`cuda_bench`, NVIDIA A100-SXM4-80GB, `2,039 GB/s` HBM2e):**

| Kernel | Shape | Measured (A100-80GB) | Key Optimization |
| :--- | :--- | ---: | :--- |
| **`bf16_gemm`** | `2048×4096×4096` | **`154.25 TFLOPS`** (`445.5 µs`) | `128×128×32`, 3-stage `cp.async`, `ldmatrix.x4` double-buffer, L2 swizzle |
| **`qmm_4b` / `qmm_8b`** | `512×4096×4096` | **`53.67`** / **`50.29 TFLOPS`** | Vectorized nibble/byte dequant + 3-stage `cp.async` + Tensor Core MMA |
| **`bf16_gemv`** | `1×4096×4096` | **`1,838.3 GB/s`** (**90.2% HBM2e**) | 128-bit `uint4` vectorized loads/stores (`18.26 µs`) |
| **`f32_gemv` / `rmsnorm` / `qmv_8b`** | `1×1024×4096` / `1024×4096` / `1×4096×4096` | **`1,744.6`** / **`1,369.4`** / **`1,017.0 GB/s`** | Vectorized `uint4` + parallel-across-groups 8-bit QMV |

---

### 5. Community Cohort — Apple M2 Max 64 GB (No Metal 4 NAX): `qwen4` v0.5.5 Field Results

Source: [`2026-12-16-m2-max-qwen4-v0.5.5.json`](benchmarks/results/2026-12-16-m2-max-qwen4-v0.5.5.json) — measured 2026-12-16 on **Apple M2 Max 64 GB** (macOS 27.3, Native Metal 4 AOT, `has_nax=false`, ~400 GB/s) with the **exact same `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` weights** (`b2ba2a33`), `qwen4 v0.5.5` prebuilt binary (SHA-256 `a47a2af5…`), `--profile native` (lossless), MTP `K=3`, wired 32,864 MiB, load 21.35 s. Protocol: end-to-end OpenAI HTTP (`/v1/chat/completions`, non-streaming); decode tok/s derived from server counters (`tokens_generated / decode_seconds`) to exclude prefill/TTFT. This is a **separate hardware cohort** — not mixed into the M5 Pro / A100 tables above.

| Protocol & Workload (Apple M2 Max 64 GB) | Measured Throughput | Notes |
| :--- | :--- | :--- |
| **HTTP `B = 1` Solo, 1024t Greedy** | **`68.5 tok/s`** decode (`61.8` e2e) at default `K=3` | MTP acceptance `0.497`; TTFT `1.61 s` |
| **HTTP `B = 1` Solo, 1024t Stochastic (`temp=0.7`)** | **`56.9 tok/s`** decode (`56.7` e2e) at default `K=3` | Below the no-MTP baseline (`58.1`) — see sweep below |
| **MTP Depth Sweep `K=0/1/2/3` (1024t, same prompt)** | **K=0: `62.6`/`58.1`** · **K=1: `82.9`/`76.0`** · **K=2: `81.7`/`82.0`** · **K=3: `68.5`/`56.9` tok/s** (Greedy/Stochastic) | Acceptance `0.737` (K=1) → `0.56–0.61` (K=2) → `0.497` (K=3); **K=1/K=2 tie and beat the K=3 default by +19% to +44% on this non-NAX chip** |
| **HTTP `B = 1` Solo, 256t Greedy (×3 warm)** | **`66.7–100.4 tok/s`** decode | Short runs are noisy; use the 1024t rows as the stable reference |
| **Prefill Scaling (cold, small output)** | **`~195–276 tok/s`** (810 → 12,235 prompt tokens) | Consistent with the ~310 tok/s measured on v0.5.0; v0.5.5 is a hardening release, no material prefill change |
| **HTTP Concurrent Distinct `B = 4` (128t)** | **`38.3 tok/s`** aggregate | `max_active_sessions=3` (native profile) queues HTTP requests; not engine-batched |
| **HTTP Concurrent Distinct `B = 8` (128t)** | **`45.6 tok/s`** greedy · **`46.4 tok/s`** `temp=0.7` aggregate | Saturates around ~46 tok/s; per-user `5.7–22.5 tok/s` |
| **HTTP Concurrent SamePrompt `B = 8` (128t)** | **`46.5 tok/s`** aggregate | No SamePrompt advantage at the HTTP layer on this profile |
| **Snapshot Dual-Write (PR #6, `share_to_prefix_cache`)** | **Verified end-to-end** | Snapshot (40 tokens, 527 ms prefill) seeds the prefix cache; a subsequent plain request with the identical header hits it (40 cached tokens, 1 hit, 0.58 s wall); `state_id` continuation reuses 41 cached tokens (0.44 s) |

**How to read this cohort:** M2 Max has no Metal 4 NAX tensor cores (`has_nax=false`), so single-stream decode lands at roughly half the M5 Pro HTTP solo figure (`132.2 tok/s` MTP `K=2` / `89.5` no-MTP) despite higher theoretical bandwidth. HTTP concurrency is session-limited rather than engine-batched, so the `B = 4/8` HTTP aggregates above must **not** be compared with the M5 Pro Pure Engine rows (`194.1 / 251.6 tok/s` non-MTP, `213.8 / 315.2 tok/s` MTP `K=1`). Versus the same machine on v0.5.0 (`native`, MTP `K=2`: `92.0 tok/s` decode, acceptance `0.676` on different prompts), the sweep above shows the v0.5.5 default `K=3` is **not** optimal without NAX: deeper drafts accept less per token and the extra verification cost is not recovered. The official `K=3` default was tuned on M5 Pro (Metal 4 NAX), where verification is cheaper. **On non-NAX Apple Silicon (M1–M4), use `--draft-depth 1` or `2`** (K=2 is more stable under stochastic sampling).

---

### 6. Long-Context Cohort — Apple M4 Max 128 GB (`546 GB/s`, Metal 3.2): 128K → 1M `PagedQ4Nvme` KV & Persistent NVMe Snapshots

Source: [`2026-12-17-m4-max-qwen4-1m-kv-snapshot.json`](benchmarks/results/2026-12-17-m4-max-qwen4-1m-kv-snapshot.json) — measured on **Apple M4 Max 128 GB** (macOS 15.7.3, Native Metal 3.2 `simdgroup_bfloat8x8` prefill, `has_nax=false`) with `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`5.59 s` load, `32.1 GiB` wired, default `auto > 32K` `PagedQ4Nvme` with `16,384`-token GPU hot pool).

**Short-Context & Forced-Spill Baseline (`paged_q4_1m_verify --release`):**
- **Zero-Sync Hot-Pool Speedup (`64t`, MTP `K=2`)**: `PagedQ4Nvme` reaches **`115.7 tok/s`** (`25.1 MiB` KV) vs `ContiguousBf16` **`96.0 tok/s`** (`39.0 MiB` KV) — **+20.5% faster** with **-35.6% KV memory** and zero NVMe files created before eviction.
- **Forced-Spill Verification (`5,274 tok`, `hot=1,024 tok`, 830 cold slots)**: Prefill `5.67 s` (`930 tok/s`, `38.5 MiB` KV), snapshot save **`63.5 ms`** (`54.3 MiB`), cold reload **`28.7 ms`** (**`197.6×`** faster than prefill, `0` overlay files), recalling both parent (`ORION-7492-SIGMA`) and CoW-forked (`VEGA-3184-DELTA`) needles under MTP `K=2` with `0` leaked temp files.

**Continuous `128K → 256K → 512K → 1M` (`1,048,000` tokens) Single-Cache Benchmark (`qwen4_1m_context_bench --release`):**

| Context Tier | Tokens | Cum Prefill (`tok/s`) | KV RAM+VRAM | NVMe Spill | CoW Fork | Decode (MTP `K=2`) | Snap Save | Snap Cold Reload | Reload Speedup | Early-2K / Tier / Reload Needles |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`128K`** | `131,072` | `163.2 s` (**`803.2`**) | **`456.2 MiB`** | `0.86 GiB` | **`11.1 ms`** | **`89.2 tok/s`** | **`103.2 ms`** *(APFS clone)* | **`78.2 ms`** *(0 overlay)* | **`2,088×`** | **`3/3 PASS`** *(dist 128K)* |
| **`256K`** | `262,144` | `379.6 s` (**`690.5`**) | **`456.2 MiB`** | `1.72 GiB` | **`12.0 ms`** | **`71.5 tok/s`** | **`904.9 ms`** *(CoW compact)* | **`97.6 ms`** *(0 overlay)* | **`3,891×`** | **`3/3 PASS`** *(dist 259K)* |
| **`512K`** | `524,288` | `933.7 s` (**`561.5`**) | **`456.2 MiB`** | `3.44 GiB` | **`13.4 ms`** | **`66.1 tok/s`** | **`927.2 ms`** *(CoW compact)* | **`167.7 ms`** *(0 overlay)* | **`5,568×`** | **`3/3 PASS`** *(dist 521K)* |
| **`1M`** | **`1,048,000`** | `2,703.5 s` (**`387.6`**) | **`456.2 MiB`** | `6.88 GiB` | **`14.7 ms`** | **`52.6 tok/s`** | **`3,235.8 ms`** *(7.25 GiB)* | **`291.7 ms`** *(0 overlay)* | **`9,268×`** | **`3/3 PASS`** *(dist 1,045,207)* |

- **Flat `< 0.5 GiB` (`456.2 MiB`) KV RAM+VRAM all the way to 1M tokens** (`0` bytes of KV RAM growth from `128K` to `1,048,000` tokens, `0` leaked temp files after drop).
- **Sub-300 ms Cold-Restart Recovery of 1M Tokens**: Persisted snapshots (`manifest.json` + `BLAKE3`-verified `state.bin` + read-only CoW-mounted `kv_pages.spill` + `tokens.bin`) restore a **1,048,000-token** context in **`291.7 ms`** (**`9,268×`** faster than re-prefill, zero overlay files created on mount) and pass **12/12 (100%)** Needle-in-a-Haystack checks including `ORION-7492-SIGMA` buried **`1,045,207` tokens** back in NVMe cold storage.

---
## Quick Start

### One-Line Install (Recommended — Prebuilt macOS Apple Silicon & Linux CUDA)

Downloads the latest GitHub Release binary (with the embedded 9-tab Tensa Studio UI), verifies its SHA-256 checksum, and installs `tensa` to `~/.local/bin` (or `/usr/local/bin` as root):

```bash
curl -fsSL https://tyrchen.github.io/tensa/install.sh | sh

# Pin a specific version or custom directory
curl -fsSL https://tyrchen.github.io/tensa/install.sh | TENSA_VERSION=v0.6.0 TENSA_INSTALL_DIR=/usr/local/bin sh

# Verify Metal 4 NAX / NVIDIA CUDA SM80+ backend
tensa hardware

# Start unified server at 0.00 GiB idle GPU memory & open Studio UI
tensa serve --open
```

- **macOS**: Apple Silicon (`arm64`) with native Metal 2/3/4 NAX.
- **Linux (x86_64 / ARM64)**: prebuilt with `--features cuda` (dynamically loads `libcuda.so.1`, `libnvrtc.so`, and `libcublasLt.so` at runtime; requires an NVIDIA driver + `cuda-nvrtc`).

### Build from Source — Apple Silicon (macOS — Native Metal 4 NAX)

Prerequisites: Apple Silicon Mac (Xcode CLI tools for `xcrun metal`), Rust stable toolchain (`rustup`), and `pnpm` (for building the embedded Studio UI).

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# Build the embedded 9-tab Tensa Studio UI and install `tensa` to ~/.cargo/bin
make install

# Verify hardware & Metal 4 NAX backend (clean output, zero INFO noise)
tensa hardware

# Start unified server on 127.0.0.1:8420 at 0.00 GiB idle GPU memory & open Studio UI
tensa serve --open
```

### NVIDIA GPU (Linux — Native CUDA SM80+ Tensor Cores)

Prerequisites: NVIDIA GPU (Ampere SM80+ recommended for BF16 Tensor Cores; Pascal+ supported) with NVIDIA driver & NVRTC runtime library (`libnvrtc.so`), and Rust stable toolchain. **No CUDA SDK headers or `nvcc` needed at compile time.**

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# Build release binary with native CUDA support for all 7 model families
cargo build --release -p tensa-cli --features cuda

# Verify NVIDIA GPU, SM version, and Tensor Core support
./target/release/tensa hardware

# Run tensa-ops CUDA kernel micro-benchmarks on your GPU
cargo run --release -p tensa-ops --features cuda --example cuda_bench

# Start unified server on NVIDIA CUDA
./target/release/tensa serve --bind 0.0.0.0:8420
```

---

## Unified `tensa` CLI Reference

All CLI snippets in `README.md`, `README.zh-CN.md`, and `docs/index.html` are automatically validated against `clap` by `cargo test -p tensa-cli` so docs never drift out of sync.

```bash
# Server & GPU lifecycle
tensa serve --open                         # Start unified HTTP/SSE API (127.0.0.1:8420) + open Studio UI
tensa studio                               # Open the native Tensa Studio desktop client (tensa-studio)
tensa hardware                             # Show GPU backend (Metal 4 NAX / CUDA SM), VRAM, capabilities
tensa --verbose hardware                   # Enable INFO-level diagnostic logging on any CLI command
tensa models                               # List all registered models & loaded/unloaded state
tensa ps                                   # Show resident models, GPU memory usage, leases, idle time
tensa load qwen4-35b-a3b                   # Preload a model into GPU memory
tensa unload --all                         # Immediately unload all models and reclaim GPU memory
tensa pull --list                          # List built-in downloadable model presets

# 1. LLM Chat & Reasoning (Qwen4-35B-A3B)
tensa chat "Explain Rust's borrow checker in two sentences."
tensa chat --model qwen4-reasoner          # Interactive REPL with thinking display

# 2. Speech Synthesis & Voice Cloning (VoxCPM2 & IndexTTS-2.5)
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa tts --model voxcpm2-8bit --instruct "warm radio host" "Welcome back." -o host.wav
tensa tts --model indextts-2.5 --ref-audio hello.wav --emo "happy:0.7" "Expressive voice cloning." -o cloned.wav

# 3. Speech Recognition, Dual-Track Diff & Alignment (Cohere Transcribe 2.0 Nano)
tensa asr hello.wav --timestamps           # 10 ms word-level timestamps
tensa asr hello.wav --dual                 # Single-encode verbatim + clean + filler diff JSON
tensa asr hello.wav --align-text "Hello from Tensa."

# 4. Music Generation (ACE-Music-V1-Flash)
tensa music --preset lofi-rain --duration 30 -o track.wav
tensa music "upbeat synthwave with warm analog bass" --lyrics "[verse] ..." -o synth.wav

# 5. Joint Audio-Video Generation (LTX-2.5)
tensa video "A golden retriever running through sunlit autumn leaves" --frames 97 -o clip.mp4

# 6. Semantic Image-to-SVG Vectorization (Unlimited-SVG)
tensa svg icon.png --max-tokens 1024 -o icon.svg

# 7. Speech-In Realtime Voice Reasoning (Fish Audio Realtime1-Mini)
tensa realtime --wav speech.wav "Answer concisely in spoken English."
tensa realtime --wav speech.wav --no-think "Transcribe the audio verbatim."

# 8. System-1 Structured Decision, Routing & Multimodal Vision Scoring (Strands Decider v2)
tensa decide -s "Refund requested for damaged item" --noul "Needs human escalation?" --choice "Route=billing,support,shipping"
tensa decide -s "Inspect this receipt photo" -i receipt.png --noul "Is total over 50 USD?" --score "Image clarity=blurry,readable,crisp"

# 9. Text-to-Image Generation (FLUX.1-schnell)
tensa image "A minimalist ceramic teapot in morning sunlight" -o teapot.png

# Async job monitoring
tensa jobs                                 # List & inspect long-running media jobs
```

---

## API Examples

### Anthropic Messages API (Claude Code Compatible)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8420 \
ANTHROPIC_AUTH_TOKEN=local \
claude --model qwen4-35b-a3b
```

```bash
curl -N http://127.0.0.1:8420/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-reasoner",
    "max_tokens": 512,
    "stream": true,
    "thinking": { "type": "enabled", "budget_tokens": 2048 },
    "messages": [{ "role": "user", "content": "Prove why sqrt(2) is irrational." }]
  }'
```

### OpenAI Chat, Audio Speech (TTS) & Transcriptions (ASR)

```bash
# Chat Completions
curl http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","messages":[{"role":"user","content":"Write quicksort in Rust."}]}'

# Text-to-Speech (VoxCPM2 or IndexTTS-2.5)
curl http://127.0.0.1:8420/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"voxcpm2-8bit","input":"Native GPU inference in pure Rust.","response_format":"wav"}' \
  --output speech.wav

# Speech-to-Text (Cohere Transcribe 2.0 Nano)
curl -F "file=@speech.wav" -F "model=cohere-transcribe-nano" \
  http://127.0.0.1:8420/v1/audio/transcriptions
```

### Multimodal Async Media Jobs & Runtime Lifecycle

```bash
# Submit an SVG vectorization job & stream SSE progress
JOB_ID=$(curl -sf -X POST -F "image=@icon.png" -F "max_tokens=1024" \
  http://127.0.0.1:8420/v1/svg/vectorize | jq -r '.id')
curl -N "http://127.0.0.1:8420/v1/jobs/${JOB_ID}/events"

# Inspect live GPU memory & unload all idle models via HTTP
curl -s http://127.0.0.1:8420/v1/runtime/status | jq
curl -s -X POST http://127.0.0.1:8420/v1/runtime/models/unload \
  -H "Content-Type: application/json" -d '{"all":true}' | jq

# Fork a cached 128K hybrid KV/DeltaNet state in 6.51 ms
STATE_ID=$(curl -s http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","save_state":true,"max_tokens":1,"messages":[{"role":"user","content":"<128K doc>..."}]}' \
  | jq -r '.state_id')
FORK_ID=$(curl -s -X POST http://127.0.0.1:8420/v1/state/fork \
  -H "Content-Type: application/json" \
  -d "{\"state_id\":\"$STATE_ID\"}" | jq -r '.state_id')
```

---

## Native Tensa Studio (macOS, optional)

`apps/studio-native` is a native desktop client for a running `tensa serve`: the same pages as the web Studio (Chat, Realtime, Decide, Speech, Transcribe, Music, Video, SVG, Runtime), written in Rust on [NSH](https://nsh.dev) 0.10 with the platform's own controls, player, camera-style file pickers and a `WKWebView` for HTML artifacts. It is its own Cargo workspace, excluded from this one: `tensa` gains no dependency from it, and the web Studio stays the default UI.

```sh
tensa serve                                        # in another terminal, on 127.0.0.1:8420
tensa studio                                       # the native window (finds tensa-studio beside tensa or on PATH)
cd apps/studio-native && cargo run                 # or from the source tree; --server/--api-key for another server
nsh package --target macos                         # .nsh/out/Tensa Studio.app
```

`make studio-native-run`, `studio-native-check`, `studio-native-test` and `studio-native-build` wrap the same commands. The microphone needs macOS's permission (the app's `Info.plist` asks for it); the server is reached over plain HTTP on this machine. See [apps/studio-native/README.md](apps/studio-native/README.md).

---

## Architecture

```text
tensa/
├── crates/
│   ├── core/          # Backend traits, backend-neutral ModelRuntime<B>, ScratchArena, direct-pread SafetensorsRepo
│   ├── metal/         # Apple Metal 2/3/4 NAX backend (AOT metallibs, MTLResidencySet, CommandBatch)
│   ├── metal-build/   # Build-time Metal 3.2 + Metal 4.0 NAX metallib compiler
│   ├── cuda/          # NVIDIA CUDA backend (cudarc driver API, NVRTC JIT, stream-ordered MemPool, GraphCache)
│   ├── ops/           # Shared BF16/FP32/Q8/Q4 operator library (Metal 4 NAX + CUDA SM80 cp.async/ldmatrix MMA)
│   ├── runtime/       # On-demand ModelManager (singleflight load, TTL/LRU eviction, leases, Jobs, Artifacts)
│   ├── server/        # Unified Axum HTTP/SSE server + OCP CapabilityPlugin & PluginRegistry
│   └── tensa/         # Unified facade crate & DefaultBackend selector (Metal on macOS, CUDA with --features cuda)
├── models/
│   ├── qwen4/           # Qwen4-35B-A3B LLM (GDN + QSA + HC + PLE + 256-expert MoE + Lightning MTP)
│   ├── fish-realtime/   # Fish Audio Realtime1-Mini (0.6B AudioEncoder + ATD + 35B-A3B Thinker + Duplex)
│   ├── strands-decider/ # Strands Decider v2 (Gemma 4 E2B/E4B/12B/31B + Vision Tower + NAX/SM80 FA2)
│   ├── cohere-asr/      # Cohere Transcribe 2.0 Nano ASR (Conformer + alignment + dual-track diff)
│   ├── voxcpm/          # VoxCPM2 48 kHz TTS (LM + DiT + AudioVAE + cross-platform WSOLA time-pitch)
│   ├── index-tts/       # IndexTTS-2.5 expressive TTS (GPT + CFM DiT + BigVGANv2 + director DSL)
│   ├── ace-music/       # ACE-Music-V1-Flash stereo music generation (LM + DiT + Audio VAE)
│   ├── ltx/             # LTX-2.5 joint audio-video generation (Gemma + INT8-ConvRot DiT + 3D VAE)
│   ├── flux-schnell/    # FLUX.1-schnell 4-step text-to-image + runtime LoRA
│   └── unlimited-svg/   # Unlimited-SVG image-to-SVG (SAM-ViT-B + CLIP-L-14 + 64-expert MoE LLM)
└── apps/
    ├── cli/             # Single `tensa` binary (serve, ps, models, chat, realtime, decide, tts, asr, music, video, image, svg)
    ├── studio/          # Unified 9-tab React 19 + Tailwind CSS v4 Tensa Studio UI (embedded via rust-embed)
    └── studio-native/   # Native desktop client on NSH (Rust, its own workspace; not built by the tensa workspace)
```

---

## License

MIT License — see [LICENSE.md](LICENSE.md).

Copyright © 2025–2026 Tyr Chen
