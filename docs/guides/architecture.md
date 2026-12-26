# Tensa Architecture & Build Guide

> **Back to:** [README](../../README.md) · [Inference Guide](inference.md) · [Training Guide](training.md) · [Benchmarks](benchmarks.md)

---

## Design Pillars

1. **One GPU Substrate for Both Inference and Training**: `tensa-core`, `tensa-metal`, `tensa-cuda`, and `tensa-ops` provide a single backend-neutral `Backend` + `TrainBackend` + `SharedTrainOps<B>` layer. Every forward and backward kernel has symmetric Metal (Metal 2.4 / 3.1 / 4.0 NAX) and CUDA (NVRTC runtime-compiled `sm_75 / 80 / 89 / 90`) implementations with `#![forbid(unsafe_code)]` across every model, training, runtime, server, and CLI crate.
2. **Zero-Idle On-Demand Model Lifecycle**: `tensa-runtime` boots at `0.00 GiB`, coalesces concurrent cold loads (`singleflight`), tracks RAII leases, and reclaims GPU memory back to `0.00 GiB` via configurable TTL (`--keep-alive-s`) or LRU eviction.
3. **Open-Closed Capability Plugins**: Every inference modality implements `CapabilityPlugin` (`crates/server/src/plugin.rs`), and interactive training mounts cleanly at `/v1/train/sessions/*` (`crates/server/src/train.rs`) using dedicated per-session GPU worker actors isolated from the Tokio runtime.
4. **Zero-PyTorch Native Training**: `crates/lm-train` shares frozen base weights directly across SFT, DPO, KV-cached generative GRPO rollouts, Model Router hidden extraction, and Context Cartridge prefix distillation — avoiding dual-engine (vLLM + PyTorch) memory duplication.

---

## Workspace Layout

```text
tensa/
├── crates/
│   ├── core/          # Backend traits, ModelRuntime<B>, ScratchArena, direct-pread SafetensorsRepo
│   ├── metal/         # Apple Metal 2/3/4 NAX backend (AOT metallibs, MTLResidencySet, CommandBatch)
│   ├── metal-build/   # Build-time Metal 3.2 + Metal 4.0 NAX metallib compiler
│   ├── cuda/          # NVIDIA CUDA backend (cudarc driver API, NVRTC JIT, stream-ordered MemPool, GraphCache)
│   ├── ops/           # Shared BF16/FP32/Q8/Q4 inference + training kernels (Apple CCE, QLoRA, SDPA bwd, 8-bit AdamW)
│   ├── lm-train/      # Zero-PyTorch dense Causal LM trainer (SFT, DPO, GRPO, Planner, Model Router, Context Cartridge)
│   ├── runtime/       # On-demand ModelManager (singleflight load, TTL/LRU eviction, leases, Jobs, Artifacts)
│   ├── server/        # Unified Axum HTTP/SSE server + OCP CapabilityPlugin + /v1/train/sessions/* 7-primitive API
│   └── tensa/         # Unified facade crate & DefaultBackend selector (Metal on macOS, CUDA with --features cuda)
├── models/
│   ├── qwen4/           # Qwen4-35B-A3B LLM (GDN + QSA + HC + PLE + 256-expert MoE + Lightning MTP + 1M PagedQ4Nvme)
│   ├── qwen3/           # Standalone quantized Qwen3 inference
│   ├── qwen3-asr/       # Qwen3 speech recognition on the shared decoder
│   ├── embedding-gemma2/ # EmbeddingGemma2 on the shared Gemma4 backbone
│   ├── gemma4/          # Shared gemma4-backbone (E2B/E4B/12B/31B + Vision + ring KV) & gemma4-rs multimodal chat engine
│   ├── fish-realtime/   # Fish Audio Realtime1-Mini (0.6B AudioEncoder + ATD + 35B-A3B Thinker + Duplex)
│   ├── strands-decider/ # Strands Decider v2 (Gemma 4 E2B/E4B/12B/31B on shared gemma4-backbone + LoRA/Head/RL training)
│   ├── cohere-asr/      # Cohere Transcribe 2.0 Nano ASR (Conformer + alignment + dual-track diff)
│   ├── voxcpm/          # VoxCPM2 48 kHz TTS (LM + DiT + AudioVAE + cross-platform WSOLA time-pitch)
│   ├── index-tts/       # IndexTTS-2.5 expressive TTS (GPT + CFM DiT + BigVGANv2 + director DSL)
│   ├── ace-music/       # ACE-Music-V1-Flash stereo music generation (LM + DiT + Audio VAE)
│   ├── ltx/             # LTX-2.5 joint audio-video generation (Gemma + INT8-ConvRot DiT + 3D VAE)
│   ├── wan/             # Wan 2.2 FP8 image-to-video generation
│   ├── flux-schnell/    # FLUX.1-schnell 4-step text-to-image + runtime LoRA
│   └── unlimited-svg/   # Unlimited-SVG image-to-SVG (SAM-ViT-B + CLIP-L-14 + 64-expert MoE LLM)
├── apps/
│   ├── cli/             # Single `tensa` binary (serve, ps, models, chat, realtime, decide, tts, asr, music, video, image, svg, train)
│   ├── studio/          # Unified 10-tab React 19 + Tailwind CSS v4 Tensa Studio UI (embedded via rust-embed, vision chat enabled)
│   └── studio-native/   # Optional native macOS desktop client on NSH (standalone Cargo workspace)
└── docs/                # Multi-page GitHub Pages site (`index.html`, `inference.html`, `training.html`, `api.html`) & guides/
```

---

## Crate Dependency Graph

The graph follows `cargo metadata --no-deps --format-version 1` at **v0.12.0**. Solid arrows point from a consumer to a Cargo dependency. The dotted arrow is a network connection. The diagram groups related crates and shows selected paths, including optional, target-specific and build dependencies.

```text
Applications & embedders
  apps/cli (tensa-cli) ───────────────► tensa-server
  External Rust applications ─────────► tensa-server (TensaHost)
  Studio / Studio Native ·· HTTP ·····► tensa-server (REST, SSE, WebSocket)

Runtime & hosting
  tensa-server ─┬─► tensa-runtime ─► tensa-core
                ├─► tensa + tensa-core
                ├─► models/* (by feature) ─► shared backends and kernels
                └─► tensa-lm-train + tensa-ops (train)

Core & compute
  crates/tensa (facade) ─┬─► tensa-data
                         ├─► tensa-vision-train ─► tensa-optim ─► tensa-nn
                         ├─► tensa-import ─► tensa-nn ─► tensa-autograd
                         └─► tensa-graph ─► tensa-autograd ─► tensa-tensor ─► tensa-ops

  tensa-lm-train ─► tensa-graph + tensa-optim
  tensa-audio-train ─► tensa-ops
  tensa-ops ─┬─► tensa-cpu / tensa-metal / tensa-cuda ─► tensa-core
             └─► tensa-metal-build (Apple build dependency)
```

**Embedding.** An external Rust application needs only `tensa-server` to build a [`tensa_server::host::TensaHost`](../../crates/server/src/host/mod.rs). The host shares one runtime between a mountable router and in-process controls. The CLI also uses the facade, runtime, training and selected model crates directly. [Studio](../../apps/studio/) and [Studio Native](../../apps/studio-native/) are network clients with no Rust dependency on Tensa.

### Model Families & Server Features

The [server manifest](../../crates/server/Cargo.toml) enables the adapters below by default. With `default-features = false`, the host, discovery, router and plugin API remain available. Model crates use the lower-level compute crates directly. The server selects the platform backend through the `tensa` facade.

| Server feature | Family under `models/` | Selected dependency path |
| --- | --- | --- |
| `qwen4` | Qwen4 | `qwen4-rs-engine` → `qwen4-rs-backend` → `tensa-core` |
| `gemma4` | Gemma4 | `gemma4-rs` → `gemma4-backbone` → `tensa-ops` |
| `decide`, `embed` | Strands Decider, EmbeddingGemma2 | `strands-decider` and `embedding-gemma2` share `gemma4-backbone` |
| `asr` | Cohere ASR | `cohere-transcribe` → `cohere-transcribe-metal-runtime` → `tensa-ops` |
| `tts`, `indextts` | VoxCPM, IndexTTS | Each engine uses its own Metal runtime over `tensa-ops`. `indextts` also enables `tts`. |
| `realtime` | Fish Realtime | `fish-duplex` → `fish-atd` → `fish-audio-encoder` → `qwen4-rs-backend`. Also enables `tts`. |
| `music` | ACE-Music | `ace-music-pipeline` → `ace-music-metal-runtime` → `tensa-ops` |
| `video` | LTX, Wan | `ltx-pipeline` → `ltx-metal-runtime` and `wan-pipeline` → `wan-core` both reach `tensa-ops` |
| `image` | FLUX.1 Schnell | `flux-schnell-core` → `tensa-core` |
| `svg` | Unlimited-SVG | `unlimited-svg` → `unlimited-svg-metal-runtime` → `tensa-ops` |
| Standalone | Qwen3, Qwen3-ASR | `tensa-qwen3-asr` → `tensa-qwen3` → `tensa-ops`. Neither is a server adapter in v0.12.0. |

`train` enables `hf_io` for Hugging Face transfers. `cuda` forwards CUDA support to the facade and enabled adapters. It does not enable every model.

### Publishable Crate Tiers / Topological Publish Order

Read each row left to right, then top to bottom. The [Makefile](../../Makefile) publishes **63 crates**. The server and its transitive dependencies account for 60. The platform also ships both Qwen3 crates and `tensa-audio-train`.

| Tier | Crates in publish order |
| --- | --- |
| Foundation | `tensa-core`, `tensa-metal-build`, `tensa-data`, `tensa-cpu`, `tensa-cuda`, `tensa-metal`, `tensa-runtime`, `tensa-ops` |
| Standalone engines | `tensa-qwen3`, `tensa-qwen3-asr`, `tensa-audio-train` |
| Tensor, training & facade | `tensa-tensor`, `tensa-autograd`, `tensa-nn`, `tensa-graph`, `tensa-optim`, `tensa-import`, `tensa-vision-train`, `tensa-lm-train`, `tensa` |
| Language & vision | `qwen4-rs-core`, `qwen4-rs-backend`, `qwen4-rs-tokenizer`, `qwen4-rs-engine`, `gemma4-backbone`, `gemma4-rs`, `strands-decider`, `embedding-gemma2` |
| Speech | `cohere-transcribe-core`, `cohere-transcribe-metal-runtime`, `cohere-transcribe`, `voxcpm-au-timepitch`, `voxcpm-metal-runtime`, `voxcpm-rs-core`, `index-tts-metal-runtime`, `index-tts-rs-core`, `index-tts-rs-director` |
| Realtime | `fish-audio-encoder`, `fish-atd`, `fish-thinker`, `fish-duplex` |
| Music | `ace-music-rs-core`, `ace-music-metal-runtime`, `ace-music-decoder`, `ace-music-dit`, `ace-music-lm`, `ace-music-pipeline` |
| Video | `ltx-core`, `ltx-metal-runtime`, `ltx-dit`, `ltx-gemma`, `ltx-vae`, `ltx-pipeline`, `wan-core`, `wan-dit`, `wan-umt5`, `wan-vae`, `wan-pipeline` |
| Image & SVG | `flux-schnell-core`, `unlimited-svg-core`, `unlimited-svg-metal-runtime`, `unlimited-svg` |
| Host | `tensa-server` |

Run `make check-crate-metadata` to validate the order and manifests, then `DRY_RUN=1 make publish-crates` to package the graph locally and check archive sizes. Cargo stages unpublished siblings together. Registry checks use each crate’s own version, so bump independently versioned model crates and their workspace dependency requirements when releasing changes.

---

## Build from Source

### Apple Silicon (macOS — Native Metal 2/3/4 NAX)

Prerequisites: Apple Silicon Mac (Xcode CLI tools for `xcrun metal`), Rust stable toolchain (`rustup`), and `pnpm` (for building the embedded Studio UI).

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# Build the embedded 9-tab Tensa Studio UI and install `tensa` to ~/.cargo/bin
make install

# Verify hardware & Metal 4 NAX backend
tensa hardware

# Start unified server on 127.0.0.1:8420 at 0.00 GiB idle GPU memory & open Studio UI
tensa serve --open
```

### NVIDIA GPU (Linux — Native CUDA SM75–SM90+ Tensor Cores)

Prerequisites: NVIDIA GPU with driver + NVRTC runtime (`libnvrtc.so`), and Rust stable toolchain. **No CUDA SDK headers or `nvcc` required at compile time.**

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# Build release binary with native CUDA support for inference & training
cargo build --release -p tensa-cli --features cuda

# Verify NVIDIA GPU, SM version, and Tensor Core support
./target/release/tensa hardware

# Run tensa-ops CUDA kernel micro-benchmarks on your GPU
cargo run --release -p tensa-ops --features cuda --example cuda_bench

# Start unified inference + interactive training server on NVIDIA CUDA
./target/release/tensa serve --bind 0.0.0.0:8420
```
