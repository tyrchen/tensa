# Tensa Architecture & Build Guide

> **Back to:** [README](../../README.md) · [Inference Guide](inference.md) · [Training Guide](training.md) · [Benchmarks](benchmarks.md)

---

## Design Pillars

1. **One GPU Substrate for Both Inference and Training**: `tensa-core`, `tensa-metal`, `tensa-cuda`, and `tensa-ops` provide a single backend-neutral `Backend` + `TrainBackend` + `SharedTrainOps<B>` layer. Every forward and backward kernel has symmetric Metal (Metal 2.4 / 3.1 / 4.0 NAX) and CUDA (NVRTC runtime-compiled `sm_75 / 80 / 89 / 90`) implementations with `#![forbid(unsafe_code)]` across every model, training, runtime, server, and CLI crate.
2. **Zero-Idle On-Demand Model Lifecycle**: `tensa-runtime` boots at `0.00 GiB`, coalesces concurrent cold loads (`singleflight`), tracks RAII leases, and reclaims GPU memory back to `0.00 GiB` via configurable TTL (`--keep-alive-s`) or LRU eviction.
3. **Pure-Host Plugin Kernel & Built-In Adapters**: `tensa-server` (`crates/server`) is a zero-model-dependency HTTP/SSE/WebSocket host kernel exposing `TensaHost`, `ModelAdapter`, `CapabilityPlugin`, `ChatBackend`, `SpeechBackend`, `CheckpointDetector`, `HostAuthPolicy`, and `HostRateLimitPolicy`. All 11 built-in model adapters and interactive training routes (`/v1/train/sessions/*`) live in workspace-only `crates/server-builtins` (`tensa-server-builtins`, `publish = false`).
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
│   ├── runtime/         # On-demand ModelManager (singleflight load, TTL/LRU eviction, leases, Jobs, Artifacts)
│   ├── server/          # Zero-model pure-host kernel (TensaHost, ModelAdapter, CapabilityPlugin, auth/rate-limit, lifecycle)
│   ├── server-builtins/ # Workspace-only built-in adapters, routers & discovery detectors for all 11 model families + /v1/train/sessions/*
│   └── tensa/           # Unified facade crate & DefaultBackend selector (Metal on macOS, CUDA with --features cuda)
├── models/
│   ├── qwen4/           # tensa-qwen4 (core + tokenizer + engine) on shared tensa-qwen4-backend (GDN + QSA + HC + PLE + MoE + MTP)
│   ├── qwen3/           # tensa-qwen3 standalone quantized Qwen3 inference
│   ├── qwen3-asr/       # tensa-qwen3-asr speech recognition on tensa-qwen3
│   ├── embedding-gemma2/ # tensa-embedding-gemma2 on shared tensa-gemma4-backbone
│   ├── gemma4/          # Shared tensa-gemma4-backbone (E2B/E4B/12B/31B + Vision + ring KV) & tensa-gemma4 multimodal chat engine
│   ├── fish-realtime/   # tensa-fish-realtime (AudioEncoder + ATD + 35B-A3B Thinker + Duplex on tensa-qwen4-backend)
│   ├── strands-decider/ # tensa-strands-decider (Gemma 4 E2B/E4B/12B/31B on tensa-gemma4-backbone + LoRA/Head/RL training)
│   ├── cohere-asr/      # tensa-cohere-asr (Conformer + alignment + dual-track diff)
│   ├── voxcpm/          # tensa-voxcpm 48 kHz TTS + isolated tensa-voxcpm-au-timepitch safe AudioToolbox FFI crate
│   ├── index-tts/       # tensa-index-tts expressive TTS (GPT + CFM DiT + BigVGANv2 + director DSL)
│   ├── ace-music/       # tensa-ace-music stereo music generation (LM + DiT + Audio VAE)
│   ├── ltx/             # tensa-ltx joint audio-video generation (Gemma + INT8-ConvRot DiT + 3D VAE)
│   ├── wan/             # tensa-wan Wan 2.2 FP8 image-to-video generation
│   ├── flux-schnell/    # tensa-flux-schnell 4-step text-to-image + runtime LoRA
│   └── unlimited-svg/   # tensa-unlimited-svg image-to-SVG (SAM-ViT-B + CLIP-L-14 + 64-expert MoE LLM)
├── apps/
│   ├── cli/             # Single `tensa` binary (serve, ps, models, chat, realtime, decide, tts, asr, music, video, image, svg, train)
│   ├── studio/          # Unified 10-tab React 19 + Tailwind CSS v4 Tensa Studio UI (embedded via rust-embed, vision chat enabled)
│   └── studio-native/   # Optional native macOS desktop client on NSH (standalone Cargo workspace)
└── docs/                # Multi-page GitHub Pages site (`index.html`, `inference.html`, `training.html`, `api.html`) & guides/
```

---

## Crate Dependency Graph

The graph follows `cargo metadata --no-deps --format-version 1` at **v0.13.0**. Solid arrows point from a consumer to a Cargo dependency. The dotted arrow is a network connection. The diagram groups related crates and shows selected paths, including optional, target-specific and build dependencies.

```text
Applications & embedders
  apps/cli (tensa-cli) ───────────────► tensa-server-builtins ──► tensa-server + models/*
  External Rust applications ─────────► tensa-server (TensaHost + custom ModelAdapter)
  Studio / Studio Native ·· HTTP ·····► tensa-server (REST, SSE, WebSocket)

Runtime & hosting
  tensa-server (pure host, 0 models) ─┬─► tensa-runtime ─► tensa-core
                                      └─► tensa + tensa-core

  tensa-server-builtins (workspace) ──┬─► tensa-server
                                      ├─► models/* (consolidated tensa-* crates, by feature)
                                      └─► tensa-lm-train + tensa-ops (train)

Core & compute
  crates/tensa (facade) ─┬─► tensa-data
                         ├─► tensa-vision-train ─► tensa-optim ─► tensa-nn
                         ├─► tensa-import ─► tensa-nn ─► tensa-autograd
                         └─► tensa-graph ─► tensa-autograd ─► tensa-tensor ─► tensa-ops

  tensa-lm-train ─► tensa-graph + tensa-optim
  tensa-audio-train ─► tensa-nn + tensa-autograd + tensa-tensor + tensa-ops
  tensa-ops ─┬─► tensa-cpu / tensa-metal / tensa-cuda ─► tensa-core
             └─► tensa-metal-build (Apple build dependency)
```

**Embedding.** An external Rust application needs only `tensa-server` (zero `models/*` dependencies) to build a [`tensa_server::host::TensaHost`](../../crates/server/src/host/mod.rs) and register custom [`ModelAdapter`](../../crates/server/src/host/adapter.rs) implementations (chat, speech, custom routes, request guards, health/metrics contributors, and LIFO shutdown hooks). `tensa-cli` uses the workspace-only [`tensa-server-builtins`](../../crates/server-builtins/Cargo.toml) crate to wire all 11 built-in model families and interactive training. [Studio](../../apps/studio/) and [Studio Native](../../apps/studio-native/) are network clients with no Rust dependency on Tensa.

### Consolidated Model Families & Built-In Server Features

Each model family is consolidated into a single `tensa-*` crate (preserving only the two cross-family shared backbones `tensa-qwen4-backend` and `tensa-gemma4-backbone`, plus the isolated macOS AudioToolbox FFI wrapper `tensa-voxcpm-au-timepitch`). The workspace-only [`tensa-server-builtins`](../../crates/server-builtins/Cargo.toml) manifest enables the built-in adapters below by default while `tensa-server` stays completely model-agnostic.

| Built-in feature | Family under `models/` | Consolidated crate dependency path |
| --- | --- | --- |
| `qwen4` | Qwen4 | `tensa-qwen4` → `tensa-qwen4-backend` → `tensa-core` |
| `gemma4` | Gemma4 | `tensa-gemma4` → `tensa-gemma4-backbone` → `tensa-ops` |
| `decide`, `embed` | Strands Decider, EmbeddingGemma2 | `tensa-strands-decider` and `tensa-embedding-gemma2` share `tensa-gemma4-backbone` |
| `asr` | Cohere ASR | `tensa-cohere-asr` → `tensa-ops` |
| `tts`, `indextts` | VoxCPM, IndexTTS | `tensa-voxcpm` (→ `tensa-voxcpm-au-timepitch` + `tensa-ops`), `tensa-index-tts` → `tensa-ops`. `indextts` also enables `tts`. |
| `realtime` | Fish Realtime | `tensa-fish-realtime` → `tensa-qwen4-backend`. Also enables `tts`. |
| `music` | ACE-Music | `tensa-ace-music` → `tensa-ops` |
| `video` | LTX, Wan | `tensa-ltx` → `tensa-ops`, `tensa-wan` → `tensa-ops` |
| `image` | FLUX.1 Schnell | `tensa-flux-schnell` → `tensa-core` |
| `svg` | Unlimited-SVG | `tensa-unlimited-svg` → `tensa-ops` |
| Standalone | Qwen3, Qwen3-ASR | `tensa-qwen3-asr` → `tensa-qwen3` → `tensa-ops`. Neither is a server adapter in v0.13.0. |

`train` enables `hf_io` for Hugging Face transfers. `cuda` forwards CUDA support to the facade and enabled adapters. It does not enable every model.

### Published Crates & Topological Publish Order

Read each row left to right, then top to bottom. The [Makefile](../../Makefile) publishes all **37 public `tensa` crates** (21 core platform + pure-host `tensa-server` crates and 16 consolidated `tensa-*` model family crates) to crates.io in strict topological order. The remaining 5 workspace crates (`tensa-cli`, `tensa-server-builtins`, `tensa-conformance`, `qwen4-rs-conformance`, `qwen4-rs-reference`) are marked `publish = false`.

| Tier | Crates in publish order |
| --- | --- |
| Foundation | `tensa-core`, `tensa-metal-build`, `tensa-data`, `tensa-cpu`, `tensa-cuda`, `tensa-metal`, `tensa-runtime`, `tensa-ops` |
| Tensor, training, facade & host | `tensa-tensor`, `tensa-autograd`, `tensa-nn`, `tensa-graph`, `tensa-optim`, `tensa-import`, `tensa-audio-train`, `tensa-vision-train`, `tensa-lm-train`, `tensa`, `tensa-server` |
| Shared model backbones & FFI | `tensa-qwen3`, `tensa-qwen3-asr`, `tensa-qwen4-backend`, `tensa-gemma4-backbone`, `tensa-voxcpm-au-timepitch` |
| Model family engines | `tensa-qwen4`, `tensa-gemma4`, `tensa-strands-decider`, `tensa-embedding-gemma2`, `tensa-fish-realtime`, `tensa-cohere-asr`, `tensa-voxcpm`, `tensa-index-tts`, `tensa-ace-music`, `tensa-ltx`, `tensa-wan`, `tensa-flux-schnell`, `tensa-unlimited-svg` |

Run `make check-crate-metadata` to validate the publish order and crate manifests, then `DRY_RUN=1 make publish-crates` to package the platform graph locally and check archive sizes.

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
