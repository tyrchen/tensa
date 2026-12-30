# Tensa Architecture & Build Guide

> **Back to:** [README](../../README.md) · [Inference Guide](inference.md) · [Training Guide](training.md) · [Benchmarks](benchmarks.md)

---

## Design Pillars

1. **One GPU Substrate for Both Inference and Training**: `tensa-core`, `tensa-metal`, `tensa-cuda`, and `tensa-ops` provide a single backend-neutral `Backend` + `TrainBackend` + `SharedTrainOps<B>` layer. Every forward and backward kernel has symmetric Metal (Metal 2.4 / 3.1 / 4.0 NAX) and CUDA (NVRTC runtime-compiled `sm_75 / 80 / 89 / 90`) implementations with `#![forbid(unsafe_code)]` across every model, training, runtime, server, and CLI crate.
2. **Zero-Idle On-Demand Model Lifecycle**: `tensa-runtime` boots at `0.00 GiB`, coalesces concurrent cold loads (`singleflight`), tracks RAII leases, and reclaims GPU memory back to `0.00 GiB` via configurable TTL (`--keep-alive-s`) or LRU eviction.
3. **Full-Stack Pluggable Host, Opt-In Built-Ins, Studio & Hardware Accelerators**:
   - `tensa-server` (`crates/server`) is a zero-model-dependency HTTP/SSE/WebSocket host kernel exposing `TensaHost`, `ModelAdapter`, `CapabilityPlugin`, `ChatBackend`, `SpeechBackend`, `CheckpointDetector`, `StudioPanelDescriptor`, `HostAuthPolicy`, `HostRateLimitPolicy`, and the model-agnostic `tensa_server::kit` adapter toolkit (`Checkpoint`, `checkpoint!`, `managed::mount_once`, `CountersMetricsSource`, `json_bad_request`).
   - `tensa-server-builtins` (`crates/server-builtins`) is a publishable opt-in crate (`default = []`) exposing built-in adapters (`Qwen4`, `Gemma4`, `Inkling2`, `Nemotron`, `CohereAsr`, `VoxCpm`, `IndexTts`, `CosyVoice3`, `F5Tts`, `AceMusic`, `Ltx`, `Wan`, `FluxSchnell`, `UnlimitedSvg`, `Realtime`, `StrandsDecider`, `EmbeddingGemma2`, `Training`) per feature flag so external repositories pull only the model families they register.
   - `tensa-studio` (`crates/studio`) packages the embeddable Tensa Studio static asset router (`router`, `embedded_router`) independently of `tensa-cli`; Studio dynamically filters built-in tabs from `/v1/runtime/status` `capabilities`, mounts external `studioPanels` inside same-origin sandboxed iframes, and displays per-model `runtimeMetadata`.
   - `tensa-qwen4` exposes `PrefillAcceleratorFactory`, `PrefillAccelerator`, and `Qwen4PrefillContext` (wired through `Qwen4::prefill_accelerator(...)`), paired with `MetalContext::wrap_raw_shared_buffer` and `MetalBuffer::contents_ptr` for out-of-tree heterogeneous accelerators (such as ANE or custom co-processors) without forking `tensa`.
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
│   ├── lm-train/      # Zero-PyTorch dense Causal LM trainer (SFT, DPO, GRPO + py: verifiers, Planner, Model Router, Context Cartridge)
│   ├── pocketpy-sys/  # Minimal isolated FFI crate bundling MIT PocketPy v2.2.1 C11 engine (hardened sandbox, heap budget, timeout)
│   ├── script/        # Zero-compile Python 3 training & scripting runtime (`tensa run`, `tensa.Module`, AMP, checkpoint, StepRunner, stubs)
│   ├── runtime/       # On-demand ModelManager (singleflight load, TTL/LRU eviction, leases, Jobs, Artifacts)
│   ├── server/          # Zero-model pure-host kernel (TensaHost, ModelAdapter, CapabilityPlugin, kit, StudioPanelDescriptor)
│   ├── server-builtins/ # Publishable opt-in (default = []) built-in adapters & discovery detectors for all model families + /v1/train/sessions/*
│   ├── studio/          # Publishable embeddable Tensa Studio static asset router (tensa-studio)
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
│   └── studio/          # Unified 10-tab React 19 + Tailwind CSS v4 Tensa Studio UI (embedded via rust-embed, vision chat enabled)
└── docs/                # Multi-page GitHub Pages site (`index.html`, `inference.html`, `training.html`, `api.html`) & guides/
```

---

## Crate Dependency Graph

The graph follows `cargo metadata --no-deps --format-version 1` at **v0.13.0**. Solid arrows point from a consumer to a Cargo dependency. The dotted arrow is a network connection. The diagram groups related crates and shows selected paths, including optional, target-specific and build dependencies.

```text
Applications & embedders
  apps/cli (tensa-cli) ───────────────► tensa-server-builtins + tensa-studio ──► tensa-server + models/*
  External Rust applications ─────────► tensa-server (+ optional tensa-server-builtins/features + tensa-studio)
  Studio ··············· HTTP ·······► tensa-server (REST, SSE, WebSocket, /v1/runtime/capabilities, studioPanels)

Runtime & hosting
  tensa-server (pure host, 0 models) ─┬─► tensa-runtime ─► tensa-core
                                      └─► tensa + tensa-core

  tensa-server-builtins (opt-in []) ──┬─► tensa-server (reuses tensa_server::kit)
                                      ├─► models/* (consolidated tensa-* crates, strictly opt-in by feature)
                                      └─► tensa-lm-train + tensa-ops (train)

  tensa-studio ───────────────────────► axum + rust-embed + tower-http (zero model dependencies)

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

**Embedding.** External Rust applications depend on `tensa-server` (zero `models/*` dependencies) to build a [`tensa_server::host::TensaHost`](../../crates/server/src/host/mod.rs), register custom [`ModelAdapter`](../../crates/server/src/host/adapter.rs) implementations (chat, speech, custom routes, Studio extension panels via `StudioPanelDescriptor`, request guards, health/metrics contributors, and LIFO shutdown hooks), optionally pull only the built-in model families they need from [`tensa-server-builtins`](../../crates/server-builtins/Cargo.toml) (`default = []`, e.g. `features = ["qwen4"]`, with `Qwen4::prefill_accelerator(...)` for out-of-tree hardware offload), and optionally embed the dynamic capability-driven Studio UI via [`tensa-studio`](../../crates/studio/Cargo.toml). See [`host_qwen4_custom_accelerator.rs`](../../crates/server-builtins/examples/host_qwen4_custom_accelerator.rs) for a complete external-host skeleton.

### Consolidated Model Families & Built-In Server Features

Each model family is consolidated into a single `tensa-*` crate (preserving only the two cross-family shared backbones `tensa-qwen4-backend` and `tensa-gemma4-backbone`, plus the isolated macOS AudioToolbox FFI wrapper `tensa-voxcpm-au-timepitch`). [`tensa-server-builtins`](../../crates/server-builtins/Cargo.toml) ships with `default = []` so callers opt into only the families they register while `tensa-server` stays completely model-agnostic.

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

Read each row left to right, then top to bottom. The [Makefile](../../Makefile) publishes all **48 public `tensa` crates** (core platform, embedded PocketPy scripting runtime, pure-host `tensa-server`, embeddable `tensa-studio`, consolidated `tensa-*` model family crates, and opt-in `tensa-server-builtins`) to crates.io in strict topological order. The remaining workspace-only crates (`tensa-cli`, `tensa-conformance`, `qwen4-rs-conformance`, `qwen4-rs-reference`) are marked `publish = false`.

| Tier | Crates in publish order |
| --- | --- |
| Foundation | `tensa-core`, `tensa-hub`, `tensa-metal-build`, `tensa-cpu`, `tensa-cuda`, `tensa-metal`, `tensa-guidance`, `tensa-runtime`, `tensa-ops`, `tensa-pocketpy-sys` |
| Tensor, training, scripting, facade, host & Studio | `tensa-tensor`, `tensa-data`, `tensa-autograd`, `tensa-nn`, `tensa-graph`, `tensa-optim`, `tensa-dist`, `tensa-import`, `tensa-audio-train`, `tensa-vision-train`, `tensa-lm-train`, `tensa-script`, `tensa`, `tensa-server`, `tensa-studio` |
| Shared model backbones & FFI | `tensa-qwen3`, `tensa-qwen3-asr`, `tensa-qwen4-backend`, `tensa-gemma4-backbone`, `tensa-voxcpm-au-timepitch` |
| Model family engines | `tensa-qwen4`, `tensa-gemma4`, `tensa-inkling2`, `tensa-nemotron`, `tensa-strands-decider`, `tensa-embedding-gemma2`, `tensa-fish-realtime`, `tensa-cohere-asr`, `tensa-voxcpm`, `tensa-index-tts`, `tensa-cosyvoice3`, `tensa-f5-tts`, `tensa-ace-music`, `tensa-ltx`, `tensa-wan`, `tensa-flux-schnell`, `tensa-unlimited-svg` |
| Opt-in built-in adapters | `tensa-server-builtins` (`default = []`) |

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
