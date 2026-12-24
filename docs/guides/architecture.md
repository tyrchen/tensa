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
