# Tensa Inference Guide

> **Back to:** [README](../../README.md) · [Training Guide](training.md) · [Benchmarks](benchmarks.md) · [Architecture](architecture.md) · [Interactive Inference Hub (GH Pages)](https://tyrchen.github.io/tensa/inference.html)

`tensa` runs **12 multimodal model families** natively in pure Rust across **Apple Silicon (Metal 2/3/4.1 NAX)** and **NVIDIA GPUs (CUDA SM75–SM90+ Tensor Cores)** behind one unified binary, zero-idle on-demand GPU lifecycle (`0.00 GiB` idle memory), OpenAI / Anthropic / Realtime / Decide APIs, and an embedded 10-tab React 19 Studio UI.

---

## Supported Model Families

All model families compile with `#![forbid(unsafe_code)]` across every model, runtime, server, and CLI crate.

| Model Family | Capability | Default Checkpoint | Key Features |
| :--- | :--- | :--- | :--- |
| **`qwen4`** | **LLM / Reasoning / Code** | `Qwen4-35B-A3B-oQ4e-mtp` | 40-layer hybrid GDN+QSA+HC+PLE+MoE, **DFlash2 `W<=8` tree verification** (Metal & CUDA, lossless Leviathan sampling, `llguidance` grammars, batched `B=2..8` adaptive controller), **Metal 4.1 NAX FlashAttention**, **W4A8 / OCP MXFP4 / opt-in 3-bit MoE**, **2-pass Split-KV FlashDecoding**, **zero-VRAM `--ple-disk` + SLRU** (`8.54 GiB` wired RAM), **3-tier L1→L3 NVMe BLAKE3 Q8 PrefixCache**, **1M-context `PagedQ4Nvme` KV (`456.2 MiB`)**, dynamic LoRA hot-mount, multi-agent serving governance (`/v1/contexts`, `keepwarm`, `wait_for_leader`), `6.51 ms` `/v1/state/fork` |
| **`gemma4`** | **Multimodal LLM & Vision Chat** | `google/gemma-4-{E2B,E4B,12B,31B}-it` | Pure-Rust Dense Gemma 4 (`E2B`/`E4B`/`12B`/`31B`) + SigLIP Vision Tower on shared `gemma4-backbone` (Metal 4 NAX & CUDA), BF16 + pre-quantized MLX Q4/Q8 + online Q8/Q4, zero-copy sliding-window ring KV cache (`512`/`1024`), $O(N)$ chunked GEMM prefill with KV-shared tail slicing, 2-pass Split-KV FlashDecoding, 65,536-bin GPU histogram sampling, native `<|channel>thought` & `<|tool_call>` streaming over OpenAI Chat/Completions/Responses and Anthropic Messages |
| **`fish-realtime`** | **Full-Duplex Realtime Voice** | `realtime1-mini-atd` + `thinker-mlx-4bit` + `VoxCPM2` | End-to-end speech-to-speech voice agent skipping ASR: 320 ms streaming Audio Turn Detection (`ATD`), 35B-A3B speech-in reasoning + native XML tool calling (`Thinker`), duplex barge-in + `VoxCPM2` 48 kHz streaming TTS, OpenAI Realtime GA WebSocket (`/v1/realtime`) |
| **`strands-decider`** | **System-1 Decision & Routing** | `strands-decider-E2B-gemma4-v2-2611` | Native Gemma 4 E2B/E4B/12B/31B structured decision, routing, guardrails & scoring (`noul`/`choice`/`score`) with `vision_tower` multimodal image input, KV-Shared exact tail slicing, zero-copy multi-question shared-prefix SDPA, runtime PEFT adapter hot-registration |
| **`cohere-asr`** | **Speech Recognition (ASR)** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer encoder + autoregressive decoder, 10 ms forced alignment, word-level CTC confidence scores, model-config-driven Metal arena sizing, single-encode dual-track verbatim/clean filler diff |
| **`voxcpm`** | **Zero-Shot TTS (48 kHz)** | `mlx-community/VoxCPM2-8bit` | Streaming 48 kHz neural speech synthesis, natural-language voice design (`--instruct`), zero-shot & continuation voice cloning |
| **`index-tts`** | **Expressive TTS + Cloning** | `yunfengwang/IndexTTS-2.5-mlx` | 8-class emotion control (`[[emo=...]]` director scripts), `.itts_voice` profiles, GPT + CFM DiT + implicit-GEMM BigVGANv2 vocoder |
| **`ace-music`** | **Music & Lyrics Generation** | `ACE-Music-V1-Flash` | Full-song 48 kHz stereo music generation from prompt/lyrics, curated style presets, LM + DiT + Stereo Audio VAE |
| **`ltx`** | **Joint Audio-Video Generation** | `LTX-2.5` (`22B` INT8) | Synchronized video + 48 kHz stereo AAC diffusion, Gemma text encoder, INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`wan`** | **Image-to-Video Diffusion** | `Wan2.2-I2V-A14B` (`FP8`) | 4-step LightX2V FP8 image-to-video generation with fused FlashAttention-2 and 3D Causal VAE |
| **`flux-schnell`** | **Text-to-Image + LoRA** | `black-forest-labs/FLUX.1-schnell` | 4-step rectified-flow text-to-image generation with runtime LoRA loading and OpenAI `/v1/images/generations` endpoint |
| **`unlimited-svg`** | **Image-to-SVG Vectorization** | `baidu/Unlimited-SVG` (`Q8`) | DeepEncoder (SAM-ViT-B + CLIP-L-14) + 64-expert top-6 MoE LLM producing clean semantic multi-layer `<svg>` with live SSE streaming |

---

## Unified Inference CLI Reference

```bash
# Server & GPU lifecycle (default bind 127.0.0.1:8420, boots at 0.00 GiB)
tensa serve --open                         # Start unified HTTP/SSE API + open embedded Studio UI
tensa studio                               # Open the native Tensa Studio desktop client (macOS)
tensa hardware                             # Show GPU backend (Metal 4 NAX / CUDA SM), VRAM, capabilities
tensa --verbose hardware                   # Enable INFO-level diagnostic logging on any CLI command
tensa models                               # List all registered models & loaded/unloaded state
tensa ps                                   # Show resident models, GPU memory usage, leases, idle time
tensa load qwen4-35b-a3b                   # Preload a model into GPU memory
tensa unload --all                         # Immediately unload all models and reclaim GPU memory
tensa pull --list                          # List built-in downloadable model presets

# 1. LLM Chat, Reasoning & Multimodal Vision (Qwen4-35B-A3B & Gemma 4 Dense)
tensa serve --gemma4-model-dir ./gemma-4-E4B-it --gemma4-quant q4 --open
tensa chat "Explain Rust's borrow checker in two sentences."
tensa chat --model gemma4 "Summarize this architecture in three bullet points."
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

## HTTP / SSE / WebSocket API Examples

Default bind: `http://127.0.0.1:8420`.

### Drop-In Endpoint Map
- **OpenAI**: `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/images/generations`, `/v1/realtime` (GA WebSocket), `/v1/models`
- **Anthropic (Claude Code ready)**: `/v1/messages` (`thinking`, `redacted_thinking`, `signature_delta`), `/v1/messages/count_tokens`
- **Agent & Multimodal**: `/v1/decide`, `/v1/realtime/chat`, `/v1/atd/session` (WS), `/v1/music/generations`, `/v1/videos/generations`, `/v1/svg/vectorize`, `/v1/svg/trace/stream`
- **Jobs, Artifacts, State & Runtime**: `/v1/jobs/{id}`, `/v1/jobs/{id}/events`, `/v1/artifacts/{id}`, `/v1/state/snapshot`, `/v1/state/{id}/save`, `/v1/state/load`, `/v1/state/saved`, `/v1/state/fork`, `/v1/runtime/status`, `/v1/runtime/models`, `/v1/runtime/models/load`, `/v1/runtime/models/unload`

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

### OpenAI Chat, Speech (TTS) & Transcriptions (ASR)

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

### Multimodal Async Media Jobs, State Forking & Runtime Lifecycle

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

## Embedded Studio UI & Native macOS Studio

- **Web Studio UI (default)**: Embedded via `rust-embed` inside `tensa` (`apps/studio`, React 19 + Tailwind CSS v4) with 10 workspaces (**Chat**, **Fine-Tune**, **Realtime**, **Decide**, **Speech**, **Transcribe**, **Music**, **Video**, **SVG**, **Runtime**). Launch with `tensa serve --open`.
- **Native Tensa Studio (macOS, optional)**: `apps/studio-native` is a standalone Rust desktop client built on NSH 0.10 (excluded from the main Cargo workspace). Launch with `tensa studio` while `tensa serve` is running. See [apps/studio-native/README.md](../../apps/studio-native/README.md).
