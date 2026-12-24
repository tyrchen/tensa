# Changelog

All notable changes to `tensa` are documented in this file.

## [0.8.0] - 2026-12-24

Major release introducing **native Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) multimodal chat & reasoning**, unified multi-model chat serving across Web & Native Studio, and Metal 4.1 / CUDA bandwidth-roofline optimizations reaching **~90% of Apple Silicon memory bandwidth** on 4-bit decode.

### Added
- **Native Gemma 4 Dense Chat & Multimodal Engine (`gemma4-backbone`, `gemma4-rs`)**:
  - Full pure-Rust (`#![forbid(unsafe_code)]`) support for **Gemma 4 E2B, E4B, 12B, and 31B** with **SigLIP Vision Tower** (`vision_tower` + MLX Q4/BF16 `embedding_projection`), hybrid sliding-window + global RoPE (`partial_rotary_factor`, `sliding_window`), Per-Layer Embeddings (`PLE`) + `layer_scalar`, KV-Shared tail layers, `logit_softcapping`, `final_logit_softcapping`, and BF16 / MLX 4-bit / 8-bit safetensors loading.
  - Native `<|think|>\n` reasoning template alignment, streaming `<|thought|>` separation, OpenAI-compatible tool calling (`tool_calls`), `llguidance` structured JSON output, and multi-image multimodal chat turns.
  - Unified shared `gemma4-backbone` reused by both `gemma4-rs` and `strands-decider`.
- **Unified Multi-Model Chat Serving, CLI & Studio Integration**:
  - `tensa-server` dispatches `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` cleanly across both `qwen4` and `gemma4` with on-demand GPU residency (`0.00 GiB` idle) and `tensa pull` presets (`gemma4`, `gemma4-e2b-4bit`, `gemma4-e4b-4bit`, `gemma4-12b-4bit`, `gemma4-31b-4bit`).
  - CLI `tensa chat --model gemma4` (including `--image` multimodal inputs) plus model switcher and image attachment support in both **Web Tensa Studio** (`apps/studio`) and **Native macOS Studio** (`apps/studio-native`).
  - Updated READMEs (EN/ZH), inference/architecture/benchmark guides, and GitHub Pages (`index`, `inference`, `api`) to **12 model families** with a dedicated Gemma 4 Dense tab.

### Performance (Metal 4.1 NAX & CUDA SM80+ Parity)
- **Near-Roofline 4-bit Quantized Decode (~90% Memory Bandwidth on Apple M5 Pro)**:
  - `uint2` 2-way ILP 4-bit QMV (`qmv_geglu_4b` **272.6 GB/s** = **89%** of 307 GB/s peak; LM head **253–260 GB/s**) with 8-byte alignment guards and zero register spills.
  - GQA-grouped unrolled Split-KV SDPA (`head_dim = 256 / 512`, **4.5×** faster long-context attention) with fused logit softcapping.
  - Fused 42 layer/PLE norms and fused `qmv_geglu_mul_{4,8}b` PLE gates eliminating **84 dispatches and barriers per token**.
  - 24-nat filtered zero-contention histogram GPU sampler and bit-exact **GPU-chained 2-deep async decode pipeline**.
  - Full CUDA SM80+ kernel parity across all new Gemma 4 quantized, norm, GeGLU, and Split-KV SDPA operators.

### Fixed
- **CI & Workspace Hygiene (`#146`)**:
  - Fixed `cargo-deny` policy checks, headless GPU test gating, and workflow build speedups.

## [0.7.0] - 2026-12-24

Major milestone introducing the **Zero-PyTorch Native Single-GPU Post-Training Engine**, end-to-end Zero-Python data & evaluation workflows, the **4-step Guided Fine-Tune Studio**, and Metal 4.1 / CUDA inference roofline upgrades.

### Added
- **Zero-PyTorch Native Single-GPU Post-Training (`tensa-lm-train`)**:
  - Universal dense Causal LM training across `qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, and `gemma3` (GeGLU + 4-norm) on Apple Metal 4 NAX and NVIDIA CUDA — `1.00 MiB` Apple Cut Cross-Entropy (no `[S, V]` logits materialization), BF16 / Q8 / Q4 QLoRA (plus pre-quantized MLX 4/8-bit bases), 8-bit block-quantized AdamW, LoRA+, NEFTune, `--targets`, token-budget varlen packing, and atomic BLAKE3 resumable checkpoints.
  - Full post-training recipe suite: 2-flag `tensa train auto`, `sft`, zero-copy `dpo`, single-process generative `grpo` / `rloo` / `dr_grpo` (built-in zero-code and subprocess verifiers), truncated-depth `router`, `< 2 MiB` soft-prefix `cartridge`, and Cohere Transcribe 2.0 `asr` LoRA.
  - Multi-stage continuation (`--init-adapter`) with **zero-VRAM SFT reference snapshot anchoring** for `SFT -> DPO` and `SFT -> GRPO/RLOO` (exact `D_KL(pi_theta || pi_SFT) == 0` at step 1).
  - Reasoning `chat_template` (`<think>\n`) train/serve alignment, unified `--system` prompt persisted in PEFT `manifest.json`, intra-epoch `--eval-every-steps` / `--save-every-steps` validation and checkpointing, offline zero-VRAM `tensa train merge`, and zero-flag `tensa chat --adapter <dir>`.
- **Zero-Python Data, Sweep & Evaluation Lifecycle**:
  - Native Parquet reader, zero-copy `mmap` `.tok.safetensors` cache with template/system-prompt isolation salt, `hf:` dataset pull, `tensa push` (Git-LFS + auto HF Model Cards), `tensa data synth`, `tensa data inspect` (token histograms, truncation, exact/normalized train-eval leakage, length distribution shift warnings, multi-format cleaner), and `tensa data pack`.
  - Git-versioned `train.yaml` recipes (`tensa train init / run`) and single-GPU `tensa train sweep` (1 frozen base load + shared `mmap` cache across all trials) with SQLite experiment ledger (`tensa train runs`).
  - Quantitative `tensa eval` comparing Base vs multiple adapters with `--baseline-report` reuse (2–3× faster iteration), position-swapped blind LLM-as-a-Judge (`--judge`), CI/CD quality gates (`--min-pass-rate`, `--max-regressions`, `--min-win-rate`), and `--export-failures` error-driven data flywheel.
- **Guided 4-Step Fine-Tune Studio & Live Serving**:
  - Built-in SFT / DPO / GRPO starter samples, inline upload / AI synthesis / HF Parquet, leakage check & clean, explicit `evalDataPath` passthrough, 8 auto-downloadable model presets, plain-English glossary & tooltips, live dual-curve telemetry with refresh replay and multi-run curve overlay, zero-restart live hot-mount + multi-turn Base vs Tuned playground, warm compare reuse, offline merge, Hub publish, and reproducible `train.yaml` / CLI export.
- **Modular Documentation & Multi-Page GitHub Pages**:
  - Split READMEs (EN/ZH) into focused guides (`docs/guides/inference.md`, `docs/guides/training.md`) and 4-page GitHub Pages (`index`, `inference`, `training`, `api`).

### Performance & Inference Upgrades (v2–v5 Roofline)
- **DFlash2 Speculative Decoding & `W <= 8` Tree Verification (Metal & CUDA)**:
  - Zero-conversion BF16 DFlash2 pipeline, `RING8` INT8 ring, GPU lattice selector, overlapped deferred commits/rollback, and lossless Leviathan stochastic sampling (`159–162 tok/s` = `1.74×–2.08×` on M5 Pro).
  - Best-first equal-width `W <= 8` tree verification (GDN FP32/INT8, PLE, QSA depth-indexed RoPE & in-place KV compaction), batched continuous-batching DFlash2 (`B=2..8`) with adaptive controller, plus `llguidance` grammar, jump-forward, and exact penalty support.
- **Metal 4.1 Hardware NAX & CUDA Parity**:
  - Metal 4.1 NAX FlashAttention dense/sparse QSA prefill, OCP MXFP4 routed 256-expert MoE (`-960 MiB` VRAM, `+10.5–11.7%` vs affine 4-bit), zero-TG-SRAM direct-device W4A8 NAX (`36.0 TOPS`, `-19.0%` 6420t TTFT, `+7.6%` `B=8` decode), opt-in 3-bit g64 MoE (`TENSA_MOE_BITS=3`), MTL4 argument-table dedup (`-66%` host CPU encode), and persistent `MTLBinaryArchive` pipeline cache.
  - 2-pass Split-KV FlashDecoding for long-context QSA decode (Metal + CUDA) and real NVIDIA T4 NVRTC fixes.
- **Memory & Multi-Agent Serving Governance**:
  - Zero-VRAM on-disk PLE (`--ple-disk` / `TENSA_PLE_DISK=1`) with progressive warmup + SLRU route-only prefill and async lookahead prefetcher (`8,536 MiB` wired RAM = `-73.2%`, `0.99 s` cold load, `86.1%` SLRU hit rate).
  - Automatic 3-tier L1 GPU → L3 NVMe BLAKE3 PrefixCache with Q8 KV compression and disk LRU quota, dynamic LoRA hot-mount inference, and multi-agent serving governance (`keepwarm`, `F_NOCACHE` async spill, `wait_for_leader`, `/v1/contexts`, short-prompt priority, Prometheus metrics).
- **Cohere Transcribe 2.0 ASR**:
  - Model-config-driven Metal scratch arena sizing and word-level CTC confidence scores.

## [0.6.2] - 2026-12-20

### Fixed
- **Automated GitHub Release Publishing**:
  - Passed explicit `GH_REPO` / `--repo` and `--verify-tag` to `gh release create` and `gh release view` in `.github/workflows/release.yml` so the checkout-free `publish` job creates the GitHub Release reliably without requiring a local `.git` directory.
  - Generated release notes via `gh api repos/<repo>/releases/generate-notes` appended cleanly to the installer and SHA-256 checksum section.

## [0.6.1] - 2026-12-19

### Fixed
- **CI & Automated Release Pipeline**:
  - Updated `.github/workflows/release.yml` to run Linux x86_64 CUDA builds on `ubuntu-24.04` (replacing retired `ubuntu-22.04`) and upgraded `actions/upload-artifact@v7` / `actions/download-artifact@v8`.
  - Added a `build-linux-cuda` Clippy verification job to `.github/workflows/build.yml` so CUDA-only `#[cfg(feature = "cuda")]` paths are linted on every PR.
  - Resolved `clippy::collapsible_if` lints in `wan-core`'s CUDA `LoraMergeScratch::ensure_capacity`.

## [0.6.0] - 2026-12-19

First unified `tensa` platform release superseding the legacy `qwen4` v0.5.5 CLI.

### Added
- **Unified Multimodal GPU Platform (`tensa`)**: Single pure-Rust binary, on-demand GPU memory lifecycle (`0.00 GiB` idle/unload), unified OpenAI/Anthropic/Realtime/Decide HTTP/SSE/WebSocket server, and embedded 9-tab React 19 Tensa Studio UI covering 10+ model families:
  - `qwen4` (Qwen4-35B-A3B with 1M-context `PagedQ4Nvme` KV + persistent NVMe snapshots + lossless Batched MTP)
  - `wan-2.2-fp8` (Wan 2.2 I2V/T2V A14B FP8 & TI2V-5B video generation with LightX2V 4-step LoRA)
  - `ltx` (LTX-2.5 joint audio-video generation)
  - `fish-realtime` (Fish Audio Realtime1-Mini full-duplex voice agent)
  - `strands-decider` (Gemma 4 text + vision System-1 structured decision & routing)
  - `cohere-asr` (Cohere Transcribe 2.0 Nano dual-track ASR + forced alignment)
  - `voxcpm` (VoxCPM2 48 kHz zero-shot TTS)
  - `index-tts` (IndexTTS-2.5 expressive emotion TTS & voice cloning)
  - `ace-music` (ACE-Music-V1-Flash 48 kHz stereo music generation)
  - `flux-schnell` (FLUX.1-schnell 4-step text-to-image + runtime LoRA)
  - `unlimited-svg` (Unlimited-SVG image-to-SVG vectorization)
- **One-Line Installer & Automated Release Pipeline**:
  - Hosted installer at `https://tyrchen.github.io/tensa/install.sh` with automatic platform detection, SHA-256 verification, and atomic install.
  - Automated `.github/workflows/release.yml` publishing macOS Apple Silicon (Metal) and Linux x86_64/ARM64 (CUDA) binaries on every `v*` version tag.

### Performance
- **Wan 2.2 FP8 CUDA Roofline Optimization (`clade:RES-224`)**:
  - `Placement::Device` async allocations/DMA, zero-spill `BK=64` 3-buffer SM80+ FlashAttention-2 (`143.6 TFLOP/s`, `69×`), Split-D Tensor Core VAE attention (`65.6×`), vectorized scaled FP8→BF16 + `cublasLtMatmul` BF16 on SM80 (`277.9 TFLOP/s = 89.1%` A100 peak) and native SM89+ `cublasLt` FP8 Tensor Cores on L40S/Ada/Hopper, plus 4-model full VRAM residency on 40 GB+ GPUs.
  - A100-40GB 768×512 4-step LightX2V I2V warm E2E reduced to **15.18 s** (33 frames, **17.9×** speedup) and **55.97 s** (81 frames, **10.7×** speedup) with strict `0 MiB` eviction.

## [0.5.5] - 2026-12-09

Legacy `qwen4` standalone release (`v0.1.0`–`v0.5.5`); see GitHub Releases for prior history.
