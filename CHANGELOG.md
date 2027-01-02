# Changelog

All notable changes to `tensa` are documented in this file.

## [2027.1.1] - 2027-01-01

Feature & performance release adding **declarative `BlueprintVlmPlugin` multimodal serving & `--kv-cache` quantization**, **full-depth AuT Qwen3 ASR training (delayed mixed-precision QAT, cross-model KD, response-only `lm_head`, frozen BF16 teacher, gradient checkpointing & batched multimodal ASR)**, **end-to-end FP8 training + closed-loop flywheel Studio UI**, **high-concurrency dense serving (async overlap, batched admission & FP8 KV)**, **expanded `tensa-cpu-kernels` SIMD microkernels** (4×4 register-tiled packed Q4 batch GEMM, pre-quantized INT8, split-16 `Q4_G64`, row-subset GEMV, `axpy4`, in-place SwiGLU, gated lerp RNN), and **full model/shader/test consolidation** across **55 public `tensa-*` crates**.

### Added — Multimodal Blueprint VLM Serving, AuT ASR Training & Closed-Loop FP8 Studio (`tensa-model-kit`, `tensa-lm-train`, `tensa-server-builtins`, `tensa-cli`, `apps/studio`, `#372`, `#373`, `#374`, `#376`)
- **`BlueprintVlmPlugin` & `--kv-cache` Quantization (`#376`)**: Added declarative multimodal VLM serving plugin and `--kv-cache` quantization flag across `tensa-model-kit`, `tensa-server-builtins`, and `tensa-cli`.
- **End-to-End FP8 Training & Closed-Loop Flywheel UI (`#374`)**: Wired end-to-end FP8 training controls and closed-loop feedback flywheel UI across `tensa-lm-train`, `tensa-server-builtins`, and Tensa Studio.
- **Full-Depth AuT ASR Training, Delayed QAT & Cross-Model KD (`#372`, `#373`)**: Added full-depth AuT Qwen3 decoder training, delayed mixed-precision QAT, cross-model knowledge distillation, and closed AuT ASR train-inference parity and large-dataset ergonomics gaps.

### Added — `tensa-cpu-kernels` Packed Q4 Batch GEMM & INT8/RNN Microkernels (`tensa-cpu-kernels`, `#377`, `#379`)
- Added 4×4 register-tiled packed Q4 batch GEMM and `dequant_row_q4_packed` (`#379`), plus pre-quantized INT8, split-16 `Q4_G64`, row-subset GEMV, `axpy4`, in-place SwiGLU, and gated lerp RNN microkernels (`#377`) with `wasm32` selftest coverage.

### Performance — High-Concurrency Dense Serving & Batched Multimodal AuT ASR (`tensa-lm-train`, `tensa-server-builtins`, `#375`, `#378`)
- **High-Concurrency Dense Serving (`#375`)**: Added async overlap, batched admission, and FP8 KV cache acceleration for high-concurrency dense serving.
- **Batched Multimodal AuT ASR (`#378`)**: Added response-only `lm_head`, frozen BF16 teacher, gradient checkpointing, and batched multimodal AuT ASR training.

### Changed & Fixed — Monolith Decomposition, Shader/Test Consolidation & CI Reliability (`#368`–`#371`)
- Slimmed `causal_lm` and decomposed 7 remaining model monoliths under `1,100` LOC (`#368`), deduplicated the remaining 7 model E2E test suites into `tests/common` (`#369`), consolidated Gemma4 and Inkling2 generic shaders onto `tensa-ops` (`#370`), and raised sandbox unit test timeouts to eliminate nextest CI contention flakes (`#371`).

## [2027.1.0] - 2027-01-01

First Cargo-compatible **CalVer (`vYYYY.M.PATCH`)** CLI release (`clade:RFC-171`), decoupling product CLI releases from independent per-crate SemVer across **55 public `tensa-*` crates**, adding **2 new native model families** (**Z-Image-Turbo** 6B S3-DiT image generation & **MLA-LM** absorbed MLA + DeepSeekMoE — bringing `tensa` to **24 model families**), extracting **zero-dependency `tensa-cpu-kernels`** (CPU `pulp` + `wasm32` SIMD128/Relaxed-SIMD microkernels), introducing the **declarative `ModelFamilyPlugin` registry & Blueprint LM/Encoder/VisionTower/UnifiedKvCache architecture**, wiring **native delayed-scaling FP8 Tensor Core training**, and consolidating duplicated model shaders & server harnesses repo-wide.

### Added — CalVer CLI Versioning, Z-Image-Turbo, MLA-LM & Zero-Dependency `tensa-cpu-kernels` (`tensa-z-image`, `tensa-mla-lm`, `tensa-cpu-kernels`, `tensa-server`, `tensa-studio`, `tensa-cli`, `#329`, `#331`, `#333`, `#338`, `#339`, `#346`, `#347`)
- **Decoupled CalVer CLI & Unified Runtime Product Version (`clade:RFC-171`, `#338`)**: Switched `tensa-cli` and GitHub Releases to Cargo-compatible CalVer (`v2027.1.0`), injecting the unified product version into `TensaHost` (`/health`, `/v1/train/openapi.json`) and HuggingFace Hub client metadata while keeping all 55 library crates on independent per-crate SemVer.
- **Z-Image-Turbo (`tensa-z-image`, `tensa-server-builtins`, `apps/studio`, `#329`, `#339`)**: Added native 6B S3-DiT image generation engine wired into `POST /v1/images/generations` alongside dedicated **Image** and **Embed/Rerank** Studio workbenches.
- **MLA-LM (`tensa-mla-lm`, `tensa-server-builtins`, `#331`, `#343`)**: Added native absorbed Multi-Head Latent Attention (MLA) + DeepSeekMoE engine (DeepSeek-V2 / DeepSeek-V3 / Moonlight) wired into unified serving.
- **Zero-Dependency `tensa-cpu-kernels` (`#346`, `#347`)**: Extracted pure-Rust `no_std`-compatible P0/P1/P2 CPU (`pulp`) and `wasm32` (`+simd128` & `+relaxed-simd`) microkernels with DRY reuse across `tensa`.
- **Consumer GGUF & Embed/Rerank Closure (`#333`)**: Completed Qwen4 GGUF tokenizer/mmproj/MTP loading and Qwen3 embed/rerank CLI workflows (`clade:RFC-176`, `clade:DES-604`).

### Added — Declarative `tensa-model-kit` Blueprints, `ModelFamilyPlugin` & Universal Vision/KV Primitives (`tensa-ops`, `tensa-model-kit`, `tensa-server-builtins`, `tensa-cli`, `#343`–`#345`, `#348`–`#350`, `#356`, `#360`, `#361`)
- **Declarative `ModelFamilyPlugin` & Unified `--model` CLI (`#343`, `#361`)**: Replaced per-family server/CLI boilerplate with a declarative plugin registry, table-driven CLI plugin wiring, and a unified `--model` flag.
- **Declarative Bidirectional Encoder & CausalLM Decoder Blueprints (`#344`, `#345`, `#349`)**: Unified 6-format `SharedLinearWeight` quantization, runtime LoRA overlay, 16-channel `AutoencoderKL` VAE, and native serving for declarative Blueprint LMs and bidirectional encoders.
- **Universal 2D/3D mRoPE, Shared `VisionTower` & Quantized `UnifiedKvCache` (`#348`, `#350`)**: Added reusable 2D/3D mRoPE kernels, shared `VisionTower`, and quantized `UnifiedKvCache` across model families.

### Performance — Delayed-Scaling FP8 Training, Vectorized FP8 Paged KV & MovieRoll CUDA/Metal 4 NAX (`tensa-ops`, `tensa-lm-train`, `tensa-movieroll`, `#300`, `#328`, `#334`, `#340`, `#351`)
- **Native Delayed-Scaling FP8 Tensor Core Training (`tensa-lm-train`, `#340`)**: Wired delayed-scaling FP8 Tensor Core training end-to-end.
- **FP8 Paged KV & Fine-Grained Decode Buckets (`tensa-ops`, `tensa-lm-train`, `#351`)**: Routed FP8 KV cold prefill to FA2, vectorized CUDA FP8 paged KV kernels, and added fine-grained decode buckets.
- **MovieRoll CUDA & Apple Silicon Metal 4 NAX (`tensa-movieroll`, `#300`, `#334`)**: Shipped Round 3 CUDA FP8 W8A8 DiT GEMMs, Sage2 KV encode, and async multi-stream VAE overlap alongside Metal 4 NAX SpargeAttn, direct Conv3D, NAX VAE attention, and large-M INT8 speedups.
- **Metal Kernel Correctness (`tensa-ops`, `#328`)**: Fixed Metal grouped NVFP/MXFP8 MoE tile bounds, NAX SDPA NaN isolation, and implicit-conv validation.

### Changed & Fixed — Shader Ratchet, Repo-Wide DRY Consolidation & Boundary Gates (`#332`, `#335`, `#337`, `#350`, `#352`–`#364`)
- **Permanent Model-Private Shader Ratchet (`#350`, `#352`, `#355`, `#359`, `#362`, `#363`)**: Added `make check-model-shader-ratchet` and deleted duplicated generic shaders across Qwen4, MovieRoll, Wan, Groova, Fish-Realtime, Index-TTS, ACE-Music, Unlimited-SVG, Cohere-ASR, VoxCPM, and LTX in favor of `tensa-ops`.
- **Model, Server & Test Consolidation (`#332`, `#335`, `#337`, `#353`, `#354`, `#356`, `#357`, `#360`, `#364`)**: Migrated legacy Qwen3 and FLUX.1-schnell onto `tensa-model-kit`, unified `chat_runtime` and multimodal server glue, deduplicated `cpu_ref` math and E2E test harnesses, fixed a MovieRoll live-stream race condition (`#364`), and modularized all remaining `>1,100` LOC workspace files under the CI boundary gate.

## [0.21.0] - 2026-12-31

Major multimodal, serving, and CUDA/Metal performance release adding **3 new native model families** (**MovieRoll** streaming long-form video, **GroovaMusic** music generation + Studio workbench, and **LLaDA3.0-Live** full-duplex speech-to-speech — bringing `tensa` to **22 model families** and **52 public `tensa-*` crates**), **PagedAttention + Continuous Batching (`max_num_seqs=1024`) + Radix Prefix Cache + `tensa batch-infer` (`clade:RFC-172`)**, **native GGUF v3 reader & Qwen4 GGUF loader**, **Qwen3-Embedding/Reranker + `POST /v1/rerank`**, **`tensa-model-kit` shared DiT/hybrid-cache/WeightSource toolkit**, **Studio Phases 1–4 closed-loop flywheel & multi-model eval arena**, and **end-to-end CUDA/Metal training & inference breakthroughs**.

### Added — New Model Families, Native GGUF v3 & Reranker Serving (`tensa-movieroll`, `tensa-groova`, `tensa-llada3-live`, `tensa-qwen3`, `tensa-qwen4`, `tensa-server-builtins`, `#267`, `#292`, `#301`, `#302`, `#312`, `#317`, `#321`, `#325`)
- **MovieRoll (`tensa-movieroll`, `#267`, `#292`)**: Native Metal 4 NAX & CUDA streaming long-form video serving engine for Tencent-Hunyuan MovieRoll with real-time CUDA optimizations (SageAttention2 FP8, SpargeAttn, FP8 3D VAE, and fused INT8 epilogues).
- **GroovaMusic (`tensa-groova`, `apps/studio`, `#301`)**: Native Metal NAX & CUDA GroovaMusic generation engine with integrated Studio workbench.
- **LLaDA3.0-Live (`tensa-llada3-live`, `tensa-ops`, `#302`)**: Native full-duplex speech-to-speech engine with shared MLA, KDA, RoPE-Shift, and Code2Wav ops.
- **Native GGUF v3 & Multi-Format `WeightSource` (`tensa-core`, `tensa-ops`, `tensa-model-kit`, `tensa-qwen4`, `#312`, `#317`, `#321`)**: Added zero-unsafe GGUF v3 reader, fused K/I-quant kernels (`Q5_K`, `IQ4_NL`, `Q3_K`), 2D Block-FP8, AWQ/GPTQ repackers, fused 3D MoE kernels, unified `WeightSource` (Safetensors + GGUF), and native Qwen4 GGUF detection/loading.
- **Qwen3-Embedding, Qwen3-Reranker & `POST /v1/rerank` (`tensa-qwen3`, `tensa-server-builtins`, `#325`)**: Added dedicated Qwen3-Embedding and Qwen3-Reranker engines plus OpenAI/Cohere-compatible `POST /v1/rerank` server plugin.

### Added — PagedAttention, Continuous Batching & `tensa-model-kit` (`tensa-ops`, `tensa-lm-train`, `tensa-model-kit`, `tensa-server`, `tensa-cli`, `#273`, `#278`, `#303`, `#322`, `#326`)
- **High-Throughput Continuous Batching (`clade:RFC-172`, `#273`, `#278`)**: Added PagedAttention, Radix Prefix Cache, `ContinuousBatchEngine` (scaled to `max_num_seqs = 1024` with VRAM-adaptive auto-sizing), and `tensa batch-infer`.
- **`tensa-model-kit` Shared Model Platform (`#303`, `#309`–`#311`, `#314`, `#322`, `#326`)**: Consolidated model build, Hub, sampler, `SafetensorsRepo`, and `WeightSource` scaffolding across model families; added `SharedDiffusionOps` + `model_kit::diffusion` DiT toolkit, block-sparse attention ops, and heterogeneous hybrid state cache.

### Added — Studio Phases 1–4 Closed-Loop Flywheel & Multi-Model Eval Arena (`tensa-studio`, `tensa-server`, `apps/studio`, `#271`, `#272`, `#276`, `#284`)
- Completed **Studio Phases 1–4**: restored Train tab in serve mode with hot-mounted LoRA chat, added multimodal/audio feedback flywheel and table dataset/token inspector, artifact registry, hyperparameter sweeps, PocketPy script runner, multi-model eval arena, and live hardware telemetry.

### Performance — Training P0–P2, Inference P1–P2 & CUDA/Metal Kernel Fusion (`tensa-ops`, `tensa-cuda`, `tensa-lm-train`, `tensa-audio-train`, `tensa-tensor`, `tensa-autograd`, `tensa-nemotron`, `tensa-server`, `#269`, `#279`, `#280`, `#283`, `#285`–`#290`, `#294`–`#296`, `#299`, `#307`, `#318`)
- **Training P0/P1/P2**: Full-step & multi-bucket grad-accum CUDA graphs, shared-weight GRPO/on-policy distillation rollout bridge, `sm_89+`/Blackwell FP8 training path, SM80+ Tensor Core varlen FlashAttention-2 forward & backward, native BF16 GEMM/strided-BMM/SDPA, multi-tensor fused AdamW, fused QKV and Gate/Up projections, nullspace orthogonal graft merge, `(K+1)`-bucket top-K KL, Causal-LM teacher scoring / delayed QAT / best-eval reranker checkpointing, and fused Conformer/ASR sequence ops + logit-free `LinearTdtLoss` + GPU audio augment.
- **Inference P1/P2**: Unified Marlin Q4/Q8 Tensor Core optimization & wide-N closure, zero-update CUDA decode graphs, shared speculative decoding, prefix snapshot caching, SM80+ paged FA2 prefill, fused QKV norm+RoPE+scatter + `add_rmsnorm`, `bf16_gemv_nr2`, O(1) streaming detokenization, Nemotron-H SSM quant + MoE acceleration, and lazy Qwen4 startup.
- **Tensor & Autograd**: Native-dtype `CatSlice` cat/pad, parallel atomic `scatter_add`, and `I32` `linear_tdt` offsets.

### Changed & Fixed — Modularization, Memory Telemetry & CUDA CI Hygiene (`#270`, `#274`, `#275`, `#293`, `#297`, `#298`, `#304`, `#306`, `#315`, `#316`, `#320`, `#323`, `#324`)
- Modularized all >1,100 LOC monoliths across `tensa-cuda`, `tensa-ops`, `tensa-lm-train`, `tensa-qwen4`, `tensa-qwen4-backend`, `tensa-strands-decider`, and `tensa-server-builtins`; consolidated chat serving runtime into `chat_runtime` and generic model shaders into `tensa-ops`.
- Refined macOS available memory telemetry for purgeable and compressible inactive pages (`#298`), excluded eager `--lm-model` from `ModelManager` preload lookup (`#297`), and added repo-wide CUDA source hygiene + zero-GPU offline NVRTC compile gate (`#293`).

## [0.20.0] - 2026-12-30

Major reliability, cross-process sharing, distillation, and inference/training performance release adding **unified OS/GPU memory protection & dual-track cross-process model sharing** (preventing Apple Silicon unified-memory hard reboots and CUDA OOM across `serve`, CLI, training, and tests), **independent `teacher.quant` + offline `cache-topk` distillation + batched BF16 reranker/ASR training**, **ACE-Music 15× faster loading & DSpark 5-layer speculative decoding**, **5 core training engine optimizations**, and **lossless Qwen4 Metal 3 decode / wide-GPU optimizations** — publishing **48 public `tensa-*` crates**.

### Added — Unified Memory Protection, Cross-Process `flock` Ledger & Dual-Track Model Sharing (`tensa-core`, `tensa-metal`, `tensa-cuda`, `tensa-cpu`, `tensa-runtime`, `tensa-server`, `tensa-lm-train`, `tensa-cli`, `#265`)
- **Live OS/GPU Memory Telemetry & Anti-Reboot Guardrails (`tensa-core`, `tensa-metal`, `tensa-cuda`, `tensa-cpu`)**:
  - Added live macOS `host_statistics64` / `sysctl` telemetry + `MTLResidencySet` wired-headroom enforcement in `tensa-metal`, live `cuMemGetInfo_v2` headroom enforcement in `tensa-cuda`, and OS RAM availability checks in `tensa-cpu`.
  - Added safety-reserve policy (`MemoryPolicy`), zero-unsafe cross-process `flock` reservation ledger (`ReservationLedger`, auto-released on crash/exit), 128 MiB cumulative small-allocation guard stride on Metal/CUDA, upfront full-model preflight reservations across `tensa-qwen4` (`--ple-disk`-aware), `tensa-gemma4` (quant-aware), `tensa-nemotron`, and `tensa-inkling2`, plus exact `TrainingPlan::peak_vram_bytes` preflight in `tensa-lm-train` and CLI `train`.
- **Dual-Track Cross-Process Model Sharing**:
  - **Scheme A (Singleton Daemon + Default UDS & CLI Conflict Guard)**: `tensa serve` binds `~/.tensa/daemon.sock` by default and rejects duplicate launches unless `--allow-multiple` is passed; `EndpointRegistryGuard` performs concurrent endpoint discovery + stale pruning; CLI uses direct UDS transport (`reqwest` `.no_proxy().unix_socket()`) and guards local GPU loads when a daemon holds models (`--evict-daemon`, `--strict-no-local`); `ModelManager::sweep_under_memory_pressure` proactively evicts idle unpinned models under OS memory pressure.
  - **Scheme B (Zero-Copy Shared Weight `mmap`)**: Added 16 KiB page-aligned content-addressed `SharedArenaCache` (with 80 GiB LRU disk quota / `TENSA_SHARED_ARENA_MAX_GIB`), `UnifiedArenaBuilder::build_shared` (wired into `tensa-qwen3`), `mmap(PROT_READ, MAP_SHARED)` + `madvise(MADV_WILLNEED)` + `MTLDevice::newBufferWithBytesNoCopy` (with `block2::RcBlock` deallocator), and direct zero-copy unpadded `.safetensors` shard `mmap` in `SafetensorsRepo::load_buffer` with `wire_buffers` pointer deduplication.
  - **Apple M5 Pro 256 MiB A/B Benchmark**: Warm shared `mmap` + `MADV_WILLNEED` hits **`4.94 ms`** vs `pread` **`38.17 ms`** and sustains **`201.3 GB/s`** vs **`162.5 GB/s`** with bit-exact GPU outputs.

### Added — Independent Teacher Quantization, Offline `cache-topk` Distillation & Batched BF16 Reranker/ASR (`tensa-lm-train`, `tensa-cli`, `tensa-qwen4`, `tensa-gemma4`, `#251`)
- Added independent `teacher.quant` configuration and offline `tensa train cache-topk` teacher logit extractor (supporting `Qwen4` and `Gemma4` teacher backbones) so students can distill from precomputed Top-K teacher distributions without co-locating teacher + student weights.
- Upgraded `tensa-lm-train` bidirectional reranker and AuT ASR training loops with batched BF16 execution and reduced per-step synchronization overhead.

### Performance — ACE-Music 15× Faster Loading & DSpark 5-Layer Speculative Decoding (`tensa-ace-music`, `#264`, `eb5c3561`)
- **DSpark 5-Layer Speculative Drafter (`lm/dspark_model.rs`)**: Integrated official ACE-Music-V1-Flash 5-layer speculative drafter on native Metal and CUDA, reusing the target LM's INT4 `embed_tokens`/`lm_head` (saving 2.3 GiB), caching quantized drafter weights in `QuantCache`, with non-destructive GDN verification (`0.00000` drift vs 1-by-1) and compile-time static-M `qmv_m2..m8` kernels keeping 5-token verify at `1.20×` single-token decode latency.
- **15× Faster Loading & End-to-End Metal/CUDA Acceleration**: Added native MLX 4-bit safetensors loader, atomic BLAKE3-keyed on-disk `QuantCache`, concurrent component loading (**`9.19s → 0.49–0.65s`** warm, **`1.44s`** cold), Metal 4 NAX 64×64×32 double-buffered conv2d/conv_transpose2d, async GPU/CPU iSTFT overlap, and branchless polyphase SIMD mastering (**`1.71s → 0.07s`**).

### Performance — 5 Core Training Engine Optimizations & Qwen4 Metal 3 / Wide-GPU Decode (`tensa-tensor`, `tensa-autograd`, `tensa-optim`, `tensa-ops`, `tensa-qwen4`, `#260`, `#261`, `#262`)
- **Core Training Engine (`#262`)**: Backend-aware `CachingAllocator` caps (`1 GiB` CPU / `4 GiB` Metal / `8 GiB` CUDA, overridable via `TENSA_MAX_CACHE_MB`), single-allocation zero-sync `Variable::gather` backward (`scatter_add_nd_zeros`), cached single-sync `clip_grad_norm`, fused half-split (NeoX) RoPE kernel & single-node autograd (`rope_1d` 9 nodes → 1), and extended `FusedAppleCceFn` with optional `label_smoothing`, differentiable output bias `[V]`, and per-position `token_weights [S]`.
- **Qwen4 Metal 3 & Wide-GPU Optimizations (`#260`, `#261`)**: Lossless Metal 3 decode & wide-GPU launch tuning (`moe_router_matvec_bf16_wide_native`, `fuse_moe_shared_down`, non-NAX `grouped_moe_min_s=17`), bit-exact fused solo/MTP DeltaNet step + gated RMSNorm eliminating 30 barriers/dispatches per decode step, Layer-0/Layer-1 async Disk PLE overlap, QSA barrier fix in `encode_mixer_core`, and `PrefillAccelerator::preferred_solo_window_chunks()`.

### Fixed & Docs — Studio, ASR, Server Builtins & Community Extensions (`2ad26dac`, `d1104ac7`, `#263`)
- Fixed Studio chat model desync, Chotu-TTS WASM bundling, large ASR video multipart uploads, and AceMusic `loop/config.json` validation via shared detector helper; featured `tensa-ane` community extension for pre-M5 Apple Silicon Macs in README.

## [0.19.0] - 2026-12-29

Major training & scripting release introducing **embedded PocketPy v2.2.1 zero-compile Python 3 training & scripting (`tensa run`, `tensa-pocketpy-sys`, `tensa-script`)** with full P0 hardware performance (`autocast`, `checkpoint`, `StepRunner` whole-step zero-sync CUDA Graph, `tensa.Module`, IDE `tensa.pyi` stubs, and hardened multi-layer sandbox) alongside **Wave-7 streaming dequant + `cuBLASLt` Tensor Core QLoRA & zero-buffer fused LoRA forward** — publishing **48 public `tensa-*` crates**.

### Added — Embedded PocketPy v2.2.1 Zero-Compile Python Training Runtime (`tensa-pocketpy-sys`, `tensa-script`, `tensa-lm-train`, `tensa-cli`, `#258`)
- **`tensa-pocketpy-sys` (Vendored PocketPy v2.2.1 C11 Engine)**:
  - Isolated, minimal `unsafe` FFI crate bundling MIT-licensed PocketPy v2.2.1 (no external CPython/NumPy/PyTorch installation), hardened sandbox build (`PK_ENABLE_OS=0`, `PK_ENABLE_THREADS=0`, disabled `os`/`sys`/`io`/`subprocess`/`socket`/`ctypes`), deterministic wall-clock/bytecode trace timeout guard, and custom heap-budgeted allocator (`--max-heap-mb`).
- **`tensa-script` (`tensa` Embedded Python Module & `ScriptEngine`)**:
  - **Opaque `Tensor` / `Variable` / `Optimizer` / `Session` Handles + RAII `tensa.scope()`**: Zero-copy native GPU execution on CPU, Apple Silicon Metal, and NVIDIA CUDA with automatic handle reclamation and strict `#![forbid(unsafe_code)]`.
  - **P0 Hardware Performance & Ergonomics**:
    - Native AMP (`with tensa.autocast("bf16" | "fp16" | "fp8"):`), `tensa.GradScaler`, activation checkpointing (`tensa.checkpoint(fn, *args)`), GPU-CPU sync auditing (`with tensa.audit_sync("warn" | "error"):`), and `tensa.StepRunner` with **whole-step zero-sync CUDA Graph capture/replay** (`run_step_zero_sync`) and 16-byte GPU `device_step` control buffer.
    - Pure-Python `tensa.Module` base class (`parameters()`, `named_parameters()`, `state_dict()`, `load_state_dict()`, `save_safetensors()`/`load_safetensors()`, `train()`/`eval()`, `zero_grad()`, `num_parameters()`) plus built-in layers (`Linear`, `RmsNorm`, `LayerNorm`, `Embedding`, `Conv2d`, `MultiHeadAttention`), `AdamW` / `SGD`, `@tensa.compile` JIT fusion, and in-process 7-primitive `tensa.Session` (SFT/DPO/GRPO rollouts + analytical linear RL gradients).
    - Complete PEP 484 type stubs via `tensa run --emit-stubs tensa.pyi` (Pyright / Pylance / mypy) and sandboxed multi-file local `import` loader.
  - **Hardened Defense-in-Depth Sandbox**: Split `--read-dir` / `--write-dir` (`--allow-dir`) capabilities, canonicalized path containment rejecting `..`, NULs, and symlink escapes, VM heap cap (`--max-heap-mb`), VRAM budget enforcement via `PoolAllocator` (`--max-vram-mb`), execution timeout (`--timeout-ms`), and strict `--audit-sync` gate.
- **In-Process Sandboxed Python GRPO Reward Verifiers (`tensa-lm-train`)**:
  - Added `--reward py:<file.py>` and `--reward py-expr:<expr>` verifiers executing directly inside a fresh isolated PocketPy VM per evaluation (zero subprocess fork overhead, strict timeout + heap cap, zero filesystem/network access).
- **CLI Subcommand (`tensa-cli`)**:
  - Added `tensa run [<script.py> | -c <code> | --emit-stubs <path>]` with `--device`, `--read-dir`, `--write-dir`, `--max-heap-mb`, `--max-vram-mb`, `--timeout-ms`, `--audit-sync`, `--stats`, and `-- <script-args...>`.

### Performance — Wave-7 Streaming Dequant + `cuBLASLt` QLoRA & Zero-Buffer Fused LoRA Forward (`tensa-ops`, `tensa-lm-train`, `#259`)
- **Streaming Vectorized Q4/Q8 → BF16 Dequant + L2-Hot `cuBLASLt` Tensor Core QLoRA (`M >= 128`)**:
  - Added `qdequant_{4b,8b}_to_bf16_vec` (30–32 regs, 0 barriers, 0 B spill on SM80/SM90) + `qmm_nt_bf16_with_scratch` / `qmm_nn_bf16_with_scratch` backed by a single fixed-address reusable `dequant_w_scratch` buffer (`<= 192 MiB`, Whole-Step CUDA Graph compatible).
- **Zero-Buffer Fused LoRA Forward Accumulation (`bf16_gemm_nt_accum`)**:
  - Eliminated `30.2 GiB/step` HBM traffic and 504 `add_scaled_bf16` launches/step in `decoder.rs`, shrinking `lora_delta` (`86 MiB → ~22 KiB`) for net `-60 MiB` (Q4 QLoRA) / `-90 MiB` (BF16 LoRA) VRAM savings.
- **NVIDIA A100-SXM4-40GB Measured Results (`Qwen2.5-3B-Instruct`, `bs=4 × seq=1024`, `rank=16`)**:
  - Q4 QLoRA: **`8,568.2 tok/s`** (`478.0 ms/step`, `3.85 / 4.56 GiB`) — **1.54×** over TC128, **1.41×** over PyTorch Eager BF16 LoRA, and **1.04×** over `torch.compile` + FA2 BF16 LoRA at **29% peak VRAM**.
  - Q8 QLoRA: **`8,515.2 tok/s`** (`481.0 ms/step`, `5.14 / 5.87 GiB`); BF16 LoRA: **`8,854.8 tok/s`** (`462.6 ms/step`, `-90 MiB` VRAM).

## [0.18.0] - 2026-12-29

Major platform release adding **native fused ASR sequence-transduction losses (CTC & unified unpruned/pruned RNN-T/TDT)**, **4D-VQ / 4D-RVQ STE QAT**, **pluggable `TensaHost` / standalone `tensa-studio`**, **Waves 1–4 single-GPU RL/QAT/MXFP8/NVFP4 training**, **Blackwell SM120a W4A4 FP4 Tensor Cores**, and **whole-step CUDA Graph capture** — publishing **46 public `tensa-*` crates**.

### Added — Native Fused ASR Sequence Losses & 4D-VQ STE QAT (`tensa-ops`, `tensa-autograd`, `tensa-audio-train`, `#257`)
- **`tensa-ops::seq_loss` (`SharedSeqLossOps`)** across CPU (`cpu_seq_loss.rs`), Apple Metal 2/3/4 (`seq_loss.metal`), and NVIDIA CUDA SM80+ (`seq_loss.cu`):
  - **Fused CTC Loss (`ctc_loss_fwd_bwd_f32`)**: vectorized online log-softmax + 2-level checkpointed forward-backward log-space DP (`<= 31.1 KiB` shared memory, zero atomics, zero external scratch buffers) supporting arbitrary sequence lengths `T` and `U <= 512`.
  - **Unified Pruned & Full RNN-T / TDT Loss (`tdt_loss_fwd_bwd_f32`)**: anti-diagonal wavefront-parallel (`k = t + u`) alpha/beta DP + coalesced fused token & duration gradient writeback supporting standard RNN-T (`num_durations = 0`), full TDT, pruned TDT with per-frame `offsets`, `sigma`, and differentiable `fastemit_lambda`.
- **`tensa-ops::vq4d_qat` (`SharedQatOps` extension)** across CPU, Metal (`qat_ste.metal`), and CUDA (`qat_ste.cu`):
  - **4D-VQ (2-bit) & 4D-RVQ (3-bit) STE QAT (`vq4d_ste_fwd_f32`, `vq4d_ste_bwd_codebook_f32`)**: shared-memory `float4` codebook caching (`K <= 256`, `<= 4 KiB`), deterministic zero-atomic codebook gradient reduction, and optional pinned `zero_centroid`.
- **`tensa-autograd` & `tensa-audio-train` Bridges**:
  - Added zero-sync `CustomFunction` ops `FusedCtcLossFn` / `ctc_loss`, `FusedTdtLossFn` / `tdt_loss`, and `FusedVq4dQatFn` / `fake_quantize_vq4d_ste` (verified via CPU/Metal finite-difference gradient checks & `SyncAuditGuard`) and re-exported them in `tensa-audio-train`.

### Added — Pluggable `TensaHost`, Standalone `tensa-studio`, & Self-Evolving Training Waves 1–4 (`#237`–`#255`)
- **Pluggable `TensaHost` & Opt-In `tensa-server-builtins` (`#252`, `#255`)**: Decoupled server hosting from built-in model adapters, extracted standalone `tensa-studio`, added Qwen4 `PrefillAccelerator`, and hardened `serve` startup discovery.
- **Self-Evolving Training Stack (`#238`, `#239`, `#242`–`#248`)**: Shipped `tensa.artifact/1` sealing, Waves 1–4 (DAPO/GSPO/CISPO, SleepPool pause/resume co-location, Token Microscope, streaming GGUF v3 export, MXFP8/NVFP4 block-scaled training, FA4 conditional rescaling), AuT multimodal ASR & bidirectional listwise reranker training, and fused 1 MiB `LogZAnchor` regularizer.

### Performance — NVIDIA SM80+/SM120a CUDA Kernels & Whole-Step CUDA Graphs (`#240`, `#241`, `#250`, `#253`, `#254`, `#256`)
- Added SM80+ `128×128×32` Tensor Core fused QLoRA Q4/Q8 kernels (`#256`), whole-step CUDA Graph capture with zero-sync LoRA and single-barrier AdamW (`#254`), adaptive 16 MiB CCE/Distill and 96.5 KiB SM86/89/120 FA2 backward (`#253`), SM80 opt-in SMEM FA2 + fused MXFP8/NVFP4 (`#250`), Blackwell SM120a W4A4 FP4 Tensor Cores (`#241`), and two-tier pinned/HBM host buffers for `cuCheckpoint` compatibility (`#240`).

## [0.17.1] - 2026-12-28

Maintenance and audio-training release adding **differentiable autograd Multi-Resolution STFT / Log-Mel losses**, a **zero-GPU client-side Chotu-TTS browser workbench** in Tensa Studio, and **NVIDIA Blackwell SM120 CUDA kernel optimizations**.

### Added — Differentiable Audio Losses & Client-Side Speech Studio (`tensa-audio-train`, `apps/studio`, `#235`)
- **`tensa-audio-train::autograd_loss`**:
  - Added `AutogradSpecMelLoss` and `AutogradSpecMelConfig` built on `tensa-autograd::stft_diff` with peak-1.0 `make_unnormalized_mel_fb` preserving 3–12 kHz spectral gradients during TTS and vocoder training.
  - Added `DiscGenBridgeFn`: zero-copy `CustomFunction` bridge feeding `CombinedDisc` (HiFi-GAN MPD + MRD LSGAN + 37-layer feature matching) into any `Variable<B>` waveform generator.
  - Added reusable masked sequence losses (`masked_l1`, `masked_mse`, `masked_bce_logits`, `delta_std_loss`).
- **Tensa Studio (`apps/studio`)**:
  - Added `ChotuTtsWorkbench` powered by `chotu-tts-web@0.1.2` (64 KB pure-Rust WASM SIMD + 909 KB bilingual weights) as a fifth Speech Studio engine running 100% locally in the browser with zero server GPU usage.

### Performance — NVIDIA Blackwell SM120 CUDA Kernels (`tensa-cuda`, `tensa-ops`, `tensa-nemotron`, `tensa-inkling2`, `#232`, `#233`, `#234`)
- Added four-step warp-FFT STFT, `cuBLASLt` NCHW Conv2D, HBM small-buffer placement, Inkling-2 `dot4` fix, and Blackwell SM120 grouped BF16 MoE / coalesced SSD / parallel router optimizations.

## [0.17.0] - 2026-12-27

Cross-platform **BF16 NHWC 2D vision & diffusion training** release delivering native **NVIDIA Hopper `sm_90a` WGMMA + FlashAttention-3 + CUDA Graph** execution (`#228`, `#229`) alongside a complete **Apple Silicon Metal 3 & Metal 4 NAX BF16 NHWC vision training backend** (`#230`) — publishing **42 public `tensa-*` crates**.

### Added & Performance — Apple Silicon Metal 3/4 NAX BF16 NHWC Vision Training (`tensa-ops`, `#230`)
- **Complete Native Metal 3 & Metal 4 NAX `SharedVisionBf16TrainOps` Backend (`vision_bf16_train.metal`, `vision_bf16_train_metal.rs`)**:
  - Metal 4 NAX `mpp::tensor_ops::matmul2d` (`64×64×64` / `32×64×64`) + Metal 3 `simdgroup_bfloat8x8` tiled GEMMs (`NT`, `NN`, `TN->f32`) with Split-K NAX `TN` GEMM (`vbf16_gemm_tn_f32_nax[_bm64]_splitk`) for high-`K` small-`M/N` adapter `dW` layers and native Metal 3.0+ hardware `device atomic_float` accumulation.
  - Zero-materialization Metal 4 NAX Implicit 3×3 Conv2d (`fwd`, `fwd_dual`, `bwd_dx`, `bwd_dx_dual`, `bwd_dw`), vectorized NHWC `im2col`/`col2im`, deformable 3×3 Conv2d forward/backward, fused `GroupNorm+AddBias+SiLU`, `LayerNorm`, `GeGLU`, QKV split/concat, spatial pool/upsample/modulate, BF16 `FlashAttention-2` (`d32/d64/d128/d256` + `splitq`), and zero-sync device-side grad-norm clip + fused `AdamW+EMA+BF16` sync.
  - Compiles cleanly across Metal 2.4 / 3.1+ / 4.0 NAX (gracefully returning `Ok(None)` on Metal 2) with full numerical parity test coverage (`vision_bf16_train_metal_parity`).
- **Apple M5 Pro Measured Hardware Speedups (`--release`)**:
  - `Conv3x3 2×64×64×256→256 fwd+bwd_dx`: **`1.335 ms (14.48 TFLOPS)`** vs FP32 NCHW `5.863 ms` (**4.39× faster**).
  - `GEMM NT 4096×1024×1024`: **`0.544 ms (15.78 TFLOPS)`** vs FP32 NAX `1.343 ms` (**2.47× faster**).
  - `SDPA FA2 B=2 H=8 S=1024 D=64 fwd+bwd`: **`2.433 ms`** vs FP32 NAX `4.492 ms` (**1.85× faster**).

### Added & Performance — NVIDIA CUDA SM80+ & Hopper `sm_90a` WGMMA / FA3 / CUDA Graph Vision Training (`tensa-core`, `tensa-cuda`, `tensa-ops`, `#228`, `#229`)
- **Native BF16 NHWC Vision Training & Hopper `sm_90a` WGMMA (`vision_bf16_train.cu`, `vision_bf16_train_sm90a.cu`, `#228`, `#229`)**:
  - Added `--gpu-architecture=compute_90a` targeting with `sm90a` PTX cache separation, 2-stage `cp.async` swizzled SMEM (`SWIZZLE_32B`/`SWIZZLE_128B`) + `wgmma.mma_async.m64n64k16` 3×3 Implicit GEMM Conv2d (`fwd`, `fwd_dual` **1.55×**, `bwd_dx_dual` **1.24×**, spatial Split-P `bwd_dw` **1.97×**), and Hopper WGMMA FlashAttention-3 forward (`d128`: **1.40×** faster, `d256`).
  - Added horizontal dual-branch LoRA Implicit 3×3 Conv2d, saved-`H` LoRA backward (`lora_conv2d_nhwc_bf16_bwd_with_h`, `lora_linear_bf16_bwd_with_h`), QKV split/concat helpers, Hopper hardware `red.global.add.noftz.bf16x2` deformable backward, fused `GroupNorm+AddBias+SiLU`, `uint4` vectorized elementwise ops, device-side zero-sync grad-norm clip + fused `AdamW+EMA+BF16`, and opt-in Hopper/Ada FP8 (`E4M3`/`E5M2`) GEMM (`TENSA_CUDA_FP8=1`).
- **Stream-Capture CUDA Graphs, `cuBLASLt` Autotune, L2 Persistence & Pinned DMA (`tensa-core`, `tensa-cuda`, `#228`)**:
  - Full-step stream-capture CUDA Graph replay (interleaved NVRTC kernels + `cuBLASLt` BF16/FP8 GEMMs up to `16,384` ops/graph into 1 `cuGraphLaunch`), persistent `cuBLASLt` top-K (`K=8`) tactic autotune cache, SM80+/SM90 L2 access-policy window persistence (`Backend::set_l2_persistence`), and `64 MiB` write-combined pinned DMA staging ring with double-buffered async transfer stream overlap.
  - **NVIDIA H100 80GB HBM3 (`sm_90a`, 128×128 UNet LoRA, 1-Graph zero-sync replay)**: **`196.6 ms/step`** (`5.09 step/s`, `81.4 samples/s`) at `B=16` up to **`84.5 samples/s`** at `B=64` with 4-decimal FP32 baseline numerical parity.

## [0.16.0] - 2026-12-27

Hybrid Mamba-2 + MoE inference & NVIDIA H100 Tensor Core release introducing native **Nemotron-H (`Cascade-3-30B-A3B`)** inference with Apple Metal 4.1 NAX & NVIDIA CUDA SM75–SM90+ Tensor Core kernels (`tensa-nemotron`, `#222`) alongside major A100/H100 CUDA vision/training breakthroughs (**11.46× speedup**, beating PyTorch 2.14.1 + cuDNN by **1.25×–1.60×**, `#225`, `#226`, `#227`) — publishing **42 public `tensa-*` crates**.

### Added — Native Nemotron-H (`Cascade-3-30B-A3B`) Hybrid Mamba-2 + ReLU² MoE Engine (`tensa-nemotron`, `tensa-ops`, `#222`)
- **Dual-Backend Hybrid Operators in `tensa-ops`**:
  - Promoted `SharedMamba2Ops` (causal `conv1d+SiLU`, `T=1` SSM step, 4-stage bounded-scratch Chunked SSD, `MambaRMSNormGated`), `SharedMoeRouterOps` (single-dispatch fused BF16 linear + Sigmoid-Bias Top-K router eliminating 46 dispatches/barriers per decode token), `SharedRelu2MoeOps` (BF16, ModelOpt NVFP4 ungrouped/grouped, MXFP8, and MLX-Affine Q4/Q8 ungrouped/grouped with 32-token CSR grouped Metal 4.1 NAX `matmul2d` and `uint4` 128-bit vectorized QMV/MoE), and `SharedNopeAttnOps` (NoPE GQA FlashAttention-2 with BF16 and 4-bit Hadamard RotQ4 KV + Split-KV FlashDecoding) across Apple Metal 2/3/4.1 NAX and NVIDIA CUDA SM75–SM90+.
- **Multi-Dialect `tensa-nemotron` Engine & Server/Studio Integration**:
  - Supports BF16, MLX-4bit/8bit, and ModelOpt NVFP4 checkpoints with RFC-159 validated `CheckpointRoot`/`FileName` loading, turn-boundary `PrefixCache` snapshots, zero-replay hybrid Mamba-2 speculative decoding (`k=3` / `k=4` rolling SSM state rollback + GPU Top-K sampling), and full OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`), Anthropic (`/v1/messages` with `input_tokens` & `cache_read_input_tokens`), CLI, and Studio wiring.
  - **Apple M5 Pro (Metal 4.1 NAX, `Cascade-3-30B-A3B-MLX-4bit`)**: Prefill **`1,351.5 tok/s`** (`qmm_nax_4b_bn64`), single-step decode up to **`82.5 tok/s`** (`12.12 ms/tok`), GPU Top-K + zero-replay speculative decode up to **`91.01 tok/s`** (`1.86×` on structured/edit workloads with 100% greedy parity), warm `PrefixCache` TTFT **`138.9 ms`**, and **0-byte** steady-state unload leak.
  - **NVIDIA CUDA (SM75–SM90+, `CUDA 13.0`, `libnvrtc.so.13`)**: SM80+ Tensor Core FA2/MoE/NVFP4 kernels, 128-bit `uint4` QMV/LM-Head, and opt-in concurrent CUDA Graph DAG execution (`TENSA_CUDA_GRAPHS=1`), verified across `compute_75/80/89/90` with 26/26 real GPU conformance & parity tests passing.

### Performance — NVIDIA A100/H100 Tensor Cores, HBM3 Residency, Vision FA2 & PTX Cache (`tensa-cuda`, `tensa-ops`, `#225`, `#226`, `#227`)
- **11.46× H100 Speedup & Beats PyTorch + cuDNN (`#225`, `#226`)**:
  - Lowered `Placement::Host` threshold from `512 KiB` to `4 KiB` with async `cuMemPrefetchAsync` so LoRA weights/grads and activations stay HBM3-resident (`3.35 TB/s`) instead of traversing PCIe.
  - Enabled default TF32 Tensor Cores on SM80+ (opt-out `TENSA_CUDA_TF32=0`) with cached `cuBLASLt` execution plans, tiled convolutions, and register-resident FlashAttention-2 — accelerating 16-block 128×128 UNet LoRA (`B=4, r=32`) on NVIDIA H100 80GB HBM3 from **`247.52 ms -> 21.61 ms`** (`46.28 step/s`, **11.46×**), beating PyTorch 2.14.1 + cuDNN (`26.97–34.53 ms`) by **1.25×–1.60×**.
- **On-Disk PTX Cache, Async Memory Pool & Vision FA2 Wave 1 (`#227`)**:
  - Added content-addressed on-disk PTX caching (`TENSA_CUDA_CACHE_DIR` / `$XDG_CACHE_HOME/tensa/ptx`) cutting cold NVRTC startup from `~105s` to `<1s`, set `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD=u64::MAX` to prevent allocator thrashing across batches, and added opt-in `TENSA_CUDA_PROFILE_KERNELS=1` event profiling.
  - Vectorized `float4` loads, `ldmatrix.x2` row-major `sK`/`sV`, SFU `ex2.approx.ftz.f32`, dedicated `d256` forward/backward FA2 kernels with LSE persistence, and optimized conv/deform `col2im` & GPU loss/reduce ops.

### Fixed
- **CUDA Source Hygiene (`#224`)**: Removed invalid `.x` on scalar `thread_index_in_threadgroup()` in `crates/ops/cuda/vision_f32.cu` and added static CUDA source hygiene regression tests (`cuda_source_hygiene`).

## [0.15.0] - 2026-12-27

Platform-wide structured output & multimodal inference release introducing the model-independent `tensa-guidance` constrained-decoding crate (shared across Qwen4 and Gemma 4 with Metal/CUDA logit masking and atomic validated JSON delivery, `#220`), native **Inkling-2 (`inkling2_loop`)** looped MoE multimodal engine (`#217`), native **Fun-CosyVoice 3.0** bi-streaming GPU TTS (`#211`), pure-Rust **F5-TTS v1** with hot-swappable LoRA voices (`#214`, `#215`), and unified hardened checkpoint downloading in `tensa-hub` (`#218`, `#219`) — publishing **41 public `tensa-*` crates**.

### Added — Shared Constrained Decoding (`tensa-guidance`, Qwen4 & Gemma 4, `#220`)
- **Model-Independent `tensa-guidance` Crate (`crates/guidance`)**:
  - Typed `ResponseFormat` (`text`, `json_object`, `json_schema` with OpenAI-compatible nullable `strict`), borrowed `Mask`, `TokenConstraint`, `CompiledGrammar`, `GuidanceFactory`, `GrammarDriver`, and `OwnedGrammarDriver` (delayed activation + speculative rollback).
  - Optional `llguidance` and `hf` features with bounded 16-entry FIFO template caching compiled outside the cache lock, deep-cloned per-sequence `llguidance` lexer state to prevent cross-request DFA/error poisoning, `serde_json/preserve_order` to preserve JSON Schema property declaration order, linear-time `jsonschema` regex validation (`PatternOptions::regex()`) against ReDoS, and pre-queue `ResponseFormat::validate_bounds()` checks.
- **Gemma 4 Token-Level Grammar Masking & OpenAI `response_format` (`tensa-gemma4`, `tensa-gemma4-backbone`, `tensa-server-builtins`)**:
  - Added Metal and CUDA `gemma_mask_logits` kernels marking denied IDs as BF16 NaN while leaving allowed logits untouched (preserving exact BF16 ordering for masked greedy top-1 and `f32` softcap parity for stochastic sampling).
  - Added `Gemma4ChatModel::prepare_format`, `generate_with_grammar`, and `generate_formatted` enforcing masks from token 0 across cold, KV-cached, and image prompts with atomic post-validation delivery, honest `finish_reason: "length"` on extensible prefixes, and HTTP `422 Unprocessable Entity` (`length_limit_exceeded`) on incomplete truncation.
  - Migrated `tensa-qwen4` and `crates/server-builtins/src/qwen4` onto shared `tensa-guidance` primitives.

### Added — Native Inkling-2, Fun-CosyVoice 3.0 & F5-TTS v1 (`#211`, `#214`, `#215`, `#217`)
- **Native Inkling-2 (`tensa-inkling2`, `#217`)**: Native looped MoE (`inkling2_loop`) GPU inference engine with multimodal vision, MTP speculative decoding, requantization, and OpenAI/Anthropic/Responses server & Studio integration.
- **Native Fun-CosyVoice 3.0 (`tensa-cosyvoice3`, `#211`)**: Pure-Rust Metal/CUDA Flow + HiFT GPU inference engine with bi-streaming speech synthesis and Studio workbench.
- **Pure-Rust F5-TTS v1 & Hot-Swappable LoRA Voices (`#214`, `#215`)**: Fused DiT / BF16-NAX / LoRA primitives in `tensa-ops` and native F5-TTS v1 server & Studio integration with dynamic LoRA voice loading.

### Added & Fixed — Unified Hub & Checkpoint Security (`tensa-hub`, `tensa-core`, `#218`, `#219`)
- **Unified `tensa-hub` Crate & Path-Safety Validation (`#219`)**: Validated external checkpoint filenames (`weight_map` / `rfilename`) in `tensa-core`, consolidated Hugging Face downloaders into `tensa-hub`, and enforced the static hub path-safety gate (`make check-boundaries-static`).
- **Hugging Face Cache Symlinks (`#218`)**: Properly resolved Hugging Face snapshot symlinks when loading local checkpoints.

## [0.14.0] - 2026-12-26

High-throughput 2D vision & diffusion GPU operator release delivering zero-im2col Metal 4 NAX Implicit-GEMM Conv2d (**3.03× speedup** on Apple M5 Pro with 0 bytes intermediate scratch), native NHWC-BF16 resident vision ops, fused modulation+residual+activation, and per-channel INT8 W8A16 Conv2d (`#212`).

### Added — Zero-Im2Col Metal 4 NAX Conv2d, NHWC-BF16 & W8A16 (`tensa-ops`, `#212`)
- **Zero-Im2Col Metal 4 NAX Implicit-GEMM 2D Convolution (`conv2d_implicit_nax_bf16`, `_bn32`, `conv2d_implicit_nhwc_nax_bf16`)**:
  - Streams standard `[Cout, Cin, kh, kw]` BF16 weights directly via `DevBf16Tensor` (`BK=64`, zero `sB` staging, precomputed `s_c/s_kh/s_kw` zero-div indexing), eliminating the 9× global `im2col` write/read traffic and the `nhwc_bf16_to_nchw_f32` transpose pass while fusing `bias`, optional `residual`, and `VisionActivation` directly in FP32 cooperative-tensor registers (`3.49 ms -> 1.15 ms`, **3.03× speedup** on M5 Pro, `cos = 0.999998`).
  - Automatically active inside `SharedVisionOps::conv2d_nchw_bf16_w` on Apple10+ Metal 4 GPUs; skips `im2col` on `1x1` convolutions across Metal 3 and CUDA via `nchw_f32_to_nhwc_bf16`.
- **Native NHWC-BF16 Vision Primitives & Deep Elementwise Fusion**:
  - Added `nchw_f32_to_nhwc_bf16`, `group_norm_nhwc_bf16`, `channel_modulate_residual_nhwc_bf16`, and NCHW `channel_modulate_residual_f32` (collapsing `channel_modulate + add_scaled + activation` into 1 memory pass) across Metal and CUDA.
- **Per-Channel INT8 W8A16 2D Convolution (`conv2d_nchw_w8a16`, `quantize_conv2d_weights_per_channel_i8`)**:
  - Added `conv2d_implicit_nax_w8a16` / `_bn32` applying exact FP32 per-channel `w_scale[c_out]` in the register epilogue (**1.61× speedup** vs explicit BF16 `im2col`, 2× smaller weights, `cos >= 0.999`) with portable `dequant_conv_w8_to_bf16` fallback on Metal 3 and CUDA.

### Fixed
- **Backend Placement & GPU-less CI Hygiene (`#210`, `#212`)**: Honored `Placement` in `Backend` default fill/zero helpers and skipped GPU-only `dflash2` unit tests cleanly when no GPU device is present.

## [0.13.0] - 2026-12-26

Major architectural release inverting `tensa-server` into a zero-model-dependency pure plugin host kernel (publishing `tensa-server` as the 21st public platform crate on crates.io), consolidating all fragmented model families into unified `tensa-*` crates (reducing the workspace from **67 → 42 crates**), and unifying all workspace crates onto `version.workspace = true` (`clade:RFC-157`, `clade:DES-522`), together with CUDA JIT ABI & LogSumExp race fixes (`#206`) and expanded native audio training primitives (`#207`).

### Changed — Pure-Host `tensa-server` Kernel & `tensa-server-builtins`
- **Zero-Model `tensa-server` (`crates/server`)**:
  - Removed all `models/*` dependencies from `tensa-server`; `tensa-server` now depends solely on the published core platform crates (`tensa`, `tensa-core`, `tensa-runtime`) and exposes `default = []` + `cuda = ["tensa/cuda"]`.
  - Added strongly-typed host extension & adapter contracts (`crates/server/src/host/adapter.rs`, `crates/server/src/host/security.rs`): `ModelAdapter`, `CapabilityGroup`, `HostRegistrationContext`, `AdapterRegistration`, `ChatBackend`, `ChatBackendRegistration`, `SpeechBackend`, `RequestGuard`, `MetricsSource`, `HealthContributor`, `ShutdownHook` (LIFO drain + rollback on registration failure), `CheckpointDetector` (pluggable `HfCache` discovery), `HostAuthPolicy`, and `HostRateLimitPolicy`.
  - Added `tensa-server` to `make publish-crates` and `make check-crate-metadata` (**21 published platform crates**), verified with standalone `cargo package -p tensa-server --locked`.
- **Workspace-Only Built-In Adapters (`crates/server-builtins`, `publish = false`)**:
  - Relocated all 11 built-in model adapters, HTTP/SSE/WebSocket routers, offline discovery detectors, `/v1/train/sessions/*` training routes, and model integration tests into `tensa-server-builtins` consumed by `tensa-cli`.

### Changed — Model Family Consolidation & Unified `tensa-*` Naming (67 → 42 Crates)
- **Consolidated 9 Multi-Crate Model Families into Unified `tensa-*` Crates**:
  - `tensa-ace-music` (6 → 1), `tensa-ltx` (6 → 1), `tensa-wan` (5 → 1), `tensa-fish-realtime` (4 → 1).
  - `tensa-cohere-asr` (3 → 1), `tensa-index-tts` (3 → 1, eliminating the reverse `director` dev-dependency), `tensa-unlimited-svg` (3 → 1).
  - `tensa-voxcpm` (`metal-runtime` + `core` → 1) + isolated `#![allow(unsafe_code)]` macOS AudioToolbox FFI crate `tensa-voxcpm-au-timepitch` (preserving root `#![forbid(unsafe_code)]` on `tensa-voxcpm`).
  - `tensa-qwen4` (`core` + `tokenizer` + `engine` → 1) + shared `tensa-qwen4-backend` (reused by `tensa-fish-realtime`); workspace-only `qwen4-rs-conformance` & `qwen4-rs-reference` marked `publish = false`.
- **Unified Remaining Model Crates to `tensa-*` & Workspace Versioning**:
  - Renamed `gemma4-backbone` → `tensa-gemma4-backbone`, `gemma4-rs` → `tensa-gemma4`, `strands-decider` → `tensa-strands-decider`, `embedding-gemma2` → `tensa-embedding-gemma2`, and `flux-schnell-core` → `tensa-flux-schnell`.
  - Unified all 42 workspace member crates onto `version.workspace = true`, marked internal crates (`tensa-cli`, `tensa-conformance`, `tensa-server-builtins`, `qwen4-rs-conformance`, `qwen4-rs-reference`) with `publish = false`, and synchronized `deny.toml`, `Makefile`, CI workflows, and `docs/guides/architecture.md`.

### Added — Native Audio Training Primitives & Zero-Sync GPU Ops (`#207`)
- **`tensa-audio-train`**: Added `Vocos24k` vocoder, optimal-transport CFM (`cfm.rs`), and `WeSpeaker` speaker encoder modules (now depending on `tensa-nn`, `tensa-autograd`, `tensa-tensor`, and `tensa-ops`).
- **`tensa-tensor`, `tensa-data`, `tensa-ops`**: Added zero-sync GPU `cat`/`pad`, expanded Lance column decoding, and fixed CUDA audio kernel ABI.

### Fixed — JIT Fused Kernels (`#206`)
- **CUDA launch ABI**: JIT-fused CUDA kernels declared one leading `uint3` parameter while the runtime passes two, so every buffer and uniform was read from the wrong slot. The emitter and the runtime now share one definition (`tensa_core::CUDA_LAUNCH_PARAMS` / `cuda_launch_args`).
- **`INFINITY` under NVRTC**: fused `Max` and `LogSumExp` reductions used `INFINITY`, which NVRTC does not define; the generated source now defines it.
- **`LogSumExp` shared-memory race**: fused CUDA and Metal `LogSumExp` kernels reused `sg_buf[0]` to broadcast `row_max` before pass 2 overwrote `sg_buf[sg]` without an intervening barrier; `row_max` now uses its own shared/threadgroup scalar.

## [0.12.1] - 2026-12-26

Patch release shrinking embedded Metal `.metallib` payloads by up to **87%** (**4.00 MiB → 519 KiB**) for Apple Silicon macOS 14+ / iOS 17+ FP16 inference consumers (`clade:DES-509`).

### Added — `ShaderTiers::Metal3Only`, Preprocessor Defines & Precision-Trimmed `tensa-ops`
- **`tensa-metal-build`**:
  - Added `ShaderTiers::Metal3Only` compiling a single portable Metal 3.1/3.2 `.metallib` (`macOS 14.0+` / `iOS 17.0+`) without duplicating legacy Metal 2.4 or Metal 4.0/4.1 payloads.
  - Added `MetalBuildConfig::define(...)` (`pub defines: Vec<String>`) forwarding `-D<macro>` flags to `xcrun metal`.
- **`tensa-ops`**:
  - Added opt-in `metal3-only` Cargo feature (excluded from `default` so full Metal 2.4/3.1/4.0/4.1 NAX training & server builds remain unchanged).
  - Gated FP16 (`half`) vs BF16 (`bfloat`) kernel instantiations in `infer_quant_common.metal`, `infer_attn_lora.metal`, and `audio_infer.metal` behind `TENSA_SELECT_DTYPES` / `TENSA_ENABLE_F16` / `TENSA_ENABLE_BF16`, cutting FP16-only single-tier `.metallib` size from **1,026 KiB → 519 KiB** and 4-tier total from **4,101 KiB → 519 KiB**.

## [0.12.0] - 2026-12-26

Feature release adding two standalone, backend-generic (`Metal 2/3/4 + iOS Metal 3.1 + CUDA`), `#![forbid(unsafe_code)]`, zero-`tensa-cpu` / zero-`libc++` inference model crates (`tensa-qwen3` and `tensa-qwen3-asr`, `clade:DES-509`).

### Added — `tensa-qwen3` & `tensa-qwen3-asr` Model Crates
- **`tensa-qwen3` (`models/qwen3/crates/engine`)**:
  - Backend-generic `BidirQwen3<B>` (unmasked bidirectional encoder backbone) and `CausalQwen3<B>` (causal decoder with hot-mounted `LoraAdapter<B>`, O(1) linear KV prefix caching, chunked prefill, batch 2-stage GPU `argmax` for `k=8` PLD speculative verification, candidate log-prob scoring, and idle `trim_memory()`).
  - Zero tokenizer coupling (`&[u32]` token IDs), single-buffer `UnifiedArenaBuilder` `pread` weight loader (`Q3`/`Q4`/`Q6`/`Q8` MLX-affine quantized weights), and zero transitive `tensa-cpu`/`faer`/`libc++` dependencies.
- **`tensa-qwen3-asr` (`models/qwen3-asr/crates/engine`)**:
  - Backend-generic `Qwen3Asr<B>` executing the complete `Qwen3-ASR` stack (`AuT` 3-layer Conv2d + Windowed `AudioTower` + Qwen3 Text Decoder + Dual-Path Audio/Decoder `LoRA` + L1 1.0 s CNN / L2 8.0 s Window `AsrAudioCache` + exact causal KV prefix reuse + GPU sparse logit biasing + fused `argmax + LogSumExp` + parallel speculative verification + `trim_memory()`).
  - Reuses `tensa-qwen3` weight planners and `tensa-ops` (`default-features = false, features = ["infer-f16", "infer-audio"]`) for clean iOS/macOS/CUDA builds.
- **Release Tooling**: Added `tensa-qwen3` and `tensa-qwen3-asr` to `make publish-crates` and `make check-crate-metadata` (20 public crates).

## [0.11.1] - 2026-12-26

Patch release making `tensa-cpu` and `rayon` optional behind the `cpu` feature in `tensa-ops` (enabled by default for 100% backward compatibility) and shipping the 1,150-test orthogonal E2E coverage & 19 bug fixes (`#192`).

### Changed — Optional CPU Backend in `tensa-ops`
- **`tensa-ops` `cpu` Feature**: Moved `tensa-cpu` and `rayon` to optional dependencies gated by `cpu = ["dep:tensa-cpu", "dep:rayon"]` (included in `default`). GPU-only inference consumers using `default-features = false, features = ["infer-f16", "infer-audio"]` (such as iOS/macOS Swift/Xcode apps) drop 60+ transitive CPU numerical crates (`faer`, `gemm`, `pulp`, `spindle`, `rayon`) and no longer require linking `-lc++`.
- **Feature-Gated Unit & Integration Tests**: Added `required-features = ["cpu"]` to `cpu_train_parity` / `full_train_ops_parity` and accurate `#[cfg(feature = "...")]` gates to `tensa-ops` unit tests so `cargo test -p tensa-ops --no-default-features --features infer-f16,infer-audio --lib` passes cleanly.

### Fixed — Orthogonal E2E Suite & 19 Surfaced Fixes (`#192`)
- Added 1,150 orthogonal end-to-end tests across all 23 domains and resolved 19 surfaced edge-case bugs.

## [0.11.0] - 2026-12-25

Feature release adding **iOS Metal 3.1 AOT shader builds & feature-driven `.metallib` trimming**, **generic FP16/BF16 inference & audio-encoder ops (`SharedInferOps`, `SharedAudioInferOps`) with 1:1 Metal/CUDA parity**, **symmetric Metal/CUDA BF16 2D vision ops**, a zero-`unsafe` **`UnifiedArenaBuilder` single-buffer weight arena**, and **native `EmbeddingGemma 2` multimodal embeddings (`POST /v1/embeddings`)**.

### Added — iOS Metal 3.1 AOT, Shader Trimming & Zero-Unsafe Weight Arena (`#190`)
- **`tensa-metal-build` iOS Device/Simulator AOT & Allowlist Filtering**: Added `target_os = "ios"` support (`iphoneos` `-mios-version-min=17.0` and `iphonesimulator` `-miphonesimulator-version-min=17.0` with portable `-std=metal3.1`) plus `MetalBuildConfig::include_files(...)` so multi-feature crates compile only enabled shaders.
- **`tensa-metal` iOS Parity**: Enabled `F_NOCACHE` (`set_file_nocache`) on `target_os = "ios"` alongside macOS.
- **`tensa-core::UnifiedArenaBuilder`**: `#![forbid(unsafe_code)]` 256-byte aligned single-buffer safetensors arena builder with direct `pread`, F16/BF16 conversion, and FP16 overflow/NaN validation.

### Added — Generic FP16/BF16 Inference & Audio Frontend Ops (`#194`)
- **`tensa-ops` Cargo Feature Shader Trimming & iOS Support**: Added `infer-bf16`, `infer-f32`, `infer-f16`, `infer-audio`, `train`, `train-vision`, and `train-audio` features (`default` enables all for 100% workspace compatibility; `--no-default-features --features infer-f16,infer-audio` trims iOS `.metallib` from 10.0 MB full 4-tier bundle down to **1.0 MB** with zero training kernels).
- **`SharedInferOps<B>` (`ActivationDType::F16` & `Bf16`, Metal 2.4/3.1/4.0 + iOS 3.1 + CUDA 1:1 Mirror)**: MLX-affine Q4/Q6/Q8 embedding lookup, Q3/Q4/Q6/Q8 QMV, narrow 4-bit QMV, fused interleaved Gate+Up SwiGLU QMV/QMM, zero-spill fixed-`M` (`M = 2..=8`) QMM, hardware-tiled QMM (`simdgroup_half8x8` / `simdgroup_float8x8`), zero-barrier RMSNorm, fused QK-Norm + Neox RoPE + KV pool scatter, tree-paged / bidirectional GQA attention, 4-simdgroup split-KV causal FlashDecoding, split/interleaved SwiGLU, strided low-rank LoRA down/up-add, race-free sparse logit biasing, and two-stage GPU argmax / argmax+LogSumExp.
- **`SharedAudioInferOps<B>` (`F16` & `Bf16`, Metal + CUDA 1:1 Mirror)**: NHWC 3×3 stride-2 pad-1 `im2col`, dense tiled GEMM (optional bias, exact erf GELU, residual add), `[B, F, T, C] -> [B, T, C*F]` reorder, chunked sinusoidal positional embedding compaction, LayerNorm, fused bias+activation, and block-diagonal windowed MHA.

### Added — Native `EmbeddingGemma 2` Multimodal Engine & Symmetric BF16 2D Vision Ops (`#191`, `#193`)
- **`embedding-gemma2` + `POST /v1/embeddings` (`#191`)**: Native pure-Rust `EmbeddingGemma 2` multimodal text+vision embedding engine integrated into `tensa-server` and `tensa` CLI.
- **Symmetric Metal/CUDA BF16 2D Vision Ops (`#193`)**: Added symmetric Metal and CUDA BF16 2D `Conv2d`, `DeformConv2d`, and `Linear` kernels in `tensa-ops`.

## [0.10.0] - 2026-12-25

Major feature release introducing **native Qwen4-35B-A3B multimodal vision inference** (Metal 4 NAX vision acceleration + multimodal MTP speculative decoding across OpenAI, Anthropic, and Responses APIs) alongside a **native GPU audio training stack** (`tensa-audio-train`, `tensa audio-verify`, and optional `lance` dataset backend in `tensa-data`) beating PyTorch 2.16.0 MPS across all 5 audio training benchmarks (`1.05×–5.74×`).

### Added — Native Qwen4-35B-A3B Multimodal Vision (`#188`, `#189`)
- **End-to-End Pure-Rust Vision Pipeline (`qwen4-rs-{core,tokenizer,backend,engine}`, `tensa-server`)**:
  - `VisionLoadPolicy` (`Lazy` / `Eager` / `Off`, **0.00 GiB** vision GPU memory on text-only workloads, **84.0 ms** on-demand load of `851.77 MiB` BF16 weights with `unload()` support), `ImageDetail` pixel budgets, bounded image decoding with EXIF orientation and white alpha compositing, `smart_resize` (factor 32), two-pass Pillow-compatible bicubic resize, `2×2` spatial-merge block-major patchify, BLAKE3 content digests, and anti-injection-preserving `<|image_pad|>` expansion.
  - 12 mirrored Metal 3/4 NAX & CUDA kernels (`vision_ops.metal`, `vision_ops.cu`): Metal 4 NAX zero-SMEM direct-device `matmul2d<64, 64, 64>` BF16 vision GEMM with in-register fused `None/GeluTanh/GeluErf/ResidualAdd` epilogues, head-contiguous BHSD `[H, N, HD]` 2D Axial RoPE (`head_dim = 72`), packed `cu_seqlens` Q-tiled Bidirectional FlashAttention-2 (`32×` lower K/V DRAM traffic), 4-stream HC scatter, 3D Interleaved MRoPE (`[11, 11, 10]`), decoupled `rope_delta` 1D decode, and stateless post-image sparse indexer kernels preserving the exact 3D `(T, H, W)` anchor across straddling prefill->decode blocks (`pending_pos_0_block` / `mtp_pending_pos_0_block`, persisted in `SnapshotManifest`).
  - **Multimodal MTP Speculative Decoding & Production Serving**: Shifted 3D MRoPE priming of `cache.mtp_layer` + `cache.last_h`, OpenAI `/v1/chat/completions` (`image_url`), Anthropic `/v1/messages` (`image`), and Responses `/v1/responses` (`input_image`) routing with SSRF remote URL blocking, collision-free image-span `PrefixCache` keying, 128 MiB `VisionEmbedCache` LRU, first-token grammar masking + sampling penalty history preservation, explicit paged-KV guards with contiguous cache enforcement, and cooperative actor yielding + cancellation between ViT quanta and prefill chunks.
  - **Measured on Apple M5 Pro (`Qwen4-35B-A3B-oQ4e-mtp`)**: `512×512` (256 visual tokens) 27-layer ViT **`61.7 ms`** (`7.27×` over Metal 3 baseline), `1024×1024` (1024 visual tokens) **`441.1 ms`** (`14.04×`), warm multimodal TTFT **`446 ms`** (304 prompt tokens), and steady MTP decode **`80.7–91.8 tok/s`**.

### Added — GPU Audio Training Stack, Discriminators & Lance Dataset Backend (`#187`)
- **New `tensa-audio-train` Crate & `tensa audio-verify` CLI**:
  - Reusable GPU audio training building blocks: Mel-spectrogram & Multi-Resolution STFT losses, HiFi-GAN Multi-Period (`MPD`) + Multi-Resolution (`MRD`) discriminators, UTMOS22 neural MOS scoring, spectral/prosody verification (`tensa audio-verify`), and `tensa-autograd` / `tensa-nn` integration (`Snake1d`, `AdaIn1d`, `MelSpectrogram`, `MultiResStftLoss`, fused `FusedSnake1dFn` / `FusedAdaIn1dLeakyReluFn` / `FusedStftFn`).
  - Apple Silicon Metal 4 NAX direct-device FP32 audio GEMMs (`5.76–7.40 TFLOP/s`), coalesced 32-channel `AdaIN1d` & fused `AdaIN1d + LeakyReLU` Metal/CUDA kernels, and SM75+/SM80+ CUDA Tensor Core implicit Conv2d MMA (`f16acc` fwd/bwd).
  - **Apple M5 Pro Audio Benchmarks vs PyTorch 2.16.0 MPS (5/5 wins, `1.05×–5.74×`)**: Fused `AdaIN1d + LeakyReLU` **`0.598 ms`** (`5.74×`), MultiRes-STFT + Mel loss **`3.063 ms`** (`2.17×`), combined `MPD(5) + MRD(3)` D+G step **`185.7 ms`** (`1.45×`), and Audio GEMM `4096×1024×1024` **`7.40 TFLOP/s`** (`1.11×`).
- **Optional Lance Dataset Backend (`tensa-data`, `--features lance`)**: Native Lance multimodal dataset reader with zero-Python random-access streaming and HuggingFace support.
- **Release Tooling**: Updated `make publish-crates` to publish all 18 public `tensa-*` / `tensa` platform crates (adding `tensa-audio-train`).

## [0.9.2] - 2026-12-25

Phase 8 & Phase 9 single-device training breakthrough release: **Metal 4.1 2-SG `32×64` dynamic-K direct-store NAX GEMM** (`6.20–7.31 TFLOP/s`), **Strided Apple Accelerate AMX BSHD FlashAttention** (`2.67×–4.10×` faster CPU attention), zero-copy DiT & fused `conv1d_gelu_btc` audio pipelines, a Metal 4 softmax/logsumexp WAR race fix, and local backoff-aware `make publish-crates` governance. Pure-Rust `tensa` now sweeps **9/9 Metal workloads (`1.09×–18.0×` vs PyTorch 2.16.0 MPS)** AND wins **6/6 end-to-end CPU training & JIT workloads (`1.06×–1.84×` vs PyTorch 2.16.0 CPU)** on Apple M5 Pro.

### Performance (Apple M5 Pro FP32 vs PyTorch 2.16.0)
- **Phase 8 — Metal 4.1 2-SG `32×64` Dynamic-K Direct-Store NAX GEMM (`#182`)**:
  - Added `prim_bmm_nax_fast_{nn,nt,tn}_f32` (`mode::multiply`) and `prim_bmm_nax_fast_acc_{nn,nt,tn}_f32` (`mode::multiply_accumulate`) using `BM=32, BN=64, K=metal::dynamic_extent, execution_simdgroups<2>` (64 threads/TG), static `metal::extents` on M/N, `GROUP_M = 8` 2D L2 swizzling, and direct hardware `mm.run(tA, tB, tC)` stores — doubling GPU core occupancy with zero register spills.
  - **FP32 GEMM `1024³`**: **`0.346 ms` / `6.20 TFLOP/s`** E2E (`0.296 ms / 7.25 TFLOP/s` pure kernel), **`1.52×` faster than PyTorch 2.16.0 MPS** (`0.525 ms`).
  - **FP32 GEMM `2048³`**: **`2.352 ms` / `7.31 TFLOP/s`**, **`1.09×` faster than PyTorch 2.16.0 MPS** (`2.568 ms`).
  - Lifted end-to-end Metal training across all models: Audio CTC **`1.040 ms` (`2.08×`)**, 2nd-Order PINN **`0.449 ms` (`2.34×`)**, Transformer 4L S=256 D=512 **`16.735 ms` (`1.24×`)**, Transformer 4L S=128 **`3.693 ms` (`1.33×`)**, and 2D DiT 4L **`3.104 ms` (`1.72×`, `10.6×` over v0.9.0)**.
- **Phase 9 — CPU AMX BSHD FlashAttention + Zero-Copy DiT/Audio (`#183`)**:
  - New `crates/cpu/src/attention_amx.rs` implements strided Apple Accelerate AMX `cblas_sgemm` BSHD FlashAttention for `S <= 512` with 4-wide vectorized `fast_exp4_f32` and thread-local `PACKED_POOL` buffer reuse (zero per-layer `calloc` page faults): **2.67×–4.10× faster** than 4-row NEON attention across Transformer, DiT, and Audio CTC.
  - Zero-roundtrip `DiTModel::forward` PatchEmbed (direct `[B, G*G, D]` linear preserving exact `named_parameters()`) and fused `conv1d_gelu_btc` autograd super-op wired into `CtcAsrModel::forward`.
  - **6/6 End-to-End CPU Training & JIT Wins (`3.0×–8.8×` over v0.9.0)**: Audio CTC **`3.220 ms` (`1.50×` vs PyTorch CPU)**, 2D DiT 4L **`13.680 ms` (`1.31×`)**, Transformer 4L S=128 **`15.232 ms` (`1.35×`)**, Transformer 4L S=256 D=512 **`74.632 ms` (`1.06×`)**, 2nd-Order PINN **`0.136 ms` (`1.84×`)**, 8-Op JIT **`0.428 ms` (`1.70×`)**, plus AMX GEMM hardware parity (`1.185 / 9.258 ms`).

### Fixed & Release Tooling
- **Metal 4 Softmax / LogSumExp Threadgroup WAR Race Fix (`#183`)**: Separated `sg_max` and `sg_sum` threadgroup scratch arrays in `prim_softmax_f32` and `prim_reduce_inner1_f32` (`op == 4u`), eliminating a latent cross-simdgroup write-after-read race on Apple Metal 4 GPUs (verified 30/30 consecutive stress runs).
- **Local `crates.io` Publishing with RFC2822 429 Backoff & Metadata Gate (`#184`)**:
  - Trimmed crate metadata to `<= 5` keywords across `tensa-tensor`, `tensa-autograd`, `tensa-nn`, `tensa-graph`, and `tensa-optim`.
  - Added `make check-crate-metadata` and `make publish-crates` (18-crate topological order with `tensa-runtime` and `tensa` before `tensa-server`, idempotent skip, index propagation waits, and exact RFC2822 `429 Too Many Requests` sleep backoff) while keeping `.github/workflows/release.yml` focused on multi-platform binary GitHub Releases.
- **Benchmarks & GitHub Pages (`#185`)**: Updated `benchmarks/results/m5_pro_tensa_vs_pytorch.json` and `docs/benchmarks.html` (EN/ZH) with full P1–P9 M5 Pro FP32 results.

## [0.9.1] - 2026-12-25

First-principles single-device training performance release across Apple Silicon Metal 4 NAX and Multi-Core CPU (Phases 1–7), achieving a **9/9 Metal GPU sweep** and **8/8 CPU win/parity** against PyTorch 2.16.0 in identical FP32 workloads, alongside **43%–57% lower peak memory** and automated `crates.io` publication for all 17 `tensa` platform crates.

### Performance (Apple M5 Pro FP32 vs PyTorch 2.16.0)
- **Apple Metal 4 NAX — 9/9 Full Sweep (3.9×–10.6× over v0.9.0, 1.06×–18.0× over PyTorch 2.16.0 MPS)**:
  - Hardware cooperative Metal 4 NAX GEMMs (`32×32`, `64×64`, `64×128` tiles) with 2D L2 cache tile swizzling (`GROUP_M = 8`), 2× K-loop unroll, zero-predication interior loops, hardware `cT.load(tC)` / `cT.store(tC)` in-place `beta = 1.0` accumulation, and register-fused `Bias` & `Bias + GeLU` epilogues (**7.10 TFLOP/s** on `2048³`, **4.98 TFLOP/s** on `1024³`).
  - Long-context Metal 4 NAX hardware-cooperative BSHD FlashAttention-2 (`D = 32, 64, 128`, compile-time `D_CHUNKS` register sizing, saved `lse` eliminating Pass-1 backward recomputation, causal tile skipping, atomic-free `dK`/`dV`): **1.62×–1.69× faster** than strided BMM at `S = 512–1024` with `O(S)` VRAM, with empirically calibrated `S > 256` L2-crossover routing.
  - RAW/WAW/WAR storage-identity dependency-tracked concurrent Metal 4 batches, zero-barrier single-simdgroup register-cached RMSNorm / LayerNorm / CausalSoftmax / SoftmaxBwd, 2D coalesced column reductions, `float4` vectorized SwiGLU / AdaLN-Zero / Unary / Binary, and single-pass fused AdamW.
  - Highlights: Cold start **32.2 ms** (**18.0×**), 8-Op JIT **0.112 ms / 112.2 GB/s** (**3.27×**), 2nd-Order PINN **0.492 ms** (**2.14×**), Audio CTC **1.154 ms** (**1.88×**), 2D DiT 4L **3.104 ms** (**1.72×**, **10.6× vs v0.9.0**), Transformer S=128 **3.693 ms** (**1.33×**), Transformer S=256 D=512 **17.156 ms** (**1.21×**).
- **Multi-Core CPU — 8/8 Full Win/Parity (2.8×–7.1× over v0.9.0, 0.95×–1.84× vs PyTorch 2.16.0 CPU)**:
  - Dedicated P-core affinity Rayon threadpool (`hw.perflevel0.physicalcpu = 6` on M5 Pro, overridable via `TENSA_CPU_THREADS`), eliminating 12 E-core straggler stalls.
  - Stack-inline zero-heap-allocation `CpuCommandBatch` (128B inline params) and L1-tiled 4-row SIMD register-reused CPU BSHD FlashAttention-2 (`sdpa_bshd_{fwd,bwd}_f32`).
  - L1-hot fused `cpu_bmm_nt_bias_gelu_f32` and P-core single-`exp` (`ln_1p`) triangular-pruned `ctc_loss`.
  - Highlights: 2D DiT 4L **16.91 ms** (**1.06× faster than PyTorch CPU**, **7.12× vs v0.9.0**), Transformer S=128 **18.08 ms** (**1.14× faster**, **5.39× vs v0.9.0**), Audio CTC **5.05 ms** (**0.95× parity**, **5.17× vs v0.9.0**), PINN **0.136 ms** (**1.84×**), 8-Op JIT **0.434 ms** (**1.67×**).
- **Fused Transformer/DiT Block Super-Ops & Memory Efficiency**:
  - Zero-API-break `mha_qkv_sdpa`, `swiglu_mlp`, and `gelu_mlp_bias` autograd super-ops with in-place `beta = 1.0` backward `dX` accumulation (`Tensor::matmul_add_inplace`), eliminating 6–7 `GradNode`s and intermediate `dX` buffers/Add kernels per block.
  - Peak live memory cut to **648.1 MiB Metal (-43%, 93.6% reuse)** and **386.2 MiB CPU (-57%, 95.2% reuse)** with verified zero-leak lifecycle closure (`make check-lifecycle`).

### Added & Fixed
- **Automated `crates.io` Publishing & Release Governance**:
  - Added `publish-crates` job to `.github/workflows/release.yml` to publish all 17 public `tensa-*` / `tensa` platform crates in topological dependency order alongside multi-platform GitHub Releases on `v*` tags.
  - Aligned `tensa-ops` to `version.workspace = true` and codified PR CI / lifecycle closure / release checklist discipline in `AGENTS.md`.
  - Fixed Linux `--features cuda` compilation in `tensa-server` (`CudaContext::with_ordinal(0)`) and Linux Clippy `vec_init_then_push` in `tensa_vs_pytorch_bench`.

## [0.9.0] - 2026-12-25

Major release evolving `tensa` into a **Pure-Rust Single-GPU & CPU Full-Spectrum Training Platform** matching single-device PyTorch training capabilities with zero Python/PyTorch runtime dependencies across CPU, Apple Metal 2/3/4, and NVIDIA CUDA.

### Added
- **High-Performance CPU Training Backend (`tensa-cpu`, `tensa-ops`)**:
  - 256-byte aligned allocator, adaptive `faer` 0.24 + Apple Accelerate AMX (`1.63 TFLOP/s` on M5 Pro), `pulp` SIMD BF16 GEMV (`105.2 GB/s`), fused AdamW (`175.8 GB/s`), and zero-`unsafe` `TrainBackend` covering all 39 `SharedTrainOps`.
  - Full-parameter deterministic weight gradient kernels (`rmsnorm_bwd_dw`, `bias_bwd`, `embed_bwd_scatter_add`, `group_norm_bwd_dw_db`, `layernorm_bwd_dw_db`) and `CausalFullTrainer<B>`.
  - CUDA `cuBLASLt` general training GEMMs (`NT`/`NN`/`TN`), async CUDA transfer stream, and PyTorch parity oracle (`crates/conformance`).
- **General Multi-Dimensional Tensor & Arbitrary-Order Autograd (`tensa-tensor`, `tensa-autograd`)**:
  - 8D strided views/broadcasting, 256B bucketed `CachingAllocator<B>` (`97%+` pool reuse), bit-exact CPU/Metal Philox-4x32-10 RNG, 45+ `PrimOps`, `einsum`, `cholesky`, `solve`, `rfft`/`irfft`/`stft`/`istft`, and Safetensors I/O.
  - Dynamic reverse-mode `Variable<B>` with arbitrary-order differentiation (`create_graph = true`), `no_grad`, `retain_grad`, `register_hook`, and `CustomFunction<B>` fused super-ops.
  - Complete cross-modal differentiable op suite: 1D/2D/3D Conv & ConvTranspose, Pooling, bilinear `grid_sample_2d`, Batch/Layer/Group/RMS/Spectral/WeightNorm, GQA SDPA, 1D/2D/3D RoPE, LSTM/GRU, Mamba Selective Scan, Sparse Top-K MoE FFN, QAT STE, DoRA, and differentiable STFT.
- **Shape-Polymorphic JIT Fusion & Single-GPU Memory/AMP Engine (`tensa-graph`)**:
  - Lazy IR DAG (`blake3` structural hash, zero dynamic-shape recompilation), DCE + maximal elementwise/reduction fusion, parameterized Metal MSL & CUDA NVRTC JIT (`3.29×` faster than PyTorch MPS on 8-op chains), and L1-tiled CPU vectorized evaluator (`2.09×` faster than PyTorch CPU).
  - Static liveness `MemoryPlanner` (`>= 4×` activation compression), 16-byte `PhiloxState` activation `checkpoint()` + `--vram-budget` rematerialization planner, `CpuOffloadManager`, and AMP (`autocast`, `GradScaler`, `Fp8DelayedScaler`).
- **Complete PyTorch-Compatible Training Stack (`tensa-nn`, `tensa-optim`, `tensa-data`)**:
  - `Module<B>`, `Parameter<B>`, 1:1 Safetensors `StateDict`, and blocks (`Linear`, `Embedding`, `Conv1d/2d/3d`, `ConvTranspose1d/2d`, `MultiheadAttention`, `TransformerBlock`, `ResNetBlock`, `DiTBlock`, `UNetBlock`).
  - 9 optimizers (`AdamW` FP32/8-bit, `Sgd`, `Muon`, `Adafactor`, `Lion`, `RmsProp`, `Lbfgs`, `Ema`), 6 schedulers (`Constant`, `Linear`, `Cosine`, `WSD`, `OneCycle`, `ReduceLROnPlateau`), and 16+ losses including exact log-space `ctc_loss`, `info_nce_loss`, `focal_loss`, GAN Hinge/Non-Saturating, and 2nd-order `wgan_gp_penalty`.
  - Multimodal `Dataset` / `DataLoader` (`flume` prefetch, mid-epoch deterministic resume, JSONL/Image/WAV + augmentations).
- **Cross-Modal & Higher-Order Training Recipes (`tensa-lm-train`, `tensa-vision-train`)**:
  - Sparse Top-K MoE Causal LM with activation checkpointing, DoRA, SimPO/ORPO/KTO, Reward Model + PPO, and Knowledge Distillation.
  - 2D DiT/UNet Flow Matching & DDPM + EMA, Conv VAE + PatchGAN alternating G/D, ResNet/CLIP, Joint VLM SFT, Audio CTC ASR & Multi-Resolution STFT Vocoder GAN, WGAN-GP, 2nd-order Helmholtz PDE PINN (AdamW + L-BFGS), and MAML meta-learning.
- **PyTorch `torch.export` Importer & Universal Control Plane (`tensa-import`, `tensa-server`, `tensa-cli`)**:
  - Zero-Python execution & training of 44 PyTorch ATen Core IR operators (`ImportedModule<B>` + `benchmarks/export_pytorch_to_tensa.py`), `/v1/train/universal/{capabilities,import/run}` endpoints, and `tensa import-train` CLI.
  - Published reproducible **Tensa v0.9.0 vs PyTorch 2.16.0** benchmarks (`docs/benchmarks.html`, `benchmarks/results/m5_pro_tensa_vs_pytorch.json`).

### Performance
- **GPU Zero-Sync Lazy Command Batching (128-op window)** + **Apple Silicon Hardware `simdgroup_float8x8` 32×32×16 GEMM** + **CPU Hoisted-Branch NEON/AVX SIMD**: 6.29× DiT speedup, 2.8×–4.8× Transformer speedup, 22.1× faster cold start vs PyTorch 2.16 (32.3 ms vs 713.5 ms), 3.29× faster Metal JIT fusion, and faster CPU 2048³ GEMM (`1.63 TFLOP/s` vs `1.51 TFLOP/s`).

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
