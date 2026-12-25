# Changelog

All notable changes to `tensa` are documented in this file.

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
