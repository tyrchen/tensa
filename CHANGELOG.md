# Changelog

All notable changes to `tensa` are documented in this file.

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
