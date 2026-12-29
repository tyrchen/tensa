# Docs

Documentation for Tensa: user-facing guides under [`guides/`](guides/) and the multi-page GitHub Pages site (`index.html`, `inference.html`, `training.html`, `api.html`).

## Guides

| Guide | Topic |
| ----- | ----- |
| [`guides/inference.md`](guides/inference.md) | 11 multimodal model families, CLI, OpenAI/Anthropic/Realtime/Decide HTTP & WebSocket APIs, Studio UI |
| [`guides/training.md`](guides/training.md) | Zero-PyTorch native GPU training (`sft`, `dpo`, `grpo`, `router`, `cartridge`, Strands Decider, `/v1/train/sessions/*`) |
| [`guides/benchmarks.md`](guides/benchmarks.md) | Hardware inference cohorts & zero-PyTorch training parity benchmarks (Apple Metal & NVIDIA CUDA) |
| [`guides/ane-prefill.md`](guides/ane-prefill.md) | Deliverable report & operations guide: Apple Silicon Direct `IOSurface` zero-copy ANE+Metal prefill for Qwen4-35B-A3B (`1,207.9 tok/s @ 4K` lossless FP16, zero-flag startup) |
| [`guides/architecture.md`](guides/architecture.md) | Design pillars, workspace layout, crate dependencies, publish order, and building from source (macOS / Linux CUDA) |

## Research Memos

| Memo | Question | Outcome |
| ---- | -------- | ------- |
| [`research/ane-prefill-qwen4-35b-a3b-m2-max-report.md`](research/ane-prefill-qwen4-35b-a3b-m2-max-report.md) | Can Qwen4-35B-A3B-oQ4e-mtp run pure-Rust ANE prefill on M2 Max without per-prompt Core ML recompilation, and can zero-copy Metal GPU + Direct ANE beat pure Metal? | Real 40L pure-ANE `k1-i8d` (`0 MB` swap) hit 120-handle MoE SLC/IOMMU wall (`184.6–323.9 tok/s @ 4K–16K`), proving MoE belongs on GPU; switching to **Direct `IOSurface` zero-copy (`MTLBuffer` NoCopy ↔ ANE)** in production `Qwen4Model` (`TENSA_ANE_HETERO=fp16|int8`, default `S=1024`, optional `S=512`) with Metal 3 `simdgroup_half8x8` + `grid.y` hot-expert MoE, 3-slot zero-sync pipeline (`core_sync_ms=0.0`), async Disk PLE prefetch, fused `join_top8_hc_inject`, zero-passthrough `attn_pre`, 1:1 `S=1024` ANE+MoE super-batching, concurrent Metal + 2-worker ANE startup (`8.6–10.3 s` warm load), and startup GPU/ANE page-in (`8` handles, `0 MB` swap) delivers **`1,199.5 tok/s @ 4K` (`2.41×`, lossless FP16, `8/8`) / `1,208.7 tok/s @ 4K` (`2.42×`, Int8, `8/8`)** and **`976.5–1,012.5 tok/s @ 8K` (`2.07–2.14×`, `cos=0.997–0.998`)** vs original Native Metal (`472–514 tok/s`, also sped up to `537–673 tok/s`). |
