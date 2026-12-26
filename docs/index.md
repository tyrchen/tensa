# Docs

Documentation for Tensa: user-facing guides under [`guides/`](guides/), the multi-page GitHub Pages site (`index.html`, `inference.html`, `training.html`, `api.html`), and research memos under [`research/`](research/).

## Guides

| Guide | Topic |
| ----- | ----- |
| [`guides/inference.md`](guides/inference.md) | 11 multimodal model families, CLI, OpenAI/Anthropic/Realtime/Decide HTTP & WebSocket APIs, Studio UI |
| [`guides/training.md`](guides/training.md) | Zero-PyTorch native GPU training (`sft`, `dpo`, `grpo`, `router`, `cartridge`, Strands Decider, `/v1/train/sessions/*`) |
| [`guides/benchmarks.md`](guides/benchmarks.md) | Hardware inference cohorts & zero-PyTorch training parity benchmarks (Apple Metal & NVIDIA CUDA) |
| [`guides/architecture.md`](guides/architecture.md) | Design pillars, workspace layout, crate dependencies, publish order, and building from source (macOS / Linux CUDA) |

## Research

| Memo | Question | Outcome |
| ---- | -------- | ------- |
| [`research/spike-run-js-ts-code-blocks-natively.md`](research/spike-run-js-ts-code-blocks-natively.md) | How does a JS/TS code block run locally in the NSH client, where the web uses a browser Worker and `sucrase`? | GO-with-amendments: hidden NSH `web_view` + `ElementRef::evaluate` (JavaScriptCore worker), TypeScript stripped in-process by oxc 0.163 |
