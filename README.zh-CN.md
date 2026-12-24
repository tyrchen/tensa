<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/tensa/?lang=zh">文档总览</a> · <a href="https://tyrchen.github.io/tensa/inference.html?lang=zh">多模态推理</a> · <a href="https://tyrchen.github.io/tensa/training.html?lang=zh">原生零 PyTorch 训练</a> · <a href="https://tyrchen.github.io/tensa/api.html?lang=zh">API 与 CLI</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/?lang=zh)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM75–SM90%2B-76B900)](https://tyrchen.github.io/tensa/?lang=zh)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**一个纯 Rust、零 Python、零 PyTorch 的原生 GPU 推理与后训练平台——单个 `tensa` 二进制同时覆盖 11 个多模态模型家族推理与通用 Causal LM 零 PyTorch 原生后训练（SFT、DPO、生成式 GRPO、Model Router、Context Cartridge 以及 7 原语 HTTP/SSE Trainer API），原生运行在 Apple Silicon（Metal 2/3/4 NAX）与 NVIDIA GPU（CUDA SM75–SM90+ Tensor Cores）。**

`tensa` 启动时 **0.00 GiB 显存空载**，首次请求自动按需加载模型并在空闲 TTL 或内存预算 LRU 时自动回收显存至 `0.00 GiB`；通过统一端口 `http://127.0.0.1:8420` 暴露 OpenAI / Anthropic / Realtime / Decide / Trainer API 与内置 9 标签页 React 19 Studio UI，全部模型、训练、运行时、服务与 CLI crate 强制 `#![forbid(unsafe_code)]`。

---

## 一体双翼：推理与训练一览

| 核心能力 | 支持范围 | 实测硬件关键指标 | 详细文档 |
| :--- | :--- | :--- | :--- |
| **多模态推理 (Inference)** | **11 个模型家族**：LLM（`Qwen4-35B-A3B`）、全双工实时语音（`Fish Realtime1-Mini`）、系统-1 图文路由决策（`Strands Decider v2`）、ASR（`Cohere Transcribe 2.0`）、48 kHz TTS（`VoxCPM2`、`IndexTTS-2.5`）、立体声音乐（`ACE-Music`）、音视频生成（`LTX-2.5`、`Wan 2.2 FP8`）、文生图（`FLUX.1-schnell`）、图像矢量化（`Unlimited-SVG`） | A100-80GB `Qwen4` HTTP/SSE 单路 **`265.9 tok/s`**（`2.10×` vLLM）、`B=32` 异构并发 **`2,431.6 tok/s`**（`1.23×` vLLM）；M5 Pro 单路 **`132.2 tok/s`**（`3.86×` `mlx-vlm`）；**1M 长上下文**恒定 **`456.2 MiB`** KV + **`291.7 ms`** 冷重载（`9,268×`） | [推理指南](docs/guides/inference.md) · [多模态推理站点 ↗](https://tyrchen.github.io/tensa/inference.html?lang=zh) |
| **原生后训练 (Training)** | **通用稠密 Causal LM**（`qwen2` / `qwen3` / `llama` / `mistral`）：**SFT**、**零拷贝 DPO**、**单进程生成式 GRPO / RLOO / Dr. GRPO**；**高 ROI 轻量配方**：截断深度 **Model Router** 与 K 槽位软前缀 **Context Cartridge**（支持 Top-K KL 蒸馏）；**Strands Decider** LoRA/Head/RL；**7 原语交互式 HTTP/SSE Trainer API**（`/v1/train/sessions/*`）；**`--plan`** 静态显存规划与 **`colt`** 云端编排 | **`1.00 MiB`** Apple CCE（151k/262k 大词表零 `[S, V]` logits 物化）；1.5B Q4 QLoRA + 8-bit AdamW Packed SFT 在 M5 Pro 达 **`478–536 tok/s`**（**`2.96×`**）、Tesla T4 达 **`298 tok/s`**（**`2.06×`**），总显存仅 **`1.84 GiB`**；与 PyTorch 2.11 FP64 自动微分 112/112 梯度余弦 **`0.9991–0.9999`**；1.5B Context Cartridge 产物仅 **`48 KiB`** | [训练指南](docs/guides/training.md) · [原生训练站点 ↗](https://tyrchen.github.io/tensa/training.html?lang=zh) |

---

## 快速开始

### 1. 一键安装预编译二进制（macOS Apple Silicon 与 Linux CUDA）

```bash
curl -fsSL https://tyrchen.github.io/tensa/install.sh | sh
tensa hardware
tensa serve --open
```

### 2. 三条命令体验多模态推理

```bash
# LLM 对话与推理（Qwen4-35B-A3B）
tensa chat "用两句话解释 Rust 的所有权与借用检查器。"

# 48 kHz 语音合成与 10 ms 双轨 ASR 识别
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa asr hello.wav --dual

# 系统-1 结构化路由与决策
tensa decide -s "Refund requested for damaged item" --noul "Needs escalation?" --choice "Route=billing,support,shipping"
```

### 3. 三条命令体验零 PyTorch 原生后训练

```bash
# 零 GPU 分配静态显存、步数与目标硬件规划
tensa train sft --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft --quant q4 --rank 16 --optim-8bit --plan

# 全序列 Q4 QLoRA + 8-bit AdamW + LoRA+ + Packed Varlen SFT（支持原子 --resume）
tensa train sft --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft --quant q4 --rank 16 --lora-plus 4.0 --optim-8bit --epochs 3 --batch 4 --micro-batch 4

# 单进程零拷贝生成式 GRPO / RLOO（另支持 dpo / router / cartridge）
tensa train grpo --model deepseek-r1-1.5b --data prompts.jsonl --out ./peft_grpo --algo rloo --group-size 4 --quant q4 --optim-8bit
```

---

## 文档导航

`README.md`、`README.zh-CN.md`、`docs/guides/*.md` 与 `docs/*.html` 中的所有 CLI 命令示例均由 `cargo test -p tensa-cli` 自动通过 `clap` 校验，确保文档与代码零漂移。

| 主题 | 仓库专题文档（Markdown） | 多页交互站点（GitHub Pages） |
| :--- | :--- | :--- |
| **平台总览** | [README.md](README.md) · [README.zh-CN.md](README.zh-CN.md) | [tyrchen.github.io/tensa/?lang=zh](https://tyrchen.github.io/tensa/?lang=zh) |
| **多模态推理（11 家族、CLI、Studio）** | [docs/guides/inference.md](docs/guides/inference.md) | [tyrchen.github.io/tensa/inference.html?lang=zh](https://tyrchen.github.io/tensa/inference.html?lang=zh) |
| **零 PyTorch 原生训练与 7 原语 API** | [docs/guides/training.md](docs/guides/training.md) | [tyrchen.github.io/tensa/training.html?lang=zh](https://tyrchen.github.io/tensa/training.html?lang=zh) |
| **统一 CLI 与 HTTP/SSE API 速查** | [推理 API](docs/guides/inference.md#http--sse--websocket-api-examples) · [训练 API](docs/guides/training.md#interactive-7-primitive-httpsse-trainer-api-v1trainsessions) | [tyrchen.github.io/tensa/api.html?lang=zh](https://tyrchen.github.io/tensa/api.html?lang=zh) |
| **全平台实测基准（推理 + 训练）** | [docs/guides/benchmarks.md](docs/guides/benchmarks.md) · [benchmarks/](benchmarks/README.md) | [推理交互图表](https://tyrchen.github.io/tensa/inference.html?lang=zh) · [训练精度对拍](https://tyrchen.github.io/tensa/training.html?lang=zh#verification) |
| **系统架构与源码构建** | [docs/guides/architecture.md](docs/guides/architecture.md) | [架构总览](https://tyrchen.github.io/tensa/?lang=zh#architecture) |

---

## 工作区结构

```text
tensa/
├── crates/   # core, metal, metal-build, cuda, ops (推理+训练共享核), lm-train, runtime, server, tensa
├── models/   # qwen4, fish-realtime, strands-decider, cohere-asr, voxcpm, index-tts, ace-music, ltx, wan, flux-schnell, unlimited-svg
├── apps/     # cli (`tensa` 单二进制), studio (内置 React 19 UI), studio-native (可选 macOS 原生客户端)
└── docs/     # 多页 GitHub Pages 站点（index.html / inference.html / training.html / api.html）与 guides/
```

完整架构解析与 macOS Apple Silicon / Linux CUDA 源码构建指南见 [docs/guides/architecture.md](docs/guides/architecture.md)。

---

## 许可证

MIT + NO CLAUDE (`MITNC-1.0`) — 详见 [LICENSE](LICENSE)。

Copyright © 2025–2026 Tyr Chen
