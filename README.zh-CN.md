<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/tensa/?lang=zh">文档总览</a> · <a href="https://tyrchen.github.io/tensa/inference.html?lang=zh">多模态推理</a> · <a href="https://tyrchen.github.io/tensa/training.html?lang=zh">原生零 PyTorch 训练</a> · <a href="https://tyrchen.github.io/tensa/api.html?lang=zh">API 与 CLI</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/?lang=zh)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM75–SM90%2B-76B900)](https://tyrchen.github.io/tensa/?lang=zh)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**一个纯 Rust、零 Python、零 PyTorch 的原生 GPU 推理与后训练平台——单个 `tensa` 二进制同时覆盖 12 个多模态模型家族推理与通用 Causal LM 零 PyTorch 原生后训练（SFT、DPO、生成式 GRPO、Model Router、Context Cartridge 以及 7 原语 HTTP/SSE Trainer API），原生运行在 Apple Silicon（Metal 2/3/4 NAX）与 NVIDIA GPU（CUDA SM75–SM90+ Tensor Cores）。**

`tensa` 启动时 **0.00 GiB 显存空载**，首次请求自动按需加载模型并在空闲 TTL 或内存预算 LRU 时自动回收显存至 `0.00 GiB`；通过统一端口 `http://127.0.0.1:8420` 暴露 OpenAI / Anthropic / Realtime / Decide / Trainer API 与内置 10 标签页 React 19 Studio UI，全部模型、训练、运行时、服务与 CLI crate 强制 `#![forbid(unsafe_code)]`。

---

## 核心能力：推理与训练

| 场景 | 支持范围 | 实测硬件关键指标 | 详细文档 |
| :--- | :--- | :--- | :--- |
| **多模态推理** | **12 个模型家族**：LLM（`Qwen4-35B-A3B`，集成 **DFlash2 `W<=8` 树验证**、**Metal 4.1 NAX FlashAttention 与 W4A8/MXFP4/3-bit MoE**、**Split-KV FlashDecoding**、**三级 L1→L3 NVMe Q8 PrefixCache**、**`--ple-disk` 零显存驻留**、**动态 LoRA 热挂载**与**多 Agent 服务治理**；**原生 `Gemma 4` Dense `E2B`/`E4B`/`12B`/`31B` + 视觉塔**，支持 BF16/Q8/Q4、真环形滑窗 KV、原生思考/工具调用与统一多模型 Chat 路由）、全双工实时语音（`Fish Realtime1-Mini`）、系统-1 图文路由决策（`Strands Decider v2`）、ASR（`Cohere Transcribe 2.0` + 词级 CTC 置信度）、48 kHz TTS（`VoxCPM2`、`IndexTTS-2.5`）、立体声音乐（`ACE-Music`）、音视频生成（`LTX-2.5`、`Wan 2.2 FP8`）、文生图（`FLUX.1-schnell`）、图像矢量化（`Unlimited-SVG`） | A100-80GB `Qwen4` HTTP/SSE 单路 **`265.9 tok/s`**（`2.10×` vLLM）、`B=32` 异构并发 **`2,431.6 tok/s`**（`1.23×` vLLM）；M5 Pro 采样 DFlash2 **`159–162 tok/s`**（`1.74×–2.08×`）、W4A8 NAX **`36.0 TOPS`**（TTFT 降 `19%`）、`--ple-disk` + SLRU 仅占 **`8.54 GiB`** 内存（`-73.2%`），**`Gemma 4` E2B** BF16 预填充 **`6,596.7 tok/s`**、Q4 解码 **`85.9 tok/s`**；**1M 长上下文**恒定 **`456.2 MiB`** KV + **`291.7 ms`** 冷重载（`9,268×`） | [推理指南](docs/guides/inference.md) · [在线文档 ↗](https://tyrchen.github.io/tensa/inference.html?lang=zh) |
| **原生后训练** | **通用稠密 Causal LM**（`qwen2` / `qwen3` / `llama` / `mistral` / `gemma` / `gemma2` / `gemma3`）：**2 参数 `train auto`**、**SFT**、**零拷贝 DPO**、**单进程生成式 GRPO / RLOO / Dr. GRPO**、**单卡零重载 `train sweep`**、**多阶段 `--init-adapter`（含零显存 SFT 参考快照 KL 锚定）**、**统一 `--system`**、**NEFTune** 与**步级 `--eval-every-steps`/`--save-every-steps`**；**零 Python 数据链路**：原生 **Parquet**、零拷贝 `mmap` `.tok.safetensors`、**`hf:` 拉推与 `tensa push`**、`data synth` / `inspect`（截断、训练-验证泄漏与分布偏移检测 + 全格式清洗）/ `pack`；**离线 `tensa eval`**（`--baseline-report` 复用、CI 门禁、去位置偏置 LLM-as-a-Judge、`--export-failures` 难例飞轮）；**Model Router**、**Context Cartridge**、**ASR LoRA**、**一行 `tensa chat --adapter`**、**4 步 Fine-Tune Studio 向导**与 **HTTP 训练接口** | **`1.00 MiB`** Apple CCE（151k/262k 大词表不展开完整 `[S, V]` logits）；1.5B Q4 QLoRA + 8-bit AdamW Packed SFT 在 M5 Pro 最高达 **`1,189 tok/s`**、Tesla T4 达 **`298 tok/s`**（**`2.06×`**），总显存仅 **`1.84–2.04 GiB`**；与 PyTorch 2.11 FP64 自动微分 112/112 梯度余弦 **`0.9991–0.9999`**；真实 Text-to-SQL 实战 SFT+GRPO **`0% → 90%`** 可执行 SQL（精确匹配 `62%`、提速 **`4.28×`**）；1.5B Context Cartridge 产物仅 **`48 KiB`** | [训练指南](docs/guides/training.md) · [在线文档 ↗](https://tyrchen.github.io/tensa/training.html?lang=zh) |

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
# LLM 对话与推理（Qwen4-35B-A3B 或原生 Gemma 4 Dense + 视觉多模态）
tensa chat "用两句话解释 Rust 的所有权与借用检查器。"
tensa chat --model gemma4 "用三点总结当前系统架构。"

# 48 kHz 语音合成与 10 ms 双轨 ASR 识别
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa asr hello.wav --dual

# 系统-1 结构化路由与决策
tensa decide -s "Refund requested for damaged item" --noul "Needs escalation?" --choice "Route=billing,support,shipping"
```

### 3. 从想法、Parquet 或 HuggingFace 开始零 PyTorch 训练

```bash
# 训练前零 GPU 体检：统计真实长度分布、截断、重复与训练/验证泄漏，并导出清洗集
tensa data inspect --data train.parquet --eval-data val.parquet --model qwen3-1.7b --fix-out clean.jsonl

# 两参数智能训练（自动识别 SFT/DPO/GRPO/ASR、拉取 HF Parquet、按 p95 自适应长度与早停）
tensa train auto --data hf:tatsu-lab/alpaca --out ./alpaca-lora --system "You are a concise, accurate assistant." --push-to-hub your-org/alpaca-lora

# 训完一行直接开聊（自动从 manifest 读取基座模型与系统提示词，无需起服务）
tensa chat --adapter ./alpaca-lora "Explain Rust ownership in two sentences."

# Git 可复现 YAML 配方、单卡零重载超参搜索与支持 CI 门禁的离线对比评测（含 LLM-as-a-Judge 与难例导出）
tensa train init --out train.yaml
tensa train sweep --config train.yaml
tensa eval --model qwen3-1.7b --data test.parquet --adapter v1=./alpaca-lora --metric json-keys:category,priority --min-pass-rate 0.9 --max-regressions 0 --judge gpt-4o-mini --export-failures ./failures.jsonl
```

也可以直接运行 `tensa serve --open` 打开 **Fine-Tune Studio**，按 4 步向导完成数据上传/AI 造数/一键清洗 → 训练与实时曲线监控 → 零重启热挂载多轮试聊 → 离线合并或一键推送 HuggingFace Hub。

---

## 详细文档

| 主题 | Markdown 文档 | 在线文档 |
| :--- | :--- | :--- |
| **多模态推理（12 家族、CLI、Studio）** | [docs/guides/inference.md](docs/guides/inference.md) | [tyrchen.github.io/tensa/inference.html?lang=zh](https://tyrchen.github.io/tensa/inference.html?lang=zh) |
| **原生 GPU 训练与 HTTP 训练接口** | [docs/guides/training.md](docs/guides/training.md) | [tyrchen.github.io/tensa/training.html?lang=zh](https://tyrchen.github.io/tensa/training.html?lang=zh) |
| **CLI 与 HTTP/SSE/WebSocket 参考** | [推理 API](docs/guides/inference.md#http--sse--websocket-api-examples) · [训练 API](docs/guides/training.md#interactive-7-primitive-httpsse-trainer-api-v1trainsessions) | [tyrchen.github.io/tensa/api.html?lang=zh](https://tyrchen.github.io/tensa/api.html?lang=zh) |
| **全平台实测基准（推理与训练）** | [docs/guides/benchmarks.md](docs/guides/benchmarks.md) · [benchmarks/](benchmarks/README.md) | [推理基准](https://tyrchen.github.io/tensa/inference.html?lang=zh) · [训练对拍](https://tyrchen.github.io/tensa/training.html?lang=zh#verification) |
| **系统架构与源码构建** | [docs/guides/architecture.md](docs/guides/architecture.md) | [首页总览](https://tyrchen.github.io/tensa/?lang=zh) |

---

## 工作区结构

```text
tensa/
├── crates/   # core, metal, metal-build, cuda, ops (推理+训练共享核), lm-train, runtime, server, tensa
├── models/   # qwen4, gemma4, fish-realtime, strands-decider, cohere-asr, voxcpm, index-tts, ace-music, ltx, wan, flux-schnell, unlimited-svg
├── apps/     # cli (`tensa` 单二进制), studio (内置 React 19 UI), studio-native (可选 macOS 原生客户端)
└── docs/     # 专题指南与在线文档站点
```

完整架构解析与 macOS Apple Silicon / Linux CUDA 源码构建指南见 [docs/guides/architecture.md](docs/guides/architecture.md)。

---

## 许可证

MIT + NO CLAUDE (`MITNC-1.0`) — 详见 [LICENSE](LICENSE)。

Copyright © 2025–2026 Tyr Chen
