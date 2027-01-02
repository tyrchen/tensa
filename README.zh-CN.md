<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/tensa/?lang=zh">文档总览</a> · <a href="https://tyrchen.github.io/tensa/inference.html?lang=zh">多模态推理</a> · <a href="https://tyrchen.github.io/tensa/training.html?lang=zh">原生零 PyTorch 训练</a> · <a href="https://tyrchen.github.io/tensa/benchmarks.html?lang=zh">性能基准</a> · <a href="https://tyrchen.github.io/tensa/api.html?lang=zh">API 与 CLI</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![CLI Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=CLI%20release)](https://github.com/tyrchen/tensa/releases)
[![tensa crate](https://img.shields.io/crates/v/tensa?color=orange&label=tensa%20crate)](https://crates.io/crates/tensa)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/?lang=zh)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM75–SM90%2B-76B900)](https://tyrchen.github.io/tensa/?lang=zh)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**一个纯 Rust、零 PyTorch 的原生 GPU 推理与后训练平台——单个 `tensa` 二进制同时覆盖 24 个多模态模型家族推理、通用 Causal LM 零 PyTorch 原生后训练（SFT、DPO、生成式 GRPO、Model Router、Context Cartridge 以及 7 原语 HTTP/SSE Trainer API），并内置 PocketPy v2.2.1 零编译 Python 3 脚本训练运行时（`tensa run`），原生运行在 Apple Silicon（macOS Metal 2/3/4 NAX 与 iOS Metal 3.1）与 NVIDIA GPU（CUDA SM75–SM90+ Tensor Cores）。**

`tensa` 启动时 **0.00 GiB 显存空载**，内置实时 OS/GPU 内存防爆护栏、跨进程 `flock` 预留账本、默认 Unix Socket 单例服务与零拷贝 `mmap` 权重共享（从根源防止 Apple Silicon 统一内存重启与 CUDA OOM），首次请求自动按需加载模型并在空闲 TTL、预算 LRU 或系统内存压力下自动回收显存至 `0.00 GiB`；通过统一端口 `http://127.0.0.1:8420` 暴露 OpenAI / Anthropic / Realtime / Decide / Trainer API 与内置 10 标签页 React 19 Studio UI，全部模型、训练、运行时、服务与 CLI crate 强制 `#![forbid(unsafe_code)]`。

---

## 核心能力：推理与训练

| 场景 | 支持范围 | 实测硬件关键指标 | 详细文档 |
| :--- | :--- | :--- | :--- |
| **多模态推理** | **24 个模型家族**：LLM（`Qwen4-35B-A3B`，集成 **原生 GGUF v3 加载**、**原生多模态视觉**（Metal 4 NAX 512×512 ViT **`61.7 ms`**、多模态 MTP **`80.7–91.8 tok/s`**）、**DFlash2 `W<=8` 树验证**、**Metal 4.1 NAX FlashAttention 与 W4A8/MXFP4/3-bit MoE**、**Split-KV FlashDecoding**、**三级 L1→L3 NVMe Q8 PrefixCache**、**`--ple-disk` 零显存驻留**、**动态 LoRA 热挂载**与**多 Agent 服务治理**；**原生 `MLA-LM`** 吸收式 MLA + DeepSeekMoE 引擎（`tensa-mla-lm`，覆盖 DeepSeek-V2/V3/Moonlight）；**原生 `Nemotron-H`（`Cascade-3-30B-A3B`）混合 Mamba-2 + ReLU² MoE + NoPE GQA 引擎**（`tensa-nemotron`，支持 BF16/MLX-4bit/ModelOpt NVFP4、Metal 4.1 NAX 与 CUDA SM75–SM90+ Tensor Core / CUDA Graphs、零重放 Mamba-2 投机解码与对话轮边界 `PrefixCache`）；**独立 `Qwen3` 量化因果/向量嵌入/重排推理引擎**（`tensa-qwen3`，支持 Multi-LoRA、线性 KV 前缀缓存、PLD `argmax` 与 `POST /v1/rerank`）；**原生 `Gemma 4` Dense `E2B`/`E4B`/`12B`/`31B` + 视觉塔**，支持 BF16/Q8/Q4、真环形滑窗 KV、原生思考/工具调用、**跨 Qwen4/Gemma 4 共享的 `tensa-guidance` (`llguidance`) 严格 JSON Schema 约束解码**与统一多模型 Chat 路由；**原生 `Inkling-2` 循环 MoE + 视觉 + MTP**）、**PagedAttention + Continuous Batching（`max_num_seqs=1024`，向量化 FP8 KV）+ Radix Prefix Cache + `tensa batch-infer`**、多模态向量嵌入（`EmbeddingGemma 2` + `POST /v1/embeddings`）、全双工实时语音对话（`Fish Realtime1-Mini`、**`LLaDA3.0-Live`**）、系统-1 图文路由决策（`Strands Decider v2`）、ASR（`Cohere Transcribe 2.0` + 词级 CTC 置信度；`Qwen3-ASR` 独立引擎 `tensa-qwen3-asr`，含 L1/L2 音频增量缓存、双路 LoRA 与稀疏偏置）、TTS（`VoxCPM2`、`IndexTTS-2.5`、**`Fun-CosyVoice 3.0`** 双向流式、**`F5-TTS v1`** + 热插拔 LoRA 音色）、立体声音乐（`ACE-Music`、**`GroovaMusic`**）、音视频生成（`LTX-2.5`、`Wan 2.2 FP8`、**`MovieRoll`** 流式长视频）、文生图（`FLUX.1-schnell`、**`Z-Image-Turbo`** 6B S3-DiT）、图像矢量化（`Unlimited-SVG`），并提供可复用的 **`tensa-model-kit`**（声明式 Blueprint LM/Encoder、6 格式 `SharedLinearWeight` + LoRA 叠加、`VisionTower` + 2D/3D mRoPE、量化 `UnifiedKvCache`、`WeightSource`、DiT 工具集）、零依赖 **`tensa-cpu-kernels`**（`pulp` + `wasm32` SIMD128/Relaxed-SIMD 微内核）与可裁剪的 **iOS/macOS/CUDA FP16/BF16 通用推理与音频前端算子**（`tensa-ops` `SharedInferOps` / `SharedAudioInferOps`，iOS 裁剪后仅 1.0 MB `.metallib`，`cpu` 后端可选从而在纯 GPU 端侧应用零 `faer`/`libc++` 依赖，配合 `UnifiedArenaBuilder`） | **NVIDIA A100-40GB（`2027-01-01` 实测 vs `vLLM 0.36.0`）**：`Qwen3-1.7B` BF16 冷启动 **`8.81 s`**（**`16.96×`** vLLM `149.4 s`）、显存 **`3.74 GiB → 0.00 GiB`**（省 **`4.79×`**）、`B=1` 解码 **`254.9 tok/s`**（**`1.11×`** vLLM）、`B=4` 异构 **`873.1`**（`1.003×`）且 `B=8..32` 达 `94%–98%`（`5,438.8 tok/s`），`batch-infer` FP8 KV **`11,643.2 tok/s`**（较 BF16 KV `+3.8%`）；**`Nemotron-30B-A3B-NVFP4`** 2.9K 热前缀 TTFT **`33.3 ms`**（`5.20×`）、`B=16` 异构 **`1,524.5 tok/s`**（超 vLLM **`+10.6%`**，同前缀 **`1,966.9`**）；**A100-80GB**：`Qwen4` HTTP/SSE 单路 **`265.9 tok/s`**（`2.10×` vLLM）、`B=32` 异构 **`2,431.6 tok/s`**（`1.23×` vLLM）；**M5 Pro**：DFlash2 **`159–162 tok/s`**、**`Nemotron-H`** 预填充 **`1,351.5 tok/s`** / 解码 **`82.5–91.0 tok/s`**、**Qwen4 视觉** **`61.7 ms`** / **`91.8 tok/s`** MTP、`--ple-disk` 仅 **`8.54 GiB`**、**`Gemma 4` E2B** **`6,596.7 tok/s`** 预填充 / **`85.9 tok/s`** Q4；**1M 长上下文**恒定 **`456.2 MiB`** KV + **`291.7 ms`** 重载（`9,268×`） | [推理指南](docs/guides/inference.md) · [在线文档 ↗](https://tyrchen.github.io/tensa/inference.html?lang=zh) |
| **原生通用训练与后训练** | **纯 Rust 通用单卡/CPU 训练平台（`cargo add tensa`）+ 内置零编译 Python 3 脚本引擎（`tensa run`）**：8D 跨步 `Tensor`、任意阶 `Variable` 自动微分（`create_graph = true`）、形状多态 `tensa-graph` JIT 融合、`tensa-nn` / `tensa-optim`（9 种优化器、16+ 损失含 CTC 与 WGAN-GP）、`tensa-data`（Parquet、JSONL 与可选 **Lance** 后端）、`tensa-audio-train`（Mel/MultiRes-STFT 损失、HiFi-GAN MPD+MRD 判别器、原生融合 GPU CTC 与 Pruned/Full RNN-T/TDT 序列损失、4D-VQ/4D-RVQ STE QAT、UTMOS22 MOS 与 `audio-verify`）、`tensa-vision-train`（2D DiT/UNet 流匹配、VAE+GAN、Audio CTC ASR、二阶 PDE PINN、MAML）、`tensa-import`（PyTorch `torch.export` ATen IR 导入）、**内置 PocketPy v2.2.1 零编译 Python 脚本训练**（`tensa-script` + `tensa run`：零 CPython/NumPy/PyTorch 依赖，`tensa.Module`、`autocast("bf16"\|"fp16"\|"fp8")`、`tensa.checkpoint`、`tensa.StepRunner` 全步零同步 CUDA Graph、`@tensa.compile`、进程内 7 原语 `tensa.Session`、沙箱 `py:`/`py-expr:` GRPO 奖励函数、`--emit-stubs tensa.pyi` 类型补全、读写分离 `--read-dir`/`--write-dir`/`--max-vram-mb` 沙箱）及 **Causal LM 后训练**（`tensa-lm-train`：`train auto`、SFT/DPO/GRPO、`train sweep`、`tensa eval`、4 步 Studio 向导与 HTTP 训练接口） | **NVIDIA A100-40GB（`2027-01-01` 实测 vs `PyTorch 2.14.1+cu130`）**：`Qwen3-1.7B` SFT BF16 LoRA **`9,388.0 tok/s`**（`4.65 GiB`，**`6.03×`** PyTorch+PEFT）、Q4 QLoRA **`7,880.8 tok/s`**（`2.79 GiB`，**`6.86×`** bnb NF4）；**通用 CUDA 训练 8/9 胜出**（8 算子 JIT **`1,626.2 GB/s`** **`19.67×`**、冷启动 **`4.35×`**、PINN **`3.40×`**、Transformer 4L **`1.84×–3.38×`**、DiT 4L **`3.23×`**、Audio CTC **`2.81×`**）；**音频 CUDA 5/5 全胜**（MultiRes-STFT **`15.20×`**、AdaIN1d **`5.14×`**、GEMM NT **`3.79×–4.53×`**、判别器 D+G **`1.73×`**）；**RFC-164 算子**：端到端 BF16 Transformer 层 CUDA Graph **`191.6 TF`**（**`1.47×`** Eager / **`1.15×`** `torch.compile`）、BF16 GEMM **`272.1 TF`**（`87.2%` A100 峰值，**`1.20×`**）、QAT **`22.2×`**、GradNorm **`6.84×`**（`1,355 GB/s`）、Adaptive CCE **`1.14×`**（`173.4 TF`）、Mamba-2 SSD **`186×`**、Qwen4 GDN **`264×`**；`Qwen2.5-3B` Q4 QLoRA **`8,568.2 tok/s`** 及 H100 `sm_90a` UNet LoRA **`1.25×–1.60×`**；**Apple M5 Pro Metal 4 NAX**：**Metal 9/9**（`1.09×–18.0×`，`7.31 TF` FP32 / `15.78 TF` BF16）、**音频 5/5**、**CPU 6/6**，峰值内存降 **43%–57%** | [训练指南](docs/guides/training.md) · [性能基准 ↗](https://tyrchen.github.io/tensa/benchmarks.html?lang=zh) |

---

## 快速开始

### 1. 一键安装预编译二进制（macOS Apple Silicon 与 Linux CUDA）

```bash
curl -fsSL https://tyrchen.github.io/tensa/install.sh | sh
tensa hardware
tensa serve --open
```

> **版本说明**：预编译 `tensa` CLI 发布采用 CalVer（`vYYYY.M.PATCH`，如 `v2027.1.0`）；crates.io 上各 `tensa-*` Rust 库 crate 遵循各自独立的 SemVer。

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

### 4. 零编译 Python 3 脚本训练（`tensa run`，内置 PocketPy v2.2.1）

直接用 Python 3 语法编写自定义训练循环、`tensa.Module` 网络、混合精度（`bf16`/`fp16`/`fp8`）+ 激活重计算 + 全步零同步 CUDA Graph（`tensa.StepRunner`）、`@tensa.compile` JIT 融合核函数、进程内 7 原语 `tensa.Session` RL 闭环以及沙箱 `py:` GRPO 奖励函数——**无需安装 CPython / NumPy / PyTorch，也无需重新编译 Rust**。

```bash
# 直接在 Metal / CUDA 上运行零同步 BF16 + 激活重计算 tensa.Module 训练脚本
tensa run --device auto --stats crates/script/examples/amp_checkpoint_module.py

# 读写分离沙箱（模型数据只读、输出目录可写）+ 显存硬上限 + GPU-CPU 同步审计
tensa run --read-dir ./models --write-dir ./runs --max-vram-mb 8192 --audit-sync train.py

# 一键导出内置 tensa 模块的完整 IDE 类型存根（Pyright / Pylance / mypy 零红线补全）
tensa run --emit-stubs tensa.pyi

# 在 GRPO 中直接使用进程内沙箱 Python 奖励验证器（零子进程 fork 开销）
tensa train grpo --model qwen3-1.7b --data prompts.jsonl --out ./peft_grpo --reward py:./reward.py
```

---

## 社区生态与扩展插件

`tensa` 提供稳定的零 Fork Rust 扩展契约（`PrefillAccelerator` / `PrefillAcceleratorFactory`、`TensaHost`、`ModelAdapter` 与 `StudioPanelDescriptor`），支持社区在仓库外独立开发并发布硬件加速器、自定义模型后端与 Studio 监控面板。

| 扩展项目 | 维护者 | 适用硬件 / 场景 | 核心亮点 |
| :--- | :--- | :--- | :--- |
| [**`tensa-ane`**](https://github.com/hubertshelley/tensa-ane) | [@hubertshelley](https://github.com/hubertshelley)（Hubert Shelley） | **M5 之前的旧款 Apple Silicon Mac（M1 / M2 / M3 / M4）** · `Qwen4-35B-A3B` 长上下文预填充与并发服务 | 直连 ANE（`_ANEInMemoryModel`）+ 零拷贝 `IOSurface` ↔ `MTLBuffer` 预填充（M2 Max 实测 4K **`~1,030–1,141 tok/s`**，达原生 Metal 的 **`2.15×`**；8K **`~984 tok/s`**，`cos = 0.998`），双通道 ANE∥GPU 并发调度、兼容 Lightning MTP `K=3` 与实时 `/studio/ext/ane` Studio 面板 |

> [!TIP]
> **M1–M4 旧款 Mac 用户想要压榨 `Qwen4-35B-A3B` 的极致预填充性能？**
> M5 及更新机型可在上游 `tensa` 中直接享受原生 Metal 4 NAX 矩阵加速；对于没有 NAX 硬件单元的 M1–M4 机型，强烈推荐试试社区插件 [**`tensa-ane`**](https://github.com/hubertshelley/tensa-ane)——它将 `S=1024` 长提示词预填充直接卸载到 Apple Neural Engine，同时把 GPU 通道留给低延迟短请求与流式解码，在旧款 Mac 上也能跑出接近硬件极限的吞吐。

### 社区贡献致谢：`tensa-ane`（[@hubertshelley](https://github.com/hubertshelley)）

特别感谢 **Hubert Shelley（[@hubertshelley](https://github.com/hubertshelley)）** 率先探索了零拷贝 `IOSurface` 直连 ANE + Metal 协同预填充架构（[#249](https://github.com/tyrchen/tensa/pull/249)），直接推动了上游 `tensa` 落地可插拔的 `PrefillAccelerator` 与 `TensaHost` 扩展体系（[#252](https://github.com/tyrchen/tensa/pull/252)、[#260](https://github.com/tyrchen/tensa/pull/260)），并基于未修改的上游 `tensa` 独立维护了 [`tensa-ane`](https://github.com/hubertshelley/tensa-ane)。由于直连 ANE 依赖苹果私有框架 `AppleNeuralEngine.framework` SPI，将其作为独立社区插件维护既保证了上游 `tensa` 100% 仅依赖公开 API 与 `#![forbid(unsafe_code)]`，又让旧款 Mac 用户可以按需解锁极致性能。

*如果你也基于 `tensa` 构建了硬件加速插件、自定义 `ModelAdapter` 或 Studio 扩展面板，欢迎提 PR 加入此列表。*

---

## 详细文档

| 主题 | Markdown 文档 | 在线文档 |
| :--- | :--- | :--- |
| **多模态推理（24 家族、CLI、Studio）** | [docs/guides/inference.md](docs/guides/inference.md) | [tyrchen.github.io/tensa/inference.html?lang=zh](https://tyrchen.github.io/tensa/inference.html?lang=zh) |
| **原生 GPU 训练与 HTTP 训练接口** | [docs/guides/training.md](docs/guides/training.md) | [tyrchen.github.io/tensa/training.html?lang=zh](https://tyrchen.github.io/tensa/training.html?lang=zh) |
| **CLI 与 HTTP/SSE/WebSocket 参考** | [推理 API](docs/guides/inference.md#http--sse--websocket-api-examples) · [训练 API](docs/guides/training.md#interactive-7-primitive-httpsse-trainer-api-v1trainsessions) | [tyrchen.github.io/tensa/api.html?lang=zh](https://tyrchen.github.io/tensa/api.html?lang=zh) |
| **全平台实测基准（推理与训练）** | [docs/guides/benchmarks.md](docs/guides/benchmarks.md) · [benchmarks/](benchmarks/README.md) | [Tensa vs vLLM & PyTorch 基准](https://tyrchen.github.io/tensa/benchmarks.html?lang=zh) · [推理基准](https://tyrchen.github.io/tensa/inference.html?lang=zh) |
| **系统架构与源码构建** | [docs/guides/architecture.md](docs/guides/architecture.md) | [首页总览](https://tyrchen.github.io/tensa/?lang=zh) |

---

## 工作区结构

```text
tensa/
├── crates/   # core, hub, guidance, cpu, metal, metal-build, cuda, ops, tensor, autograd, graph, nn, optim, data, audio-train, lm-train, vision-train, import, pocketpy-sys, script, runtime, server (纯宿主内核), server-builtins, studio, tensa
├── models/   # qwen4, qwen3, qwen3-asr, gemma4, inkling2, nemotron, embedding-gemma2, fish-realtime, strands-decider, cohere-asr, voxcpm, index-tts, cosyvoice3, f5-tts, ace-music, ltx, wan, flux-schnell, unlimited-svg（全部统一为 tensa-* 单包）
├── apps/     # cli (`tensa` 单二进制), studio (内置 React 19 UI)
└── docs/     # 专题指南与在线文档站点
```

完整架构解析与 macOS Apple Silicon / Linux CUDA 源码构建指南见 [docs/guides/architecture.md](docs/guides/architecture.md)。

---

## 许可证

MIT + NO CLAUDE (`MITNC-1.0`) — 详见 [LICENSE](LICENSE)。

Copyright © 2025–2026 Tyr Chen
