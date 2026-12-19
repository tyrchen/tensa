<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/tensa/">多 Tab 交互式评测官网</a> · <a href="https://github.com/tyrchen/tensa/releases">发布版本</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM80%2B%20Tensor%20Cores-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**纯 Rust、零 Python、零 MLX 的原生多模态 GPU 推理平台——原生支持 Apple Silicon（Metal 2/3/4 NAX）与 NVIDIA GPU（CUDA SM80+ Tensor Cores），将 10 大多模态模型家族统一收敛到单个 `tensa` CLI、按需显存调度引擎、OpenAI/Anthropic/Realtime/Decide 统一 API 服务与内嵌 9 标签页 Tensa Studio 前端中。**

`tensa` 冷启动仅占 **0.00 GiB GPU 显存**，在首次请求时按需拉起任意模型家族，全仓共享同一套 GPU 设备上下文（macOS 上为 `MetalContext`，Linux 上为 `CudaContext`）与共享算子库（`tensa-ops`），默认监听 `http://127.0.0.1:8420`，支持按空闲 TTL、显存预算 LRU 自动驱逐或 `tensa unload --all` 即时释放显存至 `0.00 GiB`。

---

## 支持的 10 大多模态模型家族

全部 10 个模型家族均原生支持 **Apple Metal（Metal 2/3/4 NAX）** 与 **NVIDIA CUDA（NVRTC + SM80+ Tensor Cores + CUDA Graph）**，所有模型、运行时、服务端与 CLI crate 均强制开启 `#![forbid(unsafe_code)]`。

| 模型家族 | 核心能力 | 默认权重 | 关键特性 |
| :--- | :--- | :--- | :--- |
| **`qwen4`** | **大语言模型 / 推理 / 编程** | `Qwen4-35B-A3B-oQ4e-mtp` | 40 层 GDN+QSA+HC+PLE+MoE 混合架构、贪心与非贪心（`temp>0`）无损单图 Batched MTP（`K∈{0,1,2}`）、Per-Row INT8 GDN 状态（`-74.6%`）、**1M 上下文 `PagedQ4Nvme` KV（恒定 `456.2 MiB` 内存）** + **持久化 NVMe KV 快照（1M 冷重载 `291.7 ms`，快于重算 `9,268×`）**、Fork/Join 双分支 MoE CUDA 图、1-Step CPU-GPU 异步重叠、`llguidance` GPU 语法约束、6.51 ms `/v1/state/fork` |
| **`fish-realtime`** | **全双工实时语音对话** | `realtime1-mini-atd` + `thinker-mlx-4bit` + `VoxCPM2` | 跳过 ASR 的端到端全双工语音 Agent：320 ms 流式轮次检测（`ATD`，26/26 100% 对齐）、35B-A3B 语音直入思考与原生 XML 工具调用（`Thinker`）、抢断打断与 `VoxCPM2` 48 kHz 流式合成，兼容 OpenAI Realtime GA WebSocket（`/v1/realtime`） |
| **`strands-decider`** | **System-1 结构化决策与路由** | `strands-decider-E2B-gemma4-v2-2611` | 原生 Gemma 4 E2B/E4B/12B/31B 结构化路由/护栏/评分（`noul`/`choice`/`score`），支持 Gemma 4 `vision_tower` 多模态图像输入、KV-Shared 无损末位切片、零拷贝多题共享前缀 SDPA、Metal 4 NAX 与 CUDA SM80 FlashAttention-2（490/490 黄金向量对齐） |
| **`cohere-asr`** | **语音识别与精准对齐（ASR）** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer 编码器 + 自回归解码器、10 ms 词级强制对齐、单次编码双轨逐字/净化对比与口癖提取 |
| **`voxcpm`** | **零样本高保真语音合成（48 kHz）** | `mlx-community/VoxCPM2-8bit` | 48 kHz 流式神经语音合成、自然语言音色设计（`--instruct`）、零样本与续写克隆 |
| **`index-tts`** | **情感导演语音合成（TTS）** | `yunfengwang/IndexTTS-2.5-mlx` | 8 类情绪向量控制与 `[[emo=...]]` 导演脚本、`.itts_voice` 音色库、GPT + CFM DiT + Implicit-GEMM BigVGANv2 声码器 |
| **`ace-music`** | **全曲立体声音乐生成** | `ACE-Music-V1-Flash` | 提示词与歌词驱动 48 kHz 立体声完整音乐生成、精选风格预设、LM + DiT + 立体声 Audio VAE |
| **`ltx`** | **音视频联合生成** | `LTX-2.5`（`22B` INT8） | 同步视频与 48 kHz 立体声 AAC 扩散生成、Gemma 文本编码器、INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`flux-schnell`** | **文生图 + 运行期 LoRA** | `black-forest-labs/FLUX.1-schnell` | 4 步流匹配文生图与运行期 LoRA 加载，兼容 OpenAI `/v1/images/generations` 接口 |
| **`unlimited-svg`** | **图像语义矢量化（Image-to-SVG）** | `baidu/Unlimited-SVG`（`Q8`） | DeepEncoder（SAM-ViT-B + CLIP-L-14）+ 64 专家 Top-6 MoE 解码器，直接输出语义分层 `<svg>` 并支持 SSE 实时流式绘制 |

---

## 核心亮点

- **单一 `tensa` CLI 与零常驻按需显存治理**：`tensa serve` 启动时零模型常驻（`0.00 GiB`），首请求自动并发合并加载（`singleflight`），空闲超期或触及显存预算自动 LRU 卸载，支持随时执行 `tensa unload --all` 将显存彻底归还系统。普通 CLI 命令默认安静输出（不打 `INFO` 日志），需要诊断时传入 `--verbose` 或 `RUST_LOG=info`。
- **Apple Metal 4 NAX 与 NVIDIA CUDA SM80+ 双后端算子复用**：
  - **Apple Silicon**：AOT 编译 Metal 4.0 NAX（`mpp::tensor_ops::matmul2d`）+ Metal 3.2 便携回退、紧凑 `BM=8/16` 批处理内核、`MTLResidencySet` 权重锁定、直接 `pread` 并行加载。
  - **NVIDIA CUDA**：运行期 NVRTC 即时编译（编译期无需安装 CUDA Toolkit），全仓覆盖 **249+ 个 CUDA 内核**，集成 SM80+ `lop3.b32 + fma.rn.bf16x2` 向量化 4-bit 反量化、Split-Queue 混合持久 Marlin MoE 与 Fork/Join 双分支 CUDA 图（`bf16_gemv` 触达 **90.2% A100-80GB HBM2e 带宽上限**，`B=128` 纯引擎达 **4,392 tok/s**）、3 级 `cp.async` 流水线、`ldmatrix.x4` 寄存器双缓冲、`mma.sync.aligned.m16n8k16`、Implicit-GEMM 分块 `Conv1d`/`ConvTranspose1d` 以及 100% 恒定槽表间接 **CUDA Graph DAG 捕获与回放**。
- **面向开闭原则（OCP）的可扩展插件架构**：通过后端无关的泛型 `ModelRuntime<B>`（`crates/core/src/model_runtime.rs`）与 `CapabilityPlugin` / `PluginRegistry`（`crates/server/src/plugin.rs`）注册新模型家族，无需修改核心运行时与服务端路由。
- **内嵌 9 标签页 Tensa Studio 工作台**：React 19 + Tailwind CSS v4 统一底座（`apps/studio`，经 `rust-embed` 内嵌进单一二进制），一处集成 **Chat / Realtime（全双工实时通话）/ Decide（文本+多图决策概率可视化）/ Speech / Transcribe / Music / Video / SVG / Runtime** 九大页面与浅色/深色主题切换。
- **开箱即用的标准协议兼容**（默认监听 `127.0.0.1:8420`）：
  - **OpenAI**：`/v1/chat/completions`、`/v1/responses`、`/v1/completions`、`/v1/audio/speech`、`/v1/audio/transcriptions`、`/v1/images/generations`、`/v1/realtime`（OpenAI Realtime GA WebSocket）、`/v1/models`
  - **Anthropic（直连 Claude Code）**：`/v1/messages`（原生 `thinking` / `redacted_thinking`）、`/v1/messages/count_tokens`
  - **Agent 与多模态媒体**：`/v1/decide`（Strands 文本 + 图像结构化决策）、`/v1/realtime/chat`、`/v1/atd/session`（WS）、`/v1/music/generations`、`/v1/videos/generations`、`/v1/svg/vectorize`、`/v1/svg/trace/stream`、`/v1/jobs/{id}`（SSE 进度流与取消）、`/v1/artifacts/{id}`（异步流式文件传输）、`/v1/state/snapshot`、`/v1/state/{id}/save`、`/v1/state/load`、`/v1/state/saved`、`/v1/state/fork`、`/v1/runtime/status`、`/v1/runtime/models`、`/v1/runtime/models/load`、`/v1/runtime/models/unload`。

---

## 性能实测（严格同口径分队列对比）

完整多 Tab 交互式可视化图表与各模型用法指南请查看 **[Tensa GitHub Pages](https://tyrchen.github.io/tensa/#models-hub)**。下文所有数据均在**真实硬件直接实测**并归档于 [`benchmarks/results/`](benchmarks/README.md)。

> **同口径阅读原则（绝不混用口径）：**
> - **严格标注硬件口径**：前 7 大核心模型及全部竞品（`vLLM`、`Ollama`、`faster-whisper`、`PyTorch Whisper`）统一运行于 **NVIDIA A100-SXM4-80GB（`2,039 GB/s`）**；最新接入的 **`Fish Realtime1-Mini`** 与 **`Strands Decider v2`** 运行于 **NVIDIA RTX PRO 6000 Blackwell（G4 96 GB，SM 12.0）** 并显式标注 `[G4 Blackwell]`；Apple Silicon 实测统一运行于 **Apple M5 Pro 64 GB（`307 GB/s`）**，全站零隐式混用。
> - **协议层绝不混排**：端到端 **HTTP/SSE**（`tensa serve`，含分词、Prefill、调度与流式传输）始终与 **纯引擎解码循环**（128 步微基准上限）分开制表。
> - **并发负载绝不交叉对比**：**异构（Distinct）**指 `B` 个不同用户的独立 Prompt（MoE 专家高度分散，贴近真实多租户服务）；**同题（SamePrompt）**指 `B` 路相同 Prompt 的突发流量。竞品基线严格使用完全一致的 32 条提示词与负载类型。

### 1. 各大模型家族端到端真机总览

以下所有已测模型均通过单一纯 Rust 二进制端到端跑通，并验证 `tensa unload --all` 彻底归零显存（`-> 0.00 GiB`）：

| 模型家族 | 温态实测负载 | Apple M5 Pro 64 GB（Metal 4 NAX） | NVIDIA CUDA（`A100-80GB` / `G4 Blackwell`） | 常驻 → 卸载显存 |
| :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B-A3B`** | HTTP/SSE 单路与高并发 | **`132.2`**（`B=1` MTP）· **`258.9`**（`B=8` HTTP，`254.4` `temp=0.7`） | **`265.9`**（`B=1`，`2.10×` vLLM）· **`2,431.6`** 异构（`1.23×` vLLM；`2,270.5` `t0.7`）· **`3,503.1`** 同题（`1.60×` vLLM；突发 `4,030.0`）（`B=32`，A100） | `31.9–32.9 GiB -> 0.00 GiB` |
| **`Fish Realtime1-Mini`** | ATD 320 ms 分块 + Thinker 4-bit 语音直入 | ATD **`63.31 ms`**（**`5.05×` 实时**，26/26 100%）· Thinker TTFT **`336.4 ms`**，**`107.2 tok/s`** | `[G4 Blackwell]` ATD **`14.15 ms`**（**`22.61×` 实时**，快于 H200 PyTorch 56 ms **`3.96×`**，26/26）· Thinker TTFT **`134.7 ms`**，**`296.9 tok/s`** | `9.06` / `19.40 GiB -> 0.00 GiB` |
| **`Strands Decider v2`**（`E2B`） | 文本 + Vision Tower 多模态结构化路由 | 文本 **`32.80 ms`**（1 题）· **`256.28 ms`**（30 题，`8.54 ms/题`）· 图像 **`125.85 ms`**（1 题，**2.30×**）· **`217.99 ms`**（10 题） | `[G4 Blackwell]` 文本 **`9.03 ms`**（1 题，较 R0 **13.6×**）· **`39.54 ms`**（30 题，**`1.32 ms/题`**，`68.2k tok/s`）· 图像 **`29.98 ms`**（1 题）· **`44.98 ms`**（10 题，490/490） | `8.94 GiB -> 0.00 GiB` |
| **`Cohere Transcribe 2.0 Nano`** | 单次编码双轨逐字+净化 ASR | **`48.4–50.5 ms`**（`99–103×`，BF16 引擎）· **`43.2 ms`**（`116×`，Q4）· `130.7×`（9.97 s） | **`74.8 ms`** 双轨（`77.0×` 实时，`2.09×` `faster-whisper`）· `77.1 ms` 单轨（5.76 s） | `1.17–1.57 GiB -> 0.00 GiB` |
| **`VoxCPM2-8bit`** | 48 kHz 语音合成（4.6–7.2 s） | **`1.06–1.64 s`**（**`4.36–4.42×` 实时**，快于 `mlx-audio` `1.44×`） | **`4.40×` 实时**（`1.17 s` / `5.12 s` 音频，较前版 `3.96×` +11%） | `3.06–3.57 GiB -> 0.00 GiB` |
| **`IndexTTS-2.5`** | 零样本音色克隆 + BigVGANv2 | **`1.99 s`** / `6.40 s` 音频（**`3.21×` 实时**，提速 `3.52×`） | **`3.65×` 实时**（`1.40 s` / `5.12 s` 音频，较前版 `5.19 s` 提速 **`3.44×`**） | `2.15–3.59 GiB -> 0.00 GiB` |
| **`ACE-Music-V1-Flash`** | 48 kHz 立体声音乐生成 | **`6.21–6.47 s`** / `10 s` 立体声（**`1.55–1.61×` 实时**，提速 `4.0×`） | **`1.49×` 实时**（`20.11 s` / `30 s`）· `7.25 s`（10 s）· `12.07 s`（15 s，**`4.06×`**） | `7.10–7.26 GiB -> 0.00 GiB` |
| **`LTX-2.5`**（`22B INT8`） | 音视频联合扩散 + 48 kHz AAC | 原生 Metal 4 NAX（23/23 GPU 核与 DiT/VAE 测试全通过） | **`14.9 s`**（`draft 25f`）· **`29.7 s`**（`balanced 49f`） | `37.1 GiB -> 0.00 GiB` |
| **`Unlimited-SVG`**（`Q8` / `Q4`） | DeepEncoder + 64 专家 MoE | **`2.60 s`** Q8（`276.4 tok/s`）· **`2.18 s`** Q4（`368.4 tok/s`） | **`1.66 s`** Q8 CLI 端到端（较前版 `3.22 s` 提速 **`1.94×`**） | `5.03–5.74 GiB -> 0.00 GiB` |

---

### 2. 队列 A — 统一 NVIDIA A100-SXM4-80GB（`2,039 GB/s`）：同机正面对比 `vLLM 0.35.0` 与 `Ollama 0.40.22`

原始数据：[`2026-12-14-a100-80gb-unified-shootout.json`](benchmarks/results/2026-12-14-a100-80gb-unified-shootout.json)。下表每一行均在**同一台 NVIDIA A100-SXM4-80GB** 上、使用**完全相同的 32 条异构提示词**与同题突发通过真实 OpenAI `/v1/chat/completions` HTTP/SSE（`256 tokens`，关闭思考）测得，同时完整覆盖 **贪心（`temp=0`）** 与 **无损随机采样（`temp=0.7, top_p=0.95`）**。

#### A1. 全档位 OpenAI HTTP/SSE 对照矩阵（`tensa serve` vs `vllm serve 0.35.0` / `Ollama 0.40.22`）

| 严格同负载对比（A100-80GB HTTP/SSE，`256t`） | **`tensa serve`** 4b Marlin + INT8 GDN *（贪心 / `temp=0.7`）* | **`vllm serve 0.35.0`** `AWQ-INT4` *（贪心 / `temp=0.7`）* | 同机对比 |
| :--- | ---: | ---: | :--- |
| **热缓存启动耗时** | **`20.35 s`**（无损 8b `19.9 s`，含重排） | `141.1 s`（加载 + CUDA 图捕获） | **`tensa` 快 6.9–7.1×** |
| **常驻显存 → 卸载后** | **`31.9 GiB -> 0.00 GiB`**（8b `32.9`，`0` 字节） | `70.2 GiB`（永久锁定） | **`tensa` 省 38.3 GiB 且 100% 释放** |
| **单路 `B = 1`** *（Ollama `0.40.22`: `98.0 tok/s`）* | **`259.5`** / **`242.1 tok/s`** *（8b: `265.9 / 232.4`）* | `126.8` / `124.9 tok/s` | **`tensa` 快 2.05× / 1.94×**（`2.65×` Ollama） |
| **异构 `B = 4`** | **`581.5`** / **`519.6 tok/s`** *（8b: `597.9 / 537.8`）* | `430.1` / `423.4 tok/s` | **`tensa` 快 1.35× / 1.23×**（8b `1.39×`） |
| **异构 `B = 8`** | **`1,138.0`** / **`1,044.2 tok/s`** *（8b: `1,148.8 / 988.3`）* | `706.8` / `699.2 tok/s` | **`tensa` 快 1.61× / 1.49×**（8b `1.63×`） |
| **异构 `B = 16`** | **`1,715.7`** / **`1,524.9 tok/s`** *（8b: `1,725.2 / 1,481.6`）* | `1,201.1` / `1,182.1 tok/s` | **`tensa` 快 1.43× / 1.29×**（8b `1.44×`） |
| **异构 `B = 32`** *（温态突发：`2,573.6 / 2,475.2`）* | **`2,431.6`** / **`2,270.5 tok/s`** *（8b: `2,388.5 / 2,119.4`）* | `1,972.8` / `1,945.0 tok/s` | **`tensa` 快 1.23× / 1.17×**（突发 `1.30× / 1.27×`） |
| **同题 `B = 8`** | **`1,617.6`** / **`1,290.5 tok/s`** *（8b: `1,455.5 / 1,316.3`）* | `742.4` / `725.7 tok/s` | **`tensa` 快 2.18× / 1.78×** |
| **同题 `B = 16`** | **`2,375.6`** / **`2,106.0 tok/s`** *（8b: `2,392.1 / 1,895.7`）* | `1,302.8` / `1,258.6 tok/s` | **`tensa` 快 1.82× / 1.67×** |
| **同题 `B = 32`** *（温态突发：`4,030.0`）* | **`3,503.1`** / **`2,885.0 tok/s`** *（8b: `3,487.9 / 2,791.0`）* | `2,195.8` / `2,096.2 tok/s` | **`tensa` 快 1.60× / 1.38×**（突发 `1.84×`） |

#### A2. 纯引擎解码天花板（`m5_batched_decode_bench`，无损 8b + INT8 GDN + 1-Step Overlap，`B = 1..128`）

| 并发批大小（A100-80GB，`2,039 GB/s`） | 非 MTP 异构 | MTP `K=1/2` 异构 *（贪心 / `temp=0.7`）* | MTP `K=1` 同题 *（贪心 / `temp=0.7`）* | 硬件 Roofline 亮点 |
| :--- | ---: | ---: | ---: | :--- |
| **`B = 1 / 2 / 4`** | **`187.4` / `301.5` / `435.4`** | `B=2`: **`389.8`**（`K=2`）· `B=4`: **`639.9`**（`K=2`） | — | `B=1` 仅 `5.34 ms/步`（`step1=EXACT`） |
| **`B = 8`** | **`755.9 tok/s`**（`10.58 ms`） | **`998.8`**（`K=2`，4b `1,016.7`）/ **`913.2`**（`K=1`） | **`1,366.7 tok/s`**（`11.11 ms/轮`，`EXACT`） | `temp=0.7` 随机采样距贪心仅差 3.5% |
| **`B = 16`** | **`1,139.4 tok/s`**（`14.04 ms`） | **`1,479.6`**（4b `1,492.6`）/ **`1,431.1 tok/s`** | **`1,971.1`** / **`1,766.6 tok/s`** | 接受率异构 `81.3%` / 同题 `90.8%` |
| **`B = 32`** | **`1,782.1 tok/s`**（`17.96 ms`） | **`3,256.8`**（`4b K=2`，`22.95 ms`）/ **`2,960.7`**（`8b K=2`） | **`3,049.6`** / **`2,555.7 tok/s`** | RFC-132 `K=2` 异构突破 **3,257 tok/s（`1.65×` vLLM）**（零寄存器溢出） |
| **`B = 64`** | **`2,699.4 tok/s`**（`23.71 ms`） | **`3,088.5`**（4b `3,154.3`）/ **`2,935.2 tok/s`** | **`3,912.0`** / **`3,484.9 tok/s`** | `--dense-bits 4` 异构突破 **3,154 tok/s** |
| **`B = 128`** | **`3,662.0 tok/s`**（`34.95 ms`） | **`3,794.0`** / **`3,598.0 tok/s`** | **`4,392.2`** / **`4,101.4 tok/s`** | **峰值 4,392 tok/s**（INT8 GDN 仅 `15.23 MiB/路`） |

---

### 3. 队列 B — Apple M5 Pro 64 GB（`307 GB/s`，Metal 4 NAX）：完全一致权重实测

原始数据：[`2026-12-14-m5-pro-qwen4-rfc129.json`](benchmarks/results/2026-12-14-m5-pro-qwen4-rfc129.json) 与 [`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json)。以下 LLM 行全部运行**同一份 `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` 权重**：

| 协议与负载（Apple M5 Pro 64 GB） | 引擎 / 配置 | 实测吞吐 | 说明 |
| :--- | :--- | ---: | :--- |
| **HTTP/SSE `B = 1` 单路（`256t`）** | **`tensa 0.1.0`**（Metal 4 NAX，MTP `K=2` / 无 MTP） | **`132.2`** / **`89.5 tok/s`** | 较 `mlx-vlm` 快 **3.86× / 2.62×**；`5.22 s` 冷加载；`19.6 GiB` 裁剪显存 |
| **HTTP/SSE `B = 1` 单路（`256t`）** | **原 Rust+MLX 0.32.5** / **`mlx-vlm 0.8.4`** | `99.4 tok/s` / `31.9–34.2 tok/s` | `mlx-vlm` 加载 `7.07 s`，峰值内存 `34.92 GiB` |
| **HTTP/SSE `B = 4 / 8` 异构（`128t`）** | **`tensa serve`**（无损 8b + INT8 GDN，贪心 / `temp=0.7`） | **`190.5 / 258.9`** · `temp=0.7`: **`178.2 / 254.4 tok/s`** | 无损随机 Batched MTP 在 `B=8` 距贪心仅 `1.7%`（`0.00 GiB` 卸载） |
| **纯引擎 `B = 1 / 4 / 8` 非 MTP** | **`tensa`**（无损 8b + INT8 GDN + 1-Step Overlap） | **`78.1 / 194.1 / 251.6 tok/s`** *（异构）* | 无损 8b 稠密直接反超此前 4-bit 稠密（`237.3`）`+6.0%` |
| **纯引擎 `B = 2 / 4 / 8` MTP `K=1`** | **`tensa`**（无损 8b + INT8 GDN，贪心 / `temp=0.7`） | **`164.1 / 213.8 / 315.2`** · `temp=0.7`: **`167.3 / 214.6 / 310.1`** | 同题突发（`dense_bits=4`）：**`203.4 / 270.7 / 370.6 tok/s`**（较 `B=1` **4.33×**） |

---

### 4. 多模态同机横向对比与专项深度优化收益

原始数据：[`2026-12-14-a100-80gb-unified-shootout.json`](benchmarks/results/2026-12-14-a100-80gb-unified-shootout.json)、[`2026-12-14-a100-80gb-multimodal-opt.json`](benchmarks/results/2026-12-14-a100-80gb-multimodal-opt.json)、[`2026-12-14-m5-pro-metal-multimodal-opt.json`](benchmarks/results/2026-12-14-m5-pro-metal-multimodal-opt.json) 与 [`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json)。

| 模态与硬件队列 | `tensa 0.1.0`（优化后） | 同机基线 / 优化前 | 核心收益说明 |
| :--- | :--- | :--- | :--- |
| **ASR — NVIDIA A100-80GB（同一段 `5.76 s` WAV）** | **`74.8 ms`（`77.0×` 实时）** 双轨 · **`77.1 ms`（`74.7×`）** 单轨 | `faster-whisper 1.2.1`: `156.1 ms`（`beam=1`）、`204.9 ms`（`beam=5`）· PyTorch Whisper bf16: `181.2 ms` | **比 `faster-whisper` 快 `2.09×`（beam=5 `2.74×`），比 PyTorch 快 `2.42×`** |
| **ASR — Apple M5 Pro（`5.0 s` / `9.97 s` 引擎）** | **`48.4–50.5 ms`（`99–103×` 实时）** BF16 双轨 · **`43.2 ms`（`116×`）** Q4 双轨 | 优化前 BF16 双轨：`128.1 ms`（`39×`）· `whisper.cpp` Metal（`5.76 s`）：`262.8 ms`（`21.9×`） | 解码 `2,116 tok/s`（`3.65×`）；`9.97 s` `filler_en.wav` 仅 **`76.3 ms`（`130.7×` 实时）** |
| **48 kHz TTS — M5 Pro 与 A100-80GB（`VoxCPM2-8bit`）** | M5 Pro：**`4.36–4.42×` 实时**（`0.65 s` 冷+首句）· A100-80GB：**`4.40×` 实时**（`1.17 s` / `5.12 s`） | M5 `mlx-audio 0.6.10`: `2.36–3.08×`（`2.00 s` 仅加载）· 优化前 A100-80GB：`3.96×` | **`tensa` 领先 `mlx-audio` 1.44×**（M5 较前版 `2.15×`）；`0.00 GiB` 零残留卸载 |
| **音色克隆 — M5 Pro 与 A100-80GB（`IndexTTS-2.5`）** | M5 Pro：**`1.99 s`（`3.21×`）** · A100-80GB：**`1.40 s`（`3.65×`）** | 优化前 M5：`7.01 s`（`0.91×`）· 优化前 A100-80GB：`5.19 s`（`1.06×`） | **M5 提速 `3.52×`，A100-80GB 提速 `3.44×`** — CFM DiT `5.21×`，BigVGANv2 `7.05×` |
| **48 kHz 音乐 — M5 Pro 与 A100-80GB（`ACE-Music-V1-Flash`）** | M5 Pro 10 s：**`6.21 s`（`1.61×`）** · A100-80GB 15 s / 30 s：**`12.07 s`（`1.24×`）** / **`20.11 s`（`1.49×`）** | 优化前 M5 10 s：`25.00 s`（`0.40×`）· 优化前 A100-80GB 15 s / 30 s：`49.02 s` / `79.56 s`（`0.31–0.38×`） | **M5 提速 `4.03×`，A100-80GB 提速 `3.96–4.06×`** — 双端均突破实时生成！ |
| **图像→SVG — M5 Pro 与 A100-80GB（`Unlimited-SVG`）** | M5 Pro：**`2.60 s`（Q8）** / **`2.18 s`（Q4）** · A100-80GB Q8：**`1.66 s`**（CLI 端到端） | 优化前 M5 Q8：`8.14 s` · 优化前 A100-80GB Q8：`3.22 s`（输出完全一致 `364 B`） | **M5 提速 `3.13–3.73×`，A100-80GB 提速 `1.94×`** — Vision Tower `6.46×`、Prefill `7.49×` |

**共享算子库 `tensa-ops` CUDA 微基准（`cuda_bench`，NVIDIA A100-SXM4-80GB，`2,039 GB/s` HBM2e）：**

| 算子内核 | 矩阵 / 张量形状 | A100-80GB 实测 | 核心优化手段 |
| :--- | :--- | ---: | :--- |
| **`bf16_gemm`** | `2048×4096×4096` | **`154.25 TFLOPS`**（`445.5 µs`） | `128×128×32`、3 级 `cp.async`、`ldmatrix.x4` 双缓冲、L2 swizzle |
| **`qmm_4b` / `qmm_8b`** | `512×4096×4096` | **`53.67`** / **`50.29 TFLOPS`** | 向量化反量化 + 3 级 `cp.async` + Tensor Core MMA |
| **`bf16_gemv`** | `1×4096×4096` | **`1,838.3 GB/s`**（**90.2% HBM2e 带宽**） | 128-bit `uint4` 向量化读写（`18.26 µs`） |
| **`f32_gemv` / `rmsnorm` / `qmv_8b`** | `1×1024×4096` / `1024×4096` / `1×4096×4096` | **`1,744.6`** / **`1,369.4`** / **`1,017.0 GB/s`** | 128-bit `uint4` 向量化 + 跨分组并行 8-bit QMV |

---

### 5. 社区队列 — Apple M2 Max 64 GB（无 Metal 4 NAX）：`qwen4` v0.5.5 实测

原始数据：[`2026-12-16-m2-max-qwen4-v0.5.5.json`](benchmarks/results/2026-12-16-m2-max-qwen4-v0.5.5.json) — 2026-12-16 在 **Apple M2 Max 64 GB**（macOS 27.3，原生 Metal 4 AOT，`has_nax=false`，约 `400 GB/s`）上用 `qwen4 v0.5.5` 预编译二进制（SHA-256 `a47a2af5…`）实测，权重与官方队列 B **完全一致**（`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`，`b2ba2a33`），`--profile native`（无损），MTP `K=3`，wired 32,864 MiB，加载 21.35 s。协议：端到端 OpenAI HTTP（`/v1/chat/completions`，非流式）；解码 tok/s 由服务端计数器（`tokens_generated / decode_seconds`）推导，剔除 prefill/TTFT。此为**独立硬件队列**，不混入上方 M5 Pro / A100 表格。

| 协议与负载（Apple M2 Max 64 GB） | 实测吞吐 | 说明 |
| :--- | :--- | :--- |
| **HTTP `B = 1` 单路，1024t 贪心** | **默认 `K=3`：`68.5 tok/s`** 解码（`61.8` 端到端） | MTP 接受率 `0.497`；TTFT `1.61 s` |
| **HTTP `B = 1` 单路，1024t 随机（`temp=0.7`）** | **默认 `K=3`：`56.9 tok/s`** 解码（`56.7` 端到端） | 低于无 MTP 基线（`58.1`）——见下方深度扫描 |
| **MTP 深度扫描 `K=0/1/2/3`（1024t，同一提示词）** | **K=0：`62.6`/`58.1`** · **K=1：`82.9`/`76.0`** · **K=2：`81.7`/`82.0`** · **K=3：`68.5`/`56.9` tok/s**（贪心/随机） | 接受率 `0.737`（K=1）→ `0.56–0.61`（K=2）→ `0.497`（K=3）；**K=1/K=2 打平且比默认 K=3 快 +19% 至 +44%** |
| **HTTP `B = 1` 单路，256t 贪心（×3 热跑）** | **`66.7–100.4 tok/s`** 解码 | 短跑噪声大，以 1024t 行为稳定参考 |
| **Prefill 扩展（冷启动，小输出）** | **`~195–276 tok/s`**（810 → 12,235 提示词 tokens） | 与同机 v0.5.0 的 ~310 tok/s 同档；v0.5.5 为加固版，无实质变化 |
| **HTTP 并发异构 `B = 4`（128t）** | **`38.3 tok/s`** 聚合 | native 档 `max_active_sessions=3` 排队，非引擎批处理 |
| **HTTP 并发异构 `B = 8`（128t）** | **贪心 `45.6 tok/s`** · `temp=0.7` **`46.4 tok/s`** 聚合 | 饱和于 ~46 tok/s；单用户 `5.7–22.5 tok/s` |
| **HTTP 并发同题 `B = 8`（128t）** | **`46.5 tok/s`** 聚合 | 该档位 HTTP 层无同题优势 |
| **Snapshot 双写（PR #6，`share_to_prefix_cache`）** | **端到端验证通过** | Snapshot（40 tokens，527 ms prefill）写入前缀缓存；随后同 header 的普通请求命中（40 cached tokens，1 次命中，0.58 s）；`state_id` 续写复用 41 tokens（0.44 s） |

**如何读这个队列：** M2 Max 没有 Metal 4 NAX 张量核心（`has_nax=false`），单路解码约为 M5 Pro HTTP 单路（`132.2 tok/s` MTP `K=2` / `89.5` 无 MTP）的一半，尽管理论带宽更高。HTTP 并发受会话数限制而非引擎批处理，上方 `B = 4/8` HTTP 聚合**不得**与 M5 Pro 纯引擎行（非 MTP `194.1 / 251.6 tok/s`、MTP `K=1` `213.8 / 315.2 tok/s`）对比。与同机 v0.5.0（`native`、MTP `K=2`：`92.0 tok/s` 解码、接受率 `0.676`，提示词不同）相比，扫描表明 v0.5.5 默认 `K=3` 在无 NAX 时**并非最优**：草稿越深逐 token 接受率越低，多出的验证成本无法收回。官方 `K=3` 默认是在 M5 Pro（Metal 4 NAX）上调优的，那里验证更便宜。**在无 NAX 的 Apple Silicon（M1–M4）上请用 `--draft-depth 1` 或 `2`**（K=2 在随机采样下更稳）。

---

### 6. 超长上下文队列 — Apple M4 Max 128 GB（`546 GB/s`，Metal 3.2）：128K → 1M `PagedQ4Nvme` KV 与持久化 NVMe 快照实测

原始数据：[`2026-12-17-m4-max-qwen4-1m-kv-snapshot.json`](benchmarks/results/2026-12-17-m4-max-qwen4-1m-kv-snapshot.json) — 实测于 **Apple M4 Max 128 GB**（macOS 15.7.3，原生 Metal 3.2 `simdgroup_bfloat8x8` prefill，`has_nax=false`），权重为 `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`（加载 `5.59 s`，wired `32.1 GiB`，默认 `auto > 32K` `PagedQ4Nvme`，热池 `16,384` tokens）。

**短上下文与强制冷页溢出基线（`paged_q4_1m_verify --release`）：**
- **零同步热池提速（`64t`，MTP `K=2`）**：`PagedQ4Nvme` 达 **`115.7 tok/s`**（KV 占 `25.1 MiB`），较 `ContiguousBf16`（`96.0 tok/s`，`39.0 MiB`）**反超 +20.5%** 且 KV 显存再省 **35.6%**，热池未满前零磁盘文件创建。
- **强制冷页溢出验证（`5,274 tok`，`hot=1,024 tok`，830 个冷页槽）**：Prefill `5.67 s`（`930 tok/s`，KV 仅 `38.5 MiB`），快照保存 **`63.5 ms`**（`54.3 MiB`），冷重载 **`28.7 ms`**（较重算快 **`197.6×`**，`0` 个 overlay 文件），MTP `K=2` 精准召回父缓存（`ORION-7492-SIGMA`）与 CoW 分支（`VEGA-3184-DELTA`），销毁后 `0` 临时文件泄漏。

**单缓存连续递进 `128K → 256K → 512K → 1M`（`1,048,000` tokens）全档位真机实测（`qwen4_1m_context_bench --release`）：**

| 上下文档位 | Tokens | 累计 Prefill（`tok/s`） | KV 内存（RAM+VRAM） | NVMe 冷页 | CoW 分叉 | 解码速度（MTP `K=2`） | 快照保存 | 快照冷重载 | 重载提速 | 早/当档/重载三路大海捞针 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`128K`** | `131,072` | `163.2 s`（**`803.2`**） | **`456.2 MiB`** | `0.86 GiB` | **`11.1 ms`** | **`89.2 tok/s`** | **`103.2 ms`** *（APFS 克隆）* | **`78.2 ms`** *（0 overlay）* | **`2,088×`** | **`3/3 PASS`** *（距 128K）* |
| **`256K`** | `262,144` | `379.6 s`（**`690.5`**） | **`456.2 MiB`** | `1.72 GiB` | **`12.0 ms`** | **`71.5 tok/s`** | **`904.9 ms`** *（CoW 紧缩）* | **`97.6 ms`** *（0 overlay）* | **`3,891×`** | **`3/3 PASS`** *（距 259K）* |
| **`512K`** | `524,288` | `933.7 s`（**`561.5`**） | **`456.2 MiB`** | `3.44 GiB` | **`13.4 ms`** | **`66.1 tok/s`** | **`927.2 ms`** *（CoW 紧缩）* | **`167.7 ms`** *（0 overlay）* | **`5,568×`** | **`3/3 PASS`** *（距 521K）* |
| **`1M`** | **`1,048,000`** | `2,703.5 s`（**`387.6`**） | **`456.2 MiB`** | `6.88 GiB` | **`14.7 ms`** | **`52.6 tok/s`** | **`3,235.8 ms`** *（7.25 GiB）* | **`291.7 ms`** *（0 overlay）* | **`9,268×`** | **`3/3 PASS`** *（距 1,045,207）* |

- **128K 至 1M 全程恒定 `< 0.5 GiB`（`456.2 MiB`）KV 内存**：上下文扩大 8 倍至 **1,048,000 tokens**，常驻 KV RAM+VRAM 零增长，释放后 `0` 临时溢出文件残留。
- **1M 上下文 291.7 ms 冷重启恢复（`9,268×` 加速）**：持久化快照（`manifest.json` + `BLAKE3` 校验 `state.bin` + 只读 CoW 挂载 `kv_pages.spill` + `tokens.bin`）冷重载时 0 次磁盘写与 0 个 overlay 文件，12 项大海捞针测试（含埋藏于 **1,045,207 tokens** 之前的 NVMe Q4 冷页密码 `ORION-7492-SIGMA`）**12/12（100%）全部精准命中**。

---
## 快速开始

### 一键安装（推荐 — 预编译 macOS Apple Silicon 与 Linux CUDA 二进制）

自动识别系统架构，从 GitHub Releases 下载最新预编译单二进制（已内置 9 标签页 Tensa Studio 前端），自动校验 SHA-256 并安装到 `~/.local/bin`（root 用户为 `/usr/local/bin`）：

```bash
curl -fsSL https://tyrchen.github.io/tensa/install.sh | sh

# 指定版本或自定义安装目录
curl -fsSL https://tyrchen.github.io/tensa/install.sh | TENSA_VERSION=v0.6.0 TENSA_INSTALL_DIR=/usr/local/bin sh

# 查看本机 Apple Metal / NVIDIA CUDA 硬件状态
tensa hardware

# 以 0.00 GiB 空闲显存启动统一服务（127.0.0.1:8420）并自动打开 Studio 界面
tensa serve --open
```

- **macOS**：Apple Silicon（`arm64`），原生 Metal 2/3/4 NAX。
- **Linux（x86_64 / ARM64）**：预编译开启 `--features cuda`（运行期动态加载 `libcuda.so.1`、`libnvrtc.so` 与 `libcublasLt.so`，需本机具备 NVIDIA 驱动及 `cuda-nvrtc`）。

### 源码编译 — Apple Silicon（macOS — 原生 Metal 4 NAX）

环境要求：Apple Silicon Mac（已安装 Xcode 命令行工具以提供 `xcrun metal`）、Rust 稳定版工具链（`rustup`）与 `pnpm`（用于构建内嵌 Studio 前端）。

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# 构建内嵌 9 标签页 Tensa Studio 前端并安装 `tensa` 到 ~/.cargo/bin
make install

# 查看本机硬件与 Metal 4 NAX 状态（干净输出，无 INFO 刷屏）
tensa hardware

# 以 0.00 GiB 空闲显存启动统一服务（127.0.0.1:8420）并自动打开 Studio 界面
tensa serve --open
```

### NVIDIA GPU（Linux — 原生 CUDA SM80+ Tensor Cores）

环境要求：NVIDIA GPU（推荐 Ampere SM80+ 以启用 BF16 Tensor Cores；最低支持 Pascal+）、NVIDIA 驱动及 NVRTC 运行库（`libnvrtc.so`）和 Rust 稳定版。**编译期无需安装 CUDA Toolkit 或 `nvcc`。**

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# 编译开启全 7 大模型原生 CUDA 能力的 Release 二进制
cargo build --release -p tensa-cli --features cuda

# 检查 NVIDIA GPU、SM 架构版本与 Tensor Core 支持情况
./target/release/tensa hardware

# 在你的 GPU 上运行共享算子库 tensa-ops CUDA 微基准
cargo run --release -p tensa-ops --features cuda --example cuda_bench

# 在 NVIDIA CUDA 上启动统一推理服务
./target/release/tensa serve --bind 0.0.0.0:8420
```

---

## 统一 `tensa` CLI 常用命令

`README.md`、`README.zh-CN.md` 与 `docs/index.html` 中的全部 `tensa` 命令示例都会由 `cargo test -p tensa-cli` 自动交给 `clap` 校验，确保文档与二进制始终保持同步。

```bash
# 服务启动与按需显存生命周期管理
tensa serve --open                         # 启动统一 HTTP/SSE 服务（127.0.0.1:8420）并打开 Studio UI
tensa studio                               # 打开原生 Tensa Studio 桌面客户端（tensa-studio）
tensa hardware                             # 显示 GPU 后端（Metal 4 NAX / CUDA SM）、显存与能力
tensa --verbose hardware                   # 任意 CLI 命令可加 --verbose 开启 INFO 诊断日志
tensa models                               # 列出全部注册模型及当前加载状态
tensa ps                                   # 查看常驻模型、显存占用、租约与空闲时长
tensa load qwen4-35b-a3b                   # 预加载指定模型至显存
tensa unload --all                         # 立即卸载全部模型，将显存归零
tensa pull --list                          # 列出内置可下载模型预设

# 1. 大语言模型对话与深度推理（Qwen4-35B-A3B）
tensa chat "Explain Rust's borrow checker in two sentences."
tensa chat --model qwen4-reasoner          # 启动带思考过程显示的交互式 REPL

# 2. 语音合成与零样本音色克隆（VoxCPM2 & IndexTTS-2.5）
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa tts --model voxcpm2-8bit --instruct "warm radio host" "Welcome back." -o host.wav
tensa tts --model indextts-2.5 --ref-audio hello.wav --emo "happy:0.7" "Expressive voice cloning." -o cloned.wav

# 3. 语音识别、双轨口癖对比与强制对齐（Cohere Transcribe 2.0 Nano）
tensa asr hello.wav --timestamps           # 10 ms 词级时间戳
tensa asr hello.wav --dual                 # 单次编码双轨逐字 + 净化 + 口癖 Diff JSON
tensa asr hello.wav --align-text "Hello from Tensa."

# 4. 全曲立体声音乐生成（ACE-Music-V1-Flash）
tensa music --preset lofi-rain --duration 30 -o track.wav
tensa music "upbeat synthwave with warm analog bass" --lyrics "[verse] ..." -o synth.wav

# 5. 音视频联合生成（LTX-2.5）
tensa video "A golden retriever running through sunlit autumn leaves" --frames 97 -o clip.mp4

# 6. 图像语义矢量化（Unlimited-SVG）
tensa svg icon.png --max-tokens 1024 -o icon.svg

# 7. 语音直入实时对话推理（Fish Audio Realtime1-Mini）
tensa realtime --wav speech.wav "Answer concisely in spoken English."
tensa realtime --wav speech.wav --no-think "Transcribe the audio verbatim."

# 8. System-1 结构化决策、路由与多模态图像打分（Strands Decider v2）
tensa decide -s "Refund requested for damaged item" --noul "Needs human escalation?" --choice "Route=billing,support,shipping"
tensa decide -s "Inspect this receipt photo" -i receipt.png --noul "Is total over 50 USD?" --score "Image clarity=blurry,readable,crisp"

# 9. 文生图（FLUX.1-schnell）
tensa image "A minimalist ceramic teapot in morning sunlight" -o teapot.png

# 异步媒体任务查看
tensa jobs                                 # 列出与检查长时间运行的媒体生成任务
```

---

## API 调用示例

### 直连 Claude Code（Anthropic Messages API）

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

### OpenAI 兼容对话、语音合成（TTS）与语音转写（ASR）

```bash
# 对话补全
curl http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","messages":[{"role":"user","content":"Write quicksort in Rust."}]}'

# 语音合成（VoxCPM2 或 IndexTTS-2.5）
curl http://127.0.0.1:8420/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"voxcpm2-8bit","input":"Native GPU inference in pure Rust.","response_format":"wav"}' \
  --output speech.wav

# 语音识别（Cohere Transcribe 2.0 Nano）
curl -F "file=@speech.wav" -F "model=cohere-transcribe-nano" \
  http://127.0.0.1:8420/v1/audio/transcriptions
```

### 多模态异步任务、显存治理与 6.51 ms 状态分叉

```bash
# 提交 SVG 矢量化任务并监听 SSE 实时进度
JOB_ID=$(curl -sf -X POST -F "image=@icon.png" -F "max_tokens=1024" \
  http://127.0.0.1:8420/v1/svg/vectorize | jq -r '.id')
curl -N "http://127.0.0.1:8420/v1/jobs/${JOB_ID}/events"

# 查看实时显存占用并一键卸载全部空闲模型
curl -s http://127.0.0.1:8420/v1/runtime/status | jq
curl -s -X POST http://127.0.0.1:8420/v1/runtime/models/unload \
  -H "Content-Type: application/json" -d '{"all":true}' | jq

# 6.51 ms 零预填充 GPU 状态分叉（128K KV + DeltaNet 混合状态）
STATE_ID=$(curl -s http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","save_state":true,"max_tokens":1,"messages":[{"role":"user","content":"<128K doc>..."}]}' \
  | jq -r '.state_id')
FORK_ID=$(curl -s -X POST http://127.0.0.1:8420/v1/state/fork \
  -H "Content-Type: application/json" \
  -d "{\"state_id\":\"$STATE_ID\"}" | jq -r '.state_id')
```

---

## 仓库架构

```text
tensa/
├── crates/
│   ├── core/          # 后端抽象 Trait、泛型 ModelRuntime<B>、ScratchArena、直接 pread SafetensorsRepo
│   ├── metal/         # Apple Metal 2/3/4 NAX 后端（AOT metallib、MTLResidencySet、CommandBatch）
│   ├── metal-build/   # 构建期 Metal 3.2 + Metal 4.0 NAX metallib 编译器
│   ├── cuda/          # NVIDIA CUDA 后端（cudarc Driver API、NVRTC JIT、流顺序内存池、GraphCache）
│   ├── ops/           # 共享 BF16/FP32/Q8/Q4 算子库（Metal 4 NAX + CUDA SM80 cp.async/ldmatrix MMA）
│   ├── runtime/       # 按需 ModelManager（singleflight 并发合并、TTL/LRU 驱逐、租约、Jobs、Artifacts）
│   ├── server/        # 统一 Axum HTTP/SSE 服务端 + 遵循 OCP 的 CapabilityPlugin 与 PluginRegistry
│   └── tensa/         # 统一 Facade 与 DefaultBackend 自动选择器
├── models/
│   ├── qwen4/           # Qwen4-35B-A3B 大语言模型（GDN + QSA + HC + PLE + 256 专家 MoE + Lightning MTP）
│   ├── fish-realtime/   # Fish Audio Realtime1-Mini（0.6B 音频编码器 + ATD + 35B-A3B Thinker + 全双工状态机）
│   ├── strands-decider/ # Strands Decider v2（Gemma 4 E2B/E4B/12B/31B + Vision Tower + NAX/SM80 FA2）
│   ├── cohere-asr/      # Cohere Transcribe 2.0 Nano 语音识别（Conformer + 对齐 + 双轨对比）
│   ├── voxcpm/          # VoxCPM2 48 kHz 语音合成（LM + DiT + AudioVAE + 跨平台 WSOLA）
│   ├── index-tts/       # IndexTTS-2.5 情感语音克隆（GPT + CFM DiT + BigVGANv2 + 导演脚本 DSL）
│   ├── ace-music/       # ACE-Music-V1-Flash 立体声音乐生成（LM + DiT + Audio VAE）
│   ├── ltx/             # LTX-2.5 音视频联合生成（Gemma + INT8-ConvRot DiT + 3D VAE）
│   ├── flux-schnell/    # FLUX.1-schnell 4 步文生图与运行期 LoRA
│   └── unlimited-svg/   # Unlimited-SVG 图像转 SVG（SAM-ViT-B + CLIP-L-14 + 64 专家 MoE）
└── apps/
    ├── cli/             # 单一 `tensa` 可执行文件（serve/ps/models/chat/realtime/decide/tts/asr/music/video/image/svg）
    └── studio/          # 内嵌 9 标签页 React 19 + Tailwind CSS v4 Tensa Studio 前端
```

---

## 许可证

MIT License — 详见 [LICENSE.md](LICENSE.md)。

Copyright © 2025–2026 Tyr Chen
