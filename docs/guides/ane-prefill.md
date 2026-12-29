# Qwen4-35B-A3B Apple Silicon ANE+Metal 零拷贝异构 Prefill 优化交付报告

> **返回导航：** [Docs Index](../index.md) · [Inference Guide](inference.md) · [Benchmarks](benchmarks.md) · [Architecture](architecture.md) · [深度实验过程记录（Research Memo）](../research/ane-prefill-qwen4-35b-a3b-m2-max-report.md)

- **交付分支**：`perf/ane-prefill`（基于最新 `master` `v0.17.1`）
- **验证硬件 / 系统**：Apple M2 Max（`Mac14,5`，38-core GPU / 16-core ANE，64 GB 统一内存，400 GB/s LPDDR5，macOS 27.3 `26C62`）
- **验证模型**：`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`（40 层 = 30 GDN + 10 QSA，256 路由专家 Top-8 + 共享专家 + Layer-1 PLE + 81 Hyper-Connections + Lightning MTP）
- **实现语言**：100% 纯 Rust + Metal Shading Language + 极简 Objective-C Direct ANE FFI 桥接（零 Python 依赖、零 Core ML 运行期链路）

---

## 1. 核心交付成果总览（Executive Summary）

在 M2 Max（无 Metal 4 NAX 矩阵单元）上，围绕 **Direct `IOSurface` ↔ `MTLBuffer NoCopy` 物理零拷贝异构执行（Direct ANE Dense ∥ Metal 3 GPU Routed MoE + Sequence Mixers）** 完成端到端架构重构、性能冲刺、启动并行化/主动 Page-In 与全栈代码收口。真实全 40 层 `Qwen4Model::prefill_only` + 8 步贪婪续写实测结果如下：

| 核心指标（M2 Max 64 GB，`TENSA_PLE_DISK=1`） | 优化前（原始 Native Metal） | 优化后 Native Metal | 异构无损 `FP16`（默认 `auto`） | 异构 `Int8`（可选极速） | 端到端收益 |
|---|---:|---:|---:|---:|---|
| **`4,096` tok 稳态 Prefill** | `498.4 tok/s` | `578–635 tok/s` | **`1,199.5–1,207.9 tok/s`** | **`1,196.0–1,208.7 tok/s`** | **`2.42×`**（精度 `next8 = 8/8`） |
| **`8,192` tok 稳态 Prefill** | `472.5 tok/s` | `536.9 tok/s` | **`976.5 tok/s`** | **`1,012.5 tok/s`** | **`2.07× / 2.14×`**（`cos = 0.9984 / 0.9973`） |
| **`1,536` tok 短文本 Prefill** | `513.8 tok/s` | **`673.1 tok/s`** (`+31.0%`) | `870.2 tok/s` (`S=512` 模式) | `957.6 tok/s` (`S=512` 模式) | 默认 `S=1024` 下安全走升级后 Metal **`673.1 tok/s`** |
| **热启动加载耗时（`load`）** | `8.0–9.8 s` | `8.0–9.8 s` | **`9.78–10.27 s`**（原 `18.71 s`） | **`8.57–9.98 s`**（原 `13.97 s`） | 并行重叠加载降 **`-38.7% ~ -47.7%`**，与纯 Metal 齐平 |
| **冷启动首次编译（`cached=0`）** | — | — | **`47.59 s`**（仅首次） | **`34.15–37.44 s`**（原 `46.00 s`） | 2 路并行编译降 **`-18.6% ~ -25.8%`**，自动落盘缓存复用 |
| **首条 `4K` 请求延迟（`run 1`）** | — | — | **`4.64 s` (`882.6 tok/s`)**（原 `10.44 s`） | **`4.59 s` (`891.8 tok/s`)**（原 `8.27 s`） | `embed_ms` 由 `3.3–5.0 s` 压至 **`3.7 ms`**；纯计算首轮即满速 |
| **主进程峰值物理内存 / 新增 Swap** | `20.84 GiB` / `0 MB` | `20.84 GiB` / `0 MB` | **`21.35 GiB` / `0.00 MB`** | **`21.35 GiB` / `0.00 MB`** | 仅增 `+454 MiB` 零拷贝/窗口缓冲，**冷热态全程零 Swap** |
| **生产 HTTP/SSE 端到端 (`tensa serve`)** | `~490 tok/s` | `580–591 tok/s` | **`1,092.4 tok/s @ 4.2K`** (`TTFT 3.88 s`, decode `77.4 tok/s`) · **`978.2 tok/s @ 8.3K`** (`75.4 tok/s`) · 缓存命中 **`73 ms`** | — | `StreamSession::step` 接入零拷贝 ANE，含 HTTP/模板/分词/MTP/采样全链路 |
| **构建与启动复杂度** | 默认构建 | 默认构建 | **零 Feature、零环境变量** | `--ane-prefill int8` | macOS 默认内置，非 macOS / CUDA / M5+ 自动回退 |

> **精度保证**：`FP16` 模式（64 GB M2 Max 下 `auto` 默认选中）保持 **100% 无损 ANE Dense 与 Shared Expert 权重**，`4K` 贪婪续写 **`8/8` 逐 Token 完全一致**，`8K` 隐状态余弦相似度 **`cos = 0.9984`**。`Int8` 模式仅对线性投影采用逐通道动态增益 INT8，Shared Expert 仍强制保持无损 FP16，`4K` 同样达到 **`8/8`**。

---

## 2. 架构演进与关键技术决策

在落地当前方案之前，我们在真实 M2 Max 上系统验证了多条 ANE 技术路线，并最终确立了 **Direct `IOSurface` 零拷贝 3D 均衡异构架构**：

1. **淘汰 Core ML `MLModel` 路线**：Core ML 存在单图编译膨胀、每提示长度重编译风险与额外 framework 开销；在 `tensa-ane` 中直接改用 `AppleNeuralEngine.framework`（`_ANEInMemoryModel` + 纯 Rust MIL 1.3 文本生成 + 64 字节对齐权重 blob + 磁盘持久化缓存），单句柄聚合 10 层多过程（`proc 0..9`），彻底消除运行期重编译。
2. **淘汰纯 ANE 跑 256-Expert MoE（Option B）**：全 40 层实测证明，256 路由专家需要在 ANE 挂载 `120` 个独立句柄（`~19.33 GiB` 权重），在 M2 Max 上触发严重的 SLC/IOMMU 驻留墙（`4K–16K` 仅 `184.6–323.9 tok/s`，不及纯 GPU）；稀疏路由专家与有状态序列混合器天然适合高带宽 Metal GPU。
3. **确立 Direct `IOSurface` 零拷贝 3D 均衡分工**：
   - **Direct ANE（全 40 层仅常驻 `8` 个句柄，彻底避开 120 句柄 TLB 抖动）**：
     - `gdn_attn[0..3]`（30 层 GDN，每句柄 10 个 proc）：`attn_hc + gdn.in_proj`
     - `qsa_attn[0]`（10 层 QSA，每句柄 10 个 proc）：`attn_hc + qsa.in_proj`
     - `mlp_pre[0..4]`（40 层，每句柄 10 个 proc）：`out_proj + mlp_hc + 无损 FP16 shared_expert`
   - **Metal 3 GPU**：
     - 有状态序列混合器核心（`gdn_core` 精确 FP32/紧凑状态、`qsa` 稠密/稀疏/分页 KV）
     - 原生 4-bit 256-Expert 分组 `Routed MoE` + 融合 `f16_t_join_top8_hc_inject`
   - **零拷贝物理内存共享**：通过 `IOSurfaceCreate`（16 KiB 页对齐）+ `MTLDevice::newBufferWithBytesNoCopy:` 创建共享缓冲，启动期严格断言 `IOSurfaceGetBaseAddress == MTLBuffer.contents`；活跃传输体量（`2–20 MiB`）完全驻留于 48 MB SLC 内，零 CPU `memcpy`、LPDDR5 总线争用 `< 0.3%`。

```text
  Metal GPU (38-core, 400 GB/s)                  Direct ANE (16-core, 8 resident handles)
  ─────────────────────────────────────────────  ────────────────────────────────────────
  [Slot t]   Routed MoE 4-bit (S=1024)           [Slot t+1] mlp_pre  (out_proj + mlp_hc + shared)
             + fused join_top8_hc_inject         [Slot t+3] attn_pre (attn_hc  + in_proj)
             ── barrier ──
  [Slot t+2] GDN / QSA stateful core             ▲  Zero-Copy IOSurface <-> MTLBuffer NoCopy  ▼
  [Slot t+4] copy_u32x4 -> attn_in               └──  IOSurfaceGetBaseAddress == MTLBuffer.contents
             (1 async Metal CommandBatch)        (100% overlapped, core_sync_ms = 0.0 ms)
```

---

## 3. 核心优化项逐项拆解与收益演进

以 M2 Max `4,096` tok 真实全 40 层吞吐为主线，各项优化的实测贡献清晰可溯：

| 阶段 | 关键优化内容 | 4K 吞吐（`FP16` / `Int8`） | 关键剖析指标 |
|---|---|---:|---|
| **基线** | 原始 Native Metal 3（`master` `v0.17.0`） | `498.4 tok/s` | 单 `grid.y = 1` 标量 MoE，无 ANE 分担 |
| **Phase 1** | 40 层 Direct `IOSurface` 零拷贝异构首通（`S=512`，2-slot 跨层 ping-pong） | `677 / 722 tok/s` | 首次在真机 40 层超越纯 Metal（`1.36–1.45×`） |
| **Phase 2** | Metal 3 `simdgroup_half8x8` + `grid.y` M-tile 热点专家并行（同步加速纯 Metal `+31%`）+ 3-slot 零同步气泡合批 + `S_moe=1024` 超级合批 + 异步 Layer-1 Disk PLE `pread` + 融合 `f16_t_join_top8_hc_inject` + 零直通 `attn_pre`（`-40%` 输出带宽） | `964 / 1,033 tok/s` | `core_sync_ms` 从 `~730 ms` 归零至 **`0.0 ms`**；纯 Metal 同步升至 `578–673 tok/s` |
| **Phase 3** | 原生 **`S=1024` ANE + `S_moe=1024` 1:1 超级合批**（ANE eval 与 Metal commit 同步减半 `320 → 160`，默认启用） | `1,080.4 / 1,126.1 tok/s` | `91.7%` 墙钟时间全部为纯 ANE+GPU 有效算力 |
| **Phase 4** | **Metal + 2 路并行 ANE 重叠加载** + 异构零拷贝缓冲纳入 `MTLResidencySet` + **启动期全 40 层 GPU/ANE 主动 Page-In** + 代码收口与零参数 `auto` 兼容 | **`1,207.9 / 1,208.7 tok/s`** | 热启动 `9.78 s`（与纯 Metal `9.76 s` 齐平）；首轮 `embed_ms` `3.3–5.0 s → 3.7 ms`；消除运行期页表抖动再提速 **`+7% ~ +12%`** |

### 重点工程细节说明

1. **100% 尺度不变、防溢出与防 FTZ 精确 RMSNorm**：
   - Qwen4 深层激活跨度覆盖 6 个数量级（`1e-2` 至 `2e3`），直接 FP16 平方会溢出，除以 `D=2048` 又会触发 ANE FP16 次正规数归零（FTZ）。
   - 采用 `|u| <= 32` 归一化 + `conv1x1(u^2, 1/128) = 16 * mean(u^2)` 精确求和（保留 4 bit 安全余量且释放 2 MiB 中间 SRAM），全量程相对 L2 误差 `< 0.002`，并由 `tensa-ane` 单元测试在真机持续回归守护。
2. **启动期 2 路并发 vs 4 路并发的实机权衡**：
   - 热加载耗时本质来自 `_ANEInMemoryModel` 内部对 `1.8 / 3.3 GB` `weights/w.bin` 的单线程 SHA-256（`hexStringIdentifier`），与主线程 40 层 Metal 权重加载（`~8.5 s`）100% 并行即可隐藏绝大部分开销。
   - 实测 4 路并发在冷编译时触发 `ANECompilerService` 争用与 `+3.25 GB` 内存尖峰（`+2.4 GB` swap），热加载也会与 Metal 抢占 SSD I/O；**2 路并发在冷、热启动下均实现 `0.00 MB` 新增 swap**，且热启动反而更快（`Int8` `8.57 s`，`FP16` `10.27 s`）。
3. **首条请求 `run 1` 与稳态 `run 2` 的耗时构成**：
   - 启动期主动 Page-In 已将首次 GPU 驻留绑定卡顿（原 `embed_ms = 3,333–4,999 ms`）彻底压缩至 **`3.7–3.8 ms`**（含冷编译后首条请求）。
   - `run 1`（`~4.6 s`）与 `run 2`（`~3.4 s`）之间剩余的 `~1.2 s` 差值经分段剖析 100% 来自 `TENSA_PLE_DISK=1` 下 Layer-1 Disk PLE 首次 NVMe 随机 `pread`（`ple_ms: 1,261 ms → 32.8 ms`）；纯 GPU+ANE 计算在首条请求即已达到 `3.33 s` 满速。

---

## 4. 代码整理、兼容性重构与启动简化

在性能达标后，对分支全部代码与配置面进行了生产级收口清理：

### 4.1 代码体量瘦身与模块化

- **清理 ~24,000 行历史实验与废弃 Core ML 代码**：
  - 删除 `crates/ane` 下 6 个旧 Core ML 文件（`projection.m/rs`、`mlprogram.rs`、`shared.rs`、`static_top8.rs`、`uma.rs`）及 `mil.rs` 中全部未使用的 protobuf / `MilPackage` 生成逻辑，不再链接 `CoreML.framework`。
  - 移除 `crates/metal` 中仅供旧 `uma.rs` 使用的 `completion-token` feature 与 `block2` 外部依赖（仅保留零拷贝 `from_raw_shared` / `contents_ptr` / `wrap_raw_shared_buffer`）。
  - 删除 `models/qwen4/crates/backend` 中废弃的 `ane_layout.metal` 与诊断用 `qsa_indexer_topk_pd_reference` kernel。
  - 删除 `models/qwen4/crates/engine` 下废弃的 1 层 Core ML 模块 `engine/ane.rs`、离线探针 `engine/probe.rs` 及 17 个过程性实验示例文件，收敛为单一简洁的基准示例 [`ane_hetero_bench.rs`](../../models/qwen4/crates/engine/examples/ane_hetero_bench.rs) 与单一 `Makefile` 目标 `bench-ane-hetero`。
- **模块化拆分**：将原 3,103 行单文件 `ane_hetero.rs` 拆分为 5 个职责清晰、均 `<= 1,013` 行的子模块：
  - [`ane_hetero/mod.rs`](../../models/qwen4/crates/engine/src/engine/ane_hetero/mod.rs)：策略决策、兼容性检测、并行加载与启动 Page-In
  - [`ane_hetero/kernels.rs`](../../models/qwen4/crates/engine/src/engine/ane_hetero/kernels.rs)：零拷贝布局转换 / 融合 join+inject / Page-In Metal Shader 与 `Moe1024Scratch`
  - [`ane_hetero/mil_graphs.rs`](../../models/qwen4/crates/engine/src/engine/ane_hetero/mil_graphs.rs)：纯 Rust MIL 1.3 `attn_pre` / `mlp_pre` 图构建与精确 RMSNorm
  - [`ane_hetero/gpu_ops.rs`](../../models/qwen4/crates/engine/src/engine/ane_hetero/gpu_ops.rs)：Layer-1 PLE、GDN/QSA 序列混合器核心、4-bit Routed MoE 编码器
  - [`ane_hetero/pipeline.rs`](../../models/qwen4/crates/engine/src/engine/ane_hetero/pipeline.rs)：3-slot 零气泡跨层 Ping-Pong 与异步 Disk PLE 调度
- **全路径集成**：同时接入 `Qwen4Model::prefill_only`、`generate_streaming_with_cache` 与服务侧协作调度会话 [`StreamSession::step`](../../models/qwen4/crates/engine/src/engine/session.rs)（保留多请求协作让渡与精确前缀缓存 checkpoint 边界）。

### 4.2 编译期与运行期兼容方式

- **编译期零 Feature 门槛**：
  - 彻底移除 `ane-prefill`、`ane-uma`、`coreml`、`uma` 等碎片化 Cargo feature。
  - `tensa-ane` 参照仓库 `tensa-voxcpm-au-timepitch` 规范，在 macOS 下随 `tensa-qwen4` / `tensa-server-builtins` / `tensa-cli` 默认内置编译（仅链接 `Foundation`、`IOSurface`、`Metal`、`objc` 四个系统公开框架，`AppleNeuralEngine.framework` 运行期懒加载 `dlopen`）；在 Linux / Windows / `--features cuda` 构建下自动零依赖跳过。
  - `cargo build --release -p tensa-cli`、`make build-cli` 与 GitHub Release `macos-arm64` 产物开箱自带 ANE 零拷贝加速，无需任何额外 `--features` 参数。
- **运行期自动兼容决策（`AnePrefillPolicy::Auto` 默认生效）**：
  - `Qwen4Model::from_dir_on` 启动时自动完成 5 项兼容性判定，无需手工指定芯片型号或环境变量：
    1. **平台与后端**：仅在 macOS + Metal（非 CUDA）下检测；其余平台零开销直走原生 GPU。
    2. **模型几何**：校验 40 层 Qwen4-35B-A3B 布局（`D=2048, HC=4, LOW=256, H=512, top_k=8, layers=40`）；其余模型或测试用小模型自动跳过。
    3. **运行时探测**：通过 `DirectClient::is_available()` 毫秒级探测 ANE 私有类可用性；Intel Mac 或不兼容系统版本静默回退 Native Metal，绝不崩溃。
    4. **芯片代际与统一内存自适配**（`auto` 模式下）：
       - **M5+（具备 Metal 4 NAX 矩阵单元）**：默认保持 Native Metal 4 NAX（用户仍可通过 `--ane-prefill fp16|int8` 显式强制启用）；
       - **M1–M4 且 GPU 推荐工作集 `>= 36 GiB`**（如 48–64 GB+ 机型）：自动选用 **100% 无损 `FP16`**；
       - **M1–M4 且 GPU 推荐工作集 `24..36 GiB`**（如 32–36 GB 机型）：自动选用 **`Int8`**（节省 `1.8 GB` ANE 权重占用）；
       - **工作集 `< 24 GiB`**（如 16–24 GB 机型）或启用了 LoRA / Expert Cache：自动跳过 ANE，优先保障 Metal 内存余量。
    5. **故障安全回退**：任何编译、加载或层维度校验异常均仅记录一条 `WARN` 日志并无缝回退至 100% Native Metal。

---

## 5. 统一启动方式与配置参考

### 5.1 极简启动（推荐默认）

```bash
# 1. 构建统一 CLI（macOS 开箱自带 ANE，无需任何 --features）
make build-cli

# 2. 一键启动服务（M1–M4 48–64GB+ 自动启用无损 FP16 ANE + 并行加载 + 启动 Page-In）
tensa serve --ple-disk

# 可选：显式切换 ANE 模式（auto | fp16 | int8 | off）
tensa serve --ple-disk --ane-prefill int8   # 更快热启动（8.57 s）与 ~1,209 tok/s
tensa serve --ple-disk --ane-prefill off    # 100% 纯 GPU（Metal / CUDA）
```

### 5.2 全配置入口对照

| 配置入口 | 字段 / 参数 | 可选值与默认值 |
|---|---|---|
| **CLI (`tensa serve`)** | `--ane-prefill <POLICY>` | `auto`（默认）\| `fp16` \| `int8` \| `off` |
| **环境变量** | `TENSA_ANE_PREFILL` | `auto`（默认）\| `fp16` \| `int8` \| `off`（显式 CLI/YAML 优先） |
| **YAML 配置 (`ServerConfig`)** | `anePrefill` | `"auto"`（默认）\| `"fp16"` \| `"int8"` \| `"off"` \| `true`/`false` |
| **Rust API (`ModelLoadOptions`)** | `ane_prefill` / `startup_page_in` | `AnePrefillPolicy::Auto` / `true` |
| **Server Adapter (`host::Qwen4`)** | `.ane_prefill(AnePrefill::...)` | `Auto` \| `Fp16` \| `Int8` \| `Off` |

### 5.3 可选高阶调优环境变量（一般无需配置）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `TENSA_STARTUP_PAGE_IN` | `1`（开启） | 设为 `0` 关闭启动期 GPU/ANE 主动 Page-In |
| `TENSA_ANE_PREFILL_CHUNK` | `1024` | 设为 `512` 启用短文本 `1,536` tok ANE 加速（默认 `1024` 优化 `>= 3K` 长上下文吞吐） |
| `TENSA_ANE_CACHE` | `~/.cache/tensa/optimized/ane-hetero-v1` | 自定义编译后 8 个 ANE 句柄的磁盘缓存路径 |
| `TENSA_ANE_PROFILE` | `0` | 设为 `1` 输出每个预填充窗口的精细分阶段耗时日志 |

### 5.4 一键基准与验收命令

```bash
# 运行 40 层全链路吞吐与精度基准（默认 auto 模式；可用 ANE_BENCH_FLAGS 传参）
TENSA_PLE_DISK=1 make bench-ane-hetero ANE_BENCH_FLAGS="--lengths 4096 --runs 2"

# 分别验证 Native Metal 基线、默认 auto (FP16) 与 Int8 的精度对齐
TENSA_PLE_DISK=1 make bench-ane-hetero ANE_BENCH_FLAGS="--ane off  --lengths 4096 --runs 2 --dump-dir /tmp/qwen4_ref"
TENSA_PLE_DISK=1 make bench-ane-hetero ANE_BENCH_FLAGS="--ane auto --lengths 4096 --runs 2 --compare-dir /tmp/qwen4_ref"
TENSA_PLE_DISK=1 make bench-ane-hetero ANE_BENCH_FLAGS="--ane int8 --lengths 4096 --runs 2 --compare-dir /tmp/qwen4_ref"
```

---

## 6. 适用边界与已知行为

- **短文本回退**：默认 `S=1024` 模式下，单次预填充满块不足 `3,072` tokens（例如 `1,536` tok）会自动无缝走升级后的 Native Metal 路径（含 `simdgroup_half8x8` + `grid.y` M-tile 加速，实测 `673.1 tok/s`）。
- **高级特性自动回退**：当运行时挂载了动态 LoRA（`lora_adapter`）、开启了 Expert Slab Cache、使用多模态非零 `rope_delta` 或激活了 `> 32K` NVMe 冷页溢出（`PagedQ4Nvme` cold store）时，`HeteroAne::can_run` 自动将该窗口交回 Native Metal 执行，确保 100% 功能正确性。
- **M5+ Apple Silicon**：由于 M5+ 内置 Metal 4 NAX 矩阵单元，GPU 稠密矩阵吞吐已远高于前代，`auto` 模式默认保持纯 Metal 4 NAX；如需在 M5+ 做对比测试可通过 `--ane-prefill fp16` 或 `int8` 显式指定。
- **冷启动首轮 Disk PLE**：启用 `--ple-disk` 时，进程重启后第 1 条请求的 Layer-1 Disk PLE 需从 NVMe 读入对应 n-gram 行（约 `~1.2 s`）；从第 2 条请求起 OS 页缓存命中后即降至 `~33 ms`。
