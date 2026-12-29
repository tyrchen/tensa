# Qwen4-35B-A3B-oQ4e-mtp on M2 Max ANE Prefill 实验与 Option B 阶段报告

- **日期**：2026-12-25（2026-12-28 rebase 至 `master` `v0.17.0`、全链路纯 Rust 化；2026-12-29 完成全 40 层 `k1-i8d` 实测、**Direct `IOSurface` 零拷贝 Metal GPU + ANE 异构并发 Prefill** 原型突破，并正式集成进 **`tensa-qwen4` 生产引擎完成全 40 层端到端精度与吞吐实测**）
- **分支**：`perf/ane-prefill`（已 rebase 至 `master` / `origin/master` `fe6f567`）
- **硬件 / 系统**：MacBook Pro（`Mac14,5`），Apple M2 Max（38 核 GPU / 16 核 ANE），64 GB 统一内存（`68,719,476,736` B），macOS 27.3（`26C62`）
- **目标模型**：`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`（snapshot `b2ba2a33a33b9885ec2795ad418bcf54735499d1`；40 层 = 30 GDN + 10 QSA，每层 256 路由专家 Top-8，`L1` 含 PLE，MTP 层含 `mtp_cache` 但无路由 MoE）
- **当前状态**：
  1. **纯 ANE 路线（方案 1 v2）全 40 层真机实测定论**：`k1-i8d`（0% 无损原生 4-bit MoE + `Int8Ch` v2 融合 Dense，`W=128`，`19.33 GB` raw，`132` handle）已在 64 GB M2 Max 上实现 **0 MB 新增 swap 完整跑通**（冷编译 `47m`，热缓存加载 `16s`），实测全 40 层吞吐为 **`184.6 tok/s @ 4K` / `258.5 tok/s @ 8K` / `323.9 tok/s @ 16K`**（`mis=0`）。相比 4 层推算（`443–469 tok/s`），全 40 层 Dense 线性扩展良好（仅 `1.10×`），但 **120 个 MoE 句柄（`10,240` 个稀疏专家）击穿 48 MB SLC 与 ANE IOMMU/TLB**，单次专家调用从 `0.71 ms` 恶化至 `1.56–3.16 ms`，**证明纯 ANE 跑 256 路由 MoE 无法超越 38 核 Metal GPU（`565 tok/s`）**。
  2. **Direct `IOSurface` 零拷贝异构并发路线（正式合入 `tensa-qwen4` 生产引擎，`TENSA_ANE_HETERO=fp16|int8`，默认 `S=1024`，可选 `TENSA_ANE_HETERO_S=512`）**：在 `c4b281e` 基线（`731–737 tok/s`）基础上完成三轮性能冲刺与启动期并行化/Page-In——Metal 3 硬件 `simdgroup_half8x8` + `grid.y` M-tile 热点专家并行、3 槽全重叠零同步流水线（`core_sync_ms: 1,042 → 0.0 ms`）、Layer-1 Disk PLE CPU 后台线程预取（`1,483 → 33 ms`）、融合 `f16_t_join_top8_hc_inject`、移除 `attn_pre` 冗余 `h_in` 透传（`-40%` ANE 输出带宽）、原生 `S=1024` ANE + `S_moe=1024` 1:1 匹配超批（`-50%` ANE 权重读取与调度次数，单窗口覆盖至 `8,192` tok），以及 **Metal 40 层权重与 2 路并行 ANE 句柄加载完全重叠 + `MTLResidencySet` 纳入异构缓冲 + 启动期全 40 层 GPU/8 句柄 ANE 主动 Page-In**。全 40 层仍仅常驻 **`8` 个 ANE 句柄**、保持 **100% 精确 `conv1x1(1/128)` 尺度不变 RMSNorm** 与 **`0.00 MB` 新增 swap**，真实全 40 层 `Qwen4Model::prefill_only` 端到端实测：
     - **热启动与内存**（`TENSA_PLE_DISK=1`, `0.00 MB` 新增 swap）：`Int8` 热启动 **`8.57 s`**（与纯 Metal `8.0–8.8 s` 齐平，较串行 `13.97 s` 降 `-38.7%`）、`FP16` 热启动 **`10.27 s`**（较 `18.71 s` 降 `-45.1%`）；主进程峰值物理内存 `21.35 GiB`（仅比纯 Metal `20.84 GiB` 多 `+454 MiB`）；首轮 `embed_ms` 从 `3.3–5.0 s` 压至 **`3.7 ms`**，首条 `4K` 请求即达 **`883–892 tok/s`**（扣除冷 Disk PLE NVMe `pread` 后的纯计算已达满速）；
     - **`4,096` tok**（`S=1024` 默认稳态）：原生 Metal `498.4 → 578–635`，异构 **`FP16` 达 `1,199.5 tok/s`（`2.41×` vs 原始 Metal，100% 无损 ANE 权重，`next8=8/8`）**、异构 **`Int8` 达 `1,208.7 tok/s`（`2.42×` vs 原始 Metal，`next8=8/8`，`core_sync_ms=0.0 ms`）**；
     - **`8,192` tok**（`S=1024` 单窗口 8 单元）：原生 Metal `472.5 → 536.9`，异构 **`FP16` 达 `976.5 tok/s`（`2.07×`, `cos=0.9984`, Run1 `7/8`）**、异构 **`Int8` 达 `1,012.5 tok/s`（`2.14×`, `cos=0.9973`）**；
     - **`1,536` tok**（`TENSA_ANE_HETERO_S=512` 短文本模式）：原生 Metal `513.8 → 673.1`（`+31.0%`），异构 `FP16`/`Int8` 达 **`870–958 tok/s`**（`S=1024` 默认下安全回退升级后 Native Metal `673.1 tok/s`）。

> [!IMPORTANT]
> 本报告严格区分**实测数据**与**推算值**：`2.9` 节为 `tensa-qwen4` 完整 40 层生产引擎（含 Embedding、Layer-1 PLE、30 GDN + 10 QSA、MTP 与后续 8 步贪婪解码）的端到端真机实测结果；未验证项在文末明确列出。

---

## 1. 核心结论

1. **Core ML 动态编译路线不适合真实 LLM 推理**：按 prompt 动态路由重编 `MLModel` 产生大量 `.mlmodelc` 与系统 E5RT 编译缓存（仅 `~/Library/Caches/runner` 与 `~/Library/Caches/ane_prefill_rs` 就占用了 **87 GB**），且单层编译耗时 `18–24 s`；保留全 40 层 `int8-ch` Core ML 模型时在 `L19` 触发了 `16.9 GB` swap。
2. **Option B（`_ANEInMemoryModel` 多过程常驻 + 零重编译）在架构上完全可行**：
   - 单个 handle 最多支持 **86 个过程**（`128` 编译失败），单进程并发常驻上限为 **144 个 handle**（第 `#145` 个加载失败）。
   - 全 40 层 `Q4/g64` 路由专家（`10,240` 个）仅需 `40 × 3 = 120` 个 handle（`86/86/84`），叠加 `misc_11`、`hc_attn`、`hc_router`、`shared`、`gdn×3`、`qsa`、`lm_head×2` 共 **`130` 个 handle（`< 144` 上限，余 14 个）**。
   - 通过持久化硬链接缓存（`model.mil` / `net.plist` / `data` / `weights/w.bin`），重启跳过 `compileWithQoS:` 直接 `loadWithQoS:`，1 层（8 个 handle）冷加载仅 **`0.3s`**（总启动 `0.9s`）。
3. **找到 ANE 算力拉低的核心根因并取得最高 `4.04×` 加速（`T3_hpin_ownCli`）**：
   - M2 Max 上多线程混打同一个 `_ANEInMemoryModel` handle 会引发严重锁竞争/抖动，比绑定模式慢 **`2.8–4.3×`**。
   - 将 **每个 handle 固定绑定到 1 个专用线程 + 1 个独立 `_ANEClient`**，配合 `mapIOSurfacesWithRequest:cacheInference:YES` + `doEvaluateDirectWithModel:`，3 handle 并行流水可将 `k1_S64_b1`（0% 无损原生 `Q4/g64`）从 `83.70 ms/L (0.71 TF/s)` 压至 **`20.72 ms/L (2.86 TF/s, 141 µs/exp, 4.04×↑)`**；长上下文 `i8_16x16_b1`（`S=256`）可达 **`34.08 ms/L (6.95 TF/s)`**。
4. **M2 Max（38 核 GPU）短上下文（`S=512`）下的现实定位**：
   - 原生 Metal 38 核 GPU 全 40L 实测：`zh` `1.0086s (508 tok/s)`，`en` `0.9909s (517 tok/s)`。
   - 旧 Python Core ML `exact-k1` 全链路：`2.3536s (217.5 tok/s, 16/16 parity)`。
   - Option B（0% 无损原生 `Q4/g64`）仅 1 层 `L00` 实测单层计算 `52.0 ms`（`105` 激活专家 / `133` 次调用）；在 `S=512` 下由于桶长填充浪费（约 `2.3×`），预计全 40L 约 **`2.2–2.6s`（`~195–230 tok/s`）**——**短上下文仍慢于 38 核 Metal**，主要价值在于**零重编译常驻**与**长上下文（`S=4096`）**探索空间。

---

## 2. 阶段实验数据汇总

### 2.1 基线与纯 Rust Core ML 框架（`prefill_rs.rs`）

- **参考基线（历史实测）**：
  - Native Metal 38-core（`ane_pd metal-tokens`, `S=512`）：`zh` `1.0086s (508 tok/s)` / `en` `0.9909s (517 tok/s)`
  - Python Core ML `exact-k1`（`S=512`）：`2.3536s (217.5 tok/s)`，`16/16` parity
- **纯 Rust Core ML `int8-ch` 1 层冒烟（`zh`, `S=512`）**：
  - `ANE=4625/4625 (100.00%)`，`local_fp32_mismatch=0/512`
  - `L00 p50=55.37ms`（`moe_group+shared=13.25ms`, `gdn_fused=13.87ms`, `ple_mix=0.31ms`, `ple_mod=0.29ms`, `ple_proj=2.79ms`, `ple_gate=9.36ms`）
  - `weight_rel_l2`：`moe=0.0102`, `gdn=0.0200`, `shared=0.0265`（已修复 `L00 gdn` 上的 FP16 次正规数 FTZ 问题）
- **纯 Rust Core ML `int8-ch` 部分 40L（`L00..L06`, 切换 Option B 时停止）**：
  - `L00(G)=38.37ms (+ple 13.06)`, `L01(G)=36.89ms`, `L02(G)=37.13ms`, `L03(Q)=27.49ms`, `L04(G)=36.82ms`, `L05(G)=38.54ms`, `L06(G)=37.80ms`，全部 `mis=0`；每层编译耗时约 `18–24 s`
- **真实权重缩放结构探测（`ane_prefill_rs probe-scales`, L1）**：
  - `L1_e0_gate_Q4g64`：`scale_ratio(avg=2.11, max=5.08)`，**`512/512` 行 `<= 8×`**；rank-1/rank-2 SVD 失败（`w_rel=1.9704 / 1.9214`）；`i8_exact_b`（含精确 `b_eff`）`w_rel=0.00828`
  - `L1_e0_down_Q4g64`：`scale_ratio(avg=1.52, max=3.30)`，rank-1/rank-2 `w_rel=1.7695 / 1.6267`，`i8_exact_b=0.00662`
  - `L1_gdn_qkv_Q8g64`：`scale_ratio(avg=3.03, max=33.41)`，`i8_exact_b=0.02423`
  - `L1_gdn_out_Q8g64`：`scale_ratio(avg=4.39, max=36.38)`，`i8_exact_b=0.02636`

### 2.2 Direct `_ANEInMemoryModel` 并发与布局优化（`ane_opt_probe.m` v3–v5）

测试口径：3 × `n=86` handles（对应 40L 共 `120 < 144`），每层 `147` 个激活专家，**带精确分组偏置 `bias=1`**，全部 `ok=882/882, fail=0`，3 个 handle 独立 checksum 一致（`task-1053`）：

| 方案（权重精度 / 桶长） | 编译(3h) / 加载 | `raw`/h (`vm` 增量/3h) | `T1_serial` | `T3_interleave` | **`T3_hpin_evalQoS`** | **`T3_hpin_direct` / `ownCli`** | 推算 40L 纯 MoE |
|---|---|---|---|---|---|---|---|
| **`k1_S64_b1`**（0% 无损 `Q4/g64`, `S=64`） | `50.5s / 159ms` | `146 MB` (`+0.19 GB`) | `83.70 ms/L` (`0.71 TF/s`) | `78.42 ms/L` (`0.75 TF/s`) | `26.55 ms/L` (`2.23 TF/s`) | **`21.18 / 20.72 ms/L`**（`141 µs/exp`, **`2.86 TF/s`, `4.04×↑`**） | `~829 ms` |
| **`k1_S256_b1`**（0% 无损 `Q4/g64`, `S=256`） | `75.2s / 180ms` | `146 MB` (`+0.54 GB`) | `158.02 ms/L` (`1.50 TF/s`) | `96.55 ms/L` (`2.45 TF/s`) | **`65.13 ms/L` (`3.64 TF/s`)** | `65.17 / 65.83 ms/L` (`443 µs/exp`, `2.43×↑`) | `~2,605 ms`（`S=4096` 约 `~2.27s`） |
| **`i8_16x16_b1`**（`i8_exact_b`, `w_rel=0.66–0.83%`, `S=256`） | `15.5s / 123ms` | `267 MB` (`+0.69 GB`) | `135.48 ms/L` (`1.75 TF/s`) | `126.17 ms/L` (`1.88 TF/s`) | **`34.08 ms/L` (`6.95 TF/s`)** | `35.27 / 35.48 ms/L` (`232–241 µs/exp`, `3.98×↑`) | `~1,363 ms`（`S=4096` 约 `~1.19s`） |

无偏置对照（`task-1046`）：`i8_16x16_b0` 在 `T3_hpin_evalQoS` 下为 `29.90 ms/L (7.92 TF/s)`，但在 `T3_interleave` 下恶化至 `127.40 ms/L`（**慢 `4.26×`**）；因此精确 `b_eff` 分组偏置本身仅增加约 `+14%` 开销。

### 2.3 Option B 纯 Rust 1 层端到端冒烟（`option_b_rs.rs`, `task-1176` / `task-1196`）

配置：`S=512`, `layers=1`, `langs=["zh"]`, `0%` 无损原生 `Q4/g64` `k1_split_1d` + FP16 dense，`8` 个 handle（`misc_11`、`hc_attn_1`、`hc_router_1`、`shared_1`、`gdn_c0_n1`、`moe_L00×3`）：

- **首次编译 / 加载（`task-1176`）**：
  - `misc_11`（11 个过程：`embed/inject/ple_mix/ple_mod/ple_proj/ple_gate/final_mixer/greedy/mtp_fc/mtp_mixer/mtp_kvi_cache`）：`c=2.6s, l=27ms`
  - `hc_attn_1`：`c=0.2s, l=3ms`；`hc_router_1`：`c=0.8s, l=3ms`；`shared_1`：`c=0.1s, l=7ms`；`gdn_c0_n1`：`c=3.2s, l=4ms`
  - `moe_L00`（3 handle）：`c=51.7s, l=329ms`（`wall=53.3s`）
- **热缓存重启（`task-1196`, `cached=8/8`）**：
  - `compile=0.0s, load=0.3s, startup=0.9s`（`misc_11=10–31ms`, `hc_attn/hc_router/shared/gdn=3–4ms`, `moe_L00=264–266ms`）
- **正确性**：`mis=0/512`，PLE 精确整数 oracle 通过。
- **推理耗时（`run 3/3`, `105` 激活专家 / `133` 次 MoE 调用；`check_routes_and_plan` 仅在 `run 1` 运行）**：
  - `SHARED_PARALLEL=1`：`wall=106.22ms`（`emb=0.6`, `hc=3.4`, `mix=15.7`, `rtr=3.7`, **`moe_wall=29.2`** [`ane_sum=58.1`, `1.99×` 重叠], `inj=1.4`, `ple=48.5` [含磁盘 `gather_ple_rows`]）→ **`L00` 单层 `52.0 ms`**。
  - `SHARED_PARALLEL=0`：`wall=108.12ms`（`moe_wall=30.8`, `ane_sum=58.7`），并行 `shared_expert` 省 `1.6 ms/L`。
  - 说明：`run 1` 含 CPU FP32 路由调试校验 `check_routes_and_plan`，耗时增加约 `~312 ms/L`（全 40L 约 `12.5s`）。

### 2.4 2026-12-28 Rebase 至 `v0.17.0` 后的全链路纯 Rust 实测（零 Python）

移除全部 Python / 独立 `.m` 脚本并适配至 `tensa-qwen4` / `tensa-qwen4-backend` / Metal 4 `CommandBatch` / RFC-159 `SafetensorsRepo::read_slice_at` 后，在 M2 Max（`macOS 27.3`）上实测通过：

- **纯 Rust `opt-probe`（`make bench-ane-opt-probe`）**：
  - `uint4` + `slice_by_index` + `reduce_mean` + `floor` + `maximum`（`n=86` 零填充过程）：冷编译 `2184.3 ms`、加载 `84.4 ms`；单对共享 `DirectSurface` `map_ok=86/86, eval_ok=86/86`，数值精确匹配 `y[0..4]=(32.0, 64.0, 96.0, 128.0)`；缓存重载 `cached=true, compile=0.0 ms, load=66.3 ms`。
- **纯 Rust 真 DRAM-cold `direct-probe`（`make bench-ane-direct-probe ANE_DIRECT_PROBE_FLAGS="--quick"`）**：
  - 每个 `(handle, expert, group)` 使用独立非重复 PRNG 权重以防 BLAKE3 去重造成缓存热失真（`k1` `130.6 MB/h`，`i8` `258.0 MB/h`）：
  - `k1_S64_b1`（`3 × n=86`, `S=64`, `147 calls`）：`T1_serial 101.81 ms/L (0.58 TF/s)` → `T3_hpin_evalQoS 31.52 ms/L (1.88 TF/s, 3.23×)` → **`T3_hpin_ownCli 24.04 ms/L (163.5 µs/exp, 2.46 TF/s, 4.23×↑)`**。
  - `i8_S256_b0`（`3 × n=86`, `S=256`, `147 calls`）：`T1_serial 76.45 ms/L (3.10 TF/s)` → `T3_hpin_evalQoS 31.24 ms/L (7.58 TF/s, 2.45×)` → **`T3_hpin_ownCli 24.39 ms/L (165.9 µs/exp, 9.71 TF/s, 3.13×↑)`**。
- **真实权重 UMA 与投影校验**：
  - `make check-ane-uma`（`compare_shared_branch`, `TENSA_ANE_UMA=require`）：`uma_direct=2/3, busy_copy=1, reused_after_completion=true`，相对 L2 误差 **`0.001973`**（`0.197%`），通过。
  - `make ane-probe`：`preferred=ANE, max_abs_error=0.000229, mean_ms=1.553`；`make ane-probe-scales` 与 §2.1 一致。
- **纯 Rust Option B 1 层冒烟（`--max-layers 1`, 真实 `Qwen4-35B-A3B-oQ4e-mtp` 权重，`ANE_TOKENS_SOURCE=synthetic` 显式合成 token 冒烟，本地无 `tokenizer.json`）**：
  - **`--no-cache`**：`handles=8, cached=0/8, compile=55.5s, load=0.3s`，`mis=0`，PLE 精确整数 oracle 通过；`run 2/2` `wall=117.06 ms`（`221` 激活专家 / `232` 次调用，`moe_wall=48.8 ms` [`ane_sum=117.7 ms`, `2.41×` 重叠]）；验证磁盘缓存目录零残留。
  - **热缓存重载（`--runs 3`）**：`handles=8, cached=8/8, compile=0.0s, load=0.3s, startup=1.3s`，`run 3/3` `wall=109.93 ms`（`moe_wall=42.6 ms` [`ane_sum=97.6 ms`, `2.29×` 重叠]），`mis=0`。
  - 注：合成均匀 token 激活 `221` 专家（`232` 调用），显著高于真实 `zh` 语料（`105` 专家 / `133` 调用），仅用于端到端正确性与 `--no-cache`/缓存重载验证，不替代真实语料吞吐基准。

### 2.5 2026-12-28 方案 1 纯 Rust ANE 端到端优化与 4L/40L 实测结论

针对“为何实际仅发挥 `2.8–3.4 TFLOP/s` 而非 `15 TFLOP/s`（预期 `1,000–1,200 tok/s`）”，在**方案 1（纯 ANE 端到端、无 ANE↔Metal 拷贝）**约束下，完成了核心算子与常驻引擎的全面优化，并通过真实 L0/L2/L3 权重 A/B 微基准（`opt-bench`）、4 层（`3 GDN + 1 QSA + L1 PLE`）及全 40 层（`132` handle）实测验证：

#### A. 关键算子 A/B 实测（`make bench-ane-opt-bench`，真实 L0/L2/L3 权重，`S=512`）

| 模块 | 基线（FP16 / 原实现） | 方案 1 优化实现 | M2 Max 实测提速与精度 |
|---|---|---|---|
| **GDN 因果深度卷积** | 3-concat 手动拼接 `conv1d`（`2.72 ms/L`） | `MilBuilder::conv1d_w` 分组深度卷积（`32 × groups=256`, `pad_type="custom"`） | **`0.28–0.35 ms/L`（`8–9×↑`）**，`out_rel=0.0081` |
| **GDN 激活函数** | 10-op `stable_silu` + 14-op `stable_sigmoid`（`2.43 ms/L`） | `fast_safe_silu = 2.0 * ((0.5 * x) * sigmoid(x))` + 原生 `sigmoid(z)` | **省 `~1.8 ms/L`**，`out_rel=0.005–0.006`（避开 ANE `x*sigmoid(x)` 融合 bug `1.138`） |
| **单层 GDN 总耗时** | `gdn_base_f16_c32`：`15.07 ms/L`（30L `452 ms`） | `gdn_fast_f16_c32_dw` / `gdn_fast_i8_c32_dw`（精确递归 `inv_unit_lower` + DW conv + `fast_safe_silu`） | FP16 **`11.47 ms/L`（`1.31×`, `out_rel=0.00850`, `st_rel=0.00396`）**；Int8Ch **`10.49 ms/L`（`1.44×`, `out_rel=0.04967`）**；跨 chunk 有状态 `gdn_stateful_i8_c64` **`10.53 ms/L`（`1.43×`）** |
| **3 合 1 融合 Dense 层** | 3 次独立调用 `hc_attn + GDN/QSA + hc_rtr`（GDN `660 ms`/30L，QSA `127 ms`/10L） | `build_fused_gdn_layer_text` / `build_fused_qsa_layer_text`（保留精确 ANE recentered Top-8） | GDN FP16 **`17.81 ms`（`534 ms`/30L, `1.23×`）** / Int8Ch **`16.29 ms`（`489 ms`/30L, `1.35×`）**；QSA FP16 **`11.91 ms`（`1.06×`）** / Int8Ch **`10.45 ms`（`1.21×`）**，**全部 `mis=0/512`** |
| **Shared Expert** | `shared_f16`：`0.67 ms/L`（`0%` 误差，且被 MoE 并行掩盖） | 对比 `shared_i8`：`0.89 ms/L`（更慢且 `out_rel=0.08860`） | **保留 100% 无损 FP16** |
| **LM Head（248K 词表 / 16 块）** | `S_lm=512` FP16：`56.8 ms` | 最小有效宽 `S_lm=32`（一次算完 `<=32` 个 batch/chunk 末位 token） | FP16 **`26.4 ms`（`2.15×`, `last_rel=0.00247`）**；Int8Ch **`11.5 ms`（`4.95×`, `last_rel=0.00958`）** |
| **MoE 单专家（L0 e0, `W=256`, 单线程）** | `k1-exact`：`0.870 ms`（`1.85 TF/s`, 编译 `357 ms`） | `i8-exact-b` / `i8-ch`（编译快 `4–5×`：`68–86 ms`） | `i8-exact-b` **`0.534 ms`（`3.02 TF/s`, `1.63×`, `out_rel=0.01500`）**；`i8-ch` **`0.585 ms`（`2.75 TF/s`, `1.49×`, `out_rel=0.01755`）** |
| **零拷贝 `IOSurface` + 3 阶段 MoE 流水线** | 串行 Gather → `copy_from` → Eval → `copy_to` → Scatter（4L `i8-ch` `moe_wall=738.5 ms`） | `DirectSurface::with_write_f16/with_read_f16` + 3 线程流水（`Gather -> Eval -> Scatter`）+ L2 256 KB `f16_to_f32_lut` + `thread::scope` 并行归约（`red=6.2 ms`） | 4L `i8-ch` `moe_wall` **`738.5 → 353.3 ms`（`2.09×↑`）**，`i8-exact-b` **`806.6 → 390.1 ms`（`2.07×↑`）**；零额外 handle 开销，真 DRAM-cold MoE 填充墙钟 **`5.17–5.47 TF/s`** / 纯 ANE **`6.81–7.19 TF/s`**（扣除 `2.22×` 桶填充后有效算力 **`2.63 TF/s`**） |

#### B. Option B 端到端实测对比（`--no-cache`，`ANE_TOKENS_SOURCE=synthetic` 合成 token，`run 3/3` 热态）

| 配置（`4L = 3 GDN + 1 QSA + L1 PLE`） | Tokens / `W` | `raw/4L`（`40L` 估算/实测） | 4L Dense (ms) | 4L `moe_wall` (ms) | 40L 内存内推算（ms / `tok/s`） | 64 GB M2 Max 全 40L 状态 | 精度（4L `chunk0 h_buf`, `mis`） |
|---|---|---|---|---|---|---|---|
| **基线 `k1-exact`**（`separate`, `base-gdn`, `W=64`, 串行） | `512` / `64` | `2.11 GB`（`~21 GB`） | `79.6` | `176.2`（`ane=383.4`） | `2,654 ms` / **`193 tok/s`** | 可常驻 64 GB（零换页） | `[ref]`, `mis=0` |
| **方案 1 `k1-exact`**（`fused`, `fast-gdn`, `W=256`, 3 阶段流水） | `4096`（`8×512`）/ `256` | `2.11 GB`（`~21 GB`） | **`510.2`**（单 tok `1.25×↑`） | **`560.0`**（`ane=1454.9`, 单 tok `2.52×↑`） | `11,022 ms` / **`372 tok/s`**（**`1.93×`**） | **推荐 64 GB 全 40L 配置（零换页）** | `0%` 无损 MoE + FP16 Dense，`mis=0` |
| **方案 1 `i8-exact-b`**（`fused`, `fast-gdn`, `W=256`, 3 阶段流水） | `4096`（`8×512`）/ `256` | `3.36 GB`（`~34 GB`） | **`469.1`**（单 tok `1.36×↑`） | **`390.1`**（`ane=919.2`, 单 tok `3.61×↑`） | `8,919 ms` / **`459 tok/s`**（**`2.38×`**） | 需 `>=96 GB` 统一内存 | `rel_l2=0.05240`, `max=0.1650`, `mis=0` |
| **方案 1 `i8-ch`**（`fused`, `fast-gdn`, `W=256`, 3 阶段流水） | `4096`（`8×512`）/ `256` | `3.27 GB`（实测 `32.46 GB`） | **`478.9`**（单 tok `1.33×↑`） | **`353.3`**（`ane=805.6`, `red=6.2`, 单 tok `3.99×↑`） | `8,643 ms` / **`474 tok/s`**（**`2.46×`**） | **全 40L `132h` 实测 `25.43s`（`161.1 tok/s`）：触发 64 GB SSD 换页** | `rel_l2=0.05209`, `max=0.1643`, **`mis=0/20,480`**, `tok=220` |

> [!NOTE]
> 全 40 层 `i8-ch`（`132` handle = `120` MoE + `6` fused GDN + `2` fused QSA + `2` LM + `1` shared + `1` misc，`< 144` 上限）已首次在 M2 Max 上**零报错完整跑通**（`compile=492.7s`, `load=8.8s`, `mis=0/20,480`, `act=7,142`, `calls=10,865`, device greedy `tok=220`）。但 `32.46 GB` 原始权重经 ANE 驱动编译映射后常驻占用达 `~42–48 GB`，超出 64 GB 机器约 `~41 GB` 可用内存而触发换页（单次 MoE `ane` 从内存内 `0.71 ms/call` 暴跌 `6×` 至 `4.26 ms/call`，PLE 从 `~298 ms` 恶化 `10×` 至 `2,956 ms`，LM 从 `~11.5 ms` 恶化 `15×` 至 `172 ms`）。

#### C. 为何纯 M2 Max ANE 无法达到 `1,000–1,200 tok/s`（物理天花板定量拆解）

按实测数据，纯 ANE 路线在 M2 Max 上存在三道客观硬件上限：
1. **Dense（GDN + HC）物理天花板（未算任何 MoE 已封顶 `~860 tok/s`）**：40 层融合 Dense（`30 GDN × 16.3 ms + 10 QSA × 10.45 ms`）处理 `4096` tokens 耗时 `4,691–5,102 ms`（单独就已封顶 `~803–873 tok/s`）。GDN 含 `16` 步串行块递推且 `HD=8192` 的 HC RMSNorm/混频受片上 SRAM 与内存带宽限制，单次调用即占满 ANE 执行队列（多线程并发 `T=1..4` 独立 handle 仅能重叠 `~10%`：`11.49 → 10.28 ms/call`），且 `N>1` 批量 GDN 状态张量会令 `ANECompilerService` 死循环挂死。
2. **MoE 常驻吞吐天花板**：3 阶段流水线已将真 DRAM-cold MoE 填充算力推至 `5.17–5.47 TFLOP/s` 墙钟 / `6.81–7.19 TFLOP/s` 纯 ANE（`S=4096` 有效非填充 `2.63 TF/s`；`S=8192` 有效非填充提升至 **`3.05 TF/s`**，详见 §2.6）。叠加 Dense 与 PLE/LM 后，纯 ANE 内存内推算吞吐在 `S=4096` 下为 `~474 tok/s`（v1）/ `~486 tok/s`（v2），在 `S=8192` 下进一步达到 **`~518.8 tok/s`（8-bit `i8-ch`, 需 `>=96 GB` RAM）** / **`~441.1 tok/s`（4-bit 无损 `k1-exact`, 64 GB 零换页）**；在专家激活更稀疏（少 `~20%` 调用）的真实自然语言语料上预计可达 `~475–500 tok/s`（4-bit）/ `~560–590 tok/s`（8-bit），但受 GDN+HC 与片外稀疏 MoE 带宽约束，仍与 `1,000–1,200 tok/s` 存在约 `2×` 物理鸿沟。
3. **64 GB 统一内存容量墙**：在 64 GB M2 Max 上，只有原生 4-bit `k1-exact`（`~21 GB` raw / `~25 GB` 常驻）可全 40 层零换页运行；8-bit 方案（`32.5–34 GB` raw）仅适合 `>=96 GB` / `128 GB` Apple Silicon 机型。

### 2.6 2026-12-28 方案 1 v2：Dense 深度优化、动态 `chunks` 与双路并行 Scatter（`opt-bench-v2` + Option B v2）

围绕“GDN 16 步串行递推优化”、“`HD=8192` HC RMSNorm/混频优化”与“按 Prompt Token 数动态分派 `chunks`”，在 M2 Max 上完成了全套逐项消融（`make bench-ane-opt-bench-v2`，真实 L0/L2/L3 权重）与 4 层端到端验证：

#### A. GDN-v2、HC-v2 与 U 型 SRAM 甜点曲线（`opt-bench-v2`，真实 L0/L2/L3 权重）

- **`HD=8192` HC 实测（L2, `S=512`）**：
  - `hc_attn_base`（基线）：`3.10 ms`（80× `248 ms`）；
  - `hc_v2_h4`（空间高维 `H=4` `[1, 2048, 4, 512]`）：数学精确（`res_rel=0.00000`），但触发 ANE 空间重排劣化 `4.5×` 至 **`14.15 ms`** → **淘汰**；`Int4Ch` 量化 `w_di/w_up` 误差达 **`18.2%`** → **淘汰**；
  - `hc_w4_i8_cmean`（`W=4*S` 拼接 + 精确 `2^-11` 卷积均值）：`2.73 ms`（`1.14×`）；
  - `hc_sp4_i8_cmean`（`Split4` + 精确 `2^-11` 卷积均值）：`2.47 ms`（`1.25×`）；
  - **`hc_sp4_z8m_f16_cm` / `hc_sp4_z8m_i8_cm`（零 `8 MB` 中间态：按 4 流拆开 `w_di`/`w_up` 永不物化 `8 MB` `norm/up/gated` 张量 + 精确 `2^-11` `conv1x1` 均值 + 吸收 `*0.25` + `fast_safe_silu`）**：
    - FP16：**`2.31 ms`（`1.34×↑`）**，`mix_rel=0.00129, res_rel=0.00000, inj_rel=0.00041`；
    - Int8Ch：**`1.97 ms`（`1.58×↑`）**，且精度反而更优（`mix_rel` 从 `0.01088` 降至 **`0.00904`**，`inj_rel` 从 `0.01137` 降至 **`0.00636`**）。
- **GDN-v2 消融（L0, `S=512`, `Int8Ch`）**：
  - `gdn_v1_i8_c32_dw`：`10.05 ms`（`out_rel=0.04919`）；
  - `i8_hk16_only`（`kk`/`qk` 先在 `HK=16` 头算再复制至 `HV=32`）：**`9.96 ms`**（零误差 `out_rel=0.04919`）；
  - `i8_log_g_only`（log 空间 `conv1x1` 前缀和）：`10.25 ms`（略慢且误差微升至 `0.05081` → **淘汰**）；
  - `i8_wy_lv1_nohoist`（精确递归 Block-WY 将 16 步折为 8 步）：**`10.07 ms`**（`out_rel=0.04967`）——**直接证实 `S=512` 下 GDN 真瓶颈不是 16 步递推深度，而是 32 MB 片上 SRAM 溢写**。
- **融合层 v2 与 U 型 SRAM 甜点曲线（L2 GDN & L3 QSA，全部 `mis=0/512`）**：
  - `S=512` 融合 GDN v2：`Int8Ch` **`14.03 ms`**（较 v1 `16.29 ms` 降 `2.26 ms/L`，`1.16×`），`FP16` **`15.59 ms`**（较 v1 `17.81 ms` 降 `2.22 ms/L`）；
  - `S=512` 融合 QSA v2：`Int8Ch` **`8.78 ms`**（较 v1 `10.45 ms` 降 `1.67 ms/L`，`1.19×`），`FP16` **`10.23 ms`**（较 v1 `11.91 ms` 降 `1.68 ms/L`）；
  - **有状态短序列 U 型曲线**（单次 / 折算 512 tok 等效耗时）：
    - `S=256`：`Int8Ch` GDN `6.65 ms`（eq512 `13.30 ms`）、**`FP16` GDN `7.38 ms`（eq512 `14.76 ms` — FP16 甜点）**、QSA `3.89 ms`；
    - **`S=128`**：**`Int8Ch` GDN `3.11 ms`（eq512 `12.44 ms`, 30L 仅 `373 ms` — Int8 SRAM 甜点，叠加 QSA 40L Dense 封顶首次突破 `1,111 tok/s`！）**、QSA **`1.62 ms`**（短 prompt 40L Dense 仅 `107 ms`，且可在 `144 - 132 = 12` 剩余 handle 中额外常驻 `8` 个短宽 Dense handle！）；
    - `S=64`：`Int8Ch` GDN `1.85 ms`（eq512 回升至 `14.81 ms`）、`FP16` `2.55 ms`（eq512 `20.36 ms`）——权重读取无法均摊，转入权重带宽受限。

#### B. Option B v2 端到端实测（4L `--no-cache`，动态 `--prompt-tokens` + `--stateful-gdn` + 双路无锁 Scatter）

| Option B v2 配置（`4L = 3 GDN + 1 QSA + L1 PLE`, `W=256`） | Tokens / `chunks` | 4L Dense `mix` (ms) | 4L `moe_wall` (ms) (`ane` / `sct`) | 40L 内存内推算（ms / `tok/s`） | 关键发现 |
|---|---|---|---|---|---|
| `i8-ch`, `gdn_subseq=128`（4×有状态微步） | `4096` / `8` | `463.6` | `362.5`（`809.8` / `729.8`） | `8,746 ms` / `468.3 tok/s` | 96 次 `IOSurface` 锁+跨步拷贝抵消微基准优势；与 `S=512` `rel_l2=0.00734, mis=0` |
| `i8-ch`, `gdn_subseq=512`（双路 Scatter） | `4096` / `8` | **`436.7`**（较 v1 `-42.2 ms`） | `361.1`（`854.2` / **`438.9`**） | `8,427 ms` / **`486.0 tok/s`**（`2.52×`） | 默认 `S=512` 端到端墙钟胜出；双路 Scatter 将 `sct` 压降 `40%` |
| **`i8-ch`, `--prompt-tokens 8192 --stateful-gdn`**（双路 Scatter） | `8192` / `16` | **`877.9`**（`439.0/4K`） | **`607.4`**（`1236.4` / **`1073.8`**） | `15,791 ms` / **`518.8 tok/s`**（**`2.69×`**） | 桶填充率 `2.22× → 1.56×`；有效 MoE 算力 `2.63 → 3.05 TF/s`；**纯 ANE 首次突破 `500+ tok/s`（需 `>=96 GB` RAM）**，`mis=0` |
| **`k1-exact`, `--prompt-tokens 8192 --stateful-gdn`**（双路 Scatter） | `8192` / `16` | **`956.6`**（`478.3/4K`） | **`820.2`**（`1979.6` / **`831.7`**） | `18,573 ms` / **`441.1 tok/s`**（**`2.29×`**） | **64 GB 零换页 0% 无损 4-bit MoE + FP16 Dense 实测天花板**，`mis=0` |

### 2.7 2026-12-28 原精度 4-bit 零内存放大突破：`k1-int4+fsilu` 与 `k1-i8d`（`opt-bench-q4` + 4L 实测）

为在 64 GB 机型上**避免 8-bit 的 `2×` 内存放大（`32.46 GiB` 触发换页）同时保住模型原精度（`Q4/g64`）**，在真实 `L0 e0` 权重上对照**精确 CPU FP32 Oracle** 完成了全套原生 4-bit 消融（`make bench-ane-opt-bench-q4`）：

#### A. 单专家精确 FP32 Oracle 对照（L0 e0，`W=128` 与 `W=256`）

- **粗分组 4-bit 淘汰**：因 `Q4/g64` 同行内 32 个 `64`-组拥有独立 `scale`（非 rank-1 列共享），合并多组必然造成尾数量化损失（`i4-g128: 11.3%`、`i4-g256: 14.7%`、`i4-g512: 17.0%`、`i4-ch: 28.8%`），且 `2^k` 缩放仅解决 FP16 指数 FTZ 下溢，无法补回 4-bit 尾数位数。
- **`k1-int4+fsilu` 原精度免费提速 `1.31–1.59×`**：旧 `k1-exact` 在 `f16(8*sc + bi) != 8*sc + bi` 时整块退回较慢的 `uint4` + 10-op `stable_silu`；强制改用有符号 `int4`（`byte ^ 0x88`）+ 4-op `fast_safe_silu` 后：
  - `W=128`：`0.552 ms → 0.348 ms`（**`1.59×↑`**，`vs_fp32 = 0.00559` vs 旧版 `0.00551`，**0% 权重损失**）；
  - `W=256`：`0.790 ms → 0.601 ms`（**`1.31×↑`**，`vs_fp32 = 0.00563` vs 旧版 `0.00555`）。

#### B. `k1-i8d`（0% 无损 `k1-int4+fsilu` MoE + `Int8Ch` v2 Dense）4 层端到端 `W=128` vs `W=256` 实测

| `k1-i8d` 配置（`raw_new=1.96 GB/4L ≈ 19.6 GiB/40L`, `mis=0`） | Tokens / `W` | `calls`（填充倍率） | 4L Dense `mix` (ms) | 4L `moe_wall` (ms) (`ane`) | 40L 零换页推算 | 备注 |
|---|---|---|---|---|---|---|
| **`k1-i8d` `W=128`**（默认推荐） | `4096` / `128` | `1,580`（`1.54×`） | **`420.1`** | **`460.0`**（`1125.8`） | `9,247 ms` / **`442.9 tok/s`**（`2.29×`） | 较旧 `k1-exact W=256`（`372 tok/s`）快 **`+19%`**，较 `k1-i8d W=256` 快 **`+9%`**，达到 8-bit `i8-ch @ 4096`（`486 tok/s`）的 **91%** 速度 |
| `k1-i8d` `W=256` | `4096` / `256` | `1,132`（`2.21×`） | `422.1` | `542.5`（`1402.8`） | `10,080 ms` / `406.3 tok/s` | 与 `W=128` 逐比特一致：**`rel_l2=0.00000, max_abs=0.0000`** |
| **`k1-i8d` `W=128 --stateful-gdn`** | `8192` / `128` | `2,585`（`1.26×`） | **`863.5`** | **`795.5`**（`1785.5`） | `17,474 ms` / **`468.8 tok/s`**（`2.43×`） | 编译省 `20%`（`60s/L` vs `74s/L`），`IOSurface` 省一半（`126 MB`） |
| `k1-i8d` `W=256 --stateful-gdn` | `8192` / `256` | `1,601`（`1.56×`） | `852.4` | `798.5`（`1916.4`） | `17,300 ms` / **`473.5 tok/s`**（`2.45×`） | 与 `W=128` 基本持平（`+1.0%`） |

> [!TIP]
> **`k1-i8d`（`W=128`）在 4 层上推算可达 `443–469 tok/s`，但在真实全 40 层常驻下（下表 C）暴露了 120 个 MoE 句柄的 SLC/IOMMU 工作集墙。**

#### C. 全 40 层 `k1-i8d`（`W=128`）真实不推算热缓存实测（`132` handle，`19.33 GB` raw，**`0 MB` 新增 swap**）

冷编译（`task-1015`）：`47m 01s`（磁盘缓存 `20 GB`）；热缓存重启（`task-1030`）：`cached=132/132, compile=0.0s, load=15.6–16.3s, startup=66–71s`，全程 `vm.swapusage` 保持 `5429.69M`（`0 MB` 新增 SSD swap）：

| Prompt 长度（`run 3/3` 热态） | 实测墙钟 | 实测吞吐 | Dense `mix` | MoE 墙钟（纯 ANE 累计 / 单次调用） | 有效 MoE 算力 | `mis` / `tok` |
|---|---:|---:|---:|---:|---:|---|
| **`4,096` tok**（`chunks=8`） | `22,183.0 ms` | **`184.6 tok/s`** | `4,916.9 ms` | `16,807.0 ms`（`47.43s` / **`3.16 ms/call`**） | `0.49 TF/s` | `0` / `220` |
| **`8,192` tok**（`chunks=16`） | `31,689.8 ms` | **`258.5 tok/s`** | `9,500.6 ms` | `18,495.0 ms`（`48.83s` / **`1.94 ms/call`**） | `0.89 TF/s` | `0` / `220` |
| **`16,384` tok**（`chunks=32`） | `50,589.7 ms` | **`323.9 tok/s`** | `18,226.6 ms` | `27,932.0 ms`（`71.06s` / **`1.56 ms/call`**） | `1.18 TF/s` | `0` / `220` |

- **根因定量定论**：全 40 层 `Dense` 仅比 4 层线性外推慢 `1.10×`（`863.5×10 = 8.64s` vs `9.50s`），**90% 的落差完全来自 120 个 MoE 句柄 / `10,240` 个稀疏专家**——不仅每个专家被迫拆成 `72` 个 `K=64` 小卷积 + 桶填充浪费，全 40 层扫过 `19.33 GB` 还在每轮触发约 `~33 s` 线程级（`~11–13 s` 墙钟）的固定冷页/SLC/IOMMU 惩罚。结论清晰：**稀疏 256 路由 MoE 属于 400 GB/s Metal GPU，ANE 必须放回它能跑出 `10–14 TF/s` 的小权重稠密大矩阵上。**

### 2.8 2026-12-29 Direct `IOSurface` 零拷贝（Metal GPU MoE `||` Direct ANE Dense）实机突破

新增 `DirectSurface` ↔ `MTLBuffer`（`MTLDevice::newBufferWithBytesNoCopy:`）真正零拷贝共享内存桥接（`DirectZeroCopySurface`，带 `Arc<()>` GPU 完成租约 `retain_until_complete`），在 M2 Max 上使用真实 `L2`（GDN+MoE）与 `L3`（QSA+MoE）权重完成 4 组闭环实测（`make bench-ane-hetero-rs`）：

1. **零拷贝指针一致 & 5 轮变输入 SLC 一致性实证**：
   - `in_surf = 0x14a004000 == in_mtl = 0x14a004000`、`out_surf = 0x14a204000 == out_mtl = 0x14a204000`（各 `2 MiB`，0 次 CPU `memcpy`）；
   - 5 轮变输入（GPU 生成 → 零拷贝 `IOSurface` → ANE `eval_direct` → GPU 读取）全部精确匹配原生 Metal（`rel_l2 = 0.00447–0.00453`, `0` 脏读），零拷贝布局交接 `pack = 0.055 ms`, `unpack = 0.042 ms`。
2. **原生 38 核 Metal GPU 单层分项实测（`S=512`）**：
   - `L2` GDN：`2×HC=2.90 ms`, `in_proj=3.85 ms`, `gdn_core=1.18 ms`, `out_proj=1.59 ms`, `moe_routed=12.04 ms`（`moe_full=12.77 ms`）→ **`FULL_L2 = 22.86 ms`**；
   - `L3` QSA：`in_proj=3.11 ms`, `sdpa=1.36 ms`, `o_proj=1.59 ms`, `moe_full=13.17 ms` → **`FULL_L3 = 22.03 ms`**；
   - 40 层基线（`30×L2 + 10×L3`）：**`906.2 ms / 512 tok = 565.0 tok/s`**（Dense `43.2%`, MoE `56.8%`）。
3. **并发 LPDDR5 争用与 4 种异构切分实测（交替顺序，`WARM=6, TRIALS=18`）**：

| 异构切分方案（Direct `IOSurface` 零拷贝） | Metal GPU 并发争用 | Direct ANE 耗时（`solo → par`） | 零拷贝 IO | `L2` / `L3` 稳态 | 40 层稳态推算（vs 纯 Metal `565.0`） |
|---|---:|---:|---:|---:|---|
| **3A. 层内 `Shared Expert`**（FP16） | `0.994×` | `1.16 → 0.92 ms` | `0.04 ms` | `12.74` vs `12.77 ms` | `+0.25%`（占比仅 ~5%，解释旧 `ane.rs` 收益小） |
| **3B. 仅 `in_proj + out_proj`**（`Int8Ch` / `FP16`） | **`1.002×` / `1.001×`** | `4.00 → 3.70` / `4.75 → 4.45 ms`（`in_proj` 达 **`11.65 TF/s`**, 比 Metal 快 **`1.73×`**） | `0.10 ms` | `L2: 17.59` / `17.64 ms` | `L2` **`+23.1%` / `+22.9%`** |
| **3C. `Full Fused Dense v2` `||` Metal `MoE+Shared`**（`Int8Ch`） | **`0.999×` / `1.001×`** | `L2: 13.98 → 13.52` / `L3: 8.93 → 8.83 ms` | **`0.05 ms`** | **`13.60` / `13.65 ms`** | **`940.4 tok/s`（`1.66×`，`-39.9%`）**，全 40 层仅 `8` handle |
| **3D. 黄金切分：Metal `RoutedMoE+Core` `||` ANE `2×HC+in/out_proj+Shared`**（**100% 无损 `FP16`！**） | **`0.994×` / `0.992×`** | `L2: 9.94 → 9.60` / `L3: 9.38 → 9.16 ms`（**完全藏在 Metal 后！**） | `0.09–0.10 ms` | **`13.85` / `14.37 ms`** | **`915.5 tok/s`（`1.62×`，`-38.3%`）**，0% 权重误差 + 保留 Metal FP32 GDN 状态与长上下文 QSA KV |

4. **真实 8-Chunk（`4,096` tok）双缓冲零拷贝乒乓流水端到端实测（`finite_check=PASS`）**：
   - **Native Metal**：`L2 = 185.38 ms`（`23.17 ms/chunk`），`L3 = 178.92 ms`（`22.37 ms/chunk`）→ 40 层 **`7,350.5 ms`（`557.2 tok/s`）**；
   - **Hetero Zero-Copy Ping-Pong**（含首尾 1 chunk 起停气泡）：`L2 = 124.59 ms`（`15.57 ms/chunk`, `1.49×`），`L3 = 117.07 ms`（`14.63 ms/chunk`, `1.53×`）→ 40 层 **`4,908.3 ms`（`834.5 tok/s`, `1.50×`）**。

### 2.9 2026-12-29 生产引擎 `Qwen4Model` 全 40 层集成与端到端精度/吞吐实测

已将 3D 黄金切分完整集成进 `models/qwen4/crates/engine/src/engine/ane_hetero.rs`（`#![forbid(unsafe_code)]`，经 `TENSA_ANE_HETERO=fp16|int8` 启用，接入 `Qwen4Model::prefill_only` 与 `generate_streaming_with_cache`，保留全部 Metal 状态机：精确 FP32/Compact GDN 状态、Layer-1 磁盘/常驻 PLE、QSA 稠密/稀疏/Paged KV、MTP 预热）：

- **常驻布局**：全 40 层仅需 **`8` 个 ANE 句柄**（`3` 个 GDN `attn_pre` × 10L + `1` 个 QSA `attn_pre` × 10L + `4` 个 `mlp_pre` × 10L，`shared_expert` 恒为无损 FP16），配合 `5` 对双缓冲 `DirectZeroCopySurface` 槽与 `W = 3..=8` 块（`1,536..=4,096` tok）跨层零气泡乒乓流水（在层 `li` 末尾两块 `routed_moe` 中提前预取层 `li+1` 的 `chunk 0` 全链路与 `chunk 1` `attn_pre`，彻底消除 40 层间起停气泡）。
- **磁盘缓存与加载**（`hetero-3d-v4`）：
  - `fp16`：`3.3 GB` 磁盘缓存，首次冷编译 `30.32 s`，热缓存重加载 **`94 ms` – `1.99 s`**（`compile=0.00 s`），全程 **`0 MB` 新增 swap**；
  - `int8`：`1.8 GB` 磁盘缓存，首次冷编译 `26.23 s`，热缓存重加载 **`88.8 ms`**（`compile=0.00 s`），全程 **`0 MB` 新增 swap**。
- **全 40 层端到端真机实测**（`make bench-ane-hetero-40l`，`TENSA_PLE_DISK=1`，含 Embedding、Layer-1 Disk PLE、全 40 层、MTP 预热及 8 步贪婪续写对齐，同机态三方对比）：

| Prompt 长度 | Native Metal (`TENSA_ANE_HETERO=0`) | Hetero **`FP16`** (`3.3 GB`, 8 handles, `0 MB` swap) | Hetero **`Int8`** (`1.8 GB`, 8 handles, `0 MB` swap) |
|---|---:|---|---|
| **`1,536` tok**（`3` chunks, 确定性稠密 QSA） | `2.989 s`（`513.8 tok/s`）<br>`rel_l2=0.0000`, `cos=1.0000`, `8/8` | **`2.085 s`（`736.9 tok/s`, `1.43×`, `-30.2%`）**<br>`rel_l2=0.0774`, **`cos=0.9970`**, **`next8=8/8`**（3/3 逐比特确定） | `2.140 s`（`717.8 tok/s`, `1.40×`, `-28.4%`）<br>`rel_l2=0.0902`, `cos=0.9959` |
| **`4,096` tok**（`8` chunks, 稀疏 QSA） | `8.219 s`（`498.4 tok/s`）<br>自对比 `rel_l2=0.0346`, `cos=0.9994`, `8/8` | **`5.600 s`（`731.4 tok/s`, `1.47×`, `-31.9%`）**<br>`rel_l2=0.1584`, `cos=0.9874`, **`next8=8/8`**（3/3 一致） | **`5.594 s`（`732.2 tok/s`, `1.47×`, `-31.9%`）**<br>`rel_l2=0.1371`, `cos=0.9906`, **`next8=8/8`** |
| **`8,192` tok**（`16` chunks, 稀疏 QSA） | `17.338 s`（`472.5 tok/s`）<br>自对比 `rel_l2=0.0448`, `cos=0.9990`, `6/8` | **`11.893 s`（`688.8 tok/s`, `1.46×`, `-31.4%`）**<br>`rel_l2=0.0538`, **`cos=0.9986`**（Run 1/3 `next8=7/8`） | **`11.575 s`（`707.8 tok/s`, `1.50×`, `-33.2%`）**<br>`rel_l2=0.0691`, **`cos=0.9976`**, **`next8=8/8`** |

- **精度与确定性说明**：
  - 在 `len=1536`（`<= 2048` 稠密 QSA）下，全 40 层 `FP16` 异构引擎在跨进程多次运行间实现 **`100%` 逐比特确定**（`rel_l2 = 0.077399` 精确到 6 位小数，`next8 = 8/8`）；
  - 在 `len=4096 / 8192`（`> 2048` 稀疏 QSA）下，Metal 自身的 `qsa_indexer_topk` 使用 256 桶直方图 + 并行 `atomic_fetch_add`，即使原生 Metal 两次自对比也有 `rel_l2 = 0.035–0.045`、`next8 = 6/8` 的边界平局波动；异构 `FP16` 的 `rel_l2 = 0.0538`（`cos = 0.9986`）几乎与原生 Metal 自方差齐平。
- **推荐默认模式**：`TENSA_ANE_HETERO=fp16`（100% 无损 ANE 权重）或 `TENSA_ANE_HETERO=int8`（磁盘减半且 `4K/8K` 吞吐最高）；详见下方 `2.10` 性能冲刺实测突破 **`1,080–1,126 tok/s`**！

### 2.10 2026-12-29 性能冲刺：突破 `1,080–1,126 tok/s`（全 40 层端到端实测，`0.00 MB` 新增 swap）

基于 `TENSA_ANE_HETERO_PROFILE=1` 分阶段剖析（基线 `5,600 ms` 中 `core_sync_ms = 1,042 ms`、`gpu_tail_wait_ms = 1,850 ms`、`ple_ms = 1,483 ms` 冷读）与 `moe-superbatch` L2 微基准，依次落地 6 项零妥协优化：

1. **Metal 3 硬件 `simdgroup_half8x8` + `grid.y` M-tile 热点专家并行**（`moe_ops.metal` + `kernels/mod.rs`）：M1–M4（Metal 3.1/3.2）`moe_grouped_gate_up_swiglu_4b` 与 `moe_grouped_down_4b` 从 `simdgroup_bfloat8x8` 切换为硬件原生 `simdgroup_half8x8 → simdgroup_float8x8`（4-bit 反量化权重界内免 `clamp`，`down_proj` `As` 保留 `clamp(-65000, 65000)` 防止 SwiGLU 极端尖峰溢出，路由器 GEMM 保持精确 `bfloat8x8`）；同时在 Metal `S >= 256` 上启用 `grid.y` M-tile 切分（`S=512` 切 `4`、`S=1024` 切 `8`，冷专家 4 条标量指令早退），彻底打散真实幂律路由下的热专家长尾。L2 `moe_grouped_routed_4b` 微基准从 `10.74 ms/512 (2.40 TF/s)` 压至 **`6.83 ms/512 @ S=512 (3.77 TF/s, 1.57×)`** 及 **`5.76 ms/512 @ S=1024 (4.48 TF/s, 1.86×)`**；**原生纯 Metal 40 层也同步受益**（`1,536`: `513.8 → 673.1 tok/s` `+31.0%`，`4,096`: `498.4 → 578.3 tok/s` `+16.0%`，`8,192`: `472.5 → 536.9 tok/s` `+13.6%`）。
2. **3 槽全重叠零同步流水线**（`ane_hetero.rs`）：将单步 GPU `MOE(t) → barrier → CORE(t+2) || COPY_IN(t+4)` 合并为单个异步 Metal `CommandBatch`，与 ANE `MLP_PRE(t+1) + ATTN_PRE(t+3)` 100% 并发，**`core_sync_ms` 从 `1,042 ms` 归零至 `0.0 ms`**。
3. **Layer-1 Disk PLE CPU 后台并发预取**（`disk_ple.rs` + `ane_hetero.rs`）：利用 `std::thread::scope` 在 Layer 0 执行期间由 CPU 后台线程并行完成整窗 n-gram 哈希与磁盘 `pread`，**`ple_ms` 从冷读 `1,483 ms` 压至 `32–33 ms`**。
4. **融合 `f16_t_join_top8_hc_inject`**（`ane_hetero.rs`）：将 Top-8 路由汇总、共享专家叠加与 4 流 HC 残差注入合并为单个合并访存 kernel，消除中间 `block_out` 读写（`-1.28 GB/4K`）与 `320` 次全芯片 barrier。
5. **移除 `attn_pre` 冗余 `h_in` 透传**（`hetero-3d-v5`）：`attn_pre` 仅输出 `[inj, in_proj]`（GDN `20,548 → 12,356` ch `-40%`，QSA `18,052 → 9,860` ch `-45%`），GPU 直接从 SLC 热驻留的 `h_window` 拷贝 `h1` 到 `mlp_in`，每 4K 削减 `2.56 GB` ANE 写流量。
6. **原生 `S=1024` ANE + `S_moe=1024` 1:1 匹配超批**（默认 `TENSA_ANE_HETERO_S=1024`，可选 `512`）：ANE 权重 DRAM 读取次数减半（`Int8: 14.2 → 7.1 GB/4K`，`FP16: 28.5 → 14.2 GB/4K`）、ANE 调度次数减半（`640 → 320`）、仅需 `3` 组零拷贝槽（`322 MiB`）且单窗口直达 `8,192` tok（`8 × 1,024` 无跨窗重启气泡）；同时保留 100% 精确 `conv1x1(1/128)` RMSNorm（微基准证实 ANE `reduce_mean` 在小幅值桶有 `4.29%` FP16 累积误差，故明确弃用）。

- **全 40 层生产 `Qwen4Model::prefill_only` 端到端演进实测**（M2 Max, `TENSA_PLE_DISK=1`, 含 Embed + PLE + 40L + MTP，**全程 `0.00 MB` 新增 swap**）：

| 阶段 / 模式 | `1,536` tok | `4,096` tok | `8,192` tok | 相对原始 Metal (`498.4 / 472.5`) |
|---|---:|---:|---:|---:|
| **原始 Native Metal**（`c4b281e` `bf16` MoE） | `513.8 tok/s` | `498.4 tok/s` | `472.5 tok/s` | `1.00×` |
| **升级后 Native Metal**（`half8x8 + grid.y`） | **`673.1 tok/s`** (`cos=0.9983`) | **`578.3 tok/s`** (`8/8`) | **`536.9 tok/s`** (`cos=0.9986`, `6/8`) | `1.14–1.31×` |
| **基线 Hetero `FP16` / `Int8`**（`c4b281e`） | `736.9 / 717.8 tok/s` | `731.4 / 732.2 tok/s` | `688.8 / 707.8 tok/s` | `1.46–1.50×` |
| **Sprint 3 Hetero `FP16`（`S=512` 短文本模式）** | **`870.3–953.7 tok/s`** (`cos=0.9974`) | `985.5 tok/s` (`8/8`) | `917.1 tok/s` (`cos=0.9979`) | `1.86–1.98×` |
| **Sprint 3 Hetero `Int8`（`S=512` 短文本模式）** | **`875.1–958.5 tok/s`** (`cos=0.9957`) | `1,062.7 tok/s` (`8/8`) | `993.9 tok/s` (`cos=0.9977`) | `1.87–2.13×` |
| **Sprint 3 Hetero `FP16`（`S=1024` 默认，100% 无损权重）** | 回退 Native `673.1 tok/s` | **`1,080.4 tok/s`** (`3.791 s`, **`8/8`**) | **`976.5 tok/s`** (`8.389 s`, **`cos=0.9984`**, Run1 `7/8`) | **`2.17×` (`4K`) / `2.07×` (`8K`)** |
| **Sprint 3 Hetero `Int8`（`S=1024` 默认）** | 回退 Native `670.7 tok/s`（`3,072` 达 `982.6 tok/s`） | **`1,126.1 tok/s`** (`3.637 s`, **`8/8`**) | **`1,012.5 tok/s`** (`8.091 s`, **`cos=0.9973`**) | **`2.26×` (`4K`) / `2.14×` (`8K`)** |

- **`4,096` tok `Int8` (`3,636.9 ms = 1,126.1 tok/s`) 精确分阶段剖析**：`ane_eval_ms = 2,901.1 ms (79.8%)`、`gpu_tail_wait_ms = 433.7 ms (11.9%)`、`mtp_ms = 155.2 ms (4.3%)`、`prologue_ms = 82.4 ms (2.3%)`、`ple_ms = 32.9 ms (0.9%)`、`embed_ms = 5.3 ms (0.1%)`、`core_sync_ms = 0.0 ms (0.0%)`——**91.7% 墙钟时间为纯 ANE+GPU 硬件算力有效做功**。

### 2.11 2026-12-29 启动期并行化、主动 GPU/ANE Page-In 与突破 `1,200 tok/s`

针对热启动（`13.97–18.71 s`）与首轮推理（`embed_ms = 3.3–5.0 s`）瓶颈，在 `direct.m` / `ane_hetero.rs` / `model.rs` 落地启动期并行化与主动 Page-In（默认开启，支持 `TENSA_STARTUP_PAGE_IN=0` 关闭）：

1. **Metal + 2 路并行 ANE 句柄完全重叠加载**：`direct.m` 改为每调用独立 `NSFileManager` 确保线程安全；`Qwen4Model::from_dir_on` 在检测模型前缀后立即启动后台线程（内部 2 路工作线程并行执行 8 个 ANE 句柄的 `hexStringIdentifier` SHA-256 / 磁盘加载与冷编译），与主线程 40 层 Metal 权重加载 100% 并发。
2. **异构零拷贝缓冲纳入 `MTLResidencySet` + 启动期全 40 层 GPU/ANE 主动 Page-In**：将 `~495 MiB` 异构零拷贝缓冲（`attn_in/out`、`mlp_in/out`、`h_window`、`Moe1024Scratch`）纳入队列驻留集；加载末尾提交一次 `1`-token `embedding_tile` + 全 40 层权重 `16 KiB` 页步进 `page_in_u32`（总读仅 ~5 MiB）+ `zero_u32x4`（400 GB/s 预热全部 `495 MiB` 异构页）+ 8 个 ANE 句柄各 1 次 `eval_direct`（总计 `~87–96 ms` 热态），彻底消除首条请求的 `IOAccelerator` 延迟页绑定与逐层驻留抖动。

- **冷/热启动、首轮/稳态吞吐与内存实测对比**（M2 Max, `/usr/bin/time -l`, `TENSA_PLE_DISK=1`, `4,096` tok）：

| 模式 | 冷/热启动 `load`（前 → 后） | 首轮 `run 1`（前 → 后） | 稳态 `run 2`（前 → 后） | 主进程峰值物理内存 | 新增 Swap |
|---|---:|---:|---:|---:|---:|
| **Hetero `Int8` (`S=1024`, 热)** | `13.97 s →` **`8.57 s`** (`-38.7%`) | `8.27 s (495) →` **`4.59 s (891.8 tok/s)`** | `3.61 s (1,134) →` **`3.389 s (1,208.7 tok/s)`** | `21.35 GiB` | **`0.00 MB`** |
| **Hetero `FP16` (`S=1024`, 热)** | `18.71 s →` **`10.27 s`** (`-45.1%`) | `10.44 s (392) →` **`4.64 s (882.6 tok/s)`** | `3.85 s (1,063) →` **`3.415 s (1,199.5 tok/s)`** | `21.35 GiB` | **`0.00 MB`** |
| **Hetero `Int8` (`S=1024`, 冷)** | `46.00 s →` **`37.44 s`** (`-18.6%`) | `12.61 s (325) →` **`4.90 s (836.8 tok/s)`** | — | `23.67 GiB` | **`0.00 MB`** |

- **说明**：`run 1` 的 `embed_ms` 已从 `3,333–4,999 ms` 降至 **`3.7–3.8 ms`**；`run 1` 剩余与 `run 2` 约 `1.2 s` 差值经分阶段计时确认为 `TENSA_PLE_DISK=1` 下 Layer-1 Disk PLE 首次 NVMe `pread`（`ple_ms = 1,261 ms → 32.8 ms`），不含 Disk PLE 冷盘读的纯计算在首条请求即已达满速（`~3.33 s`）。将异构零拷贝缓冲纳入 `MTLResidencySet` 后，稳态吞吐同步由 `1,080–1,126 tok/s` 进一步跃升至 **`1,199.5 tok/s`（无损 `FP16`，`2.41×`）** 与 **`1,208.7 tok/s`（`Int8`，`2.42×`）**！

---

## 3. 已验证的硬件 / 编译器边界与踩坑记录

1. **进程常驻 handle 上限**：`144` 个（第 `#145` 个返回 `Code=60, underlying=0x12, _ANEErrorLoadStage=4`）。
2. **单 handle 过程数上限**：`86` 通过，`128` 失败（`ANECCompile() FAILED`）。
3. **多过程字典序陷阱**：`ANECompilerService` 按过程名字典序重排索引（`p0, p1, p10, p2...`），导致 `mapIOSurfaces` 返回 `Code=61 / 0x1D`；**必须零填充命名（`p00_..p85_`）**。
4. **多输入符号上限**：`pre_gsum` 双输入在 `n=86`（`172` 个输入符号）时触发 `ANECCompile()` 无详情失败。
5. **批处理常量编译器崩溃**：`inv_unit_lower` 与 `build_gdn_chunk` 中 `[N_CHUNKS=16, ...]` 的 `BLOBFILE` `const` 张量直接触发 `ANECompilerService` 空指针解引用（`ZinMirHandleConstTensorBatching`, `SIGSEGV`）；改为基于活动张量派生 `0.0/1.0` 后恢复正常。
6. **共享 `IOSurface`**：同一 handle 的 `86` 个过程可共享 1 对 `(sx, sy)` `IOSurface`（`map_ok=86/86, eval_ok=86/86, y=(32,64,96,128)`）。
7. **支持的 / 拒绝的 MIL 1.3 算子**：
   - 通过：`int4`、`uint4`（blob code `11`）、`int8`、`slice_by_index`、`reduce_mean`、`floor`、`maximum`、`constexpr_blockwise_shift_scale`（仅通道级 `scale=[OC,1,1,1]` 与 `offset=int4[OC,1,1,1]`）。
   - 拒绝：分组 `scale=[OC, NG, 1, 1]`、所有分组 `offset` 变体、`constexpr_affine_dequantize`、`constexpr_lut_to_dense`。
8. **无效的驱动旋钮**：`setQueueDepth:8` 无收益（`50.15` vs `49.77 ms`）；`RealTime` API（`loadRealTimeModel:`）返回 `0`；`mapMutableWeightsForModel:` 返回 `ok=0`；`USER_INTERACTIVE` + 低 QoS（`9/21`）在 `i8_4x16_b1` 上曾导致劣化（`24.7 → 57–60 ms`）。
9. **内存口径提醒**：`_ANEInMemoryModel` 编译后的权重位于 IOKit / 统一内存页而非 `aned` 用户态 RSS（加载 3 handle 时 `aned` RSS 仅增 `+1..11 MB`），需结合 `vm_stat` / `memory_pressure` 评估；同时 `model.mil` 与 `net.plist`、`data` 与 `weights/w.bin` 在编译产物目录中字节完全一致，已通过硬链接去重将缓存体积减半（`~42 GB → ~21 GB`）。
10. **无 CPU 算力作弊声明**：`option_b_rs.rs` 中全部矩阵乘法、SiLU、归一化、GDN、QSA、PLE、MTP、LM-head 与 greedy 均在 ANE 上执行；CPU 仅负责动态路由下的 token 索引 gather/scatter 加权汇总（约占 MoE 总计算量的 `0.03%`）以及调试期 `run 1` 路由一致性校验。
11. **方案 1 新增编译器与数值踩坑（2026-12-28 实测）**：
    - **`conv1d_w` 最大分组数**：`groups=8192` 被 `ANECompiler` 拒绝（`Code=1`），上限 `<= 1024`；切分为 `32 × groups=256` 稳定通过且比 3-concat 快 `8–9×`。
    - **`matmul(x, x)` 相同操作数拒绝**：同一 SSA 变量作为 `matmul` 左右操作数触发 `ANECompiler Code=22`。
    - **Euler 乘积求逆 `inv_unit_lower_euler` 真实激活溢出**：虽在随机小方差合成输入上看似精确，但在真实 `L0` 激活（`||A|| > 2`）下 `A^4`/`A^8` 触发 FP16 溢出（4L `rel_l2=0.22–0.28`），且无速度优势（`15.18` vs `15.07 ms`）；已删除并改回精确递归 `inv_unit_lower`（4L `rel_l2` 降至 `0.052`, `mis=0`）。
    - **Apple ANE 编译器 fast-SiLU 融合缺陷**：原生 `x * sigmoid(x)` 在 GDN 中触发错误融合导致 `out_rel=1.138`；改用 `fast_safe_silu = 2.0 * ((0.5 * x) * sigmoid(x))`（4 ops）完美规避（`out_rel=0.006`）。
    - **Conv 化 QK Norm 数值发散**：`normalize_heads_conv_seq` 导致 `out_rel=1.496` 且几乎无提速，已移除。
    - **多 batch GDN 状态张量挂死编译器**：`[N=2, 32, 128, 128]` 令 root 进程 `ANECompilerService` 100% CPU 死循环（需 `sudo killall ANECompilerService` 恢复），已彻底移除 `B>1` GDN 代码。
    - **Router Logits 下放 CPU 反而更慢且路由漂移**：单 conv 输出 logits + CPU FP32 Top-8 为 `3.89 ms`（慢于 ANE recentered `3.77 ms`）且因丢失 FP16 recentering 引入 `mis=4/512`，已保留精确 ANE recentered 路由（`mis=0/512`）。
    - **LM-head 最小空间宽度**：`S_lm=1` 与 `S_lm=16` 在 `mapIOSurfaces` 返回 `underlying=0x1D`；最小合法宽为 **`S_lm=32`**。
    - **64 GB 内存 40L 8-bit 换页墙**：40L `i8-ch`（`32.46 GB` raw）在 64 GB M2 Max 上常驻超限触发 SSD 换页（MoE 慢 `6×`、PLE 慢 `10×`、LM 慢 `15×`）；64 GB 机器全 40L 需使用原生 4-bit `k1-exact`（`~21 GB` raw）。
    - **v2 新增 ANE 编译器/布局踩坑（`opt-bench-v2` 实测）**：
      - HC 使用 `H=4` 空间布局 `[1, 2048, 4, 512]` 虽数学精确但触发 ANE 空间重排劣化 `4.5×`（`3.10 → 14.15 ms`），必须保持 `H=1`；HC `Int4Ch` 量化 `w_di/w_up` 误差达 `18.2%` 不可用；
      - `reshape` 跨 `N↔C` 拆分（`[16, 32, ...] -> [8, 64, ...]`）、`const [1, 1, 32, 32]` 作 batched `matmul` 左操作数、以及 `Block-WY` 合并后 `H=128` `wq` 切分均触发 `ANECompiler Code=22`；
      - `chunks=16`（`8192` tok）下 3 份 `64 MB`（共 `192 MB`）累加器使单线程 CPU Scatter（`1508.8 ms`）超过 ANE Eval（`1098.1 ms`）；拆为双路无锁并行 Scatter（`d=0..1024` / `1024..2048` + `Drop` 自动归还缓冲池）后将 Scatter 压回 ANE 之后。
12. **全 40 层异构引擎关键数值与性能踩坑（2026-12-29 实测）**：
    - **深层残差尖峰与 ANE FP16 次正规数 FTZ 双重陷阱**：Qwen4-35B-A3B 残差从 `L0`（`rms=0.0126, max=0.0918`）跨 `6,200×` 增长至 `L36..L39`（`max=78.0`）。固定缩放 `c=8` 会在深层触发 `(78*8)^2 = 389,376 > 65,504` FP16 溢出归零；而朴素 max 归一化（`|u| <= 1` + `conv1x1(u^2, 1/2048)`）在存在尖峰通道（如 `L0 h2` max `2.47`、`L39` max `78.0`）时令 `u^2 / 2048` 跌破 FP16 最小正规数 `6.1e-5` 触发 ANE 硬件 FTZ 清零，单层 RMSNorm 误差高达 **`21%–53%`**、全 40 层恶化至 `rel_l2=0.75–0.86`！改为 **`|u| <= 32`（`u^2 <= 1,024`）+ `conv1x1(u^2, 1/128)`（权重比最小正规数大 `128×`，且输出严格 `<= 16,384` 永不溢出）并把 `s_inv_m * rsqrt * 4` 合到 `[1, 1, 1, S]` 标量上提前释放 `2 MiB` 的 `u` 缓冲**后，实机 ANE 单元测试（`direct_ane_scale_invariant_rmsnorm_accuracy`）横跨 `0.0126..2000.0` 误差压降 **580×–1,200×** 至 **`0.035%–0.052%`**，单次耗时反而从 `0.662 ms` 降至 **`0.411 ms`（快 `1.61×`）**，全 40 层 `last_h rel_l2` 同步压降 **`11×`** 至 `0.054–0.077`！
    - **反量化权重不要做额外 BF16 截断**：Metal `quant.metal` / `hc_ops.metal` 以 FP32 反量化 `q * sc + bi`，此前沿用 `round_bf16=true` 丢弃了 3 bit 尾数；改为保留完整 FP32 再转 FP16 后，`len=1536` `next8` 直接从 `3/8` 提升至 `8/8` 精确一致。
    - **QSA `indexer_n_heads=4, indexer_kv_heads=1` 实际投影宽为 `9856`**：`oQ4e-mtp` 的 `index_qk_proj` 输出为 `(4+1)*128 = 640`，故 QSA 拼接 `in_proj` 宽为 `8192+512+512+640 = 9856`（加载期已加入与 `g.in_proj.out_dim()` / `q.in_proj.out_dim()` 的严格断言）。
    - **`W=2`（`1,024` tok）无法跨层预取**：当 `W=2` 时仅能预取 `attn_pre(li+1, 0)`，每层仍有 `~10.9 ms` 序言气泡（吞吐略低于纯 Metal）；将启用阈值定为 **`W >= 3`（`>= 1,536` tok）**后，全长度均稳定领先原生 Metal **`1.40–1.50×`**。

---

## 4. 代码与自动化改动清单

- [crates/ane/src/mil.rs](../../crates/ane/src/mil.rs)：为 `MilBuilder` 增加 MIL 1.3 文本双输出（`new_text` / `finish_text_func`）、`merge_mil_text_program`（按 BLAKE3 对重复权重块去重）与通用分组 1D 卷积 `conv1d_w`（支持 `"custom"` / `"valid"` 填充）。
- [crates/ane/src/direct.m](../../crates/ane/src/direct.m) / [crates/ane/src/direct.rs](../../crates/ane/src/direct.rs)：封装 `_ANEInMemoryModel`、`DirectClient`（独占 `_ANEClient`）、`DirectSurface`（含 panic-safe RAII 零拷贝锁 `with_write_f16` / `with_read_f16`）、`DirectRequest`、磁盘硬链接去重缓存与 `DirectModel::open` / `open_uncached`（`--no-cache` 空 `cache_dir` 即时清理）。
- [crates/ane/Cargo.toml](../../crates/ane/Cargo.toml)、[crates/ane/build.rs](../../crates/ane/build.rs)、[crates/ane/src/lib.rs](../../crates/ane/src/lib.rs)、[crates/ane/src/projection.rs](../../crates/ane/src/projection.rs)、[deny.toml](../../deny.toml)：接入 `direct.m` / `IOSurface` framework、补全 `crates.io` 元数据与 `MITNC-1.0` 许可证声明。
- [crates/metal/src/buffer.rs](../../crates/metal/src/buffer.rs)、[crates/metal/src/context.rs](../../crates/metal/src/context.rs)、[crates/metal/src/encoder.rs](../../crates/metal/src/encoder.rs)、[crates/metal/src/mtl4.rs](../../crates/metal/src/mtl4.rs)：在 `v0.17.0` `BatchInner::{Mtl3, Mtl4}` 与 `CommittedInner::{Mtl3, Mtl4}` 上适配 `completion-token`（`retain_until_complete`、`host_seconds`、`wait_timed`），并新增 `MetalContext::wrap_raw_shared_buffer` 与 `MetalBuffer::contents_ptr` 支持零拷贝 `IOSurface` 映射。
- [crates/ane/src/direct.m](../../crates/ane/src/direct.m) / [crates/ane/src/direct.rs](../../crates/ane/src/direct.rs)：新增 `DirectSurface` 页对齐分配、`tensa_direct_surf_wrap_mtl_buffer`（`newBufferWithBytesNoCopy:` + `CFRetain`/`CFRelease` 生命周期安全）与高层类型 `DirectZeroCopySurface`（含 `Arc<()>` GPU 完成租约及 5 轮变输入实机 SLC 一致性单测）。
- [models/qwen4/crates/engine/src/engine/ane_hetero.rs](../../models/qwen4/crates/engine/src/engine/ane_hetero.rs) 与 [models/qwen4/crates/engine/src/engine/model.rs](../../models/qwen4/crates/engine/src/engine/model.rs)：正式落地全 40 层 `HeteroAne` 生产异构 Prefill 引擎（`#![forbid(unsafe_code)]`，`TENSA_ANE_HETERO=fp16|int8`，`8` 个常驻 ANE 句柄、防溢出+防 FTZ 全量程尺度不变 FP16 RMSNorm、跨层零气泡乒乓流水、完整 PLE/QSA/GDN/MTP 闭环），并复构 `encode_qsa_block_inner` / `encode_qsa_core_from_in_proj` 零重复复用 QSA 核心。
- [models/qwen4/crates/engine/examples/ane_prefill_rs/hetero_bench_rs.rs](../../models/qwen4/crates/engine/examples/ane_prefill_rs/hetero_bench_rs.rs) 与 `Makefile` 目标 `bench-ane-hetero-rs` / `bench-ane-hetero-40l`：实现 Direct `IOSurface` 零拷贝 4 阶段实机原型基准与全 40 层生产 `Qwen4Model` 端到端吞吐/精度对比套件。
- [models/qwen4/crates/backend](../../models/qwen4/crates/backend)：新增 `ane-prefill` feature、[shaders/ane_layout.metal](../../models/qwen4/crates/backend/shaders/ane_layout.metal)、`qsa_indexer_topk_pd_reference` 与 `Qwen4Kernels::{ane_layout, moe_grouped_routed_4b, moe_finish_shared}`。
- [models/qwen4/crates/engine/src/engine](../../models/qwen4/crates/engine/src/engine)：适配 `tensa-qwen4` 新目录结构（`ane.rs`、`probe.rs`、`model.rs`、`cache.rs`、`mod.rs`），并在 `tensa-server-builtins` 与 `tensa-cli` 透传 `ane-prefill` / `ane-uma` features。
- [models/qwen4/crates/engine/examples/ane_prefill_rs](../../models/qwen4/crates/engine/examples/ane_prefill_rs)：整合为多文件纯 Rust example（`main.rs`、`prefill_rs.rs`、`option_b_rs.rs`、`opt_bench_rs.rs`、`opt_v2_rs.rs`、`direct_probe_rs.rs`）：
  - 以 `SafetensorsRepo::meta` + `read_slice_at` 替代手写 `weight_map` JSON 解析（满足 RFC-159 `check-hub-safety`）；
  - 新增纯 Rust `load_prompt_ids` / `gen-tokens`（直接读取 `tokenizer.json` 或 `{lang}-tokens.u32`，支持显式 `synthetic` 冒烟）；
  - `opt_bench_rs.rs` 与 `opt_v2_rs.rs` 实现方案 1 v1/v2 全部算子与实机 A/B 微基准（`opt-bench` / `opt-bench-v2` / `opt-bench-q4`）；
  - `option_b_rs.rs` 支持 `--weight-mode k1-exact|k1-i8d|i8-exact-b|i8-ch`、`--moe-bucket 32|64|128|256`（`k1-*` 自动默认 `W=128`）、`--chunks N`、`--prompt-tokens L`（动态 chunk 分派）、`--gdn-subseq 64|128|256|512`、`--stateful-gdn`（跨 chunk 连续 GDN 状态流，且与 MoE 缓存目录解耦免重编）、`--fused-dense`/`--separate-dense`、`--fast-gdn`/`--base-gdn`、`--dump-h`/`--compare-h`、`--no-cache`，内置 0% 无损 `k1-int4+fsilu`、双路并行 Scatter 的 3 阶段流水线 `MoeWorker`、`Split4Zero8Mb + 2^-11 ConvMean` v2 融合 Dense、`S_lm=32` 批处理 LM-head 及清晰的 `[4/40L | proj40L]` 吞吐日志；
  - 新增纯 Rust `opt-probe` 与真 DRAM-cold `direct-probe`（完全替代旧 Python 脚本与独立 `.m` 探针）。
- [Makefile](../../Makefile)：删除全部 Python ANE 验证目标与脚本（17 个 `.py` + 3 个独立 `.m`），保留并新增全套纯 Rust ANE 目标（`bench-ane-opt-bench`、`bench-ane-opt-bench-v2`、`bench-ane-opt-bench-q4`、`bench-ane-option-b-rs`、`bench-ane-option-b-fast-rs` 默认指向 64 GB 零换页 `k1-i8d W=128` 等）及 43 crate 发布元数据检查。

编译 / 检查状态：
- `rustfmt +nightly --config-path rustfmt.toml --check`（全部改动 `.rs`）与 `cargo clippy --offline --locked -p tensa-ane --all-targets --all-features -- -D warnings`、`cargo clippy --offline --locked -p tensa-qwen4 --all-targets`（默认、`ane-prefill`、`ane-uma`）全部通过（0 警告）；
- `make check-hub-safety`、`make check-boundaries-static`、`make check-crate-metadata`（43 crates）、`make check-agent-sync`、`cargo deny --offline -t aarch64-apple-darwin check licenses bans sources`（`bans ok, licenses ok, sources ok`）全部通过；
- 单元测试全部通过：`tensa-ane` `6/6`（含 ANE 实机 MIL 测试、`direct_surface_zero_copy_lock_roundtrip`、2 个 `conv1d_w` 单测）、`tensa-metal` `42/42`、`tensa-qwen4-backend`、`tensa-qwen4` `55/55`、`check-ane-uma` `1/1`。

---

## 5. 磁盘与内存排查记录及清理结果

- **排查结论**：此前磁盘仅剩 `12 GiB` **并非 swap 导致**（APFS `disk3s6` swap 卷仅 `18.3 GB`），主因是 Core ML / E5RT 自动留下的编译缓存：
  - `~/Library/Caches/runner`（`66 GB`）
  - `~/Library/Caches/ane_prefill_rs`（`21 GB`）
  - `/var/folders/mq/.../T/{instruments*.ktrace,tmp*.mlpackage}`（`6.0 GB`）
  - `target/ane-cache/{prefill-rs,peak-v1,break-v1,mlprog-v1}`（`4.2 GB`）
- **历史 `14.2 GB` swap 来源**：早先 Core ML 40L 实验 `task-833` 曾触发换页，加之桌面常驻应用（前 20 进程 RSS 约 `14.9 GB`，含 WebKit、rust-analyzer、Antigravity、VS Code、IM 等）和 `inactive` 可回收文件页缓存（`26.3 GB`）。
- **已清理**：上述 `97+ GB` 系统/旧缓存已删除（可用空间 `12 → 112 GiB`）；随本报告一并清理仓库内 `./target/ane-*` 与 `./target/uma-*` 实验缓存（未执行 `cargo clean`，保留 `~/rust_target`、`~/.cache/huggingface` 与 `target/worktrees`）。

---

## 6. 未验证项与后续恢复步骤

未验证项：
- **真实语料 + `ane_pd import` Metal `16/16` parity**（需提供本地 `tokenizer.json`）；
- **ANE Prefill + Metal 38 核 Decode 并发干扰**（多请求并发服务场景下的 P99 / `tok/s`）。

恢复验证时可直接运行纯 Rust 目标：

```sh
# 1. 全 40 层生产 Qwen4Model Direct IOSurface 零拷贝异构 Prefill 实测（FP16 / Int8 vs Native Metal）
TENSA_PLE_DISK=1 TENSA_ANE=off TENSA_ANE_HETERO=fp16 make bench-ane-hetero-40l
TENSA_PLE_DISK=1 TENSA_ANE=off TENSA_ANE_HETERO=int8 make bench-ane-hetero-40l

# 2. Direct IOSurface 零拷贝（Metal GPU MoE || Direct ANE Dense）微基准原型验证（~1 min）
make bench-ane-hetero-rs

# 2. 算子 A/B 微基准（v1 / v2 / 原生 4-bit FP32 对照，各 ~1 min）
make bench-ane-opt-bench
make bench-ane-opt-bench-v2
make bench-ane-opt-bench-q4

# 2. 64 GB 机型全 40L 零换页最佳推荐配置（k1-i8d: 0% 无损 4-bit MoE + Int8Ch v2 Dense, W=128, ~19.6 GiB raw）
make bench-ane-option-b-fast-rs \
  ANE_TOKENIZER=/path/to/tokenizer.json \
  ANE_OPTB_LANGS=zh,en \
  ANE_OPTB_FLAGS="--runs 3"

# 3. >=96 GB 机型全 8-bit 配置（64 GB 机型测试请加 --max-layers 4 --no-cache）
make bench-ane-option-b-rs \
  ANE_TOKENIZER=/path/to/tokenizer.json \
  ANE_OPTB_LANGS=zh,en \
  ANE_OPTB_FLAGS="--weight-mode i8-ch --fused-dense --chunks 16 --moe-bucket 256 --stateful-gdn --runs 3"
```
