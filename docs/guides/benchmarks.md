# Tensa Performance Benchmarks (Inference & Training)

> **Back to:** [README](../../README.md) · [Inference Guide](inference.md) · [Training Guide](training.md) · [Architecture](architecture.md) · [Interactive Charts (GH Pages)](https://tyrchen.github.io/tensa/inference.html)

Every figure below is **directly measured on real hardware** and archived in [`benchmarks/results/`](../../benchmarks/README.md).

> **Strict Apples-to-Apples Methodology (Zero Mixed Cohorts):**
> - **Strictly labeled hardware cohorts:** Latest 2027-01-01 full-stack Inference + Training + Operator shootout (`tensa af82ae4c` vs `vLLM 0.36.0` & `PyTorch 2.14.1+cu130`) runs on **NVIDIA A100-SXM4-40GB (`SM 8.0`, `1,555 GB/s`, `312 TFLOPS` BF16 TC)**; `Qwen4-35B-A3B` 80GB shootout runs on **NVIDIA A100-SXM4-80GB (`2,039 GB/s`)**; `Fish Realtime1-Mini` and `Strands Decider v2` CUDA figures run on **NVIDIA RTX PRO 6000 Blackwell (`[G4 Blackwell]`, SM 12.0)**; Apple Silicon core figures run on **Apple M5 Pro 64 GB (`307 GB/s`)**; T4 parity & 1.5B checks run on **NVIDIA Tesla T4 (`sm_75`)**.
> - **Protocol never mixes:** End-to-end **HTTP/SSE** (`tensa serve`) is always separated from **Pure Engine** and **`tensa batch-infer`** ceilings.
> - **Workload never mixes:** **Distinct** (`B` independent prompts hitting diverse MoE experts) is separated from **SamePrompt** (`B` shared-prefix copies).

---

## 0. Latest Cohort (2027-01-01) — NVIDIA A100-SXM4-40GB (`af82ae4c`) vs `vLLM 0.36.0` & `PyTorch 2.14.1+cu130`

Source: [`2027-01-01-a100-40gb-full-shootout.json`](../../benchmarks/results/2027-01-01-a100-40gb-full-shootout.json) (same A100-SXM4-40GB host, CUDA `13.0`, Driver `580.82.07`, `tensa v0.21.0 @ af82ae4c`, `vLLM 0.36.0`, `PyTorch 2.14.1+cu130`, `PEFT 0.22.0`).

### 0.1 Dense BF16 LLM Serving (`Qwen/Qwen3-1.7B` BF16, OpenAI HTTP/SSE, `max_tokens=128`, `temp=0.0`)

| Metric (`Qwen3-1.7B BF16`, A100-40GB) | **`tensa serve`** (`af82ae4c`) | **`vLLM 0.36.0`** | Relative (`tensa` vs `vLLM`) |
| :--- | ---: | ---: | :--- |
| **Cold Startup Ready** | **`8.81 s`** | `149.39 s` | **`16.96× faster`** |
| **Resident VRAM → After Stop** | **`3,826 MiB` (3.74 GiB) → `6 MiB`** | `18,316 MiB` (17.89 GiB) | **`4.79× less VRAM` + zero-idle** |
| **Short `B=1` Decode / E2E** | **`254.90`** / **`225.20 tok/s`** | `229.01` / `221.85 tok/s` | **`1.11× (+11.3%)` decode** |
| **Concurrent `B=1`** | **`239.60 tok/s`** | `229.24 tok/s` | **`1.05× (+4.5%)`** |
| **Concurrent `B=4` Distinct** | **`873.14 tok/s`** (`218.3/req`) | `870.69 tok/s` (`217.7/req`) | **`1.003×` (beats vLLM)** |
| **Concurrent `B=8` Distinct** | **`1,655.88 tok/s`** (`207.0/req`) | `1,693.96 tok/s` (`211.7/req`) | `97.8%` parity |
| **Concurrent `B=16` Distinct** | **`2,971.42 tok/s`** (`185.7/req`) | `3,124.26 tok/s` (`195.3/req`) | `95.1%` parity |
| **Concurrent `B=32` Distinct** | **`5,438.78 tok/s`** (`170.0/req`) | `5,806.41 tok/s` (`181.5/req`) | `93.7%` parity |
| **Offline `tensa batch-infer` (128 prompts)** | **BF16 KV: `11,214.6 tok/s`** · **FP8 KV (PR #351): `11,643.2 tok/s`** | — | **FP8 KV `+3.8%` faster & `2×` less KV VRAM** |

### 0.2 30B Hybrid MoE + Mamba-2 Serving (`Nemotron-30B-A3B-NVFP4`, A100-40GB)

| Metric (`Nemotron-30B-A3B-NVFP4`, A100-40GB) | **`tensa serve`** (`af82ae4c`, 2027-01-01) | Prior `tensa` (2026-12-29) | Same-A100 `vLLM 0.36.0` (2026-12-29) |
| :--- | ---: | ---: | ---: |
| **Resident VRAM → After Stop** | **`27,850 MiB` → `6 MiB`** | `24,074 MiB` | `33,292 MiB` |
| **Long Cold (`2,910` tok) — TTFT / Decode** | **`173.17 ms`** / **`234.72 tok/s`** | `145.46 ms` (2.4K) / `261.09` | `229.90 ms` (2.4K) / `211.85` |
| **Long Warm (`2,816` cached tok) — TTFT** | **`33.30 ms`** (**`5.20×` TTFT speedup**) | `34.17 ms` | `185.65 ms` (**`5.58×` faster**) |
| **Concurrent `B=4` Distinct / Same** | **`573.70`** / **`579.77 tok/s`** (`37.8 ms` TTFT) | `557.72 tok/s` | `532.77 tok/s` (`92.4 ms` TTFT) |
| **Concurrent `B=8` Distinct / Same** | **`975.08`** / **`1,193.94 tok/s`** (`61.1 ms` TTFT) | `905.54 tok/s` | `894.85 tok/s` (`100.5 ms` TTFT) |
| **Concurrent `B=16` Distinct / Same** | **`1,524.47`** / **`1,966.85 tok/s`** (`82.5 ms` TTFT) | `1,386.08 tok/s` | `1,378.53 tok/s` (**`+10.6%` Distinct / `+42.7%` Same**) |

### 0.3 End-to-End LLM SFT, Universal Training, Audio Training & RFC-164 CUDA Operators vs `PyTorch 2.14.1+cu130` (A100-40GB)

| Category & Workload (NVIDIA A100-SXM4-40GB) | **`tensa`** (`af82ae4c`) | **`PyTorch 2.14.1+cu130`** *(Eager / Compile)* | Speedup / Notes |
| :--- | ---: | ---: | :--- |
| **LLM SFT `Qwen3-1.7B` BF16 LoRA (`r=16`, `B=4`)** | **`9,388.0 tok/s`** (`42.4 ms/step`, **`4.65 GiB`**) | `1,556.3 tok/s` (`256.1 ms`, `5.38 GiB`, PEFT 0.22.0) | **`6.03×` faster** · `-13.6%` VRAM |
| **LLM SFT `Qwen3-1.7B` Q4 QLoRA (`r=16`, `B=4`)** | **`7,880.8 tok/s`** (`50.5 ms/step`, **`2.79 GiB`**) | `1,149.1 tok/s` (`346.9 ms`, `3.32 GiB`, bnb NF4) | **`6.86×` faster** · `-16.0%` VRAM |
| **Universal Training: Cold Start → 1st Backward** | **`601.5 ms`** | `2,618.3 ms` | **`4.35×` faster** |
| **Universal Training: Fused 8-Op JIT (1M FP32)** | **`0.008 ms` (`1,626.2 GB/s`)** | `0.152 ms` (`82.7 GB/s`) | **`19.67×` faster** |
| **Universal Training: Transformer 4L (`S=128 / 256 / 1024`)** | **`3.05 / 4.14 / 5.93 ms`** (`168k / 247k / 345k tok/s`) | `10.30 / 11.52 / 10.90 ms` | **`3.38× / 2.78× / 1.84×`** |
| **Universal Training: 2D DiT 4L / Audio CTC / 2nd-Order PINN** | **`4.02 / 1.61 / 1.25 ms`** | `13.00 / 4.54 / 4.24 ms` | **`3.23× / 2.81× / 3.40×`** |
| **Audio Training: MultiRes-STFT+Mel / AdaIN1d+LeakyReLU** | **`0.554 ms`** / **`0.175 ms`** | `8.427 ms` / `0.901 ms` | **`15.20×` / `5.14×`** (5/5 sweep) |
| **Audio Training: GEMM NT `2048×512²` / `4096×1024²` / Disc D+G** | **`0.195` (`44.1 TF`) / `0.465` (`73.8 TF`) / `45.33 ms`** | `0.740` / `2.110` / `78.31 ms` | **`3.79×` / `4.53×` / `1.73×`** |
| **RFC-164: E2E BF16 Transformer Layer (CUDA Graph)** | **`3,206.1 µs` (`191.6 TFLOPS`)** | `4,705.1 µs` Eager / `3,698.3 µs` Compile | **`1.47×` Eager / `1.15×` Compile** |
| **RFC-164: BF16 GEMM dX (NN) / dW (TN→FP32, `4096³`)** | **`505.6 / 505.2 µs` (`271.9 / 272.1 TFLOPS`)** | `512.7 / 606.2 µs` | **`1.01× / 1.20×` (87.2% A100 TC peak)** |
| **RFC-164: Group-STE QAT BF16 / Multi-Tensor GradNorm (256)** | **`63.1 µs`** (`1,097 GB/s`) / **`198.1 µs`** (`1,355 GB/s`) | `1,401.7` (`113.3` C) / `1,354.7 µs` | **`22.22×` (`1.80×` C) / `6.84×`** |
| **RFC-164: Guarded AdamW FP32/Q8 / RMSNorm Bwd / SwiGLU Bwd** | **`352.9 / 302.9 / 80.8 / 331.5 µs`** | `374.5 / 374.5 / 165.8 / 937.8` (`346.7` C) | **`1.06× / 1.24× / 2.05× / 2.83×` (`1.05×` C)** |
| **RFC-164: FA2 Causal Fwd / Adaptive Apple CCE (`V=151k`)** | **`245.4 µs` (`140.0 TF`) / `11.03 ms` (`173.4 TF`)** | `271.8 µs` / `12.53 ms` | **`1.11×` / `1.14×`** |
| **RFC-164: Grouped MoE ReLU² / Partial & Axial RoPE / HC Mix** | **`5.05 ms` / `402.7 µs` / `114.0 µs` / `316.4 µs`** | `22.89 ms` / `2,144` / `831.5` (`412` C) / `1,472` (`1,092` C) | **`4.53× / 5.33× / 7.29×` (`3.61×` C) / `4.65×` (`3.45×` C)** |
| **RFC-164: Mamba-2 Chunked SSD / Qwen4 Chunked GDN** | **`1,488.2 µs`** / **`469.7 µs`** | `277.36 ms` / `123.80 ms` | **`186.4×` / `263.6×`** |
| **RFC-164: FP8 Quant+Amax / Transpose+Quant+Amax (`4096²`)** | **`54.0 µs`** / **`65.2 µs`** | `486.2` (`267.6` C) / `677.5` (`363.7` C) | **`9.00×` (`4.96×` C) / `10.39×` (`5.58×` C)** |

---

## 1. All Inference Model Families — End-to-End Real-Hardware Overview

| Model Family | Warm Workload | Apple M5 Pro 64 GB (Metal 4 NAX) | NVIDIA CUDA (`A100-80GB` / `G4 Blackwell`) | Resident → Unload VRAM |
| :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B-A3B`** | HTTP/SSE `B=1` / Concurrent | **`132.2`** (`B=1` MTP) · **`258.9`** (`B=8` HTTP, `254.4` `temp=0.7`) | **`265.9`** (`B=1`, `2.10×` vLLM) · **`2,431.6`** Distinct (`1.23×` vLLM; `2,270.5` `t0.7`) · **`3,503.1`** Same (`1.60×` vLLM; `4,030.0` burst) (`B=32`, A100) | `31.9–32.9 GiB -> 0.00 GiB` |
| **`Gemma 4 Dense`** (`E2B`–`31B`) | Multimodal Chat & Vision (`BF16`/`Q8`/`Q4`) | E2B BF16 prefill **`6,596.7 tok/s`** (`108.8 ms` / 718t) · Q4 decode **`85.9 tok/s`** · Q8 **`67.3 tok/s`** · BF16 **`48.5 tok/s`** | SM80+ CUDA parity kernels (`qmv_geglu`, Split-KV FlashDecoding, GPU histogram sampling) | `6.13–8.64 GiB -> 0.00 GiB` |
| **`Fish Realtime1-Mini`** | ATD 320 ms chunks + Thinker 4-bit speech-in | ATD **`63.31 ms`** (**`5.05× RT`**, 26/26 100%) · Thinker TTFT **`336.4 ms`**, **`107.2 tok/s`** | `[G4 Blackwell]` ATD **`14.15 ms`** (**`22.61× RT`**, `3.96×` vs H200 PyTorch 56 ms, 26/26) · Thinker TTFT **`134.7 ms`**, **`296.9 tok/s`** | `9.06` / `19.40 GiB -> 0.00 GiB` |
| **`Strands Decider v2`** (`E2B`) | Text + Vision Tower structured routing | Text **`32.80 ms`** (1q) · **`256.28 ms`** (30q, `8.54 ms/q`) · Image **`125.85 ms`** (1q, **2.30×**) · **`217.99 ms`** (10q) | `[G4 Blackwell]` Text **`9.03 ms`** (1q, **13.6×** vs R0) · **`39.54 ms`** (30q, **`1.32 ms/q`**, `68.2k tok/s`) · Image **`29.98 ms`** (1q) · **`44.98 ms`** (10q, 490/490) | `8.94 GiB -> 0.00 GiB` |
| **`Cohere Transcribe 2.0 Nano`** | Dual-track verbatim + clean ASR | **`48.4–50.5 ms`** (`99–103× RT`, BF16 eng) · **`43.2 ms`** (`116×`, Q4) · `130.7×` (9.97 s) | **`74.8 ms`** dual (`77.0× RT`, `2.09×` `faster-whisper`) · `77.1 ms` single (`5.76 s` WAV) | `1.17–1.57 GiB -> 0.00 GiB` |
| **`VoxCPM2-8bit`** | 48 kHz TTS synthesis (4.6–7.2 s) | **`1.06–1.64 s`** (**`4.36–4.42× RT`**, `1.44×` vs `mlx-audio`) | **`4.40× RT`** (`1.17 s` / `5.12 s` audio, `+11%` vs prior `3.96×`) | `3.06–3.57 GiB -> 0.00 GiB` |
| **`IndexTTS-2.5`** | Zero-shot voice clone + BigVGANv2 | **`1.99 s`** / `6.40 s` audio (**`3.21× RT`**, `3.52×` speedup) | **`3.65× RT`** (`1.40 s` / `5.12 s` audio, **`3.44×`** speedup vs prior `5.19 s`) | `2.15–3.59 GiB -> 0.00 GiB` |
| **`ACE-Music-V1-Flash`** | 48 kHz stereo song generation | **`6.21–6.47 s`** / `10 s` stereo (**`1.55–1.61× RT`**, `4.0×` speedup) | **`1.49× RT`** (`20.11 s` / `30 s`) · `7.25 s` (`10 s`) · `12.07 s` (`15 s`, **`4.06×`**) | `7.10–7.26 GiB -> 0.00 GiB` |
| **`LTX-2.5`** (`22B INT8`) | Joint video + 48 kHz stereo AAC | Metal 4 NAX (23/23 GPU kernel & DiT/VAE tests verified) | **`14.9 s`** (`draft 25f`) · **`29.7 s`** (`balanced 49f`) | `37.1 GiB -> 0.00 GiB` |
| **`Unlimited-SVG`** (`Q8` / `Q4`) | DeepEncoder + 64-expert MoE SVG | **`2.60 s`** Q8 (`276.4 tok/s`) · **`2.18 s`** Q4 (`368.4 tok/s`) | **`1.66 s`** Q8 CLI e2e (**`1.94×`** speedup vs prior `3.22 s`) | `5.03–5.74 GiB -> 0.00 GiB` |

---

## 2. Cohort A — NVIDIA A100-SXM4-80GB (`2,039 GB/s`): Head-to-Head vs `vLLM 0.35.0` & `Ollama 0.40.22`

Source: [`2026-12-14-a100-80gb-unified-shootout.json`](../../benchmarks/results/2026-12-14-a100-80gb-unified-shootout.json).

### A1. Full OpenAI HTTP/SSE Matrix (`256 tokens`, Greedy / `temp=0.7`)

| Exact Same-Workload Comparison (A100-80GB HTTP/SSE, `256t`) | **`tensa serve`** 4b Marlin + INT8 GDN *(Greedy / `temp=0.7`)* | **`vllm serve 0.35.0`** `AWQ-INT4` *(Greedy / `temp=0.7`)* | Same-Host Speedup |
| :--- | ---: | ---: | :--- |
| **Warm-Cache Startup Time** | **`20.35 s`** (`19.9 s` lossless 8b, incl. repack) | `141.1 s` (weights + graph capture) | **`tensa` 6.9–7.1× faster** |
| **Resident VRAM → After Unload** | **`31.9 GiB -> 0.00 GiB`** (`32.9` 8b, `0` alloc) | `70.2 GiB` (permanently locked) | **`tensa` saves 38.3 GiB & frees 100%** |
| **Solo `B = 1`** *(Ollama `0.40.22`: `98.0 tok/s`)* | **`259.5`** / **`242.1 tok/s`** *(8b: `265.9 / 232.4`)* | `126.8` / `124.9 tok/s` | **`tensa` 2.05× / 1.94×** (`2.65×` Ollama) |
| **Distinct `B = 4`** | **`581.5`** / **`519.6 tok/s`** *(8b: `597.9 / 537.8`)* | `430.1` / `423.4 tok/s` | **`tensa` 1.35× / 1.23×** (`1.39×` 8b) |
| **Distinct `B = 8`** | **`1,138.0`** / **`1,044.2 tok/s`** *(8b: `1,148.8 / 988.3`)* | `706.8` / `699.2 tok/s` | **`tensa` 1.61× / 1.49×** (`1.63×` 8b) |
| **Distinct `B = 16`** | **`1,715.7`** / **`1,524.9 tok/s`** *(8b: `1,725.2 / 1,481.6`)* | `1,201.1` / `1,182.1 tok/s` | **`tensa` 1.43× / 1.29×** (`1.44×` 8b) |
| **Distinct `B = 32`** *(warm burst: `2,573.6 / 2,475.2`)* | **`2,431.6`** / **`2,270.5 tok/s`** *(8b: `2,388.5 / 2,119.4`)* | `1,972.8` / `1,945.0 tok/s` | **`tensa` 1.23× / 1.17×** (`1.30× / 1.27×` burst) |
| **SamePrompt `B = 8`** | **`1,617.6`** / **`1,290.5 tok/s`** *(8b: `1,455.5 / 1,316.3`)* | `742.4` / `725.7 tok/s` | **`tensa` 2.18× / 1.78×** |
| **SamePrompt `B = 16`** | **`2,375.6`** / **`2,106.0 tok/s`** *(8b: `2,392.1 / 1,895.7`)* | `1,302.8` / `1,258.6 tok/s` | **`tensa` 1.82× / 1.67×** |
| **SamePrompt `B = 32`** *(warm burst: `4,030.0`)* | **`3,503.1`** / **`2,885.0 tok/s`** *(8b: `3,487.9 / 2,791.0`)* | `2,195.8` / `2,096.2 tok/s` | **`tensa` 1.60× / 1.38×** (`1.84×` burst) |

### A2. Pure Engine Decode Ceiling (`m5_batched_decode_bench`, `B = 1..128`)

| Batch Size (A100-80GB) | Non-MTP Distinct | MTP `K=1/2` Distinct *(Greedy / `temp=0.7`)* | MTP `K=1` SamePrompt *(Greedy / `temp=0.7`)* | Roofline Highlights |
| :--- | ---: | ---: | ---: | :--- |
| **`B = 1 / 2 / 4`** | **`187.4` / `301.5` / `435.4`** | `B=2`: **`389.8`** (`K=2`) · `B=4`: **`639.9`** (`K=2`) | — | `B=1` `5.34 ms/step` (`step1=EXACT`) |
| **`B = 8`** | **`755.9 tok/s`** (`10.58 ms`) | **`998.8`** (`K=2`, 4b `1,016.7`) / **`913.2`** (`K=1`) | **`1,366.7 tok/s`** (`11.11 ms/cyc`, `EXACT`) | Stochastic `temp=0.7` within 3.5% of greedy |
| **`B = 16`** | **`1,139.4 tok/s`** (`14.04 ms`) | **`1,479.6`** (`4b: 1,492.6`) / **`1,431.1 tok/s`** | **`1,971.1`** / **`1,766.6 tok/s`** | `81.3%` Distinct / `90.8%` SamePrompt accept |
| **`B = 32`** | **`1,782.1 tok/s`** (`17.96 ms`) | **`3,256.8`** (`4b K=2`, `22.95 ms`) / **`2,960.7`** (`8b K=2`) | **`3,049.6`** / **`2,555.7 tok/s`** | RFC-132 `K=2` Distinct hits **3,257 tok/s (`1.65×` vLLM)** |
| **`B = 64`** | **`2,699.4 tok/s`** (`23.71 ms`) | **`3,088.5`** (`4b: 3,154.3`) / **`2,935.2 tok/s`** | **`3,912.0`** / **`3,484.9 tok/s`** | Breaks **3,154 tok/s Distinct** (`--dense-bits 4`) |
| **`B = 128`** | **`3,662.0 tok/s`** (`34.95 ms`) | **`3,794.0`** / **`3,598.0 tok/s`** | **`4,392.2`** / **`4,101.4 tok/s`** | **4,392 tok/s Peak** (`15.23 MiB/session` INT8 GDN) |

---

## 3. Cohort B — Apple M5 Pro 64 GB (`307 GB/s`, Metal 4 NAX)

Sources: [`2026-12-14-m5-pro-qwen4-rfc129.json`](../../benchmarks/results/2026-12-14-m5-pro-qwen4-rfc129.json) and [`2026-12-13-m5-pro-metal.json`](../../benchmarks/results/2026-12-13-m5-pro-metal.json).

| Protocol & Workload (Apple M5 Pro 64 GB) | Engine / Configuration | Measured Throughput | Notes |
| :--- | :--- | ---: | :--- |
| **HTTP/SSE `B = 1` Solo (`256t`)** | **`tensa`** (Metal 4 NAX, MTP `K=2` / no-MTP) | **`132.2`** / **`89.5 tok/s`** | **3.86× / 2.62× faster** than `mlx-vlm`; `5.22 s` load; `19.6 GiB` compact |
| **HTTP/SSE `B = 1` Solo (`256t`)** | **Prior Rust+MLX 0.32.5** / **`mlx-vlm 0.8.4`** | `99.4 tok/s` / `31.9–34.2 tok/s` | `mlx-vlm`: `7.07 s` load, `34.92 GiB` peak RAM |
| **HTTP/SSE `B = 4 / 8` Distinct (`128t`)** | **`tensa serve`** (lossless 8b + INT8 GDN, Greedy / `temp=0.7`) | **`190.5 / 258.9`** · `temp=0.7`: **`178.2 / 254.4 tok/s`** | Lossless stochastic Batched MTP within `1.7%` of greedy at `B=8` |
| **Pure Engine `B = 1 / 4 / 8` Non-MTP** | **`tensa`** (lossless 8b + INT8 GDN + 1-Step Overlap) | **`78.1 / 194.1 / 251.6 tok/s`** *(Distinct)* | Lossless 8b dense surpasses prior 4-bit dense (`237.3`) by `+6.0%` |
| **Pure Engine `B = 2 / 4 / 8` MTP `K=1`** | **`tensa`** (lossless 8b + INT8 GDN, Greedy / `temp=0.7`) | **`164.1 / 213.8 / 315.2`** · `temp=0.7`: **`167.3 / 214.6 / 310.1`** | SamePrompt (`dense_bits=4`): **`203.4 / 270.7 / 370.6 tok/s`** (**4.33×** vs `B=1`) |

---

## 4. Same-Host Multimodal Shootouts & `tensa-ops` CUDA Micro-Benchmarks

| Modality & Hardware Cohort | `tensa` (Optimized) | Same-Host Baseline(s) / Prior | Notes |
| :--- | :--- | :--- | :--- |
| **ASR — NVIDIA A100-80GB (`5.76 s` WAV)** | **`74.8 ms` (`77.0× RT`)** Dual · **`77.1 ms` (`74.7×`)** Single | `faster-whisper 1.2.1`: `156.1 ms` (`beam=1`), `204.9 ms` (`beam=5`) · PyTorch Whisper bf16: `181.2 ms` | **`2.09×` faster than `faster-whisper` (`2.74×` beam=5)** & **`2.42×` faster than PyTorch** |
| **ASR — Apple M5 Pro (`5.0 s` / `9.97 s`)** | **`48.4–50.5 ms` (`99–103× RT`)** BF16 Dual · **`43.2 ms` (`116×`)** Q4 Dual | Prior `tensa` BF16 Dual: `128.1 ms` · `whisper.cpp` Metal (`5.76 s`): `262.8 ms` | `2,116 tok/s` decoder (`3.65×`); `9.97 s` WAV in **`76.3 ms` (`130.7× RT`)** |
| **48 kHz TTS (`VoxCPM2-8bit`)** | M5 Pro: **`4.36–4.42× RT`** · A100-80GB: **`4.40× RT`** | M5 `mlx-audio 0.6.10`: `2.36–3.08× RT` · prior A100-80GB: `3.96× RT` | **`tensa` beats `mlx-audio` by 1.44×** |
| **Voice Clone (`IndexTTS-2.5`)** | M5 Pro: **`1.99 s` (`3.21× RT`)** · A100-80GB: **`1.40 s` (`3.65× RT`)** | Prior M5: `7.01 s` · Prior A100-80GB: `5.19 s` | **`3.52×` on M5 Pro & `3.44×` on A100-80GB** |
| **48 kHz Music (`ACE-Music-V1-Flash`)** | M5 Pro `10 s`: **`6.21 s` (`1.61× RT`)** · A100-80GB `30 s`: **`20.11 s` (`1.49× RT`)** | Prior M5 `10 s`: `25.00 s` · Prior A100-80GB `30 s`: `79.56 s` | **`4.03×` on M5 Pro & `3.96–4.06×` on A100-80GB** |
| **Image→SVG (`Unlimited-SVG`)** | M5 Pro: **`2.60 s` (Q8)** / **`2.18 s` (Q4)** · A100-80GB Q8: **`1.66 s`** | Prior M5 Q8: `8.14 s` · Prior A100-80GB Q8: `3.22 s` | **`3.13–3.73×` on M5 Pro & `1.94×` on A100-80GB** |

**`tensa-ops` CUDA Micro-Benchmarks (`cuda_bench`, NVIDIA A100-SXM4-80GB):**

| Kernel | Shape | Measured (A100-80GB) | Key Optimization |
| :--- | :--- | ---: | :--- |
| **`bf16_gemm`** | `2048×4096×4096` | **`154.25 TFLOPS`** (`445.5 µs`) | `128×128×32`, 3-stage `cp.async`, `ldmatrix.x4` double-buffer |
| **`qmm_4b` / `qmm_8b`** | `512×4096×4096` | **`53.67`** / **`50.29 TFLOPS`** | Vectorized nibble/byte dequant + 3-stage `cp.async` + Tensor Core MMA |
| **`bf16_gemv`** | `1×4096×4096` | **`1,838.3 GB/s`** (**90.2% HBM2e**) | 128-bit `uint4` vectorized loads/stores (`18.26 µs`) |
| **`f32_gemv` / `rmsnorm` / `qmv_8b`** | `1×1024×4096` / `1024×4096` / `1×4096×4096` | **`1,744.6`** / **`1,369.4`** / **`1,017.0 GB/s`** | Vectorized `uint4` + parallel-across-groups 8-bit QMV |

---

## 5. Community Cohort — Apple M2 Max 64 GB (Non-NAX Metal 4)

Source: [`2026-12-16-m2-max-qwen4-v0.5.5.json`](../../benchmarks/results/2026-12-16-m2-max-qwen4-v0.5.5.json).

| Protocol & Workload (Apple M2 Max 64 GB) | Measured Throughput | Notes |
| :--- | :--- | :--- |
| **MTP Depth Sweep `K=0/1/2/3` (`1024t`, Greedy / `temp=0.7`)** | **K=0: `62.6`/`58.1`** · **K=1: `82.9`/`76.0`** · **K=2: `81.7`/`82.0`** · **K=3: `68.5`/`56.9` tok/s** | On non-NAX Apple Silicon (M1–M4), `--draft-depth 1` or `2` beats `K=3` by +19% to +44% |
| **Prefill Scaling (`810 -> 12,235` prompt tokens)** | **`~195–276 tok/s`** | Consistent across long prompts |

---

## 6. Long-Context Cohort — Apple M4 Max 128 GB: 128K → 1M `PagedQ4Nvme` KV & Snapshots

Source: [`2026-12-17-m4-max-qwen4-1m-kv-snapshot.json`](../../benchmarks/results/2026-12-17-m4-max-qwen4-1m-kv-snapshot.json).

| Context Tier | Tokens | Cum Prefill (`tok/s`) | KV RAM+VRAM | NVMe Spill | CoW Fork | Decode (MTP `K=2`) | Snap Save | Snap Cold Reload | Reload Speedup | Needles |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`128K`** | `131,072` | `163.2 s` (**`803.2`**) | **`456.2 MiB`** | `0.86 GiB` | **`11.1 ms`** | **`89.2 tok/s`** | **`103.2 ms`** | **`78.2 ms`** | **`2,088×`** | **`3/3 PASS`** |
| **`256K`** | `262,144` | `379.6 s` (**`690.5`**) | **`456.2 MiB`** | `1.72 GiB` | **`12.0 ms`** | **`71.5 tok/s`** | **`904.9 ms`** | **`97.6 ms`** | **`3,891×`** | **`3/3 PASS`** |
| **`512K`** | `524,288` | `933.7 s` (**`561.5`**) | **`456.2 MiB`** | `3.44 GiB` | **`13.4 ms`** | **`66.1 tok/s`** | **`927.2 ms`** | **`167.7 ms`** | **`5,568×`** | **`3/3 PASS`** |
| **`1M`** | **`1,048,000`** | `2,703.5 s` (**`387.6`**) | **`456.2 MiB`** | `6.88 GiB` | **`14.7 ms`** | **`52.6 tok/s`** | **`3,235.8 ms`** | **`291.7 ms`** | **`9,268×`** | **`3/3 PASS`** |

---

## 7. Native Zero-PyTorch Training Benchmarks (Apple M5 Pro & NVIDIA Tesla T4)

### 7.1 PyTorch 2.11 FP64/BF16 Autograd Parity (NVIDIA Tesla T4 `sm_75`)

| Verification Case | Gradients Checked | Loss Err | Logprob Err | Worst BF16 Rel-L2 | Min FP64 Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen2 (QKV bias) — SFT** | 28/28 | `0.000302` | `0.001660` | `0.044077` | **`0.999837`** |
| **Qwen2 (QKV bias) — Linear RL** | 28/28 | `0.016224` | `0.001660` | `0.026545` | **`0.999886`** |
| **Qwen3 (per-head QK-norm) — SFT** | 28/28 | `0.001278` | `0.003932` | `0.037000` | **`0.999550`** |
| **Qwen3 (per-head QK-norm) — Linear RL** | 28/28 | `0.004199` | `0.003932` | `0.047365` | **`0.999140`** |
| **Packed Varlen vs Sequential SFT** | 28/28 | — | — | **`0.000000`** | **`1.000000`** |
| **KV-Cached Sampler vs Full Forward** | 8 tokens | — | `max_drift = 0.000000` | — | — |
| **NVRTC + `ptxas -v` (`sm_75/80/89/90`)** | All 6 Stage A kernels | — | — | **0 bytes register spill** | — |

### 7.2 Real 1.5B Training (`DeepSeek-R1-Distill-Qwen-1.5B`, 28L, 151,936 Vocab, Q4 QLoRA + 8-bit AdamW + `1.00 MiB` Apple CCE)

| Platform | Workload | Throughput / Metric | Wall Time | Peak GPU VRAM | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Apple M5 Pro (Metal 4 NAX)** | SFT Unpacked (`--micro-batch 1`) | `173–181 tok/s` | `2.34 s` (3 ep) | `1.84 GiB` | `1.00×` |
| **Apple M5 Pro (Metal 4 NAX)** | **SFT Packed Varlen (`--micro-batch 4`)** | **`478–536 tok/s`** | **`0.85 s`** (3 ep) | **`1.84 GiB`** | **`2.96×`** |
| **NVIDIA Tesla T4 (`sm_75`)** | SFT Unpacked (`mb=1`) | `145 tok/s` | `4.69 s` (2 ep) | `1.83 GiB` | `1.00×` |
| **NVIDIA Tesla T4 (`sm_75`)** | **SFT Packed Varlen (`mb=4`)** | **`298 tok/s`** | **`2.28 s`** (2 ep) | **`1.83 GiB`** | **`2.06×`** |
| **Apple M5 Pro** | Model Router (`14/28` truncated layers) | `100.0%` utility acc (`ece = 0.0000`) | `2.33 s` | `770 KiB` artifact | 2× lower depth |
| **Apple M5 Pro** | Context Cartridge (`K=16` soft prefix slots) | NLL `5.6154 -> 0.9076` (`ppl 2.48`) | `1.91 s` | **`48 KiB`** artifact | Frozen base |
| **M5 Pro & Tesla T4** | Interactive 7-Primitive HTTP/SSE RLOO Loop | Target token logprob `-7.3562 -> -0.5413` | `1.74 s` / `10.26 s` | `sample_drift 0.000012` (T4) | 0 Mock |
