# Tensa Zero-PyTorch Native GPU Training Guide

> **Back to:** [README](../../README.md) · [Inference Guide](inference.md) · [Benchmarks](benchmarks.md) · [Architecture](architecture.md) · [Interactive Training Page (GH Pages)](https://tyrchen.github.io/tensa/training.html)

`tensa` ships a **pure-Rust, zero-PyTorch native GPU post-training engine** (`crates/lm-train`, `crates/ops`, and `crates/server/src/train.rs`) running on **both Apple Silicon (Metal 2.4/3.1/4.0 NAX) and NVIDIA GPUs (CUDA `sm_75–sm_90+`)** with `#![forbid(unsafe_code)]`.

---

## Supported Training Modes

| Mode | CLI Command | Target Architectures | Highlights |
| :--- | :--- | :--- | :--- |
| **Causal LM SFT** | `tensa train sft` | `qwen2`, `qwen3`, `llama`, `mistral` | `1.00 MiB` Apple CCE (151k/262k vocab), Packed Varlen micro-batches (`2.06–2.96×`), Q4/Q8 QLoRA, LoRA+, 8-bit AdamW (`3.94×` smaller state), atomic BLAKE3 `--resume`, OOM `micro_batch` auto-backoff |
| **Zero-Copy DPO** | `tensa train dpo` | `qwen2`, `qwen3`, `llama`, `mistral` | Evaluates frozen reference policy $\pi_{\text{ref}}$ via `apply_lora = false` with **0 extra model VRAM**; analytical token gradients via `1.00 MiB` Apple CCE |
| **Generative GRPO / RLOO** | `tensa train grpo` | `qwen2`, `qwen3`, `llama`, `mistral` | Single-process zero-copy KV-cached rollouts sharing live weights (no vLLM/SGLang sidecar), GRPO / RLOO / Dr. GRPO + Schulman k3 KL + exact `sampling_logprob` & Shannon entropy tracking |
| **Model Router** | `tensa train router` | Any Causal LM backbone | Truncated-depth (`N <= L`, e.g., 14/28 layers) GPU hidden extraction + temperature-calibrated utility head $\arg\max_m (p_m(x) - \lambda c_m)$, ~770 KiB BLAKE3 artifact |
| **Context Cartridge** | `tensa train cartridge` | Any Causal LM backbone | Trains `K` learnable soft-prefix embedding slots on a frozen LLM (backpropagating through all `L` layers), supports SFT & exact full-vocab **Top-K KL distillation** (`48 KiB` for 1.5B `K=16`) |
| **Strands Decider LoRA / Head / RL** | `tensa train lora \| head \| rl` | Gemma 4 Strands Decider (`--features decide`) | BF16 / Q8 / Q4 QLoRA, calibrated residual heads, exact-KL RL, and zero-overhead PEFT hot-registration into `tensa serve` |
| **Interactive 7-Primitive HTTP/SSE API** | `tensa serve` → `/v1/train/sessions/*` | `qwen2`, `qwen3`, `llama`, `mistral` | Drives external multi-turn agent RL, GKD/SDFT distillation, and custom losses without modifying GPU kernels |

---

## Core Engine Innovations

1. **`1.00 MiB` Apple Cut Cross-Entropy (CCE)**: Computes exact full-vocabulary (151,936 / 262,144) cross-entropy and linear RL policy gradients inside a fixed `128 × 4096 × 2 B = 1.00 MiB` tile scratch — never materializing multi-gigabyte `[S, V]` logits.
2. **Packed Varlen Micro-Batching**: Packs `B` variable-length sequences into `[total_s, D]` with block-diagonal causal SDPA, per-sequence RoPE position resets, and dead `down_proj` recomputation elision — achieving **2.96×** SFT speedup on Apple M5 Pro (`478–536 tok/s`) and **2.06×** on NVIDIA Tesla T4 (`298 tok/s`) on real 1.5B models with **0 extra VRAM** and bit-exact gradient parity (`worst_rel_l2 = 0.000000`, `min_cos = 1.000000`).
3. **Zero-Materialization Q4/Q8 QLoRA + 8-bit AdamW + LoRA+**: Dequantizes frozen 4-bit/8-bit weights on the fly inside fused GEMM/backward kernels; 8-bit block-quantized AdamW shrinks optimizer states by **3.94×**; LoRA+ scales B-matrix learning rates independently.
4. **Zero-Allocation Static Planner (`--plan`) & Cloud Orchestration (`--target`)**: Reads only `config.json` and dataset line counts (0 GPU allocation) to predict VRAM, steps, wall-time, and recommend `Local` vs `KaggleT4` vs `ColabL4` vs `ColabA100`; dispatches remote jobs via `colt` and logs every run into SQLite (`tensa train runs`).
5. **Production Reliability**: Atomic temp-dir + `fsync` + rename checkpointing with BLAKE3 integrity verification (`save_state` / `load_state`), zero-VRAM host snapshots (`snapshot` / `restore_snapshot`), and automatic OOM `micro_batch` halving.

---

## CLI Workflows

### 1. Plan VRAM, Steps & Target Hardware (Zero GPU Allocation)

```bash
tensa train sft \
  --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft \
  --quant q4 --rank 16 --optim-8bit \
  --epochs 3 --batch 4 --micro-batch 4 --max-seq-len 128 --plan
```

### 2. Local Causal LM SFT, Atomic Resume, DPO & Generative GRPO

```bash
# Supervised Fine-Tuning (Q4 QLoRA + 8-bit AdamW + LoRA+ + Packed Varlen + Atomic Checkpoints)
tensa train sft \
  --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft \
  --checkpoint-dir ./ckpt_sft --save-every 20 \
  --quant q4 --rank 16 --lora-plus 4.0 --optim-8bit \
  --epochs 3 --batch 4 --micro-batch 4 --lr 3e-4

# Resume from atomic BLAKE3-verified checkpoint (restores FP32 masters + 8-bit AdamW + RNG + cursor)
tensa train sft \
  --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft \
  --resume ./ckpt_sft \
  --quant q4 --rank 16 --lora-plus 4.0 --optim-8bit \
  --epochs 5 --batch 4 --micro-batch 4 --lr 3e-4

# Zero-Copy Direct Preference Optimization (DPO)
tensa train dpo \
  --model deepseek-r1-1.5b --data prefs.jsonl --out ./peft_dpo \
  --quant q4 --rank 16 --optim-8bit --beta 0.1 --epochs 1 --batch 2

# Single-Process Zero-Copy Generative GRPO / RLOO / Dr. GRPO
tensa train grpo \
  --model deepseek-r1-1.5b --data prompts.jsonl --out ./peft_grpo \
  --algo rloo --group-size 4 --max-new-tokens 64 --kl-coef 0.04 \
  --quant q4 --rank 16 --optim-8bit --epochs 1 --batch 2
```

### 3. Lightweight Recipes: Model Router & Context Cartridge

```bash
# Truncated-depth calibrated Model Router (runs only first 14/28 layers for 2x lower routing latency)
tensa train router \
  --model deepseek-r1-1.5b --data router.jsonl --out ./router_out \
  --candidate fast-1.5b=0.1 --candidate frontier-70b=1.0 \
  --truncate-layers 14 --quant q4 --epochs 200 --lambda 0.2

# K-slot soft-prefix Context Cartridge (48 KiB artifact for 1.5B K=16, frozen base model)
tensa train cartridge \
  --model deepseek-r1-1.5b --data qa.jsonl --out ./cartridge_out \
  --slots 16 --quant q4 --epochs 5 --batch 4 --max-seq-len 64 --lr 3e-2
```

### 4. Built-In Cloud Orchestration (`colt`) & SQLite Run History

```bash
# Preview remote Kaggle T4x2 dispatch without spending quota
tensa train sft \
  --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_remote \
  --quant q4 --rank 16 --optim-8bit \
  --target kaggle --deadline 2h --dry-run

# Inspect local & remote training runs recorded in SQLite
tensa train runs --limit 20
```

---

## Interactive 7-Primitive HTTP/SSE Trainer API (`/v1/train/sessions/*`)

`tensa serve` exposes composable training primitives backed by dedicated per-session GPU worker actors (never blocking Tokio), atomic `Semaphore` concurrency caps, strict `deny_unknown_fields` validation, and canonicalized path sandboxing:

| Endpoint | Role |
| :--- | :--- |
| `POST / GET / DELETE /v1/train/sessions[/{id}]` | Create, list, inspect, or destroy a GPU training session (instant VRAM release) |
| `GET /v1/train/sessions/{id}/events` | Live SSE stream (`forward_backward`, `optim_step`, `sample`, `snapshot`, `export`, `session_closed`) |
| `POST /v1/train/sessions/{id}/forward` | Batched packed forward logprobs with `weights: "current" \| "base" \| "snapshot:<name>"` |
| `POST /v1/train/sessions/{id}/forward_backward` | `cross_entropy` or arbitrary `linear` per-token analytical gradients ($\partial \mathcal{L} / \partial \log \pi_\theta(y_t)$), `zeroGrad`, monotonic `seq` idempotency (`409 Conflict` on out-of-order replay) |
| `POST /v1/train/sessions/{id}/optim_step` | FP32 / 8-bit AdamW + LoRA+ + global gradient clipping with `seq` idempotency |
| `POST /v1/train/sessions/{id}/sample` | Single-process zero-copy KV-cached rollouts returning exact `completionIds`, `samplingLogprobs`, and Shannon `entropies` |
| `POST .../snapshot`, `.../restore`, `DELETE .../snapshots/{name}` | Zero-VRAM host adapter snapshots & instant rollback |
| `POST .../save_state`, `.../load_state` | Atomic BLAKE3-verified full-state checkpointing |
| `POST .../export` | Standard HuggingFace PEFT adapter export |

### External Agent / Python RL Loop Example

```bash
# 1. Create a Q4 QLoRA + 8-bit AdamW session
SID=$(curl -sf -X POST http://127.0.0.1:8420/v1/train/sessions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-r1-1.5b","quant":"q4","rank":16,"loraPlus":4.0,"optim8bit":true}' \
  | jq -r '.sessionId')

# 2. Sample G=4 rollouts with exact samplingLogprobs & entropies (zero weight-sync latency)
curl -sf -X POST "http://127.0.0.1:8420/v1/train/sessions/${SID}/sample" \
  -H "Content-Type: application/json" \
  -d '{"prompts":[{"prompt":"What is 6 * 7?"}],"n":4,"maxNewTokens":32,"temperature":1.0}' | jq

# 3. Score frozen reference policy pi_ref in ONE packed pass (0 extra VRAM)
curl -sf -X POST "http://127.0.0.1:8420/v1/train/sessions/${SID}/forward" \
  -H "Content-Type: application/json" \
  -d '{"examples":[{"prompt":"What is 6 * 7?","completion":" 42."}],"weights":"base"}' | jq

# 4. Inject analytical per-token RL coefficients & step optimizer
curl -sf -X POST "http://127.0.0.1:8420/v1/train/sessions/${SID}/forward_backward" \
  -H "Content-Type: application/json" \
  -d '{"examples":[{"inputIds":[1,5,12,18],"targets":[-100,-100,18,2]}],"loss":{"type":"linear","coeffs":[[0,0,-0.25,-0.25]]},"zeroGrad":true,"seq":1}' | jq

curl -sf -X POST "http://127.0.0.1:8420/v1/train/sessions/${SID}/optim_step" \
  -H "Content-Type: application/json" \
  -d '{"lr":3e-4,"seq":2}' | jq

# 5. Export PEFT adapter & release GPU memory
curl -sf -X POST "http://127.0.0.1:8420/v1/train/sessions/${SID}/export" \
  -H "Content-Type: application/json" -d '{"outDir":"./peft_rl"}' | jq
curl -sf -X DELETE "http://127.0.0.1:8420/v1/train/sessions/${SID}" | jq
```

---

## Verified Real-Hardware Training Numbers

Full tables and PyTorch 2.11 FP64/BF16 autograd parity results are archived in [Benchmarks](benchmarks.md#7-native-zero-pytorch-training-benchmarks-apple-m5-pro--nvidia-tesla-t4).
