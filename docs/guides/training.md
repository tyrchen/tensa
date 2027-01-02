# Tensa Zero-PyTorch Native GPU Training Guide

> **Back to:** [README](../../README.md) · [Inference Guide](inference.md) · [Benchmarks](benchmarks.md) · [Architecture](architecture.md) · [Interactive Training Page (GH Pages)](https://tyrchen.github.io/tensa/training.html)

`tensa` ships a **pure-Rust, zero-PyTorch native GPU post-training engine** (`crates/lm-train`, `crates/ops`, and `crates/server/src/train.rs`) running on **both Apple Silicon (Metal 2.4/3.1/4.0 NAX) and NVIDIA GPUs (CUDA `sm_75–sm_90+`)**.

---

## Supported Training Modes

| Mode | CLI Command | Target Architectures | Highlights |
| :--- | :--- | :--- | :--- |
| **Causal LM SFT** | `tensa train sft` | `qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, `gemma3` | `1.00 MiB` Apple CCE (151k/262k vocab), native HF Jinja `chat_template`, token-budget packing (`--pack-tokens`), Packed Varlen (`2.06–2.96×`), direct pre-quantized MLX 4-bit/8-bit QLoRA, LoRA+, 8-bit AdamW (`3.94×` smaller state), atomic BLAKE3 `--resume`, OOM auto-backoff |
| **Zero-Copy DPO** | `tensa train dpo` | `qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, `gemma3` | Evaluates frozen reference policy $\pi_{\text{ref}}$ via `apply_lora = false` with **0 extra model VRAM**; analytical token gradients via `1.00 MiB` Apple CCE |
| **Generative GRPO / RLOO** | `tensa train grpo` | `qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, `gemma3` | Single-process zero-copy KV-cached rollouts sharing live weights, pluggable `--reward-cmd` external verifiers (sandboxed argv + timeout), GRPO / RLOO / Dr. GRPO + Schulman k3 KL |
| **ASR Domain-Term LoRA** | `tensa train asr` | Cohere Transcribe 2.0 (`nano` 456M / `full` 2B) | Teacher-forcing decoder state caching + analytical CE + KL-to-base LM-Head LoRA (`~544 KiB`), fused directly into GPU `lm_head` via `tensa serve --asr-lora` with **0 ms runtime overhead** |
| **Model Router** | `tensa train router` | Any Causal LM backbone | Truncated-depth (`N <= L`, e.g., 14/28 layers) GPU hidden extraction + temperature-calibrated utility head $\arg\max_m (p_m(x) - \lambda c_m)$, ~770 KiB BLAKE3 artifact |
| **Context Cartridge** | `tensa train cartridge` | Any Causal LM backbone | Trains `K` learnable soft-prefix embedding slots on a frozen LLM (backpropagating through all `L` layers), supports SFT & exact full-vocab **Top-K KL distillation** (`48 KiB` for 1.5B `K=16`) |
| **Strands Decider LoRA / Head / RL** | `tensa train decider {lora\|head\|rl}` | Gemma 4 Strands Decider (`--features decide`) | BF16 / Q8 / Q4 QLoRA, calibrated residual heads, exact-KL RL, and zero-overhead PEFT hot-registration into `tensa serve` |
| **Zero-Compile Python 3 Scripting (`tensa run`)** | `tensa run <script.py>` | Custom `tensa.Module` networks + all Causal LM backbones | Embedded PocketPy v2.2.1 (zero CPython/NumPy/PyTorch/rustc), `autocast("bf16"\|"fp16"\|"fp8")`, `tensa.checkpoint`, `tensa.StepRunner` whole-step zero-sync CUDA Graph, `@tensa.compile`, in-process 7-primitive `tensa.Session`, `py:`/`py-expr:` GRPO rewards, `--emit-stubs tensa.pyi`, split `--read-dir`/`--write-dir`/`--max-vram-mb` sandbox |
| **Interactive 7-Primitive HTTP/SSE API & Studio** | `tensa serve` → `/v1/train/sessions/*` + Studio `Train` tab | `qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, `gemma3` | Drives external multi-turn agent RL, GKD/SDFT distillation, live SSE loss/grad charts, Base vs LoRA A/B comparison, and SQLite run history (`/v1/train/runs`) |

---

## Core Engine Innovations

1. **`1.00 MiB` Apple Cut Cross-Entropy (CCE)**: Computes exact full-vocabulary (151,936 / 262,144) cross-entropy and linear RL policy gradients inside a fixed `128 × 4096 × 2 B = 1.00 MiB` tile scratch — never materializing multi-gigabyte `[S, V]` logits.
2. **Packed Varlen Micro-Batching**: Packs `B` variable-length sequences into `[total_s, D]` with block-diagonal causal SDPA, per-sequence RoPE position resets, and dead `down_proj` recomputation elision — achieving **2.96×** SFT speedup on Apple M5 Pro (`478–536 tok/s`) and **2.06×** on NVIDIA Tesla T4 (`298 tok/s`) on real 1.5B models with **0 extra VRAM** and bit-exact gradient parity (`worst_rel_l2 = 0.000000`, `min_cos = 1.000000`).
3. **Zero-Materialization Q4/Q8 QLoRA + 8-bit AdamW + LoRA+**: Dequantizes frozen 4-bit/8-bit weights on the fly inside fused GEMM/backward kernels; 8-bit block-quantized AdamW shrinks optimizer states by **3.94×**; LoRA+ scales B-matrix learning rates independently.
4. **Zero-Allocation Static Planner (`--plan`) & SQLite Run History**: Reads only `config.json` and dataset line counts (0 GPU allocation) to predict VRAM, steps, wall-time, and recommended GPU tier (`Local` vs `16 GiB T4` vs `24 GiB L4` vs `80 GiB A100`), and logs every training run into SQLite (`tensa train runs`).
5. **Production Reliability**: Atomic temp-dir + `fsync` + rename checkpointing with BLAKE3 integrity verification (`save_state` / `load_state`), zero-VRAM host snapshots (`snapshot` / `restore_snapshot`), and automatic OOM `micro_batch` halving.

---

## CLI Workflows

### 0. Fastest Start: From an Idea, Local File, or HuggingFace Dataset to a Published Model

`tensa` natively reads **Parquet** (`.parquet` files or shard folders), **`mmap` pre-tokenized `.tok.safetensors`**, **JSONL** (OpenAI `messages`, ShareGPT, Alpaca, `prompt/completion`, `text`), **CSV/TSV**, **Markdown/TXT**, and **HuggingFace Datasets (`hf:owner/repo[:subset][:split]`)** — with zero Python required. On first run, SFT datasets are automatically tokenized once and cached as `*.tok.safetensors` (`mmap` zero-copy on subsequent runs).

```bash
# Option A: One-line HuggingFace roundtrip (pull HF Parquet dataset -> train on single GPU -> push adapter back)
export HF_TOKEN=hf_...
tensa train auto \
  --data hf:tatsu-lab/alpaca \
  --out ./alpaca-lora \
  --push-to-hub your-org/alpaca-lora

# Option B: Turn a plain-language idea into a clean training JSONL, optionally push it as an HF dataset
tensa data synth \
  --idea "Classify customer tickets into strict JSON {category, priority}" \
  --count 50 --out tickets.jsonl \
  --push-to-hub your-org/ticket-sft

# Two-flag auto training on any local file (.parquet / .jsonl / .csv / .tok.safetensors / docs dir)
tensa train auto --data tickets.jsonl --out ./my_adapter

# Optional: pre-tokenize a large Parquet/HF dataset once into a portable mmap-ready .tok.safetensors file (0 GPU)
tensa data pack \
  --data hf:tatsu-lab/alpaca \
  --model qwen3-1.7b \
  --out ./alpaca-qwen3.tok.safetensors

# Audit a dataset BEFORE burning GPU time (lengths, truncation, train/eval leakage, multi-format cleaning)
tensa data inspect \
  --data tickets.jsonl --eval-data tickets_eval.jsonl \
  --model qwen3-1.7b --max-seq-len 512 --fix-out tickets_clean.jsonl --drop-truncated

# Quantitative offline evaluation comparing Base vs multiple PEFT adapters (+ CI/CD quality gates, LLM-as-a-Judge & failure export)
tensa eval \
  --model qwen3-1.7b --data test.parquet \
  --adapter v1=./peft_v1 --adapter v2=./peft_v2 \
  --metric json-keys:category,priority --min-pass-rate 0.9 --max-regressions 0 \
  --judge gpt-4o-mini --export-failures ./failures.jsonl --out ./eval_results.json

# Version-controlled YAML training recipes & single-GPU hyperparameter sweep (zero base-model reload)
tensa train init --out train.yaml
tensa train run --config train.yaml
tensa train sweep --config train.yaml --max-trials 8

# Push any local adapter, merged model, or dataset file/directory to HuggingFace Hub
tensa push --path ./my_adapter --repo your-org/ticket-lora --private
tensa push --path ./alpaca-qwen3.tok.safetensors --repo your-org/alpaca-tok --dataset
```

### 1. Plan VRAM, Steps & Target Hardware (Zero GPU Allocation)

```bash
tensa train sft \
  --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft \
  --quant q4 --rank 16 --optim-8bit \
  --epochs 3 --batch 4 --micro-batch 4 --max-seq-len 128 --plan
```

### 2. Local Causal LM SFT, Atomic Resume, DPO & Generative GRPO

```bash
# Supervised Fine-Tuning (Q4 QLoRA + 8-bit AdamW + LoRA+ + Token-Budget Packing + Intra-Epoch Eval/Save + System Prompt)
tensa train sft \
  --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft \
  --system "You are a strict JSON classifier." \
  --checkpoint-dir ./ckpt_sft --save-every 20 --eval-every-steps 100 \
  --quant q4 --rank 16 --lora-plus 4.0 --optim-8bit \
  --epochs 3 --batch 4 --micro-batch 4 --pack-tokens 2048 --lr 3e-4

# Resume from atomic BLAKE3-verified checkpoint (restores FP32 masters + 8-bit AdamW + RNG + cursor)
tensa train sft \
  --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft \
  --resume ./ckpt_sft \
  --quant q4 --rank 16 --lora-plus 4.0 --optim-8bit \
  --epochs 5 --batch 4 --micro-batch 4 --lr 3e-4

# Zero-Copy Direct Preference Optimization (DPO — optionally warm-start from SFT via --init-adapter, auto held-out eval + early stopping)
tensa train dpo \
  --model deepseek-r1-1.5b --data prefs.jsonl --out ./peft_dpo \
  --init-adapter ./peft_sft --targets all --quant q4 --rank 16 --optim-8bit --beta 0.1 --epochs 2 --batch 2

# Single-Process Zero-Copy Generative GRPO / RLOO / Dr. GRPO (zero-code built-in or external verifier + held-out eval)
tensa train grpo \
  --model deepseek-r1-1.5b --data prompts.jsonl --out ./peft_grpo \
  --init-adapter ./peft_sft --algo rloo --group-size 4 --max-new-tokens 64 --kl-coef 0.04 \
  --reward json-keys:category,priority \
  --quant q4 --rank 16 --optim-8bit --epochs 2 --batch 2

# Cohere Transcribe 2.0 ASR Domain-Term LoRA (~544 KiB artifact, KL-anchored)
tensa train asr \
  --model nano --data asr_pairs.jsonl --out ./asr_lora \
  --language en --rank 16 --kl-coef 0.1 --epochs 30 --lr 3e-3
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

### 4. Deploy, Merge & Route Trained Artifacts

```bash
# Offline zero-VRAM merge of a trained PEFT LoRA adapter into a standalone HF checkpoint
tensa train merge --model deepseek-r1-1.5b --adapter ./peft_sft --out ./merged_model

# Run local GPU chat directly with a trained PEFT adapter (auto-loads base model & system prompt from manifest.json)
tensa chat --adapter ./peft_sft "Summarize our release policy."

# Or combine a PEFT LoRA adapter + Context Cartridge on an explicit base model
tensa chat --model deepseek-r1-1.5b --adapter ./peft_sft --cartridge ./cartridge_out "Summarize our release policy."

# Serve Causal LM + hot-swappable PEFT adapters, Context Cartridges, Model Router, and ASR LoRA
tensa serve \
  --lm-model deepseek-r1-1.5b --lm-adapter sft=./peft_sft \
  --lm-cartridge docs=./cartridge_out --lm-router default=./router_out \
  --asr-lora ./asr_lora

# Route a query with a trained truncated-depth Model Router directly from CLI
tensa route --model deepseek-r1-1.5b --router ./router_out --lambda 0.2 "Write a formal proof of Fermat's Little Theorem."

# Inspect training runs recorded in SQLite (table or --json)
tensa train runs --limit 20
```

### 5. Zero-Compile Embedded Python 3 Scripting (`tensa run`)

When you want custom loss functions, custom `tensa.Module` architectures, or bespoke RL/distillation training loops without waiting for `cargo build` — and without installing CPython, NumPy, or PyTorch — run Python 3 scripts directly inside `tensa`'s embedded **PocketPy v2.2.1** runtime (`crates/pocketpy-sys` + `crates/script`):

- **Zero-Copy Native GPU Execution**: Every `Tensor`, `Variable`, `Optimizer`, and `Session` is an opaque handle backed by native Rust Metal/CUDA buffers with deterministic RAII reclamation via `with tensa.scope():`.
- **Hardware-Limit Primitives**: `with tensa.autocast("bf16" | "fp16" | "fp8"):`, `tensa.GradScaler`, `tensa.checkpoint(fn, *args)` activation recomputation, `with tensa.audit_sync("warn" | "error"):`, `@tensa.compile` JIT fusion, and `tensa.StepRunner.run_step_zero_sync(...)` (whole-step zero-sync CUDA Graph capture/replay with a 16-byte GPU `device_step` control buffer).
- **PyTorch-Ergonomic `tensa.Module` & IDE Autocomplete**: Recursive `parameters()` / `named_parameters()`, `state_dict()`, `save_safetensors()` / `load_safetensors()`, sandboxed multi-file local `import`, in-process 7-primitive `tensa.Session`, and complete PEP 484 stubs via `--emit-stubs tensa.pyi`.
- **Hardened Defense-in-Depth Sandbox**: No `os`/`subprocess`/`socket`/`ctypes`; split read-only (`--read-dir`) and read-write (`--write-dir`) canonicalized directory whitelists, VM heap cap (`--max-heap-mb`), VRAM budget cap (`--max-vram-mb`), and wall-clock timeout (`--timeout-ms`). The same isolated VM also powers in-process GRPO reward verifiers (`--reward py:./reward.py` and `--reward py-expr:...`).

```bash
# Run the bundled BF16 + activation checkpoint + zero-sync StepRunner showcase
tensa run --device auto --stats crates/script/examples/amp_checkpoint_module.py

# Sandboxed execution with split read/write directories, VRAM cap, and strict sync auditing
tensa run --read-dir ./models --write-dir ./runs --max-vram-mb 8192 --audit-sync train.py

# Export complete PEP 484 type stubs for Pyright / Pylance / mypy
tensa run --emit-stubs tensa.pyi

# Run GRPO with an in-process sandboxed Python reward script (zero subprocess fork overhead)
tensa train grpo --model qwen3-1.7b --data prompts.jsonl --out ./peft_grpo --reward py:./reward.py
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

Full tables — including the latest **2027-01-01 NVIDIA A100-SXM4-40GB full-stack shootout vs `PyTorch 2.14.1+cu130` & `PEFT 0.22.0`** (`Qwen3-1.7B` SFT `9,388 tok/s` BF16 / `7,881 tok/s` Q4, 8/9 Universal CUDA wins `1.84×–19.67×`, 5/5 Audio CUDA wins `1.73×–15.20×`, and `191.6 TFLOPS` E2E BF16 Transformer Layer `1.47×` Eager / `1.15×` `torch.compile`), plus Apple M5 Pro and Tesla T4 PyTorch FP64 autograd parity results — are archived in [Benchmarks](benchmarks.md).
