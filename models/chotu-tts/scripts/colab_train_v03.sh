#!/usr/bin/env bash
# Generic Colab / NVIDIA CUDA 3-stage training launcher for `tensa-chotu-tts`.
# Required env vars:
#   HF_TOKEN         HuggingFace token (passed via colt --env, never hardcoded)
#   DATASET_REPO     HF dataset repo containing `chotu_v03_bilingual.lance/`
#   OUT_REPO         HF model repo for immediate off-VM checkpoint persistence
#   TENSA_REPO_URL   Git URL of tensa fork/branch (default: https://github.com/tyrchen/tensa.git)
#   TENSA_BRANCH     Branch to build (default: feat/chotu-v03)
set -euo pipefail

export HF_HUB_DISABLE_XET=1
export RUST_LOG="${RUST_LOG:-info}"
WORK="${WORK_DIR:-/content/chotu_v03_work}"
mkdir -p "$WORK/runs" "$WORK/assets"
cd "$WORK"

echo "=== [0/5] GPU & Toolchain Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.0
  export PATH="$HOME/.cargo/bin:$PATH"
fi
export PATH="$HOME/.cargo/bin:$PATH"
rustc --version

echo "=== [1/5] Build tensa-chotu-tts (--features cuda) ==="
TENSA_DIR="$WORK/tensa"
if [ ! -d "$TENSA_DIR/.git" ]; then
  git clone --depth 1 --branch "${TENSA_BRANCH:-feat/chotu-v03}" "${TENSA_REPO_URL:-https://github.com/tyrchen/tensa.git}" "$TENSA_DIR"
else
  git -C "$TENSA_DIR" fetch --depth 1 origin "${TENSA_BRANCH:-feat/chotu-v03}" && git -C "$TENSA_DIR" reset --hard FETCH_HEAD
fi
cargo build --release --manifest-path "$TENSA_DIR/Cargo.toml" -p tensa-chotu-tts --features cuda --bin tensa-chotu-tts
BIN="$TENSA_DIR/target/release/tensa-chotu-tts"
"$BIN" smoke-test

echo "=== [2/5] Pull Lance Dataset & Reference Weights ==="
python3 - <<'PY'
import os, torch
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import save_file

work = Path(os.environ.get("WORK_DIR", "/content/chotu_v03_work"))
assets = work / "assets"
token = os.environ.get("HF_TOKEN")

# 1. Official Chotu-TTS v0.3 warm-start -> safetensors
pt = hf_hub_download("KingNish/Chotu-TTS-v0.3", "chotu_tts_v0_3.pt")
ck = torch.load(pt, map_location="cpu", weights_only=False)
st = {f"pred.{k}": v.detach().cpu().contiguous().float() for k, v in ck["pred_state_dict"].items()}
st.update({f"voc.{k}": v.detach().cpu().contiguous().float() for k, v in ck["vocoder_state_dict"].items()})
save_file(st, str(assets / "chotu_tts_v0_3.safetensors"))

# 2. WeSpeaker ResNet34 -> safetensors (for Stage 3 WSS)
ws_pt = hf_hub_download("Wespeaker/wespeaker-voxceleb-resnet34-LM", "avg_model")
ws_sd = torch.load(ws_pt, map_location="cpu", weights_only=False)
if isinstance(ws_sd, dict) and "state_dict" in ws_sd:
    ws_sd = ws_sd["state_dict"]
ws_clean = {k.removeprefix("module."): v.detach().cpu().contiguous().float() for k, v in ws_sd.items() if isinstance(v, torch.Tensor) and not k.removeprefix("module.").startswith("projection")}
save_file(ws_clean, str(assets / "wespeaker_resnet34.safetensors"))

# 3. Lance dataset from HF
ds_repo = os.environ["DATASET_REPO"]
snapshot_download(ds_repo, repo_type="dataset", local_dir=str(work / "dataset"), token=token)
print("ASSETS_READY")
PY

LANCE_PATH="$WORK/dataset/chotu_v03_bilingual.lance"
VOICES="af_heart,af_bella,af_nicole,am_adam,am_fenrir,am_michael,bf_emma,bm_lewis,zf_xiaoyan,zf_wenjing,zf_lingling,zm_haoran,zm_mingyuan,zm_chenxi"

upload_stage() {
  local stage_tag="$1"
  local ckpt_dir="$2"
  python3 - "$stage_tag" "$ckpt_dir" <<'PY'
import os, sys
from huggingface_hub import HfApi
stage_tag, ckpt_dir = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
repo = os.environ["OUT_REPO"]
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=ckpt_dir, path_in_repo=stage_tag, repo_id=repo, repo_type="model")
print(f"[HF] uploaded {ckpt_dir} -> {repo}/{stage_tag}", flush=True)
PY
}

echo "=== [3/5] Stage 1: Duration Path (3,000 steps) ==="
"$BIN" train \
  --lance "$LANCE_PATH" --stage 1 --steps "${S1_STEPS:-3000}" \
  --batch-size 16 --crop-frames 96 --num-speakers 14 \
  --lr 3e-4 --init-weights "$WORK/assets/chotu_tts_v0_3.safetensors" \
  --voices "$VOICES" --log-every 100 --eval-every 0 --save-every 1000 \
  --out-dir "$WORK/runs/s1"
upload_stage "s1" "$WORK/runs/s1/checkpoints"

echo "=== [4/5] Stage 2: Acoustic Decoder (8,000 steps) ==="
"$BIN" train \
  --lance "$LANCE_PATH" --stage 2 --steps "${S2_STEPS:-8000}" \
  --batch-size 16 --crop-frames 96 --num-speakers 14 \
  --lr 2e-4 --init-weights "$WORK/runs/s1/checkpoints/v03_s1_latest.safetensors" \
  --voices "$VOICES" --log-every 200 --eval-every 0 --save-every 2000 \
  --out-dir "$WORK/runs/s2"
upload_stage "s2" "$WORK/runs/s2/checkpoints"

echo "=== [5/5] Stage 3: E2E Joint + MPD/MRD + Mel/STFT + WeSpeaker WSS (12,000 steps, detach_lf0=true) ==="
"$BIN" train \
  --lance "$LANCE_PATH" --stage 3 --steps "${S3_STEPS:-12000}" \
  --batch-size 8 --crop-frames 64 --num-speakers 14 \
  --lr 1e-4 --lr-voc-mult 0.25 --lr-d 2e-4 --detach-lf0 true \
  --init-weights "$WORK/runs/s2/checkpoints/v03_s2_latest.safetensors" \
  --wespeaker "$WORK/assets/wespeaker_resnet34.safetensors" --w-wss 2.0 --wss-every 4 \
  --voices "$VOICES" --log-every 200 --eval-every 1000 --save-every 2000 \
  --out-dir "$WORK/runs/s3"
upload_stage "s3" "$WORK/runs/s3/checkpoints"

echo "=== ALL 3 STAGES COMPLETE ==="
