"""Bridge a `tensa-chotu-tts` checkpoint (`.safetensors` + `.json`) into upstream
`KingNish24/chotu-tts` v0.3 `.pt` format for drop-in `training/export_onnx.py` export.

Usage:
    uv run --no-project --with torch --with safetensors python3 export_to_upstream_pt.py \
        --safetensors runs/v03_s3/checkpoints/v03_s3_latest.safetensors \
        --out runs/v03_s3/chotu_v03_bilingual.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safetensors", required=True, help="tensa-chotu-tts .safetensors checkpoint")
    ap.add_argument("--meta", default=None, help="Companion .json metadata (defaults to sibling .json)")
    ap.add_argument("--out", required=True, help="Output upstream-compatible .pt checkpoint")
    args = ap.parse_args()

    st_path = Path(args.safetensors)
    meta_path = Path(args.meta) if args.meta else st_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tensors = load_file(str(st_path))

    pred_sd: dict[str, torch.Tensor] = {}
    voc_sd: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        if k.startswith("pred."):
            sub = k[len("pred.") :]
            if sub in ("lf0_mean", "lf0_std") and v.numel() == 1:
                v = v.reshape(())
            pred_sd[sub] = v.float().contiguous()
        elif k.startswith("voc."):
            sub = k[len("voc.") :]
            if sub == "min_phase_scale" and v.numel() == 1:
                v = v.reshape(())
            voc_sd[sub] = v.float().contiguous()
        else:
            raise ValueError(f"Unexpected tensor prefix: {k}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "version": meta.get("version", "0.3"),
        "step": meta.get("step", 0),
        "voices": meta["voices"],
        "predictor_config": meta["predictor_config"],
        "vocoder_config": meta["vocoder_config"],
        "pred_state_dict": pred_sd,
        "vocoder_state_dict": voc_sd,
        "bos_eos": True,
    }
    torch.save(ckpt, out_path)
    print(
        f"[bridge] wrote {out_path} (pred={len(pred_sd)} tensors, voc={len(voc_sd)} tensors, "
        f"voices={len(ckpt['voices'])})"
    )


if __name__ == "__main__":
    main()
