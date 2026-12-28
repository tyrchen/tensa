"""Export Chotu-TTS v0.3 `.pt` checkpoints into compact `.ctts` v1 binary weights
for the zero-bloat pure-Rust `wasm32 + simd128` streaming engine (`tensa-chotu-tts-wasm`).

Usage:
    uv run --with torch --with numpy python3 models/chotu-tts/scripts/export_ctts_bin.py \
        --ckpt chotu_v03_bilingual_v13_s2_clean.pt \
        --out chotu_v0_3_stream_i8.ctts
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

CTTS_MAGIC = b"CTTS"
CTTS_VERSION = 1
FLAG_MATRIX_I8 = 1 << 0
FLAG_SMALL_F16 = 1 << 1
FLAG_CREAK_32 = 1 << 2
FLAG_NOISE_I8 = 1 << 3


def _f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def _small_bytes(arr: np.ndarray, use_f16: bool) -> bytes:
    if use_f16:
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    return _f32_bytes(arr)


def _matrix_bytes(mat: np.ndarray, use_i8: bool) -> bytes:
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    assert mat.ndim == 2, f"Expected 2D matrix, got {mat.shape}"
    if not use_i8:
        return _f32_bytes(mat)
    # Per-row symmetric INT8 quantization: w[r, c] ≈ q[r, c] * scale[r], q in [-127, 127].
    amax = np.max(np.abs(mat), axis=1)
    safe_amax = np.where(amax > 0.0, amax, 1.0)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype("<f4")
    inv_scales = np.where(amax > 0.0, 127.0 / safe_amax, 0.0).astype(np.float32)[:, None]
    q = np.clip(np.rint(mat * inv_scales), -127, 127).astype(np.int8)
    return scales.tobytes() + np.ascontiguousarray(q).tobytes()


def _noise_bytes(arr: np.ndarray, use_i8: bool) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not use_i8:
        return _f32_bytes(arr)
    amax = float(np.max(np.abs(arr)))
    scale = (amax / 127.0) if amax > 0.0 else 1.0
    q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
    return struct.pack("<f", scale) + np.ascontiguousarray(q).tobytes()


def export_ctts(
    ckpt_path: Path,
    out_path: Path,
    *,
    matrix_i8: bool = True,
    small_f16: bool = True,
    creak_32: bool = True,
    noise_i8: bool = True,
) -> int:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    p = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ck["pred_state_dict"].items()}
    v = {k: val.detach().cpu().numpy().astype(np.float32) for k, val in ck["vocoder_state_dict"].items()}

    flags = (
        (FLAG_MATRIX_I8 if matrix_i8 else 0)
        | (FLAG_SMALL_F16 if small_f16 else 0)
        | (FLAG_CREAK_32 if creak_32 else 0)
        | (FLAG_NOISE_I8 if noise_i8 else 0)
    )

    chunks: list[bytes] = [
        CTTS_MAGIC,
        struct.pack("<II", CTTS_VERSION, flags),
        struct.pack("<ff", float(p["lf0_mean"].reshape(())), float(p["lf0_std"].reshape(()))),
        _f32_bytes(p["mcep_mean"].reshape(48)),
        _f32_bytes(p["mcep_std"].reshape(48)),
        _matrix_bytes(p["emb.weight"].reshape(179, 96), matrix_i8),
    ]

    def write_looped(prefix: str, dim: int, heads: int, loops: int) -> None:
        hd = dim // heads
        chunks.append(_small_bytes(p[f"{prefix}.loop_emb"].reshape(loops, dim), small_f16))
        chunks.append(_small_bytes(p[f"{prefix}.sink_k"].reshape(loops, heads, 2, hd), small_f16))
        chunks.append(_small_bytes(p[f"{prefix}.sink_v"].reshape(loops, heads, 2, hd), small_f16))
        chunks.append(_f32_bytes(p[f"{prefix}.norm1.weight"].reshape(dim)))
        chunks.append(_f32_bytes(p[f"{prefix}.norm1.bias"].reshape(dim)))
        chunks.append(_matrix_bytes(p[f"{prefix}.qkv.weight"].reshape(3 * dim, dim), matrix_i8))
        chunks.append(_f32_bytes(p[f"{prefix}.qkv.bias"].reshape(3 * dim)))
        chunks.append(_matrix_bytes(p[f"{prefix}.out_proj.weight"].reshape(dim, dim), matrix_i8))
        chunks.append(_f32_bytes(p[f"{prefix}.out_proj.bias"].reshape(dim)))
        chunks.append(_f32_bytes(p[f"{prefix}.norm2.weight"].reshape(dim)))
        chunks.append(_f32_bytes(p[f"{prefix}.norm2.bias"].reshape(dim)))
        chunks.append(_matrix_bytes(p[f"{prefix}.ffn.w_gate_up.weight"].reshape(4 * dim, dim), matrix_i8))
        chunks.append(_f32_bytes(p[f"{prefix}.ffn.w_gate_up.bias"].reshape(4 * dim)))
        chunks.append(_matrix_bytes(p[f"{prefix}.ffn.w_down.weight"].reshape(dim, 2 * dim), matrix_i8))
        chunks.append(_f32_bytes(p[f"{prefix}.ffn.w_down.bias"].reshape(dim)))

    write_looped("encoder", dim=96, heads=4, loops=4)
    chunks.extend([
        _small_bytes(p["dur_head.0.weight"].reshape(32, 96), small_f16),
        _f32_bytes(p["dur_head.0.bias"].reshape(32)),
        _f32_bytes(p["dur_head.2.weight"].reshape(32)),
        struct.pack("<f", float(p["dur_head.2.bias"].reshape(()))),
        _matrix_bytes(p["dec_in.weight"].reshape(160, 102), matrix_i8),
        _f32_bytes(p["dec_in.bias"].reshape(160)),
        _matrix_bytes(p["dec_spk_proj.weight"].reshape(160, 128), matrix_i8),
        _f32_bytes(p["dec_spk_proj.bias"].reshape(160)),
        _small_bytes(p["dec_film.0.weight"].reshape(16, 128), small_f16),
        _f32_bytes(p["dec_film.0.bias"].reshape(16)),
        _matrix_bytes(p["dec_film.2.weight"].reshape(1280, 16), matrix_i8),
        _f32_bytes(p["dec_film.2.bias"].reshape(1280)),
    ])
    write_looped("decoder", dim=160, heads=4, loops=4)
    chunks.extend([
        _matrix_bytes(p["out_head.weight"].reshape(88, 160), matrix_i8),
        _f32_bytes(p["out_head.bias"].reshape(88)),
    ])

    # Vocoder: stem weight permuted [120, 88, 5] -> [120, 5, 88] -> [120, 440] for zero-copy time-major conv.
    stem_w = np.transpose(v["stem.0.weight"].reshape(120, 88, 5), (0, 2, 1)).reshape(120, 440)
    chunks.extend([
        _matrix_bytes(stem_w, matrix_i8),
        _f32_bytes(v["stem.0.bias"].reshape(120)),
        _f32_bytes(v["stem.1.weight"].reshape(120)),
        _f32_bytes(v["stem.1.bias"].reshape(120)),
    ])

    for bi in range(4):
        # Depthwise conv stored kernel-major [7, 120] for contiguous SIMD across channels.
        dw_w = np.transpose(v[f"blocks.{bi}.dwconv.weight"].reshape(120, 7), (1, 0))
        chunks.extend([
            _small_bytes(dw_w, small_f16),
            _f32_bytes(v[f"blocks.{bi}.dwconv.bias"].reshape(120)),
            _f32_bytes(v[f"blocks.{bi}.norm.weight"].reshape(120)),
            _f32_bytes(v[f"blocks.{bi}.norm.bias"].reshape(120)),
            _matrix_bytes(v[f"blocks.{bi}.pw1.weight"].reshape(240, 120), matrix_i8),
            _f32_bytes(v[f"blocks.{bi}.pw1.bias"].reshape(240)),
            _matrix_bytes(v[f"blocks.{bi}.pw2.weight"].reshape(120, 240), matrix_i8),
            _f32_bytes(v[f"blocks.{bi}.pw2.bias"].reshape(120)),
        ])

    c_frames = 32 if creak_32 else 64
    chunks.extend([
        _small_bytes(v["voc_film.0.weight"].reshape(16, 128), small_f16),
        _f32_bytes(v["voc_film.0.bias"].reshape(16)),
        _matrix_bytes(v["voc_film.2.weight"].reshape(960, 16), matrix_i8),
        _f32_bytes(v["voc_film.2.bias"].reshape(960)),
        _f32_bytes(v["out_norm.weight"].reshape(120)),
        _f32_bytes(v["out_norm.bias"].reshape(120)),
        _f32_bytes(v["tilt_head.weight"].reshape(120)),
        struct.pack("<f", float(v["tilt_head.bias"].reshape(()))),
        _matrix_bytes(v["head0.weight"].reshape(48, 120), matrix_i8),
        _f32_bytes(v["head0.bias"].reshape(48)),
        _f32_bytes(v["creak_head.weight"].reshape(48)),
        struct.pack("<f", float(v["creak_head.bias"].reshape(()))),
        _matrix_bytes(v["head2.weight"].reshape(771, 48), matrix_i8),
        _f32_bytes(v["head2.bias"].reshape(771)),
        struct.pack("<f", float(v["min_phase_scale"].reshape(()))),
        _noise_bytes(v["noise_re"].reshape(64, 257), noise_i8),
        _noise_bytes(v["noise_im"].reshape(64, 257), noise_i8),
        _noise_bytes(v["creak_re"][:c_frames].reshape(c_frames, 257), noise_i8),
        _noise_bytes(v["creak_im"][:c_frames].reshape(c_frames, 257), noise_i8),
    ])

    blob = b"".join(chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return len(blob)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fp32", action="store_true", help="Export lossless FP32 .ctts for parity checks")
    args = ap.parse_args()
    n = export_ctts(
        args.ckpt,
        args.out,
        matrix_i8=not args.fp32,
        small_f16=not args.fp32,
        creak_32=True,
        noise_i8=not args.fp32,
    )
    print(f"Exported {args.out} ({n:,} bytes = {n/1024:.1f} KB = {n/1e6:.3f} MB)")


if __name__ == "__main__":
    main()
