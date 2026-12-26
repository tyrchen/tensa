#!/usr/bin/env python3
"""Offline weight converter and golden reference builder for Fun-CosyVoice 3.0.

Converts an official ``FunAudioLLM/Fun-CosyVoice3-0.5B-2512`` checkpoint directory
(``cosyvoice3.yaml``, ``llm.rl.pt`` / ``llm.pt``, ``flow.pt``, ``hift.pt``,
``campplus.onnx``, ``speech_tokenizer_v3.onnx``, ``CosyVoice-BlankEN``) into the
canonical zero-Python / zero-ONNX Safetensors layout defined by ``clade:DES-526``:

    <out-dir>/
      config.json
      tokenizer.json
      llm.safetensors
      flow.safetensors
      hift.safetensors
      campplus.safetensors
      speech_tokenizer_v3.safetensors

This tool runs strictly offline at conversion/packaging time; ``tensa`` never
invokes Python or ONNX Runtime during inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_VERSION = 1
DEFAULT_GROUP_SIZE = 64

# Canonical Fun-CosyVoice3-0.5B-2512 architecture defaults (cosyvoice3.yaml).
DEFAULT_CONFIG: Dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "architecture": "fun-cosyvoice3",
    "model_type": "cosyvoice3",
    "sample_rate": 24000,
    "token_frame_rate": 25,
    "token_mel_ratio": 2,
    "chunk_size": 25,
    "num_decoding_left_chunks": -1,
    "llm_variant": "rl",
    "dtype": "bfloat16",
    "llm": {
        "llm_input_size": 896,
        "llm_output_size": 896,
        "speech_token_size": 6561,
        "extended_vocab_size": 200,
        "mix_ratio": [5, 15],
        "endofprompt_token_id": 151646,
        "sos_token_id": 6561,
        "eos_token_id": 6562,
        "task_id_token_id": 6563,
        "fill_token_id": 6564,
        "qwen2": {
            "hidden_size": 896,
            "intermediate_size": 4864,
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 32768,
            "tie_word_embeddings": True,
        },
        "sampling": {
            "top_p": 0.8,
            "top_k": 25,
            "win_size": 10,
            "tau_r": 0.1,
            "max_token_text_ratio": 20.0,
            "min_token_text_ratio": 2.0,
        },
    },
    "flow": {
        "input_size": 80,
        "output_size": 80,
        "spk_embed_dim": 192,
        "vocab_size": 6561,
        "token_mel_ratio": 2,
        "pre_lookahead_len": 3,
        "pre_lookahead_channels": 1024,
        "cfm": {
            "in_channels": 240,
            "spk_emb_dim": 80,
            "sigma_min": 1e-6,
            "solver": "euler",
            "t_scheduler": "cosine",
            "inference_cfg_rate": 0.7,
            "n_timesteps": 10,
        },
        "dit": {
            "dim": 1024,
            "depth": 22,
            "heads": 16,
            "dim_head": 64,
            "ff_mult": 2,
            "mel_dim": 80,
            "mu_dim": 80,
            "spk_dim": 80,
            "out_channels": 80,
            "static_chunk_size": 50,
            "num_decoding_left_chunks": -1,
            "conv_pos_kernel_size": 31,
            "conv_pos_groups": 16,
        },
    },
    "hifigan": {
        "in_channels": 80,
        "base_channels": 512,
        "nb_harmonics": 8,
        "sampling_rate": 24000,
        "nsf_alpha": 0.1,
        "nsf_sigma": 0.003,
        "nsf_voiced_threshold": 10.0,
        "upsample_rates": [8, 5, 3],
        "upsample_kernel_sizes": [16, 11, 7],
        "istft_n_fft": 16,
        "istft_hop_len": 4,
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "source_resblock_kernel_sizes": [7, 7, 11],
        "source_resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "lrelu_slope": 0.1,
        "audio_limit": 0.99,
        "conv_pre_look_right": 4,
        "causal": True,
        "f0_predictor": {
            "in_channels": 80,
            "cond_channels": 512,
            "num_class": 1,
        },
    },
    "mel": {
        "n_fft": 1920,
        "num_mels": 80,
        "sampling_rate": 24000,
        "hop_size": 480,
        "win_size": 1920,
        "fmin": 0.0,
        "fmax": None,
        "center": False,
    },
    "speech_tokenizer": {
        "n_mels": 128,
        "n_audio_ctx": 1500,
        "n_audio_state": 1280,
        "n_audio_head": 20,
        "n_audio_layer": 12,
        "fsmn_kernel_size": 31,
        "n_codebook_size": 6561,
        "fsq_dim": 8,
        "fsq_level": 3,
        "fsq_scale": 0.9990000128746033,
        "rope_theta": 10000.0,
    },
    "campplus": {
        "sample_rate": 16000,
        "feat_dim": 80,
        "embedding_size": 192,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safetensors_raw(
    path: Path,
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Minimal pure-Python Safetensors writer (zero external dependency fallback)."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    ordered_payloads: List[bytes] = []
    for key in sorted(tensors.keys()):
        dtype, shape, raw = tensors[key]
        end = offset + len(raw)
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        ordered_payloads.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for payload in ordered_payloads:
            f.write(payload)
    tmp.replace(path)


def fuse_weight_norm_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Fuses PyTorch legacy (`weight_g`/`weight_v`) and new (`parametrizations.weight.original0`/`original1`) weight norms."""
    import torch

    out: Dict[str, Any] = {}
    consumed = set()

    for key in list(state_dict.keys()):
        if key in consumed:
            continue
        if key.endswith(".weight_g"):
            prefix = key[: -len(".weight_g")]
            v_key = f"{prefix}.weight_v"
            if v_key in state_dict:
                g = state_dict[key].float()
                v = state_dict[v_key].float()
                dims = tuple(i for i in range(v.ndim) if g.shape[i] == 1) or tuple(range(1, v.ndim))
                norm = torch.linalg.vector_norm(v, dim=dims, keepdim=True).clamp(min=1e-12)
                out[f"{prefix}.weight"] = (v * (g / norm)).to(state_dict[v_key].dtype)
                consumed.add(key)
                consumed.add(v_key)
                continue
        if key.endswith(".parametrizations.weight.original0"):
            prefix = key[: -len(".parametrizations.weight.original0")]
            v_key = f"{prefix}.parametrizations.weight.original1"
            if v_key in state_dict:
                g = state_dict[key].float()
                v = state_dict[v_key].float()
                dims = tuple(i for i in range(v.ndim) if g.shape[i] == 1) or tuple(range(1, v.ndim))
                norm = torch.linalg.vector_norm(v, dim=dims, keepdim=True).clamp(min=1e-12)
                out[f"{prefix}.weight"] = (v * (g / norm)).to(state_dict[v_key].dtype)
                consumed.add(key)
                consumed.add(v_key)
                continue

    for key, val in state_dict.items():
        if key in consumed:
            continue
        if key.endswith(".num_batches_tracked"):
            continue
        out[key] = val
    return out


def affine_quantize_matrix(
    weight: Any,
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Tuple[Any, Any, Any]:
    """MLX-compatible per-group affine quantization along the last dimension.

    Returns ``(packed_u32, scales_f16, biases_f16)`` matching ``tensa-ops`` ``SharedInferOps``
    affine ``qmv``/``qmm`` layout.
    """
    import torch

    if bits not in (4, 8):
        raise ValueError(f"unsupported affine quant bits: {bits}")
    if weight.ndim != 2:
        raise ValueError(f"expected 2D matrix for affine quant, got shape {tuple(weight.shape)}")
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"cols ({cols}) must be divisible by group_size ({group_size})")

    w = weight.float().reshape(rows, cols // group_size, group_size)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    q_max = float((1 << bits) - 1)
    scales = ((w_max - w_min) / q_max).clamp(min=1e-8)
    biases = w_min
    q = torch.round((w - biases) / scales).clamp(0, q_max).to(torch.int64)

    vals_per_u32 = 32 // bits
    q_flat = q.reshape(rows, cols // vals_per_u32, vals_per_u32)
    packed = torch.zeros((rows, cols // vals_per_u32), dtype=torch.int64)
    for i in range(vals_per_u32):
        packed |= q_flat[:, :, i] << (i * bits)
    packed_u32 = packed.to(torch.uint32)
    return (
        packed_u32.contiguous(),
        scales.squeeze(-1).to(torch.float16).contiguous(),
        biases.squeeze(-1).to(torch.float16).contiguous(),
    )


def dequantize_affine_matrix(
    packed_u32: Any,
    scales: Any,
    biases: Any,
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Any:
    """Reference dequantizer used for conversion self-verification."""
    import torch

    vals_per_u32 = 32 // bits
    mask = (1 << bits) - 1
    rows, packed_cols = packed_u32.shape
    cols = packed_cols * vals_per_u32
    p = packed_u32.to(torch.int64)
    unpacked = [((p >> (i * bits)) & mask) for i in range(vals_per_u32)]
    q = torch.stack(unpacked, dim=-1).reshape(rows, cols // group_size, group_size).float()
    s = scales.float().unsqueeze(-1)
    b = biases.float().unsqueeze(-1)
    return (q * s + b).reshape(rows, cols)


def extract_speech_tokenizer_v3_onnx(onnx_path: Path) -> Dict[str, Any]:
    """Extracts canonical PyTorch-layout tensors from ``speech_tokenizer_v3.onnx``."""
    import onnx
    from onnx import numpy_helper
    import torch

    model = onnx.load(str(onnx_path))
    init_map = {init.name: init for init in model.graph.initializer}
    const_map: Dict[str, Any] = {}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    const_map[node.output[0]] = numpy_helper.to_array(attr.t)

    def get_tensor(name: str, transpose: bool = False) -> Optional[Any]:
        if name in init_map:
            arr = numpy_helper.to_array(init_map[name]).copy()
        elif name in const_map:
            arr = const_map[name].copy()
        else:
            return None
        t = torch.from_numpy(arr)
        if transpose and t.ndim == 2:
            t = t.t().contiguous()
        return t

    def get_bias(node: Any) -> Optional[Any]:
        for inp in node.input:
            t = get_tensor(inp)
            if t is not None:
                return t
        return None

    weights: Dict[str, Any] = {}
    for node in model.graph.node:
        name = node.name
        op = node.op_type
        inputs = node.input
        if name == "/conv1/Conv":
            weights["encoder.conv1.weight"] = get_tensor(inputs[1])
            if len(inputs) > 2:
                weights["encoder.conv1.bias"] = get_tensor(inputs[2])
        elif name == "/conv2/Conv":
            weights["encoder.conv2.weight"] = get_tensor(inputs[1])
            if len(inputs) > 2:
                weights["encoder.conv2.bias"] = get_tensor(inputs[2])
        elif name.startswith("/blocks."):
            parts = name.split("/")
            block_idx = parts[1].split(".")[1]
            prefix = f"encoder.blocks.{block_idx}"
            if "attn_ln/Mul" in name and op == "Mul":
                weights[f"{prefix}.attn_ln.weight"] = get_tensor(inputs[1])
            elif "attn_ln/Add" in name and op == "Add":
                t = get_bias(node)
                if t is not None and t.numel() > 1:
                    weights[f"{prefix}.attn_ln.bias"] = t
            elif "mlp_ln/Mul" in name and op == "Mul":
                weights[f"{prefix}.mlp_ln.weight"] = get_tensor(inputs[1])
            elif "mlp_ln/Add" in name and op == "Add":
                t = get_bias(node)
                if t is not None and t.numel() > 1:
                    weights[f"{prefix}.mlp_ln.bias"] = t
            elif "attn/query/MatMul" in name:
                weights[f"{prefix}.attn.query.weight"] = get_tensor(inputs[1], transpose=True)
            elif "attn/query/Add" in name:
                weights[f"{prefix}.attn.query.bias"] = get_bias(node)
            elif "attn/key/MatMul" in name:
                weights[f"{prefix}.attn.key.weight"] = get_tensor(inputs[1], transpose=True)
            elif "attn/key/Add" in name:
                weights[f"{prefix}.attn.key.bias"] = get_bias(node)
            elif "attn/value/MatMul" in name:
                weights[f"{prefix}.attn.value.weight"] = get_tensor(inputs[1], transpose=True)
            elif "attn/value/Add" in name:
                weights[f"{prefix}.attn.value.bias"] = get_bias(node)
            elif "attn/out/MatMul" in name:
                weights[f"{prefix}.attn.out.weight"] = get_tensor(inputs[1], transpose=True)
            elif "attn/out/Add" in name:
                weights[f"{prefix}.attn.out.bias"] = get_bias(node)
            elif "mlp/mlp.0/MatMul" in name:
                weights[f"{prefix}.mlp.0.weight"] = get_tensor(inputs[1], transpose=True)
            elif "mlp/mlp.0/Add" in name:
                weights[f"{prefix}.mlp.0.bias"] = get_bias(node)
            elif "mlp/mlp.2/MatMul" in name:
                weights[f"{prefix}.mlp.2.weight"] = get_tensor(inputs[1], transpose=True)
            elif "mlp/mlp.2/Add" in name:
                weights[f"{prefix}.mlp.2.bias"] = get_bias(node)

    for init_name in init_map:
        if "fsmn_block.weight" in init_name:
            norm_key = init_name if init_name.startswith("encoder.") else f"encoder.{init_name}"
            weights[norm_key] = get_tensor(init_name)
        if "quantizer.project_in.bias" in init_name:
            weights["quantizer._codebook.project_down.bias"] = get_tensor(init_name)

    for node in model.graph.node:
        if "quantizer" in node.name and "MatMul" in node.op_type:
            weights["quantizer._codebook.project_down.weight"] = get_tensor(
                node.input[1], transpose=True
            )

    cleaned = {k: v.contiguous() for k, v in weights.items() if v is not None}
    required_s3 = (
        "encoder.conv1.weight",
        "encoder.conv2.weight",
        "quantizer._codebook.project_down.weight",
    )
    missing_s3 = [k for k in required_s3 if k not in cleaned]
    if missing_s3:
        raise RuntimeError(
            f"speech_tokenizer_v3.onnx extraction incomplete; missing {missing_s3} (extracted {len(cleaned)} tensors)"
        )
    return cleaned


def extract_campplus_onnx(onnx_path: Path) -> Dict[str, Any]:
    """Extracts all parameter initializers from ``campplus.onnx`` in FP32."""
    import onnx
    from onnx import numpy_helper
    import torch

    model = onnx.load(str(onnx_path))
    weights: Dict[str, Any] = {}
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init).copy()
        if arr.size == 0:
            continue
        t = torch.from_numpy(arr)
        if t.is_floating_point():
            t = t.float()
        weights[init.name] = t.contiguous()
    if len(weights) < 10:
        raise RuntimeError(
            f"campplus.onnx extraction incomplete; only {len(weights)} tensors extracted"
        )
    return weights


def cast_and_quantize_llm(
    state_dict: Dict[str, Any],
    dtype_name: str,
    quant: str,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Dict[str, Any]:
    """Normalizes CosyVoice3LM keys and optionally applies MLX-compatible Q8/Q4 quantization."""
    import torch

    target_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        dtype_name
    ]
    bits = {"none": 0, "q8": 8, "q4": 4}[quant]
    out: Dict[str, Any] = {}

    for key, tensor in state_dict.items():
        if key.startswith("llm.model.model."):
            norm_key = "qwen2.model." + key[len("llm.model.model.") :]
        elif key.startswith("llm.model."):
            norm_key = "qwen2." + key[len("llm.model.") :]
        elif key in ("llm_decoder.weight", "llm_decoder.bias", "speech_embedding.weight"):
            norm_key = f"llm.{key}"
        else:
            norm_key = key

        t = tensor.detach().cpu()
        should_quant = (
            bits in (4, 8)
            and norm_key.startswith("qwen2.model.layers.")
            and norm_key.endswith(".weight")
            and t.ndim == 2
            and t.shape[1] % group_size == 0
            and "layernorm" not in norm_key
        )
        if should_quant:
            packed, scales, biases = affine_quantize_matrix(t, bits=bits, group_size=group_size)
            base = norm_key[: -len(".weight")]
            out[f"{base}.weight"] = packed
            out[f"{base}.scales"] = scales
            out[f"{base}.biases"] = biases
        elif t.is_floating_point():
            out[norm_key] = t.to(target_dtype).contiguous()
        else:
            out[norm_key] = t.contiguous()
    return out


def convert_official_checkpoint(
    src_dir: Path,
    out_dir: Path,
    variant: str,
    dtype_name: str,
    quant: str,
    group_size: int,
) -> Dict[str, Any]:
    """Converts official Fun-CosyVoice3-0.5B-2512 files into tensa canonical Safetensors."""
    import torch
    from safetensors.torch import save_file

    llm_file = src_dir / ("llm.rl.pt" if variant == "rl" else "llm.pt")
    flow_file = src_dir / "flow.pt"
    hift_file = src_dir / "hift.pt"
    campplus_file = src_dir / "campplus.onnx"
    s3_file = src_dir / "speech_tokenizer_v3.onnx"

    for req in (llm_file, flow_file, hift_file, campplus_file, s3_file):
        if not req.is_file():
            raise FileNotFoundError(f"missing required official checkpoint file: {req}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        dtype_name
    ]

    # 1. LLM (default: llm.rl.pt)
    llm_raw = torch.load(llm_file, map_location="cpu", weights_only=True)
    llm_sd = cast_and_quantize_llm(llm_raw, dtype_name=dtype_name, quant=quant, group_size=group_size)
    save_file(llm_sd, str(out_dir / "llm.safetensors"), metadata={"variant": variant})

    # 2. Flow (CausalMaskedDiffWithDiT)
    flow_raw = fuse_weight_norm_state_dict(
        torch.load(flow_file, map_location="cpu", weights_only=True)
    )
    flow_sd = {
        k: (v.detach().cpu().to(target_dtype).contiguous() if v.is_floating_point() else v.detach().cpu().contiguous())
        for k, v in flow_raw.items()
    }
    save_file(flow_sd, str(out_dir / "flow.safetensors"))

    # 3. HiFT (kept in FP32 to preserve F0 predictor and phase precision)
    hift_raw = fuse_weight_norm_state_dict(
        torch.load(hift_file, map_location="cpu", weights_only=True)
    )
    hift_sd = {
        k: (v.detach().cpu().float().contiguous() if v.is_floating_point() else v.detach().cpu().contiguous())
        for k, v in hift_raw.items()
    }
    save_file(hift_sd, str(out_dir / "hift.safetensors"))

    # 4. CAMPPlus (FP32)
    camp_sd = extract_campplus_onnx(campplus_file)
    save_file(camp_sd, str(out_dir / "campplus.safetensors"))

    # 5. SpeechTokenizerV3
    s3_raw = extract_speech_tokenizer_v3_onnx(s3_file)
    s3_sd = {
        k: (v.detach().cpu().to(target_dtype).contiguous() if v.is_floating_point() else v.detach().cpu().contiguous())
        for k, v in s3_raw.items()
    }
    save_file(s3_sd, str(out_dir / "speech_tokenizer_v3.safetensors"))

    # 6. Tokenizer JSON (copy or build from CosyVoice-BlankEN)
    tok_src = src_dir / "tokenizer.json"
    if not tok_src.is_file():
        tok_src = src_dir / "CosyVoice-BlankEN" / "tokenizer.json"
    if tok_src.is_file():
        shutil.copy2(tok_src, out_dir / "tokenizer.json")
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(src_dir / "CosyVoice-BlankEN"))
        tok.save_pretrained(str(out_dir))

    # 7. Write validated config.json with SHA-256 manifest
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["llm_variant"] = variant
    cfg["dtype"] = dtype_name
    if quant in ("q8", "q4"):
        cfg["quantization"] = {
            "bits": 8 if quant == "q8" else 4,
            "group_size": group_size,
            "quantized_components": ["qwen2.model.layers"],
        }

    manifest: Dict[str, str] = {}
    for fname in (
        "llm.safetensors",
        "flow.safetensors",
        "hift.safetensors",
        "campplus.safetensors",
        "speech_tokenizer_v3.safetensors",
        "tokenizer.json",
    ):
        fpath = out_dir / fname
        if fpath.is_file():
            manifest[fname] = sha256_file(fpath)
    cfg["files_sha256"] = manifest

    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return cfg


def export_synthetic_golden(out_dir: Path) -> Dict[str, Any]:
    """Generates a tiny deterministic synthetic checkpoint & 5-module golden tensors.

    Pure Python + stdlib only so Phase 0/1/2/3 CI parity checks work offline without
    downloading 6 GB official weights.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    def det_vec(seed: int, n: int, scale: float = 0.05) -> List[float]:
        # Deterministic xorshift64* PRNG mapped to [-scale, scale].
        x = (seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        vals: List[float] = []
        for _ in range(n):
            x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
            x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
            x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
            y = (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
            u = ((y >> 40) / float(1 << 24)) * 2.0 - 1.0
            vals.append(u * scale)
        return vals

    def pack_f32(vals: Iterable[float]) -> bytes:
        lst = list(vals)
        return struct.pack(f"<{len(lst)}f", *lst)

    def pack_i32(vals: Iterable[int]) -> bytes:
        lst = list(vals)
        return struct.pack(f"<{len(lst)}i", *lst)

    # Tiny deterministic FSQ reference: hidden [1, 4, 8] -> project_down(8 -> 8) -> FSQ indices
    fsq_in = det_vec(101, 4 * 8, scale=1.2)
    fsq_w = det_vec(102, 8 * 8, scale=0.4)
    fsq_b = det_vec(103, 8, scale=0.1)
    fsq_scale = 0.9990000128746033
    fsq_indices: List[int] = []
    for t in range(4):
        idx_val = 0
        power = 1
        for o in range(8):
            acc = fsq_b[o]
            for i in range(8):
                acc += fsq_in[t * 8 + i] * fsq_w[o * 8 + i]
            q = int(round(math.tanh(acc) * fsq_scale)) + 1
            idx_val += q * power
            power *= 3
        fsq_indices.append(idx_val)

    # Tiny deterministic AdaLN-Zero reference: x [2, 8], scale/shift/gate [8]
    adaln_x = det_vec(201, 2 * 8, scale=1.0)
    adaln_shift = det_vec(202, 8, scale=0.2)
    adaln_scale = det_vec(203, 8, scale=0.2)
    adaln_out: List[float] = []
    for r in range(2):
        row = adaln_x[r * 8 : (r + 1) * 8]
        mean = sum(row) / 8.0
        var = sum((v - mean) ** 2 for v in row) / 8.0
        inv_std = 1.0 / math.sqrt(var + 1e-6)
        for c in range(8):
            normed = (row[c] - mean) * inv_std
            adaln_out.append(normed * (1.0 + adaln_scale[c]) + adaln_shift[c])

    # Tiny deterministic cosine ODE t_span (10 steps)
    n_steps = 10
    t_span = [1.0 - math.cos((i / n_steps) * 0.5 * math.pi) for i in range(n_steps + 1)]

    # Tiny deterministic speaker L2-normalized embedding [1, 192]
    spk_raw = det_vec(301, 192, scale=1.0)
    spk_norm = math.sqrt(sum(v * v for v in spk_raw))
    spk_emb = [v / spk_norm for v in spk_raw]

    # Tiny deterministic HiFT NSF fundamental sine [1, 32] for constant F0 = 240 Hz at 24 kHz
    f0_hz = 240.0
    sr = 24000.0
    nsf_sine = [0.1 * math.sin(2.0 * math.pi * ((t + 1) * f0_hz / sr)) for t in range(32)]

    golden_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {
        "fsq.input": ("F32", (1, 4, 8), pack_f32(fsq_in)),
        "fsq.project_down.weight": ("F32", (8, 8), pack_f32(fsq_w)),
        "fsq.project_down.bias": ("F32", (8,), pack_f32(fsq_b)),
        "fsq.expected_indices": ("I32", (1, 4), pack_i32(fsq_indices)),
        "adaln.x": ("F32", (2, 8), pack_f32(adaln_x)),
        "adaln.shift": ("F32", (8,), pack_f32(adaln_shift)),
        "adaln.scale": ("F32", (8,), pack_f32(adaln_scale)),
        "adaln.expected": ("F32", (2, 8), pack_f32(adaln_out)),
        "cfm.t_span_10": ("F32", (11,), pack_f32(t_span)),
        "campplus.expected_emb": ("F32", (1, 192), pack_f32(spk_emb)),
        "hift.nsf_sine_240hz": ("F32", (1, 32), pack_f32(nsf_sine)),
    }
    golden_path = out_dir / "synthetic_golden.safetensors"
    write_safetensors_raw(
        golden_path,
        golden_tensors,
        metadata={"schema_version": str(SCHEMA_VERSION), "generator": "convert_weights.py"},
    )
    summary = {
        "golden_path": str(golden_path),
        "sha256": sha256_file(golden_path),
        "fsq_indices": fsq_indices,
        "tensor_count": len(golden_tensors),
    }
    (out_dir / "synthetic_golden.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def validate_config_schema(cfg: Dict[str, Any]) -> None:
    """Validates invariants shared with Rust ``CosyVoice3Config::validate``."""
    assert cfg["model_type"] == "cosyvoice3", "model_type must be cosyvoice3"
    assert cfg["sample_rate"] == 24000, "sample_rate must be 24000"
    assert cfg["token_frame_rate"] == 25, "token_frame_rate must be 25"
    assert cfg["token_mel_ratio"] == 2, "token_mel_ratio must be 2"
    assert cfg["llm"]["speech_token_size"] == 6561, "speech_token_size must be 6561"
    assert cfg["llm"]["endofprompt_token_id"] == 151646, "endofprompt must be 151646"
    assert cfg["flow"]["dit"]["static_chunk_size"] == cfg["chunk_size"] * cfg["token_mel_ratio"]
    assert cfg["speech_tokenizer"]["fsq_level"] ** cfg["speech_tokenizer"]["fsq_dim"] == 6561
    ups_prod = 1
    for u in cfg["hifigan"]["upsample_rates"]:
        ups_prod *= u
    assert (
        cfg["token_frame_rate"]
        * cfg["token_mel_ratio"]
        * ups_prod
        * cfg["hifigan"]["istft_hop_len"]
        == cfg["sample_rate"]
    ), "audio sample rate product invariant violated"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert Fun-CosyVoice3 weights to tensa Safetensors.")
    p.add_argument("--src", type=Path, help="Path to official Fun-CosyVoice3-0.5B-2512 directory")
    p.add_argument("--out", type=Path, help="Output directory for tensa Safetensors bundle")
    p.add_argument(
        "--variant",
        choices=("rl", "base"),
        default="rl",
        help="LLM checkpoint variant (default: rl -> llm.rl.pt)",
    )
    p.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Target floating-point dtype for LLM/Flow/SpeechTokenizer (HiFT/CAMPPlus stay FP32)",
    )
    p.add_argument(
        "--quant",
        choices=("none", "q8", "q4"),
        default="none",
        help="Optional MLX-compatible affine quantization for Qwen2 layers",
    )
    p.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    p.add_argument(
        "--export-synthetic-golden",
        type=Path,
        help="Export pure-Python deterministic synthetic golden Safetensors for offline parity tests",
    )
    p.add_argument(
        "--verify-schema",
        action="store_true",
        help="Validate default schema invariants and exit",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.verify_schema:
        validate_config_schema(DEFAULT_CONFIG)
        print("Fun-CosyVoice3 schema invariants: OK")
        return 0
    if args.export_synthetic_golden is not None:
        summary = export_synthetic_golden(args.export_synthetic_golden)
        print(json.dumps(summary, indent=2))
        return 0
    if args.src is None or args.out is None:
        print("error: --src and --out are required unless --verify-schema or --export-synthetic-golden is used", file=sys.stderr)
        return 2
    cfg = convert_official_checkpoint(
        src_dir=args.src,
        out_dir=args.out,
        variant=args.variant,
        dtype_name=args.dtype,
        quant=args.quant,
        group_size=args.group_size,
    )
    validate_config_schema(cfg)
    print(f"Converted Fun-CosyVoice3 ({args.variant}, {args.dtype}, quant={args.quant}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
