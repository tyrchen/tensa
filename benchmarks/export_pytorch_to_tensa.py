#!/usr/bin/env python3
"""Export any PyTorch nn.Module via `torch.export.export()` to Tensa ATen Core IR JSON +
Safetensors weights for zero-Python native training on CPU, Apple Metal, and NVIDIA CUDA
(clade:DES-497, M5-PR1).

Usage:
    python3 benchmarks/export_pytorch_to_tensa.py --self-test --out-dir /tmp/tensa_export_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _dtype_str(dt: Any) -> str:
    s = str(dt).lower()
    if "bfloat16" in s:
        return "bf16"
    if "float16" in s:
        return "f16"
    if "int32" in s or "int64" in s or "long" in s:
        return "i32"
    return "f32"


def _encode_arg(arg: Any, name_map: dict[str, str]) -> dict[str, Any]:
    if arg is None:
        return {"kind": "none"}
    if isinstance(arg, bool):
        return {"kind": "bool", "value": arg}
    if isinstance(arg, int):
        return {"kind": "int", "value": arg}
    if isinstance(arg, float):
        return {"kind": "float", "value": arg}
    if isinstance(arg, (list, tuple)):
        if all(isinstance(x, int) for x in arg):
            return {"kind": "intList", "value": [int(x) for x in arg]}
        if all(hasattr(x, "name") for x in arg):
            return {"kind": "nodeList", "value": [name_map.get(x.name, x.name) for x in arg]}
    if hasattr(arg, "name"):
        return {"kind": "node", "value": name_map.get(arg.name, arg.name)}
    return {"kind": "none"}


def export_module_to_tensa(
    module: Any,
    example_args: tuple[Any, ...],
    out_ir_path: Path,
    out_weights_path: Path,
    model_name: str = "exported_pytorch_model",
) -> None:
    """Exports a PyTorch `nn.Module` using `torch.export.export()` into Tensa IR JSON +
    Safetensors."""
    import torch
    from safetensors.torch import save_file

    ep = torch.export.export(module, example_args)
    ep = ep.run_decompositions({})

    sig = ep.graph_signature
    state_dict = ep.state_dict
    params_meta: list[dict[str, Any]] = []
    buffers_meta: list[dict[str, Any]] = []
    inputs_meta: list[dict[str, Any]] = []
    name_map: dict[str, str] = {}
    weights_to_save: dict[str, torch.Tensor] = {}

    param_nodes = set(sig.inputs_to_parameters.keys())
    buffer_nodes = set(sig.inputs_to_buffers.keys())

    for node in ep.graph.nodes:
        if node.op != "placeholder":
            continue
        meta_val = node.meta.get("val")
        shape = [int(d) for d in meta_val.shape] if meta_val is not None else []
        if node.name in param_nodes:
            key = sig.inputs_to_parameters[node.name]
            name_map[node.name] = node.name
            params_meta.append(
                {
                    "name": node.name,
                    "safetensorsKey": key,
                    "shape": shape,
                    "requiresGrad": True,
                }
            )
            weights_to_save[key] = state_dict[key].detach().to(torch.float32).contiguous().cpu()
        elif node.name in buffer_nodes:
            key = sig.inputs_to_buffers[node.name]
            name_map[node.name] = node.name
            buffers_meta.append(
                {
                    "name": node.name,
                    "safetensorsKey": key,
                    "shape": shape,
                    "requiresGrad": False,
                }
            )
            weights_to_save[key] = state_dict[key].detach().to(torch.float32).contiguous().cpu()
        else:
            name_map[node.name] = node.name
            dtype = _dtype_str(meta_val.dtype) if meta_val is not None else "f32"
            inputs_meta.append({"name": node.name, "shape": shape, "dtype": dtype})

    nodes_json: list[dict[str, Any]] = []
    outputs: list[str] = []
    for node in ep.graph.nodes:
        if node.op == "call_function":
            target_str = str(node.target)
            op_name = target_str.replace("torch.ops.", "")
            args_enc = [_encode_arg(a, name_map) for a in node.args]
            attrs: dict[str, Any] = {}
            for k, v in node.kwargs.items():
                if isinstance(v, (bool, int, float, str)):
                    attrs[k] = v
                elif isinstance(v, (list, tuple)) and all(isinstance(x, int) for x in v):
                    attrs[k] = [int(x) for x in v]
            nodes_json.append(
                {
                    "name": node.name,
                    "op": op_name,
                    "args": args_enc,
                    "attrs": attrs,
                }
            )
        elif node.op == "output":
            flat_outs = node.args[0] if isinstance(node.args[0], (list, tuple)) else [node.args[0]]
            for o in flat_outs:
                if hasattr(o, "name"):
                    outputs.append(name_map.get(o.name, o.name))

    ir_doc = {
        "formatVersion": 1,
        "modelName": model_name,
        "inputs": inputs_meta,
        "params": params_meta,
        "buffers": buffers_meta,
        "nodes": nodes_json,
        "outputs": outputs,
    }
    out_ir_path.parent.mkdir(parents=True, exist_ok=True)
    out_ir_path.write_text(json.dumps(ir_doc, indent=2), encoding="utf-8")
    save_file(weights_to_save, str(out_weights_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch models to Tensa ATen Core IR")
    parser.add_argument("--self-test", action="store_true", help="Export a demo MLP model")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/tensa_export_demo"))
    args = parser.parse_args()

    if args.self_test:
        import torch
        import torch.nn as nn

        model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))
        x = torch.randn(4, 16)
        ir_path = args.out_dir / "mlp.tensa_ir.json"
        w_path = args.out_dir / "mlp.safetensors"
        export_module_to_tensa(model, (x,), ir_path, w_path, model_name="demo_mlp")
        print(f"Exported IR -> {ir_path}\nExported Weights -> {w_path}")


if __name__ == "__main__":
    main()
