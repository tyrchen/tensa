#!/usr/bin/env python3
"""Symmetric PyTorch 2.x (MPS / CUDA) audio training benchmark paired with
`crates/audio-train/examples/audio_bench.rs`.

Run with:
    uv run --with torch --with numpy python3 benchmarks/audio_vs_pytorch.py \
        --tensa-json benchmarks/results/tensa_audio_raw.json \
        --out benchmarks/results/m5_pro_audio_tensa_vs_pytorch.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def time_fn(
    name: str,
    variant: str,
    shape: str,
    device: torch.device,
    warmup: int,
    iters: int,
    fn,
    flops: float | None = None,
    bytes_io: float | None = None,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
        sync_device(device)
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync_device(device)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    mean_ms = sum(times) / len(times)
    p50_ms = times[len(times) // 2]
    min_ms = times[0]
    return {
        "name": name,
        "variant": variant,
        "shape": shape,
        "warmup": warmup,
        "iters": iters,
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "min_ms": min_ms,
        "tflops": (flops / (p50_ms * 1e-3) / 1e12) if flops is not None else None,
        "effective_gb_s": (bytes_io / (p50_ms * 1e-3) / 1e9) if bytes_io is not None else None,
    }


def make_mel_fb(n_fft: int, n_mels: int, sr: int = 24000, fmin: float = 0.0, fmax: float = 12000.0) -> torch.Tensor:
    n_freq = n_fft // 2 + 1
    hz_to_mel = lambda hz: 2595.0 * math.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = torch.tensor([mel_to_hz(float(m)) for m in m_pts])
    freqs = torch.linspace(0.0, sr / 2.0, n_freq)
    fb = torch.zeros(n_mels, n_freq, dtype=torch.float32)
    for i in range(n_mels):
        left, center, right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - left) / max(float(center - left), 1e-9)
        down = (right - freqs) / max(float(right - center), 1e-9)
        tri = torch.clamp(torch.minimum(up, down), min=0.0)
        enorm = 2.0 / max(float(right - left), 1e-9)
        fb[i] = tri * enorm
    return fb


class MultiResSpecLossPyTorch(nn.Module):
    """Exact 4-scale mirror of `GpuMultiResSpecLoss` (n_fft=256/512/1024/2048)."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.cfgs = [
            (256, 64, 40),
            (512, 128, 64),
            (1024, 256, 80),
            (2048, 512, 128),
        ]
        self.wins = [torch.hann_window(n, device=device) for n, _, _ in self.cfgs]
        self.fbs = [make_mel_fb(n, nm).to(device) for n, _, nm in self.cfgs]

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        total = pred.new_zeros(())
        for (n_fft, hop, _), win, fb in zip(self.cfgs, self.wins, self.fbs):
            # Note: PyTorch MPS falls back or uses CPU for complex STFT on some versions;
            # compute exact FFT via rfft on unfolded reflect-padded frames directly on device!
            pad = n_fft // 2
            xp = F.pad(pred.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            xg = F.pad(gt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            fp = xp.unfold(1, n_fft, hop) * win
            fg = xg.unfold(1, n_fft, hop) * win
            sp = torch.fft.rfft(fp, dim=-1)
            sg = torch.fft.rfft(fg, dim=-1)
            mp = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-7)
            mg = torch.sqrt(sg.real.square() + sg.imag.square() + 1e-7)
            log_mag_l1 = (torch.log(mp.clamp_min(1e-4)) - torch.log(mg.clamp_min(1e-4))).abs().mean()
            diff_norm = torch.sqrt((mp - mg).square().sum() + 1e-12)
            gt_norm = torch.sqrt(mg.square().sum()).clamp_min(1.0)
            sc = diff_norm / gt_norm
            mlp = torch.matmul(mp, fb.t())
            mlg = torch.matmul(mg, fb.t())
            log_mel_l1 = (torch.log(mlp.clamp_min(1e-5)) - torch.log(mlg.clamp_min(1e-5))).abs().mean()
            total = total + (0.5 * log_mag_l1 + log_mel_l1 + 0.5 * sc) / len(self.cfgs)
        return total


class DiscMrd(nn.Module):
    def __init__(self, n_fft: int, hop: int, c: int, device: torch.device) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("win", torch.hann_window(n_fft, device=device))
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, c, (3, 9), (1, 1), (1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 9), (1, 2), (1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 9), (1, 2), (1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 9), (1, 2), (1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 3), (1, 1), (1, 1))),
            weight_norm(nn.Conv2d(c, 1, (3, 3), (1, 1), (1, 1))),
        ])

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        pad = self.n_fft // 2
        xp = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        frames = xp.unfold(1, self.n_fft, self.hop) * self.win
        sp = torch.fft.rfft(frames, dim=-1)
        x = torch.log(torch.sqrt(sp.real.square() + sp.imag.square() + 1e-7).clamp_min(1e-5)).unsqueeze(1)
        fmaps: list[torch.Tensor] = []
        for idx, conv in enumerate(self.convs):
            x = conv(x)
            if idx + 1 < len(self.convs):
                x = F.leaky_relu(x, 0.1)
                fmaps.append(x)
        return x, fmaps


class DiscMpd(nn.Module):
    def __init__(self, period: int, c: int) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, c, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(c, c * 4, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(c * 4, c * 8, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(c * 8, c * 16, (5, 1), (3, 1), (2, 0))),
            weight_norm(nn.Conv2d(c * 16, c * 16, (5, 1), (1, 1), (2, 0))),
            weight_norm(nn.Conv2d(c * 16, 1, (3, 1), (1, 1), (1, 0))),
        ])

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b, l = wav.shape
        if l % self.period != 0:
            wav = F.pad(wav, (0, self.period - (l % self.period)), mode="reflect")
        x = wav.view(b, 1, -1, self.period)
        fmaps: list[torch.Tensor] = []
        for idx, conv in enumerate(self.convs):
            x = conv(x)
            if idx + 1 < len(self.convs):
                x = F.leaky_relu(x, 0.1)
                fmaps.append(x)
        return x, fmaps


class CombinedDiscPyTorch(nn.Module):
    """Exact 3-MRD + 5-MPD mirror of `tensa_audio_train::CombinedDisc`."""

    def __init__(self, c_mrd: int, c_mpd: int, device: torch.device) -> None:
        super().__init__()
        self.mrds = nn.ModuleList([
            DiscMrd(512, 128, c_mrd, device),
            DiscMrd(1024, 256, c_mrd, device),
            DiscMrd(2048, 512, c_mrd, device),
        ])
        self.mpds = nn.ModuleList([DiscMpd(p, c_mpd) for p in (2, 3, 5, 7, 11)])

    def forward(self, wav: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        outs: list[torch.Tensor] = []
        fmaps: list[torch.Tensor] = []
        for m in self.mrds:
            o, fm = m(wav)
            outs.append(o)
            fmaps.extend(fm)
        for m in self.mpds:
            o, fm = m(wav)
            outs.append(o)
            fmaps.extend(fm)
        return outs, fmaps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensa-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    torch.manual_seed(42)
    pt_cases: list[dict[str, Any]] = []

    # 1. Audio GEMM NT (2048x512x512 & 4096x1024x1024), symmetric reps batching
    for m, k, n, reps, iters in [(2048, 512, 512, 8, 25), (4096, 1024, 1024, 4, 20)]:
        a = torch.randn(m, k, device=device, dtype=torch.float32) * 0.2
        b = torch.randn(n, k, device=device, dtype=torch.float32) * 0.2
        flops = 2.0 * m * k * n * reps

        def gemm_batch(a=a, b=b, reps=reps) -> None:
            for _ in range(reps):
                F.linear(a, b)

        pt_cases.append(time_fn(
            f"audio_gemm_nt_{m}x{k}x{n}",
            f"pytorch_{device.type}_fp32",
            f"M={m},K={k},N={n},reps={reps}",
            device,
            6,
            iters,
            gemm_batch,
            flops=flops,
        ))

    # 2. AdaIN1d + LeakyReLU fwd+bwd (B=16, T=512, C=512)
    b, t, c = 16, 512, 512
    x_base = torch.randn(b, c, t, device=device, dtype=torch.float32) * 0.8
    gb_base = torch.randn(b, 2 * c, device=device, dtype=torch.float32) * 0.3
    dy = torch.randn(b, c, t, device=device, dtype=torch.float32) * 0.5
    fused_bytes = float(5 * b * t * c * 4)

    def adain_step() -> None:
        x = x_base.detach().requires_grad_(True)
        gb = gb_base.detach().requires_grad_(True)
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        xhat = (x - mean) * torch.rsqrt(var + 1e-5)
        gamma, beta = gb.chunk(2, dim=-1)
        y = F.leaky_relu(xhat * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1), 0.1)
        y.backward(dy)

    pt_cases.append(time_fn(
        "adain1d_leaky_relu_fwd_bwd",
        f"pytorch_{device.type}_fp32",
        f"B={b},T={t},C={c}",
        device,
        10,
        40,
        adain_step,
        bytes_io=fused_bytes,
    ))

    # 3. 4-Scale Multi-Resolution STFT + Log-Mel Loss fwd+bwd (B=16, L=24000)
    spec_mod = MultiResSpecLossPyTorch(device).to(device)
    pred_base = torch.randn(16, 24000, device=device, dtype=torch.float32) * 0.4
    gt_base = torch.randn(16, 24000, device=device, dtype=torch.float32) * 0.4

    def spec_step() -> None:
        pred = pred_base.detach().requires_grad_(True)
        loss = spec_mod(pred, gt_base)
        loss.backward()

    pt_cases.append(time_fn(
        "multires_stft_mel_loss_fwd_bwd",
        f"pytorch_{device.type}_fp32",
        "B=16,L=24000,scales=4",
        device,
        6,
        25,
        spec_step,
    ))

    # 4. Full CombinedDisc (3 MRD + 5 MPD, c_mrd=32, c_mpd=32) D-step + G-step (B=8, L=12000)
    disc = CombinedDiscPyTorch(32, 32, device).to(device)
    wav_real = torch.randn(8, 12000, device=device, dtype=torch.float32) * 0.4
    wav_fake_base = torch.randn(8, 12000, device=device, dtype=torch.float32) * 0.4

    def disc_dg_step() -> None:
        disc.zero_grad(set_to_none=True)
        outs_r, _ = disc(wav_real)
        outs_f, _ = disc(wav_fake_base.detach())
        n_heads = len(outs_r)
        loss_d = sum(F.relu(1.0 - o).mean() for o in outs_r) / n_heads + sum(
            F.relu(1.0 + o).mean() for o in outs_f
        ) / n_heads
        loss_d.backward()

        wav_fake = wav_fake_base.detach().requires_grad_(True)
        with torch.no_grad():
            _, fms_r = disc(wav_real)
        outs_fg, fms_fg = disc(wav_fake)
        loss_adv = sum((-o).mean() for o in outs_fg) / n_heads
        loss_fm = sum((fr - ff).abs().mean() for fr, ff in zip(fms_r, fms_fg)) / len(fms_r)
        (loss_adv + 2.0 * loss_fm).backward()

    pt_cases.append(time_fn(
        "combined_disc_d_g_step",
        f"pytorch_{device.type}_fp32",
        "B=8,L=12000,mrd=3,mpd=5",
        device,
        4,
        15,
        disc_dg_step,
    ))

    tensa_report = json.loads(args.tensa_json.read_text())
    pt_by_name = {c["name"]: c for c in pt_cases}
    comparisons: list[dict[str, Any]] = []
    for tc in tensa_report["cases"]:
        pc = pt_by_name.get(tc["name"])
        if pc is not None:
            comparisons.append({
                "name": tc["name"],
                "shape": tc["shape"],
                "tensa_variant": tc["variant"],
                "tensa_p50_ms": round(tc["p50_ms"], 3),
                "pytorch_p50_ms": round(pc["p50_ms"], 3),
                "speedup_vs_pytorch": round(pc["p50_ms"] / tc["p50_ms"], 2),
                "tensa_tflops": round(tc["tflops"], 2) if tc["tflops"] else None,
                "pytorch_tflops": round(pc["tflops"], 2) if pc["tflops"] else None,
            })

    combined = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "pytorch_version": torch.__version__,
            "pytorch_device": str(device),
            "tensa_backend": tensa_report["backend"],
            "tensa_nax_active": tensa_report["nax_active"],
        },
        "comparisons": comparisons,
        "tensa": tensa_report,
        "pytorch": pt_cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(combined, indent=2) + "\n")
    print(json.dumps(combined["comparisons"], indent=2))


if __name__ == "__main__":
    main()
