"""GhostNetSmall Stage 2 classifier used as the project's canonical GhostNet.

Each of five Ghost modules performs a stride-2 primary 3x3 convolution and a
stride-1 depthwise 3x3 cheap operation. The resulting feature map is pooled
with AdaptiveAvgPool2d(1) and classified into Drowning, Person out of water,
and Swimming. The five-module design is the canonical GhostNetSmall architecture.
"""
from __future__ import annotations

import io
import math
import time
from typing import Dict, Sequence, Tuple

import torch
from torch import nn

NUM_CLASSES = 3
CLASS_NAMES = ("Drowning", "Person out of water", "Swimming")
DROWNING_ID = 0
DEFAULT_WIDTHS = (16, 24, 40, 64, 96)


def _scale_channels(c: int, width_mult: float) -> int:
    """Scale widths and round to even channels, matching the model's width rule."""
    return max(2, int(round((c * width_mult) / 2.0) * 2))


class GhostModule(nn.Module):
    """Strided primary convolution plus a cheap depthwise feature operation."""

    def __init__(self, ci: int, co: int, stride: int = 1) -> None:
        super().__init__()
        primary = (co + 1) // 2
        cheap = co - primary
        self.primary = nn.Sequential(
            nn.Conv2d(ci, primary, 3, stride, 1, bias=False),
            nn.BatchNorm2d(primary),
            nn.ReLU(inplace=True),
        )
        self.cheap = (
            nn.Sequential(
                nn.Conv2d(primary, cheap, 3, 1, 1, groups=primary, bias=False),
                nn.BatchNorm2d(cheap),
                nn.ReLU(inplace=True),
            )
            if cheap
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.primary(x)
        if self.cheap is None:
            return y
        return torch.cat((y, self.cheap(y)), dim=1)


class Stage2GhostNet(nn.Module):
    """Five stride-2 Ghost modules, adaptive average pooling, and linear head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: Sequence[int] = DEFAULT_WIDTHS,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        if width_mult <= 0:
            raise ValueError("width_mult must be positive")
        scaled_widths = tuple(_scale_channels(w, width_mult) for w in widths)
        ci = 3
        blocks = []
        for co in scaled_widths:
            blocks.append(GhostModule(ci, co, 2))
            ci = co
        self.widths = scaled_widths
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(ci, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


# Preserve the names used by the existing trainer and checkpoint evaluator.
Stage2Baseline = Stage2GhostNet


def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def count_macs_per_roi(model: nn.Module, input_hw: Tuple[int, int] = (128, 128)) -> int:
    """Count Conv2d and Linear MACs for one ROI; FLOPs are reported as 2x MACs."""
    macs = 0

    def conv_hook(m: nn.Conv2d, _inp, out):
        nonlocal macs
        macs += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def linear_hook(m: nn.Linear, _inp, _out):
        nonlocal macs
        macs += m.in_features * m.out_features

    handles = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    try:
        model(torch.zeros(1, 3, *input_hw, device=device))
    finally:
        model.train(was_training)
        for handle in handles:
            handle.remove()
    return int(macs)


def model_size_mb(model: nn.Module) -> float:
    """Serialized state_dict size in MiB (1024**2 bytes)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / (1024 * 1024)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    batch_sizes: Sequence[int] = (1, 22),
    input_hw: Tuple[int, int] = (128, 128),
    warmup: int = 20,
    iters: int = 100,
) -> Dict[int, Dict[str, float]]:
    """Measure eval-mode fp32 forward latency, excluding ROI loading/cropping."""
    was_training = model.training
    orig_device = next(model.parameters()).device
    model = model.to(device).eval()
    out: Dict[int, Dict[str, float]] = {}
    try:
        for n in batch_sizes:
            x = torch.rand(n, 3, *input_hw, device=device)
            for _ in range(warmup):
                model(x)
            _sync(device)
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                model(x)
                _sync(device)
                times.append((time.perf_counter() - t0) * 1e3)
            times.sort()
            med = times[len(times) // 2]
            out[n] = {
                "median_ms_per_batch": med,
                "p95_ms_per_batch": times[int(round(0.95 * (len(times) - 1)))],
                "ms_per_roi": med / n,
                "roi_per_s": n / med * 1e3,
            }
    finally:
        model.to(orig_device).train(was_training)
    return out


if __name__ == "__main__":
    model = Stage2GhostNet()
    total, _ = count_params(model)
    macs = count_macs_per_roi(model)
    print(f"Params: {total:,} | MACs/ROI: {macs/1e6:.1f} M | "
          f"FLOPs/ROI: {2*macs/1e9:.4f} G | Size: {model_size_mb(model):.2f} MiB")
    print(model(torch.zeros(2, 3, 128, 128)).shape)
