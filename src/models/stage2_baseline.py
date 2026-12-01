"""WP-3.1 / S2-01: CNN baseline tối giản cho Stage 2 (ROI classifier), From Scratch.

- Đầu vào  : ROI [B, 3, 128, 128], float32 [0, 1] (theo Data Contract WP-1.3).
- Đầu ra   : logits [B, 3]  (0 Drowning, 1 Person out of water, 2 Swimming).
- Không softmax trong forward vì nn.CrossEntropyLoss đã gộp log-softmax.
- Không pre-trained weights, không attention, không residual (đúng nghĩa "baseline").
- GAP được cài bằng `x.mean((2, 3))` (không dùng AdaptiveAvgPool2d) -> tương đương GAP,
  export ONNX/TensorRT/TFLite đơn giản, không phụ thuộc kích thước ra "thích ứng".

Huấn luyện S2-01 : python -m src.train_stage2_baseline --run-id S2-01
Kiểm tra nhanh kiến trúc: python -m src.models.stage2_baseline

File này chỉ chứa kiến trúc và các hàm đo chi phí (Params, MACs, Model Size, tốc độ suy luận).
Metric (Recall, Macro F1, FAR) lấy từ src/metrics.py qua src/engine/trainer.py (WP-2.1).
"""
from __future__ import annotations

import io
import time
from typing import Dict, Sequence, Tuple

import torch
from torch import nn

NUM_CLASSES = 3
CLASS_NAMES = ("Drowning", "Person out of water", "Swimming")
DROWNING_ID = 0


def _conv_bn_relu(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class GlobalAvgPool2d(nn.Module):
    """GAP cố định: [B, C, H, W] -> [B, C] (trung bình theo H, W). Không dùng Adaptive."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


class Stage2Baseline(nn.Module):
    """Stem (1 conv, stride 2) + 4 stage x (conv stride 2 + conv stride 1) + GAP + Linear.

    Kích thước đặc trưng với ROI 128: 64 -> 32 -> 16 -> 8 -> 4, rồi GAP -> 256 -> 3.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: Sequence[int] = (16, 32, 64, 128, 256),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers = [_conv_bn_relu(3, widths[0], stride=2)]
        cin = widths[0]
        for w in widths[1:]:
            layers.append(_conv_bn_relu(cin, w, stride=2))
            layers.append(_conv_bn_relu(w, w, stride=1))
            cin = w
        self.features = nn.Sequential(*layers)
        self.pool = GlobalAvgPool2d()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(cin, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.fc(self.drop(x))


# --------------------------------------------------------------------------- #
# Đo lường: Params, FLOPs/ROI, Model Size, tốc độ suy luận
# --------------------------------------------------------------------------- #
def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def count_macs_per_roi(model: nn.Module, input_hw: Tuple[int, int] = (128, 128)) -> int:
    """MACs cho 1 ROI, chỉ tính Conv2d và Linear (BN/ReLU/GAP bỏ qua, không đáng kể).

    FLOPs ~= 2 x MACs. Ghi rõ quy ước này trong run log.
    """
    macs = 0

    def conv_hook(m: nn.Conv2d, _inp, out):
        nonlocal macs
        macs += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def linear_hook(m: nn.Linear, _inp, _out):
        nonlocal macs
        macs += m.in_features * m.out_features

    handles = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    try:
        model(torch.zeros(1, 3, *input_hw, device=device))  # batch = 1 => out.numel() là của 1 ROI
    finally:
        model.train(was_training)
        for h in handles:
            h.remove()
    return int(macs)


def model_size_mb(model: nn.Module) -> float:
    """Dung lượng state_dict fp32 khi torch.save, tính bằng MiB (1024*1024 byte).

    Lưu ý đơn vị: hàm trả về MiB, không phải MB thập phân (1e6 byte).
    Run Log ghi cả hai: `model_size_mib` và `model_size_mb_decimal`.
    """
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
    """Thời gian forward thuần (không gồm đọc ảnh/cắt ROI), eval mode, fp32.

    Không thay đổi trạng thái train/eval và device của model gốc (khôi phục sau khi đo).
    """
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
    # Kiểm tra nhanh kiến trúc (không huấn luyện)
    m = Stage2Baseline()
    total, _ = count_params(m)
    macs = count_macs_per_roi(m)
    print(f"Params: {total:,} | MACs/ROI: {macs/1e6:.1f} M | FLOPs/ROI: {2*macs/1e9:.4f} G | "
          f"Size: {model_size_mb(m):.2f} MiB")
    print(m(torch.zeros(2, 3, 128, 128)).shape)