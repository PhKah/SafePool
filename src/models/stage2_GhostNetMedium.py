"""WP-3.1 / S2-03: Stage 2 GhostNetMedium (ROI classifier) = GhostNet-style 2.50x, From Scratch.

- Đầu vào  : ROI [B, 3, 128, 128], float32 [0, 1] (theo Data Contract WP-1.3).
- Đầu ra   : logits [B, 3]  (0 Drowning, 1 Person out of water, 2 Swimming).
- Không softmax trong forward vì nn.CrossEntropyLoss đã gộp log-softmax.
- Không pre-trained weights, không attention, không residual.
- Kiến trúc: 5 Ghost module (stride 2), số kênh (40, 60, 100, 160, 240) = base (16, 24, 40, 64, 96) x 2.5.
    Mỗi Ghost module = tích chập chính 3x3 (tạo cout/2 kênh đặc trưng) + depthwise 3x3 nhẹ
    (sinh thêm cout/2 kênh "ghost" từ đặc trưng chính) -> ghép (concat) thành cout kênh.
    Kích thước đặc trưng với ROI 128: 64 -> 32 -> 16 -> 8 -> 4, rồi GAP -> 240 -> 3.
- GAP cài bằng `x.mean((2, 3))` (tương đương AdaptiveAvgPool2d(1)), thuận tiện export ONNX/TensorRT/TFLite.
- `Stage2GhostNetMedium` giữ nguyên tên và chữ ký để các module khác (train script, notebook) không phải đổi import.
    CNN thuần cũ được giữ lại dưới tên `Stage2PlainCNN` (legacy) để còn so sánh.

Kết quả tham chiếu (Cell E, validation, seed 42, so với CNN thuần cũ trong cùng lượt chạy):
    Drowning Recall 83.042% (+1.251 pp) | FAR 7.389% (-8.603 pp) | Macro-F1 83.750% (+4.477 pp).

Huấn luyện S2-03 : python -m src.train_stage2_GhostNetMedium --run-id S2-03
Kiểm tra nhanh kiến trúc: python -m src.models.stage2_GhostNetMedium

File này chỉ chứa kiến trúc và các hàm đo chi phí (Params, MACs, Model Size, tốc độ suy luận).
Metric (Recall, Macro F1, FAR) lấy từ src/metrics.py qua src/engine/trainer.py (WP-2.1).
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

GHOST_BASE_WIDTHS = (16, 24, 40, 64, 96)
GHOST_MULTIPLIER = 2.5

# Số liệu báo cáo từ Cell E (validation, seed 42). Chỉ để đối chiếu, không dùng trong logic.
REFERENCE_VALID_SEED42 = {
    "source": "Cell E stage2_algorithm_comparison, validation, seed 42",
    "ghost_2.50x": {"drowning_recall_pct": 83.042, "far_pct": 7.389, "macro_f1_pct": 83.750},
    "delta_vs_plain_cnn_pp": {"drowning_recall": +1.251, "far": -8.603, "macro_f1": +4.477},
}


def ghost_widths(multiplier: float = GHOST_MULTIPLIER, base: Sequence[int] = GHOST_BASE_WIDTHS) -> Tuple[int, ...]:
    """Số kênh từng stage = base x multiplier, làm tròn về số chẵn (cùng công thức Cell E)."""
    return tuple(max(2, int(round((w * multiplier) / 2) * 2)) for w in base)


GHOST_WIDTHS = ghost_widths()  # (40, 60, 100, 160, 240)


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


class GhostModule(nn.Module):
    """Ghost module: conv chính tạo ceil(cout/ratio) kênh, depthwise conv nhẹ sinh phần còn lại.

    out = concat(primary(x), cheap(primary(x)))[:, :cout]
    """

    def __init__(
        self,
        cin: int,
        cout: int,
        stride: int = 2,
        ratio: int = 2,
        kernel_size: int = 3,
        dw_size: int = 3,
    ) -> None:
        super().__init__()
        self.cout = cout
        init_ch = math.ceil(cout / ratio)
        new_ch = init_ch * (ratio - 1)
        self.primary = nn.Sequential(
            nn.Conv2d(cin, init_ch, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_ch),
            nn.ReLU(inplace=True),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(init_ch, new_ch, dw_size, 1, dw_size // 2, groups=init_ch, bias=False),
            nn.BatchNorm2d(new_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary(x)
        x2 = self.cheap(x1)
        return torch.cat([x1, x2], dim=1)[:, : self.cout]


def _init_weights(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.01)
            nn.init.zeros_(m.bias)


class Stage2GhostNetMedium(nn.Module):
    """GhostNet-style 2.50x: 5 x GhostModule(stride 2) + GAP + Linear(240 -> 3)."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: Sequence[int] = GHOST_WIDTHS,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.widths = tuple(widths)
        layers, cin = [], 3
        for w in self.widths:
            layers.append(GhostModule(cin, w, stride=2))
            cin = w
        self.features = nn.Sequential(*layers)
        self.pool = GlobalAvgPool2d()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(cin, num_classes)
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.fc(self.drop(x))


class Stage2PlainCNN(nn.Module):
    """(Legacy) CNN thuần cũ: stem + 4 stage x (conv s2 + conv s1) + GAP + Linear. Giữ để so sánh."""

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
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.pool(self.features(x))))


# --------------------------------------------------------------------------- #
# Đo lường: Params, FLOPs/ROI, Model Size, tốc độ suy luận
# --------------------------------------------------------------------------- #
def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def count_macs_per_roi(model: nn.Module, input_hw: Tuple[int, int] = (128, 128)) -> int:
    """MACs cho 1 ROI, chỉ tính Conv2d (kể cả depthwise) và Linear (BN/ReLU/GAP/concat bỏ qua).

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
    m = Stage2GhostNetMedium()
    total, _ = count_params(m)
    macs = count_macs_per_roi(m)
    print(f"widths: {m.widths}")
    print(f"Params: {total:,} | MACs/ROI: {macs/1e6:.1f} M | FLOPs/ROI: {2*macs/1e9:.4f} G | "
          f"Size: {model_size_mb(m):.2f} MiB")
    print(m(torch.zeros(2, 3, 128, 128)).shape)
