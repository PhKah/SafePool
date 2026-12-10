"""WP-3.1 / S2-08: Stage 2 GhostNetV2 (GhostBottleneck + Residual + Coordinate Attention + Dropout/EMA), From Scratch.

- Đầu vào  : ROI [B, 3, 128, 128], float32 [0, 1] (theo Data Contract WP-1.3).
- Đầu ra   : logits [B, 3]  (0 Drowning, 1 Person out of water, 2 Swimming).
- Không pre-trained weights, không AdaptiveAvgPool2d, không MultiheadAttention (xuất ONNX/TensorRT/TFLite sạch).
- Giải quyết điểm yếu của GhostNet 5 tầng nông (Small/Medium/Large):
  1. Tăng chiều sâu bằng 9 GhostBottleneck có nhánh residual và các block stride=1 tinh chế không gian
     (đặc biệt cải thiện cảnh đông >= 3 người và giảm nhầm Drowning -> Swimming).
  2. Gắn Coordinate Attention (CA) ở stage 3, 4, 5 (16x16, 8x8, 4x4) để giữ thông tin tọa độ dọc/ngang
     (đầu/thân so với mặt nước) và lọc nhiễu chói sáng / bọt nước / che khuất.
  3. Chống overfit từ đầu với Dropout(0.25), DropPath(0.10) và ModelEMA (decay=0.995).
- Ngân sách lý thuyết WP-3.1 (128x128):
  Params: 614,957 (47.3% trần 1.30M) | MACs/ROI: ~48.04M | FLOPs/ROI: ~0.0961G (53.4% trần 0.18G).

Huấn luyện S2-08 : python -m src.train_stage2_GhostNetV2 --run-id S2-08 --run-log-dir Specs/run_logs
Kiểm tra nhanh   : python -m src.models.stage2_GhostNetV2
"""
from __future__ import annotations

import copy
import io
import math
import time
from typing import Dict, Sequence, Tuple

import torch
from torch import nn

NUM_CLASSES = 3
CLASS_NAMES = ("Drowning", "Person out of water", "Swimming")
DROWNING_ID = 0

GHOSTNET_V2_STEM_CHANNELS = 24
GHOSTNET_V2_HEAD_CHANNELS = 256

# (mid_ch, cout, dw_kernel_size, stride, use_ca)
GHOSTNET_V2_CFG: Tuple[Tuple[int, int, int, int, bool], ...] = (
    (48, 24, 3, 1, False),   # 64x64
    (72, 40, 3, 2, False),   # 32x32
    (120, 40, 3, 1, False),  # 32x32
    (120, 80, 5, 2, True),   # 16x16 + CA
    (200, 80, 3, 1, True),   # 16x16 + CA
    (240, 128, 5, 2, True),  # 8x8 + CA
    (320, 128, 3, 1, True),  # 8x8 + CA
    (384, 192, 5, 2, True),  # 4x4 + CA
    (480, 192, 3, 1, True),  # 4x4 + CA
)


class GlobalAvgPool2d(nn.Module):
    """GAP cố định: [B, C, H, W] -> [B, C] (trung bình theo H, W). Không dùng Adaptive."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


class DropPath(nn.Module):
    """Stochastic Depth theo mẫu trên nhánh residual (tự bỏ qua ở chế độ eval)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class CoordinateAttention(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) cài bằng mean(dim=3/2) không dùng AdaptiveAvgPool2d.

    Giữ nguyên thông tin vị trí theo trục dọc (Y) và ngang (X) giúp phân biệt tư thế đầu/thân
    trên mặt nước trong cảnh đông người hoặc khi bị che khuất một phần.
    """

    def __init__(self, channels: int, reduction: int = 8, min_mid: int = 16) -> None:
        super().__init__()
        mid = max(min_mid, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                      # [B, C, H, 1]
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # [B, C, W, 1]
        y = torch.cat([x_h, x_w], dim=2)                       # [B, C, H+W, 1]
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                          # [B, mid, 1, W]
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


class GhostModuleV2(nn.Module):
    """Ghost module (pointwise/conv chính + cheap depthwise conv) dùng trong GhostBottleneck."""

    def __init__(
        self,
        cin: int,
        cout: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        relu: bool = True,
    ) -> None:
        super().__init__()
        self.cout = cout
        init_ch = math.ceil(cout / ratio)
        new_ch = init_ch * (ratio - 1)

        primary_layers = [
            nn.Conv2d(cin, init_ch, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_ch),
        ]
        if relu:
            primary_layers.append(nn.ReLU(inplace=True))
        self.primary = nn.Sequential(*primary_layers)

        cheap_layers = [
            nn.Conv2d(init_ch, new_ch, dw_size, 1, dw_size // 2, groups=init_ch, bias=False),
            nn.BatchNorm2d(new_ch),
        ]
        if relu:
            cheap_layers.append(nn.ReLU(inplace=True))
        self.cheap = nn.Sequential(*cheap_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary(x)
        x2 = self.cheap(x1)
        return torch.cat([x1, x2], dim=1)[:, : self.cout]


class GhostBottleneck(nn.Module):
    """GhostBottleneck: Ghost(expand) -> [DWConv s=2] -> [CoordinateAttention] -> Ghost(project) + Residual."""

    def __init__(
        self,
        cin: int,
        mid_ch: int,
        cout: int,
        dw_kernel_size: int = 3,
        stride: int = 1,
        use_ca: bool = False,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.ghost1 = GhostModuleV2(cin, mid_ch, kernel_size=1, dw_size=3, stride=1, relu=True)
        if stride > 1:
            self.dw = nn.Sequential(
                nn.Conv2d(
                    mid_ch,
                    mid_ch,
                    dw_kernel_size,
                    stride=stride,
                    padding=dw_kernel_size // 2,
                    groups=mid_ch,
                    bias=False,
                ),
                nn.BatchNorm2d(mid_ch),
            )
        else:
            self.dw = nn.Identity()

        self.attn = CoordinateAttention(mid_ch) if use_ca else nn.Identity()
        self.ghost2 = GhostModuleV2(mid_ch, cout, kernel_size=1, dw_size=3, stride=1, relu=False)

        if stride == 1 and cin == cout:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    cin,
                    cin,
                    dw_kernel_size,
                    stride=stride,
                    padding=dw_kernel_size // 2,
                    groups=cin,
                    bias=False,
                ),
                nn.BatchNorm2d(cin),
                nn.Conv2d(cin, cout, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(cout),
            )

        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.ghost1(x)
        out = self.dw(out)
        out = self.attn(out)
        out = self.ghost2(out)
        return residual + self.drop_path(out)


def _init_weights(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.01)
            nn.init.zeros_(m.bias)


class Stage2GhostNetV2(nn.Module):
    """GhostNetV2 cho Stage 2 SafePool: Stem + 9 GhostBottleneck(Residual + CA) + Head + Dropout + Linear."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.25,
        drop_path_rate: float = 0.10,
        cfg: Sequence[Tuple[int, int, int, int, bool]] = GHOSTNET_V2_CFG,
        stem_channels: int = GHOSTNET_V2_STEM_CHANNELS,
        head_channels: int = GHOSTNET_V2_HEAD_CHANNELS,
    ) -> None:
        super().__init__()
        self.cfg = tuple(cfg)
        self.stem_channels = int(stem_channels)
        self.head_channels = int(head_channels)
        self.dropout_rate = float(dropout)
        self.drop_path_rate = float(drop_path_rate)

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.stem_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.stem_channels),
            nn.ReLU(inplace=True),
        )

        n_blocks = len(self.cfg)
        dp_rates = (
            [self.drop_path_rate * i / max(1, n_blocks - 1) for i in range(n_blocks)]
            if n_blocks > 1
            else [0.0]
        )

        blocks = []
        cin = self.stem_channels
        for (mid_ch, cout, dw_k, stride, use_ca), dp in zip(self.cfg, dp_rates):
            blocks.append(
                GhostBottleneck(
                    cin=cin,
                    mid_ch=mid_ch,
                    cout=cout,
                    dw_kernel_size=dw_k,
                    stride=stride,
                    use_ca=use_ca,
                    drop_path=dp,
                )
            )
            cin = cout
        self.blocks = nn.Sequential(*blocks)

        self.conv_head = nn.Sequential(
            nn.Conv2d(cin, self.head_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.head_channels),
            nn.ReLU(inplace=True),
        )
        self.pool = GlobalAvgPool2d()
        self.drop = nn.Dropout(self.dropout_rate) if self.dropout_rate > 0 else nn.Identity()
        self.fc = nn.Linear(self.head_channels, num_classes)
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.conv_head(x)
        x = self.pool(x)
        return self.fc(self.drop(x))


class ModelEMA:
    """Exponential Moving Average (EMA) cho trọng số mô hình giúp giảm phương sai valid -> test."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay phải nằm trong (0, 1), nhận: {decay}")
        self.decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for ema_p, model_p in zip(self.module.parameters(), model.parameters()):
            if ema_p.dtype.is_floating_point:
                ema_p.mul_(d).add_(model_p.detach(), alpha=1.0 - d)
            else:
                ema_p.copy_(model_p.detach())
        for ema_b, model_b in zip(self.module.buffers(), model.buffers()):
            ema_b.copy_(model_b.detach())


# --------------------------------------------------------------------------- #
# Đo lường: Params, FLOPs/ROI, Model Size, tốc độ suy luận
# --------------------------------------------------------------------------- #
def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def count_macs_per_roi(model: nn.Module, input_hw: Tuple[int, int] = (128, 128)) -> int:
    """MACs cho 1 ROI, chỉ tính Conv2d (kể cả depthwise) và Linear (BN/ReLU/GAP/concat/sigmoid bỏ qua).

    FLOPs ~= 2 x MACs.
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
        model(torch.zeros(1, 3, *input_hw, device=device))
    finally:
        model.train(was_training)
        for h in handles:
            h.remove()
    return int(macs)


def model_size_mb(model: nn.Module) -> float:
    """Dung lượng state_dict fp32 khi torch.save, tính bằng MiB (1024*1024 byte)."""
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
    """Thời gian forward thuần (không gồm đọc ảnh/cắt ROI), eval mode, fp32."""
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
    m = Stage2GhostNetV2()
    total, _ = count_params(m)
    macs = count_macs_per_roi(m)
    print(f"Blocks: {len(m.blocks)} | Head: {m.head_channels}")
    print(
        f"Params: {total:,} | MACs/ROI: {macs / 1e6:.2f} M | "
        f"FLOPs/ROI: {2 * macs / 1e9:.5f} G | Size: {model_size_mb(m):.2f} MiB"
    )
    print("Output shape:", m(torch.zeros(2, 3, 128, 128)).shape)
