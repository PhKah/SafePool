"""
src/models/stage1_decoupled.py
==============================
S1-05, S1-06 & S1-08 (Stage 1): Họ kiến trúc Decoupled IoU-Aware 1-Head `26×26`:
  - `Stage1DecoupledD3` (`S1-05`): Nối biên `c3_down (52->26)` + tích chập đặc `dilation=1 replicate` + tách 2 nhánh
    `reg` / `iou_obj` (`mAP@50 = 52.76%`, `Small-box = 71.78%`, `Border = 68.09%`).
  - `Stage1MultiScaleDecoupledD3MS` (`S1-06`): Thay 4 lớp `3×3` thuần `d=1` trong Head bằng khối chia đôi kênh song song
    `DualScaleConvBNSiLUReplicate` (`48ch d=1 + 48ch d=2/3`, đều `padding_mode='replicate'`) để khôi phục vùng tiếp nhận
    cực đại `RF_max = 303 px` cho nhóm mục tiêu cận cảnh `XLarge >= 160×160 px` với `+0` Params và `+0` FLOPs so với `D3`.
  - `Stage1ScaleGatedDecoupledD3MS` (`S1-08`, PA 2): Gắn cổng chú ý không gian nhẹ `2.0 × softmax(Conv1×1)` lên từng khối
    `DualScaleConvBNSiLUReplicate` để điều tiết động tỷ lệ giữa nhánh `d=1` và `d=2/3` theo từng ô `(y, x)`.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.models.stage1_baseline import ConvBNSiLU


class ConvBNSiLUReplicate(nn.Module):
    """Khối Conv2d (dilation=1, padding_mode='replicate') -> BatchNorm2d -> SiLU bảo toàn biên khung hình."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode="replicate" if padding > 0 else "zeros",
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DualScaleConvBNSiLUReplicate(nn.Module):
    """
    Khối tích chập đa tầm nhìn chia đôi kênh song song (+0 Params / +0 FLOPs so với Conv3×3 đơn):
      - Nửa kênh đầu (`dilation=1, replicate`): giữ biên cục bộ sắc nét cho Small/Medium/Crowded.
      - Nửa kênh sau (`dilation=wide_dilation, replicate`): mở rộng RF cho XLarge >= 160 px mà không nhiễu mép ảnh.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        wide_dilation: int = 2,
    ) -> None:
        super().__init__()
        if out_channels < 2 or out_channels % 2 != 0:
            raise ValueError(f"out_channels phải chẵn >= 2, nhận: {out_channels}")
        half = out_channels // 2
        self.conv_local = nn.Conv2d(
            in_channels,
            half,
            kernel_size=3,
            stride=1,
            padding=1,
            dilation=1,
            padding_mode="replicate",
            bias=False,
        )
        self.conv_wide = nn.Conv2d(
            in_channels,
            out_channels - half,
            kernel_size=3,
            stride=1,
            padding=wide_dilation,
            dilation=wide_dilation,
            padding_mode="replicate",
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat((self.conv_local(x), self.conv_wide(x)), dim=1)
        return self.act(self.bn(out))


class ScaleGatedDualScaleConvBNSiLUReplicate(DualScaleConvBNSiLUReplicate):
    """
    Khối DualScale gắn cổng chọn tỷ lệ không gian nhẹ (`2.0 * softmax`):
      - `g_local(y, x) + g_wide(y, x) = 2.0`, khởi tạo tại ~`[1.0, 1.0]` để xuất phát tương đương `S1-06`.
      - Điều tiết động nhánh cục bộ `d=1` vs nhánh rộng `d=2/3` theo từng ô lưới `(y, x)`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        wide_dilation: int = 2,
        gate_hidden: int = 24,
    ) -> None:
        super().__init__(in_channels=in_channels, out_channels=out_channels, wide_dilation=wide_dilation)
        self.half_channels = out_channels // 2
        self.scale_gate = nn.Sequential(
            nn.Conv2d(out_channels, gate_hidden, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(gate_hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden, 2, kernel_size=1, stride=1, padding=0, bias=True),
        )
        self.init_gate()

    def init_gate(self) -> None:
        """Khởi tạo cổng gần đồng nhất `[1.0, 1.0]` (không làm méo phương sai đặc trưng ở Epoch 0)."""
        last_conv = self.scale_gate[-1]
        assert isinstance(last_conv, nn.Conv2d)
        nn.init.normal_(last_conv.weight, mean=0.0, std=1e-3)
        if last_conv.bias is not None:
            with torch.no_grad():
                last_conv.bias.zero_()

    def compute_scale_gate(self, feat: torch.Tensor) -> torch.Tensor:
        """Trả về tensor trọng số `[B, 2, H, W]` gồm `(g_local, g_wide)` trong `(0, 2)`."""
        return 2.0 * torch.softmax(self.scale_gate(feat), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = super().forward(x)
        gates = self.compute_scale_gate(feat)
        feat_local, feat_wide = feat.split(self.half_channels, dim=1)
        return torch.cat((feat_local * gates[:, 0:1], feat_wide * gates[:, 1:2]), dim=1)


class Stage1DecoupledD3(nn.Module):
    """
    Single-Scale Decoupled Boundary-Sharp IoU Person Localizer (`D3`, `26×26` tại input `416×416`, 0% pretrained).
    Đầu ra: Tensor `[B, 5, H/16, W/16]` tương ứng `[obj_logit, raw_tx, raw_ty, raw_tw, raw_th]`.
    """

    stride: int = 16

    def __init__(
        self,
        in_channels: int = 3,
        c3_skip_channels: int = 48,
        c4_proj_channels: int = 112,
        head_channels: int = 96,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        self.stem_c3 = nn.Sequential(
            ConvBNSiLU(in_channels, 32, kernel_size=3, stride=2, padding=1),          # 416 -> 208
            ConvBNSiLU(32, 64, kernel_size=3, stride=2, padding=1),                   # 208 -> 104
            ConvBNSiLU(64, 128, kernel_size=3, stride=2, padding=1),                  # 104 -> 52
            ConvBNSiLU(128, 128, kernel_size=3, stride=1, padding=1),                 # 52 -> 52 (C3)
        )
        self.stage_c4 = nn.Sequential(
            ConvBNSiLU(128, 160, kernel_size=3, stride=2, padding=1),                 # 52 -> 26
            ConvBNSiLU(160, 160, kernel_size=3, stride=1, padding=1),                 # 26 -> 26
            ConvBNSiLU(160, 160, kernel_size=3, stride=1, padding=2, dilation=2),     # 26 -> 26 (C4)
        )

        fused_channels = c3_skip_channels + c4_proj_channels
        self.c3_down = ConvBNSiLUReplicate(128, c3_skip_channels, kernel_size=3, stride=2, padding=1)
        self.c4_proj = ConvBNSiLU(160, c4_proj_channels, kernel_size=1, stride=1, padding=0)

        self.reg_stem = nn.Sequential(
            ConvBNSiLUReplicate(fused_channels, head_channels, kernel_size=3, stride=1, padding=1),
            ConvBNSiLUReplicate(head_channels, head_channels, kernel_size=3, stride=1, padding=1),
        )
        self.reg_out = nn.Conv2d(head_channels, 4, kernel_size=1, stride=1, padding=0, bias=True)

        self.obj_conv1 = ConvBNSiLUReplicate(fused_channels, head_channels, kernel_size=3, stride=1, padding=1)
        self.obj_conv2 = ConvBNSiLUReplicate(head_channels + 4, head_channels, kernel_size=3, stride=1, padding=1)
        self.obj_out = nn.Conv2d(head_channels, 1, kernel_size=1, stride=1, padding=0, bias=True)

        self._init_weights(prior_prob=prior_prob)

    def _init_weights(self, prior_prob: float = 0.01) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.normal_(self.reg_out.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.obj_out.weight, mean=0.0, std=0.01)
        assert self.reg_out.bias is not None and self.obj_out.bias is not None
        with torch.no_grad():
            bias_obj = -math.log((1.0 - prior_prob) / prior_prob)
            self.obj_out.bias.fill_(bias_obj)
            self.reg_out.bias[0:2].fill_(0.0)
            self.reg_out.bias[2:4].fill_(-1.4)

    def _forward_p4_from_c3_c4(
        self, c3: torch.Tensor, c4: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = torch.cat((self.c4_proj(c4), self.c3_down(c3)), dim=1)

        reg_feat = self.reg_stem(fused)
        raw_box = self.reg_out(reg_feat)
        box_geom = torch.sigmoid(raw_box.detach())

        obj_feat = self.obj_conv1(fused)
        obj_feat = self.obj_conv2(torch.cat((obj_feat, box_geom), dim=1))
        obj_logit = self.obj_out(obj_feat)
        return obj_logit, raw_box, reg_feat

    def _forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c3 = self.stem_c3(x)
        c4 = self.stage_c4(c3)
        return self._forward_p4_from_c3_c4(c3, c4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        obj_logit, raw_box, _ = self._forward_features(x)
        return torch.cat((obj_logit, raw_box), dim=1)


class Stage1MultiScaleDecoupledD3MS(Stage1DecoupledD3):
    """
    S1-06 (`D3-MS`): Kế thừa nguyên vẹn `Stage1DecoupledD3`, chỉ thay 4 lớp tích chập `3×3` thuần `d=1` trong Head
    bằng `DualScaleConvBNSiLUReplicate` (`d=1 + d=2` ở tầng 1, `d=1 + d=3` ở tầng 2) với `+0` Params và `+0` FLOPs.
    """

    def _build_dualscale_head(
        self,
        fused_channels: int,
        head_channels: int,
        block_cls: type[DualScaleConvBNSiLUReplicate],
    ) -> None:
        self.reg_stem = nn.Sequential(
            block_cls(fused_channels, head_channels, wide_dilation=2),
            block_cls(head_channels, head_channels, wide_dilation=3),
        )
        self.obj_conv1 = block_cls(fused_channels, head_channels, wide_dilation=2)
        self.obj_conv2 = block_cls(head_channels + 4, head_channels, wide_dilation=3)

    def __init__(
        self,
        in_channels: int = 3,
        c3_skip_channels: int = 48,
        c4_proj_channels: int = 112,
        head_channels: int = 96,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            c3_skip_channels=c3_skip_channels,
            c4_proj_channels=c4_proj_channels,
            head_channels=head_channels,
            prior_prob=prior_prob,
        )
        self._build_dualscale_head(
            fused_channels=c3_skip_channels + c4_proj_channels,
            head_channels=head_channels,
            block_cls=DualScaleConvBNSiLUReplicate,
        )
        self._init_weights(prior_prob=prior_prob)


class Stage1ScaleGatedDecoupledD3MS(Stage1MultiScaleDecoupledD3MS):
    """
    S1-08 (`SK-D3MS`, PA 2): Kế thừa kiến trúc `Stage1MultiScaleDecoupledD3MS` (5 kênh, `Stage1IoUAwareLoss`),
    thay 4 khối Head bằng `ScaleGatedDualScaleConvBNSiLUReplicate` để điều tiết động nhánh `d=1` vs `d=2/3`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        c3_skip_channels: int = 48,
        c4_proj_channels: int = 112,
        head_channels: int = 96,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            c3_skip_channels=c3_skip_channels,
            c4_proj_channels=c4_proj_channels,
            head_channels=head_channels,
            prior_prob=prior_prob,
        )
        self._build_dualscale_head(
            fused_channels=c3_skip_channels + c4_proj_channels,
            head_channels=head_channels,
            block_cls=ScaleGatedDualScaleConvBNSiLUReplicate,
        )
        self._init_weights(prior_prob=prior_prob)

    def _init_weights(self, prior_prob: float = 0.01) -> None:
        super()._init_weights(prior_prob=prior_prob)
        for m in self.modules():
            if isinstance(m, ScaleGatedDualScaleConvBNSiLUReplicate):
                m.init_gate()


class Stage1MultiScaleDecoupledD3MSIoU(Stage1MultiScaleDecoupledD3MS):
    """
    S1-07 (`D3-MS-IoU`, PA 1): Kế thừa `Stage1MultiScaleDecoupledD3MS` và gắn thêm 1 lớp `iou_out (1×1: 96→1)`
    độc lập trên `reg_feat`, xuất tensor `[B, 6, H/16, W/16]` (`[obj_logit, raw_tx, raw_ty, raw_tw, raw_th, iou_logit]`).
    """

    def __init__(
        self,
        in_channels: int = 3,
        c3_skip_channels: int = 48,
        c4_proj_channels: int = 112,
        head_channels: int = 96,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            c3_skip_channels=c3_skip_channels,
            c4_proj_channels=c4_proj_channels,
            head_channels=head_channels,
            prior_prob=prior_prob,
        )
        self.iou_out = nn.Conv2d(head_channels, 1, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.normal_(self.iou_out.weight, mean=0.0, std=0.01)
        assert self.iou_out.bias is not None
        with torch.no_grad():
            self.iou_out.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        obj_logit, raw_box, reg_feat = self._forward_features(x)
        iou_logit = self.iou_out(reg_feat)
        return torch.cat((obj_logit, raw_box, iou_logit), dim=1)


DECOUPLED_ARCH_REGISTRY = {
    "d3_decoupled": Stage1DecoupledD3,
    "d3_multiscale": Stage1MultiScaleDecoupledD3MS,
    "d3_scale_gated": Stage1ScaleGatedDecoupledD3MS,
    "d3_multiscale_iou": Stage1MultiScaleDecoupledD3MSIoU,
}
