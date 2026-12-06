"""
src/models/stage1_decoupled.py
==============================
S1-05 (EXP-SLOT-4 — Stage 1): Kiến trúc `Stage1DecoupledD3` (`1-Head 26×26` — `Decoupled Boundary-Sharp IoU Head`).

Thiết kế trực tiếp từ kiểm định thống kê trên `S1-04` (`N = 2,987` GT boxes tập `valid`):
  1. Giữ nguyên 100% xương sống `D1` (`stem_c3` 416->52 + `stage_c4` 52->26) và xuất duy nhất 1 lưới `[B, 5, 26, 26]`
     để ngăn chặn tuyệt đối hiện tượng phân mảnh bộ phận tay/đầu từng gặp ở `S1-03` (`52×52`).
  2. Chữa E1 (Phình hộp `median 1.711× GT` ở `339/535` ca `poor_loc`) & E2 (Tụt `-10.27%` Recall ở `586` hộp mép ảnh,
     `p = 1e-6`): Bỏ lớp tích chập giãn `dilation=2` zero-pad ở Head, thay bằng tích chập đặc `dilation=1` với
     `padding_mode='replicate'` kết hợp nén biên sắc nét từ `C3 (52×52 -> 26×26)`.
  3. Chữa E1 (Đảo ngược thứ hạng Điểm–IoU làm `NMS` xóa nhầm `231` hộp đạt `IoU >= 0.50`, `Pearson r = 0.335`):
     Tách độc lập nhánh `reg_branch` (`[B, 4, 26, 26]`) và nhánh `iou_obj_branch` (`[B, 1, 26, 26]`), trong đó
     `iou_obj_branch` nhận ghép thêm hình học hộp dự đoán `sigmoid(raw_box.detach())` để chấm điểm độ khít phi tuyến.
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
        # Giữ nguyên cấu trúc xương sống của Stage1BaselineD1 (backbone[0..3] -> C3, backbone[4..6] -> C4)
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

        # Nhánh 1: Hồi quy khung bao độc lập (dilation=1, bảo toàn biên không phình hộp)
        self.reg_stem = nn.Sequential(
            ConvBNSiLUReplicate(fused_channels, head_channels, kernel_size=3, stride=1, padding=1),
            ConvBNSiLUReplicate(head_channels, head_channels, kernel_size=3, stride=1, padding=1),
        )
        self.reg_out = nn.Conv2d(head_channels, 4, kernel_size=1, stride=1, padding=0, bias=True)

        # Nhánh 2: Chấm điểm IoU-Aware Objectness độc lập, điều kiện hóa trên hình học hộp .detach()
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

        # Safeguard 1: Khởi tạo đầu ra an toàn đồng nhất với Stage1BaselineD1
        nn.init.normal_(self.reg_out.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.obj_out.weight, mean=0.0, std=0.01)
        assert self.reg_out.bias is not None and self.obj_out.bias is not None
        with torch.no_grad():
            bias_obj = -math.log((1.0 - prior_prob) / prior_prob)
            self.obj_out.bias.fill_(bias_obj)
            self.reg_out.bias[0:2].fill_(0.0)
            self.reg_out.bias[2:4].fill_(-1.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c3 = self.stem_c3(x)
        c4 = self.stage_c4(c3)
        fused = torch.cat((self.c4_proj(c4), self.c3_down(c3)), dim=1)

        raw_box = self.reg_out(self.reg_stem(fused))
        box_geom = torch.sigmoid(raw_box.detach())

        obj_feat = self.obj_conv1(fused)
        obj_feat = self.obj_conv2(torch.cat((obj_feat, box_geom), dim=1))
        obj_logit = self.obj_out(obj_feat)

        return torch.cat((obj_logit, raw_box), dim=1)
