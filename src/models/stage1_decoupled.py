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
from torch.nn import functional as F

from src.models.stage1_baseline import ConvBNSiLU, _decode_single_grid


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
    """Hai nhánh 3×3 chia đôi số kênh đầu ra của S1-06."""

    def __init__(self, in_channels: int, out_channels: int, wide_dilation: int) -> None:
        super().__init__()
        if out_channels < 2 or out_channels % 2:
            raise ValueError("DualScale yêu cầu số kênh đầu ra chẵn và >= 2")
        half = out_channels // 2
        self.conv_local = nn.Conv2d(
            in_channels, half, 3, padding=1, padding_mode="replicate", bias=False,
        )
        self.conv_wide = nn.Conv2d(
            in_channels, half, 3, padding=wide_dilation, dilation=wide_dilation,
            padding_mode="replicate", bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(torch.cat((self.conv_local(x), self.conv_wide(x)), dim=1)))


class BoxAlignedRescorer(nn.Module):
    """Hiệu chỉnh logit bằng 9 điểm đặc trưng bên trong hộp đã giải mã."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(channels, 8, kernel_size=1)
        self.score = nn.Conv2d(8 * 9, 1, kernel_size=1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, fused: torch.Tensor, predictions: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = predictions.shape
        boxes, _ = _decode_single_grid(predictions.detach().float(), center_scale=2.0)
        positions = boxes.new_tensor((1 / 6, 0.5, 5 / 6))
        y, x = torch.meshgrid(positions, positions, indexing="ij")
        offsets = torch.stack((x.flatten(), y.flatten()), dim=-1)
        lo, hi = boxes[..., :2], boxes[..., 2:]
        grid = lo.unsqueeze(2) + (hi - lo).unsqueeze(2) * offsets
        # Gom 9 điểm của mỗi ô vào chiều rộng để lấy mẫu toàn batch bằng một phép toán.
        grid = grid.reshape(batch, height, width * 9, 2).mul(2).sub(1)
        projected = self.project(fused).float()
        samples = F.grid_sample(projected, grid, padding_mode="border", align_corners=False)
        samples = samples.reshape(batch, 8, height, width, 9).permute(0, 1, 4, 2, 3)
        return self.score(samples.reshape(batch, 72, height, width))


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

    def _fuse(self, c3: torch.Tensor, c4: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.c4_proj(c4), self.c3_down(c3)), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c3 = self.stem_c3(x)
        c4 = self.stage_c4(c3)
        fused = self._fuse(c3, c4)

        raw_box = self.reg_out(self.reg_stem(fused))
        box_geom = torch.sigmoid(raw_box.detach())

        obj_feat = self.obj_conv1(fused)
        obj_feat = self.obj_conv2(torch.cat((obj_feat, box_geom), dim=1))
        obj_logit = self.obj_out(obj_feat)

        return self._predictions(fused, obj_logit, raw_box)

    def _predictions(self, fused: torch.Tensor, obj_logit: torch.Tensor, raw_box: torch.Tensor) -> torch.Tensor:
        return torch.cat((obj_logit, raw_box), dim=1)


class Stage1MultiScaleDecoupledD3MS(Stage1DecoupledD3):
    """D3-MS S1-06 và hai đối chứng đường nối tắt C3 trên cùng head."""

    def __init__(
        self, in_channels: int = 3, c3_skip_channels: int = 48, c4_proj_channels: int = 112,
        head_channels: int = 96, prior_prob: float = 0.01, c3_skip: str = "concat",
    ) -> None:
        if c3_skip not in {"concat", "off", "gated"}:
            raise ValueError(f"Chế độ nối tắt C3 không hợp lệ: {c3_skip}")
        super().__init__(in_channels, c3_skip_channels, c4_proj_channels, head_channels, prior_prob)
        fused_channels = c3_skip_channels + c4_proj_channels
        self.reg_stem = nn.Sequential(
            DualScaleConvBNSiLUReplicate(fused_channels, head_channels, wide_dilation=2),
            DualScaleConvBNSiLUReplicate(head_channels, head_channels, wide_dilation=3),
        )
        self.obj_conv1 = DualScaleConvBNSiLUReplicate(fused_channels, head_channels, wide_dilation=2)
        self.obj_conv2 = DualScaleConvBNSiLUReplicate(head_channels + 4, head_channels, wide_dilation=3)
        self._init_weights(prior_prob=prior_prob)

        self.c3_skip = c3_skip
        self.c3_skip_channels = c3_skip_channels
        if c3_skip == "gated":
            self.fusion_gate = nn.Conv2d(fused_channels, 2, kernel_size=1)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.zeros_(self.fusion_gate.bias)

    def _fuse(self, c3: torch.Tensor, c4: torch.Tensor) -> torch.Tensor:
        c4_proj = self.c4_proj(c4)
        if self.c3_skip == "off":
            batch, _, height, width = c4_proj.shape
            skip = c4_proj.new_zeros((batch, self.c3_skip_channels, height, width))
            return torch.cat((c4_proj, skip), dim=1)

        c3_proj = self.c3_down(c3)
        fused = torch.cat((c4_proj, c3_proj), dim=1)
        if self.c3_skip == "gated":
            gates = 2.0 * self.fusion_gate(fused).sigmoid()
            return torch.cat((c4_proj * gates[:, :1], c3_proj * gates[:, 1:]), dim=1)
        return fused


class Stage1BoxRescoreD3MS(Stage1MultiScaleDecoupledD3MS):
    """Giữ trọng số và tọa độ S1-06 cố định, chỉ học phần hiệu chỉnh objectness."""

    def __init__(self) -> None:
        super().__init__()
        self.requires_grad_(False)
        self.rescorer = BoxAlignedRescorer(channels=160)
        self.train()

    def train(self, mode: bool = True) -> Stage1BoxRescoreD3MS:
        # BatchNorm của detector cũng phải cố định trong khi huấn luyện rescorer.
        super().train(False)
        self.training = mode
        self.rescorer.train(mode)
        return self

    def _predictions(self, fused: torch.Tensor, obj_logit: torch.Tensor, raw_box: torch.Tensor) -> torch.Tensor:
        predictions = super()._predictions(fused, obj_logit, raw_box)
        correction = self.rescorer(fused, predictions)
        return torch.cat((obj_logit + correction, raw_box), dim=1)


D3_ARCHITECTURES = ("d3_decoupled", "d3_multiscale", "d3_multiscale_no_skip", "d3_multiscale_gated", "d3_box_rescore")


def build_stage1_d3(arch: str) -> Stage1DecoupledD3:
    if arch == "d3_decoupled":
        return Stage1DecoupledD3()
    if arch == "d3_box_rescore":
        return Stage1BoxRescoreD3MS()
    skip_mode = {"d3_multiscale": "concat", "d3_multiscale_no_skip": "off", "d3_multiscale_gated": "gated"}
    if arch not in skip_mode:
        raise ValueError(f"Kiến trúc D3 không hợp lệ: {arch}")
    return Stage1MultiScaleDecoupledD3MS(c3_skip=skip_mode[arch])
