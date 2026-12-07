"""
src/models/stage1_fpn.py
========================
S1-03 (EXP-SLOT-2 — Stage 1): Kiến trúc `Stage1FPND2` với Cổ Top-Down FPN nhẹ xuất 2 Detection Heads:
  - Head `P3` (`52×52`, stride `8 px`): Bắt mục tiêu nhỏ/trung bình (`s_px <= 88 px`) và căn biên sắc nét
    để giải phóng `439` ca `0: Drowning` bị kẹt ở `0.25 <= IoU < 0.50` cùng các mục tiêu siêu nhỏ `10–15 px`.
  - Head `P4` (`26×26`, stride `16 px`, `RF ~ 207 px`): Bắt mục tiêu trung bình/lớn (`s_px >= 44 px`).

Tuân thủ nghiêm ngặt:
  - 100% From Scratch (0% pretrained).
  - Giữ nguyên công thức hàm mất mát cốt lõi của `Stage1BaselineLoss` (Bounded Sigmoid + BCE + SmoothL1 + GIoU)
    kèm phân công mục tiêu theo quy mô có vùng đệm `ignore_mask` chống xung đột gradient biên tỷ lệ.
  - Nằm gọn dưới trần `STAGE1_BUDGET`: `~1.26M` params (`<= 2.2M`), `~3.78 GFLOPs` (`<= 4.5 GFLOPs`).
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.models.stage1_baseline import ConvBNSiLU, generalized_box_iou_paired
from src.models.stage1_decoupled import ConvBNSiLUReplicate, Stage1MultiScaleDecoupledD3MS


class Stage1FPND2(nn.Module):
    """
    2-Scale Top-Down FPN Person Localizer (`D2`) từ đầu (0% pretrained).
    Đầu ra: Tuple `(out_p3, out_p4)`:
      - `out_p3`: `[B, 5, 52, 52]` (stride 8 trên ảnh `416×416`)
      - `out_p4`: `[B, 5, 26, 26]` (stride 16 trên ảnh `416×416`)
    """

    strides: Tuple[int, int] = (8, 16)

    def __init__(
        self,
        in_channels: int = 3,
        fpn_channels: int = 96,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        # Khối xương sống tầng nông-trung (giữ nguyên cấu trúc backbone[0..3] của D1 -> C3 52x52)
        self.stem_c3 = nn.Sequential(
            ConvBNSiLU(in_channels, 32, kernel_size=3, stride=2, padding=1),   # 416 -> 208
            ConvBNSiLU(32, 64, kernel_size=3, stride=2, padding=1),            # 208 -> 104
            ConvBNSiLU(64, 128, kernel_size=3, stride=2, padding=1),           # 104 -> 52
            ConvBNSiLU(128, 128, kernel_size=3, stride=1, padding=1),          # 52 -> 52 (C3)
        )
        # Khối xương sống tầng sâu (giữ nguyên cấu trúc backbone[4..6] của D1 -> C4 26x26)
        self.stage_c4 = nn.Sequential(
            ConvBNSiLU(128, 160, kernel_size=3, stride=2, padding=1),          # 52 -> 26
            ConvBNSiLU(160, 160, kernel_size=3, stride=1, padding=1),          # 26 -> 26
            ConvBNSiLU(160, 160, kernel_size=3, stride=1, padding=2, dilation=2),
        )

        # Nhánh P4 (26x26 — mục tiêu vừa & lớn, RF ~207 px)
        self.head_p4_refine = ConvBNSiLU(160, 128, kernel_size=3, stride=1, padding=2, dilation=2)
        self.head_p4_out = nn.Conv2d(128, 5, kernel_size=1, stride=1, padding=0, bias=True)

        # Cổ Top-Down FPN truyền ngữ nghĩa từ P4 (26x26) lên C3 (52x52)
        self.lat_p4 = ConvBNSiLU(128, fpn_channels, kernel_size=1, stride=1, padding=0)
        self.lat_c3 = ConvBNSiLU(128, fpn_channels, kernel_size=1, stride=1, padding=0)

        # Nhánh P3 (52x52 — mục tiêu nhỏ & chi tiết biên sắc nét)
        self.head_p3_refine = nn.Sequential(
            ConvBNSiLU(fpn_channels, fpn_channels, kernel_size=3, stride=1, padding=1),
            ConvBNSiLU(fpn_channels, fpn_channels, kernel_size=3, stride=1, padding=1),
        )
        self.head_p3_out = nn.Conv2d(fpn_channels, 5, kernel_size=1, stride=1, padding=0, bias=True)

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

        bias_obj = -math.log((1.0 - prior_prob) / prior_prob)
        for head_conv, init_wh_logit in ((self.head_p3_out, -2.2), (self.head_p4_out, -1.1)):
            nn.init.normal_(head_conv.weight, mean=0.0, std=0.01)
            assert head_conv.bias is not None
            with torch.no_grad():
                head_conv.bias[0].fill_(bias_obj)       # sigmoid ~ 0.01 chống shock loss đầu kỳ
                head_conv.bias[1:3].fill_(0.0)          # tâm ô lưới (0.5, 0.5)
                head_conv.bias[3:5].fill_(init_wh_logit)  # P3 ~ 42 px, P4 ~ 104 px

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c3 = self.stem_c3(x)                      # [B, 128, 52, 52]
        c4 = self.stage_c4(c3)                    # [B, 160, 26, 26]

        p4_feat = self.head_p4_refine(c4)         # [B, 128, 26, 26]
        out_p4 = self.head_p4_out(p4_feat)        # [B, 5, 26, 26]

        p4_up = F.interpolate(self.lat_p4(p4_feat), size=c3.shape[-2:], mode="nearest")
        p3_in = self.lat_c3(c3) + p4_up           # [B, fpn_c, 52, 52]
        p3_feat = self.head_p3_refine(p3_in)      # [B, fpn_c, 52, 52]
        out_p3 = self.head_p3_out(p3_feat)        # [B, 5, 52, 52]

        return out_p3, out_p4


class Stage1FPNIoUD3(Stage1MultiScaleDecoupledD3MS):
    """
    S1-09 (PA 3 — 2-Head Lightweight FPN + Decoupled DualScale `P4` & Compact `P3`):
      - `P4 (26×26, stride 16 px)`: Giữ nguyên 100% nhánh `96ch` `DualScale` của `S1-06` cho người vừa/lớn.
      - `P3 (52×52, stride 8 px)`: Cổ Top-Down `lat_c3(32) + up(lat_p4(32))` + Head tách đôi gọn `48ch` (`d=1 replicate`).
    Đầu ra: Tuple `(out_p3 [B, 5, 52, 52], out_p4 [B, 5, 26, 26])`.
    """

    strides: Tuple[int, int] = (8, 16)

    def __init__(
        self,
        in_channels: int = 3,
        c3_skip_channels: int = 48,
        c4_proj_channels: int = 112,
        head_channels: int = 96,
        p3_lat_channels: int = 32,
        p3_head_channels: int = 48,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            c3_skip_channels=c3_skip_channels,
            c4_proj_channels=c4_proj_channels,
            head_channels=head_channels,
            prior_prob=prior_prob,
        )
        p3_fused_channels = p3_lat_channels * 2
        self.lat_c3 = ConvBNSiLU(128, p3_lat_channels, kernel_size=1, stride=1, padding=0)
        self.lat_p4 = ConvBNSiLU(160, p3_lat_channels, kernel_size=1, stride=1, padding=0)

        self.p3_reg_conv = ConvBNSiLUReplicate(p3_fused_channels, p3_head_channels, kernel_size=3, stride=1, padding=1)
        self.p3_reg_out = nn.Conv2d(p3_head_channels, 4, kernel_size=1, stride=1, padding=0, bias=True)
        self.p3_obj_conv = ConvBNSiLUReplicate(p3_fused_channels + 4, p3_head_channels, kernel_size=3, stride=1, padding=1)
        self.p3_obj_out = nn.Conv2d(p3_head_channels, 1, kernel_size=1, stride=1, padding=0, bias=True)

        self._init_weights(prior_prob=prior_prob)

    def _init_weights(self, prior_prob: float = 0.01) -> None:
        super()._init_weights(prior_prob=prior_prob)
        if not hasattr(self, "p3_reg_out"):
            return
        bias_obj = -math.log((1.0 - prior_prob) / prior_prob)
        with torch.no_grad():
            self.reg_out.bias[2:4].fill_(-1.2)
            nn.init.normal_(self.p3_reg_out.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.p3_obj_out.weight, mean=0.0, std=0.01)
            assert self.p3_reg_out.bias is not None and self.p3_obj_out.bias is not None
            self.p3_obj_out.bias.fill_(bias_obj)
            self.p3_reg_out.bias[0:2].fill_(0.0)
            self.p3_reg_out.bias[2:4].fill_(-2.2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c3 = self.stem_c3(x)
        c4 = self.stage_c4(c3)

        p4_obj, p4_box, _ = self._forward_p4_from_c3_c4(c3, c4)
        out_p4 = torch.cat((p4_obj, p4_box), dim=1)

        p4_up = F.interpolate(self.lat_p4(c4), size=c3.shape[-2:], mode="nearest")
        p3_fused = torch.cat((self.lat_c3(c3), p4_up), dim=1)
        p3_box = self.p3_reg_out(self.p3_reg_conv(p3_fused))
        p3_geom = torch.sigmoid(p3_box.detach())
        p3_obj = self.p3_obj_out(self.p3_obj_conv(torch.cat((p3_fused, p3_geom), dim=1)))
        out_p3 = torch.cat((p3_obj, p3_box), dim=1)
        return out_p3, out_p4


class Stage1FPNLoss(nn.Module):
    """
    Hàm mất mát 2-Head giữ nguyên công thức toán học của `Stage1BaselineLoss` trên từng Head:
      Loss_head = BCEWithLogitsLoss(pos_weight) + box_weight * (SmoothL1 + (1 - GIoU))
    Phân công mục tiêu theo cạnh tương đương `s_px = sqrt(w_px * h_px)` trên ảnh `416×416`:
      - Head `P3 (52×52)`: Dương khi `s_px <= 88 px`, vùng đệm ignore `(88..128 px]` (không phạt nhầm người lớn).
      - Head `P4 (26×26)`: Dương khi `s_px >= 44 px`, vùng đệm ignore `[24..44 px)` (không phạt nhầm người nhỏ).
      (Vùng giao thoa `[44..88 px]` được học đồng thời trên cả 2 Head rồi hợp nhất qua NMS).
    """

    def __init__(
        self,
        img_size: float = 416.0,
        pos_weight_p3: float = 12.0,
        pos_weight_p4: float = 15.0,
        box_weight: float = 5.0,
        p3_max_px: float = 88.0,
        p3_ignore_max_px: float = 128.0,
        p4_min_px: float = 44.0,
        p4_ignore_min_px: float = 24.0,
        min_wh: float = 1e-4,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.pos_weight_p3 = pos_weight_p3
        self.pos_weight_p4 = pos_weight_p4
        self.box_weight = box_weight
        self.p3_max_px = p3_max_px
        self.p3_ignore_max_px = p3_ignore_max_px
        self.p4_min_px = p4_min_px
        self.p4_ignore_min_px = p4_ignore_min_px
        self.min_wh = min_wh

    def _single_scale_loss(
        self,
        preds: torch.Tensor,
        targets: Sequence[torch.Tensor],
        pos_min_px: float,
        pos_max_px: float,
        ign_min_px: float,
        ign_max_px: float,
        pos_weight_val: float,
    ) -> torch.Tensor:
        bs, _, grid_h, grid_w = preds.shape
        device = preds.device
        dtype = preds.dtype

        obj_target_cpu = torch.zeros((bs, grid_h, grid_w), dtype=torch.float32)
        obj_valid_cpu = torch.ones((bs, grid_h, grid_w), dtype=torch.float32)
        box_target_cpu = torch.zeros((bs, grid_h, grid_w, 4), dtype=torch.float32)
        gt_xyxy_cpu = torch.zeros((bs, grid_h, grid_w, 4), dtype=torch.float32)
        pos_mask_cpu = torch.zeros((bs, grid_h, grid_w), dtype=torch.bool)
        best_dist_sq = torch.full((bs, grid_h, grid_w), float("inf"), dtype=torch.float32)

        for b_idx, t in enumerate(targets):
            if t.numel() == 0:
                continue
            t_cpu = t.detach().to(device="cpu", dtype=torch.float32)
            for _, raw_cx, raw_cy, raw_bw, raw_bh in t_cpu.tolist():
                cx = min(max(raw_cx, 0.0), 1.0 - 1e-6)
                cy = min(max(raw_cy, 0.0), 1.0 - 1e-6)
                bw = min(max(raw_bw, self.min_wh), 1.0)
                bh = min(max(raw_bh, self.min_wh), 1.0)
                s_px = math.sqrt((bw * self.img_size) * (bh * self.img_size))

                gx_f = cx * grid_w
                gy_f = cy * grid_h
                gx = int(gx_f)
                gy = int(gy_f)

                if pos_min_px <= s_px <= pos_max_px:
                    tx = gx_f - gx
                    ty = gy_f - gy
                    dist_sq = (tx - 0.5) ** 2 + (ty - 0.5) ** 2
                    if pos_mask_cpu[b_idx, gy, gx] and dist_sq >= float(best_dist_sq[b_idx, gy, gx]):
                        continue
                    best_dist_sq[b_idx, gy, gx] = dist_sq
                    pos_mask_cpu[b_idx, gy, gx] = True
                    obj_valid_cpu[b_idx, gy, gx] = 1.0
                    obj_target_cpu[b_idx, gy, gx] = 1.0
                    box_target_cpu[b_idx, gy, gx, 0] = tx
                    box_target_cpu[b_idx, gy, gx, 1] = ty
                    box_target_cpu[b_idx, gy, gx, 2] = bw
                    box_target_cpu[b_idx, gy, gx, 3] = bh

                    gt_xyxy_cpu[b_idx, gy, gx, 0] = cx - 0.5 * bw
                    gt_xyxy_cpu[b_idx, gy, gx, 1] = cy - 0.5 * bh
                    gt_xyxy_cpu[b_idx, gy, gx, 2] = cx + 0.5 * bw
                    gt_xyxy_cpu[b_idx, gy, gx, 3] = cy + 0.5 * bh
                elif (ign_min_px <= s_px < pos_min_px) or (pos_max_px < s_px <= ign_max_px):
                    # Nếu ô chưa được gán dương bởi 1 người khác, bỏ qua không phạt âm tính giả tạo
                    if not pos_mask_cpu[b_idx, gy, gx]:
                        obj_valid_cpu[b_idx, gy, gx] = 0.0

        obj_target = obj_target_cpu.to(device=device, dtype=dtype)
        obj_valid = obj_valid_cpu.to(device=device, dtype=dtype)
        pos_w = torch.tensor(pos_weight_val, dtype=dtype, device=device)

        bce_raw = F.binary_cross_entropy_with_logits(
            preds[:, 0], obj_target, pos_weight=pos_w, reduction="none"
        )
        obj_loss = (bce_raw * obj_valid).sum() / obj_valid.sum().clamp(min=1.0)

        b_idx_cpu, gy_cpu, gx_cpu = torch.where(pos_mask_cpu)
        if b_idx_cpu.numel() > 0:
            box_sig = torch.sigmoid(preds[:, 1:5]).permute(0, 2, 3, 1)
            b_idx_dev = b_idx_cpu.to(device=device)
            gy_idx = gy_cpu.to(device=device)
            gx_idx = gx_cpu.to(device=device)

            pred_pos = box_sig[b_idx_dev, gy_idx, gx_idx]
            target_pos = box_target_cpu[b_idx_cpu, gy_cpu, gx_cpu].to(device=device, dtype=dtype)
            smooth_l1 = F.smooth_l1_loss(pred_pos, target_pos, beta=0.1, reduction="mean")

            pred_cx = (gx_idx.to(dtype) + pred_pos[:, 0]) / grid_w
            pred_cy = (gy_idx.to(dtype) + pred_pos[:, 1]) / grid_h
            pred_bw = pred_pos[:, 2].clamp(min=self.min_wh)
            pred_bh = pred_pos[:, 3].clamp(min=self.min_wh)

            pred_xyxy = torch.stack(
                [
                    pred_cx - 0.5 * pred_bw,
                    pred_cy - 0.5 * pred_bh,
                    pred_cx + 0.5 * pred_bw,
                    pred_cy + 0.5 * pred_bh,
                ],
                dim=1,
            )
            gt_xyxy = gt_xyxy_cpu[b_idx_cpu, gy_cpu, gx_cpu].to(device=device, dtype=dtype)
            giou = generalized_box_iou_paired(pred_xyxy, gt_xyxy, eps=1e-6)
            reg_loss = smooth_l1 + (1.0 - giou).mean()
        else:
            reg_loss = preds.sum() * 0.0

        return obj_loss + self.box_weight * reg_loss

    def forward(
        self,
        preds: Tuple[torch.Tensor, torch.Tensor],
        targets: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        out_p3, out_p4 = preds
        loss_p3 = self._single_scale_loss(
            out_p3,
            targets,
            pos_min_px=0.0,
            pos_max_px=self.p3_max_px,
            ign_min_px=0.0,
            ign_max_px=self.p3_ignore_max_px,
            pos_weight_val=self.pos_weight_p3,
        )
        loss_p4 = self._single_scale_loss(
            out_p4,
            targets,
            pos_min_px=self.p4_min_px,
            pos_max_px=float("inf"),
            ign_min_px=self.p4_ignore_min_px,
            ign_max_px=float("inf"),
            pos_weight_val=self.pos_weight_p4,
        )
        return 0.5 * (loss_p3 + loss_p4)
