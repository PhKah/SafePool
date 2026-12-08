"""Loss S1-04 cho D1: gán ô lân cận, objectness mềm và CIoU."""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from src.models.stage1_baseline import decode_center_offsets


def complete_box_iou_paired(
    boxes1_xyxy: torch.Tensor, boxes2_xyxy: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trả về (IoU, CIoU) cho từng cặp box xyxy."""
    lo1, hi1 = boxes1_xyxy[:, :2], boxes1_xyxy[:, 2:]
    lo2, hi2 = boxes2_xyxy[:, :2], boxes2_xyxy[:, 2:]
    wh1 = (hi1 - lo1).clamp_min(0)
    wh2 = (hi2 - lo2).clamp_min(0)
    intersection = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp_min(0).prod(dim=1)
    union = wh1.prod(dim=1) + wh2.prod(dim=1) - intersection
    iou = intersection / union.clamp_min(eps)

    center_distance_sq = (((lo1 + hi1) - (lo2 + hi2)) * 0.5).square().sum(dim=1)
    enclosure_sq = (torch.maximum(hi1, hi2) - torch.minimum(lo1, lo2)).square().sum(dim=1)
    atan1 = torch.atan(wh1[:, 0] / wh1[:, 1].clamp_min(eps))
    atan2 = torch.atan(wh2[:, 0] / wh2[:, 1].clamp_min(eps))
    ratio_penalty = (4.0 / torch.pi**2) * (atan1 - atan2).square()
    alpha = (ratio_penalty / (1.0 - iou + ratio_penalty).clamp_min(eps)).detach()
    ciou = iou - center_distance_sq / enclosure_sq.clamp_min(eps) - alpha * ratio_penalty
    return iou, ciou


def assign_symmetric_targets(
    targets: Sequence[torch.Tensor], grid_size: int, center_scale: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gán target trên CPU; ô chính thắng ô phụ, sau đó ưu tiên tâm gần ô nhất."""
    positions, boxes = [], []
    offset_min = -(center_scale - 1.0) / 2.0
    offset_max = 1.0 - offset_min
    for batch_index, labels in enumerate(targets):
        assignments = {}
        for _, cx, cy, w, h in labels.detach().to(device="cpu", dtype=torch.float32).tolist():
            x = min(max(cx, 0.0), 1.0 - 1e-6) * grid_size
            y = min(max(cy, 0.0), 1.0 - 1e-6) * grid_size
            gx, gy = int(x), int(y)
            cells = [(gx, gy, 0)]
            cells.append((gx + (-1 if x - gx < 0.5 else 1), gy, 1))
            cells.append((gx, gy + (-1 if y - gy < 0.5 else 1), 1))
            for col, row, priority in cells:
                dx, dy = x - col, y - row
                if not (0 <= col < grid_size and 0 <= row < grid_size):
                    continue
                if priority and not (offset_min < dx < offset_max and offset_min < dy < offset_max):
                    continue
                rank = (priority, (dx - 0.5)**2 + (dy - 0.5)**2)
                key = (row, col)
                if key not in assignments or rank < assignments[key][0]:
                    assignments[key] = (rank, (dx, dy, min(max(w, 1e-4), 1.0), min(max(h, 1e-4), 1.0)))
        for (row, col), (_, target) in assignments.items():
            positions.append((batch_index, row, col))
            boxes.append(target)
    return (torch.tensor(positions, dtype=torch.long, device="cpu").reshape(-1, 3),
            torch.tensor(boxes, dtype=torch.float32, device="cpu").reshape(-1, 4))


def _cell_boxes_to_xyxy(boxes: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, size: int) -> torch.Tensor:
    centers = (boxes[:, :2] + torch.stack((cols, rows), dim=1)) / size
    half_size = boxes[:, 2:] * 0.5
    return torch.cat((centers - half_size, centers + half_size), dim=1)


class Stage1IoUAwareLoss(nn.Module):
    _expected_channels: int = 5

    def __init__(
        self, grid_size: int = 26, pos_weight: float = 6.0, box_loss_weight: float = 5.0,
        min_soft_target: float = 0.20, center_scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.pos_weight = pos_weight
        self.box_loss_weight = box_loss_weight
        self.min_soft_target = min_soft_target
        self.center_scale = center_scale

    def _forward_components(
        self, preds: torch.Tensor, targets: Sequence[torch.Tensor], grid_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        gs = self.grid_size if grid_size is None else grid_size
        if preds.shape != (len(targets), self._expected_channels, gs, gs):
            raise ValueError(f"Yêu cầu tensor [B, {self._expected_channels}, {gs}, {gs}] và B target.")
        indices, target_boxes = assign_symmetric_targets(targets, gs, self.center_scale)
        regression = preds[:, 1:5].sum() * 0.0
        iou: torch.Tensor | None = None
        pos_idx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if len(indices):
            batch, rows, cols = indices.to(device=preds.device).unbind(1)
            target_boxes = target_boxes.to(device=preds.device, dtype=preds.dtype)
            probabilities = preds[:, 1:5].permute(0, 2, 3, 1)[batch, rows, cols].sigmoid()
            boxes = torch.cat((decode_center_offsets(probabilities[:, :2], self.center_scale),
                               probabilities[:, 2:].clamp_min(1e-4)), dim=1)
            predicted_xyxy = _cell_boxes_to_xyxy(boxes, rows, cols, gs)
            target_xyxy = _cell_boxes_to_xyxy(target_boxes, rows, cols, gs)
            iou, ciou = complete_box_iou_paired(predicted_xyxy, target_xyxy)
            regression = F.smooth_l1_loss(boxes, target_boxes, beta=0.1) + (1.0 - ciou).mean()
            pos_idx = (batch, rows, cols)
        return preds[:, 0], regression, iou, pos_idx

    def forward(self, preds: torch.Tensor, targets: Sequence[torch.Tensor]) -> torch.Tensor:
        logits, regression, iou, pos_idx = self._forward_components(preds, targets)
        objectness = torch.zeros_like(logits)
        if pos_idx is not None and iou is not None:
            batch, rows, cols = pos_idx
            objectness[batch, rows, cols] = iou.detach().clamp(0.0, 1.0).sqrt().clamp_min(self.min_soft_target)
        obj_loss = F.binary_cross_entropy_with_logits(
            logits, objectness, pos_weight=logits.new_tensor(self.pos_weight),
        )
        return obj_loss + self.box_loss_weight * regression


class Stage1DedicatedIoULoss(Stage1IoUAwareLoss):
    """
    S1-07 (PA 1): Tách nhãn `obj_logit` học nhị phân sạch `P(person)` (0/1 với `pos_weight=6.0`),
    còn kênh `iou_logit` (`preds[:, 5]`) CHỈ huấn luyện trên tập ô dương với target `iou.detach()`
    không `pos_weight` để học chính xác `E[IoU | person]` thay vì bị 670 ô nền kéo lệch.
    """

    _expected_channels: int = 6

    def __init__(
        self, grid_size: int = 26, pos_weight: float = 6.0, box_loss_weight: float = 5.0,
        iou_loss_weight: float = 2.0, center_scale: float = 2.0,
    ) -> None:
        super().__init__(
            grid_size=grid_size,
            pos_weight=pos_weight,
            box_loss_weight=box_loss_weight,
            min_soft_target=1.0,
            center_scale=center_scale,
        )
        self.iou_loss_weight = iou_loss_weight

    def forward(self, preds: torch.Tensor, targets: Sequence[torch.Tensor]) -> torch.Tensor:
        logits, regression, iou, pos_idx = self._forward_components(preds, targets)
        objectness = torch.zeros_like(logits)
        iou_logits = preds[:, 5]
        if pos_idx is not None and iou is not None:
            batch, rows, cols = pos_idx
            objectness[batch, rows, cols] = 1.0
            iou_loss = F.binary_cross_entropy_with_logits(
                iou_logits[batch, rows, cols], iou.detach().clamp(0.0, 1.0),
            )
        else:
            iou_loss = iou_logits.sum() * 0.0
        obj_loss = F.binary_cross_entropy_with_logits(
            logits, objectness, pos_weight=logits.new_tensor(self.pos_weight),
        )
        return obj_loss + self.box_loss_weight * regression + self.iou_loss_weight * iou_loss


class Stage1FPNIoUAwareLoss(Stage1IoUAwareLoss):
    """
    S1-09 (PA 3): Hàm loss IoU-Aware đa tỷ lệ cho 2-Head FPN (`P3 52×52` + `P4 26×26`):
      - Kế thừa `assign_symmetric_targets` (3-cell, `center_scale=2.0`), `sqrt(IoU)` soft target và `CIoU`.
      - Phân tách theo cạnh tương đương `s_px = sqrt(w_px * h_px)` kèm vùng đệm ignore & cân bằng `pos_weight`:
        - `P3 (52×52)`: dương `s_px <= 64`, ignore `(64, 96]`, `pos_weight_p3 = 12.0`.
        - `P4 (26×26)`: dương `s_px >= 32`, ignore `[20, 32)`, `pos_weight_p4 = 6.0`.
    """

    def __init__(
        self,
        img_size: float = 416.0,
        pos_weight_p3: float = 12.0,
        pos_weight_p4: float = 6.0,
        box_loss_weight: float = 5.0,
        min_soft_target: float = 0.20,
        center_scale: float = 2.0,
        p3_max_px: float = 64.0,
        p3_ignore_max_px: float = 96.0,
        p4_min_px: float = 32.0,
        p4_ignore_min_px: float = 20.0,
    ) -> None:
        super().__init__(
            grid_size=26,
            pos_weight=pos_weight_p4,
            box_loss_weight=box_loss_weight,
            min_soft_target=min_soft_target,
            center_scale=center_scale,
        )
        self.img_size = img_size
        self.pos_weight_p3 = pos_weight_p3
        self.pos_weight_p4 = pos_weight_p4
        self.p3_max_px = p3_max_px
        self.p3_ignore_max_px = p3_ignore_max_px
        self.p4_min_px = p4_min_px
        self.p4_ignore_min_px = p4_ignore_min_px

    @property
    def scale_logit_shifts(self) -> tuple[float, float]:
        """Hiệu chuẩn giải tích Bayes bù chênh lệch pos_weight giữa P3 và P4: Δz = ln(w_p3 / w_p4)."""
        return (math.log(self.pos_weight_p3 / self.pos_weight_p4), 0.0)

    def _split_scale_targets(
        self,
        targets: Sequence[torch.Tensor],
        pos_min_px: float,
        pos_max_px: float,
        ign_min_px: float,
        ign_max_px: float,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        pos_list, ign_list = [], []
        for t in targets:
            if t.numel() == 0:
                empty = t.new_zeros((0, 5))
                pos_list.append(empty)
                ign_list.append(empty)
                continue
            s_px = torch.sqrt((t[:, 3] * self.img_size).clamp_min(1e-4) * (t[:, 4] * self.img_size).clamp_min(1e-4))
            pos_mask = (s_px >= pos_min_px) & (s_px <= pos_max_px)
            ign_mask = ((s_px >= ign_min_px) & (s_px < pos_min_px)) | ((s_px > pos_max_px) & (s_px <= ign_max_px))
            pos_list.append(t[pos_mask])
            ign_list.append(t[ign_mask])
        return pos_list, ign_list

    def _single_head_loss(
        self,
        preds: torch.Tensor,
        targets: Sequence[torch.Tensor],
        grid_size: int,
        pos_min_px: float,
        pos_max_px: float,
        ign_min_px: float,
        ign_max_px: float,
        pos_weight_val: float,
    ) -> torch.Tensor:
        pos_targets, ign_targets = self._split_scale_targets(
            targets, pos_min_px, pos_max_px, ign_min_px, ign_max_px,
        )
        logits, regression, iou, pos_idx = self._forward_components(preds, pos_targets, grid_size=grid_size)
        objectness = torch.zeros_like(logits)
        obj_valid = torch.ones_like(logits)

        ign_indices, _ = assign_symmetric_targets(ign_targets, grid_size, self.center_scale)
        if len(ign_indices):
            ib, ir, ic = ign_indices.to(device=logits.device).unbind(1)
            obj_valid[ib, ir, ic] = 0.0

        if pos_idx is not None and iou is not None:
            batch, rows, cols = pos_idx
            obj_valid[batch, rows, cols] = 1.0
            objectness[batch, rows, cols] = iou.detach().clamp(0.0, 1.0).sqrt().clamp_min(self.min_soft_target)

        bce_raw = F.binary_cross_entropy_with_logits(
            logits, objectness, pos_weight=logits.new_tensor(pos_weight_val), reduction="none",
        )
        obj_loss = (bce_raw * obj_valid).sum() / obj_valid.sum().clamp_min(1.0)
        return obj_loss + self.box_loss_weight * regression

    def forward(self, preds: Tuple[torch.Tensor, torch.Tensor], targets: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(preds, (tuple, list)) or len(preds) != 2:
            raise ValueError("Stage1FPNIoUAwareLoss yêu cầu tuple (out_p3 [B,5,52,52], out_p4 [B,5,26,26]).")
        out_p3, out_p4 = preds
        loss_p3 = self._single_head_loss(
            out_p3,
            targets,
            grid_size=out_p3.shape[-1],
            pos_min_px=0.0,
            pos_max_px=self.p3_max_px,
            ign_min_px=0.0,
            ign_max_px=self.p3_ignore_max_px,
            pos_weight_val=self.pos_weight_p3,
        )
        loss_p4 = self._single_head_loss(
            out_p4,
            targets,
            grid_size=out_p4.shape[-1],
            pos_min_px=self.p4_min_px,
            pos_max_px=float("inf"),
            ign_min_px=self.p4_ignore_min_px,
            ign_max_px=float("inf"),
            pos_weight_val=self.pos_weight_p4,
        )
        return 0.5 * (loss_p3 + loss_p4)
