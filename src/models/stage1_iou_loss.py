"""Loss S1-04 cho D1: gán ô lân cận, objectness mềm và CIoU."""
from __future__ import annotations

from typing import Sequence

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

    def forward(self, preds: torch.Tensor, targets: Sequence[torch.Tensor]) -> torch.Tensor:
        if preds.shape != (len(targets), 5, self.grid_size, self.grid_size):
            raise ValueError("S1-04 yêu cầu tensor [B, 5, grid_size, grid_size] và B target.")
        indices, target_boxes = assign_symmetric_targets(targets, self.grid_size, self.center_scale)
        logits = preds[:, 0]
        objectness = torch.zeros_like(logits)
        regression = preds[:, 1:].sum() * 0.0
        if len(indices):
            batch, rows, cols = indices.to(device=preds.device).unbind(1)
            target_boxes = target_boxes.to(device=preds.device, dtype=preds.dtype)
            probabilities = preds.permute(0, 2, 3, 1)[batch, rows, cols, 1:].sigmoid()
            boxes = torch.cat((decode_center_offsets(probabilities[:, :2], self.center_scale),
                               probabilities[:, 2:].clamp_min(1e-4)), dim=1)
            predicted_xyxy = _cell_boxes_to_xyxy(boxes, rows, cols, self.grid_size)
            target_xyxy = _cell_boxes_to_xyxy(target_boxes, rows, cols, self.grid_size)
            iou, ciou = complete_box_iou_paired(predicted_xyxy, target_xyxy)
            objectness[batch, rows, cols] = iou.detach().clamp(0.0, 1.0).sqrt().clamp_min(self.min_soft_target)
            regression = F.smooth_l1_loss(boxes, target_boxes, beta=0.1) + (1.0 - ciou).mean()
        obj_loss = F.binary_cross_entropy_with_logits(
            logits, objectness, pos_weight=logits.new_tensor(self.pos_weight),
        )
        return obj_loss + self.box_loss_weight * regression
