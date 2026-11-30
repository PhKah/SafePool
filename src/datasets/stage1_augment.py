"""
src/datasets/stage1_augment.py
==============================
S1-02 (EXP-SLOT-1 — Stage 1): Pipeline Data Augmentation quang học & hình học chuyên biệt
cho môi trường bể bơi, xử lý đồng bộ cặp `(image [3, H, W], target_yolo [N, 5])`.

Thiết kế trực tiếp từ kết quả Error Analysis của `S1-01` (`Specs/run_logs/S1-01_khanh_d1-baseline.md`):
  1. Photometric (giữ nguyên bbox, chạy hoàn toàn trên Tensor C++ < 0.5 ms/ảnh):
     - Biến thiên Gamma & Độ sáng/Tương phản rộng -> chữa ca tối sẫm (`valid[1608]`) & cháy sáng (`valid[1614]`).
     - Cân bằng trắng kênh màu RGB & Độ bão hòa -> chữa ca lệch màu nước tím/lục (`valid[227, 1580]`) & bờ bể khô (`Class 1`).
     - Đốm chói nắng mặt nước giả lập (`RandomSunGlarePatch`) -> giảm báo giả quang học trên sóng lóa (`valid[1640, 133]`).
  2. Geometric đồng bộ bbox:
     - `RandomHorizontalFlip(p=0.5)`: cập nhật chính xác `cx = 1.0 - cx`.
     - TUYỆT ĐỐI KHÔNG dùng `RandomVerticalFlip` (ảnh gốc Roboflow đã lật dọc 50%).
     - `RandomScaleTranslate(p=0.5, scale=(0.80, 1.25), translate=0.10)`: co giãn đa tỷ lệ trên nền màu trung bình mặt nước,
       tổng hợp thêm mẫu mục tiêu nhỏ (< 32×32 px) và chống học vẹt vị trí khung hình.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _rand_uniform(
    low: float,
    high: float,
    generator: Optional[torch.Generator] = None,
) -> float:
    u = float(torch.rand((), generator=generator).item())
    return low + (high - low) * u


def _rand_prob(generator: Optional[torch.Generator] = None) -> float:
    return float(torch.rand((), generator=generator).item())


class Stage1PoolAugmentation:
    """
    Biến đổi đồng bộ `(image_chw, target_yolo)` cho tập `train` của Stage 1.
      - `image_chw`: Tensor `float32 [3, H, W]` trong `[0.0, 1.0]`.
      - `target_yolo`: Tensor `float32 [N, 5]` định dạng `[0, cx, cy, w, h]` chuẩn hóa `[0, 1]`.
    """

    def __init__(
        self,
        hflip_prob: float = 0.5,
        photometric_prob: float = 0.85,
        glare_prob: float = 0.25,
        scale_translate_prob: float = 0.5,
        scale_range: Tuple[float, float] = (0.80, 1.25),
        max_translate: float = 0.10,
        min_box_px: float = 4.0,
        min_visible_ratio: float = 0.30,
    ) -> None:
        self.hflip_prob = hflip_prob
        self.photometric_prob = photometric_prob
        self.glare_prob = glare_prob
        self.scale_translate_prob = scale_translate_prob
        self.scale_range = scale_range
        self.max_translate = max_translate
        self.min_box_px = min_box_px
        self.min_visible_ratio = min_visible_ratio

    def _apply_photometric(
        self,
        img: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        out = img

        # 1. Gamma + Brightness (mô phỏng phơi sáng tối ban đêm & nắng gắt ngoài trời)
        if _rand_prob(generator) < 0.75:
            gamma = _rand_uniform(0.65, 1.45, generator)
            brightness = _rand_uniform(0.75, 1.25, generator)
            out = (out.clamp(1e-6, 1.0) ** gamma) * brightness

        # 2. Contrast quanh trung bình toàn ảnh
        if _rand_prob(generator) < 0.70:
            contrast = _rand_uniform(0.70, 1.35, generator)
            mean_val = out.mean(dim=(1, 2), keepdim=True)
            out = (out - mean_val) * contrast + mean_val

        # 3. Độ bão hòa (Saturation) + Cân bằng trắng độc lập 3 kênh R/G/B (đổi màu nước hồ bơi)
        if _rand_prob(generator) < 0.75:
            sat = _rand_uniform(0.60, 1.40, generator)
            gray = 0.299 * out[0:1] + 0.587 * out[1:2] + 0.114 * out[2:3]
            out = out * sat + gray * (1.0 - sat)

            gains = torch.tensor(
                [
                    _rand_uniform(0.80, 1.20, generator),
                    _rand_uniform(0.80, 1.20, generator),
                    _rand_uniform(0.80, 1.20, generator),
                ],
                dtype=out.dtype,
            ).view(3, 1, 1)
            out = out * gains

        return out.clamp(0.0, 1.0)

    def _apply_sun_glare_patch(
        self,
        img: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Tạo đốm lóa nắng mềm (Gaussian specular highlight) để mạng học không báo giả trên vệt chói."""
        _, h, W = img.shape
        cx = _rand_uniform(0.10 * W, 0.90 * W, generator)
        cy = _rand_uniform(0.10 * h, 0.90 * h, generator)
        sigma_x = _rand_uniform(14.0, 48.0, generator)
        sigma_y = _rand_uniform(10.0, 36.0, generator)
        intensity = _rand_uniform(0.25, 0.55, generator)

        yy = torch.arange(h, dtype=img.dtype).view(h, 1)
        xx = torch.arange(W, dtype=img.dtype).view(1, W)
        glare = torch.exp(-0.5 * (((xx - cx) / sigma_x) ** 2 + ((yy - cy) / sigma_y) ** 2))
        return (img + intensity * glare.unsqueeze(0)).clamp(0.0, 1.0)

    def _apply_hflip(
        self,
        img: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_flipped = torch.flip(img, dims=[2])
        if targets.numel() == 0:
            return img_flipped, targets
        tgt_out = targets.clone()
        tgt_out[:, 1] = (1.0 - tgt_out[:, 1]).clamp(0.0, 1.0)
        return img_flipped, tgt_out

    def _apply_scale_translate(
        self,
        img: torch.Tensor,
        targets: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, h, w = img.shape
        scale = _rand_uniform(self.scale_range[0], self.scale_range[1], generator)
        new_h = max(32, int(round(h * scale)))
        new_w = max(32, int(round(w * scale)))

        scaled = F.interpolate(
            img.unsqueeze(0),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        # Nền đệm bằng màu trung bình của chính bức ảnh để tránh viền đen giả tạo
        bg_color = img.mean(dim=(1, 2), keepdim=True)
        canvas = bg_color.expand(3, h, w).clone()

        cx_off = (w - new_w) // 2
        cy_off = (h - new_h) // 2
        jx = int(round(_rand_uniform(-self.max_translate, self.max_translate, generator) * w))
        jy = int(round(_rand_uniform(-self.max_translate, self.max_translate, generator) * h))
        off_x = cx_off + jx
        off_y = cy_off + jy

        dst_x1 = max(0, off_x)
        dst_y1 = max(0, off_y)
        dst_x2 = min(w, off_x + new_w)
        dst_y2 = min(h, off_y + new_h)

        if dst_x2 > dst_x1 and dst_y2 > dst_y1:
            src_x1 = dst_x1 - off_x
            src_y1 = dst_y1 - off_y
            src_x2 = src_x1 + (dst_x2 - dst_x1)
            src_y2 = src_y1 + (dst_y2 - dst_y1)
            canvas[:, dst_y1:dst_y2, dst_x1:dst_x2] = scaled[:, src_y1:src_y2, src_x1:src_x2]

        if targets.numel() == 0:
            return canvas, targets

        sx = new_w / float(w)
        sy = new_h / float(h)

        cx_old = targets[:, 1] * w
        cy_old = targets[:, 2] * h
        bw_old = targets[:, 3] * w
        bh_old = targets[:, 4] * h

        x1_u = (cx_old - 0.5 * bw_old) * sx + off_x
        x2_u = (cx_old + 0.5 * bw_old) * sx + off_x
        y1_u = (cy_old - 0.5 * bh_old) * sy + off_y
        y2_u = (cy_old + 0.5 * bh_old) * sy + off_y

        orig_area = ((x2_u - x1_u).clamp(min=0.0) * (y2_u - y1_u).clamp(min=0.0)).clamp(min=1e-6)

        x1_c = x1_u.clamp(0.0, float(w))
        x2_c = x2_u.clamp(0.0, float(w))
        y1_c = y1_u.clamp(0.0, float(h))
        y2_c = y2_u.clamp(0.0, float(h))

        w_c = x2_c - x1_c
        h_c = y2_c - y1_c
        vis_ratio = (w_c.clamp(min=0.0) * h_c.clamp(min=0.0)) / orig_area

        valid_mask = (
            (w_c >= self.min_box_px)
            & (h_c >= self.min_box_px)
            & (vis_ratio >= self.min_visible_ratio)
        )
        if not valid_mask.any():
            return canvas, torch.empty((0, 5), dtype=targets.dtype)

        kept_cls = targets[valid_mask, 0]
        cx_new = (0.5 * (x1_c[valid_mask] + x2_c[valid_mask]) / w).clamp(0.0, 1.0)
        cy_new = (0.5 * (y1_c[valid_mask] + y2_c[valid_mask]) / h).clamp(0.0, 1.0)
        bw_new = (w_c[valid_mask] / w).clamp(1e-4, 1.0)
        bh_new = (h_c[valid_mask] / h).clamp(1e-4, 1.0)

        new_targets = torch.stack([kept_cls, cx_new, cy_new, bw_new, bh_new], dim=1)
        return canvas, new_targets

    def __call__(
        self,
        img: torch.Tensor,
        targets: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_img = img.clone()
        out_tgt = targets.clone()

        if _rand_prob(generator) < self.hflip_prob:
            out_img, out_tgt = self._apply_hflip(out_img, out_tgt)

        if _rand_prob(generator) < self.scale_translate_prob:
            out_img, out_tgt = self._apply_scale_translate(out_img, out_tgt, generator=generator)

        if _rand_prob(generator) < self.photometric_prob:
            out_img = self._apply_photometric(out_img, generator=generator)

        if _rand_prob(generator) < self.glare_prob:
            out_img = self._apply_sun_glare_patch(out_img, generator=generator)

        return out_img, out_tgt


class AugmentedStage1Dataset(Dataset):
    """Dataset bọc quanh `Stage1Dataset` để biến đổi đồng bộ cả ảnh và `target_yolo` ở pha `train`."""

    def __init__(self, base_dataset: Dataset, augmenter: Stage1PoolAugmentation) -> None:
        self.base_dataset = base_dataset
        self.augmenter = augmenter

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        img, target = self.base_dataset[index]
        return self.augmenter(img, target)
