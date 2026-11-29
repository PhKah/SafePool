"""
tests/test_stage1_augment.py
============================
Kiểm thử tự động cho `Stage1PoolAugmentation` & `AugmentedStage1Dataset` (`S1-02` — Issue #23):
  1. Lật ngang (`hflip`) đồng bộ chính xác cả pixel ảnh lẫn tọa độ `cx -> 1 - cx` và tuyệt đối KHÔNG lật dọc (`cy` bất biến).
  2. Co giãn & dịch chuyển (`scale_translate`) biến đổi đúng vị trí thực của vật thể trên ảnh, kẹp chặt trong `[0, 1]`,
     và loại bỏ các hộp bị đẩy trôi ra ngoài khung hình.
  3. Biến đổi quang học + đốm chói nắng luôn giữ ảnh hữu hạn trong `[0.0, 1.0]` và không làm thay đổi tọa độ hộp.
  4. Tích hợp với `run_stage1_training(augment="pool")` chạy mượt mà không lỗi.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

torch = pytest.importorskip("torch")

from src.datasets.stage1_augment import AugmentedStage1Dataset, Stage1PoolAugmentation
from src.train_stage1 import run_stage1_training


def test_hflip_synchronizes_image_and_bbox_without_vertical_flip():
    """Kiểm tra lật ngang đảo đúng cột ảnh & cx = 1 - cx, còn cy giữ nguyên 100% (cấm VerticalFlip)."""
    aug = Stage1PoolAugmentation(
        hflip_prob=1.0,
        photometric_prob=0.0,
        glare_prob=0.0,
        scale_translate_prob=0.0,
    )
    img = torch.zeros((3, 416, 416), dtype=torch.float32)
    # Vẽ 1 khối sáng trắng tại góc trái-trên: x in [40, 120], y in [60, 140]
    img[:, 60:140, 40:120] = 1.0
    cx = 80.0 / 416.0
    cy = 100.0 / 416.0
    bw = 80.0 / 416.0
    bh = 80.0 / 416.0
    tgt = torch.tensor([[0.0, cx, cy, bw, bh]], dtype=torch.float32)

    out_img, out_tgt = aug(img, tgt, generator=torch.Generator().manual_seed(7))
    assert out_tgt.shape == (1, 5)
    assert abs(float(out_tgt[0, 1].item()) - (1.0 - cx)) < 1e-6
    assert abs(float(out_tgt[0, 2].item()) - cy) < 1e-6, "cy không được phép thay đổi (cấm VerticalFlip!)"
    assert abs(float(out_tgt[0, 3].item()) - bw) < 1e-6
    assert abs(float(out_tgt[0, 4].item()) - bh) < 1e-6

    # Kiểm tra khối pixel trắng đã chuyển đúng sang x in [416-120, 416-40] = [296, 376], y vẫn in [60, 140]
    assert float(out_img[:, 60:140, 296:376].mean().item()) > 0.99
    assert float(out_img[:, 60:140, 40:120].mean().item()) == 0.0


def test_scale_translate_keeps_bbox_aligned_with_visual_patch():
    """Đặt 1 ô đỏ trên nền đen, chạy 25 phép co giãn/dịch ngẫu nhiên và kiểm tra bbox luôn khớp vùng màu đỏ."""
    aug = Stage1PoolAugmentation(
        hflip_prob=0.5,
        photometric_prob=0.0,
        glare_prob=0.0,
        scale_translate_prob=1.0,
        scale_range=(0.80, 1.25),
        max_translate=0.10,
    )
    img = torch.zeros((3, 416, 416), dtype=torch.float32)
    img[0, 156:260, 166:250] = 1.0  # Khối đỏ ở gần giữa ảnh
    tgt = torch.tensor(
        [[0.0, 208.0 / 416.0, 208.0 / 416.0, 84.0 / 416.0, 104.0 / 416.0]],
        dtype=torch.float32,
    )

    gen = torch.Generator().manual_seed(42)
    for _ in range(25):
        out_img, out_tgt = aug(img, tgt, generator=gen)
        assert out_img.shape == (3, 416, 416)
        assert float(out_img.min().item()) >= 0.0 and float(out_img.max().item()) <= 1.0
        assert len(out_tgt) == 1
        assert (out_tgt[:, 1:5] >= 0.0).all() and (out_tgt[:, 1:5] <= 1.0).all()

        # Tâm bbox sau biến đổi phải nằm chính giữa vùng màu đỏ thực tế trên ảnh sau biến đổi
        red_mask = out_img[0] > 0.5
        ys, xs = torch.where(red_mask)
        emp_cx = float(xs.float().mean().item()) / 416.0
        emp_cy = float(ys.float().mean().item()) / 416.0
        assert abs(float(out_tgt[0, 1].item()) - emp_cx) < 0.015
        assert abs(float(out_tgt[0, 2].item()) - emp_cy) < 0.015


def test_photometric_and_glare_preserve_bounds_and_empty_targets():
    """Biến đổi màu + đốm chói giữ giá trị trong [0, 1] và xử lý an toàn ảnh không có người [0, 5]."""
    aug = Stage1PoolAugmentation(
        hflip_prob=0.5,
        photometric_prob=1.0,
        glare_prob=1.0,
        scale_translate_prob=1.0,
    )
    img = torch.full((3, 416, 416), 0.45, dtype=torch.float32)
    empty_tgt = torch.empty((0, 5), dtype=torch.float32)
    out_img, out_tgt = aug(img, empty_tgt, generator=torch.Generator().manual_seed(99))
    assert out_img.shape == (3, 416, 416)
    assert torch.isfinite(out_img).all()
    assert float(out_img.min().item()) >= 0.0 and float(out_img.max().item()) <= 1.0
    assert out_tgt.shape == (0, 5)


def test_train_stage1_with_pool_augmentation_smoke(tmp_path):
    """Kiểm tra chạy thực tế run_stage1_training với augment='pool'."""
    manifest = Path("data/stage1/manifest.json")
    if not manifest.is_file():
        pytest.skip("Chưa sinh data/stage1/manifest.json")

    ckpt_p = tmp_path / "s1_02_smoke.pt"
    sum_p = tmp_path / "s1_02_smoke.json"
    summary = run_stage1_training(
        manifest_path=manifest,
        epochs=1,
        batch_size=4,
        augment="pool",
        run_id="S1-02-smoke",
        num_workers=0,
        seed=42,
        device_pref="auto",
        checkpoint_path=ckpt_p,
        summary_path=sum_p,
        max_batches=2,
    )
    assert ckpt_p.is_file()
    assert summary["run_id"] == "S1-02-smoke"
    assert summary["augment"] == "pool"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
