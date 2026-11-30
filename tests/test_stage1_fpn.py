"""
tests/test_stage1_fpn.py
========================
Kiểm thử tự động cho `Stage1FPND2`, `Stage1FPNLoss`, giải mã 2-Head (`52×52 + 26×26`)
và tích hợp `--arch d2_fpn` (`S1-03`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

torch = pytest.importorskip("torch")

from src.models.stage1_baseline import decode_stage1_outputs
from src.models.stage1_fpn import Stage1FPND2, Stage1FPNLoss
from src.train_stage1 import run_stage1_training
from src.utils.edge_profiler import STAGE1_BUDGET, profile_edge_model


def test_d2_fpn_forward_shapes_and_prior_bias():
    """Kiểm tra Stage1FPND2 xuất đúng 2 Detection Heads: P3 [B,5,52,52] và P4 [B,5,26,26]."""
    model = Stage1FPND2()
    model.eval()
    x = torch.zeros((2, 3, 416, 416), dtype=torch.float32)
    with torch.no_grad():
        out_p3, out_p4 = model(x)
    assert tuple(out_p3.shape) == (2, 5, 52, 52)
    assert tuple(out_p4.shape) == (2, 5, 26, 26)
    assert 0.002 <= float(torch.sigmoid(out_p3[:, 0]).mean().item()) <= 0.05
    assert 0.002 <= float(torch.sigmoid(out_p4[:, 0]).mean().item()) <= 0.05


def test_d2_fpn_complies_with_stage1_edge_budget():
    """Đảm bảo D2-FPN nằm gọn dưới trần cứng STAGE1_BUDGET (<=2.2M params, <=4.5 GFLOPs, <=9.0 MB)."""
    model = Stage1FPND2()
    prof = profile_edge_model(
        model,
        input_shape=(1, 3, 416, 416),
        device=torch.device("cpu"),
        postprocess_fn=lambda out: decode_stage1_outputs(out, score_thr=0.25, nms_type="nms"),
        warmup=2,
        runs=4,
        budget=STAGE1_BUDGET,
    )
    assert prof["total_params"] <= STAGE1_BUDGET["max_params"]
    assert prof["size_mb"] <= STAGE1_BUDGET["max_size_mb"]
    assert prof["gflops"] <= STAGE1_BUDGET["max_gflops"]
    assert 1_100_000 <= prof["total_params"] <= 1_600_000
    assert 3.0 <= prof["gflops"] <= 4.3


def test_d2_fpn_loss_routing_and_gradient_stability():
    """Kiểm tra loss hữu hạn, có gradient cho cả 2 nhánh P3 (vật nhỏ) và P4 (vật lớn) kể cả khi logit lớn."""
    criterion = Stage1FPNLoss()
    p3 = torch.full((2, 5, 52, 52), 25.0, dtype=torch.float32, requires_grad=True)
    p4 = torch.full((2, 5, 26, 26), 25.0, dtype=torch.float32, requires_grad=True)
    # Ảnh 0 có 1 người nhỏ (20x20 px -> 0.048) và 1 người lớn (150x150 px -> 0.36)
    targets = (
        torch.tensor(
            [
                [0.0, 0.25, 0.25, 20.0 / 416.0, 20.0 / 416.0],
                [0.0, 0.70, 0.70, 150.0 / 416.0, 150.0 / 416.0],
            ],
            dtype=torch.float32,
        ),
        torch.zeros((0, 5), dtype=torch.float32),
    )
    loss = criterion((p3, p4), targets)
    assert math.isfinite(float(loss.item()))
    loss.backward()
    assert p3.grad is not None and torch.isfinite(p3.grad).all()
    assert p4.grad is not None and torch.isfinite(p4.grad).all()


def test_decode_multi_head_merges_p3_and_p4_predictions():
    """Kiểm tra decode_stage1_outputs hợp nhất đúng dự đoán từ cả P3 (52x52) và P4 (26x26)."""
    p3 = torch.full((1, 5, 52, 52), -6.0, dtype=torch.float32)
    p4 = torch.full((1, 5, 26, 26), -6.0, dtype=torch.float32)
    # Đặt 1 người nhỏ ở góc trái trên trên P3 (gy=5, gx=5) và 1 người lớn ở góc phải dưới trên P4 (gy=20, gx=20)
    p3[0, 0, 5, 5] = 4.0
    p3[0, 3:5, 5, 5] = -2.5
    p4[0, 0, 20, 20] = 4.0
    p4[0, 3:5, 20, 20] = -1.2

    decoded = decode_stage1_outputs((p3, p4), score_thr=0.25, nms_type="nms")
    assert len(decoded) == 1
    assert len(decoded[0]["boxes"]) == 2


def test_train_stage1_d2_fpn_smoke(tmp_path):
    """Chạy thử 1 epoch x 2 batches với arch='d2_fpn' + augment='pool'."""
    manifest = Path("data/stage1/manifest.json")
    if not manifest.is_file():
        pytest.skip("Chưa sinh data/stage1/manifest.json")

    ckpt_p = tmp_path / "s1_03_smoke.pt"
    sum_p = tmp_path / "s1_03_smoke.json"
    summary = run_stage1_training(
        manifest_path=manifest,
        arch="d2_fpn",
        augment="pool",
        run_id="S1-03-smoke",
        epochs=1,
        batch_size=4,
        num_workers=0,
        seed=42,
        device_pref="auto",
        checkpoint_path=ckpt_p,
        summary_path=sum_p,
        max_batches=2,
    )
    assert ckpt_p.is_file()
    assert summary["arch"] == "d2_fpn"
    # Không gắn kết quả smoke với tốc độ của máy chạy pytest.
    assert summary["edge_profile"]["latency_mean_ms"] > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
