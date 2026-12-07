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

from scripts.audit_stage1_baseline import run_stage1_audit
from src.models.stage1_baseline import decode_stage1_outputs
from src.models.stage1_fpn import Stage1FPND2, Stage1FPNIoUD3, Stage1FPNLoss
from src.models.stage1_iou_loss import Stage1FPNIoUAwareLoss
from src.train_stage1 import build_stage1_model_and_loss, run_stage1_training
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


def test_d2_fpn_iou_shapes_priors_detach_and_budget():
    """Kiểm tra Stage1FPNIoUD3 giữ P4 96ch + P3 48ch gọn, tách gradient .detach() và thỏa STAGE1_BUDGET."""
    model = Stage1FPNIoUD3()
    model.eval()
    with torch.no_grad():
        out_p3, out_p4 = model(torch.zeros((2, 3, 416, 416)))
    assert tuple(out_p3.shape) == (2, 5, 52, 52)
    assert tuple(out_p4.shape) == (2, 5, 26, 26)
    assert 0.005 <= float(torch.sigmoid(out_p3[:, 0]).mean().item()) <= 0.02
    assert 0.005 <= float(torch.sigmoid(out_p4[:, 0]).mean().item()) <= 0.02
    assert float(model.p3_reg_out.bias[2:4].mean().item()) == pytest.approx(-2.2, abs=1e-5)
    assert float(model.reg_out.bias[2:4].mean().item()) == pytest.approx(-1.2, abs=1e-5)

    # Kiểm tra tách gradient .detach() trên cả P3 lẫn P4
    model.train()
    x = torch.randn((2, 3, 128, 128))
    p3, p4 = model(x)
    (p3[:, 0].sum() + p4[:, 0].sum()).backward()
    assert model.p3_obj_out.weight.grad is not None and model.p3_obj_out.weight.grad.abs().sum() > 0
    assert model.obj_out.weight.grad is not None and model.obj_out.weight.grad.abs().sum() > 0
    assert model.p3_reg_out.weight.grad is None or model.p3_reg_out.weight.grad.abs().sum() == 0
    assert model.reg_out.weight.grad is None or model.reg_out.weight.grad.abs().sum() == 0

    prof = profile_edge_model(
        model,
        input_shape=(1, 3, 416, 416),
        device=torch.device("cpu"),
        postprocess_fn=lambda out: decode_stage1_outputs(out, score_thr=0.25, nms_type="nms", center_scale=2.0),
        warmup=2,
        runs=4,
        budget=STAGE1_BUDGET,
    )
    assert prof["total_params"] <= STAGE1_BUDGET["max_params"]
    assert prof["size_mb"] <= STAGE1_BUDGET["max_size_mb"]
    assert prof["gflops"] <= STAGE1_BUDGET["max_gflops"]
    assert prof["latency_mean_ms"] > 0


def test_fpn_iou_aware_loss_scale_routing_ignore_and_guards():
    """Kiểm tra Stage1FPNIoUAwareLoss phân tầng s_px, bỏ qua vùng đệm ignore và guard ghép cặp CLI."""
    m, crit = build_stage1_model_and_loss("d2_fpn_iou", "fpn_iou_aware")
    assert isinstance(m, Stage1FPNIoUD3)
    assert isinstance(crit, Stage1FPNIoUAwareLoss)
    assert crit.pos_weight_p3 == 12.0 and crit.pos_weight_p4 == 6.0
    assert crit.scale_logit_shifts == pytest.approx((math.log(2.0), 0.0), abs=1e-6)
    with pytest.raises(ValueError, match="fpn_iou_aware"):
        build_stage1_model_and_loss("d1", "fpn_iou_aware")

    # Kiểm tra hiệu chuẩn giải tích Bayes scale_logit_shifts không sửa tensor gốc
    p3_d = torch.full((1, 5, 4, 4), -6.0)
    p4_d = torch.full((1, 5, 2, 2), -6.0)
    p3_d[0, 0, 1, 1] = math.log(2.0)  # sau khi trừ ln(2) -> logit = 0.0 -> score = 0.50
    p4_d[0, 0, 1, 1] = 0.0            # giữ nguyên -> score = 0.50
    dec_cal = decode_stage1_outputs((p3_d, p4_d), score_thr=0.25, nms_iou_thr=0.99, scale_logit_shifts=(math.log(2.0), 0.0))
    assert float(p3_d[0, 0, 1, 1].item()) == pytest.approx(math.log(2.0), abs=1e-6)
    assert len(dec_cal[0]["scores"]) == 2
    assert float(dec_cal[0]["scores"][0]) == pytest.approx(0.50, abs=1e-5)
    assert float(dec_cal[0]["scores"][1]) == pytest.approx(0.50, abs=1e-5)

    # GT cỡ 78 px nằm trong vùng ignore (64, 96] của P3 -> gradient objectness tại ô tâm P3 bằng 0
    p3 = torch.zeros((1, 5, 52, 52), requires_grad=True)
    p4 = torch.zeros((1, 5, 26, 26), requires_grad=True)
    gt_ign = [torch.tensor([[0.0, 0.5, 0.5, 78.0 / 416.0, 78.0 / 416.0]], dtype=torch.float32)]
    loss_ign = crit((p3, p4), gt_ign)
    loss_ign.backward()
    assert math.isfinite(float(loss_ign.item()))
    assert p3.grad[0, 0, 26, 26].abs().item() == 0.0
    assert p3.grad[0, 1:5].abs().sum().item() == 0.0
    assert p4.grad[0, 1:5].abs().sum().item() > 0.0

    # Batch rỗng không sinh NaN
    assert crit((torch.zeros((1, 5, 52, 52)), torch.zeros((1, 5, 26, 26))), [torch.empty((0, 5))]).isfinite()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Cần MPS trên macOS")
def test_d2_fpn_iou_mps_forward_backward():
    model = Stage1FPNIoUD3().to("mps")
    crit = Stage1FPNIoUAwareLoss()
    x = torch.randn((2, 3, 416, 416), device="mps")
    out = model(x)
    loss = crit(out, [torch.tensor([[0.0, 0.4, 0.6, 0.05, 0.08], [0.0, 0.5, 0.5, 0.35, 0.35]]), torch.empty((0, 5))])
    loss.backward()
    assert loss.isfinite().item()


def test_train_and_audit_stage1_d2_fpn_iou_smoke(tmp_path):
    """Chạy smoke test 1 batch cho S1-09 (`d2_fpn_iou` + `fpn_iou_aware`) từ train -> audit."""
    manifest = Path("data/stage1/manifest.json")
    if not manifest.is_file():
        pytest.skip("Chưa sinh data/stage1/manifest.json")

    ckpt_p = tmp_path / "s1_09_smoke.pt"
    summary = run_stage1_training(
        manifest_path=manifest,
        arch="d2_fpn_iou",
        loss_type="fpn_iou_aware",
        augment="pool",
        run_id="S1-09-smoke",
        epochs=1,
        batch_size=2,
        num_workers=0,
        seed=42,
        device_pref="cpu",
        checkpoint_path=ckpt_p,
        summary_path=tmp_path / "s1_09_smoke.json",
        max_batches=1,
    )
    assert summary["arch"] == "d2_fpn_iou"
    assert summary["loss_type"] == "fpn_iou_aware"
    assert summary["center_scale"] == 2.0

    report = run_stage1_audit(
        checkpoint_path=ckpt_p,
        manifest_path=manifest,
        out_dir=tmp_path / "audit_s1_09",
        run_id="S1-09-smoke",
        device_pref="cpu",
        max_batches=1,
        roi_target=4.01,
    )
    assert report["arch"] == "d2_fpn_iou"
    assert report["edge_profile"]["total_params"] <= STAGE1_BUDGET["max_params"]
    assert report["edge_profile"]["gflops"] <= STAGE1_BUDGET["max_gflops"]
    assert report["edge_profile"]["size_mb"] <= STAGE1_BUDGET["max_size_mb"]
    assert report["edge_profile"]["latency_mean_ms"] > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
