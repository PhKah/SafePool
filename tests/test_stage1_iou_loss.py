"""Kiểm thử S1-04 và tương thích decode với checkpoint baseline."""
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.audit_stage1_baseline import measure_at_roi_target, run_stage1_audit
from src.models.stage1_baseline import _decode_single_grid
from src.models.stage1_iou_loss import (
    Stage1IoUAwareLoss,
    assign_symmetric_targets,
    complete_box_iou_paired,
)
from src.train_stage1 import build_stage1_model_and_loss, run_stage1_training
from src.utils import edge_profiler
from src.utils.edge_profiler import compute_stage1_slicing_metrics


def test_ciou_penalizes_off_center_box_inside_gt():
    pred = torch.tensor([[0.1, 0.1, 0.6, 0.6]], requires_grad=True)
    gt = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    iou, ciou = complete_box_iou_paired(pred, gt)
    assert iou.item() == pytest.approx(0.25)
    assert ciou.item() < iou.item()
    (1 - ciou).backward()
    assert pred.grad.isfinite().all()
    _, identical = complete_box_iou_paired(gt, gt)
    assert identical.item() == 1.0
    assert complete_box_iou_paired(torch.zeros_like(gt), gt)[1].isfinite().all()


def test_symmetric_targets_and_primary_conflict():
    gt = torch.tensor([[0, 2.25 / 4, 1.25 / 4, 0.2, 0.3]])
    positions, offsets = assign_symmetric_targets([gt], 4)
    assert positions.tolist() == [[0, 1, 2], [0, 1, 1], [0, 0, 2]]
    torch.testing.assert_close(offsets[:, :2], torch.tensor([[0.25, 0.25], [1.25, 0.25], [0.25, 1.25]]))
    other = torch.tensor([[0, 1.25 / 4, 1.25 / 4, 0.1, 0.15]])
    for labels in (torch.cat((gt, other)), torch.cat((other, gt))):
        positions, offsets = assign_symmetric_targets([labels], 4)
        i = positions.tolist().index([0, 1, 1])
        assert offsets[i, 2].item() == pytest.approx(0.1)

    edge = torch.tensor([[0, 0.01, 0.01, 0.05, 0.05]])
    assert assign_symmetric_targets([edge], 4)[0].tolist() == [[0, 0, 0]]
    midpoint = torch.tensor([[0, 1.5 / 4, 1.5 / 4, 0.05, 0.05]])
    assert assign_symmetric_targets([midpoint], 4)[0].tolist() == [[0, 1, 1]]


def test_decode_scale_and_old_default():
    raw = torch.zeros(1, 5, 4, 4)
    raw[0, 1, 2, 2] = torch.logit(torch.tensor(0.75))
    old_boxes, old_scores = _decode_single_grid(raw)
    explicit_boxes, explicit_scores = _decode_single_grid(raw, center_scale=1.0)
    assert torch.equal(old_boxes, explicit_boxes)
    assert torch.equal(old_scores, explicit_scores)
    new_boxes, _ = _decode_single_grid(raw, center_scale=2.0)
    center_x = new_boxes[0, 10, [0, 2]].mean()
    assert center_x.item() == pytest.approx((2 + 1.0) / 4)


def test_soft_iou_target_is_detached_and_loss_finite():
    preds = torch.zeros(1, 5, 4, 4, requires_grad=True)
    gt = torch.tensor([[0, 0.375, 0.375, 0.25, 0.25]])
    Stage1IoUAwareLoss(grid_size=4, box_loss_weight=0)(preds, [gt]).backward()
    assert preds.grad[:, 1:].count_nonzero() == 0
    assert preds.grad[0, 0, 1, 1] < 0
    preds.grad = None
    loss = Stage1IoUAwareLoss(grid_size=4)(preds, [gt])
    loss.backward()
    assert loss.isfinite() and preds.grad.isfinite().all()
    assert preds.grad[:, 1:].count_nonzero() > 0
    assert Stage1IoUAwareLoss(grid_size=4)(preds, [torch.empty(0, 5)]).isfinite()


def test_match_conflict_is_not_poor_localization():
    preds = [{"boxes": np.array([[0.0, 0.0, 0.5, 0.5]]), "scores": np.array([0.8])}]
    targets = [{"boxes": np.array([[0.0, 0.0, 0.5, 0.5], [0.05, 0.05, 0.55, 0.55]])}]
    metrics = compute_stage1_slicing_metrics(preds, targets, raw_classes_per_image=[[2, 0]])
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 0, 1)
    assert metrics["fn_taxonomy"]["poor_loc_025_050"] == 0
    assert metrics["fn_taxonomy_by_behavior_class"][0]["match_conflict_at_iou_thr"] == 1
    assert measure_at_roi_target(preds, targets, [[2, 0]], 1.0)["person_recall"] == 0.5
    assert measure_at_roi_target(preds, targets, [[2, 0]], 0.0)["num_pred_at_thr"] == 0


def test_only_d1_supports_iou_aware():
    with pytest.raises(ValueError, match="D1"):
        build_stage1_model_and_loss("d2_fpn", "iou_aware")


@pytest.mark.parametrize(("latency", "expected"), [(18.0, True), (18.01, False)])
def test_latency_budget_still_enforced(monkeypatch, latency, expected):
    monkeypatch.setattr(edge_profiler, "benchmark_latency_fps", lambda *args, **kwargs: {
        "latency_mean_ms": latency, "latency_p50_ms": latency,
        "latency_p95_ms": latency, "fps": 1000 / latency,
    })
    model = torch.nn.Conv2d(3, 1, 1)
    profile = edge_profiler.profile_edge_model(model, input_shape=(1, 3, 4, 4))
    assert profile["within_budget"] is expected


def test_s1_04_train_and_audit_smoke(tmp_path):
    manifest = Path("data/stage1/manifest.json")
    if not manifest.is_file():
        pytest.skip("Chưa sinh data/stage1/manifest.json")
    checkpoint = tmp_path / "s1-04.pt"
    summary = run_stage1_training(
        manifest_path=manifest, run_id="S1-04", arch="d1", loss_type="iou_aware",
        augment="pool", epochs=1, batch_size=2, num_workers=0, device_pref="cpu",
        checkpoint_path=checkpoint, summary_path=tmp_path / "summary.json", max_batches=1,
        loss_check_interval=32, skip_val_loss=True,
    )
    assert summary["edge_profile"]["latency_input"] == "valid_images"
    assert summary["center_scale"] == 2.0
    assert summary["history"][0]["val_loss"] is None
    assert summary["history"][0]["train_images_per_sec"] > 0
    assert summary["valid_nms"]["loss"] is None
    params = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert params["config"]["loss_type"] == "iou_aware"
    out = tmp_path / "audit"
    report = run_stage1_audit(
        checkpoint, manifest_path=manifest, out_dir=out, run_id="S1-04",
        device_pref="cpu", max_batches=1, roi_target=5.42,
    )
    assert report["center_scale"] == 2.0
    assert report["limited_run"] is True
    assert "matched_roi_budget" in report
    assert (out / "s1_04_audit_report.json").is_file()
