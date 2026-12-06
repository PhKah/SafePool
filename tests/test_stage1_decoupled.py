"""Unit tests cho S1-05 (`Stage1DecoupledD3`), S1-06 (`Stage1MultiScaleDecoupledD3MS`) và kiểm định `E1/E2`."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.audit_stage1_baseline import run_stage1_audit
from scripts.diagnose_stage1_errors import run_stage1_mechanism_diagnosis
from src.models.stage1_baseline import _decode_single_grid
from src.models.stage1_decoupled import (
    ScaleGatedDualScaleConvBNSiLUReplicate,
    Stage1DecoupledD3,
    Stage1MultiScaleDecoupledD3MS,
    Stage1MultiScaleDecoupledD3MSIoU,
    Stage1ScaleGatedDecoupledD3MS,
)
from src.models.stage1_iou_loss import Stage1DedicatedIoULoss, Stage1IoUAwareLoss
from src.train_stage1 import build_stage1_model_and_loss, run_stage1_training
from src.utils.edge_profiler import STAGE1_BUDGET, compute_flops, count_parameters, measure_model_size_mb


def test_stage1_decoupled_d3_shape_priors_and_budget() -> None:
    model = Stage1DecoupledD3()
    model.eval()
    x = torch.zeros(2, 3, 416, 416)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 5, 26, 26)
    assert torch.isfinite(out).all()

    obj_prob = torch.sigmoid(out[:, 0]).mean().item()
    wh_prob = torch.sigmoid(out[:, 3:5]).mean().item()
    assert 0.005 <= obj_prob <= 0.02
    assert 0.15 <= wh_prob <= 0.25

    params = count_parameters(model)["total_params"]
    flops_info = compute_flops(model, input_shape=(1, 3, 416, 416))
    size_mb = measure_model_size_mb(model)
    assert params <= STAGE1_BUDGET["max_params"]
    assert flops_info["gflops"] <= STAGE1_BUDGET["max_gflops"]
    assert size_mb <= STAGE1_BUDGET["max_size_mb"]


def test_stage1_multiscale_d3ms_zero_extra_params_flops_and_dilations() -> None:
    d3 = Stage1DecoupledD3()
    d3_ms = Stage1MultiScaleDecoupledD3MS()

    # S1-06 phải có đúng +0 Params và +0 FLOPs so với S1-05
    assert count_parameters(d3_ms)["total_params"] == count_parameters(d3)["total_params"]
    f_d3 = compute_flops(d3, input_shape=(1, 3, 416, 416))
    f_ms = compute_flops(d3_ms, input_shape=(1, 3, 416, 416))
    assert f_ms["flops"] == pytest.approx(f_d3["flops"])

    # Kiểm tra d=1 + d=2 ở tầng 1 và d=1 + d=3 ở tầng 2, tất cả đều replicate
    for blk, expected_wide in (
        (d3_ms.reg_stem[0], 2),
        (d3_ms.reg_stem[1], 3),
        (d3_ms.obj_conv1, 2),
        (d3_ms.obj_conv2, 3),
    ):
        assert blk.conv_local.dilation == (1, 1)
        assert blk.conv_local.padding_mode == "replicate"
        assert blk.conv_wide.dilation == (expected_wide, expected_wide)
        assert blk.conv_wide.padding_mode == "replicate"

    # Kiểm tra tách gradient .detach() vẫn bảo toàn trên D3-MS
    x = torch.randn(2, 3, 128, 128)
    out = d3_ms(x)
    out[:, 0].sum().backward()
    assert d3_ms.obj_out.weight.grad is not None and d3_ms.obj_out.weight.grad.abs().sum() > 0
    assert d3_ms.reg_out.weight.grad is None or d3_ms.reg_out.weight.grad.abs().sum() == 0


def test_decoupled_head_replicate_padding_and_detached_box_geom() -> None:
    model = Stage1DecoupledD3()
    for head_mod in (model.c3_down, model.reg_stem[0], model.reg_stem[1], model.obj_conv1, model.obj_conv2):
        assert head_mod.conv.dilation == (1, 1)
        assert head_mod.conv.padding_mode == "replicate"

    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    out[:, 0].sum().backward()
    assert model.obj_out.weight.grad is not None and model.obj_out.weight.grad.abs().sum() > 0
    assert model.reg_out.weight.grad is None or model.reg_out.weight.grad.abs().sum() == 0

    model.zero_grad(set_to_none=True)
    preds = model(torch.randn(2, 3, 416, 416))
    gt = [torch.tensor([[0.0, 0.5, 0.5, 0.25, 0.25]]), torch.empty(0, 5)]
    loss = Stage1IoUAwareLoss()(preds, gt)
    loss.backward()
    assert loss.isfinite()
    assert model.reg_out.weight.grad is not None and model.reg_out.weight.grad.isfinite().all()
    assert model.reg_out.weight.grad.abs().sum() > 0
    assert model.obj_out.weight.grad is not None and model.obj_out.weight.grad.isfinite().all()


def test_build_stage1_model_supports_d3_variants() -> None:
    for arch, cls_t in (
        ("d3_decoupled", Stage1DecoupledD3),
        ("d3_multiscale", Stage1MultiScaleDecoupledD3MS),
        ("d3_scale_gated", Stage1ScaleGatedDecoupledD3MS),
    ):
        m_iou, c_iou = build_stage1_model_and_loss(arch, "iou_aware")
        assert isinstance(m_iou, cls_t)
        assert isinstance(c_iou, Stage1IoUAwareLoss)
        m_base, _ = build_stage1_model_and_loss(arch, "baseline")
        assert isinstance(m_base, cls_t)

    m_br, c_br = build_stage1_model_and_loss("d3_multiscale_iou", "iou_branch")
    assert isinstance(m_br, Stage1MultiScaleDecoupledD3MSIoU)
    assert isinstance(c_br, Stage1DedicatedIoULoss)
    with pytest.raises(ValueError, match="iou_branch"):
        build_stage1_model_and_loss("d3_multiscale_iou", "iou_aware")
    with pytest.raises(ValueError, match="d3_multiscale_iou"):
        build_stage1_model_and_loss("d3_multiscale", "iou_branch")
    with pytest.raises(ValueError, match="d3_multiscale_iou"):
        build_stage1_model_and_loss("d3_scale_gated", "iou_branch")


def test_stage1_d3ms_iou_shape_decode_and_dedicated_iou_loss() -> None:
    base = Stage1MultiScaleDecoupledD3MS()
    model = Stage1MultiScaleDecoupledD3MSIoU()
    model.eval()

    # Đúng +97 params so với D3-MS và nằm trọn trong STAGE1_BUDGET
    assert count_parameters(model)["total_params"] == count_parameters(base)["total_params"] + 97
    flops_info = compute_flops(model, input_shape=(1, 3, 416, 416))
    assert flops_info["gflops"] <= STAGE1_BUDGET["max_gflops"]
    assert measure_model_size_mb(model) <= STAGE1_BUDGET["max_size_mb"]

    with torch.no_grad():
        out = model(torch.zeros(2, 3, 416, 416))
    assert out.shape == (2, 6, 26, 26) and torch.isfinite(out).all()
    assert 0.005 <= torch.sigmoid(out[:, 0]).mean().item() <= 0.02
    assert torch.sigmoid(out[:, 5]).mean().item() == pytest.approx(0.50, abs=1e-2)

    # Giải mã 6 kênh nhân P(person) * E[IoU | person]
    raw6 = torch.zeros(1, 6, 4, 4)
    raw6[0, 0, 1, 2] = torch.logit(torch.tensor(0.8))
    raw6[0, 5, 1, 2] = torch.logit(torch.tensor(0.75))
    _, scores = _decode_single_grid(raw6, center_scale=2.0)
    assert scores[0, 6].item() == pytest.approx(0.60, abs=1e-5)

    # Kênh IoU CHỈ nhận gradient ở các ô dương, các ô nền có gradient bằng 0 tuyệt đối
    preds = torch.zeros(1, 6, 4, 4, requires_grad=True)
    gt = torch.tensor([[0.0, 0.375, 0.375, 0.25, 0.25]])
    crit = Stage1DedicatedIoULoss(grid_size=4)
    loss = crit(preds, [gt])
    loss.backward()
    assert loss.isfinite() and preds.grad.isfinite().all()
    iou_grad = preds.grad[0, 5]
    assert iou_grad[1, 1].abs().item() > 0
    neg_mask = torch.ones((4, 4), dtype=torch.bool)
    neg_mask[1, 1] = False
    assert iou_grad[neg_mask].abs().sum().item() == 0.0

    # Batch rỗng không sinh NaN
    assert crit(torch.zeros(1, 6, 4, 4), [torch.empty(0, 5)]).isfinite()


def test_stage1_scale_gated_d3ms_params_gates_grads_and_budget() -> None:
    base = Stage1MultiScaleDecoupledD3MS()
    model = Stage1ScaleGatedDecoupledD3MS()
    model.eval()

    # Đúng +9,608 params so với D3-MS (`4 * 2,402`) và nằm trọn trong STAGE1_BUDGET
    assert count_parameters(model)["total_params"] == count_parameters(base)["total_params"] + 9608
    flops_info = compute_flops(model, input_shape=(1, 3, 416, 416))
    assert flops_info["gflops"] <= STAGE1_BUDGET["max_gflops"]
    assert measure_model_size_mb(model) <= STAGE1_BUDGET["max_size_mb"]

    for blk, expected_wide in (
        (model.reg_stem[0], 2),
        (model.reg_stem[1], 3),
        (model.obj_conv1, 2),
        (model.obj_conv2, 3),
    ):
        assert isinstance(blk, ScaleGatedDualScaleConvBNSiLUReplicate)
        assert blk.conv_local.dilation == (1, 1)
        assert blk.conv_wide.dilation == (expected_wide, expected_wide)

    # Cổng khởi tạo tại ~1.0 và luôn bảo toàn g_local + g_wide == 2.0
    feat = torch.randn(2, 96, 26, 26)
    gates = model.reg_stem[0].compute_scale_gate(feat)
    assert gates.shape == (2, 2, 26, 26)
    assert torch.allclose(gates.sum(dim=1), torch.full((2, 26, 26), 2.0), atol=1e-5)
    assert gates.mean().item() == pytest.approx(1.0, abs=0.05)

    # Kiểm tra đầu ra 5 kênh & tách gradient obj/reg + dòng gradient qua cổng
    with torch.no_grad():
        out_zero = model(torch.zeros(2, 3, 416, 416))
    assert out_zero.shape == (2, 5, 26, 26) and torch.isfinite(out_zero).all()
    assert 0.005 <= torch.sigmoid(out_zero[:, 0]).mean().item() <= 0.02

    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    out[:, 0].sum().backward()
    assert model.obj_out.weight.grad is not None and model.obj_out.weight.grad.abs().sum() > 0
    assert model.reg_out.weight.grad is None or model.reg_out.weight.grad.abs().sum() == 0

    model.zero_grad(set_to_none=True)
    loss = Stage1IoUAwareLoss()(model(torch.randn(2, 3, 416, 416)), [torch.tensor([[0.0, 0.5, 0.5, 0.25, 0.25]]), torch.empty(0, 5)])
    loss.backward()
    assert loss.isfinite()
    for blk in (model.reg_stem[0], model.reg_stem[1], model.obj_conv1, model.obj_conv2):
        assert blk.scale_gate[-1].weight.grad is not None and blk.scale_gate[-1].weight.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Cần MPS trên macOS")
@pytest.mark.parametrize(
    ("cls_t", "crit_t"),
    [
        (Stage1DecoupledD3, Stage1IoUAwareLoss),
        (Stage1MultiScaleDecoupledD3MS, Stage1IoUAwareLoss),
        (Stage1ScaleGatedDecoupledD3MS, Stage1IoUAwareLoss),
        (Stage1MultiScaleDecoupledD3MSIoU, Stage1DedicatedIoULoss),
    ],
)
def test_stage1_d3_variants_mps_forward_backward(cls_t, crit_t) -> None:
    model = cls_t().to("mps")
    x = torch.randn(2, 3, 416, 416, device="mps")
    preds = model(x)
    loss = crit_t()(preds, [torch.tensor([[0.0, 0.4, 0.6, 0.2, 0.3]]), torch.empty(0, 5)])
    loss.backward()
    assert loss.isfinite().item()


@pytest.mark.parametrize(
    ("arch", "loss_type"),
    [
        ("d3_decoupled", "iou_aware"),
        ("d3_multiscale", "iou_aware"),
        ("d3_scale_gated", "iou_aware"),
        ("d3_multiscale_iou", "iou_branch"),
    ],
)
def test_s1_d3_variants_train_audit_and_diagnose_smoke(tmp_path: Path, arch: str, loss_type: str) -> None:
    manifest = Path("data/stage1/manifest.json")
    if not manifest.is_file():
        pytest.skip("Chưa sinh data/stage1/manifest.json")
    ckpt_path = tmp_path / f"{arch}_smoke.pt"
    summary = run_stage1_training(
        manifest_path=manifest,
        run_id="S1-08-smoke",
        arch=arch,
        loss_type=loss_type,
        augment="pool",
        epochs=1,
        batch_size=2,
        num_workers=0,
        device_pref="cpu",
        checkpoint_path=ckpt_path,
        summary_path=tmp_path / "summary.json",
        max_batches=1,
    )
    assert summary["arch"] == arch
    assert summary["loss_type"] == loss_type
    assert summary["center_scale"] == 2.0

    audit_dir = tmp_path / "audit"
    report = run_stage1_audit(
        checkpoint_path=ckpt_path,
        manifest_path=manifest,
        out_dir=audit_dir,
        run_id="S1-08-smoke",
        device_pref="cpu",
        max_batches=1,
        roi_target=4.01,
    )
    assert report["arch"] == arch
    assert report["edge_profile"]["within_budget"] is True

    diag_json = tmp_path / "diag.json"
    diag = run_stage1_mechanism_diagnosis(
        checkpoint_path=ckpt_path,
        manifest_path=manifest,
        device_pref="cpu",
        max_batches=1,
        out_json=diag_json,
    )
    assert diag["arch"] == arch
    assert "XLarge_ge160_recall" in diag
    if arch == "d3_multiscale_iou":
        assert diag["E1_pred_iou_branch_pearson_r"] is not None
    if arch == "d3_scale_gated":
        assert diag["scale_gate_wide_mean_by_bucket"] is not None
    assert diag_json.is_file()
