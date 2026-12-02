"""Unit tests cho S1-05 (`Stage1DecoupledD3`), S1-06 (`Stage1MultiScaleDecoupledD3MS`) và kiểm định `E1/E2`."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.audit_stage1_baseline import run_stage1_audit
from scripts.diagnose_stage1_errors import run_stage1_mechanism_diagnosis
from src.models.stage1_decoupled import Stage1DecoupledD3, Stage1MultiScaleDecoupledD3MS
from src.models.stage1_iou_loss import Stage1IoUAwareLoss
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
    for arch, cls_t in (("d3_decoupled", Stage1DecoupledD3), ("d3_multiscale", Stage1MultiScaleDecoupledD3MS)):
        m_iou, c_iou = build_stage1_model_and_loss(arch, "iou_aware")
        assert isinstance(m_iou, cls_t)
        assert isinstance(c_iou, Stage1IoUAwareLoss)
        m_base, _ = build_stage1_model_and_loss(arch, "baseline")
        assert isinstance(m_base, cls_t)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Cần MPS trên macOS")
@pytest.mark.parametrize("cls_t", [Stage1DecoupledD3, Stage1MultiScaleDecoupledD3MS])
def test_stage1_d3_variants_mps_forward_backward(cls_t) -> None:
    model = cls_t().to("mps")
    x = torch.randn(2, 3, 416, 416, device="mps")
    preds = model(x)
    loss = Stage1IoUAwareLoss()(preds, [torch.tensor([[0.0, 0.4, 0.6, 0.2, 0.3]]), torch.empty(0, 5)])
    loss.backward()
    assert loss.isfinite().item()


@pytest.mark.parametrize("arch", ["d3_decoupled", "d3_multiscale"])
def test_s1_d3_variants_train_audit_and_diagnose_smoke(tmp_path: Path, arch: str) -> None:
    manifest = Path("data/stage1/manifest.json")
    if not manifest.is_file():
        pytest.skip("Chưa sinh data/stage1/manifest.json")
    ckpt_path = tmp_path / f"{arch}_smoke.pt"
    summary = run_stage1_training(
        manifest_path=manifest,
        run_id="S1-06-smoke",
        arch=arch,
        loss_type="iou_aware",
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
    assert summary["center_scale"] == 2.0

    audit_dir = tmp_path / "audit"
    report = run_stage1_audit(
        checkpoint_path=ckpt_path,
        manifest_path=manifest,
        out_dir=audit_dir,
        run_id="S1-06-smoke",
        device_pref="cpu",
        max_batches=1,
        roi_target=4.06,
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
    assert diag_json.is_file()
