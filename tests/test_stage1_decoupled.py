"""Unit tests cho S1-05 (`Stage1DecoupledD3`) và script kiểm định thống kê `E1/E2`."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.audit_stage1_baseline import run_stage1_audit
from scripts.diagnose_stage1_errors import run_stage1_mechanism_diagnosis
from src.models.stage1_decoupled import Stage1DecoupledD3, build_stage1_d3
from src.models.stage1_iou_loss import Stage1IoUAwareLoss
from src.train_stage1 import build_stage1_model_and_loss, run_stage1_training
from src.utils.edge_profiler import STAGE1_BUDGET, compute_flops, count_parameters, measure_model_size_mb


def test_d3_multiscale_skip_variants_share_head_and_initialization() -> None:
    torch.manual_seed(42)
    base = build_stage1_d3("d3_multiscale").eval()
    torch.manual_seed(42)
    no_skip = build_stage1_d3("d3_multiscale_no_skip").eval()
    torch.manual_seed(42)
    gated = build_stage1_d3("d3_multiscale_gated").eval()
    assert sum(param.numel() for param in base.parameters()) == 1_407_877
    assert base.state_dict().keys() == no_skip.state_dict().keys()
    for name, value in base.state_dict().items():
        torch.testing.assert_close(no_skip.state_dict()[name], value)
        torch.testing.assert_close(gated.state_dict()[name], value)

    c3 = torch.randn(1, 128, 8, 8)
    c4 = torch.randn(1, 160, 4, 4)
    with torch.no_grad():
        original_features = base._fuse(c3, c4)
        torch.testing.assert_close(gated._fuse(c3, c4), original_features)
        no_skip_features = no_skip._fuse(c3, c4)
        torch.testing.assert_close(no_skip_features[:, :112], original_features[:, :112])
        assert torch.count_nonzero(no_skip_features[:, 112:]) == 0


def test_box_rescorer_trains_only_correction_and_preserves_boxes() -> None:
    base = build_stage1_d3("d3_multiscale").eval()
    model = build_stage1_d3("d3_box_rescore").train()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert set(missing) == trainable
    assert not unexpected
    assert model.rescorer.training and not model.stage_c4.training

    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        baseline = base(image)
    initial = model(image)
    torch.testing.assert_close(initial, baseline)

    optimizer = torch.optim.SGD(model.rescorer.parameters(), lr=0.1)
    initial[:, :1].mean().backward()
    optimizer.step()
    after = model(image)
    torch.testing.assert_close(after[:, 1:], baseline[:, 1:], atol=0, rtol=0)
    assert not torch.equal(after[:, :1], baseline[:, :1])
    for name, value in base.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)


def test_stage1_decoupled_d3_shape_priors_and_budget() -> None:
    model = Stage1DecoupledD3()
    model.eval()
    x = torch.zeros(2, 3, 416, 416)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 5, 26, 26)
    assert torch.isfinite(out).all()

    # Kiểm tra prior bias ở trạng thái khởi tạo
    obj_prob = torch.sigmoid(out[:, 0]).mean().item()
    wh_prob = torch.sigmoid(out[:, 3:5]).mean().item()
    assert 0.005 <= obj_prob <= 0.02
    assert 0.15 <= wh_prob <= 0.25

    # Kiểm tra trần ngân sách cứng STAGE1_BUDGET
    params = count_parameters(model)["total_params"]
    flops_info = compute_flops(model, input_shape=(1, 3, 416, 416))
    size_mb = measure_model_size_mb(model)
    assert params <= STAGE1_BUDGET["max_params"]
    assert flops_info["gflops"] <= STAGE1_BUDGET["max_gflops"]
    assert size_mb <= STAGE1_BUDGET["max_size_mb"]


def test_decoupled_head_replicate_padding_and_detached_box_geom() -> None:
    model = Stage1DecoupledD3()
    # Mọi lớp 3x3 ở Head phải dùng dilation=(1,1) và padding_mode='replicate'
    for head_mod in (model.c3_down, model.reg_stem[0], model.reg_stem[1], model.obj_conv1, model.obj_conv2):
        assert head_mod.conv.dilation == (1, 1)
        assert head_mod.conv.padding_mode == "replicate"

    # Đảm bảo gradient từ nhánh obj_logit không chảy ngược sang reg_out nhờ .detach()
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    out[:, 0].sum().backward()
    assert model.obj_out.weight.grad is not None and model.obj_out.weight.grad.abs().sum() > 0
    assert model.reg_out.weight.grad is None or model.reg_out.weight.grad.abs().sum() == 0

    # Khi tính đủ Stage1IoUAwareLoss, cả 2 nhánh đều có gradient hữu hạn khác 0
    model.zero_grad(set_to_none=True)
    preds = model(torch.randn(2, 3, 416, 416))
    gt = [torch.tensor([[0.0, 0.5, 0.5, 0.25, 0.25]]), torch.empty(0, 5)]
    loss = Stage1IoUAwareLoss()(preds, gt)
    loss.backward()
    assert loss.isfinite()
    assert model.reg_out.weight.grad is not None and model.reg_out.weight.grad.isfinite().all()
    assert model.reg_out.weight.grad.abs().sum() > 0
    assert model.obj_out.weight.grad is not None and model.obj_out.weight.grad.isfinite().all()


def test_build_stage1_model_supports_d3_decoupled() -> None:
    m_iou, c_iou = build_stage1_model_and_loss("d3_decoupled", "iou_aware")
    assert isinstance(m_iou, Stage1DecoupledD3)
    assert isinstance(c_iou, Stage1IoUAwareLoss)

    m_base, _ = build_stage1_model_and_loss("d3_decoupled", "baseline")
    assert isinstance(m_base, Stage1DecoupledD3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Cần MPS trên macOS")
def test_stage1_decoupled_d3_mps_forward_backward() -> None:
    model = Stage1DecoupledD3().to("mps")
    x = torch.randn(2, 3, 416, 416, device="mps")
    preds = model(x)
    loss = Stage1IoUAwareLoss()(preds, [torch.tensor([[0.0, 0.4, 0.6, 0.2, 0.3]]), torch.empty(0, 5)])
    loss.backward()
    assert loss.isfinite().item()


def test_stage1_test_audit_rejects_threshold_calibration() -> None:
    with pytest.raises(ValueError, match="score-thr cố định"):
        run_stage1_audit(split="test", roi_target=4.01)


def test_s1_05_train_audit_and_diagnose_smoke(tmp_path: Path) -> None:
    manifest = Path("data/stage1/manifest.json")
    if not manifest.is_file():
        pytest.skip("Chưa sinh data/stage1/manifest.json")
    ckpt_path = tmp_path / "s1_05_smoke.pt"
    summary = run_stage1_training(
        manifest_path=manifest,
        run_id="S1-05-smoke",
        arch="d3_decoupled",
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
    assert summary["arch"] == "d3_decoupled"
    assert summary["center_scale"] == 2.0

    audit_dir = tmp_path / "audit"
    report = run_stage1_audit(
        checkpoint_path=ckpt_path,
        manifest_path=manifest,
        out_dir=audit_dir,
        run_id="S1-05-smoke",
        device_pref="cpu",
        max_batches=1,
        roi_target=5.42,
    )
    assert report["arch"] == "d3_decoupled"
    assert report["edge_profile"]["within_budget"] is True

    diag_json = tmp_path / "diag.json"
    diag = run_stage1_mechanism_diagnosis(
        checkpoint_path=ckpt_path,
        manifest_path=manifest,
        device_pref="cpu",
        max_batches=1,
        out_json=diag_json,
    )
    assert diag["arch"] == "d3_decoupled"
    assert diag_json.is_file()
