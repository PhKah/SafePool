# Unit test (pytest):  python -m pytest tests/test_stage2_GhostNetV2.py -q
import csv
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.engine.trainer import evaluate
from src.eval_threshold_sweep import (
    detect_and_load_checkpoint,
    fit_temperature,
    parse_args as parse_sweep_args,
    predict_with_drowning_threshold,
    run_sweep_cli,
    sweep_drowning_thresholds,
)
from src.metrics import compute_classification_metrics
from src.models.stage2_GhostNetLarge import Stage2GhostNetLarge
from src.models.stage2_GhostNetMedium import Stage2GhostNetMedium
from src.models.stage2_GhostNetSmall import Stage2GhostNet
from src.models.stage2_GhostNetV2 import (
    CoordinateAttention,
    GhostBottleneck,
    GlobalAvgPool2d,
    ModelEMA,
    Stage2GhostNetV2,
    benchmark_inference,
    count_macs_per_roi,
    count_params,
    model_size_mb,
)
from src.models.stage2_baseline import Stage2Baseline
from src.train_stage2_GhostNetV2 import (
    DEFAULT_DROWNING_PRIORITY_WEIGHTS,
    FocalCrossEntropyLoss,
    _build_train_transform,
    parse_args,
    run_training,
)


def _fake_loaders():
    images = torch.rand(24, 3, 128, 128)
    labels = torch.tensor([0, 1, 2] * 8, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=8, shuffle=True)
    return {"train": loader, "valid": loader}


def _smoke_args(tmp_path, *extra):
    return parse_args([
        "--run-id", "S2-08-smoke",
        "--out-dir", str(tmp_path),
        "--epochs", "1",
        "--patience", "0",
        "--device", "cpu",
        "--benchmark-warmup", "1",
        "--benchmark-iters", "2",
        "--seed", "0",
        *extra,
    ])


def test_output_shape_and_finite():
    m = Stage2GhostNetV2().eval()
    y = m(torch.rand(4, 3, 128, 128))
    assert y.shape == (4, 3)
    assert torch.isfinite(y).all()


def test_gap_and_ca_accept_other_spatial_size():
    m = Stage2GhostNetV2().eval()
    assert m(torch.rand(2, 3, 96, 96)).shape == (2, 3)


def test_architecture_components_and_export_safety():
    m = Stage2GhostNetV2(dropout=0.25, drop_path_rate=0.10)
    assert isinstance(m.pool, GlobalAvgPool2d)
    assert isinstance(m.drop, torch.nn.Dropout)
    assert m.drop.p == pytest.approx(0.25)
    assert isinstance(m.fc, torch.nn.Linear)
    assert m.fc.out_features == 3
    assert not any(isinstance(mod, torch.nn.AdaptiveAvgPool2d) for mod in m.modules())
    assert not any(isinstance(mod, torch.nn.MultiheadAttention) for mod in m.modules())

    bottlenecks = [mod for mod in m.blocks if isinstance(mod, GhostBottleneck)]
    ca_modules = [mod for mod in m.modules() if isinstance(mod, CoordinateAttention)]
    assert len(bottlenecks) == 9
    assert len(ca_modules) == 6
    # Block 0 (24->24, s=1) dùng Identity residual; Block 1 (24->40, s=2) dùng shortcut projection
    assert isinstance(bottlenecks[0].shortcut, torch.nn.Identity)
    assert not isinstance(bottlenecks[1].shortcut, torch.nn.Identity)


def test_budget_and_exact_params_macs():
    m = Stage2GhostNetV2()
    total, trainable = count_params(m)
    assert total == trainable == 614_957
    assert total <= 1_300_000
    macs = count_macs_per_roi(m)
    assert 47.5e6 < macs < 48.6e6
    assert 2 * macs <= 0.18e9
    assert model_size_mb(m) <= 5.0


def test_same_seed_same_weights():
    torch.manual_seed(0); a = Stage2GhostNetV2()
    torch.manual_seed(0); b = Stage2GhostNetV2()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_backward_ce_and_focal_loss():
    m = Stage2GhostNetV2()
    x = torch.rand(8, 3, 128, 128)
    y = torch.randint(0, 3, (8,))
    loss_ce = torch.nn.CrossEntropyLoss()(m(x), y)
    loss_ce.backward()
    assert all(p.grad is not None for p in m.parameters())

    m.zero_grad()
    focal = FocalCrossEntropyLoss(
        weight=torch.tensor([1.3, 1.8, 1.0]),
        label_smoothing=0.02,
        gamma=1.5,
    )
    loss_focal = focal(m(x), y)
    loss_focal.backward()
    assert torch.isfinite(loss_focal)
    assert all(p.grad is not None for p in m.parameters())


def test_model_ema_updates_smoothly_and_syncs_buffers():
    torch.manual_seed(42)
    m = Stage2GhostNetV2()
    ema = ModelEMA(m, decay=0.995)
    old_w = ema.module.fc.weight.detach().clone()

    with torch.no_grad():
        m.fc.weight.add_(1.0)
        m.stem[1].running_mean.fill_(3.25)
    ema.update(m)

    new_ema_w = ema.module.fc.weight.detach()
    assert not torch.equal(new_ema_w, old_w)
    assert not torch.equal(new_ema_w, m.fc.weight.detach())
    assert torch.all((new_ema_w > old_w) & (new_ema_w < m.fc.weight.detach()))
    assert torch.allclose(ema.module.stem[1].running_mean, torch.full_like(m.stem[1].running_mean, 3.25))


def test_benchmark_runs_cpu():
    r = benchmark_inference(Stage2GhostNetV2(), torch.device("cpu"), warmup=1, iters=3)
    assert set(r) == {1, 22}
    assert r[1]["median_ms_per_batch"] > 0
    assert r[22]["roi_per_s"] > 0


def test_water_crowded_transform_has_no_vertical_flip():
    tf = _build_train_transform("water_crowded", img_size=128)
    assert tf is not None
    assert not any(t.__class__.__name__ == "RandomVerticalFlip" for t in tf.transforms)


def test_threshold_monotonic_and_temperature_calibration():
    rng = np.random.default_rng(7)
    targets = np.array([0] * 60 + [1] * 10 + [2] * 30, dtype=np.int64)
    # Logits hơi quá tự tin (nhân 3.5) và lớp 0 hơi lẫn lớp 2
    logits = np.zeros((100, 3), dtype=np.float32)
    for i, t in enumerate(targets):
        logits[i, t] = 3.0
        logits[i] += rng.normal(0.0, 1.4, size=3)
    logits_t = torch.tensor(logits)
    targets_t = torch.tensor(targets)

    probs = F.softmax(logits_t, dim=1).numpy()
    p_hi = predict_with_drowning_threshold(probs, 0.55)
    p_lo = predict_with_drowning_threshold(probs, 0.25)
    m_hi = compute_classification_metrics(targets, p_hi)
    m_lo = compute_classification_metrics(targets, p_lo)
    assert m_lo["drowning_recall"] >= m_hi["drowning_recall"]
    assert m_lo["far"] >= m_hi["far"]

    nll_before = float(F.cross_entropy(logits_t, targets_t).item())
    temp = fit_temperature(logits_t, targets_t)
    nll_after = float(F.cross_entropy(logits_t / temp, targets_t).item())
    assert temp > 0.0
    assert nll_after <= nll_before + 1e-6

    sweep = sweep_drowning_thresholds(logits_t, targets_t, temperature=temp)
    assert set(sweep["best_under_far_caps"]) == {"far_le_10", "far_le_12", "far_le_14", "far_le_15"}
    assert sweep["best_selection_score"]["selection_score"] >= sweep["argmax"]["selection_score"] - 1e-9


def test_detect_and_load_all_stage2_architectures_and_cli(tmp_path):
    models = {
        "baseline": Stage2Baseline(),
        "ghostnet_small": Stage2GhostNet(),
        "ghostnet_medium": Stage2GhostNetMedium(),
        "ghostnet_large": Stage2GhostNetLarge(),
        "ghostnet_v2": Stage2GhostNetV2(),
    }
    x = torch.rand(2, 3, 128, 128)
    ckpts = []
    for name, model in models.items():
        model.eval()
        p = tmp_path / name / "best.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), p)
        loaded, detected = detect_and_load_checkpoint(p, arch="auto")
        assert detected == name
        with torch.inference_mode():
            assert torch.allclose(model(x), loaded(x))
        ckpts.append(p)

    # Kiểm tra CLI quét thư mục và xuất JSON/CSV
    out_json = tmp_path / "sweep.json"
    out_csv = tmp_path / "sweep.csv"
    sweep_args = parse_sweep_args([
        "--checkpoints-dir", str(tmp_path),
        "--calibrate-temp",
        "--out-json", str(out_json),
        "--out-csv", str(out_csv),
    ])
    summaries = run_sweep_cli(sweep_args, loader=_fake_loaders()["valid"])
    assert len(summaries) == 5
    assert out_json.is_file()
    assert out_csv.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(parsed) == 5
    assert all("calibrated" in item and "raw" in item for item in parsed)

    # Kiểm tra chặn --split test khi chưa có --allow-test
    with pytest.raises(ValueError):
        run_sweep_cli(parse_sweep_args(["--checkpoint", str(ckpts[0]), "--split", "test"]), loader=_fake_loaders()["valid"])


def test_train_script_v2_defaults_ema_and_checkpoint_reload(tmp_path):
    assert parse_args([]).run_id == "S2-08"
    args = _smoke_args(tmp_path)
    loaders = _fake_loaders()
    result = run_training(args, loaders=loaders)
    assert result["run_id"] == "S2-08-smoke"
    assert result["augmentation"] == "water_crowded"
    assert result["class_weight_mode"] == "drowning_priority"
    assert result["class_weight"] == list(DEFAULT_DROWNING_PRIORITY_WEIGHTS)
    assert result["label_smoothing"] == pytest.approx(0.02)
    assert result["ema_decay"] == pytest.approx(0.995)
    assert "threshold_sweep_valid" in result
    assert "raw" in result["threshold_sweep_valid"]
    assert "calibrated" in result["threshold_sweep_valid"]
    assert result["params"] == 614_957
    assert result["flops_per_roi"] <= 0.18e9
    assert result["model_size_mb"] <= 5.0
    assert set(result["speed"]["cpu"]) == {"1", "22"}

    ckpt = tmp_path / "best.pt"
    assert ckpt.is_file()
    assert (tmp_path / "history.csv").is_file()
    with open(tmp_path / "history.csv", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        first = next(reader)
        assert abs(float(first["lr"]) - args.lr) < 1e-12
        assert "far_score" in first and "selection_score" in first

    reloaded = Stage2GhostNetV2(dropout=args.dropout, drop_path_rate=args.drop_path)
    reloaded.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    stats = evaluate(
        reloaded,
        loaders["valid"],
        torch.nn.CrossEntropyLoss(
            weight=torch.tensor(list(DEFAULT_DROWNING_PRIORITY_WEIGHTS)),
            label_smoothing=args.label_smoothing,
        ),
        torch.device("cpu"),
    )
    assert abs(stats["drowning_recall"] - result["valid"]["drowning_recall"]) < 1e-6
    assert abs(stats["far"] - result["valid"]["far"]) < 1e-6
    assert stats["confusion_matrix"] == result["valid"]["confusion_matrix"]


def test_train_script_focal_no_ema_and_run_log(tmp_path):
    log_dir = tmp_path / "logs"
    args = _smoke_args(
        tmp_path / "run",
        "--ema-decay", "0",
        "--focal-gamma", "1.5",
        "--run-log-dir", str(log_dir),
    )
    result = run_training(args, loaders=_fake_loaders())
    assert result["loss"] == "FocalCrossEntropyLoss"
    assert result["ema_decay"] == 0.0
    assert (log_dir / "S2-08-smoke.json").is_file()
