import csv

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.stage2_baseline import (
    GlobalAvgPool2d,
    Stage2Baseline,
    benchmark_inference,
    count_macs_per_roi,
    count_params,
    model_size_mb,
)
from src.train_stage2_baseline import parse_args, run_training


def _fake_loaders():
    """24 ROI giả, đủ 3 lớp, dùng chung cho train và valid."""
    images = torch.rand(24, 3, 128, 128)
    labels = torch.tensor([0, 1, 2] * 8, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=8, shuffle=True)
    return {"train": loader, "valid": loader}


def _smoke_args(tmp_path, *extra):
    return parse_args([
        "--run-id", "S2-01-smoke",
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
    m = Stage2Baseline().eval()
    y = m(torch.rand(4, 3, 128, 128))
    assert y.shape == (4, 3)
    assert torch.isfinite(y).all()


def test_gap_accepts_other_spatial_size():
    m = Stage2Baseline().eval()
    assert m(torch.rand(2, 3, 96, 96)).shape == (2, 3)


def test_gap_and_three_class_head():
    m = Stage2Baseline()
    assert isinstance(m.pool, GlobalAvgPool2d)
    assert not any(isinstance(mod, torch.nn.AdaptiveAvgPool2d) for mod in m.modules())
    assert isinstance(m.fc, torch.nn.Linear)
    assert m.fc.out_features == 3
    assert not any(isinstance(mod, torch.nn.MultiheadAttention) for mod in m.modules())


def test_budget_and_no_pretrained():
    m = Stage2Baseline()
    total, trainable = count_params(m)
    assert total == trainable
    assert total <= 1_300_000
    assert 2 * count_macs_per_roi(m) <= 0.18e9
    assert model_size_mb(m) <= 5.0


def test_same_seed_same_weights():
    torch.manual_seed(0); a = Stage2Baseline()
    torch.manual_seed(0); b = Stage2Baseline()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_backward_with_cross_entropy():
    m = Stage2Baseline()
    loss = torch.nn.CrossEntropyLoss()(m(torch.rand(8, 3, 128, 128)), torch.randint(0, 3, (8,)))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def test_macs_matches_hand_calculation():
    # Tính tay theo kiến trúc mặc định (conv 3x3, bỏ BN): ~58.4 M MACs; chấp nhận 55-62 M
    macs = count_macs_per_roi(Stage2Baseline())
    assert 55e6 < macs < 62e6


def test_benchmark_runs_cpu():
    r = benchmark_inference(Stage2Baseline(), torch.device("cpu"), warmup=1, iters=3)
    assert set(r) == {1, 22}
    assert r[1]["median_ms_per_batch"] > 0
    assert r[22]["roi_per_s"] > 0


def test_train_script_uses_plain_cross_entropy(tmp_path):
    """Một epoch trên tensor giả: CE không trọng số, báo đủ metric valid và ngân sách."""
    args = _smoke_args(tmp_path)
    result = run_training(args, loaders=_fake_loaders())
    assert result["loss"] == "CrossEntropyLoss"
    assert result["class_weight"] is None
    assert result["label_smoothing"] == 0.0
    assert result["augmentation"] == "none"
    valid = result["valid"]
    for key in (
        "drowning_recall",
        "person_out_of_water_recall",
        "swimming_recall",
        "macro_f1",
        "far",
    ):
        assert key in valid
    assert result["params"] <= 1_300_000
    assert result["flops_per_roi"] <= 0.18e9
    assert result["model_size_mb"] <= 5.0
    assert set(result["speed"]["cpu"]) == {"1", "22"}
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "history.csv").is_file()


def test_history_lr_is_lr_used_in_epoch(tmp_path):
    """Epoch 1 phải ghi lr đã dùng để train (args.lr), không phải lr sau scheduler.step()."""
    args = _smoke_args(tmp_path)
    run_training(args, loaders=_fake_loaders())
    with open(tmp_path / "history.csv", encoding="utf-8") as handle:
        first = next(csv.DictReader(handle))
    assert abs(float(first["lr"]) - args.lr) < 1e-12


def test_run_log_written_when_requested(tmp_path):
    """--run-log-dir ghi thêm <run-id>.json, kèm commit/dirty, phần cứng và đơn vị size."""
    log_dir = tmp_path / "logs"
    args = _smoke_args(tmp_path / "run", "--run-log-dir", str(log_dir))
    result = run_training(args, loaders=_fake_loaders())
    assert (log_dir / "S2-01-smoke.json").is_file()
    assert "git_dirty" in result
    assert "hardware" in result
    assert "torch_threads" in result["hardware"]
    assert "checkpoint_selection" in result
    assert result["model_size_mb"] == result["model_size_mib"]
    assert result["model_size_mb_decimal"] > result["model_size_mib"]


def test_run_log_not_written_by_default(tmp_path):
    """Không truyền --run-log-dir thì không tạo log ngoài out-dir (tránh ghi bậy vào Specs/)."""
    args = _smoke_args(tmp_path / "run")
    assert args.run_log_dir is None
    run_training(args, loaders=_fake_loaders())
    assert not (tmp_path / "logs").exists()