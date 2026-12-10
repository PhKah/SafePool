import csv
# Unit test (pytest):  python -m pytest tests/test_stage2_GhostNetMedium.py -q
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.engine.trainer import evaluate
from src.models.stage2_GhostNetMedium import (
    GHOST_WIDTHS,
    GhostModule,
    GlobalAvgPool2d,
    Stage2GhostNetMedium,
    Stage2PlainCNN,
    benchmark_inference,
    count_macs_per_roi,
    count_params,
    model_size_mb,
)
from src.train_stage2_GhostNetMedium import parse_args, run_training


def _fake_loaders():
    """24 ROI giả, đủ 3 lớp, dùng chung cho train và valid."""
    images = torch.rand(24, 3, 128, 128)
    labels = torch.tensor([0, 1, 2] * 8, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=8, shuffle=True)
    return {"train": loader, "valid": loader}


def _smoke_args(tmp_path, *extra):
    return parse_args([
        "--run-id", "S2-03-smoke",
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
    m = Stage2GhostNetMedium().eval()
    y = m(torch.rand(4, 3, 128, 128))
    assert y.shape == (4, 3)
    assert torch.isfinite(y).all()


def test_gap_accepts_other_spatial_size():
    m = Stage2GhostNetMedium().eval()
    assert m(torch.rand(2, 3, 96, 96)).shape == (2, 3)


def test_gap_and_three_class_head():
    m = Stage2GhostNetMedium()
    assert isinstance(m.pool, GlobalAvgPool2d)
    assert not any(isinstance(mod, torch.nn.AdaptiveAvgPool2d) for mod in m.modules())
    assert isinstance(m.fc, torch.nn.Linear)
    assert m.fc.out_features == 3
    assert not any(isinstance(mod, torch.nn.MultiheadAttention) for mod in m.modules())


def test_budget_and_no_pretrained():
    m = Stage2GhostNetMedium()
    total, trainable = count_params(m)
    assert total == trainable
    assert total <= 1_300_000
    assert 2 * count_macs_per_roi(m) <= 0.18e9
    assert model_size_mb(m) <= 5.0


def test_same_seed_same_weights():
    torch.manual_seed(0); a = Stage2GhostNetMedium()
    torch.manual_seed(0); b = Stage2GhostNetMedium()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_backward_with_cross_entropy():
    m = Stage2GhostNetMedium()
    loss = torch.nn.CrossEntropyLoss()(m(torch.rand(8, 3, 128, 128)), torch.randint(0, 3, (8,)))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def test_macs_matches_hand_calculation():
    # Tính tay GhostNet-style 2.5x (conv chính 3x3 + depthwise 3x3, bỏ BN) + Linear 240x3:
    #   stage1 2.21M + stage2 11.06M + stage3 6.91M + stage4 4.61M + stage5 2.77M + fc 0.00072M ~ 28.7 M
    macs = count_macs_per_roi(Stage2GhostNetMedium())
    assert 28.0e6 < macs < 29.5e6


def test_ghost_widths_and_structure():
    assert GHOST_WIDTHS == (40, 60, 100, 160, 240)
    m = Stage2GhostNetMedium()
    assert m.widths == GHOST_WIDTHS
    ghosts = [mod for mod in m.features if isinstance(mod, GhostModule)]
    assert len(ghosts) == 5
    # tích chập chính tạo cout/2 kênh, depthwise (groups == in_channels) sinh nốt cout/2 kênh
    for g, w in zip(ghosts, GHOST_WIDTHS):
        assert g.primary[0].out_channels == w // 2
        dw = g.cheap[0]
        assert dw.groups == dw.in_channels == w // 2
        assert dw.out_channels == w // 2
    # feature map 128 -> 64 -> 32 -> 16 -> 8 -> 4
    x = torch.rand(1, 3, 128, 128)
    for g in ghosts:
        x = g(x)
    assert x.shape == (1, 240, 4, 4)
    assert m.fc.in_features == 240


def test_ghost_module_output_channels_and_concat():
    g = GhostModule(8, 20, stride=2).eval()
    y = g(torch.rand(2, 8, 16, 16))
    assert y.shape == (2, 20, 8, 8)
    # nửa đầu của đầu ra chính là đặc trưng của tích chập chính
    x = torch.rand(2, 8, 16, 16)
    assert torch.allclose(g(x)[:, :10], g.primary(x))


def test_plain_cnn_legacy_still_works():
    m = Stage2PlainCNN().eval()
    assert m(torch.rand(2, 3, 128, 128)).shape == (2, 3)


def test_benchmark_runs_cpu():
    r = benchmark_inference(Stage2GhostNetMedium(), torch.device("cpu"), warmup=1, iters=3)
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
    assert (log_dir / "S2-03-smoke.json").is_file()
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


def test_checkpoint_loads_and_evaluates(tmp_path):
    """Nạp best.pt vào mô hình mới, đánh giá lại trên valid: phải khớp results.json."""
    args = _smoke_args(tmp_path)
    loaders = _fake_loaders()
    result = run_training(args, loaders=loaders)

    ckpt = tmp_path / "best.pt"
    assert ckpt.is_file()
    model = Stage2GhostNetMedium()
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # strict: khóa và shape phải khớp kiến trúc hiện tại
    assert set(state) == set(Stage2GhostNetMedium().state_dict())

    stats = evaluate(model, loaders["valid"], torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    valid = result["valid"]
    for key in ("drowning_recall", "macro_f1", "far"):
        assert abs(stats[key] - valid[key]) < 1e-6
    assert abs(stats["loss"] - valid["loss"]) < 1e-4
    assert stats["confusion_matrix"] == valid["confusion_matrix"]

    # logits đúng định dạng và thứ tự lớp [Drowning, Person out of water, Swimming]
    model.eval()
    with torch.no_grad():
        logits = model(torch.rand(5, 3, 128, 128))
    assert logits.shape == (5, 3)
    assert result["class_names"] == ["Drowning", "Person out of water", "Swimming"]


def test_run_result_records_ghost_architecture(tmp_path):
    result = run_training(_smoke_args(tmp_path), loaders=_fake_loaders())
    assert result["architecture"] == "GhostNet-style 2.50x"
    assert result["widths"] == [40, 60, 100, 160, 240]
    assert (tmp_path / "results.json").is_file()
