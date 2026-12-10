"""Kiểm thử và đánh giá kiến trúc GhostNetSmall chính thức.

1) Unit test (pytest):  python -m pytest tests/test_stage2_GhostNetSmall.py -q
2) Nạp checkpoint và đánh giá trên valid (mặc định):
    python -m tests.test_stage2_GhostNetSmall --checkpoint runs/S2-02/best.pt
    python -m tests.test_stage2_GhostNetSmall --checkpoint runs/S2-02 --split valid --out runs/S2-02/eval_valid.json

Chỉ dùng split valid cho đến khi chốt kết luận chính thức; `--split test` cần thêm `--allow-test`.
Checkpoint được tạo bằng kiến trúc Ghost bottleneck trước đây không tương thích;
cần huấn luyện lại bằng GhostNetSmall hiện tại trước khi đánh giá.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from src.models.stage2_GhostNetSmall import (
    CLASS_NAMES,
    DEFAULT_WIDTHS,
    DROWNING_ID,
    NUM_CLASSES,
    GhostModule,
    Stage2Baseline,
    Stage2GhostNet,
    count_macs_per_roi,
    count_params,
    model_size_mb,
)


# --------------------------------------------------------------------------- #
# Unit tests (pytest)
# --------------------------------------------------------------------------- #
def test_class_order_and_constants():
    assert CLASS_NAMES == ("Drowning", "Person out of water", "Swimming")
    assert DROWNING_ID == 0 and NUM_CLASSES == 3
    assert tuple(DEFAULT_WIDTHS) == (16, 24, 40, 64, 96)
    assert Stage2Baseline is Stage2GhostNet


def test_output_shape_and_finite():
    model = Stage2Baseline().eval()
    x = torch.rand(4, 3, 128, 128)  # ảnh [0, 1]
    with torch.no_grad():
        y = model(x)
    assert y.shape == (4, NUM_CLASSES)
    assert torch.isfinite(y).all()


def test_ghost_module_channels():
    # The canonical GhostNetSmall uses even widths.
    for cout in (8, 16, 24):
        out = GhostModule(6, cout)(torch.rand(2, 6, 16, 16))
        assert out.shape == (2, cout, 16, 16)


def test_ghost_module_stride_and_layers():
    module = GhostModule(3, 16, stride=2)
    assert module.primary[0].kernel_size == (3, 3)
    assert module.primary[0].stride == (2, 2)
    assert module.cheap[0].groups == module.cheap[0].in_channels
    assert module.cheap[0].stride == (1, 1)


def test_ghost_cheap_op_is_depthwise():
    g = GhostModule(8, 16)
    conv = g.cheap[0]
    assert conv.groups == conv.in_channels and conv.kernel_size == (3, 3)


def test_feature_map_sizes_and_final_width():
    model = Stage2Baseline().eval()
    with torch.no_grad():
        f = model.features(torch.zeros(1, 3, 128, 128))
    assert f.shape[1:] == (DEFAULT_WIDTHS[-1], 4, 4)
    assert model.fc.in_features == DEFAULT_WIDTHS[-1]
    assert len(model.features) == len(DEFAULT_WIDTHS)
    assert isinstance(model.pool, nn.AdaptiveAvgPool2d)
    assert model.pool.output_size == 1


def test_backward_produces_gradients():
    model = Stage2Baseline().train()
    x = torch.rand(8, 3, 128, 128)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_cost_functions_positive():
    model = Stage2Baseline()
    total, trainable = count_params(model)
    assert total == trainable > 0
    assert count_macs_per_roi(model) > 0
    assert model_size_mb(model) > 0


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    a = Stage2Baseline().eval()
    path = tmp_path / "best.pt"
    torch.save(a.state_dict(), path)
    b = Stage2Baseline().eval()
    b.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-6)


# --------------------------------------------------------------------------- #
# Nạp checkpoint + đánh giá
# --------------------------------------------------------------------------- #
def load_checkpoint(path: str | Path, device: torch.device) -> Stage2Baseline:
    path = Path(path)
    if path.is_dir():
        path = path / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy checkpoint: {path}")
    model = Stage2Baseline().to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)  # lỗi key/shape nếu checkpoint là CNN baseline cũ
    return model.eval()


def evaluate_checkpoint(args: argparse.Namespace) -> dict:
    from src.datasets.stage2_dataset import get_stage2_dataloaders
    from src.engine.trainer import evaluate, get_device, set_seed

    set_seed(args.seed)
    device = get_device(args.device)
    model = load_checkpoint(args.checkpoint, device)
    loaders = get_stage2_dataloaders(
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        img_size=128,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    if args.split not in loaders:
        raise KeyError(f"DataLoader không có split '{args.split}' (có: {list(loaders)})")
    stats = evaluate(model, loaders[args.split], nn.CrossEntropyLoss(), device)
    total, _ = count_params(model)
    macs = count_macs_per_roi(model)
    result = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "seed": args.seed,
        "params": total,
        "flops_g_per_roi": 2 * macs / 1e9,
        "model_size_mib": model_size_mb(model),
        "loss": stats["loss"],
        "drowning_recall": stats["drowning_recall"],
        "person_out_of_water_recall": stats["recall"][1],
        "swimming_recall": stats["recall"][2],
        "macro_f1": stats["macro_f1"],
        "far": stats["far"],
        "confusion_matrix": stats["confusion_matrix"],
        "support": stats["support"],
    }
    print(
        f"[{args.split}] DR {result['drowning_recall']:.4f} | "
        f"OoW {result['person_out_of_water_recall']:.4f} | SW {result['swimming_recall']:.4f} | "
        f"macroF1 {result['macro_f1']:.4f} | FAR {result['far']:.4f}"
    )
    print(f"Params {total:,} | FLOPs/ROI {result['flops_g_per_roi']:.4f} G | "
          f"Size {result['model_size_mib']:.2f} MiB")
    return result


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nạp checkpoint Stage2Baseline và đánh giá")
    ap.add_argument("--checkpoint", required=True, help="best.pt hoặc thư mục runs/S2-0x")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--split", default="valid", choices=("valid", "test"))
    ap.add_argument("--allow-test", action="store_true", help="bắt buộc nếu --split test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--out", default=None, help="ghi kết quả ra JSON")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        ap.error("Chưa dùng test: thêm --allow-test khi đã chốt cấu hình")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    result = evaluate_checkpoint(args)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("Đã ghi", args.out)


if __name__ == "__main__":
    main()
