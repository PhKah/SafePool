"""WP-3.1 / S2-01: huấn luyện Stage2Baseline trên clean Group Split (train -> valid).

Chạy từ thư mục gốc repo:
  python -m src.train_stage2_baseline --run-id S2-01 --epochs 60 --batch-size 64 --lr 1e-3 --seed 42 \
      --run-log-dir Specs/run_logs

Đầu ra (mặc định runs/S2-01/, không commit): history.csv, best.pt, results.json.
Nếu truyền --run-log-dir (vd Specs/run_logs) thì ghi thêm <run-id>.json tại đó (Run Log nộp kèm PR).
Loss: nn.CrossEntropyLoss() chuẩn — không class weight, không label smoothing.
Vòng lặp dùng train_one_epoch / evaluate của WP-2.1 và DataLoader của WP-1.3.
Checkpoint tốt nhất chọn theo drowning_recall + macro_f1 trên valid (không dùng accuracy).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
from torch import nn

from torchvision import transforms

from src.datasets.stage2_dataset import class_weights_to_tensor, get_stage2_dataloaders
from src.engine.trainer import evaluate, get_device, set_seed, train_one_epoch
from src.models.stage2_baseline import (
    CLASS_NAMES,
    Stage2Baseline,
    benchmark_inference,
    count_macs_per_roi,
    count_params,
    model_size_mb,
)


def selection_score(metrics: dict) -> float:
    """Ưu tiên Drowning Recall và Macro F1 trên valid (roadmap: không dùng accuracy)."""
    return float(metrics["drowning_recall"]) + float(metrics["macro_f1"])


def _git_state() -> dict:
    """Commit hiện tại và cờ dirty (True nếu working tree có thay đổi chưa commit)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"commit": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _hardware_info(device: torch.device) -> dict:
    """Thông tin máy đo, cần để diễn giải số tốc độ suy luận (N=1, N=22)."""
    info = {
        "cpu": platform.processor() or platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def _class_counts(loader) -> dict:
    dataset = getattr(loader, "dataset", None)
    if dataset is not None and hasattr(dataset, "get_class_counts"):
        return {str(k): int(v) for k, v in dataset.get_class_counts().items()}
    return {}


def _speed_for_json(speed: dict) -> dict:
    return {str(batch): stats for batch, stats in speed.items()}


def _build_model(args: argparse.Namespace) -> nn.Module:
    """Build the selected model; keep optional model imports out of baseline startup."""
    if args.model == "upgraded":
        try:
            from src.models.stage2_upgraded import Stage2ResCoordNet
        except ImportError as exc:
            raise ImportError(
                "--model upgraded requires src.models.stage2_upgraded, which is not "
                "available in this checkout."
            ) from exc
        dropout = 0.25 if args.dropout is None else args.dropout
        return Stage2ResCoordNet(dropout=dropout)
    dropout = 0.0 if args.dropout is None else args.dropout
    return Stage2Baseline(dropout=dropout)


def _build_train_transform(augment: str, img_size: int = 128):
    if augment == "none":
        return None
    if augment == "water":
        # Raw data already has vertical flips, so only use horizontal flipping.
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ])
    raise ValueError(f"Invalid augmentation mode: {augment}")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="WP-3.1 / S2-01 Stage2Baseline trên clean Group Split")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--run-id", default="S2-01")
    ap.add_argument("--model", default="baseline", choices=("baseline", "upgraded"))
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--augment", default="none", choices=("none", "water"))
    ap.add_argument("--class-weight", default="none", choices=("none", "smoothed"))
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--run-log-dir",
        default=None,
        help="Nếu đặt (vd Specs/run_logs), ghi thêm <run-id>.json tại đây",
    )
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12, help="Early stop trên valid; 0 = tắt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--benchmark-warmup", type=int, default=20)
    ap.add_argument("--benchmark-iters", type=int, default=100)
    return ap.parse_args(argv)


def run_training(args: argparse.Namespace, loaders: dict | None = None) -> dict:
    set_seed(args.seed)
    device = get_device(args.device)
    out = Path(args.out_dir or f"runs/{args.run_id}")
    out.mkdir(parents=True, exist_ok=True)

    if loaders is None:
        loaders = get_stage2_dataloaders(
            processed_dir=args.processed_dir,
            batch_size=args.batch_size,
            img_size=128,
            num_workers=args.num_workers,
            seed=args.seed,
            train_transform=_build_train_transform(args.augment, img_size=128),
        )
    train_dl, valid_dl = loaders["train"], loaders["valid"]

    model = _build_model(args).to(device)
    weight_tensor = None
    weight_meta = None
    if args.class_weight == "smoothed":
        counts = getattr(train_dl.dataset, "get_class_counts", lambda: {})()
        if counts:
            weight_tensor = class_weights_to_tensor(counts, device=device)
            weight_meta = [round(float(x), 4) for x in weight_tensor.detach().cpu().tolist()]
    criterion = nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score, best_epoch = -1.0, 0
    stale = 0
    rows: list[dict] = []
    t_start = time.time()
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        lr_used = optimizer.param_groups[0]["lr"]  # lr của epoch này, đọc trước scheduler.step()
        train_stats = train_one_epoch(model, train_dl, criterion, optimizer, device)
        scheduler.step()
        valid_stats = evaluate(model, valid_dl, criterion, device)
        score = selection_score(valid_stats)
        row = {
            "epoch": epoch,
            "lr": lr_used,
            "train_loss": train_stats["loss"],
            "valid_loss": valid_stats["loss"],
            "drowning_recall": valid_stats["drowning_recall"],
            "person_out_of_water_recall": valid_stats["recall"][1],
            "swimming_recall": valid_stats["recall"][2],
            "macro_f1": valid_stats["macro_f1"],
            "far": valid_stats["far"],
            "selection_score": score,
        }
        rows.append(row)
        print(
            f"ep {epoch:03d} train {row['train_loss']:.4f} valid {row['valid_loss']:.4f} "
            f"DR {row['drowning_recall']:.4f} OoW {row['person_out_of_water_recall']:.4f} "
            f"SW {row['swimming_recall']:.4f} macroF1 {row['macro_f1']:.4f} FAR {row['far']:.4f}"
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                stopped_early = True
                print(f"Early stop tại epoch {epoch} (patience={args.patience}, best={best_epoch})")
                break

    with open(out / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    valid_stats = evaluate(model, valid_dl, criterion, device)
    total, trainable = count_params(model)
    macs = count_macs_per_roi(model)
    speed = {
        str(device): _speed_for_json(
            benchmark_inference(
                model, device, warmup=args.benchmark_warmup, iters=args.benchmark_iters,
            )
        )
    }
    if device.type != "cpu":
        cpu_model = _build_model(args)
        cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
        speed["cpu"] = _speed_for_json(
            benchmark_inference(
                cpu_model, torch.device("cpu"), warmup=args.benchmark_warmup, iters=args.benchmark_iters,
            )
        )

    git = _git_state()
    size_mib = model_size_mb(model)  # MiB (1024*1024 byte)
    result = {
        "run_id": args.run_id,
        "model": type(model).__name__,
        "commit": git["commit"],
        "git_dirty": git["dirty"],
        "seed": args.seed,
        "device": str(device),
        "hardware": _hardware_info(device),
        "torch": torch.__version__,
        "data": "clean Group Split",
        "processed_dir": args.processed_dir,
        "input_size": [128, 128],
        "augmentation": args.augment,
        "loss": "CrossEntropyLoss",
        "class_weight": weight_meta,
        "label_smoothing": args.label_smoothing,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "checkpoint_selection": (
            "max(drowning_recall + macro_f1) trên valid; "
            "số báo cáo cũng tính trên valid (chưa dùng test)"
        ),
        "args": vars(args),
        "class_counts": {
            "train": _class_counts(train_dl),
            "valid": _class_counts(valid_dl),
        },
        "epochs_ran": len(rows),
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "train_time_s": time.time() - t_start,
        "class_names": list(CLASS_NAMES),
        "valid": {
            "loss": valid_stats["loss"],
            "drowning_recall": valid_stats["drowning_recall"],
            "person_out_of_water_recall": valid_stats["recall"][1],
            "swimming_recall": valid_stats["recall"][2],
            "precision": valid_stats["precision"],
            "recall": valid_stats["recall"],
            "f1": valid_stats["f1"],
            "macro_precision": valid_stats["macro_precision"],
            "macro_recall": valid_stats["macro_recall"],
            "macro_f1": valid_stats["macro_f1"],
            "far": valid_stats["far"],
            "per_class": valid_stats["per_class"],
            "confusion_matrix": valid_stats["confusion_matrix"],
            "support": valid_stats["support"],
        },
        "params": total,
        "trainable_params": trainable,
        "macs_per_roi": macs,
        "flops_per_roi": 2 * macs,
        "flops_g_per_roi": 2 * macs / 1e9,
        "model_size_mb": size_mib,  # giữ khóa cũ; giá trị là MiB
        "model_size_mib": size_mib,
        "model_size_mb_decimal": size_mib * 1024 * 1024 / 1e6,
        "speed": speed,
        "checkpoint": str(out / "best.pt"),
    }
    payload = json.dumps(result, indent=2)
    (out / "results.json").write_text(payload, encoding="utf-8")
    if args.run_log_dir:
        log_dir = Path(args.run_log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{args.run_id}.json").write_text(payload, encoding="utf-8")
        print("Đã ghi Run Log", log_dir / f"{args.run_id}.json")
    print(
        f"best ep {best_epoch} | DR {result['valid']['drowning_recall']:.4f} | "
        f"OoW {result['valid']['person_out_of_water_recall']:.4f} | "
        f"SW {result['valid']['swimming_recall']:.4f} | "
        f"macroF1 {result['valid']['macro_f1']:.4f} | FAR {result['valid']['far']:.4f}"
    )
    print(
        f"Params {total:,} | FLOPs/ROI {result['flops_g_per_roi']:.4f} G | "
        f"Size {size_mib:.2f} MiB ({result['model_size_mb_decimal']:.2f} MB)"
    )
    print("Đã ghi", out / "results.json")
    return result


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
