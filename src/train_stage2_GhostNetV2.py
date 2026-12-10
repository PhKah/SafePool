"""WP-3.1 / S2-08: huấn luyện Stage2GhostNetV2 (GhostBottleneck + Residual + CA + Dropout/EMA) trên clean Group Split.

Chạy từ thư mục gốc repo:
    python -m src.train_stage2_GhostNetV2 --run-id S2-08 --run-log-dir Specs/run_logs

Cải tiến tích hợp so với GhostNet 5 tầng nông:
- Kiến trúc `Stage2GhostNetV2`: 9 GhostBottleneck (Residual + stride 1) + CoordinateAttention + Dropout(0.25) + DropPath(0.10).
- `ModelEMA(decay=0.995)` cập nhật mỗi optimizer step để giảm khoảng cách valid -> test.
- Augmentation `water_crowded` (mô phỏng nhiễu nước + RandomAffine + RandomErasing che khuất, không lật dọc).
- Loss mặc định ưu tiên cứu hộ: `drowning_priority` (`[1.3, 1.8, 1.0]`) + `label_smoothing=0.02` (tùy chọn Focal Loss).
- Tự động quét ngưỡng `P(Drowning) >= tau` (raw & temperature-calibrated) trên `valid` sau khi huấn luyện.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import transforms

from src.datasets.stage2_dataset import class_weights_to_tensor, get_stage2_dataloaders
from src.engine.trainer import evaluate, get_device, move_to_device, set_seed, train_one_epoch
from src.eval_threshold_sweep import (
    FAR_IDEAL,
    FAR_MAX,
    FAR_TARGET,
    SELECT_W,
    collect_logits,
    compute_selection_score,
    fit_temperature,
    sweep_drowning_thresholds,
)
from src.models.stage2_GhostNetV2 import (
    CLASS_NAMES,
    ModelEMA,
    Stage2GhostNetV2,
    benchmark_inference,
    count_macs_per_roi,
    count_params,
    model_size_mb,
)

DEFAULT_DROWNING_PRIORITY_WEIGHTS = (1.3, 1.8, 1.0)


class FocalCrossEntropyLoss(nn.Module):
    """CrossEntropyLoss kết hợp hệ số Focal (1 - p_t)^gamma để tập trung vào ca khó Drowning <-> Swimming."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        gamma: float = 1.5,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"focal gamma phải >= 0, nhận: {gamma}")
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = float(label_smoothing)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        if self.gamma == 0.0:
            return ce.mean()
        probs = F.softmax(logits.detach(), dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def selection_score(metrics: dict) -> float:
    """Ưu tiên Drowning Recall, kiểm soát FAR và Macro F1 trên valid."""
    return compute_selection_score(metrics, input_unit="ratio")["selection_score"]


def _build_train_transform(augment: str, img_size: int = 128):
    if augment == "none":
        return None
    if augment == "water":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ])
    if augment == "water_crowded":
        # Tập gốc đã có lật dọc, tuyệt đối không bật thêm RandomVerticalFlip.
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.85, 1.15)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    raise ValueError(f"Chế độ augmentation không hợp lệ: {augment!r}")


def _resolve_class_weights(
    mode: str,
    train_loader,
    device: torch.device,
    override_values: Optional[Sequence[float]] = None,
) -> tuple[Optional[torch.Tensor], Optional[list[float]]]:
    if override_values is not None:
        if len(override_values) != 3:
            raise ValueError("--class-weight-values phải gồm đúng 3 số cho [Drowning, OoW, Swimming].")
        vals = [round(float(v), 4) for v in override_values]
        return torch.tensor(vals, dtype=torch.float32, device=device), vals
    if mode == "none":
        return None, None
    if mode == "smoothed":
        counts = getattr(train_loader.dataset, "get_class_counts", lambda: {})()
        if not counts:
            return None, None
        wt = class_weights_to_tensor(counts, device=device)
        return wt, [round(float(x), 4) for x in wt.detach().cpu().tolist()]
    if mode == "drowning_priority":
        vals = [round(float(v), 4) for v in DEFAULT_DROWNING_PRIORITY_WEIGHTS]
        return torch.tensor(vals, dtype=torch.float32, device=device), vals
    raise ValueError(f"Chế độ class-weight không hợp lệ: {mode!r}")


def _build_criterion(
    weight_tensor: Optional[torch.Tensor],
    label_smoothing: float,
    focal_gamma: float,
) -> nn.Module:
    if focal_gamma <= 0.0:
        return nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    return FocalCrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=label_smoothing,
        gamma=focal_gamma,
    )


def _train_one_epoch_with_ema(
    model: nn.Module,
    ema: ModelEMA,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: Optional[float] = 1.0,
) -> dict:
    model.train()
    loss_sum, n_samples = 0.0, 0
    for step, (inputs, targets) in enumerate(loader):
        inputs = move_to_device(inputs, device)
        targets = move_to_device(targets, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Loss không hữu hạn ({loss_value}) tại step {step}")
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        ema.update(model)
        bs = inputs.size(0)
        loss_sum += loss_value * bs
        n_samples += bs
    if n_samples == 0:
        raise ValueError("DataLoader rỗng — không có batch nào để train")
    return {"loss": loss_sum / n_samples, "num_samples": n_samples}


def _git_state() -> dict:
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


def _compact_sweep_summary(sweep_result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "temperature": sweep_result["temperature"],
        "argmax": sweep_result["argmax"],
        "best_selection_score": sweep_result["best_selection_score"],
        "best_under_far_caps": sweep_result["best_under_far_caps"],
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="WP-3.1 / S2-08 Stage2GhostNetV2 trên clean Group Split")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--run-id", default="S2-08")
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
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--drop-path", type=float, default=0.10)
    ap.add_argument("--ema-decay", type=float, default=0.995, help="0 = tắt ModelEMA")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--augment", default="water_crowded", choices=("none", "water", "water_crowded"))
    ap.add_argument(
        "--class-weight",
        default="drowning_priority",
        choices=("none", "smoothed", "drowning_priority"),
    )
    ap.add_argument("--class-weight-values", type=float, nargs=3, default=None)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--focal-gamma", type=float, default=0.0, help=">0 dùng FocalCrossEntropyLoss")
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

    model = Stage2GhostNetV2(
        dropout=args.dropout,
        drop_path_rate=args.drop_path,
    ).to(device)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    weight_tensor, weight_meta = _resolve_class_weights(
        args.class_weight,
        train_dl,
        device,
        override_values=args.class_weight_values,
    )
    criterion = _build_criterion(weight_tensor, args.label_smoothing, args.focal_gamma).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score, best_epoch = float("-inf"), 0
    stale = 0
    rows: list[dict] = []
    t_start = time.time()
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        lr_used = optimizer.param_groups[0]["lr"]
        if ema is not None:
            train_stats = _train_one_epoch_with_ema(
                model, ema, train_dl, criterion, optimizer, device, grad_clip=args.grad_clip
            )
            eval_model = ema.module
        else:
            train_stats = train_one_epoch(
                model, train_dl, criterion, optimizer, device, grad_clip=args.grad_clip
            )
            eval_model = model
        scheduler.step()

        valid_stats = evaluate(eval_model, valid_dl, criterion, device)
        score_info = compute_selection_score(valid_stats, input_unit="ratio")
        score = score_info["selection_score"]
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
            "far_score": score_info["far_score"],
            "selection_score": score,
        }
        rows.append(row)
        print(
            f"ep {epoch:03d} train {row['train_loss']:.4f} valid {row['valid_loss']:.4f} "
            f"DR {row['drowning_recall']:.4f} OoW {row['person_out_of_water_recall']:.4f} "
            f"SW {row['swimming_recall']:.4f} macroF1 {row['macro_f1']:.4f} "
            f"FAR {row['far']:.4f} farScore {row['far_score']:.4f} score {row['selection_score']:.4f}"
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save(eval_model.state_dict(), out / "best.pt")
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

    best_model = Stage2GhostNetV2(
        dropout=args.dropout,
        drop_path_rate=args.drop_path,
    ).to(device)
    best_model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    valid_stats = evaluate(best_model, valid_dl, criterion, device)
    best_score_info = compute_selection_score(valid_stats, input_unit="ratio")

    valid_logits, valid_targets = collect_logits(best_model, valid_dl, device)
    raw_sweep = sweep_drowning_thresholds(valid_logits, valid_targets, temperature=1.0)
    cal_temp = fit_temperature(valid_logits, valid_targets)
    cal_sweep = sweep_drowning_thresholds(valid_logits, valid_targets, temperature=cal_temp)

    total, trainable = count_params(best_model)
    macs = count_macs_per_roi(best_model)
    speed = {
        str(device): _speed_for_json(
            benchmark_inference(
                best_model, device, warmup=args.benchmark_warmup, iters=args.benchmark_iters,
            )
        )
    }
    if device.type != "cpu":
        cpu_model = Stage2GhostNetV2(dropout=args.dropout, drop_path_rate=args.drop_path)
        cpu_model.load_state_dict({k: v.detach().cpu() for k, v in best_model.state_dict().items()})
        speed["cpu"] = _speed_for_json(
            benchmark_inference(
                cpu_model, torch.device("cpu"), warmup=args.benchmark_warmup, iters=args.benchmark_iters,
            )
        )

    git = _git_state()
    size_mib = model_size_mb(best_model)
    result = {
        "run_id": args.run_id,
        "commit": git["commit"],
        "git_dirty": git["dirty"],
        "seed": args.seed,
        "device": str(device),
        "hardware": _hardware_info(device),
        "torch": torch.__version__,
        "architecture": "GhostNetV2 (9x GhostBottleneck + Residual + CoordinateAttention)",
        "stem_channels": best_model.stem_channels,
        "head_channels": best_model.head_channels,
        "dropout": args.dropout,
        "drop_path": args.drop_path,
        "ema_decay": args.ema_decay if ema is not None else 0.0,
        "data": "clean Group Split",
        "processed_dir": args.processed_dir,
        "input_size": [128, 128],
        "augmentation": args.augment,
        "loss": "FocalCrossEntropyLoss" if args.focal_gamma > 0 else "CrossEntropyLoss",
        "focal_gamma": args.focal_gamma,
        "class_weight_mode": args.class_weight,
        "class_weight": weight_meta,
        "label_smoothing": args.label_smoothing,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "checkpoint_selection": (
            "max(0.65*drowning_recall + 0.20*far_score + 0.15*macro_f1) trên valid; "
            "số báo cáo cũng tính trên valid (chưa dùng test)"
        ),
        "selection_weights": dict(SELECT_W),
        "far_thresholds": {"ideal": FAR_IDEAL, "target": FAR_TARGET, "max": FAR_MAX},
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
            "far_score": best_score_info["far_score"],
            "selection_score": best_score_info["selection_score"],
            "per_class": valid_stats["per_class"],
            "confusion_matrix": valid_stats["confusion_matrix"],
            "support": valid_stats["support"],
        },
        "threshold_sweep_valid": {
            "raw": _compact_sweep_summary(raw_sweep),
            "calibrated": _compact_sweep_summary(cal_sweep),
        },
        "params": total,
        "trainable_params": trainable,
        "macs_per_roi": macs,
        "flops_per_roi": 2 * macs,
        "flops_g_per_roi": 2 * macs / 1e9,
        "model_size_mb": size_mib,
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
        f"macroF1 {result['valid']['macro_f1']:.4f} | FAR {result['valid']['far']:.4f} | "
        f"farScore {result['valid']['far_score']:.4f} | score {result['valid']['selection_score']:.4f}"
    )
    print(
        f"Params {total:,} | FLOPs/ROI {result['flops_g_per_roi']:.4f} G | "
        f"Size {size_mib:.2f} MiB ({result['model_size_mb_decimal']:.2f} MB)"
    )
    best_far12 = raw_sweep["best_under_far_caps"].get("far_le_12")
    if best_far12:
        print(
            f"Threshold sweep raw (FAR<=12%): tau={best_far12['tau_drown']:.2f} -> "
            f"DR {best_far12['drowning_recall']:.4f}, FAR {best_far12['far']:.4f}, "
            f"macroF1 {best_far12['macro_f1']:.4f}"
        )
    print("Đã ghi", out / "results.json")
    return result


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
