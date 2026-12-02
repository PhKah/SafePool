#!/usr/bin/env python3
"""
src/train_stage1.py
===================
WP-3.2 — Huấn luyện & đánh giá mô hình gốc Stage 1 (`D1` — Person Localizer 1-lớp `416×416`).

Tái sử dụng trực tiếp:
  - `src/datasets/stage1_dataset.py`: create_stage1_dataloader, DEFAULT_MANIFEST_PATH (WP-1.2)
  - `src/engine/trainer.py`: set_seed, get_device, move_to_device, train_one_epoch (WP-2.1)
  - `src/metrics.py`: detection_metrics (WP-2.1)
  - `src/models/stage1_baseline.py`: Stage1BaselineD1, Stage1BaselineLoss, decode_stage1_outputs
  - `src/utils/edge_profiler.py`: STAGE1_BUDGET, profile_edge_model, compute_small_box_recall, targets_yolo_to_xyxy
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets.stage1_augment import AugmentedStage1Dataset, Stage1PoolAugmentation
from src.datasets.stage1_dataset import (
    DEFAULT_MANIFEST_PATH,
    Stage1Dataset,
    stage1_collate_fn,
)
from src.engine.trainer import get_device, move_to_device, set_seed, train_one_epoch
from src.metrics import detection_metrics
from src.models.stage1_baseline import (
    Stage1BaselineD1,
    Stage1BaselineLoss,
    decode_stage1_outputs,
)
from src.models.stage1_decoupled import D3_ARCHITECTURES, build_stage1_d3
from src.models.stage1_fpn import Stage1FPND2, Stage1FPNLoss
from src.models.stage1_iou_loss import Stage1IoUAwareLoss
from src.utils.edge_profiler import (
    STAGE1_BUDGET,
    compute_small_box_recall,
    measure_model_size_mb,
    profile_edge_model,
    sample_stage1_latency_inputs,
    synchronize_device,
    targets_yolo_to_xyxy,
)


class EarlyStopping:
    """
    Cơ chế dừng sớm có pha khởi động (`warmup_epochs` — Safeguard 2):
      - Luôn ghi nhận `best_score` ngay khi có kỷ lục mới ở bất kỳ epoch nào.
      - Trong `epoch <= warmup_epochs`, KHÔNG tăng bộ đếm `bad_epochs` để tránh ngắt non
        khi hàm mất mát đang giảm nhưng `mAP@50` rời rạc còn trễ pha (IoU chưa vượt 0.5).
    """

    def __init__(
        self,
        patience: int = 10,
        warmup_epochs: int = 12,
        min_delta: float = 1e-4,
        mode: str = "max",
    ) -> None:
        if mode not in {"max", "min"}:
            raise ValueError("mode phải là 'max' hoặc 'min'")
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: Optional[float] = None
        self.best_epoch: int = 0
        self.bad_epochs: int = 0
        self.should_stop: bool = False

    def step(self, epoch: int, score: float) -> bool:
        """Cập nhật điểm của `epoch` (1-indexed). Trả về `True` nếu lập kỷ lục mới."""
        if self.best_score is None:
            improved = True
        elif self.mode == "max":
            improved = score > (self.best_score + self.min_delta)
        else:
            improved = score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True

        if epoch > self.warmup_epochs:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
        return False


@torch.inference_mode()
def evaluate_stage1(
    model: nn.Module,
    loader: DataLoader,
    criterion: Optional[nn.Module],
    device: torch.device,
    nms_type: str = "nms",
    pre_nms_score_thr: float = 0.05,
    eval_score_thr: float = 0.25,
    nms_iou_thr: float = 0.5,
    top_k: int = 100,
    max_batches: Optional[int] = None,
    center_scale: float = 1.0,
) -> Dict[str, float | int | None]:
    """
    Đánh giá Stage 1 trên tập `valid` / `test`:
      - Giải mã vector hóa trên GPU/MPS + lọc `top_k` + NMS / Soft-NMS.
      - Tính `person_recall`, `map50` (`src.metrics.detection_metrics`)
        và `small_box_recall` (`area < 32×32 px`).
    """
    model.eval()
    all_preds: List[dict] = []
    all_targets: List[dict] = []
    loss_sum = 0.0
    n_samples = 0

    for step, (images, targets) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        images_dev = move_to_device(images, device)
        targets_dev = targets if isinstance(criterion, Stage1IoUAwareLoss) else move_to_device(targets, device)

        preds = model(images_dev)
        bs = images_dev.size(0)
        if criterion is not None:
            loss_val = float(criterion(preds, targets_dev).item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"Validation loss không hữu hạn ({loss_val}) tại step {step}")
            loss_sum += loss_val * bs

        decoded = decode_stage1_outputs(
            preds,
            score_thr=pre_nms_score_thr,
            nms_iou_thr=nms_iou_thr,
            top_k=top_k,
            nms_type=nms_type,
            center_scale=center_scale,
        )
        gt_batch = targets_yolo_to_xyxy(targets)
        all_preds.extend(decoded)
        all_targets.extend(gt_batch)
        n_samples += bs

    if n_samples == 0:
        raise ValueError("DataLoader đánh giá rỗng")

    det_m = detection_metrics(all_preds, all_targets, iou_thr=0.5, score_thr=eval_score_thr)
    small_m = compute_small_box_recall(
        all_preds,
        all_targets,
        img_size=(416, 416),
        iou_thr=0.5,
        score_thr=eval_score_thr,
    )

    return {
        "loss": (loss_sum / n_samples) if criterion is not None else None,
        "person_recall": float(det_m["person_recall"]),
        "map50": float(det_m["map50"]),
        "small_box_recall": float(small_m["small_box_recall"]),
        "regular_box_recall": float(small_m["regular_box_recall"]),
        "num_gt": int(det_m["num_gt"]),
        "num_pred": int(det_m["num_pred"]),
        "num_small_gt": int(small_m["num_small_gt"]),
        "matched_small_gt": int(small_m["matched_small_gt"]),
    }


def _default_num_workers() -> int:
    return 0 if os.name == "nt" else 4


def _seed_worker(worker_id: int) -> None:
    """Đảm bảo các tiến trình DataLoader worker sinh augmentation ngẫu nhiên độc lập nhưng tái lập 100%."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _build_stage1_loader(
    manifest_path: Path,
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    augment_mode: str = "none",
) -> DataLoader:
    """Tạo DataLoader từ `Stage1Dataset` (bọc `AugmentedStage1Dataset` nếu `split='train'` và `augment_mode='pool'`)."""
    base_dataset = Stage1Dataset(
        manifest_path=manifest_path,
        split=split,
        transform=None,
    )
    if split == "train" and augment_mode == "pool":
        dataset = AugmentedStage1Dataset(base_dataset, Stage1PoolAugmentation())
    elif augment_mode in {"none", "pool"}:
        dataset = base_dataset
    else:
        raise ValueError(f"augment_mode không hợp lệ: {augment_mode}. Chọn 'none' hoặc 'pool'.")

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=stage1_collate_fn,
        generator=generator,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
    )


def build_stage1_model_and_loss(arch: str = "d1", loss_type: str = "baseline") -> tuple[nn.Module, nn.Module]:
    """Khởi tạo kiến trúc Stage 1 và hàm loss tương ứng."""
    if loss_type == "iou_aware":
        if arch == "d1":
            return Stage1BaselineD1(), Stage1IoUAwareLoss()
        if arch in D3_ARCHITECTURES:
            return build_stage1_d3(arch), Stage1IoUAwareLoss()
        raise ValueError("Loss iou_aware chỉ hỗ trợ kiến trúc một head (D1 / D3).")
    if loss_type != "baseline":
        raise ValueError(f"loss_type không hợp lệ: {loss_type}")
    if arch == "d1":
        return Stage1BaselineD1(), Stage1BaselineLoss(pos_weight=15.0, box_weight=5.0)
    if arch == "d3_box_rescore":
        raise ValueError("d3_box_rescore yêu cầu --loss-type iou_aware")
    if arch in D3_ARCHITECTURES:
        return build_stage1_d3(arch), Stage1BaselineLoss(pos_weight=15.0, box_weight=5.0)
    if arch == "d2_fpn":
        return Stage1FPND2(), Stage1FPNLoss(pos_weight_p3=12.0, pos_weight_p4=15.0, box_weight=5.0)
    raise ValueError(f"Kiến trúc arch không hợp lệ: {arch}")


def _training_amp_dtype(device: torch.device, precision: str) -> Optional[torch.dtype]:
    if precision == "fp32":
        return None
    if precision not in {"bf16", "fp16"} or device.type not in {"mps", "cuda"}:
        raise ValueError(f"Precision {precision!r} không hỗ trợ trên {device}; dùng fp32 hoặc chọn GPU phù hợp.")
    if device.type == "mps":
        if precision == "fp16":
            raise ValueError("MPS hiện hỗ trợ fp32 và bf16 trong SafePool.")
        if not torch.backends.mps.is_macos_or_newer(14, 0):
            raise ValueError("MPS BF16 yêu cầu macOS 14 trở lên; dùng --precision fp32.")
    elif precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError(f"{device} không hỗ trợ BF16; thử --precision fp16.")
    if not torch.amp.autocast_mode.is_autocast_available(device.type):
        raise ValueError(f"PyTorch hiện tại không hỗ trợ autocast trên {device}; dùng --precision fp32.")
    return torch.bfloat16 if precision == "bf16" else torch.float16


def run_stage1_training(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    arch: str = "d1",
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 5.0,
    patience: int = 10,
    warmup_epochs: int = 12,
    augment: str = "none",
    run_id: str = "S1-01",
    num_workers: Optional[int] = None,
    seed: int = 42,
    device_pref: str = "auto",
    checkpoint_path: Path = Path("checkpoints/stage1_d1_best.pt"),
    summary_path: Optional[Path] = Path("checkpoints/stage1_d1_summary.json"),
    max_batches: Optional[int] = None,
    loss_type: str = "baseline",
    precision: str = "fp32",
    loss_check_interval: int = 1,
    skip_val_loss: bool = False,
    init_checkpoint: Optional[Path] = None,
) -> Dict[str, object]:
    """Chạy huấn luyện Stage 1 (`S1-01` hoặc các vòng `EXP-SLOT`) + đo Edge AI + so sánh NMS vs Soft-NMS."""
    set_seed(seed)
    device = get_device(device_pref)
    amp_dtype = _training_amp_dtype(device, precision)
    if arch == "d3_box_rescore":
        if init_checkpoint is None or precision != "fp32" or loss_type != "iou_aware":
            raise ValueError("d3_box_rescore yêu cầu checkpoint S1-06, precision fp32 và loss iou_aware")
        source_path = init_checkpoint.resolve()
        if any(path is not None and path.resolve() == source_path for path in (checkpoint_path, summary_path)):
            raise ValueError("Đường dẫn đầu ra phải khác checkpoint S1-06")
    elif init_checkpoint is not None:
        raise ValueError("--init-checkpoint chỉ dùng cho d3_box_rescore")
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    if loss_check_interval < 1:
        raise ValueError("loss_check_interval phải >= 1")
    workers = _default_num_workers() if num_workers is None else num_workers

    train_loader = _build_stage1_loader(
        manifest_path=manifest_path,
        split="train",
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        seed=seed,
        augment_mode=augment,
    )
    valid_loader = _build_stage1_loader(
        manifest_path=manifest_path,
        split="valid",
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        seed=seed,
        augment_mode="none",
    )

    model, criterion = build_stage1_model_and_loss(arch=arch, loss_type=loss_type)
    if init_checkpoint is not None:
        source = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        config = source.get("config", {})
        if config.get("arch") != "d3_multiscale" or config.get("loss_type") != "iou_aware":
            raise ValueError("--init-checkpoint phải là checkpoint d3_multiscale với loss iou_aware")
        missing, unexpected = model.load_state_dict(source["model_state_dict"], strict=False)
        expected_missing = {name for name, param in model.named_parameters() if param.requires_grad}
        if set(missing) != expected_missing or unexpected:
            raise ValueError(f"Checkpoint S1-06 không khớp: missing={missing}, unexpected={unexpected}")
    val_criterion = None if skip_val_loss else criterion
    iou_aware = isinstance(criterion, Stage1IoUAwareLoss)
    center_scale = criterion.center_scale if iou_aware else 1.0
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad), lr=lr, weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-5
    )
    stopper = EarlyStopping(patience=patience, warmup_epochs=warmup_epochs, min_delta=1e-4, mode="max")

    # Đo ngân sách Edge AI (bao gồm cả hậu xử lý decode + NMS) ngay từ đầu
    edge_info = profile_edge_model(
        model,
        input_shape=(1, 3, 416, 416),
        device=device,
        postprocess_fn=lambda out: decode_stage1_outputs(
            out, score_thr=0.25, nms_type="nms", center_scale=center_scale,
        ),
        warmup=10 if max_batches is None else 3,
        runs=40 if max_batches is None else 5,
        budget=STAGE1_BUDGET,
    )

    print("=" * 88)
    print(f"[{run_id}] TRAIN STAGE 1 | arch={arch} | loss={loss_type} | augment={augment} | device={device} | precision={precision} | bs={batch_size} | epochs={epochs} | workers={workers}")
    print(
        f"  Edge Profile: Params={edge_info['total_params']:,} ({edge_info['params_m']}M) | "
        f"FLOPs={edge_info['gflops']} GFLOPs | Size={edge_info['size_mb']} MB | "
        f"E2E Stage1={edge_info['latency_mean_ms']} ms ({edge_info['fps']} FPS) | "
        f"Within Stage1 Budget={edge_info['within_budget']}"
    )
    print("=" * 88)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, object]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        synchronize_device(device)
        ep_t0 = time.perf_counter()
        cur_lr = float(optimizer.param_groups[0]["lr"])

        train_out = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip=grad_clip,
            max_batches=max_batches,
            targets_on_cpu=iou_aware,
            amp_dtype=amp_dtype,
            scaler=scaler,
            loss_check_interval=loss_check_interval,
        )
        synchronize_device(device)
        train_sec = time.perf_counter() - ep_t0
        scheduler.step()

        val_t0 = time.perf_counter()
        val_out = evaluate_stage1(
            model=model,
            loader=valid_loader,
            criterion=val_criterion,
            device=device,
            nms_type="nms",
            max_batches=max_batches,
            center_scale=center_scale,
        )
        synchronize_device(device)
        val_sec = time.perf_counter() - val_t0

        # Trọng số tiêu chí tổng hợp: ưu tiên mAP@50, dùng Person Recall làm tie-breaker khi mAP@50 = 0 ở epoch đầu
        score_key = float(val_out["map50"]) + 1e-3 * float(val_out["person_recall"])
        is_best = stopper.step(epoch, score_key)

        if is_best:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_out,
                    "config": {
                        "run_id": run_id,
                        "arch": arch,
                        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
                        "augment": augment,
                        "loss_type": loss_type,
                        "center_scale": center_scale,
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "device": str(device),
                        "precision": precision,
                        "num_workers": workers,
                        "loss_check_interval": loss_check_interval,
                        "skip_val_loss": skip_val_loss,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "grad_clip": grad_clip,
                        "patience": patience,
                        "warmup_epochs": warmup_epochs,
                        "seed": seed,
                    },
                },
                checkpoint_path,
            )

        ep_sec = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(float(train_out["loss"]), 5),
            "val_loss": round(float(val_out["loss"]), 5) if val_out["loss"] is not None else None,
            "person_recall": round(float(val_out["person_recall"]), 4),
            "map50": round(float(val_out["map50"]), 4),
            "small_box_recall": round(float(val_out["small_box_recall"]), 4),
            "regular_box_recall": round(float(val_out["regular_box_recall"]), 4),
            "sec": round(ep_sec, 2),
            "train_sec": round(train_sec, 3),
            "val_sec": round(val_sec, 3),
            "train_images_per_sec": round(train_out["num_samples"] / train_sec, 2),
            "is_best": is_best,
        }
        history.append(row)

        mark = "*BEST*" if is_best else f"wait {stopper.bad_epochs}/{patience}"
        val_loss_text = f"{val_out['loss']:.4f}" if val_out["loss"] is not None else "-"
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:5.1f}s, train={train_sec:.1f}s, val={val_sec:.1f}s) | lr={cur_lr:.5f} | "
            f"tr_loss={train_out['loss']:.4f} | val_loss={val_loss_text} | "
            f"Recall={val_out['person_recall']*100:5.2f}% | mAP@50={val_out['map50']*100:5.2f}% | "
            f"SmallRec={val_out['small_box_recall']*100:5.2f}% | {mark}"
        )

        if stopper.should_stop:
            print(f"[EarlyStopping] Dừng sớm tại epoch {epoch} (best epoch = {stopper.best_epoch}).")
            break

    total_min = (time.perf_counter() - t_start) / 60.0

    # Nạp lại trọng số tốt nhất để đối chiếu công bằng Standard NMS vs Gaussian Soft-NMS trên valid sạch
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    best_epoch = int(ckpt["epoch"])
    if iou_aware:
        edge_info = profile_edge_model(
            model,
            device=device,
            postprocess_fn=lambda out: decode_stage1_outputs(
                out, score_thr=0.25, nms_type="nms", center_scale=center_scale,
            ),
            warmup=10 if max_batches is None else 3,
            runs=40 if max_batches is None else 5,
            sample_inputs=sample_stage1_latency_inputs(
                valid_loader.dataset, sample_count=16 if max_batches is None else 2,
            ),
        )

    best_nms = evaluate_stage1(
        model=model,
        loader=valid_loader,
        criterion=val_criterion,
        device=device,
        nms_type="nms",
        max_batches=max_batches,
        center_scale=center_scale,
    )
    best_soft_nms = evaluate_stage1(
        model=model,
        loader=valid_loader,
        criterion=val_criterion,
        device=device,
        nms_type="soft_nms",
        max_batches=max_batches,
        center_scale=center_scale,
    )

    # Cập nhật dung lượng file weights thuần (model_state_dict) chuẩn xác
    pure_weights_mb = measure_model_size_mb(model)
    ckpt_file_mb = measure_model_size_mb(model, checkpoint_path=checkpoint_path)
    edge_info["size_mb"] = round(pure_weights_mb, 4)
    edge_info["checkpoint_file_mb"] = round(ckpt_file_mb, 4)

    print("=" * 88)
    print(f"[KẾT QUẢ CUỐI {run_id}] Best Epoch = {best_epoch} | Tổng thời gian = {total_min:.2f} phút")
    print(
        f"  [Standard NMS] Person Recall = {best_nms['person_recall']*100:.2f}% | "
        f"mAP@50 = {best_nms['map50']*100:.2f}% | Small-box Recall (<32²) = {best_nms['small_box_recall']*100:.2f}% "
        f"({best_nms['matched_small_gt']}/{best_nms['num_small_gt']})"
    )
    print(
        f"  [Soft-NMS]     Person Recall = {best_soft_nms['person_recall']*100:.2f}% | "
        f"mAP@50 = {best_soft_nms['map50']*100:.2f}% | Small-box Recall (<32²) = {best_soft_nms['small_box_recall']*100:.2f}% "
        f"({best_soft_nms['matched_small_gt']}/{best_soft_nms['num_small_gt']})"
    )
    print("=" * 88)

    summary = {
        "run_id": run_id,
        "arch": arch,
        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
        "augment": augment,
        "loss_type": loss_type,
        "center_scale": center_scale,
        "device": str(device),
        "precision": precision,
        "batch_size": batch_size,
        "num_workers": workers,
        "loss_check_interval": loss_check_interval,
        "skip_val_loss": skip_val_loss,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "total_minutes": round(total_min, 2),
        "edge_profile": edge_info,
        "valid_nms": best_nms,
        "valid_soft_nms": best_soft_nms,
        "history": history,
    }

    if summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Stage 1 Person Localizer (D1 / D2-FPN / D3-Decoupled)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--arch", choices=("d1", "d2_fpn", *D3_ARCHITECTURES), default="d1")
    parser.add_argument("--init-checkpoint", type=Path, help="Checkpoint S1-06 dùng cho d3_box_rescore")
    parser.add_argument("--loss-type", choices=["baseline", "iou_aware"], default="baseline")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=12)
    parser.add_argument("--augment", type=str, choices=["none", "pool"], default="none")
    parser.add_argument("--run-id", type=str, default="S1-01")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32",
                        help="Training precision: bf16 cho MPS/CUDA, fp16 cho CUDA")
    parser.add_argument("--loss-check-interval", type=int, default=1,
                        help="Số batch giữa các lần kiểm tra loss; >1 có thể phát hiện NaN/Inf muộn")
    parser.add_argument("--skip-val-loss", action="store_true", help="Bỏ validation loss, vẫn tính metric detection")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/stage1_d1_best.pt"))
    parser.add_argument("--summary", type=Path, default=Path("checkpoints/stage1_d1_summary.json"))
    parser.add_argument("--max-batches", type=int, default=None, help="Giới hạn số batch/epoch khi test nhanh")
    args = parser.parse_args()

    run_stage1_training(
        manifest_path=args.manifest,
        arch=args.arch,
        loss_type=args.loss_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        patience=args.patience,
        warmup_epochs=args.warmup_epochs,
        augment=args.augment,
        run_id=args.run_id,
        num_workers=args.num_workers,
        seed=args.seed,
        device_pref=args.device,
        checkpoint_path=args.checkpoint,
        summary_path=args.summary,
        max_batches=args.max_batches,
        precision=args.precision,
        loss_check_interval=args.loss_check_interval,
        skip_val_loss=args.skip_val_loss,
        init_checkpoint=args.init_checkpoint,
    )


if __name__ == "__main__":
    main()
