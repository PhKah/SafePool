"""Đánh giá lát cắt mật độ người (sparse vs crowded_ge3_rois) và in confusion matrix cho Stage 2.

Ví dụ chạy từ thư mục gốc repo:
    python -m src.eval_stage2_slices --checkpoint runs/S2-08/best.pt --tau 0.39 --tau 0.34 --tau 0.32
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.stage2_dataset import DEFAULT_IMG_SIZE, Stage2ROIDataset
from src.engine.trainer import get_device
from src.eval_threshold_sweep import (
    _discover_checkpoints,
    collect_logits,
    compute_selection_score,
    detect_and_load_checkpoint,
    fit_temperature,
    predict_with_drowning_threshold,
)
from src.metrics import CLASS_NAMES, compute_classification_metrics

_ROI_STEM_RE = re.compile(r"^(?P<frame>.+)_roi(?P<idx>\d+)$")


def extract_source_frame_id(sample_path: str | Path) -> str:
    """Trích xuất định danh khung hình gốc từ tên tệp `<frame>_roi<idx>.<ext>`."""
    stem = Path(sample_path).stem
    match = _ROI_STEM_RE.match(stem)
    if match is None:
        raise ValueError(f"Tên tệp ROI không đúng định dạng '<frame>_roi<idx>': {sample_path!r}")
    return match.group("frame")


def _slice_names(crowded_min_rois: int) -> tuple[str, str]:
    sparse_name = "sparse_1_2_rois" if crowded_min_rois == 3 else f"sparse_lt{crowded_min_rois}_rois"
    crowded_name = f"crowded_ge{crowded_min_rois}_rois"
    return sparse_name, crowded_name


def build_density_slice_masks(
    sample_paths: Sequence[str | Path],
    crowded_min_rois: int = 3,
) -> Dict[str, Any]:
    """Tạo mặt nạ boolean và thống kê số ROI / khung hình cho các lát cắt mật độ."""
    if crowded_min_rois < 2:
        raise ValueError(f"crowded_min_rois phải >= 2, nhận: {crowded_min_rois}")

    frame_ids = [extract_source_frame_id(p) for p in sample_paths]
    frame_roi_counts = Counter(frame_ids)
    roi_counts_per_sample = np.array([frame_roi_counts[fid] for fid in frame_ids], dtype=np.int64)

    overall_mask = np.ones(len(sample_paths), dtype=bool)
    sparse_mask = roi_counts_per_sample < crowded_min_rois
    crowded_mask = roi_counts_per_sample >= crowded_min_rois

    sparse_name, crowded_name = _slice_names(crowded_min_rois)

    def _stats(mask: np.ndarray) -> Dict[str, Any]:
        num_rois = int(mask.sum())
        frames = {fid for fid, keep in zip(frame_ids, mask) if keep}
        num_frames = len(frames)
        avg = float(num_rois / num_frames) if num_frames > 0 else 0.0
        return {
            "num_rois": num_rois,
            "num_frames": num_frames,
            "avg_rois_per_frame": avg,
        }

    return {
        "crowded_min_rois": int(crowded_min_rois),
        "sparse_key": sparse_name,
        "crowded_key": crowded_name,
        "masks": {
            "overall": overall_mask,
            sparse_name: sparse_mask,
            crowded_name: crowded_mask,
        },
        "stats": {
            "overall": _stats(overall_mask),
            sparse_name: _stats(sparse_mask),
            crowded_name: _stats(crowded_mask),
        },
    }


def compute_slice_metrics(
    targets_np: np.ndarray,
    preds_np: np.ndarray,
    mask: np.ndarray,
    num_frames: int,
) -> Dict[str, Any]:
    """Tính metric an toàn, selection_score và confusion matrix cho một lát cắt."""
    mask_arr = np.asarray(mask, dtype=bool)
    num_rois = int(mask_arr.sum())
    if num_rois == 0:
        empty_cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        empty_per_class = {
            CLASS_NAMES[i]: {"recall": 0.0, "precision": 0.0, "f1": 0.0, "support": 0}
            for i in range(3)
        }
        return {
            "num_rois": 0,
            "num_frames": int(num_frames),
            "drowning_recall": 0.0,
            "far": 0.0,
            "macro_f1": 0.0,
            "accuracy": 0.0,
            "person_out_of_water_recall": 0.0,
            "swimming_recall": 0.0,
            "far_score": 1.0,
            "selection_score": 0.0,
            "support": [0, 0, 0],
            "per_class": empty_per_class,
            "confusion_matrix": empty_cm,
            "fn_breakdown": {
                "fn_drowning_total": 0,
                "fn_drowning_to_oow": 0,
                "fn_drowning_to_swimming": 0,
            },
            "fp_breakdown": {
                "fp_drowning_total": 0,
                "fp_oow_to_drowning": 0,
                "fp_swimming_to_drowning": 0,
            },
        }

    t_sub = np.asarray(targets_np, dtype=np.int64)[mask_arr]
    p_sub = np.asarray(preds_np, dtype=np.int64)[mask_arr]
    m = compute_classification_metrics(t_sub, p_sub)
    sc = compute_selection_score(m, input_unit="ratio")
    cm = [[int(v) for v in row] for row in m["confusion_matrix"]]

    return {
        "num_rois": num_rois,
        "num_frames": int(num_frames),
        "drowning_recall": float(m["drowning_recall"]),
        "far": float(m["far"]),
        "macro_f1": float(m["macro_f1"]),
        "accuracy": float(m["accuracy"]),
        "person_out_of_water_recall": float(m["recall"][1]),
        "swimming_recall": float(m["recall"][2]),
        "far_score": float(sc["far_score"]),
        "selection_score": float(sc["selection_score"]),
        "support": [int(s) for s in m["support"]],
        "per_class": m["per_class"],
        "confusion_matrix": cm,
        "fn_breakdown": {
            "fn_drowning_total": cm[0][1] + cm[0][2],
            "fn_drowning_to_oow": cm[0][1],
            "fn_drowning_to_swimming": cm[0][2],
        },
        "fp_breakdown": {
            "fp_drowning_total": cm[1][0] + cm[2][0],
            "fp_oow_to_drowning": cm[1][0],
            "fp_swimming_to_drowning": cm[2][0],
        },
    }


def evaluate_slices(
    logits: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    sample_paths: Sequence[str | Path],
    taus: Sequence[float] = (),
    temperature: float = 1.0,
    crowded_min_rois: int = 3,
) -> Dict[str, Any]:
    """Đánh giá đầy đủ overall + sparse + crowded cho argmax và các ngưỡng tau_drown."""
    if temperature <= 0.0:
        raise ValueError(f"temperature phải > 0, nhận: {temperature}")

    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    targets_np = torch.as_tensor(targets, dtype=torch.long).view(-1).cpu().numpy()
    if len(sample_paths) != len(targets_np):
        raise ValueError(
            f"Số sample_paths ({len(sample_paths)}) không khớp số targets ({len(targets_np)})."
        )

    probs_np = F.softmax(logits_t / float(temperature), dim=1).cpu().numpy()
    slice_info = build_density_slice_masks(sample_paths, crowded_min_rois=crowded_min_rois)
    sparse_key = slice_info["sparse_key"]
    crowded_key = slice_info["crowded_key"]
    masks = slice_info["masks"]
    stats = slice_info["stats"]

    operating_points_spec: List[tuple[str, Optional[float], np.ndarray]] = [
        ("argmax", None, np.argmax(probs_np, axis=1).astype(np.int64))
    ]
    for tau in taus:
        tau_val = round(float(tau), 4)
        operating_points_spec.append(
            (f"tau={tau_val:.2f}", tau_val, predict_with_drowning_threshold(probs_np, tau_val))
        )

    operating_points: Dict[str, Dict[str, Any]] = {}
    for label, tau_val, preds_np in operating_points_spec:
        slice_results: Dict[str, Dict[str, Any]] = {}
        for skey in ("overall", sparse_key, crowded_key):
            slice_results[skey] = compute_slice_metrics(
                targets_np=targets_np,
                preds_np=preds_np,
                mask=masks[skey],
                num_frames=stats[skey]["num_frames"],
            )
        operating_points[label] = {
            "tau_drown": tau_val,
            "slices": slice_results,
            "crowded_minus_sparse_dr": (
                slice_results[crowded_key]["drowning_recall"]
                - slice_results[sparse_key]["drowning_recall"]
            ),
        }

    return {
        "temperature": float(temperature),
        "crowded_min_rois": int(crowded_min_rois),
        "sparse_key": sparse_key,
        "crowded_key": crowded_key,
        "slice_stats": stats,
        "operating_points": operating_points,
    }


def format_confusion_matrix(cm: Sequence[Sequence[int]], title: str = "") -> str:
    """Định dạng ma trận nhầm lẫn 3x3 kèm tỷ lệ theo hàng và tổng kết FN/FP Drowning."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    if cm_arr.shape != (3, 3):
        raise ValueError(f"Confusion matrix phải có shape (3, 3), nhận {cm_arr.shape}")

    row_labels = [
        f"0: {CLASS_NAMES[0]}",
        f"1: {CLASS_NAMES[1]}",
        f"2: {CLASS_NAMES[2]}",
    ]
    col_headers = ["Pred Drown", "Pred OoW", "Pred Swim", "Support"]

    cells: List[List[str]] = []
    for i in range(3):
        row_sum = int(cm_arr[i].sum())
        row_cells = []
        for j in range(3):
            val = int(cm_arr[i, j])
            pct = (100.0 * val / row_sum) if row_sum > 0 else 0.0
            row_cells.append(f"{val} ({pct:5.1f}%)")
        row_cells.append(str(row_sum))
        cells.append(row_cells)

    row_w = max(len("True \\ Pred"), *(len(lbl) for lbl in row_labels))
    col_ws = [
        max(len(col_headers[j]), *(len(cells[i][j]) for i in range(3)))
        for j in range(4)
    ]

    lines: List[str] = []
    if title:
        lines.append(title)
    header = (
        f"{'True \\ Pred':<{row_w}} | "
        + " | ".join(f"{col_headers[j]:>{col_ws[j]}}" for j in range(4))
    )
    sep = "-" * len(header)
    lines.append(header)
    lines.append(sep)
    for i in range(3):
        line = (
            f"{row_labels[i]:<{row_w}} | "
            + " | ".join(f"{cells[i][j]:>{col_ws[j]}}" for j in range(4))
        )
        lines.append(line)

    fn_d2o = int(cm_arr[0, 1])
    fn_d2s = int(cm_arr[0, 2])
    fp_o2d = int(cm_arr[1, 0])
    fp_s2d = int(cm_arr[2, 0])
    lines.append(
        f"FN Drowning: {fn_d2o + fn_d2s} (D->S: {fn_d2s}, D->O: {fn_d2o}) | "
        f"FP Drowning: {fp_o2d + fp_s2d} (S->D: {fp_s2d}, O->D: {fp_o2d})"
    )
    return "\n".join(lines)


def format_slice_report(entry: Dict[str, Any]) -> str:
    """Tạo báo cáo dễ đọc gồm bảng tổng hợp các lát cắt và toàn bộ confusion matrix."""
    eval_data = entry["evaluation"]
    sparse_key = eval_data["sparse_key"]
    crowded_key = eval_data["crowded_key"]
    stats = eval_data["slice_stats"]

    lines: List[str] = [
        f"=== {entry['name']} [{entry['arch']}] | split={entry['split']} | T={eval_data['temperature']:.4f} ===",
        (
            f"Phan bo mat do: overall={stats['overall']['num_rois']} ROI / {stats['overall']['num_frames']} frames "
            f"(TB {stats['overall']['avg_rois_per_frame']:.2f} ROI/frame) | "
            f"{sparse_key}={stats[sparse_key]['num_rois']} ROI ({stats[sparse_key]['num_frames']} frames) | "
            f"{crowded_key}={stats[crowded_key]['num_rois']} ROI ({stats[crowded_key]['num_frames']} frames)"
        ),
        "",
        "Op Point | Slice              |  ROIs |     DR |    FAR | MacroF1 |    OoW |   Swim |  Score | Delta(Crowded-Sparse)",
        "-" * 116,
    ]

    for op_name, op_data in eval_data["operating_points"].items():
        delta_pct = op_data["crowded_minus_sparse_dr"] * 100.0
        for idx, skey in enumerate(("overall", sparse_key, crowded_key)):
            sm = op_data["slices"][skey]
            delta_str = f"{delta_pct:+6.2f} pp" if idx == 0 else ""
            lines.append(
                f"{op_name:<8} | {skey:<18} | {sm['num_rois']:>5} | "
                f"{sm['drowning_recall']*100:>5.2f}% | {sm['far']*100:>5.2f}% | "
                f"{sm['macro_f1']*100:>6.2f}% | {sm['person_out_of_water_recall']*100:>5.2f}% | "
                f"{sm['swimming_recall']*100:>5.2f}% | {sm['selection_score']:>6.4f} | {delta_str}"
            )
        lines.append("-" * 116)

    for op_name, op_data in eval_data["operating_points"].items():
        lines.append("")
        lines.append(f"--- Confusion Matrices ({op_name}) ---")
        for skey in ("overall", sparse_key, crowded_key):
            sm = op_data["slices"][skey]
            title = (
                f"[{op_name} | {skey}] ROIs={sm['num_rois']}, Frames={sm['num_frames']}, "
                f"DR={sm['drowning_recall']*100:.2f}%, FAR={sm['far']*100:.2f}%, MacroF1={sm['macro_f1']*100:.2f}%"
            )
            lines.append(format_confusion_matrix(sm["confusion_matrix"], title=title))
            lines.append("")

    return "\n".join(lines).rstrip()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Đo lát cắt crowded_ge3_rois vs sparse trên Stage 2 và in confusion matrix"
    )
    ap.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Đường dẫn tới file .pt (truyền nhiều lần được; mặc định runs/S2-08/best.pt nếu không đặt --checkpoints-dir)",
    )
    ap.add_argument("--checkpoints-dir", default=None, help="Thư mục gốc tự tìm các file best.pt")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--split", default="valid", choices=("valid", "test"))
    ap.add_argument("--allow-test", action="store_true", help="Bắt buộc bật nếu dùng --split test")
    ap.add_argument(
        "--arch",
        default="auto",
        choices=("auto", "baseline", "ghostnet_small", "ghostnet_medium", "ghostnet_large", "ghostnet_v2"),
    )
    ap.add_argument("--tau", action="append", type=float, default=[], help="Ngưỡng P(Drowning) >= tau (lặp được)")
    ap.add_argument("--calibrate-temp", action="store_true", help="Hiệu chỉnh Temperature Scaling trước khi đánh giá")
    ap.add_argument("--crowded-min-rois", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--out-json", default=None, help="Đường dẫn lưu kết quả JSON (tùy chọn)")
    return ap.parse_args(argv)


def run_slice_eval_cli(
    args: argparse.Namespace,
    dataset: Optional[Stage2ROIDataset] = None,
    loader: Optional[DataLoader] = None,
) -> List[Dict[str, Any]]:
    """Chạy đánh giá lát cắt mật độ cho danh sách checkpoint và in báo cáo."""
    if args.split == "test" and not args.allow_test:
        raise ValueError("Chặn chạy trên tập test theo experiment_rules.md; truyền --allow-test nếu đã chốt đóng băng.")

    checkpoints = list(args.checkpoint)
    if not checkpoints and not args.checkpoints_dir:
        checkpoints = ["runs/S2-08/best.pt"]

    ckpt_paths = _discover_checkpoints(checkpoints, args.checkpoints_dir)
    device = get_device(args.device)

    if dataset is None:
        split_dir = Path(args.processed_dir) / args.split
        dataset = Stage2ROIDataset(root_dir=str(split_dir), img_size=DEFAULT_IMG_SIZE)
    if loader is None:
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
            pin_memory=False,
        )

    sample_paths = [p for p, _ in dataset.samples]

    summaries: List[Dict[str, Any]] = []
    for ckpt_path in ckpt_paths:
        model, resolved_arch = detect_and_load_checkpoint(ckpt_path, arch=args.arch, device=device)
        logits, targets = collect_logits(model, loader, device)
        temperature = fit_temperature(logits, targets) if args.calibrate_temp else 1.0
        evaluation = evaluate_slices(
            logits=logits,
            targets=targets,
            sample_paths=sample_paths,
            taus=args.tau,
            temperature=temperature,
            crowded_min_rois=args.crowded_min_rois,
        )
        entry: Dict[str, Any] = {
            "name": ckpt_path.parent.name if ckpt_path.name == "best.pt" else ckpt_path.stem,
            "checkpoint": str(ckpt_path),
            "arch": resolved_arch,
            "split": args.split,
            "evaluation": evaluation,
        }
        summaries.append(entry)
        print(format_slice_report(entry))
        print()

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        print(f"Đã ghi JSON: {out_json}")

    return summaries


def main(argv: Optional[Sequence[str]] = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    run_slice_eval_cli(parse_args(argv))


if __name__ == "__main__":
    main()
