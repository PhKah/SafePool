"""Quét ngưỡng quyết định P(Drowning) >= tau trên valid (và Temperature Scaling) cho mọi checkpoint Stage 2.

Dùng được ngay cho toàn bộ checkpoint hiện có (Stage2Baseline, GhostNetSmall, GhostNetMedium,
GhostNetLarge, GhostNetV2) mà không cần sửa hay train lại mô hình:

    python -m src.eval_threshold_sweep \
        --checkpoints-dir "c:\\Users\\PC\\Downloads\\ghostnet_experiments_all_results (1)" \
        --calibrate-temp \
        --out-json runs/threshold_sweep_valid.json

Hoặc kiểm tra riêng 1–2 checkpoint:
    python -m src.eval_threshold_sweep \
        --checkpoint path/to/medium_03_ls_002_s42/best.pt \
        --checkpoint path/to/medium_05_cw_smoothed_s42/best.pt \
        --calibrate-temp
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.datasets.stage2_dataset import get_stage2_dataloaders
from src.engine.trainer import get_device
from src.metrics import DROWNING_CLASS, compute_classification_metrics
from src.models.stage2_GhostNetLarge import Stage2GhostNetLarge
from src.models.stage2_GhostNetMedium import Stage2GhostNetMedium
from src.models.stage2_GhostNetSmall import Stage2GhostNet
from src.models.stage2_GhostNetV2 import Stage2GhostNetV2
from src.models.stage2_baseline import Stage2Baseline

SELECT_W = {"recall": 0.65, "far": 0.20, "f1": 0.15}
FAR_IDEAL = 0.10
FAR_TARGET = 0.15
FAR_MAX = 0.25


def to_unit_ratio_once(value: float, name: str, input_unit: str = "ratio") -> float:
    """Chuẩn hóa metric về [0.0, 1.0] đúng một lần."""
    v = float(value)
    if input_unit == "ratio":
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"{name} với input_unit='ratio' phải nằm trong [0.0, 1.0], nhận: {v}")
        return v
    if input_unit == "percent":
        if not (0.0 <= v <= 100.0):
            raise ValueError(f"{name} với input_unit='percent' phải nằm trong [0.0, 100.0], nhận: {v}")
        return v / 100.0
    raise ValueError(f"input_unit không hợp lệ: {input_unit!r}. Hợp lệ: 'ratio', 'percent'.")


def compute_far_score(far: float) -> float:
    if far <= 0.10:
        return 1.0
    if far <= 0.15:
        return 1.0 - 0.10 * (far - 0.10) / 0.05
    if far <= 0.25:
        return 0.90 * (0.25 - far) / 0.10
    return -3.0 * (far - 0.25)


def compute_selection_score(metrics: Dict[str, Any], input_unit: str = "ratio") -> Dict[str, float]:
    """Tính selection_score trên [0.0, 1.0]: 0.65*DR + 0.20*far_score + 0.15*MacroF1."""
    dr = to_unit_ratio_once(metrics["drowning_recall"], "drowning_recall", input_unit=input_unit)
    f1 = to_unit_ratio_once(metrics["macro_f1"], "macro_f1", input_unit=input_unit)
    far_ratio = to_unit_ratio_once(metrics["far"], "far", input_unit=input_unit)
    far_score = compute_far_score(far_ratio)
    total = SELECT_W["recall"] * dr + SELECT_W["far"] * far_score + SELECT_W["f1"] * f1
    return {
        "selection_score": float(total),
        "far_score": float(far_score),
        "drowning_recall": float(dr),
        "macro_f1": float(f1),
        "far": float(far_ratio),
    }


def predict_with_drowning_threshold(probs: np.ndarray, tau_drown: float) -> np.ndarray:
    """Quy tắc ưu tiên an toàn: P(Drowning) >= tau_drown -> lớp 0, ngược lại argmax lớp {1, 2}."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 3:
        raise ValueError(f"probs phải có shape (N, 3), nhận {probs_arr.shape}")
    preds = 1 + np.argmax(probs_arr[:, 1:], axis=1)
    preds[probs_arr[:, DROWNING_CLASS] >= float(tau_drown)] = DROWNING_CLASS
    return preds.astype(np.int64)


def fit_temperature(
    logits: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    t_min: float = 0.25,
    t_max: float = 5.0,
) -> float:
    """Tìm T > 0 tối thiểu hóa NLL (Cross-Entropy) trên logits bằng grid search 2 tầng ổn định."""
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    targets_t = torch.as_tensor(targets, dtype=torch.long).view(-1)
    if logits_t.ndim != 2 or logits_t.shape[0] != targets_t.shape[0]:
        raise ValueError(f"Shape logits {tuple(logits_t.shape)} không khớp targets {tuple(targets_t.shape)}")

    log_lo, log_hi = math.log(t_min), math.log(t_max)
    best_t, best_nll = 1.0, float("inf")
    for steps in (200, 200):
        grid = np.linspace(log_lo, log_hi, steps)
        for lg in grid:
            t = math.exp(float(lg))
            nll = float(F.cross_entropy(logits_t / t, targets_t).item())
            if nll < best_nll:
                best_nll = nll
                best_t = t
        half_span = (log_hi - log_lo) / 10.0
        best_log = math.log(best_t)
        log_lo = max(math.log(t_min), best_log - half_span)
        log_hi = min(math.log(t_max), best_log + half_span)
    return float(best_t)


def _metrics_row(targets_np: np.ndarray, preds_np: np.ndarray, tau: Optional[float]) -> Dict[str, Any]:
    m = compute_classification_metrics(targets_np, preds_np)
    sc = compute_selection_score(m, input_unit="ratio")
    return {
        "tau_drown": None if tau is None else round(float(tau), 4),
        "drowning_recall": m["drowning_recall"],
        "far": m["far"],
        "macro_f1": m["macro_f1"],
        "person_out_of_water_recall": m["recall"][1],
        "swimming_recall": m["recall"][2],
        "far_score": sc["far_score"],
        "selection_score": sc["selection_score"],
        "confusion_matrix": m["confusion_matrix"],
    }


def sweep_drowning_thresholds(
    logits: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    thresholds: Optional[Sequence[float]] = None,
    temperature: float = 1.0,
    far_caps: Sequence[float] = (0.10, 0.12, 0.14, 0.15),
) -> Dict[str, Any]:
    """Quét tau_drown trên logits, trả baseline argmax, điểm tối ưu theo selection_score và theo trần FAR."""
    if temperature <= 0.0:
        raise ValueError(f"temperature phải > 0, nhận: {temperature}")
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    targets_np = torch.as_tensor(targets, dtype=torch.long).view(-1).cpu().numpy()
    probs_np = F.softmax(logits_t / float(temperature), dim=1).cpu().numpy()

    argmax_preds = np.argmax(probs_np, axis=1)
    argmax_row = _metrics_row(targets_np, argmax_preds, tau=None)

    if thresholds is None:
        thresholds = [round(float(x), 4) for x in np.arange(0.15, 0.651, 0.01)]

    curve: List[Dict[str, Any]] = []
    for tau in thresholds:
        preds = predict_with_drowning_threshold(probs_np, float(tau))
        curve.append(_metrics_row(targets_np, preds, tau=float(tau)))

    best_sel = max(curve, key=lambda r: (r["selection_score"], r["drowning_recall"], -r["far"]))
    best_under_far_caps: Dict[str, Optional[Dict[str, Any]]] = {}
    for cap in far_caps:
        key = f"far_le_{int(round(cap * 100))}"
        eligible = [r for r in curve if r["far"] <= float(cap) + 1e-12]
        if eligible:
            best_under_far_caps[key] = max(
                eligible,
                key=lambda r: (r["drowning_recall"], r["selection_score"], r["macro_f1"]),
            )
        else:
            best_under_far_caps[key] = None

    return {
        "temperature": float(temperature),
        "argmax": argmax_row,
        "best_selection_score": best_sel,
        "best_under_far_caps": best_under_far_caps,
        "curve": curve,
    }


def _unwrap_state_dict(raw_obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(raw_obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in raw_obj and isinstance(raw_obj[key], dict):
                return raw_obj[key]
        if all(isinstance(v, torch.Tensor) for v in raw_obj.values()):
            return raw_obj
    raise ValueError("Định dạng checkpoint không hợp lệ (không trích xuất được state_dict tensor).")


def _infer_ghost_widths(state: Dict[str, torch.Tensor]) -> Tuple[int, ...]:
    widths: List[int] = []
    idx = 0
    while f"features.{idx}.primary.0.weight" in state:
        p_out = int(state[f"features.{idx}.primary.0.weight"].shape[0])
        c_key = f"features.{idx}.cheap.0.weight"
        c_out = int(state[c_key].shape[0]) if c_key in state else 0
        widths.append(p_out + c_out)
        idx += 1
    if not widths:
        raise ValueError("Không suy ra được danh sách widths của GhostNet từ state_dict.")
    return tuple(widths)


def detect_and_load_checkpoint(
    ckpt_path: str | Path,
    arch: str = "auto",
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, str]:
    """Nạp checkpoint PyTorch và tự nhận diện kiến trúc Stage 2 tương ứng."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = _unwrap_state_dict(raw)

    resolved_arch = arch
    if resolved_arch == "auto":
        if "blocks.0.ghost1.primary.0.weight" in state:
            resolved_arch = "ghostnet_v2"
        elif "features.0.primary.0.weight" in state:
            fc_in = int(state["fc.weight"].shape[1])
            if fc_in == 96:
                resolved_arch = "ghostnet_small"
            elif fc_in == 240:
                resolved_arch = "ghostnet_medium"
            elif fc_in == 384:
                resolved_arch = "ghostnet_large"
            else:
                resolved_arch = "ghostnet_custom"
        elif "features.0.0.weight" in state:
            resolved_arch = "baseline"
        else:
            raise ValueError(f"Không nhận diện được kiến trúc từ khóa state_dict của {ckpt_path}")

    if resolved_arch == "ghostnet_v2":
        stem_c = int(state["stem.0.weight"].shape[0])
        head_c = int(state["conv_head.0.weight"].shape[0])
        model: nn.Module = Stage2GhostNetV2(stem_channels=stem_c, head_channels=head_c)
    elif resolved_arch == "ghostnet_small":
        model = Stage2GhostNet(widths=_infer_ghost_widths(state), width_mult=1.0)
    elif resolved_arch == "ghostnet_medium":
        model = Stage2GhostNetMedium(widths=_infer_ghost_widths(state))
    elif resolved_arch == "ghostnet_large":
        model = Stage2GhostNetLarge(widths=_infer_ghost_widths(state))
    elif resolved_arch == "ghostnet_custom":
        model = Stage2GhostNetMedium(widths=_infer_ghost_widths(state))
    elif resolved_arch == "baseline":
        model = Stage2Baseline()
    else:
        raise ValueError(f"Kiến trúc không hỗ trợ: {resolved_arch!r}")

    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model, resolved_arch


@torch.inference_mode()
def collect_logits(
    model: nn.Module,
    loader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chạy 1 lượt eval thu toàn bộ (logits_cpu, targets_cpu) để quét nhiều ngưỡng nhanh."""
    model.eval()
    logits_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits_list.append(model(inputs).detach().cpu())
        targets_list.append(targets.detach().cpu())
    if not logits_list:
        raise ValueError("DataLoader rỗng — không có mẫu nào để thu logits.")
    return torch.cat(logits_list, dim=0), torch.cat(targets_list, dim=0)


def _discover_checkpoints(checkpoints: Sequence[str], checkpoints_dir: Optional[str]) -> List[Path]:
    paths: List[Path] = [Path(p) for p in checkpoints]
    if checkpoints_dir:
        root = Path(checkpoints_dir)
        if not root.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục checkpoint: {root}")
        paths.extend(sorted(root.rglob("best.pt")))
    # Khử trùng giữ thứ tự
    unique: List[Path] = []
    seen = set()
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    if not unique:
        raise ValueError("Cần truyền ít nhất một --checkpoint hoặc --checkpoints-dir chứa best.pt.")
    return unique


def _format_cell(row: Optional[Dict[str, Any]]) -> str:
    if row is None:
        return "— (không đạt FAR)"
    tau_str = "argmax" if row["tau_drown"] is None else f"τ={row['tau_drown']:.2f}"
    return (
        f"{tau_str}: DR {row['drowning_recall']*100:.2f}% | "
        f"FAR {row['far']*100:.2f}% | F1 {row['macro_f1']*100:.2f}%"
    )


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Quét ngưỡng P(Drowning) >= tau trên valid cho các checkpoint Stage 2")
    ap.add_argument("--checkpoint", action="append", default=[], help="Đường dẫn tới file .pt (truyền nhiều lần được)")
    ap.add_argument("--checkpoints-dir", default=None, help="Thư mục gốc tự tìm các file best.pt")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--split", default="valid", choices=("valid", "test"))
    ap.add_argument("--allow-test", action="store_true", help="Bắt buộc bật nếu dùng --split test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument(
        "--arch",
        default="auto",
        choices=("auto", "baseline", "ghostnet_small", "ghostnet_medium", "ghostnet_large", "ghostnet_v2"),
    )
    ap.add_argument("--calibrate-temp", action="store_true", help="Bật Temperature Scaling trước khi quét ngưỡng")
    ap.add_argument("--tau-min", type=float, default=0.15)
    ap.add_argument("--tau-max", type=float, default=0.65)
    ap.add_argument("--tau-step", type=float, default=0.01)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-csv", default=None)
    return ap.parse_args(argv)


def run_sweep_cli(args: argparse.Namespace, loader=None) -> List[Dict[str, Any]]:
    if args.split == "test" and not args.allow_test:
        raise ValueError("Chặn chạy trên tập test theo experiment_rules.md; truyền --allow-test nếu đã chốt đóng băng.")

    ckpt_paths = _discover_checkpoints(args.checkpoint, args.checkpoints_dir)
    device = get_device(args.device)
    if loader is None:
        loaders = get_stage2_dataloaders(
            processed_dir=args.processed_dir,
            batch_size=args.batch_size,
            img_size=128,
            num_workers=args.num_workers,
            seed=42,
        )
        loader = loaders[args.split]

    n_steps = int(round((args.tau_max - args.tau_min) / args.tau_step)) + 1
    thresholds = [round(args.tau_min + i * args.tau_step, 4) for i in range(max(1, n_steps))]

    summaries: List[Dict[str, Any]] = []
    for ckpt_path in ckpt_paths:
        model, resolved_arch = detect_and_load_checkpoint(ckpt_path, arch=args.arch, device=device)
        logits, targets = collect_logits(model, loader, device)
        raw_sweep = sweep_drowning_thresholds(logits, targets, thresholds=thresholds, temperature=1.0)
        entry: Dict[str, Any] = {
            "name": ckpt_path.parent.name if ckpt_path.name == "best.pt" else ckpt_path.stem,
            "checkpoint": str(ckpt_path),
            "arch": resolved_arch,
            "split": args.split,
            "raw": raw_sweep,
        }
        if args.calibrate_temp:
            temp = fit_temperature(logits, targets)
            entry["calibrated"] = sweep_drowning_thresholds(
                logits, targets, thresholds=thresholds, temperature=temp
            )
        summaries.append(entry)

        active = entry["calibrated"] if args.calibrate_temp else entry["raw"]
        temp_note = f" (T={active['temperature']:.3f})" if args.calibrate_temp else ""
        print(f"\n=== {entry['name']} [{resolved_arch}]{temp_note} ===")
        print(f"  argmax          : {_format_cell(active['argmax'])}")
        print(f"  best score      : {_format_cell(active['best_selection_score'])}")
        for cap_key in ("far_le_10", "far_le_12", "far_le_14", "far_le_15"):
            print(f"  max DR ({cap_key}): {_format_cell(active['best_under_far_caps'][cap_key])}")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        print(f"\nĐã ghi JSON: {out_json}")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        rows: List[Dict[str, Any]] = []
        for entry in summaries:
            for mode in (("raw", "calibrated") if "calibrated" in entry else ("raw",)):
                for row in entry[mode]["curve"]:
                    rows.append(
                        {
                            "name": entry["name"],
                            "arch": entry["arch"],
                            "mode": mode,
                            "temperature": entry[mode]["temperature"],
                            "tau_drown": row["tau_drown"],
                            "drowning_recall": row["drowning_recall"],
                            "far": row["far"],
                            "macro_f1": row["macro_f1"],
                            "person_out_of_water_recall": row["person_out_of_water_recall"],
                            "swimming_recall": row["swimming_recall"],
                            "far_score": row["far_score"],
                            "selection_score": row["selection_score"],
                        }
                    )
        if rows:
            with open(out_csv, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Đã ghi CSV: {out_csv}")

    return summaries


def main(argv=None) -> None:
    run_sweep_cli(parse_args(argv))


if __name__ == "__main__":
    main()
