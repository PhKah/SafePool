#!/usr/bin/env python3
"""
scripts/diagnose_stage1_errors.py
=================================
Kiểm định thống kê cơ chế lỗi `E1` & `E2` cho các kiến trúc 1-Head `26×26` (`d1`, `d3_decoupled`):
  - E1a: Hệ số tương quan `Pearson r(obj_score, actual_IoU)` trên các ô tâm GT.
  - E1b: Số ca `poor_loc` (`0.25 <= IoU < 0.50`) bị `NMS Rank Inversion` xóa nhầm hộp `IoU >= 0.50, score >= 0.25`.
  - E1c: Trung vị tỷ số diện tích `Area_pred / Area_GT` và tỷ lệ hộp phình `> 1.40x` trên nhóm `poor_loc`.
  - E2 : Recall trên nhóm hộp chạm mép ảnh (`Image-Border GT`) so với hộp bên trong kèm kiểm định Z-test.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.stage1_dataset import DEFAULT_MANIFEST_PATH, Stage1Dataset, stage1_collate_fn
from src.engine.trainer import get_device, set_seed
from src.metrics import box_iou_xyxy
from src.models.stage1_baseline import Stage1BaselineD1, decode_center_offsets, decode_stage1_outputs
from src.models.stage1_decoupled import DECOUPLED_ARCH_REGISTRY, ScaleGatedDualScaleConvBNSiLUReplicate
from src.utils.edge_profiler import targets_yolo_to_xyxy


def two_prop_ztest(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    denom = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-12))
    z = (p1 - p2) / denom
    return z, math.erfc(abs(z) / math.sqrt(2.0))


def decode_full_grid(raw_preds: torch.Tensor, center_scale: float = 2.0) -> tuple[torch.Tensor, torch.Tensor]:
    bs, channels, gh, gw = raw_preds.shape
    scores_all = torch.sigmoid(raw_preds[:, 0])
    if channels >= 6:
        scores_all = scores_all * torch.sigmoid(raw_preds[:, 5])
    scores = scores_all.reshape(bs, -1)
    box_sig = torch.sigmoid(raw_preds[:, 1:5]).permute(0, 2, 3, 1)
    gy, gx = torch.meshgrid(
        torch.arange(gh, device=raw_preds.device, dtype=raw_preds.dtype),
        torch.arange(gw, device=raw_preds.device, dtype=raw_preds.dtype),
        indexing="ij",
    )
    offsets = decode_center_offsets(box_sig[..., :2], center_scale=center_scale)
    cx = (gx + offsets[..., 0]) / gw
    cy = (gy + offsets[..., 1]) / gh
    bw = box_sig[..., 2].clamp_min(1e-4)
    bh = box_sig[..., 3].clamp_min(1e-4)
    xyxy = torch.stack((cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh), dim=-1).clamp(0.0, 1.0)
    return xyxy.reshape(bs, -1, 4), scores


def run_stage1_mechanism_diagnosis(
    checkpoint_path: Path,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    arch: str = "auto",
    score_thr: float = 0.25,
    seed: int = 42,
    device_pref: str = "auto",
    max_batches: int | None = None,
    out_json: Path | None = None,
) -> Dict[str, object]:
    set_seed(seed)
    device = get_device(device_pref)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    resolved_arch = cfg.get("arch", "d1") if arch == "auto" else arch
    loss_type = cfg.get("loss_type", "baseline")
    center_scale = float(cfg.get("center_scale", 2.0 if loss_type in {"iou_aware", "iou_branch"} else 1.0))

    if resolved_arch == "d1":
        model: torch.nn.Module = Stage1BaselineD1().to(device)
    elif resolved_arch in DECOUPLED_ARCH_REGISTRY:
        model = DECOUPLED_ARCH_REGISTRY[resolved_arch]().to(device)
    else:
        raise ValueError(
            "diagnose_stage1_errors chỉ hỗ trợ kiến trúc 1-Head "
            f"('d1', {', '.join(repr(k) for k in DECOUPLED_ARCH_REGISTRY)}), nhận: {resolved_arch}"
        )

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    valid_ds = Stage1Dataset(manifest_path=manifest_path, split="valid")
    if max_batches is not None:
        valid_ds.entries = valid_ds.entries[: 32 * max_batches]
    loader = DataLoader(valid_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=stage1_collate_fn)

    pos_cell_ious: list[float] = []
    pos_cell_scores: list[float] = []
    pos_cell_pred_ious: list[float] = []
    poor_loc_area_ratios: list[float] = []
    poor_loc_fix_wh: list[bool] = []
    n_poor_loc = 0
    killed_by_nms_rank_inversion = 0
    killed_by_topk = 0
    border_hit, border_tot = 0, 0
    interior_hit, interior_tot = 0, 0
    xlarge_hit, xlarge_tot = 0, 0

    gate_wide_by_bucket: Dict[str, list[float]] = {"Small": [], "Medium": [], "Large": [], "XLarge": []}
    captured_gate_wide: list[torch.Tensor] = []
    gate_hooks = []
    if hasattr(model, "reg_stem"):
        for mod in model.reg_stem:
            if isinstance(mod, ScaleGatedDualScaleConvBNSiLUReplicate):
                gate_hooks.append(
                    mod.scale_gate.register_forward_hook(
                        lambda _m, _inp, out: captured_gate_wide.append((2.0 * torch.softmax(out, dim=1))[:, 1].detach().cpu())
                    )
                )

    try:
        with torch.inference_mode():
            for images, targets in loader:
                captured_gate_wide.clear()
                raw_out = model(images.to(device))
                batch_gate_wide = torch.stack(captured_gate_wide, dim=0).mean(dim=0).numpy() if captured_gate_wide else None
                has_iou_branch = raw_out.shape[1] >= 6
                grid_boxes, grid_scores = decode_full_grid(raw_out, center_scale=center_scale)
                grid_pred_iou = raw_out[:, 5].sigmoid().reshape(raw_out.shape[0], -1) if has_iou_branch else None
                decoded = decode_stage1_outputs(
                    raw_out, score_thr=0.05, top_k=100, nms_iou_thr=0.50, nms_type="nms", center_scale=center_scale
                )

                for b_i, t_yolo in enumerate(targets):
                    t_xyxy = targets_yolo_to_xyxy([t_yolo])[0]["boxes"]
                    num_gt = len(t_xyxy)
                    if num_gt == 0:
                        continue

                    gb = grid_boxes[b_i].cpu().numpy()
                    gs = grid_scores[b_i].cpu().numpy()
                    gpiou = grid_pred_iou[b_i].cpu().numpy() if grid_pred_iou is not None else None
                    pb_all = decoded[b_i]["boxes"]
                    ps_all = decoded[b_i]["scores"]
                    keep = ps_all >= score_thr
                    pb = pb_all[keep]
                    ps = ps_all[keep]

                    matched_gt: set[int] = set()
                    if len(pb) > 0:
                        imat = box_iou_xyxy(pb, t_xyxy)
                        for pi in np.argsort(-ps, kind="stable"):
                            best_gi, best_v = -1, 0.0
                            for gi in range(num_gt):
                                if gi not in matched_gt and imat[pi, gi] >= 0.50 and imat[pi, gi] > best_v:
                                    best_v, best_gi = float(imat[pi, gi]), gi
                            if best_gi >= 0:
                                matched_gt.add(best_gi)

                    raw_imat = box_iou_xyxy(gb, t_xyxy)
                    for gi in range(num_gt):
                        _, cx, cy, bw, bh = [float(x) for x in t_yolo[gi]]
                        x1, y1, x2, y2 = [float(x) for x in t_xyxy[gi]]
                        is_border = (x1 <= 0.01) or (y1 <= 0.01) or (x2 >= 0.99) or (y2 >= 0.99)
                        cell_y, cell_x = min(int(cy * 26.0), 25), min(int(cx * 26.0), 25)
                        cell_idx = cell_y * 26 + cell_x
                        if batch_gate_wide is not None:
                            side_px = math.sqrt(max((bw * 416.0) * (bh * 416.0), 0.0))
                            b_name = "Small" if side_px < 32.0 else "Medium" if side_px < 96.0 else "Large" if side_px < 160.0 else "XLarge"
                            gate_wide_by_bucket[b_name].append(float(batch_gate_wide[b_i, cell_y, cell_x]))
                        pos_cell_ious.append(float(raw_imat[cell_idx, gi]))
                        pos_cell_scores.append(float(gs[cell_idx]))
                        if gpiou is not None:
                            pos_cell_pred_ious.append(float(gpiou[cell_idx]))

                        is_hit = gi in matched_gt
                        if (bw * 416.0) * (bh * 416.0) >= 160.0 * 160.0:
                            xlarge_tot += 1
                            xlarge_hit += int(is_hit)
                        if is_border:
                            border_tot += 1
                            border_hit += int(is_hit)
                        else:
                            interior_tot += 1
                            interior_hit += int(is_hit)

                        if is_hit:
                            continue

                        ious_post = box_iou_xyxy(pb, t_xyxy[gi : gi + 1]).squeeze(1) if len(pb) > 0 else np.zeros(0)
                        max_post = float(ious_post.max()) if len(ious_post) > 0 else 0.0
                        if max_post < 0.25:
                            continue

                        n_poor_loc += 1
                        best_pi = int(ious_post.argmax())
                        best_pb = pb[best_pi]
                        pw = max(1e-5, float(best_pb[2] - best_pb[0]))
                        ph = max(1e-5, float(best_pb[3] - best_pb[1]))
                        pcx = 0.5 * float(best_pb[0] + best_pb[2])
                        pcy = 0.5 * float(best_pb[1] + best_pb[3])
                        poor_loc_area_ratios.append((pw * ph) / max(bw * bh, 1e-6))

                        cf_wh = np.array([[pcx - 0.5 * bw, pcy - 0.5 * bh, pcx + 0.5 * bw, pcy + 0.5 * bh]])
                        poor_loc_fix_wh.append(bool(box_iou_xyxy(cf_wh, t_xyxy[gi : gi + 1])[0, 0] >= 0.50))

                        cand_mask = (gs >= score_thr) & (raw_imat[:, gi] >= 0.50)
                        if cand_mask.any():
                            top100_thr = float(np.sort(gs)[-100]) if len(gs) >= 100 else 0.0
                            if float(gs[cand_mask].max()) < top100_thr:
                                killed_by_topk += 1
                            else:
                                killed_by_nms_rank_inversion += 1
    finally:
        for h in gate_hooks:
            h.remove()

    pearson_r = float(np.corrcoef(pos_cell_ious, pos_cell_scores)[0, 1]) if len(pos_cell_ious) > 1 else 0.0
    pred_iou_r = (
        float(np.corrcoef(pos_cell_ious, pos_cell_pred_ious)[0, 1]) if len(pos_cell_pred_ious) > 1 else None
    )
    area_arr = np.asarray(poor_loc_area_ratios, dtype=np.float64)
    z_bord, p_bord = two_prop_ztest(border_hit, border_tot, interior_hit, interior_tot)

    result: Dict[str, object] = {
        "arch": resolved_arch,
        "center_scale": center_scale,
        "E1_score_iou_pearson_r": round(pearson_r, 4),
        "E1_pred_iou_branch_pearson_r": round(pred_iou_r, 4) if pred_iou_r is not None else None,
        "E1_poor_loc_count": n_poor_loc,
        "E1_nms_rank_inversion_killed": killed_by_nms_rank_inversion,
        "E1_topk_killed": killed_by_topk,
        "E1_median_poor_loc_area_ratio": round(float(np.median(area_arr)), 3) if len(area_arr) else 0.0,
        "E1_pct_oversized_gt_140": round(float((area_arr > 1.40).mean()) * 100.0, 2) if len(area_arr) else 0.0,
        "E1_pct_cured_by_fixing_wh": round(float(np.mean(poor_loc_fix_wh)) * 100.0, 2) if poor_loc_fix_wh else 0.0,
        "E2_border_recall": round(border_hit / max(border_tot, 1) * 100.0, 2),
        "E2_border_matched": f"{border_hit}/{border_tot}",
        "E2_interior_recall": round(interior_hit / max(interior_tot, 1) * 100.0, 2),
        "E2_z_stat": round(z_bord, 3),
        "E2_p_value": round(p_bord, 6),
        "XLarge_ge160_recall": round(xlarge_hit / max(xlarge_tot, 1) * 100.0, 2),
        "XLarge_ge160_matched": f"{xlarge_hit}/{xlarge_tot}",
        "scale_gate_wide_mean_by_bucket": (
            {k: round(float(np.mean(v)), 4) for k, v in gate_wide_by_bucket.items() if v}
            if any(gate_wide_by_bucket.values())
            else None
        ),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm định thống kê cơ chế lỗi E1, E2 & XLarge trên Stage 1")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--arch",
        choices=["auto", "d1", "d3_decoupled", "d3_multiscale", "d3_scale_gated", "d3_multiscale_iou"],
        default="auto",
    )
    parser.add_argument("--score-thr", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_stage1_mechanism_diagnosis(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        arch=args.arch,
        score_thr=args.score_thr,
        seed=args.seed,
        device_pref=args.device,
        max_batches=args.max_batches,
        out_json=args.out_json,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
