"""Evaluate both SafePool stages on full images from the clean Group Split."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from scripts.prepare_roi_dataset import DEFAULT_PAD_RATIO, get_label_path_for_image, parse_yolo_label
from src.datasets.stage1_dataset import DEFAULT_MANIFEST_PATH, ROOT_DIR, Stage1Dataset
from src.metrics import CLASS_NAMES, DROWNING_CLASS, NUM_CLASSES, safe_div

from .inference import STAGE1_PATH, STAGE2_PATH, TwoStagePipeline
from .matching import (
    UNMATCHED,
    BoxDiagnostics,
    confusion_from_matches,
    greedy_matches,
    image_geometry,
)


def match_image(predictions, ground_truth: list, iou_threshold: float) -> np.ndarray:
    """Match geometry before scoring class labels, with one match per box."""
    ious, gt_labels = image_geometry(predictions, ground_truth)
    matches = greedy_matches(ious, predictions.person_scores, iou_threshold)
    return confusion_from_matches(matches, predictions.labels, gt_labels)


def summarize_quality(matrix: np.ndarray) -> dict:
    support = matrix[:NUM_CLASSES].sum(axis=1)
    correct = matrix.diagonal()[:NUM_CLASSES]
    misses = matrix[:NUM_CLASSES, UNMATCHED]
    wrong_class = support - correct - misses
    precision = safe_div(correct, matrix[:, :NUM_CLASSES].sum(axis=0))
    recall = safe_div(correct, support)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "drowning_recall": float(recall[DROWNING_CLASS]),
        "macro_f1": float(f1[support > 0].mean()) if support.any() else 0.0,
        "stage1_person_recall_at_operating_point": safe_div(support.sum() - misses.sum(), support.sum()),
        "per_class": {
            name: {
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "missed_by_stage1": int(misses[i]),
                "misclassified_by_stage2": int(wrong_class[i]),
            }
            for i, name in CLASS_NAMES.items()
        },
        "confusion_matrix": matrix.tolist(),
        "truth_rows": [*CLASS_NAMES.values(), "Unmatched prediction"],
        "prediction_columns": [*CLASS_NAMES.values(), "Unmatched ground truth"],
    }


def evaluate(args, pipeline: TwoStagePipeline) -> dict:
    dataset = Stage1Dataset(args.manifest, split=args.split)
    entries = dataset.entries[:args.limit]
    if not entries:
        raise ValueError(f"Split is empty: {args.split}")

    matrix = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)
    diagnostics = BoxDiagnostics(args.iou_threshold) if args.box_diagnostics else None
    timings_ms = []
    negative_images = false_alarm_images = 0
    for index, entry in enumerate(entries):
        image_path = dataset.resolve_project_path(entry["image_path"])
        label_path = Path(get_label_path_for_image(str(image_path)))
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing original behavior labels: {label_path}")
        ground_truth = parse_yolo_label(str(label_path))
        with Image.open(image_path) as image:
            image.load()
            if index == 0:
                for _ in range(args.warmup):
                    pipeline.predict(image)
            start = perf_counter()
            predictions = pipeline.predict(image)
            timings_ms.append((perf_counter() - start) * 1000)

        if diagnostics is None:
            image_matrix = match_image(predictions, ground_truth, args.iou_threshold)
        else:
            image_matrix = diagnostics.update(predictions, ground_truth, entry["image_path"])
        matrix += image_matrix
        if image_matrix[DROWNING_CLASS].sum() == 0:
            negative_images += 1
            false_alarm_images += int(image_matrix[:, DROWNING_CLASS].sum() > 0)
        if (index + 1) % 100 == 0:
            print(f"Evaluated {index + 1}/{len(entries)} images", file=sys.stderr)

    quality = summarize_quality(matrix)
    matched_false_alarms = matrix[:NUM_CLASSES, DROWNING_CLASS].sum() - matrix[DROWNING_CLASS, DROWNING_CLASS]
    unmatched_false_alarms = matrix[UNMATCHED, DROWNING_CLASS]
    negative_people = matrix[:NUM_CLASSES].sum() - matrix[DROWNING_CLASS].sum()
    quality["false_alarms"] = {
        "on_matched_non_drowning_people": int(matched_false_alarms),
        "on_unmatched_boxes": int(unmatched_false_alarms),
        "far_non_drowning_people": safe_div(matched_false_alarms, negative_people),
        "no_drowning_images": negative_images,
        "no_drowning_images_with_alarm": false_alarm_images,
        "far_no_drowning_images": safe_div(false_alarm_images, negative_images),
    }
    report = {
        "split": args.split,
        "manifest": str(args.manifest.resolve()),
        "images": len(entries),
        "full_split": len(entries) == len(dataset),
        "checkpoints": {"stage1": str(STAGE1_PATH), "stage2": str(STAGE2_PATH)},
        "config": {
            "stage1_arch": pipeline.arch,
            "center_scale": pipeline.center_scale,
            "scale_logit_shifts": pipeline.logit_shifts,
            "device": str(pipeline.device),
            "cpu_threads": args.cpu_threads if pipeline.device.type == "cpu" else None,
            "score_threshold": args.score_threshold,
            "iou_threshold": args.iou_threshold,
            "nms": args.nms,
            "roi_padding_per_side": DEFAULT_PAD_RATIO,
            "warmup_repetitions": args.warmup,
        },
        "quality": quality,
        "performance": {
            "scope": "Image preprocessing, both stages, NMS and ROI crops; excludes disk I/O and metric matching",
            "mean_latency_ms": float(np.mean(timings_ms)),
            "p50_latency_ms": float(np.percentile(timings_ms, 50)),
            "p95_latency_ms": float(np.percentile(timings_ms, 95)),
            "inference_fps": safe_div(1000 * len(entries), sum(timings_ms)),
            "mean_rois_per_image": safe_div(matrix[:, :NUM_CLASSES].sum(), len(entries)),
        },
    }
    if diagnostics is not None:
        report["box_diagnostics"] = diagnostics.report()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--nms", choices=("nms", "soft_nms"), default="nms")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed repetitions on the first image")
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Limit images for a smoke test")
    parser.add_argument("--output", type=Path, help="Override the JSON report path")
    parser.add_argument("--box-diagnostics", action="store_true",
                        help="Analyze duplicate boxes, relaxed IoU and optimal matching")
    args = parser.parse_args()
    if not 0 <= args.score_threshold <= 1 or not 0 < args.iou_threshold <= 1:
        parser.error("Expected score threshold in [0, 1] and IoU threshold in (0, 1]")
    if args.box_diagnostics and args.iou_threshold <= 0.25:
        parser.error("Box diagnostics require a main IoU threshold above 0.25")
    if args.warmup < 0 or args.cpu_threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Expected nonnegative warm-up and positive CPU thread count and image limit")
    torch.set_num_threads(args.cpu_threads)
    try:
        pipeline = TwoStagePipeline(args.device, args.score_threshold, args.nms)
        checkpoint_hashes = {}
        for stage, path in (("stage1", STAGE1_PATH), ("stage2", STAGE2_PATH)):
            with path.open("rb") as checkpoint_file:
                checkpoint_hashes[stage] = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
        report = evaluate(args, pipeline)
        report["checkpoint_sha256"] = checkpoint_hashes
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")

    suffix = "_box_diagnostics" if args.box_diagnostics else ""
    if args.limit is not None:
        suffix += "_smoke"
    output = args.output or ROOT_DIR / "runs" / "pipeline" / f"{args.split}{suffix}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2)
    output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Report written to {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
