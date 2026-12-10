# Unit test (pytest): python -m pytest tests/test_eval_stage2_slices.py -q
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.eval_stage2_slices import (
    build_density_slice_masks,
    evaluate_slices,
    extract_source_frame_id,
    format_confusion_matrix,
    format_slice_report,
    parse_args,
    run_slice_eval_cli,
)
from src.models.stage2_GhostNetV2 import Stage2GhostNetV2


def test_extract_source_frame_id_handles_roboflow_names_and_invalid():
    assert (
        extract_source_frame_id("data/processed/valid/0/130294_jpg.rf.aaf2e28b_roi0.jpg")
        == "130294_jpg.rf.aaf2e28b"
    )
    assert (
        extract_source_frame_id("-Clipchamp-_mp4-35_jpg.rf.123abc_roi12.jpg")
        == "-Clipchamp-_mp4-35_jpg.rf.123abc"
    )
    assert extract_source_frame_id("frame_roi_1_roi0.png") == "frame_roi_1"

    with pytest.raises(ValueError):
        extract_source_frame_id("invalid_filename.jpg")


def test_build_density_slice_masks_counts_frames_and_rois():
    paths = [
        "valid/0/frameA_roi0.jpg",
        "valid/2/frameA_roi1.jpg",
        "valid/0/frameB_roi0.jpg",
        "valid/0/frameC_roi0.jpg",
        "valid/1/frameC_roi1.jpg",
        "valid/2/frameC_roi2.jpg",
    ]
    res = build_density_slice_masks(paths, crowded_min_rois=3)
    assert res["sparse_key"] == "sparse_1_2_rois"
    assert res["crowded_key"] == "crowded_ge3_rois"

    masks = res["masks"]
    assert masks["overall"].tolist() == [True] * 6
    assert masks["sparse_1_2_rois"].tolist() == [True, True, True, False, False, False]
    assert masks["crowded_ge3_rois"].tolist() == [False, False, False, True, True, True]
    assert not np.any(masks["sparse_1_2_rois"] & masks["crowded_ge3_rois"])

    stats = res["stats"]
    assert stats["overall"] == {"num_rois": 6, "num_frames": 3, "avg_rois_per_frame": 2.0}
    assert stats["sparse_1_2_rois"] == {"num_rois": 3, "num_frames": 2, "avg_rois_per_frame": 1.5}
    assert stats["crowded_ge3_rois"] == {"num_rois": 3, "num_frames": 1, "avg_rois_per_frame": 3.0}


def test_evaluate_slices_exact_metrics_additivity_and_threshold():
    # Sparse (frameA: 2 ROIs, frameB: 1 ROI):
    #   idx 0: true=0, probs=[0.90, 0.05, 0.05] -> argmax=0, tau=0.39 -> 0
    #   idx 1: true=0, probs=[0.42, 0.08, 0.50] -> argmax=2 (D->S), tau=0.39 -> 0
    #   idx 2: true=2, probs=[0.10, 0.10, 0.80] -> argmax=2, tau=0.39 -> 2
    # Crowded (frameC: 3 ROIs):
    #   idx 3: true=0, probs=[0.30, 0.10, 0.60] -> argmax=2 (D->S), tau=0.39 -> 2 (D->S)
    #   idx 4: true=1, probs=[0.05, 0.90, 0.05] -> argmax=1, tau=0.39 -> 1
    #   idx 5: true=2, probs=[0.45, 0.05, 0.50] -> argmax=2, tau=0.39 -> 0 (S->D)
    paths = [
        "valid/0/frameA_roi0.jpg",
        "valid/0/frameA_roi1.jpg",
        "valid/2/frameB_roi0.jpg",
        "valid/0/frameC_roi0.jpg",
        "valid/1/frameC_roi1.jpg",
        "valid/2/frameC_roi2.jpg",
    ]
    probs = torch.tensor(
        [
            [0.90, 0.05, 0.05],
            [0.42, 0.08, 0.50],
            [0.10, 0.10, 0.80],
            [0.30, 0.10, 0.60],
            [0.05, 0.90, 0.05],
            [0.45, 0.05, 0.50],
        ],
        dtype=torch.float32,
    )
    logits = torch.log(probs)
    targets = torch.tensor([0, 0, 2, 0, 1, 2], dtype=torch.long)

    out = evaluate_slices(logits, targets, paths, taus=[0.39], temperature=1.0)
    assert set(out["operating_points"]) == {"argmax", "tau=0.39"}

    argmax_slices = out["operating_points"]["argmax"]["slices"]
    cm_all = np.array(argmax_slices["overall"]["confusion_matrix"])
    cm_sp = np.array(argmax_slices["sparse_1_2_rois"]["confusion_matrix"])
    cm_cr = np.array(argmax_slices["crowded_ge3_rois"]["confusion_matrix"])
    assert np.array_equal(cm_sp + cm_cr, cm_all)

    # Sparse argmax: true=[0,0,2], pred=[0,2,2] -> DR=0.5, FAR=0.0
    assert argmax_slices["sparse_1_2_rois"]["drowning_recall"] == pytest.approx(0.5)
    assert argmax_slices["sparse_1_2_rois"]["far"] == pytest.approx(0.0)
    assert argmax_slices["sparse_1_2_rois"]["fn_breakdown"] == {
        "fn_drowning_total": 1,
        "fn_drowning_to_oow": 0,
        "fn_drowning_to_swimming": 1,
    }

    # Crowded argmax: true=[0,1,2], pred=[2,1,2] -> DR=0.0, FAR=0.0
    assert argmax_slices["crowded_ge3_rois"]["drowning_recall"] == pytest.approx(0.0)
    assert argmax_slices["crowded_ge3_rois"]["far"] == pytest.approx(0.0)
    assert out["operating_points"]["argmax"]["crowded_minus_sparse_dr"] == pytest.approx(-0.5)

    # tau=0.39: sparse idx 1 flips to 0 -> DR=1.0; crowded idx 5 flips to 0 (S->D) -> FAR=0.5
    tau_slices = out["operating_points"]["tau=0.39"]["slices"]
    assert tau_slices["sparse_1_2_rois"]["drowning_recall"] == pytest.approx(1.0)
    assert tau_slices["crowded_ge3_rois"]["fp_breakdown"] == {
        "fp_drowning_total": 1,
        "fp_oow_to_drowning": 0,
        "fp_swimming_to_drowning": 1,
    }
    assert tau_slices["crowded_ge3_rois"]["far"] == pytest.approx(0.5)


def test_format_confusion_matrix_contains_counts_pct_and_summary():
    cm = [[1775, 6, 218], [9, 93, 16], [68, 2, 800]]
    text = format_confusion_matrix(cm, title="Test CM")
    assert "Test CM" in text
    assert "0: Drowning" in text
    assert "1: Person out of water" in text
    assert "2: Swimming" in text
    assert "1775 ( 88.8%)" in text
    assert "FN Drowning: 224 (D->S: 218, D->O: 6)" in text
    assert "FP Drowning: 77 (S->D: 68, O->D: 9)" in text


def _write_dummy_rgb(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((32, 32, 3), value, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_run_slice_eval_cli_end_to_end_and_test_guard(tmp_path):
    processed_dir = tmp_path / "processed"
    valid_dir = processed_dir / "valid"
    # frame1 (sparse: 2 ROIs), frame2 (crowded: 3 ROIs)
    _write_dummy_rgb(valid_dir / "0" / "frame1_roi0.jpg", 20)
    _write_dummy_rgb(valid_dir / "2" / "frame1_roi1.jpg", 80)
    _write_dummy_rgb(valid_dir / "0" / "frame2_roi0.jpg", 30)
    _write_dummy_rgb(valid_dir / "1" / "frame2_roi1.jpg", 140)
    _write_dummy_rgb(valid_dir / "2" / "frame2_roi2.jpg", 200)

    ckpt_path = tmp_path / "S2-08" / "best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(Stage2GhostNetV2().state_dict(), ckpt_path)

    out_json = tmp_path / "slices.json"
    args = parse_args([
        "--checkpoint", str(ckpt_path),
        "--processed-dir", str(processed_dir),
        "--split", "valid",
        "--tau", "0.39",
        "--device", "cpu",
        "--out-json", str(out_json),
    ])
    summaries = run_slice_eval_cli(args)
    assert len(summaries) == 1
    assert out_json.is_file()

    entry = summaries[0]
    assert entry["arch"] == "ghostnet_v2"
    report = format_slice_report(entry)
    assert "crowded_ge3_rois" in report
    assert "sparse_1_2_rois" in report
    assert "Confusion Matrices (tau=0.39)" in report

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed[0]["evaluation"]["slice_stats"]["crowded_ge3_rois"]["num_rois"] == 3

    with pytest.raises(ValueError):
        run_slice_eval_cli(parse_args([
            "--checkpoint", str(ckpt_path),
            "--processed-dir", str(processed_dir),
            "--split", "test",
        ]))
