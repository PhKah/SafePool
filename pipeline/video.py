"""Chạy Gate 5 của SafePool trên MP4, RTSP hoặc camera do PyAV cung cấp."""

import argparse
import csv
import json
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from pathlib import Path
from queue import Full, Queue
from random import Random
from threading import Thread
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import torch

from src.metrics import CLASS_NAMES
from .inference import STAGE1_PATH, STAGE2_PATH, TwoStagePipeline
from .export_onnx import OnnxPipeline, checksum
from .media import LatestFrame, OverlayWriter, read_frames, render, sample_file
from .roi_scheduler import focus_evidence, select_rois
from .temporal import TemporalVotes, evidence_allowed
from .tracking import ByteTracker, xyxy


class LivePreview:
    """Khi hàng đợi đầu ra đầy, bỏ frame overlay để giữ luồng suy luận tiếp tục."""

    def __init__(self, writer):
        """Khởi động worker ghi overlay live với hàng đợi tối đa hai frame."""
        self.writer = writer
        self.queue = Queue(maxsize=2)
        self.dropped = 0
        self.error = None
        self.thread = Thread(target=self.work, name="overlay-writer")
        self.thread.start()

    def work(self):
        """Tiêu thụ ảnh, vẽ overlay rồi gửi encoder; chuyển lỗi về caller khi có."""
        while (item := self.queue.get()) is not None:
            if self.error is None:
                try:
                    image, record = item
                    render(image, record)
                    self.writer.write(image, record["timestamp_s"])
                except Exception as error:
                    self.error = error

    def offer(self, image, record):
        """Gửi ảnh sang worker mà không chờ, đếm ảnh bị bỏ khi hàng đợi đầy."""
        if self.error is not None:
            raise self.error
        try:
            self.queue.put_nowait((image, record))
        except Full:
            self.dropped += 1

    def close(self):
        """Kết thúc worker sau các ảnh đang chờ và báo lỗi mã hóa nếu có."""
        self.queue.put(None)
        self.thread.join()
        if self.error is not None:
            raise self.error


def process_frame(model, tracker, votes, frame, max_rois, last_classified, *,
                  reserve_rois=0, focus_rois=0, focus_revisit_s=0.0, max_alert_box_area=1.0):
    """Chạy detector, ghép track, phân loại ROI trong hạn mức và cập nhật cảnh báo."""
    begin = perf_counter()
    image = frame.video_frame.to_image()
    rgb_ready = perf_counter()
    boxes, scores = model.detect(image, score_threshold=tracker.low)
    detected = perf_counter()
    tracks = tracker.update(boxes, scores, frame.timestamp)
    eligible = [track for track in tracks if track.detection is not None and track.hits >= tracker.min_hits]
    evidence = focus_evidence(eligible, votes, last_classified, frame.timestamp, focus_revisit_s) if focus_rois else {}
    selected = select_rois(eligible, scores, votes.alerts, last_classified, max_rois, reserve_rois,
                           focus_rois=focus_rois, evidence=evidence)
    tracked = perf_counter()
    indices = [track.detection for track in selected]
    probabilities = model.classify(image, boxes[indices])
    classified = perf_counter()
    by_id = dict(zip((track.id for track in selected), probabilities))
    for track in selected:
        last_classified[track.id] = frame.timestamp
    track_ids = [track.id for track in tracks]
    for track_id in set(last_classified) - set(track_ids):
        del last_classified[track_id]
    observations = {track.id: float(p[0]) for track, p in zip(selected, probabilities)
                    if evidence_allowed(boxes[track.detection], max_alert_box_area)}
    states, changes = votes.update(frame.timestamp, track_ids, observations)
    track_rows = []
    for track in tracks:
        index = track.detection
        p = by_id.get(track.id)
        track_rows.append({
            "id": track.id, "association": track.association, "observed": index is not None,
            "confirmed": track.hits >= tracker.min_hits, "detection_index": index,
            "box_xyxy": (xyxy(track.state) if index is None else boxes[index]).tolist(),
            "person_score": None if index is None else float(scores[index]),
            "probabilities": None if p is None else p.tolist(),
            "p_drowning": None if p is None else float(p[0]),
            "label": None if p is None else CLASS_NAMES[int(p.argmax())],
            "roi_skipped": index is not None and track.hits >= tracker.min_hits and p is None,
            "alert_observation_used": track.id in observations,
            **states[track.id],
        })
    done = perf_counter()
    stages = (rgb_ready - begin, detected - rgb_ready, tracked - detected,
              classified - tracked, done - classified, done - begin)
    return image, {
        "frame_index": frame.index, "timestamp_s": frame.timestamp,
        "frame_age_ms": (done - frame.received) * 1000,
        "detections": [{"box_xyxy": box, "person_score": score}
                       for box, score in zip(boxes.tolist(), scores.tolist())],
        "tracks": track_rows, "roi_count": len(selected), "roi_skipped": len(eligible) - len(selected),
        "focus_candidates": len(evidence),
        "focus_candidates_classified": sum(track.id in evidence for track in selected),
        "single_frame_alert": any(p >= votes.probability for p in observations.values()),
        "temporal_alert": bool(votes.alerts),
        "latency_ms": dict(zip(("rgb", "stage1_and_nms", "tracking", "crop_and_stage2",
                                "votes_and_output_data", "total"), (value * 1000 for value in stages))),
    }, changes


def timeline(path, log, event_path, threshold):
    """Đọc log offline và vẽ xác suất, ngưỡng phiếu và mốc cảnh báo theo ID."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traces = {}
    with log.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            for track in row["tracks"]:
                traces.setdefault(track["id"], []).append((row["timestamp_s"], track["p_drowning"]))
    with event_path.open(encoding="utf-8", newline="") as source:
        starts = list(csv.DictReader(source))
    alerts = {int(row["track_id"]) for row in starts if row["event"] == "start"}
    chosen = sorted(traces, key=lambda key: (key not in alerts, -len(traces[key]), key))[:8]
    if not chosen:
        return
    fig, axes = plt.subplots(len(chosen), 1, sharex=True, squeeze=False,
                             figsize=(11, 1.6 * len(chosen) + 1), layout="constrained")
    for ax, track_id in zip(axes.flat, chosen):
        x, y = zip(*traces[track_id])
        ax.plot(x, [np.nan if value is None else value for value in y], ".-", color="tab:blue")
        ax.axhline(threshold, color="0.45", linestyle="--")
        for event in starts:
            if int(event["track_id"]) == track_id:
                ax.axvline(float(event["timestamp_s"]), color="tab:red" if event["event"] == "start" else "0.4")
        ax.set(ylim=(0, 1), ylabel=f"#{track_id}")
    axes[-1, 0].set(xlabel="Video/stream time (seconds)")
    fig.suptitle("Drowning probability by track (red: alert start; gray: alert end)")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def safe_source(source):
    """Rút gọn URL xuống giao thức và máy chủ trước khi ghi vào báo cáo."""
    if "://" not in source:
        return source
    info = urlsplit(source)
    return f"{info.scheme}://{info.hostname or 'camera'}"


def run(args):
    """Điều phối một phiên video, lưu ảnh hoặc overlay tùy chế độ, nhật ký và thống kê độ trễ."""
    torch.set_num_threads(args.cpu_threads)
    if args.onnx_dir is not None:
        model = OnnxPipeline(args.onnx_dir, args.cpu_threads)
        checkpoint_sha256 = model.checkpoint_sha256
    else:
        checkpoint_paths = {"stage1": STAGE1_PATH, "stage2": STAGE2_PATH}
        checkpoint_sha256 = {name: checksum(path) for name, path in checkpoint_paths.items()}
        model = TwoStagePipeline(device=args.device)
        if any(checksum(path) != checkpoint_sha256[name] for name, path in checkpoint_paths.items()):
            raise RuntimeError("Checkpoint changed while loading; start a new video run")
    tracker = ByteTracker(args.track_high, args.track_low, args.track_new, args.match_iou,
                          args.low_match_iou, args.lost_seconds)
    votes = TemporalVotes(args.votes, args.window, args.vote_age, args.drowning_threshold,
                          method=args.alert_method, release_threshold=args.release_threshold,
                          release_votes=args.release_votes, ema_tau=args.ema_tau,
                          support_age=args.support_age, strong_threshold=args.strong_threshold,
                          strong_age=args.strong_age)
    output = args.out_dir or Path("runs/gate5") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True)
    if args.save_frames:
        (output / "frames").mkdir()
    stats = {"decoded_frames": 0, "overwritten_frames": 0}
    measurements = []
    sampler = Random(42)
    processed = raw_alert_frames = temporal_alert_frames = 0
    inference_ms = 0.0
    last_classified = {}
    started = perf_counter()
    first = last = None
    alerts = omitted_rois = 0
    interrupted = False
    log_path, event_path = output / "predictions.jsonl", output / "events.csv"
    with ExitStack() as stack:
        if args.live:
            reader = stack.enter_context(LatestFrame(args.source, args.input_format, stats))
            frames = reader.frames(args.sample_fps)
        else:
            source = stack.enter_context(closing(
                read_frames(args.source, input_format=args.input_format, stats=stats),
            ))
            frames = sample_file(source, args.sample_fps)
        writer = None if args.no_overlay else stack.enter_context(OverlayWriter(output / "overlay.mp4", args.sample_fps))
        preview = LivePreview(writer) if writer is not None and args.live else None
        if preview is not None:
            stack.callback(preview.close)
        log = stack.enter_context(log_path.open("w", encoding="utf-8"))
        events = csv.writer(stack.enter_context(event_path.open("w", encoding="utf-8", newline="")))
        events.writerow(("track_id", "event", "reason", "timestamp_s", "frame_index"))
        try:
            for frame in frames:
                if args.duration is not None and frame.timestamp >= args.duration:
                    break
                image, record, changes = process_frame(
                    model, tracker, votes, frame, args.max_rois, last_classified,
                    reserve_rois=args.reserve_rois, focus_rois=args.focus_rois,
                    focus_revisit_s=args.focus_revisit_s,
                    max_alert_box_area=args.max_alert_box_area,
                )
                if args.save_frames:
                    rel = f"frames/frame_{frame.index:08d}.jpg"
                    image.save(output / rel, quality=90)
                    record["image"] = rel
                log.write(json.dumps(record) + "\n")
                for track_id, event, reason in changes:
                    events.writerow((track_id, event, reason, frame.timestamp, frame.index))
                    alerts += event == "start"
                if preview is not None:
                    preview.offer(image, record)
                elif writer is not None:
                    render(image, record)
                    writer.write(image, frame.timestamp)
                processed += 1
                raw_alert_frames += record["single_frame_alert"]
                temporal_alert_frames += record["temporal_alert"]
                inference_ms += record["latency_ms"]["total"]
                measurement = (record["latency_ms"], record["frame_age_ms"])
                if len(measurements) < 4096:
                    measurements.append(measurement)
                else:
                    position = sampler.randrange(processed)
                    if position < len(measurements):
                        measurements[position] = measurement
                omitted_rois += record["roi_skipped"]
                first = frame if first is None else first
                last = frame
                if processed % 100 == 0:
                    print(f"{processed} frames processed at stream time {frame.timestamp:.1f}s", flush=True)
        except KeyboardInterrupt:
            interrupted = True
        if last is not None:
            for track_id in sorted(votes.alerts):
                events.writerow((track_id, "end", "run_finished", last.timestamp, last.index))
    elapsed = perf_counter() - started
    if not measurements:
        raise RuntimeError(f"No frames processed; see {output}")
    latencies, ages = zip(*measurements)
    timing = {name: {"p50": float(np.percentile([row[name] for row in latencies], 50)),
                     "p95": float(np.percentile([row[name] for row in latencies], 95))}
              for name in latencies[0]}
    stats.update({
        "source": safe_source(args.source), "live": args.live, "device": str(model.device),
        "clock": "arrival_monotonic" if args.live else "media_pts",
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items() if key not in {"source", "out_dir"}},
        "backend": "onnxruntime_cpu" if args.onnx_dir is not None else "pytorch",
        "checkpoint_sha256": checkpoint_sha256,
        "processed_frames": processed, "decoded_not_processed": stats["decoded_frames"] - processed,
        "source_seconds_processed": last.timestamp - first.timestamp,
        "effective_sample_fps": (processed - 1) / (last.timestamp - first.timestamp) if processed > 1 else None,
        "runtime_seconds": elapsed, "processed_per_wall_second": processed / elapsed,
        "model_path_fps_excluding_decode_and_output": processed * 1000 / inference_ms,
        "timing_samples": len(measurements),
        "single_frame_alert_frames": raw_alert_frames, "temporal_alert_frames": temporal_alert_frames,
        "alerts_started": int(alerts), "roi_skipped": omitted_rois,
        "overlay_frames": writer.count if writer is not None else 0,
        "overlay_dropped": preview.dropped if preview is not None else 0,
        "interrupted": interrupted, "latency_ms": timing,
        "age_since_decoded_ms": {"p50": float(np.percentile(ages, 50)), "p95": float(np.percentile(ages, 95))},
    })
    (output / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if not args.live and not args.no_timeline:
        timeline(output / "timeline.png", log_path, event_path, args.drowning_threshold)
    print(json.dumps(stats, indent=2))
    print(f"Outputs: {output.resolve()}")


def main():
    """Đọc tham số CLI, kiểm tra các ràng buộc và khởi chạy một phiên video."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="MP4 path, RTSP URL, or PyAV device name")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--input-format", help="Optional PyAV input format, e.g. dshow")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--duration", type=float, help="Stop at this source time in seconds")
    parser.add_argument("--sample-fps", type=float, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--onnx-dir", type=Path, help="Use a verified ONNX export on the CPU")
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--max-rois", type=int, default=22)
    parser.add_argument("--reserve-rois", type=int, default=0,
                        help="Reserve Stage 2 slots for tracks without alerts")
    parser.add_argument("--focus-rois", type=int, default=0,
                        help="Reserve slots to recheck tracks with recent positive evidence before they alert")
    parser.add_argument("--focus-revisit-s", type=float, default=0.0,
                        help="Minimum source time between Stage 2 classification and the next focused slot")
    parser.add_argument("--track-low", type=float, default=0.10)
    parser.add_argument("--track-high", type=float, default=0.25)
    parser.add_argument("--track-new", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.30)
    parser.add_argument("--low-match-iou", type=float, default=0.40)
    parser.add_argument("--lost-seconds", type=float, default=1.0)
    parser.add_argument("--votes", type=int, default=3)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--vote-age", type=float, default=1.5)
    parser.add_argument("--drowning-threshold", type=float, default=0.60)
    parser.add_argument("--alert-method", choices=("votes", "hysteresis", "ema"), default="votes")
    parser.add_argument("--release-threshold", type=float, default=0.45)
    parser.add_argument("--release-votes", type=int, default=2)
    parser.add_argument("--ema-tau", type=float, default=0.5, help="EMA time constant in seconds")
    parser.add_argument("--support-age", type=float,
                        help="Hysteresis timeout in seconds since the latest positive observation")
    parser.add_argument("--strong-threshold", type=float,
                        help="Hysteresis can start on two consecutive observations above this higher threshold")
    parser.add_argument("--strong-age", type=float, default=0.75,
                        help="Maximum source time between the two strong observations")
    parser.add_argument("--max-alert-box-area", type=float, default=1.0,
                        help="Treat crops above this frame area fraction as missing alert evidence")
    parser.add_argument("--save-frames", action="store_true", help="Export the sampled, unannotated MP4 frames")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--no-timeline", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.track_low < args.track_high <= args.track_new <= 1):
        parser.error("Require 0 <= track-low < track-high <= track-new <= 1")
    if not (0 < args.match_iou <= 1 and 0 < args.low_match_iou <= 1 and 0 <= args.drowning_threshold <= 1):
        parser.error("Invalid IoU or behavior threshold")
    if not (1 <= args.votes <= args.window and args.cpu_threads > 0 and args.max_rois > 0):
        parser.error("Require positive CPU/ROI counts and 1 <= votes <= window")
    if not (0 <= args.reserve_rois and 0 <= args.focus_rois
            and args.reserve_rois + args.focus_rois <= args.max_rois and 0 < args.max_alert_box_area <= 1):
        parser.error("Require nonnegative reserved and focused slots within max-rois and valid max alert box area")
    if not (np.isfinite(args.focus_revisit_s) and args.focus_revisit_s >= 0):
        parser.error("Focus revisit interval must be finite and nonnegative")
    if args.support_age is not None and (args.alert_method != "hysteresis" or not 0 < args.support_age <= args.vote_age):
        parser.error("Support age requires hysteresis and must be within (0, vote-age]")
    if args.strong_threshold is not None and (
        args.alert_method != "hysteresis" or not args.drowning_threshold < args.strong_threshold <= 1
        or not 0 < args.strong_age <= args.vote_age or args.window < 2
    ):
        parser.error("Strong evidence requires hysteresis, a higher threshold and a window of at least two")
    if args.alert_method != "votes" and not 0 <= args.release_threshold < args.drowning_threshold:
        parser.error("Release threshold must be lower than drowning threshold")
    if args.alert_method == "hysteresis" and not 1 <= args.release_votes <= args.window:
        parser.error("Release votes must fit the window")
    if args.alert_method == "ema" and not (np.isfinite(args.ema_tau) and args.ema_tau > 0):
        parser.error("EMA tau must be finite and positive")
    times = [args.sample_fps, args.lost_seconds, args.vote_age]
    if args.duration is not None:
        times.append(args.duration)
    if any(not np.isfinite(value) or value <= 0 for value in times):
        parser.error("Require finite positive timing arguments")
    if args.live and args.save_frames:
        parser.error("Use --save-frames only for offline extraction")
    if args.onnx_dir is not None and args.device not in {"auto", "cpu"}:
        parser.error("The ONNX backend currently uses the CPU")
    if args.source.lower().startswith("rtsp://") and not args.live:
        parser.error("RTSP requires --live")
    run(args)


if __name__ == "__main__":
    main()
