"""So sánh chính sách cảnh báo trên log Gate 5 và chấm các đoạn đã xác minh."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from statistics import median, quantiles

from ..temporal import TemporalVotes, evidence_allowed


PROFILES = {
    "votes60": {},
    "votes80": {"probability": 0.80},
    "votes4of5": {"positives": 4},
    "hysteresis60": {"method": "hysteresis"},
    "hysteresis80": {"method": "hysteresis", "probability": 0.80, "release_threshold": 0.55},
    "hysteresis60_support50": {"method": "hysteresis", "support_age": 0.5},
    "hysteresis60_support85": {"method": "hysteresis", "support_age": 0.85},
    "hysteresis60_support100": {"method": "hysteresis", "support_age": 1.0},
    "hysteresis60_strong95": {"method": "hysteresis", "strong_threshold": 0.95},
    "hysteresis60_strong95_support85": {"method": "hysteresis", "strong_threshold": 0.95, "support_age": 0.85},
    "ema60": {"method": "ema"},
    "votes60_area25": {"max_area": 0.25},
}
DEFAULTS = {"positives": 3, "window": 5, "max_age": 1.5, "probability": 0.60}


@dataclass
class Episode:
    """Khoảng hoạt động liên tục của một cảnh báo theo ID trong log."""

    track_id: int
    start: float
    end: float
    end_reason: str
    start_reason: str = ""


def replay(rows, options):
    """Áp dụng chính sách mới trên ROI đã phân loại trong log và đếm frame cảnh báo."""
    settings = DEFAULTS | options
    max_area = settings.pop("max_area", 1.0)
    if not 0 < max_area <= 1:
        raise ValueError("max_area must be within (0, 1]")
    votes = TemporalVotes(**settings)
    changes = []
    alert_frames = 0
    for row in rows:
        tracks = row["tracks"]
        observations = {track["id"]: track["p_drowning"] for track in tracks
                        if track["p_drowning"] is not None and evidence_allowed(track["box_xyxy"], max_area)}
        now = row["timestamp_s"]
        _, update = votes.update(now, [track["id"] for track in tracks], observations)
        changes.extend((now, *change) for change in update)
        alert_frames += bool(votes.alerts)
    return changes, alert_frames


def recorded(run, rows):
    """Đọc quyết định thật khi ROI hoặc tracking đã được chạy lại với cấu hình mới."""
    with (run / "events.csv").open(encoding="utf-8", newline="") as stream:
        changes = [(float(row["timestamp_s"]), int(row["track_id"]), row["event"], row["reason"])
                   for row in csv.DictReader(stream)]
    return changes, sum(row["temporal_alert"] for row in rows)


def collect_episodes(changes, last):
    """Ghép lần bật và tắt theo ID, đóng các cảnh báo đang hoạt động tại cuối log."""
    opened, episodes = {}, []
    for timestamp, track_id, event, reason in changes:
        if event == "start" and track_id not in opened:
            opened[track_id] = (timestamp, reason)
        elif event == "end" and track_id in opened:
            start, start_reason = opened.pop(track_id)
            episodes.append(Episode(track_id, start, timestamp, reason, start_reason))
        else:
            raise ValueError(f"Unexpected transition {event} for track {track_id} at {timestamp}")
    episodes.extend(Episode(track_id, start, last, "run_finished", reason)
                    for track_id, (start, reason) in opened.items())
    return sorted(episodes, key=lambda episode: (episode.start, episode.track_id))


def validate_labels(labels, prediction_path):
    """Xác minh nhãn ID thuộc đúng log và các khoảng thời gian có thứ tự hợp lệ."""
    with prediction_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if labels.get("predictions_sha256") != digest:
        raise ValueError(f"Labels refer to a different predictions file: {prediction_path}")
    last_end = -1.0
    for start, end in sorted(labels.get("reviewed_ranges", [])):
        if not (isfinite(start) and isfinite(end) and last_end <= start < end and start >= 0):
            raise ValueError("Reviewed ranges must be ordered, disjoint, and non-empty")
        last_end = end
    ids = set()
    for event in labels.get("events", []):
        start, end = event["start_s"], event["end_s"]
        if event["id"] in ids or not (isfinite(start) and isfinite(end) and 0 <= start < end):
            raise ValueError("Reference events must have distinct IDs and valid time bounds")
        ids.add(event["id"])
        if not event["tracks"]:
            raise ValueError("Label at least one time span with a track ID, or null if the target has no track")
        for track in event["tracks"]:
            if not start <= track["start_s"] < track["end_s"] <= end:
                raise ValueError("Each target track span must lie inside its reference event")


def match_time(episode, spans):
    """Tìm mốc cảnh báo đầu tiên trùng một đoạn đã xác minh cùng ID."""
    hits = []
    for span in spans:
        timestamp = max(episode.start, span["start_s"])
        if (episode.track_id == span["id"] and timestamp < span["end_s"]
                and (timestamp == episode.start or timestamp < episode.end)):
            hits.append(timestamp)
    return min(hits, default=None)


def score(episodes, labels, first, last):
    """Chấm trúng theo sự kiện, tách cảnh báo lặp, sai và chưa được đối chiếu."""
    results = []
    linked = set()
    duplicate_count = 0
    for event in sorted(labels.get("events", []), key=lambda item: item["start_s"]):
        start, end = event["start_s"], event["end_s"]
        matches = []
        for i, episode in enumerate(episodes):
            timestamp = match_time(episode, event["tracks"])
            if timestamp is not None:
                matches.append((timestamp, i))
                linked.add(i)
        covered = first <= start and end <= last
        result = {"id": event["id"], "covered": covered, "detected": None, "ttd_s": None}
        if covered:
            result["detected"] = bool(matches)
            if matches:
                timestamp, index = min(matches)
                result.update(ttd_s=round(timestamp - start, 6), first_alert_s=timestamp,
                              first_track_id=episodes[index].track_id,
                              first_alert_reason=episodes[index].start_reason,
                              duplicates=len(matches) - 1,
                              already_alerting=episodes[index].start < start)
                duplicate_count += len(matches) - 1
        results.append(result)

    reviewed = [(max(start, first), min(end, last)) for start, end in labels.get("reviewed_ranges", [])
                if max(start, first) < min(end, last)]
    reviewed_s = sum(end - start for start, end in reviewed)
    false_count = sum(i not in linked and any(lo <= episode.start < hi for lo, hi in reviewed)
                      for i, episode in enumerate(episodes))
    evaluated = [result for result in results if result["covered"]]
    hits = sum(result["detected"] for result in evaluated)
    return {"events": results, "events_evaluated": len(evaluated), "events_detected": hits,
            "recall": hits / len(evaluated) if evaluated else None,
            "ttd_median_s": median(result["ttd_s"] for result in evaluated if result["detected"]) if hits else None,
            "duplicate_alerts": duplicate_count, "reviewed_seconds": reviewed_s,
            "false_alerts": false_count if reviewed_s else None,
            "false_alerts_per_minute": false_count * 60 / reviewed_s if reviewed_s else None,
            "unreviewed_alerts": len(episodes) - len(linked) - false_count}


def roi_metrics(rows):
    """Đo thời gian từ lần đầu track đủ điều kiện đến lần đầu có đầu ra Stage 2."""
    first_eligible, first_classified = {}, {}
    for row in rows:
        now = row["timestamp_s"]
        for track in row["tracks"]:
            if track.get("observed") and track.get("confirmed"):
                first_eligible.setdefault(track["id"], now)
                if track["p_drowning"] is not None:
                    first_classified.setdefault(track["id"], now)
    waits = [value - first_eligible[track_id] for track_id, value in first_classified.items()]
    p95 = quantiles(waits, n=20, method="inclusive")[-1] if len(waits) > 1 else next(iter(waits), None)
    return {"roi_capped_frames": sum(row.get("roi_skipped", 0) > 0 for row in rows),
            "eligible_tracks": len(first_eligible),
            "tracks_never_classified_in_log": len(first_eligible) - len(waits),
            "first_classification_wait_p95_s": p95}


def run_diagnostics(rows, config):
    """Tóm tắt lượt tập trung và số frame vượt ngân sách suy luận theo FPS lấy mẫu."""
    sample_fps = config.get("config", {}).get("sample_fps")
    budget_ms = 1000 / sample_fps if sample_fps else None
    measured = [row["latency_ms"]["total"] for row in rows if "total" in row.get("latency_ms", {})]
    return {
        "focus_candidate_track_frames": sum(row["focus_candidates"] for row in rows)
        if "focus_candidates" in rows[0] else None,
        "focus_candidate_classifications": sum(row["focus_candidates_classified"] for row in rows)
        if "focus_candidates_classified" in rows[0] else None,
        "source_frame_budget_ms": budget_ms,
        "source_frames_over_budget": sum(value > budget_ms for value in measured) if budget_ms and measured else None,
    }


def target_evidence(event, rows, threshold, max_area):
    """Đếm box quan sát, lượt Stage 2 và tín hiệu dương trong các đoạn đã biết ID."""
    frames = observed = classified = positive = 0
    for row in rows:
        now = row["timestamp_s"]
        ids = {span["id"] for span in event["tracks"]
               if span["id"] is not None and span["start_s"] <= now < span["end_s"]}
        if not ids:
            continue
        frames += 1
        tracks = [track for track in row["tracks"] if track["id"] in ids and track["observed"]]
        probabilities = [track for track in tracks if track["p_drowning"] is not None]
        observed += bool(tracks)
        classified += bool(probabilities)
        positive += any(track["p_drowning"] >= threshold and evidence_allowed(track["box_xyxy"], max_area)
                        for track in probabilities)
    return {"labeled_track_frames": frames, "target_observed_frames": observed,
            "target_classified_frames": classified, "target_positive_frames": positive}


def evaluate_run(run, profiles, labels, use_recorded):
    """Đánh giá một phiên đầy đủ và lưu xuất xứ checkpoint để đối chiếu."""
    path = run / "predictions.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    times = [row["timestamp_s"] for row in rows]
    if not times or not all(map(isfinite, times)) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError(f"Expected non-empty log with strictly increasing timestamps: {path}")
    if labels:
        validate_labels(labels, path)
    config = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    diagnostics = roi_metrics(rows) | run_diagnostics(rows, config)
    for name, options in profiles.items():
        changes, frames = recorded(run, rows) if use_recorded else replay(rows, options)
        episodes = collect_episodes(changes, times[-1])
        settings = config.get("config", {}) if use_recorded else DEFAULTS | options
        threshold = settings.get("drowning_threshold" if use_recorded else "probability", 0.60)
        max_area = settings.get("max_alert_box_area" if use_recorded else "max_area", 1.0)
        grading = score(episodes, labels, times[0], times[-1])
        events = {event["id"]: event for event in labels.get("events", [])}
        for event in grading["events"]:
            event.update(target_evidence(events[event["id"]], rows, threshold, max_area))
        yield {
            "run": str(run), "source": config.get("source"), "profile": name,
            "settings": settings,
            "mode": "recorded" if use_recorded else "fixed_observations",
            "checkpoint_sha256": config.get("checkpoint_sha256"),
            "frames": len(rows), "source_seconds": times[-1] - times[0],
            "alert_frames": frames, "alert_starts": len(episodes), "alert_fraction": frames / len(rows),
            "track_alert_seconds": sum(episode.end - episode.start for episode in episodes),
            "positive_support_expirations": sum(episode.end_reason == "positive_support_expired" for episode in episodes),
            "strong_evidence_starts": sum(episode.start_reason == "strong_evidence" for episode in episodes),
            "roi_skipped": config.get("roi_skipped"),
            "source_run_p95_ms": config.get("latency_ms", {}).get("total", {}).get("p95"),
            **diagnostics,
            **grading,
            "episodes": [asdict(episode) for episode in episodes],
        }


def main():
    """Đọc một hoặc nhiều thư mục log, chạy các cấu hình đã chọn và xuất JSON/CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--profile", action="append", help="Select one profile; repeat to compare several")
    parser.add_argument("--profiles-json", type=Path, help="JSON object that maps profile names to options")
    parser.add_argument("--labels", type=Path, help="JSON object keyed by run folder name")
    parser.add_argument("--recorded", action="store_true", help="Score the alerts actually written by video.py")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.recorded and (args.profile or args.profiles_json):
        parser.error("--recorded uses the run's alert settings")
    profiles = {"recorded": {}} if args.recorded else PROFILES.copy()
    if args.profiles_json:
        profiles.update(json.loads(args.profiles_json.read_text(encoding="utf-8")))
    if args.profile:
        missing = set(args.profile) - profiles.keys()
        if missing:
            parser.error(f"Unknown profiles: {', '.join(sorted(missing))}")
        profiles = {name: profiles[name] for name in args.profile}
    labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else {}
    runs = []
    for path in args.runs:
        if not path.is_dir():
            parser.error(f"Run directory does not exist: {path}")
        candidates = [path] if (path / "predictions.jsonl").is_file() else sorted(path.iterdir())
        runs.extend(folder for folder in candidates if (folder / "predictions.jsonl").is_file())
    runs = list(dict.fromkeys(run.resolve() for run in runs))
    if not runs:
        parser.error("No predictions.jsonl found in inputs")
    if labels.keys() - {run.name for run in runs}:
        parser.error("Labels include a run folder absent from these inputs")
    if any(sum(run.name == name for run in runs) != 1 for name in labels):
        parser.error("Each labeled run folder name must identify exactly one input")
    try:
        results = [result for run in runs for result in
                   evaluate_run(run, profiles, labels.get(run.name, {}), args.recorded)]
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    fields = [key for key, value in results[0].items() if not isinstance(value, (list, dict))]
    with (args.out_dir / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} evaluations: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
