"""Dựng overlay theo FPS gốc từ nhật ký suy luận offline đã có."""

import argparse
import json
from bisect import bisect_right
from contextlib import closing
from pathlib import Path

from .media import OverlayWriter, read_frames, render


ROOT = Path(__file__).resolve().parents[1]
MAX_GAP_SECONDS = 0.5
EPSILON = 1e-8


def replay_record(rows, times, frame_index, timestamp):
    """Giữ trạng thái quá khứ và chỉ nội suy tọa độ cho cùng ID có hai box quan sát."""
    index = bisect_right(times, timestamp + EPSILON) - 1
    tracks = []
    mode = "no result"
    if index >= 0 and timestamp - times[index] <= MAX_GAP_SECONDS:
        current = rows[index]
        tracks = current["tracks"]
        mode = "sample" if abs(timestamp - times[index]) <= EPSILON else "hold"
        if mode == "hold" and index + 1 < len(rows):
            gap = times[index + 1] - times[index]
            if gap <= MAX_GAP_SECONDS:
                alpha = (timestamp - times[index]) / gap
                upcoming = {track["id"]: track for track in rows[index + 1]["tracks"] if track["observed"]}
                updated = []
                for track in tracks:
                    other = upcoming.get(track["id"])
                    if track["observed"] and other is not None:
                        coords = [
                            start + alpha * (end - start)
                            for start, end in zip(track["box_xyxy"], other["box_xyxy"], strict=True)
                        ]
                        updated.append({**track, "box_xyxy": coords, "association": track["association"] + "~"})
                        mode = "interpolated boxes"
                    else:
                        updated.append(track)
                tracks = updated
    return {"frame_index": frame_index, "timestamp_s": timestamp, "tracks": tracks, "preview_mode": mode}


def render_replay(run_dir):
    """Đọc mọi frame nguồn trong thời lượng đã chạy và ghi MP4 cho việc xem lại."""
    run_dir = Path(run_dir)
    output = run_dir / "overlay_smooth.mp4"
    if output.exists():
        return output
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("live"):
        raise ValueError("Cần một lượt MP4 offline để dựng lại theo FPS nguồn")
    source = ROOT / Path(summary["source"].replace("\\", "/"))
    if not source.is_file():
        raise FileNotFoundError(source)
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as log:
        rows = [json.loads(line) for line in log if line.strip()]
    times = [row["timestamp_s"] for row in rows]
    if not times or any(end <= start for start, end in zip(times, times[1:])):
        raise ValueError("Nhật ký phải có ít nhất một bản ghi và timestamp tăng dần")

    duration = summary["config"].get("duration")
    last_decoded = summary["last_decoded_seconds"]
    rate = summary["source_fps"] or summary["config"]["sample_fps"]
    pending = output.with_suffix(".partial.mp4")
    if pending.exists():
        raise FileExistsError(pending)
    with closing(read_frames(str(source))) as frames, OverlayWriter(pending, rate) as writer:
        for frame in frames:
            if frame.timestamp > last_decoded + EPSILON or (duration is not None and frame.timestamp >= duration):
                break
            image = frame.video_frame.to_image()
            render(image, replay_record(rows, times, frame.index, frame.timestamp))
            writer.write(image, frame.timestamp)
        if not writer.count:
            raise ValueError("Không có frame nguồn trong khoảng đã xử lý")
    pending.rename(output)
    return output


def main():
    """Đọc đường dẫn thư mục phiên và dựng lại overlay ở tốc độ video nguồn."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(render_replay(args.run_dir).resolve())


if __name__ == "__main__":
    main()
