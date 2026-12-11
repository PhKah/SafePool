"""Ghép box theo ByteTrack với bộ lọc Kalman vận tốc hằng và timestamp."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.metrics import box_iou_xyxy


def xyxy(state):
    """Đổi tâm và kích thước dự đoán của Kalman sang box xyxy trong biên chuẩn hóa."""
    center, size = state[:2], np.maximum(state[2:4], 1e-4)
    return np.clip(np.r_[center - size / 2, center + size / 2], 0, 1)


def measurement(box):
    """Đổi box xyxy thành vector phép đo gồm tâm và kích thước."""
    return np.r_[(box[:2] + box[2:]) / 2, box[2:] - box[:2]].astype(float)


@dataclass
class Track:
    id: int
    state: np.ndarray
    covariance: np.ndarray
    last_seen: float
    hits: int = 1
    detection: int | None = None
    association: str = "new"

    def predict(self, dt):
        """Dự đoán trạng thái và hiệp phương sai của track sau dt giây."""
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4) * dt
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + np.diag(
            [0.014 ** 2 * dt] * 4 + [0.10 ** 2 * dt] * 4,
        )

    def update(self, box, index, now, association):
        """Sửa trạng thái Kalman bằng box quan sát và ghi lại nguồn ghép trong lượt này."""
        noise = np.eye(4) * 0.016 ** 2
        projected = self.covariance[:4, :4] + noise
        gain = np.linalg.solve(projected, self.covariance[:4, :]).T
        self.state += gain @ (measurement(box) - self.state[:4])
        residual = np.eye(8)
        residual[:, :4] -= gain
        self.covariance = residual @ self.covariance @ residual.T + gain @ noise @ gain.T
        self.detection = index
        self.last_seen = now
        self.hits += 1
        self.association = association


def associate(tracks, indices, boxes, minimum_iou):
    """Ghép một-một theo IoU, ưu tiên số cặp hợp lệ rồi đến tổng IoU."""
    if not tracks or not len(indices):
        return []
    overlaps = box_iou_xyxy([xyxy(track.state) for track in tracks], boxes[indices])
    allowed = overlaps >= minimum_iou
    weights = np.where(allowed, overlaps + min(overlaps.shape) + 1, 0)
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return [(tracks[row], int(indices[column])) for row, column in zip(rows, columns)
            if allowed[row, column]]


class ByteTracker:
    """Ghép hai lượt theo điểm detection, dùng chuyển động Kalman giữa các lượt."""

    def __init__(self, high, low, new, match_iou, low_match_iou, lost_seconds, min_hits=2):
        """Thiết lập các ngưỡng điểm, IoU và thời hạn của tracker hai lượt."""
        self.high = high
        self.low = low
        self.new = new
        self.match_iou = match_iou
        self.low_match_iou = low_match_iou
        self.lost_seconds = lost_seconds
        self.min_hits = min_hits
        self.tracks = []
        self.next_id = 1
        self.last_update = None

    def update(self, boxes, scores, now):
        """Dự đoán các ID, ghép box mạnh rồi box yếu và thu hồi track quá hạn."""
        if self.last_update is not None and now <= self.last_update:
            raise ValueError("Tracker timestamps must strictly increase")
        dt = 0 if self.last_update is None else now - self.last_update
        self.last_update = now
        self.tracks = [track for track in self.tracks if now - track.last_seen <= self.lost_seconds]
        active_ids = {track.id for track in self.tracks if track.detection is not None}
        for track in self.tracks:
            track.predict(dt)
            track.detection = None
            track.association = "lost"

        high = np.flatnonzero(scores >= self.high)
        low = np.flatnonzero((scores >= self.low) & (scores < self.high))
        confirmed = [track for track in self.tracks if track.hits >= self.min_hits]
        tentative = [track for track in self.tracks if track.hits < self.min_hits]
        used = set()

        def apply(pairs, association):
            """Cập nhật các track đã ghép và đánh dấu detection không được dùng lại."""
            for track, index in pairs:
                track.update(boxes[index], index, now, association)
                used.add(index)

        apply(associate(confirmed, high, boxes, self.match_iou), "high")
        eligible = [track for track in confirmed if track.id in active_ids and track.detection is None]
        apply(associate(eligible, low, boxes, self.low_match_iou), "low")
        remaining = [index for index in high if index not in used]
        apply(associate(tentative, remaining, boxes, self.match_iou), "confirm")
        self.tracks = [track for track in self.tracks
                       if track.hits >= self.min_hits or track.detection is not None]
        for index in remaining:
            if index not in used and scores[index] >= self.new:
                state = np.r_[measurement(boxes[index]), np.zeros(4)]
                covariance = np.diag([0.035 ** 2] * 4 + [0.20 ** 2] * 4)
                self.tracks.append(Track(self.next_id, state, covariance, now, detection=int(index)))
                self.next_id += 1
        return self.tracks
