"""Bỏ phiếu theo từng track người, có giới hạn tuổi theo timestamp."""

from collections import deque
from math import expm1, isfinite


class TemporalVotes:
    def __init__(self, positives, window, max_age, probability, *, method="votes",
                 release_threshold=0.45, release_votes=2, ema_tau=0.5, support_age=None,
                 strong_threshold=None, strong_age=0.75):
        """Thiết lập quy tắc quyết định độc lập cho từng ID và giới hạn tuổi quan sát."""
        if method not in {"votes", "hysteresis", "ema"}:
            raise ValueError(f"Unknown alert method: {method}")
        if not (1 <= positives <= window and isfinite(max_age) and max_age > 0 and 0 <= probability <= 1):
            raise ValueError("Invalid vote window, age or probability")
        if method != "votes" and not 0 <= release_threshold < probability:
            raise ValueError("Release threshold must be lower than the alert threshold")
        if method == "hysteresis" and not 1 <= release_votes <= window:
            raise ValueError("Release votes must fit the window")
        if method == "ema" and not (isfinite(ema_tau) and ema_tau > 0):
            raise ValueError("EMA time constant must be finite and positive")
        if support_age is not None and (method != "hysteresis" or not 0 < support_age <= max_age):
            raise ValueError("Support age requires hysteresis and must be within (0, max_age]")
        if strong_threshold is not None and (
            method != "hysteresis" or not probability < strong_threshold <= 1
            or not 0 < strong_age <= max_age or window < 2
        ):
            raise ValueError("Strong evidence requires hysteresis, a higher threshold and a window of at least two")
        self.positives = positives
        self.window = window
        self.max_age = max_age
        self.probability = probability
        self.method = method
        self.release_threshold = release_threshold
        self.release_votes = release_votes
        self.ema_tau = ema_tau
        self.support_age = support_age
        self.strong_threshold = strong_threshold
        self.strong_age = strong_age
        self.history = {}
        self.alerts = set()

    def recent_positives(self, track_id, now):
        """Đếm bằng chứng dương còn hạn cho quyết định cấp lượt Stage 2 tiếp theo."""
        return sum(p >= self.probability for timestamp, p in self.history.get(track_id, ())
                   if now - timestamp <= self.max_age)

    def decision(self, now, votes, count, active, fresh):
        """Trả trạng thái cảnh báo, lý do chuyển trạng thái và điểm EMA nếu được chọn."""
        if self.method == "votes":
            return count >= self.positives, "vote_threshold" if not active else "votes_below_threshold", None
        if not votes:
            return False, "evidence_expired", None
        if self.method == "hysteresis":
            if not active:
                can_start = fresh and (self.support_age is None or votes[-1][1] >= self.probability)
                if can_start and count >= self.positives:
                    return True, "vote_threshold", None
                if fresh and self.strong_threshold is not None and votes[-1][1] >= self.strong_threshold:
                    latest = list(votes)[-2:]
                    if len(latest) == 2 and now - latest[0][0] <= self.strong_age and latest[0][1] >= self.strong_threshold:
                        return True, "strong_evidence", None
                return False, "vote_threshold", None
            latest = list(votes)[-self.release_votes:]
            clear = len(latest) == self.release_votes and all(p < self.release_threshold for _, p in latest)
            if self.support_age is not None and not clear:
                supported = any(now - timestamp <= self.support_age and p >= self.probability
                                for timestamp, p in reversed(votes))
                if not supported:
                    return False, "positive_support_expired", None
            return not clear, "negative_streak", None

        previous, score = votes[0]
        for timestamp, probability in list(votes)[1:]:
            weight = -expm1(-(timestamp - previous) / self.ema_tau)
            score += weight * (probability - score)
            previous = timestamp
        if active:
            return score >= self.release_threshold, "ema_below_release", score
        return fresh and len(votes) >= self.positives and score >= self.probability, "ema_threshold", score

    def update(self, now, track_ids, observations):
        """Loại phiếu quá hạn, thêm quan sát có thật và trả các lần bật hoặc tắt cảnh báo theo ID."""
        snapshots, changes = {}, []
        for track_id in sorted(set(self.history) - set(track_ids)):
            del self.history[track_id]
            if track_id in self.alerts:
                self.alerts.remove(track_id)
                changes.append((track_id, "end", "track_expired"))
        for track_id in track_ids:
            votes = self.history.setdefault(track_id, deque(maxlen=self.window))
            while votes and now - votes[0][0] > self.max_age:
                votes.popleft()
            fresh = track_id in observations
            if fresh:
                votes.append((now, observations[track_id]))
            count = sum(probability >= self.probability for _, probability in votes)
            was_active = track_id in self.alerts
            active, reason, score = self.decision(now, votes, count, was_active, fresh)
            if active != was_active:
                if active:
                    self.alerts.add(track_id)
                    changes.append((track_id, "start", reason))
                else:
                    self.alerts.remove(track_id)
                    changes.append((track_id, "end", reason))
            snapshots[track_id] = {"positive_votes": count, "observations": len(votes), "alert": active}
            if score is not None:
                snapshots[track_id]["ema_score"] = score
        return snapshots, changes


def evidence_allowed(box, max_area):
    """Kiểm tra ngưỡng diện tích ROI trên hệ tọa độ chuẩn hóa của khung hình."""
    x1, y1, x2, y2 = map(float, box)
    return (x2 - x1) * (y2 - y1) <= max_area
