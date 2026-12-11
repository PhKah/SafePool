"""Bỏ phiếu theo từng track người, có giới hạn tuổi theo timestamp."""

from collections import deque


class TemporalVotes:
    def __init__(self, positives, window, max_age, probability):
        """Thiết lập số phiếu dương, kích thước cửa sổ, tuổi tối đa và ngưỡng Drowning."""
        self.positives = positives
        self.window = window
        self.max_age = max_age
        self.probability = probability
        self.history = {}
        self.alerts = set()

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
            if track_id in observations:
                votes.append((now, observations[track_id] >= self.probability))
            count = sum(positive for _, positive in votes)
            active = count >= self.positives
            if active != (track_id in self.alerts):
                if active:
                    self.alerts.add(track_id)
                    changes.append((track_id, "start", "vote_threshold"))
                else:
                    self.alerts.remove(track_id)
                    changes.append((track_id, "end", "votes_below_threshold"))
            snapshots[track_id] = {"positive_votes": count, "observations": len(votes), "alert": active}
        return snapshots, changes
