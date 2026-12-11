"""Kiểm thử hồi quy tracking, bỏ phiếu thời gian và bộ đệm video."""

from threading import Event

import numpy as np
import pytest

from .temporal import TemporalVotes
from .tracking import ByteTracker


BOX = np.array([[0.1, 0.2, 0.3, 0.5]])
EMPTY = np.empty((0, 4))


def test_low_confidence_rescues_confirmed_id_but_cannot_create_one():
    """Kiểm tra box yếu giữ ID cũ nhưng không tạo ID mới, và ID mất quá lâu bị loại."""
    tracker = ByteTracker(.25, .10, .25, .30, .40, 1.0)
    low, high = np.array([.14]), np.array([.9])
    assert tracker.update(BOX, low, 0) == []
    (new,) = tracker.update(BOX, high, .25)
    track_id = new.id
    (confirmed,) = tracker.update(BOX, high, .50)
    assert confirmed.hits == 2 and confirmed.id == track_id
    (rescued,) = tracker.update(BOX, low, .75)
    assert rescued.id == track_id and rescued.association == "low" and rescued.detection == 0
    (lost,) = tracker.update(EMPTY, np.empty(0), 1.0)
    assert lost.detection is None
    (back,) = tracker.update(BOX, high, 1.5)
    assert back.id == track_id
    assert tracker.update(EMPTY, np.empty(0), 2.6) == []


def test_votes_ignore_missing_frames_and_expire():
    """Kiểm tra thiếu quan sát không tạo phiếu và phiếu quá tuổi làm cảnh báo tắt."""
    votes = TemporalVotes(3, 5, 1.5, .6)
    assert votes.update(0, [1], {1: .8})[1] == []
    assert votes.update(.25, [1], {})[0][1]["observations"] == 1
    assert votes.update(.5, [1], {1: .8})[1] == []
    assert votes.update(.75, [1], {1: .8})[1] == [(1, "start", "vote_threshold")]
    assert votes.update(1.51, [1], {})[1] == [(1, "end", "votes_below_threshold")]
    assert votes.update(1.75, [2], {2: .8})[0][2]["positive_votes"] == 1


def test_file_sampling_and_latest_slot(monkeypatch):
    """Kiểm tra lịch lấy mẫu PTS và chính sách giữ đúng một frame mới nhất."""
    pytest.importorskip("av")
    from . import media

    frames = [media.Frame(i, i / 30, 0, None) for i in range(31)]
    sampled = list(media.sample_file(frames, 4))
    assert [row.index for row in sampled] == [0, 8, 15, 23, 30]

    produced = Event()

    def reader(*_args):
        """Phát chuỗi frame giả lập để kiểm tra worker khi producer chạy nhanh hơn."""
        yield from frames
        produced.set()

    monkeypatch.setattr(media, "read_frames", reader)
    stats = {"overwritten_frames": 0}
    with media.LatestFrame("fake", None, stats) as live:
        assert produced.wait(2)
        assert [row.index for row in live.frames(4)] == [30]
    assert stats["overwritten_frames"] == 30


def test_replay_interpolates_only_box_geometry():
    """Kiểm tra nội suy giữ nguyên phiếu và không dùng cảnh báo của frame tương lai."""
    pytest.importorskip("av")
    from .render_replay import replay_record

    first = {"id": 1, "observed": True, "box_xyxy": [0, 0, .4, .4],
             "alert": False, "positive_votes": 2, "association": "high"}
    second = {**first, "box_xyxy": [.2, .2, .6, .6], "alert": True, "positive_votes": 3}
    rows = [{"tracks": [first]}, {"tracks": [second]}]
    (preview,) = replay_record(rows, [0, .25], 4, .125)["tracks"]
    assert preview["box_xyxy"] == pytest.approx([.1, .1, .5, .5])
    assert not preview["alert"] and preview["positive_votes"] == 2
    assert preview["association"] == "high~"
    assert replay_record(rows, [0, .25], 8, .25)["tracks"] == [second]
    assert replay_record(rows, [0, .25], 25, .9)["tracks"] == []
