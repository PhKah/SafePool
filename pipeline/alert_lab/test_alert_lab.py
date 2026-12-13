"""Hồi quy hành vi cảnh báo, hạn mức ROI và cách tính chỉ số theo sự kiện."""

from types import SimpleNamespace

from pipeline.alert_lab.evaluate import Episode, collect_episodes, replay, score
from pipeline.roi_scheduler import focus_evidence, select_rois
from pipeline.temporal import TemporalVotes


def test_hysteresis_holds_single_weak_sample_but_clears_on_negative_streak():
    """Giữ cảnh báo qua một quan sát yếu, tắt sau hai quan sát âm."""
    policy = TemporalVotes(3, 5, 1.5, .6, method="hysteresis")
    changes = [policy.update(t, [1], {1: p})[1]
               for t, p in zip((0, .25, .5, .75, 1.0), (.9, .9, .9, .1, .1))]
    assert changes == [[], [], [(1, "start", "vote_threshold")], [], [(1, "end", "negative_streak")]]


def test_ema_uses_elapsed_time_and_stale_evidence_expires():
    """Khoảng cách thời gian ảnh hưởng điểm EMA, thiếu quan sát lâu làm tắt cảnh báo."""
    fast = TemporalVotes(2, 5, 1.5, .6, method="ema")
    slow = TemporalVotes(2, 5, 1.5, .6, method="ema")
    for policy in (fast, slow):
        assert policy.update(0, [1], {1: .1})[1] == []
    assert fast.update(.1, [1], {1: .9})[1] == []
    assert slow.update(1.0, [1], {1: .9})[1] == [(1, "start", "ema_threshold")]
    assert slow.update(1.5, [1], {})[1] == []
    assert slow.update(2.6, [1], {})[1] == [(1, "end", "evidence_expired")]


def test_reserved_rois_protect_waiting_tracks_without_increasing_budget():
    """Dành lượt cho track chờ lâu, giữ hạn mức và tận dụng lượt trống."""
    tracks = [SimpleNamespace(id=i, detection=i) for i in range(4)]
    scores = [.8, .8, .8, .8]
    ages = {0: 1, 1: 1, 2: 8, 3: 4}
    def ids(active, budget, reserved):
        """Lấy thứ tự ID được chọn trong ca kiểm thử."""
        return [track.id for track in select_rois(tracks, scores, active, ages, budget, reserved)]
    assert ids({0, 1}, 2, 0) == [0, 1]
    assert ids({0, 1}, 2, 1) == [3, 0]
    assert ids({0, 1, 2, 3}, 2, 1) == [0, 1]
    selected = select_rois(tracks, scores, {0}, ages, 3, 1, focus_rois=1, evidence={2: 2, 3: 1})
    assert [track.id for track in selected] == [2, 1, 0]


def test_recent_positive_evidence_uses_only_votes_within_age():
    """Giữ ưu tiên cho tín hiệu gần đây và giải phóng lượt khi tín hiệu hết hạn."""
    policy = TemporalVotes(3, 5, 1.5, .6)
    policy.update(1.0, [1], {1: .9})
    assert policy.recent_positives(1, 2) == 1
    assert policy.recent_positives(1, 2.6) == 0


def test_hysteresis_support_expires_without_fabricating_negative_votes():
    """Tắt khi phiếu dương quá cũ và chỉ bật lại khi có quan sát dương mới."""
    policy = TemporalVotes(2, 5, 1.5, .6, method="hysteresis", support_age=.5)
    assert policy.update(0, [1], {1: .9})[1] == []
    assert policy.update(.25, [1], {1: .9})[1] == [(1, "start", "vote_threshold")]
    assert policy.update(.75, [1], {})[1] == []
    snapshot, changes = policy.update(1.0, [1], {})
    assert snapshot[1]["positive_votes"] == 2
    assert changes == [(1, "end", "positive_support_expired")]
    assert policy.update(1.1, [1], {1: .5})[1] == []
    assert policy.update(1.2, [1], {1: .9})[1] == [(1, "start", "vote_threshold")]


def test_focused_revisit_uses_pts_and_keeps_other_slots_available():
    """Giãn riêng quyền ưu tiên theo PTS, track vẫn có thể nhận lượt thường."""
    policy = TemporalVotes(2, 5, 1.5, .6)
    policy.update(1, [0, 1], {0: .9})
    policy.update(1.25, [0, 1], {1: .9})
    tracks = [SimpleNamespace(id=i, detection=i) for i in (0, 1)]
    evidence = focus_evidence(tracks, policy, {0: 1, 1: 1.25}, 1.5, .4)
    assert evidence == {0: 1}
    assert select_rois(tracks, [.8, .8], set(), {0: 1, 1: 1.25}, 2, focus_rois=1,
                       evidence=evidence) == tracks


def test_strong_evidence_requires_consecutive_observations_within_time_limit():
    """Chỉ bật nhanh khi hai quan sát thật liên tiếp vượt ngưỡng mạnh và đủ gần nhau."""
    policy = TemporalVotes(4, 5, 1.5, .6, method="hysteresis", strong_threshold=.95, strong_age=.75)
    assert policy.update(0, [1], {1: .98})[1] == []
    assert policy.update(1, [1], {1: .97})[1] == []
    assert policy.update(1.25, [1], {1: .2})[1] == []
    assert policy.update(1.5, [1], {1: .97})[1] == []
    assert policy.update(1.75, [1], {})[1] == []
    assert policy.update(2.0, [1], {1: .99})[1] == [(1, "start", "strong_evidence")]


def test_replay_filters_geometry_without_turning_missing_evidence_into_negative():
    """Bỏ qua box quá to với bộ lọc hình học; chấm cùng dữ liệu đầu vào."""
    rows = [{"timestamp_s": t, "tracks": [{"id": 1, "p_drowning": .9, "box_xyxy": [0, 0, 1, 1]}]}
            for t in (0, .25, .5)]
    changes, covered = replay(rows, {})
    assert covered == 1
    assert collect_episodes(changes, .5) == [Episode(1, .5, .5, "run_finished", "vote_threshold")]
    assert replay(rows, {"max_area": .25}) == ([], 0)


def test_event_scoring_joins_verified_aliases_and_limits_false_alerts_to_reviewed_time():
    """Tính TTD theo người, tách cảnh báo lặp qua đổi ID và các cảnh báo chưa xác minh."""
    labels = {"events": [{"id": "case", "start_s": 2, "end_s": 5, "tracks": [
        {"id": 8, "start_s": 2, "end_s": 3},
        {"id": 9, "start_s": 3, "end_s": 5},
    ]}], "reviewed_ranges": [[0, 6]]}
    episodes = [Episode(8, 2.2, 3, ""), Episode(9, 4, 5, ""),
                Episode(20, 4, 4.5, ""), Episode(21, 7, 8, "")]
    result = score(episodes, labels, 0, 9)
    assert result["recall"] == 1 and result["ttd_median_s"] == .2
    assert result["duplicate_alerts"] == 1
    assert result["false_alerts_per_minute"] == 10
    assert result["unreviewed_alerts"] == 1
    assert score(episodes, labels, 0, 4)["recall"] is None
    assert score(episodes, {}, 0, 9)["false_alerts"] is None
