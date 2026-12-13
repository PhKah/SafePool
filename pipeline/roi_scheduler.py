"""Chọn track có box thật để phân loại trong giới hạn ROI của từng frame."""

from math import inf


def focus_evidence(eligible, votes, last_classified, now, revisit_s):
    """Lọc track đang nghi ngờ theo khoảng cách PTS kể từ lần phân loại gần nhất."""
    return {track.id: count for track in eligible if track.id not in votes.alerts
            if now - last_classified.get(track.id, -inf) >= revisit_s
            if (count := votes.recent_positives(track.id, now)) > 0}


def select_rois(eligible, scores, alerts, last_classified, max_rois, reserve_rois=0, *,
                focus_rois=0, evidence=None):
    """Cấp lượt cho track có tín hiệu nghi ngờ, track chờ lâu và các track còn lại."""
    ordered = sorted(eligible, key=lambda track: (
        track.id not in alerts, last_classified.get(track.id, -1),
        -scores[track.detection], track.id,
    ))
    if not (reserve_rois or focus_rois):
        return ordered[:max_rois]
    pending = [track for track in ordered if track.id not in alerts]
    evidence = evidence or {}
    focused = sorted((track for track in pending if track.id in evidence),
                     key=lambda track: -evidence[track.id])[:focus_rois]
    focused_ids = {track.id for track in focused}
    reserved = [track for track in pending if track.id not in focused_ids][:reserve_rois]
    selected = focused + reserved
    reserved_ids = {track.id for track in selected}
    remaining = [track for track in ordered if track.id not in reserved_ids]
    return selected + remaining[:max_rois - len(selected)]
