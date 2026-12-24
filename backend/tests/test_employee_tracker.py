"""ByteTrack employee tracker wrapper tests (real ``trackers`` ByteTrack)."""

from __future__ import annotations

import numpy as np
import pytest

from services.employee_detector import COCO_KEYPOINT_NAMES, EmployeeDetection, Keypoint
from services.employee_tracker import EmployeeTracker, TrackedEmployee


def _det(x1: float, y1: float, x2: float, y2: float, confidence: float = 0.9) -> EmployeeDetection:
    keypoints = tuple(
        Keypoint(name, (x1 + x2) / 2, y1 + 0.1 * (y2 - y1), 0.9) for name in COCO_KEYPOINT_NAMES
    )
    return EmployeeDetection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence, class_id=0, keypoints=keypoints)


def test_tracking_id_remains_stable_for_moving_employee():
    tracker = EmployeeTracker(lost_track_buffer=20, frame_rate=10.0)
    seen_ids: list[int] = []
    frames_with_output = 0
    for frame in range(8):
        x = 100 + frame * 5
        tracks = tracker.update([_det(x, 100, x + 80, 300)])
        if frame == 0:
            # ByteTrack confirms a new track after minimum_consecutive_frames (default 2).
            assert tracks == []
            continue
        assert len(tracks) == 1
        track = tracks[0]
        assert isinstance(track, TrackedEmployee)
        seen_ids.append(track.tracking_id)
        assert track.matched_detection is True
        assert len(track.keypoints) == 17
        assert track.class_name == "person" and track.class_id == 0
        assert track.bbox[0] == pytest.approx(x, abs=3.0)
        assert 0.5 <= track.confidence <= 1.0
        frames_with_output += 1
    assert frames_with_output == 7
    assert len(set(seen_ids)) == 1  # completely stable ID across motion


def test_two_employees_get_distinct_ids():
    tracker = EmployeeTracker(lost_track_buffer=20, frame_rate=10.0)
    ids: set[int] = set()
    for frame in range(6):
        tracks = tracker.update([_det(40, 100, 120, 320), _det(420, 90, 500, 310)])
        for track in tracks:
            ids.add(track.tracking_id)
        if frame >= 2:
            assert len(tracks) == 2
    assert len(ids) == 2


def test_empty_detections_return_empty_list():
    tracker = EmployeeTracker()
    assert tracker.update([]) == []


def test_reset_clears_tracks():
    tracker = EmployeeTracker(lost_track_buffer=20, frame_rate=10.0)
    for _ in range(4):
        tracks = tracker.update([_det(100, 100, 180, 300)])
    assert len(tracks) == 1
    tracker.reset()
    # After reset the same detection needs to be confirmed again.
    first = tracker.update([_det(100, 100, 180, 300)])
    assert first == []
    second = tracker.update([_det(100, 100, 180, 300)])
    assert len(second) == 1


def test_low_confidence_detection_does_not_create_track_immediately():
    tracker = EmployeeTracker(track_activation_threshold=0.5, frame_rate=10.0)
    tracks = tracker.update([_det(100, 100, 180, 300, confidence=0.1)])
    assert tracks == []


def test_tracked_employee_geometry_helpers():
    track = TrackedEmployee(
        tracking_id=7, x1=10, y1=20, x2=110, y2=220, confidence=0.81234, matched_detection=True,
        keypoints=(Keypoint("nose", 60, 50, 0.9),),
    )
    assert (track.width, track.height, track.area) == (100.0, 200.0, 20000.0)
    assert track.center == (60.0, 120.0)
    assert track.bbox == (10.0, 20.0, 110.0, 220.0)
    payload = track.to_dict()
    assert payload["tracking_id"] == 7
    assert payload["employee_tracking_id"] == "TRK-0007"
    assert payload["confidence"] == 0.8123
    assert payload["keypoints"][0]["name"] == "nose"


def test_tracker_reports_missing_byte_track_dependency(monkeypatch):
    import builtins

    from services.employee_tracker import EmployeeTrackerError

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "trackers":
            raise ImportError("no trackers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    tracker = EmployeeTracker()
    with pytest.raises(EmployeeTrackerError, match="ByteTrack"):
        tracker.update([_det(10, 10, 90, 200)])
