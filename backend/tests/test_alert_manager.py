"""Incident deduplication state machine + alert persistence/review tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from database import Database
from models import Alert, Job, UploadedVideo
from services.alert_manager import (
    AlertManager,
    NewIncidentSignal,
    ViolationIncidentTracker,
    ViolationObservation,
    build_videochat_context,
    media_url,
    serialize_alert,
)
from services.videochat3_analyzer import VideoChatAnalysis
from tests.conftest import make_frames, make_settings


def _obs(
    *,
    tid: int = 1,
    item: str = "mask",
    status: str = "missing",
    ts: float = 0.0,
    frame: int = 0,
    conf: float = 0.72,
    reason: str = "no mask detected on clearly visible face",
) -> ViolationObservation:
    return ViolationObservation(
        tracking_id=tid,
        ppe_item=item,
        status=status,
        rule_id=5,
        rule_code="SOP-MASK-ALL",
        rule_name="Every employee must wear a face mask",
        rule_violated="SOP-MASK-ALL: Every employee must wear a face mask",
        severity="high",
        zone_id=None,
        zone_name="All employees",
        confidence=conf if status in {"missing", "incorrectly_worn"} else None,
        reason=reason,
        frame_index=frame,
        timestamp_sec=ts,
        bbox=(100.0, 80.0, 220.0, 420.0),
        evidence={"ppe_raw_status": status, "rule_code": "SOP-MASK-ALL"},
    )


# ------------------------------------------------------------ incident state machine
def test_violation_is_confirmed_only_after_required_consecutive_frames():
    tracker = ViolationIncidentTracker(confirm_frames=3, candidate_gap_sec=0.8, resolution_grace_sec=1.5)
    assert tracker.update([_obs(ts=0.0, frame=0)], 0.0, 0).new_incidents == []
    assert tracker.update([_obs(ts=0.1, frame=1)], 0.1, 1).new_incidents == []
    update = tracker.update([_obs(ts=0.2, frame=2, conf=0.65)], 0.2, 2)
    assert len(update.new_incidents) == 1
    signal = update.new_incidents[0]
    assert isinstance(signal, NewIncidentSignal)
    assert signal.tracking_id == 1
    assert signal.ppe_item == "mask"
    assert signal.ppe_status == "missing"
    assert signal.violation_type == "missing_ppe"
    assert signal.violation_category == "Missing PPE"
    assert signal.episode == 1
    assert signal.timestamp_sec == pytest.approx(0.2)
    assert signal.timestamp_label == "00:00:00.200"
    assert signal.frame_index == 2
    assert signal.first_violation_ts == pytest.approx(0.0)
    assert signal.confidence == pytest.approx(0.72)
    assert signal.rule_code == "SOP-MASK-ALL"
    assert signal.rule_violated.startswith("SOP-MASK-ALL")
    assert signal.bbox == (100.0, 80.0, 220.0, 420.0)
    assert signal.evidence["episode"] == 1
    assert signal.evidence["confirm_frames_required"] == 3
    assert signal.evidence["employee_tracking_id"] == "TRK-0001"
    assert signal.key == (1, "mask")


def test_single_noisy_frame_never_creates_an_alert():
    tracker = ViolationIncidentTracker(confirm_frames=3, candidate_gap_sec=0.8)
    assert tracker.update([_obs(ts=0.0)], 0.0, 0).new_incidents == []
    # No further violation for longer than candidate_gap_sec -> candidate discarded.
    assert tracker.update([], 1.0, 10).new_incidents == []
    # Next violations must start counting from scratch.
    assert tracker.update([_obs(ts=1.1)], 1.1, 11).new_incidents == []
    assert tracker.update([_obs(ts=1.2)], 1.2, 12).new_incidents == []
    assert len(tracker.update([_obs(ts=1.3)], 1.3, 13).new_incidents) == 1


def test_continuous_violation_is_deduplicated_into_one_incident():
    tracker = ViolationIncidentTracker(confirm_frames=3)
    signals = []
    for frame in range(15):
        update = tracker.update([_obs(ts=frame * 0.1, frame=frame)], frame * 0.1, frame)
        signals.extend(update.new_incidents)
        if frame >= 3:
            assert update.new_incidents == []
    assert len(signals) == 1
    assert signals[0].episode == 1
    assert tracker.episode_for((1, "mask")) == 1


def test_brief_resolution_within_grace_keeps_same_incident():
    tracker = ViolationIncidentTracker(confirm_frames=2, resolution_grace_sec=1.5)
    for frame in range(2):
        tracker.update([_obs(ts=frame * 0.1, frame=frame)], frame * 0.1, frame)
    # compliant for 1.0s (< grace): episode stays open
    update = tracker.update([_obs(status="detected", ts=0.5, frame=5, conf=None)], 0.5, 5)
    assert update.closed_incidents == []
    # violation resumes within grace -> no duplicate incident
    update = tracker.update([_obs(ts=0.9, frame=9)], 0.9, 9)
    assert update.new_incidents == []
    assert update.closed_incidents == []
    assert tracker.episode_for((1, "mask")) == 1


def test_resolution_beyond_grace_closes_episode_and_new_violation_gets_new_episode():
    tracker = ViolationIncidentTracker(confirm_frames=2, resolution_grace_sec=1.5)
    for frame in range(2):
        tracker.update([_obs(ts=frame * 0.1, frame=frame)], frame * 0.1, frame)
    tracker.attach_alert((1, "mask"), 42)

    # 1.6s after last violation -> episode closes.
    update = tracker.update([], 1.8, 18)
    assert len(update.closed_incidents) == 1
    closed = update.closed_incidents[0]
    assert closed.key == (1, "mask")
    assert closed.episode == 1
    assert closed.alert_id == 42
    assert closed.last_violation_ts == pytest.approx(0.1)
    assert closed.last_violation_frame == 1
    assert tracker.episode_for((1, "mask")) is None

    # New continuous violation -> episode 2 -> new incident.
    assert tracker.update([_obs(ts=2.0, frame=20)], 2.0, 20).new_incidents == []
    update = tracker.update([_obs(ts=2.1, frame=21)], 2.1, 21)
    assert len(update.new_incidents) == 1
    assert update.new_incidents[0].episode == 2
    assert update.new_incidents[0].timestamp_label == "00:00:02.100"


def test_closure_happens_when_gap_exceeds_grace_on_next_observation():
    tracker = ViolationIncidentTracker(confirm_frames=2, resolution_grace_sec=1.5)
    for frame in range(2):
        tracker.update([_obs(ts=frame * 0.1)], frame * 0.1, frame)
    tracker.attach_alert((1, "mask"), 7)
    # At t=2.0 a violation observation arrives; gap 1.9s > grace -> old episode closes first,
    # new candidate starts at episode 2 (not yet confirmed).
    update = tracker.update([_obs(ts=2.0, frame=20)], 2.0, 20)
    assert len(update.closed_incidents) == 1
    assert update.closed_incidents[0].alert_id == 7
    assert update.new_incidents == []
    assert tracker.episode_for((1, "mask")) == 2


def test_different_items_and_employees_are_independent_incidents():
    tracker = ViolationIncidentTracker(confirm_frames=2)
    signals = []
    for frame in range(2):
        update = tracker.update(
            [_obs(tid=1, item="mask", ts=frame * 0.1), _obs(tid=2, item="mask", ts=frame * 0.1, conf=0.6)],
            frame * 0.1,
            frame,
        )
        signals.extend(update.new_incidents)
    # Two mask observations for track 1 gloves in the same frame count as two confirmations.
    update = tracker.update(
        [
            _obs(tid=1, item="gloves", ts=0.2, status="incorrectly_worn"),
            _obs(tid=1, item="gloves", ts=0.2, status="incorrectly_worn"),
        ],
        0.2,
        2,
    )
    signals.extend(update.new_incidents)
    keys = {(s.tracking_id, s.ppe_item, s.episode) for s in signals}
    assert keys == {(1, "mask", 1), (2, "mask", 1), (1, "gloves", 1)}
    assert len(signals) == 3


def test_incorrectly_worn_status_produces_wrong_category():
    tracker = ViolationIncidentTracker(confirm_frames=1)
    update = tracker.update([_obs(status="incorrectly_worn", conf=0.6)], 0.2, 2)
    signal = update.new_incidents[0]
    assert signal.ppe_status == "incorrectly_worn"
    assert signal.violation_type == "incorrectly_worn_ppe"
    assert signal.violation_category == "Incorrectly Worn PPE"


def test_unknown_item_or_non_violation_status_is_ignored():
    tracker = ViolationIncidentTracker(confirm_frames=1)
    assert tracker.update([_obs(item="vest")], 0.0, 0).new_incidents == []
    assert tracker.update([_obs(status="detected")], 0.1, 1).new_incidents == []
    assert tracker.update([_obs(status="unable_to_determine")], 0.2, 2).new_incidents == []


def test_finalize_closes_confirmed_and_discards_unconfirmed():
    tracker = ViolationIncidentTracker(confirm_frames=2)
    tracker.update([_obs(tid=1, item="mask", ts=0.0), _obs(tid=2, item="mask", ts=0.0)], 0.0, 0)
    tracker.update([_obs(tid=1, item="mask", ts=0.1)], 0.1, 1)
    tracker.attach_alert((1, "mask"), 11)
    update = tracker.finalize(5.0)
    assert [(c.tracking_id, c.ppe_item, c.alert_id) for c in update.closed_incidents] == [(1, "mask", 11)]
    assert tracker.episode_for((1, "mask")) is None
    assert tracker.episode_for((2, "mask")) is None
    assert tracker.finalize(6.0).closed_incidents == []


# --------------------------------------------------------------- alert persistence
@pytest.fixture
def env(tmp_path):
    settings = make_settings(tmp_path)
    db = Database(settings.sqlalchemy_url)
    db.create_all()
    with db.session() as session:
        session.add(Job(id="job1", status="processing", stage="Test", progress=0.5))
        session.add(
            UploadedVideo(
                id="job1", original_filename="site.mp4", extension=".mp4", size_bytes=1234, source_path="source.mp4"
            )
        )
        session.commit()
    manager = AlertManager(db.SessionLocal, jobs_dir=settings.jobs_dir)
    yield settings, db, manager
    db.dispose()


def _signal(
    *, tid: int = 3, item: str = "helmet", status: str = "missing", episode: int = 1, ts: float = 2.5, conf: float = 0.66
) -> NewIncidentSignal:
    return NewIncidentSignal(
        tracking_id=tid,
        ppe_item=item,
        ppe_status=status,
        violation_type="missing_ppe" if status == "missing" else "incorrectly_worn_ppe",
        violation_category="Missing PPE" if status == "missing" else "Incorrectly Worn PPE",
        episode=episode,
        timestamp_sec=ts,
        timestamp_label="00:00:02.500",
        frame_index=25,
        first_violation_ts=ts - 0.2,
        last_violation_ts=ts,
        confidence=conf,
        rule_id=7,
        rule_code="SOP-HELMET-ZONE",
        rule_name="Helmet in designated area",
        rule_violated="SOP-HELMET-ZONE: Helmet in designated area",
        severity="high",
        zone_id=2,
        zone_name="Designated Work Area",
        reason="no helmet detected on clearly visible head",
        bbox=(100.0, 80.0, 220.0, 420.0),
        evidence={"episode": episode, "frame_width": 640, "frame_height": 480},
    )


def test_create_alert_persists_row_screenshot_and_full_payload(env):
    settings, db, manager = env
    frame = make_frames(1)[0]
    alert, created = manager.create_alert(
        "job1", _signal(), annotated_frame=frame, tracking_info={"tracking_id": 3, "confirmation_frame": 25}
    )
    assert created is True
    assert alert.id == 1
    assert alert.incident_id == "INC-00001"
    assert alert.screenshot_path == "alerts/INC-00001.jpg"
    shot = settings.job_dir("job1") / alert.screenshot_path
    assert shot.exists() and shot.stat().st_size > 0
    assert cv2.imread(str(shot)) is not None

    assert manager.count_alerts("job1") == 1
    payload = serialize_alert(alert)
    # Required alert fields
    assert payload["incident_id"] == "INC-00001"
    assert payload["employee_tracking_id"] == "TRK-0003"
    assert payload["tracking_id"] == 3
    assert payload["violation_category"] == "Missing PPE"
    assert payload["violation_type"] == "missing_ppe"
    assert payload["missing_ppe_item"] == "helmet"
    assert payload["missing_ppe_label"] == "Safety Helmet"
    assert payload["ppe_status"] == "missing"
    assert payload["timestamp_label"] == "00:00:02.500"
    assert payload["timestamp_sec"] == pytest.approx(2.5)
    assert payload["screenshot_url"] == "/media/jobs/job1/alerts/INC-00001.jpg"
    assert payload["detection_confidence"] == pytest.approx(0.66)
    assert payload["sop_rule_violated"] == "SOP-HELMET-ZONE: Helmet in designated area"
    assert payload["sop_rule_code"] == "SOP-HELMET-ZONE"
    assert payload["zone_name"] == "Designated Work Area"
    assert payload["review_status"] == "pending"
    assert payload["videochat"]["status"] == "pending"
    assert payload["videochat"]["analysis"] is None
    assert payload["episode"] == 1
    assert payload["evidence"]["tracking"]["confirmation_frame"] == 25
    assert payload["evidence"]["frame_width"] == 640
    assert payload["created_at"] and payload["updated_at"]

    context = build_videochat_context(alert)
    assert context["incident_id"] == "INC-00001"
    assert context["employee_tracking_id"] == "TRK-0003"
    assert context["missing_ppe_item_label"] == "Safety Helmet"
    assert context["sop_rule_violated"].startswith("SOP-HELMET-ZONE")


def test_create_alert_deduplicates_same_episode_and_allows_next_episode(env):
    _, _, manager = env
    first, created_first = manager.create_alert("job1", _signal(episode=1))
    again, created_again = manager.create_alert("job1", _signal(episode=1))
    assert created_first is True and created_again is False
    assert again.id == first.id
    assert manager.count_alerts("job1") == 1

    second, created_second = manager.create_alert("job1", _signal(episode=2))
    assert created_second is True and second.id != first.id
    assert second.incident_id == "INC-00002"
    # A different PPE item for the same employee is a separate incident.
    third, _ = manager.create_alert("job1", _signal(item="mask", episode=1))
    assert third.id == 3
    assert manager.count_alerts("job1") == 3


def test_db_unique_constraint_guards_duplicate_episode(env):
    _, db, manager = env
    manager.create_alert("job1", _signal(episode=1))
    with db.session() as session:
        session.add(
            Alert(
                job_id="job1", tracking_id=3, missing_ppe_item="helmet", ppe_status="missing",
                violation_type="missing_ppe", violation_category="Missing PPE", episode=1,
                sop_rule_code="SOP-HELMET-ZONE", sop_rule_violated="x", timestamp_label="00:00:02.500",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()


def test_finish_incident_extends_end_time_and_set_clip(env):
    _, _, manager = env
    alert, _ = manager.create_alert("job1", _signal(ts=2.5))
    assert alert.incident_end_sec == pytest.approx(2.5)
    manager.finish_incident(alert.id, 4.25, 42)
    updated = manager.get_alert(alert.id)
    assert updated.incident_end_sec == pytest.approx(4.25)
    # never shrinks
    manager.finish_incident(alert.id, 3.0, 30)
    assert manager.get_alert(alert.id).incident_end_sec == pytest.approx(4.25)
    manager.set_clip(alert.id, "alerts/INC-00001_clip.mp4")
    payload = serialize_alert(manager.get_alert(alert.id))
    assert payload["clip_url"] == "/media/jobs/job1/alerts/INC-00001_clip.mp4"


@pytest.mark.parametrize("status", ["available", "unavailable", "error", "mock"])
def test_update_videochat_stores_each_status(env, status):
    _, _, manager = env
    alert, _ = manager.create_alert("job1", _signal())
    analysis = VideoChatAnalysis(
        status=status,
        backend="http" if status != "mock" else "mock",
        model_id="MCG-NJU/VideoChat3-4B",
        verdict={"available": "supports", "unavailable": "unavailable", "error": "unclear", "mock": "mock"}[status],
        supports_incident=True if status == "available" else None,
        analysis="Verdict: SUPPORTS\nObservation: worker has no helmet",
        error="boom" if status == "error" else None,
        latency_ms=123,
    )
    manager.update_videochat(alert.id, analysis)
    payload = serialize_alert(manager.get_alert(alert.id))
    assert payload["videochat"]["status"] == status
    assert payload["videochat"]["backend"] == analysis.backend
    assert payload["videochat"]["latency_ms"] == 123
    assert payload["videochat"]["analyzed_at"] is not None
    assert payload["videochat"]["model_id"] == "MCG-NJU/VideoChat3-4B"
    if status == "error":
        assert payload["videochat"]["error"] == "boom"
    # VideoChat never alters the detector/SOP decision fields.
    assert payload["review_status"] == "pending"
    assert payload["missing_ppe_item"] == "helmet"
    assert payload["detection_confidence"] == pytest.approx(0.66)


def test_update_review_workflow(env):
    _, _, manager = env
    alert, _ = manager.create_alert("job1", _signal())
    assert alert.reviewed_at is None

    confirmed = manager.update_review(alert.id, "confirmed", "  Verified by supervisor  ")
    assert confirmed.review_status == "confirmed"
    assert confirmed.review_notes == "Verified by supervisor"
    assert confirmed.reviewed_at is not None
    reviewed_at = confirmed.reviewed_at

    dismissed = manager.update_review(alert.id, "dismissed", "")
    assert dismissed.review_status == "dismissed"
    assert dismissed.review_notes is None
    assert dismissed.reviewed_at is not None

    pending = manager.update_review(alert.id, "pending", None)
    assert pending.review_status == "pending"
    assert pending.review_notes is None
    assert pending.reviewed_at is None
    assert reviewed_at is not None

    with pytest.raises(ValueError, match="review status"):
        manager.update_review(alert.id, "approved-please")
    assert manager.update_review(99999, "confirmed") is None


def test_list_alerts_filters_and_orders(env):
    _, _, manager = env
    a1, _ = manager.create_alert("job1", _signal(tid=1, item="mask", episode=1))
    a2, _ = manager.create_alert("job1", _signal(tid=2, item="gloves", episode=1))
    manager.update_review(a2.id, "confirmed")
    assert {a.id for a in manager.list_alerts("job1")} == {a1.id, a2.id}
    assert manager.list_alerts("other-job") == []
    assert manager.count_alerts() == 2
    assert manager.list_alerts("job1", limit=1)[0].id == a2.id  # newest first


def test_media_url_and_serialize_on_detached_alert(env):
    _, _, manager = env
    assert media_url("job1", "alerts/INC-00001.jpg") == "/media/jobs/job1/alerts/INC-00001.jpg"
    assert media_url("job1", None) is None
    assert media_url("job 1", r"alerts\a b.jpg") == "/media/jobs/job%201/alerts/a%20b.jpg"
    alert, _ = manager.create_alert("job1", _signal())
    payload = serialize_alert(alert)  # detached ORM instance after session close
    assert payload["job_id"] == "job1"
    assert payload["is_high_confidence"] is True
