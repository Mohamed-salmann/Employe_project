"""Violation alert persistence, incident episode tracking and serialization.

`ViolationIncidentTracker` turns frame-level SOP observations into deduplicated
continuous incidents:

* A violation candidate must be observed for ``confirm_frames`` frames within a
  short candidate window before it is confirmed. A single noisy frame never
  creates an alert.
* Once confirmed, further frames of the same continuous violation for the same
  employee (ByteTrack ID) and PPE item keep updating the same episode - no
  duplicate alert is created.
* If the item is detected / not required / uncertain for longer than
  ``resolution_grace_sec`` the episode closes. A later new violation by the same
  employee and item gets a new episode number and therefore a new incident.
* The database adds a UNIQUE(job_id, tracking_id, missing_ppe_item, episode)
  constraint as a second dedupe guard.

`AlertManager` is the single writer for alert rows and evidence artefacts.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from models import Alert, REVIEW_STATUSES, PPE_ITEM_LABELS
from services.ppe_detector import PPE_ITEMS
from services.videochat3_analyzer import VideoChatAnalysis
from utils import format_timestamp, utc_iso, utcnow

logger = logging.getLogger(__name__)

_PPE_INDEX = {item: index for index, item in enumerate(PPE_ITEMS)}


# --------------------------------------------------------------------- media
def media_url(job_id: str, rel_path: str | None) -> str | None:
    if not rel_path:
        return None
    cleaned = str(rel_path).replace("\\", "/").lstrip("/")
    return f"/media/jobs/{quote(str(job_id), safe='')}/{quote(cleaned, safe='/')}"


def _rel_to_job(path: str | Path | None, job_dir: Path) -> str | None:
    if not path:
        return None
    p = Path(path)
    try:
        return p.resolve().relative_to(job_dir.resolve()).as_posix()
    except Exception:
        return p.as_posix()


# ------------------------------------------------------------ incident signals
@dataclass
class ViolationObservation:
    """One employee/PPE-item observation for the current frame."""

    tracking_id: int
    ppe_item: str
    status: str  # missing | incorrectly_worn | detected | unable_to_determine | not_required
    rule_id: int | None = None
    rule_code: str | None = None
    rule_name: str | None = None
    rule_violated: str | None = None
    severity: str = "high"
    zone_id: int | None = None
    zone_name: str | None = None
    confidence: float | None = None
    reason: str = ""
    frame_index: int = 0
    timestamp_sec: float = 0.0
    bbox: tuple[float, float, float, float] | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class NewIncidentSignal:
    """Emitted once when a continuous violation episode is confirmed."""

    tracking_id: int
    ppe_item: str
    ppe_status: str  # missing | incorrectly_worn
    violation_type: str
    violation_category: str
    episode: int
    timestamp_sec: float
    timestamp_label: str
    frame_index: int
    first_violation_ts: float
    last_violation_ts: float
    confidence: float
    rule_id: int | None
    rule_code: str
    rule_name: str
    rule_violated: str
    severity: str
    zone_id: int | None
    zone_name: str | None
    reason: str
    bbox: tuple[float, float, float, float] | None
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, str]:
        return (int(self.tracking_id), str(self.ppe_item))


@dataclass
class ClosedIncident:
    key: tuple[int, str]
    tracking_id: int
    ppe_item: str
    episode: int
    alert_id: int | None
    last_violation_ts: float
    last_violation_frame: int
    violation_frames: int


@dataclass
class IncidentUpdate:
    new_incidents: list[NewIncidentSignal] = field(default_factory=list)
    closed_incidents: list[ClosedIncident] = field(default_factory=list)
    active_alert_ids: list[int] = field(default_factory=list)


@dataclass
class _Episode:
    tracking_id: int
    ppe_item: str
    episode: int
    ppe_status: str
    violation_type: str
    violation_category: str
    rule_id: int | None
    rule_code: str
    rule_name: str
    rule_violated: str
    severity: str
    zone_id: int | None
    zone_name: str | None
    reason: str
    bbox: tuple[float, float, float, float] | None
    candidate_frames: int = 0
    confirmed: bool = False
    alert_id: int | None = None
    first_violation_ts: float = 0.0
    last_violation_ts: float = 0.0
    last_violation_frame: int = 0
    violation_frames: int = 0
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)


class ViolationIncidentTracker:
    """State machine that deduplicates continuous employee/PPE violations."""

    def __init__(
        self,
        confirm_frames: int = 3,
        candidate_gap_sec: float = 0.8,
        resolution_grace_sec: float = 1.5,
    ) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.candidate_gap_sec = max(0.0, float(candidate_gap_sec))
        self.resolution_grace_sec = max(0.0, float(resolution_grace_sec))
        self._states: dict[tuple[int, str], _Episode] = {}
        self._next_episode: dict[tuple[int, str], int] = defaultdict(lambda: 1)
        self._lock = threading.Lock()

    @staticmethod
    def _violation_category(status: str) -> tuple[str, str]:
        if status == "incorrectly_worn":
            return "incorrectly_worn_ppe", "Incorrectly Worn PPE"
        return "missing_ppe", "Missing PPE"

    def _close(self, state: _Episode, closed: list[ClosedIncident]) -> None:
        key = (state.tracking_id, state.ppe_item)
        closed.append(
            ClosedIncident(
                key=key,
                tracking_id=state.tracking_id,
                ppe_item=state.ppe_item,
                episode=state.episode,
                alert_id=state.alert_id,
                last_violation_ts=state.last_violation_ts,
                last_violation_frame=state.last_violation_frame,
                violation_frames=state.violation_frames,
            )
        )
        self._next_episode[key] = state.episode + 1
        self._states.pop(key, None)

    def update(
        self,
        observations: list[ViolationObservation],
        timestamp_sec: float,
        frame_index: int = 0,
    ) -> IncidentUpdate:
        now = float(timestamp_sec)
        new_incidents: list[NewIncidentSignal] = []
        closed: list[ClosedIncident] = []
        with self._lock:
            # 1. Expire candidates / close confirmed episodes that stopped violating.
            for key, state in list(self._states.items()):
                gap = now - state.last_violation_ts
                if state.confirmed:
                    if gap > self.resolution_grace_sec:
                        self._close(state, closed)
                elif state.candidate_frames > 0 and gap > self.candidate_gap_sec:
                    self._states.pop(key, None)

            # 2. Process this frame's observations in a deterministic order.
            ordered = sorted(
                observations or [],
                key=lambda o: (int(o.tracking_id), _PPE_INDEX.get(str(o.ppe_item), 99), str(o.ppe_item)),
            )
            for obs in ordered:
                item = str(obs.ppe_item)
                if item not in PPE_ITEMS:
                    continue
                key = (int(obs.tracking_id), item)
                if obs.status not in {"missing", "incorrectly_worn"}:
                    continue
                state = self._states.get(key)
                if state is None:
                    violation_type, violation_category = self._violation_category(obs.status)
                    state = _Episode(
                        tracking_id=int(obs.tracking_id),
                        ppe_item=item,
                        episode=int(self._next_episode[key]),
                        ppe_status=obs.status,
                        violation_type=violation_type,
                        violation_category=violation_category,
                        rule_id=obs.rule_id,
                        rule_code=str(obs.rule_code or ""),
                        rule_name=str(obs.rule_name or ""),
                        rule_violated=str(obs.rule_violated or obs.rule_code or ""),
                        severity=str(obs.severity or "high"),
                        zone_id=obs.zone_id,
                        zone_name=obs.zone_name,
                        reason=obs.reason,
                        bbox=tuple(obs.bbox) if obs.bbox is not None else None,
                    )
                    self._states[key] = state

                obs_ts = float(obs.timestamp_sec) if obs.timestamp_sec else now
                # The frame timestamp is authoritative; observation timestamp is only a fallback.
                event_ts = now if now >= obs_ts else obs_ts
                if state.violation_frames == 0:
                    state.first_violation_ts = event_ts
                state.last_violation_ts = event_ts
                state.last_violation_frame = int(obs.frame_index or frame_index)
                state.violation_frames += 1
                state.confidence = max(state.confidence, float(obs.confidence or 0.0))
                if obs.reason:
                    state.reason = obs.reason
                if obs.bbox is not None:
                    state.bbox = tuple(obs.bbox)
                if obs.evidence:
                    state.evidence.update(obs.evidence)

                if not state.confirmed:
                    state.candidate_frames += 1
                    if state.candidate_frames >= self.confirm_frames:
                        state.confirmed = True
                        evidence = dict(state.evidence)
                        evidence.update(
                            {
                                "episode": state.episode,
                                "employee_tracking_id": f"TRK-{state.tracking_id:04d}",
                                "bbox": [round(float(v), 2) for v in state.bbox] if state.bbox else None,
                                "violation_frames": state.violation_frames,
                                "first_violation_ts": round(state.first_violation_ts, 3),
                                "confirmation_ts": round(event_ts, 3),
                                "confirm_frames_required": self.confirm_frames,
                                "primary_sop_rule": state.rule_violated,
                                "summary": state.reason,
                            }
                        )
                        new_incidents.append(
                            NewIncidentSignal(
                                tracking_id=state.tracking_id,
                                ppe_item=state.ppe_item,
                                ppe_status=state.ppe_status,
                                violation_type=state.violation_type,
                                violation_category=state.violation_category,
                                episode=state.episode,
                                timestamp_sec=event_ts,
                                timestamp_label=format_timestamp(event_ts),
                                frame_index=int(obs.frame_index or frame_index),
                                first_violation_ts=state.first_violation_ts,
                                last_violation_ts=state.last_violation_ts,
                                confidence=state.confidence,
                                rule_id=state.rule_id,
                                rule_code=state.rule_code,
                                rule_name=state.rule_name,
                                rule_violated=state.rule_violated,
                                severity=state.severity,
                                zone_id=state.zone_id,
                                zone_name=state.zone_name,
                                reason=state.reason,
                                bbox=state.bbox,
                                evidence=evidence,
                            )
                        )

            active = [s.alert_id for s in self._states.values() if s.confirmed and s.alert_id is not None]
        return IncidentUpdate(new_incidents=new_incidents, closed_incidents=closed, active_alert_ids=active)

    def attach_alert(self, key: tuple[int, str], alert_id: int) -> None:
        """Link a confirmed in-memory episode to its persisted alert row."""
        with self._lock:
            state = self._states.get((int(key[0]), str(key[1])))
            if state is not None and state.confirmed:
                state.alert_id = int(alert_id)

    def finalize(self, timestamp_sec: float) -> IncidentUpdate:
        """Close all confirmed episodes at end of video (no new incidents)."""
        closed: list[ClosedIncident] = []
        with self._lock:
            for key, state in list(self._states.items()):
                if state.confirmed:
                    # Use the last actual violation time, not the end-of-video timestamp.
                    self._close(state, closed)
                else:
                    self._states.pop(key, None)
        return IncidentUpdate(new_incidents=[], closed_incidents=closed, active_alert_ids=[])

    def active_alert_ids(self) -> list[int]:
        with self._lock:
            return [s.alert_id for s in self._states.values() if s.confirmed and s.alert_id is not None]

    def episode_for(self, key: tuple[int, str]) -> int | None:
        with self._lock:
            state = self._states.get((int(key[0]), str(key[1])))
            return state.episode if state is not None else None


# ------------------------------------------------------------------ alert writer
class AlertManager:
    """Single writer for violation alerts, screenshots and review updates."""

    def __init__(
        self,
        session_factory: Any,
        jobs_dir: str | Path | None = None,
        high_confidence_threshold: float = 0.80,
    ) -> None:
        self.SessionLocal = session_factory
        self.jobs_dir = Path(jobs_dir).resolve() if jobs_dir is not None else None
        self.high_confidence_threshold = float(high_confidence_threshold)

    # --------------------------------------------------------------- artifacts
    def _save_screenshot(self, job_id: str, incident_id: str, frame: np.ndarray | None) -> str | None:
        if frame is None or self.jobs_dir is None:
            return None
        job_dir = self.jobs_dir / str(job_id)
        out = job_dir / "alerts" / f"{incident_id}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 94]):
            raise RuntimeError(f"Could not save incident screenshot: {out}")
        return out.relative_to(job_dir).as_posix()

    # ----------------------------------------------------------------- create
    def create_alert(
        self,
        job_id: str,
        signal: NewIncidentSignal,
        annotated_frame: np.ndarray | None = None,
        tracking_info: dict[str, Any] | None = None,
    ) -> tuple[Alert, bool]:
        """Persist a confirmed incident; repeated calls for the same episode dedupe."""
        with self.SessionLocal() as session:
            existing = session.scalar(
                select(Alert).where(
                    Alert.job_id == job_id,
                    Alert.tracking_id == int(signal.tracking_id),
                    Alert.missing_ppe_item == signal.ppe_item,
                    Alert.episode == int(signal.episode),
                )
            )
            if existing is not None:
                return existing, False
            alert = Alert(
                job_id=job_id,
                tracking_id=int(signal.tracking_id),
                missing_ppe_item=signal.ppe_item,
                ppe_status=signal.ppe_status,
                violation_type=signal.violation_type,
                violation_category=signal.violation_category,
                episode=int(signal.episode),
                zone_id=signal.zone_id,
                zone_name=signal.zone_name,
                sop_rule_id=signal.rule_id,
                sop_rule_code=signal.rule_code,
                sop_rule_violated=signal.rule_violated,
                severity=signal.severity,
                timestamp_sec=float(signal.timestamp_sec),
                timestamp_label=signal.timestamp_label,
                frame_number=int(signal.frame_index),
                incident_start_sec=float(signal.first_violation_ts),
                incident_end_sec=float(signal.last_violation_ts),
                detection_confidence=float(signal.confidence),
                evidence=dict(signal.evidence or {}),
                review_status="pending",
                videochat_status="pending",
            )
            if tracking_info:
                alert.evidence = {**alert.evidence, "tracking": tracking_info}
            session.add(alert)
            try:
                session.flush()  # assigns id -> incident_id
                alert.screenshot_path = self._save_screenshot(job_id, alert.incident_id, annotated_frame)
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = session.scalar(
                    select(Alert).where(
                        Alert.job_id == job_id,
                        Alert.tracking_id == int(signal.tracking_id),
                        Alert.missing_ppe_item == signal.ppe_item,
                        Alert.episode == int(signal.episode),
                    )
                )
                if existing is not None:
                    return existing, False
                raise
            return alert, True

    # ------------------------------------------------------------------ updates
    def get_alert(self, alert_id: int) -> Alert | None:
        with self.SessionLocal() as session:
            return session.get(Alert, int(alert_id))

    def list_alerts(self, job_id: str | None = None, limit: int | None = None) -> list[Alert]:
        with self.SessionLocal() as session:
            stmt = select(Alert)
            if job_id:
                stmt = stmt.where(Alert.job_id == job_id)
            stmt = stmt.order_by(Alert.created_at.desc(), Alert.id.desc())
            if limit is not None:
                stmt = stmt.limit(int(limit))
            return list(session.scalars(stmt).all())

    def count_alerts(self, job_id: str | None = None) -> int:
        return len(self.list_alerts(job_id=job_id))

    def get_alert_by_episode(
        self, job_id: str, tracking_id: int, ppe_item: str, episode: int
    ) -> Alert | None:
        with self.SessionLocal() as session:
            return session.scalar(
                select(Alert).where(
                    Alert.job_id == job_id,
                    Alert.tracking_id == int(tracking_id),
                    Alert.missing_ppe_item == ppe_item,
                    Alert.episode == int(episode),
                )
            )

    def finish_incident(self, alert_id: int, last_violation_ts: float, last_frame: int | None = None) -> Alert | None:
        with self.SessionLocal() as session:
            alert = session.get(Alert, int(alert_id))
            if alert is None:
                return None
            alert.incident_end_sec = max(float(alert.incident_end_sec or 0.0), float(last_violation_ts))
            alert.updated_at = utcnow()
            session.commit()
            return alert

    def set_clip(self, alert_id: int, rel_path: str | None) -> Alert | None:
        with self.SessionLocal() as session:
            alert = session.get(Alert, int(alert_id))
            if alert is None:
                return None
            alert.clip_path = rel_path
            alert.updated_at = utcnow()
            session.commit()
            return alert

    def update_videochat(self, alert_id: int, analysis: VideoChatAnalysis) -> Alert | None:
        with self.SessionLocal() as session:
            alert = session.get(Alert, int(alert_id))
            if alert is None:
                return None
            alert.videochat_status = analysis.status
            alert.videochat_verdict = analysis.verdict
            alert.videochat_supports = analysis.supports_incident
            alert.videochat_analysis = analysis.analysis
            alert.videochat_raw_response = analysis.raw_response
            alert.videochat_model = analysis.model_id
            alert.videochat_backend = analysis.backend
            alert.videochat_latency_ms = analysis.latency_ms
            alert.videochat_error = analysis.error
            alert.videochat_analyzed_at = utcnow()
            alert.updated_at = utcnow()
            session.commit()
            return alert

    def update_review(
        self, alert_id: int, status: str, notes: str | None = None
    ) -> Alert | None:
        status = (status or "").strip().lower()
        if status not in REVIEW_STATUSES:
            raise ValueError(f"review status must be one of: {', '.join(REVIEW_STATUSES)}")
        with self.SessionLocal() as session:
            alert = session.get(Alert, int(alert_id))
            if alert is None:
                return None
            alert.review_status = status
            normalized_notes = (notes or "").strip() or None
            alert.review_notes = normalized_notes
            alert.reviewed_at = None if status == "pending" else utcnow()
            alert.updated_at = utcnow()
            session.commit()
            return alert


# ----------------------------------------------------------------- serialization
def build_videochat_context(alert: Alert) -> dict[str, Any]:
    """Context passed to VideoChat3-4B for supplementary clip analysis."""
    return {
        "incident_id": alert.incident_id,
        "tracking_id": alert.tracking_id,
        "employee_tracking_id": f"TRK-{int(alert.tracking_id):04d}",
        "missing_ppe_item": alert.missing_ppe_item,
        "missing_ppe_item_label": PPE_ITEM_LABELS.get(alert.missing_ppe_item, alert.missing_ppe_item),
        "ppe_status": alert.ppe_status,
        "violation_category": alert.violation_category,
        "sop_rule_code": alert.sop_rule_code,
        "sop_rule_violated": alert.sop_rule_violated,
        "zone_name": alert.zone_name,
        "timestamp_sec": alert.timestamp_sec,
        "timestamp_label": alert.timestamp_label,
        "detection_confidence": alert.detection_confidence,
        "frame_number": alert.frame_number,
    }


def serialize_alert(alert: Alert) -> dict[str, Any]:
    videochat = {
        "status": alert.videochat_status or "pending",
        "verdict": alert.videochat_verdict,
        "supports_incident": alert.videochat_supports,
        "analysis": alert.videochat_analysis,
        "raw_response": alert.videochat_raw_response,
        "model_id": alert.videochat_model,
        "backend": alert.videochat_backend,
        "latency_ms": alert.videochat_latency_ms,
        "error": alert.videochat_error,
        "analyzed_at": utc_iso(alert.videochat_analyzed_at),
    }
    return {
        "id": alert.id,
        "incident_id": alert.incident_id,
        "alert_id": alert.incident_id,
        "job_id": alert.job_id,
        "tracking_id": alert.tracking_id,
        "employee_tracking_id": f"TRK-{int(alert.tracking_id):04d}",
        "violation_type": alert.violation_type,
        "violation_category": alert.violation_category,
        "missing_ppe_item": alert.missing_ppe_item,
        "missing_ppe_label": PPE_ITEM_LABELS.get(alert.missing_ppe_item, alert.missing_ppe_item),
        "ppe_status": alert.ppe_status,
        "episode": alert.episode,
        "zone_id": alert.zone_id,
        "zone_name": alert.zone_name,
        "sop_rule_id": alert.sop_rule_id,
        "sop_rule_code": alert.sop_rule_code,
        "sop_rule_violated": alert.sop_rule_violated,
        "severity": alert.severity,
        "is_high_confidence": alert.severity == "high",
        "timestamp_sec": alert.timestamp_sec,
        "timestamp_label": alert.timestamp_label,
        "frame_number": alert.frame_number,
        "incident_start_sec": alert.incident_start_sec,
        "incident_end_sec": alert.incident_end_sec,
        "detection_confidence": alert.detection_confidence,
        "screenshot_url": media_url(alert.job_id, alert.screenshot_path),
        "clip_url": media_url(alert.job_id, alert.clip_path),
        "videochat": videochat,
        "videochat_status": alert.videochat_status,
        "videochat_analysis": alert.videochat_analysis,
        "review_status": alert.review_status,
        "review_notes": alert.review_notes,
        "reviewed_at": utc_iso(alert.reviewed_at),
        "evidence": alert.evidence or {},
        "created_at": utc_iso(alert.created_at),
        "updated_at": utc_iso(alert.updated_at),
    }
