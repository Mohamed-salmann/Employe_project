"""SQLAlchemy ORM models for the PPE compliance monitoring system.

Tables cover: uploaded videos, processing jobs, SOP zones/rules, employee tracking
records, PPE assessment results, compliance results and violation incidents
(including evidence screenshot/clip paths, VideoChat3 context and review state).
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from database import Base
from utils import utcnow

PPE_ITEM_ORDER: tuple[str, ...] = ("mask", "gloves", "helmet", "goggles")
PPE_ITEM_LABELS: dict[str, str] = {
    "mask": "Face Mask",
    "gloves": "Safety Gloves",
    "helmet": "Safety Helmet",
    "goggles": "Safety Goggles",
}
REVIEW_STATUSES: tuple[str, ...] = ("pending", "confirmed", "dismissed")
COMPLIANCE_STATUSES: tuple[str, ...] = ("compliant", "violation", "inconclusive")
VIOLATION_CATEGORY_LABELS: dict[str, str] = {
    "missing_ppe": "Missing PPE",
    "incorrectly_worn_ppe": "Incorrectly Worn PPE",
}


class Zone(Base):
    """Normalized (0..1) rectangular work area used by area-scoped SOP rules."""

    __tablename__ = "zones"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), nullable=False, unique=True)
    description = Column(String(500), nullable=True)
    x1 = Column(Float, nullable=False, default=0.0)
    y1 = Column(Float, nullable=False, default=0.0)
    x2 = Column(Float, nullable=False, default=1.0)
    y2 = Column(Float, nullable=False, default=1.0)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    rules = relationship("SopRule", back_populates="zone", passive_deletes=True)


class SopRule(Base):
    """Configurable SOP requirement, either global or scoped to one zone."""

    __tablename__ = "sop_rules"

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(64), nullable=False, unique=True)
    name = Column(String(200), nullable=False)
    description = Column(String(500), nullable=True)
    ppe_item = Column(String(20), nullable=False)  # mask | gloves | helmet | goggles
    zone_id = Column(Integer, ForeignKey("zones.id", ondelete="RESTRICT"), nullable=True, index=True)
    enabled = Column(Boolean, nullable=False, default=True)
    severity = Column(String(16), nullable=False, default="high")  # high | medium | low
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    zone = relationship("Zone", back_populates="rules")


class Job(Base):
    """One processing job; one-to-one with the uploaded video it belongs to."""

    __tablename__ = "jobs"

    id = Column(String(32), primary_key=True)
    status = Column(String(20), nullable=False, default="queued", index=True)  # queued|processing|completed|failed
    stage = Column(String(160), nullable=False, default="Queued")
    progress = Column(Float, nullable=False, default=0.0)
    processed_frames = Column(Integer, nullable=False, default=0)
    total_frames = Column(Integer, nullable=False, default=0)
    current_frame = Column(Integer, nullable=False, default=0)
    processed_path = Column(String(255), nullable=True)
    report_path = Column(String(255), nullable=True)
    error = Column(Text, nullable=True)
    stats = Column(JSON, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    video = relationship(
        "UploadedVideo",
        back_populates="job",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
        single_parent=True,
    )
    alerts = relationship(
        "Alert",
        back_populates="job",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Alert.id",
    )
    tracks = relationship(
        "EmployeeTrack",
        back_populates="job",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="EmployeeTrack.tracking_id",
    )


class UploadedVideo(Base):
    """Metadata and storage paths for the uploaded source video."""

    __tablename__ = "uploaded_videos"

    id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    original_filename = Column(String(255), nullable=False)
    extension = Column(String(10), nullable=False)
    size_bytes = Column(Integer, nullable=False, default=0)
    source_path = Column(String(255), nullable=False)
    preview_path = Column(String(255), nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    fps = Column(Float, nullable=True)
    frame_count = Column(Integer, nullable=True)
    duration_sec = Column(Float, nullable=True)
    codec = Column(String(40), nullable=True)
    uploaded_at = Column(DateTime, nullable=False, default=utcnow)

    job = relationship("Job", back_populates="video")


class EmployeeTrack(Base):
    """Aggregated tracking record for one ByteTrack ID (no biometric identity)."""

    __tablename__ = "employee_tracks"
    __table_args__ = (UniqueConstraint("job_id", "tracking_id", name="uq_track_job_tracking"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    tracking_id = Column(Integer, nullable=False, index=True)
    first_seen_sec = Column(Float, nullable=False, default=0.0)
    last_seen_sec = Column(Float, nullable=False, default=0.0)
    first_frame = Column(Integer, nullable=False, default=0)
    last_frame = Column(Integer, nullable=False, default=0)
    frames_seen = Column(Integer, nullable=False, default=0)
    mean_confidence = Column(Float, nullable=False, default=0.0)
    compliance_status = Column(String(20), nullable=False, default="inconclusive")
    required_ppe = Column(JSON, nullable=True)
    ppe_status = Column(JSON, nullable=True)
    zones_seen = Column(JSON, nullable=True)
    violation_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    job = relationship("Job", back_populates="tracks")
    ppe_results = relationship(
        "TrackPPEResult",
        back_populates="track",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="TrackPPEResult.ppe_item",
    )
    compliance_result = relationship(
        "ComplianceResult",
        back_populates="track",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class TrackPPEResult(Base):
    """Stored per-employee, per-PPE-item assessment outcome."""

    __tablename__ = "track_ppe_results"
    __table_args__ = (UniqueConstraint("job_id", "tracking_id", "ppe_item", name="uq_ppe_job_track_item"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False)
    track_id = Column(
        Integer, ForeignKey("employee_tracks.id", ondelete="CASCADE"), nullable=True, index=True
    )
    tracking_id = Column(Integer, nullable=False, index=True)
    ppe_item = Column(String(20), nullable=False)
    required = Column(Boolean, nullable=False, default=False)
    status = Column(String(24), nullable=False, default="unable_to_determine")
    confidence = Column(Float, nullable=True)
    observed_frames = Column(Integer, nullable=False, default=0)
    status_counts = Column(JSON, nullable=True)
    reason = Column(String(200), nullable=True)
    rule_code = Column(String(64), nullable=True)
    rule_violated = Column(String(255), nullable=True)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    track = relationship("EmployeeTrack", back_populates="ppe_results")


class ComplianceResult(Base):
    """Stored SOP compliance evaluation for one tracked employee."""

    __tablename__ = "compliance_results"
    __table_args__ = (UniqueConstraint("job_id", "tracking_id", name="uq_compliance_job_track"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False)
    track_id = Column(
        Integer, ForeignKey("employee_tracks.id", ondelete="CASCADE"), nullable=True, index=True
    )
    tracking_id = Column(Integer, nullable=False, index=True)
    status = Column(String(20), nullable=False, default="inconclusive")
    required_items = Column(JSON, nullable=True)
    item_statuses = Column(JSON, nullable=True)
    violations = Column(JSON, nullable=True)
    evaluated_frames = Column(Integer, nullable=False, default=0)
    compliant_frames = Column(Integer, nullable=False, default=0)
    violation_frames = Column(Integer, nullable=False, default=0)
    inconclusive_frames = Column(Integer, nullable=False, default=0)
    zones_seen = Column(JSON, nullable=True)
    rationale = Column(String(500), nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    track = relationship("EmployeeTrack", back_populates="compliance_result")


class Alert(Base):
    """Deduplicated PPE violation incident with evidence and contextual analysis."""

    __tablename__ = "alerts"
    __table_args__ = (
        UniqueConstraint(
            "job_id", "tracking_id", "missing_ppe_item", "episode", name="uq_alert_job_track_item_episode"
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    tracking_id = Column(Integer, nullable=False, index=True)
    missing_ppe_item = Column(String(20), nullable=False, index=True)
    ppe_status = Column(String(24), nullable=False, default="missing")  # missing | incorrectly_worn
    violation_type = Column(String(32), nullable=False, default="missing_ppe")
    violation_category = Column(String(64), nullable=False, default="Missing PPE")
    episode = Column(Integer, nullable=False, default=1)

    zone_id = Column(Integer, nullable=True)
    zone_name = Column(String(120), nullable=True)
    sop_rule_id = Column(Integer, nullable=True)
    sop_rule_code = Column(String(64), nullable=False, default="")
    sop_rule_violated = Column(String(300), nullable=False, default="")
    severity = Column(String(16), nullable=False, default="high")

    timestamp_sec = Column(Float, nullable=False, default=0.0)
    timestamp_label = Column(String(24), nullable=False, default="00:00:00.000")
    frame_number = Column(Integer, nullable=False, default=0)
    incident_start_sec = Column(Float, nullable=False, default=0.0)
    incident_end_sec = Column(Float, nullable=False, default=0.0)

    detection_confidence = Column(Float, nullable=False, default=0.0)
    screenshot_path = Column(String(255), nullable=True)
    clip_path = Column(String(255), nullable=True)
    evidence = Column(JSON, nullable=True)

    # VideoChat3-4B contextual analysis (never overrides the detector decision)
    videochat_status = Column(String(20), nullable=False, default="pending")  # pending|available|unavailable|error|mock
    videochat_verdict = Column(String(20), nullable=True)  # supports|contradicts|unclear|unavailable|mock
    videochat_supports = Column(Boolean, nullable=True)
    videochat_analysis = Column(Text, nullable=True)
    videochat_raw_response = Column(Text, nullable=True)
    videochat_model = Column(String(120), nullable=True)
    videochat_backend = Column(String(20), nullable=True)
    videochat_latency_ms = Column(Integer, nullable=True)
    videochat_error = Column(Text, nullable=True)
    videochat_analyzed_at = Column(DateTime, nullable=True)

    review_status = Column(String(20), nullable=False, default="pending", index=True)  # pending|confirmed|dismissed
    review_notes = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    created_at = Column(DateTime, nullable=False, default=utcnow, index=True)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    job = relationship("Job", back_populates="alerts")

    @property
    def incident_id(self) -> str:
        return f"INC-{int(self.id):05d}" if self.id is not None else ""

    @property
    def missing_ppe_label(self) -> str:
        return PPE_ITEM_LABELS.get(self.missing_ppe_item, self.missing_ppe_item)

    @property
    def is_high_confidence(self) -> bool:
        return self.severity == "high"


class SopAnalysis(Base):
    """VideoChat3 analysis of one uploaded video against one SOP section."""

    __tablename__ = "sop_analyses"

    job_id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    section_id = Column(String(4), nullable=False)
    status = Column(String(20), nullable=False, default="queued")  # queued|processing|completed|failed
    segments = Column(JSON, nullable=True)  # per-segment activity text and raw model probabilities
    model_info = Column(JSON, nullable=True)
    summary = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    completed_at = Column(DateTime, nullable=True)


class SopStepResult(Base):
    """Outcome of one SOP check for one video."""

    __tablename__ = "sop_step_results"
    __table_args__ = (UniqueConstraint("job_id", "check_id", name="uq_sop_result_job_check"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    check_id = Column(String(40), nullable=False)
    position = Column(Integer, nullable=False, default=0)
    status = Column(String(20), nullable=False, default="PENDING")  # COMPLIANT|NON_COMPLIANT|NOT_VERIFIABLE|PENDING
    source = Column(String(12), nullable=False, default="none")  # visual | external | none
    observed_activity = Column(Text, nullable=True)
    reason = Column(Text, nullable=True)
    timestamp_sec = Column(Float, nullable=True)
    end_sec = Column(Float, nullable=True)
    evidence_path = Column(String(255), nullable=True)
    confidence = Column(Float, nullable=True)
    model_result = Column(JSON, nullable=True)  # video-only result, kept when a person overrides it
    verified_note = Column(Text, nullable=True)
    verified_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)


class SopAlert(Base):
    """One alert per violated SOP check and video."""

    __tablename__ = "sop_alerts"
    __table_args__ = (UniqueConstraint("job_id", "check_id", name="uq_sop_alert_job_check"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(32), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    check_id = Column(String(40), nullable=False)
    review_status = Column(String(20), nullable=False, default="pending")  # pending|confirmed|dismissed
    review_notes = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
