"""FastAPI application: PPE video upload, jobs, alerts, SOP rules, dashboard, media.

Routes
------
* ``GET  /api/health``                     -> liveness + worker queue info
* ``GET  /api/meta``                       -> app metadata, model availability, VideoChat3 backend
* ``POST /api/videos/upload``              -> multipart video upload (MP4/AVI/MOV) + analysis job
* ``GET  /api/jobs`` / ``/api/jobs/{id}`` / ``DELETE /api/jobs/{id}``
* ``GET  /api/jobs/{id}/tracks``           -> tracked employees with PPE + compliance results
* ``GET  /api/jobs/{id}/report``           -> standalone HTML compliance report
* ``GET  /api/sop/sections``               -> checks of the attached SOP (sections A, B, C)
* ``GET  /api/jobs/{id}/sop``              -> VideoChat3 SOP analysis: steps, alerts, evidence
* ``PUT  /api/jobs/{id}/sop/steps/{check}/verification`` -> external confirmation of a step
* ``GET  /api/dashboard``                  -> aggregate dashboard payload (optional ``job_id``)
* ``GET  /api/alerts`` / ``/api/alerts/{id}`` -> deduplicated PPE violation incidents
* ``PATCH /api/alerts/{id}/review``        -> review workflow (pending/confirmed/dismissed + notes)
* ``POST /api/alerts/{id}/reanalyze``      -> re-run supplementary VideoChat3-4B analysis on the clip
* ``GET/POST/PUT/DELETE /api/sop/rules``   -> configurable SOP requirements
* ``GET/POST/PUT/DELETE /api/sop/zones``   -> designated work-area zones (normalized rectangles)
* ``/media/jobs/...``                      -> source previews, analyzed videos, screenshots, clips
"""

from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from config import Settings
from database import Database
from models import (
    Alert,
    ComplianceResult,
    EmployeeTrack,
    Job,
    PPE_ITEM_LABELS,
    PPE_ITEM_ORDER,
    REVIEW_STATUSES,
    SopAnalysis,
    SopRule,
    TrackPPEResult,
    UploadedVideo,
    Zone,
)
from pipeline import PipelineService, VideoPipeline
from services.alert_manager import (
    AlertManager,
    build_videochat_context,
    media_url,
    serialize_alert,
)
from services.ppe_detector import PPE_ITEMS
from services.report_generator import ReportGenerator
from services.sop_catalog import SECTIONS, SOP_DOCUMENT, get_section
from services.sop_compliance import ensure_default_sop
from services.video_processor import (
    SUPPORTED_VIDEO_EXTENSIONS,
    VideoProcessingError,
    VideoProcessor,
)
from services.videochat3_analyzer import VideoChat3Analyzer, VideoChatAnalysis
from utils import utc_iso, utcnow

logger = logging.getLogger(__name__)

UPLOAD_CHUNK_SIZE = 1024 * 1024
SEVERITIES = ("high", "medium", "low")


# ------------------------------------------------------------------ pydantic schemas
def _clean_optional(value: str | None, max_len: int = 500) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned[:max_len] or None


class ZonePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    x1: float = Field(default=0.0, ge=0.0, le=1.0)
    y1: float = Field(default=0.0, ge=0.0, le=1.0)
    x2: float = Field(default=1.0, ge=0.0, le=1.0)
    y2: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Zone name cannot be blank")
        return cleaned

    @field_validator("description")
    @classmethod
    def _clean_desc(cls, value: str | None) -> str | None:
        return _clean_optional(value)

    def check_rect(self) -> None:
        if self.x2 - self.x1 < 0.01 or self.y2 - self.y1 < 0.01:
            raise ValueError("Zone rectangle must have positive width and height (x2 > x1 and y2 > y1)")


class ZoneUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    x1: float | None = Field(default=None, ge=0.0, le=1.0)
    y1: float | None = Field(default=None, ge=0.0, le=1.0)
    x2: float | None = Field(default=None, ge=0.0, le=1.0)
    y2: float | None = Field(default=None, ge=0.0, le=1.0)


class RulePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=2, max_length=200)
    description: str | None = Field(default=None, max_length=500)
    ppe_item: Literal["mask", "gloves", "helmet", "goggles"]
    zone_id: int | None = None
    enabled: bool = True
    severity: Literal["high", "medium", "low"] = "high"

    @field_validator("code")
    @classmethod
    def _clean_code(cls, value: str) -> str:
        cleaned = value.strip().upper().replace(" ", "-")
        if len(cleaned) < 2:
            raise ValueError("Rule code is too short")
        return cleaned

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Rule name is too short")
        return cleaned

    @field_validator("description")
    @classmethod
    def _clean_desc(cls, value: str | None) -> str | None:
        return _clean_optional(value)


class RuleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(default=None, min_length=2, max_length=64)
    name: str | None = Field(default=None, min_length=2, max_length=200)
    description: str | None = Field(default=None, max_length=500)
    ppe_item: Literal["mask", "gloves", "helmet", "goggles"] | None = None
    zone_id: int | None = None
    enabled: bool | None = None
    severity: Literal["high", "medium", "low"] | None = None


class ReviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_status: str = Field(min_length=3, max_length=20)
    review_notes: str | None = Field(default=None, max_length=2000)

    @field_validator("review_status")
    @classmethod
    def _check_status(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in REVIEW_STATUSES:
            raise ValueError(f"review_status must be one of: {', '.join(REVIEW_STATUSES)}")
        return cleaned


class StepVerificationPayload(BaseModel):
    """External confirmation of a step; ``status: null`` withdraws it."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["COMPLIANT", "NON_COMPLIANT"] | None
    note: str | None = Field(default=None, max_length=1000)


# ---------------------------------------------------------------------- serializers
def serialize_job(job: Job, alerts_count: int | None = None) -> dict[str, Any]:
    stats = job.stats if isinstance(job.stats, dict) else None
    round_stats = stats or {}
    if alerts_count is None:
        alerts_count = int(round_stats.get("alert_count", 0) or 0)
    video = job.video
    processed_url = media_url(job.id, job.processed_path) if job.processed_path else None
    preview_url = media_url(job.id, video.preview_path) if video and video.preview_path else None
    source_url = media_url(job.id, video.source_path) if video and video.source_path else None
    totals = (stats or {}).get("totals") or {}
    return {
        "id": job.id,
        "original_filename": video.original_filename if video else "",
        "extension": video.extension if video else "",
        "size_bytes": int(video.size_bytes or 0) if video else 0,
        "status": job.status,
        "stage": job.stage,
        "progress": round(float(job.progress or 0.0), 4),
        "processed_frames": int(job.processed_frames or 0),
        "total_frames": int(job.total_frames or 0),
        "current_frame": int(job.current_frame or 0),
        "width": video.width if video and video.width else None,
        "height": video.height if video and video.height else None,
        "fps": video.fps if video and video.fps else None,
        "frame_count": video.frame_count if video and video.frame_count else None,
        "duration_sec": video.duration_sec if video and video.duration_sec else None,
        "codec": video.codec if video else None,
        "error": job.error,
        "stats": stats,
        "totals": totals,
        "alerts_count": int(alerts_count),
        "source_url": source_url,
        "preview_url": preview_url,
        "processed_video_url": processed_url,
        "original_video_url": preview_url or source_url,
        "report_url": f"/api/jobs/{job.id}/report" if job.report_path else None,
        "report_available": bool(job.report_path),
        "created_at": utc_iso(job.created_at),
        "started_at": utc_iso(job.started_at),
        "completed_at": utc_iso(job.completed_at),
        "updated_at": utc_iso(job.updated_at),
    }


def serialize_zone(zone: Zone) -> dict[str, Any]:
    return {
        "id": zone.id,
        "name": zone.name,
        "description": zone.description,
        "x1": float(zone.x1),
        "y1": float(zone.y1),
        "x2": float(zone.x2),
        "y2": float(zone.y2),
        "created_at": utc_iso(zone.created_at),
        "updated_at": utc_iso(zone.updated_at),
    }


def serialize_rule(rule: SopRule) -> dict[str, Any]:
    return {
        "id": rule.id,
        "code": rule.code,
        "name": rule.name,
        "description": rule.description,
        "ppe_item": rule.ppe_item,
        "ppe_item_label": PPE_ITEM_LABELS.get(rule.ppe_item, rule.ppe_item),
        "zone_id": rule.zone_id,
        "zone_name": rule.zone.name if rule.zone is not None else None,
        "enabled": bool(rule.enabled),
        "severity": rule.severity,
        "rule_text": f"{rule.code}: {rule.name}",
        "created_at": utc_iso(rule.created_at),
        "updated_at": utc_iso(rule.updated_at),
    }


def serialize_track(
    track: EmployeeTrack,
    ppe_rows: list[TrackPPEResult],
    compliance: ComplianceResult | None,
) -> dict[str, Any]:
    return {
        "tracking_id": int(track.tracking_id),
        "employee_tracking_id": f"TRK-{int(track.tracking_id):04d}",
        "first_seen_sec": round(float(track.first_seen_sec or 0.0), 3),
        "last_seen_sec": round(float(track.last_seen_sec or 0.0), 3),
        "first_frame": int(track.first_frame or 0),
        "last_frame": int(track.last_frame or 0),
        "frames_seen": int(track.frames_seen or 0),
        "mean_confidence": round(float(track.mean_confidence or 0.0), 4),
        "compliance_status": track.compliance_status,
        "required_ppe": list(track.required_ppe or []),
        "ppe_status": dict(track.ppe_status or {}),
        "zones_seen": list(track.zones_seen or []),
        "violation_count": int(track.violation_count or 0),
        "rationale": compliance.rationale if compliance else "",
        "evaluated_frames": int(compliance.evaluated_frames or 0) if compliance else 0,
        "compliant_frames": int(compliance.compliant_frames or 0) if compliance else 0,
        "violation_frames": int(compliance.violation_frames or 0) if compliance else 0,
        "inconclusive_frames": int(compliance.inconclusive_frames or 0) if compliance else 0,
        "ppe_results": [
            {
                "ppe_item": row.ppe_item,
                "ppe_label": PPE_ITEM_LABELS.get(row.ppe_item, row.ppe_item),
                "required": bool(row.required),
                "status": row.status,
                "confidence": row.confidence,
                "observed_frames": int(row.observed_frames or 0),
                "status_counts": row.status_counts or {},
                "reason": row.reason,
                "rule_code": row.rule_code,
                "rule_violated": row.rule_violated,
            }
            for row in ppe_rows
        ],
    }


def _empty_totals() -> dict[str, Any]:
    return {
        "total_employees": 0,
        "compliant_employees": 0,
        "employees_with_violations": 0,
        "inconclusive_employees": 0,
        "mask_violations": 0,
        "glove_violations": 0,
        "helmet_violations": 0,
        "goggles_violations": 0,
        "violations_by_item": {item: 0 for item in PPE_ITEM_ORDER},
        "alert_count": 0,
        "pending_review_count": 0,
        "jobs_in_scope": 0,
        "completed_jobs_in_scope": 0,
        "frames_processed": 0,
        "frames_total": 0,
        "videochat_counts": {"pending": 0, "available": 0, "unavailable": 0, "error": 0, "mock": 0},
    }


def _aggregate_totals(scoped_jobs: list[Job], alerts: list[dict[str, Any]]) -> dict[str, Any]:
    totals = _empty_totals()
    totals["jobs_in_scope"] = len(scoped_jobs)
    violating_tracks: set[tuple[str, int]] = set()
    for job in scoped_jobs:
        if job.status == "completed":
            totals["completed_jobs_in_scope"] += 1
        totals["frames_processed"] += int(job.processed_frames or 0)
        totals["frames_total"] += int(job.total_frames or 0)
        stats = job.stats if isinstance(job.stats, dict) else None
        if not stats:
            continue
        job_totals = stats.get("totals") or {}
        totals["total_employees"] += int(job_totals.get("total_employees", 0) or 0)
        totals["inconclusive_employees"] += int(job_totals.get("inconclusive_employees", 0) or 0)

    by_item = {item: 0 for item in PPE_ITEM_ORDER}
    for alert in alerts:
        item = str(alert.get("missing_ppe_item") or "")
        if item in by_item:
            by_item[item] += 1
        violating_tracks.add((str(alert.get("job_id")), int(alert.get("tracking_id") or 0)))
        status = str(alert.get("videochat_status") or "pending")
        if status not in totals["videochat_counts"]:
            status = "pending"
        totals["videochat_counts"][status] += 1
        if str(alert.get("review_status") or "pending") == "pending":
            totals["pending_review_count"] += 1

    totals["violations_by_item"] = by_item
    totals["mask_violations"] = by_item["mask"]
    totals["glove_violations"] = by_item["gloves"]
    totals["helmet_violations"] = by_item["helmet"]
    totals["goggles_violations"] = by_item["goggles"]
    totals["alert_count"] = len(alerts)
    totals["employees_with_violations"] = len(violating_tracks)
    totals["compliant_employees"] = max(
        0, totals["total_employees"] - totals["inconclusive_employees"] - totals["employees_with_violations"]
    )
    return totals


# ------------------------------------------------------------------------ app factory
def create_app(
    settings: Settings | None = None,
    *,
    pipeline: VideoPipeline | None = None,
    start_worker: bool = True,
) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_dirs()

    db = Database(settings.sqlalchemy_url)
    db.create_all()
    alert_manager = AlertManager(db.SessionLocal, jobs_dir=settings.jobs_dir)
    if pipeline is None:
        pipeline = VideoPipeline(settings, db=db, alert_manager=alert_manager)
    else:
        # Caller supplied pipeline owns its database / alert manager; reuse them.
        db = pipeline.db
        alert_manager = pipeline.alert_manager
    service = PipelineService(pipeline)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            with db.session() as session:
                ensure_default_sop(session)
        except Exception:  # pragma: no cover - startup seeding is best effort
            logger.exception("Could not seed default SOP rules")
        _recover_interrupted_jobs(db)
        if start_worker:
            service.start()
            with db.session() as session:
                waiting = list(session.scalars(select(Job.id).where(Job.status == "queued").order_by(Job.created_at)))
            for job_id in waiting:  # uploaded but not started before the last shutdown
                service.submit(job_id)
        try:
            yield
        finally:
            service.stop(timeout=15.0)

    app = FastAPI(
        title="AI-Based Employee PPE Compliance Monitoring System",
        version="2.0.0",
        description=(
            "Employee pose detection + ByteTrack tracking + dedicated PPE detection (mask, gloves, "
            "helmet, goggles) + configurable SOP rules + deduplicated incident alerts + supplementary "
            "VideoChat3-4B contextual analysis."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = db
    app.state.alert_manager = alert_manager
    app.state.pipeline = pipeline
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount("/media/jobs", StaticFiles(directory=str(settings.jobs_dir), check_dir=False), name="job_media")

    # ------------------------------------------------------------------ helpers
    def list_job_rows(session) -> list[Job]:
        stmt = select(Job).order_by(Job.created_at.desc(), Job.id.desc())
        return list(session.scalars(stmt).all())

    def alert_counts_by_job(session) -> dict[str, int]:
        rows = session.execute(select(Alert.job_id, func.count(Alert.id)).group_by(Alert.job_id)).all()
        return {str(job_id): int(count) for job_id, count in rows}

    def get_job_or_404(session, job_id: str) -> Job:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job

    def get_zone_or_404(session, zone_id: int) -> Zone:
        zone = session.get(Zone, int(zone_id))
        if zone is None:
            raise HTTPException(status_code=404, detail=f"Zone {zone_id} not found")
        return zone

    def get_rule_or_404(session, rule_id: int) -> SopRule:
        rule = session.get(SopRule, int(rule_id))
        if rule is None:
            raise HTTPException(status_code=404, detail=f"SOP rule {rule_id} not found")
        return rule

    def tracks_payload(job_id: str) -> list[dict[str, Any]]:
        with db.session() as session:
            tracks = list(
                session.scalars(
                    select(EmployeeTrack)
                    .where(EmployeeTrack.job_id == job_id)
                    .order_by(EmployeeTrack.tracking_id)
                ).all()
            )
            if not tracks:
                return []
            ppe_rows = list(
                session.scalars(
                    select(TrackPPEResult)
                    .where(TrackPPEResult.job_id == job_id)
                    .order_by(TrackPPEResult.tracking_id, TrackPPEResult.id)
                ).all()
            )
            comp_rows = list(
                session.scalars(
                    select(ComplianceResult).where(ComplianceResult.job_id == job_id)
                ).all()
            )
        ppe_by_track: dict[int, list[TrackPPEResult]] = {}
        for row in ppe_rows:
            ppe_by_track.setdefault(int(row.tracking_id), []).append(row)
        comp_by_track = {int(row.tracking_id): row for row in comp_rows}
        return [
            serialize_track(track, ppe_by_track.get(int(track.tracking_id), []), comp_by_track.get(int(track.tracking_id)))
            for track in tracks
        ]

    # ------------------------------------------------------------------ meta
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "time": utc_iso(utcnow()),
            "videochat_backend": settings.videochat_backend,
            "worker_running": bool(service.is_running),
            "pending_jobs": service.pending_jobs(),
        }

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        payload = settings.public_meta()
        payload["default_videochat_model"] = settings.videochat_model_id
        payload["ppe_item_labels"] = dict(PPE_ITEM_LABELS)
        payload["review_statuses"] = list(REVIEW_STATUSES)
        payload["compliance_statuses"] = ["compliant", "violation", "inconclusive"]
        payload["ppe_statuses"] = ["detected", "missing", "incorrectly_worn", "unable_to_determine"]
        payload["severities"] = list(SEVERITIES)
        return payload

    # ---------------------------------------------------------------- uploads
    @app.post("/api/videos/upload", status_code=202)
    def upload_video(file: UploadFile = File(...), sop_section: str | None = Form(default=None)) -> dict[str, Any]:
        # Without a section the upload runs the PPE pipeline, as before.
        section = get_section(sop_section) if sop_section and sop_section.strip() else None
        original = (file.filename or "").strip()
        if not original:
            raise HTTPException(status_code=400, detail="Uploaded file is missing a filename")
        extension = Path(original).suffix.lower()
        if extension not in SUPPORTED_VIDEO_EXTENSIONS:
            allowed = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video type '{extension or 'unknown'}'. Allowed: {allowed}",
            )

        job_id = uuid.uuid4().hex[:12]
        job_dir = settings.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        source_name = f"source{extension}"
        source_path = job_dir / source_name

        max_bytes = max(1, int(settings.max_upload_mb)) * 1024 * 1024
        written = 0
        too_large = False
        try:
            with source_path.open("wb") as out:
                while True:
                    chunk = file.file.read(UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        too_large = True
                        break
                    out.write(chunk)
        finally:
            file.file.close()

        if too_large:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                status_code=413,
                detail=f"Video exceeds the {settings.max_upload_mb} MB upload limit",
            )
        if written == 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        try:
            probe = VideoProcessor.probe(source_path)
        except VideoProcessingError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Could not read video: {exc}") from exc

        now = utcnow()
        job = Job(
            id=job_id,
            status="queued",
            stage="Queued",
            progress=0.0,
            processed_frames=0,
            total_frames=probe.frame_count,
            current_frame=0,
            created_at=now,
            updated_at=now,
        )
        video = UploadedVideo(
            id=job_id,
            original_filename=original[:255],
            extension=extension,
            size_bytes=written,
            source_path=source_name,
            width=probe.width,
            height=probe.height,
            fps=round(probe.fps, 3),
            frame_count=probe.frame_count,
            duration_sec=round(probe.duration_sec, 3),
            codec=probe.codec[:40] if probe.codec else None,
            uploaded_at=now,
        )
        with db.session() as session:
            session.add(job)
            session.add(video)
            if section is not None:
                session.flush()
                session.add(SopAnalysis(job_id=job_id, section_id=section.id))
            session.commit()
            payload = serialize_job(get_job_or_404(session, job_id), alerts_count=0)

        service.submit(job_id)
        logger.info(
            "Queued job %s (%s, %sx%s @ %.1f fps, %.1fs, %d bytes)",
            job_id, original, probe.width, probe.height, probe.fps, probe.duration_sec, written,
        )
        return payload

    # ------------------------------------------------------------------ jobs
    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        with db.session() as session:
            jobs = list_job_rows(session)[:limit]
            counts = alert_counts_by_job(session)
            payloads = [serialize_job(job, counts.get(job.id, 0)) for job in jobs]
            return {"jobs": payloads, "count": len(payloads)}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with db.session() as session:
            job = get_job_or_404(session, job_id)
            count = alert_manager.count_alerts(job_id)
            payload = serialize_job(job, count)
            payload["tracks"] = tracks_payload(job_id)
            return payload

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        with db.session() as session:
            job = get_job_or_404(session, job_id)
            if job.status in {"queued", "processing"}:
                raise HTTPException(status_code=409, detail="Cannot delete a job while it is queued or processing")
            session.delete(job)
            session.commit()
        job_dir = settings.job_dir(job_id).resolve()
        jobs_root = settings.jobs_dir.resolve()
        if job_dir == jobs_root or jobs_root not in job_dir.parents:
            logger.warning("Refusing to delete unexpected job directory %s", job_dir)
        else:
            shutil.rmtree(job_dir, ignore_errors=True)
        return {"deleted": job_id}

    @app.get("/api/jobs/{job_id}/tracks")
    def get_job_tracks(job_id: str) -> dict[str, Any]:
        with db.session() as session:
            get_job_or_404(session, job_id)
        payloads = tracks_payload(job_id)
        return {"job_id": job_id, "tracks": payloads, "count": len(payloads)}

    @app.get("/api/jobs/{job_id}/report")
    def get_job_report(job_id: str) -> Response:
        with db.session() as session:
            job = get_job_or_404(session, job_id)
            report_path = job.report_path
            status = job.status
        job_dir = settings.job_dir(job_id)
        html_path = job_dir / (report_path or "report.html")
        if not html_path.is_file():
            if status != "completed":
                raise HTTPException(status_code=409, detail="Report is only available after processing completes")
            generator = ReportGenerator(db.SessionLocal, settings.jobs_dir)
            try:
                generator.generate(job_id)
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Could not generate report for %s", job_id)
                raise HTTPException(status_code=500, detail=f"Could not generate report: {exc}") from exc
        return FileResponse(str(html_path), media_type="text/html", filename=f"ppe_report_{job_id}.html")

    # ------------------------------------------------- SOP procedure analysis
    @app.get("/api/sop/sections")
    def list_sections() -> dict[str, Any]:
        return {"document": SOP_DOCUMENT, "sections": [s.to_dict() for s in SECTIONS.values()]}

    def sop_payload_or_404(job_id: str) -> dict[str, Any]:
        payload = pipeline.sop_analyzer.payload(job_id, media_url)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' has no SOP analysis")
        return payload

    @app.get("/api/jobs/{job_id}/sop")
    def get_sop_analysis(job_id: str) -> dict[str, Any]:
        return sop_payload_or_404(job_id)

    @app.put("/api/jobs/{job_id}/sop/steps/{check_id}/verification")
    def verify_sop_step(job_id: str, check_id: str, payload: StepVerificationPayload) -> dict[str, Any]:
        if not pipeline.sop_analyzer.verify_step(job_id, check_id, payload.status, _clean_optional(payload.note, 1000)):
            raise HTTPException(status_code=404, detail=f"SOP step '{check_id}' not found for job '{job_id}'")
        return sop_payload_or_404(job_id)

    @app.patch("/api/jobs/{job_id}/sop/alerts/{alert_id}/review")
    def review_sop_alert(job_id: str, alert_id: int, payload: ReviewPayload) -> dict[str, Any]:
        current = sop_payload_or_404(job_id)
        if alert_id not in {alert["id"] for alert in current["alerts"]}:
            raise HTTPException(status_code=404, detail=f"SOP alert {alert_id} not found for job '{job_id}'")
        pipeline.sop_analyzer.review_alert(alert_id, payload.review_status, _clean_optional(payload.review_notes, 2000))
        return sop_payload_or_404(job_id)

    # --------------------------------------------------------------- dashboard
    @app.get("/api/dashboard")
    def dashboard(job_id: str | None = Query(default=None)) -> dict[str, Any]:
        with db.session() as session:
            all_jobs = list_job_rows(session)
            counts = alert_counts_by_job(session)
            selected: Job | None = None
            if job_id:
                selected = next((j for j in all_jobs if j.id == job_id), None)
                if selected is None:
                    raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
                scoped = [selected]
            else:
                scoped = all_jobs
            jobs_payload = [serialize_job(j, counts.get(j.id, 0)) for j in all_jobs]
            selected_payload = serialize_job(selected, counts.get(selected.id, 0)) if selected else None

        scoped_ids = {j.id for j in scoped}
        all_alerts = alert_manager.list_alerts(job_id=job_id) if job_id else alert_manager.list_alerts()
        alerts_payload = [serialize_alert(a) for a in all_alerts if a.job_id in scoped_ids]
        alerts_payload.sort(key=lambda a: (str(a.get("created_at") or ""), int(a.get("id") or 0)), reverse=True)

        totals = _aggregate_totals(scoped, alerts_payload)

        # Latest analyzed video (prefer the selected job, else most recent completed job).
        video_job = None
        for candidate in ([selected] if selected else []) + all_jobs:
            if candidate is not None and candidate.processed_path and candidate.status == "completed":
                video_job = candidate
                break
        processed_video = None
        if video_job is not None:
            video = video_job.video
            processed_video = {
                "job_id": video_job.id,
                "url": media_url(video_job.id, video_job.processed_path),
                "original_url": (
                    media_url(video_job.id, video.preview_path or video.source_path)
                    if video is not None
                    else None
                ),
                "preview_url": media_url(video_job.id, video.preview_path) if video and video.preview_path else None,
                "filename": video.original_filename if video else "",
                "duration_sec": video.duration_sec if video else video_job.duration_sec,
                "width": video.width if video else video_job.width,
                "height": video.height if video else video_job.height,
                "fps": video.fps if video else video_job.fps,
            }

        active_job = None
        for j in all_jobs:
            if j.status in {"queued", "processing"}:
                active_job = serialize_job(j, counts.get(j.id, 0))
                break

        # Tracks for the selected completed job, or for the latest completed job
        # when the dashboard is showing all jobs.
        tracks_job_id: str | None = None
        if selected is not None:
            if selected.status == "completed":
                tracks_job_id = selected.id
        else:
            for candidate in all_jobs:
                if candidate.status == "completed":
                    tracks_job_id = candidate.id
                    break
        tracks = tracks_payload(tracks_job_id) if tracks_job_id else []

        # SOP result of the selected job, or the most recent one for "all videos".
        with db.session() as session:
            sop_jobs = set(session.scalars(select(SopAnalysis.job_id)).all())
        sop_job_id = next((j.id for j in scoped if j.id in sop_jobs), None)

        return {
            "scope": job_id or "all",
            "generated_at": utc_iso(utcnow()),
            "selected_job": selected_payload,
            "active_job": active_job,
            "jobs": jobs_payload,
            "totals": totals,
            "alerts": alerts_payload,
            "processed_video": processed_video,
            "tracks": tracks,
            "tracks_job_id": tracks_job_id,
            "sop": pipeline.sop_analyzer.payload(sop_job_id, media_url) if sop_job_id else None,
            "videochat": settings.public_meta().get("videochat"),
        }

    # ----------------------------------------------------------------- alerts
    @app.get("/api/alerts")
    def list_alerts(
        job_id: str | None = Query(default=None),
        review_status: str | None = Query(default=None),
        limit: int | None = Query(default=None, ge=1, le=1000),
    ) -> dict[str, Any]:
        alerts = alert_manager.list_alerts(job_id=job_id)
        if review_status:
            wanted = review_status.strip().lower()
            alerts = [a for a in alerts if (a.review_status or "pending") == wanted]
        if limit is not None:
            alerts = alerts[:limit]
        payloads = [serialize_alert(a) for a in alerts]
        return {"alerts": payloads, "count": len(payloads)}

    @app.get("/api/alerts/{alert_id}")
    def get_alert(alert_id: int) -> dict[str, Any]:
        alert = alert_manager.get_alert(alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
        return serialize_alert(alert)

    @app.patch("/api/alerts/{alert_id}/review")
    def review_alert(alert_id: int, payload: ReviewPayload) -> dict[str, Any]:
        updated = alert_manager.update_review(alert_id, payload.review_status, payload.review_notes)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
        return serialize_alert(updated)

    @app.post("/api/alerts/{alert_id}/reanalyze")
    def reanalyze_alert(alert_id: int) -> dict[str, Any]:
        alert = alert_manager.get_alert(alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
        clip_abs: Path | None = None
        if alert.clip_path:
            candidate = settings.job_dir(alert.job_id) / alert.clip_path
            if candidate.exists():
                clip_abs = candidate
        analyzer = VideoChat3Analyzer.from_settings(settings)
        try:
            analysis = analyzer.analyze_incident(clip_abs, build_videochat_context(alert))
        except Exception as exc:  # analyzer should never raise; be safe
            analysis = VideoChatAnalysis(
                status="error",
                backend=settings.videochat_backend,
                model_id=settings.videochat_model_id,
                verdict="unclear",
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
        updated = alert_manager.update_videochat(alert_id, analysis)
        return serialize_alert(updated) if updated is not None else serialize_alert(alert)

    # --------------------------------------------------------------- SOP zones
    @app.get("/api/sop/zones")
    def list_zones() -> dict[str, Any]:
        with db.session() as session:
            zones = list(session.scalars(select(Zone).order_by(Zone.id)).all())
            payloads = [serialize_zone(z) for z in zones]
        return {"zones": payloads, "count": len(payloads)}

    @app.post("/api/sop/zones", status_code=201)
    def create_zone(payload: ZonePayload) -> dict[str, Any]:
        payload.check_rect()
        with db.session() as session:
            zone = Zone(
                name=payload.name,
                description=payload.description,
                x1=payload.x1,
                y1=payload.y1,
                x2=payload.x2,
                y2=payload.y2,
            )
            session.add(zone)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise HTTPException(status_code=409, detail=f"A zone named '{payload.name}' already exists") from exc
            session.refresh(zone)
            return serialize_zone(zone)

    @app.put("/api/sop/zones/{zone_id}")
    def update_zone(zone_id: int, payload: ZoneUpdate) -> dict[str, Any]:
        with db.session() as session:
            zone = get_zone_or_404(session, zone_id)
            fields = payload.model_fields_set
            if "name" in fields and payload.name is not None:
                cleaned = payload.name.strip()
                if not cleaned:
                    raise HTTPException(status_code=400, detail="Zone name cannot be blank")
                zone.name = cleaned
            if "description" in fields:
                zone.description = _clean_optional(payload.description)
            if "x1" in fields and payload.x1 is not None:
                zone.x1 = payload.x1
            if "y1" in fields and payload.y1 is not None:
                zone.y1 = payload.y1
            if "x2" in fields and payload.x2 is not None:
                zone.x2 = payload.x2
            if "y2" in fields and payload.y2 is not None:
                zone.y2 = payload.y2
            if float(zone.x2) - float(zone.x1) < 0.01 or float(zone.y2) - float(zone.y1) < 0.01:
                raise HTTPException(status_code=400, detail="Zone rectangle must have positive width and height")
            zone.updated_at = utcnow()
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise HTTPException(status_code=409, detail="A zone with that name already exists") from exc
            session.refresh(zone)
            return serialize_zone(zone)

    @app.delete("/api/sop/zones/{zone_id}")
    def delete_zone(zone_id: int) -> dict[str, Any]:
        with db.session() as session:
            zone = get_zone_or_404(session, zone_id)
            referencing = session.scalar(select(func.count(SopRule.id)).where(SopRule.zone_id == zone.id)) or 0
            if referencing:
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot delete zone '{zone.name}': {referencing} SOP rule(s) still reference it",
                )
            session.delete(zone)
            session.commit()
            return {"deleted": zone_id}

    # --------------------------------------------------------------- SOP rules
    @app.get("/api/sop/rules")
    def list_rules() -> dict[str, Any]:
        with db.session() as session:
            rules = list(session.scalars(select(SopRule).order_by(SopRule.id)).all())
            payloads = [serialize_rule(r) for r in rules]
        return {"rules": payloads, "count": len(payloads)}

    @app.post("/api/sop/rules", status_code=201)
    def create_rule(payload: RulePayload) -> dict[str, Any]:
        with db.session() as session:
            if payload.zone_id is not None:
                get_zone_or_404(session, payload.zone_id)
            rule = SopRule(
                code=payload.code,
                name=payload.name,
                description=payload.description,
                ppe_item=payload.ppe_item,
                zone_id=payload.zone_id,
                enabled=payload.enabled,
                severity=payload.severity,
            )
            session.add(rule)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise HTTPException(status_code=409, detail=f"A SOP rule with code '{payload.code}' already exists") from exc
            session.refresh(rule)
            return serialize_rule(rule)

    @app.put("/api/sop/rules/{rule_id}")
    def update_rule(rule_id: int, payload: RuleUpdate) -> dict[str, Any]:
        with db.session() as session:
            rule = get_rule_or_404(session, rule_id)
            fields = payload.model_fields_set
            if "code" in fields and payload.code is not None:
                cleaned = payload.code.strip().upper().replace(" ", "-")
                if len(cleaned) < 2:
                    raise HTTPException(status_code=400, detail="Rule code is too short")
                rule.code = cleaned
            if "name" in fields and payload.name is not None:
                rule.name = payload.name.strip()
            if "description" in fields:
                rule.description = _clean_optional(payload.description)
            if "ppe_item" in fields and payload.ppe_item is not None:
                rule.ppe_item = payload.ppe_item
            if "zone_id" in fields:
                if payload.zone_id is not None:
                    get_zone_or_404(session, payload.zone_id)
                rule.zone_id = payload.zone_id
            if "enabled" in fields and payload.enabled is not None:
                rule.enabled = bool(payload.enabled)
            if "severity" in fields and payload.severity is not None:
                rule.severity = payload.severity
            rule.updated_at = utcnow()
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise HTTPException(status_code=409, detail="A SOP rule with that code already exists") from exc
            session.refresh(rule)
            return serialize_rule(rule)

    @app.delete("/api/sop/rules/{rule_id}")
    def delete_rule(rule_id: int) -> dict[str, Any]:
        with db.session() as session:
            rule = get_rule_or_404(session, rule_id)
            session.delete(rule)
            session.commit()
            return {"deleted": rule_id}

    # ----------------------------------------------------------- error envelope
    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # ------------------------------------------- built React dashboard (prod)
    # Mounted last: all /api/* routes above keep precedence, "/" serves the SPA.
    if settings.frontend_dir and Path(settings.frontend_dir).is_dir():
        app.mount("/", StaticFiles(directory=str(settings.frontend_dir), html=True), name="frontend")

    return app


# ----------------------------------------------------------------------- boot helpers
def _recover_interrupted_jobs(db: Database) -> None:
    """Mark jobs left in 'processing' by a previous server run as failed."""
    try:
        with db.session() as session:
            stale = list(session.scalars(select(Job).where(Job.status == "processing")).all())
            for job in stale:
                job.status = "failed"
                job.stage = "Failed"
                job.error = "Processing was interrupted by a server restart. Please upload the video again."
                job.completed_at = utcnow()
                analysis = session.get(SopAnalysis, job.id)
                if analysis is not None:
                    analysis.status, analysis.error = "failed", job.error
            if stale:
                session.commit()
                logger.warning("Marked %d interrupted job(s) as failed after restart", len(stale))
    except Exception:  # pragma: no cover - recovery is best-effort
        logger.exception("Could not recover interrupted jobs")


# Uvicorn entry point: ``uvicorn main:app`` from the backend directory
app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
