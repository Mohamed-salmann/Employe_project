"""End-to-end PPE compliance video processing pipeline.

For every uploaded video (single background worker, one job at a time):

1. Prepare a browser-playable preview of the original upload.
2. Per sampled frame:
   a. Detect employees and their pose keypoints (pretrained YOLO pose).
   b. Track employees with ByteTrack -> stable pseudonymous tracking IDs.
   c. Detect face mask / gloves / helmet / goggles (pretrained PPE model).
   d. Assess each employee/PPE item as detected / missing / incorrectly worn /
      unable to determine using pose visibility, resolution and lighting gates.
   e. Evaluate the configurable SOP rules (global + designated zones).
   f. Confirm continuous violations, deduplicate episodes and write alerts with
      an annotated incident screenshot immediately.
   g. Write the annotated frame to the analyzed video.
3. Finalize tracks and per-track PPE/compliance rows.
4. Extract short evidence clips, run supplementary VideoChat3-4B analysis (the
   detector/SOP decision is authoritative and never changed by VideoChat3), and
   store its real/unavailable/error/mock status honestly.
5. Generate JSON + HTML reports and complete the job.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import delete

from config import Settings
from database import Database
from models import (
    Alert,
    ComplianceResult,
    EmployeeTrack,
    Job,
    TrackPPEResult,
    UploadedVideo,
)
from services.alert_manager import (
    AlertManager,
    ViolationIncidentTracker,
    ViolationObservation,
    build_videochat_context,
)
from services.employee_detector import EmployeeDetection, get_employee_detector
from services.employee_tracker import EmployeeTracker
from services.hdr_video import is_hdr
from services.ppe_detector import (
    EmployeePPEAssessment,
    PPE_ITEMS,
    PPEAssessor,
    PPEAssessmentConfig,
    get_ppe_detector,
)
from services.report_generator import ReportGenerator
from services.sop_analysis import SopAnalyzer
from services.sop_compliance import (
    ComplianceAggregator,
    FrameComplianceResult,
    SOPComplianceEngine,
    TrackSummary,
)
from services.video_processor import (
    AnnotatedVideoWriter,
    VideoProcessingError,
    VideoProcessor,
)
from services.videochat3_analyzer import VideoChat3Analyzer, VideoChatAnalysis
from services.visualization import annotate_frame
from utils import format_timestamp, utc_iso, utcnow

logger = logging.getLogger(__name__)

PROCESSED_VIDEO_NAME = "processed.mp4"
ORIGINAL_PREVIEW_NAME = "original_preview.mp4"


def _val(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class VideoPipeline:
    """Runs the complete PPE compliance analysis of one job with injectable components."""

    def __init__(
        self,
        settings: Settings,
        db: Database | None = None,
        alert_manager: AlertManager | None = None,
        employee_detector: Any | None = None,
        ppe_detector: Any | None = None,
        tracker_factory: Callable[[float], EmployeeTracker] | None = None,
        videochat_analyzer: Any | None = None,
        report_generator: ReportGenerator | None = None,
        sop_runtime: Any | None = None,
        progress_interval_sec: float = 0.4,
        main_progress_share: float = 0.86,
    ) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        self.db = db or Database(settings.sqlalchemy_url)
        self.db.create_all()
        if alert_manager is None:
            alert_manager = AlertManager(self.db.SessionLocal, jobs_dir=settings.jobs_dir)
        elif alert_manager.jobs_dir is None:
            alert_manager.jobs_dir = settings.jobs_dir.resolve()
        self.alert_manager = alert_manager
        self._employee_detector = employee_detector
        self._ppe_detector = ppe_detector
        self._tracker_factory = tracker_factory
        self._analyzer = videochat_analyzer
        self._report_generator = report_generator
        self.sop_analyzer = SopAnalyzer(self.db.SessionLocal, settings, runtime=sop_runtime)
        self.progress_interval_sec = max(0.05, float(progress_interval_sec))
        self.main_progress_share = float(min(0.95, max(0.3, main_progress_share)))

    # -------------------------------------------------------------- components
    def _get_employee_detector(self) -> Any:
        if self._employee_detector is None:
            self._employee_detector = get_employee_detector(self.settings)
        return self._employee_detector

    def _get_ppe_detector(self) -> Any:
        if self._ppe_detector is None:
            self._ppe_detector = get_ppe_detector(self.settings)
        return self._ppe_detector

    def _make_tracker(self, fps: float) -> EmployeeTracker:
        if self._tracker_factory is not None:
            return self._tracker_factory(fps)
        s = self.settings
        return EmployeeTracker(
            lost_track_buffer=s.tracker_lost_buffer,
            frame_rate=fps,
            track_activation_threshold=s.tracker_activation_threshold,
            minimum_consecutive_frames=s.tracker_min_consecutive_frames,
            minimum_iou_threshold=s.tracker_iou_threshold,
            high_conf_det_threshold=s.tracker_high_conf_threshold,
        )

    def _get_analyzer(self) -> Any:
        if self._analyzer is None:
            self._analyzer = VideoChat3Analyzer.from_settings(self.settings)
        return self._analyzer

    def _get_report_generator(self) -> ReportGenerator:
        if self._report_generator is None:
            self._report_generator = ReportGenerator(self.db.SessionLocal, self.settings.jobs_dir)
        return self._report_generator

    # ------------------------------------------------------------------ DB utils
    def _patch_job(self, job_id: str, **fields: Any) -> bool:
        with self.db.session() as session:
            job = session.get(Job, job_id)
            if job is None:
                return False
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = utcnow()
            session.commit()
            return True

    def _patch_video(self, job_id: str, **fields: Any) -> bool:
        with self.db.session() as session:
            video = session.get(UploadedVideo, job_id)
            if video is None:
                return False
            for key, value in fields.items():
                setattr(video, key, value)
            session.commit()
            return True

    def _snapshot_job(self, job_id: str) -> dict[str, Any] | None:
        with self.db.session() as session:
            job = session.get(Job, job_id)
            if job is None:
                return None
            video = job.video
            if video is None:
                return None
            return {
                "status": job.status,
                "source_path": video.source_path,
                "preview_path": video.preview_path,
                "extension": video.extension,
                "original_filename": video.original_filename,
            }

    def _mark_failed(self, job_id: str, exc: BaseException) -> None:
        message = str(exc).strip() or type(exc).__name__
        if not isinstance(exc, (VideoProcessingError, RuntimeError)):
            message = f"{type(exc).__name__}: {message}"
        try:
            self._patch_job(
                job_id,
                status="failed",
                stage="Failed",
                error=message[:2000],
                completed_at=utcnow(),
            )
        except Exception:  # pragma: no cover - database unavailable
            logger.exception("Could not persist failure state for job %s", job_id)

    # ------------------------------------------------------------------- stats
    def _vinfo(self) -> dict[str, Any]:
        s = self.settings
        analyzer = self._analyzer
        backend = getattr(analyzer, "backend", None) or s.videochat_backend
        model_id = getattr(analyzer, "model_id", None) or s.videochat_model_id
        return {
            "backend": backend,
            "model_id": model_id,
            "real_inference": backend in {"http", "local"},
            "mock": backend == "mock",
            "endpoint_configured": bool(s.videochat_endpoint) if backend == "http" else None,
        }

    def _collect_stats(
        self,
        *,
        aggregator: ComplianceAggregator,
        alerts: list[Any],
        meta: Any,
        frames_processed: int,
        stride: int,
        elapsed_sec: float,
        final: bool,
    ) -> dict[str, Any]:
        summaries = aggregator.summarize(alerts)
        total_employees = len(summaries)
        compliant = sum(1 for s in summaries if s.compliance_status == "compliant")
        violating = sum(1 for s in summaries if s.compliance_status == "violation")
        inconclusive = sum(1 for s in summaries if s.compliance_status == "inconclusive")
        by_item = {item: 0 for item in PPE_ITEMS}
        videochat_counts = {"pending": 0, "available": 0, "unavailable": 0, "error": 0, "mock": 0}
        pending_review = 0
        for alert in alerts:
            item = str(_val(alert, "missing_ppe_item", ""))
            if item in by_item:
                by_item[item] += 1
            status = str(_val(alert, "videochat_status", "pending") or "pending")
            if status not in videochat_counts:
                status = "pending"
            videochat_counts[status] += 1
            if str(_val(alert, "review_status", "pending") or "pending") == "pending":
                pending_review += 1
        highest_confidence = max(
            [float(_val(a, "detection_confidence", 0.0) or 0.0) for a in alerts] or [0.0]
        )
        totals = {
            "total_employees": total_employees,
            "compliant_employees": compliant,
            "employees_with_violations": violating,
            "inconclusive_employees": inconclusive,
            "mask_violations": by_item["mask"],
            "glove_violations": by_item["gloves"],
            "helmet_violations": by_item["helmet"],
            "goggles_violations": by_item["goggles"],
            "violations_by_item": by_item,
            "alert_count": len(alerts),
            "pending_review_count": pending_review,
            "highest_detection_confidence": round(highest_confidence, 4),
            "videochat_counts": videochat_counts,
        }
        weights = self.settings.weights_available()
        stats: dict[str, Any] = {
            "totals": totals,
            "alert_count": len(alerts),
            "videochat_counts": videochat_counts,
            "frames_processed": int(frames_processed),
            "frames_total": int(meta.frame_count),
            "frame_stride": int(stride),
            "processing_sec": round(max(0.0, float(elapsed_sec)), 2),
            "video": meta.to_dict() if hasattr(meta, "to_dict") else {},
            "models": {
                "employee": Path(self.settings.employee_model).name,
                "ppe": Path(self.settings.ppe_model).name,
                "employee_weights_available": weights["employee"],
                "ppe_weights_available": weights["ppe"],
                "videochat": self._vinfo(),
            },
        }
        if final:
            stats["completed_at"] = utc_iso(utcnow())
        return stats

    # ------------------------------------------------------------ track storage
    def _persist_tracks(self, job_id: str, summaries: list[TrackSummary]) -> None:
        with self.db.session() as session:
            session.execute(delete(TrackPPEResult).where(TrackPPEResult.job_id == job_id))
            session.execute(delete(ComplianceResult).where(ComplianceResult.job_id == job_id))
            session.execute(delete(EmployeeTrack).where(EmployeeTrack.job_id == job_id))
            for summary in summaries:
                track_row = EmployeeTrack(
                    job_id=job_id,
                    tracking_id=summary.tracking_id,
                    first_seen_sec=summary.first_seen_sec,
                    last_seen_sec=summary.last_seen_sec,
                    first_frame=summary.first_frame,
                    last_frame=summary.last_frame,
                    frames_seen=summary.frames_seen,
                    mean_confidence=summary.mean_confidence,
                    compliance_status=summary.compliance_status,
                    required_ppe=summary.required_items,
                    ppe_status=summary.ppe_status,
                    zones_seen=summary.zones_seen,
                    violation_count=summary.violation_count,
                )
                session.add(track_row)
                session.flush()
                for item in summary.required_items:
                    detail = summary.ppe_details.get(item, {})
                    session.add(
                        TrackPPEResult(
                            job_id=job_id,
                            track_id=track_row.id,
                            tracking_id=summary.tracking_id,
                            ppe_item=item,
                            required=True,
                            status=summary.ppe_status.get(item, "unable_to_determine"),
                            confidence=detail.get("confidence"),
                            observed_frames=int(detail.get("observed_frames", 0) or 0),
                            status_counts=detail.get("status_counts") or {},
                            reason=detail.get("reason"),
                            rule_code=detail.get("rule_code"),
                            rule_violated=detail.get("rule_violated"),
                        )
                    )
                violations = []
                for item in summary.required_items:
                    status = summary.ppe_status.get(item)
                    detail = summary.ppe_details.get(item, {})
                    if status in {"missing", "incorrectly_worn"}:
                        violations.append(
                            {
                                "item": item,
                                "ppe_status": status,
                                "rule_code": detail.get("rule_code"),
                                "rule_violated": detail.get("rule_violated"),
                                "reason": detail.get("reason"),
                            }
                        )
                session.add(
                    ComplianceResult(
                        job_id=job_id,
                        track_id=track_row.id,
                        tracking_id=summary.tracking_id,
                        status=summary.compliance_status,
                        required_items=summary.required_items,
                        item_statuses=summary.ppe_status,
                        violations=violations,
                        evaluated_frames=summary.evaluated_frames,
                        compliant_frames=summary.compliant_frames,
                        violation_frames=summary.violation_frames,
                        inconclusive_frames=summary.inconclusive_frames,
                        zones_seen=summary.zones_seen,
                        rationale=summary.rationale,
                    )
                )
            session.commit()

    # -------------------------------------------------------------- clip bounds
    def _clip_bounds(self, alert: Any, duration: float) -> tuple[float, float]:
        first = float(alert.incident_start_sec if alert.incident_start_sec is not None else alert.timestamp_sec or 0.0)
        last = float(alert.incident_end_sec if alert.incident_end_sec is not None else first)
        duration = max(0.05, float(duration or max(last, first) + 1.0))
        lead = self.settings.videochat_clip_lead_sec
        tail = self.settings.videochat_clip_tail_sec
        max_len = self.settings.videochat_max_clip_sec
        start = max(0.0, first - lead)
        end = min(duration, max(last + tail, first + 1.0))
        if end - start > max_len:
            end = min(duration, start + max_len)
            if end < first + 0.1:
                start = max(0.0, min(first - 0.2, duration - max_len))
                end = min(duration, start + max_len)
        if end - start < 0.25:
            start = max(0.0, min(start, max(0.0, duration - 0.25)))
            end = min(duration, max(end, start + 0.25))
        return max(0.0, start), min(duration, end)

    # ------------------------------------------------------------------ process
    def process_job(self, job_id: str) -> bool:
        """Process one queued job to completion. Returns True on success."""
        snapshot = self._snapshot_job(job_id)
        if snapshot is None:
            logger.warning("Pipeline asked to process unknown job %s", job_id)
            return False
        if snapshot["status"] == "completed":
            return True

        started_perf = time.perf_counter()
        job_dir = self.settings.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        source_path = Path(snapshot["source_path"] or "source.mp4")
        if not source_path.is_absolute():
            source_path = job_dir / source_path

        writer: AnnotatedVideoWriter | None = None
        try:
            self._patch_job(
                job_id,
                status="processing",
                stage="Preparing video previews",
                progress=0.01,
                processed_frames=0,
                current_frame=0,
                error=None,
                stats=None,
                started_at=utcnow(),
                completed_at=None,
                processed_path=None,
                report_path=None,
            )

            # Snapshot current SOP configuration for this job.
            with self.db.session() as session:
                engine = SOPComplianceEngine.from_session(session)

            meta = VideoProcessor.probe(source_path)
            stride = max(1, int(self.settings.frame_stride))

            # Browser-friendly original preview (or direct source for H.264 MP4).
            preview_rel = snapshot.get("preview_path")
            preview_abs = (job_dir / preview_rel) if preview_rel else None
            if not preview_abs or not preview_abs.exists():
                preview_abs = VideoProcessor.prepare_original_preview(
                    source_path, job_dir / ORIGINAL_PREVIEW_NAME, snapshot.get("extension")
                )
                if preview_abs is not None:
                    try:
                        preview_rel = preview_abs.resolve().relative_to(job_dir.resolve()).as_posix()
                    except ValueError:
                        preview_rel = preview_abs.name
                    self._patch_video(job_id, preview_path=preview_rel)
                else:
                    preview_rel = None

            is_sop_job = self.sop_analyzer.section_for(job_id) is not None
            if not is_sop_job and preview_abs is not None and is_hdr(source_path):
                source_path = Path(preview_abs)
                meta = VideoProcessor.probe(source_path)

            self._patch_job(
                job_id,
                width=meta.width,
                height=meta.height,
                fps=round(meta.fps, 3),
                total_frames=meta.frame_count,
                duration_sec=round(meta.duration_sec, 3),
                progress=0.04,
                stage="Loading models and SOP rules",
            )

            if is_sop_job:
                return self._process_sop_job(job_id, source_path, job_dir, meta, preview_rel, started_perf)

            # Load / validate components before writing any output video.
            employee_detector = self._get_employee_detector()
            ppe_detector = self._get_ppe_detector()
            tracker = self._make_tracker(meta.fps)
            assessor = PPEAssessor(PPEAssessmentConfig.from_settings(self.settings))
            aggregator = ComplianceAggregator(
                compliant_min_detected_ratio=self.settings.compliant_min_detected_ratio
            )
            incidents = ViolationIncidentTracker(
                confirm_frames=self.settings.violation_confirm_frames,
                candidate_gap_sec=self.settings.candidate_gap_sec,
                resolution_grace_sec=self.settings.resolution_grace_sec,
            )
            zones_list = sorted(engine.zones.values(), key=lambda z: (z.id is None, z.id or 0))
            output_fps = max(1.0, meta.fps / float(stride))
            writer = AnnotatedVideoWriter(job_dir / PROCESSED_VIDEO_NAME, output_fps, (meta.width, meta.height))

            track_alerts: dict[int, list[Any]] = {}
            processed_frames = 0
            last_progress = started_perf - 1.0
            known_alert_ids: set[int] = set()

            # ------------------------------------------------------- main loop
            for packet in VideoProcessor.iter_frames(source_path, stride=stride):
                frame = packet.frame
                frame_index = int(packet.frame_index)
                timestamp = float(packet.timestamp_sec)

                employee_detections: list[EmployeeDetection] = employee_detector.detect(frame)
                employees = tracker.update(employee_detections)
                ppe_detections = ppe_detector.detect(frame)
                assessments = assessor.assess_frame(employees, ppe_detections, frame=frame)

                frame_results: dict[int, FrameComplianceResult] = {}
                observations: list[ViolationObservation] = []
                for employee in employees:
                    tid = int(employee.tracking_id)
                    assessment: EmployeePPEAssessment = assessments.get(tid) or EmployeePPEAssessment(tid)
                    result = engine.evaluate(tid, employee.bbox, (meta.width, meta.height), assessment)
                    frame_results[tid] = result
                    aggregator.observe(employee, result, timestamp, frame_index)
                    for item, info in result.items.items():
                        if not info.get("required"):
                            continue
                        observations.append(
                            ViolationObservation(
                                tracking_id=tid,
                                ppe_item=item,
                                status=str(info.get("status")),
                                rule_id=info.get("rule_id"),
                                rule_code=info.get("rule_code"),
                                rule_name=info.get("rule_name"),
                                rule_violated=info.get("rule_violated"),
                                severity=str(info.get("severity") or "high"),
                                zone_id=info.get("zone_id"),
                                zone_name=info.get("zone_name"),
                                confidence=info.get("confidence"),
                                reason=str(info.get("reason") or ""),
                                frame_index=frame_index,
                                timestamp_sec=timestamp,
                                bbox=employee.bbox,
                                evidence={
                                    "ppe_raw_status": info.get("raw_status"),
                                    "rule_code": info.get("rule_code"),
                                    "zone": info.get("zone_name"),
                                    "tracking_confidence": round(float(employee.confidence), 4),
                                    "frame_width": meta.width,
                                    "frame_height": meta.height,
                                },
                            )
                        )

                incident_update = incidents.update(observations, timestamp, frame_index)
                annotated = annotate_frame(
                    frame,
                    employees,
                    frame_results,
                    zones_list,
                    timestamp_label=format_timestamp(timestamp),
                    frame_index=frame_index,
                )

                for signal in incident_update.new_incidents:
                    alert, created = self.alert_manager.create_alert(
                        job_id,
                        signal,
                        annotated_frame=annotated,
                        tracking_info={
                            "tracking_id": signal.tracking_id,
                            "employee_tracking_id": f"TRK-{signal.tracking_id:04d}",
                            "confirmation_frame": frame_index,
                        },
                    )
                    incidents.attach_alert(signal.key, alert.id)
                    if created:
                        track_alerts.setdefault(int(signal.tracking_id), []).append(alert)
                        known_alert_ids.add(int(alert.id))
                        logger.info(
                            "Job %s: created %s (track #%s, %s %s, conf %.2f)",
                            job_id, alert.incident_id, signal.tracking_id, signal.ppe_status,
                            signal.ppe_item, signal.confidence,
                        )

                for closed in incident_update.closed_incidents:
                    if closed.alert_id is not None:
                        self.alert_manager.finish_incident(
                            closed.alert_id, closed.last_violation_ts, closed.last_violation_frame
                        )

                writer.write(annotated)
                processed_frames += 1

                # Periodic progress + live partial stats.
                now = time.perf_counter()
                if frame_index == 0 or incident_update.new_incidents or (now - last_progress) >= self.progress_interval_sec:
                    fraction = min(1.0, max(0.0, (frame_index + 1) / float(max(1, meta.frame_count))))
                    progress = 0.04 + self.main_progress_share * fraction
                    alert_list = [a for alerts in track_alerts.values() for a in alerts]
                    stats = self._collect_stats(
                        aggregator=aggregator,
                        alerts=alert_list,
                        meta=meta,
                        frames_processed=processed_frames,
                        stride=stride,
                        elapsed_sec=now - started_perf,
                        final=False,
                    )
                    try:
                        self._patch_job(
                            job_id,
                            processed_frames=processed_frames,
                            current_frame=frame_index,
                            progress=round(progress, 4),
                            stage="Detecting employees and PPE · tracking · SOP compliance",
                            stats=stats,
                        )
                    except Exception as exc:  # progress write must not kill video processing
                        logger.warning("Progress update failed for job %s: %s", job_id, exc)
                    last_progress = now

            if processed_frames == 0:
                raise VideoProcessingError("No decodable video frames were processed")

            # Close analyzed video (H.264 transcode).
            final_video = writer.close()
            writer = None
            try:
                processed_rel = final_video.resolve().relative_to(job_dir.resolve()).as_posix()
            except ValueError:  # pragma: no cover - defensive
                processed_rel = final_video.name

            # Close active episodes & persist final incident end times.
            finalize_update = incidents.finalize(meta.duration_sec)
            for closed in finalize_update.closed_incidents:
                if closed.alert_id is not None:
                    self.alert_manager.finish_incident(
                        closed.alert_id, closed.last_violation_ts, closed.last_violation_frame
                    )

            final_alerts = sorted(self.alert_manager.list_alerts(job_id), key=lambda a: a.id)
            summaries = aggregator.summarize(final_alerts)
            self._persist_tracks(job_id, summaries)

            stats = self._collect_stats(
                aggregator=aggregator,
                alerts=final_alerts,
                meta=meta,
                frames_processed=processed_frames,
                stride=stride,
                elapsed_sec=time.perf_counter() - started_perf,
                final=False,
            )
            self._patch_job(
                job_id,
                progress=round(0.04 + self.main_progress_share, 4),
                stage="Extracting evidence clips",
                processed_path=processed_rel,
                stats=stats,
            )

            # ------------------------------------------- evidence clips
            total_alerts = max(1, len(final_alerts))
            for index, alert in enumerate(final_alerts):
                clip_abs = job_dir / "alerts" / f"{alert.incident_id}_clip.mp4"
                clip_rel = clip_abs.relative_to(job_dir).as_posix()
                if not clip_abs.exists() or clip_abs.stat().st_size == 0:
                    start, end = self._clip_bounds(alert, meta.duration_sec)
                    try:
                        VideoProcessor.extract_clip(source_path, start, end, clip_abs)
                        self.alert_manager.set_clip(alert.id, clip_rel)
                    except Exception as exc:
                        logger.warning("Clip extraction failed for %s: %s", alert.incident_id, exc)
                else:
                    self.alert_manager.set_clip(alert.id, clip_rel)
                self._patch_job(
                    job_id,
                    progress=round(0.04 + self.main_progress_share + 0.04 * (index + 1) / total_alerts, 4),
                    stage="Extracting evidence clips",
                )

            # ------------------------------------------- VideoChat3 context
            alerts_for_vc = sorted(self.alert_manager.list_alerts(job_id), key=lambda a: a.id)
            analyzer = self._get_analyzer()
            vc_enabled = self.settings.videochat_enabled
            total_vc = max(1, len(alerts_for_vc))
            for index, alert in enumerate(alerts_for_vc):
                clip_abs = None
                if alert.clip_path:
                    candidate = job_dir / alert.clip_path
                    if candidate.exists() and candidate.stat().st_size > 0:
                        clip_abs = candidate
                try:
                    analysis = analyzer.analyze_incident(clip_abs, build_videochat_context(alert))
                except Exception as exc:  # analyzer should never raise; be safe
                    logger.exception("VideoChat3 analysis raised for %s", alert.incident_id)
                    analysis = VideoChatAnalysis(
                        status="error",
                        backend=self.settings.videochat_backend,
                        model_id=self.settings.videochat_model_id,
                        verdict="unclear",
                        error=f"{type(exc).__name__}: {exc}"[:500],
                    )
                self.alert_manager.update_videochat(alert.id, analysis)
                self._patch_job(
                    job_id,
                    progress=round(
                        0.04 + self.main_progress_share + 0.04 + 0.05 * (index + 1) / total_vc, 4
                    ),
                    stage="VideoChat3 contextual analysis" if vc_enabled else "Finalizing results",
                )

            # ------------------------------------------------------ finalize
            final_alerts = sorted(self.alert_manager.list_alerts(job_id), key=lambda a: a.id)
            now = time.perf_counter()
            stats = self._collect_stats(
                aggregator=aggregator,
                alerts=final_alerts,
                meta=meta,
                frames_processed=processed_frames,
                stride=stride,
                elapsed_sec=now - started_perf,
                final=True,
            )
            self._patch_job(
                job_id,
                status="completed",
                stage="Completed",
                progress=1.0,
                processed_frames=processed_frames,
                current_frame=meta.frame_count,
                processed_path=processed_rel,
                error=None,
                completed_at=utcnow(),
                stats=stats,
            )
            try:
                self._get_report_generator().generate(job_id)
            except Exception:
                logger.exception("Report generation failed for job %s", job_id)

            totals = stats["totals"]
            logger.info(
                "Job %s completed in %.1fs: %s frames, %s employees, %s alerts "
                "(compliant=%s, violations=%s, inconclusive=%s)",
                job_id, now - started_perf, processed_frames, totals["total_employees"],
                totals["alert_count"], totals["compliant_employees"],
                totals["employees_with_violations"], totals["inconclusive_employees"],
            )
            return True

        except Exception as exc:
            logger.exception("Job %s failed: %s", job_id, exc)
            if writer is not None:
                writer.abort()
            self._mark_failed(job_id, exc)
            return False


    # --------------------------------------------------------- SOP (VideoChat3)
    def _process_sop_job(
        self, job_id: str, source_path: Path, job_dir: Path, meta: Any, preview_rel: str | None, started_perf: float
    ) -> bool:
        """Evaluate the video against the SOP section chosen at upload time."""

        def report(fraction: float, stage: str) -> None:
            self._patch_job(
                job_id,
                progress=round(0.04 + 0.95 * fraction, 4),
                stage=stage,
                current_frame=int(meta.frame_count * fraction),
                processed_frames=int(meta.frame_count * fraction),
            )

        self.sop_analyzer.run(job_id, source_path, job_dir, meta.duration_sec, report)
        self._patch_job(
            job_id,
            status="completed",
            stage="Completed",
            progress=1.0,
            processed_frames=meta.frame_count,
            current_frame=meta.frame_count,
            processed_path=preview_rel,
            error=None,
            completed_at=utcnow(),
        )
        logger.info("SOP job %s completed in %.1fs", job_id, time.perf_counter() - started_perf)
        return True


# ------------------------------------------------------------------- job queue
class PipelineService:
    """Single background worker processing submitted job IDs sequentially."""

    def __init__(self, pipeline: VideoPipeline) -> None:
        self.pipeline = pipeline
        self._queue: "queue.Queue[str | None]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="ppe-compliance-worker", daemon=True)
            self._thread.start()

    def submit(self, job_id: str) -> None:
        """Queue a job for processing; starts the worker thread on first use."""
        self.start()
        self._queue.put(str(job_id))

    def _run(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                if job_id is None:
                    return
                try:
                    self.pipeline.process_job(job_id)
                except Exception:  # process_job already catches; last-resort guard
                    logger.exception("Unhandled pipeline error for job %s", job_id)
            finally:
                self._queue.task_done()

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the worker to exit after draining queued jobs and wait for it."""
        thread = self._thread
        if thread is None:
            return
        self._queue.put(None)
        thread.join(timeout)
        with self._lock:
            if self._thread is thread and not thread.is_alive():
                self._thread = None

    def pending_jobs(self) -> int:
        return int(getattr(self._queue, "unfinished_tasks", 0))
