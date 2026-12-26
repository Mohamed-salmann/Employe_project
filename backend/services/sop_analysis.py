"""Run, persist and serialize VideoChat3 SOP analyses."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np
from sqlalchemy import select

from models import REVIEW_STATUSES, SopAlert, SopAnalysis, SopStepResult
from services import sop_evaluator as ev
from services.hdr_video import SampledFrame, sample_frames
from services.sop_catalog import SOP_DOCUMENT, SopSection, get_section
from services.videochat3_openvino import MERGE_FRAMES, VideoChat3OpenVINO, fit_size, model_files_missing
from utils import utc_iso, utcnow

logger = logging.getLogger(__name__)

CONVERT_HINT = "Run 'python scripts/convert_videochat3.py' in the backend folder once to download and prepare the official weights."

_runtime: VideoChat3OpenVINO | None = None
_runtime_key: tuple[str, str] | None = None
_runtime_lock = threading.Lock()


class ModelUnavailableError(RuntimeError):
    """VideoChat3 cannot run on this machine in its current setup."""


def get_runtime(model_dir: str | Path, device: str = "AUTO") -> VideoChat3OpenVINO:
    """Load VideoChat3 once per process (it needs several GB of memory)."""
    global _runtime, _runtime_key
    key = (str(Path(model_dir).resolve()), device.upper())
    with _runtime_lock:
        if _runtime is None or _runtime_key != key:
            missing = model_files_missing(model_dir)
            if missing:
                raise ModelUnavailableError(f"VideoChat3-4B is not installed ({', '.join(missing)} missing in {model_dir}). {CONVERT_HINT}")
            try:
                _runtime = VideoChat3OpenVINO(model_dir, device, cache_dir=Path(model_dir) / "cache")
            except ImportError as exc:
                raise ModelUnavailableError(f"OpenVINO is not installed: {exc}. Run 'pip install -r requirements.txt'.") from exc
            _runtime_key = key
        return _runtime


def _segments(frames: Iterator[SampledFrame], count: int) -> Iterator[list[SampledFrame]]:
    batch: list[SampledFrame] = []
    for frame in frames:
        batch.append(frame)
        if len(batch) == count:
            yield batch
            batch = []
    if batch:
        yield batch


def timestamp_label(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    total = int(max(0.0, seconds))
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


class SopAnalyzer:
    """Analyzes one job; writes results after every segment so alerts appear live."""

    def __init__(self, session_factory: Any, settings: Any, runtime: Any | None = None) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self._runtime = runtime

    def _get_runtime(self) -> Any:
        return self._runtime or get_runtime(self.settings.videochat_model_dir, self.settings.videochat_device)

    def section_for(self, job_id: str) -> str | None:
        with self.session_factory() as session:
            row = session.get(SopAnalysis, job_id)
            return row.section_id if row else None

    def run(self, job_id: str, source: Path, job_dir: Path, duration: float, progress: Callable[[float, str], None]) -> None:
        section = get_section(self.section_for(job_id) or "")
        self._patch(job_id, status="processing", error=None, segments=[], completed_at=None)
        self._store(job_id, section, [], False, {})
        try:
            progress(0.0, "Loading VideoChat3-4B")
            runtime = self._get_runtime()
            s = self.settings
            per_segment = max(MERGE_FRAMES, int(s.sop_segment_frames) // MERGE_FRAMES * MERGE_FRAMES)
            total = max(1, int(np.ceil(duration * s.sop_sample_fps / per_segment)))
            segments: list[ev.SegmentResult] = []
            images: dict[int, list[SampledFrame]] = {}
            started = time.perf_counter()
            for index, batch in enumerate(_segments(sample_frames(source, s.sop_sample_fps), per_segment)):
                progress(min(0.99, index / total), f"VideoChat3 analysis · segment {index + 1} of {max(total, index + 1)}")
                height, width = batch[0].image.shape[:2]
                size = fit_size(width, height, s.sop_tokens_per_clip)
                frames = np.stack([cv2.resize(f.image, size, interpolation=cv2.INTER_AREA) for f in batch])
                stamps = [f.timestamp_sec for f in batch]
                with runtime.session(frames, stamps) as video:
                    segments.append(ev.analyze_segment(video, section, index, stamps[0], min(duration, stamps[-1] + 1.0 / s.sop_sample_fps)))
                images = self._save_evidence(job_dir, section, segments, batch, images)
                self._patch(job_id, segments=[segment.to_dict() for segment in segments])
                self._store(job_id, section, segments, False, images)
            if not segments:
                raise RuntimeError("No video frames could be decoded for analysis.")
            results = self._store(job_id, section, segments, True, images)
            self._patch(
                job_id, status="completed", completed_at=utcnow(), summary=ev.summarize([r.status for r in results]),
                model_info={
                    "model": s.videochat_model_id, "runtime": "OpenVINO", "device": getattr(runtime, "device", None),
                    "segments": len(segments), "sample_fps": s.sop_sample_fps, "inference_sec": round(time.perf_counter() - started, 1),
                },
            )
        except Exception as exc:
            self._patch(job_id, status="failed", error=str(exc)[:2000], completed_at=utcnow())
            raise

    # ---------------------------------------------------------------- storage
    def _save_evidence(self, job_dir: Path, section: SopSection, segments: list, batch: list[SampledFrame], known: dict) -> dict:
        """Save the frames of the newest segment that results may refer to."""
        folder = job_dir / "sop"
        folder.mkdir(parents=True, exist_ok=True)
        segment = segments[-1]
        moments = {segment.start} | {o.moment for o in segment.observations.values() if o.moment is not None}
        for moment in moments:
            frame = min(batch, key=lambda f: abs(f.timestamp_sec - moment - 0.5))
            name = f"evidence_{int(round(moment * 10)):06d}.jpg"
            cv2.imwrite(str(folder / name), cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            known[int(round(moment * 10))] = f"sop/{name}"
        return known

    def _patch(self, job_id: str, **fields: Any) -> None:
        with self.session_factory() as session:
            row = session.get(SopAnalysis, job_id)
            if row is not None:
                for key, value in fields.items():
                    setattr(row, key, value)
                session.commit()

    def _store(self, job_id: str, section: SopSection, segments: list, done: bool, images: dict[int, str]) -> list[ev.CheckResult]:
        results = ev.evaluate(section, segments, done)
        with self.session_factory() as session:
            rows = {r.check_id: r for r in session.scalars(select(SopStepResult).where(SopStepResult.job_id == job_id))}
            alerted = set(session.scalars(select(SopAlert.check_id).where(SopAlert.job_id == job_id)))
            for position, result in enumerate(results):
                row = rows.get(result.check.id)
                if row is None:
                    row = SopStepResult(job_id=job_id, check_id=result.check.id, position=position)
                    session.add(row)
                row.model_result = {"status": result.status, "reason": result.reason, "source": result.source, "confidence": result.confidence}
                if row.source == "external":
                    continue  # a person already confirmed this step
                row.status, row.source, row.reason = result.status, result.source, result.reason
                row.observed_activity, row.confidence = result.observed, result.confidence
                row.timestamp_sec, row.end_sec = result.timestamp, result.end
                row.evidence_path = None if result.timestamp is None else images.get(int(round(result.timestamp * 10)))
                if result.status == ev.NON_COMPLIANT and result.check.id not in alerted:
                    session.add(SopAlert(job_id=job_id, check_id=result.check.id))
            session.commit()
        return results

    # -------------------------------------------------------------- user input
    def verify_step(self, job_id: str, check_id: str, status: str | None, note: str | None) -> bool:
        """Record (or with ``status=None`` withdraw) an external confirmation."""
        with self.session_factory() as session:
            row = session.scalar(select(SopStepResult).where(SopStepResult.job_id == job_id, SopStepResult.check_id == check_id))
            if row is None:
                return False
            if status is None:
                model = row.model_result or {}
                row.status, row.source = model.get("status", ev.NOT_VERIFIABLE), model.get("source", "none")
                row.verified_note = row.verified_at = None
            else:
                row.status, row.source, row.verified_note, row.verified_at = status, "external", note, utcnow()
            alert = session.scalar(select(SopAlert).where(SopAlert.job_id == job_id, SopAlert.check_id == check_id))
            if row.status == ev.NON_COMPLIANT and alert is None:
                session.add(SopAlert(job_id=job_id, check_id=check_id))
            session.commit()
            return True

    def review_alert(self, alert_id: int, status: str, notes: str | None) -> bool:
        if status not in REVIEW_STATUSES:
            raise ValueError(f"review_status must be one of: {', '.join(REVIEW_STATUSES)}")
        with self.session_factory() as session:
            alert = session.get(SopAlert, alert_id)
            if alert is None:
                return False
            alert.review_status, alert.review_notes, alert.reviewed_at = status, notes, utcnow()
            session.commit()
            return True

    # ------------------------------------------------------------- serializing
    def payload(self, job_id: str, media_url: Callable[[str, str | None], str | None]) -> dict[str, Any] | None:
        with self.session_factory() as session:
            analysis = session.get(SopAnalysis, job_id)
            if analysis is None:
                return None
            rows = {r.check_id: r for r in session.scalars(select(SopStepResult).where(SopStepResult.job_id == job_id))}
            alerts = list(session.scalars(select(SopAlert).where(SopAlert.job_id == job_id).order_by(SopAlert.id)))
        section = get_section(analysis.section_id)
        results = []
        for check in section.checks:
            row = rows.get(check.id)
            results.append({
                **check.to_dict(),
                "status": row.status if row else ev.PENDING,
                "source": row.source if row else "none",
                "observed_activity": row.observed_activity if row else None,
                "reason": row.reason if row else None,
                "timestamp": timestamp_label(row.timestamp_sec) if row else None,
                "timestamp_sec": row.timestamp_sec if row else None,
                "end_sec": row.end_sec if row else None,
                "evidence_url": media_url(job_id, row.evidence_path) if row else None,
                "confidence": row.confidence if row else None,
                "model_result": row.model_result if row else None,
                "verified_note": row.verified_note if row else None,
                "verified_at": utc_iso(row.verified_at) if row else None,
            })
        by_id = {r["check_id"]: r for r in results}
        alert_payload = [
            {
                "id": alert.id, "check_id": alert.check_id, "sop_section": section.label,
                **{k: by_id[alert.check_id][k] for k in (
                    "step_number", "requirement", "observed_activity", "reason", "timestamp", "timestamp_sec",
                    "end_sec", "evidence_url", "confidence", "source", "verified_note")},
                "review_status": alert.review_status, "review_notes": alert.review_notes, "created_at": utc_iso(alert.created_at),
            }
            for alert in alerts
            if by_id.get(alert.check_id, {}).get("status") == ev.NON_COMPLIANT
        ]
        statuses = [r["status"] for r in results]
        return {
            "video_id": job_id,
            "document": SOP_DOCUMENT,
            "sop_section_id": section.id,
            "sop_section": section.label,
            "analysis_status": analysis.status,
            "overall_status": ev.PENDING if analysis.status in {"queued", "processing"} and ev.NON_COMPLIANT not in statuses else ev.overall_status(statuses),
            "counts": {status: statuses.count(status) for status in ev.STATUSES},
            "results": results,
            "alerts": alert_payload,
            "summary": ev.summarize(statuses),
            "segments": analysis.segments or [],
            "model": analysis.model_info,
            "error": analysis.error,
            "completed_at": utc_iso(analysis.completed_at),
        }
