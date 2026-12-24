"""Per-job compliance report generation (JSON + standalone HTML)."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from models import (
    Alert,
    ComplianceResult,
    EmployeeTrack,
    Job,
    PPE_ITEM_LABELS,
    TrackPPEResult,
)
from services.alert_manager import serialize_alert
from utils import utc_iso, utcnow


@dataclass
class ReportResult:
    job_id: str
    html_path: Path
    json_path: Path
    html_relpath: str
    json_relpath: str
    generated_at: str
    data: dict[str, Any] = field(default_factory=dict)


def _e(value: Any) -> str:
    if value is None:
        return "—"
    return html.escape(str(value), quote=True)


def _status_badge(status: str) -> str:
    tone = {
        "compliant": "ok",
        "detected": "ok",
        "available": "ok",
        "violation": "bad",
        "missing": "bad",
        "incorrectly_worn": "bad",
        "error": "bad",
        "inconclusive": "warn",
        "unable_to_determine": "warn",
        "pending": "muted",
        "unavailable": "muted",
        "mock": "warn",
    }.get(status, "muted")
    return f'<span class="badge {tone}">{_e(str(status).replace("_", " "))}</span>'


class ReportGenerator:
    """Builds JSON and HTML compliance reports from SQLite state."""

    def __init__(self, session_factory: Any, jobs_dir: str | Path) -> None:
        self.SessionLocal = session_factory
        self.jobs_dir = Path(jobs_dir).resolve()

    # ------------------------------------------------------------------ data
    def build_report_data(self, job_id: str) -> dict[str, Any]:
        with self.SessionLocal() as session:
            job = session.get(Job, job_id)
            if job is None:
                raise KeyError(f"Job '{job_id}' not found")
            video = job.video
            tracks = list(
                session.scalars(
                    select(EmployeeTrack).where(EmployeeTrack.job_id == job_id).order_by(EmployeeTrack.tracking_id)
                ).all()
            )
            ppe_rows = list(
                session.scalars(
                    select(TrackPPEResult).where(TrackPPEResult.job_id == job_id).order_by(
                        TrackPPEResult.tracking_id, TrackPPEResult.ppe_item
                    )
                ).all()
            )
            compliance_rows = list(
                session.scalars(
                    select(ComplianceResult).where(ComplianceResult.job_id == job_id).order_by(
                        ComplianceResult.tracking_id
                    )
                ).all()
            )
            alerts = list(
                session.scalars(select(Alert).where(Alert.job_id == job_id).order_by(Alert.id)).all()
            )
            ppe_by_track: dict[int, list[dict[str, Any]]] = {}
            for row in ppe_rows:
                ppe_by_track.setdefault(int(row.tracking_id), []).append(
                    {
                        "ppe_item": row.ppe_item,
                        "required": bool(row.required),
                        "status": row.status,
                        "confidence": row.confidence,
                        "observed_frames": row.observed_frames,
                        "status_counts": row.status_counts,
                        "reason": row.reason,
                        "rule_code": row.rule_code,
                        "rule_violated": row.rule_violated,
                    }
                )
            compliance_by_track = {int(row.tracking_id): row for row in compliance_rows}
            tracks_payload: list[dict[str, Any]] = []
            for track in tracks:
                comp = compliance_by_track.get(int(track.tracking_id))
                tracks_payload.append(
                    {
                        "tracking_id": int(track.tracking_id),
                        "employee_tracking_id": f"TRK-{int(track.tracking_id):04d}",
                        "first_seen_sec": track.first_seen_sec,
                        "last_seen_sec": track.last_seen_sec,
                        "frames_seen": track.frames_seen,
                        "mean_confidence": track.mean_confidence,
                        "compliance_status": track.compliance_status,
                        "required_ppe": track.required_ppe or [],
                        "ppe_status": track.ppe_status or {},
                        "zones_seen": track.zones_seen or [],
                        "violation_count": track.violation_count,
                        "ppe_results": ppe_by_track.get(int(track.tracking_id), []),
                        "compliance": {
                            "status": comp.status if comp else track.compliance_status,
                            "evaluated_frames": comp.evaluated_frames if comp else 0,
                            "compliant_frames": comp.compliant_frames if comp else 0,
                            "violation_frames": comp.violation_frames if comp else 0,
                            "inconclusive_frames": comp.inconclusive_frames if comp else 0,
                            "violations": comp.violations if comp else [],
                            "rationale": comp.rationale if comp else "",
                        },
                    }
                )
            data = {
                "app": "AI-Based Employee PPE Compliance Monitoring System",
                "generated_at": utc_iso(utcnow()),
                "job": {
                    "id": job.id,
                    "status": job.status,
                    "stage": job.stage,
                    "error": job.error,
                    "created_at": utc_iso(job.created_at),
                    "started_at": utc_iso(job.started_at),
                    "completed_at": utc_iso(job.completed_at),
                    "processed_video_url": f"/media/jobs/{job.id}/{job.processed_path}" if job.processed_path else None,
                    "stats": job.stats or {},
                },
                "uploaded_video": {
                    "original_filename": video.original_filename if video else None,
                    "extension": video.extension if video else None,
                    "size_bytes": video.size_bytes if video else None,
                    "width": video.width if video else None,
                    "height": video.height if video else None,
                    "fps": video.fps if video else None,
                    "frame_count": video.frame_count if video else None,
                    "duration_sec": video.duration_sec if video else None,
                    "codec": video.codec if video else None,
                    "source_url": f"/media/jobs/{job.id}/{video.source_path}" if video and video.source_path else None,
                    "preview_url": f"/media/jobs/{job.id}/{video.preview_path}" if video and video.preview_path else None,
                },
                "tracks": tracks_payload,
                "alerts": [serialize_alert(alert) for alert in alerts],
                "disclaimer": (
                    "Employee tracking IDs are pseudonymous ByteTrack IDs and are not biometric identities. "
                    "Dedicated PPE detection + SOP rules decide alerts; VideoChat3-4B only adds supplementary "
                    "context and never creates, removes or changes a violation. 'unable_to_determine' items "
                    "are never treated as missing."
                ),
            }
            return data

    # ------------------------------------------------------------------ html
    def render_html(self, data: dict[str, Any]) -> str:
        job = data["job"]
        video = data["uploaded_video"]
        stats = job.get("stats") or {}
        totals = stats.get("totals") or stats
        alerts = data.get("alerts") or []
        tracks = data.get("tracks") or []

        def kpi(label: str, value: Any, tone: str = "") -> str:
            return (
                f'<div class="kpi {tone}"><div class="kpi-value">{_e(value)}</div>'
                f'<div class="kpi-label">{_e(label)}</div></div>'
            )

        kpis = "".join(
            [
                kpi("Total Employees Detected", totals.get("total_employees", 0)),
                kpi("Compliant Employees", totals.get("compliant_employees", 0), "ok"),
                kpi("Employees with Violations", totals.get("employees_with_violations", 0), "bad"),
                kpi("Mask Violations", totals.get("mask_violations", 0), "bad"),
                kpi("Glove Violations", totals.get("glove_violations", 0), "bad"),
                kpi("Helmet Violations", totals.get("helmet_violations", 0), "bad"),
                kpi("Goggles Violations", totals.get("goggles_violations", 0), "bad"),
            ]
        )

        alert_rows = []
        for alert in alerts:
            vc = alert.get("videochat") or {}
            screenshot = alert.get("screenshot_url")
            shot_html = (
                f'<a href="{_e(screenshot)}" target="_blank"><img class="shot" src="{_e(screenshot)}" alt="incident screenshot"></a>'
                if screenshot else "—"
            )
            alert_rows.append(
                "<tr>"
                f"<td class='mono'>{_e(alert.get('incident_id'))}</td>"
                f"<td class='mono'>{_e(alert.get('employee_tracking_id'))}</td>"
                f"<td>{_e(alert.get('violation_category'))}<br><small>{_e(alert.get('ppe_status'))}</small></td>"
                f"<td>{_e(alert.get('missing_ppe_label'))}</td>"
                f"<td class='mono'>{_e(alert.get('timestamp_label'))}</td>"
                f"<td>{_e(round(float(alert.get('detection_confidence') or 0) * 100, 1))}%</td>"
                f"<td>{_e(alert.get('sop_rule_violated'))}</td>"
                f"<td>{_status_badge(alert.get('review_status', 'pending'))}</td>"
                f"<td>{_status_badge(vc.get('status', 'pending'))}<br><small>{_e(vc.get('verdict') or '')}</small>"
                f"<br><small>{_e(vc.get('analysis') or vc.get('error') or '')}</small></td>"
                f"<td>{shot_html}</td>"
                "</tr>"
            )
        alerts_table = (
            "<table><thead><tr><th>Incident ID</th><th>Employee Tracking ID</th><th>Violation category</th>"
            "<th>Missing PPE item</th><th>Video timestamp</th><th>Detection confidence</th>"
            "<th>SOP rule violated</th><th>Review status</th><th>VideoChat3 analysis (context only)</th>"
            "<th>Incident screenshot</th></tr></thead><tbody>"
            + ("".join(alert_rows) or '<tr><td colspan="10" class="empty">No violations recorded.</td></tr>')
            + "</tbody></table>"
        )

        track_rows = []
        for track in tracks:
            ppe_parts = " ".join(
                f"{_status_badge(status)} <small>{_e(label)}</small>"
                for item, status in (track.get("ppe_status") or {}).items()
                for label in [PPE_ITEM_LABELS.get(item, item)]
            )
            track_rows.append(
                "<tr>"
                f"<td class='mono'>{_e(track.get('employee_tracking_id'))}</td>"
                f"<td class='mono'>{_e(track.get('first_seen_sec'))}s → {_e(track.get('last_seen_sec'))}s</td>"
                f"<td>{_e(track.get('frames_seen'))}</td>"
                f"<td>{_status_badge(track.get('compliance_status'))}</td>"
                f"<td>{ppe_parts or '—'}</td>"
                f"<td>{_e(track.get('violation_count'))}</td>"
                f"<td><small>{_e((track.get('compliance') or {}).get('rationale'))}</small></td>"
                "</tr>"
            )
        tracks_table = (
            "<table><thead><tr><th>Employee Tracking ID</th><th>Track window</th><th>Frames</th>"
            "<th>Compliance status</th><th>PPE item results</th><th>Alerts</th><th>Rationale</th></tr></thead><tbody>"
            + ("".join(track_rows) or '<tr><td colspan="7" class="empty">No tracked employees.</td></tr>')
            + "</tbody></table>"
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PPE Compliance Report · {_e(job.get('id'))}</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #0b1220; color: #e2e8f0; font: 14px/1.5 "Segoe UI", system-ui, sans-serif; }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 28px; }}
  h1 {{ margin: 0 0 4px; font-size: 24px; }}
  h2 {{ margin: 28px 0 10px; font-size: 17px; color: #f8fafc; }}
  .muted {{ color: #94a3b8; }}
  .meta {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin: 18px 0; }}
  .meta div {{ background: #111c31; border: 1px solid #1e293b; border-radius: 10px; padding: 10px 12px; }}
  .meta span {{ display: block; color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 18px 0; }}
  .kpi {{ background: #111c31; border: 1px solid #1e293b; border-radius: 12px; padding: 12px 14px; }}
  .kpi.ok {{ border-color: #166534; }} .kpi.bad {{ border-color: #7f1d1d; }}
  .kpi-value {{ font-size: 24px; font-weight: 700; }} .kpi.ok .kpi-value {{ color: #4ade80; }} .kpi.bad .kpi-value {{ color: #f87171; }}
  .kpi-label {{ color: #94a3b8; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: #111c31; border: 1px solid #1e293b; border-radius: 12px; overflow: hidden; font-size: 12.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid #1e293b; text-align: left; vertical-align: top; }}
  th {{ background: #16233b; color: #cbd5e1; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }}
  .table-wrap {{ overflow-x: auto; border-radius: 12px; }}
  .mono {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; text-transform: capitalize; border: 1px solid #334155; color: #cbd5e1; background: #1e293b; }}
  .badge.ok {{ color: #4ade80; border-color: #166534; background: #052e16; }}
  .badge.bad {{ color: #fca5a5; border-color: #7f1d1d; background: #2a0d0d; }}
  .badge.warn {{ color: #fcd34d; border-color: #92400e; background: #2a1c05; }}
  .badge.muted {{ color: #94a3b8; }}
  .shot {{ width: 150px; border-radius: 6px; border: 1px solid #334155; display: block; }}
  .empty {{ color: #94a3b8; text-align: center; padding: 22px; }}
  .note {{ margin-top: 22px; padding: 12px 14px; border: 1px dashed #334155; border-radius: 10px; color: #94a3b8; font-size: 12.5px; }}
  a {{ color: #38bdf8; }}
</style>
</head>
<body>
<main>
  <h1>PPE Compliance Monitoring Report</h1>
  <div class="muted">Generated {_e(data.get('generated_at'))} · Report for job {_e(job.get('id'))}</div>
  <div class="meta">
    <div><span>Uploaded video</span>{_e(video.get('original_filename'))}</div>
    <div><span>Processing status</span>{_status_badge(str(job.get('status')))}</div>
    <div><span>Resolution / FPS</span>{_e(video.get('width'))}×{_e(video.get('height'))} · {_e(video.get('fps'))} fps</div>
    <div><span>Duration</span>{_e(video.get('duration_sec'))} s</div>
    <div><span>Processed video</span>{('<a href="' + _e(job.get('processed_video_url')) + '">Open analyzed video</a>') if job.get('processed_video_url') else '—'}</div>
    <div><span>VideoChat3-4B backend</span>{_e(((stats.get('models') or {}).get('videochat') or {}).get('backend') or '—')}</div>
  </div>
  <div class="kpis">{kpis}</div>
  <h2>Violation incident history</h2>
  <div class="table-wrap">{alerts_table}</div>
  <h2>Video analysis results · tracked employees</h2>
  <div class="table-wrap">{tracks_table}</div>
  <p class="note">{_e(data.get('disclaimer'))}</p>
</main>
</body>
</html>
"""

    # --------------------------------------------------------------- generate
    def generate(self, job_id: str, *, save_to_job: bool = True) -> ReportResult:
        data = self.build_report_data(job_id)
        job_dir = self.jobs_dir / str(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        json_path = job_dir / "report.json"
        html_path = job_dir / "report.html"
        json_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        html_path.write_text(self.render_html(data), encoding="utf-8")
        if save_to_job:
            with self.SessionLocal() as session:
                job = session.get(Job, job_id)
                if job is not None:
                    job.report_path = "report.html"
                    session.commit()
        return ReportResult(
            job_id=str(job_id),
            html_path=html_path,
            json_path=json_path,
            html_relpath="report.html",
            json_relpath="report.json",
            generated_at=str(data.get("generated_at")),
            data=data,
        )
