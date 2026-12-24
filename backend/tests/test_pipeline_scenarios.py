"""End-to-end pipeline scenarios using synthetic videos and injected fake detectors.

These exercise the real pipeline orchestration: previews, ByteTrack interface,
PPE assessment, SOP evaluation, incident confirmation/dedupe, alert persistence,
evidence screenshots/clips, VideoChat3 status handling, track persistence,
reports and honest failure when model weights are missing.
"""

from __future__ import annotations

import shutil

import cv2
import pytest
from sqlalchemy import select

from models import Alert, ComplianceResult, EmployeeTrack, Job, TrackPPEResult, UploadedVideo
from pipeline import VideoPipeline
from services.alert_manager import serialize_alert
from services.video_processor import VideoProcessor
from services.videochat3_analyzer import MOCK_ANALYSIS_TEXT, VideoChat3Analyzer
from tests.conftest import (
    FakeEmployeeDetector,
    FakePPEDetector,
    PersonSpec,
    configure_sop,
    fake_tracker_factory,
    make_settings,
    ppe_for,
)

ALL_RULES = [
    ("SOP-MASK-ALL", "mask", None),
    ("SOP-GLOVES-ALL", "gloves", None),
    ("SOP-HELMET-ALL", "helmet", None),
    ("SOP-GOGGLES-ALL", "goggles", None),
]


# ----------------------------------------------------------------------- helpers
def _enqueue(pipeline: VideoPipeline, video_path, *, job_id: str = "job000000001", original_name: str = "test.mp4") -> str:
    settings = pipeline.settings
    job_dir = settings.job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    dest = job_dir / "source.mp4"
    shutil.copyfile(video_path, dest)
    probe = VideoProcessor.probe(dest)
    with pipeline.db.session() as session:
        session.add(
            Job(
                id=job_id,
                status="queued",
                stage="Queued",
                progress=0.0,
                total_frames=probe.frame_count,
            )
        )
        session.add(
            UploadedVideo(
                id=job_id,
                original_filename=original_name,
                extension=".mp4",
                size_bytes=dest.stat().st_size,
                source_path="source.mp4",
                width=probe.width,
                height=probe.height,
                fps=round(probe.fps, 3),
                frame_count=probe.frame_count,
                duration_sec=round(probe.duration_sec, 3),
                codec=probe.codec,
            )
        )
        session.commit()
    return job_id


def _state(pipeline: VideoPipeline, job_id: str) -> dict:
    with pipeline.db.session() as session:
        job = session.get(Job, job_id)
        alerts = [
            serialize_alert(a)
            for a in session.scalars(select(Alert).where(Alert.job_id == job_id).order_by(Alert.id)).all()
        ]
        tracks = list(
            session.scalars(
                select(EmployeeTrack).where(EmployeeTrack.job_id == job_id).order_by(EmployeeTrack.tracking_id)
            ).all()
        )
        ppe_rows = list(session.scalars(select(TrackPPEResult).where(TrackPPEResult.job_id == job_id)).all())
        comp_rows = list(session.scalars(select(ComplianceResult).where(ComplianceResult.job_id == job_id)).all())
        track_payloads = []
        for track in tracks:
            track_payloads.append(
                {
                    "tracking_id": int(track.tracking_id),
                    "employee_tracking_id": f"TRK-{int(track.tracking_id):04d}",
                    "compliance_status": track.compliance_status,
                    "ppe_status": dict(track.ppe_status or {}),
                    "required_ppe": list(track.required_ppe or []),
                    "zones_seen": list(track.zones_seen or []),
                    "violation_count": int(track.violation_count or 0),
                    "frames_seen": int(track.frames_seen or 0),
                    "first_seen_sec": float(track.first_seen_sec),
                    "last_seen_sec": float(track.last_seen_sec),
                    "ppe_results": {
                        row.ppe_item: {
                            "status": row.status,
                            "confidence": row.confidence,
                            "observed_frames": row.observed_frames,
                            "status_counts": dict(row.status_counts or {}),
                            "rule_code": row.rule_code,
                        }
                        for row in ppe_rows
                        if int(row.tracking_id) == int(track.tracking_id)
                    },
                    "compliance": next(
                        (
                            {
                                "status": c.status,
                                "evaluated_frames": c.evaluated_frames,
                                "compliant_frames": c.compliant_frames,
                                "violation_frames": c.violation_frames,
                                "inconclusive_frames": c.inconclusive_frames,
                                "rationale": c.rationale,
                            }
                            for c in comp_rows
                            if int(c.tracking_id) == int(track.tracking_id)
                        ),
                        None,
                    ),
                }
            )
        job_payload = {
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress,
            "error": job.error,
            "processed_path": job.processed_path,
            "report_path": job.report_path,
            "stats": job.stats,
            "total_frames": job.total_frames,
            "processed_frames": job.processed_frames,
        }
        video = session.get(UploadedVideo, job_id)
        video_payload = {
            "preview_path": video.preview_path if video else None,
            "source_path": video.source_path if video else None,
        }
    return {"job": job_payload, "alerts": alerts, "tracks": track_payloads, "video": video_payload}


def _run(
    tmp_path,
    video_path,
    *,
    specs,
    ppe,
    rules=ALL_RULES,
    zones=None,
    analyzer=None,
    job_id: str = "job000000001",
    **setting_overrides,
):
    settings = make_settings(tmp_path, **setting_overrides)
    pipeline = VideoPipeline(
        settings,
        employee_detector=FakeEmployeeDetector(specs),
        ppe_detector=FakePPEDetector(ppe),
        tracker_factory=fake_tracker_factory(),
        videochat_analyzer=analyzer if analyzer is not None else VideoChat3Analyzer(backend="disabled"),
        progress_interval_sec=1000.0,
    )
    configure_sop(pipeline.db, rules, zones)
    _enqueue(pipeline, video_path, job_id=job_id)
    ok = pipeline.process_job(job_id)
    assert ok is True, state_error(pipeline, job_id)
    return pipeline, job_id, _state(pipeline, job_id)


def state_error(pipeline: VideoPipeline, job_id: str) -> str:
    with pipeline.db.session() as session:
        job = session.get(Job, job_id)
        return f"job failed: {job.error if job else 'missing job'}"


MASK_GLOVES_ONLY = [("SOP-MASK-ALL", "mask", None), ("SOP-GLOVES-ALL", "gloves", None)]


# ------------------------------------------------------------------- happy path
def test_pipeline_employee_with_mask_and_gloves_is_compliant(tmp_path, sample_video):
    spec = PersonSpec()
    ppe = ppe_for(spec, mask="detected", gloves="detected", helmet=None, goggles=None)
    pipeline, job_id, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY)

    job = state["job"]
    assert job["status"] == "completed" and job["stage"] == "Completed"
    assert job["progress"] == 1.0 and job["error"] is None
    assert job["processed_frames"] == 14 and job["total_frames"] == 14
    assert job["processed_path"] == "processed.mp4"
    assert job["report_path"] == "report.html"
    stats = job["stats"]
    totals = stats["totals"]
    assert totals["total_employees"] == 1
    assert totals["compliant_employees"] == 1
    assert totals["employees_with_violations"] == 0
    assert totals["inconclusive_employees"] == 0
    assert totals["alert_count"] == 0
    assert totals["mask_violations"] == totals["glove_violations"] == 0
    assert totals["helmet_violations"] == totals["goggles_violations"] == 0
    assert stats["models"]["employee_weights_available"] is True
    assert stats["models"]["ppe_weights_available"] is True
    assert stats["models"]["videochat"]["backend"] == "disabled"

    assert state["alerts"] == []
    assert len(state["tracks"]) == 1
    track = state["tracks"][0]
    assert track["employee_tracking_id"] == "TRK-0001"
    assert track["compliance_status"] == "compliant"
    assert track["ppe_status"] == {"mask": "detected", "gloves": "detected"}
    assert track["required_ppe"] == ["mask", "gloves"]
    assert track["frames_seen"] == 14
    assert track["ppe_results"]["mask"]["status_counts"] == {"detected": 14}
    assert track["compliance"]["compliant_frames"] == 14
    assert "verified as detected" in track["compliance"]["rationale"]

    job_dir = pipeline.settings.job_dir(job_id)
    # Analyzed video was produced and is decodable.
    processed = job_dir / "processed.mp4"
    assert processed.exists() and processed.stat().st_size > 0
    assert VideoProcessor.probe(processed).frame_count == 14
    # Original preview was transcoded for browser playback.
    assert state["video"]["preview_path"] == "original_preview.mp4"
    assert (job_dir / "original_preview.mp4").exists()
    # Report files exist and include KPIs / employee table.
    html = (job_dir / "report.html").read_text(encoding="utf-8")
    assert "PPE Compliance Monitoring Report" in html
    assert "TRK-0001" in html
    assert (job_dir / "report.json").exists()


# --------------------------------------------------------------- missing single PPE
def test_pipeline_missing_mask_creates_alert_with_full_evidence(tmp_path, sample_video):
    spec = PersonSpec()
    ppe = ppe_for(spec, mask=None, gloves="detected", helmet=None, goggles=None)
    pipeline, job_id, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY)

    assert len(state["alerts"]) == 1
    alert = state["alerts"][0]
    assert alert["incident_id"] == "INC-00001"
    assert alert["employee_tracking_id"] == "TRK-0001"
    assert alert["tracking_id"] == 1
    assert alert["violation_category"] == "Missing PPE"
    assert alert["violation_type"] == "missing_ppe"
    assert alert["missing_ppe_item"] == "mask"
    assert alert["missing_ppe_label"] == "Face Mask"
    assert alert["ppe_status"] == "missing"
    # 10 fps: violation confirmed on the 3rd processed frame (frame_index 2) -> 0.200s
    assert alert["frame_number"] == 2
    assert alert["timestamp_sec"] == pytest.approx(0.2, abs=0.02)
    assert alert["timestamp_label"].startswith("00:00:00.2")
    assert alert["detection_confidence"] == pytest.approx(0.92)
    assert alert["sop_rule_code"] == "SOP-MASK-ALL"
    assert alert["sop_rule_violated"].startswith("SOP-MASK-ALL:")
    assert alert["severity"] == "high"
    assert alert["review_status"] == "pending"
    assert alert["episode"] == 1
    assert alert["videochat_status"] == "unavailable"
    assert alert["videochat"]["status"] == "unavailable"
    assert alert["videochat"]["verdict"] == "unavailable"
    assert "disabled" in alert["videochat"]["error"].lower()
    assert alert["evidence"]["tracking"]["employee_tracking_id"] == "TRK-0001"

    job_dir = pipeline.settings.job_dir(job_id)
    assert alert["screenshot_url"] == "/media/jobs/job000000001/alerts/INC-00001.jpg"
    shot = job_dir / "alerts" / "INC-00001.jpg"
    assert shot.exists() and cv2.imread(str(shot)) is not None
    img = cv2.imread(str(shot))
    assert img.shape[:2] == (480, 640)
    assert img.mean() > 5  # rendered frame, not blank
    # Evidence clip extracted around the incident for supplementary analysis.
    assert alert["clip_url"] == "/media/jobs/job000000001/alerts/INC-00001_clip.mp4"
    assert (job_dir / "alerts" / "INC-00001_clip.mp4").exists()

    job = state["job"]
    totals = job["stats"]["totals"]
    assert totals["total_employees"] == 1
    assert totals["compliant_employees"] == 0
    assert totals["employees_with_violations"] == 1
    assert totals["inconclusive_employees"] == 0
    assert totals["mask_violations"] == 1
    assert totals["glove_violations"] == 0
    assert totals["alert_count"] == 1
    assert totals["videochat_counts"] == {"pending": 0, "available": 0, "unavailable": 1, "error": 0, "mock": 0}
    assert totals["pending_review_count"] == 1

    track = state["tracks"][0]
    assert track["compliance_status"] == "violation"
    assert track["ppe_status"] == {"mask": "missing", "gloves": "detected"}
    assert track["violation_count"] == 1
    assert track["ppe_results"]["mask"]["status"] == "missing"
    assert track["ppe_results"]["mask"]["confidence"] == pytest.approx(0.92)
    assert track["ppe_results"]["mask"]["status_counts"] == {"missing": 14}
    assert track["ppe_results"]["gloves"]["status_counts"] == {"detected": 14}
    assert track["ppe_results"]["mask"]["rule_code"] == "SOP-MASK-ALL"

    html = (job_dir / "report.html").read_text(encoding="utf-8")
    assert "INC-00001" in html and "TRK-0001" in html and "Missing PPE" in html


def test_pipeline_missing_gloves(tmp_path, sample_video):
    spec = PersonSpec()
    ppe = ppe_for(spec, mask="detected", gloves=None, helmet=None, goggles=None)
    _, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY)
    assert [a["missing_ppe_item"] for a in state["alerts"]] == ["gloves"]
    alert = state["alerts"][0]
    assert alert["missing_ppe_label"] == "Safety Gloves"
    assert alert["violation_category"] == "Missing PPE"
    track = state["tracks"][0]
    assert track["ppe_status"] == {"mask": "detected", "gloves": "missing"}
    totals = state["job"]["stats"]["totals"]
    assert totals["mask_violations"] == 0 and totals["glove_violations"] == 1
    assert totals["compliant_employees"] == 0 and totals["employees_with_violations"] == 1


# ---------------------------------------------------------------- multiple PPE
def test_pipeline_missing_multiple_ppe_creates_separate_incidents(tmp_path, sample_video):
    spec = PersonSpec()
    _, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=[], rules=ALL_RULES)
    alerts = state["alerts"]
    assert [a["missing_ppe_item"] for a in alerts] == ["mask", "gloves", "helmet", "goggles"]
    assert [a["incident_id"] for a in alerts] == ["INC-00001", "INC-00002", "INC-00003", "INC-00004"]
    assert len({a["tracking_id"] for a in alerts}) == 1
    assert all(a["frame_number"] == 2 for a in alerts)
    totals = state["job"]["stats"]["totals"]
    assert totals["alert_count"] == 4
    assert totals["employees_with_violations"] == 1
    assert totals["mask_violations"] == 1 and totals["glove_violations"] == 1
    assert totals["helmet_violations"] == 1 and totals["goggles_violations"] == 1
    track = state["tracks"][0]
    assert track["compliance_status"] == "violation"
    assert track["violation_count"] == 4
    assert track["ppe_status"] == {item: "missing" for item in ("mask", "gloves", "helmet", "goggles")}


def test_pipeline_incorrectly_worn_mask_is_categorized_correctly(tmp_path, sample_video):
    spec = PersonSpec()
    ppe = ppe_for(spec, mask="wrong", gloves="detected", helmet=None, goggles=None)
    _, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY)
    assert len(state["alerts"]) == 1
    alert = state["alerts"][0]
    assert alert["ppe_status"] == "incorrectly_worn"
    assert alert["violation_type"] == "incorrectly_worn_ppe"
    assert alert["violation_category"] == "Incorrectly Worn PPE"
    assert alert["missing_ppe_item"] == "mask"
    track = state["tracks"][0]
    assert track["ppe_status"]["mask"] == "incorrectly_worn"
    assert track["compliance_status"] == "violation"


def test_pipeline_continuous_violation_over_many_frames_is_one_deduplicated_alert(tmp_path, make_video):
    video = make_video("long.mp4", count=30, fps=10.0, width=640, height=480)
    spec = PersonSpec()
    ppe = ppe_for(spec, mask=None, gloves="detected", helmet=None, goggles=None)
    _, _, state = _run(tmp_path, video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY)
    assert len(state["alerts"]) == 1
    alert = state["alerts"][0]
    # incident end time must span the continuous violation (up to the last processed frame ~2.9s)
    assert alert["incident_end_sec"] >= 2.7
    assert state["tracks"][0]["violation_count"] == 1


# ------------------------------------------------ partial / occluded / quality gates
def test_pipeline_partially_visible_employee_produces_no_false_alert(tmp_path, sample_video):
    # Head/face clipped at the top frame boundary; only gloves visible and detected.
    spec = PersonSpec(x=220, y=-30, w=120, h=360)
    ppe = ppe_for(spec, mask=None, gloves="detected", helmet=None, goggles=None)
    # ppe_for uses spec geometry with negative y, so glove box lands on the visible wrist region.
    _, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=ALL_RULES)
    assert state["alerts"] == []
    track = state["tracks"][0]
    assert track["compliance_status"] == "inconclusive"
    assert track["ppe_status"]["gloves"] == "detected"
    for item in ("mask", "helmet", "goggles"):
        assert track["ppe_status"][item] == "unable_to_determine"
    assert "missing" not in track["ppe_status"].values()
    totals = state["job"]["stats"]["totals"]
    assert totals["total_employees"] == 1 and totals["compliant_employees"] == 0
    assert totals["inconclusive_employees"] == 1 and totals["employees_with_violations"] == 0
    assert totals["alert_count"] == 0


def test_pipeline_occluded_employee_produces_no_false_alert(tmp_path, sample_video):
    spec = PersonSpec(keypoints=False)  # pose model could not see head/hands
    _, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=[], rules=ALL_RULES)
    assert state["alerts"] == []
    track = state["tracks"][0]
    assert track["compliance_status"] == "inconclusive"
    assert track["ppe_status"] == {item: "unable_to_determine" for item in ("mask", "gloves", "helmet", "goggles")}
    assert state["job"]["stats"]["totals"]["inconclusive_employees"] == 1
    assert state["job"]["stats"]["totals"]["employees_with_violations"] == 0


# ----------------------------------------------------------- multiple employees
def test_pipeline_multiple_employees_get_separate_tracks_and_alerts(tmp_path, sample_video):
    compliant = PersonSpec(x=40, y=70, w=120, h=360)
    violator = PersonSpec(x=420, y=90, w=120, h=360)
    ppe = ppe_for(compliant, mask="detected", gloves="detected") + ppe_for(violator, mask=None, gloves="detected")
    _, _, state = _run(tmp_path, sample_video, specs=[compliant, violator], ppe=ppe, rules=MASK_GLOVES_ONLY)
    tracks = {t["employee_tracking_id"]: t for t in state["tracks"]}
    assert set(tracks) == {"TRK-0001", "TRK-0002"}
    assert tracks["TRK-0001"]["compliance_status"] == "compliant"
    assert tracks["TRK-0001"]["ppe_status"] == {"mask": "detected", "gloves": "detected"}
    assert tracks["TRK-0002"]["compliance_status"] == "violation"
    assert tracks["TRK-0002"]["ppe_status"] == {"mask": "missing", "gloves": "detected"}

    assert len(state["alerts"]) == 1
    alert = state["alerts"][0]
    assert alert["tracking_id"] == 2 and alert["employee_tracking_id"] == "TRK-0002"
    assert alert["missing_ppe_item"] == "mask"

    totals = state["job"]["stats"]["totals"]
    assert totals["total_employees"] == 2
    assert totals["compliant_employees"] == 1
    assert totals["employees_with_violations"] == 1
    assert totals["inconclusive_employees"] == 0
    assert totals["mask_violations"] == 1


# ------------------------------------------------- low resolution / lighting
def test_pipeline_low_resolution_video_produces_no_false_alert(tmp_path, make_video):
    video = make_video("lowres.mp4", count=14, fps=10.0, width=320, height=240)
    # Person geometry proportionally scaled to the smaller frame so only the quality gate applies.
    spec = PersonSpec(x=110, y=35, w=100, h=180)
    _, _, state = _run(tmp_path, video, specs=[spec], ppe=[], rules=MASK_GLOVES_ONLY)
    assert state["alerts"] == []
    track = state["tracks"][0]
    assert track["compliance_status"] == "inconclusive"
    assert track["ppe_status"] == {"mask": "unable_to_determine", "gloves": "unable_to_determine"}
    assert track["ppe_results"]["mask"]["status_counts"].get("unable_to_determine") == 14


@pytest.mark.parametrize(
    "label,mean,contrast",
    [("dark", 8, 2), ("bright", 250, 2)],
)
def test_pipeline_extreme_lighting_produces_no_false_alert(tmp_path, make_video, label, mean, contrast):
    video = make_video(f"{label}.mp4", count=14, fps=10.0, width=640, height=480, mean=mean, contrast=contrast)
    spec = PersonSpec()
    _, _, state = _run(tmp_path, video, specs=[spec], ppe=[], rules=MASK_GLOVES_ONLY)
    assert state["alerts"] == []
    track = state["tracks"][0]
    assert track["compliance_status"] == "inconclusive"
    assert track["ppe_status"] == {"mask": "unable_to_determine", "gloves": "unable_to_determine"}


def test_pipeline_dim_but_usable_lighting_still_detects_missing_ppe(tmp_path, make_video):
    video = make_video("dim.mp4", count=14, fps=10.0, width=640, height=480, mean=55, contrast=50)
    spec = PersonSpec()
    _, _, state = _run(tmp_path, video, specs=[spec], ppe=[], rules=MASK_GLOVES_ONLY)
    assert sorted(a["missing_ppe_item"] for a in state["alerts"]) == ["gloves", "mask"]


# ------------------------------------------------------- zone-scoped SOP rules
def test_pipeline_zone_rules_apply_only_inside_designated_zone(tmp_path, sample_video):
    # Zone covers the left half of the frame (normalized x1=0..x2=0.5).
    zones = [("Work Area", 0.0, 0.0, 0.5, 1.0)]
    rules = [
        ("SOP-MASK-ALL", "mask", None),
        ("SOP-HELMET-ZONE", "helmet", "Work Area"),
        ("SOP-GOGGLES-ZONE", "goggles", "Work Area"),
    ]
    inside = PersonSpec(x=100, y=80, w=120, h=360)   # anchor x = 160/640 = 0.25 -> inside
    outside = PersonSpec(x=420, y=80, w=120, h=360)  # anchor x = 480/640 = 0.75 -> outside
    ppe = ppe_for(inside, mask="detected", gloves=None, helmet=None, goggles=None) + ppe_for(
        outside, mask="detected", gloves=None, helmet=None, goggles=None
    )
    _, _, state = _run(tmp_path, sample_video, specs=[inside, outside], ppe=ppe, rules=rules, zones=zones)

    tracks = {t["employee_tracking_id"]: t for t in state["tracks"]}
    assert tracks["TRK-0001"]["compliance_status"] == "violation"
    assert tracks["TRK-0001"]["zones_seen"] == ["Work Area"]
    assert tracks["TRK-0001"]["ppe_status"] == {"mask": "detected", "helmet": "missing", "goggles": "missing"}
    assert tracks["TRK-0002"]["compliance_status"] == "compliant"
    assert tracks["TRK-0002"]["zones_seen"] == []
    assert tracks["TRK-0002"]["ppe_status"] == {"mask": "detected"}

    assert sorted((a["tracking_id"], a["missing_ppe_item"]) for a in state["alerts"]) == [
        (1, "goggles"), (1, "helmet"),
    ]
    first = state["alerts"][0]
    assert first["sop_rule_code"] == "SOP-HELMET-ZONE"
    assert first["zone_name"] == "Work Area"
    assert first["employee_tracking_id"] == "TRK-0001"
    totals = state["job"]["stats"]["totals"]
    assert totals["total_employees"] == 2
    assert totals["compliant_employees"] == 1
    assert totals["employees_with_violations"] == 1
    assert totals["helmet_violations"] == 1 and totals["goggles_violations"] == 1


# --------------------------------------------------- VideoChat3 supplementary states
def test_pipeline_videochat_contradiction_never_overrides_detector_alert(tmp_path, sample_video):
    def runner(clip_path, prompt, max_new_tokens):
        return "Verdict: CONTRADICTS\nObservation: The employee appears to wear a mask in this clip."

    analyzer = VideoChat3Analyzer(backend="local", local_runner=runner)
    spec = PersonSpec()
    ppe = ppe_for(spec, mask=None, gloves="detected")
    _, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY, analyzer=analyzer)
    assert len(state["alerts"]) == 1
    alert = state["alerts"][0]
    # Detector/SOP decision stays authoritative.
    assert alert["missing_ppe_item"] == "mask"
    assert alert["ppe_status"] == "missing"
    assert alert["violation_category"] == "Missing PPE"
    assert alert["review_status"] == "pending"
    # VideoChat output is stored as supplementary context only.
    assert alert["videochat_status"] == "available"
    assert alert["videochat"]["verdict"] == "contradicts"
    assert alert["videochat"]["supports_incident"] is False
    assert alert["videochat"]["backend"] == "local"
    assert "appears to wear a mask" in alert["videochat"]["analysis"]
    assert alert["videochat"]["analyzed_at"] is not None
    stats = state["job"]["stats"]
    assert stats["totals"]["videochat_counts"]["available"] == 1
    assert stats["models"]["videochat"]["real_inference"] is True
    assert stats["models"]["videochat"]["mock"] is False


def test_pipeline_videochat_gpu_failure_is_recorded_as_error_alert_preserved(tmp_path, sample_video):
    def runner(clip_path, prompt, max_new_tokens):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    analyzer = VideoChat3Analyzer(backend="local", local_runner=runner)
    spec = PersonSpec()
    ppe = ppe_for(spec, mask=None, gloves="detected")
    _, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY, analyzer=analyzer)
    assert len(state["alerts"]) == 1
    alert = state["alerts"][0]
    assert alert["videochat_status"] == "error"
    assert alert["videochat"]["status"] == "error"
    assert alert["videochat"]["verdict"] == "unclear"
    assert "CUDA out of memory" in alert["videochat"]["error"]
    # The confirmed incident, its evidence and detector fields are untouched.
    assert alert["incident_id"] == "INC-00001"
    assert alert["missing_ppe_item"] == "mask"
    assert alert["detection_confidence"] == pytest.approx(0.92)
    assert alert["screenshot_url"].endswith("alerts/INC-00001.jpg")
    stats = state["job"]["stats"]["totals"]
    assert stats["videochat_counts"]["error"] == 1
    assert stats["alert_count"] == 1


def test_pipeline_videochat_mock_is_clearly_labelled_mock(tmp_path, sample_video):
    analyzer = VideoChat3Analyzer(backend="mock")
    spec = PersonSpec()
    ppe = ppe_for(spec, mask=None, gloves="detected")
    pipeline, _, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY, analyzer=analyzer)
    alert = state["alerts"][0]
    assert alert["videochat_status"] == "mock"
    assert alert["videochat"]["verdict"] == "mock"
    assert alert["videochat"]["supports_incident"] is None
    assert alert["videochat"]["analysis"] == MOCK_ANALYSIS_TEXT
    assert "NOT output from VideoChat3-4B" in alert["videochat"]["analysis"]
    stats = state["job"]["stats"]
    assert stats["totals"]["videochat_counts"]["mock"] == 1
    assert stats["models"]["videochat"]["mock"] is True
    assert stats["models"]["videochat"]["real_inference"] is False
    # Mock never upgrades the alert into a "supported" finding.
    assert alert["videochat"]["verdict"] != "supports"


def test_pipeline_videochat_unavailable_keeps_alert_with_pending_review(tmp_path, sample_video):
    spec = PersonSpec()
    ppe = ppe_for(spec, mask=None, gloves="detected")
    _, _, state = _run(
        tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY,
        analyzer=VideoChat3Analyzer(backend="http", endpoint=None),
    )
    alert = state["alerts"][0]
    assert alert["videochat_status"] == "unavailable"
    assert "endpoint is not configured" in alert["videochat"]["error"]
    assert alert["review_status"] == "pending"
    assert state["job"]["stats"]["totals"]["videochat_counts"]["unavailable"] == 1


# --------------------------------------------------------- honest failure paths
def test_pipeline_missing_employee_weights_fails_job_without_fake_results(tmp_path, sample_video):
    settings = make_settings(tmp_path, employee_model=str(tmp_path / "missing-pose.pt"))
    pipeline = VideoPipeline(settings, videochat_analyzer=VideoChat3Analyzer(backend="disabled"))
    configure_sop(pipeline.db, MASK_GLOVES_ONLY)
    job_id = _enqueue(pipeline, sample_video)
    ok = pipeline.process_job(job_id)
    assert ok is False
    state = _state(pipeline, job_id)
    assert state["job"]["status"] == "failed"
    assert state["job"]["progress"] < 1.0
    assert "weights not found" in state["job"]["error"]
    assert "missing-pose.pt" in state["job"]["error"]
    assert state["job"]["processed_path"] is None
    assert state["alerts"] == []
    assert state["tracks"] == []
    assert not settings.job_dir(job_id).joinpath("processed.mp4").exists()


def test_pipeline_missing_ppe_weights_fails_job_honestly(tmp_path, sample_video):
    settings = make_settings(tmp_path, ppe_model=str(tmp_path / "missing-ppe.pt"))
    pipeline = VideoPipeline(settings, videochat_analyzer=VideoChat3Analyzer(backend="disabled"))
    configure_sop(pipeline.db, MASK_GLOVES_ONLY)
    job_id = _enqueue(pipeline, sample_video)
    assert pipeline.process_job(job_id) is False
    state = _state(pipeline, job_id)
    assert state["job"]["status"] == "failed"
    assert "PPE detector weights not found" in state["job"]["error"]
    assert state["alerts"] == []
    assert state["job"]["stats"] is None


def test_pipeline_undecodable_source_fails_job(tmp_path):
    settings = make_settings(tmp_path)
    pipeline = VideoPipeline(settings)
    configure_sop(pipeline.db, MASK_GLOVES_ONLY)
    job_id = "bad000000001"
    job_dir = settings.job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "source.mp4").write_bytes(b"this is not a video")
    with pipeline.db.session() as session:
        session.add(Job(id=job_id, status="queued", stage="Queued", total_frames=0))
        session.add(
            UploadedVideo(id=job_id, original_filename="bad.mp4", extension=".mp4", size_bytes=18, source_path="source.mp4")
        )
        session.commit()
    assert pipeline.process_job(job_id) is False
    state = _state(pipeline, job_id)
    assert state["job"]["status"] == "failed"
    assert "could not open video" in state["job"]["error"].lower() or "No decodable" in state["job"]["error"]
    assert state["alerts"] == []


def test_pipeline_unknown_job_returns_false(tmp_path):
    settings = make_settings(tmp_path)
    pipeline = VideoPipeline(settings)
    assert pipeline.process_job("does-not-exist") is False


def test_pipeline_completed_job_is_not_reprocessed(tmp_path, sample_video):
    spec = PersonSpec()
    ppe = ppe_for(spec, mask=None, gloves="detected")
    pipeline, job_id, state = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY)
    assert len(state["alerts"]) == 1
    assert pipeline.process_job(job_id) is True
    assert len(_state(pipeline, job_id)["alerts"]) == 1


def test_pipeline_visualization_marks_annotated_frames(tmp_path, sample_video):
    """The analyzed video should differ from the source (boxes/HUD drawn)."""
    spec = PersonSpec()
    ppe = ppe_for(spec, mask="detected", gloves="detected")
    pipeline, job_id, _ = _run(tmp_path, sample_video, specs=[spec], ppe=ppe, rules=MASK_GLOVES_ONLY)
    job_dir = pipeline.settings.job_dir(job_id)
    source_frame = VideoProcessor.read_frame_at(job_dir / "source.mp4", 0.5)
    annotated_frame = VideoProcessor.read_frame_at(job_dir / "processed.mp4", 0.5)
    assert source_frame is not None and annotated_frame is not None
    assert source_frame.shape == annotated_frame.shape
    diff = cv2.absdiff(source_frame, annotated_frame).mean()
    assert diff > 1.0  # visible overlay drawn on processed frames
