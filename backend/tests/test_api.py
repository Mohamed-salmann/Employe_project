"""API-level integration tests for the PPE compliance application.

These tests exercise the real FastAPI routes, SQLite persistence, job worker,
SOP seeding/CRUD, dashboard scoping, media URLs, review workflow and deletion.
Detectors are injected fakes so the test is deterministic; real model inference
has a separate smoke test.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from database import Database
from main import create_app
from pipeline import VideoPipeline
from services.alert_manager import AlertManager
from services.videochat3_analyzer import VideoChat3Analyzer
from tests.conftest import (
    FakeEmployeeDetector,
    FakePPEDetector,
    PersonSpec,
    configure_sop,
    fake_tracker_factory,
    make_settings,
    ppe_for,
)


RULES = [
    ("SOP-MASK-ALL", "mask", None),
    ("SOP-GLOVES-ALL", "gloves", None),
]


def _make_pipeline(settings, db, *, rules: list[tuple[str, str, str | None]] | None = RULES) -> VideoPipeline:
    if rules is not None:
        configure_sop(db, rules)
    person = PersonSpec(x=220.0, y=70.0, w=120.0, h=360.0)
    employee_detector = FakeEmployeeDetector([person])
    ppe_detector = FakePPEDetector(ppe_for(person, mask="detected", gloves=None))
    return VideoPipeline(
        settings,
        db=db,
        alert_manager=AlertManager(db.SessionLocal, jobs_dir=settings.jobs_dir),
        employee_detector=employee_detector,
        ppe_detector=ppe_detector,
        tracker_factory=fake_tracker_factory(),
        videochat_analyzer=VideoChat3Analyzer(backend="disabled"),
    )


def _make_client(tmp_path: Path, *, rules: list[tuple[str, str, str | None]] | None = RULES):
    settings = make_settings(tmp_path)
    db = Database(settings.sqlalchemy_url)
    db.create_all()
    if rules is not None:
        configure_sop(db, rules)
    pipeline = _make_pipeline(settings, db, rules=None)
    app = create_app(settings, pipeline=pipeline, start_worker=True)
    return TestClient(app), settings


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 40.0) -> dict:
    deadline = time.time() + timeout
    last: dict | None = None
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        last = response.json()
        if last["status"] in {"completed", "failed"}:
            return last
        time.sleep(0.15)
    pytest.fail(f"Job {job_id} did not finish; last state: {last}")


def _upload(client: TestClient, video_path: Path, filename: str = "workers.mp4") -> dict:
    response = client.post(
        "/api/videos/upload",
        files={"file": (filename, video_path.read_bytes(), "video/mp4")},
    )
    assert response.status_code == 202, response.text
    return response.json()


def test_upload_review_report_delete_and_tracks(tmp_path: Path, make_video) -> None:
    client, _ = _make_client(tmp_path)
    video = make_video("workers.mp4", count=14, fps=10.0, width=640, height=480)

    with client:
        meta = client.get("/api/meta")
        assert meta.status_code == 200
        body = meta.json()
        assert body["videochat"]["backend"] == "disabled"
        assert body["models"]["employee"]["available"] is True
        assert body["models"]["ppe"]["available"] is True

        job = _upload(client, video)
        job_id = job["id"]
        finished = _wait_for_job(client, job_id)
        assert finished["status"] == "completed", finished.get("error")
        assert finished["totals"]["total_employees"] == 1
        assert finished["totals"]["employees_with_violations"] == 1
        assert finished["totals"]["alert_count"] == 1
        assert finished["totals"]["glove_violations"] == 1
        assert finished["totals"]["mask_violations"] == 0

        dashboard = client.get("/api/dashboard", params={"job_id": job_id}).json()
        assert dashboard["scope"] == job_id
        assert dashboard["tracks_job_id"] == job_id
        assert len(dashboard["tracks"]) == 1
        track = dashboard["tracks"][0]
        assert track["compliance_status"] == "violation"
        assert "gloves" in track["required_ppe"]
        assert "mask" in track["required_ppe"]
        gloves = next(row for row in track["ppe_results"] if row["ppe_item"] == "gloves")
        assert gloves["status"] == "missing"
        assert gloves["rule_violated"]
        assert len(dashboard["alerts"]) == 1
        alert = dashboard["alerts"][0]
        assert alert["missing_ppe_item"] == "gloves"
        assert alert["ppe_status"] == "missing"
        assert alert["review_status"] == "pending"
        assert alert["screenshot_url"]
        assert alert["clip_url"]
        assert alert["screenshot_url"].startswith("/media/jobs/")
        assert alert["clip_url"].startswith("/media/jobs/")
        assert dashboard["processed_video"] is not None
        assert dashboard["processed_video"]["url"].startswith("/media/jobs/")

        report = client.get(f"/api/jobs/{job_id}/report")
        assert report.status_code == 200
        assert "text/html" in report.headers["content-type"]
        assert "PPE" in report.text

        reviewed = client.patch(
            f"/api/alerts/{alert['id']}/review",
            json={"review_status": "confirmed", "review_notes": "Verified on site"},
        )
        assert reviewed.status_code == 200
        assert reviewed.json()["review_status"] == "confirmed"
        assert reviewed.json()["review_notes"] == "Verified on site"

        reanalyzed = client.post(f"/api/alerts/{alert['id']}/reanalyze")
        assert reanalyzed.status_code == 200
        assert reanalyzed.json()["videochat"]["status"] == "unavailable"

        deleted = client.delete(f"/api/jobs/{job_id}")
        assert deleted.status_code == 200
        assert client.get(f"/api/jobs/{job_id}").status_code == 404
        assert not (Path(tmp_path) / "data" / "jobs" / job_id).exists()


def test_sop_crud_zones_and_upload_validation(tmp_path: Path, make_video) -> None:
    client, _ = _make_client(tmp_path, rules=None)
    video = make_video("validation.mp4", count=8, fps=10.0, width=640, height=480)

    with client:
        rules = client.get("/api/sop/rules").json()["rules"]
        assert len(rules) >= 4
        rule = rules[0]
        updated = client.put(
            f"/api/sop/rules/{rule['id']}",
            json={"enabled": False, "severity": "medium"},
        )
        assert updated.status_code == 200
        assert updated.json()["enabled"] is False
        assert updated.json()["severity"] == "medium"

        created_rule = client.post(
            "/api/sop/rules",
            json={
                "code": "HELMET-ZONE",
                "name": "Helmet in workshop",
                "description": "Helmet required inside the marked area",
                "ppe_item": "helmet",
                "zone_id": None,
                "enabled": True,
                "severity": "high",
            },
        )
        assert created_rule.status_code == 201, created_rule.text
        rule_id = created_rule.json()["id"]

        invalid_rule = client.post(
            "/api/sop/rules",
            json={
                "code": "BAD",
                "name": "Bad rule",
                "ppe_item": "boot",
                "enabled": True,
                "severity": "high",
            },
        )
        assert invalid_rule.status_code == 422

        zone = client.post(
            "/api/sop/zones",
            json={"name": "Workshop", "description": "Marked area", "x1": 0.1, "y1": 0.1, "x2": 0.9, "y2": 0.9},
        )
        assert zone.status_code == 201, zone.text
        zone_id = zone.json()["id"]

        invalid_zone = client.post(
            "/api/sop/zones",
            json={"name": "Bad", "x1": 0.8, "y1": 0.1, "x2": 0.1, "y2": 0.9},
        )
        assert invalid_zone.status_code == 400

        bad_zone_rule = client.post(
            "/api/sop/rules",
            json={
                "code": "HELMET-ZONE-2",
                "name": "Helmet in workshop",
                "ppe_item": "helmet",
                "zone_id": zone_id,
                "enabled": True,
                "severity": "high",
            },
        )
        assert bad_zone_rule.status_code == 201

        cannot_delete_zone = client.delete(f"/api/sop/zones/{zone_id}")
        assert cannot_delete_zone.status_code == 409
        assert "rule" in cannot_delete_zone.json()["detail"].lower()

        assert client.delete(f"/api/sop/rules/{rule_id}").status_code == 200
        assert client.delete(f"/api/sop/rules/{bad_zone_rule.json()['id']}").status_code == 200
        assert client.delete(f"/api/sop/zones/{zone_id}").status_code == 200
        assert client.get("/api/sop/rules").json()["count"] == len(rules)

        unsupported = client.post(
            "/api/videos/upload",
            files={"file": ("notes.txt", b"not a video", "text/plain")},
        )
        assert unsupported.status_code == 400
        assert "Unsupported video type" in unsupported.json()["detail"]

        empty = client.post(
            "/api/videos/upload",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert empty.status_code == 400

        missing = client.get("/api/jobs/does-not-exist")
        assert missing.status_code == 404
        assert client.get("/api/dashboard", params={"job_id": "does-not-exist"}).status_code == 404

        # The synthetic validation video should still process successfully with the
        # default SOP rules (the fake detector supplies mask + gloves only).
        job = _upload(client, video)
        finished = _wait_for_job(client, job["id"])
        assert finished["status"] == "completed", finished.get("error")