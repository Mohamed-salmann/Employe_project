"""SOP analysis through the real API and worker, with a scripted model stand-in."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from database import Database
from main import create_app
from models import Job, SopAnalysis, UploadedVideo
from pipeline import VideoPipeline
from services.sop_catalog import get_section
from services.videochat3_analyzer import VideoChat3Analyzer
from services.videochat3_openvino import Choice
from tests.conftest import make_settings
from tests.test_api import _wait_for_job


class ScriptedRuntime:
    """Answers like VideoChat3Session; ``script`` lists the statements true in each segment."""

    device = "TEST"

    def __init__(self, script: list[list[str]], error: Exception | None = None) -> None:
        self.script, self.error, self.calls = script, error, 0

    @contextmanager
    def session(self, frames: np.ndarray, timestamps):
        if self.error:
            raise self.error
        assert frames.ndim == 4 and len(frames) == len(timestamps)
        true = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        yield ScriptedSession(true, list(timestamps))


class ScriptedSession:
    def __init__(self, true: list[str], timestamps: list[float]) -> None:
        self.true, self.timestamps = true, timestamps

    def generate(self, question: str, max_new_tokens: int = 96) -> str:
        return f"scripted: {', '.join(self.true) or 'nothing relevant'}"

    def choose(self, questions, batch_tokens: int = 768) -> list[Choice]:
        return [self._answer(text, count) for text, count in questions]

    def _answer(self, text: str, count: int) -> Choice:
        lines = [line[3:] for line in text.splitlines() if line[1:3] == ". "]
        if text.startswith("Which statement"):
            pick = next((i for i, l in enumerate(lines) if l in self.true), next(i for i, l in enumerate(lines) if l.startswith("This is not shown")))
        elif text.startswith("How many"):
            pick = 1
        elif text.startswith("Look carefully"):
            pick = int(any(statement in text for statement in self.true))
        else:
            pick = 0
        rest = 0.04 / (count - 1)
        return Choice([0.96 if i == pick else rest for i in range(count)])


def _client(tmp_path: Path, runtime) -> tuple[TestClient, Database]:
    settings = make_settings(tmp_path)
    settings.videochat_model_dir = tmp_path / "not-installed"
    settings.sop_sample_fps, settings.sop_segment_frames = 2.0, 8
    db = Database(settings.sqlalchemy_url)
    db.create_all()
    pipeline = VideoPipeline(settings, db=db, videochat_analyzer=VideoChat3Analyzer(backend="disabled"), sop_runtime=runtime)
    return TestClient(create_app(settings, pipeline=pipeline, start_worker=True)), db


def _upload(client: TestClient, video: Path, section: str):
    return client.post("/api/videos/upload", files={"file": ("v.mp4", video.read_bytes(), "video/mp4")}, data={"sop_section": section})


def _statement(check_id: str) -> str:
    return next(c.seen for c in get_section("C").checks if c.id == check_id)


def test_violation_alert_evidence_and_manual_verification(tmp_path: Path, make_video) -> None:
    script = [[], [_statement("C4.first_glove")], [_statement("C4.sleeves_on")], [_statement("C4.first_glove")]]
    client, _ = _client(tmp_path, ScriptedRuntime(script))
    video = make_video("sop.mp4", count=160, fps=10.0, width=320, height=240)
    with client:
        assert [s["id"] for s in client.get("/api/sop/sections").json()["sections"]] == ["A", "B", "C"]
        response = _upload(client, video, "C")
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        finished = _wait_for_job(client, job_id)
        assert finished["status"] == "completed", finished.get("error")

        sop = client.get(f"/api/jobs/{job_id}/sop").json()
        assert (sop["video_id"], sop["overall_status"], sop["analysis_status"]) == (job_id, "NON_COMPLIANT", "completed")
        assert len(sop["segments"]) == 4
        by_id = {r["check_id"]: r for r in sop["results"]}
        assert by_id["C4.first_glove"]["status"] == "COMPLIANT"
        assert len(sop["alerts"]) == 1  # once, although seen in several segments
        alert = sop["alerts"][0]
        assert alert["check_id"] == "C4.sleeve_order"
        assert alert["timestamp_sec"] == pytest.approx(4.0, abs=0.3) and alert["timestamp"] == "00:00:04"
        assert client.get(alert["evidence_url"]).headers["content-type"] == "image/jpeg"

        external = next(r for r in sop["results"] if r["verification"] == "external")
        assert external["status"] == "NOT_VERIFIABLE" and external["confidence"] is None
        url = f"/api/jobs/{job_id}/sop/steps/{external['check_id']}/verification"
        after = client.put(url, json={"status": "COMPLIANT", "note": "log checked"}).json()
        row = next(r for r in after["results"] if r["check_id"] == external["check_id"])
        assert (row["status"], row["source"], row["verified_note"]) == ("COMPLIANT", "external", "log checked")
        assert row["model_result"]["status"] == "NOT_VERIFIABLE"
        back = client.put(url, json={"status": None}).json()
        assert next(r for r in back["results"] if r["check_id"] == external["check_id"])["status"] == "NOT_VERIFIABLE"

        review = client.patch(f"/api/jobs/{job_id}/sop/alerts/{alert['id']}/review", json={"review_status": "confirmed"})
        assert review.status_code == 200, review.text
        assert review.json()["alerts"][0]["review_status"] == "confirmed"
        assert client.get("/api/dashboard", params={"job_id": job_id}).json()["sop"]["video_id"] == job_id
        assert client.delete(f"/api/jobs/{job_id}").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/sop").status_code == 404


@pytest.mark.parametrize("runtime,message", [(None, "not installed"), (ScriptedRuntime([], RuntimeError("out of memory")), "out of memory")])
def test_model_problems_fail_the_job_and_invent_no_results(tmp_path: Path, make_video, runtime, message) -> None:
    client, _ = _client(tmp_path, runtime)
    video = make_video("sop.mp4", count=20, fps=10.0, width=320, height=240)
    with client:
        job_id = _upload(client, video, "A").json()["id"]
        finished = _wait_for_job(client, job_id)
        assert finished["status"] == "failed" and message in finished["error"]
        sop = client.get(f"/api/jobs/{job_id}/sop").json()
        assert message in sop["error"] and not sop["alerts"]
        assert not {r["status"] for r in sop["results"]} & {"COMPLIANT", "NON_COMPLIANT"}


def test_unknown_section_is_rejected(tmp_path: Path, make_video) -> None:
    client, _ = _client(tmp_path, ScriptedRuntime([[]]))
    with client:
        assert _upload(client, make_video("sop.mp4", count=10), "Z").status_code in {400, 422}
        assert client.get("/api/jobs").json()["jobs"] == []


def test_queued_job_resumes_after_restart(tmp_path: Path, make_video) -> None:
    runtime = ScriptedRuntime([[]])
    client, db = _client(tmp_path, runtime)
    folder = tmp_path / "data" / "jobs" / "waiting"
    folder.mkdir(parents=True)
    video = make_video("sop.mp4", count=20, fps=10.0, width=320, height=240)
    (folder / "source.mp4").write_bytes(video.read_bytes())
    with db.SessionLocal() as session:
        session.add(Job(id="waiting", status="queued", stage="Queued", total_frames=20))
        session.flush()
        session.add(UploadedVideo(
            id="waiting", original_filename="v.mp4", extension=".mp4", size_bytes=1, source_path="source.mp4",
            width=320, height=240, fps=10.0, frame_count=20, duration_sec=2.0,
        ))
        session.add(SopAnalysis(job_id="waiting", section_id="B"))
        session.commit()
    with client:
        assert _wait_for_job(client, "waiting")["status"] == "completed"
    assert runtime.calls == 1
