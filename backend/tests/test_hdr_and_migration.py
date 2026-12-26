"""HDR tone mapping, frame sampling and upgrades of existing databases."""

from __future__ import annotations

import sqlite3

import numpy as np

from database import Database
from services.hdr_video import TRC_HLG, is_hdr, sample_frames, tone_map, write_lut
from tests.conftest import make_frames, write_video


def test_tone_map_keeps_detail_in_bright_whites():
    grey = np.repeat(np.linspace(0, 1, 50)[:, None], 3, axis=1)
    out = tone_map(grey, TRC_HLG)
    assert np.all(np.diff(out[:, 0]) > 0)  # monotonic: distinct whites stay distinct
    assert np.allclose(out[:, 0], out[:, 2], atol=0.02)  # neutral stays neutral
    assert out[0].max() < 0.02 and out[-1].min() > 0.95


def test_lut_file_has_red_changing_fastest(tmp_path):
    lines = write_lut(tmp_path / "x.cube", TRC_HLG, size=3).read_text().splitlines()
    assert lines[0] == "LUT_3D_SIZE 3" and len(lines) == 28
    red = [float(v) for v in lines[2].split()]
    assert red[0] > red[2]


def test_sample_frames_timestamps(tmp_path):
    video = write_video(tmp_path / "v.mp4", make_frames(40), fps=10.0)
    assert not is_hdr(video)
    times = [f.timestamp_sec for f in sample_frames(video, fps=2.0)]
    assert np.allclose(times, np.arange(0, 4, 0.5), atol=0.11)


def test_old_database_gets_missing_columns_and_keeps_rows(tmp_path):
    path = tmp_path / "old.db"
    Database(path).create_all()
    with sqlite3.connect(path) as raw:
        raw.execute("DROP INDEX ix_compliance_results_track_id")
        raw.execute("DROP TABLE compliance_results")
        raw.execute("CREATE TABLE compliance_results (id INTEGER PRIMARY KEY, job_id VARCHAR(32), tracking_id INTEGER, status VARCHAR(20))")
        raw.execute("INSERT INTO compliance_results VALUES (1, 'job', 7, 'violation')")
        for name in ("required_items", "item_statuses", "violations", "zones_seen", "rationale"):
            raw.execute(f"ALTER TABLE compliance_results ADD COLUMN {name}")
        for name in ("evaluated_frames", "compliant_frames", "violation_frames", "inconclusive_frames"):
            raw.execute(f"ALTER TABLE compliance_results ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
        for name in ("created_at", "updated_at"):
            raw.execute(f"ALTER TABLE compliance_results ADD COLUMN {name} DATETIME")
    raw.close()
    Database(path).create_all()
    check = sqlite3.connect(path)
    assert "track_id" in {row[1] for row in check.execute("PRAGMA table_info(compliance_results)")}
    assert check.execute("SELECT tracking_id, status, track_id FROM compliance_results").fetchall() == [(7, "violation", None)]
    check.close()
