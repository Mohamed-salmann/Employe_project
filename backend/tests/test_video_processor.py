"""Video helper tests: probe, frame iteration, preview transcode, clips, annotated writer."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from services.video_processor import (
    AnnotatedVideoWriter,
    VideoProcessingError,
    VideoProcessor,
    ffmpeg_binary,
    validate_video_extension,
)
from tests.conftest import make_frames, write_video


def test_validate_video_extension():
    assert validate_video_extension("clip.MP4") == ".mp4"
    assert validate_video_extension("clip.avi") == ".avi"
    assert validate_video_extension("clip.mov") == ".mov"
    with pytest.raises(VideoProcessingError):
        validate_video_extension("clip.mkv")
    with pytest.raises(VideoProcessingError):
        validate_video_extension("clip")


def test_probe_reports_metadata(sample_video):
    meta = VideoProcessor.probe(sample_video)
    assert meta.filename == sample_video.name
    assert (meta.width, meta.height) == (640, 480)
    assert meta.fps == pytest.approx(10.0, abs=0.1)
    assert meta.frame_count == 14
    assert meta.duration_sec == pytest.approx(1.4, abs=0.1)
    payload = meta.to_dict()
    assert payload["width"] == 640 and payload["frame_count"] == 14


def test_probe_missing_and_invalid_files(tmp_path):
    with pytest.raises(VideoProcessingError, match="not found"):
        VideoProcessor.probe(tmp_path / "missing.mp4")
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a real video")
    with pytest.raises(VideoProcessingError):
        VideoProcessor.probe(junk)


def test_probe_and_iterate_avi(sample_video, make_video):
    avi = make_video("clip.avi", count=10, fps=10.0, width=640, height=480)
    meta = VideoProcessor.probe(avi)
    assert (meta.width, meta.height) == (640, 480)
    assert meta.frame_count == 10
    packets = list(VideoProcessor.iter_frames(avi, stride=2))
    assert [p.frame_index for p in packets] == [0, 2, 4, 6, 8]
    assert packets[1].timestamp_sec == pytest.approx(0.2, abs=0.03)
    assert packets[0].frame.shape == (480, 640, 3)


def test_iter_frames_raises_for_unopenable_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk")
    with pytest.raises(VideoProcessingError):
        list(VideoProcessor.iter_frames(bad))


def test_extract_frames_and_read_frame_at(sample_video, tmp_path):
    extracted = VideoProcessor.extract_frames(sample_video, tmp_path / "frames", stride=3, max_frames=3)
    assert [e.frame_index for e in extracted] == [0, 3, 6]
    assert all(e.path.exists() and e.path.stat().st_size > 0 for e in extracted)
    frame = VideoProcessor.read_frame_at(sample_video, 0.5)
    assert frame is not None and frame.shape == (480, 640, 3)


def test_save_frame(sample_video, tmp_path):
    frame = VideoProcessor.read_frame_at(sample_video, 0.0)
    out = VideoProcessor.save_frame(frame, tmp_path / "shots" / "x.jpg")
    assert out.exists() and cv2.imread(str(out)) is not None


def test_prepare_original_preview_transcodes_non_h264_mp4(sample_video, tmp_path):
    out = VideoProcessor.prepare_original_preview(sample_video, tmp_path / "preview.mp4", ".mp4")
    assert out is not None and out.exists()
    assert out != sample_video
    meta = VideoProcessor.probe(out)
    assert (meta.width, meta.height) == (640, 480)
    assert meta.frame_count >= 12


def test_prepare_original_preview_accepts_h264_mp4_without_transcode(tmp_path):
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        pytest.skip("ffmpeg unavailable")
    raw = write_video(tmp_path / "raw.mp4", make_frames(8), 10.0)
    h264 = tmp_path / "h264.mp4"
    result = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(h264)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0 or not h264.exists():
        pytest.skip(f"ffmpeg libx264 unavailable: {result.stderr[:200]}")
    out = VideoProcessor.prepare_original_preview(h264, tmp_path / "preview.mp4", ".mp4")
    assert out == h264


def test_prepare_original_preview_transcodes_avi(make_video, tmp_path):
    avi = make_video("clip.avi", count=8, fps=10.0, width=640, height=480)
    out = VideoProcessor.prepare_original_preview(avi, tmp_path / "preview.mp4", ".avi")
    if ffmpeg_binary():
        assert out is not None and out.exists() and out != avi
        assert VideoProcessor.probe(out).width == 640


def test_extract_clip_produces_short_playable_mp4(sample_video, tmp_path):
    clip = VideoProcessor.extract_clip(sample_video, 0.2, 0.8, tmp_path / "clips" / "c.mp4")
    assert clip.exists() and clip.stat().st_size > 0
    meta = VideoProcessor.probe(clip)
    assert 0.3 <= meta.duration_sec <= 1.2
    assert meta.width <= 720 and meta.width % 2 == 0


def test_extract_clip_handles_invalid_range(sample_video, tmp_path):
    clip = VideoProcessor.extract_clip(sample_video, 5.0, 9.0, tmp_path / "late.mp4")
    assert clip.exists()
    meta = VideoProcessor.probe(clip)
    assert meta.duration_sec >= 0.2


def test_annotated_video_writer_writes_browser_friendly_mp4(tmp_path):
    frames = make_frames(10)
    out = tmp_path / "annotated.mp4"
    with AnnotatedVideoWriter(out, 10.0, (640, 480)) as writer:
        for i, frame in enumerate(frames):
            writer.write(frame)
            writer.frames_written = writer.frames_written  # no-op, keeps count real
    assert out.exists() and out.stat().st_size > 0
    meta = VideoProcessor.probe(out)
    assert (meta.width, meta.height) == (640, 480)
    assert meta.frame_count == 10
    assert meta.fps == pytest.approx(10.0, abs=0.2)


def test_annotated_video_writer_resizes_frames_and_rejects_write_after_close(tmp_path):
    writer = AnnotatedVideoWriter(tmp_path / "resized.mp4", 5.0, (320, 240))
    writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    final = writer.close()
    assert final.exists()
    assert VideoProcessor.probe(final).width == 320
    with pytest.raises(VideoProcessingError):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))


def test_annotated_video_writer_abort_leaves_no_output(tmp_path):
    out = tmp_path / "aborted.mp4"
    writer = AnnotatedVideoWriter(out, 5.0, (320, 240))
    writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.abort()
    assert not out.exists()
    assert not writer.raw_path.exists()
    writer.abort()  # idempotent


def test_extract_clip_falls_back_to_opencv_when_ffmpeg_missing(monkeypatch, sample_video, tmp_path):
    monkeypatch.setattr("services.video_processor.ffmpeg_binary", lambda: None)
    clip = VideoProcessor.extract_clip(sample_video, 0.1, 0.7, tmp_path / "fallback.mp4")
    assert clip.exists()
    assert VideoProcessor.probe(clip).frame_count >= 3
