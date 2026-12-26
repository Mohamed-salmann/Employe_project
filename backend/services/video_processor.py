"""OpenCV / ffmpeg based video helpers.

Responsibilities:
  * Probe video metadata (MP4, AVI, MOV).
  * Iterate through sampled frames with real timestamps.
  * Create a browser-friendly preview of the uploaded original video.
  * Cut short evidence clips around incidents for VideoChat3-4B analysis.
  * Write the annotated "analyzed video" as a browser friendly H.264 MP4.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from services.hdr_video import TRC_HLG, TRC_PQ, transfer_characteristic, write_lut

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov")


class VideoProcessingError(RuntimeError):
    """Raised when a video cannot be opened, decoded or encoded."""


@dataclass
class VideoMetadata:
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str = ""

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 3),
            "codec": self.codec,
        }


@dataclass
class FramePacket:
    frame_index: int
    timestamp_sec: float
    frame: np.ndarray


@dataclass
class ExtractedFrame:
    frame_index: int
    timestamp_sec: float
    path: Path


def validate_video_extension(filename: str) -> str:
    """Return the lower-case extension, raising if it is not a supported video."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise VideoProcessingError(f"Unsupported video format {suffix or '(none)'!r}. Allowed: {allowed}")
    return suffix


def _fourcc_to_str(value: float) -> str:
    try:
        code = int(value)
    except (TypeError, ValueError):
        return ""
    if code <= 0:
        return ""
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c for c in chars if c.isprintable()).strip()


def ffmpeg_binary() -> str | None:
    """Locate an ffmpeg executable (bundled imageio-ffmpeg first, then PATH)."""
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:  # pragma: no cover - optional dependency
        pass
    return shutil.which("ffmpeg")


class VideoProcessor:
    """Stateless helpers around OpenCV's VideoCapture / VideoWriter."""

    # ------------------------------------------------------------------ probe
    @staticmethod
    def probe(video_path: str | Path) -> VideoMetadata:
        path = Path(video_path)
        if not path.exists():
            raise VideoProcessingError(f"Video file not found: {path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise VideoProcessingError(f"OpenCV could not open video: {path.name}")
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            codec = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
            ok, first = cap.read()
            if not ok or first is None:
                raise VideoProcessingError(f"No decodable video frames found in {path.name}")
            if height <= 0 or width <= 0:
                height, width = first.shape[:2]
            if fps <= 0 or not math.isfinite(fps):
                fps = 25.0
            if frame_count <= 0:
                # Some containers do not report a frame count; count by decoding.
                frame_count = 1
                while cap.grab():
                    frame_count += 1
        finally:
            cap.release()
        if width <= 0 or height <= 0:
            raise VideoProcessingError(f"Invalid video dimensions in {path.name}")
        return VideoMetadata(
            filename=path.name,
            width=width,
            height=height,
            fps=float(fps),
            frame_count=int(frame_count),
            duration_sec=float(frame_count) / float(fps),
            codec=codec or "unknown",
        )

    # ------------------------------------------------------------- frame input
    @staticmethod
    def iter_frames(video_path: str | Path, stride: int = 1) -> Iterator[FramePacket]:
        """Yield frames (BGR) every ``stride`` source frames with true timestamps."""
        stride = max(1, int(stride))
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise VideoProcessingError(f"OpenCV could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        index = 0
        try:
            while True:
                if index % stride == 0:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    yield FramePacket(frame_index=index, timestamp_sec=index / fps, frame=frame)
                else:
                    if not cap.grab():
                        break
                index += 1
        finally:
            cap.release()

    @staticmethod
    def extract_frames(
        video_path: str | Path,
        output_dir: str | Path,
        stride: int = 1,
        max_frames: int | None = None,
        prefix: str = "frame",
    ) -> list[ExtractedFrame]:
        """Extract sampled frames to JPEG files using OpenCV."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        extracted: list[ExtractedFrame] = []
        for packet in VideoProcessor.iter_frames(video_path, stride=stride):
            out_path = out_dir / f"{prefix}_{packet.frame_index:06d}.jpg"
            if not cv2.imwrite(str(out_path), packet.frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise VideoProcessingError(f"Failed to write extracted frame: {out_path}")
            extracted.append(
                ExtractedFrame(
                    frame_index=packet.frame_index,
                    timestamp_sec=packet.timestamp_sec,
                    path=out_path,
                )
            )
            if max_frames is not None and len(extracted) >= max_frames:
                break
        return extracted

    @staticmethod
    def save_frame(frame: np.ndarray, path: str | Path, quality: int = 92) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]):
            raise VideoProcessingError(f"Failed to save image: {out}")
        return out

    @staticmethod
    def read_frame_at(video_path: str | Path, timestamp_sec: float) -> np.ndarray | None:
        """Random access a single frame near a timestamp."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(timestamp_sec)) * 1000.0)
            ok, frame = cap.read()
            return frame if ok else None
        finally:
            cap.release()

    # ------------------------------------------------------ original preview
    @staticmethod
    def prepare_original_preview(
        source_path: str | Path, output_path: str | Path, extension: str | None = None
    ) -> Path | None:
        """Return a browser-playable version of the uploaded original video.

        H.264 MP4 uploads are served directly. AVI/MOV uploads and MP4 files with
        non-browser codecs are transcoded to H.264 MP4 with ffmpeg. When ffmpeg
        is unavailable only H.264 MP4 sources can be previewed.
        """
        src = Path(source_path)
        out = Path(output_path)
        meta = VideoProcessor.probe(src)
        ext = (extension or src.suffix).lower()
        codec = (meta.codec or "").strip().lower()
        trc = transfer_characteristic(src)
        hdr = trc in {TRC_PQ, TRC_HLG}
        if ext == ".mp4" and codec in {"h264", "avc1", "avc3"} and not hdr:
            return src

        ffmpeg = ffmpeg_binary()
        if not ffmpeg:
            return src if ext == ".mp4" else None

        out.parent.mkdir(parents=True, exist_ok=True)
        out.unlink(missing_ok=True)
        target_width = int(min(1280, meta.width))
        if target_width % 2:
            target_width -= 1
        target_width = max(2, target_width)
        target_fps = float(min(meta.fps, 30.0)) if meta.fps > 0 else 25.0
        filters = f"fps={target_fps:.3f},scale={target_width}:-2"
        lut: Path | None = None
        if hdr:
            # Tone-map HDR to SDR; a plain transcode would look washed out or clipped.
            # The LUT is referenced by bare name because ffmpeg filters cannot take "C:\\".
            lut = write_lut(out.parent / "hdr_to_sdr.cube", trc)
            filters += (
                f":in_color_matrix=bt2020,format=gbrp10le,lut3d=file={lut.name}:interp=tetrahedral,"
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
            )
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-i", str(src.resolve()),
            "-vf", filters,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
            "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
            str(out.resolve()),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=str(out.parent))
            if result.returncode == 0 and out.exists() and out.stat().st_size > 0:
                return out
            logger.warning("Original preview transcode failed (%s): %s", result.returncode, result.stderr[:500])
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("Original preview transcode error: %s", exc)
        finally:
            if lut is not None:
                lut.unlink(missing_ok=True)
        return src if ext == ".mp4" else None

    # -------------------------------------------------------------- clip output
    @staticmethod
    def extract_clip(
        video_path: str | Path,
        start_sec: float,
        end_sec: float,
        output_path: str | Path,
        max_width: int = 720,
        max_fps: float = 12.0,
    ) -> Path:
        """Cut a short, re-encoded MP4 clip around an incident for VideoChat3."""
        src = Path(video_path)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = VideoProcessor.probe(src)
        start = max(0.0, float(start_sec))
        if start > max(0.0, meta.duration_sec - 0.2):
            # A range that starts at/after the end of the video: use the last moments.
            start = max(0.0, meta.duration_sec - 0.5)
        end = min(meta.duration_sec, max(float(end_sec), start + 0.25))
        if end - start < 0.15:
            end = min(meta.duration_sec, start + 0.6)
        duration = max(0.05, end - start)
        target_width = int(min(max_width, meta.width))
        if target_width % 2:
            target_width -= 1
        target_width = max(2, target_width)
        target_fps = float(min(meta.fps, max_fps))

        ffmpeg = ffmpeg_binary()
        if ffmpeg:
            out.unlink(missing_ok=True)
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-ss", f"{start:.3f}", "-i", str(src),
                "-t", f"{duration:.3f}",
                "-vf", f"fps={target_fps:.3f},scale={target_width}:-2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
                str(out),
            ]
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if result.returncode == 0 and out.exists() and out.stat().st_size > 0:
                    return out
                logger.warning("ffmpeg clip extraction failed (%s): %s", result.returncode, result.stderr[:500])
            except Exception as exc:  # pragma: no cover - fallback path
                logger.warning("ffmpeg clip extraction error: %s", exc)

        # Fallback: decode and re-encode with OpenCV.
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise VideoProcessingError(f"Could not extract clip from {src.name}")
        frames: list[np.ndarray] = []
        try:
            fps = meta.fps
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(math.floor(start * fps)))
            last_t = start
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if t > end + 1.0 / max(fps, 1.0):
                    break
                last_t = t
                frames.append(frame)
                if last_t >= end:
                    break
        finally:
            cap.release()
        if not frames:
            raise VideoProcessingError("No frames available for clip extraction")
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (frames[0].shape[1], frames[0].shape[0])
        )
        if not writer.isOpened():
            raise VideoProcessingError("Could not open OpenCV video writer for clip")
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        return out


class AnnotatedVideoWriter:
    """Writes annotated frames to a browser-friendly H.264 MP4 using ffmpeg."""

    def __init__(self, output_path: str | Path, fps: float, frame_size: tuple[int, int]):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_path = self.output_path.with_name(self.output_path.stem + "_raw" + self.output_path.suffix)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.frames_written = 0
        self.final_path: Path | None = None
        self._closed = False
        self.raw_path.unlink(missing_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.raw_path), fourcc, self.fps, self.frame_size)
        if not self._writer.isOpened():
            raise VideoProcessingError(f"Could not open video writer for {self.output_path}")

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            raise VideoProcessingError("Cannot write to a closed AnnotatedVideoWriter")
        if frame.shape[1] != self.frame_size[0] or frame.shape[0] != self.frame_size[1]:
            frame = cv2.resize(frame, self.frame_size, interpolation=cv2.INTER_AREA)
        self._writer.write(frame)
        self.frames_written += 1

    def abort(self) -> None:
        """Release the writer without producing an output video (failure path)."""
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.release()
        except Exception:  # pragma: no cover - defensive
            pass
        try:
            self.raw_path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover - defensive
            pass

    def close(self) -> Path:
        if self._closed:
            return self.final_path or self.output_path
        self._closed = True
        self._writer.release()
        if not self.raw_path.exists():
            raise VideoProcessingError("Video writer produced no output file")

        ffmpeg = ffmpeg_binary()
        if ffmpeg and self.frames_written > 0:
            tmp_out = self.output_path.with_name(self.output_path.stem + "_h264" + self.output_path.suffix)
            tmp_out.unlink(missing_ok=True)
            cmd = [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(self.raw_path),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                str(tmp_out),
            ]
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
                if result.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
                    os.replace(tmp_out, self.output_path)
                    self.raw_path.unlink(missing_ok=True)
                    self.final_path = self.output_path
                    return self.final_path
                logger.warning("ffmpeg transcode failed (%s): %s", result.returncode, result.stderr[:500])
                tmp_out.unlink(missing_ok=True)
            except Exception as exc:  # pragma: no cover - fallback path
                logger.warning("ffmpeg transcode error: %s", exc)
                tmp_out.unlink(missing_ok=True)

        # Fallback: keep the mp4v output produced by OpenCV.
        os.replace(self.raw_path, self.output_path)
        self.final_path = self.output_path
        return self.final_path

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise
