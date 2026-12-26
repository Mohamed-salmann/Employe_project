"""HDR-aware frame sampling.

Phones record HDR (HLG / PQ, BT.2020, 10 bit) by default. OpenCV clips such
footage to white, which hides white gloves and sleeve covers against white
coats. Frames are decoded with PyAV and tone-mapped to SDR instead. SDR sources
are passed through unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

TRC_PQ, TRC_HLG = 16, 18
REFERENCE_WHITE = 203.0  # nits (ITU-R BT.2408)
_BT2020_TO_709 = np.array(
    [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], np.float32
)


@dataclass
class SampledFrame:
    timestamp_sec: float
    image: np.ndarray  # RGB uint8


def _open(path: str | Path) -> Any:
    import av

    return av.open(str(path))


def transfer_characteristic(path: str | Path) -> int:
    """H.273 transfer code of the first video stream (0 when unknown)."""
    try:
        with _open(path) as container:
            return int(container.streams.video[0].codec_context.color_trc or 0)
    except Exception as exc:
        logger.warning("Could not read colour metadata of %s: %s", Path(path).name, exc)
        return 0


def is_hdr(path: str | Path) -> bool:
    return transfer_characteristic(path) in {TRC_PQ, TRC_HLG}


def tone_map(rgb: np.ndarray, trc: int) -> np.ndarray:
    """Encoded BT.2020 HDR RGB (0..1 float) -> SDR BT.709 RGB (0..1 float)."""
    x = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    if trc == TRC_HLG:
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        linear = np.where(x <= 0.5, x * x / 3.0, (np.exp((x - c) / a) + b) / 12.0).astype(np.float32)
        scene = linear @ np.array([0.2627, 0.678, 0.0593], np.float32)
        linear = linear * np.maximum(scene, 1e-6)[..., None] ** 0.2 * (1000.0 / REFERENCE_WHITE)
        peak = 1000.0 / REFERENCE_WHITE
    else:
        m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
        root = x ** (1.0 / m2)
        linear = (np.maximum(root - c1, 0.0) / (c2 - c3 * root)) ** (1.0 / m1)
        linear = (linear * (10000.0 / REFERENCE_WHITE)).astype(np.float32)
        peak = 1000.0 / REFERENCE_WHITE
    linear = np.maximum(linear @ _BT2020_TO_709.T, 0.0)
    luma = linear @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mapped = luma * (1.0 + luma / peak**2) / (1.0 + luma)
    linear = linear * (mapped / np.maximum(luma, 1e-6))[..., None]
    return np.clip(linear, 0.0, 1.0) ** (1.0 / 2.2)


def write_lut(path: str | Path, trc: int, size: int = 33) -> Path:
    """Write :func:`tone_map` as a .cube 3D LUT for ffmpeg's ``lut3d`` filter."""
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")  # red varies fastest
    table = tone_map(np.stack([r, g, b], axis=-1).reshape(-1, 3), trc)
    out = Path(path)
    lines = [f"LUT_3D_SIZE {size}"] + [f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in table]
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    return out


def _to_rgb(frame: Any, size: tuple[int, int], trc: int) -> np.ndarray:
    width, height = size
    if trc in {TRC_PQ, TRC_HLG}:
        yuv = frame.reformat(width=width, height=height, format="yuv444p16le").to_ndarray().astype(np.float32) / 64.0
        if yuv.shape[0] != 3:
            yuv = yuv.transpose(2, 0, 1)
        if int(frame.color_range) == 2:  # full range
            y, cb, cr = yuv[0] / 1023.0, (yuv[1] - 512.0) / 1023.0, (yuv[2] - 512.0) / 1023.0
        else:
            y, cb, cr = (yuv[0] - 64.0) / 876.0, (yuv[1] - 512.0) / 896.0, (yuv[2] - 512.0) / 896.0
        r, b = y + 1.4746 * cr, y + 1.8814 * cb
        g = (y - 0.2627 * r - 0.0593 * b) / 0.678
        image = (tone_map(np.stack([r, g, b], axis=-1), trc) * 255.0 + 0.5).astype(np.uint8)
    else:
        image = frame.reformat(width=width, height=height, format="rgb24", interpolation="AREA").to_ndarray()
    return image


def _rotate(image: np.ndarray, degrees: int) -> np.ndarray:
    turns = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
    code = turns.get(int(degrees) % 360)
    return image if code is None else cv2.rotate(image, code)


def sample_frames(path: str | Path, fps: float, max_side: int = 960, start_sec: float = 0.0, end_sec: float | None = None) -> Iterator[SampledFrame]:
    """Yield tone-mapped RGB frames at ``fps`` with their real presentation times."""
    interval = 1.0 / max(0.01, float(fps))
    with _open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        trc = int(stream.codec_context.color_trc or 0)
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        if start_sec > 0:
            container.seek(int((start_sec + origin) / stream.time_base), stream=stream)
        due = float(start_sec)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            time_sec = float(frame.pts * stream.time_base) - origin
            if end_sec is not None and time_sec >= end_sec:
                break
            if time_sec + 1e-4 < due:
                continue
            due = max(due + interval, time_sec + interval * 0.5)
            scale = min(1.0, max_side / float(max(frame.width, frame.height)))
            size = (max(2, int(frame.width * scale) // 2 * 2), max(2, int(frame.height * scale) // 2 * 2))
            image = _to_rgb(frame, size, trc)
            yield SampledFrame(time_sec, _rotate(image, getattr(frame, "rotation", 0) or 0))
