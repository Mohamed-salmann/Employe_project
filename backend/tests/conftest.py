"""Shared pytest fixtures for PPE compliance backend tests.

Tests use synthetic frames/videos with injected fake detectors for deterministic
scenario coverage, plus separate integration tests that run the *real* model
weights shipped in ``backend/models`` on real PPE dataset images / ``assets``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
MODELS_DIR = BACKEND_DIR / "models"
ASSETS_DIR = REPO_ROOT / "assets"
DATASET_DIR = REPO_ROOT / "datasets" / "ppe" / "extracted"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Settings  # noqa: E402
from services.employee_detector import COCO_KEYPOINT_NAMES, EmployeeDetection, Keypoint  # noqa: E402
from services.employee_tracker import TrackedEmployee  # noqa: E402
from services.ppe_detector import PPEDetection  # noqa: E402

# --------------------------------------------------------------------------- video


def write_video(path: Path, frames: list[np.ndarray], fps: float = 10.0, codec: str = "mp4v") -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    assert writer.isOpened(), f"Could not open VideoWriter for {path}"
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


def make_frames(
    count: int = 14,
    width: int = 640,
    height: int = 480,
    *,
    mean: int = 120,
    contrast: int = 60,
) -> list[np.ndarray]:
    """Textured frames (gradient + shapes) so lighting/contrast checks pass by default."""
    import cv2

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = 0.5 + 0.5 * np.sin(xx / 37.0) * np.cos(yy / 29.0)
    frames: list[np.ndarray] = []
    for index in range(count):
        value = np.clip(mean + contrast * (base - 0.5) * 2.0, 0, 255).astype(np.uint8)
        frame = np.dstack([value, value, value])
        shift = int(index * 3)
        cv2.rectangle(frame, (20 + shift, 20), (90 + shift, 70), (200, 200, 200), -1)
        cv2.putText(
            frame, str(index), (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (250, 250, 250), 1, cv2.LINE_AA
        )
        frames.append(np.ascontiguousarray(frame))
    return frames


@pytest.fixture(scope="session")
def make_video(tmp_path_factory):
    """Factory fixture writing a small synthetic video and returning its path."""
    cache: dict[tuple, Path] = {}

    def _factory(
        name: str = "test.mp4",
        *,
        count: int = 14,
        fps: float = 10.0,
        width: int = 640,
        height: int = 480,
        mean: int = 120,
        contrast: int = 60,
        frames: list[np.ndarray] | None = None,
        codec: str | None = None,
    ) -> Path:
        key = (name, count, fps, width, height, mean, contrast, codec, frames is None)
        if frames is None and key in cache and cache[key].exists():
            return cache[key]
        directory = tmp_path_factory.mktemp("videos")
        path = directory / name
        suffix = path.suffix.lower()
        chosen = codec or ("MJPG" if suffix == ".avi" else "mp4v")
        data = frames if frames is not None else make_frames(count, width, height, mean=mean, contrast=contrast)
        write_video(path, data, fps, chosen)
        cache[key] = path
        return path

    return _factory


# --------------------------------------------------------------------------- settings


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        data_dir=tmp_path / "data",
        models_dir=MODELS_DIR,
        frontend_dir=tmp_path / "no-frontend",
        videochat_backend="disabled",
        violation_confirm_frames=3,
        candidate_gap_sec=0.8,
        resolution_grace_sec=1.5,
        tracker_min_consecutive_frames=2,
    )
    values.update(overrides)
    settings = Settings(**values)
    settings.ensure_dirs()
    return settings


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def sample_video(make_video):
    return make_video("workers.mp4", count=14, fps=10.0, width=640, height=480)


# --------------------------------------------------------------- synthetic people

_HEAD_OFFSETS = {
    "nose": (0.5, 0.15),
    "left_eye": (0.4, 0.125),
    "right_eye": (0.6, 0.125),
    "left_ear": (0.3, 0.14),
    "right_ear": (0.7, 0.14),
}
_WRIST_OFFSETS = {"left_wrist": (0.1, 0.667), "right_wrist": (0.9, 0.667)}
_OTHER_KEYPOINTS = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


@dataclass
class PersonSpec:
    """Geometry + keypoint visibility for one synthetic employee."""

    x: float = 220.0
    y: float = 70.0
    w: float = 120.0
    h: float = 360.0
    confidence: float = 0.92
    kp_confidence: float = 0.90
    keypoints: bool = True
    keypoint_overrides: dict[str, float] = field(default_factory=dict)  # name -> confidence
    class_id: int = 0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def wrists(self) -> dict[str, tuple[float, float]]:
        return {
            name: (self.x + self.w * ox, self.y + self.h * oy) for name, (ox, oy) in _WRIST_OFFSETS.items()
        }

    def build_keypoints(self) -> tuple[Keypoint, ...]:
        if not self.keypoints:
            return ()
        points: list[Keypoint] = []
        for name in COCO_KEYPOINT_NAMES:
            if name in _HEAD_OFFSETS:
                ox, oy = _HEAD_OFFSETS[name]
                x, y = self.x + self.w * ox, self.y + self.h * oy
            elif name in _WRIST_OFFSETS:
                x, y = self.wrists[name]
            elif name in _OTHER_KEYPOINTS:
                # body keypoints along the centre line (not used for PPE visibility)
                index = _OTHER_KEYPOINTS.index(name)
                x = self.cx + (-0.2 if index % 2 == 0 else 0.2) * self.w
                y = self.y + self.h * (0.22 + 0.06 * index)
            else:  # pragma: no cover - defensive
                x, y = self.cx, self.y + self.h / 2
            conf = float(self.keypoint_overrides.get(name, self.kp_confidence))
            points.append(Keypoint(name=name, x=x, y=y, confidence=conf))
        return tuple(points)


def person_detection(spec: PersonSpec) -> EmployeeDetection:
    return EmployeeDetection(
        x1=spec.x,
        y1=spec.y,
        x2=spec.x + spec.w,
        y2=spec.y + spec.h,
        confidence=spec.confidence,
        class_id=spec.class_id,
        keypoints=spec.build_keypoints(),
    )


def tracked_person(tracking_id: int, spec: PersonSpec, *, matched_detection: bool = True) -> TrackedEmployee:
    return TrackedEmployee(
        tracking_id=tracking_id,
        x1=spec.x,
        y1=spec.y,
        x2=spec.x + spec.w,
        y2=spec.y + spec.h,
        confidence=spec.confidence,
        class_id=spec.class_id,
        keypoints=spec.build_keypoints(),
        matched_detection=matched_detection,
    )


def ppe_box(item: str, spec: PersonSpec, *, placement: str = "detected", confidence: float = 0.88) -> PPEDetection | None:
    """Build one PPE detection relative to a person spec.

    ``placement``: ``detected`` (expected body region), ``wrong`` (torso/chest, clearly
    outside the expected region) or ``None`` (omit -> no detection).
    """
    if placement is None:
        return None
    cx = spec.cx
    if item in {"mask", "goggles"}:
        if placement == "detected":
            x1, y1, x2, y2 = cx - 22, spec.y + 0.13 * spec.h, cx + 22, spec.y + 0.195 * spec.h
        else:  # chest / pulled down
            x1, y1, x2, y2 = cx - 20, spec.y + 0.50 * spec.h, cx + 20, spec.y + 0.56 * spec.h
    elif item == "helmet":
        if placement == "detected":
            x1, y1, x2, y2 = cx - 26, spec.y + 0.075 * spec.h, cx + 26, spec.y + 0.145 * spec.h
        else:  # carried at chest
            x1, y1, x2, y2 = cx - 24, spec.y + 0.42 * spec.h, cx + 24, spec.y + 0.49 * spec.h
    elif item == "gloves":
        wx, wy = spec.wrists["left_wrist"]
        if placement == "detected":
            x1, y1, x2, y2 = wx - 18, wy - 14, wx + 18, wy + 14
        else:  # carried at waist, far from the wrists
            x1, y1, x2, y2 = cx - 18, spec.y + 0.36 * spec.h, cx + 18, spec.y + 0.42 * spec.h
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unknown PPE item {item!r}")
    return PPEDetection(item=item, class_name=item, confidence=confidence, x1=x1, y1=y1, x2=x2, y2=y2)


def ppe_for(
    spec: PersonSpec,
    *,
    mask: str | None = "detected",
    gloves: str | None = "detected",
    helmet: str | None = None,
    goggles: str | None = None,
    confidence: float = 0.88,
) -> list[PPEDetection]:
    """Build a list of PPE detections for one person (``None`` = no detection)."""
    out: list[PPEDetection] = []
    for item, placement in (("mask", mask), ("gloves", gloves), ("helmet", helmet), ("goggles", goggles)):
        if placement is None:
            continue
        box = ppe_box(item, spec, placement=placement, confidence=confidence)
        if box is not None:
            out.append(box)
    return out


def default_person_base(**overrides) -> PersonSpec:
    return PersonSpec(**overrides)


# ------------------------------------------------------------- fake pipeline components


class FakeEmployeeDetector:
    """Returns the same synthetic employees on every frame."""

    def __init__(self, specs: list[PersonSpec]):
        self.specs = list(specs)
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [person_detection(spec) for spec in self.specs]


class FakePPEDetector:
    """Returns the same synthetic PPE detections on every frame."""

    def __init__(self, detections: list[PPEDetection]):
        self.detections = list(detections)
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return list(self.detections)


class FakeTracker:
    """Deterministic tracker: assigns one stable 1-based ID per detection index."""

    def __init__(self):
        self._ids: dict[int, int] = {}

    def update(self, detections):
        tracks: list[TrackedEmployee] = []
        for index, det in enumerate(detections):
            if index not in self._ids:
                self._ids[index] = len(self._ids) + 1
            tracks.append(
                TrackedEmployee(
                    tracking_id=self._ids[index],
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    keypoints=det.keypoints,
                    matched_detection=True,
                )
            )
        return tracks


def fake_tracker_factory():
    return lambda _fps: FakeTracker()


def configure_sop(db, rules: list[tuple[str, str, str | None]], zones: list[tuple[str, float, float, float, float]] | None = None):
    """Replace all SOP rules/zones with the given definitions.

    ``rules``: ``(code, ppe_item, zone_name_or_None)``.
    ``zones``: ``(name, x1, y1, x2, y2)``.
    """
    from sqlalchemy import delete

    from models import SopRule, Zone

    with db.session() as session:
        session.execute(delete(SopRule))
        session.execute(delete(Zone))
        session.flush()
        zone_ids: dict[str, int] = {}
        for name, x1, y1, x2, y2 in zones or []:
            zone = Zone(name=name, x1=x1, y1=y1, x2=x2, y2=y2, description=f"test zone {name}")
            session.add(zone)
            session.flush()
            zone_ids[name] = zone.id
        for code, item, zone_name in rules:
            session.add(
                SopRule(
                    code=code,
                    name=f"{item} required ({code})",
                    ppe_item=item,
                    zone_id=zone_ids[zone_name] if zone_name else None,
                    enabled=True,
                    severity="high",
                )
            )
        session.commit()
