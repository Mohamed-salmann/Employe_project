"""Employee (person) detection with pose keypoints.

The employee detector wraps the pretrained Ultralytics YOLO11 pose model
(``yolo11n-pose.pt`` by default), restricted to the COCO ``person`` class. Its
17 COCO keypoints are used only as a *visibility signal* for PPE verification
(for example: is the face / head / hands visible, or is the employee occluded?).
No facial recognition, embedding or identity inference is performed anywhere.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


class ModelUnavailableError(RuntimeError):
    """Raised when a required pretrained model cannot be loaded."""


@dataclass(frozen=True)
class Keypoint:
    name: str
    x: float
    y: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "confidence": round(float(self.confidence), 4),
        }


@dataclass
class EmployeeDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    keypoints: tuple[Keypoint, ...] = ()

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def get_keypoint(self, name: str) -> Keypoint | None:
        for keypoint in self.keypoints:
            if keypoint.name == name:
                return keypoint
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(float(v), 2) for v in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "keypoints": [kp.to_dict() for kp in self.keypoints],
        }


class EmployeeDetector:
    """Lazy Ultralytics YOLO pose detector for employees."""

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.35,
        iou: float = 0.50,
        imgsz: int = 640,
        device: str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self._model: Any = None
        self._class_names: dict[int, str] = {}
        self._lock = threading.Lock()

    @property
    def weights_available(self) -> bool:
        return self.model_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if not self.model_path.is_file():
                raise ModelUnavailableError(
                    f"Employee pose model weights not found at '{self.model_path}'. "
                    "Place yolo11n-pose.pt in backend/models or set PPE_EMPLOYEE_MODEL."
                )
            try:
                from ultralytics import YOLO
            except Exception as exc:  # pragma: no cover - dependency missing
                raise ModelUnavailableError(f"ultralytics is required for employee detection: {exc}") from exc
            try:
                model = YOLO(str(self.model_path))
                task = str(getattr(model, "task", "")).lower()
                if task and task != "pose":
                    raise ModelUnavailableError(
                        f"Employee model '{self.model_path.name}' is not a pose model (task={task}). "
                        "A pose model such as yolo11n-pose.pt is required for visibility checks."
                    )
                self._class_names = {int(k): str(v) for k, v in (getattr(model, "names", {}) or {}).items()}
                self._model = model
            except ModelUnavailableError:
                raise
            except Exception as exc:
                raise ModelUnavailableError(f"Could not load employee model '{self.model_path}': {exc}") from exc
        return self._model

    def detect(self, frame: np.ndarray) -> list[EmployeeDetection]:
        """Return detected employees (COCO person class) with pose keypoints."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.size == 0:
            return []
        model = self._ensure_model()
        kwargs: dict[str, Any] = {
            "source": frame,
            "conf": self.confidence,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device
        try:
            results = model.predict(**kwargs)
        except Exception as exc:
            raise RuntimeError(f"Employee detector inference failed: {type(exc).__name__}: {exc}") from exc
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
        confs = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
        classes = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)

        keypoints_data = None
        keypoints_obj = getattr(result, "keypoints", None)
        if keypoints_obj is not None:
            data = getattr(keypoints_obj, "data", None)
            if data is not None:
                keypoints_data = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)

        detections: list[EmployeeDetection] = []
        for index in range(len(xyxy)):
            class_id = int(classes[index])
            class_name = self._class_names.get(class_id, "person").strip().lower()
            if class_id != 0 and class_name != "person":
                continue
            coords = [float(v) for v in xyxy[index]]
            if not all(np.isfinite(coords)):
                continue
            x1, y1, x2, y2 = coords
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            keypoints: tuple[Keypoint, ...] = ()
            if keypoints_data is not None and index < len(keypoints_data):
                row = keypoints_data[index]
                parsed: list[Keypoint] = []
                for kp_index, name in enumerate(COCO_KEYPOINT_NAMES):
                    if kp_index >= len(row):
                        break
                    kp = row[kp_index]
                    x, y, conf = float(kp[0]), float(kp[1]), float(kp[2])
                    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(conf)):
                        x, y, conf = 0.0, 0.0, 0.0
                    parsed.append(Keypoint(name=name, x=x, y=y, confidence=max(0.0, min(1.0, conf))))
                keypoints = tuple(parsed)
            detections.append(
                EmployeeDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(np.clip(float(confs[index]), 0.0, 1.0)),
                    class_id=class_id,
                    keypoints=keypoints,
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


_DETECTOR_CACHE: dict[tuple, EmployeeDetector] = {}
_DETECTOR_LOCK = threading.Lock()


def get_employee_detector(settings: Any) -> EmployeeDetector:
    """Return a cached EmployeeDetector for the current settings."""
    key = (
        str(Path(settings.employee_model).resolve()),
        float(settings.employee_confidence),
        float(settings.employee_iou),
        int(settings.employee_imgsz),
        settings.device,
    )
    with _DETECTOR_LOCK:
        detector = _DETECTOR_CACHE.get(key)
        if detector is None:
            detector = EmployeeDetector(
                model_path=settings.employee_model,
                confidence=settings.employee_confidence,
                iou=settings.employee_iou,
                imgsz=settings.employee_imgsz,
                device=settings.device,
            )
            _DETECTOR_CACHE[key] = detector
        return detector


def clear_employee_detector_cache() -> None:
    with _DETECTOR_LOCK:
        _DETECTOR_CACHE.clear()
