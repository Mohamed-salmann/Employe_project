"""PPE detection and per-employee PPE state assessment.

Two layers live here:

1. :class:`PPEDetector` - a lazy Ultralytics YOLO wrapper around a pretrained PPE
   model. The bundled model (``ppe_yolov8n.pt``) detects ``mask``, ``gloves``,
   ``helmet`` and ``goggles`` (plus vest / safety shoes, which this system
   ignores because they are outside the configured SOP scope).

2. :class:`PPEAssessor` - combines raw PPE detections with the employee's pose
   visibility, image quality and geometry to classify every employee/PPE item as
   ``detected``, ``missing``, ``incorrectly_worn`` or ``unable_to_determine``.

Conservative rules (important for a fair compliance system):

* A missing classification requires a clearly visible relevant body region, an
  adequate-resolution employee/head region, usable lighting and an unclipped
  region of interest. If any of those checks fails the result is
  ``unable_to_determine`` - an occluded or unclear item is never reported as
  definitely missing.
* ``incorrectly_worn`` is only reported when a confident PPE detection is
  associated with the employee but sits clearly outside the expected body zone
  (for example a helmet carried at chest height, or a mask pulled down onto the
  torso). Gloves far from every visible wrist are treated the same way.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from services.employee_detector import EmployeeDetection, Keypoint, ModelUnavailableError

logger = logging.getLogger(__name__)

PPE_ITEMS: tuple[str, ...] = ("mask", "gloves", "helmet", "goggles")
PPE_ITEM_LABELS: dict[str, str] = {
    "mask": "Face Mask",
    "gloves": "Safety Gloves",
    "helmet": "Safety Helmet",
    "goggles": "Safety Goggles",
}
PPE_STATUSES: tuple[str, ...] = ("detected", "missing", "incorrectly_worn", "unable_to_determine")
HEAD_ITEMS: tuple[str, ...] = ("mask", "helmet", "goggles")

_FACE_KEYPOINTS = ("left_eye", "right_eye", "nose")
_HEAD_KEYPOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
_WRIST_KEYPOINTS = ("left_wrist", "right_wrist")


def _norm_class_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


_CLASS_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "mask": (
        "mask", "face mask", "facemask", "medical mask", "surgical mask",
        "mask worn", "with mask", "ppe mask",
    ),
    "gloves": (
        "gloves", "glove", "safety gloves", "safety glove", "hand gloves", "hand glove", "ppe gloves",
    ),
    "helmet": (
        "helmet", "hard hat", "hardhat", "safety helmet", "head helmet", "ppe helmet",
    ),
    "goggles": (
        "goggles", "goggle", "safety goggles", "safety goggle", "eye goggles", "glasses",
        "safety glasses", "protective goggles", "ppe goggles",
    ),
}
_ALIAS_TO_ITEM: dict[str, str] = {
    alias: item for item, aliases in _CLASS_ALIAS_GROUPS.items() for alias in aliases
}


def map_ppe_class(class_name: str) -> str | None:
    """Map a detector class name to one of the four scoped PPE items."""
    return _ALIAS_TO_ITEM.get(_norm_class_name(class_name))


# ------------------------------------------------------------------ raw detections
@dataclass
class PPEDetection:
    item: str
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
        }


class PPEDetector:
    """Lazy Ultralytics YOLO detector for the four scoped PPE items."""

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.35,
        iou: float = 0.45,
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
                    f"PPE detector weights not found at '{self.model_path}'. "
                    "Place ppe_yolov8n.pt in backend/models or set PPE_PPE_MODEL."
                )
            try:
                from ultralytics import YOLO
            except Exception as exc:  # pragma: no cover - dependency missing
                raise ModelUnavailableError(f"ultralytics is required for PPE detection: {exc}") from exc
            try:
                model = YOLO(str(self.model_path))
                task = str(getattr(model, "task", "")).lower()
                if task and task != "detect":
                    raise ModelUnavailableError(
                        f"PPE model '{self.model_path.name}' is not an object detector (task={task})."
                    )
                self._class_names = {int(k): str(v) for k, v in (getattr(model, "names", {}) or {}).items()}
                self._model = model
            except ModelUnavailableError:
                raise
            except Exception as exc:
                raise ModelUnavailableError(f"Could not load PPE model '{self.model_path}': {exc}") from exc
        return self._model

    def detect(self, frame: np.ndarray) -> list[PPEDetection]:
        """Return PPE detections for the four scoped items in one BGR frame."""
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
            raise RuntimeError(f"PPE detector inference failed: {type(exc).__name__}: {exc}") from exc
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
        confs = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
        classes = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)

        detections: list[PPEDetection] = []
        for index in range(len(xyxy)):
            class_id = int(classes[index])
            raw_name = self._class_names.get(class_id, str(class_id))
            item = map_ppe_class(raw_name)
            if item is None:
                continue
            coords = [float(v) for v in xyxy[index]]
            if not all(np.isfinite(coords)):
                continue
            x1, y1, x2, y2 = coords
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            confidence = float(np.clip(float(confs[index]), 0.0, 1.0))
            detections.append(
                PPEDetection(
                    item=item,
                    class_name=raw_name,
                    confidence=confidence,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


_PPE_DETECTOR_CACHE: dict[tuple, PPEDetector] = {}
_PPE_DETECTOR_LOCK = threading.Lock()


def get_ppe_detector(settings: Any) -> PPEDetector:
    """Return a cached PPEDetector for the current settings."""
    key = (
        str(Path(settings.ppe_model).resolve()),
        float(settings.ppe_confidence),
        float(settings.ppe_iou),
        int(settings.ppe_imgsz),
        settings.device,
    )
    with _PPE_DETECTOR_LOCK:
        detector = _PPE_DETECTOR_CACHE.get(key)
        if detector is None:
            detector = PPEDetector(
                model_path=settings.ppe_model,
                confidence=settings.ppe_confidence,
                iou=settings.ppe_iou,
                imgsz=settings.ppe_imgsz,
                device=settings.device,
            )
            _PPE_DETECTOR_CACHE[key] = detector
        return detector


def clear_ppe_detector_cache() -> None:
    with _PPE_DETECTOR_LOCK:
        _PPE_DETECTOR_CACHE.clear()


# ------------------------------------------------------------------- assessment
@dataclass
class PPEAssessmentConfig:
    min_frame_dimension: int = 360
    min_person_height_px: int = 80
    min_person_width_px: int = 24
    min_head_height_px: int = 18
    keypoint_confidence: float = 0.35
    dark_luma: float = 35.0
    bright_luma: float = 230.0
    min_contrast_std: float = 8.0
    glove_hand_tolerance_ratio: float = 0.16
    edge_margin_px: float = 2.0

    @classmethod
    def from_settings(cls, settings: Any) -> "PPEAssessmentConfig":
        return cls(
            min_frame_dimension=int(settings.min_frame_dimension),
            min_person_height_px=int(settings.min_person_height_px),
            min_person_width_px=int(settings.min_person_width_px),
            min_head_height_px=int(settings.min_head_height_px),
            keypoint_confidence=float(settings.keypoint_confidence),
            dark_luma=float(settings.dark_luma),
            bright_luma=float(settings.bright_luma),
            min_contrast_std=float(settings.min_contrast_std),
            glove_hand_tolerance_ratio=float(settings.glove_hand_tolerance_ratio),
            edge_margin_px=float(settings.edge_margin_px),
        )


@dataclass
class PPEItemAssessment:
    item: str
    status: str  # detected | missing | incorrectly_worn | unable_to_determine
    confidence: float | None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "status": self.status,
            "confidence": None if self.confidence is None else round(float(self.confidence), 4),
            "reason": self.reason,
        }


@dataclass
class EmployeePPEAssessment:
    tracking_id: int
    items: dict[str, PPEItemAssessment] = field(default_factory=dict)
    quality: dict[str, Any] = field(default_factory=dict)

    def status_for(self, item: str) -> str:
        assessment = self.items.get(item)
        return assessment.status if assessment else "unable_to_determine"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tracking_id": self.tracking_id,
            "items": {item: self.items[item].to_dict() for item in PPE_ITEMS if item in self.items},
            "quality": self.quality,
        }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class PPEAssessor:
    """Classifies the four PPE items for every tracked employee in a frame."""

    def __init__(self, config: PPEAssessmentConfig | None = None) -> None:
        self.config = config or PPEAssessmentConfig()

    # ------------------------------------------------------------- geometry
    @staticmethod
    def _match_score(employee: Any, detection: PPEDetection) -> float:
        """How strongly a PPE box belongs to one employee box (0 = no match)."""
        w, h = max(1.0, float(employee.width)), max(1.0, float(employee.height))
        ex1, ey1 = employee.x1 - 0.08 * w, employee.y1 - 0.10 * h
        ex2, ey2 = employee.x2 + 0.08 * w, employee.y2 + 0.08 * h
        ix1, iy1 = max(ex1, detection.x1), max(ey1, detection.y1)
        ix2, iy2 = min(ex2, detection.x2), min(ey2, detection.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        det_area = max(1e-6, detection.area)
        coverage = inter / det_area
        cx, cy = detection.center
        center_inside = ex1 <= cx <= ex2 and ey1 <= cy <= ey2
        if not center_inside and coverage < 0.45:
            return 0.0
        emp_area = max(1e-6, employee.width * employee.height)
        iou = inter / max(1e-6, emp_area + det_area - inter)
        return float(coverage + 0.25 * iou)

    def _assign_detections(
        self, employees: list[Any], detections: list[PPEDetection]
    ) -> dict[int, list[PPEDetection]]:
        assigned: dict[int, list[PPEDetection]] = {int(e.tracking_id): [] for e in employees}
        for detection in detections:
            best_id: int | None = None
            best_score = 0.0
            for employee in employees:
                score = self._match_score(employee, detection)
                if score > best_score + 1e-9:
                    best_score = score
                    best_id = int(employee.tracking_id)
            if best_id is not None and best_score >= 0.35:
                assigned[best_id].append(detection)
        return assigned

    # ------------------------------------------------------------ visibility
    def _keypoint(
        self, employee: Any, names: tuple[str, ...]
    ) -> list[Keypoint]:
        by_name = {kp.name: kp for kp in getattr(employee, "keypoints", ()) or ()}
        return [by_name[name] for name in names if name in by_name]

    def _is_visible(self, keypoint: Keypoint, frame_size: tuple[int, int] | None) -> bool:
        cfg = self.config
        if keypoint.confidence < cfg.keypoint_confidence:
            return False
        if frame_size is not None:
            width, height = frame_size
            if not (0.0 <= keypoint.x <= width - 1.0 and 0.0 <= keypoint.y <= height - 1.0):
                return False
        return True

    @staticmethod
    def _near_edge(keypoint: Keypoint, frame_size: tuple[int, int], margin: float) -> bool:
        width, height = frame_size
        return (
            keypoint.x <= margin
            or keypoint.y <= margin
            or keypoint.x >= (width - 1.0 - margin)
            or keypoint.y >= (height - 1.0 - margin)
        )

    def _lighting(self, employee: Any, frame: np.ndarray | None) -> tuple[float | None, float | None, bool]:
        cfg = self.config
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None, None, False
        height, width = frame.shape[:2]
        x1 = int(_clamp(round(employee.x1), 0, max(0, width - 1)))
        x2 = int(_clamp(round(employee.x2), x1 + 1, width))
        y1 = int(_clamp(round(employee.y1), 0, max(0, height - 1)))
        y2 = int(_clamp(round(employee.y2), y1 + 1, height))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
            return None, None, True
        if crop.ndim == 3:
            import cv2

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop
        mean = float(gray.mean())
        std = float(gray.std())
        bad = mean < cfg.dark_luma or mean > cfg.bright_luma or std < cfg.min_contrast_std
        return round(mean, 2), round(std, 2), bad

    def _keypoint_visibility(
        self, employee: Any, frame_size: tuple[int, int] | None
    ) -> dict[str, Any]:
        cfg = self.config
        head_kps = self._keypoint(employee, _HEAD_KEYPOINTS)
        face_kps = self._keypoint(employee, _FACE_KEYPOINTS)
        wrists = self._keypoint(employee, _WRIST_KEYPOINTS)

        head_conf = [kp for kp in head_kps if self._is_visible(kp, frame_size)]
        face_conf = [kp for kp in face_kps if self._is_visible(kp, frame_size)]
        wrists_conf = [kp for kp in wrists if self._is_visible(kp, frame_size)]
        clipped_wrists = []
        if frame_size is not None:
            wrists_conf = [kp for kp in wrists_conf if not self._near_edge(kp, frame_size, cfg.edge_margin_px)]
            clipped_wrists = [
                kp for kp in wrists if kp.confidence >= cfg.keypoint_confidence
                and self._is_visible(kp, frame_size) and self._near_edge(kp, frame_size, cfg.edge_margin_px)
            ]

        head_visible = len(head_conf) >= 2
        face_visible = len(face_conf) >= 2
        hands_visible = len(wrists_conf) >= 1
        head_clipped = False
        face_clipped = False
        if frame_size is not None:
            margin = cfg.edge_margin_px
            head_clipped = bool(getattr(employee, "y1", 9999.0) <= margin) or any(
                self._near_edge(kp, frame_size, margin) for kp in head_conf
            )
            face_clipped = any(self._near_edge(kp, frame_size, margin) for kp in face_conf) or bool(
                getattr(employee, "y1", 9999.0) <= margin
            )
            # A confident face/keypoint exactly on the frame border is not cleanly visible.
            if any(self._near_edge(kp, frame_size, margin) for kp in face_conf):
                face_conf = [kp for kp in face_conf if not self._near_edge(kp, frame_size, margin)]
                face_visible = len(face_conf) >= 2
        return {
            "head_kps": head_conf,
            "face_kps": face_conf,
            "wrists": wrists_conf,
            "clipped_wrists": clipped_wrists,
            "head_visible": head_visible,
            "face_visible": face_visible,
            "hands_visible": hands_visible,
            "head_clipped": head_clipped,
            "face_clipped": face_clipped,
        }

    # ---------------------------------------------------------- classification
    def _head_bottom(self, employee: Any, visibility: dict[str, Any]) -> float:
        h = max(1.0, float(employee.height))
        limit = float(employee.y1) + 0.38 * h
        head_kps: list[Keypoint] = visibility["head_kps"]
        if head_kps:
            max_y = max(kp.y for kp in head_kps)
            return min(limit, max_y + 0.12 * h)
        return float(employee.y1) + 0.28 * h

    def _classify_detection(
        self, employee: Any, detection: PPEDetection, visibility: dict[str, Any]
    ) -> str | None:
        """Return ``detected`` / ``incorrectly_worn`` / ``None`` for an assigned detection."""
        cfg = self.config
        cx, cy = detection.center
        h = max(1.0, float(employee.height))
        w = max(1.0, float(employee.width))
        inside_person = (
            employee.x1 - 0.08 * w <= cx <= employee.x2 + 0.08 * w
            and employee.y1 - 0.10 * h <= cy <= employee.y2 + 0.08 * h
        )
        if detection.item in HEAD_ITEMS:
            head_bottom = self._head_bottom(employee, visibility)
            if cy <= head_bottom:
                return "detected"
            if inside_person:
                return "incorrectly_worn"
            return None

        # Gloves: ideally near a visible wrist; far from all visible wrists means carried, not worn.
        if detection.item == "gloves":
            wrists: list[Keypoint] = visibility["wrists"]
            if wrists:
                nearest = min(
                    float(np.hypot(cx - kp.x, cy - kp.y)) for kp in wrists
                )
                tolerance = max(
                    cfg.glove_hand_tolerance_ratio * h,
                    0.9 * max(detection.width, detection.height),
                )
                if nearest <= tolerance:
                    return "detected"
                if inside_person:
                    return "incorrectly_worn"
                return None
            # No reliable wrist keypoint: a confident glove box assigned to the employee is accepted.
            return "detected" if inside_person else None
        return None

    def _assess_employee_item(
        self,
        employee: Any,
        item: str,
        assigned: list[PPEDetection],
        visibility: dict[str, Any],
        frame_size: tuple[int, int] | None,
        quality: dict[str, Any],
    ) -> PPEItemAssessment:
        cfg = self.config
        candidates: list[tuple[str, PPEDetection]] = []
        for detection in assigned:
            if detection.item != item:
                continue
            outcome = self._classify_detection(employee, detection, visibility)
            if outcome:
                candidates.append((outcome, detection))

        detected = [det for outcome, det in candidates if outcome == "detected"]
        if detected:
            best = max(detected, key=lambda d: d.confidence)
            return PPEItemAssessment(
                item=item,
                status="detected",
                confidence=best.confidence,
                reason=f"{item} detected on the expected body region",
            )
        misplaced = [det for outcome, det in candidates if outcome == "incorrectly_worn"]
        if misplaced:
            best = max(misplaced, key=lambda d: d.confidence)
            return PPEItemAssessment(
                item=item,
                status="incorrectly_worn",
                confidence=best.confidence,
                reason=f"{item} detected on the employee but outside the expected wearing position",
            )

        # No positive detection -> only classify as missing when the evidence is clear.
        if quality.get("low_resolution"):
            return PPEItemAssessment(item, "unable_to_determine", None, "frame resolution too low to verify PPE")
        if quality.get("employee_too_small"):
            return PPEItemAssessment(item, "unable_to_determine", None, "employee region too small to verify PPE")
        if quality.get("lighting_problem"):
            return PPEItemAssessment(item, "unable_to_determine", None, "lighting in employee region insufficient for verification")

        if item == "helmet":
            if visibility["head_clipped"]:
                return PPEItemAssessment(item, "unable_to_determine", None, "head region is partially out of frame")
            if not visibility["head_visible"]:
                return PPEItemAssessment(item, "unable_to_determine", None, "head not clearly visible (occluded or pose keypoints unreliable)")
        elif item in {"mask", "goggles"}:
            if visibility["face_clipped"]:
                return PPEItemAssessment(item, "unable_to_determine", None, "face is partially out of frame")
            if not visibility["face_visible"]:
                return PPEItemAssessment(item, "unable_to_determine", None, "face not clearly visible (occluded or facing away)")
            if quality.get("head_too_small"):
                return PPEItemAssessment(item, "unable_to_determine", None, "face region too small to verify PPE")
        elif item == "gloves":
            if not visibility["hands_visible"]:
                return PPEItemAssessment(item, "unable_to_determine", None, "hands not clearly visible (occluded or out of frame)")
        return PPEItemAssessment(
            item=item,
            status="missing",
            confidence=float(employee.confidence),
            reason=f"no {item} detected on clearly visible {self._region_name(item)}",
        )

    @staticmethod
    def _region_name(item: str) -> str:
        if item == "helmet":
            return "head"
        if item == "gloves":
            return "hands"
        return "face"

    # ------------------------------------------------------------------ public
    def assess_frame(
        self,
        employees: list[Any],
        ppe_detections: list[PPEDetection] | None = None,
        frame: np.ndarray | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> dict[int, EmployeePPEAssessment]:
        """Assess all four PPE items for every tracked employee in one frame.

        ``frame_size`` is ``(width, height)``. It can be derived from ``frame`` or
        supplied explicitly (handy for tests and for frames without pixels).
        """
        cfg = self.config
        if frame is not None and isinstance(frame, np.ndarray) and frame.ndim >= 2:
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        if frame_size is not None:
            frame_size = (int(frame_size[0]), int(frame_size[1]))
        employees = list(employees or [])
        assigned = self._assign_detections(employees, list(ppe_detections or []))
        results: dict[int, EmployeePPEAssessment] = {}
        for employee in employees:
            tid = int(employee.tracking_id)
            visibility = self._keypoint_visibility(employee, frame_size)
            mean_luma, contrast_std, lighting_problem = self._lighting(employee, frame)
            low_resolution = bool(
                frame_size is not None
                and (frame_size[0] < cfg.min_frame_dimension or frame_size[1] < cfg.min_frame_dimension)
            )
            employee_too_small = bool(
                employee.height < cfg.min_person_height_px or employee.width < cfg.min_person_width_px
            )
            head_kps: list[Keypoint] = visibility["head_kps"]
            spread_y = (max(kp.y for kp in head_kps) - min(kp.y for kp in head_kps)) if head_kps else 0.0
            head_height_est = max(0.24 * float(employee.height), spread_y)
            head_too_small = head_height_est < cfg.min_head_height_px
            quality = {
                "frame_width": frame_size[0] if frame_size else None,
                "frame_height": frame_size[1] if frame_size else None,
                "low_resolution": low_resolution,
                "employee_px_height": round(float(employee.height), 1),
                "employee_px_width": round(float(employee.width), 1),
                "employee_too_small": employee_too_small,
                "mean_luma": mean_luma,
                "contrast_std": contrast_std,
                "lighting_problem": bool(lighting_problem),
                "head_height_est_px": round(float(head_height_est), 1),
                "head_too_small": bool(head_too_small),
                "head_visible": bool(visibility["head_visible"]),
                "face_visible": bool(visibility["face_visible"]),
                "hands_visible": bool(visibility["hands_visible"]),
                "head_clipped": bool(visibility["head_clipped"]),
                "face_clipped": bool(visibility["face_clipped"]),
                "matched_detection": bool(getattr(employee, "matched_detection", False)),
            }
            items: dict[str, PPEItemAssessment] = {}
            for item in PPE_ITEMS:
                items[item] = self._assess_employee_item(
                    employee, item, assigned.get(tid, []), visibility, frame_size, quality
                )
            results[tid] = EmployeePPEAssessment(tracking_id=tid, items=items, quality=quality)
        return results
