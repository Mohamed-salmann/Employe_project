"""ByteTrack multi-object tracker wrapper for employees.

Employee detection and tracking are deliberately decoupled: the tracker consumes
plain :class:`EmployeeDetection` boxes (person class only) and returns
:class:`TrackedEmployee` objects carrying stable ByteTrack IDs. The 17 pose
keypoints from the best matching detection are attached to each track for the
current frame; if ByteTrack only predicts a box (no matching detection), the
track is flagged ``matched_detection=False`` and its PPE visibility is treated
as uncertain rather than guessing.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from services.employee_detector import EmployeeDetection, Keypoint

logger = logging.getLogger(__name__)


class EmployeeTrackerError(RuntimeError):
    """Raised when the underlying ByteTrack tracker fails."""


@dataclass
class TrackedEmployee:
    tracking_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "person"
    keypoints: tuple[Keypoint, ...] = ()
    matched_detection: bool = False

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
            "tracking_id": self.tracking_id,
            "employee_tracking_id": f"TRK-{self.tracking_id:04d}",
            "bbox": [round(float(v), 2) for v in self.bbox],
            "center": [round(self.center[0], 2), round(self.center[1], 2)],
            "confidence": round(float(self.confidence), 4),
            "matched_detection": bool(self.matched_detection),
            "keypoints": [kp.to_dict() for kp in self.keypoints],
        }


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between two (N,4) / (M,4) arrays of xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


class EmployeeTracker:
    """ByteTrack wrapper with a simple ``update(detections) -> tracks`` API."""

    def __init__(
        self,
        lost_track_buffer: int = 30,
        frame_rate: float = 25.0,
        track_activation_threshold: float = 0.5,
        minimum_consecutive_frames: int = 2,
        minimum_iou_threshold: float = 0.1,
        high_conf_det_threshold: float = 0.5,
        class_map: dict[int, str] | None = None,
        pose_match_iou: float = 0.2,
    ) -> None:
        self.lost_track_buffer = int(lost_track_buffer)
        self.frame_rate = float(frame_rate) if frame_rate and frame_rate > 0 else 25.0
        self.track_activation_threshold = float(track_activation_threshold)
        self.minimum_consecutive_frames = max(1, int(minimum_consecutive_frames))
        self.minimum_iou_threshold = float(minimum_iou_threshold)
        self.high_conf_det_threshold = float(high_conf_det_threshold)
        self.class_map: dict[int, str] = dict(class_map or {0: "person"})
        self.pose_match_iou = float(pose_match_iou)
        self._lock = threading.Lock()
        self._tracker: Any = None

    # ---------------------------------------------------------------- internals
    def _new_tracker(self) -> Any:
        try:
            from trackers import ByteTrackTracker
        except Exception as exc:  # pragma: no cover - dependency missing
            raise EmployeeTrackerError(f"ByteTrack ('trackers' package) is unavailable: {exc}") from exc
        try:
            return ByteTrackTracker(
                lost_track_buffer=self.lost_track_buffer,
                frame_rate=self.frame_rate,
                track_activation_threshold=self.track_activation_threshold,
                minimum_consecutive_frames=self.minimum_consecutive_frames,
                minimum_iou_threshold=self.minimum_iou_threshold,
                high_conf_det_threshold=self.high_conf_det_threshold,
            )
        except Exception as exc:  # pragma: no cover
            raise EmployeeTrackerError(f"Could not initialise ByteTrack: {exc}") from exc

    def _ensure_tracker(self) -> Any:
        if self._tracker is None:
            self._tracker = self._new_tracker()
        return self._tracker

    def reset(self) -> None:
        """Clear all tracks and restart tracking IDs from zero."""
        with self._lock:
            self._tracker = None

    # ------------------------------------------------------------------ update
    def update(self, detections: list[EmployeeDetection]) -> list[TrackedEmployee]:
        """Associate the current frame's employee detections with existing tracks."""
        try:
            import supervision as sv
        except Exception as exc:  # pragma: no cover
            raise EmployeeTrackerError(f"Supervision is unavailable: {exc}") from exc

        detections = list(detections or [])
        with self._lock:
            tracker = self._ensure_tracker()
            if detections:
                xyxy_in = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=np.float32)
                confidence_in = np.asarray([d.confidence for d in detections], dtype=np.float32)
                class_id_in = np.asarray([d.class_id for d in detections], dtype=np.int32)
                sv_detections = sv.Detections(xyxy=xyxy_in, confidence=confidence_in, class_id=class_id_in)
            else:
                xyxy_in = np.zeros((0, 4), dtype=np.float32)
                sv_detections = sv.Detections.empty()
            try:
                output = tracker.update(detections=sv_detections)
            except Exception as exc:  # pragma: no cover - tracker runtime failure
                raise EmployeeTrackerError(f"ByteTrack update failed: {exc}") from exc

        if output is None or len(output) == 0:
            return []
        tracker_ids = getattr(output, "tracker_id", None)
        if tracker_ids is None:
            return []

        boxes = np.asarray(output.xyxy, dtype=np.float32)
        output_confs = (
            np.asarray(output.confidence, dtype=np.float32)
            if getattr(output, "confidence", None) is not None
            else np.zeros(len(output), dtype=np.float32)
        )
        output_classes = (
            np.asarray(output.class_id, dtype=np.int32)
            if getattr(output, "class_id", None) is not None
            else np.zeros(len(output), dtype=np.int32)
        )
        iou = _iou_matrix(boxes, xyxy_in) if len(xyxy_in) else np.zeros((len(boxes), 0), dtype=np.float32)

        tracked: list[TrackedEmployee] = []
        for row, (box, conf, cls_id, tid) in enumerate(zip(boxes, output_confs, output_classes, tracker_ids)):
            if tid is None or int(tid) < 0:
                continue  # unconfirmed track: ByteTrack has not assigned an ID yet
            coords = [float(v) for v in box]
            if not all(np.isfinite(coords)):
                continue
            x1, y1, x2, y2 = coords
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue

            keypoints: tuple[Keypoint, ...] = ()
            matched = False
            detection_conf = float(np.clip(conf, 0.0, 1.0))
            class_id = int(cls_id) if np.isfinite(cls_id) else 0
            if iou.shape[1] > 0:
                best = int(np.argmax(iou[row]))
                if float(iou[row, best]) >= self.pose_match_iou:
                    det = detections[best]
                    matched = True
                    keypoints = det.keypoints
                    class_id = int(det.class_id)
                    detection_conf = float(np.clip(det.confidence, 0.0, 1.0)) if detection_conf <= 0.0 else max(
                        detection_conf, float(np.clip(det.confidence, 0.0, 1.0))
                    )
            if class_id != 0 and self.class_map.get(class_id, "person") != "person":
                continue
            tracked.append(
                TrackedEmployee(
                    tracking_id=int(tid),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=detection_conf,
                    class_id=0,
                    class_name="person",
                    keypoints=keypoints,
                    matched_detection=matched,
                )
            )
        tracked.sort(key=lambda item: item.tracking_id)
        return tracked
