"""Smoke test that the shipped YOLO weights actually load and run on real images.

This is intentionally not a detection-accuracy test. It guards against broken
weights, class-mapping changes, missing runtime dependencies and silently
empty inference paths.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from services.ppe_detector import PPE_ITEMS, get_ppe_detector
from services.employee_detector import get_employee_detector
from tests.conftest import DATASET_DIR, make_settings


def _dataset_images(limit: int = 1000) -> list[Path]:
    root = DATASET_DIR / "test" / "images"
    if not root.is_dir():
        root = DATASET_DIR / "valid" / "images"
    if not root.is_dir():
        return []
    return sorted(path for path in root.glob("*.jpg") if path.is_file())[:limit]


@pytest.mark.skipif(not _dataset_images(), reason="No PPE dataset images available")
def test_real_employee_and_ppe_models_run_on_dataset_image(tmp_path) -> None:
    settings = make_settings(tmp_path)
    images = _dataset_images()
    assert images

    employee_detector = get_employee_detector(settings)
    ppe_detector = get_ppe_detector(settings)

    saw_employee = False
    saw_ppe = False
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        employees = employee_detector.detect(frame)
        ppe_detections = ppe_detector.detect(frame)
        if employees:
            saw_employee = True
        if ppe_detections:
            saw_ppe = True
            for detection in ppe_detections:
                assert detection.item in PPE_ITEMS
                assert detection.confidence is not None and detection.confidence > 0
            if saw_employee and saw_ppe:
                break

    assert saw_employee, "YOLO pose model did not detect any person in the PPE dataset"
    assert saw_ppe, "PPE model did not detect any PPE item in the PPE dataset"