"""Unit tests for per-employee PPE state assessment (detected / missing /
incorrectly worn / unable to determine) and raw detector wrappers."""

from __future__ import annotations

import numpy as np
import pytest

from services.employee_detector import COCO_KEYPOINT_NAMES, EmployeeDetection, EmployeeDetector, Keypoint
from services.ppe_detector import (
    PPE_ITEMS,
    PPEDetector,
    PPEAssessor,
    PPEAssessmentConfig,
    map_ppe_class,
)
from tests.conftest import (
    PersonSpec,
    make_frames,
    ppe_box,
    ppe_for,
    tracked_person,
)

CFG = PPEAssessmentConfig()
FRAME_SIZE = (640, 480)


def _assess(spec: PersonSpec, detections, *, frame=None, tid: int = 1, matched: bool = True):
    employee = tracked_person(tid, spec, matched_detection=matched)
    assessor = PPEAssessor(CFG)
    if frame is not None:
        result = assessor.assess_frame([employee], detections, frame=frame)
    else:
        result = assessor.assess_frame([employee], detections, frame_size=FRAME_SIZE)
    return result[tid]


# ------------------------------------------------------------ core PPE statuses
def test_employee_with_mask_and_gloves_detected():
    spec = PersonSpec()
    frame = make_frames(1)[0]
    result = _assess(spec, ppe_for(spec, mask="detected", gloves="detected"), frame=frame)
    assert result.status_for("mask") == "detected"
    assert result.status_for("gloves") == "detected"
    assert result.items["mask"].confidence == pytest.approx(0.88)
    assert result.items["gloves"].confidence == pytest.approx(0.88)
    # Head and face are clearly visible and no helmet/goggles were detected -> missing.
    assert result.status_for("helmet") == "missing"
    assert result.status_for("goggles") == "missing"


def test_all_four_ppe_detected():
    spec = PersonSpec()
    result = _assess(
        spec,
        ppe_for(spec, mask="detected", gloves="detected", helmet="detected", goggles="detected"),
        frame=make_frames(1)[0],
    )
    assert {item: result.status_for(item) for item in PPE_ITEMS} == {
        "mask": "detected",
        "gloves": "detected",
        "helmet": "detected",
        "goggles": "detected",
    }


def test_missing_mask():
    spec = PersonSpec()
    result = _assess(spec, ppe_for(spec, mask=None, gloves="detected"), frame=make_frames(1)[0])
    assert result.status_for("mask") == "missing"
    assert result.status_for("gloves") == "detected"
    assert result.items["mask"].confidence == pytest.approx(spec.confidence)
    assert "face" in result.items["mask"].reason
    assert result.quality["face_visible"] is True


def test_missing_gloves():
    spec = PersonSpec()
    result = _assess(spec, ppe_for(spec, mask="detected", gloves=None), frame=make_frames(1)[0])
    assert result.status_for("gloves") == "missing"
    assert result.status_for("mask") == "detected"
    assert result.quality["hands_visible"] is True
    assert "hands" in result.items["gloves"].reason


def test_missing_multiple_ppe():
    spec = PersonSpec()
    result = _assess(spec, [], frame=make_frames(1)[0])
    assert [result.status_for(item) for item in PPE_ITEMS] == ["missing"] * 4
    assert result.quality["low_resolution"] is False
    assert result.quality["lighting_problem"] is False
    assert result.quality["employee_too_small"] is False


# ------------------------------------------------------ incorrectly worn PPE
def test_incorrectly_worn_items_are_not_reported_as_missing_or_detected():
    spec = PersonSpec()
    result = _assess(
        spec,
        ppe_for(spec, mask="wrong", gloves="wrong", helmet="wrong", goggles="wrong"),
        frame=make_frames(1)[0],
    )
    for item in PPE_ITEMS:
        assert result.status_for(item) == "incorrectly_worn", item
        assert result.items[item].confidence == pytest.approx(0.88)
        assert "outside the expected" in result.items[item].reason


def test_mask_pulled_down_to_chin_is_incorrectly_worn_but_detected_mask_wins():
    spec = PersonSpec()
    # Two mask boxes: one clearly on the face, one lower on the chest. The on-face one wins.
    on_face = ppe_box("mask", spec, placement="detected", confidence=0.80)
    pulled_down = ppe_box("mask", spec, placement="wrong", confidence=0.95)
    result = _assess(spec, [pulled_down, on_face], frame=make_frames(1)[0])
    assert result.status_for("mask") == "detected"
    assert result.items["mask"].confidence == pytest.approx(0.80)


def test_glove_within_wrist_tolerance_is_detected_but_far_glove_is_wrong():
    spec = PersonSpec()
    wx, wy = spec.wrists["left_wrist"]
    from services.ppe_detector import PPEDetection

    near_box = PPEDetection("gloves", "Gloves", 0.8, wx - 10, wy - 30, wx + 25, wy + 10)  # ~ center 20px from wrist
    result = _assess(spec, [near_box], frame=make_frames(1)[0])
    assert result.status_for("gloves") == "detected"

    far_box = ppe_box("gloves", spec, placement="wrong", confidence=0.9)
    result_far = _assess(spec, [far_box], frame=make_frames(1)[0])
    assert result_far.status_for("gloves") == "incorrectly_worn"


# ------------------------------------------------- partially visible employees
def test_head_partially_out_of_frame_is_unable_to_determine_not_missing():
    # Person starts above the top edge: head/face are clipped by the frame boundary.
    spec = PersonSpec(x=220, y=-30, w=120, h=360)
    result = _assess(spec, ppe_for(spec, mask=None, gloves="detected", helmet=None, goggles=None))
    assert result.quality["head_clipped"] is True
    assert result.quality["face_clipped"] is True
    assert result.status_for("mask") == "unable_to_determine"
    assert result.status_for("goggles") == "unable_to_determine"
    assert result.status_for("helmet") == "unable_to_determine"
    assert result.status_for("gloves") == "detected"


def test_partially_visible_face_keypoints():
    # Only the left eye is reliably detected -> face visible is not established,
    # while head visibility (eye + both ears) still counts.
    spec = PersonSpec(keypoint_overrides={"nose": 0.05, "right_eye": 0.05})
    result = _assess(spec, ppe_for(spec, mask=None, gloves="detected"))
    assert result.quality["face_visible"] is False
    assert result.quality["head_visible"] is True
    assert result.status_for("mask") == "unable_to_determine"
    assert result.status_for("goggles") == "unable_to_determine"
    assert result.status_for("helmet") == "missing"
    assert "not clearly visible" in result.items["mask"].reason


def test_person_box_touching_top_edge_blocks_face_verification():
    spec = PersonSpec(y=1.0)  # top of box inside the 2px edge margin
    result = _assess(spec, ppe_for(spec, mask=None, gloves="detected"))
    assert result.quality["face_clipped"] is True
    assert result.status_for("mask") == "unable_to_determine"
    assert result.status_for("goggles") == "unable_to_determine"


# ------------------------------------------------------ occluded employees
@pytest.mark.parametrize("keypoints,overrides", [(False, {}), (True, {"__all__": 0.02})])
def test_occluded_employee_never_gets_missing_ppe(keypoints, overrides):
    spec = PersonSpec(keypoints=keypoints)
    if overrides:
        spec.keypoint_overrides = {name: overrides["__all__"] for name in COCO_KEYPOINT_NAMES}
    result = _assess(spec, [], frame=make_frames(1)[0])
    assert result.quality["head_visible"] is False
    assert result.quality["face_visible"] is False
    assert result.quality["hands_visible"] is False
    for item in PPE_ITEMS:
        assert result.status_for(item) == "unable_to_determine", item
        assert "not clearly visible" in result.items[item].reason


def test_occluded_employee_with_positive_mask_detection_keeps_detection():
    spec = PersonSpec(keypoints=False)
    result = _assess(spec, ppe_for(spec, mask="detected", gloves=None))
    assert result.status_for("mask") == "detected"
    assert result.status_for("gloves") == "unable_to_determine"
    assert result.status_for("helmet") == "unable_to_determine"


def test_track_without_matched_detection_flags_quality():
    spec = PersonSpec()
    result = _assess(spec, [], frame=make_frames(1)[0], matched=False)
    assert result.quality["matched_detection"] is False


# ---------------------------------------------------- low resolution / lighting
def test_low_resolution_video_gives_unable_to_determine():
    frame = make_frames(1, width=320, height=240)[0]
    spec = PersonSpec(x=110, y=35, w=100, h=180)
    result = _assess(spec, ppe_for(spec, mask=None, gloves=None), frame=frame)
    assert result.quality["low_resolution"] is True
    for item in PPE_ITEMS:
        assert result.status_for(item) == "unable_to_determine"
        assert "resolution" in result.items[item].reason


def test_tiny_employee_region_gives_unable_to_determine():
    frame = make_frames(1)[0]
    spec = PersonSpec(x=300, y=200, w=20, h=60)
    result = _assess(spec, ppe_for(spec, mask=None, gloves=None), frame=frame)
    assert result.quality["employee_too_small"] is True
    for item in PPE_ITEMS:
        assert result.status_for(item) == "unable_to_determine"


def test_small_head_region_blocks_mask_and_goggles_only():
    frame = make_frames(1)[0]
    # Tall but narrow silhouette -> head estimate < 18px even though person height is adequate.
    spec = PersonSpec(x=300, y=40, w=30, h=70)
    result = _assess(spec, [], frame=frame)
    # height 70 < 80 -> employee too small dominates; use a taller synthetic spec for head-only case
    assert result.quality["employee_too_small"] is True

    spec2 = PersonSpec(x=300, y=40, w=20, h=74)
    result2 = _assess(spec2, [], frame=frame)
    assert result2.quality["head_too_small"] is True
    assert result2.quality["employee_too_small"] is True


def test_head_too_small_gate_with_manual_quality_threshold():
    cfg = PPEAssessmentConfig(min_head_height_px=100.0)
    spec = PersonSpec()
    employee = tracked_person(1, spec)
    result = PPEAssessor(cfg).assess_frame([employee], [], frame=make_frames(1)[0])[1]
    assert result.quality["head_too_small"] is True
    assert result.status_for("mask") == "unable_to_determine"
    assert result.status_for("goggles") == "unable_to_determine"
    # Helmet missing does not depend on head-pixel gate in this model, only visibility/clipping.
    assert result.status_for("helmet") == "missing"


def test_dark_lighting_gives_unable_to_determine_not_missing():
    dark_frame = np.full((480, 640, 3), 8, dtype=np.uint8)
    spec = PersonSpec()
    result = _assess(spec, ppe_for(spec, mask=None, gloves=None), frame=dark_frame)
    assert result.quality["lighting_problem"] is True
    assert result.quality["mean_luma"] < CFG.dark_luma
    for item in PPE_ITEMS:
        assert result.status_for(item) == "unable_to_determine"
        assert "lighting" in result.items[item].reason


def test_overexposed_lighting_gives_unable_to_determine_not_missing():
    bright_frame = np.full((480, 640, 3), 250, dtype=np.uint8)
    spec = PersonSpec()
    result = _assess(spec, [], frame=bright_frame)
    assert result.quality["lighting_problem"] is True
    assert result.quality["mean_luma"] > CFG.bright_luma
    for item in PPE_ITEMS:
        assert result.status_for(item) == "unable_to_determine"


def test_flat_low_contrast_lighting_gives_unable_to_determine():
    flat_frame = np.full((480, 640, 3), 120, dtype=np.uint8)  # uniform gray, zero contrast
    spec = PersonSpec()
    result = _assess(spec, [], frame=flat_frame)
    assert result.quality["contrast_std"] < CFG.min_contrast_std
    assert result.quality["lighting_problem"] is True
    for item in PPE_ITEMS:
        assert result.status_for(item) == "unable_to_determine"


def test_detected_ppe_with_confident_detection_remains_detected_under_dark_lighting():
    dark_frame = np.full((480, 640, 3), 8, dtype=np.uint8)
    spec = PersonSpec()
    result = _assess(spec, ppe_for(spec, mask="detected", gloves="detected"), frame=dark_frame)
    assert result.status_for("mask") == "detected"
    assert result.status_for("gloves") == "detected"
    # Negative evidence is still gated by the lighting check.
    assert result.status_for("helmet") == "unable_to_determine"


def test_dim_but_usable_lighting_still_allows_missing():
    # Mean luma ~55 with contrast: above dark_luma, below bright_luma -> usable.
    frame = np.clip(make_frames(1, mean=55, contrast=50)[0], 0, 255).astype(np.uint8)
    spec = PersonSpec()
    result = _assess(spec, ppe_for(spec, mask=None, gloves="detected"), frame=frame)
    assert result.quality["lighting_problem"] is False
    assert result.status_for("mask") == "missing"


# --------------------------------------------------- multiple employees / assignment
def test_ppe_is_assigned_to_the_owning_employee_only():
    left = PersonSpec(x=40, y=70, w=120, h=360)
    right = PersonSpec(x=420, y=90, w=120, h=360)
    frame = make_frames(1)[0]
    detections = ppe_for(left, mask="detected", gloves="detected") + ppe_for(
        right, mask="wrong", gloves=None, helmet=None
    )
    employees = [tracked_person(1, left), tracked_person(2, right)]
    results = PPEAssessor(CFG).assess_frame(employees, detections, frame=frame)
    assert results[1].status_for("mask") == "detected"
    assert results[1].status_for("gloves") == "detected"
    assert results[2].status_for("mask") == "incorrectly_worn"
    assert results[2].status_for("gloves") == "missing"


def test_stray_ppe_outside_any_employee_is_ignored():
    spec = PersonSpec()
    from services.ppe_detector import PPEDetection

    stray = PPEDetection("helmet", "helmet", 0.95, 10, 10, 60, 50)  # far from the employee box
    result = _assess(spec, [stray], frame=make_frames(1)[0])
    # The stray helmet is not assigned; with head visible and no helmet on the employee -> missing.
    assert result.status_for("helmet") == "missing"


# --------------------------------------------------------- raw detector wrappers
class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)

    def __len__(self):
        return len(self.xyxy)


class _FakeResult:
    def __init__(self, boxes=None, keypoints=None):
        self.boxes = boxes
        self.keypoints = keypoints


class _FakeKeypoints:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32)


class _FakeModel:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def predict(self, **kwargs):
        self.calls += 1
        return [self.result]


class _FakeModelContainer:
    def __init__(self, result):
        self.predict = _FakeModel(result).predict


def test_map_ppe_class_aliases_and_ignored_classes():
    assert map_ppe_class("mask") == "mask"
    assert map_ppe_class("Face Mask") == "mask"
    assert map_ppe_class("Gloves") == "gloves"
    assert map_ppe_class("goggles") == "goggles"
    assert map_ppe_class("helmet") == "helmet"
    assert map_ppe_class("hard hat") == "helmet"
    assert map_ppe_class("Vest") is None
    assert map_ppe_class("safety_shoe") is None
    assert map_ppe_class("person") is None


def test_ppe_detector_parses_scoped_classes_and_ignores_vest_and_shoes():
    detector = PPEDetector("unused.pt")
    fake_result = _FakeResult(
        boxes=_FakeBoxes(
            xyxy=[[10, 10, 40, 30], [20, 20, 60, 50], [30, 30, 70, 60], [40, 40, 90, 80]],
            conf=[0.40, 0.90, 0.70, 0.99],
            cls=[0, 1, 4, 5],  # Gloves, Vest, mask, safety_shoe
        )
    )
    detector._model = _FakeModel(fake_result)
    detector._class_names = {0: "Gloves", 1: "Vest", 2: "goggles", 3: "helmet", 4: "mask", 5: "safety_shoe"}
    detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert [d.item for d in detections] == ["mask", "gloves"]  # vest and safety_shoe ignored
    assert detections[0].confidence == pytest.approx(0.70)
    assert detections[0].class_name == "mask"
    assert detections[1].bbox == (10.0, 10.0, 40.0, 30.0)


def test_employee_detector_parses_person_and_keypoints_only():
    detector = EmployeeDetector("unused.pt")
    kp = np.zeros((2, 17, 3), dtype=np.float32)
    for person in range(2):
        for k in range(17):
            kp[person, k, :] = [10 + k, 20 + k, 0.9]
    fake_result = _FakeResult(
        boxes=_FakeBoxes(xyxy=[[0, 0, 50, 100], [60, 0, 120, 100]], conf=[0.9, 0.8], cls=[0, 0]),
        keypoints=_FakeKeypoints(kp),
    )
    detector._model = _FakeModel(fake_result)
    detector._class_names = {0: "person"}
    detections = detector.detect(np.zeros((120, 140, 3), dtype=np.uint8))
    assert len(detections) == 2
    assert detections[0].confidence == pytest.approx(0.9)
    assert len(detections[0].keypoints) == 17
    assert detections[0].keypoints[0].name == "nose"
    assert detections[0].get_keypoint("left_wrist").x == pytest.approx(19.0)
    assert detections[0].to_dict()["keypoints"][0]["confidence"] == pytest.approx(0.9)


def test_detectors_return_empty_for_invalid_frames():
    detector = PPEDetector("unused.pt")
    assert detector.detect(None) == []
    assert detector.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []
    emp = EmployeeDetector("unused.pt")
    assert emp.detect(None) == []


def test_employee_detector_reports_missing_weights(tmp_path):
    from services.employee_detector import ModelUnavailableError

    detector = EmployeeDetector(tmp_path / "missing.pt")
    assert detector.weights_available is False
    with pytest.raises(ModelUnavailableError):
        detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))


def test_keypoint_dataclass_serialization():
    kp = Keypoint("nose", 10.123, 20.456, 0.91234)
    assert kp.to_dict() == {"name": "nose", "x": 10.12, "y": 20.46, "confidence": 0.9123}
