"""Tests for the configurable SOP compliance engine and track aggregation."""

from __future__ import annotations

import pytest

from database import Database
from models import SopRule, Zone
from services.employee_tracker import TrackedEmployee
from services.ppe_detector import EmployeePPEAssessment, PPE_ITEMS, PPEItemAssessment
from services.sop_compliance import (
    ComplianceAggregator,
    RuleDef,
    SOPComplianceEngine,
    ZoneDef,
    ensure_default_sop,
    load_rule_defs,
    load_zone_defs,
)
from tests.conftest import make_settings

FRAME = (640, 480)
ZONE = ZoneDef(id=1, name="Designated Work Area", x1=0.0, y1=0.0, x2=0.5, y2=1.0)


def _assessment(tid: int, **statuses) -> EmployeePPEAssessment:
    items = {}
    for item in PPE_ITEMS:
        status = statuses.get(item, "detected")
        conf = 0.85 if status == "detected" else (0.6 if status in {"missing", "incorrectly_worn"} else None)
        items[item] = PPEItemAssessment(item, status, conf, f"{item} is {status}")
    return EmployeePPEAssessment(tracking_id=tid, items=items, quality={})


def _employee(tid: int, bbox=(100.0, 80.0, 220.0, 420.0), confidence: float = 0.9) -> TrackedEmployee:
    return TrackedEmployee(
        tracking_id=tid, x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3], confidence=confidence, matched_detection=True
    )


GLOBAL_MASK = RuleDef(id=1, code="SOP-MASK-ALL", name="Mask for all", ppe_item="mask")
GLOBAL_GLOVES = RuleDef(id=2, code="SOP-GLOVES-ALL", name="Gloves for all", ppe_item="gloves")
ZONE_HELMET = RuleDef(id=3, code="SOP-HELMET-ZONE", name="Helmet in zone", ppe_item="helmet", zone_id=1, severity="high")
ZONE_GOGGLES = RuleDef(id=4, code="SOP-GOGGLES-ZONE", name="Goggles in zone", ppe_item="goggles", zone_id=1, severity="medium")


def _engine(rules=None, zones=None) -> SOPComplianceEngine:
    return SOPComplianceEngine(
        rules=rules if rules is not None else [GLOBAL_MASK, GLOBAL_GLOVES, ZONE_HELMET, ZONE_GOGGLES],
        zones=zones if zones is not None else [ZONE],
    )


# ----------------------------------------------------------------- engine basics
def test_employee_inside_zone_with_all_ppe_is_compliant():
    engine = _engine()
    result = engine.evaluate(1, (100, 80, 220, 420), FRAME, _assessment(1))
    assert result.compliance_status == "compliant"
    assert set(result.required_items) == {"mask", "gloves", "helmet", "goggles"}
    assert result.violations == []
    assert result.zones == ["Designated Work Area"]
    assert result.items["helmet"]["rule_code"] == "SOP-HELMET-ZONE"
    assert result.items["helmet"]["rule_violated"] == "SOP-HELMET-ZONE: Helmet in zone"


def test_employee_outside_zone_only_needs_global_rules():
    engine = _engine()
    # bbox bottom-centre anchor = (460/640=0.719, 420/480=0.875) -> outside zone (x2=0.5)
    result = engine.evaluate(
        2, (400, 80, 520, 420), FRAME, _assessment(2, mask="detected", gloves="detected", helmet="missing", goggles="missing")
    )
    assert result.compliance_status == "compliant"
    assert result.violations == []
    assert result.zones == []
    assert result.items["helmet"]["required"] is False
    assert result.items["helmet"]["status"] == "not_required"
    assert result.items["goggles"]["status"] == "not_required"
    assert set(result.required_items) == {"mask", "gloves"}


def test_zone_rule_violated_inside_zone_creates_finding():
    engine = _engine()
    result = engine.evaluate(
        3, (100, 80, 220, 420), FRAME, _assessment(3, mask="detected", gloves="detected", helmet="missing", goggles="detected")
    )
    assert result.compliance_status == "violation"
    assert len(result.violations) == 1
    violation = result.violations[0]
    assert violation.item == "helmet"
    assert violation.ppe_status == "missing"
    assert violation.violation_type == "missing_ppe"
    assert violation.violation_category == "Missing PPE"
    assert violation.rule_code == "SOP-HELMET-ZONE"
    assert violation.rule_id == 3
    assert violation.rule_violated == "SOP-HELMET-ZONE: Helmet in zone"
    assert violation.zone_id == 1
    assert violation.zone_name == "Designated Work Area"
    assert violation.confidence == pytest.approx(0.6)


def test_incorrectly_worn_ppe_creates_incorrectly_worn_finding():
    engine = _engine()
    result = engine.evaluate(
        4,
        (100, 80, 220, 420),
        FRAME,
        _assessment(4, mask="detected", gloves="incorrectly_worn", helmet="detected", goggles="detected"),
    )
    assert result.compliance_status == "violation"
    assert [v.item for v in result.violations] == ["gloves"]
    v = result.violations[0]
    assert v.ppe_status == "incorrectly_worn"
    assert v.violation_type == "incorrectly_worn_ppe"
    assert v.violation_category == "Incorrectly Worn PPE"


def test_unable_to_determine_never_counts_as_violation():
    engine = _engine()
    result = engine.evaluate(
        5,
        (100, 80, 220, 420),
        FRAME,
        _assessment(5, mask="detected", gloves="unable_to_determine", helmet="detected", goggles="detected"),
    )
    assert result.compliance_status == "inconclusive"
    assert result.violations == []
    assert result.items["gloves"]["status"] == "unable_to_determine"


def test_missing_multiple_items_produces_multiple_findings_in_ppe_order():
    engine = _engine()
    result = engine.evaluate(
        6,
        (100, 80, 220, 420),
        FRAME,
        _assessment(6, mask="missing", gloves="missing", helmet="missing", goggles="missing"),
    )
    assert result.compliance_status == "violation"
    assert [v.item for v in result.violations] == ["mask", "gloves", "helmet", "goggles"]


def test_disabled_rules_are_ignored():
    rules = [GLOBAL_MASK, RuleDef(id=9, code="SOP-GLOVES-OFF", name="Gloves off", ppe_item="gloves", enabled=False)]
    engine = SOPComplianceEngine(rules=rules, zones=[])
    result = engine.evaluate(7, (100, 80, 220, 420), FRAME, _assessment(7, mask="detected", gloves="missing"))
    assert result.compliance_status == "compliant"
    assert result.items["gloves"]["required"] is False


def test_highest_priority_rule_per_item_is_applied():
    rules = [
        RuleDef(id=10, code="MASK-LOW", name="Mask low", ppe_item="mask", severity="low"),
        RuleDef(id=11, code="MASK-ZONE", name="Mask zone", ppe_item="mask", zone_id=1, severity="high"),
    ]
    engine = SOPComplianceEngine(rules=rules, zones=[ZONE])
    inside = engine.evaluate(8, (100, 80, 220, 420), FRAME, _assessment(8, mask="missing"))
    assert inside.items["mask"]["rule_code"] == "MASK-ZONE"
    assert inside.violations[0].severity == "high"
    outside = engine.evaluate(8, (400, 80, 520, 420), FRAME, _assessment(8, mask="missing"))
    assert outside.items["mask"]["rule_code"] == "MASK-LOW"
    assert outside.violations[0].severity == "low"


def test_no_rules_yields_inconclusive_not_compliant():
    engine = SOPComplianceEngine(rules=[], zones=[])
    result = engine.evaluate(9, (100, 80, 220, 420), FRAME, _assessment(9))
    assert result.compliance_status == "inconclusive"
    assert result.required_items == {}
    assert result.violations == []


def test_zone_anchor_uses_bottom_centre_and_clamps():
    assert SOPComplianceEngine.anchor_for_bbox((100, 80, 220, 420), FRAME) == pytest.approx((160 / 640, 420 / 480))
    assert SOPComplianceEngine.anchor_for_bbox((-50, -10, 50, 600), FRAME) == pytest.approx((0.0, 1.0))
    # bottom-centre exactly on zone boundary is inside (inclusive rectangle)
    assert ZONE.contains(0.5, 0.9) is True
    assert ZONE.contains(0.5001, 0.9) is False


def test_invalid_rule_definitions_are_rejected():
    with pytest.raises(ValueError, match="unknown zone"):
        SOPComplianceEngine(rules=[RuleDef(id=1, code="X", name="X", ppe_item="mask", zone_id=99)], zones=[ZONE])
    with pytest.raises(ValueError, match="unknown PPE item"):
        SOPComplianceEngine(rules=[RuleDef(id=1, code="X", name="X", ppe_item="vest")], zones=[ZONE])


# ------------------------------------------------------------- DB-backed seeding
def test_default_sop_seed_is_idempotent_and_engine_loads_from_db(tmp_path):
    settings = make_settings(tmp_path)
    db = Database(settings.sqlalchemy_url)
    db.create_all()
    try:
        with db.session() as session:
            ensure_default_sop(session)
            ensure_default_sop(session)  # second call must not duplicate
        with db.session() as session:
            zones = load_zone_defs(session)
            rules = load_rule_defs(session)
            assert len(zones) == 1 and zones[0].name == "Designated Work Area"
            assert (zones[0].x1, zones[0].y1, zones[0].x2, zones[0].y2) == (0.0, 0.0, 1.0, 1.0)
            by_code = {r.code: r for r in rules}
            assert set(by_code) == {"SOP-MASK-ALL", "SOP-GLOVES-ALL", "SOP-HELMET-ZONE", "SOP-GOGGLES-ZONE"}
            assert by_code["SOP-MASK-ALL"].zone_id is None
            assert by_code["SOP-GLOVES-ALL"].zone_id is None
            assert by_code["SOP-HELMET-ZONE"].zone_id == zones[0].id
            assert by_code["SOP-GOGGLES-ZONE"].zone_id == zones[0].id
            engine = SOPComplianceEngine.from_session(session)
            result = engine.evaluate(
                1, (100, 80, 220, 420), FRAME, _assessment(1, mask="detected", gloves="detected", helmet="missing", goggles="detected")
            )
            assert result.compliance_status == "violation"
            assert result.violations[0].rule_code == "SOP-HELMET-ZONE"
    finally:
        db.dispose()


def test_ensure_default_sop_does_not_seed_when_rules_already_exist(tmp_path):
    settings = make_settings(tmp_path)
    db = Database(settings.sqlalchemy_url)
    db.create_all()
    try:
        with db.session() as session:
            session.add(SopRule(code="CUSTOM", name="Custom", ppe_item="mask"))
            session.commit()
        with db.session() as session:
            ensure_default_sop(session)
            assert session.query(SopRule).count() == 1
            assert session.query(Zone).count() == 0
    finally:
        db.dispose()


# ------------------------------------------------------------ compliance aggregation
def _frame_result(statuses, tid=1, zones=None, incomplete=False):
    from services.sop_compliance import FrameComplianceResult, ViolationFinding

    items = {}
    violations = []
    for item in PPE_ITEMS:
        status = statuses.get(item, "detected")
        entry = {
            "item": item, "required": True, "status": status, "raw_status": status,
            "reason": f"{item} {status}", "confidence": 0.8 if status == "detected" else 0.5,
            "rule_id": 1, "rule_code": f"R-{item}", "rule_name": f"Rule {item}",
            "rule_violated": f"R-{item}: Rule {item}", "severity": "high", "zone_id": 1, "zone_name": "Work Area",
        }
        items[item] = entry
        if status in {"missing", "incorrectly_worn"}:
            violations.append(
                ViolationFinding(
                    item=item, ppe_status=status, violation_type="missing_ppe" if status == "missing" else "incorrectly_worn_ppe",
                    violation_category="Missing PPE" if status == "missing" else "Incorrectly Worn PPE",
                    rule_id=1, rule_code=f"R-{item}", rule_name=f"Rule {item}", rule_violated=f"R-{item}: Rule {item}",
                    severity="high", confidence=0.5, reason=f"{item} {status}", zone_id=1, zone_name="Work Area",
                )
            )
    status = "violation" if violations else ("compliant" if statuses.get("__all_detected__", True) else "inconclusive")
    if incomplete:
        status = "inconclusive"
        violations = []
    return FrameComplianceResult(
        tracking_id=tid,
        compliance_status=status,
        required_items={k: v for k, v in items.items() if v["required"]},
        items=items,
        violations=violations,
        zones=zones if zones is not None else ["Work Area"],
    )


def test_aggregator_marks_fully_verified_track_compliant():
    agg = ComplianceAggregator()
    emp = _employee(1)
    for frame in range(10):
        agg.observe(emp, _frame_result({"__all_detected__": True}), frame / 10.0, frame)
    summaries = agg.summarize([])
    assert len(summaries) == 1
    s = summaries[0]
    assert s.tracking_id == 1
    assert s.compliance_status == "compliant"
    assert s.ppe_status == {item: "detected" for item in PPE_ITEMS}
    assert s.frames_seen == 10 and s.first_frame == 0 and s.last_frame == 9
    assert s.first_seen_sec == pytest.approx(0.0) and s.last_seen_sec == pytest.approx(0.9)
    assert s.violation_count == 0 and s.zones_seen == ["Work Area"]
    assert s.mean_confidence == pytest.approx(0.9)
    assert "verified as detected" in s.rationale


def test_aggregator_does_not_report_unconfirmed_missing_as_missing():
    agg = ComplianceAggregator()
    emp = _employee(1)
    # mask missing for two frames only (never confirmed) -> inconclusive, not missing
    for frame in range(5):
        statuses = {"mask": "missing"} if frame < 2 else {"__all_detected__": True}
        agg.observe(emp, _frame_result(statuses, incomplete=frame < 2), frame / 10.0, frame)
    summary = agg.summarize([])[0]
    assert summary.compliance_status == "inconclusive"
    assert summary.ppe_status["mask"] == "unable_to_determine"
    assert "not confirmed" in summary.ppe_details["mask"]["reason"]
    assert summary.ppe_status["gloves"] == "detected"


def test_aggregator_with_confirmed_alert_marks_track_violation():
    agg = ComplianceAggregator()
    emp = _employee(1)
    for frame in range(6):
        # helmet missing on later frames in the raw counts as well
        statuses = {"helmet": "missing" if frame >= 2 else "detected"}
        agg.observe(emp, _frame_result(statuses), frame / 10.0, frame)
    alert = {
        "tracking_id": 1, "missing_ppe_item": "helmet", "ppe_status": "missing",
        "detection_confidence": 0.77, "sop_rule_code": "SOP-HELMET-ZONE",
        "sop_rule_violated": "SOP-HELMET-ZONE: Helmet in zone",
    }
    summary = agg.summarize([alert])[0]
    assert summary.compliance_status == "violation"
    assert summary.violation_count == 1
    assert summary.ppe_status["helmet"] == "missing"
    assert summary.ppe_details["helmet"]["confidence"] == pytest.approx(0.77)
    assert summary.ppe_details["helmet"]["rule_code"] == "SOP-HELMET-ZONE"
    assert "1 confirmed violation incident" in summary.rationale


def test_aggregator_ignores_alerts_for_other_tracks():
    agg = ComplianceAggregator()
    agg.observe(_employee(1), _frame_result({"__all_detected__": True}), 0.0, 0)
    summary = agg.summarize([{"tracking_id": 2, "missing_ppe_item": "mask", "ppe_status": "missing"}])[0]
    assert summary.compliance_status == "compliant"


def test_aggregator_low_detection_consistency_is_inconclusive():
    agg = ComplianceAggregator(compliant_min_detected_ratio=0.5)
    emp = _employee(1)
    # mask detected once, unable 5 times -> ratio 1/6 < 0.5
    for frame in range(6):
        statuses = {"mask": "detected" if frame == 0 else "unable_to_determine"}
        agg.observe(emp, _frame_result(statuses, incomplete=True), frame / 10.0, frame)
    summary = agg.summarize([])[0]
    assert summary.ppe_status["mask"] == "unable_to_determine"
    assert summary.compliance_status == "inconclusive"
    assert "too inconsistently" in summary.ppe_details["mask"]["reason"]


def test_aggregator_required_item_list_and_to_dict():
    agg = ComplianceAggregator()
    agg.observe(_employee(1), _frame_result({"__all_detected__": True}), 0.0, 0)
    summary = agg.summarize([])[0]
    payload = summary.to_dict()
    assert payload["employee_tracking_id"] == "TRK-0001"
    assert payload["required_ppe"] == list(PPE_ITEMS)
    assert payload["compliance_status"] == "compliant"
    assert set(payload["ppe_status"]) == set(PPE_ITEMS)
