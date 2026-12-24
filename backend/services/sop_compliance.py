"""Configurable SOP compliance engine and per-employee result aggregation.

Rules are stored in SQLite (``sop_rules`` / ``zones``) and snapshotted into an
:class:`SOPComplianceEngine` when a video job starts. A rule requires one PPE
item either for *all employees* or for employees whose floor contact point lies
inside a designated normalized zone.

The engine only evaluates the item statuses produced by
:mod:`services.ppe_detector`. It never guesses PPE presence from raw pixels and
never treats ``unable_to_determine`` as a violation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from services.ppe_detector import (
    PPE_ITEMS,
    PPEItemAssessment,
    EmployeePPEAssessment,
)

PPE_ORDER_INDEX = {item: index for index, item in enumerate(PPE_ITEMS)}
SEVERITY_PRIORITY = {"high": 0, "medium": 1, "low": 2}

VIOLATION_TYPE_BY_STATUS = {
    "missing": "missing_ppe",
    "incorrectly_worn": "incorrectly_worn_ppe",
}
VIOLATION_CATEGORY_BY_STATUS = {
    "missing": "Missing PPE",
    "incorrectly_worn": "Incorrectly Worn PPE",
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class ZoneDef:
    id: int | None
    name: str
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 1.0
    y2: float = 1.0
    description: str | None = None

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "x1": float(self.x1),
            "y1": float(self.y1),
            "x2": float(self.x2),
            "y2": float(self.y2),
        }


@dataclass(frozen=True)
class RuleDef:
    id: int | None
    code: str
    name: str
    ppe_item: str
    zone_id: int | None = None
    enabled: bool = True
    severity: str = "high"
    description: str | None = None

    @property
    def rule_text(self) -> str:
        return f"{self.code}: {self.name}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "code": self.code,
            "name": self.name,
            "description": self.description,
            "ppe_item": self.ppe_item,
            "zone_id": self.zone_id,
            "enabled": bool(self.enabled),
            "severity": self.severity,
            "rule_text": self.rule_text,
        }


# ------------------------------------------------------------------ DB loading
def load_zone_defs(session: Any) -> list[ZoneDef]:
    from models import Zone

    zones = session.query(Zone).order_by(Zone.id).all()
    return [
        ZoneDef(
            id=z.id,
            name=z.name,
            x1=float(z.x1),
            y1=float(z.y1),
            x2=float(z.x2),
            y2=float(z.y2),
            description=z.description,
        )
        for z in zones
    ]


def load_rule_defs(session: Any) -> list[RuleDef]:
    from models import SopRule

    rules = session.query(SopRule).order_by(SopRule.id).all()
    return [
        RuleDef(
            id=r.id,
            code=r.code,
            name=r.name,
            ppe_item=r.ppe_item,
            zone_id=r.zone_id,
            enabled=bool(r.enabled),
            severity=r.severity or "high",
            description=r.description,
        )
        for r in rules
    ]


def ensure_default_sop(session: Any) -> None:
    """Seed one designated zone and the four example rules when the DB is empty."""
    from models import SopRule, Zone

    zone_count = session.query(Zone).count()
    rule_count = session.query(SopRule).count()
    if zone_count or rule_count:
        return
    zone = Zone(
        name="Designated Work Area",
        description=(
            "Helmet and goggles zone. The default rectangle covers the full frame; "
            "edit its normalized rectangle to match your designated area."
        ),
        x1=0.0,
        y1=0.0,
        x2=1.0,
        y2=1.0,
    )
    session.add(zone)
    session.flush()
    defaults = [
        SopRule(
            code="SOP-MASK-ALL",
            name="Every employee must wear a face mask",
            description="Universal face-mask requirement for all detected employees.",
            ppe_item="mask",
            zone_id=None,
            enabled=True,
            severity="high",
        ),
        SopRule(
            code="SOP-GLOVES-ALL",
            name="Every employee must wear safety gloves",
            description="Universal glove requirement for all detected employees.",
            ppe_item="gloves",
            zone_id=None,
            enabled=True,
            severity="high",
        ),
        SopRule(
            code="SOP-HELMET-ZONE",
            name="Employees in designated areas must wear safety helmets",
            description="Helmet requirement inside the designated work area.",
            ppe_item="helmet",
            zone_id=zone.id,
            enabled=True,
            severity="high",
        ),
        SopRule(
            code="SOP-GOGGLES-ZONE",
            name="Employees in designated areas must wear safety goggles",
            description="Goggles requirement inside the designated work area.",
            ppe_item="goggles",
            zone_id=zone.id,
            enabled=True,
            severity="high",
        ),
    ]
    session.add_all(defaults)
    session.commit()


# ---------------------------------------------------------------- frame results
@dataclass
class ViolationFinding:
    item: str
    ppe_status: str  # missing | incorrectly_worn
    violation_type: str
    violation_category: str
    rule_id: int | None
    rule_code: str
    rule_name: str
    rule_violated: str
    severity: str
    confidence: float | None
    reason: str
    zone_id: int | None
    zone_name: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "ppe_status": self.ppe_status,
            "violation_type": self.violation_type,
            "violation_category": self.violation_category,
            "rule_id": self.rule_id,
            "rule_code": self.rule_code,
            "rule_name": self.rule_name,
            "rule_violated": self.rule_violated,
            "severity": self.severity,
            "confidence": self.confidence,
            "reason": self.reason,
            "zone_id": self.zone_id,
            "zone_name": self.zone_name,
        }


@dataclass
class FrameComplianceResult:
    tracking_id: int
    compliance_status: str  # compliant | violation | inconclusive
    required_items: dict[str, dict[str, Any]] = field(default_factory=dict)
    items: dict[str, dict[str, Any]] = field(default_factory=dict)
    violations: list[ViolationFinding] = field(default_factory=list)
    zones: list[str] = field(default_factory=list)

    def violation_items(self) -> list[str]:
        return [v.item for v in self.violations]


class SOPComplianceEngine:
    """Evaluates configurable rules for one employee frame observation."""

    def __init__(self, rules: list[RuleDef] | None = None, zones: list[ZoneDef] | None = None) -> None:
        self.zones: dict[int, ZoneDef] = {int(z.id): z for z in (zones or []) if z.id is not None}
        self.all_rules: list[RuleDef] = list(rules or [])
        active: list[RuleDef] = []
        for rule in self.all_rules:
            if not rule.enabled:
                continue
            if rule.ppe_item not in PPE_ITEMS:
                raise ValueError(f"SOP rule '{rule.code}' references unknown PPE item '{rule.ppe_item}'")
            if rule.zone_id is not None and int(rule.zone_id) not in self.zones:
                raise ValueError(f"SOP rule '{rule.code}' references unknown zone id {rule.zone_id}")
            active.append(rule)
        self.rules = sorted(
            active,
            key=lambda r: (
                SEVERITY_PRIORITY.get(r.severity, 9),
                PPE_ORDER_INDEX.get(r.ppe_item, 99),
                r.id if r.id is not None else 10**9,
                r.code,
            ),
        )

    @classmethod
    def from_session(cls, session: Any) -> "SOPComplianceEngine":
        return cls(rules=load_rule_defs(session), zones=load_zone_defs(session))

    # ---------------------------------------------------------------- zones
    @staticmethod
    def anchor_for_bbox(bbox: tuple[float, float, float, float], frame_size: tuple[int, int]) -> tuple[float, float]:
        """Floor contact point (bottom-centre of box) normalized to 0..1."""
        x1, y1, x2, y2 = [float(v) for v in bbox]
        width, height = float(frame_size[0]), float(frame_size[1])
        if width <= 0 or height <= 0:
            return (0.5, 0.5)
        return (
            _clamp(((x1 + x2) / 2.0) / width, 0.0, 1.0),
            _clamp(y2 / height, 0.0, 1.0),
        )

    def zones_at(self, bbox: tuple[float, float, float, float], frame_size: tuple[int, int]) -> list[ZoneDef]:
        ax, ay = self.anchor_for_bbox(bbox, frame_size)
        return [zone for zone in self.zones.values() if zone.contains(ax, ay)]

    def applicable_rules(
        self, bbox: tuple[float, float, float, float], frame_size: tuple[int, int]
    ) -> list[RuleDef]:
        inside = {zone.id for zone in self.zones_at(bbox, frame_size)}
        return [rule for rule in self.rules if rule.zone_id is None or int(rule.zone_id) in inside]

    # ------------------------------------------------------------- evaluate
    def evaluate(
        self,
        tracking_id: int,
        bbox: tuple[float, float, float, float],
        frame_size: tuple[int, int],
        assessment: EmployeePPEAssessment,
    ) -> FrameComplianceResult:
        employee_zones = self.zones_at(bbox, frame_size)
        applicable = self.applicable_rules(bbox, frame_size)

        # Choose the highest-priority applicable rule per PPE item.
        chosen: dict[str, RuleDef] = {}
        for rule in applicable:
            chosen.setdefault(rule.ppe_item, rule)

        items: dict[str, dict[str, Any]] = {}
        violations: list[ViolationFinding] = []
        for item in PPE_ITEMS:
            item_assessment: PPEItemAssessment | None = assessment.items.get(item)
            raw_status = item_assessment.status if item_assessment else "unable_to_determine"
            raw_reason = item_assessment.reason if item_assessment else "no assessment available"
            raw_conf = item_assessment.confidence if item_assessment else None
            rule = chosen.get(item)
            if rule is None:
                items[item] = {
                    "item": item,
                    "required": False,
                    "status": "not_required",
                    "raw_status": raw_status,
                    "reason": raw_reason,
                    "confidence": raw_conf,
                    "rule_id": None,
                    "rule_code": None,
                    "rule_violated": None,
                    "rule_name": None,
                    "severity": None,
                    "zone_id": None,
                    "zone_name": None,
                }
                continue

            zone = self.zones.get(int(rule.zone_id)) if rule.zone_id is not None else None
            entry = {
                "item": item,
                "required": True,
                "status": raw_status,
                "raw_status": raw_status,
                "reason": raw_reason,
                "confidence": raw_conf,
                "rule_id": rule.id,
                "rule_code": rule.code,
                "rule_name": rule.name,
                "rule_violated": rule.rule_text,
                "severity": rule.severity,
                "zone_id": zone.id if zone else None,
                "zone_name": zone.name if zone else "All employees",
            }
            items[item] = entry
            if raw_status in VIOLATION_TYPE_BY_STATUS:
                violations.append(
                    ViolationFinding(
                        item=item,
                        ppe_status=raw_status,
                        violation_type=VIOLATION_TYPE_BY_STATUS[raw_status],
                        violation_category=VIOLATION_CATEGORY_BY_STATUS[raw_status],
                        rule_id=rule.id,
                        rule_code=rule.code,
                        rule_name=rule.name,
                        rule_violated=rule.rule_text,
                        severity=rule.severity,
                        confidence=raw_conf,
                        reason=raw_reason,
                        zone_id=zone.id if zone else None,
                        zone_name=zone.name if zone else "All employees",
                    )
                )

        required_statuses = [items[item]["status"] for item in PPE_ITEMS if items[item]["required"]]
        if violations:
            compliance_status = "violation"
        elif not required_statuses:
            compliance_status = "inconclusive"
        elif all(status == "detected" for status in required_statuses):
            compliance_status = "compliant"
        else:
            compliance_status = "inconclusive"

        return FrameComplianceResult(
            tracking_id=int(tracking_id),
            compliance_status=compliance_status,
            required_items={item: info for item, info in items.items() if info["required"]},
            items=items,
            violations=violations,
            zones=[zone.name for zone in employee_zones],
        )


# ------------------------------------------------------------- track aggregation
def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass
class TrackSummary:
    tracking_id: int
    first_seen_sec: float
    last_seen_sec: float
    first_frame: int
    last_frame: int
    frames_seen: int
    mean_confidence: float
    compliance_status: str
    required_items: list[str]
    ppe_status: dict[str, str]
    ppe_details: dict[str, dict[str, Any]]
    zones_seen: list[str]
    violation_count: int
    evaluated_frames: int
    compliant_frames: int
    violation_frames: int
    inconclusive_frames: int
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tracking_id": self.tracking_id,
            "employee_tracking_id": f"TRK-{self.tracking_id:04d}",
            "first_seen_sec": round(self.first_seen_sec, 3),
            "last_seen_sec": round(self.last_seen_sec, 3),
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "frames_seen": self.frames_seen,
            "mean_confidence": round(self.mean_confidence, 4),
            "compliance_status": self.compliance_status,
            "required_ppe": list(self.required_items),
            "ppe_status": dict(self.ppe_status),
            "ppe_details": self.ppe_details,
            "zones_seen": list(self.zones_seen),
            "violation_count": self.violation_count,
            "evaluated_frames": self.evaluated_frames,
            "compliant_frames": self.compliant_frames,
            "violation_frames": self.violation_frames,
            "inconclusive_frames": self.inconclusive_frames,
            "rationale": self.rationale,
        }


class ComplianceAggregator:
    """Collects frame-level results per ByteTrack ID and produces track summaries."""

    def __init__(self, *, compliant_min_detected_ratio: float = 0.5) -> None:
        self.compliant_min_detected_ratio = float(compliant_min_detected_ratio)
        self._tracks: dict[int, dict[str, Any]] = {}

    def observe(
        self,
        employee: Any,
        result: FrameComplianceResult,
        timestamp_sec: float,
        frame_index: int,
    ) -> None:
        tid = int(employee.tracking_id)
        state = self._tracks.get(tid)
        if state is None:
            state = {
                "tracking_id": tid,
                "first_seen_sec": float(timestamp_sec),
                "last_seen_sec": float(timestamp_sec),
                "first_frame": int(frame_index),
                "last_frame": int(frame_index),
                "frames_seen": 0,
                "confidence_sum": 0.0,
                "required": {},  # item -> latest rule info
                "counts": {item: {} for item in PPE_ITEMS},
                "latest": {},  # item -> latest item result
                "zones": [],
                "compliant_frames": 0,
                "violation_frames": 0,
                "inconclusive_frames": 0,
            }
            self._tracks[tid] = state
        state["last_seen_sec"] = float(timestamp_sec)
        state["last_frame"] = int(frame_index)
        state["frames_seen"] += 1
        state["confidence_sum"] += float(getattr(employee, "confidence", 0.0) or 0.0)

        for zone_name in result.zones:
            if zone_name not in state["zones"]:
                state["zones"].append(zone_name)
        if result.compliance_status == "violation":
            state["violation_frames"] += 1
        elif result.compliance_status == "compliant":
            state["compliant_frames"] += 1
        else:
            state["inconclusive_frames"] += 1

        for item in PPE_ITEMS:
            info = result.items.get(item) or {}
            if not info.get("required"):
                continue
            state["required"][item] = {
                "rule_id": info.get("rule_id"),
                "rule_code": info.get("rule_code"),
                "rule_violated": info.get("rule_violated"),
                "rule_name": info.get("rule_name"),
                "severity": info.get("severity"),
                "zone_id": info.get("zone_id"),
                "zone_name": info.get("zone_name"),
            }
            status = info.get("status") or "unable_to_determine"
            counts = state["counts"][item]
            counts[status] = int(counts.get(status, 0)) + 1
            state["latest"][item] = {
                "status": status,
                "reason": info.get("reason") or "",
                "confidence": info.get("confidence"),
            }

    def summarize(self, alerts: list[Any] | None = None) -> list[TrackSummary]:
        alerts = list(alerts or [])
        summaries: list[TrackSummary] = []
        for tid in sorted(self._tracks):
            state = self._tracks[tid]
            track_alerts = [a for a in alerts if int(_get(a, "tracking_id", -1)) == tid]
            required_items = sorted(state["required"], key=lambda item: PPE_ORDER_INDEX.get(item, 99))
            ppe_status: dict[str, str] = {}
            ppe_details: dict[str, dict[str, Any]] = {}
            for item in required_items:
                counts = dict(state["counts"].get(item) or {})
                info = state["required"][item]
                item_alerts = [a for a in track_alerts if str(_get(a, "missing_ppe_item", "")) == item]
                observed = sum(int(v) for v in counts.values())
                latest = state["latest"].get(item) or {}
                if item_alerts:
                    latest_alert = item_alerts[-1]
                    ppe_value = str(_get(latest_alert, "ppe_status", "missing") or "missing")
                    final_status = ppe_value
                    confidence = _get(latest_alert, "detection_confidence")
                    reason = (
                        f"Confirmed {ppe_value.replace('_', ' ')} incident(s) recorded for this employee."
                    )
                    rule_code = _get(latest_alert, "sop_rule_code", info.get("rule_code"))
                    rule_violated = _get(latest_alert, "sop_rule_violated", info.get("rule_violated"))
                else:
                    detected = int(counts.get("detected", 0))
                    unresolved = int(counts.get("missing", 0)) + int(counts.get("incorrectly_worn", 0))
                    unable = int(counts.get("unable_to_determine", 0))
                    confidence = latest.get("confidence")
                    rule_code = info.get("rule_code")
                    rule_violated = info.get("rule_violated")
                    if unresolved > 0:
                        # A handful of potential violation frames that never met the
                        # confirmation threshold is not reported as missing.
                        final_status = "unable_to_determine"
                        confidence = None
                        reason = (
                            "Potential PPE issue was not confirmed for enough consecutive frames; "
                            "reported as inconclusive rather than missing."
                        )
                    elif observed == 0 or detected == 0:
                        final_status = "unable_to_determine"
                        confidence = None
                        reason = latest.get("reason") or "PPE state could not be determined."
                    else:
                        ratio = detected / float(max(1, detected + unable))
                        if ratio >= self.compliant_min_detected_ratio:
                            final_status = "detected"
                            reason = latest.get("reason") or f"{item} detected"
                        else:
                            final_status = "unable_to_determine"
                            confidence = None
                            reason = "PPE detected too inconsistently to verify compliance."
                ppe_status[item] = final_status
                ppe_details[item] = {
                    "required": True,
                    "status": final_status,
                    "confidence": confidence,
                    "observed_frames": observed,
                    "status_counts": counts,
                    "reason": reason,
                    "rule_code": rule_code,
                    "rule_violated": rule_violated,
                    "rule_id": info.get("rule_id"),
                    "rule_name": info.get("rule_name"),
                    "severity": info.get("severity"),
                    "zone_id": info.get("zone_id"),
                    "zone_name": info.get("zone_name"),
                }

            alert_count = len(track_alerts)
            if alert_count > 0:
                compliance_status = "violation"
                rationale = f"{alert_count} confirmed violation incident(s) recorded for this employee."
            elif required_items and all(ppe_status.get(item) == "detected" for item in required_items):
                compliance_status = "compliant"
                rationale = "All required PPE items were verified as detected."
            else:
                compliance_status = "inconclusive"
                rationale = (
                    "Insufficient clear evidence to verify all required PPE; no violation was recorded."
                    if required_items
                    else "No active SOP rule required PPE for this employee."
                )

            frames = int(state["frames_seen"])
            summaries.append(
                TrackSummary(
                    tracking_id=tid,
                    first_seen_sec=float(state["first_seen_sec"]),
                    last_seen_sec=float(state["last_seen_sec"]),
                    first_frame=int(state["first_frame"]),
                    last_frame=int(state["last_frame"]),
                    frames_seen=frames,
                    mean_confidence=float(state["confidence_sum"]) / max(1, frames),
                    compliance_status=compliance_status,
                    required_items=required_items,
                    ppe_status=ppe_status,
                    ppe_details=ppe_details,
                    zones_seen=list(state["zones"]),
                    violation_count=alert_count,
                    evaluated_frames=frames,
                    compliant_frames=int(state["compliant_frames"]),
                    violation_frames=int(state["violation_frames"]),
                    inconclusive_frames=int(state["inconclusive_frames"]),
                    rationale=rationale,
                )
            )
        return summaries
