"""OpenCV drawing helpers for analyzed video frames and incident screenshots."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from services.sop_compliance import FrameComplianceResult, ZoneDef

# BGR colors
GREEN = (74, 222, 128)
RED = (54, 67, 244)
AMBER = (11, 158, 245)
GRAY = (148, 163, 184)
CYAN = (212, 190, 56)
WHITE = (248, 250, 252)
DARK = (15, 23, 42)

STATUS_SHORT = {
    "detected": "OK",
    "missing": "MISSING",
    "incorrectly_worn": "WRONG",
    "unable_to_determine": "?",
    "not_required": "-",
}
COMPLIANCE_COLOR = {
    "compliant": GREEN,
    "violation": RED,
    "inconclusive": AMBER,
}
COMPLIANCE_LABEL = {
    "compliant": "COMPLIANT",
    "violation": "VIOLATION",
    "inconclusive": "INCONCLUSIVE",
}


def _font_scale(frame_width: int) -> float:
    return float(np.clip(frame_width / 1700.0, 0.42, 0.82))


def _thickness(frame_width: int) -> int:
    return max(2, int(round(frame_width / 640.0)))


def _draw_text_block(
    frame: np.ndarray, lines: list[str], origin: tuple[int, int], color: tuple[int, int, int], scale: float, thickness: int = 1
) -> None:
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    line_height = max(14, int(round(20 * scale / 0.5)))
    width = min(max(size[0] for size in sizes) + 10, frame.shape[1] - 2)
    height = line_height * len(lines) + 6
    x = int(np.clip(origin[0], 0, max(0, frame.shape[1] - width - 2)))
    y = int(np.clip(origin[1], 0, max(0, frame.shape[0] - height - 2)))
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), DARK, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    for index, line in enumerate(lines):
        cv2.putText(
            frame, line, (x + 5, y + 4 + line_height * (index + 1) - 4), font, scale,
            color, thickness, cv2.LINE_AA,
        )


def draw_zones(frame: np.ndarray, zones: list[ZoneDef] | None) -> None:
    if not zones:
        return
    height, width = frame.shape[:2]
    scale = _font_scale(width)
    for zone in zones:
        x1 = int(round(zone.x1 * (width - 1)))
        y1 = int(round(zone.y1 * (height - 1)))
        x2 = int(round(zone.x2 * (width - 1)))
        y2 = int(round(zone.y2 * (height - 1)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN, 2, cv2.LINE_AA)
        label = f"ZONE: {zone.name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = y1 + th + 8 if y1 < 26 else y1 - 6
        cv2.putText(frame, label, (x1 + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, CYAN, 2, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, title: str, lines: list[str]) -> None:
    scale = _font_scale(frame.shape[1])
    _draw_text_block(frame, [title] + list(lines), (10, 10), WHITE, scale, 2 if scale >= 0.55 else 1)


def draw_employee(
    frame: np.ndarray,
    employee: Any,
    result: FrameComplianceResult | None,
) -> None:
    status = result.compliance_status if result is not None else "inconclusive"
    color = COMPLIANCE_COLOR.get(status, GRAY)
    width, height = frame.shape[1], frame.shape[0]
    scale = _font_scale(width)
    thickness = _thickness(width)
    x1 = int(round(employee.x1))
    y1 = int(round(employee.y1))
    x2 = int(round(employee.x2))
    y2 = int(round(employee.y2))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    status_label = COMPLIANCE_LABEL.get(status, "NOT EVALUATED")
    head_line = f"TRK-{int(employee.tracking_id):04d}  {status_label}"
    item_parts: list[str] = []
    if result is not None:
        for item, info in result.items.items():
            if not info.get("required"):
                continue
            short = STATUS_SHORT.get(str(info.get("status")), "?")
            item_parts.append(f"{item}:{short}")
    lines = [head_line]
    if item_parts:
        lines.append("  ".join(item_parts))

    font = cv2.FONT_HERSHEY_SIMPLEX
    line_height = max(14, int(round(20 * scale / 0.5)))
    text_width = max(cv2.getTextSize(line, font, scale, 1)[0][0] for line in lines) + 10
    block_height = line_height * len(lines) + 6
    origin_x = int(np.clip(x1, 0, max(0, width - text_width - 2)))
    # Prefer above the box; fall back to just inside the top of the box.
    origin_y = y1 - block_height - 2
    if origin_y < 0:
        origin_y = min(max(0, y1 + 2), max(0, height - block_height - 2))
    overlay = frame.copy()
    cv2.rectangle(overlay, (origin_x, origin_y), (min(width - 1, origin_x + text_width), origin_y + block_height), color, -1)
    cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
    text_color = (20, 20, 20) if sum(color) > 420 else WHITE
    for index, line in enumerate(lines):
        cv2.putText(
            frame, line, (origin_x + 5, origin_y + 4 + line_height * (index + 1) - 5),
            font, scale, text_color, 1, cv2.LINE_AA,
        )


def annotate_frame(
    frame: np.ndarray,
    employees: list[Any],
    results: dict[int, FrameComplianceResult] | None = None,
    zones: list[ZoneDef] | None = None,
    *,
    timestamp_label: str = "",
    frame_index: int | None = None,
    extra_hud: list[str] | None = None,
) -> np.ndarray:
    """Return an annotated copy of a raw BGR frame (input is not modified)."""
    annotated = frame.copy()
    results = results or {}
    draw_zones(annotated, zones)
    for employee in employees:
        draw_employee(annotated, employee, results.get(int(employee.tracking_id)))
    counts = {"compliant": 0, "violation": 0, "inconclusive": 0}
    for result in results.values():
        counts[result.compliance_status] = counts.get(result.compliance_status, 0) + 1
    hud_lines = [f"time {timestamp_label}" if timestamp_label else "time --:--:--.---"]
    if frame_index is not None:
        hud_lines[0] += f"   frame {int(frame_index)}"
    hud_lines.append(
        f"employees {len(employees)}   compliant {counts['compliant']}   "
        f"violations {counts['violation']}   inconclusive {counts['inconclusive']}"
    )
    if extra_hud:
        hud_lines.extend(extra_hud)
    draw_hud(annotated, "PPE COMPLIANCE AI", hud_lines)
    return annotated
