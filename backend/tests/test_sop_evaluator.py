"""SOP decision rules: only visible evidence may produce COMPLIANT / NON_COMPLIANT."""

from __future__ import annotations

import pytest

from services import sop_evaluator as ev
from services.sop_catalog import SECTIONS, get_section
from services.sop_evaluator import Observation, SegmentResult


def seg(index: int, **observations: Observation) -> SegmentResult:
    named = {key.replace("__", "."): value for key, value in observations.items()}
    return SegmentResult(index, index * 10.0, index * 10.0 + 10, f"activity {index}", 1, named)


def yes(moment: float) -> Observation:
    return Observation(seen=0.95, confirmed=0.9, moment=moment)


def result(section: str, segments, check_id: str, done: bool = True):
    return next(r for r in ev.evaluate(get_section(section), segments, done) if r.check.id == check_id)


def test_catalog_is_consistent():
    for section in SECTIONS.values():
        ids = [c.id for c in section.checks]
        assert len(ids) == len(set(ids))
        for check in section.checks:
            refs = [i for group in check.order for i in group] + list(sum((check.timing or ((), ()))[:2], ()))
            refs += [check.depends_on] if check.depends_on else []
            assert set(refs) <= set(ids)
            assert (check.seen is not None) == (check.kind == "visual")
    with pytest.raises(ValueError):
        get_section("D")


def test_nothing_seen_is_not_verifiable_never_a_violation():
    segments = [SegmentResult(0, 0, 10, "an empty room", 0, {c.id: Observation(0.05, 0.05) for c in get_section("C").checks})]
    results = ev.evaluate(get_section("C"), segments, True)
    assert {r.status for r in results} == {ev.NOT_VERIFIABLE}
    assert all(r.confidence is None for r in results)


def test_checks_are_pending_until_the_video_is_finished():
    assert result("C", [seg(0)], "C4.first_glove", done=False).status == ev.PENDING


def test_seen_action_is_compliant_with_timestamp_and_model_confidence():
    r = result("C", [seg(0), seg(1, C4__first_glove=yes(12.0))], "C4.first_glove")
    assert (r.status, r.timestamp, r.source) == (ev.COMPLIANT, 12.0, "visual")
    assert r.confidence == pytest.approx(0.925)


def test_unconfirmed_deviation_is_not_reported():
    weak = Observation(seen=0.02, deviation=0.97, confirmed=0.3, moment=3.0)
    strong = Observation(seen=0.02, deviation=0.97, confirmed=0.9, moment=3.0)
    assert result("A", [seg(0, A3__glasses=weak)], "A3.glasses").status == ev.NOT_VERIFIABLE
    assert result("A", [seg(0, A3__glasses=strong)], "A3.glasses").status == ev.NON_COMPLIANT


def test_dependent_check_needs_its_parent():
    touch = Observation(seen=0.0, deviation=0.95, confirmed=0.95, moment=15.0)
    assert result("C", [seg(1, C4__first_touch=touch)], "C4.first_touch").status == ev.NOT_VERIFIABLE
    both = [seg(1, C4__first_touch=touch, C4__first_glove=yes(12.0))]
    assert result("C", both, "C4.first_touch").status == ev.NON_COMPLIANT


def test_wrong_order_is_a_violation_and_right_order_is_not():
    gloves_first = [seg(0, C4__first_glove=yes(5.0)), seg(3, C4__sleeves_on=yes(35.0))]
    r = result("C", gloves_first, "C4.sleeve_order")
    assert (r.status, r.timestamp) == (ev.NON_COMPLIANT, 5.0)
    sleeves_first = [seg(0, C4__sleeves_on=yes(5.0)), seg(3, C4__first_glove=yes(35.0))]
    assert result("C", sleeves_first, "C4.sleeve_order").status == ev.COMPLIANT


def test_order_is_undecided_inside_one_segment_or_with_missing_steps():
    same = [seg(0, C4__first_glove=yes(3.0), C4__sleeves_on=yes(6.0))]
    assert result("C", same, "C4.sleeve_order").status == ev.NOT_VERIFIABLE
    assert result("C", [seg(0, C4__first_glove=yes(3.0))], "C4.sleeve_order").status == ev.NOT_VERIFIABLE


def test_contact_time():
    spray, wipe = {"A5a__spray_back": yes(5.0)}, {"A5c__wipe_back": yes(65.0)}
    short = result("A", [seg(0, **spray), seg(6, **wipe)], "A5b.contact")
    assert short.status == ev.NOT_VERIFIABLE and "paused" in short.reason
    long_wipe = {"A5c__wipe_back": yes(705.0)}
    assert result("A", [seg(0, **spray), seg(70, **long_wipe)], "A5b.contact").status == ev.COMPLIANT


def test_external_checks_are_never_decided_by_the_model():
    assert result("A", [seg(0, A2__blower=yes(1.0))], "A2.blower").status == ev.NOT_VERIFIABLE


def test_overall_status():
    assert ev.overall_status([ev.COMPLIANT, ev.NON_COMPLIANT, ev.PENDING]) == ev.NON_COMPLIANT
    assert ev.overall_status([ev.COMPLIANT, ev.NOT_VERIFIABLE]) == ev.NOT_VERIFIABLE
    assert ev.overall_status([ev.COMPLIANT]) == ev.COMPLIANT
