"""Match VideoChat3 observations of a video against one SOP section.

``analyze_segment`` asks the model about one video segment. ``evaluate`` turns
the observations of all segments so far into one result per SOP check. Rules:

* An action that is not shown is NOT_VERIFIABLE, never NON_COMPLIANT.
* NON_COMPLIANT needs a visible deviation that survives a second, differently
  worded question - or two observed actions in the wrong order.
* Confidence is the model's own answer probability (uncalibrated), or ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from services.sop_catalog import SopCheck, SopSection

COMPLIANT, NON_COMPLIANT = "COMPLIANT", "NON_COMPLIANT"
NOT_VERIFIABLE, PENDING = "NOT_VERIFIABLE", "PENDING"
STATUSES = (COMPLIANT, NON_COMPLIANT, NOT_VERIFIABLE, PENDING)

SEEN_THRESHOLD = 0.70
DEVIATION_THRESHOLD = 0.80
CONFIRM_THRESHOLD = 0.70
NOT_SHOWN = "This is not shown, or cannot be seen clearly, in this clip."


@dataclass
class Observation:
    """Model answer for one check in one segment."""

    seen: float
    deviation: float = 0.0
    confirmed: float | None = None  # second opinion on the winning statement
    moment: float | None = None  # refined time inside the segment

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class SegmentResult:
    index: int
    start: float
    end: float
    activity: str
    people: int | None = None
    observations: dict[str, Observation] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index, "start_sec": round(self.start, 2), "end_sec": round(self.end, 2),
            "activity": self.activity, "people": self.people,
            "observations": {key: value.to_dict() for key, value in self.observations.items()},
        }


@dataclass
class CheckResult:
    check: SopCheck
    status: str
    reason: str
    observed: str | None = None
    timestamp: float | None = None
    end: float | None = None
    confidence: float | None = None
    source: str = "none"


# --------------------------------------------------------------------- questions
def _question(statements: Sequence[str]) -> tuple[str, int]:
    lines = "\n".join(f"{chr(65 + i)}. {text}" for i, text in enumerate(statements))
    return (
        f"Which statement matches what is actually visible in this video clip?\n{lines}\n"
        "Answer with the option's letter only.",
        len(statements),
    )


def _statements(check: SopCheck) -> list[str]:
    return [check.seen or ""] + ([check.deviation] if check.deviation else []) + [NOT_SHOWN]


def _yes_no(statement: str) -> tuple[str, int]:
    return (
        f'Look carefully at the video clip. Is the following clearly visible in it: "{statement}"\n'
        "A. No\nB. Yes\nAnswer with the option's letter only.",
        2,
    )


def analyze_segment(session: Any, section: SopSection, index: int, start: float, end: float) -> SegmentResult:
    """Ask VideoChat3 about one segment (``session`` is an open VideoSession)."""
    activity = session.generate(
        f"The video shows laboratory work: {section.scene}. In one or two short sentences, describe exactly what the "
        "person does with their hands in this clip. Mention only what is visible.",
        max_new_tokens=70,
    )
    visual = [check for check in section.checks if check.kind == "visual"]
    # Ask every question with two option orders to cancel letter-position bias.
    questions = [_question(_statements(c)) for c in visual] + [_question(_statements(c)[::-1]) for c in visual]
    questions.append(("How many people are visible in this video clip?\nA. None\nB. One\nC. Two or more\nAnswer with the option's letter only.", 3))
    answers = [choice.probabilities for choice in session.choose(questions)]
    people = max(range(3), key=lambda i: answers[-1][i])
    result = SegmentResult(index, start, end, activity, people)
    for i, check in enumerate(visual):
        mean = [(a + b) / 2 for a, b in zip(answers[i], answers[len(visual) + i][::-1])]
        result.observations[check.id] = Observation(mean[0], mean[1] if check.deviation else 0.0)

    # Second opinion + time refinement, only for claims that would count.
    pending: list[tuple[Observation, str]] = []
    for check in visual:
        obs = result.observations[check.id]
        if check.deviation and obs.deviation >= DEVIATION_THRESHOLD:
            pending.append((obs, check.deviation))
        elif obs.seen >= SEEN_THRESHOLD:
            pending.append((obs, check.seen or ""))
    if pending:
        clips = session.timestamps[::4][:6]
        followups = [_yes_no(text) for _obs, text in pending]
        if len(clips) > 1:
            times = "\n".join(f"{chr(65 + i)}. at about {t:.1f} seconds" for i, t in enumerate(clips))
            followups += [
                (f'At which time in the video is this most clearly visible: "{text}"\n{times}\nAnswer with the option\'s letter only.', len(clips))
                for _obs, text in pending
            ]
        replies = [choice.probabilities for choice in session.choose(followups)]
        for i, (obs, _text) in enumerate(pending):
            obs.confirmed = replies[i][1]
            if len(clips) > 1:
                row = replies[len(pending) + i]
                obs.moment = clips[max(range(len(clips)), key=row.__getitem__)]
            else:
                obs.moment = clips[0]
    return result


# -------------------------------------------------------------------- evaluation
def _deviation_confidence(obs: Observation) -> float | None:
    if obs.deviation >= DEVIATION_THRESHOLD and (obs.confirmed or 0.0) >= CONFIRM_THRESHOLD:
        return (obs.deviation + (obs.confirmed or 0.0)) / 2
    return None


def _seen_confidence(obs: Observation) -> float | None:
    if obs.deviation >= DEVIATION_THRESHOLD:
        return None
    if obs.seen >= SEEN_THRESHOLD and (obs.confirmed or 0.0) >= CONFIRM_THRESHOLD:
        return (obs.seen + (obs.confirmed or 0.0)) / 2
    return None


def _visual(check: SopCheck, segments: Sequence[SegmentResult], done: bool) -> CheckResult:
    seen: tuple[float, SegmentResult] | None = None
    deviation: tuple[float, SegmentResult] | None = None
    for segment in segments:
        obs = segment.observations.get(check.id)
        if obs is None:
            continue
        bad, good = _deviation_confidence(obs), _seen_confidence(obs)
        if bad is not None and (deviation is None or bad > deviation[0]):
            deviation = (bad, segment)
        if good is not None and (seen is None or good > seen[0]):
            seen = (good, segment)
    hit = deviation or seen
    if hit is None:
        if not done:
            return CheckResult(check, PENDING, "Analysis is still running.")
        return CheckResult(check, NOT_VERIFIABLE, "The required action was not clearly visible in the video.")
    confidence, segment = hit
    obs = segment.observations[check.id]
    status = NON_COMPLIANT if deviation else COMPLIANT
    reason = check.deviation if deviation else check.seen
    if segment.people and segment.people > 1:
        reason = f"{reason} Several people are visible; the video alone does not show which analyst this applies to."
    return CheckResult(
        check, status, reason or "", segment.activity,
        obs.moment if obs.moment is not None else segment.start, segment.end, round(confidence, 3), "visual",
    )


def _events(ids: Sequence[str], segments: Sequence[SegmentResult]) -> list[tuple[float, float, SegmentResult]]:
    """(time, confidence, segment) of every confirmed sighting of any of ``ids``."""
    found = []
    for segment in segments:
        for check_id in ids:
            obs = segment.observations.get(check_id)
            confidence = _seen_confidence(obs) if obs else None
            if confidence is not None:
                found.append((obs.moment if obs.moment is not None else segment.start, confidence, segment))
    return sorted(found, key=lambda item: item[0])


def _order(check: SopCheck, segments: Sequence[SegmentResult], done: bool) -> CheckResult:
    onsets = [(_events(group, segments) or [None])[0] for group in check.order]
    known = [(i, event) for i, event in enumerate(onsets) if event is not None]
    for (_i, first), (_j, second) in zip(known, known[1:]):
        if second[2].index < first[2].index:  # different segments: not a rounding artefact
            return CheckResult(
                check, NON_COMPLIANT,
                f"The later SOP step was first seen at {second[0]:.0f}s, before the earlier step at {first[0]:.0f}s.",
                f"First: {second[2].activity} Afterwards: {first[2].activity}",
                second[0], first[2].end, round(min(first[1], second[1]), 3), "visual",
            )
    if len(known) == len(onsets) and known:
        if any(a[1][2].index == b[1][2].index and a[1][0] >= b[1][0] for a, b in zip(known, known[1:])):
            return CheckResult(check, NOT_VERIFIABLE if done else PENDING, "The steps are too close together to establish their order.")
        return CheckResult(
            check, COMPLIANT, "The steps were seen in the required order.", known[-1][1][2].activity,
            known[0][1][0], known[-1][1][2].end, round(min(e[1] for _i, e in known), 3), "visual",
        )
    if not done:
        return CheckResult(check, PENDING, "Analysis is still running.")
    return CheckResult(check, NOT_VERIFIABLE, "Not all of the steps whose order matters were visible in the video.")


def _timing(check: SopCheck, segments: Sequence[SegmentResult], done: bool) -> CheckResult:
    assert check.timing is not None
    before, after, required = check.timing
    started = _events(before, segments)
    if started:
        last = started[-1]
        following = [event for event in _events(after, segments) if event[2].index > last[2].index]
        if following:
            elapsed = following[0][0] - last[0]
            if elapsed >= required:
                return CheckResult(
                    check, COMPLIANT, f"{elapsed / 60:.1f} min of recording between application and the next step (minimum {required / 60:.0f} min).",
                    following[0][2].activity, last[0], following[0][0], round(min(last[1], following[0][1]), 3), "visual",
                )
            if done:
                return CheckResult(
                    check, NOT_VERIFIABLE,
                    f"Only {elapsed / 60:.1f} min of recording lie between application and the next step (minimum {required / 60:.0f} min). "
                    "The recording may have been paused, so confirm the documented start and end times.",
                    following[0][2].activity, last[0], following[0][0],
                )
    if not done:
        return CheckResult(check, PENDING, "Analysis is still running.")
    return CheckResult(check, NOT_VERIFIABLE, "The start and end of the contact time are not both visible in the video.")


def evaluate(section: SopSection, segments: Sequence[SegmentResult], done: bool) -> list[CheckResult]:
    """Evaluate every check of ``section`` from the segments analyzed so far."""
    results: list[CheckResult] = []
    by_id: dict[str, CheckResult] = {}
    for check in section.checks:
        if check.kind == "external":
            result = CheckResult(check, NOT_VERIFIABLE, check.external_note or "Needs external confirmation.")
        elif check.kind == "order":
            result = _order(check, segments, done)
        elif check.kind == "timing":
            result = _timing(check, segments, done)
        else:
            result = _visual(check, segments, done)
            parent = by_id.get(check.depends_on or "")
            if parent is not None and parent.status in {NOT_VERIFIABLE, PENDING} and result.status in {COMPLIANT, NON_COMPLIANT}:
                result = CheckResult(
                    check, NOT_VERIFIABLE if done else PENDING,
                    f"Depends on '{parent.check.requirement}', which could not be verified.",
                )
        results.append(result)
        by_id[check.id] = result
    return results


def overall_status(statuses: Sequence[str]) -> str:
    if NON_COMPLIANT in statuses:
        return NON_COMPLIANT
    if PENDING in statuses:
        return PENDING
    if statuses and all(status == COMPLIANT for status in statuses):
        return COMPLIANT
    return NOT_VERIFIABLE


def summarize(statuses: Sequence[str]) -> str:
    counts = {status: list(statuses).count(status) for status in STATUSES}
    text = (
        f"{counts[COMPLIANT]} of {len(statuses)} SOP checks verified as compliant, {counts[NON_COMPLIANT]} violation(s), "
        f"{counts[NOT_VERIFIABLE]} not verifiable from the available evidence."
    )
    return text + (f" {counts[PENDING]} pending." if counts[PENDING] else "")
