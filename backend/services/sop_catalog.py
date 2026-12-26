"""The attached SOP (Copilot_ProceduralStepBreakdown.pdf) as evaluable checks.

``requirement`` keeps the wording and ``step`` the numbering of the PDF. The
other fields only describe *how* a check can be evaluated:

``visual``    VideoChat3 is asked about it. ``seen`` states the correct action;
              ``deviation`` (when one is visually definable) the incorrect one.
              Without a ``deviation`` a check can never become NON_COMPLIANT from
              video alone: an action that is not shown is NOT_VERIFIABLE.
``order``     Decided from the timestamps of other observed checks.
``timing``    Decided from the time between two observed checks.
``external``  Not observable on camera (records, device state, identity). Never
              sent to the model; needs manual / system confirmation.

References inside the PDF to other SOPs (LAB-SOP-032840, API-CLEANING-..., CON-
TL-PRD-123353) are not expanded: their content is not part of the attachment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SOP_DOCUMENT = "Copilot_ProceduralStepBreakdown.pdf"


@dataclass(frozen=True)
class SopCheck:
    id: str
    step: str
    requirement: str
    kind: str  # visual | order | timing | external
    seen: str | None = None
    deviation: str | None = None
    prohibited: bool = False  # SOP answer "yes" is the error
    depends_on: str | None = None  # "If yes: ..." checks
    order: tuple[tuple[str, ...], ...] = ()  # groups that must occur in this order
    timing: tuple[tuple[str, ...], tuple[str, ...], float] | None = None  # (after, before, min seconds)
    external_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.id,
            "step_number": self.step,
            "requirement": self.requirement,
            "verification": self.kind,
            "can_detect_violation": self.kind in {"order"} or bool(self.deviation),
            "external_note": self.external_note,
        }


@dataclass(frozen=True)
class SopSection:
    id: str
    title: str
    scene: str
    checks: tuple[SopCheck, ...]

    @property
    def label(self) -> str:
        return f"Section {self.id} - {self.title}"

    def check(self, check_id: str) -> SopCheck:
        return next(c for c in self.checks if c.id == check_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "label": self.label,
            "document": SOP_DOCUMENT,
            "checks": [c.to_dict() for c in self.checks],
        }


def _ext(cid: str, step: str, requirement: str, note: str) -> SopCheck:
    return SopCheck(cid, step, requirement, "external", external_note=note)


def _vis(cid: str, step: str, requirement: str, seen: str, deviation: str | None = None, **kw: Any) -> SopCheck:
    return SopCheck(cid, step, requirement, "visual", seen=seen, deviation=deviation, **kw)


_RECORD = "Written record: confirm against the Appendix data sheet or logbook."
_DEVICE = "Device state: confirm from the device display or system telemetry."

# ---------------------------------------------------------------------- Section A
_SPRAY = (
    ("back", "back panel", "the back wall of the cabinet", "from the top down to the bottom", "from the bottom up to the top", "top to bottom motion"),
    ("left", "left side panel", "the left side wall of the cabinet", "from the back towards the front opening", "from the front opening towards the back", "back to front motion"),
    ("right", "right side panel", "the right side wall of the cabinet", "from the back towards the front opening", "from the front opening towards the back", "back to front motion"),
    ("bottom", "bottom panel", "the flat work surface (floor) of the cabinet", "from the back towards the front opening", "from the front opening towards the back", "back to front motion"),
    ("grill", "grill", "the perforated front grill of the cabinet", "in one straight line along the grill", None, "linearly over grill"),
    ("sash", "sash", "the glass sash (front window) of the cabinet", "from the top down to the bottom", "from the bottom up to the top", "top to bottom motion"),
)
_WIPE = (
    ("top", "Top of BSC", "top of BSC", "the ceiling (top) of the cabinet", "from the back towards the front opening", "from the front opening towards the back", "back to front"),
    ("back", "Back of BSC", "back of BSC", "the back wall of the cabinet", "from the top down to the bottom", "from the bottom up to the top", "top to bottom"),
    ("left", "Left panel of BSC", "left panel of BSC", "the left side wall of the cabinet", "from the back towards the front opening", "from the front opening towards the back", "back to front"),
    ("right", "Right panel of BSC", "right panel of BSC", "the right side wall of the cabinet", "from the back towards the front opening", "from the front opening towards the back", "back to front"),
    ("bottom", "Bottom of BSC", "bottom of BSC", "the flat work surface (floor) of the cabinet", "from the back towards the front opening", "from the front opening towards the back", "back to front"),
    ("sash", "Sash", "sash", "the glass sash (front window) of the cabinet", "from the top down to the bottom", "from the bottom up to the top", "top to bottom"),
)


def _section_a() -> tuple[SopCheck, ...]:
    checks = [
        _ext("A1.device", "1", "Ensure device is on and the Copilot interface is active.", _DEVICE),
        _ext("A1.sensor", "1", "Confirm sensor initialization is complete.", _DEVICE),
        _ext("A1.uvc", "1", "Confirm UVC disinfection is off.", _DEVICE),
        _ext("A2.blower", "2", "Verify BSC blower switch is ON.", _DEVICE),
        _ext("A2.alarm", "2", "Confirm the cabinet airflow/sash alarm shows normal (non-alarm) status per the unit's display.", _DEVICE),
        _vis("A3.gloves", "3", "Sterile gloves donned?",
             "The person is wearing gloves on their hands.",
             "The person is working at the cabinet with bare, ungloved hands."),
        _vis("A3.glasses", "3", "Safety glasses donned?",
             "The person is wearing safety glasses over their eyes.",
             "The person's face is visible and they are not wearing any safety glasses."),
        _vis("A3.sleeves", "3", "Sterile sleeve covers donned?",
             "The person is wearing white disposable sleeve covers over the forearms, on top of the coat sleeves.",
             "The person's forearms are visible inside the cabinet without any sleeve covers."),
        _vis("A3.sanitized", "3", "Gloves and sleeve covers sanitized before entering BSC?",
             "The person sprays or rubs sanitizer onto their own gloved hands and sleeves."),
        _ext("A4.record", "4", "Record start date/time and analyst ID in the Appendix data sheet.", _RECORD),
        _vis("A5a.agent", "5a", "Is the correct sanitizing agent being used (IPA)?",
             "A bottle with a readable label saying isopropyl alcohol or IPA is shown to the camera.",
             external_note="A bottle's look does not prove its contents. Confirm the agent and concentration from the label."),
    ]
    for key, panel, where, good, bad, motion in _SPRAY:
        cid = f"A5a.spray_{key}"
        checks.append(_vis(cid, "5a", f"IPA sprayed on {panel}?", f"The person sprays liquid from a spray bottle onto {where}."))
        checks.append(_vis(
            f"{cid}_dir", "5a",
            f"If yes: IPA sprayed {motion}?" if key == "grill" else f"If yes: IPA sprayed in {motion}?",
            f"The person moves the spray bottle {good} while spraying {where}.",
            f"The person moves the spray bottle {bad} while spraying {where}." if bad else None,
            depends_on=cid,
        ))
    checks.append(_vis("A5a.hepa", "5a", "Do not spray HEPA diffuser.",
                       "The person sprays only the walls, work surface, grill or sash, and not the ceiling.",
                       "The person points the spray bottle up and sprays the perforated ceiling (HEPA diffuser) of the cabinet.",
                       prohibited=True))
    sprays = tuple(f"A5a.spray_{s[0]}" for s in _SPRAY)
    wipes = tuple(f"A5c.wipe_{w[0]}" for w in _WIPE)
    checks.append(SopCheck(
        "A5b.contact", "5b", "Approved contact time for IPA met (10 mins)?", "timing",
        timing=(sprays, wipes, 600.0),
        external_note="10 min for 70% IPA; 5 min for 1% bleach; 30 min for Spor-Klenz. Needs an uninterrupted recording or recorded start/end times.",
    ))
    for key, title, panel, where, good, bad, motion in _WIPE:
        cid = f"A5c.wipe_{key}"
        checks.append(_vis(cid, "5c", f"{title} wiped?", f"The person wipes {where} with a wipe or a mop tool."))
        checks.append(_vis(
            f"{cid}_dir", "5c",
            "If sash wiped: was sash wiped top to bottom?" if key == "sash" else f"If {panel} wiped: Was {panel} wiped {motion}?",
            f"The person moves the wipe {good} while wiping {where}.",
            f"The person moves the wipe {bad} while wiping {where}.",
            depends_on=cid,
        ))
    checks += [
        SopCheck("A5c.order", "5c",
                 "Were the panels wiped in the correct order? (Top → Back → Sides → Work Tray/Grill → Sash (both sides))",
                 "order",
                 order=(("A5c.wipe_top",), ("A5c.wipe_back",), ("A5c.wipe_left", "A5c.wipe_right"), ("A5c.wipe_bottom",), ("A5c.wipe_sash",))),
        _ext("A6.document", "6", "Document all Copilot prompts, corrections, and missed-step alerts in the Appendix data sheet.", _RECORD),
        _ext("A7.airflow", "7", "Confirm BSC airflow was not inadvertently shut off. Record end date/time.", _DEVICE),
        _ext("A8.logbook", "8", "Record the sanitization in the appropriate logbook or other relevant data system and appendix data sheet.", _RECORD),
    ]
    return tuple(checks)


# ---------------------------------------------------------------------- Section B
def _section_b() -> tuple[SopCheck, ...]:
    return (
        _ext("B9.copilot", "9", "Verify Copilot is active. Record start date/time and analyst ID in the Appendix data sheet.", _DEVICE),
        _ext("B10.weekly", "10", "Confirm manifold weekly sanitization is current. Record manifold tag number and weekly expiration in data sheet.", _RECORD),
        _ext("B11.daily", "11", "Verify daily BSC sanitization has been completed and BSC daily expiration is current.", _RECORD),
        _vis("B12.separate", "12", "Begin with all manifold components and tubing separate.",
             "The black tubing lies loose on the cart and is not yet connected to the metal manifold."),
        _vis("B12.t1_manifold", "12", "Has one end of the first tube been connected to the tubing adapter on the side of the manifold?",
             "The person pushes the end of a black tube onto the side of the metal manifold inside the cabinet."),
        _vis("B12.t1_waste", "12", "Has the other end of the first tube been connected to the appropriate adapter in the cap of the waste collection container?",
             "The person connects a black tube to the cap of the waste collection bottle."),
        _vis("B12.t2_waste", "12", "Has one end of the second tube been connected to the appropriate adapter in the cap of the waste collection container?",
             "The person connects a second black tube to the cap of the waste collection bottle, which already has one tube attached."),
        _vis("B12.t2_vacuum", "12", "Has the other end of the second tube been connected to the vacuum port inside the BSC?",
             "The person connects a black tube to the vacuum port or valve on the wall inside the cabinet."),
        _vis("B12.filter", "12", "Does the second tube contain the filter?",
             "A round in-line filter is visible in the middle of a black tube."),
        _vis("B13.closed", "13", "Are all stopcocks closed?",
             "The person turns the small blue stopcock valves on the manifold."
             , external_note="The open/closed angle of each stopcock must be confirmed at the manifold."),
        _vis("B13.vacuum", "13", "BSC vacuum pressure turned on.",
             "The person turns the vacuum valve handle on the wall of the cabinet."),
        SopCheck("B13.order", "13", "Only after stopcocks are closed: has the BSC vacuum pressure been turned on?", "order",
                 order=(("B13.closed",), ("B13.vacuum",))),
        _vis("B14.agent", "14", "Is the correct sanitizing agent (IPA) being used?",
             "A bottle with a readable label saying isopropyl alcohol or IPA is shown to the camera.",
             external_note="A bottle's look does not prove its contents. Confirm the agent and concentration from the label."),
        _vis("B14.tubing", "14", "Has the tubing been sprayed with IPA?", "The person sprays liquid from a spray bottle onto the black tubing."),
        _vis("B14.manifold", "14", "Has the manifold been sprayed with IPA?", "The person sprays liquid from a spray bottle onto the metal manifold."),
        _vis("B14.ports", "14", "Have all three port positions been filled with IPA?", "The person pours or sprays liquid into the three upright ports of the manifold."),
        SopCheck("B15.contact", "15", "Has the required contact time been allowed (10 mins)?", "timing",
                 timing=(("B14.ports", "B14.manifold", "B14.tubing"), ("B16.open", "B16.flush"), 600.0),
                 external_note="Minimum 10 minutes for IPA. Needs an uninterrupted recording or documented start and end times."),
        _vis("B16.open", "16", "Have all stopcocks been opened?", "The person opens the blue stopcock valves and liquid drains out of the manifold ports.",
             external_note="The open/closed angle of each stopcock must be confirmed at the manifold."),
        _vis("B16.flush", "16", "Have all ports been flushed with sterile water?", "The person pours water from a bottle into the manifold ports to flush them.",
             external_note="The volume (approximately 1 L) and the identity of the water must be confirmed externally."),
        _vis("B16.close", "16", "If yes: have all stopcocks been closed?", "After flushing, the person turns the blue stopcock valves closed again.",
             depends_on="B16.flush"),
        _ext("B17.document", "17", "Document all Copilot prompts, corrections, and missed-step alerts in the Appendix data sheet.", _RECORD),
        _ext("B18.record", "18", "Record sanitization in the appropriate logbook or other relevant data system. Record end date/time in the Appendix data sheet.", _RECORD),
    )


# ---------------------------------------------------------------------- Section C
def _section_c() -> tuple[SopCheck, ...]:
    return (
        _ext("C1.copilot", "1", "Confirm Copilot module is active. Record start date/time and analyst ID in the Appendix data sheet.", _DEVICE),
        _vis("C3.gloves", "3", "Have sterile gloves been obtained?", "A sealed plastic packet containing gloves is on the table or in the person's hands."),
        _vis("C3.sleeves", "3", "Have sterile sleeve covers been obtained?", "A packet of white disposable sleeve covers is on the table or in the person's hands."),
        _vis("C3.ipa", "3", "Has 70% IPA been obtained?", "A white spray bottle is standing on the table or is held by the person.",
             external_note="A spray bottle alone does not prove 70% IPA. Confirm the agent and concentration from the label."),
        _ext("C3.expiry", "3", "Confirm gloves and sleeve covers are within expiry and the correct size.", "Confirm the expiry date and size printed on each package."),
        _vis("C3.package", "3", "Has the glove packaging been examined for damage?", "The person holds up a glove packet and turns it over to look at both sides."),
        _vis("C3.sanitized", "3", "Have hands been sanitized before gloving?",
             "The person rubs their bare hands together to spread hand sanitizer."),
        _vis("C3.jewelry", "3", "Has jewelry been removed before gloving?", "The person takes off a ring, watch or bracelet.",
             "A ring, watch or bracelet is clearly visible on the person's bare hand or wrist."),
        SopCheck("C3.sanitize_order", "3", "Sanitize hands before donning.", "order",
                 order=(("C3.sanitized",), ("C4.first_glove",))),
        _vis("C4.sleeves_on", "4(1)", "Have both sleeve covers been donned?", "The person pulls a loose white sleeve cover up over their forearm."),
        _vis("C4.sleeves_over", "4(1)", "Are sleeve covers over gown sleeves?", "A white sleeve cover is worn over the outside of the coat sleeve."),
        _vis("C4.sleeves_touch", "4(1)", "Were the sleeve covers touched on the outer surface?",
             "The person handles a sleeve cover only from its inside while putting it on.",
             "The person grips the outside surface of a sleeve cover with a bare hand while putting it on.", prohibited=True,
             depends_on="C4.sleeves_on"),
        SopCheck("C4.sleeve_order", "4", "(1) Don sterile sleeve covers, then (2) apply the first glove to the first hand.", "order",
                 order=(("C4.sleeves_on",), ("C4.first_glove",))),
        _vis("C4.first_glove", "4(2)", "Has the first glove been applied?", "The person pulls a glove onto a bare hand while the other hand is still bare."),
        _vis("C4.first_touch", "4(2)", "Was the outside surface of the glove touched by an ungloved hand during application?",
             "The bare hand touches only the folded inner cuff of the glove while pulling it on.",
             "The bare hand touches the outside palm or fingers of the glove while pulling it on.", prohibited=True, depends_on="C4.first_glove"),
        _vis("C4.second_open", "4(3)", "Has the second glove been opened with the gloved hand?", "The person uses a hand that is already gloved to pick up and open the second glove."),
        _vis("C4.wrap", "4(3)", "Has the plastic wrapping been discarded with the ungloved hand?",
             "The person throws the plastic wrapping away using the hand without a glove.",
             "The person throws the plastic wrapping away using a gloved hand."),
        _vis("C4.second_glove", "4(4)", "Has the second glove been applied?", "The person, with one hand already gloved, pulls a second glove onto the other hand."),
        _vis("C4.second_touch", "4(4)", "Was the outside surface of the glove touched by an ungloved hand?",
             "Only the gloved hand touches the outside of the second glove.",
             "A bare hand touches the outside of the second glove.", prohibited=True, depends_on="C4.second_glove"),
        _vis("C4.cuffs", "4(5)", "Have both gloves been pulled over sleeve covers?", "The glove cuffs are pulled over the ends of the sleeve covers.",
             "The sleeve covers lie on top of the glove cuffs, so the gloves are underneath the sleeve covers."),
        _vis("C4.inside", "4(5)", "Was the inside of either glove touched?",
             "The person adjusts the gloves by touching only their outside surface.",
             "The person puts gloved fingers inside a glove and touches its inner surface.", prohibited=True, depends_on="C4.second_glove"),
        _vis("C4.sanitized", "4(5)", "Have the gloved hands been sanitized?", "The person, wearing gloves, sprays or rubs sanitizer onto the gloved hands."),
        _ext("C5.document", "5", "Document all Copilot alerts in the Appendix data sheet.", _RECORD),
        _ext("C6.record", "6", "Record completion in the appropriate logbook or other relevant data system. Record end date/time in the Appendix data sheet.", _RECORD),
    )


SECTIONS: dict[str, SopSection] = {
    "A": SopSection("A", "BSC Cleaning / Disinfection", "cleaning a biosafety cabinet", _section_a()),
    "B": SopSection("B", "Vacuum Filtration Manifold Setup/Assembly and Cleaning", "assembling or cleaning a vacuum filtration manifold in a biosafety cabinet", _section_b()),
    "C": SopSection("C", "Sterile Gloving", "putting on sterile gloves and sleeve covers", _section_c()),
}


def get_section(section_id: str) -> SopSection:
    key = str(section_id or "").strip().upper()
    if key not in SECTIONS:
        raise ValueError(f"Unknown SOP section '{section_id}'. Use one of: {', '.join(SECTIONS)}")
    return SECTIONS[key]
