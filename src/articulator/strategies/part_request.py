# SPDX-License-Identifier: GPL-3.0-or-later
"""What the user asks of one flexible part, checked before anything is planned. This module does not import orca."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..part_fit import Stretch
from ..parts import MIN_USABLE_LENGTH, Part
from ..plan import AXLE_ANGLES, JOINT_TYPES, MAX_CLEARANCE, MAX_MOTION, MIN_CLEARANCE, MIN_MOTION, Settings
from .manual import JointRequest, settings_for

SPACING_STEPS = (1.0, 1.35, 1.8)  # times the smallest distance the joint type allows: tight, normal, loose
RANGE_TOLERANCE = 0.1  # mm a stretch may reach past the usable range: the page rounds what it sends
LENGTH_NOISE = 1e-6  # mm

NO_STRETCH = "A flexible part needs at least one flexible stretch."
TOO_SHORT_STRETCH = f"A flexible stretch must be at least {MIN_USABLE_LENGTH:.0f} mm long."
OUT_OF_ORDER = "The flexible stretches of a part must be in order, with a rigid piece between them."
OUT_OF_RANGE = "A flexible stretch must lie where the part has room for joints."
NOT_A_DISTANCE = "The skipped and moved joints of a part must be distances along it in mm."
UNKNOWN_TYPE = "This joint type is not known."
UNKNOWN_SPACING = "The spacing must be tight, normal or loose."
MOTION_RANGE = f"The motion must be {MIN_MOTION:g} to {MAX_MOTION:g} degrees each way."
CLEARANCE_RANGE = f"The clearance must be {MIN_CLEARANCE:g} to {MAX_CLEARANCE:g} mm."
UNKNOWN_AXLE_ANGLE = "This axle angle is not offered."


class InvalidPart(ValueError):
    """A part request that cannot be planned; its text is for the user."""


@dataclass(frozen=True)
class PartRequest:
    """One flexible part. All distances are mm along the part's path."""
    part: Part
    stretches: tuple[Stretch, ...]  # where it bends, in order; the piece between two of them stays rigid
    joint_type: str
    spacing: float  # one of SPACING_STEPS
    skipped: tuple[float, ...] = ()  # the joint nearest to each is left out
    pinned: tuple[float, ...] = ()  # joints that stay exactly here; one outside every stretch waits until it is inside
    motion: float | None = None  # degrees each way; None takes the settings' value, as for the next two
    clearance: float | None = None  # mm
    axle_angle: float | None = None  # degrees
    number: int | None = None  # the part's number on the page; None takes its place in the list

    def __post_init__(self) -> None:
        # Plain floats, whatever the caller measured with: they end up in the messages to the page.
        for name in ("skipped", "pinned"):
            object.__setattr__(self, name, tuple(map(float, getattr(self, name))))
        problem = self._problem()
        if problem is not None:
            raise InvalidPart(problem)
        low, high = self.part.low, self.part.high
        object.__setattr__(self, "stretches", tuple((float(max(start, low)), float(min(end, high)))
                                                     for start, end in self.stretches))

    def _problem(self) -> str | None:
        if self.joint_type not in JOINT_TYPES:
            return UNKNOWN_TYPE
        if self.spacing not in SPACING_STEPS:
            return UNKNOWN_SPACING
        if not all(math.isfinite(distance) for distance in (*self.skipped, *self.pinned)):
            return NOT_A_DISTANCE
        return self._choice_problem() or self._stretch_problem()

    def _choice_problem(self) -> str | None:
        # Asked as "not inside" rather than "outside", so a value that is no number is refused too.
        if self.motion is not None and not MIN_MOTION <= self.motion <= MAX_MOTION:
            return MOTION_RANGE
        if self.clearance is not None and not MIN_CLEARANCE <= self.clearance <= MAX_CLEARANCE:
            return CLEARANCE_RANGE
        if self.axle_angle is not None and self.axle_angle not in AXLE_ANGLES:
            return UNKNOWN_AXLE_ANGLE
        return None

    def _stretch_problem(self) -> str | None:
        if not self.stretches:
            return NO_STRETCH
        # Asked as "not long enough" rather than "too short", so a distance that is no number is refused too.
        if not all(end - start >= MIN_USABLE_LENGTH - LENGTH_NOISE for start, end in self.stretches):
            return TOO_SHORT_STRETCH
        if not all(before[1] < after[0] for before, after in zip(self.stretches[:-1], self.stretches[1:])):
            return OUT_OF_ORDER
        low, high = self.part.low - RANGE_TOLERANCE, self.part.high + RANGE_TOLERANCE
        return None if low <= self.stretches[0][0] and self.stretches[-1][1] <= high else OUT_OF_RANGE

    def joint_at(self, place: tuple[float, float]) -> JointRequest:
        """The part's own choices as a request for one joint at a world x, y."""
        return JointRequest(*place, motion=self.motion, joint_type=self.joint_type, clearance=self.clearance,
                            axle_angle=self.axle_angle)

    def own_settings(self, settings: Settings) -> Settings:
        return settings_for(self.joint_at((0.0, 0.0)), settings)
