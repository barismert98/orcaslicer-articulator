# SPDX-License-Identifier: GPL-3.0-or-later
"""Puts the part list of a page request on the object at the scale asked for, and translates what a plan says
back. This module does not import orca.

The page knows one measure along a part: mm on the object as it stands on the plate. Planning knows mm on the
body it plans, which is larger when a scale is asked for.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .builder import Cancelled
from .kept_object import Body, KeptObject
from .page_values import InvalidRequest
from .part_fields import AskedPart, about_part, marks_text
from .parts import Part
from .strategies.part_request import RANGE_TOLERANCE, InvalidPart, PartRequest

Clearances = Mapping[str, float]  # what each joint type starts from, in mm


@dataclass(frozen=True)
class PlacedPart:
    """A part of the list on the body it is planned on."""
    original: Part
    request: PartRequest

    @property
    def number(self) -> int:
        return self.request.number

    @property
    def growth(self) -> float:
        return growth_of(self.original, self.request.part)

    def on_object(self, distances: Sequence[float]) -> list[float]:
        return [distance / self.growth for distance in distances]


def growth_of(original: Part, scaled: Part) -> float:
    return scaled.length / original.length


def original_parts(kept: KeptObject, asked: Sequence[AskedPart], wanted: Callable[[], bool]) -> list[Part]:
    """The parts the list is about, on the object's own size. Raises Cancelled when the answer is no longer
    `wanted`: each new drawn path is read along the body."""
    parts = []
    for part in asked:
        if not wanted():
            raise Cancelled()
        parts.append(_original_part(kept, part))
    return parts


def _original_part(kept: KeptObject, asked: AskedPart) -> Part:
    if asked.points is None:
        if asked.number > len(kept.parts):
            raise InvalidRequest(f"This model has no part {asked.number}.")
        return kept.parts[asked.number - 1]
    check_drawn_number(kept, asked.number)
    part = kept.drawn(asked.points)
    if isinstance(part, str):
        raise about_part(asked.number, part)
    return part


def check_drawn_number(kept: KeptObject, number: int) -> None:
    if number <= len(kept.parts):
        raise InvalidRequest(f"Part {number} is already a part of the model, so a drawn part needs another number.")


def placed_parts(body: Body, originals: Sequence[Part], asked: Sequence[AskedPart],
                 clearances: Clearances) -> list[PlacedPart]:
    """`clearances` fills in for a part that brings none of its own; empty leaves that to the settings."""
    return [PlacedPart(original, _request(body.part(original), original, part, clearances))
            for original, part in zip(originals, asked, strict=True)]


def _request(scaled: Part, original: Part, asked: AskedPart, clearances: Clearances) -> PartRequest:
    growth = growth_of(original, scaled)
    clearance = clearances.get(asked.joint_type) if asked.clearance is None else asked.clearance
    try:
        return PartRequest(
            part=scaled, number=asked.number, joint_type=asked.joint_type, spacing=asked.spacing,
            stretches=tuple((_trimmed(start, original) * growth, _trimmed(end, original) * growth)
                            for start, end in asked.stretches),
            skipped=_grown_marks(asked.skipped, "skipped", original, growth, asked.number),
            pinned=_grown_marks(asked.pinned, "moved", original, growth, asked.number),
            motion=asked.motion, clearance=clearance, axle_angle=asked.axle_angle)
    except InvalidPart as problem:
        raise about_part(asked.number, str(problem)) from problem


def _trimmed(distance: float, part: Part) -> float:
    """What the page rounded past an end is put back on it, before a scale makes it look like a mistake."""
    for end in (part.low, part.high):
        if abs(distance - end) <= RANGE_TOLERANCE:
            return end
    return distance


def _grown_marks(distances: Sequence[float], word: str, original: Part, growth: float, number: int) -> tuple[float, ...]:
    if not all(-RANGE_TOLERANCE <= distance <= original.length + RANGE_TOLERANCE for distance in distances):
        raise about_part(number, marks_text(word))
    return tuple(distance * growth for distance in distances)
