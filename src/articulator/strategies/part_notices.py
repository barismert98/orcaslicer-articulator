# SPDX-License-Identifier: GPL-3.0-or-later
"""What the user is told about a flexible part: the notice about a piece that stays rigid, and the reasons
a plan from parts cannot be created. This module does not import orca.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ..joint_spread import Spot
from ..part_fit import RAISED, TOO_LOW, TOO_NARROW, PartFit, Stretch, length_with_problem, smallest_reading
from ..plan import BALL_TYPE, HINGE_TYPE, HORIZONTAL_HINGE_TYPE, MAX_PART_JOINTS, Message, Settings
from ..section_joints import smallest_body
from .part_request import PartRequest

SHAPE = "shape"  # wide and tall enough, but the joint type does not work with the body's shape
NO_ROOM = "no_room"  # a joint would fit, but another one is in its way
LEFT_OUT = "left_out"  # the same for a joint the user moved
REASONS = (TOO_NARROW, TOO_LOW, RAISED, SHAPE, NO_ROOM, LEFT_OUT)  # of two that cost as many joints, the first is told
SIZE_DECIMALS = 10  # steps per mm that a size is shown in
SIZE_NOISE = 1e-3  # of a step; sizes read from a mesh are float32
SHOWN_AT_LEAST = 1.0  # mm

TYPE_NAMES = {HINGE_TYPE: "vertical hinge", HORIZONTAL_HINGE_TYPE: "horizontal hinge", BALL_TYPE: "ball joint"}
NO_FLEXIBLE_PART = "No part is flexible, so make at least one part flexible."


@dataclass(frozen=True)
class Dropped:
    """A spot where a joint was wanted and none has a place."""
    spot: Spot
    beside_joint: bool  # whether one would have, without the joints placed before it


@dataclass(frozen=True)
class PartNotice:
    code: str  # one of REASONS
    text: str
    rigid: float  # mm of the flexible stretches that stay rigid, for any reason
    actual: float | None  # mm, the body's smallest width (too_narrow) or height (too_low) there
    needed: float | None  # mm, what the joint type's smallest size needs


def notice_about(number: int, request: PartRequest, settings: Settings, fit: PartFit,
                 dropped: Sequence[Dropped], placed: Sequence[float]) -> PartNotice | None:
    """One notice per part, for the reason that cost it the most joints; None when every joint has its place.
    `placed` is where the part's other joints are, in mm along its path."""
    if not dropped:
        return None
    reasons = [_reason(missing, fit) for missing in dropped]
    counts = Counter(reasons)
    code = max(REASONS, key=lambda reason: counts[reason])
    bent = [_bent_by(distance, request, fit) for distance in placed]
    lost_elsewhere = sum(_length_outside(missing.spot.cell, bent) for missing in dropped
                         if fit.problem_at(missing.spot.distance) is None)
    whole = sum(end - start for start, end in request.stretches)
    rigid = min(whole, length_with_problem(fit, request.stretches) + lost_elsewhere)
    actual, needed = _sizes(code, request, settings, fit)
    text = _notice_text(number, code, rigid, actual, needed, settings.joint_type)
    return PartNotice(code, text, rigid, actual, needed)


def _reason(missing: Dropped, fit: PartFit) -> str:
    problem = fit.problem_at(missing.spot.distance)
    if problem is not None:
        return problem
    if not missing.beside_joint:
        return SHAPE
    return LEFT_OUT if missing.spot.pinned else NO_ROOM


def _bent_by(distance: float, request: PartRequest, fit: PartFit) -> Stretch:
    """The piece of the part that a joint here makes flexible."""
    reach = request.spacing * fit.smallest_room(distance) / 2
    return distance - reach, distance + reach


def _length_outside(piece: Stretch, others: Sequence[Stretch]) -> float:
    """mm of the piece that lie in none of the others, which are in order."""
    outside, done = 0.0, piece[0]
    for start, end in others:
        outside += max(0.0, min(start, piece[1]) - done)
        done = max(done, end)
    return outside + max(0.0, piece[1] - done)


def _sizes(code: str, request: PartRequest, settings: Settings, fit: PartFit) -> tuple[float | None, float | None]:
    needed_width, needed_height = smallest_body(settings)
    if code == TOO_NARROW:
        return smallest_reading(request.part.widths, fit, code), needed_width
    if code == TOO_LOW:
        return smallest_reading(request.part.heights, fit, code), needed_height
    return None, None


def _notice_text(number: int, code: str, rigid: float, actual: float | None, needed: float | None, joint_type: str) -> str:
    if code == LEFT_OUT:
        return f"Part {number}: a joint you moved is left out, because another joint is in its way."
    start = f"Part {number}: {max(rigid, SHOWN_AT_LEAST):.0f} mm stays rigid"
    if code == RAISED:
        return f"{start}, because it does not touch the plate."
    if code == SHAPE:
        return f"{start}, because the {TYPE_NAMES[joint_type]} does not work with the shape here."
    if actual is None or needed is None:
        return f"{start}, because no joint has room there."
    measure = "wide" if code == TOO_NARROW else "tall"
    return f"{start}, {_rounded_down(actual):g} mm {measure}, needs {_rounded_up(needed):g} mm."


def _rounded_down(size: float) -> float:
    """So that a body just too small never reads as large as what it needs."""
    return math.floor(size * SIZE_DECIMALS + SIZE_NOISE) / SIZE_DECIMALS


def _rounded_up(size: float) -> float:
    return math.ceil(size * SIZE_DECIMALS - SIZE_NOISE) / SIZE_DECIMALS


def no_flexible_part_stop() -> Message:
    return Message("no_flexible_part", NO_FLEXIBLE_PART)


def part_without_joint_stop(number: int) -> Message:
    return Message("part_without_joint", f"No joint fits in part {number}, so make it rigid or change it.")


def part_all_skipped_stop(number: int) -> Message:
    return Message("part_all_skipped", f"Every joint of part {number} is left out, so bring one back or make the part rigid.")


def too_many_joints_stop() -> Message:
    return Message("too_many_joints", f"These parts need more than {MAX_PART_JOINTS} joints, so choose a looser spacing "
                                      "or make a part rigid.")


def motion_warning(number: int, motion: float) -> Message:
    return Message("motion_limited", f"Part {number} bends at most {motion:g} degrees each way at its smallest joint.")
