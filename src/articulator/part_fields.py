# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads the part list of a page request field by field, with a text for each mistake.

Nothing here knows the object: whether a part exists and has room for what is asked is checked when the list is
put on the body (part_list.py). This module does not import orca.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .page_values import InvalidRequest, is_integer, is_number_within, real_number
from .plan import AXLE_ANGLES, JOINT_TYPES, MAX_CLEARANCE, MAX_MOTION, MAX_PART_JOINTS, MIN_CLEARANCE, MIN_MOTION
from .strategies.part_fixes import MAX_SCALE, UNSCALED
from .strategies.part_request import SPACING_STEPS, UNKNOWN_SPACING

MAX_PARTS = MAX_PART_JOINTS  # each needs a joint
MAX_STRETCHES = MAX_PART_JOINTS
MAX_MARKS = 256  # skipped or moved joints of one part; those left out do not count as joints
MAX_PART_NUMBER = 999
MAX_DRAWN_POINTS = 2000
MAX_DRAWN_LENGTH = 5000.0  # mm; checking that a path does not cross itself takes the square of its length
LARGEST_DISTANCE = 1e6  # mm; a number beyond it is a mistake, whatever the object
PAIR = 2

PART_LIST = f"The part list must hold 0 to {MAX_PARTS} parts."
PART_NUMBER = f"The number of a part must be a whole number from 1 to {MAX_PART_NUMBER}."
STRETCHES = f"The flexible stretches must be pairs of distances in mm, at most {MAX_STRETCHES} of them."
UNREADABLE_PATH = "The path could not be read, so please draw it again."
TOO_MANY_POINTS = f"The path has too many points: at most {MAX_DRAWN_POINTS} can be used."
TOO_LONG = f"The path is too long: draw at most {MAX_DRAWN_LENGTH:.0f} mm."

Points = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class AskedPart:
    """One flexible part as the page asks for it. Distances are mm along the path on the object's own size."""
    number: int
    points: Points | None  # the path the user drew; None for one of the object's own parts
    stretches: tuple[tuple[float, float], ...]
    joint_type: str
    spacing: float
    skipped: tuple[float, ...]
    pinned: tuple[float, ...]
    motion: float | None
    clearance: float | None
    axle_angle: float | None


def about_part(number: int, text: str) -> InvalidRequest:
    return InvalidRequest(f"Part {number}: {text}")


def read_scale(value) -> float:
    return float(UNSCALED) if value is None else real_number(value, UNSCALED, MAX_SCALE, "The scale", "percent")


def read_part_number(value) -> int:
    if not is_integer(value) or not 1 <= value <= MAX_PART_NUMBER:
        raise InvalidRequest(PART_NUMBER)
    return value


def read_parts(value) -> list[AskedPart]:
    """The parts in the order they are planned in: drawn ones first, since the earlier part wins a place."""
    if not isinstance(value, list) or len(value) > MAX_PARTS or not all(isinstance(part, dict) for part in value):
        raise InvalidRequest(PART_LIST)
    parts: list[AskedPart] = []
    for fields in value:
        part = _read_part(fields)
        if any(part.number == other.number for other in parts):
            raise InvalidRequest(f"Part {part.number} is in the list twice.")
        parts.append(part)
    return sorted(parts, key=lambda part: part.points is None)


def _read_part(fields: dict) -> AskedPart:
    number = read_part_number(fields.get("number"))
    points = fields.get("points")
    return AskedPart(
        number=number,
        points=None if points is None else _points_of_part(points, number),
        stretches=_stretches(fields.get("stretches"), number),
        joint_type=_joint_type(fields.get("joint_type"), number),
        spacing=_spacing(fields.get("spacing"), number),
        skipped=_marks(fields.get("skipped"), "skipped", number),
        pinned=_marks(fields.get("pinned"), "moved", number),
        motion=_choice(fields.get("motion"), MIN_MOTION, MAX_MOTION, f"Part {number}'s motion", "degrees"),
        clearance=_choice(fields.get("clearance"), MIN_CLEARANCE, MAX_CLEARANCE, f"Part {number}'s clearance", "mm"),
        axle_angle=_axle_angle(fields.get("axle_angle"), number))


def read_points(value) -> Points | str:
    """The points of a drawn path, or the reason they cannot be one."""
    if not isinstance(value, list) or not all(map(_is_pair, value)):
        return UNREADABLE_PATH
    if len(value) > MAX_DRAWN_POINTS:
        return TOO_MANY_POINTS
    points = tuple((float(x), float(y)) for x, y in value)
    if sum(math.dist(here, after) for here, after in zip(points[:-1], points[1:])) > MAX_DRAWN_LENGTH:
        return TOO_LONG
    return points


def _points_of_part(value, number: int) -> Points:
    points = read_points(value)
    if isinstance(points, str):
        raise about_part(number, points)
    return points


def _is_pair(value) -> bool:
    return (isinstance(value, list) and len(value) == PAIR
            and all(is_number_within(number, -LARGEST_DISTANCE, LARGEST_DISTANCE) for number in value))


def _stretches(value, number: int) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list) or len(value) > MAX_STRETCHES or not all(map(_is_pair, value)):
        raise about_part(number, STRETCHES)
    return tuple((float(start), float(end)) for start, end in value)


def _joint_type(value, number: int) -> str:
    if value not in JOINT_TYPES:
        raise InvalidRequest(f"Part {number} has an unknown joint type.")
    return value


def _spacing(value, number: int) -> float:
    if isinstance(value, bool) or value not in SPACING_STEPS:
        raise about_part(number, UNKNOWN_SPACING)
    return float(value)


def marks_text(word: str) -> str:
    return f"The {word} joints must be distances that lie on the part, at most {MAX_MARKS} of them."


def _marks(value, word: str, number: int) -> tuple[float, ...]:
    if value is None:
        return ()
    if (not isinstance(value, list) or len(value) > MAX_MARKS
            or not all(is_number_within(distance, -LARGEST_DISTANCE, LARGEST_DISTANCE) for distance in value)):
        raise about_part(number, marks_text(word))
    return tuple(map(float, value))


def _choice(value, low: float, high: float, label: str, unit: str) -> float | None:
    return None if value is None else real_number(value, low, high, label, unit)


def _axle_angle(value, number: int) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or value not in AXLE_ANGLES:
        raise InvalidRequest(f"Part {number} has an unknown axle angle.")
    return float(value)
