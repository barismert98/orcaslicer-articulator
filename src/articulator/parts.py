# SPDX-License-Identifier: GPL-3.0-or-later
"""The parts of a body that can be made flexible, each with a profile of the body along it.

A part is one branch of the centerline network that cuts can part, or a path the user drew. Nothing
here knows what the model is: parts have no names, only their place in the list. The profile is
what the planner reads at each spot, so a joint drawn from it is not refused over the body's size
later. This module does not import orca.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from manifold3d import Manifold

from .centerline import Centerline, find_centerline
from .drawn_path import (CROSSES_ITSELF, END_MARGIN, MIN_USABLE_LENGTH, OFF_THE_BODY, ON_A_RING,  # noqa: F401
                         TOO_SHORT, UNREADABLE, drawn_path)
from .junctions import end_clearances, partable_branches
from .path_sections import measure_sections
from .sections import FIT_TOLERANCE, Section
from .spine import Spine, direction_at, point_at
from .stations import is_raised

# mm kept rigid at a free end, as in the prototype the user approved. It need not follow the body's width: joints
# stand at the centers of equal cells, half a spacing further in, and the planner checks each one.
FREE_END_BLOCK = 4.0
FLEXIBLE_WIDTHS = 3.3  # a part starts flexible when its usable length is at least this many of its widths
# Alike limbs differ by raster noise; lengths this close count as equal, and the place on the plate decides.
ORDER_DECIMALS = 1  # of a mm


@dataclass(frozen=True)
class Part:
    """`widths`, `heights` and `on_plate` hold one value per mm along the path, the index being the
    distance: 0, 1, ... up to the last whole mm. Where the planner finds no body they read 0, 0 and False."""
    path: Spine
    length: float  # mm along the path
    low: float  # mm along the path; joints go between `low` and `high`
    high: float  # below `low` when the ends leave nothing between them
    widths: np.ndarray  # mm
    heights: np.ndarray  # mm
    on_plate: np.ndarray  # bool
    flexible: bool  # whether it starts flexible

    @property
    def usable(self) -> float:
        return max(0.0, self.high - self.low)

    @property
    def has_room(self) -> bool:
        return self.usable >= MIN_USABLE_LENGTH


@dataclass(frozen=True)
class Profile:
    widths: np.ndarray
    heights: np.ndarray
    on_plate: np.ndarray


def parts_of(solid: Manifold) -> list[Part]:
    """The body's own parts, the longest usable one first. A body with no limb of its own (a disc, a
    block) has none, and neither has anything that goes round a hole."""
    centerline = find_centerline(solid)
    if centerline is None or centerline.stand_in:
        return []
    found = _longest_first([_branch_part(solid, centerline, index) for index in partable_branches(centerline)])
    return [replace(found[0], flexible=found[0].has_room), *found[1:]] if found else []


def drawn_part(solid: Manifold, points: object) -> Part | str:
    """The part along a path the user drew (world x, y in mm, in drawing order), or one sentence for
    the user that says why it cannot be one."""
    path = drawn_path(solid, points)
    if isinstance(path, str):
        return path
    part = _part(path, END_MARGIN, path.length - END_MARGIN, profile_along(solid, path))
    return replace(part, flexible=True)


def _longest_first(found: list[Part]) -> list[Part]:
    return sorted(found, key=lambda part: (-round(part.usable, ORDER_DECIMALS), *map(float, part.path.points[0])))


def _branch_part(solid: Manifold, centerline: Centerline, index: int) -> Part:
    path, ends = centerline.branches[index], centerline.ends[index]
    profile = profile_along(solid, path)
    start_clearance, end_clearance = end_clearances(centerline, index)
    if ends.start is None:
        start_clearance = FREE_END_BLOCK
    if ends.end is None:
        end_clearance = FREE_END_BLOCK
    return _part(path, start_clearance, path.length - end_clearance, profile)


def _part(path: Spine, low: float, high: float, profile: Profile) -> Part:
    flexible = high - low >= MIN_USABLE_LENGTH and _long_for_its_width(low, high, profile.widths)
    return Part(path, path.length, low, high, profile.widths, profile.heights, profile.on_plate, flexible)


def profile_along(solid: Manifold, path: Spine) -> Profile:
    """The body at every whole mm along the path, read exactly as the planner reads it there."""
    spots = [(*point_at(path, distance), *direction_at(path, distance)) for distance in range(math.floor(path.length) + 1)]
    sections = measure_sections(solid, spots)
    plate_z = solid.bounding_box()[2]
    return Profile(np.array([0.0 if section is None else section.width for section in sections]),
                    np.array([0.0 if section is None else section.height for section in sections]),
                    np.array([_stands_on_plate(section, plate_z) for section in sections]))


def _stands_on_plate(section: Section | None, plate_z: float) -> bool:
    return section is not None and not is_raised(section, plate_z)


def _long_for_its_width(low: float, high: float, widths: np.ndarray) -> bool:
    """Whether the usable stretch is at least FLEXIBLE_WIDTHS of its own median width. The width outside
    it does not count: near a junction it is the body's, not the part's."""
    inside = widths[math.ceil(low):math.floor(high) + 1]
    return len(inside) > 0 and bool(high - low >= FLEXIBLE_WIDTHS * float(np.median(inside)) - FIT_TOLERANCE)
