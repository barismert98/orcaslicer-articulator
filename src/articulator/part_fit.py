# SPDX-License-Identifier: GPL-3.0-or-later
"""What a joint type finds along a part: where its sizes fit, why none does elsewhere, and how much
length each one takes. Read from the part's profile, so it costs almost nothing. This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from manifold3d import Manifold

from .centered_gate import is_circle
from .footprint import footprint
from .link_sizes import JointSpec, spec_for
from .parts import Part
from .plan import PLATE_PLACEMENT, ROUND_SECTION_TOLERANCE, Settings, SizeSpec
from .section_joints import joints_for_section, smallest_body
from .sections import FIT_TOLERANCE, Section, measure_section
from .spine import direction_at, point_at
from .stations import is_round

TOO_NARROW = "too_narrow"
TOO_LOW = "too_low"
RAISED = "raised"
WIDTH_DECIMALS = 2  # of a mm; a straight body's readings differ by float noise and share one cached answer
# A centered joint's shape depends on the limb's diameter and takes up to a second to build, so a tapering
# round limb is asked about at whole millimeters only, rounded up.
CIRCLE_STEP = 1.0  # mm
CACHED_ROOMS = 4096
Stretch = tuple[float, float]


@dataclass(frozen=True)
class PartFit:
    """One value per mm along the path, as in the part's profile."""
    problems: list[str | None]  # why no size fits there, or None
    rooms: list[dict[str, float]]  # mm along the body that each size that fits takes, the largest size first
    joint_type: str

    def _nearest(self, distance: float) -> int:
        return min(max(round(distance), 0), len(self.problems) - 1)

    def problem_at(self, distance: float) -> str | None:
        return self.problems[self._nearest(distance)]

    def has_fit_near(self, distance: float, reach: float, within: Stretch) -> bool:
        """Whether some size fits within `reach` mm, where the planner may move a joint to."""
        low, high = max(distance - reach, within[0]), min(distance + reach, within[1])
        return None in self.problems[max(0, math.floor(low)):math.ceil(high) + 1]

    def smallest_room(self, distance: float) -> float:
        """mm the next joint must stay away for the smallest joint here; 0 where none fits."""
        ends = {math.floor(distance), math.ceil(distance)}
        return max((min(self.rooms[spot].values()) for spot in ends
                    if 0 <= spot < len(self.rooms) and self.rooms[spot]), default=0.0)

    def sizes_within(self, distance: float, room: float) -> list[SizeSpec | JointSpec] | None:
        """The sizes that leave a neighbor `room` mm away its place, the largest first; None for any."""
        names = [name for name, taken in self.rooms[self._nearest(distance)].items() if taken <= room]
        return [spec_for(self.joint_type, name) for name in names] or None


def fit_along(solid: Manifold, part: Part, stretches: Sequence[Stretch], settings: Settings) -> PartFit:
    inside, round_spots = _spots_inside(part, stretches), spots_on_round_limb(solid, part, stretches, settings)
    problems: list[str | None] = [None] * len(part.widths)
    rooms: list[dict[str, float]] = [{} for _ in part.widths]
    for spot in inside:
        rooms[spot] = _rooms_at(part, spot, settings, spot in round_spots)
        problems[spot] = _problem_at(part, spot, settings, rooms[spot])
    return PartFit(problems, rooms, settings.joint_type)


def _spots_inside(part: Part, stretches: Sequence[Stretch]) -> list[int]:
    return [spot for start, end in stretches for spot in range(math.floor(start), math.ceil(end) + 1)
            if spot < len(part.widths)]


def spots_on_round_limb(solid: Manifold, part: Part, stretches: Sequence[Stretch], settings: Settings) -> set[int]:
    """The readings inside the stretches where a centered joint may stand."""
    round_spots = {spot for spot in _spots_inside(part, stretches) if _as_wide_as_tall(part, spot)}
    if settings.placement == PLATE_PLACEMENT or not _is_round_limb(solid, part, sorted(round_spots)):
        return set()
    return round_spots


def _as_wide_as_tall(part: Part, spot: int) -> bool:
    return abs(part.widths[spot] - part.heights[spot]) <= ROUND_SECTION_TOLERANCE and part.widths[spot] > 0.0


def _is_round_limb(solid: Manifold, part: Part, spots: list[int]) -> bool:
    """Whether these spots take centered joints, judged at the middle one: the profile knows no shape."""
    if not spots:
        return False
    middle = spots[len(spots) // 2]
    place, direction = point_at(part.path, middle), direction_at(part.path, middle)
    section = measure_section(solid, *place, *direction)
    return (section is not None and is_circle(solid, *place, direction, section.width, section.z_low, section.z_high)
            and is_round(solid, *place, *direction))


def _rooms_at(part: Part, spot: int, settings: Settings, is_round_there: bool) -> dict[str, float]:
    width, height = float(part.widths[spot]), float(part.heights[spot])
    if is_round_there:
        width, height = (math.ceil((size - ROUND_SECTION_TOLERANCE / 2) / CIRCLE_STEP) * CIRCLE_STEP
                         for size in (width, height))
    return _rooms(round(width, WIDTH_DECIMALS), round(height, WIDTH_DECIMALS), settings.joint_type,
                  settings.clearance, settings.axle_angle, is_round_there)


@lru_cache(maxsize=CACHED_ROOMS)
def _rooms(width: float, height: float, joint_type: str, clearance: float, axle_angle: float,
           is_round_there: bool) -> dict[str, float]:
    """The larger of the two placements on a round limb, where the planner may choose either."""
    settings = Settings(joint_type=joint_type, clearance=clearance, axle_angle=axle_angle)
    rooms: dict[str, float] = {}
    for centered in ((False, True) if is_round_there else (False,)):
        for station in joints_for_section(Section(width, 0.0, height), settings, centered):
            rooms[station.size] = max(rooms.get(station.size, 0.0), footprint(station))
    return rooms


def _problem_at(part: Part, spot: int, settings: Settings, rooms: dict[str, float]) -> str | None:
    if not rooms:
        return TOO_NARROW if part.widths[spot] < smallest_body(settings)[0] - FIT_TOLERANCE else TOO_LOW
    return None if part.on_plate[spot] else RAISED


def length_with_problem(fit: PartFit, stretches: Sequence[Stretch]) -> float:
    """mm of the stretches where no size fits; each reading stands for the mm around it."""
    return sum(max(0.0, min(end, spot + 0.5) - max(start, spot - 0.5)) for start, end in stretches
               for spot, problem in enumerate(fit.problems) if problem is not None)


def smallest_reading(readings: np.ndarray, fit: PartFit, problem: str) -> float:
    """The smallest size read where the part has this problem, in mm; 0 when there is no body at all."""
    found = [float(readings[spot]) for spot, code in enumerate(fit.problems) if code == problem and readings[spot] > 0.0]
    return min(found, default=0.0)


def fitting_runs(fit: PartFit, stretches: Sequence[Stretch]) -> list[Stretch]:
    """The pieces of the stretches over which some size fits at every mm."""
    runs: list[Stretch] = []
    for start, end in stretches:
        run_start = None
        for spot in range(math.ceil(start), math.floor(end) + 1):
            if fit.problems[spot] is None and run_start is None:
                run_start = start if spot - 1 < start else float(spot)
            if fit.problems[spot] is not None and run_start is not None:
                runs.append((run_start, spot - 1.0))
                run_start = None
        if run_start is not None:
            runs.append((run_start, end))
    return runs
