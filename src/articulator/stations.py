# SPDX-License-Identifier: GPL-3.0-or-later
"""Station rules shared by the joint strategies: which joints a spot on a path could get, whether
one can be cut cleanly, and the search for the nearest clean spot. This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from manifold3d import Manifold

from . import catalog
from .centered_gate import is_circle
from .joint_shapes import shapes_of
from .link_sizes import JointSpec
from .nearby_body import NearbyBody
from .plan import CENTERED_PLACEMENT, PLATE_PLACEMENT, ROUND_RATIO, ROUND_SECTION_TOLERANCE, HINGE_TYPE, HORIZONTAL_HINGE_TYPE, JointStation, Settings, SizeSpec
from .section_joints import CUT_SHAPE, JOINT_TYPE, hinge_sizes, hinge_stations, typed_stations
from .sections import Section, measure_section, wide_band, width_at_height
from .spine import Spine, direction_at, point_at, width_at
from .validate import too_close
from .vertical_hinge import fitted_height

SEARCH_STEP = 1.0  # mm between the spots tried
WIDTHS_KEPT = 1.5  # body widths looked at around a spot: what the vertical hinge's cut reaches
CRUMB_VOLUME = 1.0  # mm^3; a smaller fragment of a cut is not counted as a piece
CORRIDOR_MARGIN = 2.0  # mm the corridor reaches past the cutter, so a part it severs leaves a piece
# A pin must start on the plate: supports are off, so a joint whose body sits higher than this
# above the model's lowest point would begin its first layer in the air.
BED_CONTACT_TOLERANCE = 0.2  # mm, one layer
# On a round, circular limb these two stand on the plate with layer regions starting in the air (measured
# at every diameter 16 to 44 mm for the vertical hinge, at some for the horizontal hinge), so only their
# centered variants are admitted there. A non-circular round body keeps its plate placement, unproven.
PLATE_REFUSED_ON_CIRCLES = (HINGE_TYPE, HORIZONTAL_HINGE_TYPE)


class Outcome(Enum):
    """Why the search around a target found no station, or that it found one."""

    PLACED = "placed"
    BLOCKED = "blocked"  # a size fits the body on the plate, but no spot there cuts cleanly
    THIN = "thin"  # no size fits the body anywhere in reach
    RAISED = "raised"  # a size fits only where the body does not touch the plate


class Problem(Enum):
    """The first rule a station breaks."""

    TOO_CLOSE = "too_close"
    NOT_INSIDE = "not_inside"
    NOT_IN_TWO = "not_in_two"
    NOT_ACCEPTED = "not_accepted"  # the caller's own rule


@dataclass(frozen=True)
class Blocker:
    problem: Problem
    other: JointStation | None  # the station it is too close to, for TOO_CLOSE


@dataclass(frozen=True)
class Search:
    station: JointStation | None
    outcome: Outcome
    # Why the first candidate at the nearest spot that had candidates and touched the plate failed.
    blocker: Blocker | None
    distance: float | None = None  # mm along the path where the station was placed
    crowded: bool = False  # whether a joint already placed kept one away, when none was placed


def search_offsets(reach: float) -> list[float]:
    """Offsets along the path to try, nearest first; toward the path's start wins a tie."""
    offsets = [0.0]
    for step in range(1, math.floor(reach / SEARCH_STEP) + 1):
        offsets += [-step * SEARCH_STEP, step * SEARCH_STEP]
    return offsets


def _fitted_hinge_stations(solid: Manifold, section: Section, x: float, y: float, direction: tuple[float, float],
                           settings: Settings, index: int, moved: bool,
                           sizes: list[SizeSpec | JointSpec] | None) -> list[JointStation]:
    """The fitted vertical hinges a round section admits: each size sits at the middle of the band
    where the body is at least as wide as the size needs, and is admitted by that band's height, not
    the whole section's. The cut and the neck still run the section's full height."""
    found = []
    for spec in hinge_sizes(section, sizes):
        band = wide_band(solid, x, y, *direction, spec.min_width)
        if band is None or band[1] - band[0] < fitted_height(spec.name, settings.clearance):
            continue
        found.append(JointStation(
            index=index, x=x, y=y, z=(band[0] + band[1]) / 2,
            direction_x=direction[0], direction_y=direction[1],
            joint_type=JOINT_TYPE, cut_shape=CUT_SHAPE, size=spec.name, clearance=settings.clearance,
            motion=min(settings.motion, spec.max_motion), width=section.width,
            z_low=section.z_low, z_high=section.z_high, moved=moved, placement=CENTERED_PLACEMENT))
    return found


def stations_at(solid: Manifold, path: Spine, settings: Settings, distance: float, index: int, moved: bool,
                sizes: list[SizeSpec | JointSpec] | None = None) -> list[JointStation]:
    """The stations a spot on the path could get, one per admitted size, largest first.

    The joint type is `settings.joint_type`: a hinge, or a type with the sizes of its own table
    (the horizontal hinge, the ball joint), matched to `sizes` by name. With `sizes`, only those of them the section admits, in the
    given order. Empty when the body there is too narrow or too low for every size."""
    x, y = point_at(path, distance)
    direction = direction_at(path, distance)
    section = measure_section(solid, x, y, *direction)
    if section is None:
        return []
    if settings.placement == CENTERED_PLACEMENT:
        return _centered_stations(solid, section, x, y, direction, settings, index, moved, sizes)
    if settings.joint_type in PLATE_REFUSED_ON_CIRCLES and _as_wide_as_tall(section) and is_round(solid, x, y, *direction):
        return []
    if settings.joint_type != JOINT_TYPE:
        return typed_stations(section, x, y, direction, settings, index, moved, sizes)
    return hinge_stations(section, x, y, direction, settings, index, moved, sizes)


def _as_wide_as_tall(section: Section) -> bool:
    """Whether the section is as wide as it is tall: a plate hinge is refused on every such round
    section, circle or not, because its plate placement is measured to fail on the circles among them."""
    return abs(section.width - (section.z_high - section.z_low)) <= ROUND_SECTION_TOLERANCE


def _centered_stations(solid: Manifold, section: Section, x: float, y: float, direction: tuple[float, float],
                       settings: Settings, index: int, moved: bool,
                       sizes: list[SizeSpec | JointSpec] | None) -> list[JointStation]:
    """The centered stations a spot admits, for every type. Only a round body that measures as a circle takes
    one (see centered_gate): a flat-sided body has a plate placement, and a faceted limb or a diamond
    is refused, unproven."""
    circle = is_circle(solid, x, y, direction, section.width, section.z_low, section.z_high)
    if not circle or not is_round(solid, x, y, *direction):
        return []
    # The spine point may lie a fraction of a millimeter off the limb's middle line, and a joint
    # that sits off the middle prints differently from the proven one (a joint 0.25 mm off once broke
    # the unsupported-area limit); so every centered station is moved across the spine onto the
    # middle of the section.
    x, y = x - section.center * direction[1], y + section.center * direction[0]
    if settings.joint_type == JOINT_TYPE:
        return _fitted_hinge_stations(solid, section, x, y, direction, settings, index, moved, sizes)
    return typed_stations(section, x, y, direction, settings, index, moved, sizes, CENTERED_PLACEMENT)


def _joint_fits_inside(station: JointStation, solid: Manifold) -> bool:
    return catalog.joint_type(station.joint_type).fits_in(station, solid)


def _corridor(cutter: Manifold) -> Manifold:
    """A box around the cutter."""
    x_min, y_min, z_min, x_max, y_max, z_max = cutter.bounding_box()
    low = np.array([x_min, y_min, z_min]) - CORRIDOR_MARGIN
    high = np.array([x_max, y_max, z_max]) + CORRIDOR_MARGIN
    return Manifold.cube(tuple(high - low)).translate(tuple(low))


def _piece_count(solid: Manifold) -> int:
    return sum(1 for piece in solid.decompose() if piece.volume() > CRUMB_VOLUME)


def _cuts_in_two(station: JointStation, solid: Manifold) -> bool:
    """Whether the cut splits the local body into exactly two pieces.

    Counted as one piece more than before the cut, so a separate part that merely lies in the
    corridor does not block the joint; a side part the cut severs still adds a piece too many."""
    cutter = shapes_of(station).cutter
    local = solid ^ _corridor(cutter)
    return _piece_count(local - cutter) == _piece_count(local) + 1


def is_round(solid: Manifold, x: float, y: float, direction_x: float, direction_y: float) -> bool:
    """Whether the section at a spine point is round: narrow one layer above its lowest point
    compared with mid-height, so a joint standing on the plate would have thin walls there."""
    section = measure_section(solid, x, y, direction_x, direction_y)
    if section is None:
        return False
    plate_width = width_at_height(solid, x, y, direction_x, direction_y, section.z_low + BED_CONTACT_TOLERANCE)
    middle_width = width_at_height(solid, x, y, direction_x, direction_y, (section.z_low + section.z_high) / 2)
    return middle_width > 0.0 and plate_width < ROUND_RATIO * middle_width


def is_upright(solid: Manifold) -> bool:
    """Whether the solid is taller than it is long or wide, so it must be laid down before planning."""
    x_min, y_min, z_min, x_max, y_max, z_max = solid.bounding_box()
    return z_max - z_min > max(x_max - x_min, y_max - y_min)


def is_raised(spot: JointStation | Section, plate_z: float) -> bool:
    return spot.z_low > plate_z + BED_CONTACT_TOLERANCE


def clean_blocker(station: JointStation, solid: Manifold, placed: list[JointStation]) -> Blocker | None:
    """The first rule the station breaks (keep its distance, hold its joint, cut the body in two), or None."""
    return _distance_blocker(station, placed) or _body_blocker(station, solid)


def _distance_blocker(station: JointStation, placed: list[JointStation]) -> Blocker | None:
    too_close_to = next((other for other in placed if too_close(station, other)), None)
    return None if too_close_to is None else Blocker(Problem.TOO_CLOSE, too_close_to)


def _body_blocker(station: JointStation, solid: Manifold) -> Blocker | None:
    if not _joint_fits_inside(station, solid):
        return Blocker(Problem.NOT_INSIDE, None)
    if not _cuts_in_two(station, solid):
        return Blocker(Problem.NOT_IN_TWO, None)
    return None


def holds_joint(nearby: NearbyBody, path: Spine, settings: Settings, distance: float,
                sizes: list[SizeSpec | JointSpec]) -> bool:
    """Whether the body holds a joint of one of these sizes at exactly this distance, on the plate: the first rule
    of a clean station, and the one a width and a height cannot tell. Whether the cut parts the body is not
    asked, which costs as much again."""
    body = nearby.across(*point_at(path, distance), direction_at(path, distance), WIDTHS_KEPT * width_at(path, distance))
    plate_z = nearby.solid.bounding_box()[2]
    for candidates in _placement_choices(body, path, settings, distance, 0, False, sizes):
        if candidates:
            return not is_raised(candidates[0], plate_z) and any(_joint_fits_inside(station, body) for station in candidates)
    return False


def find_station(nearby: NearbyBody, path: Spine, settings: Settings, target: float, reach: float,
                 placed: list[JointStation], sizes: list[SizeSpec | JointSpec] | None = None,
                 within: tuple[float, float] | None = None,
                 accepts: Callable[[JointStation, Manifold], bool] | None = None) -> Search:
    """The nearest clean station around a target, or why there is none.

    The search stays `within` two distances along the path, and `accepts` may turn down a clean station;
    it is given the station and the body around it.

    At each spot the admitted sizes are tried largest first, so a spot whose largest joint does
    not fit inside the body takes a smaller one before the search moves on."""
    plate_z = nearby.solid.bounding_box()[2]
    outcome = Outcome.THIN
    blocker: Blocker | None = None
    crowded = False
    for offset in search_offsets(reach):
        if within is not None and not within[0] <= target + offset <= within[1]:
            continue
        spot = target + offset
        body = nearby.across(*point_at(path, spot), direction_at(path, spot), WIDTHS_KEPT * width_at(path, spot))
        for candidates in _placement_choices(body, path, settings, spot, len(placed), offset != 0.0, sizes):
            if not candidates:
                continue
            # Every candidate at a spot shares its section, so one being raised means all are.
            if is_raised(candidates[0], plate_z):
                if outcome is Outcome.THIN:
                    outcome = Outcome.RAISED
                break
            first_spot = outcome is not Outcome.BLOCKED
            outcome = Outcome.BLOCKED
            failures = []
            for candidate in candidates:
                failure = _distance_blocker(candidate, placed) or _body_blocker(candidate, nearby.around(candidate))
                if failure is None and (accepts is None or accepts(candidate, nearby.around(candidate))):
                    return Search(candidate, Outcome.PLACED, None, target + offset)
                failure = failure or Blocker(Problem.NOT_ACCEPTED, None)
                failures.append(failure)
                crowded = crowded or failure.problem is Problem.TOO_CLOSE
            if first_spot:
                blocker = failures[0]
    return Search(None, outcome, blocker, crowded=crowded)


def _placement_choices(solid: Manifold, path: Spine, settings: Settings, distance: float, index: int,
                       moved: bool, sizes: list[SizeSpec | JointSpec] | None):
    """The candidate lists to try at a spot, in order, each made only when asked for. A typed placement
    gives one list. Automatic gives the centered variant's first, which only a round, circular body has,
    then the plate's: a body that is not a circle keeps the plate placement it always had."""
    if settings.placement is not None:
        yield stations_at(solid, path, settings, distance, index, moved, sizes)
        return
    for placement in (CENTERED_PLACEMENT, PLATE_PLACEMENT):
        yield stations_at(solid, path, replace(settings, placement=placement), distance, index, moved, sizes)
