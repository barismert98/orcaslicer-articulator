# SPDX-License-Identifier: GPL-3.0-or-later
"""Skeleton mode: joints on the body and on every limb of a branching model.

The top-view skeleton of the body is a network of branches. Each branch gets joints spaced along it,
clear of the junctions where limbs meet the body, and the joints are planned through the manual
strategy's search, so every check and spacing rule is the one manual joints use. A body with a single
branch is planned by the chain strategy. This module does not import orca.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from manifold3d import Manifold

from ..centerline import Centerline, distance_along, find_centerline
from ..junctions import end_clearances, junction_offset, median_width, partable_branches
from ..mesh import Mesh
from ..plan import MAX_JOINTS, JointPlan, JointStation, Message, Settings
from ..spine import point_at
from ..validate import no_joint_stop
from .chain import WIDTHS_PER_JOINT, ChainStrategy
from .common import lying_solid, station_warnings, stopped
from .manual import JointRequest, branch_points, plan_requests

MIN_LIMB_WIDTHS = 2.0  # a branch shorter than this many of its widths gets no joint
SINGLE_BRANCH = 1
CLEARANCE_TOLERANCE = 1e-6  # mm of float noise allowed when a station is projected back onto its branch
FIRST_JOINT = 1  # the joint every limb is given before the rest are shared out


@dataclass(frozen=True)
class Branch:
    """What the count and the spacing of a branch's joints depend on."""
    index: int
    length: float
    natural_count: int  # joints at the chain's spacing, before any cap or typed total
    clear_start: float  # mm from the branch's start that no joint comes closer than
    clear_end: float
    is_limb: bool  # has a free end
    free_end_first: bool  # the free end is where the point order starts (or both ends are free)

    @property
    def usable(self) -> tuple[float, float]:
        return self.clear_start, self.length - self.clear_end

    @property
    def wants_joint(self) -> bool:
        return self.natural_count > 0

    @property
    def has_room(self) -> bool:
        low, high = self.usable
        return self.wants_joint and high > low


def _natural_count(length: float, width: float) -> int:
    """floor(length / (2.5 widths)), at least one when the branch is MIN_LIMB_WIDTHS long, else none."""
    if width <= 0 or length < MIN_LIMB_WIDTHS * width:
        return 0
    return max(FIRST_JOINT, math.floor(length / (WIDTHS_PER_JOINT * width)))


def branches_of(centerline: Centerline) -> list[Branch]:
    """The branches that can hold joints: those a cut can part."""
    return [_branch(centerline, index) for index in partable_branches(centerline)]


def _branch(centerline: Centerline, index: int) -> Branch:
    spine, ends = centerline.branches[index], centerline.ends[index]
    start_offset = junction_offset(centerline, ends.start, spine.points[0])
    end_offset = junction_offset(centerline, ends.end, spine.points[-1])
    return Branch(index, spine.length, _natural_count(start_offset + spine.length + end_offset, median_width(spine)),
                  *end_clearances(centerline, index), ends.start is None or ends.end is None, ends.start is None)


def _largest_remainder(weights: dict[int, float], total: int, longer_wins: dict[int, float]) -> dict[int, int]:
    """Whole numbers in proportion to the weights that add up to `total`: each branch gets the floor of
    its exact share and the leftover units go to the largest fractional parts, ties to the longer branch."""
    weight_sum = sum(weights.values())
    if weight_sum <= 0 or total <= 0:
        return {index: 0 for index in weights}
    exact = {index: total * weight / weight_sum for index, weight in weights.items()}
    shares = {index: math.floor(value) for index, value in exact.items()}
    by_remainder = sorted(exact, key=lambda index: (exact[index] - shares[index], longer_wins[index]), reverse=True)
    for index in by_remainder[:total - sum(shares.values())]:
        shares[index] += 1
    return shares


def share_joints(branches: list[Branch], total: int, by_length: bool) -> dict[int, int]:
    """How many of `total` joints each branch with room gets, by branch index.

    Rounding rule: every limb (a branch with a free end) gets one joint first, longest limbs first
    when the total does not reach them all. The rest are shared in proportion to the branch lengths
    (a typed total) or to the joints each branch still wants beyond its first (the cap, so no branch
    gets more than its own count). Each branch gets the floor of its exact share; the leftover units go
    to the largest fractional parts, ties to the longer branch."""
    roomy = [branch for branch in branches if branch.has_room]
    lengths = {branch.index: branch.length for branch in roomy}
    limbs = sorted((branch for branch in roomy if branch.is_limb), key=lambda branch: -branch.length)
    counts = {branch.index: 0 for branch in roomy}
    for limb in limbs[:total]:
        counts[limb.index] = FIRST_JOINT
    if by_length:
        weights = lengths
    else:
        weights = {branch.index: branch.natural_count - counts[branch.index] for branch in roomy}
    for index, extra in _largest_remainder(weights, total - sum(counts.values()), lengths).items():
        counts[index] += extra
    return counts


def joint_counts(branches: list[Branch], settings: Settings) -> dict[int, int]:
    """Joints per branch index: each branch's own count, capped at MAX_JOINTS, or a typed total shared out."""
    if settings.joint_count is not None:
        return share_joints(branches, min(settings.joint_count, MAX_JOINTS), by_length=True)
    roomy = [branch for branch in branches if branch.has_room]
    if sum(branch.natural_count for branch in roomy) <= MAX_JOINTS:
        return {branch.index: branch.natural_count for branch in roomy}
    return share_joints(branches, MAX_JOINTS, by_length=False)


def _distances(branch: Branch, count: int) -> list[float]:
    """`count` spots spread evenly over the branch clear of its junctions, from its free end inward."""
    if count == 0:
        return []
    low, high = branch.usable
    cell = (high - low) / count
    spots = [low + cell * (slot + 0.5) for slot in range(count)]
    return spots if branch.free_end_first else spots[::-1]


def _planning_order(branches: list[Branch]) -> list[Branch]:
    """Limbs first, then the sections between junctions; the longest first in each group."""
    return sorted(branches, key=lambda branch: (not branch.is_limb, -branch.length, branch.index))


def _planned_spots(centerline: Centerline, settings: Settings) -> list[tuple[int, JointRequest]]:
    """(branch index, request) of every spot, in planning order."""
    branches = branches_of(centerline)
    counts = joint_counts(branches, settings)
    spots = []
    for branch in _planning_order(branches):
        spine = centerline.branches[branch.index]
        spots += [(branch.index, JointRequest(*point_at(spine, distance)))
                  for distance in _distances(branch, counts.get(branch.index, 0))]
    return spots


def skeleton_requests(centerline: Centerline, settings: Settings) -> list[JointRequest]:
    """The joint requests of a skeleton plan, in planning order. They carry only a spot; the type,
    size, motion and clearance come from the settings when they are planned."""
    return [request for _, request in _planned_spots(centerline, settings)]


def spots_without_span(centerline: Centerline) -> int:
    """How many branches are long enough for a joint but have no span clear of their junctions.

    Each one counts as one spot that had no room, however many joints it would have wanted."""
    return sum(1 for branch in branches_of(centerline) if branch.wants_joint and not branch.has_room)


def is_clear_of_junctions(branch: Branch, distance: float) -> bool:
    """Whether a joint `distance` mm along the branch keeps its junction clearance."""
    low, high = branch.usable
    return low - CLEARANCE_TOLERANCE <= distance <= high + CLEARANCE_TOLERANCE


def no_room_warning(count: int) -> Message:
    noun = "spot had" if count == 1 else "spots had"
    return Message("no_room_for_joint", f"{count} {noun} no room for a joint.")


def _kept_stations(stations: list[JointStation]) -> list[JointStation]:
    """The stations numbered 0..n-1, each carrying its own place in the list as its request."""
    return [replace(station, index=position, request=position) for position, station in enumerate(stations)]


def _stations_clear_of_junctions(stations: list[JointStation], spots: list[tuple[int, JointRequest]],
                                 centerline: Centerline) -> list[JointStation]:
    """The stations that still keep their branch's junction clearance after the search moved them."""
    by_index = {branch.index: branch for branch in branches_of(centerline)}
    kept = []
    for station in stations:
        index = spots[station.request][0]
        distance = distance_along(centerline.branches[index], station.x, station.y)
        if is_clear_of_junctions(by_index[index], distance):
            kept.append(station)
    return kept


def plan_on_centerline(solid: Manifold, centerline: Centerline, settings: Settings) -> JointPlan:
    spots = _planned_spots(centerline, settings)
    branches = branch_points(centerline)
    if not spots:
        return replace(stopped(no_joint_stop()), branches=branches)
    planned = plan_requests(solid, centerline, [request for _, request in spots], settings)
    stations = _kept_stations(_stations_clear_of_junctions(planned.stations, spots, centerline))
    warnings = [warning for station in stations
                for warning in station_warnings(station, station.index + 1, settings.motion)]
    dropped = len(spots) - len(stations) + spots_without_span(centerline)
    if dropped:
        warnings.append(no_room_warning(dropped))
    stops = [] if stations else [no_joint_stop()]
    return JointPlan(stations, [], warnings, stops, [], [], branches)


class SkeletonStrategy:
    def make_plan(self, mesh: Mesh, settings: Settings) -> JointPlan:
        solid = lying_solid(mesh)
        if isinstance(solid, Message):
            return stopped(solid)
        centerline = find_centerline(solid)
        if centerline is None:
            return stopped(no_joint_stop())
        if len(centerline.branches) == SINGLE_BRANCH:
            return ChainStrategy().make_plan(mesh, settings)
        return plan_on_centerline(solid, centerline, settings)
