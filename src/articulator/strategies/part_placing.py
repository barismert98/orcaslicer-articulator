# SPDX-License-Identifier: GPL-3.0-or-later
"""Finds each wanted joint of the flexible parts its place, next to the joints placed before it.
This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from manifold3d import Manifold

from ..builder import Cancelled
from ..cut_crossing import PlacedCuts
from ..footprint import footprint
from ..joint_spread import Spot, spread_joints
from ..link_sizes import JointSpec
from ..nearby_body import NearbyBody, nearby_body
from ..part_fit import PartFit, fit_along
from ..plan import MAX_PART_JOINTS, JointStation, Settings, SizeSpec
from ..recently_used import RecentlyUsed
from ..spine import point_at
from ..stations import Search
from ..trial_build import builds_cleanly
from .manual import MANUAL_REACH, plan_joint
from .part_request import PartRequest

# mm added to every distance between joints, for the noise between the profile's readings and the planner's.
SPACING_SLACK = 0.02
NARROWEST_ASKED = 2  # joints; next to each other they also show whether the distance between them is enough
KEPT_ANSWERS = 4096  # of one body; a plan asks for about 100 and the offers for a few hundred
INFLUENCE_MARGIN = 4.0  # mm, for a body that is wider between the profile's readings than at them
Progress = Callable[[int, int], bool]  # joints done, joints planned; False gives the work up


@dataclass(frozen=True)
class Layout:
    """One part with the spots its joints are wanted at, and the planner's settings for it."""
    number: int
    request: PartRequest
    settings: Settings
    fit: PartFit
    spots: list[Spot]

    @property
    def wanted(self) -> list[Spot]:
        return [spot for spot in self.spots if not spot.skipped]

    @cached_property
    def rooms(self) -> dict[Spot, float]:
        """mm from each spot to the nearest other one: a larger joint would take that one's place. Spots left
        out count too, so bringing one back changes no other joint."""
        places = {spot: point_at(self.request.part.path, spot.distance) for spot in self.spots}
        return {spot: min((math.dist(place, other) for neighbor, other in places.items() if neighbor is not spot),
                          default=math.inf) for spot, place in places.items()}

    @cached_property
    def path_bytes(self) -> bytes:
        return self.request.part.path.points.tobytes() + self.request.part.path.widths.tobytes()

    def sizes_at(self, spot: Spot) -> list[SizeSpec | JointSpec] | None:
        return self.fit.sizes_within(spot.distance, self.rooms[spot])

    def width_at(self, spot: Spot) -> float:
        return float(np.interp(spot.distance, np.arange(len(self.request.part.widths)), self.request.part.widths))

    def influence(self, spot: Spot) -> float:
        """mm from the spot beyond which nothing of a joint searched for there can lie."""
        near = slice(max(0, math.floor(spot.distance - MANUAL_REACH)), math.ceil(spot.distance + MANUAL_REACH) + 1)
        longest = max((taken for rooms in self.fit.rooms[near] for taken in rooms.values()), default=0.0)
        widest = max(self.request.part.widths[near], default=0.0)
        return MANUAL_REACH + _farthest(longest, float(widest)) + INFLUENCE_MARGIN


def layout_of(solid: Manifold, place: int, request: PartRequest, settings: Settings) -> Layout:
    own = request.own_settings(settings)
    fit = fit_along(solid, request.part, request.stretches, own)

    def needed(distance: float) -> float:
        room = fit.smallest_room(distance)
        return request.spacing * room + SPACING_SLACK if room else 0.0

    spots = [spot for stretch in request.stretches
             for spot in spread_joints(request.part.path, stretch, request.pinned, request.skipped, needed)]
    return Layout(request.number or place, request, own, fit, spots)


def _farthest(length: float, width: float) -> float:
    """How far from its middle a joint that takes `length` mm of a body this wide keeps others away or reaches."""
    return length + width / 2


@dataclass(frozen=True)
class PlacedJoint:
    station: JointStation
    distance: float  # mm along the path


@dataclass(frozen=True)
class Answer:
    """What a spot got."""
    joint: PlacedJoint | None
    beside_joint: bool = False  # it got none, and would have without the joints placed before it


Answers = dict[tuple[int, Spot], Answer]  # by part and spot


class SpotMemory:
    """Answers kept from plan to plan. A spot's answer depends on the body, its part and the joints near it, so
    a change to one part leaves most others as they are."""

    def __init__(self) -> None:
        self._answers: RecentlyUsed[Answer] = RecentlyUsed(KEPT_ANSWERS)

    def recall(self, solid: Manifold, layout: Layout, spot: Spot, stations: Sequence[JointStation]) -> tuple[tuple, Answer | None]:
        """The question as a key, and its answer when it was asked before."""
        sizes = layout.sizes_at(spot)
        key = (solid, layout.path_bytes, layout.settings, spot.distance, spot.stretch, spot.pinned,
               layout.fit.problem_at(spot.distance), sizes and tuple(spec.name for spec in sizes),
               frozenset(_that_matter(layout, spot, stations)))
        return key, self._answers.get(key)

    def keep(self, key: tuple, answer: Answer) -> None:
        self._answers.keep(key, answer)


def _that_matter(layout: Layout, spot: Spot, stations: Sequence[JointStation]) -> Iterator[JointStation]:
    """The stations near enough to keep a joint away from the spot, whatever their place in the plan."""
    place, own = point_at(layout.request.part.path, spot.distance), layout.influence(spot)
    for station in stations:
        if math.dist(place, (station.x, station.y)) <= own + _farthest(footprint(station), station.width):
            yield replace(station, index=0)


def place_joints(solid: Manifold, layouts: Sequence[Layout], memory: SpotMemory,
                 progress: Progress | None = None) -> Iterator[tuple[tuple[int, Spot], Answer]]:
    """The answer to one spot after the other: the pinned joints first, then part by part. Raises Cancelled
    when `progress` says to stop."""
    turns = [(part, spot) for pinned in (True, False) for part, layout in enumerate(layouts)
             for spot in layout.wanted if spot.pinned is pinned]
    return _answers_in_turn(solid, layouts, turns, memory, progress)


def _answers_in_turn(solid: Manifold, layouts: Sequence[Layout], turns: Sequence[tuple[int, Spot]],
                     memory: SpotMemory, progress: Progress | None) -> Iterator[tuple[tuple[int, Spot], Answer]]:
    stations: list[JointStation] = []
    cuts, nearby = PlacedCuts(), nearby_body(solid)
    for done, (part, spot) in enumerate(turns):
        if progress is not None and not progress(done, len(turns)):
            raise Cancelled()
        key, answer = memory.recall(solid, layouts[part], spot, stations)
        if answer is None:
            answer = _place(nearby, layouts[part], spot, stations, cuts)
            memory.keep(key, answer)
        yield (part, spot), answer
        if answer.joint is not None:
            stations.append(answer.joint.station)
            cuts.add(answer.joint.station)


def takes_every_joint(solid: Manifold, request: PartRequest, settings: Settings, memory: SpotMemory,
                      progress: Progress | None = None) -> bool:
    """Whether the part alone gets all its joints, found out at the first one that has no place."""
    layout = layout_of(solid, 1, request, settings)
    return profile_allows_all(layout) and _all_placed(place_joints(solid, [layout], memory, progress))


def takes_narrowest_joints(solid: Manifold, request: PartRequest, settings: Settings, memory: SpotMemory,
                           progress: Progress | None = None) -> bool:
    """Whether the joints wanted where the part is narrowest get a place: those mostly decide about the rest."""
    layout = layout_of(solid, 1, request, settings)
    narrowest = sorted(layout.wanted, key=layout.width_at)[:NARROWEST_ASKED]
    turns = [(0, spot) for spot in layout.wanted if spot in narrowest]  # in path order, as the whole plan asks them
    return profile_allows_all(layout) and _all_placed(_answers_in_turn(solid, [layout], turns, memory, progress))


def _all_placed(answers: Iterator[tuple[tuple[int, Spot], Answer]]) -> bool:
    return all(answer.joint is not None for _, answer in answers)


def profile_allows_all(layout: Layout) -> bool:
    """Whether the part's profile speaks against none of its joints, which costs no search."""
    wanted = layout.wanted
    return 0 < len(wanted) <= MAX_PART_JOINTS and all(
        layout.fit.has_fit_near(spot.distance, _reach(spot), spot.stretch) for spot in wanted)


def _reach(spot: Spot) -> float:
    """mm the joint may move to find a place; a pinned one stays where it is."""
    return 0.0 if spot.pinned else MANUAL_REACH


def _place(nearby: NearbyBody, layout: Layout, spot: Spot, stations: list[JointStation], cuts: PlacedCuts) -> Answer:
    search, kept_away = _search(nearby, layout, spot, stations, cuts)
    if search.station is not None and search.distance is not None:
        return Answer(PlacedJoint(search.station, search.distance))
    if not kept_away or layout.fit.problem_at(spot.distance) is not None:
        return Answer(None)
    alone, _ = _search(nearby, layout, spot, [], PlacedCuts())
    return Answer(None, beside_joint=alone.station is not None)


def _search(nearby: NearbyBody, layout: Layout, spot: Spot, stations: list[JointStation],
            cuts: PlacedCuts) -> tuple[Search, bool]:
    """The search, and whether a joint already placed kept one away."""
    path = layout.request.part.path
    crossed = []

    def accepts(station: JointStation, body: Manifold) -> bool:
        if not cuts.leave_room_for(station, body):
            crossed.append(station)
            return False
        return builds_cleanly(station, body, nearby.solid)

    search = plan_joint(nearby, path, spot.distance, layout.request.joint_at(point_at(path, spot.distance)),
                        layout.settings, stations, position=None, reach=_reach(spot),
                        sizes=layout.sizes_at(spot), within=spot.stretch, accepts=accepts)
    return search, search.crowded or bool(crossed)
