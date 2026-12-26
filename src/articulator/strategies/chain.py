# SPDX-License-Identifier: GPL-3.0-or-later
"""Chain mode: joints spaced along the spine of a long body.

Each joint starts at an even fraction of the spine and may move a little to the nearest spot
where it can be cut cleanly. This module does not import orca.
"""
from __future__ import annotations

import math

import numpy as np
from manifold3d import Manifold

from ..mesh import Mesh
from ..nearby_body import nearby_body
from ..plan import MAX_JOINTS, JointPlan, JointStation, Message, Settings
from ..spine import Spine, find_spine
from ..stations import Outcome, find_station
from ..validate import no_joint_stop
from .common import lying_solid, station_warnings, stopped

WIDTHS_PER_JOINT = 2.5  # body widths of spine for each joint when the count is left to the plan
MIN_DEFAULT_JOINTS = 2
SEARCH_FRACTION = 0.25  # of the joint spacing, the farthest a station may move


def default_joint_count(spine_length: float, median_width: float) -> int:
    """How many joints a body gets when the user leaves the count open."""
    if median_width <= 0:
        return MIN_DEFAULT_JOINTS
    return min(max(MIN_DEFAULT_JOINTS, math.floor(spine_length / (WIDTHS_PER_JOINT * median_width))), MAX_JOINTS)


def _merged(zones: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Touching spans joined into one; the spans come in spine order."""
    merged: list[tuple[float, float]] = []
    for low, high in zones:
        if merged and merged[-1][1] >= low:
            merged[-1] = (merged[-1][0], high)
        else:
            merged.append((low, high))
    return merged


def _station_warnings(stations: list[JointStation], settings: Settings) -> list[Message]:
    return [warning for station in stations for warning in station_warnings(station, station.index + 1,
                                                                            settings.motion)]


def _rigid_zone_warnings(zones: list[tuple[float, float]]) -> list[Message]:
    return [Message("rigid_zone", f"The body is too thin for a joint between {low:.0f} mm and {high:.0f} mm "
                                  "along its length, so that span stays rigid.")
            for low, high in zones]


def _raised_zone_warnings(zones: list[tuple[float, float]]) -> list[Message]:
    return [Message("raised_joint", f"The body does not touch the plate between {low:.0f} mm and {high:.0f} mm "
                                    "along its length, so a joint there would start in the air. That span "
                                    "stays rigid.")
            for low, high in zones]


def _chain_plan(solid: Manifold, spine: Spine, settings: Settings) -> JointPlan:
    """Rigid zones are spans of the spine, in mm from its start."""
    count = settings.joint_count
    if count is None:
        count = default_joint_count(spine.length, float(np.median(spine.widths)))
    spacing = spine.length / (count + 1)
    stations: list[JointStation] = []
    nearby = nearby_body(solid)
    zones: dict[Outcome, list[tuple[float, float]]] = {Outcome.THIN: [], Outcome.RAISED: []}
    for joint in range(count):
        target = spacing * (joint + 1)
        search = find_station(nearby, spine, settings, target, SEARCH_FRACTION * spacing, stations)
        if search.station is not None:
            stations.append(search.station)
        elif search.outcome in zones:
            zones[search.outcome].append((0.0 if joint == 0 else target - spacing / 2,
                                   spine.length if joint == count - 1 else target + spacing / 2))

    thin, raised = _merged(zones[Outcome.THIN]), _merged(zones[Outcome.RAISED])
    warnings = _rigid_zone_warnings(thin) + _raised_zone_warnings(raised) + _station_warnings(stations, settings)
    if 0 < len(stations) < count:
        warnings.append(Message("fewer_joints", f"Only {len(stations)} of {count} joints fit this model."))
    stops = [] if stations else [no_joint_stop()]
    return JointPlan(stations, _merged(sorted(thin + raised)), warnings, stops,
                     [(float(x), float(y)) for x, y in spine.points])


class ChainStrategy:
    def make_plan(self, mesh: Mesh, settings: Settings) -> JointPlan:
        solid = lying_solid(mesh)
        if isinstance(solid, Message):
            return stopped(solid)
        spine = find_spine(solid)
        if spine is None:
            return stopped(no_joint_stop())
        return _chain_plan(solid, spine, settings)
