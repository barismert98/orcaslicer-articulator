# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks that hold for a joint plan from any strategy, and the measurement they rest on.

This module does not import orca.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from manifold3d import Manifold

from .footprint import footprint
from .link_sizes import JointSpec, station_spec
from .nearby_body import NearbyBody, nearby_body
from .plan import JointPlan, JointStation, Message, SizeSpec
from .sections import FIT_TOLERANCE, Section, measure_section


def no_joint_stop() -> Message:
    return Message("no_joint", "No joint fits this model.")


def fits(spec: SizeSpec | JointSpec, section: Section) -> bool:
    """Whether a joint of this size fits the body at this section."""
    return (section.width >= spec.min_width - FIT_TOLERANCE
            and section.height >= spec.min_height - FIT_TOLERANCE)


def too_close(first: JointStation, second: JointStation) -> bool:
    """Whether two stations are nearer than the larger footprint of the two allows."""
    distance = float(np.hypot(first.x - second.x, first.y - second.y))
    return distance < max(footprint(first), footprint(second))


def _size_still_fits(station: JointStation, nearby: NearbyBody) -> bool:
    direction = station.direction_x, station.direction_y
    body = nearby.across(station.x, station.y, direction, station.width / 2)
    section = measure_section(body, station.x, station.y, *direction)
    return section is not None and fits(station_spec(station), section)


def _usable_stations(plan: JointPlan, solid: Manifold) -> list[JointStation]:
    """The stations that fit, in order; of two that are too close, the earlier one stays."""
    kept: list[JointStation] = []
    nearby = nearby_body(solid)
    for station in plan.stations:
        if _size_still_fits(station, nearby) and not any(too_close(station, other) for other in kept):
            kept.append(station)
    return kept


def _renumbered(messages: list[Message], new_index: dict[int, int]) -> list[Message]:
    """The messages with their stations renumbered; those about a dropped station are left out."""
    kept: list[Message] = []
    for message in messages:
        if message.station is None:
            kept.append(message)
        elif message.station in new_index:
            kept.append(replace(message, station=new_index[message.station]))
    return kept


def validate(plan: JointPlan, solid: Manifold) -> JointPlan:
    """A copy of the plan without stations that cannot be built, with the warnings and stops
    that follow. Stations are renumbered so `index` stays each station's list position."""
    kept = _usable_stations(plan, solid)
    new_index = {station.index: position for position, station in enumerate(kept)}
    stations = [replace(station, index=new_index[station.index]) for station in kept]
    warnings = _renumbered(plan.warnings, new_index)
    stops = _renumbered(plan.stops, new_index)

    removed = len(plan.stations) - len(kept)
    if removed:
        warnings.append(Message("fewer_joints", f"{removed} joint(s) were removed: the body is too "
                                                "narrow for them or they sit too close together."))
    if stations and not any(m.code == "detail_loss" for m in warnings):
        warnings.append(Message("detail_loss", "Surface detail along the curved cuts will be lost."))
    if not stations and not stops:
        stops.append(no_joint_stop())
    return replace(plan, stations=stations, rigid_zones=list(plan.rigid_zones), warnings=warnings,
                   stops=stops, spine=list(plan.spine))
