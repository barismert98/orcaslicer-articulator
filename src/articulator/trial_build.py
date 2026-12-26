# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds one joint on the body around it, as Create will, before the joint is promised.

The planner's checks look at the joint's own shape. Where a body bends or its sides slant, a cut can still leave
a crumb or a gap under the clearance, and Create would fail over that one joint. This module does not import orca.
"""
from __future__ import annotations

from dataclasses import replace

from manifold3d import Manifold

from .builder import BuildError, parts_after
from .joint_shapes import shapes_of
from .plan import JointPlan, JointStation
from .verify import verify_parts

MARGIN = 3.0  # mm of body kept around what the joint takes away


def builds_cleanly(station: JointStation, body: Manifold, whole: Manifold) -> bool:
    """Whether the joint alone parts the body around it and keeps its clearance.

    Asked of the piece of the body the planner holds, and of the whole one before the joint is refused: about
    once in a thousand joints manifold3d leaves a dent in a faultless one, and which one hangs on the last bits."""
    return _builds_on(station, body) or _builds_on(station, whole)


def _builds_on(station: JointStation, solid: Manifold) -> bool:
    near = _body_around(station, solid)
    shells = near.decompose()
    plan = JointPlan([replace(station, index=0)], [], [], [], [])
    try:
        links = parts_after(shells, near, plan)
    except BuildError:
        return False
    return verify_parts(links, plan, input_shells=len(shells), gap_search=station.clearance).ok


def _body_around(station: JointStation, solid: Manifold) -> Manifold:
    box = shapes_of(station).box
    size = tuple(box[axis + 3] - box[axis] + 2 * MARGIN for axis in range(3))
    return solid ^ Manifold.cube(size).translate(tuple(low - MARGIN for low in box[:3]))
