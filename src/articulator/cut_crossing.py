# SPDX-License-Identifier: GPL-3.0-or-later
"""Whether two joints of different parts get in each other's way.

Parts the user draws may cross others. The distance rule looks at the joints' middles only, so on a wide body
one cut could run through another joint, or across another cut, and the pieces would not come apart as planned.
This module does not import orca.
"""
from __future__ import annotations

from manifold3d import Manifold

from .joint_shapes import Box, JointShapes, shapes_of
from .plan import JointStation

CROSSING_VOLUME = 1e-3  # mm^3 of body that two joints both take away and that is only boolean noise


def _boxes_overlap(one: Box, other: Box) -> bool:
    return all(one[axis] <= other[axis + 3] and other[axis] <= one[axis + 3] for axis in range(3))


class PlacedCuts:
    """What the joints placed so far take away from the body."""

    def __init__(self) -> None:
        self._placed: list[JointShapes] = []

    def add(self, station: JointStation) -> None:
        self._placed.append(shapes_of(station))

    def leave_room_for(self, station: JointStation, solid: Manifold) -> bool:
        """Whether the station takes away no body that another joint takes away too."""
        own = shapes_of(station)
        near = [other for other in self._placed if _boxes_overlap(own.box, other.box) and not own.apart_from(other)]
        return not any((own.taken_away ^ other.taken_away ^ solid).volume() > CROSSING_VOLUME for other in near)
