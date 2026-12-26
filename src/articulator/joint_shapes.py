# SPDX-License-Identifier: GPL-3.0-or-later
"""What a joint takes away from the body, built once while its spot is checked.

Every check of a spot needs the same cut and the same room around the joint, and building them costs more than
asking about them. This module does not import orca.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np
from manifold3d import Manifold

from . import catalog
from .catalog import CutShape, JointType
from .plan import JointStation

KEPT_SHAPES = 4  # stations; the checks of one spot and size follow each other
Box = tuple[float, ...]  # a bounding box: the lowest x, y, z, then the highest


@dataclass(frozen=True)
class JointShapes:
    station: JointStation
    cut_shape: CutShape
    joint_type: JointType

    @cached_property
    def cutter(self) -> Manifold:
        return _built(self.cut_shape.cutter(self.station))

    @cached_property
    def cavity(self) -> Manifold:
        return _built(self.joint_type.cavity(self.station))

    @cached_property
    def taken_away(self) -> Manifold:
        """The cut and the room around the joint, which Create removes from the body."""
        return _built(self.cutter + self.cavity)

    @cached_property
    def box(self) -> Box:
        """The bounding box of what is taken away, known without joining the two."""
        one, other = self.cutter.bounding_box(), self.cavity.bounding_box()
        return *map(min, one[:3], other[:3]), *map(max, one[3:], other[3:])

    @cached_property
    def _corners(self) -> np.ndarray:
        return np.vstack([np.asarray(shape.to_mesh64().vert_properties)[:, :2] for shape in (self.cutter, self.cavity)])

    def apart_from(self, other: JointShapes) -> bool:
        """Whether a straight line on the plate has all of one joint's shapes on one side and all of the other's
        on the other: then they cannot meet, and no boolean has to say so. The lines tried are those across
        either joint's direction and across the way from one to the other."""
        one, two = self.station, other.station
        for axis in ((two.x - one.x, two.y - one.y), (one.direction_x, one.direction_y), (two.direction_x, two.direction_y)):
            own, others = self._corners @ axis, other._corners @ axis
            if own.max() < others.min() or others.max() < own.min():
                return True
        return False


def _built(shape: Manifold) -> Manifold:
    """The shape itself, worked out now: manifold3d puts a boolean off, and would do it again in every later one."""
    shape.status()
    return shape


def shapes_of(station: JointStation) -> JointShapes:
    """The station's shapes. Its place in the plan does not change them."""
    return _shapes_of(replace(station, index=0, request=None, moved=False),
                      catalog.cut_shape(station.cut_shape), catalog.joint_type(station.joint_type))


@lru_cache(maxsize=KEPT_SHAPES)
def _shapes_of(station: JointStation, cut_shape: CutShape, joint_type: JointType) -> JointShapes:
    return JointShapes(station, cut_shape, joint_type)
