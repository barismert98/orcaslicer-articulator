# SPDX-License-Identifier: GPL-3.0-or-later
"""The piece of the body around the spot being checked, so a check's cost does not grow with the model.

Every answer it gives is the whole body's: a piece is used only where what is asked lies well inside it.
This module does not import orca.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from manifold3d import Error, Manifold

from .joint_shapes import shapes_of
from .link_parts import SECTION_REACH_MARGIN
from .plan import CENTERED_PLACEMENT, JointStation
from .sections import SLAB_THICKNESS, measure_section

CHECK_MARGIN = 4.0  # mm past the joint's shapes; the checks read at most 3 mm past them
SPARE = 40.0  # mm more than asked for, so the next sizes, spots and joints find the piece already cut
KEPT_BODIES = 2


@dataclass(frozen=True)
class _Piece:
    """The body over a rectangle of the plate."""
    solid: Manifold
    low: np.ndarray  # world x, y
    high: np.ndarray

    def covers(self, low: np.ndarray, high: np.ndarray) -> bool:
        return bool((low >= self.low).all() and (high <= self.high).all())

    def room_around(self, point: np.ndarray) -> float:
        """mm from a point to the nearest side of the rectangle."""
        return float(min(*(point - self.low), *(self.high - point)))


class NearbyBody:
    """Hands out pieces of one body and keeps them, so spots near each other share a piece."""

    def __init__(self, solid: Manifold):
        self.solid = solid
        self._pieces: list[_Piece] = []

    def across(self, x: float, y: float, direction: tuple[float, float], reach: float) -> Manifold:
        """A body that reads the same as the whole one across this direction at this point. `reach` is how far
        to each side it is looked for first."""
        middle = np.array([x, y])
        piece = self._over(middle - reach, middle + reach)
        section = measure_section(piece.solid, x, y, *direction)
        # Where nothing of the piece lies on the point, nothing of the body does.
        if section is None or abs(section.center) + section.width / 2 < piece.room_around(middle) - SLAB_THICKNESS:
            return piece.solid
        return self.solid

    def around(self, station: JointStation) -> Manifold:
        """A body that answers the checks of this joint as the whole one does."""
        box = np.array(shapes_of(station).box)
        middle = np.array([station.x, station.y])
        reach = station.width + (SECTION_REACH_MARGIN if station.placement == CENTERED_PLACEMENT else 0.0)
        return self._over(np.minimum(box[:2], middle - reach) - CHECK_MARGIN,
                          np.maximum(box[3:5], middle + reach) + CHECK_MARGIN).solid

    def _over(self, low: np.ndarray, high: np.ndarray) -> _Piece:
        """The oldest piece that will do, so that planning the same again gives the same to the last bit."""
        found = next((piece for piece in self._pieces if piece.covers(low, high)), None)
        if found is None:
            found = self._cut(low - SPARE, high + SPARE)
            self._pieces.append(found)
        return found

    def _cut(self, low: np.ndarray, high: np.ndarray) -> _Piece:
        box = self.solid.bounding_box()
        bottom, top = box[2] - SPARE, box[5] + SPARE
        piece = self.solid ^ Manifold.cube((*(high - low), top - bottom)).translate((*low, bottom))
        # Worked out now, not again in every check. A cut that failed would refuse every joint in it.
        if piece.status() != Error.NoError:
            piece = self.solid
        return _Piece(piece, low, high)


@lru_cache(maxsize=KEPT_BODIES)
def nearby_body(solid: Manifold) -> NearbyBody:
    """The body's own one, kept from planning to checking the plan and to the next plan."""
    return NearbyBody(solid)
