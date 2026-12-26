# SPDX-License-Identifier: GPL-3.0-or-later
"""Spreads joints evenly over a flexible stretch: at the centers of equal cells, or, where the user has
pinned joints, evenly between them. This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .part_fit import Stretch
from .spine import Spine, point_at

HALF_CELL = 0.5  # cells between a stretch's end and its first joint
WHOLE_CELL = 1.0  # cells between a pinned joint and the next one


@dataclass(frozen=True)
class Spot:
    """Where one joint is wanted."""
    distance: float  # mm along the path
    cell: Stretch  # the piece of the stretch that is nearer to this joint than to the next ones
    stretch: Stretch
    pinned: bool
    skipped: bool = False

    @property
    def length(self) -> float:
        return self.cell[1] - self.cell[0]


def spread_joints(path: Spine, stretch: Stretch, pinned: Sequence[float], skipped: Sequence[float],
                  needed: Callable[[float], float]) -> list[Spot]:
    """As many evenly spread spots as keep `needed` mm from each other, at least one, in path order.

    A pinned distance inside the stretch is a spot itself. A skipped one marks the spot whose cell it lies in,
    so the same joint stays away after the stretch has changed a little."""
    pins = sorted({distance for distance in pinned if stretch[0] <= distance <= stretch[1]})
    bounds = [stretch[0], *pins, stretch[1]]
    spots = {distance: True for distance in pins}
    for low, high in zip(bounds[:-1], bounds[1:]):
        spots |= {distance: False for distance in _fill(path, (low, high), low in pins, high in pins, needed)
                  if distance not in spots}
    return [_with_skips(spot, skipped) for spot in _with_cells(sorted(spots.items()), stretch)]


def _fill(path: Spine, gap: Stretch, after_pin: bool, before_pin: bool, needed: Callable[[float], float]) -> list[float]:
    """The spots of one gap between two pinned joints, or between one and the end of the stretch."""
    lead, trail = (WHOLE_CELL if pin else HALF_CELL for pin in (after_pin, before_pin))
    pin_before, pin_after = gap[:1] if after_pin else (), gap[1:] if before_pin else ()
    fewest = 0 if after_pin or before_pin else 1
    for count in range(_most(gap, lead + trail, needed), fewest, -1):
        spots = _even_spots(gap, count, lead, trail)
        if _far_enough_apart(path, [*pin_before, *spots, *pin_after], needed):
            return spots
    return _even_spots(gap, fewest, lead, trail)


def _most(gap: Stretch, ends: float, needed: Callable[[float], float]) -> int:
    """No more joints than this can fit, even at the narrowest spot of the gap."""
    distances = np.linspace(*gap, math.ceil(gap[1] - gap[0]) + 1)
    rooms = [room for room in map(needed, distances) if room > 0.0]
    return math.floor((gap[1] - gap[0]) / min(rooms) + 1 - ends) + 1 if rooms else 0


def _even_spots(gap: Stretch, count: int, lead: float, trail: float) -> list[float]:
    if count == 0:
        return []
    cell = (gap[1] - gap[0]) / (count - 1 + lead + trail)
    return [gap[0] + (lead + place) * cell for place in range(count)]


def straight_distance(path: Spine, first: float, second: float) -> float:
    """mm between two spots as the crow flies: what the planner's distance rule measures."""
    return math.dist(point_at(path, first), point_at(path, second))


def _far_enough_apart(path: Spine, spots: list[float], needed: Callable[[float], float]) -> bool:
    return all(straight_distance(path, spot, after) >= max(needed(spot), needed(after))
               for spot, after in zip(spots[:-1], spots[1:]))


def _with_cells(spots: list[tuple[float, bool]], stretch: Stretch) -> list[Spot]:
    distances = [distance for distance, _ in spots]
    edges = [stretch[0], *((here + after) / 2 for here, after in zip(distances[:-1], distances[1:])), stretch[1]]
    return [Spot(distance, (edges[place], edges[place + 1]), stretch, pinned)
            for place, (distance, pinned) in enumerate(spots)]


def _with_skips(spot: Spot, skipped: Sequence[float]) -> Spot:
    """A pinned joint is never skipped. Each skipped distance empties one cell: the first of two it lies between."""
    is_first = spot.cell[0] == spot.stretch[0]
    hit = any((spot.cell[0] < distance or is_first and distance == spot.cell[0]) and distance <= spot.cell[1]
              for distance in skipped)
    return replace(spot, skipped=hit and not spot.pinned)
