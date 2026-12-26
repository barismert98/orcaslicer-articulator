# SPDX-License-Identifier: GPL-3.0-or-later
"""The one rule every centered joint passes: the limb is a circle of a diameter its size is proven on.

A centered joint is proven on round limbs only. A width and a height inside the proven range say
nothing about the shape between them: a diamond or a limb with a few coarse facets has both and still
prints the joint wrong, so the shape of the section is measured too. This module does not import orca.
"""
from __future__ import annotations

from manifold3d import Manifold

from .plan import JointStation, ROUND_SECTION_TOLERANCE
from .sections import radial_deviation

# Largest share of the section's mean radius that any point of its outline may stray from it (see
# sections.radial_deviation). A regular polygon of n sides reads (pi / n) squared over 3 whatever side is
# down: the 41-gon 0.001959, the 42-gon 0.001867, the 46-gon 0.00156, the 64-gon 0.00080, the 128-gon
# 0.00020; a 32-gon reads 0.0032, a 24-gon 0.0057, a 16-gon 0.013, a diamond 0.23. The value is the middle
# of the gap between the 42-gon and the 41-gon, because 42 sides are the fewest the range proofs cover
# (tests/proof.py): it admits every mesh at least that round, and refuses any coarser one at every turn.
CIRCLE_RADIAL_TOLERANCE = 0.00191


def is_circle(solid: Manifold, x: float, y: float, direction: tuple[float, float], width: float,
              z_low: float, z_high: float) -> bool:
    """Whether the section at a spine point is a circle: as wide as tall, and with every point of its
    outline within CIRCLE_RADIAL_TOLERANCE of the mean radius, however the section is turned."""
    if abs(width - (z_high - z_low)) > ROUND_SECTION_TOLERANCE:
        return False
    return radial_deviation(solid, x, y, *direction) <= CIRCLE_RADIAL_TOLERANCE


def within_centered_circle(station: JointStation, solid: Manifold, proven: tuple[float, float] | None) -> bool:
    """Whether a centered station stands in a circle whose width and height both lie in `proven`, the
    diameter range its size is proven on (None: not proven at all)."""
    if proven is None:
        return False
    low, high = proven
    height = station.z_high - station.z_low
    if not (low <= station.width <= high and low <= height <= high):
        return False
    return is_circle(solid, station.x, station.y, (station.direction_x, station.direction_y), station.width,
                     station.z_low, station.z_high)
