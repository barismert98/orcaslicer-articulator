# SPDX-License-Identifier: GPL-3.0-or-later
"""The curved cut that separates a head from the socket it turns in.

A thin annulus faces the pin link, and past the angle where the head would otherwise hit the
socket a wedge opens up to free the swing. The wedge's far end also keeps the cut to a
corridor around the station. Built in the joint's local frame. This module does not import orca.
"""
from __future__ import annotations

import math

from manifold3d import CrossSection, Manifold

from .plan import (
    ARC_GAP,
    CIRCULAR_SEGMENTS,
    FIRST_LAYER_HEIGHT,
    FIRST_LAYER_WIDENING,
    JointStation,
    local_to_world,
    local_z_range,
)

HEAD_EDGE_MARGIN = 1.0  # mm of body left beside the head on each side
RIGHT_ANGLE = 90.0  # degrees
WEDGE_END_ANGLE = 94.0  # degrees from +X
WEDGE_REACH_FACTOR = 1.5  # wedge outer radius, in body widths
CUTTER_END_PADDING = 1.0  # mm the cutter runs past each end of the part
ANNULUS_INTO_WEDGE = 1.0  # degrees of overlap, so the two pieces never merely touch
MASK_REACH_FACTOR = 2.0  # mask radius, in wedge radii
MASK_ARC_POINTS = 16  # points along a mask's far edge; its chords must clear the wedge radius


def _sector_mask(start_angle: float, end_angle: float, radius: float, z_from: float, z_to: float) -> Manifold:
    """A pie-slice prism, used to cut revolved rings to an angular range."""
    steps = [start_angle + (end_angle - start_angle) * i / (MASK_ARC_POINTS - 1) for i in range(MASK_ARC_POINTS)]
    arc = [(radius * math.cos(math.radians(a)), radius * math.sin(math.radians(a))) for a in steps]
    return CrossSection([[(0.0, 0.0)] + arc]).extrude(z_to - z_from).translate((0.0, 0.0, z_from))


def _ring(profile: list[tuple[float, float]]) -> Manifold:
    return CrossSection([profile]).revolve(CIRCULAR_SEGMENTS)


class ArcCut:
    def head_radius(self, station: JointStation) -> float:
        return station.width / 2 - HEAD_EDGE_MARGIN

    def center_offset(self, station: JointStation) -> float:
        return 0.0  # the cut curves around the station point

    def cutter(self, station: JointStation) -> Manifold:
        """The solid to remove from the body. Both rings share one facet grid, so they merge cleanly."""
        radius = self.head_radius(station)
        z_low, z_high = local_z_range(station)
        z_from, z_to = z_low - CUTTER_END_PADDING, z_high + CUTTER_END_PADDING
        limit = RIGHT_ANGLE - station.motion
        wedge_radius = WEDGE_REACH_FACTOR * station.width
        mask_radius = MASK_REACH_FACTOR * wedge_radius

        outer = radius + ARC_GAP
        relief_top = z_low + FIRST_LAYER_HEIGHT
        annulus = _ring([
            (radius, z_from),
            (outer + FIRST_LAYER_WIDENING, z_from),
            (outer + FIRST_LAYER_WIDENING, relief_top),
            (outer, relief_top + FIRST_LAYER_WIDENING),
            (outer, z_to),
            (radius, z_to),
        ]) ^ _sector_mask(-limit - ANNULUS_INTO_WEDGE, limit + ANNULUS_INTO_WEDGE, mask_radius, z_from, z_to)

        wedges = _ring([(radius, z_from), (wedge_radius, z_from), (wedge_radius, z_to), (radius, z_to)]) ^ (
            _sector_mask(limit, WEDGE_END_ANGLE, mask_radius, z_from, z_to)
            + _sector_mask(-WEDGE_END_ANGLE, -limit, mask_radius, z_from, z_to))
        return (annulus + wedges).transform(local_to_world(station))
