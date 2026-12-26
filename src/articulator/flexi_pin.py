# SPDX-License-Identifier: GPL-3.0-or-later
"""The Flexi pin: the vertical hinge at flexi-toy scale, many joints close together along a body.

The joint itself is `VerticalHinge` with the `ArcCut`; its sizes come from `plan.FLEXI_PIN_SIZES`.
This module holds what is Flexi's own: how close two joints may stand. This module does not import orca.
"""
from __future__ import annotations

import math

from .arc_cut import HEAD_EDGE_MARGIN
from .plan import ARC_GAP, SizeSpec
from .vertical_hinge import HOLE_WALL

PITCH_STEP = 0.1  # mm the shortest pitch is rounded up to


def pitch(spec: SizeSpec, width: float, clearance: float) -> float:
    """The shortest distance between two Flexi pins on a body `width` mm wide, in mm.

    The next joint's arc cut runs round its head at the head's radius, so between it and this joint's
    hole a wall of `HOLE_WALL` must stay: head radius, arc gap, hole radius and that wall."""
    head_radius = width / 2 - HEAD_EDGE_MARGIN
    hole_radius = spec.pin_diameter / 2 + clearance
    shortest = head_radius + ARC_GAP + hole_radius + HOLE_WALL
    return math.ceil(round(shortest / PITCH_STEP, 6)) * PITCH_STEP
