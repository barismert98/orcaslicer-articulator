# SPDX-License-Identifier: GPL-3.0-or-later
"""How much length along the body each joint takes, which sets how close two joints may stand.

The vertical hinge keeps the width rule it was proved with: 1.6 body widths.
The horizontal hinge and the ball joint take what their cut and pockets reach, so two of them
can stand nearer than that, never so near that their cuts overlap. This module does not import orca.
"""
from __future__ import annotations

from . import catalog
from .link_parts import POCKET_WALL
from .plan import BALL_TYPE, HORIZONTAL_HINGE_TYPE, JointStation

MIN_SPACING_FACTOR = 1.6  # stations stay at least this many body widths apart
GEOMETRIC_TYPES = (HORIZONTAL_HINGE_TYPE, BALL_TYPE)  # the types whose footprint comes from their shapes
# Each side of a joint keeps half a pocket wall clear, so between two joints a whole wall of body stays.
SIDE_MARGIN = POCKET_WALL / 2  # mm


def footprint(station: JointStation) -> float:
    """The length along the body, centered on the station point, that the joint takes in mm.

    Two stations are far enough apart when their distance is at least the larger footprint: half
    of each then fits between them, so nothing of one reaches into the other."""
    if station.joint_type in GEOMETRIC_TYPES:
        return 2 * (catalog.joint_type(station.joint_type).reach_along_body(station) + SIDE_MARGIN)
    return MIN_SPACING_FACTOR * station.width
