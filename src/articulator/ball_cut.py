# SPDX-License-Identifier: GPL-3.0-or-later
"""The cone cut of the ball joint: a gap shaped like a lampshade around the body's axis.

The first segment ends in a flat cone pointing at the second, which ends in the matching hollow;
both faces lean FACE_LEAN from the cross section. A cone of revolution about the body's axis is
unchanged by a twist about that axis, and a tilt about the ball's center, behind the cut, closes
the gap only past twice the lean. Every face is 90 - FACE_LEAN degrees from horizontal.

The cut sits CUT_OFFSET past the ball's center along the body, so the socket keeps a wall in
front of the ball. Built in the joint's frame: +X along the body toward the second segment,
origin on the ball's center, Z up. This module does not import orca.
"""
from __future__ import annotations

import math

from manifold3d import CrossSection, Manifold

from .link_sizes import BallSpec, link_size
from .plan import CIRCULAR_SEGMENTS, MAX_CLEARANCE, JointStation, local_to_world, local_z_range

JOINT_NAME = "ball_joint"
FACE_LEAN = 15.0  # degrees each face leans; together 30, 10 over the 20 degree cone
SOCKET_WALL = 1.2  # mm of the first segment between the ball's room and its cut face, at 0.45 mm
CUTTER_PADDING = 1.0  # mm the cutter reaches past the body on every side
AXIS_OVERLAP = 1.0  # mm profiles cross the axis by; revolve keeps only the positive side
QUARTER_TURN = 90.0  # degrees
FAR = 1000.0  # mm; past any body, for half spaces


def face_slope() -> float:
    return math.tan(math.radians(FACE_LEAN))


def cut_offset(spec: BallSpec) -> float:
    """How far past the ball's center the cut's middle lies: the ball's room at the widest
    clearance, the socket wall and the gap's half width at that clearance."""
    return spec.ball_radius + 2 * MAX_CLEARANCE + SOCKET_WALL


def first_face_x(spec: BallSpec, clearance: float, radius: float) -> float:
    """Where along the body the first segment's face lies, `radius` from the body's axis."""
    return cut_offset(spec) - clearance - radius * face_slope()


def second_face_x(spec: BallSpec, clearance: float, radius: float) -> float:
    return cut_offset(spec) + clearance + radius * face_slope()


def along_body(profile: CrossSection) -> Manifold:
    """A (radius, length along the body) profile revolved about the body's axis."""
    return profile.revolve(CIRCULAR_SEGMENTS).rotate((0.0, QUARTER_TURN, 0.0))


def first_side(spec: BallSpec, clearance: float, reach: float) -> Manifold:
    """The first segment's side of a cut whose faces meet the axis `clearance` from the middle,
    out to `reach` from the axis."""
    return along_body(CrossSection([[
        (-AXIS_OVERLAP, -FAR), (reach, -FAR), (reach, first_face_x(spec, clearance, reach)),
        (-AXIS_OVERLAP, first_face_x(spec, clearance, -AXIS_OVERLAP)),
    ]]))


def gap(spec: BallSpec, clearance: float, reach: float) -> Manifold:
    """The gap between the two faces, out to `reach` from the axis."""
    return along_body(CrossSection([[
        (-AXIS_OVERLAP, first_face_x(spec, clearance, -AXIS_OVERLAP)),
        (reach, first_face_x(spec, clearance, reach)),
        (reach, second_face_x(spec, clearance, reach)),
        (-AXIS_OVERLAP, second_face_x(spec, clearance, -AXIS_OVERLAP)),
    ]]))


def section_reach(station: JointStation) -> float:
    """How far from the body's axis the cut must reach to cross the whole section."""
    z_low, z_high = local_z_range(station)
    return math.hypot(station.width / 2, max(-z_low, z_high)) + CUTTER_PADDING


class BallCut:
    def head_radius(self, station: JointStation) -> float:
        return 0.0

    def center_offset(self, station: JointStation) -> float:
        """How far ahead of the station point, along the body, the cut's middle lies."""
        return cut_offset(link_size(JOINT_NAME, station.size))

    def cutter(self, station: JointStation) -> Manifold:
        spec = link_size(JOINT_NAME, station.size)
        return gap(spec, station.clearance, section_reach(station)).transform(local_to_world(station))
