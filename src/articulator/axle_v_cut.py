# SPDX-License-Identifier: GPL-3.0-or-later
"""The V cut of the horizontal hinge: a wedge gap above the axle and one below it.

Seen along the axle, each segment ends in two faces through the axle line, one leaning back
above it and one below it, so the gap opens upward and downward and the second segment swings
up and down about the axle until the faces meet. Below the axle each face leans LOWER_FACE_LEAN
from upright, so it is FLANK_DEGREES from horizontal: steep enough to print over the gap.

The hinge's frame is the joint's frame turned about Z by the axle angle: X across the axle toward
the second segment, Y along the axle, Z up, origin on the station point.

This module does not import orca.
"""
from __future__ import annotations

import math

import numpy as np
from manifold3d import CrossSection, Manifold

from .plan import JointStation, local_to_world, local_z_range, rotation_about

FLANK_DEGREES = 50.0  # every face under the axle, from horizontal; 5 over the 45 degree rule
UPPER_FACE_LEAN = 20.0  # degrees each face above the axle leans from upright; 40 together
LOWER_FACE_LEAN = 90.0 - FLANK_DEGREES  # degrees each face below the axle leans from upright
CUTTER_PADDING = 1.0  # mm the cutter reaches past the body on every side
HALF_TURN = 180.0  # degrees; an axle turned by this is the same axle
QUARTER_TURN = 90.0  # degrees
MIN_AXLE_COSINE = 1e-3  # an axle closer than this to the body's direction is treated as along it


def effective_axle_angle(axle_angle: float) -> float:
    """The axle angle folded into (-90, 90]: an axle turned past 90 degrees is the same line as one
    turned back by 180, and folding it keeps the hinge frame's X toward the second segment."""
    folded = math.fmod(axle_angle, HALF_TURN)
    if folded > QUARTER_TURN:
        folded -= HALF_TURN
    elif folded <= -QUARTER_TURN:
        folded += HALF_TURN
    return folded


def hinge_to_world(station: JointStation) -> np.ndarray:
    """3x4 matrix from the hinge's frame to the world."""
    joint = local_to_world(station)
    turn = rotation_about((0.0, 0.0, 1.0), effective_axle_angle(station.axle_angle))
    return np.column_stack([joint[:, :3] @ turn, joint[:, 3]])


def band(section: CrossSection, y_from: float, y_to: float) -> Manifold:
    """A profile drawn in the hinge's (X, Z) plane, extruded along the axle from y_from to y_to."""
    return section.extrude(y_to - y_from).rotate((QUARTER_TURN, 0.0, 0.0)).translate((0.0, y_to, 0.0))


def _tan(degrees: float) -> float:
    return math.tan(math.radians(degrees))


def first_side(clearance: float, above: float, below: float, reach: float) -> CrossSection:
    """The first segment's side of the cut in the hinge's (X, Z) plane, `above` up and `below` down
    from the axle and `reach` back from it. Its two faces meet the axle line `clearance` from it."""
    return CrossSection([[
        (-clearance, 0.0),
        (-clearance - above * _tan(UPPER_FACE_LEAN), above),
        (-reach, above),
        (-reach, -below),
        (-clearance - below * _tan(LOWER_FACE_LEAN), -below),
    ]])


def gap_profile(clearance: float, above: float, below: float) -> CrossSection:
    """The wedge gaps between the two segments, pinched to twice the clearance at the axle."""
    upper, lower = above * _tan(UPPER_FACE_LEAN), below * _tan(LOWER_FACE_LEAN)
    return CrossSection([[
        (-clearance - lower, -below),
        (clearance + lower, -below),
        (clearance, 0.0),
        (clearance + upper, above),
        (-clearance - upper, above),
        (-clearance, 0.0),
    ]])


def _heights_around_axle(station: JointStation) -> tuple[float, float]:
    """How far the cutter reaches above and below the axle: the body plus its padding."""
    z_low, z_high = local_z_range(station)
    return z_high + CUTTER_PADDING, -z_low + CUTTER_PADDING


def cut_reach(station: JointStation) -> float:
    """How far from the axle, across it, the gap reaches: its width where it leaves the body."""
    above, below = _heights_around_axle(station)
    return station.clearance + max(above * _tan(UPPER_FACE_LEAN), below * _tan(LOWER_FACE_LEAN))


def along_body_reach(station: JointStation, extra: float = 0.0) -> float:
    """How far from the station point along the body the cut, grown by `extra` across the axle,
    reaches within the body's width: the strip it makes across the axle crosses the body obliquely
    once the axle is turned."""
    turn = math.radians(effective_axle_angle(station.axle_angle))
    cosine = max(math.cos(turn), MIN_AXLE_COSINE)
    return (cut_reach(station) + extra + station.width / 2 * abs(math.sin(turn))) / cosine


class AxleVCut:
    def head_radius(self, station: JointStation) -> float:
        return 0.0

    def center_offset(self, station: JointStation) -> float:
        return 0.0  # the cut passes through the axle, on the station point

    def cutter(self, station: JointStation) -> Manifold:
        above, below = _heights_around_axle(station)
        reach = cut_reach(station)
        turn = math.radians(effective_axle_angle(station.axle_angle))
        # Along the axle the cut must cross the whole body, which it meets obliquely once turned.
        cosine = max(math.cos(turn), MIN_AXLE_COSINE)
        half_length = (station.width / 2 + reach * abs(math.sin(turn))) / cosine + CUTTER_PADDING
        gap = band(gap_profile(station.clearance, above, below), -half_length, half_length)
        return gap.transform(hinge_to_world(station))
