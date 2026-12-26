# SPDX-License-Identifier: GPL-3.0-or-later
"""A test part for finding which joint clearance works on a given printer.

Five bars, each with one Small joint at a different clearance. The head link of each bar
carries notches on its far end, so the printed part tells you which bar you are holding. The
bars go through the same `build` and `verify` as real models.
This module does not import orca.
"""
from __future__ import annotations

from manifold3d import Manifold

from .builder import build
from .mesh import Mesh, to_mesh
from .plan import JointPlan, JointStation
from .verify import verify

COUPON_CLEARANCES = (0.25, 0.30, 0.35, 0.40, 0.45)  # mm; notch n marks entry n - 1
BAR_LENGTH = 40.0  # mm
BAR_WIDTH = 14.0  # mm; the narrowest body a Small joint fits
BAR_HEIGHT = 9.0  # mm
PAIR_SPACING = 20.0  # mm along Y between the bars' starting edges
COUPON_MOTION = 30.0  # degrees each way
COUPON_JOINT_SIZE = "small"
COUPON_JOINT_TYPE = "vertical_hinge"
COUPON_CUT_SHAPE = "arc"
NOTCH_SIZE = 1.0  # mm wide, long and deep
NOTCH_PITCH = 2.0  # mm between notch centers along Y
LAST_NOTCH_COUNT = len(COUPON_CLEARANCES)
# Where the part's low corner sits on the plate. The result keeps its coordinates, so this keeps it
# clear of the X1 Carbon's excluded bed corner (0 to 18 mm by 0 to 28 mm).
PLATE_OFFSET = (60.0, 60.0)  # mm


class CouponError(Exception):
    """A bar of the coupon did not build into two free links."""


def clearance_for_notch(notch: int) -> float:
    """The clearance of the bar marked with `notch` notches (1 to 5)."""
    if not 1 <= notch <= LAST_NOTCH_COUNT:
        raise ValueError(f"notch count must be 1 to {LAST_NOTCH_COUNT}, got {notch}")
    return COUPON_CLEARANCES[notch - 1]


def _notched_bar(notch_count: int, y_start: float) -> Manifold:
    """A bar with `notch_count` notches on the top edge of its low-X end face."""
    bar = Manifold.cube((BAR_LENGTH, BAR_WIDTH, BAR_HEIGHT)).translate((0.0, y_start, 0.0))
    middle = y_start + BAR_WIDTH / 2
    for index in range(notch_count):
        center = middle + (index - (notch_count - 1) / 2) * NOTCH_PITCH
        # The notch box reaches past the end and top faces so the cut is clean.
        notch = Manifold.cube((2 * NOTCH_SIZE, NOTCH_SIZE, 2 * NOTCH_SIZE)).translate(
            (-NOTCH_SIZE, center - NOTCH_SIZE / 2, BAR_HEIGHT - NOTCH_SIZE))
        bar = bar - notch
    return bar


def _plan_for(clearance: float, y_start: float) -> JointPlan:
    station = JointStation(
        index=0, x=BAR_LENGTH / 2, y=y_start + BAR_WIDTH / 2, z=BAR_HEIGHT / 2,
        direction_x=1.0, direction_y=0.0, joint_type=COUPON_JOINT_TYPE, cut_shape=COUPON_CUT_SHAPE,
        size=COUPON_JOINT_SIZE, clearance=clearance, motion=COUPON_MOTION, width=BAR_WIDTH,
        z_low=0.0, z_high=BAR_HEIGHT, moved=False)
    return JointPlan(stations=[station], rigid_zones=[], warnings=[], stops=[], spine=[])


def _min_x(shell: Manifold) -> float:
    return shell.bounding_box()[0]


def make_coupon() -> list[Mesh]:
    """Two links per bar, five bars: the head link (low X) then the pin link, in notch order."""
    links: list[Mesh] = []
    for index, clearance in enumerate(COUPON_CLEARANCES):
        y_start = index * PAIR_SPACING
        plan = _plan_for(clearance, y_start)
        built = build(_notched_bar(index + 1, y_start), plan)
        check = verify(built, plan)
        if not check.ok:
            raise CouponError(f"the {clearance:.2f} mm bar failed: {check.problem}")
        placed = built.translate((PLATE_OFFSET[0], PLATE_OFFSET[1], 0.0))
        links += [to_mesh(shell) for shell in sorted(placed.decompose(), key=_min_x)]
    return links
