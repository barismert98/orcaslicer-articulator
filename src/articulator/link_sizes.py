# SPDX-License-Identifier: GPL-3.0-or-later
"""The sizes the horizontal hinge and the ball joint come in, and where each is proven centered.

The values come from the geometry probes in tests/test_horizontal_hinge.py and tests/test_ball_joint.py.
This module does not import orca.
"""
from __future__ import annotations

from dataclasses import dataclass

from .plan import FLEXI_PIN_TYPE, HINGE_TYPE, JointStation, SizeSpec, flexi_pin_size, size_named

@dataclass(frozen=True)
class AxleSpec:
    """A horizontal hinge size. Lengths along the axle are measured from the joint's middle."""
    name: str
    hub_radius: float  # mm, the round part of every knuckle around the axle
    cone_radius: float  # mm, the base of each axle cone on the middle knuckle
    center_half_width: float  # mm, half the middle knuckle along the axle
    knuckle_width: float  # mm, each outer knuckle along the axle
    min_width: float  # mm the body needs across the joint, with the axle across the body
    min_height: float  # mm the body needs along Z


@dataclass(frozen=True)
class BallSpec:
    """A ball joint size."""
    name: str
    ball_radius: float  # mm, the ball's round upper part
    neck_width: float  # mm across the body, the upright neck from the ball to its segment
    min_width: float  # mm the body needs across the joint
    min_height: float  # mm the body needs along Z


JointSpec = AxleSpec | BallSpec

# The round limbs (diameters in mm, low to high, inclusive) a size is admitted on in centered placement.
# Each horizontal hinge range was stepped at 1 mm in tests/test_horizontal_hinge.py on the seven proof meshes of tests/proof.py (regular polygons of 42 sides on
# a facet and on a corner, 46 on a facet and on a corner, 64 on a facet and on a corner, 128 on a corner: the
# coarsest the circle gate admits and the usual cylinders), at all five clearances the page offers (0.25 to 0.45 in 0.05
# steps), and every print rule holds at every step on every mesh. A mesh whose section lies below the range's
# lower end is outside it (a polygon on a facet is a little lower than its circle is wide), so the first
# diameter of a range is proven on the meshes that reach it. The upper ends stop at the first diameter where
# the joint-added unsupported area of a layer passes 1.0 mm^2 on one of the meshes (mostly the 42-, 46- and
# 64-sided ones lying on a facet): small 23 mm, medium 32, large 40. The large size's lower end moved up for
# the same reason (26 mm fails on the 46-sided corner mesh). Outside a range the rules are not proven: pass/fail
# is not monotone in the diameter. The ranges the 64-sided corner mesh alone allowed were 15-27 / 20-35 / 25-60.
CENTERED_WIDTH_RANGE: dict[str, dict[str, tuple[float, float]]] = {
    "horizontal_hinge": {"small": (15.0, 22.0), "medium": (20.0, 31.0), "large": (27.0, 39.0)},
    "ball_joint": {"small": (33.0, 60.0), "medium": (36.0, 60.0), "large": (40.0, 60.0)},
}

# The ball joint's ranges come from tests/test_ball_joint.py (circular limbs only, the six proof meshes, all five clearances 0.25, 0.30, 0.35, 0.40, 0.45;
# every size passed from its floor up to 60 mm on every mesh, where the range stops by choice).
# The slot for the fin opens the limb's whole width near the plate, so the flank strips beside it start in
# the air; their joint-added unsupported area alternates with the layer grid as the diameter changes (1 to
# 2.7 mm^2 below 33 mm) and falls with the diameter. The ranges are the stretches where every integer
# diameter passes at all five clearances; below them it is refused, and above 60 mm it is not probed.

# Degrees a centered ball's second segment tilts freely in its worst direction while twisted 20 degrees: the
# smallest value measured (bisection, 0.1 degree steps) over each size's whole range at clearance 0.25, where it is
# least (0.45 gives about 2 degrees more). It falls as the limb grows (small 5.6 degrees on 33 mm, 4.0 on 44 mm, 3.4 on
# 50 mm, then rises again to 4.7 on 60 mm; medium 5.2 on 36 mm, 3.2 on 54 mm; large 4.7 on 40 mm, 3.0 on 57 mm).
# The plate placement keeps about 8: the fin to the plate swings its foot far.
# The probe in tests/test_ball_joint.py pins these.
CENTERED_COMBINED_FREE_TILT: dict[str, float] = {"small": 3.4, "medium": 3.2, "large": 3.0}

# Degrees a centered horizontal hinge's second segment swings down about its axle before anything
# touches: the smallest value measured over the size's whole range, all five offered clearances, in 1 degree
# steps (the probe asserts it). The axle sits at mid-height, so this is the hinge's own limit.
CENTERED_DOWN_SWING: dict[str, float] = {"small": 38.0, "medium": 37.0, "large": 36.0}

LINK_SIZES: dict[str, list[JointSpec]] = {  # smallest first
    "horizontal_hinge": [
        AxleSpec("small", 3.0, 1.8, 1.6, 2.8, 13.0, 10.5),
        AxleSpec("medium", 3.5, 2.1, 1.9, 3.2, 14.5, 12.0),
        AxleSpec("large", 4.0, 2.4, 2.2, 3.6, 16.0, 13.0),
    ],
    "ball_joint": [
        BallSpec("small", 3.6, 1.6, 11.0, 12.5),
        BallSpec("medium", 4.0, 1.8, 11.5, 13.5),
        BallSpec("large", 4.5, 2.0, 12.5, 15.0),
    ],
}


def link_size(joint_type: str, name: str) -> JointSpec:
    for spec in LINK_SIZES.get(joint_type, []):
        if spec.name == name:
            return spec
    raise ValueError(f"unknown joint size: {joint_type!r} {name!r}")


def centered_width_range(joint_type: str, name: str) -> tuple[float, float] | None:
    """The round limbs (low, high diameter in mm) a size is admitted on in centered placement, or None."""
    return CENTERED_WIDTH_RANGE.get(joint_type, {}).get(name)


def spec_for(joint_type: str, name: str) -> SizeSpec | JointSpec:
    """The size a joint of this type has under this name, from the type's own table."""
    if joint_type == HINGE_TYPE:
        return size_named(name)
    if joint_type == FLEXI_PIN_TYPE:
        return flexi_pin_size(name)
    return link_size(joint_type, name)


def station_spec(station: JointStation) -> SizeSpec | JointSpec:
    """The size spec of a station. The one place that picks the table by joint type, so a horizontal
    hinge or a ball joint is never measured against the vertical hinge's table."""
    return spec_for(station.joint_type, station.size)
