# SPDX-License-Identifier: GPL-3.0-or-later
"""The data a joint plan is made of, and the values every joint is built from.

This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .mesh import Mesh

DEFAULT_CLEARANCE = 0.35  # mm
MIN_CLEARANCE = 0.25  # mm
MAX_CLEARANCE = 0.45  # mm
DEFAULT_MOTION = 30.0  # degrees each way
MIN_MOTION = 15.0  # degrees each way
MAX_MOTION = 40.0  # degrees each way
MIN_JOINTS = 1
MAX_JOINTS = 24
MAX_PART_JOINTS = 64  # in the parts mode; tools/time_parts_plan.py times a preview of that size
HINGE_TYPE = "vertical_hinge"
HORIZONTAL_HINGE_TYPE = "horizontal_hinge"
BALL_TYPE = "ball_joint"
# The vertical hinge at flexi-toy scale, with its own size table; offered once a print settles the sizes.
FLEXI_PIN_TYPE = "flexi_pin"
JOINT_TYPES = (HINGE_TYPE, HORIZONTAL_HINGE_TYPE, BALL_TYPE)  # the types a joint may have
# The horizontal hinge's axle angles, in degrees from across the body. An axle along the body
# (90) cannot swing a segment up and down, so it is not offered.
AXLE_ANGLES = (0, 15, 30, 45, 60, 75, 105, 120, 135, 150, 165)
PLATE_PLACEMENT = "plate"  # the joint stands on the plate (today's placement)
CENTERED_PLACEMENT = "centered"  # the joint sits at mid-height of the body
PLACEMENTS = (PLATE_PLACEMENT, CENTERED_PLACEMENT)
# A section counts as round when its width one layer above its lowest point is under this share of
# its width at mid-height.
ROUND_RATIO = 0.8
ROUND_SECTION_TOLERANCE = 0.5  # mm a section's width and height may differ and still count as a circle
ARC_GAP = 0.6  # mm between the head and the socket that faces it

# The first layers squash outward on the bed, so every gap is opened up there. Above the
# widened band the gap narrows at 45 degrees: a square step would be a flat overhang.
FIRST_LAYER_WIDENING = 0.3  # mm
FIRST_LAYER_HEIGHT = 0.4  # mm
CIRCULAR_SEGMENTS = 96  # facets around a full circle; about 0.005 mm of sag on a 10 mm radius


@dataclass(frozen=True)
class SizeSpec:
    name: str
    pin_diameter: float  # mm, across the bulge
    min_width: float  # mm the body needs across the joint
    min_height: float  # mm the body needs along Z
    end_radius: float  # mm, pin radius above and below the bulge
    neck_width: float  # mm
    max_motion: float  # degrees each way


SIZES = [  # smallest first
    SizeSpec("small", 8.0, 14.0, 8.0, 2.5, 2.0, 30.0),
    SizeSpec("medium", 10.4, 17.0, 10.0, 3.2, 2.6, 40.0),
    SizeSpec("large", 13.0, 22.0, 13.0, 4.0, 3.2, 40.0),
]


# From the spike of 2026-12-02 (DECISIONS.md); tests/test_flexi_pin.py pins them. `small` holds its wall
# only at the smallest clearance.
FLEXI_PIN_SIZES = [  # smallest first
    SizeSpec("small", 4.0, 7.0, 5.5, 1.3, 1.2, 30.0),
    SizeSpec("medium", 4.8, 8.5, 6.0, 1.5, 1.4, 30.0),
    SizeSpec("large", 5.6, 10.0, 7.0, 1.8, 1.6, 30.0),
]


def flexi_pin_size(name: str) -> SizeSpec:
    for spec in FLEXI_PIN_SIZES:
        if spec.name == name:
            return spec
    raise ValueError(f"unknown flexi pin size: {name!r}")


def size_named(name: str) -> SizeSpec:
    for spec in SIZES:
        if spec.name == name:
            return spec
    raise ValueError(f"unknown joint size: {name!r}")


@dataclass(frozen=True)
class Settings:
    joint_count: int | None = None  # None lets the strategy choose
    clearance: float = DEFAULT_CLEARANCE
    motion: float = DEFAULT_MOTION
    joint_type: str = HINGE_TYPE  # catalog name; the manual mode lets a joint choose its own
    axle_angle: float = 0.0  # degrees; the horizontal hinge's axle, which the manual mode lets a joint choose
    placement: str | None = None  # None lets the strategy choose; otherwise a value of PLACEMENTS


@dataclass(frozen=True)
class JointStation:
    index: int
    x: float  # hinge axis, world mm
    y: float
    z: float  # hinge midpoint, world mm
    direction_x: float  # unit XY vector from the head link toward the pin link
    direction_y: float
    joint_type: str  # catalog name
    cut_shape: str  # catalog name
    size: str  # SizeSpec name
    clearance: float  # mm
    motion: float  # degrees each way
    width: float  # mm of body across the joint
    z_low: float  # world mm
    z_high: float  # world mm
    moved: bool  # True if planning shifted this station away from its even spacing or dropped point
    request: int | None = None  # position in the page's joint list; None in the chain mode
    axle_angle: float = 0.0  # degrees in the plate plane from across the body; the horizontal hinge's axle
    placement: str = PLATE_PLACEMENT  # where the joint sits in the body; one of PLACEMENTS


@dataclass(frozen=True)
class Message:
    code: str
    text: str
    station: int | None = None


@dataclass(frozen=True)
class RejectedJoint:
    """A joint the user asked for that cannot be placed, at the point where it was dropped."""

    index: int  # position in the page's joint list
    x: float  # world mm
    y: float
    code: str
    text: str


@dataclass
class JointPlan:
    stations: list[JointStation]
    rigid_zones: list[tuple[float, float]]
    warnings: list[Message]
    stops: list[Message]
    spine: list[tuple[float, float]]
    rejected: list[RejectedJoint] = field(default_factory=list)
    branches: list[list[tuple[float, float]]] = field(default_factory=list)  # the centerline, in the manual mode


class Strategy(Protocol):
    def make_plan(self, mesh: Mesh, settings: Settings) -> JointPlan: ...


def local_z_range(station: JointStation) -> tuple[float, float]:
    """The station's low and high Z in the joint's frame."""
    return station.z_low - station.z, station.z_high - station.z


def rotation_about(axis: Sequence[float], degrees: float) -> np.ndarray:
    """3x3 matrix turning by `degrees` about `axis` (any length) through the origin (Rodrigues)."""
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    angle = math.radians(degrees)
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross


def local_to_world(station: JointStation) -> np.ndarray:
    """3x4 matrix from the joint's frame (origin on the hinge, +X toward the pin link, Z up)."""
    dx, dy = station.direction_x, station.direction_y
    return np.array([
        [dx, -dy, 0.0, station.x],
        [dy, dx, 0.0, station.y],
        [0.0, 0.0, 1.0, station.z],
    ])
