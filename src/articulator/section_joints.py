# SPDX-License-Identifier: GPL-3.0-or-later
"""The joints a section of the body is wide and tall enough for, as stations, read from its measures
alone. Whether one can be cut cleanly there is asked of the solid, in stations.py. This module does not import orca.
"""
from __future__ import annotations

from . import catalog
from .ball_joint import BALL_TILT
from .horizontal_hinge import HINGE_SWING, required_width
from .link_sizes import LINK_SIZES, JointSpec
from .plan import (BALL_TYPE, CENTERED_PLACEMENT, HINGE_TYPE, HORIZONTAL_HINGE_TYPE, PLATE_PLACEMENT, SIZES, JointStation,
                   Settings, SizeSpec)
from .sections import Section
from .validate import fits

JOINT_TYPE = HINGE_TYPE
CUT_SHAPE = "arc"
CUT_SHAPES = {HORIZONTAL_HINGE_TYPE: "axle_v_cut", BALL_TYPE: "ball_cut"}
# The motion the geometry of these types allows, whatever the settings ask for.
FIXED_MOTION = {HORIZONTAL_HINGE_TYPE: HINGE_SWING, BALL_TYPE: BALL_TILT}
WIDTH_TOLERANCE = 0.01  # mm a body may fall short of the width a turned axle needs, for float noise
ALONG_X = (1.0, 0.0)


def admitted_sizes(section: Section) -> list[SizeSpec]:
    """The sizes the section is wide and tall enough for, largest first."""
    return [spec for spec in reversed(SIZES) if fits(spec, section)]


def _admits(spec: JointSpec, section: Section, settings: Settings) -> bool:
    """Whether the section is wide and tall enough for the size. A turned axle needs more width."""
    if not fits(spec, section):
        return False
    if settings.joint_type == HORIZONTAL_HINGE_TYPE:
        return section.width >= required_width(spec.name, settings.axle_angle) - WIDTH_TOLERANCE
    return True


def _joint_z(joint, spec: JointSpec, section: Section, centered: bool) -> float:
    """The joint's height: the section's mid-height when centered on the limb's middle line, otherwise
    its own height above the plate."""
    if centered:
        return (section.z_low + section.z_high) / 2
    return section.z_low + joint.joint_height(spec)


def typed_stations(section: Section, x: float, y: float, direction: tuple[float, float], settings: Settings,
                   index: int, moved: bool, sizes: list[SizeSpec | JointSpec] | None,
                   placement: str = PLATE_PLACEMENT) -> list[JointStation]:
    """The stations a section admits for a type that has its own size table (the horizontal hinge,
    the ball joint), largest first, each at its own joint height above the plate or, centered, at the
    section's mid-height. Their motion is the one their shape allows."""
    wanted = None if sizes is None else [spec.name for spec in sizes]
    specs = [spec for spec in reversed(LINK_SIZES[settings.joint_type]) if _admits(spec, section, settings)]
    if wanted is not None:
        specs = [spec for name in wanted for spec in specs if spec.name == name]
    joint = catalog.joint_type(settings.joint_type)
    axle_angle = settings.axle_angle if settings.joint_type == HORIZONTAL_HINGE_TYPE else 0.0
    return [JointStation(
        index=index, x=x, y=y,
        z=_joint_z(joint, spec, section, placement == CENTERED_PLACEMENT),
        direction_x=direction[0], direction_y=direction[1],
        joint_type=settings.joint_type, cut_shape=CUT_SHAPES[settings.joint_type], size=spec.name,
        clearance=settings.clearance, motion=FIXED_MOTION[settings.joint_type], width=section.width,
        z_low=section.z_low, z_high=section.z_high, moved=moved, axle_angle=axle_angle, placement=placement)
        for spec in specs]


def hinge_sizes(section: Section, sizes: list[SizeSpec | JointSpec] | None) -> list[SizeSpec]:
    if sizes is None:
        return admitted_sizes(section)
    return [spec for spec in sizes if fits(spec, section)]


def hinge_stations(section: Section, x: float, y: float, direction: tuple[float, float], settings: Settings,
                   index: int, moved: bool, sizes: list[SizeSpec | JointSpec] | None) -> list[JointStation]:
    return [JointStation(
        index=index, x=x, y=y, z=(section.z_low + section.z_high) / 2,
        direction_x=direction[0], direction_y=direction[1],
        joint_type=JOINT_TYPE, cut_shape=CUT_SHAPE, size=spec.name, clearance=settings.clearance,
        motion=min(settings.motion, spec.max_motion), width=section.width,
        z_low=section.z_low, z_high=section.z_high, moved=moved)
        for spec in hinge_sizes(section, sizes)]


def joints_for_section(section: Section, settings: Settings, centered: bool) -> list[JointStation]:
    """One station per size the section is wide and tall enough for, at the origin and along +X: what a
    section's measures alone say about which joints it takes and how much room each one needs."""
    if settings.joint_type == JOINT_TYPE:
        return hinge_stations(section, 0.0, 0.0, ALONG_X, settings, 0, False, None)
    placement = CENTERED_PLACEMENT if centered else PLATE_PLACEMENT
    return typed_stations(section, 0.0, 0.0, ALONG_X, settings, 0, False, None, placement)


def smallest_body(settings: Settings) -> tuple[float, float]:
    """The width and height in mm a body needs for the type's smallest size."""
    if settings.joint_type == JOINT_TYPE:
        specs, widths = SIZES, [spec.min_width for spec in SIZES]
    else:
        specs = LINK_SIZES[settings.joint_type]
        widths = [required_width(spec.name, settings.axle_angle) if settings.joint_type == HORIZONTAL_HINGE_TYPE
                  else spec.min_width for spec in specs]
    return min(widths), min(spec.min_height for spec in specs)
