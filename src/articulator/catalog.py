# SPDX-License-Identifier: GPL-3.0-or-later
"""Registered joint types and cut shapes, looked up by the names stations carry.

This module does not import orca.
"""
from __future__ import annotations

from typing import Protocol

from manifold3d import Manifold

from .arc_cut import ArcCut
from .axle_v_cut import AxleVCut
from .ball_cut import BallCut
from .ball_joint import BallJoint
from .horizontal_hinge import HorizontalHinge
from .plan import BALL_TYPE, FLEXI_PIN_TYPE, HINGE_TYPE, HORIZONTAL_HINGE_TYPE, JointStation
from .vertical_hinge import VerticalHinge


class JointType(Protocol):
    def cavity(self, station: JointStation) -> Manifold: ...

    def pin_solid(self, station: JointStation) -> Manifold: ...

    def envelope(self, station: JointStation) -> Manifold: ...

    def fits_in(self, station: JointStation, solid: Manifold) -> bool: ...


class CutShape(Protocol):
    def cutter(self, station: JointStation) -> Manifold: ...

    def head_radius(self, station: JointStation) -> float: ...

    def center_offset(self, station: JointStation) -> float: ...


_CUT_SHAPES: dict[str, CutShape] = {"arc": ArcCut(), "axle_v_cut": AxleVCut(), "ball_cut": BallCut()}


def cut_shape(name: str) -> CutShape:
    if name not in _CUT_SHAPES:
        raise ValueError(f"unknown cut shape: {name!r}")
    return _CUT_SHAPES[name]


def cut_center_offset(station: JointStation) -> float:
    """How far ahead of the station point along the body the station's cut lies; the preview draws it there."""
    return cut_shape(station.cut_shape).center_offset(station)


def _head_radius_of(station: JointStation) -> float:
    return cut_shape(station.cut_shape).head_radius(station)


_JOINT_TYPES: dict[str, JointType] = {
    HINGE_TYPE: VerticalHinge(_head_radius_of),
    HORIZONTAL_HINGE_TYPE: HorizontalHinge(),
    BALL_TYPE: BallJoint(),
    FLEXI_PIN_TYPE: VerticalHinge(_head_radius_of),
}


def joint_type(name: str) -> JointType:
    if name not in _JOINT_TYPES:
        raise ValueError(f"unknown joint type: {name!r}")
    return _JOINT_TYPES[name]
