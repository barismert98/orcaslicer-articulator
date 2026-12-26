# SPDX-License-Identifier: GPL-3.0-or-later
"""A captured barrel pin on a vertical axis, printable in place with no support.

The pin bulges in the middle so it cannot leave its hole, and every sloped face is at 45
degrees so nothing needs support. All shapes are built in the joint's local frame. This
module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Callable

from manifold3d import CrossSection, JoinType, Manifold

from .centered_gate import within_centered_circle
from .link_sizes import station_spec
from .plan import (
    ARC_GAP,
    CENTERED_PLACEMENT,
    CIRCULAR_SEGMENTS,
    FIRST_LAYER_HEIGHT,
    FIRST_LAYER_WIDENING,
    JointStation,
    local_to_world,
    local_z_range,
    size_named,
)

BULGE_BAND = 1.0  # mm of full pin radius at the middle of the bulge
CAVITY_END_PADDING = 1.0  # mm the hole runs past each end of the pin, so it opens cleanly
NECK_ANCHOR_DEPTH = 1.2  # mm the neck reaches past the arc gap into the pin link
FAN_MOTION_MARGIN = 2.0  # degrees the slot allows beyond the set motion
AXIS_OVERLAP = 1.0  # mm profiles cross the axis by; revolve keeps only the positive side
HOLE_WALL = 1.2  # mm of body that must surround the hole from shoulder to shoulder, so the pin stays held
# How much of a checked shape may lie outside the body and still count as inside: boolean noise
# only. A pocket the size of one printed line is far larger.
OUTSIDE_VOLUME_TOLERANCE = 1e-3  # mm^3
OUTSIDE_AREA_TOLERANCE = 1e-3  # mm^2

# The round limbs (diameters in mm, low to high, inclusive) a size is admitted on when the hinge is
# fitted to the limb's wide band (centered placement). Each range was stepped at 1 mm on the six proof meshes
# of tests/proof.py (polygons of 46, 42, 64 and 128 sides, on a facet or a corner) in
# tests/test_round_limbs.py, at all five clearances the page offers, and every print rule holds at every step
# (every size passed from its floor up to 60 mm, where the range stops by choice); outside it nothing is
# proven, because pass/fail is not monotone in the diameter. A size with no entry is not
# admitted on any round limb.
FITTED_DIAMETER_RANGE: dict[str, tuple[float, float]] = {"small": (20.0, 60.0), "medium": (24.0, 60.0), "large": (29.0, 60.0)}
# The pin's end cones and the hole's ceilings are at 45 degrees: a 90 degree tip, so an offset of it
# moves the tip along the axis by the offset over the sine of 45 degrees.
TIP_OFFSET_FACTOR = math.sqrt(2.0)

Profile = list[tuple[float, float]]


def fitted_diameter_range(size: str) -> tuple[float, float] | None:
    """The round limbs (low, high diameter in mm) a size is admitted on when fitted, or None."""
    return FITTED_DIAMETER_RANGE.get(size)


def fitted_pin_height(size: str) -> float:
    """Height of the fitted pin: a cylinder band between two 45 degree cones, each as tall as the pin is wide."""
    r_max = size_named(size).pin_diameter / 2
    return 2 * r_max + BULGE_BAND


def fitted_height(size: str, clearance: float) -> float:
    """Height of the fitted pin's hole with its wall: what the wide band of the body must hold."""
    return fitted_pin_height(size) + 2 * TIP_OFFSET_FACTOR * (clearance + HOLE_WALL)


def _is_fitted(station: JointStation) -> bool:
    return station.placement == CENTERED_PLACEMENT


def _shoulder_heights(station: JointStation) -> tuple[float, float, float, float]:
    """Local z where the lower shoulder starts, the bulge band starts and ends, and the upper
    shoulder ends. Each shoulder rises at 45 degrees, so it is as tall as the bulge is deep."""
    spec = station_spec(station)
    z_low, z_high = local_z_range(station)
    z_mid = (z_low + z_high) / 2
    bulge = spec.pin_diameter / 2 - spec.end_radius
    band_low, band_high = z_mid - BULGE_BAND / 2, z_mid + BULGE_BAND / 2
    return band_low - bulge, band_low, band_high, band_high + bulge


def _pin_profile(station: JointStation, padding: float) -> Profile:
    """The pin's (radius, z) outline, its ends extended by `padding`."""
    spec = station_spec(station)
    z_low, z_high = local_z_range(station)
    r_max = spec.pin_diameter / 2
    shoulder_low, band_low, band_high, shoulder_high = _shoulder_heights(station)
    return [
        (-AXIS_OVERLAP, z_low - padding),
        (spec.end_radius, z_low - padding),
        (spec.end_radius, shoulder_low),
        (r_max, band_low),
        (r_max, band_high),
        (spec.end_radius, shoulder_high),
        (spec.end_radius, z_high + padding),
        (-AXIS_OVERLAP, z_high + padding),
    ]


def _fitted_pin_profile(station: JointStation) -> Profile:
    """The fitted pin's (radius, z) outline, centered on the joint's height.

    Both ends are 45 degree cones, so the pin needs no flat end: its lower cone grows out of the neck
    (the pin link's own material, standing on the plate) and nothing of it starts in the air, and the
    hole's ceiling above it is a cone that prints without support. The lines are carried past the axis
    so the revolve keeps the exact tips."""
    r_max = station_spec(station).pin_diameter / 2
    half = fitted_pin_height(station.size) / 2
    return [
        (-AXIS_OVERLAP, -half - AXIS_OVERLAP),
        (r_max, -half + r_max),
        (r_max, -half + r_max + BULGE_BAND),
        (-AXIS_OVERLAP, half + AXIS_OVERLAP),
    ]


def _prism(section: CrossSection, z_from: float, z_to: float) -> Manifold:
    return section.extrude(z_to - z_from).translate((0.0, 0.0, z_from))


class VerticalHinge:
    def __init__(self, head_radius_of: Callable[[JointStation], float]):
        self._head_radius_of = head_radius_of

    def _neck(self, station: JointStation) -> CrossSection:
        half_width = station_spec(station).neck_width / 2
        reach = self._head_radius_of(station) + ARC_GAP + NECK_ANCHOR_DEPTH
        return CrossSection([[(0.0, -half_width), (reach, -half_width), (reach, half_width), (0.0, half_width)]])

    def _hole_outline(self, station: JointStation) -> CrossSection:
        """The pin outline padded and offset by the clearance, with a relieved foot.

        A fitted pin's hole has no foot: it lies in the wide band, above the plate."""
        if _is_fitted(station):
            return CrossSection([_fitted_pin_profile(station)]).offset(station.clearance, JoinType.Miter)
        hole = CrossSection([_pin_profile(station, CAVITY_END_PADDING)]).offset(station.clearance, JoinType.Miter)
        end_radius = station_spec(station).end_radius + station.clearance
        z_low, _ = local_z_range(station)
        floor = z_low - CAVITY_END_PADDING - station.clearance
        relief_top = z_low + FIRST_LAYER_HEIGHT
        wide_radius = end_radius + FIRST_LAYER_WIDENING
        foot = CrossSection([[
            (-AXIS_OVERLAP, floor),
            (wide_radius, floor),
            (wide_radius, relief_top),
            (end_radius, relief_top + FIRST_LAYER_WIDENING),
            (-AXIS_OVERLAP, relief_top + FIRST_LAYER_WIDENING),
        ]])
        return hole + foot

    def _fan_slot(self, station: JointStation) -> Manifold:
        """The slot the neck swings in, through the full height, relieved at the foot."""
        neck = self._neck(station)
        swing = station.motion + FAN_MOTION_MARGIN
        fan = (neck.rotate(swing) + neck + neck.rotate(-swing)).hull().offset(station.clearance, JoinType.Miter)
        wide_fan = fan.offset(FIRST_LAYER_WIDENING, JoinType.Miter)

        z_low, z_high = local_z_range(station)
        floor, ceiling = z_low - CAVITY_END_PADDING, z_high + CAVITY_END_PADDING
        relief_top = z_low + FIRST_LAYER_HEIGHT
        # The fan is convex, so a hull of the two outlines is exactly the 45 degree taper.
        foot = Manifold.batch_hull([
            _prism(wide_fan, floor, relief_top),
            _prism(fan, relief_top, relief_top + FIRST_LAYER_WIDENING),
        ])
        disc = CrossSection.circle(self._head_radius_of(station) + ARC_GAP / 2, CIRCULAR_SEGMENTS)
        return (_prism(fan, floor, ceiling) + foot) ^ _prism(disc, floor, ceiling)

    def pin_solid(self, station: JointStation) -> Manifold:
        """The pin and its neck."""
        z_low, z_high = local_z_range(station)
        outline = _fitted_pin_profile(station) if _is_fitted(station) else _pin_profile(station, 0.0)
        pin = CrossSection([outline]).revolve(CIRCULAR_SEGMENTS)
        return (pin + _prism(self._neck(station), z_low, z_high)).transform(local_to_world(station))

    def cavity(self, station: JointStation) -> Manifold:
        """What to remove from the head link so the pin can turn."""
        hole = self._hole_outline(station).revolve(CIRCULAR_SEGMENTS)
        return (hole + self._fan_slot(station)).transform(local_to_world(station))

    def envelope(self, station: JointStation) -> Manifold:
        """The head cylinder over the station's height: the head link around the hole."""
        z_low, z_high = local_z_range(station)
        head = CrossSection.circle(self._head_radius_of(station), CIRCULAR_SEGMENTS)
        return _prism(head, z_low, z_high).transform(local_to_world(station))

    def _holding_solid(self, station: JointStation) -> Manifold:
        """The hole and the wall around it from shoulder to shoulder, where the pin is held.

        The wall follows the hole's own outline, so it leans in with the 45 degree shoulders
        that stop the pin lifting out. For a fitted pin the whole hole is held, tip to tip."""
        if _is_fitted(station):
            wall = CrossSection([_fitted_pin_profile(station)]).offset(station.clearance + HOLE_WALL, JoinType.Miter)
            return wall.revolve(CIRCULAR_SEGMENTS).transform(local_to_world(station))
        shoulder_low, _, _, shoulder_high = _shoulder_heights(station)
        wall = CrossSection([_pin_profile(station, 0.0)]).offset(station.clearance + HOLE_WALL, JoinType.Miter)
        _, _, wall_radius, _ = wall.bounds()
        band = CrossSection([[(-AXIS_OVERLAP, shoulder_low), (wall_radius, shoulder_low),
                              (wall_radius, shoulder_high), (-AXIS_OVERLAP, shoulder_high)]])
        return (wall ^ band).revolve(CIRCULAR_SEGMENTS).transform(local_to_world(station))

    def _head_outline(self, station: JointStation) -> CrossSection:
        """The head's circle in world XY."""
        circle = CrossSection.circle(self._head_radius_of(station), CIRCULAR_SEGMENTS)
        return circle.translate((station.x, station.y))

    def fits_in(self, station: JointStation, solid: Manifold) -> bool:
        """Whether the body holds the joint: the wall around the hole from shoulder to shoulder lies
        inside it, and so does the head's circle at hinge height.

        Only these must be inside. Above and below the shoulders a rounded body may curve in
        past the head's edge, even to a thin rim around the hole: no load falls there, and the
        head simply keeps the body's own surface.

        A fitted pin is held tip to tip, and only a circular limb inside the size's proven range takes it."""
        if _is_fitted(station) and not within_centered_circle(station, solid, fitted_diameter_range(station.size)):
            return False
        holding = self._holding_solid(station)
        if (holding - solid).volume() > OUTSIDE_VOLUME_TOLERANCE:
            return False
        return (self._head_outline(station) - solid.slice(station.z)).area() <= OUTSIDE_AREA_TOLERANCE

