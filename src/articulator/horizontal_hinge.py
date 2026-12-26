# SPDX-License-Identifier: GPL-3.0-or-later
"""A horizontal hinge: the second segment swings up and down about a level axle.

Along the axle the joint is five layers, middle out: the second segment's middle knuckle, a
clearance slot, one of the first segment's outer knuckles, a slot, and the second segment's own
side wall, which keeps every pocket inside the body. The middle knuckle carries a flat cone on
each side, its axis on the axle, sitting in a matching dimple in the outer knuckle: the cones
hold the knuckles together across the axle, the knuckles hold each other along it. A cone of
revolution turns in its dimple without touching.

Seen along the axle, every knuckle is a teardrop: round above and at the sides, closing below in
two flanks FLANK_DEGREES from horizontal to a point. Each knuckle's outer flank runs on down to
the plate as the face of a skirt, so the knuckle grows out of its own segment layer by layer and
nothing starts in the air. The other segment is hollowed around the knuckle's swept teardrop,
grown by the clearance, under a pointed roof ROOF_DEGREES from horizontal.

All shapes are built in the hinge's frame (see axle_v_cut). This module does not import orca.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

from .axle_v_cut import (
    FLANK_DEGREES,
    LOWER_FACE_LEAN,
    along_body_reach,
    band,
    effective_axle_angle,
    first_side,
    hinge_to_world,
)
from .centered_gate import within_centered_circle
from .link_parts import CACHED_SHAPES, POCKET_WALL, cached_plate_z, pockets_keep_wall
from .link_sizes import AxleSpec, centered_width_range, link_size
from .plan import (
    CENTERED_PLACEMENT,
    CIRCULAR_SEGMENTS,
    MAX_CLEARANCE,
    JointStation,
    local_to_world,
    local_z_range,
)

JOINT_NAME = "horizontal_hinge"
HINGE_SWING = 30.0  # degrees the second segment swings up and down about the axle
SWING_MARGIN = 3.0  # degrees a pocket allows beyond the swing
SWEEP_STEPS = 12  # sampled turns each way; the chords between them sag under 0.003 mm
SWEEP_GAP = 0.01  # mm added to the clearance for those chords
ROOF_DEGREES = 50.0  # a pocket's pointed roof, from horizontal
ROOF_RISE = 100.0  # mm a pocket is drawn up before its roof cuts it down
APEX_LIFT = 1.0  # mm the knuckles' points stay above the plate, so the skirts part at the first layers
POCKET_FLOOR = 0.6  # mm of body under every pocket: three 0.2 mm layers
CONE_EMBED = 0.5  # mm a cone's base reaches into its knuckle
AXIS_OVERLAP = 1.0  # mm profiles cross the axis by; revolve keeps only the positive side
PROFILE_REACH = 50.0  # mm the pockets' clipping region reaches from the axle; past any pocket
MAX_AXLE_TURN = 75.0  # degrees from across the body; turned further, the cut runs along the body
WIDTH_TOLERANCE = 0.01  # mm a body may fall short of the required width, for float noise
GAP_OVERLAP = 0.1  # mm a pocket reaches past the cut face into the gap
SKIRT_PADDING = 1.0  # mm a skirt reaches under the plate, so clipping it to the body leaves it flat
SKIRT_OVERLAP = 0.5  # mm a skirt reaches past its segment's cut face, so the two fuse
# Centered in a round limb, an outer knuckle's skirt crosses the limb's thin bottom strip. With the axle
# turned it crosses obliquely and a corner of it starts beyond the strip, over air (every turned axle
# probed, 5 to 60 degrees, left a layer region in the air), so only the straight axle is admitted.
CENTERED_AXLE_ANGLE = 0.0  # degrees
AXLE_ANGLE_NOISE = 1e-6  # degrees; an axle angle this close to CENTERED_AXLE_ANGLE is on it
# A centered hinge is proven on circles only: ellipses inside the same width range broke the unsupported-area
# limit (24 x 16 small, 22 x 32 medium, 28 x 40 large, at one clearance or both).


def _tan(degrees: float) -> float:
    return math.tan(math.radians(degrees))


def apex_depth(spec: AxleSpec) -> float:
    """How far below the axle a knuckle's point lies: its flanks touch the round part."""
    return spec.hub_radius / math.cos(math.radians(FLANK_DEGREES))


def cone_height(spec: AxleSpec) -> float:
    """A cone's length along the axle. Its half angle is FLANK_DEGREES, so its lowest line rises
    at that angle and the cone prints out of its knuckle's face."""
    return spec.cone_radius / _tan(FLANK_DEGREES)


def _hub(spec: AxleSpec) -> CrossSection:
    """A knuckle seen along the axle: the round part and the point under it."""
    circle = CrossSection.circle(spec.hub_radius, CIRCULAR_SEGMENTS)
    outline = np.vstack([np.asarray(polygon) for polygon in circle.to_polygons()])
    return CrossSection.hull_points(np.vstack([outline, [(0.0, -apex_depth(spec))]]))


def _skirt(spec: AxleSpec, clearance: float, bottom: float) -> CrossSection:
    """The second segment's body under its middle knuckle: from the knuckle's back flank, where it
    leaves the round part, to just past the segment's own lower cut face, down to `bottom` under
    the axle. It ends there so it never reaches another joint's cut."""
    flank = math.radians(FLANK_DEGREES)
    top_x, top_z = -spec.hub_radius * math.sin(flank), -spec.hub_radius * math.cos(flank)
    foot_x = (bottom - apex_depth(spec)) / math.tan(flank)

    def past_cut_face(depth: float) -> float:
        return clearance + depth * _tan(LOWER_FACE_LEAN) + SKIRT_OVERLAP

    return CrossSection([[(foot_x, -bottom), (past_cut_face(bottom), -bottom),
                          (past_cut_face(-top_z), top_z), (top_x, top_z)]])


def _middle_knuckle(spec: AxleSpec, clearance: float, bottom: float) -> CrossSection:
    return _hub(spec) + _skirt(spec, clearance, bottom)


def _swept(section: CrossSection, swing: float) -> CrossSection:
    turns = [swing * step / SWEEP_STEPS for step in range(-SWEEP_STEPS, SWEEP_STEPS + 1)]
    return CrossSection.batch_hull([section.rotate(turn) for turn in turns])


def _roofed(section: CrossSection) -> CrossSection:
    """The section's hull drawn straight up and cut down by a pointed roof ROOF_DEGREES from
    horizontal, so every face over it is a roof plane or upright."""
    points = np.vstack([np.asarray(polygon) for polygon in section.to_polygons()])
    column = CrossSection.hull_points(np.vstack([points, points + (0.0, ROOF_RISE)]))
    sine, cosine = math.sin(math.radians(ROOF_DEGREES)), math.cos(math.radians(ROOF_DEGREES))
    left = float((points @ (-sine, cosine)).max())
    right = float((points @ (sine, cosine)).max())
    low_x, low_z, high_x, _ = section.bounds()
    low_x, low_z, high_x = low_x - 1.0, low_z - 1.0, high_x + 1.0
    peak_x = (right - left) / (2 * sine)
    roof = CrossSection([[
        (low_x, low_z), (high_x, low_z), (high_x, (right - high_x * sine) / cosine),
        (peak_x, (left + peak_x * sine) / cosine), (low_x, (left + low_x * sine) / cosine),
    ]])
    return column ^ roof


@lru_cache(maxsize=CACHED_SHAPES)
def _first_pocket(size: str, clearance: float) -> CrossSection:
    """The first segment's room for the middle knuckle, seen along the axle."""
    spec = link_size(JOINT_NAME, size)
    grown = _hub(spec).offset(clearance + SWEEP_GAP, JoinType.Miter)
    room = _roofed(_swept(grown, HINGE_SWING + SWING_MARGIN))
    # Clipped a little past the cut face into the gap, which is empty anyway: a pocket face lying
    # on the cut face would leave a sheet of zero thickness that fuses the knuckle to the body.
    return room ^ first_side(clearance - GAP_OVERLAP, PROFILE_REACH, PROFILE_REACH, PROFILE_REACH)


def _mirrored(section: CrossSection) -> CrossSection:
    """The section mirrored across the axle's upright plane: the second segment's version."""
    return section.mirror((1.0, 0.0))


def _cone_profile(spec: AxleSpec) -> CrossSection:
    """(radius, length along the axle) outline of a cone, its base on its knuckle's face at 0."""
    return CrossSection([[
        (-AXIS_OVERLAP, -CONE_EMBED), (spec.cone_radius, -CONE_EMBED), (spec.cone_radius, 0.0),
        (0.0, cone_height(spec)), (-AXIS_OVERLAP, cone_height(spec)),
    ]])


def _along_axle(revolved: Manifold, face_y: float, side: float) -> Manifold:
    """A solid revolved about Z, laid along the axle pointing to `side` from the face at face_y."""
    return revolved.rotate((-side * 90.0, 0.0, 0.0)).translate((0.0, face_y, 0.0))


@lru_cache(maxsize=CACHED_SHAPES)
def pocket_depth(size: str, clearance: float) -> float:
    """How far below the axle the first segment's pocket reaches."""
    return -_first_pocket(size, clearance).bounds()[1]


class HorizontalHinge:
    joint_name = JOINT_NAME

    def joint_height(self, spec: AxleSpec) -> float:
        """The axle's height above the plate: high enough that the knuckles' points and every
        pocket's floor stay clear of the first layers at the widest clearance."""
        return max(apex_depth(spec) + APEX_LIFT, pocket_depth(spec.name, MAX_CLEARANCE) + POCKET_FLOOR)

    def _spec(self, station: JointStation) -> AxleSpec:
        return link_size(self.joint_name, station.size)

    # Bands along the axle, from the joint's middle: the middle knuckle, a slot, an outer knuckle,
    # a slot, then the second segment's side wall.
    def _bands(self, spec: AxleSpec, clearance: float) -> tuple[float, float, float, float]:
        middle = spec.center_half_width
        knuckle_from = middle + clearance
        knuckle_to = knuckle_from + spec.knuckle_width
        return middle, knuckle_from, knuckle_to, knuckle_to + clearance

    def _cones(self, spec: AxleSpec, middle: float) -> Manifold:
        cone = _cone_profile(spec).revolve(CIRCULAR_SEGMENTS)
        return _along_axle(cone, middle, 1.0) + _along_axle(cone, -middle, -1.0)

    def _dimples(self, spec: AxleSpec, middle: float, clearance: float) -> Manifold:
        dimple = _cone_profile(spec).offset(clearance, JoinType.Miter).revolve(CIRCULAR_SEGMENTS)
        return _along_axle(dimple, middle, 1.0) + _along_axle(dimple, -middle, -1.0)

    @lru_cache(maxsize=CACHED_SHAPES)
    def _local_cavity(self, size: str, clearance: float) -> Manifold:
        spec = link_size(self.joint_name, size)
        middle, knuckle_from, knuckle_to, wall_from = self._bands(spec, clearance)
        first = _first_pocket(size, clearance)
        second = _mirrored(first)
        return (band(first, -knuckle_from, knuckle_from)
                + band(second, middle, wall_from) + band(second, -wall_from, -middle)
                + self._dimples(spec, middle, clearance))

    @lru_cache(maxsize=CACHED_SHAPES)
    def _local_pin(self, size: str, clearance: float, plate_z: float) -> Manifold:
        spec = link_size(self.joint_name, size)
        middle, knuckle_from, knuckle_to, _ = self._bands(spec, clearance)
        bottom = -plate_z + SKIRT_PADDING
        outer = _mirrored(_middle_knuckle(spec, clearance, bottom))
        knuckles = band(outer, knuckle_from, knuckle_to) + band(outer, -knuckle_to, -knuckle_from)
        return self._local_axle(size, clearance, plate_z) + (knuckles - self._dimples(spec, middle, clearance))

    @lru_cache(maxsize=CACHED_SHAPES)
    def _local_axle(self, size: str, clearance: float, plate_z: float) -> Manifold:
        spec = link_size(self.joint_name, size)
        bottom = -plate_z + SKIRT_PADDING
        middle = spec.center_half_width
        return band(_middle_knuckle(spec, clearance, bottom), -middle, middle) + self._cones(spec, middle)

    def axle_solid(self, station: JointStation) -> Manifold:
        """The middle knuckle with its two cones: the second segment's part that the first holds."""
        local = self._local_axle(station.size, station.clearance, cached_plate_z(station))
        return local.transform(hinge_to_world(station))

    def pin_solid(self, station: JointStation) -> Manifold:
        """Every knuckle with its skirt, and the cones; each reaches into its own segment."""
        local = self._local_pin(station.size, station.clearance, cached_plate_z(station))
        return local.transform(hinge_to_world(station))

    def cavity(self, station: JointStation) -> Manifold:
        """Each segment's room for the other's knuckles, and the dimples the cones turn in."""
        return self._local_cavity(station.size, station.clearance).transform(hinge_to_world(station))

    def envelope(self, station: JointStation) -> Manifold:
        """The box along the body around every pocket, over the station's width and height."""
        low_x, high_x = self._reach_along_body(station)
        z_low, z_high = local_z_range(station)
        box = Manifold.cube((high_x - low_x, station.width, z_high - z_low))
        return box.translate((low_x, -station.width / 2, z_low)).transform(local_to_world(station))

    def reach_along_body(self, station: JointStation) -> float:
        """Half the length along the body that the cut, the skirts and the pockets take, either way
        from the station point. The cut is a strip across the axle, so it runs further along the
        body the more the axle is turned."""
        low_x, high_x = self._reach_along_body(station)
        return max(along_body_reach(station, SKIRT_OVERLAP), -low_x, high_x)

    def _reach_along_body(self, station: JointStation) -> tuple[float, float]:
        points = self._turned_cavity_points(station.size, station.clearance, station.axle_angle)
        return float(points[:, 0].min()), float(points[:, 0].max())

    @lru_cache(maxsize=CACHED_SHAPES)
    def _turned_cavity_points(self, size: str, clearance: float, axle_angle: float) -> np.ndarray:
        """The cavity's corners in the joint's frame, the axle turned by `axle_angle`."""
        vertices = np.asarray(self._local_cavity(size, clearance).to_mesh().vert_properties)[:, :3]
        turn = math.radians(effective_axle_angle(axle_angle))
        cosine, sine = math.cos(turn), math.sin(turn)
        x, y = vertices[:, 0], vertices[:, 1]
        return np.column_stack([x * cosine - y * sine, x * sine + y * cosine, vertices[:, 2]])

    def required_width(self, size: str, axle_angle: float) -> float:
        """The body width the size needs with its axle turned: every pocket and a wall beside it."""
        points = self._turned_cavity_points(size, MAX_CLEARANCE, axle_angle)
        return max(link_size(self.joint_name, size).min_width, 2 * (float(np.abs(points[:, 1]).max()) + POCKET_WALL))

    def fits_in(self, station: JointStation, solid: Manifold) -> bool:
        """Whether the axle is turned little enough to cross the body, the body is as wide and tall
        as the size needs, and a wall stays around every pocket. Centered, the limb must also be a
        circle of a diameter the size is proven on, with the axle across the body."""
        if abs(effective_axle_angle(station.axle_angle)) > MAX_AXLE_TURN:
            return False
        spec = self._spec(station)
        if station.z_high - station.z_low < spec.min_height:
            return False
        if station.width < self.required_width(station.size, station.axle_angle) - WIDTH_TOLERANCE:
            return False
        if station.placement == CENTERED_PLACEMENT and not self._centered_hinge_fits(station, solid):
            return False
        return pockets_keep_wall(self.cavity(station), solid, station)


    def _centered_hinge_fits(self, station: JointStation, solid: Manifold) -> bool:
        """Whether a centered hinge has its axle across the body and stands in a circular limb of a
        diameter its size is proven on; see link_sizes.CENTERED_WIDTH_RANGE."""
        if abs(effective_axle_angle(station.axle_angle) - CENTERED_AXLE_ANGLE) > AXLE_ANGLE_NOISE:
            return False
        return within_centered_circle(station, solid, centered_width_range(self.joint_name, station.size))


_HINGE = HorizontalHinge()


def required_width(size: str, axle_angle: float) -> float:
    return _HINGE.required_width(size, axle_angle)
