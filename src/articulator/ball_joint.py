# SPDX-License-Identifier: GPL-3.0-or-later
"""A ball joint: the second segment tilts every way within a cone and twists about the body.

A sphere's lower half overhangs, so the ball is a teardrop: a sphere on top of a cone whose side
is CONE_DEGREES from horizontal, standing upright. The plate cuts the cone's point off, so the
ball stands on a small round foot and its first layer is printed on the bed.

The neck is an upright fin from the plate to a little above the ball's center, from the ball
along the body to past the second segment's cut face. It stands on the plate, so it has no
underside to print over air, and it is thin across the body, so the slot it needs through the
socket's front wall is narrower than the ball.

The socket in the first segment is the room the ball and the neck sweep over every tilt and
twist, grown by the clearance, drawn up to roofs ROOF_DEGREES from horizontal
(link_parts.roofed): a pointed roof over the ball, and over the neck's slot one ridge along the
body whose two planes meet the ball's roof in steep creases, never in a level edge over air.
The ball stays inside: above it the roof, below it the socket narrows toward the plate, and in
front of it the slot is narrower than the ball.

All shapes are built in the joint's frame (see ball_cut). This module does not import orca.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from manifold3d import Manifold, OpType

from .ball_cut import JOINT_NAME, first_side, second_face_x, section_reach
from .centered_gate import within_centered_circle
from .link_parts import CACHED_SHAPES, cached_plate_z, pockets_keep_wall, roof_over, roofed, under_roof
from .link_sizes import BallSpec, centered_width_range, link_size
from .plan import (CENTERED_PLACEMENT, CIRCULAR_SEGMENTS, JointStation, local_to_world, local_z_range,
                   rotation_about)

BALL_TILT = 20.0  # degrees the second segment tilts every way, and twists either way
SWING_MARGIN = 3.0  # degrees the socket allows beyond the motion
CONE_DEGREES = 50.0  # the ball's cone side, from horizontal; 5 over the 45 degree rule
FOOT_DEPTH = 1.0  # mm of the ball's cone point under the plate, so the ball stands on a foot
# mm; the thinnest neck a size may have: four 0.4 mm lines across it, so with two walls a side
# it keeps a solid core and no single line carries the bending of the whole segment.
MIN_NECK_WIDTH = 1.6
NECK_RISE = 0.2  # of the ball's radius, how far the neck's top lies above the ball's center
NECK_PADDING = 1.0  # mm the neck reaches under the plate, so clipping it to the body leaves it flat
NECK_OVERLAP = 0.5  # mm the neck reaches past the second segment's face, so the two fuse
NECK_BAND_HEIGHT = 0.5  # mm; the neck is swept in level bands this tall
NECK_PIECE_LENGTH = 1.0  # mm; and in pieces this long along the body
TILT_STEPS = 6  # sampled turns from upright to the full tilt; chords sag under 0.005 mm
TILT_AXES = 48  # tilt axes sampled around the body's axis, 7.5 degrees apart
TWIST_STEPS = 12  # sampled twists each way
# Degrees the slot's roof planes turn from falling straight sideways toward the ball. They meet
# the ball's front roof plane in a crease atan(tan 50 * cos 52.5) = 35.9 degrees from horizontal,
# which moves under 0.4 mm (the slice check's bridge allowance) per 0.28 mm layer.
NECK_ROOF_TURN = 15.0
TIP_DIRECTIONS = 48  # directions the ball's axis is tipped toward when its room is swept
SWEEP_GAP = 0.01  # mm added to the clearance for the chords between sampled turns
GAP_OVERLAP = 0.1  # mm the socket reaches past the first segment's face into the gap
PROFILE_REACH = 50.0  # mm the socket's clipping region reaches from the body's axis
WIDTH_TOLERANCE = 0.01  # mm a body may fall short of the required width, for float noise
HEIGHT_TOLERANCE = 0.01  # mm the ball's center may sit off the joint height, for float noise
# A centered ball is proven on circles only, as the centered horizontal hinge is.
X_AXIS = (1.0, 0.0, 0.0)
DOWN = np.array([0.0, 0.0, -1.0])


def tip_depth(radius: float) -> float:
    """How far below the center the point of a teardrop with this sphere radius lies: the cone
    touches the sphere where the sphere's side is CONE_DEGREES from horizontal."""
    return radius / math.cos(math.radians(CONE_DEGREES))


def ball_height(spec: BallSpec) -> float:
    """The ball's center above the plate: the point sits FOOT_DEPTH under it."""
    return tip_depth(spec.ball_radius) - FOOT_DEPTH


def neck_top(spec: BallSpec) -> float:
    """How far above the ball's center the neck's top lies."""
    return NECK_RISE * spec.ball_radius


def _sphere_corners(radius: float) -> np.ndarray:
    """Corners of a faceted sphere; its facets lie just inside `radius`."""
    return np.asarray(Manifold.sphere(radius, CIRCULAR_SEGMENTS).to_mesh().vert_properties)[:, :3]


def _outer_sphere_corners(radius: float) -> np.ndarray:
    """Corners of a faceted sphere whose facets lie at least `radius` from its center."""
    return _sphere_corners(radius / math.cos(math.pi / CIRCULAR_SEGMENTS))


def _ball(spec: BallSpec) -> Manifold:
    """The teardrop, upright, its point under the plate."""
    return Manifold.hull_points(np.vstack([_sphere_corners(spec.ball_radius), DOWN * tip_depth(spec.ball_radius)]))


def _tipped_points(depth: float, tilt: float) -> np.ndarray:
    """Where a point `depth` under the center goes when the ball's axis tips by up to `tilt`."""
    points = []
    for direction in range(TIP_DIRECTIONS):
        azimuth = 2 * math.pi * direction / TIP_DIRECTIONS
        axis = (-math.sin(azimuth), math.cos(azimuth), 0.0)
        points.extend(rotation_about(axis, tilt * step / TILT_STEPS) @ (DOWN * depth)
                      for step in range(TILT_STEPS + 1))
    return np.array(points)


def _ball_room(spec: BallSpec, clearance: float) -> Manifold:
    """Every pose of the ball, grown by the clearance, under a pointed roof. The ball is round
    about its own axis, so a pose is where its axis points; tilt and twist both tip it."""
    grown = spec.ball_radius + clearance + SWEEP_GAP
    points = np.vstack([_outer_sphere_corners(grown), _tipped_points(tip_depth(grown), BALL_TILT + SWING_MARGIN)])
    return roofed(points)


def _box_corners(low: tuple[float, float, float], high: tuple[float, float, float]) -> np.ndarray:
    return np.array([(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])


def _neck_end(spec: BallSpec, clearance: float, plate_z: float) -> float:
    """Where the neck ends along the body: past the second segment's face at the neck's farthest
    corner from the axis."""
    farthest = math.hypot(spec.neck_width / 2, max(NECK_PADDING - plate_z, neck_top(spec)))
    return second_face_x(spec, clearance, farthest) + NECK_OVERLAP


def _neck_box(spec: BallSpec, x_from: float, x_to: float, z_from: float, z_to: float, grow: float) -> np.ndarray:
    """Corners of the neck between two places along the body and two heights, grown by `grow`."""
    half = spec.neck_width / 2 + grow
    return _box_corners((x_from - grow, -half, z_from - grow), (x_to + grow, half, z_to + grow))


def _neck(spec: BallSpec, clearance: float, plate_z: float) -> Manifold:
    """The neck from the ball's center to past the second segment's face, from under the plate."""
    end = _neck_end(spec, clearance, plate_z)
    return Manifold.hull_points(_neck_box(spec, 0.0, end, plate_z - NECK_PADDING, neck_top(spec), 0.0))


def _tilt_axis(angle: float) -> tuple[float, float, float]:
    """An axis across the body, `angle` radians around it from +Y."""
    return 0.0, math.cos(angle), math.sin(angle)


def _motions(limit: float) -> list[np.ndarray]:
    """The sampled motions: tilts up to `limit` about axes evenly around the body's axis, and
    twists either way about it."""
    tilts = [rotation_about(_tilt_axis(2 * math.pi * axis / TILT_AXES), limit * step / TILT_STEPS)
             for axis in range(TILT_AXES) for step in range(1, TILT_STEPS + 1)]
    twists = [rotation_about(X_AXIS, limit * step / TWIST_STEPS) for step in range(-TWIST_STEPS, TWIST_STEPS + 1)]
    return tilts + twists


def _swept(corners: np.ndarray, motions: list[np.ndarray]) -> np.ndarray:
    """Where the corners go over all the motions."""
    return np.vstack([corners @ turn.T for turn in motions])


def neck_roof_azimuths() -> list[float]:
    """The slot's two roof planes fall to either side, turned NECK_ROOF_TURN toward the ball, so
    the slot's ridge rises away from the ball and meets the ball's roof in steep creases (see
    NECK_ROOF_TURN), never in a level valley."""
    turn = math.radians(NECK_ROOF_TURN)
    return [math.pi / 2 + turn, -math.pi / 2 - turn]


def _neck_room(spec: BallSpec, clearance: float, plate_z: float) -> Manifold:
    """The slot the neck sweeps through the socket's front wall.

    The neck is swept in pieces along the body and in level bands: one hull over the whole neck
    would carry the sway of its far end, and of its foot, where a twist swings it most, up to the
    front of the ball's middle and let the ball out. Every piece is drawn up under one shared
    roof over the whole swept neck, so the slot's top is a single ridge: a piece under a roof of
    its own would leave a step whose wall meets the ball's roof in a level edge over air. Only the
    neck above the plate is swept; the plate cuts the rest off."""
    grow = clearance + SWEEP_GAP
    end = _neck_end(spec, clearance, plate_z)
    top = neck_top(spec)
    motions = _motions(BALL_TILT + SWING_MARGIN)
    swept = [_swept(_neck_box(spec, x_from, x_to, z_from, z_to, grow), motions)
             for x_from, x_to in _spans(0.0, end, NECK_PIECE_LENGTH)
             for z_from, z_to in _spans(plate_z, top, NECK_BAND_HEIGHT)]
    roof = roof_over(np.vstack(swept), neck_roof_azimuths())
    return Manifold.batch_boolean([roofed(piece, roof) for piece in swept], OpType.Add)


def _centered_neck_room(spec: BallSpec, clearance: float, plate_z: float) -> Manifold:
    """The slot the fin sweeps through the socket's front wall when the ball sits at mid-height.

    The fin is as tall as the limb is round, and its foot swings far: a column drawn up from every
    swept piece (_neck_room) would carve a shaft as wide as the foot's swing all the way up to the
    roof, through the front wall that holds the ball. So each piece along the body is the hull of
    the whole fin's sweep: its walls lean with the swing, never steeper than the 45 degree rule
    allows, and the slot is narrow at the ball's height. Only the top band, which the roof must
    cover, is drawn up, and everything is cut by one shared roof as in _neck_room."""
    grow = clearance + SWEEP_GAP
    end = _neck_end(spec, clearance, plate_z)
    top = neck_top(spec)
    motions = _motions(BALL_TILT + SWING_MARGIN)
    spans = _spans(0.0, end, NECK_PIECE_LENGTH)

    def swept(x_from: float, x_to: float, z_from: float) -> np.ndarray:
        return _swept(_neck_box(spec, x_from, x_to, z_from, top, grow), motions)

    whole = [swept(x_from, x_to, plate_z) for x_from, x_to in spans]
    roof = roof_over(np.vstack(whole), neck_roof_azimuths())
    tops = [swept(x_from, x_to, top - NECK_BAND_HEIGHT) for x_from, x_to in spans]
    columns = [roofed(piece, roof) for piece in tops]
    bodies = [under_roof(Manifold.hull_points(piece), roof) for piece in whole]
    return Manifold.batch_boolean(columns + bodies, OpType.Add)


def _spans(start: float, stop: float, longest: float) -> list[tuple[float, float]]:
    """Equal spans from start to stop, none longer than `longest`."""
    count = max(1, math.ceil((stop - start) / longest))
    return [(start + (stop - start) * step / count, start + (stop - start) * (step + 1) / count) for step in range(count)]


class BallJoint:
    joint_name = JOINT_NAME

    def joint_height(self, spec: BallSpec) -> float:
        """The ball's center above the plate; the station point belongs there."""
        return ball_height(spec)

    def _spec(self, station: JointStation) -> BallSpec:
        return link_size(self.joint_name, station.size)

    # The shapes in the joint's frame depend only on the size, the clearance and the plate's
    # height in that frame, so they are built once and moved. The socket takes about a second.
    @lru_cache(maxsize=CACHED_SHAPES)
    def _local_cavity(self, size: str, clearance: float, plate_z: float, centered: bool = False) -> Manifold:
        spec = link_size(self.joint_name, size)
        neck_room = _centered_neck_room if centered else _neck_room
        room = _ball_room(spec, clearance) + neck_room(spec, clearance, plate_z)
        # Clipped a little past the face into the gap, which is empty anyway: a socket face lying
        # on the cut face would leave a sheet of zero thickness that fuses the neck to the body.
        return room ^ first_side(spec, clearance - GAP_OVERLAP, PROFILE_REACH)

    def _station_cavity(self, station: JointStation) -> Manifold:
        """The socket in the joint's frame for this station."""
        return self._local_cavity(station.size, station.clearance, cached_plate_z(station),
                                  station.placement == CENTERED_PLACEMENT)

    @lru_cache(maxsize=CACHED_SHAPES)
    def _local_pin(self, size: str, clearance: float, plate_z: float) -> Manifold:
        spec = link_size(self.joint_name, size)
        return _ball(spec) + _neck(spec, clearance, plate_z)

    def pin_solid(self, station: JointStation) -> Manifold:
        """The ball and its neck; the neck reaches into the second segment, so seating them fuses it."""
        local = self._local_pin(station.size, station.clearance, cached_plate_z(station))
        return local.transform(local_to_world(station))

    def cavity(self, station: JointStation) -> Manifold:
        """The first segment's socket: the room the ball and neck sweep."""
        local = self._station_cavity(station)
        return local.transform(local_to_world(station))

    def reach_along_body(self, station: JointStation) -> float:
        """Half the length along the body that the socket, the cut and the neck take, either way
        from the station point. The cut is a cone, so its far face lies further ahead at the body's
        rim than on its axis."""
        z_low = cached_plate_z(station)
        back = -self._station_cavity(station).bounding_box()[0]
        neck_end = self._local_pin(station.size, station.clearance, z_low).bounding_box()[3]
        rim = second_face_x(self._spec(station), station.clearance, section_reach(station))
        return max(back, neck_end, rim)

    def envelope(self, station: JointStation) -> Manifold:
        """The box along the body from the back of the socket to the end of the neck, over the
        station's width and height."""
        z_low, z_high = local_z_range(station)
        plate_z = cached_plate_z(station)
        low_x = self._station_cavity(station).bounding_box()[0]
        high_x = self._local_pin(station.size, station.clearance, plate_z).bounding_box()[3]
        box = Manifold.cube((high_x - low_x, station.width, z_high - z_low))
        return box.translate((low_x, -station.width / 2, z_low)).transform(local_to_world(station))

    def fits_in(self, station: JointStation, solid: Manifold) -> bool:
        """Whether the ball's center sits at the joint height, so its foot stands on the plate, the
        body is as wide and tall as the size needs and a wall stays around the socket. Centered, the
        ball sits at the section's mid-height instead, in a circular limb of a diameter the size is
        proven on, and the socket's slot may open through the limb's underside."""
        spec = self._spec(station)
        centered = station.placement == CENTERED_PLACEMENT
        if centered and not within_centered_circle(station, solid, centered_width_range(self.joint_name, station.size)):
            return False
        height = ball_height(spec) if not centered else (station.z_high - station.z_low) / 2
        if abs(station.z - station.z_low - height) > HEIGHT_TOLERANCE:
            return False
        if station.z_high - station.z_low < spec.min_height:
            return False
        if station.width < spec.min_width - WIDTH_TOLERANCE:
            return False
        return pockets_keep_wall(self.cavity(station), solid, station, open_bottom=centered)

