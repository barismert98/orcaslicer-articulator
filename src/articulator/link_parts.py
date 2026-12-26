# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared building blocks of the joints whose room is roofed for printing (the horizontal hinge and
the ball joint): the pointed roof, the shape cache's plate height, and the wall every pocket keeps.

All shapes are in the joint's local frame (+X toward the second segment, origin on the station point,
Z up). This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from manifold3d import Manifold, OpType

from .plan import JointStation, local_to_world, local_z_range

ROOF_DEGREES = 50.0  # a pocket's roof, from horizontal
ROOF_DIRECTIONS = 16  # roof planes around a pocket piece
COLUMN_RISE = 100.0  # mm a pocket piece is drawn up before its roof cuts it down
OUTSIDE_VOLUME_TOLERANCE = 1e-3  # mm^3 of a pocket outside the body that is only boolean noise
POCKET_WALL = 1.2  # mm of body every pocket keeps around it; the hinge's HOLE_WALL
CACHED_SHAPES = 64  # sizes, clearances and plate heights whose local shapes are kept
PLATE_Z_STEP = 0.05  # mm; the plate's height in the joint's frame is rounded down to this for the shape cache
PLATE_Z_NOISE = 1e-6  # of a step; a height this close under a step still belongs to it
ANGLE_NOISE = 1e-9  # radians; a direction this close to the 45 degree limit still counts as on it
WALL_DIRECTIONS = 16  # directions about the joint's X axis in which the wall is measured
WALL_CROP_MARGIN_FACTOR = 2.0  # of the wall, how far the body kept for the check reaches past the pockets
# A pocket may open through a round limb's underside: directions this close to straight down
# (degrees, inclusive) keep no wall there. The 45 degrees match the print rule for downward faces.
OPEN_BOTTOM_DEGREES = 45.0
# The flank just outside the cone is where a pocket is closest to breaking through, so it is measured
# finer than the plate placement's WALL_DIRECTIONS.
OPEN_BOTTOM_WALL_DIRECTIONS = 48
SECTION_REACH_MARGIN = 20.0  # mm around the station kept to measure the body's section


def cached_plate_z(station: JointStation) -> float:
    """The plate's height in the joint's frame, rounded DOWN to PLATE_Z_STEP, as the shape cache's key.

    On a sloped body every station has its own height, only a hundredth of a millimeter apart, and
    every one would otherwise rebuild the socket (about 2.7 s). Down is the safe way: the room is
    swept from a plate a little lower than the real one, so it still covers the neck's foot, and the
    neck reaches a little further under the plate, where the plate clips it."""
    plate_z = local_z_range(station)[0]
    return round(math.floor(plate_z / PLATE_Z_STEP + PLATE_Z_NOISE) * PLATE_Z_STEP, 10)


def even_azimuths(count: int = ROOF_DIRECTIONS) -> list[float]:
    """Directions in radians from +X, evenly around."""
    return [2 * math.pi * step / count for step in range(count)]


RoofPlane = tuple[np.ndarray, float]  # the outward normal and how far along it the plane lies, in mm


def roof_over(points: np.ndarray, azimuths: Sequence[float] | None = None) -> list[RoofPlane]:
    """A pointed roof that clears the points. Each plane lies ROOF_DEGREES from horizontal and falls toward one
    of `azimuths` (radians from +X; ROOF_DIRECTIONS evenly around by default)."""
    tilt = math.radians(ROOF_DEGREES)
    normals = [np.array([math.sin(tilt) * math.cos(azimuth), math.sin(tilt) * math.sin(azimuth), math.cos(tilt)])
               for azimuth in (even_azimuths() if azimuths is None else azimuths)]
    return [(normal, float((points @ normal).max())) for normal in normals]


def roofed(points: np.ndarray, roof: Sequence[RoofPlane] | None = None) -> Manifold:
    """The hull of the points drawn straight up and cut down by the roof (by default one over the points
    themselves), so every upward face is a roof plane or a vertical wall. Pieces under the same roof have no
    step between them."""
    lifted = points + (0.0, 0.0, COLUMN_RISE)
    return under_roof(Manifold.hull_points(np.vstack([points, lifted])), roof_over(points) if roof is None else roof)


def under_roof(piece: Manifold, roof: Sequence[RoofPlane]) -> Manifold:
    for normal, height in roof:
        piece = piece.trim_by_plane(tuple(-normal), -height)
    return piece


def _points_down(angle: float) -> bool:
    """Whether a direction about the joint's X axis (radians from +Y toward +Z) lies within
    OPEN_BOTTOM_DEGREES of straight down, which is at -90 degrees."""
    from_down = abs((angle + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi)
    return from_down <= math.radians(OPEN_BOTTOM_DEGREES) + ANGLE_NOISE


def _wall_offsets(station: JointStation, wall: float, open_bottom: bool = False) -> list[np.ndarray]:
    """World vectors of length `wall`, evenly around the joint's X axis; with `open_bottom` the
    ones pointing down are left out."""
    across = local_to_world(station)[:, :3]
    count = OPEN_BOTTOM_WALL_DIRECTIONS if open_bottom else WALL_DIRECTIONS
    angles = [2 * math.pi * step / count for step in range(count)]
    if open_bottom:
        angles = [angle for angle in angles if not _points_down(angle)]
    return [across @ np.array([0.0, wall * math.cos(angle), wall * math.sin(angle)]) for angle in angles]


def _facing_down_band(solid: Manifold, station: JointStation) -> tuple[float, float] | None:
    """The span, across the joint's axis (the joint frame's Y), of the body's section at the station
    whose surface faces within OPEN_BOTTOM_DEGREES of straight down, or None when none does."""
    reach = station.width + SECTION_REACH_MARGIN
    box = Manifold.cube((2 * reach, 2 * reach, 2 * reach + max(station.z_high, 0.0))).translate(
        (station.x - reach, station.y - reach, min(station.z_low, 0.0) - reach))
    to_local = np.vstack([local_to_world(station), (0.0, 0.0, 0.0, 1.0)])
    to_local = np.linalg.inv(to_local)
    along_axis_last = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    section = (solid ^ box).transform((along_axis_last @ to_local)[:3]).slice(0.0)
    limit = math.radians(OPEN_BOTTOM_DEGREES) + ANGLE_NOISE
    ends: list[float] = []
    for outline in section.to_polygons():
        corners = np.asarray(outline)
        edges = np.roll(corners, -1, axis=0) - corners
        # Outlines run counter-clockwise, so an edge's outward normal is its direction turned clockwise.
        normals = np.column_stack([edges[:, 1], -edges[:, 0]])
        from_down = np.arctan2(np.abs(normals[:, 0]), -normals[:, 1])
        facing = from_down <= limit
        ends += list(corners[facing, 0]) + list(np.roll(corners, -1, axis=0)[facing, 0])
    return (min(ends), max(ends)) if ends else None


def _shadowed(near: Manifold, station: JointStation, depth: float, step: float,
              band: tuple[float, float] | None) -> Manifold:
    """The body together with the air straight under the part of its surface that faces down within
    OPEN_BOTTOM_DEGREES, down `depth`.

    A pocket on a round limb runs out through its underside, where the plate-side foot lies in the
    air beside the limb's lower curve; that air counts as body, so only the rest of the flank and the
    top keep a wall. `band` is the span across the joint's axis where the surface faces down that
    way. The body is copied down `step` apart: a column of body is far thicker than a wall wherever
    a pocket is, so the copies overlap and leave no gaps."""
    if band is None:
        return near
    copies = [near.translate((0.0, 0.0, -distance)) for distance in np.arange(step, depth + step, step)]
    below = Manifold.batch_boolean(copies, OpType.Add)
    reach = depth + near.bounding_box()[5] + SECTION_REACH_MARGIN
    column = Manifold.cube((2 * reach, band[1] - band[0], 2 * reach)).translate((-reach, band[0], -reach))
    return near + (below ^ column.transform(local_to_world(station)))


def pockets_keep_wall(pockets: Manifold, solid: Manifold, station: JointStation, wall: float = POCKET_WALL,
                      open_bottom: bool = False) -> bool:
    """Whether every pocket lies inside the body with `wall` of body around it.

    The body is shrunk instead of the pockets grown: the intersection of the body moved by
    WALL_DIRECTIONS vectors of length `wall` about the joint's axis, which is exact on a flat wall
    and short by under 2 percent of the wall on a curved one. Only the body near the pockets is
    kept, so the cost does not grow with the model. Below the plate the body is extended down by
    the wall, and what the pockets hold under the plate is ignored: the plate side keeps no wall.
    The cut needs no exception: the pockets end at the cut plane, inside the body.
    With `open_bottom` (a round limb, where the pockets run out through its underside) everything
    under the body within the down cone counts as body and the wall is not kept toward straight down, within
    OPEN_BOTTOM_DEGREES; sides and top keep it."""
    above_plate = pockets.trim_by_plane((0.0, 0.0, 1.0), station.z_low)
    if above_plate.is_empty():
        return True
    low, high = np.array(above_plate.bounding_box()[:3]), np.array(above_plate.bounding_box()[3:])
    margin = WALL_CROP_MARGIN_FACTOR * wall
    crop = Manifold.cube(tuple(high - low + 2 * margin)).translate(tuple(low - margin))
    near = solid ^ crop
    if open_bottom:
        near = _shadowed(near, station, high[2] - station.z_low, wall, _facing_down_band(solid, station))
    else:
        near = near + near.translate((0.0, 0.0, -wall))
    moved = [near.translate(tuple(offset)) for offset in _wall_offsets(station, wall, open_bottom)]
    # A pocket too near the top is why most spots fail, and one of the moved bodies is enough to see it.
    highest = max(moved, key=lambda body: body.bounding_box()[5])
    if (above_plate - highest).volume() > OUTSIDE_VOLUME_TOLERANCE:
        return False
    shrunk = Manifold.batch_boolean(moved, OpType.Intersect)
    return (above_plate - shrunk).volume() <= OUTSIDE_VOLUME_TOLERANCE
