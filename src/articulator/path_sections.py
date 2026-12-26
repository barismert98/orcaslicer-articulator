# SPDX-License-Identifier: GPL-3.0-or-later
"""The sections of a body at many spots along a path: what `measure_section` reads, read from the surface.

`measure_section` cuts the whole solid at every spot, which takes tens of milliseconds on a fine mesh
and adds up to many seconds for a profile of every part. Here the triangles that reach into a spot's slab are
picked out and grouped into connected pieces, with no boolean at all. This module does not import orca.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from manifold3d import Manifold

from .mesh import to_mesh
from .sections import SLAB_THICKNESS, Section

Spot = tuple[float, float, float, float]  # x, y and the path's unit direction there

HALF_SLAB = SLAB_THICKNESS / 2
SPOTS_MEASURED_TOGETHER = 2  # a run this short is not worth narrowing the triangles down for again
MIN_DIRECTION = 1e-6  # shorter sums of unit directions point nowhere
NEXT_CORNER = [1, 2, 0]  # a triangle's edges run from each corner to this one


def measure_sections(solid: Manifold, spots: Sequence[Spot]) -> list[Section | None]:
    """`measure_section` at each spot of a path, in order."""
    if solid.is_empty() or not spots:
        return [None] * len(spots)
    mesh = to_mesh(solid)
    x_low, y_low, _, x_high, y_high, _ = solid.bounding_box()
    box = np.array([(x, y) for x in (x_low, x_high) for y in (y_low, y_high)])
    return _measure(mesh.vertices, mesh.triangles, box, np.asarray(spots, dtype=np.float64))


def _measure(vertices: np.ndarray, triangles: np.ndarray, box: np.ndarray,
             spots: np.ndarray) -> list[Section | None]:
    """Halves the path again and again, each time keeping only the triangles its spots' slabs can reach."""
    triangles = _in_reach(vertices, triangles, box, spots)
    if len(spots) <= SPOTS_MEASURED_TOGETHER:
        return [_section_at(vertices, triangles, spot) for spot in spots]
    middle = len(spots) // 2
    return (_measure(vertices, triangles, box, spots[:middle])
            + _measure(vertices, triangles, box, spots[middle:]))


def _range_of_triangles(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and the highest of each triangle's three values. Column by column, since
    numpy reduces a short axis far more slowly."""
    first, second, third = values.T
    return np.minimum(np.minimum(first, second), third), np.maximum(np.maximum(first, second), third)


def _in_reach(vertices: np.ndarray, triangles: np.ndarray, box: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """The triangles between two parallel planes across the path that hold the slabs of all the spots,
    as far across the path as the corners of the body's `box` reach."""
    points, directions = spots[:, :2], spots[:, 2:]
    along = directions.sum(axis=0)
    norm = np.linalg.norm(along)
    if norm < MIN_DIRECTION:  # the path turns right round: no one direction to keep to
        return triangles
    along /= norm
    across = np.column_stack([-directions[:, 1], directions[:, 0]])
    reach = box @ across.T - (points * across).sum(axis=1)  # (box corner, spot) mm across the path
    ends = points @ along + np.stack([reach.min(axis=0), reach.max(axis=0)]) * (across @ along)
    low, high = _range_of_triangles((vertices[:, :2] @ along)[triangles])
    return triangles[(high >= ends.min() - SLAB_THICKNESS) & (low <= ends.max() + SLAB_THICKNESS)]


def _section_at(vertices: np.ndarray, triangles: np.ndarray, spot: np.ndarray) -> Section | None:
    """The bounds of the pieces of the slab that lie on the path.

    A piece is a run of connected surface inside the slab. A body's inner walls (a bore) are runs of their
    own, which changes nothing: they lie within the bounds of the outer wall around them."""
    corners = vertices[triangles]
    x, y, direction_x, direction_y = spot
    offsets = corners[..., :2] - (x, y)
    along = offsets @ (direction_x, direction_y)
    low, high = _range_of_triangles(along)
    inside = (high > -HALF_SLAB) & (low < HALF_SLAB)
    if not inside.any():
        return None
    along = along[inside]
    surface = np.stack([offsets[inside] @ (-direction_y, direction_x), corners[inside, :, 2]], axis=-1)  # (across, z)
    pieces = _pieces(triangles[inside], along)
    owners, points = _outline_points(along, surface)
    return _bounds_on_path(pieces[owners], points, len(along))


def _pieces(triangles: np.ndarray, along: np.ndarray) -> np.ndarray:
    """A piece number per triangle: two triangles belong together when an edge they share reaches into the slab."""
    starts, ends = triangles, triangles[:, NEXT_CORNER]
    along_ends = along[:, NEXT_CORNER]
    reaches = (np.maximum(along, along_ends) > -HALF_SLAB) & (np.minimum(along, along_ends) < HALF_SLAB)
    keys = (np.minimum(starts, ends) * (int(triangles.max()) + 1) + np.maximum(starts, ends))[reaches]
    owners = np.nonzero(reaches)[0]
    # A closed surface uses every edge an even number of times, so the sorted owners pair up.
    pairs = owners[np.argsort(keys, kind="stable")].reshape(-1, 2)
    return _connected(len(triangles), pairs)


def _connected(count: int, pairs: np.ndarray) -> np.ndarray:
    """A label per item, the same for all items that chains of pairs join."""
    labels = np.arange(count)
    while True:
        first, second = labels[pairs[:, 0]], labels[pairs[:, 1]]
        if (first == second).all():
            return labels
        np.minimum.at(labels, np.maximum(first, second), np.minimum(first, second))
        while ((shorter := labels[labels]) != labels).any():
            labels = shorter


def _outline_points(along: np.ndarray, surface: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The corners of each triangle clipped to the slab, as (triangle number, (across, z)): its own corners
    inside the slab and the points where its edges pass the slab's two faces."""
    own = np.abs(along) <= HALF_SLAB
    owners, points = [np.nonzero(own)[0]], [surface[own]]
    along_ends, surface_ends = along[:, NEXT_CORNER], surface[:, NEXT_CORNER]
    for face in (-HALF_SLAB, HALF_SLAB):
        passes = (along < face) != (along_ends < face)
        fraction = (face - along[passes]) / (along_ends[passes] - along[passes])
        owners.append(np.nonzero(passes)[0])
        points.append(surface[passes] + fraction[:, None] * (surface_ends[passes] - surface[passes]))
    return np.concatenate(owners), np.concatenate(points)


def _bounds_on_path(pieces: np.ndarray, points: np.ndarray, count: int) -> Section | None:
    """The joint bounds of the pieces that reach over the path (across = 0)."""
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, pieces, points)
    np.maximum.at(high, pieces, points)
    on_path = (low[:, 0] <= 0.0) & (high[:, 0] >= 0.0)
    if not on_path.any():
        return None
    (left, bottom), (right, top) = low[on_path].min(axis=0), high[on_path].max(axis=0)
    return Section(float(right - left), float(bottom), float(top), float((left + right) / 2))
