# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring a body across the spine: the section at a spot, its width at one height, and the band
where it is wide enough. Kept apart from validate.py so the joint types can test a section's shape
without importing the checks that import them. This module does not import orca.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from manifold3d import Manifold

FIT_TOLERANCE = 0.01  # mm; a body measured this far under a size's minimum still fits it

SLAB_THICKNESS = 1.0  # mm along the spine
SLAB_PADDING = 1.0  # mm the slab runs past the solid, so its side faces never meet the surface
LEVEL_THICKNESS = 0.005  # mm each side of a height whose width is measured
LEVEL_SPAN = 2000.0  # mm across, wider than any body
OUTLINE_SAMPLES = 4096  # points, evenly spaced along the section's outline, whose radii are compared
SLAB_MIDDLE = 0.0  # mm along the spine where the slab is cut across
BAND_STEP = 0.1  # mm between the heights at which a section's wide band is measured
KEPT_SLABS = 8  # a spot is asked for its size, its roundness and its band one after the other


@dataclass(frozen=True)
class Section:
    """The body across the spine at one spot."""

    width: float  # mm
    z_low: float  # world mm
    z_high: float  # world mm
    center: float = 0.0  # mm from the spine point to the middle of the body, across the spine (frame +Y)

    @property
    def height(self) -> float:
        return self.z_high - self.z_low


def _world_to_frame(x: float, y: float, direction_x: float, direction_y: float) -> np.ndarray:
    """3x4 matrix into a frame with +X along the spine and its origin on the spine at z = 0."""
    return np.array([
        [direction_x, direction_y, 0.0, -(direction_x * x + direction_y * y)],
        [-direction_y, direction_x, 0.0, direction_y * x - direction_x * y],
        [0.0, 0.0, 1.0, 0.0],
    ])


@lru_cache(maxsize=KEPT_SLABS)
def _spine_pieces(solid: Manifold, x: float, y: float, direction_x: float, direction_y: float) -> tuple[Manifold, ...]:
    """The pieces of a thin slab across the spine that lie on the spine, in the spine's frame."""
    in_frame = solid.transform(_world_to_frame(x, y, direction_x, direction_y))
    _, y_min, z_min, _, y_max, z_max = in_frame.bounding_box()
    size = (SLAB_THICKNESS, y_max - y_min + 2 * SLAB_PADDING, z_max - z_min + 2 * SLAB_PADDING)
    slab = Manifold.cube(size).translate((-SLAB_THICKNESS / 2, y_min - SLAB_PADDING, z_min - SLAB_PADDING))
    pieces = (in_frame ^ slab).decompose()
    return tuple(piece for piece in pieces if (box := piece.bounding_box())[1] <= 0.0 <= box[4])


def measure_section(solid: Manifold, x: float, y: float, direction_x: float, direction_y: float) -> Section | None:
    """Width and height of the body at a spine point, from a thin slab across the spine.

    Only the slab's pieces on the spine count, so another arm of a curled body or a separate
    part that the slab also crosses does not widen the reading. A side part joined to the body
    does widen it. Returns None when no piece of the slab lies on the spine."""
    boxes = [piece.bounding_box() for piece in _spine_pieces(solid, x, y, direction_x, direction_y)]
    if not boxes:
        return None
    left, right = min(box[1] for box in boxes), max(box[4] for box in boxes)
    return Section(right - left, min(box[2] for box in boxes), max(box[5] for box in boxes), (left + right) / 2)


def width_at_height(solid: Manifold, x: float, y: float, direction_x: float, direction_y: float,
                    z: float) -> float:
    """Width of the section at one height, measured like `measure_section`; 0 where the body has none."""
    level = Manifold.cube((SLAB_THICKNESS * 2, LEVEL_SPAN, 2 * LEVEL_THICKNESS)).translate(
        (-SLAB_THICKNESS, -LEVEL_SPAN / 2, z - LEVEL_THICKNESS))
    boxes = [box for piece in _spine_pieces(solid, x, y, direction_x, direction_y)
             if not (cut := piece ^ level).is_empty() and (box := cut.bounding_box())]
    return max(box[4] for box in boxes) - min(box[1] for box in boxes) if boxes else 0.0


def wide_band(solid: Manifold, x: float, y: float, direction_x: float, direction_y: float,
              min_width: float) -> tuple[float, float] | None:
    """The lowest and highest height of the run of the section, around its widest height, where
    the body is at least `min_width` wide; None when it is nowhere that wide.

    Measured every BAND_STEP and read inward, so each end lies inside the band and the band is
    never reported taller than it is."""
    pieces = _spine_pieces(solid, x, y, direction_x, direction_y)
    if not pieces:
        return None
    z_min, z_max = min(p.bounding_box()[2] for p in pieces), max(p.bounding_box()[5] for p in pieces)
    heights = [z_min + step * BAND_STEP for step in range(int((z_max - z_min) / BAND_STEP) + 1)]
    widths = [_width_of_pieces_at(pieces, z) for z in heights]
    widest = max(range(len(heights)), key=widths.__getitem__)
    if widths[widest] < min_width - FIT_TOLERANCE:
        return None
    low = high = widest
    while low > 0 and widths[low - 1] >= min_width - FIT_TOLERANCE:
        low -= 1
    while high < len(heights) - 1 and widths[high + 1] >= min_width - FIT_TOLERANCE:
        high += 1
    return heights[low], heights[high]


def _width_of_pieces_at(pieces: Sequence[Manifold], z: float) -> float:
    """Across-spine extent of the slab pieces at one height; 0 where they have none."""
    extents = [bounds for piece in pieces if not (cut := piece.slice(z)).is_empty() and (bounds := cut.bounds())]
    return max(b[3] for b in extents) - min(b[1] for b in extents) if extents else 0.0


def section_outline(solid: Manifold, x: float, y: float, direction_x: float, direction_y: float) -> np.ndarray | None:
    """The outer outline of the section across the spine at a spot, as a closed (N, 2) polygon of (across,
    up) mm, or None when the body has no piece on the spine. Holes (a pipe's bore) are not part of it."""
    to_section = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])  # (x, y, z) to (y, z, x)
    outlines = [polygon for piece in _spine_pieces(solid, x, y, direction_x, direction_y)
                for polygon in piece.transform(to_section).slice(SLAB_MIDDLE).to_polygons()]
    outlines = [polygon for polygon in outlines if _signed_area(polygon) > 0.0]  # outer contours run counterclockwise
    return max(outlines, key=_signed_area) if outlines else None


def _signed_area(polygon: np.ndarray) -> float:
    after = np.roll(polygon, -1, axis=0)
    return float(np.sum(polygon[:, 0] * after[:, 1] - after[:, 0] * polygon[:, 1]) / 2)


def _area_center(polygon: np.ndarray) -> np.ndarray:
    after = np.roll(polygon, -1, axis=0)
    cross = polygon[:, 0] * after[:, 1] - after[:, 0] * polygon[:, 1]
    return np.sum((polygon + after) * cross[:, None], axis=0) / (6 * _signed_area(polygon))


def _evenly_along(polygon: np.ndarray, count: int) -> np.ndarray:
    """`count` points evenly spaced along the closed outline."""
    closed = np.vstack([polygon, polygon[:1]])
    lengths = np.hypot(*np.diff(closed, axis=0).T)
    along = np.concatenate([[0.0], np.cumsum(lengths)])
    targets = np.linspace(0.0, along[-1], count, endpoint=False)
    return np.column_stack([np.interp(targets, along, closed[:, axis]) for axis in (0, 1)])


def radial_deviation(solid: Manifold, x: float, y: float, direction_x: float, direction_y: float) -> float:
    """How far the section's outline strays from a circle: the largest |r - mean r| / mean r over the outline,
    r being the distance from the section's area center. Depends on the outline only, not on how it is turned:
    a regular polygon of n sides reads about 1 / 3 of (pi / n) squared, whatever side is down. 1.0 when there is no section."""
    outline = section_outline(solid, x, y, direction_x, direction_y)
    if outline is None:
        return 1.0
    center = _area_center(outline)
    points = np.vstack([outline, _evenly_along(outline, OUTLINE_SAMPLES)])  # the corners too, for the largest radius
    radii = np.hypot(*(points - center).T)
    mean = float(np.mean(radii[len(outline):]))
    return float(np.max(np.abs(radii - mean)) / mean)
