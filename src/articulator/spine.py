# SPDX-License-Identifier: GPL-3.0-or-later
"""The spine of a body: a center line through its top-view silhouette, with the body's width along it.

The silhouette is rasterized, thinned to a one-pixel skeleton (Zhang-Suen) and the longest path
of that skeleton is trimmed of corner spurs, smoothed and extended to the silhouette's edge. The
spine starts at its end with the smaller x. This module does not import orca.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from manifold3d import Manifold

from .skeleton import (DEFAULT_RESOLUTION, MIN_SEGMENT, NEIGHBOR_OFFSETS, SPINE_SPACING, arc_lengths, chord_widths,
                       extend_to_edge, inscribed_radii, rasterize, resample, smooth, tangents, thin)

SPUR_SLOPE = 0.15  # radius gained per mm of path above which an end still runs along a corner spur
SPUR_LOOKAHEAD = 4.0  # mm of path over which that slope is measured
SPUR_MAX_RADII = 3.0  # a spur is at most this many local radii long; a longer steep rise is a wedge, not a spur


@dataclass(frozen=True)
class Spine:
    points: np.ndarray  # (N, 2) mm, one every SPINE_SPACING, the last one at `length`
    widths: np.ndarray  # (N,) mm, the silhouette's chord perpendicular to the spine
    length: float  # mm along the spine


def _farthest(start: tuple[int, int], pixels: set[tuple[int, int]]) -> tuple[tuple[int, int], dict]:
    """Breadth-first search over 8-connected skeleton pixels: the farthest pixel and the parent map."""
    parent = {start: None}
    queue = deque([start])
    last = start
    while queue:
        last = queue.popleft()
        for dr, dc in NEIGHBOR_OFFSETS:
            nxt = (last[0] + dr, last[1] + dc)
            if nxt in pixels and nxt not in parent:
                parent[nxt] = last
                queue.append(nxt)
    return last, parent


def _longest_path(skeleton: np.ndarray) -> list[tuple[int, int]]:
    """The longest path over all skeleton components, by two breadth-first searches per component."""
    pixels = {(int(r), int(c)) for r, c in zip(*np.nonzero(skeleton))}
    best: list[tuple[int, int]] = []
    unvisited = set(pixels)
    while unvisited:
        end_a, component = _farthest(next(iter(unvisited)), pixels)
        unvisited -= component.keys()
        end_b, parent = _farthest(end_a, pixels)
        path = []
        node = end_b
        while node is not None:
            path.append(node)
            node = parent[node]
        if len(path) > len(best):
            best = path
    return best


def spur_pixels(radii: np.ndarray, resolution: float) -> int:
    """How many pixels at the start of a path, given each pixel's inscribed radius, run along a corner spur."""
    look = max(int(SPUR_LOOKAHEAD / resolution), 1)
    i = 0
    while (i + look < len(radii) and (radii[i + look] - radii[i]) / (look * resolution) > SPUR_SLOPE
           and i * resolution < SPUR_MAX_RADII * radii[i]):
        i += 1
    return i


def _trim_spurs(path: list[tuple[int, int]], cells: np.ndarray, resolution: float) -> list[tuple[int, int]]:
    """Cut the ends of the path that run into the silhouette's corners.

    Thinning a blunt end forks the skeleton toward the two corners. Along such a spur the inscribed
    radius falls steeply toward the end, unlike along the body where it changes slowly, so each end
    is trimmed back to where the radius stops rising steeply. A spur is only about one half-width
    long, so a trim also stops once it is SPUR_MAX_RADII local radii long: a body that widens
    steadily (a wedge, a tail) keeps its curvature instead of being cut down to a stub."""
    radii = inscribed_radii(path, cells, resolution)
    head = spur_pixels(radii, resolution)
    tail = spur_pixels(radii[::-1], resolution)
    if head + tail >= len(path) - 1:
        return path
    return path[head:len(path) - tail]


def find_spine(solid: Manifold, resolution: float = DEFAULT_RESOLUTION) -> Spine | None:
    """The spine of the solid's top-view silhouette, or None when it has no silhouette."""
    mask = rasterize([np.asarray(p, dtype=np.float64) for p in solid.project().to_polygons()], resolution)
    if mask is None:
        return None
    path = _longest_path(thin(mask.cells))
    if len(path) < 2:
        return None
    path = _trim_spurs(path, mask.cells, resolution)
    centers = np.array([(c + 0.5, r + 0.5) for r, c in path]) * resolution + mask.origin
    points = resample(extend_to_edge(smooth(resample(centers)), mask))
    if tuple(points[-1]) < tuple(points[0]):  # start at the end with the smaller x, then smaller y
        points = points[::-1].copy()
    return Spine(points, chord_widths(points, mask), float(arc_lengths(points)[-1]))


def stations_along(spine: Spine) -> np.ndarray:
    """Arc length of each spine point: SPINE_SPACING apart, the last one at the spine's length."""
    return np.minimum(np.arange(len(spine.points)) * SPINE_SPACING, spine.length)


def _locate(spine: Spine, distance: float) -> tuple[int, float]:
    """The segment holding `distance` (clamped onto the spine) and the fraction along it."""
    stations = stations_along(spine)
    distance = float(np.clip(distance, 0.0, spine.length))
    index = int(np.searchsorted(stations, distance, side="right")) - 1
    index = min(max(index, 0), len(stations) - 2)
    span = stations[index + 1] - stations[index]
    return index, (distance - stations[index]) / span if span > MIN_SEGMENT else 0.0


def point_at(spine: Spine, distance: float) -> tuple[float, float]:
    """The spine point `distance` mm from its start; distances outside the spine clamp to its ends."""
    index, fraction = _locate(spine, distance)
    x, y = spine.points[index] * (1 - fraction) + spine.points[index + 1] * fraction
    return float(x), float(y)


def width_at(spine: Spine, distance: float) -> float:
    """The silhouette's width in mm across the spine, `distance` mm from its start."""
    return float(np.interp(distance, stations_along(spine), spine.widths))


def direction_at(spine: Spine, distance: float) -> tuple[float, float]:
    """The unit tangent of the spine `distance` mm from its start."""
    index, fraction = _locate(spine, distance)
    directions = tangents(spine.points)
    x, y = directions[index] * (1 - fraction) + directions[index + 1] * fraction
    norm = max(float(np.hypot(x, y)), MIN_SEGMENT)
    return float(x / norm), float(y / norm)
