# SPDX-License-Identifier: GPL-3.0-or-later
"""Raster and polyline helpers shared by the spine finder and the manual joint network.

A silhouette is rasterized to a `Mask`, thinned to a one-pixel skeleton (Zhang-Suen), and polylines
over it are resampled, smoothed, extended to the silhouette's edge and measured. This module does
not import orca.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_RESOLUTION = 0.5  # mm per raster pixel
RASTER_MARGIN = 2  # empty pixels around the silhouette so thinning never touches the border
SPINE_SPACING = 1.0  # mm between spine points
SMOOTHING_WINDOW = 5.0  # mm of the moving average
TANGENT_SPAN = 8.0  # mm of spine at each end used to estimate the end tangent
EXTENSION_STEP = 0.25  # mm per step when extending an end to the silhouette's edge
MAX_EXTENSION = 60.0  # mm; a safety stop for the extension
CHORD_STEP = 0.25  # mm per step when measuring the width
MAX_HALF_CHORD = 200.0  # mm; a safety stop for the width measurement
MIN_POLYGON_POINTS = 3
# The eight neighbors clockwise from north, as (row offset, column offset) with row = y.
NEIGHBOR_OFFSETS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
NORTH, EAST, SOUTH, WEST = 0, 2, 4, 6  # indices into NEIGHBOR_OFFSETS
NEIGHBOR_COUNT = len(NEIGHBOR_OFFSETS)
MIN_LIVE_NEIGHBORS, MAX_LIVE_NEIGHBORS = 2, 6  # Zhang-Suen keeps pixels outside this range
MIN_SEGMENT = 1e-9  # mm; shorter steps carry no direction


@dataclass(frozen=True)
class Mask:
    cells: np.ndarray  # (rows, cols) bool, row = y, column = x
    origin: np.ndarray  # (x, y) mm of the lower-left corner
    resolution: float

    def contains(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point (..., 2) in mm lies on a filled pixel."""
        index = np.floor((xy - self.origin) / self.resolution).astype(np.int64)
        col, row = index[..., 0], index[..., 1]
        rows, cols = self.cells.shape
        valid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        found = np.zeros(valid.shape, dtype=bool)
        found[valid] = self.cells[row[valid], col[valid]]
        return found


def rasterize(polygons: list[np.ndarray], resolution: float) -> Mask | None:
    """Even-odd scanline fill, sampling each pixel at its center."""
    polygons = [p for p in polygons if len(p) >= MIN_POLYGON_POINTS]
    if not polygons:
        return None
    low = np.min([p.min(axis=0) for p in polygons], axis=0)
    high = np.max([p.max(axis=0) for p in polygons], axis=0)
    origin = low - RASTER_MARGIN * resolution
    cols, rows = np.ceil((high - origin) / resolution).astype(int) + RASTER_MARGIN
    cells = np.zeros((rows, cols), dtype=bool)
    crossings: list[list[float]] = [[] for _ in range(rows)]
    for polygon in polygons:
        start = (polygon - origin) / resolution
        end = np.roll(start, -1, axis=0)
        for (x0, y0), (x1, y1) in zip(start, end):
            if y0 == y1:
                continue
            # Half-open in y so a vertex shared by two edges is counted once.
            first = max(int(np.ceil(min(y0, y1) - 0.5)), 0)
            last = min(int(np.ceil(max(y0, y1) - 0.5)) - 1, rows - 1)
            for row in range(first, last + 1):
                crossings[row].append(x0 + (row + 0.5 - y0) / (y1 - y0) * (x1 - x0))
    for row, xs in enumerate(crossings):
        xs.sort()
        for left, right in zip(xs[0::2], xs[1::2]):
            cells[row, max(int(np.ceil(left - 0.5)), 0):max(int(np.ceil(right - 0.5)), 0)] = True
    return Mask(cells, origin, resolution)


def thin(cells: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning down to a one-pixel-wide skeleton. Only the pixels still filled are looked at."""
    padded = np.pad(cells, 1).astype(np.uint8)
    image = padded.reshape(-1)  # a view of `padded`
    steps = [dr * padded.shape[1] + dc for dr, dc in NEIGHBOR_OFFSETS]
    filled = np.flatnonzero(image)
    changed = True
    while changed:
        changed = False
        for first_pass in (True, False):
            p = [image[filled + step] for step in steps]
            live = sum(p)
            transitions = sum(((p[i] == 0) & (p[(i + 1) % NEIGHBOR_COUNT] == 1)).astype(np.uint8)
                              for i in range(NEIGHBOR_COUNT))
            if first_pass:
                clear = (p[NORTH] * p[EAST] * p[SOUTH] == 0) & (p[EAST] * p[SOUTH] * p[WEST] == 0)
            else:
                clear = (p[NORTH] * p[EAST] * p[WEST] == 0) & (p[NORTH] * p[SOUTH] * p[WEST] == 0)
            remove = (live >= MIN_LIVE_NEIGHBORS) & (live <= MAX_LIVE_NEIGHBORS) & (transitions == 1) & clear
            if remove.any():
                image[filled[remove]] = 0
                filled = filled[~remove]
                changed = True
    return padded[1:-1, 1:-1].astype(bool)


def _outer_rim(cells: np.ndarray) -> np.ndarray:
    """The outside pixels with a filled one beside them. The outside pixel nearest to a filled one is always
    such a pixel, since a step from any other toward it stays outside."""
    beside = np.zeros_like(cells)
    beside[1:] |= cells[:-1]
    beside[:-1] |= cells[1:]
    beside[:, 1:] |= cells[:, :-1]
    beside[:, :-1] |= cells[:, 1:]
    return beside & ~cells


def inscribed_radii(path: list[tuple[int, int]], cells: np.ndarray, resolution: float) -> np.ndarray:
    """Distance in mm from each path pixel, which lies inside the mask, to the nearest pixel outside it."""
    outside = np.argwhere(_outer_rim(cells))
    radii = np.empty(len(path))
    for i, pixel in enumerate(path):
        radii[i] = np.sqrt(((outside - pixel) ** 2).sum(axis=1).min()) * resolution
    return radii


def arc_lengths(points: np.ndarray) -> np.ndarray:
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def resample(points: np.ndarray) -> np.ndarray:
    """Points every SPINE_SPACING along the polyline, ending exactly at its far end."""
    arc = arc_lengths(points)
    stations = np.arange(0.0, arc[-1], SPINE_SPACING)
    if arc[-1] - stations[-1] > MIN_SEGMENT:
        stations = np.append(stations, arc[-1])
    return np.column_stack([np.interp(stations, arc, points[:, axis]) for axis in range(2)])


def smooth(points: np.ndarray) -> np.ndarray:
    """Moving average whose window shrinks at the ends; the end points stay where they are."""
    half = int(SMOOTHING_WINDOW / SPINE_SPACING) // 2
    smoothed = np.empty_like(points)
    for i in range(len(points)):
        smoothed[i] = points[max(i - half, 0):i + half + 1].mean(axis=0)
    smoothed[0], smoothed[-1] = points[0], points[-1]
    return smoothed


def extend_to_edge(points: np.ndarray, mask: Mask, start: bool = True, end: bool = True) -> np.ndarray:
    """Push the chosen ends along their tangent until the next step would leave the silhouette."""
    span = max(int(TANGENT_SPAN / SPINE_SPACING), 1)

    def grow(tail: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        tangent = tail - anchor
        norm = np.linalg.norm(tangent)
        if norm < MIN_SEGMENT:
            return tail[None, :]
        steps = np.arange(1, int(MAX_EXTENSION / EXTENSION_STEP) + 1) * EXTENSION_STEP
        probes = tail + steps[:, None] * (tangent / norm)
        outside = np.nonzero(~mask.contains(probes))[0]
        reach = outside[0] if len(outside) else len(steps)
        return np.vstack([tail[None, :], probes[:reach]])

    tail_end = grow(points[-1], points[max(len(points) - 1 - span, 0)]) if end else points[-1:]
    head = grow(points[0], points[min(span, len(points) - 1)]) if start else points[:1]
    return np.vstack([head[::-1], points, tail_end])


def tangents(points: np.ndarray) -> np.ndarray:
    """Unit direction at every point by central differences."""
    raw = np.gradient(points, axis=0)
    norm = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), MIN_SEGMENT)
    return raw / norm


def chord_widths(points: np.ndarray, mask: Mask) -> np.ndarray:
    """Length of the mask run through each point along the perpendicular to the spine."""
    directions = tangents(points)
    normals = np.column_stack([-directions[:, 1], directions[:, 0]])
    offsets = np.arange(1, int(MAX_HALF_CHORD / CHORD_STEP) + 1) * CHORD_STEP
    widths = np.zeros(len(points))
    for sign in (1.0, -1.0):
        probes = points[:, None, :] + sign * offsets[None, :, None] * normals[:, None, :]
        outside = ~mask.contains(probes)
        first_outside = np.where(outside.any(axis=1), outside.argmax(axis=1), len(offsets))
        widths += first_outside * CHORD_STEP
    return widths
