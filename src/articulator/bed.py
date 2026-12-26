# SPDX-License-Identifier: GPL-3.0-or-later
"""The printer's bed: whether a model can fit on it at all, and how far it reaches past its edges where it stands.
This module does not import orca."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CORNER_SEPARATOR, AXIS_SEPARATOR = ",", "x"  # as OrcaSlicer writes a list of points: "0x0,256x0,256x256,0x256"
MIN_CORNERS = 3
MIN_CIRCLE_CORNERS = 16  # OrcaSlicer writes a round bed as a polygon of many corners
CIRCLE_TOLERANCE = 0.01  # of the radius that the corners of a round bed may differ by
TURN_STEP = 1.0  # degrees between the ways a model is turned on the bed
HALF_TURN = 180.0  # degrees; turned further it covers the same again
SIZE_TOLERANCE = 0.01  # mm
IN_A_LINE = 1e-12  # mm^2; three points closer to a line than this have no circle through them
SHUFFLE_SEED = 0  # the points are taken in a fixed random order: in hull order the circle search is slow
SIDES = ("left", "right", "front", "back")  # as seen from the front of the printer: low x, high x, low y, high y
ROUND_EDGE = "edge"  # the one side of a round bed


@dataclass(frozen=True)
class Bed:
    """A bed that is neither a rectangle nor a circle counts as the rectangle around it, so that a model it refuses
    is too large for certain; only where it stands may then go unnoticed."""
    low: tuple[float, float]  # mm, the corner with the smallest x and y
    high: tuple[float, float]
    height: float  # mm; infinite when the printer sets no limit
    radius: float | None = None  # mm, for a round bed, around the middle of low and high

    @property
    def width(self) -> float:
        return self.high[0] - self.low[0]

    @property
    def depth(self) -> float:
        return self.high[1] - self.low[1]

    @property
    def middle(self) -> np.ndarray:
        return (np.array(self.low) + np.array(self.high)) / 2

    def holds(self, outline: np.ndarray, height: float) -> bool:
        """Whether a model with these outline points (N, 2) fits somewhere on the bed, turned any way."""
        if height > self.height + SIZE_TOLERANCE:
            return False
        if self.radius is not None:
            return _enclosing_radius(outline) <= self.radius + SIZE_TOLERANCE
        angles = np.radians(np.arange(0.0, HALF_TURN, TURN_STEP))
        widths = np.ptp(outline @ np.stack([np.cos(angles), np.sin(angles)]), axis=0)
        depths = np.ptp(outline @ np.stack([-np.sin(angles), np.cos(angles)]), axis=0)
        return bool(((widths <= self.width + SIZE_TOLERANCE) & (depths <= self.depth + SIZE_TOLERANCE)).any())

    def overhang(self, outline: np.ndarray) -> dict[str, float]:
        """mm the model reaches past each side where it stands; a round bed has one side."""
        if self.radius is not None:
            past = float(np.linalg.norm(outline - self.middle, axis=1).max()) - self.radius
            return {ROUND_EDGE: past} if past > SIZE_TOLERANCE else {}
        low, high = outline.min(axis=0), outline.max(axis=0)
        reaches = (self.low[0] - low[0], high[0] - self.high[0], self.low[1] - low[1], high[1] - self.high[1])
        return {side: float(past) for side, past in zip(SIDES, reaches) if past > SIZE_TOLERANCE}


def bed_from_settings(area: str | None, height: str | None) -> Bed | None:
    """The bed from a printer preset's printable area and height as OrcaSlicer writes them, or None when the
    area cannot be read."""
    try:
        corners = np.array([[float(value) for value in corner.split(AXIS_SEPARATOR)]
                            for corner in (area or "").split(CORNER_SEPARATOR)])
    except ValueError:
        return None
    if corners.ndim != 2 or corners.shape[1] != 2 or len(corners) < MIN_CORNERS or not np.isfinite(corners).all():
        return None
    low, high = corners.min(axis=0), corners.max(axis=0)
    if not (high - low > 0.0).all():
        return None
    return Bed(tuple(map(float, low)), tuple(map(float, high)), _height_limit(height), _circle_radius(corners))


def _circle_radius(corners: np.ndarray) -> float | None:
    """The radius of a bed whose corners lie on a circle, or None."""
    if len(corners) < MIN_CIRCLE_CORNERS:
        return None
    distances = np.linalg.norm(corners - (corners.min(axis=0) + corners.max(axis=0)) / 2, axis=1)
    return float(distances.mean()) if np.ptp(distances) <= CIRCLE_TOLERANCE * distances.mean() else None


def _height_limit(height: str | None) -> float:
    try:
        limit = float(height or "")
    except ValueError:
        return math.inf
    return limit if limit > 0.0 else math.inf


def _enclosing_radius(points: np.ndarray) -> float:
    """The radius of the smallest circle around the points (Welzl's algorithm, without recursion)."""
    hull = _hull(points)
    hull = hull[np.random.default_rng(SHUFFLE_SEED).permutation(len(hull))]
    center, radius = hull[0], 0.0
    for first, point in enumerate(hull):
        if _outside(point, center, radius):
            center, radius = point, 0.0
            for second, other in enumerate(hull[:first]):
                if _outside(other, center, radius):
                    center, radius = (point + other) / 2, float(np.linalg.norm(point - other)) / 2
                    for third in hull[:second]:
                        if _outside(third, center, radius):
                            center, radius = _circle_through(point, other, third)
    return radius


def _outside(point: np.ndarray, center: np.ndarray, radius: float) -> bool:
    return float(np.linalg.norm(point - center)) > radius + SIZE_TOLERANCE / 2


def _circle_through(one: np.ndarray, two: np.ndarray, three: np.ndarray) -> tuple[np.ndarray, float]:
    """The circle through three points; for three in a line, the one over the two farthest apart."""
    (ax, ay), (bx, by), (cx, cy) = one, two, three
    determinant = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(determinant) < IN_A_LINE:
        pairs = [(one, two), (one, three), (two, three)]
        start, end = max(pairs, key=lambda pair: np.linalg.norm(pair[0] - pair[1]))
        return (start + end) / 2, float(np.linalg.norm(start - end)) / 2
    squares = [ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy]
    center = np.array([squares[0] * (by - cy) + squares[1] * (cy - ay) + squares[2] * (ay - by),
                       squares[0] * (cx - bx) + squares[1] * (ax - cx) + squares[2] * (bx - ax)]) / determinant
    return center, float(np.linalg.norm(one - center))


def _hull(points: np.ndarray) -> np.ndarray:
    """The corners of the convex hull (Andrew's monotone chain), so the circle is sought among few points."""
    ordered = sorted(map(tuple, np.unique(np.round(points, 6), axis=0)))
    if len(ordered) < MIN_CORNERS:
        return np.array(ordered)

    def chain(sequence):
        kept: list[tuple[float, float]] = []
        for point in sequence:
            while len(kept) >= 2 and _turn(kept[-2], kept[-1], point) <= 0.0:
                kept.pop()
            kept.append(point)
        return kept[:-1]
    return np.array(chain(ordered) + chain(reversed(ordered)))


def _turn(origin, first, second) -> float:
    return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (second[0] - origin[0])
