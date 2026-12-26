# SPDX-License-Identifier: GPL-3.0-or-later
"""A path the user drew on the model, cleaned up and checked against the body's top-view silhouette.

The checks are global: whether a cut across the path parts the body is asked of the whole silhouette,
since the stations' own corridor test sees only the body next to one joint.
This module does not import orca.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import JoinType, Manifold

from .skeleton import arc_lengths, resample, smooth, tangents
from .spine import Spine

MIN_USABLE_LENGTH = 8.0  # mm between the end margins; no joint of any type has room on less
END_MARGIN = 2.0  # mm at each end of a path that no joint comes closer than
MIN_PATH_LENGTH = MIN_USABLE_LENGTH + 2 * END_MARGIN
EDGE_TOLERANCE = 0.05  # mm a drawn point may lie outside the silhouette: the pointer's pick on a wall is not exact
MIN_POINTS = 2
# Two spots of a path closer together than its point spacing, yet further apart than this along it, mean that
# it crosses itself or runs back over itself. Anything smaller than that is jitter the smoothing leaves.
TOUCH_DISTANCE = 1.0  # mm
MIN_LOOP_LENGTH = 4.0  # mm

UNREADABLE = "The path could not be read, so please draw it again."
TOO_SHORT = f"The path is too short: draw at least {MIN_PATH_LENGTH:.0f} mm."
OFF_THE_BODY = "The path leaves the model, so draw it on the model from start to end."
CROSSES_ITSELF = "The path meets itself, so draw it in one direction without crossing it."
ON_A_RING = "One cut cannot part the model here, because this part goes round a hole."


@dataclass(frozen=True)
class _Outline:
    """Every edge of the silhouette, and which closed contour it belongs to."""
    starts: np.ndarray  # (N, 2) mm
    ends: np.ndarray  # (N, 2) mm
    contours: np.ndarray  # (N,) contour number


@dataclass(frozen=True)
class _Chord:
    """The straight cut across the path at one spot, as far as the body reaches on both sides."""
    width: float  # mm
    parts_body: bool


def drawn_path(solid: Manifold, points: object) -> Spine | str:
    """The path through the user's points (world x, y in mm, in drawing order), or why it cannot be one.

    The spine's widths are the silhouette's, as on a branch of the centerline."""
    raw = _readable(points)
    if raw is None:
        return UNREADABLE
    outline = _outline_of(solid)
    if outline is None or _outside_box(raw, outline):
        return OFF_THE_BODY
    if arc_lengths(raw)[-1] < MIN_PATH_LENGTH:
        return TOO_SHORT
    path = resample(smooth(resample(raw)))
    length = float(arc_lengths(path)[-1])
    if length < MIN_PATH_LENGTH:
        return TOO_SHORT
    if _meets_itself(path):
        return CROSSES_ITSELF
    chords = _chords(path, outline)
    if chords is None or _crosses_outline(path, outline):
        return OFF_THE_BODY
    along = arc_lengths(path)
    usable = (along >= END_MARGIN) & (along <= length - END_MARGIN)
    if not all(chord.parts_body for chord, inside in zip(chords, usable) if inside):
        return ON_A_RING
    return Spine(path, np.array([chord.width for chord in chords]), length)


def _readable(points: object) -> np.ndarray | None:
    """The points as an (N, 2) array, or None when they are not at least two finite pairs of numbers."""
    try:
        table = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if table.ndim != 2 or table.shape[1] != 2 or len(table) < MIN_POINTS or not np.isfinite(table).all():
        return None
    return table


def _outline_of(solid: Manifold) -> _Outline | None:
    """The silhouette's edges, EDGE_TOLERANCE outside the body; None for an empty body."""
    polygons = solid.project().offset(EDGE_TOLERANCE, JoinType.Miter).to_polygons()
    if not polygons:
        return None
    starts = np.vstack(polygons)
    ends = np.vstack([np.roll(polygon, -1, axis=0) for polygon in polygons])
    return _Outline(starts, ends, np.repeat(np.arange(len(polygons)), [len(polygon) for polygon in polygons]))


def _outside_box(points: np.ndarray, outline: _Outline) -> bool:
    """Whether a point lies outside the silhouette's bounding box. Asked first, so that a point far
    away never becomes a path of a million steps."""
    return bool((points < outline.starts.min(axis=0)).any() or (points > outline.starts.max(axis=0)).any())


def _meets_itself(path: np.ndarray) -> bool:
    along = arc_lengths(path)
    for index, point in enumerate(path):
        later = along - along[index] >= MIN_LOOP_LENGTH
        if (np.linalg.norm(path[later] - point, axis=1) < TOUCH_DISTANCE).any():
            return True
    return False


def _cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _crosses_outline(path: np.ndarray, outline: _Outline) -> bool:
    """Whether any step of the path crosses the silhouette's edge, however narrow the gap it jumps."""
    edges = outline.ends - outline.starts
    for start, end in zip(path[:-1], path[1:]):
        step = end - start
        edge_ends_apart = (_cross(step, outline.starts - start) > 0) != (_cross(step, outline.ends - start) > 0)
        step_ends_apart = (_cross(edges, start - outline.starts) > 0) != (_cross(edges, end - outline.starts) > 0)
        if (edge_ends_apart & step_ends_apart).any():
            return True
    return False


def _chords(path: np.ndarray, outline: _Outline) -> list[_Chord] | None:
    """The cut across the path at each of its points, or None when a point lies outside the silhouette."""
    chords = []
    for point, direction in zip(path, tangents(path)):
        chord = _chord(point, direction, outline)
        if chord is None:
            return None
        chords.append(chord)
    return chords


def _chord(point: np.ndarray, direction: np.ndarray, outline: _Outline) -> _Chord | None:
    """The cut through a point, or None when the point is outside.

    A straight cut from edge to edge parts a flat shape exactly when both its ends lie on the same closed
    contour. From the outer contour to a hole, or from hole to hole, the body stays joined round the hole."""
    start_side = (outline.starts - point) @ direction
    end_side = (outline.ends - point) @ direction
    crossed = np.nonzero((start_side > 0) != (end_side > 0))[0]
    fraction = start_side[crossed] / (start_side[crossed] - end_side[crossed])
    hits = outline.starts[crossed] + fraction[:, None] * (outline.ends[crossed] - outline.starts[crossed]) - point
    across = hits @ np.array([-direction[1], direction[0]])
    left, right = np.nonzero(across > 0)[0], np.nonzero(across <= 0)[0]
    if len(left) % 2 == 0:  # an even number of edges on one side: the point is outside
        return None
    nearest_left = left[np.argmin(across[left])]
    nearest_right = right[np.argmax(across[right])]
    contours = outline.contours[crossed]
    return _Chord(float(across[nearest_left] - across[nearest_right]),
                  bool(contours[nearest_left] == contours[nearest_right]))
