# SPDX-License-Identifier: GPL-3.0-or-later
"""The centerline network of a body: every branch of its top-view silhouette's skeleton, as spines.

The silhouette is rasterized and thinned to a one-pixel skeleton. The skeleton becomes a graph whose
nodes are its end and junction pixels and whose edges are the pixel runs between them. Corner spurs
are pruned, pass-through nodes are joined away, and each remaining edge becomes a `Spine` that the
manual joint search walks along. This module does not import orca.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Container
from dataclasses import dataclass, field

import numpy as np
from manifold3d import Manifold

from .skeleton import (DEFAULT_RESOLUTION, NEIGHBOR_OFFSETS, SPINE_SPACING, Mask, arc_lengths, chord_widths,
                       extend_to_edge, inscribed_radii, rasterize, resample, smooth, thin)
from .spine import Spine, spur_pixels, stations_along

MIN_BRANCH_LENGTH = 2.0  # mm; shorter branches are raster noise, not places for a joint
PATH_DEGREE = 2  # skeleton neighbors of a pixel in the middle of a run
FREE_END_DEGREE = 1  # graph degree of a node where a branch ends in open silhouette
MIN_JUNCTION_DEGREE = 3  # graph degree of a node where branches meet
MIN_PATH_PIXELS = 2  # pixels a run needs to have a direction
# A spur reaches at most this many inscribed radii at its junction. Lower than the single spine's
# SPUR_MAX_RADII: a network keeps real limbs that are only a little longer than the body is wide.
NETWORK_SPUR_RADII = 2.0
KEPT_AT_A_SPUR_ONLY_JUNCTION = 2  # the longest edges kept where every edge at a junction is a spur

Pixel = tuple[int, int]  # (row, column), row = y


@dataclass(frozen=True)
class BranchEnds:
    """What each end of a branch meets: a junction id shared by the branches that meet there, or None
    for a free end in open silhouette."""
    start: int | None
    end: int | None


@dataclass(frozen=True)
class Centerline:
    """`ends` and `closed` run parallel to `branches`; a closed loop has `BranchEnds(None, None)`.
    Left out, every branch is an open one with two free ends.

    `junction_radii` holds, per junction id, the radius in mm of the largest disc that fits in the
    silhouette at that junction: how far the body reaches around the point where the branches meet.
    `junction_centers` holds that disc's center. A branch does not always end there: the skeleton
    joins some limbs to a wide junction far from its middle (an arm of a round hub at the hub's rim).

    `stand_in` is set when the body has no branch of its own and the only one is the straight line that
    `_blob_branch` lays through it."""
    branches: list[Spine]
    ends: list[BranchEnds] = field(default=None)  # type: ignore[assignment]
    closed: list[bool] = field(default=None)  # type: ignore[assignment]
    junction_radii: dict[int, float] = field(default_factory=dict)
    junction_centers: dict[int, tuple[float, float]] = field(default_factory=dict)
    stand_in: bool = False

    def __post_init__(self) -> None:
        if self.ends is None:
            object.__setattr__(self, "ends", [BranchEnds(None, None) for _ in self.branches])
        if self.closed is None:
            object.__setattr__(self, "closed", [False for _ in self.branches])


@dataclass
class _Edge:
    """A run of skeleton pixels between two graph nodes; a closed loop has no nodes."""
    pixels: list[Pixel]
    start: int | None
    end: int | None

    @property
    def closed(self) -> bool:
        return self.start is None


# Step 1: the skeleton.

def _skeleton_pixels(mask: Mask) -> set[Pixel]:
    return {(int(r), int(c)) for r, c in zip(*np.nonzero(thin(mask.cells)))}


def _neighbors(pixel: Pixel, pixels: set[Pixel]) -> list[Pixel]:
    candidates = ((pixel[0] + dr, pixel[1] + dc) for dr, dc in NEIGHBOR_OFFSETS)
    return [p for p in candidates if p in pixels]


# Step 2: nodes.

def _find_nodes(pixels: set[Pixel]) -> dict[Pixel, int]:
    """Node id of every pixel whose degree is not 2; touching junction pixels share one id."""
    degree = {p: len(_neighbors(p, pixels)) for p in pixels}
    node_of: dict[Pixel, int] = {}
    node_count = 0
    for pixel in sorted(p for p, d in degree.items() if d != PATH_DEGREE):
        if pixel in node_of:
            continue
        node = node_count
        node_count += 1
        node_of[pixel] = node
        if degree[pixel] < MIN_JUNCTION_DEGREE:
            continue
        queue = deque([pixel])
        while queue:
            for nxt in _neighbors(queue.popleft(), pixels):
                if nxt not in node_of and degree[nxt] >= MIN_JUNCTION_DEGREE:
                    node_of[nxt] = node
                    queue.append(nxt)
    return node_of


# Step 3: edges.

def _walk(first: Pixel, second: Pixel, pixels: set[Pixel], stop: Container[Pixel]) -> list[Pixel]:
    """The pixel run from `first` through `second` and on through path pixels until a `stop` pixel."""
    path = [first, second]
    while path[-1] not in stop:
        path.append(next(p for p in _neighbors(path[-1], pixels) if p != path[-2]))
    return path


def _node_edges(pixels: set[Pixel], node_of: dict[Pixel, int]) -> list[_Edge]:
    """Every run between two nodes, each once."""
    edges = []
    walked: set[tuple[Pixel, Pixel]] = set()
    for pixel, node in sorted(node_of.items()):
        for step in _neighbors(pixel, pixels):
            if node_of.get(step) == node or (pixel, step) in walked:
                continue
            path = _walk(pixel, step, pixels, node_of)
            walked.update({(pixel, step), (path[-1], path[-2])})
            edges.append(_Edge(path, node, node_of[path[-1]]))
    return edges


def _loop_edges(pixels: set[Pixel], covered: set[Pixel]) -> list[_Edge]:
    """Skeleton components made only of path pixels: each is one closed edge."""
    edges = []
    for pixel in sorted(pixels - covered):
        if pixel in covered:
            continue
        loop = _walk(pixel, _neighbors(pixel, pixels)[0], pixels, {pixel})[:-1]
        covered.update(loop)
        edges.append(_Edge(loop, None, None))
    return edges


def _is_junction_wrinkle(edge: _Edge, resolution: float) -> bool:
    """A run leaving a junction and coming straight back into it: part of the junction, not a branch."""
    return not edge.closed and edge.start == edge.end and _pixel_length(edge, resolution) < MIN_BRANCH_LENGTH


def _build_graph(pixels: set[Pixel], resolution: float) -> list[_Edge]:
    node_of = _find_nodes(pixels)
    edges = _node_edges(pixels, node_of)
    covered = set(node_of) | {p for edge in edges for p in edge.pixels}
    edges += _loop_edges(pixels, covered)
    return [edge for edge in edges if not _is_junction_wrinkle(edge, resolution)]


# Step 4: pruning.

def _pixel_length(edge: _Edge, resolution: float) -> float:
    return len(edge.pixels) * resolution


def _degrees(edges: list[_Edge]) -> dict[int, int]:
    degree: dict[int, int] = {}
    for edge in edges:
        if not edge.closed:
            for node in (edge.start, edge.end):
                degree[node] = degree.get(node, 0) + 1
    return degree


@dataclass(frozen=True)
class _Spur:
    junction: int  # node id
    reach: float  # mm


def _spur_ends(edge: _Edge, degree: dict[int, int]) -> tuple[Pixel, Pixel, int] | None:
    """(free end pixel, junction pixel, junction node) of an edge with one free end and one junction end."""
    if edge.closed:
        return None
    if degree[edge.start] == FREE_END_DEGREE and degree[edge.end] >= MIN_JUNCTION_DEGREE:
        return edge.pixels[0], edge.pixels[-1], edge.end
    if degree[edge.end] == FREE_END_DEGREE and degree[edge.start] >= MIN_JUNCTION_DEGREE:
        return edge.pixels[-1], edge.pixels[0], edge.start
    return None


def _as_spur(edge: _Edge, degree: dict[int, int], cells: np.ndarray, resolution: float) -> _Spur | None:
    """The edge as a spur when its reach is at most NETWORK_SPUR_RADII inscribed radii at its junction.

    The reach adds the inscribed radius at the free end to the pixel length. Thinning stops a real
    branch about half its width short of the silhouette's edge but runs a corner spur almost into
    the corner, so without it a 50 mm arm off a wide junction would be judged a spur."""
    ends = _spur_ends(edge, degree)
    if ends is None:
        return None
    free_pixel, junction_pixel, junction = ends
    free_radius, junction_radius = inscribed_radii([free_pixel, junction_pixel], cells, resolution)
    reach = _pixel_length(edge, resolution) + free_radius
    return _Spur(junction, reach) if reach <= NETWORK_SPUR_RADII * junction_radius else None


def _spared_spurs(spurs: dict[int, _Spur], degree: dict[int, int]) -> set[int]:
    """Edge indices kept although they are spurs: where every edge at a junction is a spur, the
    longest ones stay, so pruning never empties a node in one pass (a cross-shaped blob keeps a branch)."""
    by_junction: dict[int, list[int]] = {}
    for index, spur in spurs.items():
        by_junction.setdefault(spur.junction, []).append(index)
    spared: set[int] = set()
    for junction, indices in by_junction.items():
        if len(indices) == degree[junction]:
            longest = sorted(indices, key=lambda i: spurs[i].reach, reverse=True)
            spared.update(longest[:KEPT_AT_A_SPUR_ONLY_JUNCTION])
    return spared


def _drop_spurs(edges: list[_Edge], cells: np.ndarray, resolution: float) -> list[_Edge]:
    """Drop every spur at once; edges that only become spurs after this are judged next time."""
    degree = _degrees(edges)
    spurs = {i: spur for i, edge in enumerate(edges)
             if (spur := _as_spur(edge, degree, cells, resolution)) is not None}
    dropped = spurs.keys() - _spared_spurs(spurs, degree)
    return [edge for i, edge in enumerate(edges) if i not in dropped]


def _ending_at(edge: _Edge, node: int) -> _Edge:
    return edge if edge.end == node else _Edge(edge.pixels[::-1], edge.end, edge.start)


def _join_at(edges: list[_Edge], node: int) -> list[_Edge]:
    """Join the two edge ends at a node of degree 2; a loop through that node becomes closed."""
    touching = [e for e in edges if not e.closed and node in (e.start, e.end)]
    rest = [e for e in edges if all(e is not t for t in touching)]
    if len(touching) == 1:  # both ends of one edge meet here
        joined = _Edge(_without_repeated_end(touching[0].pixels), None, None)
    else:
        first = _ending_at(touching[0], node)
        second = _ending_at(touching[1], node)
        joined = _Edge(_concatenated(first.pixels, second.pixels[::-1]), first.start, second.start)
    return rest + [joined]


def _concatenated(first: list[Pixel], second: list[Pixel]) -> list[Pixel]:
    """Two runs end to end, the node pixel they share kept once."""
    return first + (second[1:] if second[0] == first[-1] else second)


def _without_repeated_end(pixels: list[Pixel]) -> list[Pixel]:
    """The run without its last pixel when that repeats its first, as at a shared node pixel."""
    return pixels[:-1] if len(pixels) > 1 and pixels[-1] == pixels[0] else pixels


def _join_pass_throughs(edges: list[_Edge]) -> list[_Edge]:
    while True:
        node = next((n for n, d in _degrees(edges).items() if d == PATH_DEGREE), None)
        if node is None:
            return edges
        edges = _join_at(edges, node)


def _prune(edges: list[_Edge], cells: np.ndarray, resolution: float) -> list[_Edge]:
    """Drop spurs and join pass-through nodes until neither changes the graph."""
    while True:
        count = len(edges)
        edges = _drop_spurs(edges, cells, resolution)
        dropped = len(edges) != count
        count = len(edges)
        edges = _join_pass_throughs(edges)
        if not dropped and len(edges) == count:
            return edges


# Step 5: spines.

def _pixel_centers(pixels: list[Pixel], mask: Mask) -> np.ndarray:
    return np.array([(c + 0.5, r + 0.5) for r, c in pixels]) * mask.resolution + mask.origin


def _closed_points(edge: _Edge, mask: Mask) -> np.ndarray:
    # A closed run stores each pixel once, so its first pixel is appended to close the loop.
    centers = _pixel_centers(edge.pixels + edge.pixels[:1], mask)
    return resample(smooth(resample(centers)))


def _trim_free_ends(pixels: list[Pixel], free_start: bool, free_end: bool, mask: Mask) -> list[Pixel]:
    """Cut the corner spur off each free end, as the single spine does; junction ends stay whole.

    A body whose end is cut at a slant has no fork there for pruning to drop: its skeleton simply
    runs on into the sharp corner."""
    if not (free_start or free_end):
        return pixels
    radii = inscribed_radii(pixels, mask.cells, mask.resolution)
    head = spur_pixels(radii, mask.resolution) if free_start else 0
    tail = spur_pixels(radii[::-1], mask.resolution) if free_end else 0
    if head + tail >= len(pixels) - 1:
        return pixels
    return pixels[head:len(pixels) - tail]


def _open_points(edge: _Edge, ends: BranchEnds, mask: Mask) -> np.ndarray:
    centers = _pixel_centers(_trim_free_ends(edge.pixels, ends.start is None, ends.end is None, mask), mask)
    return resample(extend_to_edge(smooth(resample(centers)), mask, start=ends.start is None, end=ends.end is None))


def _runs_from_larger_end(points: np.ndarray) -> bool:
    return tuple(points[-1]) < tuple(points[0])


def _from_smaller_end(points: np.ndarray) -> np.ndarray:
    """The points starting at the end with the smaller x, then smaller y, as `find_spine` does."""
    return points[::-1].copy() if _runs_from_larger_end(points) else points


def _ends_of(edge: _Edge, degree: dict[int, int]) -> BranchEnds:
    """The edge's ends in its pixel order: a node id where branches meet, None where it ends free."""
    if edge.closed:
        return BranchEnds(None, None)
    return BranchEnds(*(None if degree[node] == FREE_END_DEGREE else node for node in (edge.start, edge.end)))


def _spine_through(points: np.ndarray, mask: Mask) -> Spine | None:
    """A spine along the points, or None when it is shorter than MIN_BRANCH_LENGTH."""
    length = float(arc_lengths(points)[-1])
    if length < MIN_BRANCH_LENGTH:
        return None
    return Spine(points, chord_widths(points, mask), length)


def _branch(edge: _Edge, degree: dict[int, int], mask: Mask) -> tuple[Spine, BranchEnds] | None:
    """The edge as a spine with its ends following the spine's point order, or None when it is
    shorter than MIN_BRANCH_LENGTH."""
    if len(edge.pixels) < MIN_PATH_PIXELS:
        return None
    if edge.closed:
        spine = _spine_through(_closed_points(edge, mask), mask)
        return None if spine is None else (spine, BranchEnds(None, None))
    ends = _ends_of(edge, degree)
    points = _open_points(edge, ends, mask)
    spine = _spine_through(_from_smaller_end(points), mask)
    if spine is None:
        return None
    return spine, BranchEnds(ends.end, ends.start) if _runs_from_larger_end(points) else ends


def _junction_pixels(edges: list[_Edge], degree: dict[int, int]) -> dict[int, list[Pixel]]:
    """The pixels of each junction that the edges end on. A junction is every node that is not a
    free end, as in `_ends_of`."""
    pixels_of: dict[int, list[Pixel]] = {}
    for edge in edges:
        if edge.closed:
            continue
        for node, pixel in ((edge.start, edge.pixels[0]), (edge.end, edge.pixels[-1])):
            if degree[node] != FREE_END_DEGREE:
                pixels_of.setdefault(node, []).append(pixel)
    return pixels_of


def _junction_discs(edges: list[_Edge], degree: dict[int, int],
                    mask: Mask) -> tuple[dict[int, float], dict[int, tuple[float, float]]]:
    """Per junction, the radius and the center of the largest inscribed disc among its pixels."""
    radii: dict[int, float] = {}
    centers: dict[int, tuple[float, float]] = {}
    for node, pixels in _junction_pixels(edges, degree).items():
        reach = inscribed_radii(pixels, mask.cells, mask.resolution)
        widest = int(np.argmax(reach))
        x, y = _pixel_centers([pixels[widest]], mask)[0]
        radii[node], centers[node] = float(reach[widest]), (float(x), float(y))
    return radii, centers


def _blob_branch(mask: Mask) -> Spine | None:
    """One straight branch through the silhouette's centroid along its long axis.

    A compact body (a square block, a disc) thins to a pixel or to nothing, which leaves no
    skeleton branch at all; this still gives the user a line to place joints on."""
    rows, cols = np.nonzero(mask.cells)
    if len(rows) < MIN_PATH_PIXELS:
        return None
    centers = np.column_stack([cols + 0.5, rows + 0.5]) * mask.resolution + mask.origin
    centroid = centers.mean(axis=0)
    if not mask.contains(centroid):
        return None
    _, axes = np.linalg.eigh(np.cov(centers.T))
    long_axis = axes[:, -1]  # eigh sorts by eigenvalue, so the last axis has the largest spread
    seed = np.array([centroid - long_axis * SPINE_SPACING, centroid + long_axis * SPINE_SPACING])
    return _spine_through(_from_smaller_end(resample(extend_to_edge(seed, mask))), mask)


def find_centerline(solid: Manifold, resolution: float = DEFAULT_RESOLUTION) -> Centerline | None:
    """Every branch of the solid's top-view skeleton; None with no silhouette or no branch.

    When no skeleton branch survives, a straight branch along the silhouette's long axis stands in."""
    mask = rasterize([np.asarray(p, dtype=np.float64) for p in solid.project().to_polygons()], resolution)
    if mask is None:
        return None
    edges = _prune(_build_graph(_skeleton_pixels(mask), resolution), mask.cells, resolution)
    degree = _degrees(edges)
    found = [(e.closed, branch) for e in edges if (branch := _branch(e, degree, mask)) is not None]
    stand_in = not found
    if stand_in:
        blob = _blob_branch(mask)
        found = [] if blob is None else [(False, (blob, BranchEnds(None, None)))]
    if not found:
        return None
    return Centerline([spine for _, (spine, _) in found], [ends for _, (_, ends) in found],
                      [closed for closed, _ in found], *_junction_discs(edges, degree, mask), stand_in=stand_in)


def _project(spine: Spine, point: np.ndarray) -> tuple[float, float]:
    """The gap from the point to the spine and the distance along the spine of its closest point."""
    starts, ends = spine.points[:-1], spine.points[1:]
    spans = ends - starts
    lengths_squared = np.maximum((spans ** 2).sum(axis=1), np.finfo(float).tiny)
    fractions = np.clip(((point - starts) * spans).sum(axis=1) / lengths_squared, 0.0, 1.0)
    gaps = np.linalg.norm(starts + fractions[:, None] * spans - point, axis=1)
    index = int(np.argmin(gaps))
    stations = stations_along(spine)
    distance = stations[index] + fractions[index] * (stations[index + 1] - stations[index])
    return float(gaps[index]), float(distance)


def distance_along(branch: Spine, x: float, y: float) -> float:
    """The distance along the branch of its closest point to (x, y)."""
    return _project(branch, np.array([x, y], dtype=np.float64))[1]


def nearest(centerline: Centerline, x: float, y: float) -> tuple[int, float]:
    """The index of the branch closest to (x, y) and the distance along it of its closest point.

    Ties go to the lower branch index."""
    point = np.array([x, y], dtype=np.float64)
    best_index, best_gap, best_distance = 0, np.inf, 0.0
    for index, branch in enumerate(centerline.branches):
        gap, distance = _project(branch, point)
        if gap < best_gap:
            best_index, best_gap, best_distance = index, gap, distance
    return best_index, best_distance
