# SPDX-License-Identifier: GPL-3.0-or-later
"""Triangle meshes and their conversion to and from manifold3d solids.

OrcaSlicer repairs small defects silently on load, so a mesh that reaches the plugin can
still carry duplicate vertices, degenerate or doubled triangles and small holes. `to_solid`
closes those before the boolean engine sees the mesh and reports what it cannot close.
This module does not import orca.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import manifold3d
import numpy as np

MAX_HOLE_EDGES = 64  # holes up to this many edges are filled; larger ones are real openings
WELD_TOLERANCE = 1e-6  # mm; vertices closer than this are the same vertex
CLOSED_EDGE_USES = 2  # a closed manifold uses every edge exactly twice
MIN_HOLE_EDGES = 3  # the smallest loop that can be filled with a triangle
FLAT_HEIGHT = 1e-5  # mm; a triangle whose corner is this close to the opposite edge is a flat sliver (float32 noise at 100 mm is about 8e-6)


class MeshError(ValueError):
    """The mesh is not a closed manifold, so solid operations are impossible."""

    def __init__(self, message: str, bad_edges: int):
        super().__init__(message)
        self.bad_edges = bad_edges


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # (N, 3) float64
    triangles: np.ndarray  # (M, 3) int64

    def __post_init__(self):
        object.__setattr__(self, "vertices", np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3))
        object.__setattr__(self, "triangles", np.asarray(self.triangles, dtype=np.int64).reshape(-1, 3))

    @cached_property
    def solid(self) -> manifold3d.Manifold:
        """See `to_solid`. Kept, since planning, checking the plan and Create each ask for it."""
        return _repaired_solid(self)


def _half_edges(triangles: np.ndarray) -> np.ndarray:
    """Directed edges (K, 2) of all triangles, in winding order."""
    return np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])


def _edge_keys(half_edges: np.ndarray) -> np.ndarray:
    """One number per edge, the same in both directions; numbers sort far faster than pairs."""
    start, end = half_edges.T
    return np.minimum(start, end) * (int(half_edges.max(initial=0)) + 1) + np.maximum(start, end)


def count_open_edges(mesh: Mesh) -> int:
    """Edges not shared by exactly two triangles: holes (one use) and non-manifold edges (3+)."""
    if len(mesh.triangles) == 0:
        return 0
    _, counts = np.unique(_edge_keys(_half_edges(mesh.triangles)), return_counts=True)
    return int(np.count_nonzero(counts != CLOSED_EDGE_USES))


def _weld(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Merge duplicate vertices and drop degenerate and doubled triangles."""
    grid = np.round(mesh.vertices / WELD_TOLERANCE).astype(np.int64)
    _, representative, new_index = np.unique(grid, axis=0, return_index=True, return_inverse=True)
    new_index = new_index.reshape(-1)
    vertices = mesh.vertices[representative]
    tris = new_index[mesh.triangles]
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    return vertices, _without_doubled(tris)


def _without_doubled(triangles: np.ndarray) -> np.ndarray:
    """Keep one of each set of triangles that share all three vertices, and none of a back-to-back
    pair (the same corners wound opposite ways). Such a pair is a sheet of zero thickness, which
    manifold3d can leave where a cut plane grazes a surface; it encloses nothing, and keeping one
    of its two faces would leave an open edge ring."""
    ordered = np.sort(triangles, axis=1)
    # Even permutations of the sorted corners wind one way, odd ones the other.
    winding = np.where(np.all(triangles == ordered, axis=1) | np.all(triangles[:, [1, 2, 0]] == ordered, axis=1)
                       | np.all(triangles[:, [2, 0, 1]] == ordered, axis=1), 1, -1)
    _, first, group = np.unique(ordered, axis=0, return_index=True, return_inverse=True)
    net = np.zeros(len(first), dtype=np.int64)
    np.add.at(net, group.reshape(-1), winding)
    # Of each group keep a triangle wound the way the net says, so a doubled face keeps its outward winding.
    kept = np.flatnonzero((net[group.reshape(-1)] != 0) & (winding == np.sign(net[group.reshape(-1)])))
    _, one_per_group = np.unique(group.reshape(-1)[kept], return_index=True)
    return triangles[np.sort(kept[one_per_group])]


def _without_flat(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Drop slivers whose three corners lie on one line. manifold3d leaves a few where an oblique cut
    grazes an edge (a row of collinear vertices joined by zero-area triangles); they enclose nothing
    and each one's edges are used more than twice. Dropped only when that does not open more edges."""
    a, b, c = (vertices[triangles[:, corner]] for corner in range(3))
    twice_area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], axis=0)
    flat = twice_area < FLAT_HEIGHT * np.maximum(longest, WELD_TOLERANCE)
    if not flat.any():
        return triangles
    stripped = triangles[~flat]
    before = count_open_edges(Mesh(vertices, triangles))
    return stripped if count_open_edges(Mesh(vertices, stripped)) <= before else triangles


def _hole_loops(triangles: np.ndarray) -> list[list[int]]:
    """Vertex loops of the open boundary, walked against the existing edges."""
    half = _half_edges(triangles)
    _, inverse, counts = np.unique(_edge_keys(half), return_inverse=True, return_counts=True)
    open_half = half[counts[inverse.reshape(-1)] == 1]
    successors: dict[int, list[int]] = {}
    for a, b in open_half:
        successors.setdefault(int(b), []).append(int(a))
    loops = []
    while successors:
        start = next(iter(successors))
        loop, vertex = [start], start
        while True:
            options = successors.get(vertex)
            if not options:
                break
            following = options.pop()
            if not options:
                del successors[vertex]
            if following == start:
                break
            loop.append(following)
            vertex = following
        loops.append(loop)
    return loops


def repair(mesh: Mesh) -> tuple[Mesh, int]:
    """Weld duplicate vertices, drop degenerate and doubled triangles and fan-fill small
    holes. Returns the mesh and the number of holes filled."""
    vertices, triangles = _weld(mesh)
    triangles = _without_flat(vertices, triangles)
    added, holes = [], 0
    for loop in _hole_loops(triangles):
        if MIN_HOLE_EDGES <= len(loop) <= MAX_HOLE_EDGES:
            added += [[loop[0], loop[i], loop[i + 1]] for i in range(1, len(loop) - 1)]
            holes += 1
    if added:
        triangles = np.vstack([triangles, np.array(added, dtype=np.int64)])
    return Mesh(vertices, triangles), holes


def cleaned(mesh: Mesh) -> Mesh:
    """The mesh with duplicate vertices welded and doubled or back-to-back triangles and flat slivers
    dropped, the cleanup `repair` starts with but without filling holes. Used on the links written
    to the plate, so the sheets and slivers a turned cut can leave never reach OrcaSlicer."""
    vertices, triangles = _weld(mesh)
    return Mesh(vertices, _without_flat(vertices, triangles))


def _manifold(mesh: Mesh) -> manifold3d.Manifold:
    return manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=mesh.vertices.astype(np.float32),
        tri_verts=mesh.triangles.astype(np.uint32)))


def to_solid(mesh: Mesh) -> manifold3d.Manifold:
    """The mesh as a manifold3d solid, repaired first. Raises MeshError if it stays open."""
    return mesh.solid


def _repaired_solid(mesh: Mesh) -> manifold3d.Manifold:
    fixed, _ = repair(mesh)
    bad_edges = count_open_edges(fixed)
    solid = _manifold(fixed) if bad_edges == 0 and len(fixed.triangles) else None
    if solid is None or solid.status() != manifold3d.Error.NoError or solid.is_empty():
        status = "empty" if solid is None else str(solid.status())
        raise MeshError(f"mesh is not a closed manifold ({bad_edges} bad edges, {status})",
                        bad_edges=bad_edges)
    return solid


def to_mesh(solid: manifold3d.Manifold) -> Mesh:
    """A manifold3d solid as a Mesh."""
    raw = solid.to_mesh()
    return Mesh(np.asarray(raw.vert_properties)[:, :3], np.asarray(raw.tri_verts))
