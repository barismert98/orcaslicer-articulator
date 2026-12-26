# SPDX-License-Identifier: GPL-3.0-or-later
"""The mesh the page draws: world-mm positions and triangle indices, small enough to send as JSON.

A closed mesh over the limit is simplified at a growing tolerance. A mesh that cannot be made a
solid (open) is sent as it is when it is under the limit; over the limit nothing is sent, the
reason is returned, and the page falls back to the top view. Dropping triangles to fit is never done: it would show holes.
This module does not import orca.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .mesh import Mesh, MeshError, to_mesh, to_solid

MAX_DISPLAY_TRIANGLES = 60000
FIRST_TOLERANCE = 0.01  # mm
MAX_TOLERANCE = 0.4  # mm; keeps the drawn shape within 0.5 mm of the real one
TOLERANCE_GROWTH = 2.0
POSITION_DECIMALS = 2  # 0.01 mm
FINGERPRINT_BYTES = 16  # of the digest in a fingerprint text
FINGERPRINT_SAMPLES = 8  # vertices, evenly spread through the list, that join the bounding box

REASON_OPEN = "open"  # the mesh is not a closed solid and is over the limit
REASON_TOO_LARGE = "too_large"  # a closed mesh that stays over the limit even simplified

NO_MESH: tuple[list[float], list[int]] = ([], [])


def _simplified(mesh: Mesh, max_triangles: int) -> tuple[Mesh | None, str]:
    """The mesh simplified under the limit, or None with the reason it cannot be."""
    try:
        solid = to_solid(mesh)
    except MeshError:
        return None, REASON_OPEN
    tolerance = FIRST_TOLERANCE
    while tolerance <= MAX_TOLERANCE:
        candidate = to_mesh(solid.simplify(tolerance))
        if len(candidate.triangles) <= max_triangles:
            return candidate, ""
        tolerance *= TOLERANCE_GROWTH
    return None, REASON_TOO_LARGE


def _flat(mesh: Mesh) -> tuple[list[float], list[int]]:
    positions = np.round(mesh.vertices, POSITION_DECIMALS).reshape(-1).tolist()
    return positions, mesh.triangles.reshape(-1).tolist()


def display_mesh_or_reason(mesh: Mesh, max_triangles: int | None = None
                           ) -> tuple[list[float], list[int], str | None]:
    """Flat positions (x, y, z in mm), flat indices to draw, and None; or two empty lists and why
    nothing can be sent (`REASON_OPEN` or `REASON_TOO_LARGE`)."""
    limit = MAX_DISPLAY_TRIANGLES if max_triangles is None else max_triangles
    if len(mesh.triangles) <= limit:
        return (*_flat(mesh), None)
    simplified, reason = _simplified(mesh, limit)
    return (*NO_MESH, reason) if simplified is None else (*_flat(simplified), None)


def display_mesh(mesh: Mesh, max_triangles: int | None = None) -> tuple[list[float], list[int]]:
    """Flat positions and flat indices to draw; both empty when nothing can be sent."""
    positions, indices, _ = display_mesh_or_reason(mesh, max_triangles)
    return positions, indices


def fingerprint(mesh: Mesh) -> tuple:
    """A cheap hashable stand-in for a world-mm mesh's shape and place: the triangle count, the
    rounded bounding box and a few sampled vertices. Moving, turning or scaling the object changes
    it; it is not a hash of every vertex, so a tiny edit away from the samples is not seen."""
    vertices = mesh.vertices
    if len(vertices) == 0:
        return (len(mesh.triangles),)
    box = np.concatenate([vertices.min(axis=0), vertices.max(axis=0)])
    picks = np.linspace(0, len(vertices) - 1, min(FINGERPRINT_SAMPLES, len(vertices))).astype(int)
    samples = vertices[picks].reshape(-1)
    return (len(mesh.triangles), tuple(np.round(box, POSITION_DECIMALS).tolist()),
            tuple(np.round(samples, POSITION_DECIMALS).tolist()))


def fingerprint_text(mesh: Mesh) -> str:
    """The same as a short text, with every vertex and triangle in it: what the user chose for one shape
    must never be used on another, however small the difference."""
    digest = hashlib.blake2b(repr(fingerprint(mesh)).encode(), digest_size=FINGERPRINT_BYTES)
    digest.update(np.ascontiguousarray(mesh.vertices).tobytes())
    digest.update(np.ascontiguousarray(mesh.triangles).tobytes())
    return digest.hexdigest()
