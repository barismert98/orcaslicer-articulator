# SPDX-License-Identifier: GPL-3.0-or-later
"""Support-free printing checks on a built solid.

This module does not import orca.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from manifold3d import Manifold

MAX_OVERHANG_DEGREES = 45.0  # a downward face flatter than this from horizontal needs support
PLATE_TOLERANCE = 0.05  # mm; triangles no higher than this above the plate lie on it
# Triangles narrower than this have no trustworthy normal: float32 vertices carry about 1e-5 mm
# of error, so at this altitude the normal can still swing by only about 0.03 degrees.
MIN_FACE_ALTITUDE = 0.02  # mm
# Near-flat slivers adding up to this much area are a real flat that was merely cut into slivers.
MIN_FLAT_AREA = 0.05  # mm^2
DOWNWARD_NORMAL_Z = -1e-6  # a normal below this points down rather than sideways


def overhang_faces(solid: Manifold, plate_z: float, max_degrees: float = MAX_OVERHANG_DEGREES,
                   skip: Callable[[np.ndarray], np.ndarray] | None = None) -> int:
    """How many downward-facing triangles above the plate are flatter than `max_degrees`.

    `skip` takes the corners of all triangles (n x 3 x 3) and returns a mask of those not to count,
    for a surface that is overhanging by the model's own shape, such as a round limb's lower flank.

    A sliver's normal is numeric noise, so slivers count only when the flat ones among them add
    up to real area: a true ledge must not hide by being triangulated badly."""
    raw = solid.to_mesh()
    vertices = np.asarray(raw.vert_properties, dtype=np.float64)[:, :3]
    corners = vertices[np.asarray(raw.tri_verts, dtype=np.int64)]
    edges = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 1],
                      corners[:, 0] - corners[:, 2]], axis=1)
    normals = np.cross(edges[:, 0], edges[:, 1])
    double_area = np.linalg.norm(normals, axis=1)
    longest_edge = np.linalg.norm(edges, axis=2).max(axis=1)
    altitude = double_area / np.maximum(longest_edge, np.finfo(float).tiny)
    has_area = double_area > 0.0
    normal_z = np.zeros(len(corners))
    normal_z[has_area] = normals[has_area, 2] / double_area[has_area]
    above_plate = corners[:, :, 2].max(axis=1) > plate_z + PLATE_TOLERANCE
    tilt = np.degrees(np.arccos(np.clip(-normal_z, 0.0, 1.0)))
    skipped = np.zeros(len(corners), dtype=bool) if skip is None else skip(corners)
    flat = ~skipped & has_area & above_plate & (normal_z < DOWNWARD_NORMAL_Z) & (tilt < max_degrees)
    real = altitude >= MIN_FACE_ALTITUDE
    count = int((flat & real).sum())
    slivers = flat & ~real
    if double_area[slivers].sum() / 2 >= MIN_FLAT_AREA:
        count += int(slivers.sum())
    return count
