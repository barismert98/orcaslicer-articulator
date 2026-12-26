# SPDX-License-Identifier: GPL-3.0-or-later
"""The model made larger, with its parts: the body grows from the middle of its footprint and stays on the
plate, while the joints keep their own sizes. This module does not import orca.
"""
from __future__ import annotations

import math

import numpy as np
from manifold3d import Manifold

from .mesh import Mesh
from .parts import Part, Profile, profile_along
from .skeleton import arc_lengths, resample
from .spine import Spine


def scaling_center(mesh: Mesh) -> np.ndarray:
    """World x, y, z that stays where it is: the middle of the footprint, at the model's lowest point."""
    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    return np.array([*(low[:2] + high[:2]) / 2, low[2]])


def scaled_mesh(mesh: Mesh, factor: float, center: np.ndarray) -> Mesh:
    return Mesh(center + (mesh.vertices - center) * factor, mesh.triangles)


def scaled_solid(solid: Manifold, factor: float, center: np.ndarray) -> Manifold:
    return solid.translate(tuple(-center)).scale((factor, factor, factor)).translate(tuple(center))


def scaled_part(solid: Manifold, part: Part, factor: float, center: np.ndarray) -> Part:
    """The part on the `solid` already scaled, its body read anew there."""
    path = _scaled_path(part, factor, center)
    return _on_path(part, path, profile_along(solid, path))


def reckoned_part(part: Part, factor: float, center: np.ndarray) -> Part:
    """The scaled part with its body reckoned from the readings it has: nearly the same, for a thousandth of
    the work."""
    path = _scaled_path(part, factor, center)
    read_at = np.arange(len(part.widths)) * path.length / part.length
    spots = np.arange(math.floor(path.length) + 1)
    nearest = np.abs(read_at[None] - spots[:, None]).argmin(axis=1)
    return _on_path(part, path, Profile(np.interp(spots, read_at, part.widths * factor),
                                        np.interp(spots, read_at, part.heights * factor), part.on_plate[nearest]))


def _scaled_path(part: Part, factor: float, center: np.ndarray) -> Spine:
    raw = center[:2] + (part.path.points - center[:2]) * factor
    points = resample(raw)
    length = float(arc_lengths(points)[-1])
    widths = np.interp(arc_lengths(points) / length, arc_lengths(raw) / arc_lengths(raw)[-1], part.path.widths * factor)
    return Spine(points, widths, length)


def _on_path(part: Part, path: Spine, profile: Profile) -> Part:
    """Every distance along the part keeps its place in proportion to the path's new length."""
    grown = path.length / part.length
    return Part(path, path.length, part.low * grown, part.high * grown, profile.widths, profile.heights, profile.on_plate,
                part.flexible)
