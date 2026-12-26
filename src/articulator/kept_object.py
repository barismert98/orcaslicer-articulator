# SPDX-License-Identifier: GPL-3.0-or-later
"""What has been found out about an object on the plate, kept between the page's requests.

A request to the flexible parts editor changes one thing and asks again, so nearly all of the work is the same as
last time. Nothing here is locked: PartsDesk lets one request in at a time. This module does not import orca.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np
from manifold3d import Manifold

from .mesh import Mesh, MeshError, to_solid
from .part_rooms import promised_rooms
from .parts import Part, drawn_part, parts_of
from .plan import Message, Settings
from .recently_used import RecentlyUsed
from .scaling import scaled_mesh, scaled_part, scaling_center
from .strategies.common import lying_solid
from .strategies.part_fixes import UNSCALED
from .strategies.part_placing import SpotMemory

KEPT_OBJECTS = 2  # going back to the object before is common, further back is not
KEPT_SCALES = 2  # besides the object's own size
KEPT_DRAWN_PATHS = 64
KEPT_SCALED_PARTS = 128
KEPT_ROOMS = 256


def _path_key(part: Part) -> bytes:
    return part.path.points.tobytes()


class Body:
    """The object at one scale, with everything that holds for that size only."""

    def __init__(self, original: Mesh, scale: float):
        self.scale = scale
        self.center = scaling_center(original)  # what stays where it is, in world mm
        self.mesh = original if scale == UNSCALED else scaled_mesh(original, scale / UNSCALED, self.center)
        self.memory = SpotMemory()
        self._parts: RecentlyUsed[Part] = RecentlyUsed(KEPT_SCALED_PARTS)
        self._rooms: RecentlyUsed[list[float]] = RecentlyUsed(KEPT_ROOMS)

    @cached_property
    def solid_or_stop(self) -> Manifold | Message:
        return lying_solid(self.mesh)

    @cached_property
    def size(self) -> tuple[float, ...]:
        """mm along X, Y and Z."""
        return tuple(map(float, np.ptp(self.mesh.vertices, axis=0)))

    @cached_property
    def outline(self) -> list[np.ndarray]:
        """The silhouette seen from above; empty for an open mesh."""
        try:
            return to_solid(self.mesh).project().to_polygons()
        except MeshError:
            return []

    def part(self, original: Part) -> Part:
        """The original object's part on this body."""
        if self.scale == UNSCALED:
            return original
        key = _path_key(original)
        return self._parts.get(key) or self._parts.keep(
            key, scaled_part(self.solid_or_stop, original, self.scale / UNSCALED, self.center))

    def rooms(self, part: Part, settings: Settings) -> list[float]:
        """`promised_rooms` of a part of this body."""
        key = (_path_key(part), settings)
        return self._rooms.get(key) or self._rooms.keep(key, promised_rooms(self.solid_or_stop, part, settings))


class KeptObject:
    def __init__(self, fingerprint: str, mesh: Mesh):
        self.fingerprint = fingerprint
        self.own_size = Body(mesh, UNSCALED)
        self._larger: RecentlyUsed[Body] = RecentlyUsed(KEPT_SCALES)
        self._drawn: RecentlyUsed[Part | str] = RecentlyUsed(KEPT_DRAWN_PATHS)

    @cached_property
    def parts(self) -> list[Part]:
        """The object's own parts; their place in the list is their number on the page."""
        solid = self.own_size.solid_or_stop
        return parts_of(solid) if isinstance(solid, Manifold) else []

    def drawn(self, points: tuple[tuple[float, float], ...]) -> Part | str:
        """The part along a path drawn on the object, or why there is none."""
        solid = self.own_size.solid_or_stop
        if not isinstance(solid, Manifold):
            return solid.text
        return self._drawn.get(points) or self._drawn.keep(points, drawn_part(solid, points))

    def body(self, scale: float) -> Body:
        if scale == UNSCALED:
            return self.own_size
        return self._larger.get(scale) or self._larger.keep(scale, self.tried_body(scale))

    def tried_body(self, scale: float) -> Body:
        """A body that is not kept: looking for a scale to offer tries a dozen."""
        return Body(self.own_size.mesh, scale)


class KeptObjects:
    """One entry per object on the plate, for the shape it has now."""

    def __init__(self) -> None:
        self._objects: RecentlyUsed[KeptObject] = RecentlyUsed(KEPT_OBJECTS)

    def get(self, object_id: int, fingerprint: str, mesh: Mesh) -> KeptObject:
        kept = self._objects.get(object_id)
        if kept is None or kept.fingerprint != fingerprint:
            kept = self._objects.keep(object_id, KeptObject(fingerprint, mesh))
        return kept
