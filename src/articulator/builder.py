# SPDX-License-Identifier: GPL-3.0-or-later
"""Applies a joint plan to a solid: every station cuts the body apart and seats a captured pin.

The links are kept as a list of parts while the stations are applied, and only the part a station
has just cut is split into its pieces. Splitting a whole result of interlocked parts gets several
times slower with every part (`Manifold.decompose`: 0.03 s at three crossed links, 9 s at six), so
nothing here splits more than one part.

This module does not import orca.
"""
from __future__ import annotations

from collections.abc import Callable

from manifold3d import Error, Manifold

from . import catalog
from .joint_shapes import shapes_of
from .plan import JointPlan, JointStation
from .verify import HINGE_SEARCH, hinge_probe

# A shell this small cannot print: one 0.4 x 0.2 mm line 0.4 mm long is about 0.03 mm^3. A
# cavity that leaves such an island of body inside it only adds a loose speck.
SPECK_VOLUME = 0.01  # mm^3


class Cancelled(Exception):
    """The progress callback asked to stop."""


class BuildError(Exception):
    """A station's geometry could not be built. The text leaves the joint out; `station` names it."""

    def __init__(self, message: str, station: int):
        super().__init__(message)
        self.station = station


def _checked(solid: Manifold, station: JointStation, step: str) -> Manifold:
    if solid.status() != Error.NoError:
        raise BuildError(f"{step} failed ({solid.status()})", station.index)
    return solid


def _part_holding_hinge(parts: list[Manifold], station: JointStation) -> int:
    """The position of the part nearest the station's hinge point."""
    if len(parts) == 1:
        return 0
    probe = hinge_probe(station)
    return min(range(len(parts)), key=lambda position: parts[position].min_gap(probe, HINGE_SEARCH))


def _pieces_after(part: Manifold, original: Manifold, station: JointStation) -> list[Manifold]:
    """The pieces the part falls into once the station's cut is made and its joint is seated."""
    hinge = catalog.joint_type(station.joint_type)
    shapes = shapes_of(station)
    opened = _checked(part - shapes.cutter - shapes.cavity, station, "cutting")
    # The pin and neck are clipped to the original so they keep the model's own surface.
    seated = _checked(opened + (hinge.pin_solid(station) ^ original), station, "seating the pin")
    return [piece for piece in seated.decompose() if piece.volume() >= SPECK_VOLUME]


def _apply_station(parts: list[Manifold], original: Manifold, station: JointStation) -> list[Manifold]:
    """The parts with the one holding the station's hinge replaced by its pieces. The cutter reaches
    past the body's width, so it is taken to that one part only and never touches a separate one."""
    position = _part_holding_hinge(parts, station)
    return parts[:position] + _pieces_after(parts[position], original, station) + parts[position + 1:]


def build_parts(solid: Manifold, plan: JointPlan, progress: Callable[[int, int], bool] | None = None) -> list[Manifold]:
    """The links of the solid with every station of the plan applied, each as its own part.
    `progress(done, total)` returning False raises Cancelled."""
    return parts_after(solid.decompose(), solid, plan, progress)


def parts_after(parts: list[Manifold], solid: Manifold, plan: JointPlan,
                progress: Callable[[int, int], bool] | None = None) -> list[Manifold]:
    """`build_parts` for a solid already split into its separate parts."""
    total = len(plan.stations)
    for done, station in enumerate(plan.stations, start=1):
        try:
            parts = _apply_station(parts, solid, station)
        except BuildError:
            raise
        except Exception as error:
            raise BuildError(str(error), station.index) from error
        if progress is not None and not progress(done, total):
            raise Cancelled()
    return parts


def build(solid: Manifold, plan: JointPlan, progress: Callable[[int, int], bool] | None = None) -> Manifold:
    """The solid with every station of the plan applied, as one object. Code that needs the links
    takes them from `build_parts`: splitting this result again is slow."""
    return Manifold.compose(build_parts(solid, plan, progress))
