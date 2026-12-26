# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks a built result: separate links, the clearance kept, and the motion free.

This module does not import orca.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import Error, Manifold

from .plan import ARC_GAP, JointPlan, JointStation, local_to_world, rotation_about

GAP_TOLERANCE = 0.01  # mm below the nominal clearance allowed for faceting and float32 noise
GAP_SEARCH = 2.0  # mm; min_gap looks no farther than this
HINGE_PROBE_SIZE = 0.02  # mm; a speck marking the hinge axis
HINGE_SEARCH = 25.0  # mm; farther than any link beside a hinge
PROBE_MARGIN = 1.0  # mm beyond the arc gap that the touching probe reaches
TOUCH_VOLUME = 1e-6  # mm^3; overlap that counts as touching


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    problem: str = ""
    station: int | None = None


def hinge_probe(station: JointStation) -> Manifold:
    half = HINGE_PROBE_SIZE / 2
    return Manifold.cube((HINGE_PROBE_SIZE,) * 3).translate((station.x - half, station.y - half, station.z - half))


def neighbors_among(parts: list[Manifold], station: JointStation) -> tuple[Manifold, Manifold]:
    """The pin link and the head link of a station: the two parts nearest its hinge."""
    point = hinge_probe(station)
    ranked = sorted(parts, key=lambda part: part.min_gap(point, HINGE_SEARCH))
    if len(ranked) < 2:
        raise ValueError("fewer than two shells")
    return ranked[0], ranked[1]


def neighbors(result: Manifold, station: JointStation) -> tuple[Manifold, Manifold]:
    """`neighbors_among` for a result in one piece. Splitting a result of many interlocked parts is
    slow, so code that holds the parts calls `neighbors_among`."""
    return neighbors_among(result.decompose(), station)


def _fused_station(parts: list[Manifold], plan: JointPlan) -> int | None:
    """The first station whose surroundings touch only one part, if any."""
    for station in plan.stations:
        reach = station.width / 2 + ARC_GAP + PROBE_MARGIN
        probe = Manifold.cube((2 * reach, 2 * reach, station.z_high - station.z_low), center=True).translate(
            (station.x, station.y, station.z))
        touched = sum(1 for part in parts if (part ^ probe).volume() > TOUCH_VOLUME)
        if touched < 2:
            return station.index
    return None


def _first_invalid(parts: list[Manifold]) -> Manifold | None:
    return next((part for part in parts if part.status() != Error.NoError), None)


def verify_parts(parts: list[Manifold], plan: JointPlan, input_shells: int = 1,
                 gap_search: float = GAP_SEARCH) -> CheckResult:
    """Checks the links of a built plan, each given as its own part (`builder.build_parts`).

    `gap_search` is how far apart two links may be and still be measured. At the clearance itself the check is as
    strict and several times faster, but a wider gap is not told by its size."""
    invalid = _first_invalid(parts)
    if invalid is not None:
        return CheckResult(False, f"the result is not a valid solid ({invalid.status()})", None)
    expected = len(plan.stations) + input_shells
    if len(parts) != expected:
        return CheckResult(False, f"expected {expected} separate parts but found {len(parts)}",
                           _fused_station(parts, plan))
    for station in plan.stations:
        pin_link, head_link = parts if len(parts) == 2 else neighbors_among(parts, station)
        gap = pin_link.min_gap(head_link, gap_search)
        if gap < station.clearance - GAP_TOLERANCE:
            return CheckResult(False, f"gap {gap:.2f} mm is under the "
                                      f"{station.clearance:.2f} mm clearance", station.index)
    return CheckResult(True)


def verify(result: Manifold, plan: JointPlan, input_shells: int = 1) -> CheckResult:
    """`verify_parts` for a result in one piece; it splits the result once."""
    if result.status() != Error.NoError:
        return CheckResult(False, f"the result is not a valid solid ({result.status()})", None)
    return verify_parts(result.decompose(), plan, input_shells)


def motion_collision(result: Manifold, plan: JointPlan, station_index: int, degrees: float) -> float:
    """Volume in mm^3 where the links on either side of a station overlap once turned."""
    station = plan.stations[station_index]
    pin_link, head_link = neighbors(result, station)
    turned = pin_link.translate((-station.x, -station.y, 0.0)).rotate((0.0, 0.0, degrees)).translate(
        (station.x, station.y, 0.0))
    return (turned ^ head_link).volume()


def _turn_about(axis: tuple[float, float, float], degrees: float, point: np.ndarray) -> np.ndarray:
    """3x4 matrix turning by `degrees` about a world axis through `point`."""
    rotation = rotation_about(axis, degrees)
    return np.column_stack([rotation, point - rotation @ point])


def _first_and_second(result: Manifold, station: JointStation) -> tuple[Manifold, Manifold]:
    """The two links at a station, the one before it first.

    The second is picked by volume: it has more of itself on the far side of the plane through
    the station across its direction. A stub shorter than about 3 mm past the station could hold
    less volume there than the other link's loop and pocket walls, and be taken for the first."""
    one, other = neighbors(result, station)
    direction = (station.direction_x, station.direction_y, 0.0)
    offset = station.direction_x * station.x + station.direction_y * station.y

    def ahead(shell: Manifold) -> float:
        return shell.trim_by_plane(direction, offset).volume()

    return (one, other) if ahead(one) < ahead(other) else (other, one)


def rotation_collision(result: Manifold, plan: JointPlan, station_index: int,
                       axis: tuple[float, float, float], degrees: float) -> float:
    """Volume in mm^3 where the links at a station overlap once the second is turned by
    `degrees` about `axis` through the station point. The axis is in the joint's frame: X
    along the body toward the second link, Y across it, Z up."""
    station = plan.stations[station_index]
    first, second = _first_and_second(result, station)
    world_axis = local_to_world(station)[:, :3] @ np.asarray(axis, dtype=float)
    point = np.array([station.x, station.y, station.z])
    return (second.transform(_turn_about(tuple(world_axis), degrees, point)) ^ first).volume()
