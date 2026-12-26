# SPDX-License-Identifier: GPL-3.0-or-later
"""Joins planning, building and verification into the two steps the plugin offers.

This module does not import orca.
"""
from __future__ import annotations

from collections.abc import Callable

from .builder import build_parts
from .mesh import Mesh, cleaned, to_mesh, to_solid
from .plan import JointPlan, Settings, Strategy
from .strategies.chain import ChainStrategy
from .validate import validate
from .verify import verify_parts


class VerificationError(Exception):
    """The built result failed its checks, so nothing is sent to the plate."""

    def __init__(self, station: int | None, problem: str):
        super().__init__(problem)
        self.station = station
        self.problem = problem


def preview(mesh: Mesh, settings: Settings, strategy: Strategy | None = None) -> JointPlan:
    """The joint plan for a mesh from the strategy, the chain mode by default. A plan with stops
    cannot be created."""
    plan = (strategy or ChainStrategy()).make_plan(mesh, settings)
    if plan.stops:
        return plan
    return validate(plan, to_solid(mesh))


def create(mesh: Mesh, plan: JointPlan, progress: Callable[[int, int], bool] | None = None) -> list[Mesh]:
    """One mesh per link of the plan applied to the mesh. Raises Cancelled, BuildError or
    VerificationError."""
    solid = to_solid(mesh)
    links = build_parts(solid, plan, progress)
    check = verify_parts(links, plan, input_shells=len(solid.decompose()))
    if not check.ok:
        raise VerificationError(check.station, check.problem)
    return [cleaned(to_mesh(link)) for link in links]
