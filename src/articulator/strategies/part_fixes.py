# SPDX-License-Identifier: GPL-3.0-or-later
"""What would give a part with a notice all its joints: another joint type, shorter stretches or a larger model.

Every offer has been planned and works. What the part's profile speaks against is never planned, an offer is
given up at its first joint without a place, and the plans share a memory of what they found.
This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from manifold3d import Manifold

from ..mesh import Mesh
from ..part_fit import RAISED, Stretch, fit_along, fitting_runs
from ..parts import MIN_USABLE_LENGTH, Part
from ..plan import JOINT_TYPES, Settings
from ..scaling import reckoned_part, scaled_mesh, scaled_part, scaled_solid, scaling_center
from .common import lying_solid
from .part_notices import LEFT_OUT, SHAPE
from .part_placing import Progress, SpotMemory, layout_of, profile_allows_all, takes_every_joint, takes_narrowest_joints
from .part_request import PartRequest
from .parts import FlexiblePartsPlan, PartsStrategy

UNSCALED = 100  # percent
MAX_SCALE = 300  # percent; a toy more than three times as large is another model
STRIDE_GROWTH = 2  # of the steps in which larger scales are tried
NARROWEST_TRIED = 8  # scales at which the part's narrowest joints are searched for
SCALES_PLANNED = 4  # scales at which everything is planned; the smallest that worked is offered
SHORTEN_ROUNDS = 4  # plans tried before shortening is given up
# The mesh at a whole percent of the original size, with the parts at these places in the list on it.
AtScale = Callable[[int, Sequence[int]], tuple[Mesh, list[PartRequest]]]


@dataclass(frozen=True)
class PartFixes:
    """Each one on its own leaves the part without a notice; nothing is offered that does not."""
    joint_types: tuple[str, ...] = ()  # types whose joints all find a place on the stretches as they are
    stretches: tuple[Stretch, ...] | None = None  # the stretches, shortened or split round what stays rigid
    scale: int | None = None  # whole percent of the original size at which the chosen type's joints all find a place


@dataclass(frozen=True)
class _Question:
    """The part to fix, with what stands around it."""
    mesh: Mesh
    solid: Manifold
    parts: list[PartRequest]
    settings: Settings
    place: int  # of the part in the list
    memory: SpotMemory
    today: FlexiblePartsPlan
    scale: float  # percent of the original size that the mesh has
    at_scale: AtScale
    progress: Progress | None

    @property
    def request(self) -> PartRequest:
        return self.parts[self.place]


def fixes_for(mesh: Mesh, parts: Sequence[PartRequest], settings: Settings, place: int,
              memory: SpotMemory | None = None, scale: float = UNSCALED, at_scale: AtScale | None = None,
              progress: Progress | None = None) -> PartFixes:
    """The offers for the part at `place` in the list, which is planned together with the others. The `memory`
    of the preview's strategy saves planning today's parts again.

    A mesh that has been scaled already comes with its `scale` and with `at_scale`, which gives the original one at
    another scale. Raises Cancelled when `progress` says to stop."""
    solid = lying_solid(mesh)
    if not isinstance(solid, Manifold):
        return PartFixes()
    memory = memory or SpotMemory()
    today = PartsStrategy(parts, memory, progress).make_plan(mesh, settings)
    question = _Question(mesh, solid, list(parts), settings, place, memory, today, scale,
                         at_scale or partial(_scaled_from, mesh, list(parts)), progress)
    notice = today.parts[place].notice
    if notice is None:
        return PartFixes()
    types = _types_that_fit(question)
    if notice.code == LEFT_OUT:  # shorter stretches would lose the moved joint's neighbor too
        return PartFixes(types)
    # Growing does not change a shape, so it is tried only where no other type works with the shape.
    growing_helps = notice.code != RAISED and not (notice.code == SHAPE and types)
    return PartFixes(types, _shortened(question), _smallest_scale(question) if growing_helps else None)


def _scaled_from(mesh: Mesh, parts: list[PartRequest], scale: int, places: Sequence[int]) -> tuple[Mesh, list[PartRequest]]:
    return scaled_requests(mesh, [parts[place] for place in places], scale)


def _has_all_joints(plan: FlexiblePartsPlan, place: int) -> bool:
    return bool(plan.parts) and plan.parts[place].notice is None and bool(plan.parts[place].joints)


def _helps(question: _Question, plan: FlexiblePartsPlan) -> bool:
    """Whether the part has all its joints and no other part pays for it."""
    today = question.today
    if not _has_all_joints(plan, question.place) or not set(plan.stops) <= set(today.stops):
        return False
    return all(after.notice is None or before.notice is not None for after, before in zip(plan.parts, today.parts))


def _planned_with(question: _Question, request: PartRequest) -> FlexiblePartsPlan:
    """The plan with this request in the part's place."""
    parts = [*question.parts[:question.place], request, *question.parts[question.place + 1:]]
    return PartsStrategy(parts, question.memory, question.progress).make_plan(question.mesh, question.settings)


def _types_that_fit(question: _Question) -> tuple[str, ...]:
    others = [replace(question.request, joint_type=name) for name in JOINT_TYPES if name != question.request.joint_type]
    return tuple(other.joint_type for other in others
                 if takes_every_joint(question.solid, other, question.settings, question.memory, question.progress)
                 and _helps(question, _planned_with(question, other)))


def _shortened(question: _Question) -> tuple[Stretch, ...] | None:
    """The stretches without what the body is too small for and, where a joint still finds no place, without
    that joint's piece either."""
    request = question.request
    fit = fit_along(question.solid, request.part, request.stretches, request.own_settings(question.settings))
    stretches = _long_enough(fitting_runs(fit, request.stretches))
    for _ in range(SHORTEN_ROUNDS):
        if not stretches:
            return None
        plan = _planned_with(question, replace(request, stretches=stretches))
        if _helps(question, plan):
            return stretches
        got = plan.parts[question.place]
        stretches = _long_enough(_without_pieces(stretches, got.dropped, got.spacing / 2))
    return None


def _long_enough(stretches: Sequence[Stretch]) -> tuple[Stretch, ...]:
    return tuple((start, end) for start, end in stretches if end - start >= MIN_USABLE_LENGTH)


def _without_pieces(stretches: Sequence[Stretch], middles: Sequence[float], reach: float) -> list[Stretch]:
    """The stretches without the piece `reach` mm to either side of each middle."""
    left = list(stretches)
    for middle in middles:
        low, high = middle - reach, middle + reach
        left = [piece for start, end in left for piece in ((start, min(end, low)), (max(start, high), end))
                if piece[0] < piece[1]]
    return left


def _smallest_scale(question: _Question) -> int | None:
    """Asked of the profile first, then of the narrowest joints, then of the whole plan, each from where the one
    before allows it."""
    scale: int | None = math.floor(question.scale) + 1
    for fits, tries in ((_fits_by_profile, MAX_SCALE), (_narrowest_fit, NARROWEST_TRIED), (_plan_helps, SCALES_PLANNED)):
        scale = _first_that_fits(partial(fits, question), scale - 1, tries)
        if scale is None:
            return None
    return scale


def _fits_by_profile(question: _Question, scale: int) -> bool:
    factor, center = scale / question.scale, scaling_center(question.mesh)
    request = _on_scaled_part(question.request, reckoned_part(question.request.part, factor, center))
    return profile_allows_all(layout_of(scaled_solid(question.solid, factor, center), 1, request, question.settings))


def _narrowest_fit(question: _Question, scale: int) -> bool:
    larger, (request,) = question.at_scale(scale, [question.place])
    return takes_narrowest_joints(larger.solid, request, question.settings, SpotMemory(), question.progress)


def _plan_helps(question: _Question, scale: int) -> bool:
    larger, requests = question.at_scale(scale, range(len(question.parts)))
    memory = SpotMemory()  # not the question's: it would keep every larger body
    return (takes_every_joint(larger.solid, requests[question.place], question.settings, memory, question.progress)
            and _helps(question, PartsStrategy(requests, memory, question.progress).make_plan(larger, question.settings)))


def _first_that_fits(fits: Callable[[int], bool], too_small: int, tries: int) -> int | None:
    """Steps up in growing strides, then halves the last stride, and takes the best it has when the tries are
    used up. Larger nearly always fits better, so with enough of them the percent below the answer does not fit."""
    large_enough, stride = None, 1
    for _ in range(tries):
        if large_enough is None:
            tried = min(too_small + stride, MAX_SCALE)
            stride *= STRIDE_GROWTH
        else:
            tried = (too_small + large_enough) // 2
        if tried == too_small:
            break
        if fits(tried):
            large_enough = tried
        else:
            too_small = tried
    return large_enough


def scaled_requests(mesh: Mesh, parts: Sequence[PartRequest], scale: int) -> tuple[Mesh, list[PartRequest]]:
    """The mesh at `scale` percent and the same parts on it: every handle, skipped and pinned joint keeps its
    place in proportion."""
    factor, center = scale / UNSCALED, scaling_center(mesh)
    larger = scaled_mesh(mesh, factor, center)
    solid = lying_solid(larger)
    if not isinstance(solid, Manifold):
        raise ValueError("a model that can be planned can also be planned larger")
    return larger, [_scaled_request(solid, request, factor, center) for request in parts]


def _scaled_request(solid: Manifold, request: PartRequest, factor: float, center: np.ndarray) -> PartRequest:
    return _on_scaled_part(request, scaled_part(solid, request.part, factor, center))


def _on_scaled_part(request: PartRequest, part: Part) -> PartRequest:
    grown = part.length / request.part.length
    return replace(request, part=part, stretches=tuple((start * grown, end * grown) for start, end in request.stretches),
                   skipped=tuple(distance * grown for distance in request.skipped),
                   pinned=tuple(distance * grown for distance in request.pinned))
