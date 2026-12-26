# SPDX-License-Identifier: GPL-3.0-or-later
"""Parts mode: joints spread over the stretches the user made flexible.

Each joint is searched for along its own part's path, never on the nearest centerline, and never leaves its
stretch. A spot that takes no joint stays empty and the part's notice says why. This module does not import orca.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from manifold3d import Manifold

from ..joint_spread import Spot
from ..mesh import Mesh
from ..plan import HINGE_TYPE, MAX_PART_JOINTS, JointPlan, JointStation, Message, Settings
from .common import lying_solid
from .part_notices import (Dropped, PartNotice, motion_warning, no_flexible_part_stop, notice_about, part_all_skipped_stop,
                           part_without_joint_stop, too_many_joints_stop)
from .part_placing import Answers, Layout, PlacedJoint, Progress, SpotMemory, layout_of, place_joints
from .part_request import PartRequest


@dataclass(frozen=True)
class PartJoint:
    station: int  # its place in the plan's stations
    distance: float  # mm along the part's path
    pinned: bool


@dataclass(frozen=True)
class PartPlan:
    """What one flexible part got."""
    number: int  # the part's number on the page
    joints: tuple[PartJoint, ...]  # in path order
    spacing: float  # mm of flexible stretch per joint, counting the ones left out
    skipped: tuple[float, ...]  # mm along the path, where the user left a joint out
    dropped: tuple[float, ...]  # mm along the path, where a joint was wanted and none has a place
    notice: PartNotice | None


@dataclass
class FlexiblePartsPlan(JointPlan):
    """A joint plan that also says what each flexible part got, in the order the parts were given."""
    parts: list[PartPlan] = field(default_factory=list)


class PartsStrategy:
    """Plans the flexible parts. Where two want the same place the one earlier in the list gets it, after the
    joints the user pinned; a page that lets drawn parts win lists them first and passes their numbers.

    A `memory` passed to several strategies saves the searches their plans share. `progress` is told before every
    joint how many are done; planning raises Cancelled when it returns False."""

    def __init__(self, parts: Sequence[PartRequest], memory: SpotMemory | None = None, progress: Progress | None = None):
        self.parts = list(parts)
        self.memory = memory or SpotMemory()
        self.progress = progress

    def make_plan(self, mesh: Mesh, settings: Settings) -> FlexiblePartsPlan:
        solid = lying_solid(mesh)
        if isinstance(solid, Message):
            return _stopped(solid)
        if not self.parts:
            return _stopped(no_flexible_part_stop())
        layouts = [layout_of(solid, place, request, settings) for place, request in enumerate(self.parts, start=1)]
        answers = _place_all(solid, layouts, self.memory, self.progress)
        if _joint_count(answers) > MAX_PART_JOINTS:
            return _assembled(layouts, answers, [too_many_joints_stop()])
        return _assembled(layouts, answers, _part_stops(layouts, answers))


def _stopped(stop: Message) -> FlexiblePartsPlan:
    return FlexiblePartsPlan([], [], [], [stop], [])


def _joint_count(answers: Answers) -> int:
    return sum(answer.joint is not None for answer in answers.values())


def _place_all(solid: Manifold, layouts: list[Layout], memory: SpotMemory, progress: Progress | None) -> Answers:
    """It stops one joint past MAX_PART_JOINTS, which is enough to refuse the plan: planning hundreds of joints
    would only keep the user waiting for the same answer. The spots not asked by then have no answer."""
    answers: Answers = {}
    for place, answer in place_joints(solid, layouts, memory, progress):
        answers[place] = answer
        if _joint_count(answers) > MAX_PART_JOINTS:
            break
    return answers


def _part_stops(layouts: list[Layout], answers: Answers) -> list[Message]:
    stops = []
    for part, layout in enumerate(layouts):
        if not layout.wanted:
            stops.append(part_all_skipped_stop(layout.number))
        elif not any(answers[part, spot].joint for spot in layout.wanted):
            stops.append(part_without_joint_stop(layout.number))
    return stops


def _assembled(layouts: list[Layout], answers: Answers, stops: list[Message]) -> FlexiblePartsPlan:
    """The plan with its stations part by part, each in path order."""
    plan = FlexiblePartsPlan([], [], [], stops, [])
    for part, layout in enumerate(layouts):
        asked = [(spot, answers[part, spot]) for spot in layout.wanted if (part, spot) in answers]
        joints = [(spot, answer.joint) for spot, answer in asked if answer.joint is not None]
        dropped = [Dropped(spot, answer.beside_joint) for spot, answer in asked if answer.joint is None]
        first = len(plan.stations)
        plan.stations += [replace(joint.station, index=first + place) for place, (_, joint) in enumerate(joints)]
        plan.warnings += _warnings(layout, plan.stations[first:])
        plan.parts.append(_part_plan(layout, first, joints, dropped))
    return plan


def _part_plan(layout: Layout, first: int, joints: list[tuple[Spot, PlacedJoint]], dropped: list[Dropped]) -> PartPlan:
    return PartPlan(
        number=layout.number,
        joints=tuple(PartJoint(first + place, joint.distance, spot.pinned) for place, (spot, joint) in enumerate(joints)),
        spacing=sum(spot.length for spot in layout.spots) / len(layout.spots),
        skipped=tuple(spot.distance for spot in layout.spots if spot.skipped),
        dropped=tuple(missing.spot.distance for missing in dropped),
        notice=notice_about(layout.number, layout.request, layout.settings, layout.fit, dropped,
                            [joint.distance for _, joint in joints]))


def _warnings(layout: Layout, stations: list[JointStation]) -> list[Message]:
    """The manual mode's motion warning, once per part instead of once per joint."""
    least = min((station.motion for station in stations if station.joint_type == HINGE_TYPE),
                default=layout.settings.motion)
    return [motion_warning(layout.number, least)] if least < layout.settings.motion else []
