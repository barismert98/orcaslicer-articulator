# SPDX-License-Identifier: GPL-3.0-or-later
"""Answers the page's requests about flexible parts; docs/parts-messages.md is the contract.

A request is read on the UI thread and worked on by a thread of its own, so several may be under way. Only one at a
time is worked on, since they share what is kept about the object, and one that a newer request has made
irrelevant is given up at its next joint and gets no answer. This module does not import orca.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
from manifold3d import Manifold

from .bed import ROUND_EDGE, SIZE_TOLERANCE, Bed
from .builder import Cancelled
from .display_mesh import fingerprint_text
from .drawn_path import END_MARGIN, MIN_PATH_LENGTH
from .kept_object import Body, KeptObject, KeptObjects
from .mesh import Mesh
from .page_messages import error_message, failure, notices_about, plain, plan_message
from .page_values import InvalidRequest, is_integer
from .part_fields import (MAX_DRAWN_LENGTH, MAX_DRAWN_POINTS, MAX_MARKS, MAX_PART_NUMBER, MAX_PARTS, AskedPart,
                          read_part_number, read_parts, read_points, read_scale)
from .part_list import PlacedPart, check_drawn_number, growth_of, original_parts, placed_parts
from .parts import MIN_USABLE_LENGTH, Part
from .pipeline import preview
from .plan import (AXLE_ANGLES, DEFAULT_MOTION, HORIZONTAL_HINGE_TYPE, JOINT_TYPES, MAX_CLEARANCE, MAX_MOTION, MAX_PART_JOINTS,
                   MIN_CLEARANCE, MIN_MOTION, Message, Settings)
from .section_joints import smallest_body
from .strategies.part_fixes import MAX_SCALE, UNSCALED, fixes_for
from .strategies.part_placing import SPACING_SLACK
from .strategies.part_request import SPACING_STEPS, PartRequest
from .strategies.parts import FlexiblePartsPlan, PartPlan, PartsStrategy

PARTS, PREVIEW, CREATE, DRAW, FIXES = "parts", "preview", "create", "draw", "fixes"
WITH_PART_LIST = (PREVIEW, CREATE, FIXES)
# Which requests under way a new one makes irrelevant. A drawn path is always answered: it stands for itself.
OUTDATED_BY = {PARTS: (PARTS, PREVIEW, FIXES), PREVIEW: (PREVIEW, FIXES), CREATE: (PREVIEW, FIXES), DRAW: (), FIXES: (FIXES,)}
PROGRESS_INTERVAL = 0.25  # seconds between two messages about how far a plan is
POSITION_DECIMALS = 2  # 0.01 mm, for what is only drawn or compared; distances are sent as they are
SPACING_NAMES = ("tight", "normal", "loose")

CHANGED_CODE = "object_changed"
OFF_THE_BED = "off_the_bed"
CHANGED = "The object on the plate has changed. Its parts must be read again."
NO_FINGERPRINT = "The request does not say which shape it is about."
NOT_IN_LIST = "Fixes can be asked only for a part that is in the list."

Post = Callable[[dict], None]
log = logging.getLogger("articulator")


class ObjectChanged(InvalidRequest):
    """The request is about a shape the object does not have any more."""


@dataclass(frozen=True)
class Context:
    """What the plugin adds to a message before it is read."""
    core: SimpleNamespace
    source: Any  # a source.SourceModel; naming it here would need orca
    settings: Settings  # for what a part does not choose itself
    clearances: Mapping[str, float]  # mm per joint type; empty when the page sent one clearance for all
    bed: Bed | None


@dataclass(frozen=True)
class Question:
    kind: str
    turn: int
    context: Context
    names: dict  # what every answer repeats: the object, its fingerprint and the request's seq
    scale: float
    asked: list[AskedPart]
    data: dict  # the message itself, for the fields only one kind has

    @property
    def settings(self) -> Settings:
        return self.context.settings


class PartsDesk:
    def __init__(self) -> None:
        self._working = threading.Lock()
        self._objects = KeptObjects()
        self._turns = dict.fromkeys(OUTDATED_BY, 0)  # the turn of the newest request each kind still answers
        self._turn = 0
        self._answers = {PARTS: self._parts, PREVIEW: self._preview, DRAW: self._draw, FIXES: self._fixes}

    # --- UI thread -----------------------------------------------------------------------
    def read(self, data: dict, kind: str, names: dict, context: Context) -> Question:
        """Checks the message as far as that needs no planning. `names` come from `names_for`. Raises InvalidRequest."""
        scale = read_scale(data.get("scale"))
        asked = read_parts(data.get("parts")) if kind in WITH_PART_LIST else []
        self.outdate(kind)
        return Question(kind, self._turn, context, names, scale, asked, data)

    def outdate(self, kind: str) -> None:
        self._turn += 1
        for outdated in OUTDATED_BY[kind]:
            self._turns[outdated] = self._turn

    # --- worker threads ------------------------------------------------------------------
    def answer(self, question: Question, post: Post) -> None:
        """Works on the request and posts its answer, or nothing when a newer request took its place."""
        try:
            with self._working:
                message = self._answers[question.kind](question, self._kept(question), self._progress(question, post))
        except Cancelled:
            return
        except InvalidRequest as problem:
            message = refusal(problem)
        except Exception as error:  # noqa: BLE001 - reported on the page
            log.exception("%s failed", question.kind)
            message = error_message(*failure(question.context.core, error))
        if not self._is_outdated(question):
            post({**message, **question.names})

    def plan_for_create(self, question: Question, post: Post, keep_going: Callable[[], bool]) -> tuple[Mesh, FlexiblePartsPlan]:
        """The mesh to build on and its plan, which is posted too. Raises Cancelled and InvalidRequest."""
        progress = _TimedProgress(question, post, keep_going)
        with self._working:
            body, plan, message = self._planned(question, self._kept(question), progress)
        post({**message, **question.names})
        return body.mesh, plan

    def _is_outdated(self, question: Question) -> bool:
        return question.turn < self._turns[question.kind]

    def _progress(self, question: Question, post: Post) -> _TimedProgress:
        """Says how far a preview is; every kind of request stops when it is outdated."""
        reporting = post if question.kind == PREVIEW else None
        return _TimedProgress(question, reporting, lambda: not self._is_outdated(question))

    def _kept(self, question: Question) -> KeptObject:
        if self._is_outdated(question):
            raise Cancelled()
        names = question.names
        return self._objects.get(names["object_id"], names["fingerprint"], question.context.source.mesh)

    def _parts(self, question: Question, kept: KeptObject, progress: _TimedProgress) -> dict:
        body, bed = kept.body(question.scale), question.context.bed
        stop = kept.own_size.solid_or_stop
        return {"type": "parts", **_about_body(body),
                "parts": [_part_message(number, part, body, question.settings) for number, part in enumerate(kept.parts, start=1)],
                "stops": [dataclasses.asdict(stop)] if isinstance(stop, Message) else [],
                "bed": None if bed is None else [bed.width, bed.depth, bed.height if math.isfinite(bed.height) else None],
                "limits": limits()}

    def _draw(self, question: Question, kept: KeptObject, progress: _TimedProgress) -> dict:
        number = read_part_number(question.data.get("number"))
        check_drawn_number(kept, number)
        points = read_points(question.data.get("points"))
        part = points if isinstance(points, str) else kept.drawn(points)
        body = kept.body(question.scale)
        answer = {"type": "drawn", "number": number, "scale": body.scale}
        if isinstance(part, str):
            return {**answer, "part": None, "reason": part}
        return {**answer, "part": _part_message(number, part, body, question.settings), "reason": None}

    def _preview(self, question: Question, kept: KeptObject, progress: _TimedProgress) -> dict:
        return self._planned(question, kept, progress)[2]

    def _planned(self, question: Question, kept: KeptObject, progress: _TimedProgress) -> tuple[Body, FlexiblePartsPlan, dict]:
        body = kept.body(question.scale)
        placed = _placed_on(body, question, original_parts(kept, question.asked, progress.wanted))
        plan = preview(body.mesh, question.settings, PartsStrategy([part.request for part in placed], body.memory, progress))
        plan = _with_bed(plan, body, question.context.bed)
        message = plan_message(question.context.core, plan, body.outline, notices_about(question.context.source),
                               question.names.get("seq"))
        message |= _about_body(body)
        message["parts"] = [_part_plan_message(got, part, body, question.settings) for got, part in zip(plan.parts, placed)]
        return body, plan, message

    def _fixes(self, question: Question, kept: KeptObject, progress: _TimedProgress) -> dict:
        numbers = [part.number for part in question.asked]
        wanted = question.data.get("part")
        if not is_integer(wanted) or wanted not in numbers:
            raise InvalidRequest(NOT_IN_LIST)
        body, place = kept.body(question.scale), numbers.index(wanted)
        originals = original_parts(kept, question.asked, progress.wanted)
        placed = _placed_on(body, question, originals)

        def at_scale(scale: int, places: Sequence[int]) -> tuple[Mesh, list[PartRequest]]:
            larger = kept.tried_body(scale)
            there = placed_parts(larger, [originals[index] for index in places], [question.asked[index] for index in places],
                                 question.context.clearances)
            return larger.mesh, [part.request for part in there]

        fixes = fixes_for(body.mesh, [part.request for part in placed], question.settings, place, body.memory,
                          scale=body.scale, at_scale=at_scale, progress=progress)
        stretches = fixes.stretches and [placed[place].on_object(stretch) for stretch in fixes.stretches]
        return {"type": "fixes", "part": wanted, "scale": body.scale, "joint_types": list(fixes.joint_types),
                "stretches": stretches or None,
                "larger": None if fixes.scale is None else _offer(kept.tried_body(fixes.scale), question.context.bed)}


class _TimedProgress:
    """Tells the page now and then how far a plan is, so a fast one sends nothing, and planning when to stop."""

    def __init__(self, question: Question, post: Post | None, keep_going: Callable[[], bool]):
        self._names, self._post, self._keep_going = question.names, post, keep_going
        self._told = time.monotonic()

    def wanted(self) -> bool:
        return self._keep_going()

    def __call__(self, done: int, total: int) -> bool:
        if not self._keep_going():
            return False
        now = time.monotonic()
        if self._post is not None and now - self._told >= PROGRESS_INTERVAL:
            self._told = now
            self._post({"type": "planning", "done": done, "total": total, **self._names})
        return True


def names_for(data: dict, object_id: int, mesh: Mesh) -> dict:
    """What every answer to this message repeats."""
    return {"object_id": object_id, "fingerprint": fingerprint_text(mesh), **({"seq": data["seq"]} if "seq" in data else {})}


def check_shape(data: dict, kind: str, names: dict) -> None:
    """Refuses a message about another shape than the object has now. Only asking for the parts needs no
    fingerprint: that is where the page gets it from."""
    asked, now = data.get("fingerprint"), names["fingerprint"]
    if asked is None and kind == PARTS:
        return
    if not isinstance(asked, str):
        raise InvalidRequest(NO_FINGERPRINT)
    if asked != now:
        raise ObjectChanged(CHANGED)


def refusal(problem: InvalidRequest) -> dict:
    return error_message(str(problem), **({"code": CHANGED_CODE} if isinstance(problem, ObjectChanged) else {}))


def _placed_on(body: Body, question: Question, originals: Sequence[Part]) -> list[PlacedPart]:
    """Nothing is placed on a body that cannot be planned; it has no parts to place, and the plan says why."""
    if not isinstance(body.solid_or_stop, Manifold):
        return []
    return placed_parts(body, originals, question.asked, question.context.clearances)


# --- what the answers are made of ------------------------------------------------------------

def _rounded(values) -> list:
    return plain(np.round(np.asarray(values, dtype=float), POSITION_DECIMALS))


def _about_body(body: Body) -> dict:
    return {"scale": body.scale, "size": _rounded(body.size), "center": _rounded(body.center)}


def _readings(part: Part, body: Body, settings: Settings, growth: float) -> dict:
    """Rooms are rounded up and sizes to the nearest, which is finer than the planner's own tolerance."""
    steps = 10 ** POSITION_DECIMALS
    return {"profile_step": 1.0 / growth, "rooms": [math.ceil(room * steps) / steps for room in body.rooms(part, settings)]}


def _part_message(number: int, original: Part, body: Body, settings: Settings) -> dict:
    """Where the part is, on the object's own size, and what is read along it on the body."""
    part = body.part(original)
    return plain({"number": number, "flexible": original.flexible, "path": _rounded(original.path.points),
                  "length": original.length, "low": original.low, "high": original.high,
                  "widths": _rounded(part.widths), "heights": _rounded(part.heights), "on_plate": part.on_plate,
                  **_readings(part, body, settings, growth_of(original, part))})


def _part_plan_message(got: PartPlan, placed: PlacedPart, body: Body, settings: Settings) -> dict:
    request = placed.request
    joints = zip(got.joints, placed.on_object([joint.distance for joint in got.joints]))
    return plain({
        "number": got.number, "joint_type": request.joint_type, "spacing": got.spacing,
        "joints": [{"station": joint.station, "distance": distance, "pinned": joint.pinned} for joint, distance in joints],
        "skipped": placed.on_object(got.skipped), "dropped": placed.on_object(got.dropped),
        "notice": None if got.notice is None else dataclasses.asdict(got.notice),
        **_readings(request.part, body, request.own_settings(settings), placed.growth)})


def _with_bed(plan: FlexiblePartsPlan, body: Body, bed: Bed | None) -> FlexiblePartsPlan:
    """The plan with a stop when the scale made the model too large for the bed, or else a warning when it reaches
    past the bed where it stands: the result is put where the object is, and the user moves it there."""
    if not _bed_matters(body, bed):
        return plan
    if _too_large(body, bed):
        return dataclasses.replace(plan, stops=[_too_large_stop(body, bed), *plan.stops])
    overhang = bed.overhang(np.vstack(body.outline))
    return dataclasses.replace(plan, warnings=[*plan.warnings, _off_the_bed_warning(body, overhang)]) if overhang else plan


def _bed_matters(body: Body, bed: Bed | None) -> bool:
    """At its own size where the object stands is the user's own matter, as in the other modes."""
    return bed is not None and body.scale != UNSCALED and bool(body.outline)


def _too_large(body: Body, bed: Bed | None) -> bool:
    return _bed_matters(body, bed) and not bed.holds(np.vstack(body.outline), body.size[2])


def _too_large_stop(body: Body, bed: Bed) -> Message:
    limits_told = [bed.width, bed.depth, *([bed.height] if math.isfinite(bed.height) else [])]
    return Message("too_large_for_bed", f"At {body.scale:g}% the model is {_in_mm(body.size)} mm, which is too large for the "
                                        f"{_in_mm(limits_told)} mm bed.")


def _off_the_bed_warning(body: Body, overhang: dict[str, float]) -> Message:
    if set(overhang) == {ROUND_EDGE}:
        where = f"{_whole_mm(overhang[ROUND_EDGE])} mm past the edge of the round bed"
    else:
        where = " and ".join(f"{_whole_mm(past)} mm past the {side} edge" for side, past in overhang.items()) + " of the bed"
    return Message(OFF_THE_BED, f"At {body.scale:g}% the model reaches {where}. Move it on the plate after Create.")


def _whole_mm(past: float) -> int:
    """Rounded up, so that moving it by this much is always enough."""
    return math.ceil(past - SIZE_TOLERANCE)


def _in_mm(sizes: Sequence[float]) -> str:
    return " x ".join(f"{size:.0f}" for size in sizes)


def _offer(body: Body, bed: Bed | None) -> dict:
    return {"scale": body.scale, "size": _rounded(body.size), "too_large_for_bed": _too_large(body, bed)}


def limits() -> dict:
    """Every limit the page needs, from the constants the planner itself uses."""
    smallest = {name: smallest_body(Settings(joint_type=name)) for name in JOINT_TYPES}
    return plain({
        "joint_types": {name: {"min_width": width, "min_height": height} for name, (width, height) in smallest.items()},
        "axle_widths": {f"{angle:g}": smallest_body(Settings(joint_type=HORIZONTAL_HINGE_TYPE, axle_angle=float(angle)))[0]
                        for angle in AXLE_ANGLES},
        "spacing": [{"name": name, "factor": factor} for name, factor in zip(SPACING_NAMES, SPACING_STEPS, strict=True)],
        "spacing_slack": SPACING_SLACK, "min_stretch": MIN_USABLE_LENGTH,
        "max_joints": MAX_PART_JOINTS, "max_parts": MAX_PARTS, "max_marks": MAX_MARKS, "max_part_number": MAX_PART_NUMBER,
        "drawn_path": {"min_length": MIN_PATH_LENGTH, "end_margin": END_MARGIN, "max_length": MAX_DRAWN_LENGTH,
                       "max_points": MAX_DRAWN_POINTS},
        "motion": [MIN_MOTION, MAX_MOTION], "default_motion": DEFAULT_MOTION, "clearance": [MIN_CLEARANCE, MAX_CLEARANCE],
        "scale": [UNSCALED, MAX_SCALE]})
