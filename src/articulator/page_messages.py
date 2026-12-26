# SPDX-License-Identifier: GPL-3.0-or-later
"""The messages that go to the page about a plan and about what went wrong. This module does not import orca."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from .page_values import InvalidRequest

MERGED_PARTS_TEXT = "This object has several parts. They are joined into one body."
PAINT_LOST_TEXT = "Color painting on this object is not carried over to the new object."


def plain(value):
    """JSON-safe copy: numpy numbers and arrays become Python numbers and lists."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def notices_about(source) -> list:
    """Messages about what the new object will not keep from the source object."""
    notices = []
    if source.merged_parts:
        notices.append(("merged_parts", MERGED_PARTS_TEXT))
    if source.painted:
        notices.append(("paint_lost", PAINT_LOST_TEXT))
    return notices


def _station_message(core: SimpleNamespace, station) -> dict:
    """A station for the page, with where its cut lies ahead of the station point (the ball joint's
    cut does not pass through it), so the preview draws the cut where it really is."""
    return {**dataclasses.asdict(station), "cut_offset": core.catalog.cut_center_offset(station)}


def plan_message(core: SimpleNamespace, plan, outline: list, notices: list, seq) -> dict:
    warnings = [dataclasses.asdict(w) for w in plan.warnings]
    warnings += [{"code": code, "text": text, "station": None} for code, text in notices]
    return plain({
        "type": "plan", "seq": seq,
        "stations": [_station_message(core, s) for s in plan.stations],
        "rigid_zones": [list(zone) for zone in plan.rigid_zones],
        "warnings": warnings, "stops": [dataclasses.asdict(s) for s in plan.stops],
        "rejected": [dataclasses.asdict(r) for r in plan.rejected],
        "branches": [[list(point) for point in branch] for branch in plan.branches],
        "spine": [list(point) for point in plan.spine], "outline": outline})


def outline_of(core: SimpleNamespace, mesh) -> list:
    """The model's silhouette seen from above, as polygons of [x, y] points."""
    try:
        return core.mesh.to_solid(mesh).project().to_polygons()
    except core.mesh.MeshError:
        return []  # an open mesh has no silhouette; the plan carries the stop


def _joint_name(plan, station: int) -> str:
    """What the user knows a plan station as: a joint of a numbered part in the parts mode, the number of its
    request in the manual mode, its place in the plan otherwise."""
    for part in getattr(plan, "parts", ()):
        if any(joint.station == station for joint in part.joints):
            return f"A joint of part {part.number}"
    if plan is not None and 0 <= station < len(plan.stations):
        request = plan.stations[station].request
        if request is not None:
            return f"Joint {request + 1}"
    return f"Joint {station + 1}"


# What the user can do next, after each kind of failure: none of them should leave the user stuck.
JOINT_NEXT_STEP = ("Nothing was added to the plate. Skip this joint in Edit joints or move the stretch's ends, "
                   "then create again.")
RESULT_NEXT_STEP = ("Nothing was added to the plate. Try the Loose spacing or a larger scale, then create again.")
REPAIR_NEXT_STEP = ("Repair it first (right-click the object, then Fix model), then choose it again.")
RETRY_NEXT_STEP = ("Nothing was added to the plate. Choose the object again and retry; if it keeps failing, restart "
                   "OrcaSlicer.")


def failure(core: SimpleNamespace, error: BaseException, plan=None) -> tuple[str, int | None]:
    """Page text and station number for an error raised while planning or building; each text ends with the
    next step to take."""
    if isinstance(error, InvalidRequest):
        return str(error), None
    if isinstance(error, (core.pipeline.VerificationError, core.builder.BuildError)):
        station = error.station
        label = "" if station is None else f"{_joint_name(plan, station)}: "
        next_step = RESULT_NEXT_STEP if station is None else JOINT_NEXT_STEP
        return f"{label}{getattr(error, 'problem', None) or error}. {next_step}", station
    if isinstance(error, core.mesh.MeshError):
        return f"This object's mesh is not closed and could not be repaired: {error}. {REPAIR_NEXT_STEP}", None
    return f"Something went wrong: {type(error).__name__}: {error}. {RETRY_NEXT_STEP}", None


def error_message(message: str, station: int | None = None, **extra) -> dict:
    return {"type": "error", "message": message, "station": station, **extra}
