# SPDX-License-Identifier: GPL-3.0-or-later
"""Manual mode: joints at the points the user drops on the top view.

Each point snaps to the nearest branch of the body's centerline and may move a few mm along it
to a spot where it can be cut cleanly. Requests are planned in list order, so an earlier joint
wins a conflict. This module does not import orca.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from manifold3d import Manifold

from ..centerline import Centerline, find_centerline, nearest
from ..mesh import Mesh
from ..link_sizes import JointSpec, spec_for
from ..nearby_body import NearbyBody, nearby_body
from ..plan import BALL_TYPE, CENTERED_PLACEMENT, HINGE_TYPE, HORIZONTAL_HINGE_TYPE, JointPlan, JointStation, Message, RejectedJoint, Settings, SizeSpec
from ..spine import Spine
from ..stations import Outcome, Problem, Search, find_station
from ..validate import no_joint_stop
from .common import lying_solid, station_warnings, stopped

MANUAL_REACH = 4.0  # mm along the branch, either way, that a dropped joint may move

TOO_THIN_TEXT = "The body is too narrow or too thin here for a {}."
JOINT_NAMES = {HINGE_TYPE: "hinge", HORIZONTAL_HINGE_TYPE: "horizontal hinge", BALL_TYPE: "ball joint"}
RAISED_TEXT = "The body does not touch the plate here, so the joint would start in the air."
NOT_IN_TWO_TEXT = "A cut here does not split the body into two pieces."
CROSSES_BODY_TEXT = "A joint here would cross another part of the body. Move it along a faint line."
NO_JOINT_PLACED_TEXT = "Move or delete the red joints."


@dataclass(frozen=True)
class JointRequest:
    """A joint the user dropped, with the size and motion chosen for it; None leaves them to the plan."""

    x: float  # world mm
    y: float
    size: str | None = None  # a size name in any letter case, such as "Small"
    motion: float | None = None  # degrees each way
    joint_type: str | None = None  # a catalog name; None takes the settings' type
    # mm; None takes the settings' clearance. When the page sends no clearance, the plugin fills in
    # the stored default of this joint's own type here, so a mixed list keeps each type's clearance.
    clearance: float | None = None
    axle_angle: float | None = None  # degrees; the horizontal hinge's axle; None takes the settings' angle
    placement: str | None = None  # a value of PLACEMENTS; None lets the plan choose


def _chosen_sizes(request: JointRequest, joint_type: str) -> list[SizeSpec | JointSpec] | None:
    """The size the user chose, from the table of the joint's own type."""
    if request.size is None:
        return None
    return [spec_for(joint_type, request.size.lower())]


def settings_for(request: JointRequest, settings: Settings) -> Settings:
    choices = {name: value for name, value in (("motion", request.motion), ("joint_type", request.joint_type),
                                               ("clearance", request.clearance),
                                               ("axle_angle", request.axle_angle),
                                               ("placement", request.placement)) if value is not None}
    return replace(settings, **choices)


def _does_not_fit(request: JointRequest, joint_type: str) -> tuple[str, str]:
    """The rejection for a body that cannot hold the joint, worded for a chosen size if there is one."""
    if request.size is None:
        return "too_thin", TOO_THIN_TEXT.format(JOINT_NAMES[joint_type])
    return "size_does_not_fit", f"The {request.size} size does not fit here. Try Automatic."


def _blocked_reason(search: Search, request: JointRequest, joint_type: str) -> tuple[str, str]:
    blocker = search.blocker
    if blocker is not None and blocker.problem is Problem.TOO_CLOSE:
        return "too_close", f"Too close to joint {blocker.other.request + 1}."
    if blocker is not None and blocker.problem is Problem.NOT_IN_TWO:
        return "not_in_two", NOT_IN_TWO_TEXT
    # A link that does not fit inside a rounded body is a body too thin for it, not another part crossing.
    if (blocker is not None and blocker.problem is Problem.NOT_INSIDE and request.size is None
            and joint_type == HINGE_TYPE and request.placement != CENTERED_PLACEMENT):
        return "crosses_body", CROSSES_BODY_TEXT
    return _does_not_fit(request, joint_type)


def _rejection_reason(search: Search, request: JointRequest, joint_type: str) -> tuple[str, str]:
    """The code and text that tell the user why the search placed no station."""
    if search.outcome is Outcome.RAISED:
        return "raised", RAISED_TEXT
    if search.outcome is Outcome.BLOCKED:
        return _blocked_reason(search, request, joint_type)
    return _does_not_fit(request, joint_type)


def branch_points(centerline: Centerline) -> list[list[tuple[float, float]]]:
    return [[(float(x), float(y)) for x, y in branch.points] for branch in centerline.branches]


def plan_joint(nearby: NearbyBody, path: Spine, distance: float, request: JointRequest, settings: Settings,
               placed: list[JointStation], position: int | None, reach: float = MANUAL_REACH,
               sizes: list[SizeSpec | JointSpec] | None = None, within: tuple[float, float] | None = None,
               accepts: Callable[[JointStation, Manifold], bool] | None = None) -> Search:
    """The search for one requested joint around a distance along a path, next to those already placed.

    `settings` are the request's own (`settings_for`). `position` is its place in the page's joint list, None
    when the page has no such list. `sizes` are the ones to choose from when the request names none."""
    search = find_station(nearby, path, settings, distance, reach, placed,
                          _chosen_sizes(request, settings.joint_type) or sizes, within, accepts)
    if search.station is None:
        return search
    return replace(search, station=replace(search.station, index=len(placed), request=position))


def plan_requests(solid: Manifold, centerline: Centerline, requests: list[JointRequest],
                  settings: Settings) -> JointPlan:
    """Plan the requests in list order against the centerline; a request's own choices (placement
    included) override the settings, and None leaves the settings' value."""
    stations: list[JointStation] = []
    rejected: list[RejectedJoint] = []
    warnings: list[Message] = []
    nearby = nearby_body(solid)
    for position, request in enumerate(requests):
        branch_index, distance = nearest(centerline, request.x, request.y)
        request_settings = settings_for(request, settings)
        search = plan_joint(nearby, centerline.branches[branch_index], distance, request, request_settings, stations, position)
        if search.station is None:
            reason = _rejection_reason(search, request, request_settings.joint_type)
            rejected.append(RejectedJoint(position, request.x, request.y, *reason))
            continue
        stations.append(search.station)
        warnings += station_warnings(search.station, position + 1, request_settings.motion)
    stops = [] if stations else [Message("no_joint_placed", NO_JOINT_PLACED_TEXT)]
    return JointPlan(stations, [], warnings, stops, [], rejected, branch_points(centerline))


class ManualStrategy:
    def __init__(self, requests: list[JointRequest]):
        self.requests = list(requests)

    def make_plan(self, mesh: Mesh, settings: Settings) -> JointPlan:
        solid = lying_solid(mesh)
        if isinstance(solid, Message):
            return stopped(solid)
        centerline = find_centerline(solid)
        if centerline is None:
            return stopped(no_joint_stop())
        if not self.requests:
            return replace(stopped(Message("no_joints_requested", "Add at least one joint.")),
                           branches=branch_points(centerline))
        return plan_requests(solid, centerline, self.requests, settings)
