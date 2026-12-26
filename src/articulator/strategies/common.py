# SPDX-License-Identifier: GPL-3.0-or-later
"""Stops and warnings every strategy gives the same way. This module does not import orca."""
from __future__ import annotations

from manifold3d import Manifold

from ..mesh import Mesh, MeshError, to_solid
from ..plan import HINGE_TYPE, JointPlan, JointStation, Message
from ..stations import is_upright


def stopped(stop: Message) -> JointPlan:
    """A plan with no stations that cannot be created, for the reason given."""
    return JointPlan(stations=[], rigid_zones=[], warnings=[], stops=[stop], spine=[])


def lying_solid(mesh: Mesh) -> Manifold | Message:
    """The mesh as a solid lying on the plate, or the stop that says why it cannot be planned."""
    try:
        solid = to_solid(mesh)
    except MeshError as error:
        return Message("open_mesh", "The mesh is not closed and could not be repaired "
                                    f"({error.bad_edges} bad edges). Repair it first (right-click the object, "
                                    "then Fix model), then choose it again.")
    if is_upright(solid):
        return Message("upright", "The model stands upright. Lay it down on the plate and try again.")
    return solid


def station_warnings(station: JointStation, number: int, requested_motion: float) -> list[Message]:
    """The warnings about one placed station, which the user knows as joint `number`."""
    warnings = []
    if station.moved:
        warnings.append(Message("moved_station", f"Joint {number} was moved to a spot where it can be cut "
                                                 "cleanly.", station.index))
    # A link's 25 degrees is the angle it was proved at, not a limit: its loops are loose.
    if station.joint_type == HINGE_TYPE and station.motion < requested_motion:
        warnings.append(Message("motion_limited", f"Joint {number} is limited to {station.motion:g} degrees "
                                                  f"each way by its {station.size} size.", station.index))
    return warnings
