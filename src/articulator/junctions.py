# SPDX-License-Identifier: GPL-3.0-or-later
"""What the junctions of a centerline network mean for joints: how far from them a joint must stay,
and which branches a cut can part at all. This module does not import orca.
"""
from __future__ import annotations

import numpy as np

from .centerline import BranchEnds, Centerline
from .spine import Spine

# No joint comes closer to a junction than the body's reach there (the radius of the largest disc that
# fits at the junction) plus this many of the branch's own widths, so the cut lies on the limb, past
# the body. The branches' widths are no measure of the body: a short section inside it is measured
# across the whole model, legs and all.
JUNCTION_MARGIN_WIDTHS = 0.5


def median_width(branch: Spine) -> float:
    return float(np.median(branch.widths))


def junction_offset(centerline: Centerline, junction: int | None, end_point: np.ndarray) -> float:
    """mm from a branch's end to the center of the junction it ends on; zero at a free end.

    The skeleton can join a limb to a wide junction far from its middle (an arm of a round hub at
    the hub's rim). Lengths and clearances are therefore measured from the junction's center, or
    alike limbs get unlike joints. A junction with no center recorded is taken to lie at the end."""
    center = None if junction is None else centerline.junction_centers.get(junction)
    return 0.0 if center is None else float(np.linalg.norm(end_point - np.asarray(center)))


def junction_clearance(centerline: Centerline, junction: int | None, width: float, offset: float = 0.0) -> float:
    """mm from a branch's end that no joint on a branch `width` mm wide comes closer than: what the
    junction's center keeps clear, less the `offset` the end already lies from it. None at a free end."""
    if junction is None:
        return 0.0
    return max(0.0, centerline.junction_radii[junction] + JUNCTION_MARGIN_WIDTHS * width - offset)


def end_clearances(centerline: Centerline, index: int) -> tuple[float, float]:
    """mm at the start and at the end of a branch that no joint comes closer than; zero at a free end."""
    branch, ends = centerline.branches[index], centerline.ends[index]
    width = median_width(branch)
    start, end = (junction_clearance(centerline, junction, width, junction_offset(centerline, junction, point))
                  for junction, point in ((ends.start, branch.points[0]), (ends.end, branch.points[-1])))
    return start, end


def _connected_without(ends: list[BranchEnds], skipped: int) -> bool:
    """Whether the two junctions of branch `skipped` are still joined by other sections of the graph."""
    target = ends[skipped].end
    reached = {ends[skipped].start}
    frontier = [ends[skipped].start]
    while frontier:
        junction = frontier.pop()
        for index, pair in enumerate(ends):
            if index == skipped or None in (pair.start, pair.end) or junction not in (pair.start, pair.end):
                continue
            other = pair.end if pair.start == junction else pair.start
            if other not in reached:
                reached.add(other)
                frontier.append(other)
    return target in reached


def _is_loop_section(ends: list[BranchEnds], index: int) -> bool:
    """A section between two junctions that lies on a cycle of the junction graph: it is not a bridge.

    A section that leaves a junction and comes back to it always is one."""
    pair = ends[index]
    if None in (pair.start, pair.end):
        return False
    return pair.start == pair.end or _connected_without(ends, index)


def partable_branches(centerline: Centerline) -> list[int]:
    """The indices of the branches a joint can cut in two. A closed loop, and any section that lies on a
    cycle of junctions (a hole, a frame, two limbs that touch), stays rigid: a joint there parts nothing."""
    return [index for index, closed in enumerate(centerline.closed)
            if not closed and not _is_loop_section(centerline.ends, index)]
