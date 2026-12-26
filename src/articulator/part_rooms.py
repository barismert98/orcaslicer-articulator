# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the page may draw a provisional joint on its own, and how far from the next one.

The planner's reading of the body, made stricter: whether the smallest joint fits inside the body is asked of the
body itself, as the planner does for a pinned joint. That costs a few hundredths of a second per reading, so it is
asked every few readings and, where two answers differ, at the readings between them until the change is found.
Whether the cut parts the body and whether Create builds the joint cleanly are left to the plan: each costs as
much again. This module does not import orca.
"""
from __future__ import annotations

import math
from collections.abc import Callable

from manifold3d import Manifold

from .link_sizes import centered_width_range, spec_for
from .nearby_body import nearby_body
from .part_fit import fit_along, spots_on_round_limb
from .parts import Part
from .plan import HINGE_TYPE, Settings
from .stations import PLATE_REFUSED_ON_CIRCLES, holds_joint
from .vertical_hinge import fitted_diameter_range

# Readings between two that are asked of the body. A refusal shorter than this between two readings that hold a
# joint is missed; the shapes tried refuse a joint over whole ends or over the whole part.
ASKED_EVERY = 16
Smallest = tuple[str, float] | None  # the smallest size's name and the mm it takes along the body


def promised_rooms(solid: Manifold, part: Part, settings: Settings) -> list[float]:
    """One value per reading of the part's profile: the mm to the next joint that the smallest joint there
    needs, or 0 where no joint may be drawn."""
    whole_path = ((0.0, part.length),)  # a joint near a handle also cuts the body beyond it
    fit = fit_along(solid, part, whole_path, settings)
    round_spots = spots_on_round_limb(solid, part, whole_path, settings)
    smallest = [_smallest(part, spot, sizes, settings, spot in round_spots) if fit.problems[spot] is None else None
                for spot, sizes in enumerate(fit.rooms)]
    rooms = [0.0 if size is None else size[1] for size in smallest]
    promised = [part.low <= spot <= part.high and _body_holds(rooms, spot) for spot in range(len(rooms))]
    nearby = nearby_body(solid)

    def holds(spot: int) -> bool:
        return holds_joint(nearby, part.path, settings, float(spot), [spec_for(settings.joint_type, smallest[spot][0])])

    taken = _asked_in_runs(promised, holds)
    return [room if spot in taken else 0.0 for spot, room in enumerate(rooms)]


def _body_holds(rooms: list[float], spot: int) -> bool:
    """Whether the profile admits a joint over the whole length that the one at the spot uses."""
    reach = math.ceil(rooms[spot] / 2)
    return spot >= reach and spot + reach < len(rooms) and all(rooms[spot - reach:spot + reach + 1])


def _asked_in_runs(promised: list[bool], holds: Callable[[int], bool]) -> set[int]:
    """The readings that hold a joint, of those the profile promises."""
    taken: set[int] = set()
    spot = 0
    while spot < len(promised):
        if not promised[spot]:
            spot += 1
            continue
        end = spot
        while end + 1 < len(promised) and promised[end + 1]:
            end += 1
        taken |= _taken_in_run(spot, end, holds)
        spot = end + 1
    return taken


def _taken_in_run(first: int, last: int, holds: Callable[[int], bool]) -> set[int]:
    asked = sorted({*range(first, last, ASKED_EVERY), last})
    answers = {spot: holds(spot) for spot in asked}
    for low, high in zip(asked[:-1], asked[1:]):
        _find_changes(low, high, answers, holds)
    return {spot for spot in range(first, last + 1) if _answer_at(spot, answers)}


def _find_changes(low: int, high: int, answers: dict[int, bool], holds: Callable[[int], bool]) -> None:
    """Asks between two readings with different answers until they are next to each other."""
    if answers[low] == answers[high] or high - low <= 1:
        return
    middle = (low + high) // 2
    answers[middle] = holds(middle)
    _find_changes(low, middle, answers, holds)
    _find_changes(middle, high, answers, holds)


def _answer_at(spot: int, answers: dict[int, bool]) -> bool:
    """A reading that was not asked lies between two asked ones with the same answer."""
    if spot in answers:
        return answers[spot]
    return answers[max(asked for asked in answers if asked < spot)]


def _smallest(part: Part, spot: int, sizes: dict[str, float], settings: Settings, is_round_there: bool) -> Smallest:
    if is_round_there and settings.joint_type in PLATE_REFUSED_ON_CIRCLES:
        sizes = {name: room for name, room in sizes.items() if _proven_at(part, spot, name, settings)}
    return min(sizes.items(), key=lambda size: size[1], default=None)


def _proven_at(part: Part, spot: int, size: str, settings: Settings) -> bool:
    """Whether the limb's diameter is one the size is admitted on. Both hinges stand only centered in a round
    limb, the horizontal one only with its axle straight across."""
    if settings.joint_type == HINGE_TYPE:
        proven = fitted_diameter_range(size)
    else:
        proven = centered_width_range(settings.joint_type, size) if settings.axle_angle == 0.0 else None
    return proven is not None and all(proven[0] <= measure <= proven[1] for measure in (part.widths[spot], part.heights[spot]))
