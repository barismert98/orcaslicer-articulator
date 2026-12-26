# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a file sent to the plate lands, and what it would sit on.

OrcaSlicer puts a model that arrives by the plate route (plate.py) with its bounding box centered on the
middle of the bed, whatever already stands there (seen in OrcaSlicer on 2026-12-23: a lizard at
8..188 x 106..210 mm got its copy at 38..218 x 76..180 on a 256 mm bed). The plugin API can neither move nor
delete a model, so the tab can only warn: before Create, when the copy would land on something, and after it,
when the copy did. Two models that share plate space print as one fused block, and no joint moves.

Footprints are axis-aligned boxes on the plate, (x0, y0, x1, y1) in mm. A box is a cautious stand-in for the
real outline: an L-shaped model may be reported as meeting a model that sits in its inner corner. This module
does not import orca.
"""
from __future__ import annotations

import os

Footprint = tuple[float, float, float, float]


def footprints_meet(first: Footprint, second: Footprint) -> bool:
    """True when the two boxes share any plate area; boxes that only touch along an edge do not meet."""
    return first[0] < second[2] and second[0] < first[2] and first[1] < second[3] and second[1] < first[3]


def centered_on(footprint: Footprint, middle: tuple[float, float]) -> Footprint:
    """The same box moved so that its center is `middle`, where OrcaSlicer puts a model that arrives."""
    half_width, half_depth = (footprint[2] - footprint[0]) / 2, (footprint[3] - footprint[1]) / 2
    return (middle[0] - half_width, middle[1] - half_depth, middle[0] + half_width, middle[1] + half_depth)


def names_met(footprint: Footprint, others: list[tuple[str, Footprint]]) -> list[str]:
    """The names of the models whose boxes meet `footprint`, each once, in plate order."""
    met: list[str] = []
    for name, other in others:
        if footprints_meet(footprint, other) and name not in met:
            met.append(name)
    return met


def same_file(first: str, second: str) -> bool:
    """True when both paths name one file; Windows paths differ in case and separators."""
    if not first or not second:
        return False
    return os.path.normcase(os.path.abspath(first)) == os.path.normcase(os.path.abspath(second))
