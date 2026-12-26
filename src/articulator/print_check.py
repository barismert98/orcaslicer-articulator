# SPDX-License-Identifier: GPL-3.0-or-later
"""Which of the user's print settings differ from the ones the joints were checked with.

Joint sizes and clearances were proven by slicing with a 0.4 mm nozzle and 0.2 mm layers, supports off
(tools/slice_check.py), and the one printed test part used the same. Another nozzle, thicker layers or
supports in the gaps can fuse the joints, so the tab names each difference next to Create. Values arrive as
OrcaSlicer writes them: a number, a comma-separated list per extruder, or a 0/1 or true/false switch. A value
that cannot be read is skipped: the check is advice, and a missing note never stops Create. This module does
not import orca.
"""
from __future__ import annotations

CHECKED_NOZZLE = 0.4  # mm
CHECKED_LAYER_HEIGHT = 0.2  # mm
SETTING_TOLERANCE = 1e-6  # mm; OrcaSlicer writes these values with few digits
SWITCHED_ON = ("1", "true")
NOZZLE_KEY, LAYER_HEIGHT_KEY, SUPPORT_KEY = "nozzle_diameter", "layer_height", "enable_support"
KEYS = (NOZZLE_KEY, LAYER_HEIGHT_KEY, SUPPORT_KEY)


def _first_number(value) -> float | None:
    try:
        return float(str(value).split(",")[0])
    except (TypeError, ValueError):
        return None


def setting_notes(values: dict) -> list[str]:
    """One sentence per setting that differs from the checked ones, in the order nozzle, layers, supports."""
    notes = []
    nozzle = _first_number(values.get(NOZZLE_KEY))
    if nozzle is not None and abs(nozzle - CHECKED_NOZZLE) > SETTING_TOLERANCE:
        notes.append(f"The joints are sized for a {CHECKED_NOZZLE:g} mm nozzle; this printer has a {nozzle:g} mm one, "
                     "so the gaps may print closed. Print the hinge test part in Print fit first.")
    layer_height = _first_number(values.get(LAYER_HEIGHT_KEY))
    if layer_height is not None and layer_height > CHECKED_LAYER_HEIGHT + SETTING_TOLERANCE:
        notes.append(f"Layers are {layer_height:g} mm; the joints were checked at {CHECKED_LAYER_HEIGHT:g} mm. "
                     "Choose a 0.2 mm process preset or a finer one.")
    if str(values.get(SUPPORT_KEY, "")).strip().lower() in SWITCHED_ON:
        notes.append("Supports are on. Turn them off in the process settings, or they fill the joint gaps.")
    return notes
