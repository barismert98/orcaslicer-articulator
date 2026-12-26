# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks of single values the page sends. The standard library only, so the tab opens without numpy.
This module does not import orca."""
from __future__ import annotations


class InvalidRequest(ValueError):
    """A value from the page is missing or out of range; the text is shown on the page."""


def is_integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number_within(value, low: float, high: float) -> bool:
    """Whether it is a plain number from low to high, which NaN and infinity never are."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


def real_number(value, low: float, high: float, label: str, unit: str) -> float:
    if not is_number_within(value, low, high):
        raise InvalidRequest(f"{label} must be a number from {low:g} to {high:g} {unit}.")
    return float(value)
