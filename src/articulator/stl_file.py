# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the result as a binary STL, the file the plate route (plate.py) hands to OrcaSlicer.

A 3MF that reaches OrcaSlicer by that route without ``Metadata/project_settings.config`` makes it
show a modal "loading geometry data only" box on every Create. Adding that file would carry print
settings that replace the user's own presets, so the result goes out as an STL, which OrcaSlicer
loads without a question. The links become separate shells of one object named after the file;
they are no longer listed as parts. This module does not import orca.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from articulator.mesh import Mesh

HEADER_SIZE = 80
HEADER_PREFIX = b"Articulator: "  # never "solid", which readers take for an ASCII STL
_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])


def _header(name: str) -> bytes:
    text = HEADER_PREFIX + name.encode("ascii", "replace")
    return text[:HEADER_SIZE].ljust(HEADER_SIZE, b" ")


def _records(links: list[Mesh]) -> np.ndarray:
    corners = np.vstack([link.vertices[link.triangles] for link in links]) if links else np.zeros((0, 3, 3))
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    records = np.zeros(len(corners), dtype=_RECORD)
    records["corners"] = corners
    records["normal"] = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    return records


def write_stl(path: Path, name: str, links: list[Mesh]) -> Path:
    """Every link's triangles at its own world coordinates, in one binary STL."""
    path = Path(path)
    records = _records(links)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(_header(name))
        out.write(np.array(len(records), dtype="<u4").tobytes())
        out.write(records.tobytes())
    return path
