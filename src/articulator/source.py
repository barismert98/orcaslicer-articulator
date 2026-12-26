# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads plate objects from OrcaSlicer into world-space meshes.

Model handles are only valid for the moment they are used, so every array is copied out here and
no handle outlives a call. This is the one module besides the plugin entry point that imports orca.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import orca

from articulator.landing import same_file
from articulator.mesh import Mesh

HOMOGENEOUS_SIZE = 4  # rows and columns of the affine matrices the host returns
FIRST_INSTANCE = 0  # the plugin works on the first instance of an object


class ObjectGone(Exception):
    """No object on the plate has the requested id any more."""


@dataclass(frozen=True)
class ObjectInfo:
    object_id: int
    name: str
    size: tuple[float, float, float]  # mm, world-space extent along X, Y, Z
    footprint: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # mm, world-space x0, y0, x1, y1 on the plate


@dataclass(frozen=True)
class SourceModel:
    mesh: Mesh
    name: str
    merged_parts: bool  # several model parts were joined into one mesh
    painted: bool  # multi-material painting is lost when the mesh is rebuilt


def _volume_to_world(vertices: np.ndarray, triangles: np.ndarray, transform: np.ndarray) -> Mesh:
    """Apply a 4x4 affine transform; a mirroring transform flips winding to keep normals outward."""
    homogeneous = np.hstack([vertices, np.ones((len(vertices), 1))])
    world = (homogeneous @ transform.T)[:, :3]
    if np.linalg.det(transform[:3, :3]) < 0:
        triangles = triangles[:, ::-1]
    return Mesh(world, triangles)


def _read_part(volume, instance_matrix: np.ndarray) -> Mesh:
    mesh = volume.mesh()
    vertices = np.array(mesh.vertices(), dtype=np.float64)
    triangles = np.array(mesh.triangles(), dtype=np.int64)
    transform = instance_matrix @ np.asarray(volume.matrix(), dtype=np.float64).reshape(HOMOGENEOUS_SIZE, HOMOGENEOUS_SIZE)
    return _volume_to_world(vertices, triangles, transform)


def _join(meshes: list[Mesh]) -> Mesh:
    if not meshes:
        return Mesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    return Mesh(
        np.vstack([m.vertices for m in meshes]),
        np.vstack([m.triangles + offset for m, offset in zip(meshes, offsets)]))


def _read_parts(model_object) -> list[Mesh]:
    instances = model_object.instances()
    instance_matrix = (np.asarray(instances[FIRST_INSTANCE].matrix(), dtype=np.float64)
                       .reshape(HOMOGENEOUS_SIZE, HOMOGENEOUS_SIZE) if instances else np.eye(HOMOGENEOUS_SIZE))
    return [_read_part(volume, instance_matrix) for volume in model_object.volumes() if volume.is_model_part()]


def _size_of(mesh: Mesh) -> tuple[float, float, float]:
    if len(mesh.vertices) == 0:
        return (0.0, 0.0, 0.0)
    extent = np.ptp(mesh.vertices, axis=0)
    return (float(extent[0]), float(extent[1]), float(extent[2]))


def _footprint_of(mesh: Mesh) -> tuple[float, float, float, float]:
    if len(mesh.vertices) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    low, high = mesh.vertices[:, :2].min(axis=0), mesh.vertices[:, :2].max(axis=0)
    return (float(low[0]), float(low[1]), float(high[0]), float(high[1]))


def _info_of(item) -> ObjectInfo:
    mesh = _join(_read_parts(item))
    return ObjectInfo(int(item.id()), str(item.name), _size_of(mesh), _footprint_of(mesh))


def list_objects() -> list[ObjectInfo]:
    """Every object on the plate with its world-space size and footprint."""
    return [_info_of(item) for item in orca.host.model().objects()]


def _input_file(item) -> str:
    try:
        return str(item.input_file or "")
    except Exception:  # noqa: BLE001 - a model without a source file simply does not match
        return ""


def has_object_from(path: str) -> bool:
    """True when an object on the plate was loaded from the file `path`. Reads no mesh, so it is cheap to ask
    again while OrcaSlicer is still loading the file."""
    return any(same_file(_input_file(item), path) for item in orca.host.model().objects())


def split_by_file(path: str) -> tuple[list[ObjectInfo], list[ObjectInfo]]:
    """(the objects loaded from `path`, all the others), with their footprints."""
    loaded, others = [], []
    for item in orca.host.model().objects():
        (loaded if same_file(_input_file(item), path) else others).append(_info_of(item))
    return loaded, others


def bed_settings() -> tuple[str | None, str | None]:
    """The printable area and height of the chosen printer preset, as OrcaSlicer writes them; None where it has
    none or the presets cannot be read, which only costs the bed check."""
    try:
        preset = orca.host.preset_bundle().current_printer_preset()
        return preset.config_value("printable_area"), preset.config_value("printable_height")
    except Exception:  # noqa: BLE001 - see above
        return None, None


def print_settings(keys: tuple[str, ...]) -> dict:
    """The current values of `keys` in OrcaSlicer's selected presets, as it writes them; a key that cannot be read
    is left out, which only costs its note (print_check.py)."""
    values = {}
    try:
        bundle = orca.host.preset_bundle()
    except Exception:  # noqa: BLE001 - see above
        return values
    for key in keys:
        try:
            values[key] = bundle.full_config_value(key)
        except Exception:  # noqa: BLE001 - see above
            continue
    return values


def read_object(object_id: int) -> SourceModel:
    """The object's model parts as one world-space mesh. Raises ObjectGone for an unknown id."""
    for item in orca.host.model().objects():
        if int(item.id()) == object_id:
            parts = _read_parts(item)
            return SourceModel(
                mesh=_join(parts), name=str(item.name), merged_parts=len(parts) > 1,
                painted=bool(item.is_mm_painted()))
    raise ObjectGone(f"object {object_id} is no longer on the plate")
