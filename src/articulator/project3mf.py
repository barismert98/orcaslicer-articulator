# SPDX-License-Identifier: GPL-3.0-or-later
"""Write a 3MF the way OrcaSlicer 2.5 saves a project, so File -> Import reads it fully.

OrcaSlicer reads per-part settings only from files that say they come from Bambu Studio /
OrcaSlicer at a current version; anything older loads as geometry only. One object holds all
links, so they stay aligned on import. The links' world coordinates are written straight into
the meshes with an identity placement: when OrcaSlicer imports a file into an open project it
does not apply the placement the way it does when it opens a project, so baked coordinates put
the result where the user's model was. The original stays there too, so the user must delete or
move it before slicing, or it fills every joint gap. This module does not import orca.

Create and the clearance test now write an STL instead (stl_file.py): OrcaSlicer shows a modal
"loading geometry data only" box for this 3MF on the plate route. The test models in tools/ still use it.

The caller passes the OrcaSlicer version for the file's version tags. Inside OrcaSlicer that is the running
version, orca.host.app_info()["version"]: a tag older than the app on a file without project settings makes
OrcaSlicer load geometry only and show a warning box.
"""
from __future__ import annotations

import re
import unicodedata
import zipfile
from pathlib import Path

from articulator.mesh import Mesh

APPLICATION = "BambuStudio-02.08.01.55"
EXTRUDER = 1
FALLBACK_FILE_NAME = "articulated"
IDENTITY_ROTATION = "1 0 0 0 1 0 0 0 1"
IDENTITY_PLACEMENT = f"{IDENTITY_ROTATION} 0.000000 0.000000 0.000000"
IDENTITY_MATRIX = "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"
MESH_FILE = "3D/Objects/object_1.model"
_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_HEAD = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
         f'xmlns="{_CORE}" xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
         'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
         'requiredextensions="p">\n')
_UNSAFE_FILE_CHARACTERS = re.compile(r"[^A-Za-z0-9._ -]+")
# Letters that Unicode decomposition does not turn into an ASCII base letter.
_TURKISH_LETTERS = str.maketrans({"ı": "i", "İ": "I"})


def safe_file_name(name: str) -> str:
    """An ASCII file name without path characters; never empty."""
    folded = unicodedata.normalize("NFKD", name.translate(_TURKISH_LETTERS))
    ascii_only = folded.encode("ascii", "ignore").decode("ascii")
    cleaned = _UNSAFE_FILE_CHARACTERS.sub("_", ascii_only).strip(" ._-")
    return cleaned or FALLBACK_FILE_NAME


def _esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _settings_metadata(settings: dict[str, str] | None) -> str:
    """Print settings the object carries over the slicer's own, as OrcaSlicer stores them in a project."""
    return "".join(f'<metadata key="{_esc(key)}" value="{_esc(value)}"/>' for key, value in (settings or {}).items())


def _uuid(kind: int, n: int) -> str:
    return f"{kind:04x}{n:04x}-61cb-4c03-9d28-80fed5dfa1dc"


def write_project(path: Path, name: str, links: list[Mesh], object_settings: dict[str, str] | None = None, *,
                  orca_version: str) -> Path:
    """One object called ``name`` with one part per link, at the links' own world coordinates."""
    return write_objects(path, name, [(name, links)], object_settings, orca_version=orca_version)


def write_objects(path: Path, title: str, objects: list[tuple[str, list[Mesh]]],
                  object_settings: dict[str, str] | None = None, *, orca_version: str) -> Path:
    """A project of several named objects, each with one part per link, at the links' own world coordinates."""
    path = Path(path)
    first_object_id = sum(len(links) for _, links in objects) + 1  # the links' meshes take the ids before it
    meshes, resources, items, configs, instances = [], [], [], [], []
    for number, (name, links) in enumerate(objects, start=1):
        object_id = first_object_id + number - 1
        link_meshes, components, config_parts = _link_entries(links, len(meshes) + 1)
        meshes += link_meshes
        resources.append(f'<object id="{object_id}" name="{_esc(name)}" p:UUID="{_uuid(3, number)}" type="model">'
                         f'<components>{"".join(components)}</components></object>')
        items.append(f'<item objectid="{object_id}" p:UUID="{_uuid(5, number)}" '
                     f'transform="{IDENTITY_PLACEMENT}" printable="1"/>')
        configs.append(f'<object id="{object_id}"><metadata key="name" value="{_esc(name)}"/>'
                       f'<metadata key="extruder" value="{EXTRUDER}"/>{_settings_metadata(object_settings)}'
                       f'{"".join(config_parts)}</object>')
        instances.append('<model_instance><metadata key="object_id" '
                         f'value="{object_id}"/><metadata key="instance_id" value="0"/><metadata '
                         f'key="identify_id" value="{number}"/></model_instance>')
    _write_archive(path, title, meshes, resources, items, configs, instances, orca_version)
    return path


def _link_entries(links: list[Mesh], first_id: int) -> tuple[list[str], list[str], list[str]]:
    """Each link's mesh, its component in the object and its part settings."""
    meshes, components, config_parts = [], [], []
    for number, link in enumerate(links, start=1):
        i = first_id + number - 1
        verts = "".join(f'<vertex x="{x:.7g}" y="{y:.7g}" z="{z:.7g}"/>' for x, y, z in link.vertices)
        tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in link.triangles)
        meshes.append(f'<object id="{i}" p:UUID="{_uuid(1, i)}" type="model"><mesh>'
                      f'<vertices>{verts}</vertices><triangles>{tris}</triangles></mesh></object>')
        components.append(f'<component p:path="/{MESH_FILE}" objectid="{i}" p:UUID="{_uuid(2, i)}" '
                          f'transform="{IDENTITY_PLACEMENT}"/>')
        config_parts.append(f'<part id="{i}" subtype="normal_part"><metadata key="name" '
                            f'value="Link {number}"/><metadata key="extruder" '
                            f'value="{EXTRUDER}"/><metadata key="matrix" value="{IDENTITY_MATRIX}"/></part>')
    return meshes, components, config_parts


def _write_archive(path: Path, title: str, meshes: list[str], resources: list[str], items: list[str],
                   configs: list[str], instances: list[str], orca_version: str) -> None:
    files = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://'
        'schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default '
        'Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '<Default Extension="png" ContentType="image/png"/></Types>',
        "_rels/.rels": f'<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="{_RELS_NS}">'
        f'<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="{_REL}"/></Relationships>',
        "3D/3dmodel.model": _HEAD + f'<metadata name="Application">{APPLICATION}</metadata>'
        f'<metadata name="OrcaSlicer">{_esc(orca_version)}</metadata>'
        '<metadata name="BambuStudio:3mfVersion">1</metadata>'
        f'<metadata name="Title">{_esc(title)}</metadata><resources>{"".join(resources)}</resources>'
        f'<build p:UUID="{_uuid(4, 1)}">{"".join(items)}</build></model>',
        "3D/_rels/3dmodel.model.rels": f'<?xml version="1.0" encoding="UTF-8"?>\n<Relationships '
        f'xmlns="{_RELS_NS}"><Relationship Target="/{MESH_FILE}" Id="rel-1" Type="{_REL}"/>'
        '</Relationships>',
        MESH_FILE: _HEAD + '<metadata name="BambuStudio:3mfVersion">1</metadata><resources>'
        + "".join(meshes) + "</resources><build/></model>",
        "Metadata/model_settings.config": '<?xml version="1.0" encoding="UTF-8"?>\n<config>'
        + "".join(configs) +
        '<plate><metadata key="plater_id" value="1"/><metadata key="plater_name" value=""/>'
        '<metadata key="locked" value="false"/>' + "".join(instances) + "</plate></config>",
        "Metadata/slice_info.config": '<?xml version="1.0" encoding="UTF-8"?>\n<config><header>'
        '<header_item key="X-BBL-Client-Type" value="slicer"/><header_item '
        f'key="X-BBL-Client-Version" value="{APPLICATION.split("-")[1]}"/><header_item '
        f'key="OrcaSlicer-Version" value="{_esc(orca_version)}"/></header></config>',
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for member, text in files.items():
            archive.writestr(member, text)
