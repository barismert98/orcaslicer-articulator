# SPDX-License-Identifier: GPL-3.0-or-later
"""The Articulator tab (Pages capability) for OrcaSlicer 2.5.

Thread rules: messages from the page arrive on the UI thread, which is the only place the model
may be read and plugin storage may be resolved. Planning and building run on a worker thread
(`request_permissions(threading=True)` at load) and report through `post_message`.

Everything that needs numpy or manifold3d is imported inside `_core`, so a missing library
produces an `unavailable` message and the tab still opens.
"""
from __future__ import annotations

import base64
import json
import logging
import logging.handlers
import threading
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import orca

from .page_messages import error_message, failure as _failure, notices_about, outline_of, plan_message
from .page_values import InvalidRequest, is_integer, is_number_within, real_number

TAB_NAME = "Articulator"
PLACEMENT_TEXT = "The placement must be plate, centered, or left open."
COUPON_NAME = "Articulator clearance test"
NOTCH_KEY = "notch"
LOG_NAME = "articulator.log"
LOG_MAX_BYTES = 1_000_000
LOG_BACKUPS = 1
MEASURED_FILE = "measured_clearance.json"
OUTPUT_FOLDER = "out"
RESULT_SUFFIX = ".stl"  # a 3MF makes OrcaSlicer show a "geometry data only" box (stl_file.py)
ARTICULATED_SUFFIX = " articulated"
MIN_NOTCH = 1
POINT_MARGIN = 1.0  # mm a dropped joint may lie outside the model's bounding box
CHAIN_MODE, MANUAL_MODE, SKELETON_MODE, PARTS_MODE = "chain", "manual", "skeleton", "parts"
KNOWN_MODES = (CHAIN_MODE, MANUAL_MODE, SKELETON_MODE, PARTS_MODE)
ICON_PLACEHOLDER = "__ICON__"
# The page's scripts, by where it takes them; the host gives a page no address to load them from.
SCRIPTS = {"__VIEWER__": "viewer.js", "__PARTS_SHAPE__": "parts_shape.js", "__PARTS_STATE__": "parts_state.js",
           "__PARTS_EDITOR__": "parts_editor.js"}
MAX_RENDERER_CHARS = 200  # the page's WebGL renderer text is cut to this before it is logged

log = logging.getLogger("articulator")

GONE_TEXT = "That object is no longer on the plate. Choose an object again."
NO_PARTS_TEXT = "This object has no model parts to plan."
CANCELED_TEXT = "Canceled. Nothing was added to the plate."
REJECTED_TEXT = "Some joints have no spot. Move or delete the red joints first."
UNKNOWN_MODE_TEXT = "Unknown mode."


def _start_thread(job) -> None:
    """Runs `job` on a worker thread, or right here when the user did not grant threads: the tab is slower
    then, but it still works."""
    try:
        threading.Thread(target=job, name="articulator", daemon=True).start()
    except PermissionError:
        log.info("threads not granted: working on the UI thread")
        job()


def _core() -> SimpleNamespace:
    """The modules that need numpy and manifold3d. Raises ImportError if one is missing."""
    from . import (builder, catalog, coupon, display_mesh, landing, link_sizes, mesh, parts_desk, pipeline, plan, plate,
                   print_check, project3mf, source, stl_file)
    from .bed import bed_from_settings
    from .strategies import manual, skeleton
    return SimpleNamespace(bed_from_settings=bed_from_settings, builder=builder, catalog=catalog, coupon=coupon,
                           display_mesh=display_mesh, landing=landing, link_sizes=link_sizes, manual=manual, mesh=mesh,
                           parts_desk=parts_desk, pipeline=pipeline, plan=plan, plate=plate, print_check=print_check,
                           project3mf=project3mf, skeleton=skeleton, source=source, stl_file=stl_file)


def _setup_logging(storage: Path) -> None:
    target = str(storage / LOG_NAME)
    for handler in list(log.handlers):
        if getattr(handler, "_articulator", False):
            if getattr(handler, "baseFilename", None) == target:
                return
            log.removeHandler(handler)  # left by an earlier load of the plugin in this session
    try:
        handler = logging.handlers.RotatingFileHandler(target, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS)
    except OSError:
        return
    handler._articulator = True
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


# --- values from the page ------------------------------------------------------------------

def _joint_count(value, plan_limits) -> int | None:
    if value is None:
        return None
    if not is_integer(value) or not plan_limits.MIN_JOINTS <= value <= plan_limits.MAX_JOINTS:
        raise InvalidRequest(f"The joint count must be a whole number from {plan_limits.MIN_JOINTS} "
                             f"to {plan_limits.MAX_JOINTS}, or left open.")
    return value


def _object_id(data: dict) -> int:
    object_id = data.get("object_id")
    if not is_integer(object_id):
        raise InvalidRequest("Choose an object first.")
    return object_id


def _known_type(value, limits, error: str) -> str:
    if value not in limits.JOINT_TYPES:
        raise InvalidRequest(error)
    return value


def _joint_type(value, limits, number: int) -> str | None:
    """One joint's type; None leaves it to the settings' type."""
    if value is None:
        return None
    return _known_type(value, limits, f"Joint {number} has an unknown joint type.")


def _joint_types_text(limits) -> str:
    """The error for a type that is unknown or was removed: "The joint type must be a, b or c." """
    *others, last = limits.JOINT_TYPES
    return f"The joint type must be {', '.join(others)} or {last}."


def _settings_type(value, limits) -> str:
    if value is None:
        return limits.HINGE_TYPE
    return _known_type(value, limits, _joint_types_text(limits))


def _placement(value, limits, error: str) -> str | None:
    """A placement the page offers; None leaves it to the plan (Automatic)."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in limits.PLACEMENTS:
        raise InvalidRequest(error)
    return value


def _settings(data: dict, core: SimpleNamespace, defaults: dict):
    """`defaults` gives the clearance to start from for each joint type."""
    limits = core.plan
    clearance = data.get("clearance")
    motion = data.get("motion")
    joint_type = _settings_type(data.get("joint_type"), limits)
    return limits.Settings(
        joint_count=_joint_count(data.get("joint_count"), limits),
        clearance=defaults[joint_type] if clearance is None else real_number(
            clearance, limits.MIN_CLEARANCE, limits.MAX_CLEARANCE, "The clearance", "mm"),
        motion=limits.DEFAULT_MOTION if motion is None else real_number(
            motion, limits.MIN_MOTION, limits.MAX_MOTION, "The motion", "degrees"),
        joint_type=joint_type,
        placement=_placement(data.get("placement"), limits, PLACEMENT_TEXT))


def _mode(data: dict) -> str:
    mode = data.get("mode", CHAIN_MODE)
    if mode not in KNOWN_MODES:
        raise InvalidRequest(UNKNOWN_MODE_TEXT)
    return mode


def _joint_list(data: dict, limits) -> list:
    joints = data.get("joints")
    if (not isinstance(joints, list) or len(joints) > limits.MAX_JOINTS
            or not all(isinstance(joint, dict) for joint in joints)):
        raise InvalidRequest(f"The joint list must hold 0 to {limits.MAX_JOINTS} joints.")
    return joints


def _coordinate(value, low: float, high: float, number: int) -> float:
    if not is_number_within(value, low - POINT_MARGIN, high + POINT_MARGIN):
        raise InvalidRequest(f"Joint {number} is outside the model.")
    return float(value)


def _size_names(core: SimpleNamespace, joint_type: str) -> set[str]:
    """The size names the joint type comes in."""
    if joint_type == core.plan.HINGE_TYPE:
        return {spec.name for spec in core.plan.SIZES}
    return {spec.name for spec in core.link_sizes.LINK_SIZES[joint_type]}


def _size_name(value, core: SimpleNamespace, joint_type: str, number: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value.lower() not in _size_names(core, joint_type):
        raise InvalidRequest(f"Joint {number} has an unknown size.")
    return value


def _axle_angle(value, limits, number: int) -> float | None:
    """One joint's axle angle, one of the angles the page offers; None leaves it to the settings."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in limits.AXLE_ANGLES:
        raise InvalidRequest(f"Joint {number} has an unknown axle angle.")
    return float(value)


def _requests(data: dict, core: SimpleNamespace, mesh, settings, defaults: dict) -> list:
    """The joint requests of a manual preview or create, checked against the model's footprint.

    A joint of its own type, with no clearance sent by the page, starts from that type's clearance."""
    limits = core.plan
    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    requests = []
    for number, joint in enumerate(_joint_list(data, limits), start=1):
        x = _coordinate(joint.get("x"), low[0], high[0], number)
        y = _coordinate(joint.get("y"), low[1], high[1], number)
        joint_type = _joint_type(joint.get("joint_type"), limits, number)
        size = _size_name(joint.get("size"), core, joint_type or settings.joint_type, number)
        clearance = defaults[joint_type] if joint_type is not None and data.get("clearance") is None else None
        motion = joint.get("motion")
        if motion is not None:
            motion = real_number(motion, limits.MIN_MOTION, limits.MAX_MOTION, f"Joint {number}'s motion", "degrees")
        axle_angle = _axle_angle(joint.get("axle_angle"), limits, number)
        placement = _placement(joint.get("placement"), limits, f"Joint {number} has an unknown placement.")
        requests.append(core.manual.JointRequest(x, y, size, motion, joint_type, clearance, axle_angle, placement))
    return requests


def _notch(data: dict, core: SimpleNamespace) -> int:
    notch = data.get("notch")
    last = core.coupon.LAST_NOTCH_COUNT
    if not is_integer(notch) or not MIN_NOTCH <= notch <= last:
        raise InvalidRequest(f"The notch count must be a whole number from {MIN_NOTCH} to {last}.")
    return notch


def _free_path(core: SimpleNamespace, folder: Path, name: str) -> Path:
    """A path in `folder` for `name` that does not overwrite an earlier result."""
    stem = core.project3mf.safe_file_name(name)
    candidate = folder / f"{stem}{RESULT_SUFFIX}"
    number = 1
    while candidate.exists():
        number += 1
        candidate = folder / f"{stem} {number}{RESULT_SUFFIX}"
    return candidate


class ArticulatorPage(orca.pages.PagesPluginCapabilityBase):
    """The tab: chooses an object, previews the joints and adds the articulated copy."""

    _storage_dir: Path | None = None
    _cancel = False
    _busy = False
    # (object id, mesh fingerprint) the page already has. Written from the worker, cleared from the UI
    # thread; a race only costs a duplicate send, and the tuple assignment is atomic under the GIL.
    _sent_mesh: tuple | None = None
    # key -> why no display mesh could be made, so the work is not repeated on every preview.
    # Replaced (never mutated) on refresh; the worker only adds entries.
    _mesh_failures: dict | None = None
    _desk = None  # the PartsDesk, made with the first request: it needs numpy

    def get_name(self) -> str:
        return TAB_NAME

    def get_icon(self) -> str:
        try:
            # OrcaSlicer uses the path as it is when the file exists.
            return Path(str(resources.files(f"{__package__}.ui").joinpath("icon.svg"))).as_posix()
        except Exception:  # noqa: BLE001 - a tab without an icon is fine
            return ""

    def _storage(self) -> Path:
        if self._storage_dir is None:
            self._storage_dir = Path(orca.host.plugin.storage())  # a capability callback: the plugin is known
            _setup_logging(self._storage_dir)
        return self._storage_dir

    def get_ui(self) -> str:
        try:
            self._storage()
        except Exception:  # noqa: BLE001 - resolved again on the first message
            pass
        ui = resources.files(f"{__package__}.ui")
        logo = base64.b64encode(ui.joinpath("icon.svg").read_bytes()).decode("ascii")
        page = ui.joinpath("page.html").read_text(encoding="utf-8").replace(ICON_PLACEHOLDER, logo)
        for placeholder, name in SCRIPTS.items():
            page = page.replace(placeholder, ui.joinpath(name).read_text(encoding="utf-8"))
        return page

    def _post(self, data: dict) -> None:
        try:
            self.post_message(data)
        except RuntimeError:
            pass  # the page or OrcaSlicer is closing

    def _error(self, message: str, station: int | None = None, **extra) -> None:
        self._post(error_message(message, station, **extra))

    # --- UI thread -----------------------------------------------------------------------
    def on_message(self, message) -> None:
        try:
            data = json.loads(message) if isinstance(message, str) else message
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        kind = data.get("type")
        if kind == "cancel":
            self._cancel = True
            return
        if kind == "webgl":
            self._log_webgl(data)
            return
        handlers = {"refresh": self._refresh, "landing": self._landing, "preview": self._preview, "create": self._create,
                    "coupon": self._coupon, "set_notch": self._set_notch,
                    **dict.fromkeys(("parts", "draw", "fixes"), self._ask_about_parts)}
        handler = handlers.get(kind)
        if handler is None:
            return
        try:
            storage = self._storage()
            core = _core()
        except ImportError as exc:
            self._post({"type": "unavailable", "message": (
                f"Articulator could not load a required library ({exc.name or exc}). "
                "Reinstall the plugin to restore it.")})
            return
        except Exception as exc:  # noqa: BLE001 - reported on the page
            log.exception("could not start")
            self._error(f"Could not start: {exc}")
            return
        # An answer to a preview carries its seq, so the page can tell an outdated one.
        answer = {"seq": data["seq"]} if "seq" in data else {}
        try:
            handler(data, core, storage)
        except InvalidRequest as exc:
            self._error(str(exc), **answer)
        except core.source.ObjectGone:
            self._error(GONE_TEXT, **answer)
        except Exception as exc:  # noqa: BLE001 - never let a bad request kill the callback
            log.exception("%s failed", kind)
            self._error(*_failure(core, exc), **answer)

    def _log_webgl(self, data: dict) -> None:
        """Records whether the page could start WebGL, so a bug report says why the view fell back."""
        renderer = str(data.get("renderer", ""))[:MAX_RENDERER_CHARS]
        log.info("webgl available=%s renderer=%s", data.get("available") is True, renderer)

    def _stored(self, storage: Path) -> dict:
        """The measured values on disk; an unreadable file counts as nothing measured."""
        try:
            stored = json.loads((storage / MEASURED_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return stored if isinstance(stored, dict) else {}

    def _store(self, storage: Path, **changes) -> None:
        """Writes the changes over what is stored, so setting one value never loses another."""
        stored = {**self._stored(storage), **changes}
        (storage / MEASURED_FILE).write_text(json.dumps(stored), encoding="utf-8")

    def _valid_notch(self, notch, core: SimpleNamespace) -> int | None:
        try:
            return _notch({"notch": notch}, core)
        except InvalidRequest:
            return None

    def _stored_notch(self, core: SimpleNamespace, storage: Path) -> int | None:
        return self._valid_notch(self._stored(storage).get(NOTCH_KEY), core)

    def _clearance(self, core: SimpleNamespace, storage: Path) -> tuple[float, bool]:
        """The clearance to start from and whether the user measured it."""
        notch = self._stored_notch(core, storage)
        if notch is None:
            return core.plan.DEFAULT_CLEARANCE, False
        return core.coupon.clearance_for_notch(notch), True

    def _default_clearances(self, core: SimpleNamespace, storage: Path) -> dict:
        """The clearance each joint type starts from: the vertical hinge's measured one, else the default.

        The horizontal hinge and the ball joint have no test print of their own yet."""
        hinge = self._clearance(core, storage)[0]
        return {joint_type: hinge if joint_type == core.plan.HINGE_TYPE else core.plan.DEFAULT_CLEARANCE
                for joint_type in core.plan.JOINT_TYPES}

    def _post_clearance(self, core: SimpleNamespace, storage: Path) -> None:
        value, measured = self._clearance(core, storage)
        self._post({"type": "clearance", "value": value, "measured": measured})

    def _refresh(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        self._sent_mesh = None  # the page asks on load, so it has no mesh yet
        self._mesh_failures = {}
        infos = core.source.list_objects()
        bed = core.bed_from_settings(*core.source.bed_settings())
        plate_space = [(info.name, info.footprint) for info in infos]
        objects = [{"object_id": info.object_id, "name": info.name, "size": list(info.size), "footprint": list(info.footprint),
                    "copy_meets": self._copy_meets(core, info, bed, plate_space)} for info in infos]
        self._post({"type": "objects", "objects": objects})
        self._post_clearance(core, storage)
        settings = core.source.print_settings(core.print_check.KEYS)
        self._post({"type": "print_check", "notes": core.print_check.setting_notes(settings)})

    @staticmethod
    def _copy_meets(core: SimpleNamespace, info, bed, plate_space: list) -> list[str]:
        """The objects a copy of this one would land on, centered on the bed as OrcaSlicer puts it; none without a bed."""
        if bed is None:
            return []
        middle = bed.middle
        return core.landing.names_met(core.landing.centered_on(info.footprint, (float(middle[0]), float(middle[1]))),
                                      plate_space)

    def _landing(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        """Whether the file sent to the plate has arrived, and which objects it sits on. The page asks again
        while it has not, because OrcaSlicer loads it after the send returns."""
        path = str(data.get("path", ""))
        answer = {"type": "landing", "path": path, "found": False, "meets": []}
        if core.source.has_object_from(path):
            loaded, others = core.source.split_by_file(path)
            plate_space = [(info.name, info.footprint) for info in others]
            met = [name for info in loaded for name in core.landing.names_met(info.footprint, plate_space)]
            answer.update(found=True, meets=list(dict.fromkeys(met)))
        self._post(answer)

    def _set_notch(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        self._store(storage, **{NOTCH_KEY: _notch(data, core)})
        self._post_clearance(core, storage)

    def _read_source(self, core: SimpleNamespace, object_id: int):
        source = core.source.read_object(object_id)
        if len(source.mesh.triangles) == 0:
            raise InvalidRequest(NO_PARTS_TEXT)
        return source

    def _read_request(self, data: dict, core: SimpleNamespace, storage: Path):
        """(source model, settings, strategy) for a preview or create; the strategy is None for the
        chain mode. Raises InvalidRequest or ObjectGone."""
        object_id = _object_id(data)
        mode = _mode(data)
        defaults = self._default_clearances(core, storage)
        settings = _settings(data, core, defaults)
        source = self._read_source(core, object_id)
        if mode == MANUAL_MODE:
            return source, settings, core.manual.ManualStrategy(_requests(data, core, source.mesh, settings, defaults))
        if mode == SKELETON_MODE:
            return source, settings, core.skeleton.SkeletonStrategy()
        return source, settings, None

    def _preview(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        if self._busy:
            return
        if _mode(data) == PARTS_MODE:
            self._ask_about_parts(data, core, storage)
            return
        source, settings, strategy = self._read_request(data, core, storage)
        self._parts_desk(core).outdate(data["type"])
        seq, object_id = data.get("seq"), _object_id(data)
        _start_thread(lambda: self._plan_only(core, source, settings, seq, object_id, strategy))

    def _create(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        if self._busy:
            return
        if _mode(data) == PARTS_MODE:
            self._create_from_parts(data, core, storage)
            return
        source, settings, strategy = self._read_request(data, core, storage)
        self._parts_desk(core).outdate(data["type"])
        seq = data.get("seq")

        def plan_and_post():
            return source.mesh, self._plan_and_post(core, source, settings, seq, strategy)
        self._start_build(lambda: self._build(core, source.name, storage / OUTPUT_FOLDER, plan_and_post))

    def _start_build(self, build) -> None:
        self._busy, self._cancel = True, False
        _start_thread(lambda: self._run_job(build))

    # The messages of the flexible parts editor; parts_desk.py answers them.
    def _parts_desk(self, core: SimpleNamespace):
        if self._desk is None:
            self._desk = core.parts_desk.PartsDesk()
        return self._desk

    def _read_parts_question(self, data: dict, core: SimpleNamespace, storage: Path):
        """The question for the desk, or None when it was refused, which the page is told with the object's
        fingerprint, so it knows which parts to ask for again."""
        object_id = _object_id(data)
        source = self._read_source(core, object_id)
        names = core.parts_desk.names_for(data, object_id, source.mesh)
        try:
            core.parts_desk.check_shape(data, data["type"], names)
            defaults = self._default_clearances(core, storage)
            # Where a joint sits and how many there are follow from the part, so these two are not even read.
            settings = _settings({**data, "joint_count": None, "placement": None}, core, defaults)
            context = core.parts_desk.Context(core, source, settings, {} if data.get("clearance") is not None else defaults,
                                              core.bed_from_settings(*core.source.bed_settings()))
            return self._parts_desk(core).read(data, data["type"], names, context)
        except InvalidRequest as problem:
            self._post({**core.parts_desk.refusal(problem), **names})
            return None

    def _ask_about_parts(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        question = self._read_parts_question(data, core, storage)
        if question is not None:
            _start_thread(lambda: self._answer_about_parts(core, question))

    def _create_from_parts(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        question = self._read_parts_question(data, core, storage)
        if question is None:
            return
        desk = self._parts_desk(core)

        def build() -> dict | None:
            outcome = self._build(core, question.context.source.name, storage / OUTPUT_FOLDER,
                                  lambda: desk.plan_for_create(question, self._post, lambda: not self._cancel))
            return None if outcome is None else {**outcome, **question.names}
        self._start_build(build)

    def _coupon(self, data: dict, core: SimpleNamespace, storage: Path) -> None:
        if self._busy:
            return
        self._busy, self._cancel = True, False
        _start_thread(lambda: self._run_job(lambda: self._make_coupon(core, storage / OUTPUT_FOLDER)))

    # --- worker threads: no model and no storage calls -------------------------------------
    def _plan_and_post(self, core: SimpleNamespace, source, settings, seq, strategy=None):
        plan = core.pipeline.preview(source.mesh, settings, strategy)
        self._post(plan_message(core, plan, outline_of(core, source.mesh), notices_about(source), seq))
        return plan

    def _post_mesh(self, core: SimpleNamespace, source, object_id: int, seq) -> None:
        """Sends the object's display mesh unless the page already has this object in this place.

        When no mesh can be made, the reason goes out instead, with empty lists; the failure is
        remembered per key, so the mesh is not simplified again on every preview."""
        key = (object_id, core.display_mesh.fingerprint(source.mesh))
        if key == self._sent_mesh:
            return
        if self._mesh_failures is None:
            self._mesh_failures = {}
        reason = self._mesh_failures.get(key)
        positions, indices = [], []
        if reason is None:
            positions, indices, reason = core.display_mesh.display_mesh_or_reason(source.mesh)
            if reason is not None:
                log.info("no display mesh for object %s: %s", object_id, reason)
                self._mesh_failures[key] = reason
        self._sent_mesh = key
        message = {"type": "mesh", "object_id": object_id, "seq": seq, "positions": positions, "indices": indices}
        if reason is not None:
            message["reason"] = reason
        self._post(message)

    def _plan_only(self, core: SimpleNamespace, source, settings, seq, object_id: int, strategy=None) -> None:
        try:
            self._plan_and_post(core, source, settings, seq, strategy)
        except Exception as exc:  # noqa: BLE001 - reported on the page
            log.exception("preview failed")
            self._error(*_failure(core, exc), seq=seq)
            return
        self._try_to_post_mesh(core, source, object_id, seq)

    def _answer_about_parts(self, core: SimpleNamespace, question) -> None:
        self._parts_desk(core).answer(question, self._post)
        names = question.names
        self._try_to_post_mesh(core, question.context.source, names["object_id"], names.get("seq"))

    def _try_to_post_mesh(self, core: SimpleNamespace, source, object_id: int, seq) -> None:
        try:
            self._post_mesh(core, source, object_id, seq)
        except Exception:  # noqa: BLE001 - the plan is good; the page keeps its top view
            log.exception("display mesh failed")

    def _run_job(self, job) -> None:
        """Runs a create or clearance-test job and posts the message it returns.

        The tab stops being busy before that message goes out: the page answers `done` and
        `error` with a new preview, which a busy tab would ignore."""
        try:
            outcome = job()
        finally:
            self._busy = False
        if outcome is not None:
            self._post(outcome)

    def _build(self, core: SimpleNamespace, source_name: str, out_folder: Path, plan_and_post) -> dict | None:
        """The outcome message of a create, or None when the plan's stops already told the page.
        `plan_and_post` gives the mesh to build on and its plan."""
        plan = None
        try:
            mesh, plan = plan_and_post()
            if plan.stops:
                return None
            if plan.rejected:
                return error_message(REJECTED_TEXT)
            links = core.pipeline.create(mesh, plan, self._report_progress)
            name = source_name + ARTICULATED_SUFFIX
            path = core.stl_file.write_stl(_free_path(core, out_folder, name), name, links)
            return self._finish(core, path, name)
        except core.builder.Cancelled:
            return error_message(CANCELED_TEXT, canceled=True)
        except InvalidRequest as problem:
            return error_message(str(problem))
        except Exception as exc:  # noqa: BLE001 - reported on the page
            log.exception("create failed")
            return error_message(*_failure(core, exc, plan))

    def _make_coupon(self, core: SimpleNamespace, out_folder: Path) -> dict:
        try:
            links = core.coupon.make_coupon()
            path = core.stl_file.write_stl(_free_path(core, out_folder, COUPON_NAME), COUPON_NAME, links)
            return self._finish(core, path, COUPON_NAME)
        except Exception as exc:  # noqa: BLE001 - reported on the page
            log.exception("clearance test failed")
            return error_message(f"The clearance test could not be made: {exc}")

    def _report_progress(self, done: int, total: int) -> bool:
        self._post({"type": "progress", "done": done, "total": total})
        return not self._cancel

    def _finish(self, core: SimpleNamespace, path: Path, name: str) -> dict:
        """Sends the saved file to the plate; returns the `done` message."""
        added = core.plate.add_to_plate([path])
        log.info("add to plate: %s -> %s (%s)", path, added, core.plate.last_note)
        return {"type": "done", "added": bool(added), "path": str(path), "name": name}


@orca.plugin
class ArticulatorPlugin(orca.base):
    def register_capabilities(self):
        orca.request_permissions(threading=True)
        orca.register_capability(ArticulatorPage)
