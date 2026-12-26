// SPDX-License-Identifier: GPL-3.0-or-later
// The flexible parts editor on the page: the parts on the model with their handles, the parts list and the selected
// part's controls. What the user chose lives in parts_state.js and the geometry in parts_shape.js. The page gives
// `host` what the editor needs of it, so the two views (3D and Top) are used in the same way.
(function () {

const Shape = window.PartsShape, State = window.PartsState;
const CLICK_PX = 6;  // a press that moves less is a click
const DRAG_PX = 3;  // a held handle moves only after this much, so a press alone changes nothing
const SNAP_PX = 12;  // how far beside the model a press still picks a part
const HANDLE_REACH_PX = 16;  // half of the handle's 32 px hit area
const HANDLE_GAP_MM = 3;  // between the body and its handle
const NUMBER_GAP_MM = 1;
const SLOW_PREVIEW_MS = 700;  // a quicker preview shows no progress line
const SLOW_PARTS_MS = 1500;  // then the first reading of the parts says why it takes long
const HANDLE_KEYS = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1};  // mm
const FAST_KEY_STEP = 5;
const WHOLE_MM_FROM = 10;  // shorter lengths are told with one decimal
const TIP_WIDTH_PX = 210, TIP_GAP_PX = 12, TIP_HEIGHT_PX = 30;
const HATCH_MM = 3.2;  // as in the 3D view (viewer.js)
const DRAW_STEP_MM = 1;  // between two points of a drawn path
const FALLBACK_MAX_POINTS = 2000;
const HOME_VIEW = {yaw: -0.3, pitch: 0.79};  // radians; from the front and above, as in the prototype
const EMPTY_MAP = {data: new Uint8Array(4).fill(Shape.NO_PART), width: 1, height: 1, cell: 1, origin: [0, 0]};

const HINGE = "vertical_hinge", HORIZONTAL_HINGE = "horizontal_hinge";
// A plan would be about parts the page does not have at this scale.
const WAITS_WITHOUT_PLAN = [State.WAITS_FOR_SCALE, State.WAITS_FOR_LOST];
const READING_PARTS = "Reading the parts…";
const READING_SLOWLY = "Reading the parts of the model. A large model takes a few seconds.";
const NO_ROOM_NOTE = "No room for joints here: cuts must keep away from where parts meet.";
const HINT_3D = "Click a part on the model or in the list. Drag the model to turn it.";
const HINT_TOP = "Click a part on the model or in the list. Drag the view to move it.";
const NO_PARTS_HINT = "This shape has no part that can bend. Draw one where it should bend.";
const CHOOSE_FLEXIBLE = "Make at least one part flexible.";
const CHECKING = "Checking the joints…";
const DRAW_HINT = "Drag along the model where it should bend. Esc stops drawing.";
const READING_PATH = "Reading the path…";
const EDIT_JOINTS_HINT = "Click a joint to choose it. Drag one to move it.";
const PLACE_HINT = "Click the part to choose where to split it.";
const SPLIT_OUTSIDE = "Click a flexible piece of the part to split it.";
const SPLIT_SIDES = 3;  // a split leaves two stretches and a rigid middle, each as long as the shortest stretch
const SPACING_LABELS = [["tight", "Tight"], ["normal", "Normal"], ["loose", "Loose"]];
const CENTERED = "centered";
const PINNED_TEXT = "Moved by you", MOVED_TEXT = "Moved to fit", PLACED_TEXT = "Placed", SKIPPED_TEXT = "Skipped";
const END_NAMES = ["Start", "End"];

const inMm = value => String(value < WHOLE_MM_FROM ? Math.round(value * 10) / 10 : Math.round(value));
const sizeText = size => size.map(value => Math.round(value)).join(" × ");
const percent = value => `${Math.round(value * 10) / 10}%`;
const jointCount = count => count === 0 ? "no joint" : `${count} ${count === 1 ? "joint" : "joints"}`;
const byClass = (name, isOn, extra) => isOn ? `${name} ${extra}` : name;

function createPartsEditor(host) {
  const {$, el, svg} = host;
  const state = State.createPartsState();
  const spacingButtons = SPACING_LABELS.map(([name, text]) => Object.assign(el("button", "seg", text), {onclick: () => chooseSpacing(name)}));
  const handles = [];  // two per stretch of the selected part: {element, index, end, x, y, covered}
  let map = EMPTY_MAP, mapKey = "";
  let hovered = null;  // a part's number
  let press = null;  // a handle being held: {pointer offset, where it began, moved}
  let turning = null;  // a press on the top view
  let jointPress = null;  // a press on a joint in Edit joints: {number, startX, startY, moved}
  let drawingMode = false, ink = null;  // Draw a part, and the path's screen points while the pointer is down
  let inkLeft = [];  // the last path's screen points, shown until the plugin answers
  let askedAt = 0, progress = "";  // of the preview under way
  let partsAskedAt = 0;
  let scaleAsked = null;  // a larger scale offered by the plugin, waiting for the user's yes
  const numberTags = [], listButtons = [];

  const isReady = () => state.object() !== null;
  const rowOf = number => { const row = state.parts().findIndex(part => part.number === number); return row < 0 ? null : row; };
  const canEdit = () => isReady() && !host.isLocked();

  // --- words ---

  function summary(number) {
    if (!state.roomForJoints(state.part(number))) return "no room";
    const found = state.jointsOf(number);
    if (!found) return "rigid";
    if (!found.known) return "checking…";
    const count = found.joints.length;
    return count > 1 ? `${jointCount(count)}, every ${inMm(found.spacing)} mm` : jointCount(count);
  }

  const shortSummary = number => summary(number).split(",")[0];

  function totalText() {
    if (!isReady()) return "";
    const total = state.parts().reduce((sum, part) => sum + (state.jointsOf(part.number)?.joints.length || 0), 0);
    return total ? jointCount(total) : "No joints";
  }

  // Why Create waits as far as the choices say; the page adds what the plan says.
  function waitReason() {
    const waits = state.waitsFor();
    if (waits === State.WAITS_FOR_PARTS) return READING_PARTS;
    if (waits === State.WAITS_FOR_DRAG) return CHECKING;
    if (waits === State.WAITS_FOR_SCALE) return `Reading the parts at ${percent(state.scale())}…`;
    if (waits === State.WAITS_FOR_FLEXIBLE) return state.parts().length ? CHOOSE_FLEXIBLE : NO_PARTS_HINT;
    if (waits === State.WAITS_FOR_SKIPPED) return `Part ${state.allSkipped()}: every joint is skipped. Bring one back or make the part rigid.`;
    if (waits === State.WAITS_FOR_LOST) return lostText(state.lostPart());
    return null;
  }

  const lostText = ({number, reason}) => `Part ${number} does not work at ${percent(state.scale())}: ${reason} Delete it or change the scale.`;

  // --- what is asked of the plugin ---

  // Asks for the parts when they are not known at this scale, then for drawn paths at this scale, else for a plan.
  function ask(seq) {
    progress = "";
    askedAt = host.now();
    if (!isReady() || state.needsParts()) {
      if (!state.isAsking("parts")) { partsAskedAt = host.now(); host.later(host.refresh, SLOW_PARTS_MS); }
      host.post(state.partsRequest(isReady() ? state.objectId() : host.objectId(), seq));
      return;
    }
    const again = state.drawRequests(host.nextSeq);
    for (const request of again) host.post(request);
    if (!again.length && !WAITS_WITHOUT_PLAN.includes(state.waitsFor())) host.post(state.planRequest("preview", seq));
  }

  function askForFixes() {
    const request = canEdit() ? state.fixesRequest(host.nextSeq()) : null;
    if (request) host.post(request);
  }

  // Takes an answer and says what it was good for (see parts_state.js).
  function take(message) {
    const outcome = state.take(message);
    if (outcome === "fresh") { hovered = null; scaleAsked = null; }
    if (outcome === "changed") forget();
    if (outcome === "drawn" || outcome === "refused") inkLeft = [];
    if (outcome === "drawn" && message.part && state.selected() === message.number) drawingMode = false;
    if (outcome === "planning") {
      if (host.now() - askedAt >= SLOW_PREVIEW_MS) progress = `Planning joints: ${message.done} of ${message.total}`;
    } else if (outcome && outcome !== "fixes") progress = "";
    return outcome;
  }

  // The map is made again only when the parts shown are others or measured otherwise.
  function currentMap() {
    if (!isReady()) return EMPTY_MAP;
    const parts = state.parts(), key = parts.map(part => `${part.number}:${part.profile_step}:${part.drawn}`).join(",");
    if (key !== mapKey) { map = partMapOf(state.object(), parts); mapKey = key; }
    return map;
  }

  function partMapOf({size, center, scale}, parts) {
    const shrink = 100 / scale;  // the sizes are those of the larger model, the map is of the object on the plate
    const reach = [size[0] * shrink / 2, size[1] * shrink / 2];
    return Shape.partMap(parts, {low: [center[0] - reach[0], center[1] - reach[1]], high: [center[0] + reach[0], center[1] + reach[1]]});
  }

  function forget() {
    state.drop();
    map = EMPTY_MAP;
    mapKey = "";
    hovered = press = turning = jointPress = ink = scaleAsked = null;
    drawingMode = false;
    inkLeft = [];
    progress = "";
  }

  // --- what the user does ---

  // Runs a change; a change that did something is drawn and planned.
  function edit(apply) {
    if (!canEdit() || state.grabbed() || !apply()) return;
    progress = "";
    scaleAsked = null;
    host.edited();
  }

  function select(number) {
    if (number === state.selected()) return;
    state.select(number);
    scaleAsked = null;
    host.refresh();
    askForFixes();
  }

  const onSelected = apply => () => { const number = state.selected(); if (number !== null) edit(() => apply(number)); };
  const undo = () => edit(state.undo), redo = () => edit(state.redo);

  // The part under a screen point and the place along it, or just beside the model the nearest one, so that a
  // thin end can be hit: {number, distance}, or null.
  function spotAt(x, y) {
    const point = view().hit(x, y);
    if (point) {
      const row = Shape.rowInMap(currentMap(), point[0], point[1]);
      if (row === null) return null;
      const part = state.parts()[row];
      return {number: part.number, distance: Shape.distanceNear(part, point[0], point[1])};
    }
    const {project, height} = screen(), near = Shape.nearestPart(state.parts(), project, height / 2, x, y, SNAP_PX);
    return near && {number: near.number, distance: Shape.nearestDistance(near, project, height / 2, x, y)};
  }

  const partAt = (x, y) => spotAt(x, y)?.number ?? null;

  // The top view is drawn at the plan's scale, around the middle of the footprint; the parts are in object mm.
  function topScale() {
    const factor = host.topScale(), [cx, cy] = state.object().center;
    return {factor, toResult: (x, y) => [cx + (x - cx) * factor, cy + (y - cy) * factor],
      toObject: (x, y) => [cx + (x - cx) / factor, cy + (y - cy) / factor]};
  }

  // The open view, in object mm.
  function view() {
    const raw = host.view();
    if (host.in3d()) return raw;
    const {toResult, toObject} = topScale();
    return {hit: (x, y) => { const point = raw.hit(x, y); return point && toObject(point[0], point[1]); },
      projector: () => { const project = raw.projector(); return (x, y, z) => project(...toResult(x, y), z); },
      isCovered: raw.isCovered};
  }

  function screen() {
    const {size, center, scale} = state.object();
    return {project: view().projector(), low: center[2], height: size[2] * 100 / scale};
  }

  // A click selects; on the selected part it chooses the place for Split here, or in Edit joints a joint.
  function click(x, y) {
    hideTip();
    if (!isReady() || state.grabbed() || drawingMode) return;
    const spot = spotAt(x, y);
    if (!spot || spot.number !== state.selected()) { select(spot ? spot.number : null); return; }
    if (state.editingJoints()) state.chooseJoint(spot.number, spot.distance);
    else state.choosePlace(spot.number, spot.distance);
    host.refresh();
  }

  function hover(event) {
    if (jointPress) { moveJoint(event); return; }
    if (ink) { addInk(event); return; }
    if (drawingMode && event.currentTarget) event.currentTarget.style.cursor = "crosshair";
    if (!host.isActive() || !isReady() || event.buttons || state.grabbed() || drawingMode) { hideTip(); return; }
    const number = partAt(event.clientX, event.clientY);
    event.currentTarget.style.cursor = number === null ? "grab" : "pointer";
    showTip(number, event);
    setHovered(number);
  }

  function setHovered(number) {
    if (number === hovered) return;
    hovered = number;
    host.drawHover(number === null ? null : rowOf(number));
  }

  function leave() {
    hideTip();
    if (host.isActive()) setHovered(null);
  }

  function showTip(number, event) {
    const tip = $("partTip"), box = $("partsOverlay").getBoundingClientRect();
    tip.hidden = number === null;
    if (number === null) return;
    tip.textContent = `Part ${number}: ${summary(number)}`;
    tip.style.left = `${Math.max(0, Math.min(event.clientX - box.left + TIP_GAP_PX, box.width - TIP_WIDTH_PX))}px`;
    tip.style.top = `${Math.max(0, event.clientY - box.top - TIP_GAP_PX - TIP_HEIGHT_PX)}px`;
  }

  function hideTip() { $("partTip").hidden = true; }

  // --- a press on the model: a joint in Edit joints, a path in Draw a part, else the view turns ---

  // Says whether the press is the editor's; the view then neither turns nor clicks.
  function pressModel(event) {
    if (!host.isActive() || event.button > 0 || !canEdit()) return false;
    if (drawingMode) { startInk(event); return true; }
    const number = state.selected();
    if (number === null || !state.editingJoints()) return false;
    const spot = spotAt(event.clientX, event.clientY);
    if (!spot || spot.number !== number || !state.grabJoint(number, spot.distance)) return false;
    jointPress = {number, startX: event.clientX, startY: event.clientY, moved: false};
    capture(event);
    hideTip();
    host.refresh();
    return true;
  }

  function capture(event) {
    try { host.viewElement().setPointerCapture(event.pointerId); } catch (error) { /* the pointer is already gone */ }
  }

  function moveJoint(event) {
    if (Math.hypot(event.clientX - jointPress.startX, event.clientY - jointPress.startY) >= DRAG_PX) jointPress.moved = true;
    if (!jointPress.moved) return;
    const {project, low, height} = screen();
    state.dragJoint(Shape.nearestDistance(state.part(jointPress.number), project, low + height / 2, event.clientX, event.clientY));
    host.refresh();
  }

  // A press that did not move is a click on the joint, which taking it has chosen already.
  function releaseModel(event) {
    if (ink) { finishInk(event); return true; }
    if (!jointPress) return false;
    jointPress = null;
    if (state.release()) { progress = ""; host.edited(); } else host.refresh();
    return true;
  }

  // --- Draw a part ---

  function setDrawing(on) {
    drawingMode = on && canEdit();
    ink = null;
    if (drawingMode) { state.select(null); state.clearRefusal(); }
    host.refresh();
  }

  function startInk(event) {
    ink = {screen: [], points: []};
    capture(event);
    hideTip();
    addInk(event);
  }

  // The path keeps a point once the pointer is a millimeter on, and only points on the model.
  function addInk(event) {
    const point = view().hit(event.clientX, event.clientY);
    if (!point) return;
    const last = ink.points[ink.points.length - 1];
    if (last && Math.hypot(point[0] - last[0], point[1] - last[1]) < DRAW_STEP_MM) return;
    ink.points.push([point[0], point[1]]);
    ink.screen.push([event.clientX, event.clientY]);
    drawInk(ink.screen);
  }

  function finishInk(event) {
    addInk(event);
    const {points, screen: drawn} = ink;
    ink = null;
    if (points.length < 2) { drawInk([]); return; }
    const request = state.drawRequest(host.nextSeq(), thinned(points));
    if (!request) { drawInk([]); return; }
    inkLeft = drawn;
    host.post(request);
    host.refresh();
  }

  function thinned(points) {
    const most = state.object().limits.drawn_path?.max_points || FALLBACK_MAX_POINTS;
    if (points.length <= most) return points;
    const every = Math.ceil(points.length / most);
    return points.filter((_, i) => i % every === 0 || i === points.length - 1);
  }

  function drawInk(screenPoints) {
    const box = $("partsOverlay").getBoundingClientRect(), line = $("partInk");
    line.replaceChildren();
    if (screenPoints.length < 2) return;
    line.appendChild(svg("polyline", {points: screenPoints.map(([x, y]) => `${x - box.left},${y - box.top}`).join(" ")}));
  }

  // --- the top view: a press turns into a move of the view, or stays a click ---

  function pressTop(event) {
    if (!host.isActive() || event.button > 0) return;
    if (pressModel(event)) return;
    turning = {startX: event.clientX, startY: event.clientY, x: event.clientX, y: event.clientY, moved: false};
    hideTip();
    $("preview").setPointerCapture(event.pointerId);
  }

  function moveTop(event) {
    if (!turning) { hover(event); return; }
    if (Math.hypot(event.clientX - turning.startX, event.clientY - turning.startY) >= CLICK_PX) turning.moved = true;
    if (!turning.moved) return;
    host.panTop(turning, event);
    Object.assign(turning, {x: event.clientX, y: event.clientY});
  }

  function releaseTop(event) {
    if (releaseModel(event)) return;
    const finished = turning;
    turning = null;
    if (finished && !finished.moved) click(event.clientX, event.clientY);
  }

  // --- the handles: two for each stretch of the selected part ---

  function handlePlace(part, distance, low) {
    const {x, y, dx, dy} = Shape.placeAt(part, distance), reach = (Shape.halfWidthAt(part, distance) + HANDLE_GAP_MM) * Shape.handleSide(part);
    return [x - dy * reach, y + dx * reach, low + Shape.heightAt(part, distance) / 2];
  }

  // Handles show for a flexible selected part, but not in Edit joints, where its joints are dragged instead.
  function editedPart() {
    const number = state.selected();
    return number !== null && state.choice(number).flexible && !state.editingJoints() && !drawingMode ? number : null;
  }

  // The first pair are the page's own elements; more stretches get more.
  function handleAt(slot) {
    while (handles.length <= slot) {
      const index = Math.floor(handles.length / 2), end = handles.length % 2;
      const element = handles.length < 2 ? $(["partStart", "partEnd"][end]) : el("div", "handle");
      if (handles.length >= 2) {
        Object.assign(element, {tabIndex: 0});
        element.setAttribute("role", "slider");
        element.setAttribute("tabindex", "0");
        $("partsOverlay").appendChild(element);
      }
      const handle = {element, index, end, x: NaN, y: NaN, covered: false};
      wireHandle(handle);
      handles.push(handle);
    }
    return handles[slot];
  }

  function placeHandles(box) {
    const number = editedPart(), stretches = number === null ? [] : state.choice(number).stretches;
    for (let slot = 0; slot < Math.max(handles.length, 2 * stretches.length, 2); slot++) {
      const handle = handleAt(slot), shown = slot < 2 * stretches.length;
      handle.element.hidden = !shown;
      if (shown) placeHandle(handle, number, stretches, box);
    }
  }

  function placeHandle(handle, number, stretches, box) {
    const part = state.part(number), distance = stretches[handle.index][handle.end], {project, low} = screen();
    const place = handlePlace(part, distance, low), spot = project(...place), {element} = handle;
    handle.x = spot.x;
    handle.y = spot.y;
    handle.covered = view().isCovered(place);
    element.hidden = !spot.visible;
    element.className = byClass(byClass("handle", handle.covered, "covered"), press !== null && press.handle === handle, "held");
    element.style.left = `${spot.x - box.left}px`;
    element.style.top = `${spot.y - box.top}px`;
    const limits = state.handleLimits(number, handle.index, handle.end);
    for (const [name, value] of [["aria-valuemin", limits.low], ["aria-valuemax", limits.high], ["aria-valuenow", distance]]) {
      element.setAttribute(name, String(Math.round(value)));
    }
    const stretch = stretches.length > 1 ? ` ${handle.index + 1}` : "";
    element.setAttribute("aria-label", `${END_NAMES[handle.end]} of the flexible stretch${stretch}`);
    element.setAttribute("aria-valuetext", `${inMm(distance)} mm along part ${number}`);
    element.setAttribute("aria-disabled", String(host.isLocked()));
  }

  // The centerline's own point is dragged, so the handle beside it neither jumps nor lags when it is taken. A press
  // with another button, or on a handle behind the model, is the view's: it turns or pans as if the handle were not there.
  function pressHandle(event) {
    const number = editedPart();
    event.stopPropagation();
    if (press) return;
    const taken = event.button === 0 && canEdit() && number !== null
      ? State.chooseHandle(handles.filter(handle => !handle.element.hidden), event.clientX, event.clientY, HANDLE_REACH_PX) : null;
    if (!taken || taken.covered) { passToView(event); return; }
    event.preventDefault();
    const handle = handles.find(each => each.index === taken.index && each.end === taken.end);
    const part = state.part(number), {project, low, height} = screen();
    const at = Shape.placeAt(part, state.choice(number).stretches[handle.index][handle.end]), center = project(at.x, at.y, low + height / 2);
    press = {handle, number, startX: event.clientX, startY: event.clientY, moved: false,
      offsetX: center.x - event.clientX, offsetY: center.y - event.clientY};
    handle.element.setPointerCapture(event.pointerId);
    handle.element.focus({preventScroll: true});
    hideTip();
    state.grab(number, handle.index, handle.end);
    host.refresh();
  }

  function passToView(event) {
    event.preventDefault();
    host.viewElement().dispatchEvent(new PointerEvent("pointerdown", event));
  }

  function moveHandle(event) {
    if (!press) return;
    if (Math.hypot(event.clientX - press.startX, event.clientY - press.startY) >= DRAG_PX) press.moved = true;
    if (!press.moved) return;
    const {project, low, height} = screen();
    state.drag(Shape.nearestDistance(state.part(press.number), project, low + height / 2, event.clientX + press.offsetX, event.clientY + press.offsetY));
    host.refresh();
  }

  function releaseHandle() {
    if (!press) return;
    press = null;
    if (state.release()) { progress = ""; host.edited(); } else host.refresh();
  }

  function handleKey(event, handle) {
    const direction = HANDLE_KEYS[event.key], number = editedPart();
    if (!direction || number === null || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    edit(() => state.stepHandle(number, handle.index, handle.end, direction * (event.shiftKey ? FAST_KEY_STEP : 1)));
  }

  // --- drawing on the model ---

  const looks = () => state.parts().map(part => state.lookOf(part.number));

  function paint3d(viewer) {
    const parts = isReady() ? state.parts() : [];
    viewer.setParts({map: currentMap(), strips: Shape.stripData(parts, isReady() ? looks() : []), selected: rowOfSelected(),
      hovered: hovered === null ? null : rowOf(hovered)});
  }

  const rowOfSelected = () => state.selected() === null || !isReady() ? null : rowOf(state.selected());

  const points = polygon => polygon.map(([x, y]) => `${x},${-y}`).join(" ");  // the plate's Y points up, the page's down

  // The same as the 3D view's colors, drawn over the silhouette the page has put in `box` and clipped to it.
  function drawTop(box, outlinePath) {
    if (!isReady()) return;
    box.appendChild(topPatterns(outlinePath));
    const all = svg("g", {"clip-path": "url(#partsOutline)"}), {factor} = topScale(), [cx, cy] = state.object().center;
    // The page's y points down, so the middle is at (cx, -cy) there.
    const scaled = svg("g", {transform: `matrix(${factor},0,0,${factor},${cx * (1 - factor)},${-cy * (1 - factor)})`});
    state.parts().forEach(part => scaled.appendChild(topPart(part, state.lookOf(part.number))));
    all.appendChild(scaled);
    box.appendChild(all);
  }

  function topPatterns(outlinePath) {
    const defs = svg("defs", {}), clip = svg("clipPath", {id: "partsOutline"});
    clip.appendChild(svg("path", {d: outlinePath, "clip-rule": "evenodd"}));
    const hatch = svg("pattern", {id: "partsHatch", width: HATCH_MM, height: HATCH_MM, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
    hatch.appendChild(svg("rect", {"class": "hatchline", width: HATCH_MM * 0.38, height: HATCH_MM}));
    defs.appendChild(clip);
    defs.appendChild(hatch);
    return defs;
  }

  function topPart(part, look) {
    const selected = state.selected(), dimmed = selected !== null && selected !== part.number;
    const group = svg("g", {"class": byClass("part", dimmed, "dimmed")}), own = Shape.ownRange(part);
    const band = (name, range) => group.appendChild(svg("polygon", {"class": name, points: points(Shape.bandOutline(part, range))}));
    const line = (name, distance) => {
      const [[x1, y1], [x2, y2]] = Shape.crossLine(part, distance);
      group.appendChild(svg("line", {"class": name, x1, y1: -y1, x2, y2: -y2}));
    };
    for (const range of Shape.cutRanges(look.flexible, own)) band("flexible", range);
    for (const range of Shape.cutRanges(look.hatched, own)) band("hatched", range);
    for (const distance of look.faint) line("stripe faint", distance);
    for (const distance of look.stripes) line("stripe", distance);
    for (const distance of look.marks) line("mark", distance);
    for (const distance of look.ends) line("end", distance);
    if (part.number === hovered) band("hovered", own);
    return group;
  }

  // Runs after every frame, so the numbers and handles follow the model.
  function place() {
    $("partsOverlay").hidden = !host.isActive() || !host.isViewShown();
    if ($("partsOverlay").hidden) return;
    const box = $("partsOverlay").getBoundingClientRect();
    placeNumbers(box);
    if (isReady()) placeHandles(box);
    else for (const {element} of handles) element.hidden = true;
    if (!ink) drawInk(inkLeft);
    $("partsOverlay").className = byClass("partsoverlay", drawingMode, "drawing");
  }

  function placeNumbers(box) {
    const parts = isReady() ? state.parts() : [];
    while (numberTags.length < parts.length) { const tag = el("span"); numberTags.push(tag); $("partNumbers").appendChild(tag); }
    numberTags.forEach((tag, i) => { tag.hidden = i >= parts.length; });
    if (!parts.length) return;
    const {project, low} = screen();
    parts.forEach((part, i) => {
      const at = Shape.numberSpot(part), {x, y} = Shape.placeAt(part, at), spot = project(x, y, low + Shape.heightAt(part, at) + NUMBER_GAP_MM);
      const tag = numberTags[i];
      tag.textContent = String(part.number);
      tag.className = byClass(byClass("partnumber", state.choice(part.number).flexible, "on"), part.number === state.selected(), "chosen");
      tag.hidden = !spot.visible;
      tag.style.left = `${spot.x - box.left}px`;
      tag.style.top = `${spot.y - box.top}px`;
    });
  }

  function show() {
    const part = state.selected() === null ? null : state.part(state.selected());
    if (!part) return;
    const {low} = screen(), [start, end] = Shape.ownRange(part), corners = [];
    for (const [x, y] of Shape.bandOutline(part, [start, end])) {
      corners.push([x, y, low], [x, y, low + Shape.heightAt(part, (start + end) / 2)]);
    }
    const {toResult} = topScale();
    host.frame(host.in3d() ? corners : corners.map(([x, y, z]) => [...toResult(x, y), z]), HOME_VIEW);
  }

  // --- the list and the selected part's controls ---

  function renderList(locked) {
    const parts = isReady() ? state.parts() : [], list = $("partsList");
    while (listButtons.length < parts.length) listButtons.push(listButton(listButtons.length));
    if (list.children.length !== parts.length) list.replaceChildren(...listButtons.slice(0, parts.length));
    parts.forEach(({number}, i) => {
      const button = listButtons[i], found = state.jointsOf(number);
      button.setAttribute("aria-pressed", String(number === state.selected()));
      button.setAttribute("aria-label", `Part ${number}: ${summary(number)}`);
      button.className = byClass("btn partpick", found !== null, "bends");
      button.children[1].textContent = `${number}: ${shortSummary(number)}`;
    });
    $("drawPart").hidden = !isReady() || Boolean(state.object().stops.length);
    $("drawPart").disabled = locked;
    $("drawPart").setAttribute("aria-pressed", String(drawingMode));
    $("drawPart").textContent = drawingMode ? "Stop drawing" : "Draw a part";
  }

  function listButton(row) {
    const button = el("button");
    button.appendChild(el("i", "swatch"));
    button.appendChild(el("span"));
    button.onclick = () => {
      const {number} = state.parts()[row];
      if (drawingMode) setDrawing(false);
      select(number === state.selected() ? null : number);
    };
    return button;
  }

  function hintText() {
    const object = state.object();
    if (!object) return progressText();
    if (object.stops.length) return object.stops[0].text;
    if (drawingMode) return state.isDrawing() ? READING_PATH : DRAW_HINT;
    if (!state.parts().length) return NO_PARTS_HINT;
    return host.in3d() ? HINT_3D : HINT_TOP;
  }

  function render() {
    const locked = host.isLocked(), number = isReady() ? state.selected() : null;
    $("undoParts").disabled = locked || !state.canUndo();
    $("redoParts").disabled = locked || !state.canRedo();
    $("showPart").disabled = number === null;
    $("partsProgress").hidden = !progressText();
    $("partsProgress").textContent = progressText();
    renderList(locked);
    $("partsHint").hidden = number !== null;
    $("partsHint").textContent = hintText();
    $("partsRefusal").textContent = number === null && state.refusal() ? state.refusal() : "";
    $("partControls").hidden = number === null;
    if (number !== null) renderPart(number, locked);
    renderScale(locked);
    place();
  }

  // The first answer can take seconds on a large model; then a calmer, longer line says why.
  function progressText() {
    if (isReady() && !state.isAsking("parts")) return state.isDrawing() ? READING_PATH : progress;
    if (!state.isAsking("parts")) return "";
    if (isReady()) return `Reading the parts at ${percent(state.scale())}…`;
    return host.now() - partsAskedAt >= SLOW_PARTS_MS ? READING_SLOWLY : READING_PARTS;
  }

  function renderPart(number, locked) {
    const choice = state.choice(number), room = state.roomForJoints(state.part(number));
    $("partTitle").textContent = `Part ${number}`;
    $("partSummary").textContent = room ? summary(number) : "";
    $("partFlexible").setAttribute("aria-pressed", String(choice.flexible));
    $("partRigid").setAttribute("aria-pressed", String(!choice.flexible));
    $("partFlexible").disabled = $("partRigid").disabled = locked || !room;
    $("partDelete").hidden = !state.isDrawn(number);
    $("partDelete").disabled = locked;
    $("partOptions").hidden = !choice.flexible;
    if (choice.flexible) renderOptions(number, choice, locked);
    renderNote(number, room, locked);
  }

  function renderOptions(number, choice, locked) {
    $("partType").value = choice.joint_type;
    spacingButtons.forEach((button, i) => {
      button.setAttribute("aria-pressed", String(spacingFactor(SPACING_LABELS[i][0]) === choice.spacing));
      button.disabled = locked;
    });
    $("partApplyAll").disabled = locked || state.sameForAll(number);
    $("partReset").disabled = locked || state.isWhole(number);
    const smallest = state.smallestFor(number);
    $("partTypeDetail").textContent = `${host.typeDetail(choice.joint_type)} Needs a body at least ${inMm(smallest.width)} x ${inMm(smallest.height)} mm.`;
    $("partMotionField").hidden = choice.joint_type !== HINGE;
    $("partAxleField").hidden = choice.joint_type !== HORIZONTAL_HINGE;
    $("partAxle").value = String(choice.axle_angle || 0);
    fillNumber("partMotion", choice.motion);
    fillNumber("partClearance", choice.clearance);
    for (const id of ["partType", "partMotion", "partClearance", "partAxle"]) $(id).disabled = locked;
    renderShaping(number, choice, locked);
  }

  // Split here, Join and Edit joints, with a line on what a click does now.
  function renderShaping(number, choice, locked) {
    const editing = state.editingJoints();
    $("partSplit").disabled = locked || editing || !state.canSplit(number, splitDistance(number));
    $("partJoin").hidden = !state.canJoin(number);
    $("partJoin").disabled = locked || editing;
    $("partEditJoints").setAttribute("aria-pressed", String(editing));
    $("partEditJoints").textContent = editing ? "Done" : "Edit joints";
    $("partEditJoints").disabled = locked;
    $("partClickHint").textContent = editing ? EDIT_JOINTS_HINT : splitHint(number, choice);
    renderChosenJoint(locked);
  }

  // The joint chosen in Edit joints, with what the plan made of it; skipping and releasing it are one undo step each.
  function renderChosenJoint(locked) {
    const joint = state.chosenJoint();
    $("jointBox").hidden = !joint;
    if (!joint) return;
    $("jointTitle").textContent = `Joint ${joint.order}`;
    $("jointState").textContent = jointStateText(joint);
    $("jointState").className = joint.skipped ? "bad" : "";
    $("jointSkip").textContent = joint.skipped ? "Bring back" : "Skip joint";
    $("jointSkip").disabled = $("jointRelease").disabled = locked;
    $("jointRelease").hidden = !joint.pinned;
  }

  // "Placed · Medium", "Moved to fit · Small · Centered", "Moved by you"; the size waits for the plan.
  function jointStateText(joint) {
    if (joint.skipped) return SKIPPED_TEXT;
    const how = joint.pinned ? PINNED_TEXT : joint.moved ? MOVED_TEXT : PLACED_TEXT;
    const size = joint.size ? joint.size.charAt(0).toUpperCase() + joint.size.slice(1) : null;
    return [how, size, joint.placement === CENTERED ? "Centered" : null].filter(Boolean).join(" · ");
  }

  // What a click does next, or why Split here cannot split where it would.
  function splitHint(number, choice) {
    const distance = splitDistance(number), hasPlace = state.place()?.number === number;
    if (state.canSplit(number, distance)) return hasPlace ? "" : PLACE_HINT;
    const inside = choice.stretches.some(([start, end]) => start <= distance && distance <= end);
    return inside ? `Too short to split: a split needs ${inMm(SPLIT_SIDES * state.object().limits.min_stretch)} mm.` : SPLIT_OUTSIDE;
  }

  // Where Split here splits: the chosen place, else the middle of the longest stretch.
  function splitDistance(number) {
    const chosen = state.place();
    if (chosen && chosen.number === number) return chosen.distance;
    const [start, end] = state.choice(number).stretches.reduce((best, each) => each[1] - each[0] > best[1] - best[0] ? each : best);
    return (start + end) / 2;
  }

  function joinDistance(number) {
    const chosen = state.place();
    return chosen && chosen.number === number ? chosen.distance : splitDistance(number);
  }

  const spacingFactor = name => state.object().limits.spacing.find(step => step.name === name).factor;
  const chooseSpacing = name => onSelected(number => state.setFields(number, {spacing: spacingFactor(name)}))();

  // A field the user is typing in is left alone: an answer must not overwrite it.
  function fillNumber(id, value) {
    if (document.activeElement !== $(id)) $(id).value = value === null ? "" : String(value);
  }

  function renderNote(number, room, locked) {
    const notice = state.noticeOf(number), offer = state.offerOf(number);
    $("partNote").textContent = room ? notice ? notice.text : "" : NO_ROOM_NOTE;
    $("partShorten").hidden = !offer || !offer.fixes.stretches;
    $("partShorten").disabled = locked;
    renderTypeOffers(number, offer, locked);
    renderScaleOffer(offer ? offer.fixes.larger : null, locked);
  }

  // One button per type the plugin offers, by the name the page gives it.
  function renderTypeOffers(number, offer, locked) {
    const types = offer ? offer.fixes.joint_types : [];
    $("partTypes").replaceChildren(...types.map(type => {
      const button = el("button", "btn", `Use ${host.typeName(type).toLowerCase()}`);
      button.disabled = locked;
      button.onclick = () => edit(() => state.useType(number, type));
      return button;
    }));
  }

  // Scale the model asks before it applies: the first press shows the new size and a second button.
  function renderScaleOffer(larger, locked) {
    const fits = larger && !larger.too_large_for_bed;
    $("partScale").hidden = !fits || scaleAsked !== null;
    $("partScale").textContent = fits ? `Scale the model to ${percent(larger.scale)}` : "";
    $("partScale").disabled = locked;
    $("partScaleAsk").hidden = !fits || scaleAsked === null;
    $("partScaleText").textContent = fits ? `Make the result ${percent(larger.scale)}, ${sizeText(larger.size)} mm?` : "";
    $("partScaleYes").disabled = locked;
    $("partScaleTooLarge").hidden = !larger || fits;
    $("partScaleTooLarge").textContent = larger && !fits ? `At ${percent(larger.scale)} the model would not fit on the bed.` : "";
  }

  // The scale in the setup, with the size it makes.
  function renderScale(locked) {
    const object = state.object();
    $("scale").disabled = locked || !isReady();
    if (!object) { $("scaleSize").textContent = ""; return; }
    if (document.activeElement !== $("scale")) $("scale").value = String(state.scale());
    const size = object.size.map(value => value * state.scale() / object.scale);
    $("scaleSize").textContent = `Result: ${sizeText(size)} mm`;
  }

  // --- wiring ---

  function keyDown(event) {
    if (!host.isActive()) return;
    if (event.key === "Escape") { leaveState(event); return; }
    if (event.key === "Delete") { skipChosen(event); return; }
    if (!(event.ctrlKey || event.metaKey) || event.altKey || isTextField(event.target)) return;
    const key = String(event.key).toLowerCase();
    if (key === "z" && !event.shiftKey) undo();
    else if (key === "y" || key === "z") redo();
    else return;
    event.preventDefault();
  }

  // Esc ends drawing or Edit joints.
  function leaveState(event) {
    if (drawingMode) setDrawing(false);
    else if (state.editingJoints()) { state.editJoints(false); host.refresh(); }
    else return;
    event.preventDefault();
  }

  const isTextField = target => Boolean(target) && ["INPUT", "TEXTAREA"].includes(target.tagName);

  // Delete skips the chosen joint, as it deleted one in the older editor; it never brings one back.
  function skipChosen(event) {
    const joint = state.chosenJoint();
    if (!joint || joint.skipped || isTextField(event.target)) return;
    event.preventDefault();
    edit(state.toggleChosen);
  }

  function wireHandle(handle) {
    const {element} = handle;
    element.addEventListener("pointerdown", pressHandle);
    element.addEventListener("pointermove", moveHandle);
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) element.addEventListener(type, releaseHandle);
    element.addEventListener("keydown", event => handleKey(event, handle));
    // A handle lies over the view, which still zooms under it.
    element.addEventListener("wheel", event => {
      event.preventDefault();
      if (!press) host.viewElement().dispatchEvent(new WheelEvent("wheel", event));
    }, {passive: false});
  }

  function wireControls() {
    const setField = (name, read) => onSelected(number => state.setFields(number, {[name]: read()}));
    const numberIn = id => { const text = $(id).value.trim(); return text === "" ? null : Number(text); };
    $("partFlexible").onclick = onSelected(number => state.setFlexible(number, true));
    $("partRigid").onclick = onSelected(number => state.setFlexible(number, false));
    $("partType").onchange = setField("joint_type", () => $("partType").value);
    $("partSpacing").replaceChildren(...spacingButtons);
    $("partApplyAll").onclick = onSelected(state.applyToAll);
    $("partReset").onclick = onSelected(state.reset);
    $("partShorten").onclick = onSelected(state.shorten);
    $("partSplit").onclick = onSelected(number => state.splitAt(number, splitDistance(number)));
    $("partJoin").onclick = onSelected(number => state.joinAt(number, joinDistance(number)));
    $("partEditJoints").onclick = () => { state.editJoints(!state.editingJoints()); host.refresh(); };
    $("partDelete").onclick = onSelected(state.deleteDrawn);
    $("partScale").onclick = () => { scaleAsked = true; host.refresh(); };
    $("partScaleNo").onclick = () => { scaleAsked = null; host.refresh(); };
    $("partScaleYes").onclick = onSelected(number => state.setScale(state.offerOf(number)?.fixes.larger?.scale));
    $("partMotion").addEventListener("change", setField("motion", () => numberIn("partMotion")));
    $("partClearance").addEventListener("change", setField("clearance", () => numberIn("partClearance")));
    $("partAxle").onchange = setField("axle_angle", () => Number($("partAxle").value));
    $("scale").addEventListener("change", () => {
      edit(() => state.setScale(numberIn("scale") ?? 100));
      if (isReady()) $("scale").value = String(state.scale());  // the field keeps focus, so it shows the clamped value here
    });
    $("drawPart").onclick = () => setDrawing(!drawingMode);
    $("undoParts").onclick = undo;
    $("redoParts").onclick = redo;
    $("showPart").onclick = show;
    $("jointSkip").onclick = () => edit(state.toggleChosen);
    $("jointRelease").onclick = () => edit(state.releaseChosen);
  }

  function wireViews() {
    const top = $("preview"), canvas = $("viewCanvas");
    top.addEventListener("pointerdown", pressTop);
    top.addEventListener("pointermove", moveTop);
    top.addEventListener("pointerup", releaseTop);
    top.addEventListener("pointercancel", () => { turning = null; });
    canvas.addEventListener("pointermove", hover);
    canvas.addEventListener("pointerup", event => { if (host.isActive()) releaseModel(event); });
    for (const view of [top, canvas]) view.addEventListener("pointerleave", leave);
  }

  for (const slot of [0, 1]) handleAt(slot);
  wireControls();
  wireViews();
  return {ask, askForFixes, take, forget, click, pressModel, keyDown, render, place, paint3d, drawTop, totalText, waitReason,
    objectId: state.objectId, hasEdits: state.canUndo, planRequest: state.planRequest, setClearance: state.setClearance,
    isSlow: () => progress !== "", isDrawing: () => drawingMode, HOME_VIEW, isClick: moved => moved < CLICK_PX};
}

window.PartsEditor = {createPartsEditor};
})();
