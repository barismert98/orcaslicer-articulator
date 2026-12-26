// SPDX-License-Identifier: GPL-3.0-or-later
// What the user has chosen for the parts of one object, with undo, and the messages about it: it writes the
// requests and decides which answers still count. It knows nothing of the page. The contract is docs/parts-messages.md.
//
// One state holds everything that undo brings back:
//   scale      percent of the object on the plate
//   choices    by part number: flexible, stretches [[start, end], ...] in order, joint_type, spacing (a factor),
//              motion, clearance, axle_angle (null: the plugin's own), skipped and pinned distances
//   drawn      the paths the user drew: {number, points}; their parts come from the answers to `draw`
// Everything along a part is in object mm, which a new scale does not change: edits keep their place in proportion.
(function () {

const Shape = typeof window !== "undefined" && window.PartsShape ? window.PartsShape : require("./parts_shape.js");

const HINGE = "vertical_hinge", HORIZONTAL_HINGE = "horizontal_hinge";
const START_SPACING = "normal";
const UNSCALED = 100;  // percent
const SCALE_LIMITS = [100, 300];  // percent, when the plugin's limits do not say
const UNDO_STEPS = 200;
const RIGID_GAP_MM = 1;  // object mm between two stretches of a part, which must not touch
const START = 0, END = 1;  // the two ends of a stretch
const JOINT_REACH_SHARE = 0.4, JOINT_REACH_MM = 2;  // how near a press must be to a joint: a share of the cell, at least this
// What "Apply to all" copies; where a part bends stays its own.
const SHARED_FIELDS = ["joint_type", "spacing", "motion", "clearance", "axle_angle"];
// Why Create waits, as far as the choices alone say; the plan's own stops come on top.
const WAITS_FOR_PARTS = "parts", WAITS_FOR_DRAG = "drag", WAITS_FOR_FLEXIBLE = "flexible";
const WAITS_FOR_SCALE = "scale", WAITS_FOR_SKIPPED = "skipped", WAITS_FOR_LOST = "lost";
const LENGTH_TOLERANCE_MM = 1e-9;  // a stretch exactly as long as the shortest one is long enough

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const copy = value => JSON.parse(JSON.stringify(value));
const pathKey = (number, points) => `${number}:${JSON.stringify(points)}`;

function createPartsState() {
  let object = null;  // the last `parts` answer with its parts prepared, or null while they are not known
  let edits = null, past = [], future = [];
  let before = null;  // the edits as they were when the held handle or joint was grabbed
  let grabbed = null;  // a handle {kind: "handle", number, index, end} or a joint {kind: "joint", number, at, stretch}
  let selected = null;  // a part's number
  let editing = false;  // Edit joints, inside the selected part
  let place = null;  // the place chosen on the selected part for Split here and Join: {number, distance}
  let chosen = null;  // the joint chosen in Edit joints: {number, distance}, found again near there after each answer
  let refusal = null;  // why the last drawn path is no part
  let sharedClearance = null;  // typed under Print fit; a part's own comes first
  const profiles = new Map();  // by scale: the model's own parts, prepared, by number
  const drawnFound = new Map();  // by drawn path: its part, prepared, by scale
  const drawing = new Map();  // by seq: the `draw` requests not answered yet {number, points, scale, isNew}
  const drawnLost = new Map();  // by drawn path: why the plugin refused it, by scale
  const rooms = new Map();  // by part and what the rooms depend on
  const planned = new Map(), offers = new Map();  // by part number: what Python said, and the question it was about
  const asked = {parts: null, preview: null, create: null, fixes: null};  // the seq whose answer is waited for
  let sentKeys = new Map();

  // --- the parts and their choices ---

  const scaleNow = () => edits ? edits.scale : UNSCALED;
  const modelParts = () => profiles.get(scaleNow()) || profiles.get(object.scale);
  // A drawn path's part at this scale, else at the one it was last read at, until the plugin answers again.
  function drawnPartOf(path) {
    const found = drawnFound.get(pathKey(path.number, path.points));
    return found ? found.get(scaleNow()) || [...found.values()].pop() : null;
  }
  const hasDrawnPartNow = path => Boolean(drawnFound.get(pathKey(path.number, path.points))?.has(scaleNow()));
  const lostReason = path => drawnLost.get(pathKey(path.number, path.points))?.get(scaleNow()) ?? null;
  const drawnParts = () => edits.drawn.map(drawnPartOf).filter(Boolean);
  const allParts = () => object ? [...modelParts().values(), ...drawnParts()] : [];
  const resultLength = part => part.length / part.profile_step;
  // A part too short for any joint is no choice: it is left out everywhere, and its number stays unused.
  const shownParts = () => allParts().filter(part => resultLength(part) >= object.limits.min_stretch);
  const partOf = number => allParts().find(part => part.number === number);
  const choiceOf = number => edits.choices[number];
  const minStretch = part => object.limits.min_stretch * part.profile_step;
  const roomForJoints = part => part.high - part.low >= minStretch(part);
  const isDrawn = number => edits.drawn.some(path => path.number === number);
  // Names a part for what is kept about it: a drawn path may come back under the same number with other points.
  const identity = number => {
    const path = edits.drawn.find(each => each.number === number);
    return path ? pathKey(number, path.points) : String(number);
  };

  function firstChoice(part) {
    const spacing = object.limits.spacing.find(step => step.name === START_SPACING) || object.limits.spacing[0];
    return {flexible: part.flexible && roomForJoints(part), stretches: [[part.low, part.high]], joint_type: HINGE, spacing: spacing.factor,
      motion: null, clearance: null, axle_angle: null, skipped: [], pinned: []};
  }

  function drop() {
    object = edits = before = grabbed = selected = place = chosen = refusal = null;
    editing = false;
    past = [];
    future = [];
    for (const kept of [profiles, drawnFound, drawnLost, drawing, rooms, planned, offers]) kept.clear();
    for (const kind of Object.keys(asked)) asked[kind] = null;
  }

  function select(number) {
    if (number !== selected) { editing = false; place = chosen = null; }
    selected = number;
  }

  // --- undo ---

  // Everything that was asked about other choices no longer counts.
  function edited() {
    asked.preview = asked.fixes = null;
  }

  function remember(snapshot) {
    past.push(snapshot);
    if (past.length > UNDO_STEPS) past.shift();
    future = [];
    edited();
  }

  // Edit joints belongs to a flexible part: a part turned rigid, by a press or by undo, leaves it for good.
  function settle() {
    if (selected !== null && !partOf(selected)) select(null);
    if (editing && (selected === null || !choiceOf(selected).flexible)) { editing = false; chosen = null; }
  }

  // Runs one change as one undo step; a change that changes nothing is none.
  function change(apply) {
    if (!edits || grabbed) return false;
    const snapshot = JSON.stringify(edits);
    apply(edits);
    settle();
    if (JSON.stringify(edits) === snapshot) return false;
    remember(snapshot);
    return true;
  }

  function travel(from, to) {
    if (!from.length || grabbed) return false;
    to.push(JSON.stringify(edits));
    edits = JSON.parse(from.pop());
    settle();
    edited();
    return true;
  }

  // --- what the user changes ---

  function setFields(number, fields) {
    return change(() => {
      const choice = choiceOf(number), newType = "joint_type" in fields && fields.joint_type !== choice.joint_type;
      // Another type has other distances, so joints left out or moved would mean other places.
      Object.assign(choice, fields, newType ? {skipped: [], pinned: []} : {});
    });
  }

  function setFlexible(number, flexible) {
    return roomForJoints(partOf(number)) && setFields(number, {flexible});
  }

  function applyToAll(number) {
    const source = {...choiceOf(number)};
    return change(() => {
      for (const part of allParts()) {
        const choice = choiceOf(part.number);
        if (choice.joint_type !== source.joint_type) Object.assign(choice, {skipped: [], pinned: []});
        for (const field of SHARED_FIELDS) choice[field] = source[field];
      }
    });
  }

  const sameForAll = number => allParts().every(part => SHARED_FIELDS.every(field => choiceOf(part.number)[field] === choiceOf(number)[field]));

  const wholePart = part => ({stretches: [[part.low, part.high]], skipped: [], pinned: []});
  const isWhole = number => Object.entries(wholePart(partOf(number)))
    .every(([field, value]) => JSON.stringify(choiceOf(number)[field]) === JSON.stringify(value));
  const reset = number => setFields(number, wholePart(partOf(number)));

  // The shortest stretch is in result mm, so a smaller scale needs longer stretches in object mm: each one too short
  // grows inside its part, or joins its nearer neighbor, or the part turns rigid. All of it is one undo step.
  function setScale(percent) {
    if (!object || !Number.isFinite(percent)) return false;
    const [low, high] = object.limits.scale || SCALE_LIMITS;
    return change(() => {
      edits.scale = clamp(percent, low, high);
      const shortest = object.limits.min_stretch * UNSCALED / edits.scale;
      for (const part of allParts()) keepLongEnough(part, choiceOf(part.number), shortest);
    });
  }

  function keepLongEnough(part, choice, shortest) {
    if (!choice || !choice.flexible) return;
    const stretches = longEnough(choice.stretches, [part.low, part.high], shortest, RIGID_GAP_MM);
    if (stretches) choice.stretches = stretches;
    else Object.assign(choice, {flexible: false, ...wholePart(part)});
  }

  // --- Split here and Join ---

  // The rigid middle is as long as the shortest stretch, and both stretches beside it keep that length too.
  function splitPlace(number, distance) {
    const part = partOf(number), choice = part ? choiceOf(number) : null;
    if (!choice || !choice.flexible) return null;
    const middle = minStretch(part), index = choice.stretches.findIndex(([start, end]) => start <= distance && distance <= end);
    if (index < 0) return null;
    const [start, end] = choice.stretches[index];
    if (end - start < 3 * middle) return null;
    const from = clamp(distance - middle / 2, start + middle, end - 2 * middle);
    return {index, middle: [from, from + middle]};
  }

  function splitAt(number, distance) {
    const split = splitPlace(number, distance);
    return split !== null && change(() => {
      const stretches = choiceOf(number).stretches, [start, end] = stretches[split.index];
      stretches.splice(split.index, 1, [start, split.middle[0]], [split.middle[1], end]);
    });
  }

  const canJoin = number => Boolean(partOf(number)) && choiceOf(number).flexible && choiceOf(number).stretches.length > 1;

  // Removes the rigid middle nearest to `distance`.
  function joinAt(number, distance) {
    if (!canJoin(number)) return false;
    const stretches = choiceOf(number).stretches, middles = stretches.slice(1).map(([start], i) => (stretches[i][END] + start) / 2);
    const nearest = middles.reduce((best, middle, i) => Math.abs(middle - distance) < Math.abs(middles[best] - distance) ? i : best, 0);
    return change(() => {
      const own = choiceOf(number).stretches;
      own.splice(nearest, 2, [own[nearest][START], own[nearest + 1][END]]);
    });
  }

  // --- the handles ---

  // How far one end of a stretch may go: the part's own limits, the next stretch, and the shortest stretch.
  function handleLimits(number, index, end) {
    const part = partOf(number), stretches = choiceOf(number).stretches, [start, stop] = stretches[index];
    if (end === START) {
      const low = index > 0 ? stretches[index - 1][END] + RIGID_GAP_MM : part.low;
      return {low, high: Math.max(low, stop - minStretch(part))};
    }
    const high = index < stretches.length - 1 ? stretches[index + 1][START] - RIGID_GAP_MM : part.high;
    return {low: Math.min(high, start + minStretch(part)), high};
  }

  function moveEnd(number, index, end, distance) {
    const {low, high} = handleLimits(number, index, end);
    choiceOf(number).stretches[index][end] = clamp(distance, low, high);
  }

  function hold(what) {
    if (!edits || grabbed) return false;
    before = JSON.stringify(edits);
    grabbed = what;
    return true;
  }

  const grab = (number, index, end) => { hold({kind: "handle", number, index, end}); };

  function drag(distance) {
    if (!grabbed || grabbed.kind !== "handle") return;
    moveEnd(grabbed.number, grabbed.index, grabbed.end, distance);
    edited();
  }

  // Ends the drag as one undo step; says whether anything changed.
  function release() {
    if (!grabbed) return false;
    const snapshot = before, changed = JSON.stringify(edits) !== snapshot;
    grabbed = before = null;
    if (changed) remember(snapshot);
    return changed;
  }

  const stepHandle = (number, index, end, by) =>
    change(() => moveEnd(number, index, end, choiceOf(number).stretches[index][end] + by));

  // --- joints ---

  const axleOf = choice => choice.joint_type === HORIZONTAL_HINGE ? choice.axle_angle || 0 : 0;
  const roomsKey = (name, scale, jointType, clearance, axle) => [name, scale, jointType, clearance, axle].join("|");
  const ownRoomsKey = number => {
    const choice = choiceOf(number);
    return roomsKey(identity(number), edits.scale, choice.joint_type, choice.clearance ?? sharedClearance, axleOf(choice));
  };

  // One part as the messages name it: what does not belong to its joint type is left to the plugin.
  function entryOf(number) {
    const choice = choiceOf(number), path = edits.drawn.find(each => each.number === number);
    return {number, ...(path ? {points: copy(path.points)} : {}),
      stretches: copy(choice.stretches), joint_type: choice.joint_type, spacing: choice.spacing,
      motion: choice.joint_type === HINGE ? choice.motion : null, clearance: choice.clearance,
      axle_angle: choice.joint_type === HORIZONTAL_HINGE ? choice.axle_angle : null,
      skipped: [...choice.skipped], pinned: [...choice.pinned]};
  }

  const questionKey = number => JSON.stringify([edits.scale, sharedClearance, entryOf(number)]);
  // An offer is planned against every part sent with it: a part elsewhere may take the places it counts on.
  const offerKey = number => JSON.stringify([questionKey(number), sentNumbers().map(entryOf)]);
  const answerTo = (answers, number, keyOf = questionKey) => {
    const answer = answers.get(number);
    return answer && answer.key === keyOf(number) ? answer : null;
  };

  // The joints to draw: Python's, when it has answered for exactly these choices, else provisional ones from the
  // profile. `known` is false while the profile for these choices is not there either. `empty` are pieces that
  // got no joint; `pinned` are among the joints, `skipped` are not; `spacing` is in result mm. Null for a rigid part.
  function jointsOf(number) {
    const choice = choiceOf(number), part = partOf(number);
    if (!choice.flexible) return null;
    const answer = answerTo(planned, number);
    if (answer) return plannedJoints(part, choice, answer);
    const own = rooms.get(ownRoomsKey(number));
    if (!own) return {joints: [], pinned: [], skipped: [], empty: [], spacing: 0, provisional: true, known: false};
    const spots = choice.stretches.flatMap(stretch =>
      Shape.spreadSpots(part, stretch, own, choice.spacing, object.limits.spacing_slack, choice.pinned, choice.skipped));
    const length = choice.stretches.reduce((sum, [start, end]) => sum + end - start, 0);
    return {joints: spots.filter(spot => !spot.thin && !spot.skipped).map(spot => spot.distance),
      pinned: spots.filter(spot => spot.pinned).map(spot => spot.distance), skipped: spots.filter(spot => spot.skipped).map(spot => spot.distance),
      empty: [], spacing: length / spots.length / part.profile_step, provisional: true, known: true};
  }

  function plannedJoints(part, choice, {plan}) {
    const half = plan.spacing * part.profile_step / 2;
    const around = plan.dropped.map(spot => [spot - half, spot + half]);
    return {joints: plan.joints.map(joint => joint.distance), pinned: plan.joints.filter(joint => joint.pinned).map(joint => joint.distance),
      skipped: [...plan.skipped], spacing: plan.spacing, provisional: false, known: true,
      empty: choice.stretches.flatMap(([start, end]) => around.map(([a, b]) => [Math.max(a, start), Math.min(b, end)]).filter(([a, b]) => b > a))};
  }

  // The joint or skipped joint nearest to `distance` within reach: {distance, skipped}, or null.
  function jointNear(number, distance, {skippedToo = true} = {}) {
    const found = jointsOf(number);
    if (!found || !found.known) return null;
    const reach = Math.max(JOINT_REACH_MM, found.spacing * partOf(number).profile_step * JOINT_REACH_SHARE);
    const spots = [...found.joints.map(at => ({distance: at, skipped: false})),
      ...(skippedToo ? found.skipped.map(at => ({distance: at, skipped: true})) : [])];
    const near = spots.filter(spot => Math.abs(spot.distance - distance) <= reach);
    near.sort((a, b) => Math.abs(a.distance - distance) - Math.abs(b.distance - distance));
    return near.length ? near[0] : null;
  }

  const isEditing = number => editing && number === selected && choiceOf(number).flexible;

  function editJoints(on) {
    editing = Boolean(on) && selected !== null && choiceOf(selected).flexible;
    if (!editing) chosen = null;
    return editing;
  }

  // Chooses the joint or skipped joint nearest to `distance`; a press beside every joint chooses none. No undo step.
  function chooseJoint(number, distance) {
    const spot = isEditing(number) ? jointNear(number, distance) : null;
    chosen = spot ? {number, distance: spot.distance} : null;
    return Boolean(spot);
  }

  // The chosen joint as it stands now: its place in the part, counted with the skipped ones, and what the plan made of
  // it (size, placement, moved), which is null while the plan for these choices is not there. Null when none is chosen.
  function chosenJoint() {
    if (!chosen || !isEditing(chosen.number)) return null;
    const spot = jointNear(chosen.number, chosen.distance);
    if (!spot) return null;
    const found = jointsOf(chosen.number), order = [...found.joints, ...found.skipped].sort((a, b) => a - b).indexOf(spot.distance) + 1;
    const station = spot.skipped ? null : plannedStation(chosen.number, spot.distance);
    return {number: chosen.number, distance: spot.distance, order, skipped: spot.skipped, pinned: found.pinned.includes(spot.distance),
      size: station ? station.size : null, placement: station ? station.placement : null, moved: station ? Boolean(station.moved) : null};
  }

  function plannedStation(number, distance) {
    const answer = answerTo(planned, number), joint = answer ? answer.plan.joints.find(each => each.distance === distance) : null;
    return joint ? answer.stations[joint.station] || null : null;
  }

  const toggleChosen = () => { const joint = chosenJoint(); return Boolean(joint) && toggleJoint(joint.number, joint.distance); };

  // The chosen joint's pin goes, so the plan places it again among the others.
  function releaseChosen() {
    const joint = chosenJoint();
    return Boolean(joint && joint.pinned) && change(() => {
      const choice = choiceOf(joint.number);
      choice.pinned = choice.pinned.filter(at => at !== joint.distance);
    });
  }

  // Skips the joint nearest to `distance`, or brings a skipped one back: then every skipped distance that marks it
  // goes. A pinned joint is never skipped, so it loses its pin first.
  function toggleJoint(number, distance) {
    if (!isEditing(number)) return false;
    const spot = jointNear(number, distance);
    if (!spot) return false;
    const found = jointsOf(number), spots = [...found.joints, ...found.skipped];
    const marks = at => spots.reduce((best, each) => Math.abs(each - at) < Math.abs(best - at) ? each : best) === spot.distance;
    return change(() => {
      const choice = choiceOf(number);
      if (spot.skipped) { choice.skipped = choice.skipped.filter(at => !marks(at)); return; }
      choice.pinned = choice.pinned.filter(at => at !== spot.distance);
      choice.skipped.push(spot.distance);
    });
  }

  function grabJoint(number, distance) {
    if (!isEditing(number)) return false;
    const spot = jointNear(number, distance, {skippedToo: false});
    if (!spot) return false;
    const stretch = choiceOf(number).stretches.find(([start, end]) => start <= spot.distance && spot.distance <= end);
    if (!stretch || !hold({kind: "joint", number, at: spot.distance, stretch: [...stretch]})) return false;
    chosen = {number, distance: spot.distance};
    return true;
  }

  // The held joint is pinned where it is dragged to, inside its own stretch.
  function dragJoint(distance) {
    if (!grabbed || grabbed.kind !== "joint") return;
    const choice = choiceOf(grabbed.number), at = clamp(distance, ...grabbed.stretch);
    choice.pinned = [...choice.pinned.filter(each => each !== grabbed.at), at];
    grabbed.at = at;
    chosen = {number: grabbed.number, distance: at};
    edited();
  }

  // The first flexible part whose every joint is skipped, or null.
  function allSkipped() {
    const part = shownParts().find(({number}) => {
      const found = jointsOf(number);
      return found && found.known && !found.joints.length && found.skipped.length > 0;
    });
    return part ? part.number : null;
  }

  // The smallest body the part's joint type needs, in result mm.
  function smallestFor(number) {
    const choice = choiceOf(number), type = object.limits.joint_types[choice.joint_type];
    const width = choice.joint_type === HORIZONTAL_HINGE ? object.limits.axle_widths[String(axleOf(choice))] : type.min_width;
    return {width: width ?? type.min_width, height: type.min_height};
  }

  function lookOf(number) {
    const choice = choiceOf(number), found = jointsOf(number), splitPlace = place && place.number === number ? [place.distance] : [];
    const joint = number === selected ? chosenJoint() : null;
    return Shape.partLook(partOf(number), {stretches: found ? choice.stretches : [], smallest: smallestFor(number),
      joints: found ? found.joints : [], empty: found ? found.empty : [], selected: number === selected,
      skipped: found ? found.skipped : [], marks: [...(found ? found.pinned : []), ...splitPlace], chosen: joint ? [joint.distance] : []});
  }

  // --- drawing a part ---

  function nextNumber() {
    const numbers = [...object.parts.map(part => part.number), ...edits.drawn.map(path => path.number),
      ...[...drawing.values()].map(asking => asking.number)];
    const next = Math.max(0, ...numbers) + 1;
    return next <= (object.limits.max_part_number || Infinity) ? next : null;
  }

  function drawMessage(seq, {number, points, scale}) {
    return {type: "draw", object_id: object.object_id, seq, fingerprint: object.fingerprint, number, points: copy(points), scale,
      joint_type: HINGE, ...withClearance()};
  }

  // A new path; null when no number is left.
  function drawRequest(seq, points) {
    const number = object && edits ? nextNumber() : null;
    if (number === null) return null;
    const asking = {number, points: copy(points), scale: edits.scale, clearance: sharedClearance, isNew: true};
    drawing.set(seq, asking);
    refusal = null;
    return drawMessage(seq, asking);
  }

  const isAskedFor = (path, scale) => [...drawing.values()].some(asking =>
    asking.number === path.number && asking.scale === scale && JSON.stringify(asking.points) === JSON.stringify(path.points));

  // The drawn paths whose part is not known at this scale, asked for again; `nextSeq` gives each its own seq.
  function drawRequests(nextSeq) {
    if (!object || !edits) return [];
    return edits.drawn.filter(path => !hasDrawnPartNow(path) && lostReason(path) === null && !isAskedFor(path, edits.scale)).map(path => {
      const seq = nextSeq(), asking = {number: path.number, points: copy(path.points), scale: edits.scale, clearance: sharedClearance, isNew: false};
      drawing.set(seq, asking);
      return drawMessage(seq, asking);
    });
  }

  function keepDrawn(asking, message) {
    const key = pathKey(asking.number, asking.points), part = Shape.preparePart(message.part, true);
    if (!drawnFound.has(key)) drawnFound.set(key, new Map());
    drawnFound.get(key).set(message.scale, part);
    rooms.set(roomsKey(key, message.scale, HINGE, asking.clearance, 0), part.rooms);
    return part;
  }

  // A path refused at a new scale stays, with the reason why Create waits, until the scale or the path changes.
  function loseDrawn(asking, reason) {
    const key = pathKey(asking.number, asking.points);
    if (!drawnLost.has(key)) drawnLost.set(key, new Map());
    drawnLost.get(key).set(asking.scale, reason);
    return "lost";
  }

  // A refused new path is told; one asked again at a new scale is lost there (see loseDrawn).
  function refuseDrawn(asking, reason) {
    if (!asking.isNew) return loseDrawn(asking, reason);
    refusal = reason;
    return "refused";
  }

  // A new part is one undo step, and is selected unless the user chose another part meanwhile; an answer for another
  // scale only completes what is there.
  function takeDrawn(message) {
    const asking = drawing.get(message.seq);
    if (!asking || message.object_id !== object.object_id || !isAboutShape(message)) return null;
    drawing.delete(message.seq);
    if (!message.part) return refuseDrawn(asking, message.reason);
    const part = keepDrawn(asking, message);
    if (!asking.isNew) return "drawn";
    const added = change(() => {
      edits.drawn.push({number: asking.number, points: asking.points});
      edits.choices[asking.number] = firstChoice(part);
    });
    if (added && selected === null) select(asking.number);
    return added ? "drawn" : null;
  }

  // The first drawn path refused at this scale: {number, reason}, or null.
  function lostPart() {
    const path = edits ? edits.drawn.find(each => lostReason(each) !== null) : null;
    return path ? {number: path.number, reason: lostReason(path)} : null;
  }

  function deleteDrawn(number) {
    if (!edits || !isDrawn(number)) return false;
    const done = change(() => {
      edits.drawn = edits.drawn.filter(path => path.number !== number);
      delete edits.choices[number];
    });
    if (done && selected === number) select(null);
    return done;
  }

  // --- requests ---

  const flexibleNumbers = () => shownParts().map(part => part.number).filter(number => choiceOf(number).flexible);
  // Drawn parts go first: the plugin plans them first, and they win where they cover another part.
  const sentNumbers = () => { const numbers = flexibleNumbers(); return [...numbers.filter(isDrawn), ...numbers.filter(number => !isDrawn(number))]; };
  const withClearance = () => sharedClearance === null ? {} : {clearance: sharedClearance};
  const needsParts = () => object !== null && edits !== null && !profiles.has(edits.scale);

  function partsRequest(objectId, seq) {
    for (const kind of Object.keys(asked)) asked[kind] = null;
    asked.parts = {seq, objectId, clearance: sharedClearance};
    return {type: "parts", object_id: objectId, seq, joint_type: HINGE, scale: scaleNow(), ...withClearance()};
  }

  function listRequest(type, seq) {
    return {type, mode: "parts", object_id: object.object_id, seq, fingerprint: object.fingerprint, scale: edits.scale,
      parts: sentNumbers().map(entryOf), ...withClearance()};
  }

  // `type` is "preview" or "create"; either takes the place of what was asked before.
  function planRequest(type, seq) {
    asked.preview = asked.create = asked.fixes = null;
    asked[type] = {seq, objectId: object.object_id};
    sentKeys = new Map(flexibleNumbers().map(number => [number, questionKey(number)]));
    return listRequest(type, seq);
  }

  // The offers for the selected part, when Python has a notice about it and was not asked yet; else null.
  function fixesRequest(seq) {
    if (asked.fixes || selected === null || !noticeOf(selected) || answerTo(offers, selected, offerKey)) return null;
    asked.fixes = {seq, objectId: object.object_id, number: selected, key: offerKey(selected)};
    return {...listRequest("fixes", seq), part: selected};
  }

  const noticeOf = number => {
    const answer = choiceOf(number).flexible ? answerTo(planned, number) : null;
    return answer ? answer.plan.notice : null;
  };
  const offerOf = number => noticeOf(number) ? answerTo(offers, number, offerKey) : null;

  function shorten(number) {
    const offer = offerOf(number);
    return Boolean(offer && offer.fixes.stretches) && setFields(number, {stretches: copy(offer.fixes.stretches)});
  }

  // Only a type the plugin offered for this part, which it has now.
  function useType(number, jointType) {
    const offer = offerOf(number);
    return Boolean(offer && offer.fixes.joint_types.includes(jointType)) && setFields(number, {joint_type: jointType});
  }

  // --- answers ---

  const isAnswerTo = (request, message) => request !== null && message.seq === request.seq && message.object_id === request.objectId;
  const isAboutShape = message => object !== null && message.fingerprint === object.fingerprint;

  // The same shape keeps the user's choices; another one starts again. Each scale has its own profile.
  function takeParts(message) {
    if (!isAnswerTo(asked.parts, message)) return null;
    const isSame = isAboutShape(message);
    const {clearance} = asked.parts;
    if (!isSame) drop();
    asked.parts = null;
    object = {...message, parts: message.parts.map(part => Shape.preparePart(part))};
    profiles.set(message.scale, new Map(object.parts.map(part => [part.number, part])));
    if (!isSame) edits = {scale: message.scale, choices: Object.fromEntries(object.parts.map(part => [part.number, firstChoice(part)])), drawn: []};
    for (const part of object.parts) rooms.set(roomsKey(String(part.number), message.scale, HINGE, clearance, 0), part.rooms);
    return isSame ? "kept" : "fresh";
  }

  function takePlan(message) {
    const kind = ["preview", "create"].find(each => isAnswerTo(asked[each], message));
    if (!kind || !isAboutShape(message)) return null;
    asked.preview = null;
    for (const plan of message.parts || []) {
      const key = sentKeys.get(plan.number);
      planned.set(plan.number, {key, plan, stations: message.stations || []});
      if (key === questionKey(plan.number)) rooms.set(ownRoomsKey(plan.number), plan.rooms);
    }
    return "plan";
  }

  function takeFixes(message) {
    if (!isAnswerTo(asked.fixes, message) || !isAboutShape(message)) return null;
    offers.set(message.part, {key: asked.fixes.key, fixes: message});
    asked.fixes = null;
    return "fixes";
  }

  // A failed draw is told like a refused path.
  function takeDrawError(message) {
    const asking = drawing.get(message.seq);
    drawing.delete(message.seq);
    if (message.code === "object_changed") { drop(); return "changed"; }
    return refuseDrawn(asking, message.message);
  }

  // A failed offer costs only the offer, so it is remembered as one without any. Another shape drops everything.
  function takeError(message) {
    if (object && drawing.has(message.seq) && message.object_id === object.object_id) return takeDrawError(message);
    const kind = Object.keys(asked).find(each => isAnswerTo(asked[each], message));
    if (!kind) return null;
    if (message.code === "object_changed") { drop(); return "changed"; }
    const request = asked[kind];
    asked[kind] = null;
    if (kind !== "fixes") return "error";
    offers.set(request.number, {key: request.key, fixes: {joint_types: [], stretches: null, larger: null}});
    return "fixes";
  }

  // What an answer was good for: "fresh" or "kept" (parts), "plan", "planning", "fixes", "drawn", "refused" (a path
  // that is no part), "changed" (the object has another shape now), "error", or null for one that no longer counts.
  function take(message) {
    if (message.type === "parts") return takeParts(message);
    if (message.type === "plan") return takePlan(message);
    if (message.type === "fixes") return takeFixes(message);
    if (message.type === "drawn") return object ? takeDrawn(message) : null;
    if (message.type === "error") return takeError(message);
    if (message.type !== "planning" || !isAboutShape(message)) return null;
    return isAnswerTo(asked.preview, message) || isAnswerTo(asked.create, message) ? "planning" : null;
  }

  function waitsFor() {
    if (!object) return WAITS_FOR_PARTS;
    if (grabbed) return WAITS_FOR_DRAG;
    if (lostPart()) return WAITS_FOR_LOST;
    if (needsParts() || !edits.drawn.every(hasDrawnPartNow)) return WAITS_FOR_SCALE;
    if (!object.stops.length && !flexibleNumbers().length) return WAITS_FOR_FLEXIBLE;
    return allSkipped() === null ? null : WAITS_FOR_SKIPPED;
  }

  return {drop, take, partsRequest, planRequest, fixesRequest, drawRequest, drawRequests, waitsFor, needsParts,
    object: () => object, objectId: () => object ? object.object_id : null,
    parts: shownParts, part: partOf, choice: choiceOf, roomForJoints, isDrawn,
    isAsking: kind => asked[kind] !== null, isDrawing: () => [...drawing.values()].some(asking => asking.isNew),
    select, selected: () => selected,
    setFields, setFlexible, applyToAll, sameForAll, reset, isWhole, shorten, useType, setScale, scale: scaleNow,
    canSplit: (number, distance) => splitPlace(number, distance) !== null, splitAt, canJoin, joinAt,
    choosePlace: (number, distance) => { place = {number, distance}; }, place: () => place,
    editJoints, editingJoints: () => editing, toggleJoint, grabJoint, dragJoint, allSkipped,
    chooseJoint, chosenJoint, toggleChosen, releaseChosen,
    deleteDrawn, lostPart, refusal: () => refusal, clearRefusal: () => { refusal = null; },
    undo: () => travel(past, future), redo: () => travel(future, past),
    canUndo: () => past.length > 0 && !grabbed, canRedo: () => future.length > 0 && !grabbed,
    handleLimits, grab, drag, release, stepHandle, grabbed: () => grabbed,
    setClearance: value => { if (value === sharedClearance) return false; sharedClearance = value; edited(); return true; },
    jointsOf, smallestFor, lookOf, noticeOf, offerOf};
}

// The stretches made long enough inside [low, high], keeping `gap` between two: a stretch too short grows around its
// middle where it has room, else it joins the neighbor across the shorter rigid middle. Null when not one fits.
function longEnough(stretches, [low, high], shortest, gap) {
  const list = stretches.map(stretch => [...stretch]);
  for (;;) {
    const i = list.findIndex(([start, end]) => end - start < shortest - LENGTH_TOLERANCE_MM);
    if (i < 0) return list;
    const floor = i > 0 ? list[i - 1][END] + gap : low, ceiling = i < list.length - 1 ? list[i + 1][START] - gap : high;
    if (ceiling - floor >= shortest - LENGTH_TOLERANCE_MM) {
      const from = clamp((list[i][START] + list[i][END] - shortest) / 2, floor, ceiling - shortest);
      list[i] = [from, from + shortest];
      continue;
    }
    if (list.length === 1) return null;
    const leftGap = i > 0 ? list[i][START] - list[i - 1][END] : Infinity;
    const rightGap = i < list.length - 1 ? list[i + 1][START] - list[i][END] : Infinity;
    const first = leftGap <= rightGap ? i - 1 : i;
    list.splice(first, 2, [list[first][START], list[first + 1][END]]);
  }
}

// Which handle a press takes: the nearest one within `reach` px, and a visible one before a covered one.
function chooseHandle(handles, x, y, reach) {
  const near = handles.map(handle => ({...handle, gap: Math.hypot(handle.x - x, handle.y - y)})).filter(handle => handle.gap <= reach);
  near.sort((a, b) => Number(a.covered) - Number(b.covered) || a.gap - b.gap);
  return near.length ? near[0] : null;
}

const PartsState = {createPartsState, chooseHandle, START, END, WAITS_FOR_PARTS, WAITS_FOR_DRAG, WAITS_FOR_FLEXIBLE, WAITS_FOR_SCALE,
  WAITS_FOR_SKIPPED, WAITS_FOR_LOST};
if (typeof window !== "undefined") window.PartsState = PartsState;
if (typeof module !== "undefined") module.exports = PartsState;
})();
