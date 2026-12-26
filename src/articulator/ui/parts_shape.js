// SPDX-License-Identifier: GPL-3.0-or-later
// The geometry behind the flexible parts editor: places along a part's path, provisional joints from its
// profile, which part each spot of the model belongs to, and what is drawn where. Pure calculation, no page.
// docs/parts-messages.md explains the parts' fields. Distances are object mm unless they say "result".
(function () {

const FREE_END_MM = 4;  // parts.FREE_END_BLOCK: what stays rigid at a free end; more than this is kept free of a junction
const FIT_TOLERANCE_MM = 0.02;  // the plugin's own tolerance and the rounding of the readings it sends
const NODE_STEP = 2;  // path points per node: the path has one per mm, which is finer than anything drawn
const MAP_CELLS = 256;  // along the longer side of the footprint
const MIN_CELL_MM = 0.5;
const MAP_MARGIN_CELLS = 1;  // around the footprint, so that a surface on its edge still lies in a cell
const BYTES_PER_CELL = 4;
const NO_PART = 255;  // in the map's first byte
const FRACTION_STEPS = 65535;  // a place along a part is kept in two bytes
const JUNCTION_PENALTY_MM = 30;  // a part gives up the place where it meets others unless nobody else is near
const DRAWN_PART_MARGIN_MM = 0.5;
const STRIP_COLUMNS = 1024;
const STRIPE_HALF_WIDTH_MM = 0.45;
const END_HALF_WIDTH_MM = 0.5;
const BAND_STEP_MM = 1;  // between two points of an edge of the body seen from above

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

// --- places along a path ---

// A part as the page works with it: its path in nodes with their distances. `drawn` marks one the user drew.
function preparePart(message, drawn = false) {
  const along = [0];
  for (let i = 1; i < message.path.length; i++) {
    const [x, y] = message.path[i], [px, py] = message.path[i - 1];
    along.push(along[i - 1] + Math.hypot(x - px, y - py));
  }
  const total = along[along.length - 1] || 1;  // the path is sent rounded, so its length is told separately
  const nodes = [];
  message.path.forEach(([x, y], i) => {
    if (i % NODE_STEP === 0 || i === message.path.length - 1) nodes.push({x, y, d: along[i] / total * message.length});
  });
  return {...message, nodes, drawn};
}

// The point `distance` mm along the part and the path's unit direction there.
function placeAt(part, distance) {
  const nodes = part.nodes;
  if (nodes.length < 2) return {x: nodes[0].x, y: nodes[0].y, dx: 1, dy: 0};
  let i = 1;
  while (i < nodes.length - 1 && nodes[i].d < distance) i++;
  const a = nodes[i - 1], b = nodes[i], span = b.d - a.d || 1, size = Math.hypot(b.x - a.x, b.y - a.y) || 1;
  const t = clamp((distance - a.d) / span, 0, 1);
  return {x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, dx: (b.x - a.x) / size, dy: (b.y - a.y) / size};
}

const readingAt = (readings, part, distance) =>
  readings[clamp(Math.round(distance / part.profile_step), 0, readings.length - 1)] || 0;

// Half the body's width in object mm; the readings are result mm.
const halfWidthAt = (part, distance) => readingAt(part.widths, part, distance) * part.profile_step / 2;
const heightAt = (part, distance) => readingAt(part.heights, part, distance) * part.profile_step;

// Where an infinitely thin line between two screen points comes nearest to a third: {gap, t}.
function nearestOnSegment(x, y, a, b) {
  const vx = b.x - a.x, vy = b.y - a.y, square = vx * vx + vy * vy;
  const t = square ? clamp(((x - a.x) * vx + (y - a.y) * vy) / square, 0, 1) : 0;
  return {gap: Math.hypot(x - a.x - vx * t, y - a.y - vy * t), t};
}

// The distance along the part whose centerline point is drawn nearest to the screen point (x, y).
// `project` maps model x, y, z to the screen; `z` is the height the centerline is drawn at.
function nearestDistance(part, project, z, x, y) {
  const spots = part.nodes.map(node => ({...project(node.x, node.y, z), d: node.d}));
  let best = {gap: Infinity, d: 0};
  for (let i = 1; i < spots.length; i++) {
    if (spots[i].visible === false || spots[i - 1].visible === false) continue;
    const {gap, t} = nearestOnSegment(x, y, spots[i - 1], spots[i]);
    if (gap < best.gap) best = {gap, d: spots[i - 1].d + (spots[i].d - spots[i - 1].d) * t};
  }
  return best.d;
}

// The part whose body is drawn nearest to a screen point beside the model, when it is less than `reach` px away.
function nearestPart(parts, project, z, x, y, reach) {
  let best = null, least = reach;
  for (const part of parts) {
    for (const side of [-1, 0, 1]) {
      let last = null;
      for (const node of part.nodes) {
        const {dx, dy} = placeAt(part, node.d), half = halfWidthAt(part, node.d) * side;
        // Where the body is much wider the reading is another part's: it says nothing about this one's edge.
        const spot = isInJunction(part, node.d) ? null : project(node.x - dy * half, node.y + dx * half, z);
        if (last && spot && last.visible !== false && spot.visible !== false) {
          const {gap} = nearestOnSegment(x, y, last, spot);
          if (gap < least) { least = gap; best = part; }
        }
        last = spot;
      }
    }
  }
  return best;
}

// --- provisional joints ---

// The mm the next joint must stay away from one at `distance`, in result mm, or 0 where none may be drawn.
function promisedRoom(part, rooms, distance) {
  const at = distance / part.profile_step, before = rooms[Math.floor(at)] || 0, after = rooms[Math.ceil(at)] || 0;
  return before > 0 && after > 0 ? Math.max(before, after) : 0;
}

// Cells between a stretch's end and its first joint, and between a pinned joint and the next (joint_spread.py).
const HALF_CELL = 0.5, WHOLE_CELL = 1;

// The joints of one stretch as the plugin spreads them (joint_spread.py): evenly at the middles of equal cells,
// or evenly between the joints the user pinned. Each is {distance, cell: [start, end], pinned, skipped, thin};
// `thin` where the profile promises none, `skipped` where a skipped distance lies in its cell.
function spreadSpots(part, [start, end], rooms, factor, slack, pinned = [], skipped = []) {
  const needed = distance => { const room = promisedRoom(part, rooms, distance); return room ? factor * room + slack : 0; };
  const pins = [...new Set(pinned.filter(distance => distance >= start && distance <= end))].sort((a, b) => a - b);
  const bounds = [start, ...pins, end], smallest = smallestRoom(rooms, factor);
  const spots = new Map(pins.map(distance => [distance, true]));
  for (let i = 1; i < bounds.length; i++) {
    const gap = [bounds[i - 1], bounds[i]], afterPin = i > 1, beforePin = i < bounds.length - 1;
    for (const distance of fillGap(part, gap, afterPin, beforePin, needed, smallest)) if (!spots.has(distance)) spots.set(distance, false);
  }
  const sorted = [...spots.entries()].sort((a, b) => a[0] - b[0]);
  const edges = [start, ...sorted.slice(1).map(([distance], i) => (sorted[i][0] + distance) / 2), end];
  return sorted.map(([distance, isPinned], i) => {
    const cell = [edges[i], edges[i + 1]];
    return {distance, cell, pinned: isPinned, skipped: !isPinned && liesIn(skipped, cell, cell[0] === start), thin: !isPinned && !needed(distance)};
  });
}

const smallestRoom = (rooms, factor) => { const positive = rooms.filter(room => room > 0); return positive.length ? factor * Math.min(...positive) : 0; };

// Each skipped distance empties one cell: the first of two it lies between.
const liesIn = (distances, [low, high], isFirst) => distances.some(distance => (low < distance || isFirst && distance === low) && distance <= high);

// The joints of one gap between two pinned joints, or between one and the end of the stretch.
function fillGap(part, gap, afterPin, beforePin, needed, smallest) {
  const lead = afterPin ? WHOLE_CELL : HALF_CELL, trail = beforePin ? WHOLE_CELL : HALF_CELL, length = gap[1] - gap[0];
  const fewest = afterPin || beforePin ? 0 : 1;
  const most = smallest ? Math.floor(length / part.profile_step / smallest + 1 - lead - trail) + 1 : fewest;
  const around = spots => [...(afterPin ? [gap[0]] : []), ...spots, ...(beforePin ? [gap[1]] : [])];
  for (let count = most; count > fewest; count--) {
    const spots = evenSpots(gap, count, lead, trail);
    if (farEnoughApart(part, around(spots), needed)) return spots;
  }
  return evenSpots(gap, fewest, lead, trail);
}

function evenSpots([low, high], count, lead, trail) {
  const cell = (high - low) / (count - 1 + lead + trail);
  return Array.from({length: count}, (_, place) => low + (lead + place) * cell);
}

// Two joints are as far apart as the crow flies on the model that is made.
function farEnoughApart(part, spots, needed) {
  const places = spots.map(spot => placeAt(part, spot));
  return spots.every((spot, i) => i === 0 || Math.hypot(places[i].x - places[i - 1].x, places[i].y - places[i - 1].y) /
    part.profile_step >= Math.max(needed(spots[i - 1]), needed(spot)));
}

// --- which part a spot belongs to ---

const hasRoom = part => part.high > part.low;
// A part with no room has no place of its own to give up, so it keeps all of it and can be chosen on the model.
const isInJunction = (part, distance) => !part.drawn && hasRoom(part) &&
  (part.low > FREE_END_MM && distance < part.low || part.high < part.length - FREE_END_MM && distance > part.high);

// The place on a part's path nearest to a spot. Asked for every cell of the map, so it makes no objects on the
// way. Null when the path is not nearer than `least`.
function nearestOnPart(part, x, y, least) {
  const nodes = part.nodes;
  let best = least * least, distance = -1;
  for (let i = 1; i < nodes.length; i++) {
    const a = nodes[i - 1], b = nodes[i], vx = b.x - a.x, vy = b.y - a.y, wx = x - a.x, wy = y - a.y;
    const square = vx * vx + vy * vy, t = square ? Math.min(1, Math.max(0, (wx * vx + wy * vy) / square)) : 0;
    const gx = wx - vx * t, gy = wy - vy * t, gap = gx * gx + gy * gy;
    if (gap < best) { best = gap; distance = a.d + (b.d - a.d) * t; }
  }
  return distance < 0 ? null : {gap: Math.sqrt(best), d: distance};
}

// The distance along the part whose path comes nearest to a spot of the model.
const distanceNear = (part, x, y) => nearestOnPart(part, x, y, Infinity).d;

// The row of the part at a spot and the distance along it, or null where parts meet. A drawn part wins where it
// covers another one.
function ownerAt(parts, x, y) {
  let best = null, least = Infinity;
  for (let row = parts.length - 1; row >= 0; row--) {
    const part = parts[row], near = nearestOnPart(part, x, y, part.drawn ? Infinity : least);
    if (!near) continue;
    const {gap, d} = near;
    if (part.drawn && gap <= halfWidthAt(part, d) + DRAWN_PART_MARGIN_MM) return {row, distance: d};
    const inJunction = isInJunction(part, d), counted = gap + (inJunction ? JUNCTION_PENALTY_MM : 0);
    if (!part.drawn && counted < least) { least = counted; best = inJunction ? null : {row, distance: d}; }
  }
  return best;
}

// The piece of the part that is drawn as its own: where parts meet, its readings are those of another one. For a
// part without room that is what lies between the two meeting places.
function ownRange(part) {
  if (!hasRoom(part)) return [clamp(part.high, 0, part.length), clamp(part.low, 0, part.length)];
  return [part.low > FREE_END_MM ? part.low : 0, part.high < part.length - FREE_END_MM ? part.high : part.length];
}

// A picture of the footprint, seen from above: per cell the part's row, the place along it as a share of its
// length in two bytes, and 255 (bytes instead of floats, which WebGL 1 need not have).
function partMap(parts, {low, high}) {
  const longest = Math.max(high[0] - low[0], high[1] - low[1]);
  const cell = Math.max(MIN_CELL_MM, longest / (MAP_CELLS - 2 * MAP_MARGIN_CELLS));
  const origin = low.slice(0, 2).map(edge => edge - MAP_MARGIN_CELLS * cell);
  const [width, height] = [0, 1].map(axis => Math.ceil((high[axis] - low[axis]) / cell) + 2 * MAP_MARGIN_CELLS);
  const data = new Uint8Array(width * height * BYTES_PER_CELL).fill(NO_PART), shown = parts.slice(0, NO_PART);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const owner = ownerAt(shown, origin[0] + (column + 0.5) * cell, origin[1] + (row + 0.5) * cell);
      if (!owner) continue;
      const share = Math.round(clamp(owner.distance / shown[owner.row].length, 0, 1) * FRACTION_STEPS);
      data.set([owner.row, share >> 8, share & 255], (row * width + column) * BYTES_PER_CELL);
    }
  }
  return {data, width, height, cell, origin};
}

function rowInMap(map, x, y) {
  const column = Math.floor((x - map.origin[0]) / map.cell), row = Math.floor((y - map.origin[1]) / map.cell);
  if (column < 0 || row < 0 || column >= map.width || row >= map.height) return null;
  const found = map.data[(row * map.width + column) * BYTES_PER_CELL];
  return found === NO_PART ? null : found;
}

// --- what is drawn along a part ---

// Ranges are [start, end] pairs in order that do not touch each other.
function mergeRanges(ranges) {
  const merged = [];
  for (const [start, end] of ranges.filter(([a, b]) => b > a).sort((a, b) => a[0] - b[0])) {
    const last = merged[merged.length - 1];
    if (last && start <= last[1]) last[1] = Math.max(last[1], end);
    else merged.push([start, end]);
  }
  return merged;
}

function subtractRanges(ranges, holes) {
  return mergeRanges(holes).reduce((left, [from, to]) =>
    left.flatMap(([start, end]) => [[start, Math.min(end, from)], [Math.max(start, to), end]]).filter(([a, b]) => b > a), ranges);
}

const cutRanges = (ranges, [low, high]) => ranges.map(([a, b]) => [Math.max(a, low), Math.min(b, high)]).filter(([a, b]) => b > a);

// Where the body is too small for the joint type or does not touch the plate: {width, height} in result mm.
function blockedRanges(part, smallest) {
  const step = part.profile_step, blocked = [];
  part.widths.forEach((width, i) => {
    const fits = width >= smallest.width - FIT_TOLERANCE_MM && part.heights[i] >= smallest.height - FIT_TOLERANCE_MM && part.on_plate[i];
    if (!fits) blocked.push([(i - 0.5) * step, (i + 0.5) * step]);
  });
  return cutRanges(mergeRanges(blocked), [0, part.length]);
}

// Everything drawn on one part, in mm along it. `stretches` is empty for a rigid part; `empty` are the pieces
// that got no joint. Hatching and ends belong to the selected part only. `faint` are skipped joints; `marks` are
// pinned joints and the chosen place, drawn in a lighter coral than the ends.
// `chosen`: the joint chosen in Edit joints, drawn like a held end.
function partLook(part, {stretches, smallest, joints, empty, selected, skipped = [], marks = [], chosen = []}) {
  const blocked = mergeRanges([...blockedRanges(part, smallest), ...empty]);
  const outside = [[0, part.low], [part.high, part.length]];
  return {flexible: subtractRanges(stretches, blocked), stripes: joints, faint: skipped, marks: selected ? marks : [],
    hatched: selected && hasRoom(part) ? cutRanges(mergeRanges([...blocked, ...outside]), [0, part.length]) : [],
    ends: selected ? [...stretches.flat(), ...chosen] : []};
}

const FULL = 255, FAINT_STRIPE = 90, LIGHT_MARK = 150;  // how strongly the 3D view mixes in a mark's color

// The looks as one row of pixels per part: red where it bends, green a joint, blue an end, alpha the hatching.
function stripData(parts, looks) {
  const data = new Uint8Array(STRIP_COLUMNS * Math.max(1, parts.length) * BYTES_PER_CELL);
  looks.forEach((look, row) => {
    const perMm = STRIP_COLUMNS / parts[row].length;
    const fill = (start, end, channel, value = FULL) => {
      const last = Math.min(STRIP_COLUMNS - 1, Math.max(Math.floor(start * perMm), Math.ceil(end * perMm) - 1));
      for (let x = Math.max(0, Math.floor(start * perMm)); x <= last; x++) {
        const at = (row * STRIP_COLUMNS + x) * BYTES_PER_CELL + channel;
        data[at] = Math.max(data[at], value);
      }
    };
    for (const [start, end] of look.flexible) fill(start, end, 0);
    for (const spot of look.faint || []) fill(spot - STRIPE_HALF_WIDTH_MM, spot + STRIPE_HALF_WIDTH_MM, 1, FAINT_STRIPE);
    for (const spot of look.stripes) fill(spot - STRIPE_HALF_WIDTH_MM, spot + STRIPE_HALF_WIDTH_MM, 1);
    for (const spot of look.marks || []) fill(spot - END_HALF_WIDTH_MM, spot + END_HALF_WIDTH_MM, 2, LIGHT_MARK);
    for (const spot of look.ends) fill(spot - END_HALF_WIDTH_MM, spot + END_HALF_WIDTH_MM, 2);
    for (const [start, end] of look.hatched) fill(start, end, 3);
  });
  return {data, width: STRIP_COLUMNS, height: Math.max(1, parts.length)};
}

// The body between two distances, seen from above, as a closed polygon of [x, y] points.
function bandOutline(part, [start, end]) {
  const count = Math.max(1, Math.ceil((end - start) / BAND_STEP_MM)), left = [], right = [];
  for (let i = 0; i <= count; i++) {
    const distance = start + (end - start) * i / count, {x, y, dx, dy} = placeAt(part, distance), half = halfWidthAt(part, distance);
    left.push([x - dy * half, y + dx * half]);
    right.push([x + dy * half, y - dx * half]);
  }
  return [...left, ...right.reverse()];
}

// The two ends of a line across the body, for a joint's stripe seen from above.
function crossLine(part, distance) {
  const {x, y, dx, dy} = placeAt(part, distance), half = halfWidthAt(part, distance);
  return [[x - dy * half, y + dx * half], [x + dy * half, y - dx * half]];
}

// Where the part's number stands: on a free end, which never has a joint to cover, or else in the middle.
function numberSpot(part) {
  if (part.low <= FREE_END_MM) return part.low / 2;
  return part.high >= part.length - FREE_END_MM ? (part.high + part.length) / 2 : (part.low + part.high) / 2;
}

// Which side of the path a part's handles stand on, for the whole part, so that they never change sides while
// they slide: the side nearer to someone who looks from the front.
function handleSide(part) {
  const first = part.nodes[0], last = part.nodes[part.nodes.length - 1];
  return last.x >= first.x ? -1 : 1;
}

const PartsShape = {preparePart, placeAt, halfWidthAt, heightAt, nearestDistance, distanceNear, nearestPart, promisedRoom, spreadSpots, hasRoom,
  ownRange, partMap, rowInMap, mergeRanges, subtractRanges, cutRanges, partLook, stripData, bandOutline, crossLine, numberSpot, handleSide, NO_PART};
if (typeof window !== "undefined") window.PartsShape = PartsShape;
if (typeof module !== "undefined") module.exports = PartsShape;
})();
