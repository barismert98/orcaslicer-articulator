// SPDX-License-Identifier: GPL-3.0-or-later
// A small WebGL 1 viewer for the tab: orbit, zoom toward the pointer, pan, plate grid, the model in its parts'
// colors and a CPU ray cast for picking. No libraries; Z is up and units are mm.
// Matrices are 16-number arrays in column-major order, as WebGL expects.
// Wrapped in a function so its names never clash with the page script that shares the global scope.
(function () {

const FIELD_OF_VIEW = Math.PI / 4;
const NEAR_PLANE = 0.5;
const FAR_PLANE = 20000;
const MAX_PITCH = 89 * Math.PI / 180;
const START_YAW = -Math.PI / 4;
const START_PITCH = Math.PI / 6;
const START_DISTANCE = 400;
const MIN_DISTANCE = 5;
const MAX_DISTANCE = 5000;
const FIT_MARGIN = 1.25;
const ZOOM_PER_WHEEL_STEP = 1.0015;  // per pixel of wheel delta
const ORBIT_RADIANS_PER_PIXEL = 0.006;
const CLICK_MAX_MOVE_PX = 3;
const WHEEL_LINE_MODE = 1;  // WheelEvent.deltaMode for line units
const WHEEL_LINE_PX = 16;
const MAX_WHEEL_DELTA_PX = 120;
const PLATE_SIZE_MM = 256;
const GRID_STEP_MM = 10;
const GRID_MARGIN_MM = 40;  // the grid reaches this far past a mesh larger than the plate
const FRAME_MARGIN = 1.15;  // around what `frame` shows
const COVER_TOLERANCE_MM = 1;  // a spot this close behind the surface still counts as seen
const COVER_ANSWERS_KEPT = 64;  // a held handle asks at a new point every frame; older answers go
const MODEL_COLOR = [0.78, 0.8, 0.84];  // until the parts are known
// The flexible parts' colors, from the approved prototype: on a light ground, in both themes, so that the cobalt
// of a flexible part stands out as in the logo. 0 to 1 each.
const PARTS_BACKGROUND = [0.875, 0.89, 0.902, 1];
const PARTS_GRID_COLOR = [0.76, 0.785, 0.805, 1];
const PARTS_COLORS = {rigid: [0.6, 0.63, 0.66], flexible: [0.122, 0.278, 0.722], stripe: [0.957, 0.945, 0.918],
  grabbed: [1, 0.478, 0.349], hatching: [0.8, 0.56, 0.18]};  // flexible #1F47B8, stripe #F4F1EA, grabbed #FF7A59
const PARTS_LIGHT_DIRECTION = [-0.35, -0.5, 0.85];
const NO_ROW = -1;
const LIGHT_DIRECTION = [0.35, -0.5, 0.8];
const AMBIENT_LIGHT = 0.35;
const FLOATS_PER_VERTEX = 3;
const FLOATS_PER_TRIANGLE = 9;
const PARALLEL_EPSILON = 1e-12;

// ---- Pure math ----

function subtract(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function length(a) { return Math.hypot(a[0], a[1], a[2]); }
function scale(a, factor) { return [a[0] * factor, a[1] * factor, a[2] * factor]; }
function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function normalize(a) {
  const size = length(a);
  return size > 0 ? scale(a, 1 / size) : [0, 0, 0];
}

function lookAt(eye, target, up) {
  const back = normalize(subtract(eye, target));
  const right = normalize(cross(up, back));
  const above = cross(back, right);
  return [right[0], above[0], back[0], 0,
    right[1], above[1], back[1], 0,
    right[2], above[2], back[2], 0,
    -dot(right, eye), -dot(above, eye), -dot(back, eye), 1];
}

function perspective(fieldOfView, aspect, near, far) {
  const focal = 1 / Math.tan(fieldOfView / 2);
  const range = near - far;
  return [focal / aspect, 0, 0, 0, 0, focal, 0, 0, 0, 0, (far + near) / range, -1, 0, 0, 2 * far * near / range, 0];
}

// Returns a * b: b is applied first.
function multiply(a, b) {
  const result = new Array(16).fill(0);
  for (let column = 0; column < 4; column++) {
    for (let row = 0; row < 4; row++) {
      for (let k = 0; k < 4; k++) result[column * 4 + row] += a[k * 4 + row] * b[column * 4 + k];
    }
  }
  return result;
}

// General 4x4 inverse by Gauss-Jordan elimination; returns null when the matrix is singular.
function invert(matrix) {
  const work = [];
  for (let row = 0; row < 4; row++) {
    work.push([0, 1, 2, 3].map(column => matrix[column * 4 + row]).concat([0, 1, 2, 3].map(c => (c === row ? 1 : 0))));
  }
  for (let pivot = 0; pivot < 4; pivot++) {
    let best = pivot;
    for (let row = pivot + 1; row < 4; row++) if (Math.abs(work[row][pivot]) > Math.abs(work[best][pivot])) best = row;
    if (Math.abs(work[best][pivot]) < PARALLEL_EPSILON) return null;
    [work[pivot], work[best]] = [work[best], work[pivot]];
    const divisor = work[pivot][pivot];
    work[pivot] = work[pivot].map(value => value / divisor);
    for (let row = 0; row < 4; row++) {
      if (row === pivot) continue;
      const factor = work[row][pivot];
      work[row] = work[row].map((value, index) => value - factor * work[pivot][index]);
    }
  }
  const result = new Array(16);
  for (let row = 0; row < 4; row++) for (let column = 0; column < 4; column++) result[column * 4 + row] = work[row][4 + column];
  return result;
}

function transformPoint(matrix, point) {
  const [x, y, z] = point;
  const w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15];
  return [(matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]) / w,
    (matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]) / w,
    (matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14]) / w];
}

// A world ray through the pixel (x, y) of a width x height view; y counts down from the top.
function rayFromScreen(inverseViewProjection, x, y, width, height) {
  const ndcX = 2 * x / width - 1;
  const ndcY = 1 - 2 * y / height;
  const near = transformPoint(inverseViewProjection, [ndcX, ndcY, -1]);
  const far = transformPoint(inverseViewProjection, [ndcX, ndcY, 1]);
  return {origin: near, direction: normalize(subtract(far, near))};
}

// Moller-Trumbore, both faces. Returns the distance t > 0 along the ray, or null.
function rayTriangle(origin, direction, a, b, c) {
  const edgeOne = subtract(b, a);
  const edgeTwo = subtract(c, a);
  const pvec = cross(direction, edgeTwo);
  const determinant = dot(edgeOne, pvec);
  if (Math.abs(determinant) < PARALLEL_EPSILON) return null;
  const inverseDeterminant = 1 / determinant;
  const toOrigin = subtract(origin, a);
  const u = dot(toOrigin, pvec) * inverseDeterminant;
  if (u < 0 || u > 1) return null;
  const qvec = cross(toOrigin, edgeOne);
  const v = dot(direction, qvec) * inverseDeterminant;
  if (v < 0 || u + v > 1) return null;
  const t = dot(edgeTwo, qvec) * inverseDeterminant;
  return t > 0 ? t : null;
}

// Tests every triangle of a flat [ax, ay, az, bx, ...] array; returns {t, triangle} for the nearest, or null.
// Written without per-triangle allocation so 60,000 triangles stay fast.
function nearestHit(origin, direction, triangles) {
  let bestT = Infinity;
  let bestTriangle = -1;
  const [ox, oy, oz] = origin;
  const [dx, dy, dz] = direction;
  for (let offset = 0, triangle = 0; offset + FLOATS_PER_TRIANGLE <= triangles.length; offset += FLOATS_PER_TRIANGLE, triangle++) {
    const ax = triangles[offset], ay = triangles[offset + 1], az = triangles[offset + 2];
    const e1x = triangles[offset + 3] - ax, e1y = triangles[offset + 4] - ay, e1z = triangles[offset + 5] - az;
    const e2x = triangles[offset + 6] - ax, e2y = triangles[offset + 7] - ay, e2z = triangles[offset + 8] - az;
    const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
    const determinant = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(determinant) < PARALLEL_EPSILON) continue;
    const inverseDeterminant = 1 / determinant;
    const tx = ox - ax, ty = oy - ay, tz = oz - az;
    const u = (tx * px + ty * py + tz * pz) * inverseDeterminant;
    if (u < 0 || u > 1) continue;
    const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
    const v = (dx * qx + dy * qy + dz * qz) * inverseDeterminant;
    if (v < 0 || u + v > 1) continue;
    const t = (e2x * qx + e2y * qy + e2z * qz) * inverseDeterminant;
    if (t > 0 && t < bestT) { bestT = t; bestTriangle = triangle; }
  }
  return bestTriangle < 0 ? null : {t: bestT, triangle: bestTriangle};
}

// Expands flat positions and flat indices to one 9-number block per triangle.
function expandTriangles(positions, indices) {
  const triangleCount = Math.floor(indices.length / 3);
  const triangles = new Float32Array(triangleCount * FLOATS_PER_TRIANGLE);
  for (let corner = 0; corner < triangleCount * 3; corner++) {
    const source = indices[corner] * FLOATS_PER_VERTEX;
    for (let axis = 0; axis < FLOATS_PER_VERTEX; axis++) {
      triangles[corner * FLOATS_PER_VERTEX + axis] = positions[source + axis];
    }
  }
  return triangles;
}

// One face normal per vertex, so the shader needs no derivatives extension.
function faceNormals(triangles) {
  const normals = new Float32Array(triangles.length);
  for (let offset = 0; offset + FLOATS_PER_TRIANGLE <= triangles.length; offset += FLOATS_PER_TRIANGLE) {
    const a = [triangles[offset], triangles[offset + 1], triangles[offset + 2]];
    const b = [triangles[offset + 3], triangles[offset + 4], triangles[offset + 5]];
    const c = [triangles[offset + 6], triangles[offset + 7], triangles[offset + 8]];
    const normal = normalize(cross(subtract(b, a), subtract(c, a)));
    for (let corner = 0; corner < 3; corner++) normals.set(normal, offset + corner * FLOATS_PER_VERTEX);
  }
  return normals;
}

function boundsOf(triangles) {
  if (!triangles.length) return null;
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < triangles.length; i++) {
    const axis = i % FLOATS_PER_VERTEX;
    if (triangles[i] < low[axis]) low[axis] = triangles[i];
    if (triangles[i] > high[axis]) high[axis] = triangles[i];
  }
  return {low, high};
}

function cameraEye(camera) {
  const horizontal = Math.cos(camera.pitch) * camera.distance;
  return [camera.target[0] + Math.sin(camera.yaw) * horizontal,
    camera.target[1] - Math.cos(camera.yaw) * horizontal,
    camera.target[2] + Math.sin(camera.pitch) * camera.distance];
}

function clamp(value, low, high) { return Math.min(high, Math.max(low, value)); }

// How far back a camera looking along the angles must stand from `target` to see every point. `tangents` are
// those of half the view's width and half its height.
function distanceToSee(points, target, yaw, pitch, tangents) {
  const away = subtract(cameraEye({yaw, pitch, distance: 1, target}), target);
  const right = normalize(cross([0, 0, 1], away)), above = cross(away, right);
  return Math.max(...points.map(point => {
    const offset = subtract(point, target);
    return dot(offset, away) + Math.max(Math.abs(dot(offset, right)) / tangents[0], Math.abs(dot(offset, above)) / tangents[1]);
  }));
}

function boxCorners({low, high}) {
  return [0, 1, 2, 3, 4, 5, 6, 7].map(corner => [0, 1, 2].map(axis => corner >> axis & 1 ? high[axis] : low[axis]));
}

// ---- The grid ----

// The plate grid, centered under the mesh bounds and at least the plate in extent. Lines fall on whole
// grid steps of the world axes, so they read as mm marks. Without a mesh it is the plate itself.
function plateGrid(bounds) {
  const center = bounds ? [(bounds.low[0] + bounds.high[0]) / 2, (bounds.low[1] + bounds.high[1]) / 2] : [PLATE_SIZE_MM / 2, PLATE_SIZE_MM / 2];
  const extent = bounds
    ? Math.max(PLATE_SIZE_MM, bounds.high[0] - bounds.low[0] + 2 * GRID_MARGIN_MM, bounds.high[1] - bounds.low[1] + 2 * GRID_MARGIN_MM)
    : PLATE_SIZE_MM;
  const snap = (value, round) => round(value / GRID_STEP_MM) * GRID_STEP_MM;
  const low = center.map(c => snap(c - extent / 2, Math.floor));
  const high = center.map(c => snap(c + extent / 2, Math.ceil));
  const lines = [];
  for (let at = low[0]; at <= high[0]; at += GRID_STEP_MM) lines.push(at, low[1], 0, at, high[1], 0);
  for (let at = low[1]; at <= high[1]; at += GRID_STEP_MM) lines.push(low[0], at, 0, high[0], at, 0);
  return {lines: new Float32Array(lines), range: {low, high}};
}

// ---- WebGL plumbing ----

const MODEL_VERTEX = `attribute vec3 position; attribute vec3 normal; uniform mat4 viewProjection; varying vec3 faceNormal;
void main() { faceNormal = normal; gl_Position = viewProjection * vec4(position, 1.0); }`;
const MODEL_FRAGMENT = `precision mediump float; varying vec3 faceNormal; uniform vec3 color; uniform vec3 lightDirection; uniform float ambient;
void main() { float lit = abs(dot(normalize(faceNormal), normalize(lightDirection)));
  gl_FragColor = vec4(color * (ambient + (1.0 - ambient) * lit), 1.0); }`;
// The model in its parts' colors. `partMap` says which part a spot seen from above belongs to and how far along it;
// `strips` holds one row of pixels per part with what is drawn along it (parts_shape.js makes both). A cell's bytes
// cannot be blended by the texture unit, so the place along the part is blended here, between cells of one part.
const PARTS_VERTEX = `attribute vec3 position; attribute vec3 normal; uniform mat4 viewProjection; varying vec3 faceNormal; varying vec3 spot;
void main() { faceNormal = normal; spot = position; gl_Position = viewProjection * vec4(position, 1.0); }`;
const PARTS_FRAGMENT = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec3 faceNormal; varying vec3 spot;
uniform sampler2D partMap; uniform sampler2D strips;
uniform vec2 mapOrigin; uniform vec2 mapSize; uniform float mapCell; uniform float rowCount;
uniform float selectedRow; uniform float hoveredRow;
uniform vec3 rigid; uniform vec3 flexible; uniform vec3 stripe; uniform vec3 grabbed; uniform vec3 hatching; uniform vec3 lightDirection;
const float NO_PART = 254.5; const float SAME_STRETCH = 0.06;
const float HATCH_PERIOD = 3.2; const float HATCH_SHARE = 0.38;
vec4 cellAt(vec2 cell) { return texture2D(partMap, (cell + 0.5) / mapSize); }
float rowOf(vec4 cell) { return floor(cell.r * 255.0 + 0.5); }
float shareOf(vec4 cell) { return (floor(cell.g * 255.0 + 0.5) * 256.0 + floor(cell.b * 255.0 + 0.5)) / 65535.0; }
void main() {
  vec2 at = (spot.xy - mapOrigin) / mapCell - 0.5; vec2 first = floor(at); vec2 part = at - first;
  vec4 own = cellAt(floor(at + 0.5)); float row = rowOf(own); float share = shareOf(own);
  float sum = 0.0; float weights = 0.0;
  for (int i = 0; i < 4; i++) {
    vec2 step = vec2(i == 1 || i == 3 ? 1.0 : 0.0, i > 1 ? 1.0 : 0.0);
    vec4 cell = cellAt(first + step);
    if (abs(rowOf(cell) - row) > 0.5 || abs(shareOf(cell) - share) > SAME_STRETCH) continue;
    vec2 near = mix(1.0 - part, part, step); float weight = near.x * near.y;
    sum += weight * shareOf(cell); weights += weight;
  }
  if (weights > 0.0) share = sum / weights;
  vec3 color = rigid;
  if (row < NO_PART) {
    vec4 drawn = texture2D(strips, vec2(share, (row + 0.5) / rowCount));
    color = mix(color, flexible, drawn.r);
    if (fract((spot.x + spot.y + spot.z) / HATCH_PERIOD) < HATCH_SHARE) color = mix(color, hatching, drawn.a);
    color = mix(color, stripe, drawn.g);
    color = mix(color, grabbed, drawn.b);
    if (abs(row - hoveredRow) < 0.5) color = mix(color, vec3(1.0), 0.28);
    if (selectedRow >= 0.0 && abs(row - selectedRow) > 0.5) color = mix(color, vec3(0.72), 0.4);
  }
  float lit = 0.55 + 0.5 * max(0.0, dot(normalize(faceNormal), normalize(lightDirection)));
  gl_FragColor = vec4(color * lit, 1.0);
}`;
const FLAT_VERTEX = `attribute vec3 position; uniform mat4 viewProjection; void main() { gl_Position = viewProjection * vec4(position, 1.0); }`;
const FLAT_FRAGMENT = `precision mediump float; uniform vec4 color; void main() { gl_FragColor = color; }`;

function compileProgram(gl, vertexSource, fragmentSource) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) || "shader failed");
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || "link failed");
  return program;
}

function uploadBuffer(gl, data) {
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  return buffer;
}

const namesIn = (source, kind) => [...source.matchAll(new RegExp(`${kind} \\w+ (\\w+);`, "g"))].map(match => match[1]);

// A program with the places of its uniforms and attributes by name.
function programWithSpots(gl, vertexSource, fragmentSource) {
  const program = compileProgram(gl, vertexSource, fragmentSource);
  const spots = {program};
  for (const name of namesIn(vertexSource, "attribute")) spots[name] = gl.getAttribLocation(program, name);
  for (const name of namesIn(vertexSource + fragmentSource, "uniform")) spots[name] = gl.getUniformLocation(program, name);
  return spots;
}

// A texture of bytes whose size need not be a power of two, which WebGL 1 allows only without repeating.
function byteTexture(gl, filter) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, value);
  return texture;
}

function fillTexture(gl, texture, {data, width, height}) {
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
}

// The GPU's name for the log; the unmasked name when the browser allows it.
function rendererName(gl) {
  try {
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    return String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || "");
  } catch (error) {
    return "";
  }
}

function getWebGl(canvas) {
  try {
    return canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  } catch (error) {
    return null;
  }
}

// ---- The viewer ----

// Returns a viewer, or null when the canvas has no WebGL.
function createViewer(canvas) {
  const gl = getWebGl(canvas);
  if (!gl) return null;
  let modelProgram, flatProgram, partsSpots;
  try {
    modelProgram = compileProgram(gl, MODEL_VERTEX, MODEL_FRAGMENT);
    flatProgram = compileProgram(gl, FLAT_VERTEX, FLAT_FRAGMENT);
    partsSpots = programWithSpots(gl, PARTS_VERTEX, PARTS_FRAGMENT);
  } catch (error) {
    console.warn("Articulator viewer: " + error.message);
    return null;
  }
  const flatSpots = {viewProjection: gl.getUniformLocation(flatProgram, "viewProjection"), color: gl.getUniformLocation(flatProgram, "color"),
    position: gl.getAttribLocation(flatProgram, "position")};
  const modelSpots = {viewProjection: gl.getUniformLocation(modelProgram, "viewProjection"), color: gl.getUniformLocation(modelProgram, "color"),
    lightDirection: gl.getUniformLocation(modelProgram, "lightDirection"), ambient: gl.getUniformLocation(modelProgram, "ambient"),
    position: gl.getAttribLocation(modelProgram, "position"), normal: gl.getAttribLocation(modelProgram, "normal")};
  if (canvas.style) canvas.style.touchAction = "none";
  const camera = {yaw: START_YAW, pitch: START_PITCH, distance: START_DISTANCE, target: [PLATE_SIZE_MM / 2, PLATE_SIZE_MM / 2, 0]};
  let grid = null;  // {buffer, count}; rebuilt under the mesh whenever the mesh changes
  function setGrid(bounds) {
    const made = plateGrid(bounds);
    if (grid) gl.deleteBuffer(grid.buffer);
    grid = {buffer: uploadBuffer(gl, made.lines), count: made.lines.length / FLOATS_PER_VERTEX};
    viewer.gridRange = made.range;
  }
  let triangles = new Float32Array(0);
  let model = null;  // {positionBuffer, normalBuffer, vertexCount}
  let paint = null;  // the flexible parts' colors, {map, rowCount, selected, hovered}, or null for a plain model
  const paintTextures = {map: byteTexture(gl, gl.NEAREST), strips: byteTexture(gl, gl.LINEAR)};
  let cachedView = null;
  let fitPending = false;  // a fit asked for while the canvas was hidden runs on the first render with area

  // CSS-pixel size of the canvas; all picking math uses it, the drawing buffer is scaled separately.
  function size() {
    const rect = canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : {left: 0, top: 0, width: canvas.width, height: canvas.height};
    return {left: rect.left, top: rect.top, width: rect.width, height: rect.height};
  }

  // False while the canvas is hidden (display:none tab or ancestor); nothing is drawn or picked then.
  function hasArea() {
    const {width, height} = size();
    return width > 0 && height > 0;
  }

  function viewMatrices() {
    const {width, height} = size();
    const view = lookAt(cameraEye(camera), camera.target, [0, 0, 1]);
    const projection = perspective(FIELD_OF_VIEW, width / Math.max(height, 1), NEAR_PLANE, FAR_PLANE);
    const viewProjection = multiply(projection, view);
    cachedView = {view, viewProjection, inverse: invert(viewProjection)};
    return cachedView;
  }

  function rayAt(clientX, clientY) {
    if (!hasArea()) return null;
    const {left, top, width, height} = size();
    const {inverse} = viewMatrices();
    return inverse ? rayFromScreen(inverse, clientX - left, clientY - top, width, height) : null;
  }

  // Client-pixel position of a world point; visible is false when it lies behind the camera.
  function screenOf(point) {
    const {left, top, width, height} = size();
    if (!hasArea()) return {x: NaN, y: NaN, visible: false};
    const {viewProjection} = viewMatrices();
    const w = viewProjection[3] * point[0] + viewProjection[7] * point[1] + viewProjection[11] * point[2] + viewProjection[15];
    if (w <= 0) return {x: NaN, y: NaN, visible: false};
    const ndc = transformPoint(viewProjection, point);
    return {x: left + (ndc[0] + 1) / 2 * width, y: top + (1 - ndc[1]) / 2 * height, visible: true};
  }

  // The same for many points at once: a function of x, y, z that stays right until the view moves.
  function projector() {
    const {left, top, width, height} = size(), {viewProjection: m} = viewMatrices();
    return (x, y, z) => {
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      return {x: left + ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2 * width,
        y: top + (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2 * height, visible: w > 0};
    };
  }

  // Whether the model hides a point from the camera. Each answer scans every triangle, so it is kept until the
  // camera or the mesh changes: the handles ask after every frame.
  const coverAnswers = new Map();
  let coverSeenFrom = "", coverMesh = null;
  function isCovered(point) {
    const eye = cameraEye(camera), seenFrom = eye.join(",");
    if (seenFrom !== coverSeenFrom || coverMesh !== triangles || coverAnswers.size >= COVER_ANSWERS_KEPT) {
      coverAnswers.clear();
      coverSeenFrom = seenFrom;
      coverMesh = triangles;
    }
    const key = point.join(",");
    if (!coverAnswers.has(key)) coverAnswers.set(key, scanCovered(eye, point));
    return coverAnswers.get(key);
  }

  function scanCovered(eye, point) {
    const toPoint = subtract(point, eye), distance = length(toPoint);
    const hit = nearestHit(eye, scale(toPoint, 1 / distance), triangles);
    return hit !== null && hit.t < distance - COVER_TOLERANCE_MM;
  }

  // keepCamera: the same object sent again, so the user's view stays where it was.
  function setMesh(positions, indices, keepCamera) {
    triangles = expandTriangles(positions, indices);
    const normals = faceNormals(triangles);
    if (model) { gl.deleteBuffer(model.positionBuffer); gl.deleteBuffer(model.normalBuffer); }
    model = {positionBuffer: uploadBuffer(gl, triangles), normalBuffer: uploadBuffer(gl, normals), vertexCount: triangles.length / FLOATS_PER_VERTEX};
    setGrid(boundsOf(triangles));
    if (keepCamera) render(); else fit();
  }

  function fitCamera() {
    const bounds = boundsOf(triangles);
    if (bounds) {
      const size3 = subtract(bounds.high, bounds.low);
      camera.target = add(bounds.low, scale(size3, 0.5));
      const radius = Math.max(length(size3) / 2, 1);
      const {width, height} = size();
      const verticalHalf = FIELD_OF_VIEW / 2;
      const horizontalHalf = Math.atan(Math.tan(verticalHalf) * width / Math.max(height, 1));
      camera.distance = clamp(radius / Math.sin(Math.min(verticalHalf, horizontalHalf)) * FIT_MARGIN, MIN_DISTANCE, MAX_DISTANCE);
    } else {
      camera.target = [PLATE_SIZE_MM / 2, PLATE_SIZE_MM / 2, 0];
      camera.distance = START_DISTANCE;
    }
    camera.yaw = START_YAW;
    camera.pitch = START_PITCH;
  }

  // Turns the camera to the angles and moves it so that every point is in view.
  function frameCamera(points, {yaw, pitch}) {
    const {width, height} = size(), vertical = Math.tan(FIELD_OF_VIEW / 2);
    const tangents = [vertical * width / Math.max(height, 1), vertical];
    camera.target = [0, 1, 2].map(axis => {
      const values = points.map(point => point[axis]);
      return (Math.min(...values) + Math.max(...values)) / 2;
    });
    camera.distance = clamp(distanceToSee(points, camera.target, yaw, pitch, tangents) * FRAME_MARGIN, MIN_DISTANCE, MAX_DISTANCE);
    Object.assign(camera, {yaw, pitch});
  }

  function frame(points, angles) {
    if (!hasArea() || !points.length) return;
    frameCamera(points, angles);
    render();
  }

  // A hidden canvas has no width to fit to, so the fit waits until render finds area.
  function fit() {
    if (hasArea()) fitToView(); else fitPending = true;
    render();
  }

  function fitToView() {
    const bounds = boundsOf(triangles);
    if (viewer.homeView && bounds) frameCamera(boxCorners(bounds), viewer.homeView);
    else fitCamera();
  }

  // The parts' colors (see parts_shape.js), {map, strips, selected, hovered}; null goes back to the plain model.
  // The map is uploaded again only when it is another one.
  function setParts(parts) {
    if (parts) {
      if (!paint || paint.map !== parts.map) fillTexture(gl, paintTextures.map, parts.map);
      fillTexture(gl, paintTextures.strips, parts.strips);
    }
    paint = parts && {map: parts.map, rowCount: parts.strips.height, selected: parts.selected ?? NO_ROW, hovered: parts.hovered ?? NO_ROW};
    render();
  }

  function setHoveredPart(row) {
    if (!paint) return;
    paint.hovered = row ?? NO_ROW;
    render();
  }

  // The surface point under the pointer, or null when the ray misses the model.
  function pick(clientX, clientY) {
    const ray = rayAt(clientX, clientY);
    const hit = ray && nearestHit(ray.origin, ray.direction, triangles);
    return hit ? add(ray.origin, scale(ray.direction, hit.t)) : null;
  }

  function bindPositions(location, buffer) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, FLOATS_PER_VERTEX, gl.FLOAT, false, 0, 0);
  }

  function drawGrid() {
    gl.useProgram(flatProgram);
    gl.uniformMatrix4fv(flatSpots.viewProjection, false, new Float32Array(cachedView.viewProjection));
    gl.uniform4fv(flatSpots.color, new Float32Array(PARTS_GRID_COLOR));
    bindPositions(flatSpots.position, grid.buffer);
    gl.drawArrays(gl.LINES, 0, grid.count);
  }

  function bindTexture(unit, texture, spot) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(spot, unit);
  }

  function drawModelBuffers(spots) {
    bindPositions(spots.position, model.positionBuffer);
    bindPositions(spots.normal, model.normalBuffer);
    gl.drawArrays(gl.TRIANGLES, 0, model.vertexCount);
    gl.disableVertexAttribArray(spots.normal);  // left on, the next model's first frame loses its grid
  }

  function drawPaintedModel() {
    const {map, rowCount, selected, hovered} = paint;
    gl.useProgram(partsSpots.program);
    gl.uniformMatrix4fv(partsSpots.viewProjection, false, new Float32Array(cachedView.viewProjection));
    for (const [name, color] of Object.entries(PARTS_COLORS)) gl.uniform3fv(partsSpots[name], new Float32Array(color));
    gl.uniform3fv(partsSpots.lightDirection, new Float32Array(PARTS_LIGHT_DIRECTION));
    gl.uniform2fv(partsSpots.mapOrigin, new Float32Array(map.origin));
    gl.uniform2fv(partsSpots.mapSize, new Float32Array([map.width, map.height]));
    for (const [name, value] of [["mapCell", map.cell], ["rowCount", rowCount], ["selectedRow", selected], ["hoveredRow", hovered]]) {
      gl.uniform1f(partsSpots[name], value);
    }
    bindTexture(1, paintTextures.strips, partsSpots.strips);
    bindTexture(0, paintTextures.map, partsSpots.partMap);  // last, so that unit 0 stays the one uploads go through
    drawModelBuffers(partsSpots);
  }

  function drawModel() {
    if (!model) return;
    if (paint) { drawPaintedModel(); return; }
    gl.useProgram(modelProgram);
    gl.uniformMatrix4fv(modelSpots.viewProjection, false, new Float32Array(cachedView.viewProjection));
    gl.uniform3fv(modelSpots.color, new Float32Array(MODEL_COLOR));
    gl.uniform3fv(modelSpots.lightDirection, new Float32Array(LIGHT_DIRECTION));
    gl.uniform1f(modelSpots.ambient, AMBIENT_LIGHT);
    drawModelBuffers(modelSpots);
  }

  // The drawing buffer follows the CSS size times the device pixel ratio.
  function syncBufferSize() {
    const {width, height} = size();
    const ratio = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
    const bufferWidth = Math.max(1, Math.round(width * ratio));
    const bufferHeight = Math.max(1, Math.round(height * ratio));
    if (canvas.width !== bufferWidth) canvas.width = bufferWidth;
    if (canvas.height !== bufferHeight) canvas.height = bufferHeight;
  }

  function render() {
    if (!hasArea()) return;
    if (fitPending) { fitPending = false; fitToView(); }
    syncBufferSize();  // compares against the current devicePixelRatio every time, so a changed ratio is picked up
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(...PARTS_BACKGROUND);
    gl.enable(gl.DEPTH_TEST);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    viewMatrices();
    drawGrid();
    drawModel();
    if (viewer.onrender) viewer.onrender();
  }

  // ---- Pointer controls ----

  // onpointerdown(event) may return true to claim the press (a joint or a drawn path); the view then neither
  // orbits nor reports a click, and the claimer handles the moves. onrender runs after every frame.
  // homeView: the angles {yaw, pitch} that `fit` turns to, or null for the viewer's own. isClick: whether a press that
  // moved this many px is a click.
  const viewer = {setMesh, setParts, setHoveredPart, fit, frame, pick, projector, isCovered,
    render, camera, renderer: rendererName(gl), gridRange: null, homeView: null, isClick: moved => moved <= CLICK_MAX_MOVE_PX,
    onclick: null, onpointerdown: null, onrender: null};

  function orbit(deltaX, deltaY) {
    camera.yaw -= deltaX * ORBIT_RADIANS_PER_PIXEL;
    camera.pitch = clamp(camera.pitch + deltaY * ORBIT_RADIANS_PER_PIXEL, -MAX_PITCH, MAX_PITCH);
  }

  function pan(deltaX, deltaY) {
    const {view} = viewMatrices();
    const {height} = size();
    if (height <= 0) return;
    const perPixel = 2 * Math.tan(FIELD_OF_VIEW / 2) * camera.distance / height;
    const right = [view[0], view[4], view[8]];
    const up = [view[1], view[5], view[9]];
    camera.target = add(camera.target, add(scale(right, -deltaX * perPixel), scale(up, deltaY * perPixel)));
  }

  // Zooming keeps the point under the pointer fixed on the plane through the target.
  function zoom(clientX, clientY, wheelDelta) {
    const newDistance = clamp(camera.distance * Math.pow(ZOOM_PER_WHEEL_STEP, wheelDelta), MIN_DISTANCE, MAX_DISTANCE);
    const ray = rayAt(clientX, clientY);
    if (ray) {
      const {view} = cachedView;
      const forward = [-view[2], -view[6], -view[10]];
      const along = dot(subtract(camera.target, ray.origin), forward) / dot(ray.direction, forward);
      const anchor = add(ray.origin, scale(ray.direction, along));
      const ratio = newDistance / camera.distance;
      camera.target = add(anchor, scale(subtract(camera.target, anchor), ratio));
    }
    camera.distance = newDistance;
  }

  function attachControls() {
    if (typeof canvas.addEventListener !== "function") return;
    let drag = null;
    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("pointerdown", event => {
      if (viewer.onpointerdown && viewer.onpointerdown(event)) { drag = null; return; }
      drag = {x: event.clientX, y: event.clientY, startX: event.clientX, startY: event.clientY,
        panning: event.button === 2 || event.button === 1 || event.shiftKey, moved: false};
      try { canvas.setPointerCapture(event.pointerId); } catch (error) { /* the pointer is already gone */ }
    });
    canvas.addEventListener("pointermove", event => {
      if (!drag) return;
      if (!viewer.isClick(Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY))) drag.moved = true;
      if (drag.moved) (drag.panning ? pan : orbit)(event.clientX - drag.x, event.clientY - drag.y);
      drag.x = event.clientX;
      drag.y = event.clientY;
      if (drag.moved) render();
    });
    canvas.addEventListener("pointerup", event => {
      const finished = drag;
      drag = null;
      if (finished && !finished.moved && event.button === 0 && !finished.panning && viewer.onclick) viewer.onclick(event.clientX, event.clientY);
    });
    const endDrag = () => { drag = null; };
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("lostpointercapture", endDrag);
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      const pixels = event.deltaMode === WHEEL_LINE_MODE ? event.deltaY * WHEEL_LINE_PX : event.deltaY;
      zoom(event.clientX, event.clientY, clamp(pixels, -MAX_WHEEL_DELTA_PX, MAX_WHEEL_DELTA_PX));
      render();
    }, {passive: false});
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(() => render()).observe(canvas);
  }
  setGrid(null);
  attachControls();
  return viewer;
}

const Viewer3D = {lookAt, perspective, multiply, invert, rayFromScreen, rayTriangle, nearestHit, plateGrid, cameraEye, distanceToSee, boxCorners, createViewer};
if (typeof window !== "undefined") window.Viewer3D = Viewer3D;
if (typeof module !== "undefined") module.exports = Viewer3D;
})();
