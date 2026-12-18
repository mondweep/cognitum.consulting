// A small, original 2D racing simulator: closed circuits with walls and cone obstacles,
// a car with throttle/brake/steer and a grip limit, and 9 distance sensors.
// Deterministic given a seed, so every memory backend sees exactly the same world.

export function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

// Circuit catalogue. Shapes come from a radius function r(t) = R(1 + sum a_k sin(k t + p_k)).
// 0-3 are used for training, 4-5 are never driven during training (held-out circuits).
export const CIRCUITS = [
  { name: 'oval',          R: 60, harm: [[2, 0.25, 0]],                        width: 11, cones: 0, seed: 11 },
  { name: 'kidney',        R: 60, harm: [[2, 0.15, 0.3], [3, 0.18, 1.1]],      width: 10, cones: 0, seed: 12 },
  { name: 'cone-alley',    R: 65, harm: [[2, 0.2, 0.9]],                        width: 12, cones: 14, seed: 13 },
  { name: 'chicanes',      R: 65, harm: [[3, 0.12, 0.2], [5, 0.07, 2.0]],      width: 10, cones: 6, seed: 14 },
  { name: 'hairpins (unseen)', R: 62, harm: [[2, 0.18, 2.2], [4, 0.13, 0.4]],  width: 9.5, cones: 0, seed: 15 },
  { name: 'cone-twister (unseen)', R: 66, harm: [[3, 0.16, 1.7], [4, 0.06, 0.1]], width: 11, cones: 10, seed: 16 },
];

const CELL = 0.5;

export function buildTrack(spec) {
  const N = 480, pts = [];
  for (let i = 0; i < N; i++) {
    const t = (i / N) * 2 * Math.PI;
    let r = 1; for (const [k, a, p] of spec.harm) r += a * Math.sin(k * t + p);
    pts.push([spec.R * r * Math.cos(t), spec.R * r * Math.sin(t)]);
  }
  let len = 0;
  for (let i = 0; i < N; i++) { const a = pts[i], b = pts[(i + 1) % N]; len += Math.hypot(b[0] - a[0], b[1] - a[1]); }
  // cones: alternate sides, keep a gap the car can pass through
  const R = rng(spec.seed), cones = [];
  for (let c = 0; c < spec.cones; c++) {
    const i = Math.floor(((c + 0.5 + (R() - 0.5) * 0.5) / spec.cones) * N) % N;
    const [x0, y0] = pts[i], [x1, y1] = pts[(i + 1) % N];
    const tx = x1 - x0, ty = y1 - y0, tl = Math.hypot(tx, ty), nx = -ty / tl, ny = tx / tl;
    const side = c % 2 ? 1 : -1, off = side * spec.width * (0.12 + 0.12 * R());
    cones.push([x0 + nx * off, y0 + ny * off, 1.8]);
  }
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of pts) { minX = Math.min(minX, x); minY = Math.min(minY, y); maxX = Math.max(maxX, x); maxY = Math.max(maxY, y); }
  const pad = spec.width + 4; minX -= pad; minY -= pad; maxX += pad; maxY += pad;
  const W = Math.ceil((maxX - minX) / CELL), H = Math.ceil((maxY - minY) / CELL);
  const grid = new Uint8Array(W * H);
  const half = spec.width / 2, half2 = half * half;
  // rasterise: mark cells within half-width of any centreline segment
  for (let i = 0; i < N; i++) {
    const [ax, ay] = pts[i], [bx, by] = pts[(i + 1) % N];
    const x0 = Math.floor((Math.min(ax, bx) - half - minX) / CELL), x1 = Math.ceil((Math.max(ax, bx) + half - minX) / CELL);
    const y0 = Math.floor((Math.min(ay, by) - half - minY) / CELL), y1 = Math.ceil((Math.max(ay, by) + half - minY) / CELL);
    const dx = bx - ax, dy = by - ay, dd = dx * dx + dy * dy;
    for (let gy = y0; gy <= y1; gy++) for (let gx = x0; gx <= x1; gx++) {
      const px = minX + (gx + 0.5) * CELL, py = minY + (gy + 0.5) * CELL;
      let u = ((px - ax) * dx + (py - ay) * dy) / dd; u = u < 0 ? 0 : u > 1 ? 1 : u;
      const ex = ax + u * dx - px, ey = ay + u * dy - py;
      if (ex * ex + ey * ey <= half2) grid[gy * W + gx] = 1;
    }
  }
  for (const [cx, cy, cr] of cones) {
    for (let gy = Math.floor((cy - cr - minY) / CELL); gy <= Math.ceil((cy + cr - minY) / CELL); gy++)
      for (let gx = Math.floor((cx - cr - minX) / CELL); gx <= Math.ceil((cx + cr - minX) / CELL); gx++) {
        const px = minX + (gx + 0.5) * CELL, py = minY + (gy + 0.5) * CELL;
        if ((px - cx) ** 2 + (py - cy) ** 2 <= cr * cr) grid[gy * W + gx] = 0;
      }
  }
  return { spec, pts, N, len, cones, grid, W, H, minX, minY };
}

function free(T, x, y) {
  const gx = Math.floor((x - T.minX) / CELL), gy = Math.floor((y - T.minY) / CELL);
  if (gx < 0 || gy < 0 || gx >= T.W || gy >= T.H) return false;
  return T.grid[gy * T.W + gx] === 1;
}

export const RAY_ANGLES = [-90, -60, -35, -15, 0, 15, 35, 60, 90].map((d) => (d * Math.PI) / 180);
const RANGE = 30, VMAX = 1.3;
export const STATE_DIM = RAY_ANGLES.length + 1;
// 9 actions: steer {-1,0,1} x throttle {-1 brake, 0 coast, +1 accelerate}
export const ACTIONS = [];
for (const s of [-1, 0, 1]) for (const th of [-1, 0, 1]) ACTIONS.push([s, th]);

export function sense(T, car) {
  const out = new Array(STATE_DIM);
  for (let r = 0; r < RAY_ANGLES.length; r++) {
    const a = car.h + RAY_ANGLES[r], cx = Math.cos(a), cy = Math.sin(a);
    let d = 0; while (d < RANGE && free(T, car.x + cx * d, car.y + cy * d)) d += 0.5;
    out[r] = d / RANGE;
  }
  out[RAY_ANGLES.length] = car.v / VMAX;
  return out;
}

function nearestIdx(T, x, y, hint) {
  let best = hint, bd = Infinity;
  for (let o = -12; o <= 12; o++) {
    const i = (hint + o + T.N) % T.N, [px, py] = T.pts[i];
    const d = (px - x) ** 2 + (py - y) ** 2; if (d < bd) { bd = d; best = i; }
  }
  return best;
}

export function startCar(T, idx) {
  const [x, y] = T.pts[idx], [x1, y1] = T.pts[(idx + 1) % T.N];
  return { x, y, h: Math.atan2(y1 - y, x1 - x), v: 0.3, idx, dist: 0, crashed: false };
}

// Advance one decision (2 physics ticks). Returns the reward (metres of progress, -10 on crash).
export function step(T, car, action) {
  const [s, th] = ACTIONS[action];
  let reward = 0;
  for (let k = 0; k < 2; k++) {
    car.v = Math.max(0.1, Math.min(VMAX, car.v + 0.05 * th - 0.008));
    const turn = 0.11 * s;
    if (Math.abs(turn) * car.v > 0.115) { car.crashed = true; return -10; } // spun out: took the turn too fast
    car.h += turn;
    car.x += Math.cos(car.h) * car.v; car.y += Math.sin(car.h) * car.v;
    if (!free(T, car.x, car.y)) { car.crashed = true; return -10; }
    const ni = nearestIdx(T, car.x, car.y, car.idx);
    let di = ni - car.idx; if (di > T.N / 2) di -= T.N; if (di < -T.N / 2) di += T.N;
    const segLen = T.len / T.N; // centreline points are close to evenly spaced
    reward += di * segLen; car.dist += di * segLen; car.idx = ni;
  }
  return reward;
}
