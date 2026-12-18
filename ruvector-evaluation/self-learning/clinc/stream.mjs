// "Learns from use" on public data: CLINC150 intents arrive as a stream of user requests.
// For each request the system predicts an intent from its memory of past requests (k-NN vote),
// then receives feedback (the correct intent) and stores it. We measure accuracy on a fixed,
// held-out test sample as feedback accumulates, for every memory backend.
//
// usage: node clinc/stream.mjs <exact|pgvector|ruvector|ruvector-sona> [seed]
import fs from 'node:fs';
import { makeMemory } from '../backends.mjs';
import { rng } from '../racing/sim.mjs';

const [kind = 'exact', seedArg = '1'] = process.argv.slice(2);
const DATASET = process.env.DATASET || 'clinc'; // 'clinc' or 'banking77'
const dir = new URL(DATASET === 'clinc' ? './data/' : '../banking77/data/', import.meta.url);
const meta = JSON.parse(fs.readFileSync(new URL('meta.json', dir)));
const D = meta.dim;
const load = (f, n) => { const b = fs.readFileSync(new URL(f, dir)); const a = new Float32Array(b.buffer, b.byteOffset, n * D); return (i) => a.subarray(i * D, (i + 1) * D); };
const tr = load('train.f32', meta.train.length), te = load('test.f32', meta.test.length);

const R = rng(77 + +seedArg);
const shuffle = (xs) => { for (let i = xs.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [xs[i], xs[j]] = [xs[j], xs[i]]; } return xs; };
const order = shuffle([...meta.train.keys()]);
const testIdx = shuffle([...meta.test.keys()]).slice(0, 1500);
const CHECK = new Set([150, 300, 600, 1200, 2400, 4800, 9600, 15000]);
const K = 5;

const mem = makeMemory(kind, D, { forceEvery: 500 }); await mem.init();
const vote = (nb) => { const s = new Map(); for (const { a, d } of nb) s.set(a, (s.get(a) || 0) + 1 / (d + 1e-3)); let b = -1, bv = -1; for (const [a, v] of s) if (v > bv) { bv = v; b = a; } return b; };

const curve = []; let seen = 0, onlineHits = 0; const t0 = Date.now(); let qms = [];
async function check() {
  let hit = 0; qms = [];
  for (const i of testIdx) { const t = process.hrtime.bigint(); const nb = await mem.knn(te(i), K); qms.push(Number(process.hrtime.bigint() - t) / 1e6); if (vote(nb) === meta.test[i]) hit++; }
  qms.sort((a, b) => a - b);
  const row = { feedbackItems: seen, testAccuracy: hit / testIdx.length, onlineAccuracy: seen ? onlineHits / seen : null, knnMsP50: qms[qms.length >> 1], sonaDrift: mem.drift ? mem.drift.at(-1) : undefined };
  curve.push(row);
  console.log(`[${kind}] after ${String(seen).padStart(5)} feedback items: test acc ${(row.testAccuracy * 100).toFixed(1)}%  p50 ${row.knnMsP50.toFixed(3)}ms  ${(Date.now() - t0) / 1000 | 0}s`);
}

for (const i of order) {
  const v = tr(i), y = meta.train[i];
  if (seen > 0) { const p = vote(await mem.knn(v, K)); if (p === y) onlineHits++; if (mem.learn) mem.learn([v], [p === y ? 1 : 0], p === y ? 1 : 0); }
  await mem.add([{ v, a: y, g: 0 }]);
  seen++;
  if (CHECK.has(seen) || seen === order.length) await check();
}
fs.mkdirSync(new URL(`../results/${DATASET}/`, import.meta.url), { recursive: true });
fs.writeFileSync(new URL(`../results/${DATASET}/${kind}-s${seedArg}.json`, import.meta.url), JSON.stringify({ kind, backend: mem.name, version: mem.version, K, testSample: testIdx.length, curve, streamOrder: order, testIdx, sona: mem.stats ? mem.stats() : undefined }, null, 1));
await mem.close();
