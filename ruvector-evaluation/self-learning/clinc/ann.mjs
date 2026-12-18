// Does the store itself get faster or more accurate the more it is queried?
// Loads 15,000 CLINC150 vectors into each backend, then runs the same 1,500 queries in
// 5 consecutive passes, recording recall@10 against exact search and per-query latency.
// usage: node clinc/ann.mjs
import fs from 'node:fs';
import { makeMemory, ExactMemory } from '../backends.mjs';

const dir = new URL('./data/', import.meta.url);
const meta = JSON.parse(fs.readFileSync(new URL('meta.json', dir))); const D = meta.dim;
const load = (f, n) => { const b = fs.readFileSync(new URL(f, dir)); return new Float32Array(b.buffer, b.byteOffset, n * D); };
const TR = load('train.f32', meta.train.length), TE = load('test.f32', meta.test.length);
const NQ = 1500, PASSES = 5, K = 10;
const items = meta.train.map((y, i) => ({ v: TR.subarray(i * D, (i + 1) * D), a: i, g: 0 })); // a = row id
const queries = Array.from({ length: NQ }, (_, i) => TE.subarray(i * 3 * D, (i * 3 + 1) * D));

const exact = new ExactMemory(D); await exact.add(items);
const truth = []; for (const q of queries) truth.push(new Set((await exact.knn(q, K)).map((x) => x.a)));

const out = {};
for (const kind of ['pgvector', 'ruvector']) {
  const m = makeMemory(kind, D); await m.init();
  const tb = Date.now(); await m.add(items); const buildS = (Date.now() - tb) / 1000;
  const passes = [];
  for (let p = 0; p < PASSES; p++) {
    const ms = []; let rec = 0;
    for (let i = 0; i < NQ; i++) {
      const t = process.hrtime.bigint(); const r = await m.knn(queries[i], K); ms.push(Number(process.hrtime.bigint() - t) / 1e6);
      rec += r.filter((x) => truth[i].has(x.a)).length / K;
    }
    ms.sort((a, b) => a - b);
    passes.push({ pass: p + 1, recallAt10: rec / NQ, p50ms: ms[NQ >> 1], p95ms: ms[Math.floor(NQ * 0.95)] });
    console.log(`${kind} pass ${p + 1}: recall@10 ${(rec / NQ).toFixed(4)} p50 ${ms[NQ >> 1].toFixed(3)}ms p95 ${ms[Math.floor(NQ * 0.95)].toFixed(3)}ms`);
  }
  out[kind] = { backend: m.name, version: m.version, buildSeconds: buildS, passes };
  await m.close();
}
fs.mkdirSync(new URL('../results/clinc/', import.meta.url), { recursive: true });
fs.writeFileSync(new URL('../results/clinc/ann-repeat.json', import.meta.url), JSON.stringify({ vectors: items.length, dim: D, queries: NQ, k: K, hnsw: { m: 16, efConstruction: 64, efSearch: 64 }, ...out }, null, 1));
