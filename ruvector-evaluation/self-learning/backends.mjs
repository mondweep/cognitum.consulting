// Memory backends with one interface, so the agent code is identical across arms:
//   await m.init(); await m.add([{ v, a, g }]); await m.knn(v, k) -> [{ a, g, d }]; await m.close()
// d is Euclidean (L2) distance in every backend.
import fs from 'node:fs';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);

const HNSW = { m: 16, efConstruction: 64, efSearch: 64 };

export class ExactMemory {
  constructor(dim) { this.dim = dim; this.cap = 1024; this.V = new Float32Array(this.cap * dim); this.A = []; this.G = []; this.n = 0; this.name = 'exact (brute force)'; }
  async init() {}
  async add(items) {
    for (const { v, a, g } of items) {
      if (this.n === this.cap) { this.cap *= 2; const nv = new Float32Array(this.cap * this.dim); nv.set(this.V); this.V = nv; }
      this.V.set(v, this.n * this.dim); this.A.push(a); this.G.push(g); this.n++;
    }
  }
  async knn(v, k) {
    const { dim, V, n } = this; const best = []; // small sorted list
    for (let i = 0; i < n; i++) {
      let d = 0; const o = i * dim; for (let j = 0; j < dim; j++) { const t = V[o + j] - v[j]; d += t * t; }
      if (best.length < k || d < best[best.length - 1][0]) {
        let p = best.length < k ? best.length : k - 1; if (best.length < k) best.push(null);
        while (p > 0 && best[p - 1][0] > d) { best[p] = best[p - 1]; p--; } best[p] = [d, i];
      }
    }
    return best.map(([d, i]) => ({ a: this.A[i], g: this.G[i], d: Math.sqrt(d) }));
  }
  async close() {}
}

export class PgvectorMemory {
  constructor(dim, table = 'mem') { this.dim = dim; this.table = table; this.name = 'pgvector HNSW'; }
  async init() {
    const { Client } = require('pg');
    this.c = new Client({ host: process.env.PGHOST || '/var/run/postgresql', user: process.env.PGUSER || 'postgres', database: process.env.PGDATABASE || 'postgres' });
    await this.c.connect();
    await this.c.query('CREATE EXTENSION IF NOT EXISTS vector');
    await this.c.query(`DROP TABLE IF EXISTS ${this.table}`);
    await this.c.query(`CREATE TABLE ${this.table} (id bigserial primary key, a smallint, g real, v vector(${this.dim}))`);
    await this.c.query(`CREATE INDEX ON ${this.table} USING hnsw (v vector_l2_ops) WITH (m = ${HNSW.m}, ef_construction = ${HNSW.efConstruction})`);
    await this.c.query(`SET hnsw.ef_search = ${HNSW.efSearch}`);
    const r = await this.c.query("SELECT extversion FROM pg_extension WHERE extname='vector'"); this.version = r.rows[0].extversion;
  }
  vec(v) { return '[' + Array.from(v, (x) => x.toFixed(5)).join(',') + ']'; }
  async add(items) {
    for (let s = 0; s < items.length; s += 500) {
      const chunk = items.slice(s, s + 500), vals = [], params = [];
      chunk.forEach(({ v, a, g }, i) => { vals.push(`($${3 * i + 1},$${3 * i + 2},$${3 * i + 3})`); params.push(a, g, this.vec(v)); });
      await this.c.query(`INSERT INTO ${this.table} (a,g,v) VALUES ${vals.join(',')}`, params);
    }
  }
  async knn(v, k) {
    const r = await this.c.query({ name: 'knn' + k, text: `SELECT a, g, v <-> $1 AS d FROM ${this.table} ORDER BY v <-> $1 LIMIT ${k}`, values: [this.vec(v)] });
    return r.rows.map((x) => ({ a: x.a, g: x.g, d: x.d }));
  }
  async close() { await this.c.end(); }
}

export class RuvectorMemory {
  constructor(dim, path = `/tmp/ruv-${process.pid}-${Math.random().toString(36).slice(2)}.db`) { this.dim = dim; this.path = path; this.A = []; this.G = []; this.name = 'ruVector HNSW'; }
  async init() {
    const { VectorDB, getVersion } = require('ruvector');
    fs.rmSync(this.path, { recursive: true, force: true });
    this.db = new VectorDB({ dimensions: this.dim, storagePath: this.path, metric: 'Euclidean', hnsw: { ...HNSW, maxElements: 400000 } });
    this.version = getVersion().version;
  }
  async add(items) {
    const ents = items.map(({ v, a, g }) => { const id = this.A.length; this.A.push(a); this.G.push(g); return { id: String(id), vector: Float32Array.from(v) }; });
    await this.db.insertBatch(ents);
  }
  async knn(v, k) {
    const r = await this.db.search({ vector: Float32Array.from(v), k });
    return r.map((x) => { const i = +x.id; return { a: this.A[i], g: this.G[i], d: x.score }; });
  }
  async close() { fs.rmSync(this.path, { recursive: true, force: true }); }
}

// ruVector + SONA: same store, but every vector (stored and queried) first passes through
// SONA's learned Micro-LoRA, and SONA is fed every episode as a rewarded trajectory.
export class RuvectorSonaMemory extends RuvectorMemory {
  constructor(dim, forceEvery = 10) { super(dim); this.name = 'ruVector HNSW + SONA'; this.forceEvery = forceEvery; this.calls = 0; this.forced = []; }
  async init() {
    await super.init();
    const { SonaEngine } = require('@ruvector/sona');
    this.sona = SonaEngine.withConfig({ hiddenDim: this.dim, microLoraRank: 2, baseLoraRank: 8, microLoraLr: +(process.env.SONA_LR || 0.002), qualityThreshold: 0.3, patternClusters: 50 });
    this.drift = [];
  }
  t(v) { return this.sona.applyMicroLora(Array.from(v)); }
  async add(items) { return super.add(items.map((x) => ({ ...x, v: this.t(x.v) }))); }
  async knn(v, k) { return super.knn(this.t(v), k); }
  // called by the agent at the end of each training episode
  learn(states, rewards, quality) {
    const id = this.sona.beginTrajectory(Array.from(states[0]));
    const attn = new Array(this.dim).fill(1 / this.dim);
    for (let i = 0; i < states.length; i += 4) this.sona.addTrajectoryStep(id, Array.from(states[i]), attn, rewards[i]);
    this.sona.endTrajectory(id, quality);
    this.sona.tick();
    // SONA's background loop defaults to once an hour, longer than a whole run, so we also
    // force a learning cycle every `forceEvery` trajectories to give it every chance to adapt.
    if (++this.calls % this.forceEvery === 0) this.forced.push(this.sona.forceLearn());
    const probe = new Array(this.dim).fill(0.5), out = this.t(probe);
    this.drift.push(Math.sqrt(out.reduce((s, x, i) => s + (x - probe[i]) ** 2, 0)));
  }
  stats() { return { ...JSON.parse(this.sona.getStats()), forcedCycles: this.forced.length, lastForced: this.forced.at(-1) }; }
}

export function makeMemory(kind, dim, opts = {}) {
  if (kind === 'exact') return new ExactMemory(dim);
  if (kind === 'pgvector') return new PgvectorMemory(dim, `mem_${process.pid}`);
  if (kind === 'ruvector') return new RuvectorMemory(dim);
  if (kind === 'ruvector-sona') return new RuvectorSonaMemory(dim, opts.forceEvery);
  throw new Error('unknown memory ' + kind);
}
