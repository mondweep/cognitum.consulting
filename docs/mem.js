// Browser builds of the four memory options, behind the same interface as backends.mjs in the repo:
//   await m.init(); await m.add([{ v, a, g }]); await m.knn(v, k) -> [{ a, g, d }]
// d is Euclidean (L2) distance in every option. Everything runs inside this browser tab; the libraries
// are fetched at pinned versions from the public npm mirror on cdn.jsdelivr.net.
export const ARMS = {
  exact: 'Exact search (brute force)',
  pgvector: 'pgvector HNSW',
  ruvector: 'ruVector HNSW',
  'ruvector-sona': 'ruVector HNSW + SONA',
};
const HNSW = { m: 16, efConstruction: 64, efSearch: 64 };

class ExactMemory {
  constructor(dim) { this.dim = dim; this.cap = 1024; this.V = new Float32Array(this.cap * dim); this.A = []; this.G = []; this.n = 0; this.name = 'exact (brute force, JavaScript)'; this.version = '-'; }
  async init() {}
  async add(items) {
    for (const { v, a, g } of items) {
      if (this.n === this.cap) { this.cap *= 2; const nv = new Float32Array(this.cap * this.dim); nv.set(this.V); this.V = nv; }
      this.V.set(v, this.n * this.dim); this.A.push(a); this.G.push(g); this.n++;
    }
  }
  async knn(v, k) {
    const { dim, V, n } = this; const best = [];
    for (let i = 0; i < n; i++) {
      let d = 0; const o = i * dim; for (let j = 0; j < dim; j++) { const t = V[o + j] - v[j]; d += t * t; }
      if (best.length < k || d < best[best.length - 1][0]) {
        let p = best.length < k ? best.length : k - 1; if (best.length < k) best.push(null);
        while (p > 0 && best[p - 1][0] > d) { best[p] = best[p - 1]; p--; } best[p] = [d, i];
      }
    }
    return best.map(([d, i]) => ({ a: this.A[i], g: this.G[i], d: Math.sqrt(d) }));
  }
}

// pgvector 0.8.7 inside PGlite 0.6.3 (Postgres compiled to WebAssembly), same table, index and query as the server run.
class PgvectorMemory {
  constructor(dim) { this.dim = dim; this.name = 'pgvector HNSW (PGlite, WebAssembly)'; }
  async init() {
    const { PGlite } = await import('https://cdn.jsdelivr.net/npm/@electric-sql/pglite@0.6.3/dist/index.js');
    const { vector } = await import('https://cdn.jsdelivr.net/npm/@electric-sql/pglite-pgvector@0.1.3/dist/index.js');
    this.db = await PGlite.create({ extensions: { vector } });
    await this.db.exec(`CREATE EXTENSION IF NOT EXISTS vector;
      CREATE TABLE mem (id bigserial primary key, a smallint, g real, v vector(${this.dim}));
      CREATE INDEX ON mem USING hnsw (v vector_l2_ops) WITH (m = ${HNSW.m}, ef_construction = ${HNSW.efConstruction});
      SET hnsw.ef_search = ${HNSW.efSearch};`);
    const r = await this.db.query("SELECT extversion FROM pg_extension WHERE extname='vector'");
    this.version = r.rows[0].extversion;
  }
  vec(v) { return '[' + Array.from(v, (x) => x.toFixed(5)).join(',') + ']'; }
  async add(items) {
    for (let s = 0; s < items.length; s += 500) {
      const chunk = items.slice(s, s + 500), vals = [], params = [];
      chunk.forEach(({ v, a, g }, i) => { vals.push(`($${3 * i + 1},$${3 * i + 2},$${3 * i + 3})`); params.push(a, g, this.vec(v)); });
      await this.db.query(`INSERT INTO mem (a,g,v) VALUES ${vals.join(',')}`, params);
    }
  }
  async knn(v, k) {
    const r = await this.db.query(`SELECT a, g, v <-> $1 AS d FROM mem ORDER BY v <-> $1 LIMIT ${k}`, [this.vec(v)]);
    return r.rows.map((x) => ({ a: x.a, g: x.g, d: x.d }));
  }
}

// ruVector's own WebAssembly build (@ruvector/wasm). It takes no HNSW settings, so it uses its defaults.
class RuvectorMemory {
  constructor(dim) { this.dim = dim; this.A = []; this.G = []; this.name = 'ruVector HNSW (@ruvector/wasm)'; }
  async init() {
    const m = await import('https://cdn.jsdelivr.net/npm/@ruvector/wasm@0.2.1/pkg/ruvector_wasm.js');
    await m.default();
    this.db = new m.VectorDB(this.dim, 'euclidean', true);
    this.version = m.version();
  }
  async add(items) {
    for (const { v, a, g } of items) { const id = this.A.length; this.A.push(a); this.G.push(g); this.db.insert(Float32Array.from(v), String(id)); }
  }
  async knn(v, k) {
    return this.db.search(Float32Array.from(v), k).map((x) => { const i = +x.id; return { a: this.A[i], g: this.G[i], d: x.score }; });
  }
}

// ruVector + SONA: every stored and queried vector first goes through SONA's learned LoRA layer,
// and SONA is fed each training episode as a rewarded trajectory, with a forced learning cycle every 10.
class RuvectorSonaMemory extends RuvectorMemory {
  constructor(dim) { super(dim); this.name = 'ruVector HNSW + SONA (@ruvector/edge-full)'; this.calls = 0; this.drift = []; this.forced = 0; }
  async init() {
    await super.init();
    const s = await import('https://cdn.jsdelivr.net/npm/@ruvector/edge-full@0.1.2/sona/ruvector_sona.js');
    await s.default();
    this.sona = s.WasmSonaEngine.withConfig(JSON.stringify({
      hidden_dim: this.dim, embedding_dim: this.dim, micro_lora_rank: 2, base_lora_rank: 8, micro_lora_lr: 0.002, base_lora_lr: 0.0001,
      ewc_lambda: 2000, pattern_clusters: 50, trajectory_capacity: 10000, background_interval_ms: 3600000, quality_threshold: 0.3, enable_simd: true,
    }));
    this.version += ' + SONA';
  }
  // applyLora returns the LoRA layer's output; the transformed vector is input + that output.
  t(v) { const x = Float32Array.from(v), d = this.sona.applyLora(x); for (let i = 0; i < x.length; i++) x[i] += d[i] || 0; return x; }
  async add(items) { return super.add(items.map((x) => ({ ...x, v: this.t(x.v) }))); }
  async knn(v, k) { return super.knn(this.t(v), k); }
  learn(states, rewards, quality) {
    const id = this.sona.startTrajectory(Float32Array.from(states[0]));
    for (let i = 0; i < states.length; i += 4) this.sona.recordStep(id, i, rewards[i], 0n);
    this.sona.endTrajectory(id, quality);
    this.sona.learnFromFeedback(quality > 0.3, 1, quality);
    this.sona.tick();
    if (++this.calls % 10 === 0) { this.sona.forceLearn(); this.forced++; }
    const probe = new Array(this.dim).fill(0.5), out = this.t(probe);
    this.drift.push(Math.sqrt(out.reduce((s, x, i) => s + (x - probe[i]) ** 2, 0)));
  }
}

export async function makeMemory(kind, dim) {
  const M = { exact: ExactMemory, pgvector: PgvectorMemory, ruvector: RuvectorMemory, 'ruvector-sona': RuvectorSonaMemory }[kind];
  const m = new M(dim); await m.init(); return m;
}
