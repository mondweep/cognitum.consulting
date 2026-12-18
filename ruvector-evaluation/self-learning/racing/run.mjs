// Episodic-memory racing agent. The agent's only "brain" is a vector store of past
// (sensor state, action, discounted return) experiences; it picks the action whose
// nearest past experiences went best. The same agent runs on every backend, so any
// difference between arms comes from the store (or SONA's learned transform), not the agent.
//
// usage: node racing/run.mjs <exact|pgvector|ruvector|ruvector-sona> <seed> [episodes] [evalEvery]
import fs from 'node:fs';
import { CIRCUITS, buildTrack, startCar, sense, step, rng, ACTIONS, STATE_DIM } from './sim.mjs';
import { makeMemory } from '../backends.mjs';

const [kind = 'exact', seedArg = '1', epArg = '120', evArg = '12'] = process.argv.slice(2);
const SEED = +seedArg, EPISODES = +epArg, EVAL_EVERY = +evArg;
const K = +(process.env.K || 12), GAMMA = +(process.env.GAMMA || 0.95), MAX_DEC = 600, CRASH = +(process.env.CRASH || -40);
const EVAL_STARTS = [0, 1 / 3, 2 / 3]; // each circuit is driven greedily from three grid slots
const TRAIN = [0, 1, 2, 3], ALL = CIRCUITS.map((_, i) => i);
const tracks = CIRCUITS.map(buildTrack);
const R = rng(1000 + SEED);
const mem = makeMemory(kind, STATE_DIM);
await mem.init();

const lat = []; // knn latencies (ms) for the current block
async function choose(state, eps) {
  if (eps > 0 && R() < eps) return Math.floor(R() * ACTIONS.length);
  const t0 = process.hrtime.bigint();
  const nb = await mem.knn(state, K);
  lat.push(Number(process.hrtime.bigint() - t0) / 1e6);
  if (!nb.length) return 4; // empty memory: straight, coast
  const num = new Array(ACTIONS.length).fill(0), den = new Array(ACTIONS.length).fill(0);
  for (const { a, g, d } of nb) { const w = 1 / (d + 0.05); num[a] += w * g; den[a] += w; }
  let best = -1, bq = -Infinity;
  for (let a = 0; a < ACTIONS.length; a++) if (den[a] > 0 && num[a] / den[a] > bq) { bq = num[a] / den[a]; best = a; }
  return best < 0 ? 4 : best;
}

async function episode(ti, startIdx, eps, learn) {
  const T = tracks[ti], car = startCar(T, startIdx);
  const S = [], A = [], Rw = [];
  while (!car.crashed && car.dist < T.len && S.length < MAX_DEC) {
    const s = sense(T, car); const a = await choose(s, eps);
    const r = step(T, car, a); S.push(s); A.push(a); Rw.push(r);
  }
  const lap = Math.max(0, Math.min(1, car.dist / T.len));
  if (learn) {
    const G = new Array(S.length); let acc = 0;
    for (let i = S.length - 1; i >= 0; i--) { acc = (Rw[i] === -10 ? CRASH : Rw[i]) + GAMMA * acc; G[i] = acc; }
    await mem.add(S.map((v, i) => ({ v, a: A[i], g: G[i] })));
    if (mem.learn) mem.learn(S, Rw, lap);
  }
  return { lap, decisions: S.length, crashed: car.crashed, finished: !car.crashed && car.dist >= T.len };
}

const evals = []; let memSize = 0, trainDecisions = 0;
const t0 = Date.now();
async function evaluate(ep) {
  lat.length = 0;
  const per = [];
  for (const ti of ALL) for (const f of EVAL_STARTS) {
    const r = await episode(ti, Math.floor(f * tracks[ti].N), 0, false);
    per.push({ track: CIRCUITS[ti].name, start: f, heldOut: !TRAIN.includes(ti), ...r });
  }
  const sorted = [...lat].sort((a, b) => a - b);
  const q = (p) => sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))] : null;
  const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
  const row = {
    episode: ep, memSize, trainDecisions,
    trainLap: mean(per.filter((p) => !p.heldOut).map((p) => p.lap)),
    heldOutLap: mean(per.filter((p) => p.heldOut).map((p) => p.lap)),
    finished: per.filter((p) => p.finished).length,
    knnMsP50: q(0.5), knnMsP95: q(0.95), per,
    sonaDrift: mem.drift ? mem.drift[mem.drift.length - 1] ?? 0 : undefined,
  };
  evals.push(row);
  console.log(`[${kind} s${SEED}] ep ${String(ep).padStart(3)} mem ${String(memSize).padStart(6)} train ${row.trainLap.toFixed(2)} unseen ${row.heldOutLap.toFixed(2)} laps ${row.finished}/${per.length} knn p50 ${row.knnMsP50?.toFixed(3)}ms ${(Date.now() - t0) / 1000 | 0}s`);
}

await evaluate(0);
for (let ep = 1; ep <= EPISODES; ep++) {
  const ti = TRAIN[(ep - 1) % TRAIN.length];
  const eps = Math.max(0.05, 0.4 * Math.pow(0.98, ep));
  const r = await episode(ti, Math.floor(R() * tracks[ti].N), eps, true);
  memSize += r.decisions; trainDecisions += r.decisions;
  if (ep % EVAL_EVERY === 0) await evaluate(ep);
}
const out = { kind, backend: mem.name, version: mem.version, seed: SEED, episodes: EPISODES, K, GAMMA, CRASH, evals, wallSeconds: (Date.now() - t0) / 1000, sona: mem.stats ? mem.stats() : undefined };
fs.mkdirSync(new URL('../results/racing/', import.meta.url), { recursive: true });
fs.writeFileSync(new URL(`../results/racing/${kind}-s${SEED}.json`, import.meta.url), JSON.stringify(out, null, 1));
await mem.close();
