// Chapter 9, live: the same episodic-memory racing agent as racing/run.mjs in the repo, run in this tab.
// Same simulator, same random seeds, same settings (K=12, gamma 0.95, crash -40, 300 episodes, check every 25).
import { CIRCUITS, buildTrack, startCar, sense, step, rng, ACTIONS, STATE_DIM } from './sim.js';
import { makeMemory } from './mem.js';

const K = 12, GAMMA = 0.95, MAX_DEC = 600, CRASH = -40;
const EVAL_STARTS = [0, 1 / 3, 2 / 3];
const TRAIN = [0, 1, 2, 3], ALL = CIRCUITS.map((_, i) => i);

onmessage = async ({ data }) => {
  const { kind, seed, episodes, every } = data;
  try {
    const tracks = CIRCUITS.map(buildTrack);
    const R = rng(1000 + seed);
    postMessage({ type: 'status', text: 'Loading the memory store…' });
    const mem = await makeMemory(kind, STATE_DIM);
    postMessage({ type: 'ready', backend: mem.name, version: mem.version });

    const lat = [];
    async function choose(state, eps) {
      if (eps > 0 && R() < eps) return Math.floor(R() * ACTIONS.length);
      const t0 = performance.now();
      const nb = await mem.knn(state, K);
      lat.push(performance.now() - t0);
      if (!nb.length) return 4;
      const num = new Array(ACTIONS.length).fill(0), den = new Array(ACTIONS.length).fill(0);
      for (const { a, g, d } of nb) { const w = 1 / (d + 0.05); num[a] += w * g; den[a] += w; }
      let best = -1, bq = -Infinity;
      for (let a = 0; a < ACTIONS.length; a++) if (den[a] > 0 && num[a] / den[a] > bq) { bq = num[a] / den[a]; best = a; }
      return best < 0 ? 4 : best;
    }
    async function episode(ti, startIdx, eps, learn, path) {
      const T = tracks[ti], car = startCar(T, startIdx);
      const S = [], A = [], Rw = [];
      if (path) path.push(+car.x.toFixed(2), +car.y.toFixed(2), +car.h.toFixed(3));
      while (!car.crashed && car.dist < T.len && S.length < MAX_DEC) {
        const s = sense(T, car); const a = await choose(s, eps);
        const r = step(T, car, a); S.push(s); A.push(a); Rw.push(r);
        if (path) path.push(+car.x.toFixed(2), +car.y.toFixed(2), +car.h.toFixed(3));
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
    let memSize = 0; const t0 = performance.now();
    async function evaluate(ep) {
      lat.length = 0; const per = [], drives = [];
      for (const ti of ALL) for (const f of EVAL_STARTS) {
        const path = f === 0 ? [] : null;
        const r = await episode(ti, Math.floor(f * tracks[ti].N), 0, false, path);
        per.push({ ti, heldOut: !TRAIN.includes(ti), ...r });
        if (path) drives.push({ ti, path, crashed: r.crashed, lap: r.lap });
      }
      const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
      const sorted = [...lat].sort((a, b) => a - b);
      postMessage({ type: 'eval', drives, row: {
        episode: ep, memSize,
        trainLap: mean(per.filter((p) => !p.heldOut).map((p) => p.lap)),
        heldOutLap: mean(per.filter((p) => p.heldOut).map((p) => p.lap)),
        finished: per.filter((p) => p.finished).length, of: per.length,
        knnMsP50: sorted.length ? sorted[Math.floor(0.5 * sorted.length)] : null,
        sonaDrift: mem.drift ? mem.drift.at(-1) ?? 0 : undefined,
        seconds: (performance.now() - t0) / 1000,
      } });
    }
    await evaluate(0);
    for (let ep = 1; ep <= episodes; ep++) {
      const ti = TRAIN[(ep - 1) % TRAIN.length];
      const eps = Math.max(0.05, 0.4 * Math.pow(0.98, ep));
      const r = await episode(ti, Math.floor(R() * tracks[ti].N), eps, true, null);
      memSize += r.decisions;
      if (ep % 5 === 0) postMessage({ type: 'progress', episode: ep, memSize });
      if (ep % every === 0) await evaluate(ep);
    }
    postMessage({ type: 'done', seconds: (performance.now() - t0) / 1000 });
  } catch (e) {
    postMessage({ type: 'error', text: String(e && e.message || e) });
  }
};
