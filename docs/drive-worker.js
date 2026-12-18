// Chapter 10, live: the real highway-env simulator (Farama Foundation, Python) running in this tab
// through Pyodide (Python compiled to WebAssembly). The agent loop mirrors highway/run.py in the repo;
// the random draws come from the same numpy generator in the same order, so the "exact" option
// follows the server run as closely as the library versions allow.
import { makeMemory } from './mem.js';

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
// The official, unchanged wheels from PyPI (check them against PyPI's sha256 sums), served beside this page.
const WHEELS = ['farama_notifications-0.0.6-py3-none-any.whl', 'cloudpickle-3.1.3-py3-none-any.whl', 'typing_extensions-4.16.0-py3-none-any.whl',
  'gymnasium-1.4.0-py3-none-any.whl', 'highway_env-1.12.2-py3-none-any.whl'];

const PY = String.raw`
import sys, types, json, warnings
warnings.filterwarnings("ignore")
# highway-env draws with pygame and has optional matplotlib plots. This page draws the cars itself from
# their positions, so those two get empty stand-ins. They never touch the physics, traffic or rewards.
class _Meta(type):
    def __getattr__(cls, k): return _Any
class _Any(metaclass=_Meta):
    def __init__(self, *a, **k): pass
    def __getattr__(self, k): return _Any
for _n in ["pygame", "pygame.gfxdraw", "matplotlib", "matplotlib.pyplot", "matplotlib.cm"]:
    _m = types.ModuleType(_n); _m.__getattr__ = lambda k: _Any; sys.modules[_n] = _m
# Browsers have no multiprocessing; gymnasium imports it only for vectorised environments, which are not used.
if "_multiprocessing" not in sys.modules:
    _mp = types.ModuleType("_multiprocessing")
    class SemLock:
        SEM_VALUE_MAX = 2147483647
        def __init__(self, *a, **k): pass
    _mp.SemLock = SemLock; _mp.sem_unlink = lambda *a: None; _mp.flags = {}
    sys.modules["_multiprocessing"] = _mp
import numpy as np
import gymnasium as gym
import highway_env

SCEN = {
    "racetrack": dict(train=["racetrack-v1", "racetrack-large-v1"], test=["racetrack-v1", "racetrack-large-v1", "racetrack-oval-v1"],
                      unseen=["racetrack-oval-v1"], episodes=120, every=20, eval_eps=2, config={"duration": 40}, steer=[-1.0, -0.5, 0.0, 0.5, 1.0]),
    "highway": dict(train=["highway-fast-v0"], test=["highway-fast-v0"], unseen=[], episodes=150, every=25, eval_eps=8, config={}),
    "merge": dict(train=["merge-v1"], test=["merge-v1"], unseen=[], episodes=150, every=25, eval_eps=8, config={}),
    "roundabout": dict(train=["roundabout-v1"], test=["roundabout-v1"], unseen=[], episodes=150, every=25, eval_eps=8, config={}),
}
QUICK = {"racetrack": dict(episodes=30, every=10, eval_eps=1), "highway": dict(episodes=50, every=10, eval_eps=2),
         "merge": dict(episodes=50, every=10, eval_eps=2), "roundabout": dict(episodes=50, every=10, eval_eps=2)}
st = {}

def setup(scenario, seed, quick):
    S = dict(SCEN[scenario])
    if quick: S.update(QUICK[scenario])
    st.clear(); st.update(S=S, rng=np.random.default_rng(int(seed)), envs={})
    e = env(S["train"][0])
    return json.dumps(dict(train=S["train"], test=S["test"], unseen=S["unseen"], episodes=S["episodes"], every=S["every"],
                           eval_eps=S["eval_eps"], obs_dim=int(np.prod(e.observation_space.shape)), highway_env=getattr(highway_env, "__version__", "1.12.2"),
                           numpy=np.__version__))

def env(name):
    if name not in st["envs"]:
        e = gym.make(name); e.unwrapped.configure(st["S"]["config"]); st["envs"][name] = e
    return st["envs"][name]

def n_actions(name):
    return len(st["S"]["steer"]) if "steer" in st["S"] else int(env(name).action_space.n)

def rand(): return float(st["rng"].random())
def randint(lo, hi): return int(st["rng"].integers(lo, hi))

def _obs(o): return [round(float(x), 4) for x in np.asarray(o, dtype=np.float32).ravel()]

def reset(name, seed):
    o, _ = env(name).reset(seed=int(seed)); return json.dumps(_obs(o))

def step(name, a):
    S = st["S"]
    act = np.array([S["steer"][a]], dtype=np.float32) if "steer" in S else int(a)
    o, r, term, trunc, inf = env(name).step(act)
    crashed = bool(inf.get("crashed", False)) or (term and not trunc)
    return json.dumps([_obs(o), float(r), bool(term or trunc), crashed])

def snapshot(name):
    u = env(name).unwrapped; out = []
    for v in [u.vehicle] + [x for x in u.road.vehicles if x is not u.vehicle] + list(u.road.objects):
        out.append([round(float(v.position[0]), 2), round(float(v.position[1]), 2), round(float(v.heading), 3),
                    round(float(getattr(v, "LENGTH", 5)), 1), round(float(getattr(v, "WIDTH", 2)), 1), int(bool(getattr(v, "crashed", False)))])
    return json.dumps(out)

def road(name):
    lanes = []
    for lane in env(name).unwrapped.road.network.lanes_list():
        n = max(2, int(lane.length / 2))
        pts = [[round(float(c), 2) for c in lane.position(s, 0)] for s in np.linspace(0, lane.length, n)]
        lanes.append(dict(w=round(float(lane.width_at(0)), 2), p=pts))
    return json.dumps(lanes)
`;

let py = null;
async function boot() {
  if (py) return py;
  postMessage({ type: 'status', text: 'Downloading Python for the browser (Pyodide, about 12 MB)…' });
  const { loadPyodide } = await import(PYODIDE + 'pyodide.mjs');
  const p = await loadPyodide({ indexURL: PYODIDE });
  postMessage({ type: 'status', text: 'Loading numpy and pandas…' });
  await p.loadPackage(['numpy', 'pandas'], { messageCallback: () => {} });
  postMessage({ type: 'status', text: 'Installing gymnasium and highway-env…' });
  for (const w of WHEELS) {
    const r = await fetch(new URL('./wheels/' + w, import.meta.url));
    if (!r.ok) throw new Error('could not load ' + w);
    p.unpackArchive(await r.arrayBuffer(), 'wheel');
  }
  p.runPython(PY);
  py = p; return py;
}

let stop = false;
onmessage = async ({ data }) => {
  if (data.type === 'stop') { stop = true; return; }
  stop = false;
  const { scenario, kind, seed, quick } = data;
  try {
    const p = await boot();
    const g = (n) => p.globals.get(n);
    const [setup, nActions, rand, randint, reset, stepPy, snapshot, road] =
      ['setup', 'n_actions', 'rand', 'randint', 'reset', 'step', 'snapshot', 'road'].map(g);
    const S = JSON.parse(setup(scenario, seed, quick));
    postMessage({ type: 'status', text: 'Loading the memory store…' });
    const mem = await makeMemory(kind, S.obs_dim);
    postMessage({ type: 'ready', backend: mem.name, version: mem.version, S });
    const K = 12, GAMMA = 0.9, roads = {};
    const lat = [];

    async function choose(s, eps, na) {
      if (eps > 0 && rand() < eps) return randint(0, na);
      const t0 = performance.now(); const nb = await mem.knn(s, K); lat.push(performance.now() - t0);
      if (!nb.length) return Math.floor(na / 2);
      const num = new Array(na).fill(0), den = new Array(na).fill(0);
      for (const { a, g, d } of nb) { const w = 1 / (d + 0.05); num[a] += w * g; den[a] += w; }
      let best = -1, bq = -Infinity;
      for (let a = 0; a < na; a++) { const q = den[a] > 0 ? num[a] / Math.max(den[a], 1e-9) : -Infinity; if (q > bq) { bq = q; best = a; } }
      return best < 0 ? Math.floor(na / 2) : best;
    }
    async function episode(name, epSeed, eps, learn, rec) {
      let o = JSON.parse(reset(name, epSeed)); const na = nActions(name);
      const Sx = [], A = [], Rw = []; let done = false, crashed = false;
      if (rec) rec.frames.push(JSON.parse(snapshot(name)));
      while (!done) {
        if (stop) throw new Error('stopped');
        const a = await choose(o, eps, na);
        const [o2, r, d, c] = JSON.parse(stepPy(name, a));
        Sx.push(o); A.push(a); Rw.push(r); done = d; crashed = crashed || c; o = o2;
        if (rec) { rec.frames.push(JSON.parse(snapshot(name))); rec.rewards.push(r); }
      }
      if (learn) {
        const G = new Array(Sx.length); let acc = 0;
        for (let i = Sx.length - 1; i >= 0; i--) { acc = Rw[i] + GAMMA * acc; G[i] = acc; }
        await mem.add(Sx.map((v, i) => ({ v, a: A[i], g: G[i] })));
        const q = Math.min(1, Math.max(0, Rw.reduce((s, x) => s + x, 0) / Math.max(1, Rw.length)));
        if (mem.learn) mem.learn(Sx, Rw, q);
      }
      return { ret: Rw.reduce((s, x) => s + x, 0), steps: Sx.length, crashed };
    }
    let memSize = 0; const t0 = performance.now();
    const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
    async function evaluate(ep) {
      lat.length = 0; const per = [], drives = [];
      for (const name of S.test) {
        if (!roads[name]) { roads[name] = JSON.parse(road(name)); }
        for (let j = 0; j < S.eval_eps; j++) {
          const rec = j === 0 ? { episode: ep, env: name, unseen: S.unseen.includes(name), memSize, frames: [], rewards: [] } : null;
          const r = await episode(name, 10000 + 100 * j + seed, 0, false, rec);
          per.push({ env: name, unseen: S.unseen.includes(name), ...r });
          if (rec) { rec.ret = r.ret; rec.crashed = r.crashed; drives.push(rec); }
        }
      }
      const seen = per.filter((x) => !x.unseen), un = per.filter((x) => x.unseen);
      const sorted = [...lat].sort((a, b) => a - b);
      postMessage({ type: 'eval', roads, drives, row: {
        episode: ep, memSize, ret: mean(seen.map((x) => x.ret)), crashRate: mean(seen.map((x) => +x.crashed)),
        unseenRet: un.length ? mean(un.map((x) => x.ret)) : null, knnMsP50: sorted.length ? sorted[sorted.length >> 1] : null,
        sonaDrift: mem.drift ? mem.drift.at(-1) ?? 0 : undefined, seconds: (performance.now() - t0) / 1000,
      } });
    }
    await evaluate(0);
    for (let ep = 1; ep <= S.episodes; ep++) {
      const name = S.train[(ep - 1) % S.train.length];
      const eps = Math.max(0.05, 0.4 * Math.pow(0.98, ep));
      const r = await episode(name, randint(1, 9000), eps, true, null); memSize += r.steps;
      postMessage({ type: 'progress', episode: ep, episodes: S.episodes, memSize, seconds: (performance.now() - t0) / 1000 });
      if (ep % S.every === 0) await evaluate(ep);
    }
    postMessage({ type: 'done', seconds: (performance.now() - t0) / 1000 });
  } catch (e) {
    postMessage({ type: String(e && e.message) === 'stopped' ? 'stopped' : 'error', text: String(e && e.message || e) });
  }
};
