"""Episodic-memory agent on public highway-env driving scenarios (Farama Foundation).

The agent is the same as racing/run.mjs: it looks up the K most similar past moments in
a vector store and takes the action whose past outcomes (discounted return) were best.
Only the store changes between arms, via memserver.mjs.

usage: python3 highway/run.py <scenario> <exact|pgvector|ruvector|ruvector-sona> <seed>
scenarios: racetrack (trains on racetrack-v1 + racetrack-large-v1, also tested on the
           unseen racetrack-oval-v1), highway, merge, roundabout
"""
import json, os, subprocess, sys, time, warnings
import numpy as np
import gymnasium as gym
import highway_env  # noqa: F401  registers the environments

warnings.filterwarnings("ignore")
# RECORD=1 also saves what the cars did in the first evaluation drive of each test track at the first,
# middle and last checkpoint, for the browser replay. Recording only reads the simulator, so results are unchanged.
RECORD = os.environ.get("RECORD") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))
scenario, kind, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])

SCEN = {
    "racetrack": dict(train=["racetrack-v1", "racetrack-large-v1"], test=["racetrack-v1", "racetrack-large-v1", "racetrack-oval-v1"],
                      unseen=["racetrack-oval-v1"], episodes=120, every=20, eval_eps=2,
                      config={"duration": 40}, steer=[-1.0, -0.5, 0.0, 0.5, 1.0]),
    "highway": dict(train=["highway-fast-v0"], test=["highway-fast-v0"], unseen=[], episodes=150, every=25, eval_eps=8, config={}),
    "merge": dict(train=["merge-v1"], test=["merge-v1"], unseen=[], episodes=150, every=25, eval_eps=8, config={}),
    "roundabout": dict(train=["roundabout-v1"], test=["roundabout-v1"], unseen=[], episodes=150, every=25, eval_eps=8, config={}),
}[scenario]
K, GAMMA = 12, 0.9
rng = np.random.default_rng(seed)

envs = {}
def env(name):
    if name not in envs:
        e = gym.make(name)
        e.unwrapped.configure(SCEN["config"])
        envs[name] = e
    return envs[name]

def n_actions(e):
    return len(SCEN["steer"]) if "steer" in SCEN else int(e.action_space.n)

def to_env_action(a):
    return np.array([SCEN["steer"][a]], dtype=np.float32) if "steer" in SCEN else a

mem = subprocess.Popen(["node", os.path.join(HERE, "..", "memserver.mjs")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def call(**m):
    mem.stdin.write(json.dumps(m) + "\n"); mem.stdin.flush()
    r = json.loads(mem.stdout.readline())
    if "error" in r: raise RuntimeError(r["error"])
    return r

obs_dim = int(np.prod(env(SCEN["train"][0]).observation_space.shape))
info = call(op="init", kind=kind, dim=obs_dim)
lat = []

def choose(s, eps, na):
    if eps > 0 and rng.random() < eps: return int(rng.integers(na))
    r = call(op="knn", v=s, k=K); lat.append(r["ms"])
    if not r["r"]: return na // 2
    num, den = np.zeros(na), np.zeros(na)
    for a, g, d in r["r"]:
        w = 1 / (d + 0.05); num[a] += w * g; den[a] += w
    q = np.where(den > 0, num / np.maximum(den, 1e-9), -np.inf)
    return int(np.argmax(q)) if np.isfinite(q).any() else na // 2

def road_geometry(e):
    lanes = []
    for lane in e.unwrapped.road.network.lanes_list():
        n = max(2, int(lane.length / 2))
        pts = [[round(float(c), 2) for c in lane.position(s, 0)] for s in np.linspace(0, lane.length, n)]
        lanes.append(dict(w=round(float(lane.width_at(0)), 2), p=pts))
    return lanes

def snapshot(e):
    u = e.unwrapped; out = []
    for v in [u.vehicle] + [x for x in u.road.vehicles if x is not u.vehicle] + list(u.road.objects):
        out.append([round(float(v.position[0]), 2), round(float(v.position[1]), 2), round(float(v.heading), 3),
                    round(float(getattr(v, "LENGTH", 5)), 1), round(float(getattr(v, "WIDTH", 2)), 1), int(bool(getattr(v, "crashed", False)))])
    return out

def episode(name, ep_seed, eps, learn, rec=None):
    e = env(name); o, _ = e.reset(seed=int(ep_seed)); na = n_actions(e)
    S, A, Rw = [], [], []; done = False; crashed = False
    if rec is not None: rec["frames"].append(snapshot(e))
    while not done:
        s = [round(float(x), 4) for x in np.asarray(o, dtype=np.float32).ravel()]
        a = choose(s, eps, na)
        o, r, term, trunc, inf = e.step(to_env_action(a))
        S.append(s); A.append(a); Rw.append(float(r)); done = term or trunc
        if rec is not None: rec["frames"].append(snapshot(e)); rec["actions"].append(a); rec["rewards"].append(round(float(r), 3))
        crashed = crashed or bool(inf.get("crashed", False)) or (term and not trunc)
    if learn:
        G, acc = [0.0] * len(S), 0.0
        for i in range(len(S) - 1, -1, -1): acc = Rw[i] + GAMMA * acc; G[i] = acc
        call(op="add", items=[[S[i], A[i], G[i]] for i in range(len(S))])
        call(op="learn", states=S, rewards=Rw, quality=float(min(1.0, max(0.0, sum(Rw) / max(1, len(Rw))))))
    return dict(ret=sum(Rw), steps=len(S), crashed=crashed)

evals, mem_size, t0 = [], 0, time.time()
replay = dict(scenario=scenario, kind=kind, seed=seed, roads={}, drives=[])
REC_AT = {0, (SCEN["episodes"] // SCEN["every"] // 2) * SCEN["every"], SCEN["episodes"]}
def evaluate(ep):
    lat.clear(); per = []
    for name in SCEN["test"]:
        for j in range(SCEN["eval_eps"]):
            rec = dict(episode=ep, env=name, unseen=name in SCEN["unseen"], memSize=mem_size, frames=[], actions=[], rewards=[]) if RECORD and j == 0 and ep in REC_AT else None
            r = episode(name, 10_000 + 100 * j + seed, 0, False, rec)  # traffic seeds never used in training
            if rec is not None:
                rec.update(ret=round(r["ret"], 2), crashed=r["crashed"]); replay["drives"].append(rec)
                if name not in replay["roads"]: replay["roads"][name] = road_geometry(env(name))
            per.append(dict(env=name, unseen=name in SCEN["unseen"], **r))
    seen = [p for p in per if not p["unseen"]]; un = [p for p in per if p["unseen"]]
    row = dict(episode=ep, memSize=mem_size,
               ret=float(np.mean([p["ret"] for p in seen])), crashRate=float(np.mean([p["crashed"] for p in seen])),
               unseenRet=float(np.mean([p["ret"] for p in un])) if un else None,
               knnMsP50=float(np.median(lat)) if lat else None, per=per)
    evals.append(row)
    print(f"[{scenario} {kind} s{seed}] ep {ep:3d} mem {mem_size:6d} return {row['ret']:.1f} crash {row['crashRate']:.2f}"
          + (f" unseen {row['unseenRet']:.1f}" if un else "") + f" {time.time() - t0:.0f}s", flush=True)

evaluate(0)
for ep in range(1, SCEN["episodes"] + 1):
    name = SCEN["train"][(ep - 1) % len(SCEN["train"])]
    eps = max(0.05, 0.4 * 0.98 ** ep)
    r = episode(name, int(rng.integers(1, 9000)), eps, True); mem_size += r["steps"]
    if ep % SCEN["every"] == 0: evaluate(ep)
fin = call(op="info")
RES = "highway-replay" if RECORD else "highway"
os.makedirs(os.path.join(HERE, "..", "results", RES), exist_ok=True)
json.dump(dict(scenario=scenario, kind=kind, seed=seed, backend=fin["name"], version=fin["version"], sona=fin["sona"],
               K=K, GAMMA=GAMMA, evals=evals, wallSeconds=time.time() - t0, highway_env=highway_env.__version__ if hasattr(highway_env, "__version__") else None),
          open(os.path.join(HERE, "..", "results", RES, f"{scenario}-{kind}-s{seed}" + (".result.json" if RECORD else ".json")), "w"), indent=1)
if RECORD:
    os.makedirs(os.path.join(HERE, "..", "results", "highway-replay"), exist_ok=True)
    json.dump(replay, open(os.path.join(HERE, "..", "results", "highway-replay", f"{scenario}-{kind}-s{seed}.json"), "w"), separators=(",", ":"))
call(op="close")
