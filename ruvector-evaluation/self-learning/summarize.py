"""Aggregate results/ into results/summary.json and print the headline tables."""
import json, glob, statistics as st, os
R = os.path.join(os.path.dirname(__file__), "results")
arms = ["exact", "pgvector", "ruvector", "ruvector-sona"]
summ = {"racing": {}, "clinc": {}}
def ci(xs):
    m = st.mean(xs); s = st.stdev(xs) if len(xs) > 1 else 0
    return m, 1.96 * s / len(xs) ** 0.5
print("RACING: mean lap fraction over 8 seeds (95% CI), train circuits / unseen circuits")
for a in arms:
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/racing/{a}-s[0-9]*.json"))]
    eps = [e["episode"] for e in runs[0]["evals"]]
    rows = []
    for j, ep in enumerate(eps):
        tr = [r["evals"][j]["trainLap"] for r in runs]; ho = [r["evals"][j]["heldOutLap"] for r in runs]
        fin = [r["evals"][j]["finished"] for r in runs]; p50 = [r["evals"][j]["knnMsP50"] or 0 for r in runs]
        mem = st.mean(r["evals"][j]["memSize"] for r in runs)
        rows.append({"episode": ep, "memSize": mem, "train": ci(tr), "unseen": ci(ho), "lapsFinishedOf18": st.mean(fin), "knnMsP50": st.mean(p50)})
    # late-training average (episodes 200-300) per seed, to compare arms
    late = lambda key: [st.mean(e[key] for e in r["evals"] if e["episode"] >= 200) for r in runs]
    summ["racing"][a] = {"seeds": len(runs), "curve": rows, "late": {"train": ci(late("trainLap")), "unseen": ci(late("heldOutLap"))},
                         "sonaDrift": runs[0]["evals"][-1].get("sonaDrift"), "wall": st.mean(r["wallSeconds"] for r in runs)}
    print(f"\n{a}  (n={len(runs)}, mean wall {summ['racing'][a]['wall']:.0f}s)")
    for r in rows:
        print(f"  ep {r['episode']:3d} mem {r['memSize']:7.0f}  train {r['train'][0]:.2f}±{r['train'][1]:.2f}  unseen {r['unseen'][0]:.2f}±{r['unseen'][1]:.2f}  laps {r['lapsFinishedOf18']:.1f}/18  knn {r['knnMsP50']:.3f}ms")
    L = summ["racing"][a]["late"]; print(f"  late (ep>=200): train {L['train'][0]:.3f}±{L['train'][1]:.3f} unseen {L['unseen'][0]:.3f}±{L['unseen'][1]:.3f}  sona drift {summ['racing'][a]['sonaDrift']}")
print("\nCLINC150 stream: test accuracy by feedback items")
for f in sorted(glob.glob(f"{R}/clinc/*-s1.json")) + [f"{R}/clinc/logreg.json"]:
    d = json.load(open(f)); summ["clinc"][d["kind"]] = d["curve"]
    print(f"  {d['kind']:14s}", " ".join(f"{c['feedbackItems']}:{c['testAccuracy']*100:.1f}" for c in d["curve"]))
summ["ann"] = json.load(open(f"{R}/clinc/ann-repeat.json"))
json.dump(summ, open(f"{R}/summary.json", "w"), indent=1)

# ---- extension: highway-env scenarios and Banking77 ----
print("\nHIGHWAY-ENV: mean evaluation return (95% CI over seeds); start -> last 3 checkpoints")
summ["highway"] = {}
for sc in ["racetrack", "highway", "merge", "roundabout"]:
    summ["highway"][sc] = {}
    for a in arms:
        runs = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/highway/{sc}-{a}-s[0-9]*.json"))]
        if not runs: continue
        start = [r["evals"][0]["ret"] for r in runs]
        late = [st.mean(e["ret"] for e in r["evals"][-3:]) for r in runs]
        crash = [st.mean(e["crashRate"] for e in r["evals"][-3:]) for r in runs]
        un = [st.mean(e["unseenRet"] for e in r["evals"][-3:]) for r in runs if r["evals"][-1].get("unseenRet") is not None]
        unstart = [r["evals"][0]["unseenRet"] for r in runs if r["evals"][0].get("unseenRet") is not None]
        curve = [{"episode": e["episode"], "ret": st.mean(r["evals"][j]["ret"] for r in runs)} for j, e in enumerate(runs[0]["evals"])]
        summ["highway"][sc][a] = {"seeds": len(runs), "start": ci(start), "late": ci(late), "lateCrash": st.mean(crash),
                                  "unseenStart": ci(unstart) if unstart else None, "unseenLate": ci(un) if un else None, "curve": curve}
        s = summ["highway"][sc][a]
        print(f"  {sc:10s} {a:14s} n={len(runs)} start {s['start'][0]:6.1f} -> late {s['late'][0]:6.1f} ±{s['late'][1]:5.1f}  crash {s['lateCrash']:.2f}"
              + (f"  unseen {s['unseenStart'][0]:6.1f} -> {s['unseenLate'][0]:6.1f} ±{s['unseenLate'][1]:5.1f}" if un else ""))
print("\nBANKING77 stream: test accuracy by feedback items")
summ["banking77"] = {}
for f in sorted(glob.glob(f"{R}/banking77/*-s1.json")) + glob.glob(f"{R}/banking77/logreg.json"):
    d = json.load(open(f)); summ["banking77"][d["kind"]] = d["curve"]
    print(f"  {d['kind']:14s}", " ".join(f"{c['feedbackItems']}:{c['testAccuracy']*100:.1f}" for c in d["curve"]))
json.dump(summ, open(f"{R}/summary.json", "w"), indent=1)
