"""Full WordNet 3.0 noun hierarchy (82,115 synsets) for the scaled hierarchy test.

Usage: wordnet_full_prep.py OUTDIR EPOCHS
Writes nodes.json, edges_direct.tsv (child parent), closure.tsv (transitive
ancestor pairs), poincare10.npy (gensim Poincare model, 10-d, trained on the
closure) and eval.json (reconstruction mean rank / MAP on 2,000 sampled nodes).
"""
import sys, os, json, time
import numpy as np
os.environ.setdefault("NLTK_DATA", "/root/work/nltk_data")
from nltk.corpus import wordnet as wn
from gensim.models.poincare import PoincareModel

out, epochs = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
hyp = lambda s: s.hypernyms() + s.instance_hypernyms()
nodes = sorted(s.name() for s in wn.all_synsets("n"))
idx = {n: i for i, n in enumerate(nodes)}
direct, closure = set(), set()
for n in nodes:
    s = wn.synset(n)
    for h in hyp(s): direct.add((idx[n], idx[h.name()]))
    for h in s.closure(hyp): closure.add((idx[n], idx[h.name()]))
direct, closure = sorted(direct), sorted(closure)
print(len(nodes), "nodes", len(direct), "direct", len(closure), "closure", flush=True)
json.dump(nodes, open(f"{out}/nodes.json", "w"))
open(f"{out}/edges_direct.tsv", "w").write("".join(f"{a}\t{b}\n" for a, b in direct))
open(f"{out}/closure.tsv", "w").write("".join(f"{a}\t{b}\n" for a, b in closure))
t = time.time()
m = PoincareModel([(nodes[a], nodes[b]) for a, b in closure], size=10, negative=10, seed=1, workers=1)
m.train(epochs=epochs, batch_size=50, print_every=10**9)
P = np.array([m.kv[n] for n in nodes], np.float32)
np.save(f"{out}/poincare10.npy", P)
train_s = time.time() - t
# Reconstruction eval on a sample (Nickel & Kiela protocol)
rng = np.random.default_rng(7)
anc = {}
for a, b in closure:
    anc.setdefault(a, set()).add(b); anc.setdefault(b, set()).add(a)
def pd(u, X):
    return np.arccosh(1 + 2 * ((X - u) ** 2).sum(1) / ((1 - (u * u).sum()) * (1 - (X * X).sum(1))))
ranks, aps = [], []
for u in rng.choice(len(nodes), 2000, replace=False):
    if u not in anc: continue
    d = pd(P[u], P); d[u] = np.inf
    order = np.argsort(d); pos = np.zeros(len(nodes), bool); pos[list(anc[u])] = True
    hits = np.nonzero(pos[order])[0] + 1
    ranks.append(float(np.mean(hits - np.arange(len(hits)))))
    aps.append(float(np.mean(np.arange(1, len(hits) + 1) / hits)))
ev = dict(nodes=len(nodes), direct_edges=len(direct), closure_edges=len(closure), epochs=epochs,
          train_s=train_s, mean_rank=float(np.mean(ranks)), MAP=float(np.mean(aps)), sampled=len(ranks))
json.dump(ev, open(f"{out}/eval.json", "w"), indent=1); print(ev)
