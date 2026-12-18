"""Train Poincare and Euclidean embeddings of the WordNet mammal hierarchy.

Usage: wordnet_embed.py OUTDIR
Writes nodes.json, edges_direct.tsv (child, parent hypernym edges),
closure.tsv (transitive), poincare.npy, euclid.npy and eval.json with
reconstruction mean rank / MAP for each (Nickel & Kiela 2017 protocol).
"""
import sys, os, json
import numpy as np
os.environ.setdefault("NLTK_DATA", "/root/work/nltk_data")
from nltk.corpus import wordnet as wn
from gensim.models.poincare import PoincareModel

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
root = wn.synset("mammal.n.01")
nodes = set([root])
for s in root.closure(lambda s: s.hyponyms() + s.instance_hyponyms()):
    nodes.add(s)
nodes = sorted(n.name() for n in nodes)
idx = {n: i for i, n in enumerate(nodes)}
direct, closure = set(), set()
for n in nodes:
    s = wn.synset(n)
    for h in s.hypernyms() + s.instance_hypernyms():
        if h.name() in idx:
            direct.add((n, h.name()))
    for h in s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()):
        if h.name() in idx:
            closure.add((n, h.name()))
direct, closure = sorted(direct), sorted(closure)
print(len(nodes), "nodes", len(direct), "direct edges", len(closure), "closure edges")

def train_poincare(dim):
    m = PoincareModel(closure, size=dim, negative=10, seed=1, workers=1)
    m.train(epochs=300, batch_size=10, print_every=10**9)
    return np.array([m.kv[n] for n in nodes], np.float32)

def train_euclid(dim, epochs=300, lr=0.05, neg=10, seed=1):
    # Same objective as Poincare training (softmax over negatives) but with
    # squared Euclidean distance, plain SGD.
    rng = np.random.default_rng(seed)
    E = rng.uniform(-1e-3, 1e-3, (len(nodes), dim)).astype(np.float64)
    pairs = np.array([(idx[a], idx[b]) for a, b in closure])
    pos = {}
    for a, b in pairs: pos.setdefault(a, set()).add(b); pos.setdefault(b, set()).add(a)
    for ep in range(epochs):
        rng.shuffle(pairs)
        for u, v in pairs:
            negs = rng.integers(0, len(nodes), neg)
            negs = [x for x in negs if x not in pos[u] and x != u] or [v]
            cand = np.array([v] + list(negs))
            diff = E[u] - E[cand]; d = (diff ** 2).sum(1)
            p = np.exp(-d - (-d).max()); p /= p.sum()
            g = p.copy(); g[0] -= 1.0          # d loss / d(-d_i) ... gradient wrt -d
            # loss = -log softmax(-d)[0]; dL/dd_i = -(g_i)... sign handled below
            grad_d = -g                        # dL/dd_i
            E[u] -= lr * (grad_d[:, None] * 2 * diff).sum(0)
            E[cand] -= lr * (grad_d[:, None] * -2 * diff)
    return E.astype(np.float32)

def poincare_dist(u, X):
    uu = (u ** 2).sum(); xx = (X ** 2).sum(1); d = ((X - u) ** 2).sum(1)
    return np.arccosh(1 + 2 * d / ((1 - uu) * (1 - xx)))

def evaluate(E, dist):
    adj = {}
    for a, b in closure:
        adj.setdefault(idx[a], set()).add(idx[b]); adj.setdefault(idx[b], set()).add(idx[a])
    ranks, aps = [], []
    for u, nb in adj.items():
        d = dist(E[u], E); d[u] = np.inf
        order = np.argsort(d)
        rank_of = np.empty(len(order), int); rank_of[order] = np.arange(1, len(order) + 1)
        r = sorted(rank_of[list(nb)])
        # rank of each true neighbour among non-neighbours (filtered rank)
        ranks += [ri - i for i, ri in enumerate(r)]
        aps.append(np.mean([(i + 1) / ri for i, ri in enumerate(r)]))
    return dict(mean_rank=float(np.mean(ranks)), MAP=float(np.mean(aps)))

res = {"nodes": len(nodes), "direct_edges": len(direct), "closure_edges": len(closure)}
for dim in (2, 10):
    P = train_poincare(dim); np.save(f"{out}/poincare{dim}.npy", P)
    res[f"poincare{dim}"] = evaluate(P, poincare_dist); print(dim, "poincare", res[f"poincare{dim}"], flush=True)
    E = train_euclid(dim, epochs=60); np.save(f"{out}/euclid{dim}.npy", E)
    res[f"euclid{dim}"] = evaluate(E, lambda u, X: ((X - u) ** 2).sum(1)); print(dim, "euclid", res[f"euclid{dim}"], flush=True)
json.dump(nodes, open(f"{out}/nodes.json", "w"))
with open(f"{out}/edges_direct.tsv", "w") as f:
    for a, b in direct: f.write(f"{idx[a]}\t{idx[b]}\n")
with open(f"{out}/closure.tsv", "w") as f:
    for a, b in closure: f.write(f"{idx[a]}\t{idx[b]}\n")
json.dump(res, open(f"{out}/eval.json", "w"), indent=1)
print(res)
