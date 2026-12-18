"""Synthetic clustered embeddings + exact ground truth.

Usage: gen_data.py OUTDIR N DIM NQ
Writes base.npy (float32, L2-normalised), cats.npy (int16), queries.npy,
qcats.npy, gt.npy (top-100 unfiltered, cosine), gt_filt.npy (top-10 within the
query's category).
"""
import sys, os
import numpy as np

out, N, D, NQ = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(42)
NCLUST, NCAT = 400, 20
NOISE = float(os.environ.get("NOISE", "0.3"))

# Cluster centres with uneven sizes (Zipf-ish), plus a low-rank shared component,
# which gives the anisotropy real text embeddings have.
centres = rng.standard_normal((NCLUST, D)).astype(np.float32)
shared = rng.standard_normal((32, D)).astype(np.float32)
w = 1.0 / np.arange(1, NCLUST + 1) ** 0.6
w /= w.sum()

def sample(n):
    c = rng.choice(NCLUST, size=n, p=w)
    x = centres[c] * 0.6
    x += (rng.standard_normal((n, 32)).astype(np.float32) @ shared) * 0.15
    x += rng.standard_normal((n, D)).astype(np.float32) * NOISE
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)

base = np.empty((N, D), np.float32)
for i in range(0, N, 20000):
    base[i:i + 20000] = sample(min(20000, N - i))
cats = rng.integers(0, NCAT, size=N).astype(np.int16)   # independent of cluster
q = sample(NQ)
qc = rng.integers(0, NCAT, size=NQ).astype(np.int16)

gt = np.empty((NQ, 100), np.int64)
gtf = np.empty((NQ, 10), np.int64)
for s in range(0, NQ, 50):
    sims = q[s:s + 50] @ base.T  # cosine, since normalised
    gt[s:s + 50] = np.argsort(-sims, axis=1)[:, :100]
    for j in range(sims.shape[0]):
        m = cats == qc[s + j]
        idx = np.nonzero(m)[0]
        gtf[s + j] = idx[np.argsort(-sims[j, idx])[:10]]

for name, arr in dict(base=base, cats=cats, queries=q, qcats=qc, gt=gt, gt_filt=gtf).items():
    np.save(os.path.join(out, name + ".npy"), arr)
print("done", base.shape, "top1 sim mean", float((q[:50] @ base.T).max(1).mean()))
