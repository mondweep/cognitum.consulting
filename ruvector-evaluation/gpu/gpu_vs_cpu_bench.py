#!/usr/bin/env python3
"""H1 test: GPU vector search vs CPU-only ruVector, same machine, same data.

Run on a rented GPU box (e.g. vast.ai, any CUDA 12 image with Python 3.10+):

    bash run_gpu_bench.sh            # installs deps, builds ruVector, runs this

or directly, once faiss-gpu-cu12 and ruvector are importable:

    python3 gpu_vs_cpu_bench.py --n 1000000 --dim 1536

Engines (all on the same data, recall measured against exact top-10):
  faiss_gpu_flat    exact brute force on the GPU (the classic "needs a GPU" path)
  faiss_gpu_ivf     approximate IVF-Flat on the GPU
  faiss_cpu_hnsw    HNSW on CPU (m=16, efC=64), the pgvector-style algorithm
  ruvector_hnsw     ruVector's own HNSW on CPU (m=16, efC=64), Python SDK
Prints one JSON document; paste it back into the thread.
"""
import argparse, json, os, platform, subprocess, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1_000_000)
ap.add_argument("--dim", type=int, default=1536)
ap.add_argument("--nq", type=int, default=1000)
ap.add_argument("--noise", type=float, default=0.3)
ap.add_argument("--skip-ruvector", action="store_true")
a = ap.parse_args()

def gen(n, d, nq, noise, seed=42):
    # Same generator as the CPU-side benchmark: 400 Zipf-sized clusters + a
    # rank-32 shared component + isotropic noise, L2-normalised.
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((400, d)).astype(np.float32)
    shared = rng.standard_normal((32, d)).astype(np.float32)
    w = 1.0 / np.arange(1, 401) ** 0.6; w /= w.sum()
    def sample(m):
        c = rng.choice(400, size=m, p=w)
        x = centres[c] * 0.6
        x += (rng.standard_normal((m, 32)).astype(np.float32) @ shared) * 0.15
        x += rng.standard_normal((m, d)).astype(np.float32) * noise
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x.astype(np.float32)
    base = np.empty((n, d), np.float32)
    for i in range(0, n, 20000):
        base[i:i + 20000] = sample(min(20000, n - i))
    return base, sample(nq)

def recall(I, gt):
    return float(np.mean([len(set(I[i, :10]) & set(gt[i, :10])) / 10 for i in range(len(gt))]))

def single_query_latency(fn, Q, reps=300):
    lat = []
    for q in Q[:reps]:
        t = time.perf_counter(); fn(q); lat.append((time.perf_counter() - t) * 1000)
    return dict(p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)))

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""

out = dict(params=vars(a), host=dict(
    cpu=sh("lscpu | grep 'Model name' | sed 's/.*: *//'"), cores=os.cpu_count(),
    ram_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
    gpu=sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
    python=platform.python_version()), results={})
t = time.time(); base, Q = gen(a.n, a.dim, a.nq, a.noise); out["gen_s"] = time.time() - t

import faiss
out["host"]["faiss"] = faiss.__version__
res = faiss.StandardGpuResources()

# 1. Exact search on GPU = ground truth
t = time.time()
flat = faiss.GpuIndexFlatIP(res, a.dim); flat.add(base); build = time.time() - t
t = time.time(); D, GT = flat.search(Q, 100); batch = time.time() - t
out["results"]["faiss_gpu_flat"] = dict(recall10=1.0, build_s=build, batch_qps=a.nq / batch,
    **single_query_latency(lambda q: flat.search(q[None], 10), Q))
print("gpu flat", out["results"]["faiss_gpu_flat"], flush=True)
del flat

# 2. IVF-Flat on GPU
nlist = int(4 * np.sqrt(a.n))
t = time.time()
cfg = faiss.GpuIndexIVFFlatConfig()
ivf = faiss.GpuIndexIVFFlat(res, a.dim, nlist, faiss.METRIC_INNER_PRODUCT, cfg)
ivf.train(base[np.random.default_rng(0).choice(a.n, min(a.n, 50 * nlist), replace=False)]); ivf.add(base)
build = time.time() - t
rows = []
for nprobe in (8, 32, 128):
    ivf.nprobe = nprobe
    t = time.time(); _, I = ivf.search(Q, 10); batch = time.time() - t
    rows.append(dict(nprobe=nprobe, recall10=recall(I, GT), batch_qps=a.nq / batch,
                     **single_query_latency(lambda q: ivf.search(q[None], 10), Q)))
out["results"]["faiss_gpu_ivf"] = dict(build_s=build, nlist=nlist, runs=rows)
print("gpu ivf", out["results"]["faiss_gpu_ivf"], flush=True)
del ivf

# 3. HNSW on CPU (FAISS)
faiss.omp_set_num_threads(os.cpu_count())
t = time.time()
h = faiss.IndexHNSWFlat(a.dim, 16, faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction = 64; h.add(base)
build = time.time() - t
rows = []
for ef in (40, 100, 200, 400):
    h.hnsw.efSearch = ef
    t = time.time(); _, I = h.search(Q, 10); batch = time.time() - t
    rows.append(dict(ef=ef, recall10=recall(I, GT), batch_qps=a.nq / batch,
                     **single_query_latency(lambda q: h.search(q[None], 10), Q)))
out["results"]["faiss_cpu_hnsw"] = dict(build_s=build, threads=os.cpu_count(), runs=rows)
print("cpu hnsw", out["results"]["faiss_cpu_hnsw"], flush=True)
del h

# 4. ruVector HNSW on CPU
if not a.skip_ruvector:
    try:
        import ruvector
        from ruvector import HnswIndex
        out["host"]["ruvector_py"] = getattr(ruvector, "__version__", "?")
        t = time.time()
        idx = HnswIndex.create(dim=a.dim, metric="cosine", m=16, ef_construction=64, ef_search=40)
        step = 50_000
        for i in range(0, a.n, step):
            idx.insert_batch([str(j) for j in range(i, min(a.n, i + step))], np.ascontiguousarray(base[i:i + step]))
        build = time.time() - t
        rows = []
        for ef in (40, 100, 200, 400):
            I = np.zeros((a.nq, 10), np.int64); lat = []
            for qi, q in enumerate(Q):
                t0 = time.perf_counter()
                hits = idx.search(np.ascontiguousarray(q), 10, ef_search=ef)
                lat.append((time.perf_counter() - t0) * 1000)
                ids = [int(hh[0]) for hh in hits][:10]
                I[qi, :len(ids)] = ids
            rows.append(dict(ef=ef, recall10=recall(I, GT), sequential_qps=a.nq / (sum(lat) / 1000),
                             p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95))))
        out["results"]["ruvector_hnsw"] = dict(build_s=build, runs=rows,
            note="Python SDK search() is one query per call; no batch API, so QPS is sequential single-thread")
    except Exception as e:
        out["results"]["ruvector_hnsw"] = dict(error=repr(e))
    print("ruvector", out["results"]["ruvector_hnsw"], flush=True)

print("=====RESULT JSON=====")
print(json.dumps(out, indent=1))
