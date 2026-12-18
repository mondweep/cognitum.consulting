"""Convert DBpedia OpenAI-embedding parquet files into benchmark arrays.

Usage: prep_dbpedia.py PARQUET_DIR OUTDIR N NQ
Holds out NQ random entities as queries (never in the base set), takes the
first N of the remaining (in a fixed random order) as the base set.
Writes base.npy, cats.npy, queries.npy, qcats.npy, gt.npy (top-100 cosine),
gt_filt.npy (top-10 within the query's category), titles.json.
Category: 20 buckets assigned at random (seed 42), 5% selectivity, as in the
synthetic run.
"""
import sys, os, glob, json
import numpy as np, pyarrow.parquet as pq

src, out, N, NQ = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
cache = os.path.join(src, "all_f32.npy")
tcache = os.path.join(src, "all_titles.json")
if not os.path.exists(cache):
    files = sorted(glob.glob(os.path.join(src, "*.parquet")))
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    A = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32, shape=(total, 1536))
    titles, k = [], 0
    for f in files:
        t = pq.read_table(f, columns=["title", "openai"])
        emb = t.column("openai").combine_chunks()
        arr = emb.values.to_numpy(zero_copy_only=False).reshape(-1, 1536).astype(np.float32)
        A[k:k + len(arr)] = arr; k += len(arr)
        titles += t.column("title").to_pylist()
        print(f, k, flush=True)
    A.flush(); json.dump(titles, open(tcache, "w"))
A = np.load(cache, mmap_mode="r"); titles = json.load(open(tcache))
total = A.shape[0]
rng = np.random.default_rng(42)
perm = rng.permutation(total)
qidx, bidx = np.sort(perm[:NQ]), np.sort(perm[NQ:NQ + N])
# Written chunk by chunk into a memmap so 1M x 1536 fits in 15 GB RAM.
base = np.lib.format.open_memmap(os.path.join(out, "base.npy"), mode="w+", dtype=np.float32, shape=(N, A.shape[1]))
for s in range(0, N, 50000):
    blk = np.asarray(A[bidx[s:s + 50000]], dtype=np.float32)
    base[s:s + 50000] = blk / np.linalg.norm(blk, axis=1, keepdims=True)
base.flush()
q = np.ascontiguousarray(A[qidx]); q /= np.linalg.norm(q, axis=1, keepdims=True)
cats = rng.integers(0, 20, size=N).astype(np.int16)
qc = rng.integers(0, 20, size=NQ).astype(np.int16)
gt = np.empty((NQ, 100), np.int64); gtf = np.empty((NQ, 10), np.int64)
for s in range(0, NQ, 100):
    sims = np.empty((min(100, NQ - s), N), np.float32)
    for b in range(0, N, 100000):
        sims[:, b:b + 100000] = q[s:s + 100] @ np.asarray(base[b:b + 100000]).T
    top = np.argpartition(-sims, 100, axis=1)[:, :100]
    gt[s:s + 100] = np.take_along_axis(top, np.argsort(-np.take_along_axis(sims, top, 1), axis=1), 1)
    for j in range(sims.shape[0]):
        idx = np.nonzero(cats == qc[s + j])[0]
        gtf[s + j] = idx[np.argsort(-sims[j, idx])[:10]]
    print("gt", s, flush=True)
for name, arr in dict(cats=cats, queries=q, qcats=qc, gt=gt, gt_filt=gtf).items():
    np.save(os.path.join(out, name + ".npy"), arr)
json.dump(dict(base_titles=[titles[i] for i in bidx[:2000]], query_titles=[titles[i] for i in qidx],
               base_source_rows=bidx.tolist()[:0]), open(os.path.join(out, "titles.json"), "w"))
print("done", base.shape)
