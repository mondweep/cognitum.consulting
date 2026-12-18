"""Supplement: pgvector filtered search forced through the HNSW index
(bitmap/seq scans disabled), with and without iterative scan, so that it can
be compared like for like with ruVector's HNSW-then-filter plan.
Usage: pgv_filtered_hnsw.py DATADIR OUTJSON  (needs the table from bench.py)"""
import sys, json, time, numpy as np, psycopg
ddir, outp = sys.argv[1], sys.argv[2]
Q = np.load(f"{ddir}/queries.npy"); QC = np.load(f"{ddir}/qcats.npy"); GTF = np.load(f"{ddir}/gt_filt.npy")
v = lambda x: "[" + ",".join(f"{a:.6f}" for a in x) + "]"
c = psycopg.connect("host=/tmp port=5499 user=postgres dbname=pgv", autocommit=True)
c.execute("set enable_bitmapscan=off"); c.execute("set enable_seqscan=off"); c.execute("set enable_indexscan=on")
plan = "\n".join(r[0] for r in c.execute("explain select id from items where cat=1 order by emb <=> %s::vector limit 10", (v(Q[0]),)).fetchall())
runs = []
for ef in (40, 100, 400):
    for it in ("off", "relaxed_order", "strict_order"):
        c.execute(f"set hnsw.ef_search={ef}"); c.execute(f"set hnsw.iterative_scan={it}")
        lat, rec, short = [], [], 0
        for i, q in enumerate(Q):
            t = time.perf_counter()
            ids = [r[0] for r in c.execute("select id from items where cat=%s order by emb <=> %s::vector limit 10", (int(QC[i]), v(q))).fetchall()]
            lat.append((time.perf_counter() - t) * 1000); rec.append(len(set(ids) & set(GTF[i].tolist())) / 10); short += len(ids) < 10
        lat = np.array(lat)
        runs.append(dict(ef=ef, iterative=it, recall10=float(np.mean(rec)), p50_ms=float(np.percentile(lat, 50)),
                         p95_ms=float(np.percentile(lat, 95)), queries_with_fewer_than_10=short)); print(runs[-1], flush=True)
json.dump(dict(plan=plan.split("Order By")[0], runs=runs), open(outp, "w"), indent=1)
