"""Head-to-head HNSW benchmark: pgvector vs ruvector-postgres on one PG16 server.

Usage: bench.py ENGINE DATADIR OUTJSON [--skip-load]
ENGINE: pgv | ruv
Same table shape, same HNSW params (m=16, ef_construction=64), cosine distance.
"""
import sys, time, json, os
import numpy as np, re
import psycopg

engine, ddir, outp = sys.argv[1], sys.argv[2], sys.argv[3]
skip_load = "--skip-load" in sys.argv
CFG = {
    "pgv": dict(db="pgv", typ="vector", am="hnsw", ops="vector_cosine_ops",
                ef="hnsw.ef_search", iter="hnsw.iterative_scan"),
    "ruv": dict(db="ruv", typ="ruvector", am="hnsw", ops="ruvector_cosine_ops",
                ef="ruvector.hnsw_ef_search", iter=None),
}[engine]

base = np.load(f"{ddir}/base.npy", mmap_mode="r"); cats = np.load(f"{ddir}/cats.npy")
Q = np.load(f"{ddir}/queries.npy"); QC = np.load(f"{ddir}/qcats.npy")
GT = np.load(f"{ddir}/gt.npy"); GTF = np.load(f"{ddir}/gt_filt.npy")
N, D = base.shape
res = dict(engine=engine, n=N, dim=D, nq=len(Q))

def vtxt(v):
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"

conn = psycopg.connect(f"host=/tmp port=5499 user=postgres dbname={CFG['db']}", autocommit=True)
cur = conn.cursor()
ext = "vector" if engine == "pgv" else "ruvector"
cur.execute(f"select extversion from pg_extension where extname='{ext}'")
res["ext_version"] = cur.fetchone()[0]

if not skip_load:
    cur.execute("drop table if exists items")
    cur.execute(f"create table items (id int primary key, cat smallint not null, emb {CFG['typ']}({D}) not null)")
    t = time.time()
    with cur.copy("copy items (id, cat, emb) from stdin") as cp:
        for i in range(N):
            cp.write_row((i, int(cats[i]), vtxt(base[i])))
    res["load_s"] = time.time() - t
    cur.execute("create index items_cat on items(cat)")
    cur.execute("vacuum analyze items")
    cur.execute("select pg_relation_size('items') + coalesce(pg_relation_size(reltoastrelid),0) from pg_class where relname='items'")
    res["table_bytes"] = cur.fetchone()[0]
    cur.execute("set maintenance_work_mem='3GB'")
    t = time.time()
    cur.execute(f"create index items_hnsw on items using {CFG['am']} (emb {CFG['ops']}) with (m=16, ef_construction=64)")
    res["index_build_s"] = time.time() - t
cur.execute("select pg_relation_size('items_hnsw')")
res["index_bytes"] = cur.fetchone()[0]

# Warm-up: touch index pages
cur.execute(f"select id from items order by emb <=> %s::{CFG['typ']} limit 10", (vtxt(Q[0]),))

def run(ef, filtered, iterative=None, limit=10):
    cur.execute(f"set {CFG['ef']} = {ef}")
    if CFG["iter"]:
        cur.execute(f"set {CFG['iter']} = {iterative or 'off'}")
    lat, rec, short = [], [], 0
    for i, q in enumerate(Q):
        if filtered:
            sql = f"select id from items where cat = %s order by emb <=> %s::{CFG['typ']} limit {limit}"
            args = (int(QC[i]), vtxt(q))
        else:
            sql = f"select id from items order by emb <=> %s::{CFG['typ']} limit {limit}"
            args = (vtxt(q),)
        t = time.perf_counter(); cur.execute(sql, args); ids = [r[0] for r in cur.fetchall()]
        lat.append((time.perf_counter() - t) * 1000)
        truth = GTF[i] if filtered else GT[i, :10]
        rec.append(len(set(ids) & set(truth.tolist())) / 10.0)
        short += len(ids) < 10
    lat = np.array(lat)
    return dict(ef=ef, filtered=filtered, iterative=iterative, recall10=float(np.mean(rec)),
                p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)),
                p99_ms=float(np.percentile(lat, 99)), qps_1client=float(1000 / lat.mean()),
                queries_with_fewer_than_10=int(short))

# Check the planner uses the index
cur.execute(f"explain select id from items order by emb <=> %s::{CFG['typ']} limit 10", (vtxt(Q[0]),))
res["plan_unfiltered"] = re.sub(r"'\[[^\]]*\]'", "'[q]'", "\n".join(r[0] for r in cur.fetchall()))
cur.execute(f"explain select id from items where cat=1 order by emb <=> %s::{CFG['typ']} limit 10", (vtxt(Q[0]),))
res["plan_filtered"] = re.sub(r"'\[[^\]]*\]'", "'[q]'", "\n".join(r[0] for r in cur.fetchall()))

runs = []
for ef in (40, 100, 200, 400):
    runs.append(run(ef, False)); print(runs[-1], flush=True)
for ef in (40, 100, 400):
    runs.append(run(ef, True)); print(runs[-1], flush=True)
    if CFG["iter"]:
        runs.append(run(ef, True, "relaxed_order")); print(runs[-1], flush=True)
res["runs"] = runs
json.dump(res, open(outp, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
