"""Postgres side of the ACORN and rerank tests, on the same 100k DBpedia rows,
attributes and ground truth as the Rust harness (export_rust.py output).
Usage: pg_filter_rerank.py RSDIR OUTJSON
Filter 1%: a = qa. Filter 10%: a between 10*(qa/10) and 10*(qa/10)+9.
"""
import sys, json, time, numpy as np, psycopg
rs, outp = sys.argv[1], sys.argv[2]
D = 1536
B = np.memmap(f"{rs}/base.f32", dtype="<f4", mode="r").reshape(-1, D)
Q = np.fromfile(f"{rs}/queries.f32", "<f4").reshape(-1, D)
A = np.fromfile(f"{rs}/attrs.u8", np.uint8); QA = np.fromfile(f"{rs}/qattrs.u8", np.uint8)
GT = {1: np.fromfile(f"{rs}/gt_s1.i32", "<i4").reshape(-1, 10), 10: np.fromfile(f"{rs}/gt_s10.i32", "<i4").reshape(-1, 10)}
GTU = np.fromfile(f"{rs}/gt.i32", "<i4").reshape(-1, 10)
v = lambda x: "[" + ",".join(f"{a:.6f}" for a in x) + "]"
res = {}

def connect(db):
    return psycopg.connect(f"host=/tmp port=5499 user=postgres dbname={db}", autocommit=True)

def load(c, typ, am_ops, ef_ctl):
    c.execute("drop table if exists f100")
    c.execute(f"create table f100 (id int primary key, a smallint not null, emb {typ}({D}) not null)")
    with c.cursor().copy("copy f100 (id, a, emb) from stdin") as cp:
        for i in range(len(B)): cp.write_row((i, int(A[i]), v(B[i])))
    c.execute("create index on f100(a)"); c.execute("vacuum analyze f100")
    c.execute("set maintenance_work_mem='3GB'")
    t = time.time(); c.execute(f"create index f100_hnsw on f100 using hnsw (emb {am_ops}) with (m=16, ef_construction=64)")
    return time.time() - t, c.execute("select pg_relation_size('f100_hnsw')").fetchone()[0]

def bench(c, sql_fn, gt):
    lat, rec, short = [], [], 0
    for i, q in enumerate(Q):
        sql, args = sql_fn(i, q)
        t = time.perf_counter(); ids = [r[0] for r in c.execute(sql, args).fetchall()]
        lat.append((time.perf_counter() - t) * 1000)
        rec.append(len(set(ids) & set(gt[i].tolist())) / 10); short += len(ids) < 10
    lat = np.array(lat)
    return dict(recall10=float(np.mean(rec)), p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)), short=short)

def fsql(typ, sel):
    def f(i, q):
        if sel == 1:
            return f"select id from f100 where a = %s order by emb <=> %s::{typ} limit 10", (int(QA[i]), v(q))
        lo = 10 * (int(QA[i]) // 10)
        return f"select id from f100 where a between %s and %s order by emb <=> %s::{typ} limit 10", (lo, lo + 9, v(q))
    return f

# ---------- pgvector ----------
c = connect("pgv")
b, sz = load(c, "vector", "vector_cosine_ops", "hnsw.ef_search")
res["pgv"] = dict(index_build_s=b, index_bytes=sz, filtered=[])
for sel in (1, 10):
    c.execute("reset enable_bitmapscan; reset enable_seqscan; reset enable_indexscan")
    sq, sa = fsql("vector", sel)(0, Q[0])
    plan = "\n".join(r[0] for r in c.execute("explain " + sq, sa).fetchall())
    r = bench(c, fsql("vector", sel), GT[sel]); r.update(sel=sel, mode="planner default (exact prefilter)", plan=plan.split("\n")[1].strip() if "\n" in plan else plan)
    res["pgv"]["filtered"].append(r); print(r, flush=True)
    c.execute("set enable_bitmapscan=off; set enable_seqscan=off")
    for it in ("off", "relaxed_order", "strict_order"):
        for ef in (40, 100, 200, 400):
            c.execute(f"set hnsw.ef_search={ef}; set hnsw.iterative_scan={it}")
            r = bench(c, fsql("vector", sel), GT[sel]); r.update(sel=sel, mode=f"hnsw iterative={it}", ef=ef)
            res["pgv"]["filtered"].append(r); print(r, flush=True)
c.execute("reset enable_bitmapscan; reset enable_seqscan; set hnsw.iterative_scan=off")
# binary quantisation + rerank
t = time.time()
c.execute(f"create index f100_bq on f100 using hnsw ((binary_quantize(emb)::bit({D})) bit_hamming_ops) with (m=16, ef_construction=64)")
res["pgv"]["bq_index_build_s"] = time.time() - t
res["pgv"]["bq_index_bytes"] = c.execute("select pg_relation_size('f100_bq')").fetchone()[0]
res["pgv"]["rerank"] = []
for C in (10, 20, 50, 100, 200):
    c.execute(f"set hnsw.ef_search={max(C, 40)}")
    nore = lambda i, q: (f"select id from f100 order by binary_quantize(emb)::bit({D}) <~> binary_quantize(%s::vector) limit 10", (v(q),))
    rer = lambda i, q: (f"select id from (select id, emb from f100 order by binary_quantize(emb)::bit({D}) <~> binary_quantize(%s::vector) limit {C}) s order by emb <=> %s::vector limit 10", (v(q), v(q)))
    for name, fn in (("none", nore), ("exact", rer)):
        if name == "none" and C != 10: continue
        r = bench(c, fn, GTU); r.update(candidates=C, reranker=name, ef_search=max(C, 40))
        res["pgv"]["rerank"].append(r); print(r, flush=True)
res["pgv"]["bq_plan"] = "\n".join(x[0] for x in c.execute(f"explain select id from (select id, emb from f100 order by binary_quantize(emb)::bit({D}) <~> binary_quantize(%s::vector) limit 50) s order by emb <=> %s::vector limit 10", (v(Q[0]), v(Q[0]))).fetchall())
c.execute("drop table f100")

# ---------- ruVector ----------
c = connect("ruv")
b, sz = load(c, "ruvector", "ruvector_cosine_ops", "ruvector.hnsw_ef_search")
res["ruv"] = dict(index_build_s=b, index_bytes=sz, filtered=[])
for sel in (1, 10):
    plan = "\n".join(r[0] for r in c.execute("explain " + fsql("ruvector", sel)(0, Q[0])[0], fsql("ruvector", sel)(0, Q[0])[1]).fetchall())
    for ef in (40, 100, 200, 400):
        c.execute(f"set ruvector.hnsw_ef_search={ef}")
        r = bench(c, fsql("ruvector", sel), GT[sel]); r.update(sel=sel, mode="planner default", ef=ef, plan=plan.split("\n")[1].strip())
        res["ruv"]["filtered"].append(r); print(r, flush=True)
c.execute("drop table f100")
json.dump(res, open(outp, "w"), indent=1)
