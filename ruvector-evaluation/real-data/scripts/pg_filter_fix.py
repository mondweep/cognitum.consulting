"""Corrected pgvector filtered runs for the ACORN comparison.
pg_filter_rerank.py forced HNSW by disabling bitmap and seq scans, but the
planner then used the btree on `a` plus a sort (exact), so its "hnsw" rows were
really exact prefilter. Here the btree is dropped inside a transaction that is
rolled back, leaving HNSW as the only usable index. Planner default is also
rerun with hnsw.iterative_scan off. Usage: pg_filter_fix.py RSDIR OUTJSON"""
import sys, json, time, numpy as np, psycopg
rs, outp = sys.argv[1], sys.argv[2]
D = 1536
B = np.memmap(f"{rs}/base.f32", dtype="<f4", mode="r").reshape(-1, D)
Q = np.fromfile(f"{rs}/queries.f32", "<f4").reshape(-1, D)
A = np.fromfile(f"{rs}/attrs.u8", np.uint8); QA = np.fromfile(f"{rs}/qattrs.u8", np.uint8)
GT = {1: np.fromfile(f"{rs}/gt_s1.i32", "<i4").reshape(-1, 10), 10: np.fromfile(f"{rs}/gt_s10.i32", "<i4").reshape(-1, 10)}
v = lambda x: "[" + ",".join(f"{a:.6f}" for a in x) + "]"
c = psycopg.connect("host=/tmp port=5499 user=postgres dbname=pgv", autocommit=True)
c.execute("drop table if exists f100")
c.execute(f"create table f100 (id int primary key, a smallint not null, emb vector({D}) not null)")
with c.cursor().copy("copy f100 (id, a, emb) from stdin") as cp:
    for i in range(len(B)): cp.write_row((i, int(A[i]), v(B[i])))
c.execute("create index f100_a on f100(a)"); c.execute("vacuum analyze f100")
c.execute("set maintenance_work_mem='3GB'")
c.execute("create index f100_hnsw on f100 using hnsw (emb vector_cosine_ops) with (m=16, ef_construction=64)")

def fsql(i, q, sel):
    if sel == 1: return "select id from f100 where a = %s order by emb <=> %s::vector limit 10", (int(QA[i]), v(q))
    lo = 10 * (int(QA[i]) // 10)
    return "select id from f100 where a between %s and %s order by emb <=> %s::vector limit 10", (lo, lo + 9, v(q))

def bench(sel):
    lat, rec, short = [], [], 0
    for i, q in enumerate(Q):
        s, a = fsql(i, q, sel)
        t = time.perf_counter(); ids = [r[0] for r in c.execute(s, a).fetchall()]
        lat.append((time.perf_counter() - t) * 1000)
        rec.append(len(set(ids) & set(GT[sel][i].tolist())) / 10); short += len(ids) < 10
    lat = np.array(lat)
    return dict(recall10=float(np.mean(rec)), p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)), short=short)

def plan(sel):
    s, a = fsql(0, Q[0], sel)
    return " | ".join(r[0].strip() for r in c.execute("explain " + s, a).fetchall() if "->" in r[0] or "Scan" in r[0])[:160]

out = []
for sel in (1, 10):
    c.execute("set hnsw.iterative_scan=off; set hnsw.ef_search=40")
    r = bench(sel); r.update(sel=sel, mode="planner default, iterative off", plan=plan(sel)); out.append(r); print(r, flush=True)
c.execute("begin"); c.execute("drop index f100_a")
for sel in (1, 10):
    for it in ("off", "relaxed_order", "strict_order"):
        for ef in (40, 100, 200, 400):
            c.execute(f"set hnsw.ef_search={ef}; set hnsw.iterative_scan={it}")
            r = bench(sel); r.update(sel=sel, mode=f"hnsw only, iterative={it}", ef=ef, plan=plan(sel)); out.append(r); print(r, flush=True)
c.execute("rollback")
c.execute("drop table f100")
json.dump(out, open(outp, "w"), indent=1)
