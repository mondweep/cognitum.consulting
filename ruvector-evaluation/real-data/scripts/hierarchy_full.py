"""Hierarchy test: WordNet mammals in pgvector DB vs ruvector DB.

1. Poincare nearest-neighbour search: ruvector_poincare_distance() vs a plain SQL
   function in the pgvector database. Checks agreement and latency.
2. Ancestor queries: recursive CTE (both) vs ruVector Cypher graph.
3. Persistence of the ruVector graph across connections.
Usage: hierarchy.py DATADIR OUTJSON
"""
import sys, json, time, os
import numpy as np, psycopg

ddir, outp = sys.argv[1], sys.argv[2]
nodes = json.load(open(f"{ddir}/nodes.json"))
P = np.load(f"{ddir}/poincare10.npy")
direct = [tuple(map(int, l.split())) for l in open(f"{ddir}/edges_direct.tsv")]
closure = set(tuple(map(int, l.split())) for l in open(f"{ddir}/closure.tsv"))
rng = np.random.default_rng(7)
qs = rng.choice(len(nodes), 200, replace=False)
res = {}

def connect(db):
    return psycopg.connect(f"host=/tmp port=5499 user=postgres dbname={db}", autocommit=True)

def np_poincare(u, X):
    uu = (u ** 2).sum(); xx = (X ** 2).sum(1); d = ((X - u) ** 2).sum(1)
    return np.arccosh(1 + 2 * d / ((1 - uu) * (1 - xx)))

truth = {int(q): [int(i) for i in np.argsort(np_poincare(P[q], P))[1:11]] for q in qs}

SQL_POINCARE = """
create or replace function poincare_dist(a real[], b real[]) returns double precision
language sql immutable parallel safe as $$
  select acosh(1 + 2 * sum((x - y) ^ 2) / ((1 - sum(x * x)) * (1 - sum(y * y))))
  from unnest(a, b) as t(x, y)
$$"""

for db in ("pgv", "ruv"):
    c = connect(db)
    c.execute("drop table if exists wn_nodes; drop table if exists wn_edges")
    c.execute("create table wn_nodes (id int primary key, name text, emb real[])")
    c.execute("create table wn_edges (child int, parent int)")
    with c.cursor().copy("copy wn_nodes from stdin") as cp:
        for i, n in enumerate(nodes): cp.write_row((i, n, P[i].tolist()))
    with c.cursor().copy("copy wn_edges from stdin") as cp:
        for a, b in direct: cp.write_row((a, b))
    c.execute("create index on wn_edges(child)")
    if db == "pgv":
        c.execute(SQL_POINCARE); fn = "poincare_dist(emb, %s::real[])"
    else:
        fn = "ruvector_poincare_distance(emb, %s::real[], -1.0)"
    lat, agree = [], []
    for q in qs:
        t = time.perf_counter()
        ids = [r[0] for r in c.execute(f"select id from wn_nodes where id <> %s order by {fn} limit 10", (int(q), P[q].tolist())).fetchall()]
        lat.append((time.perf_counter() - t) * 1000)
        agree.append(len(set(ids) & set(truth[int(q)])) / 10)
    plan = "\n".join(r[0] for r in c.execute(f"explain select id from wn_nodes order by {fn} limit 10", (P[0].tolist(),)).fetchall())
    # Ancestors via recursive CTE (standard PostgreSQL, no extension needed)
    cte_lat, cte_ok = [], []
    for q in qs[:100]:
        t = time.perf_counter()
        anc = {r[0] for r in c.execute("""with recursive a(id) as (
              select parent from wn_edges where child = %s
              union select e.parent from wn_edges e join a on e.child = a.id) select id from a""", (int(q),)).fetchall()}
        cte_lat.append((time.perf_counter() - t) * 1000)
        cte_ok.append(anc == {b for (a, b) in closure if a == q})
    res[db] = dict(poincare_knn_agreement_with_numpy=float(np.mean(agree)),
                   poincare_knn_p50_ms=float(np.percentile(lat, 50)), poincare_knn_p95_ms=float(np.percentile(lat, 95)),
                   poincare_plan=plan, ancestors_cte_exact=float(np.mean(cte_ok)),
                   ancestors_cte_p50_ms=float(np.percentile(cte_lat, 50)))
    print(db, res[db], flush=True)

# ruVector Cypher graph
c = connect("ruv")
try:
    c.execute("select ruvector_delete_graph('wn')")
except Exception:
    pass
c.execute("select ruvector_create_graph('wn')")
gid = {}
t = time.time()
for i, n in enumerate(nodes):
    gid[i] = c.execute("select ruvector_add_node('wn', array['Synset'], %s::jsonb)", (json.dumps({"name": n, "i": i}),)).fetchone()[0]
for a, b in direct:
    c.execute("select ruvector_add_edge('wn', %s, %s, 'IS_A', '{}'::jsonb)", (gid[a], gid[b]))
load_s = time.time() - t
cy = {}
q0 = int(qs[0])
for label, query in [
    ("one hop", "MATCH (a:Synset {name: '%s'})-[:IS_A]->(p) RETURN p.name" % nodes[q0]),
    ("variable length", "MATCH (a:Synset {name: '%s'})-[:IS_A*1..20]->(p) RETURN p.name" % nodes[q0]),
]:
    try:
        rows = [r[0] for r in c.execute("select * from ruvector_cypher('wn', %s)", (query,)).fetchall()]
        cy[label] = dict(ok=True, rows=len(rows), sample=rows[:3])
    except Exception as e:
        cy[label] = dict(ok=False, error=str(e).splitlines()[0][:200])
try:
    sp = c.execute("select ruvector_shortest_path('wn', %s, %s)", (gid[q0], gid[nodes.index(os.environ.get('ROOT','mammal.n.01'))])).fetchone()[0]
    cy["shortest_path_to_root"] = dict(ok=True, result=str(sp)[:300])
except Exception as e:
    cy["shortest_path_to_root"] = dict(ok=False, error=str(e).splitlines()[0][:200])
cy["expected_ancestors"] = len({b for (a, b) in closure if a == q0})
cy["stats_same_conn"] = str(c.execute("select ruvector_graph_stats('wn')").fetchone()[0])
cy["load_s"] = load_s
c2 = connect("ruv")
cy["list_graphs_new_conn"] = str(c2.execute("select ruvector_list_graphs()").fetchone()[0])
try:
    cy["stats_new_conn"] = str(c2.execute("select ruvector_graph_stats('wn')").fetchone()[0])
except Exception as e:
    cy["stats_new_conn"] = "ERROR: " + str(e).splitlines()[0][:200]
res["ruv_cypher_graph"] = cy
print(json.dumps(cy, indent=1))
json.dump(res, open(outp, "w"), indent=1)
