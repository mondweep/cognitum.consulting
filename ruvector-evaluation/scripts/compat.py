"""Run pgvector-style SQL statements unchanged against a database and record pass/fail.
Usage: compat.py DBNAME OUTJSON
Each statement runs in its own transaction on a fresh scratch table.
"""
import sys, json, psycopg

db, outp = sys.argv[1], sys.argv[2]
RENAME = "--renamed" in sys.argv
import re
def fix(sql):
    if not RENAME: return sql
    sql = re.sub(r"\bvector_(l2|cosine|ip)_ops", r"ruvector_\1_ops", sql)
    sql = re.sub(r"\bvector\b(?!_)", "ruvector", sql)
    return sql

SETUP = ["drop table if exists c_items", "create table c_items (id serial primary key, cat int, embedding vector(3))",
         "insert into c_items (cat, embedding) values (1,'[1,2,3]'),(2,'[4,5,6]'),(1,'[1,1,1]')"]
TESTS = [
    ("CREATE EXTENSION vector", "create extension if not exists vector"),
    ("column type vector(n)", "create temp table t1 (e vector(3))"),
    ("insert text literal", "insert into c_items (cat, embedding) values (3,'[7,8,9]')"),
    ("L2 operator <->", "select id from c_items order by embedding <-> '[3,1,2]' limit 5"),
    ("cosine operator <=>", "select id from c_items order by embedding <=> '[3,1,2]' limit 5"),
    ("inner product <#>", "select id from c_items order by embedding <#> '[3,1,2]' limit 5"),
    ("L1 operator <+>", "select id from c_items order by embedding <+> '[3,1,2]' limit 5"),
    ("HNSW index, vector_l2_ops", "create index on c_items using hnsw (embedding vector_l2_ops)"),
    ("HNSW index, vector_cosine_ops + WITH", "create index on c_items using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64)"),
    ("IVFFlat index", "create index on c_items using ivfflat (embedding vector_l2_ops) with (lists = 1)"),
    ("SET hnsw.ef_search", "set hnsw.ef_search = 100; select id from c_items order by embedding <-> '[3,1,2]' limit 1"),
    ("SET ivfflat.probes", "set ivfflat.probes = 10"),
    ("SET hnsw.iterative_scan (0.8)", "set hnsw.iterative_scan = relaxed_order"),
    ("l2_distance()", "select l2_distance(embedding, '[3,1,2]') from c_items"),
    ("cosine_distance()", "select cosine_distance(embedding, '[3,1,2]') from c_items"),
    ("inner_product()", "select inner_product(embedding, '[3,1,2]') from c_items"),
    ("vector_dims()", "select vector_dims(embedding) from c_items"),
    ("vector_norm()", "select vector_norm(embedding) from c_items"),
    ("l2_normalize()", "select l2_normalize(embedding) from c_items"),
    ("avg(vector)", "select avg(embedding) from c_items"),
    ("sum(vector)", "select sum(embedding) from c_items"),
    ("vector + vector", "select embedding + embedding from c_items"),
    ("subvector()", "select subvector(embedding, 1, 2) from c_items"),
    ("cast to real[]", "select embedding::real[] from c_items"),
    ("cast from real[]", "select array[1,2,3]::real[]::vector"),
    ("halfvec type", "select '[1,2,3]'::halfvec"),
    ("HNSW on halfvec expression", "create index on c_items using hnsw ((embedding::halfvec(3)) halfvec_l2_ops)"),
    ("sparsevec type", "select '{1:1,3:2}/5'::sparsevec"),
    ("binary_quantize() + bit", "select binary_quantize(embedding) from c_items"),
    ("Hamming <~> on bit", "select '101'::bit(3) <~> '111'::bit(3)"),
    ("filtered ANN query", "select id from c_items where cat = 1 order by embedding <-> '[3,1,2]' limit 5"),
    ("distance in WHERE", "select count(*) from c_items where embedding <-> '[3,1,2]' < 5"),
    ("pgvector-python type lookup", "select oid from pg_type where typname = 'vector'"),
]
res = []
with psycopg.connect(f"host=/tmp port=5499 user=postgres dbname={db}", autocommit=True) as conn:
    for name, sql in TESTS:
        try:
            with conn.transaction():
                for s in SETUP: conn.execute(fix(s))
                cur = conn.execute(fix(sql))
                if name.endswith("type lookup") and not cur.fetchall():
                    raise Exception("no type named 'vector'")
            res.append(dict(test=name, ok=True))
        except Exception as e:
            res.append(dict(test=name, ok=False, error=str(e).splitlines()[0][:160]))
json.dump(res, open(outp, "w"), indent=1)
print(f"{db} renamed={RENAME}: {sum(r['ok'] for r in res)}/{len(res)} pass")
for r in res:
    print(("PASS " if r["ok"] else "FAIL ") + r["test"] + ("" if r["ok"] else "  -- " + r["error"]))
