import psycopg, time, numpy as np, sys
rng = np.random.default_rng(7); qs = rng.choice(82115, 200, replace=False)
for db in ("pgv", "ruv", "pgv"):
    c = psycopg.connect(f"host=/tmp port=5499 user=postgres dbname={db}", autocommit=True)
    lat = []
    for q in qs[:100]:
        t = time.perf_counter()
        c.execute("""with recursive a(id) as (select parent from wn_edges where child = %s
              union select e.parent from wn_edges e join a on e.child = a.id) select id from a""", (int(q),)).fetchall()
        lat.append((time.perf_counter() - t) * 1000)
    print(db, np.percentile(lat, 50), np.percentile(lat, 95))
