"""Export a prepared dataset to raw little-endian files for the Rust harness,
with a 0..99 attribute per row for 1% and 10% filters and exact ground truth.
Usage: export_rust.py DATADIR OUTDIR"""
import sys, os, numpy as np
d, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
B = np.load(f"{d}/base.npy", mmap_mode="r"); Q = np.load(f"{d}/queries.npy"); GT = np.load(f"{d}/gt.npy")
rng = np.random.default_rng(7)
a = rng.integers(0, 100, len(B)).astype(np.uint8); qa = rng.integers(0, 100, len(Q)).astype(np.uint8)
np.asarray(B, dtype="<f4").tofile(f"{out}/base.f32"); Q.astype("<f4").tofile(f"{out}/queries.f32")
a.tofile(f"{out}/attrs.u8"); qa.tofile(f"{out}/qattrs.u8")
GT[:, :10].astype("<i4").tofile(f"{out}/gt.i32")
g1 = np.empty((len(Q), 10), "<i4"); g10 = np.empty((len(Q), 10), "<i4")
for i in range(len(Q)):
    s = np.asarray(B @ Q[i]) if len(B) <= 200000 else None
    for g, m in ((g1, a == qa[i]), (g10, a // 10 == qa[i] // 10)):
        idx = np.nonzero(m)[0]; g[i] = idx[np.argsort(-s[idx])[:10]]
g1.tofile(f"{out}/gt_s1.i32"); g10.tofile(f"{out}/gt_s10.i32")
print("ok", len(B), "sel1", float((a == 0).mean()), "sel10", float((a // 10 == 0).mean()))
