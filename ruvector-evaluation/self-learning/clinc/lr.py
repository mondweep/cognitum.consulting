"""Comparator for clinc/stream.mjs: a conventional learned model (logistic regression) retrained
on the same feedback items at the same checkpoints, scored on the same kind of test sample.
usage: python3 clinc/lr.py clinc/data results/clinc/logreg.json results/clinc/exact-s1.json
The third argument supplies the stream order and test sample that the vector arms used."""
import json, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.linear_model import LogisticRegression
d, out = sys.argv[1], sys.argv[2]
m = json.load(open(f"{d}/meta.json")); D = m["dim"]
Xtr = np.fromfile(f"{d}/train.f32", dtype=np.float32).reshape(-1, D); ytr = np.array(m["train"])
Xte = np.fromfile(f"{d}/test.f32", dtype=np.float32).reshape(-1, D); yte = np.array(m["test"])
ref = json.load(open(sys.argv[3])); order = np.array(ref['streamOrder']); tsel = np.array(ref['testIdx'])
curve = []
for n in [c['feedbackItems'] for c in ref['curve']]:
    idx = order[:n]
    clf = LogisticRegression(C=20, max_iter=2000).fit(Xtr[idx], ytr[idx])
    acc = float((clf.predict(Xte[tsel]) == yte[tsel]).mean())
    curve.append({"feedbackItems": n, "testAccuracy": acc}); print(n, round(acc * 100, 1))
json.dump({"kind": "logreg", "backend": "logistic regression (scikit-learn), retrained at each checkpoint", "curve": curve}, open(out, "w"), indent=1)
