"""Embed CLINC150 (in-scope train + test) with a self-fitted LSA model.

Hugging Face is not reachable from the evaluation sandbox, so instead of a pretrained
sentence model we fit TF-IDF (word 1-2 grams + char 3-5 grams) and a 256-d truncated SVD
on the TRAIN text only, then L2-normalise. Every arm uses these same vectors.
usage: python3 clinc/embed.py path/to/data_full.json clinc/data
       python3 clinc/embed.py banking77 path/to/train.csv path/to/test.csv banking77/data
"""
import json, sys, os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_union

if sys.argv[1] == "banking77":
    import csv
    rd = lambda f: [(r["text"], r["category"]) for r in csv.DictReader(open(f))]
    train, test, out = rd(sys.argv[2]), rd(sys.argv[3]), sys.argv[4]
else:
    src, out = sys.argv[1], sys.argv[2]
    d = json.load(open(src))
    train, test = d["train"], d["test"]
os.makedirs(out, exist_ok=True)
labels = sorted({l for _, l in train})
lid = {l: i for i, l in enumerate(labels)}
vec = make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                 TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))
Xtr = vec.fit_transform([t for t, _ in train])
svd = TruncatedSVD(256, random_state=0).fit(Xtr)
def emb(texts):
    Z = svd.transform(vec.transform(texts)).astype(np.float32)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-9)
Etr, Ete = emb([t for t, _ in train]), emb([t for t, _ in test])
Etr.tofile(f"{out}/train.f32"); Ete.tofile(f"{out}/test.f32")
json.dump({"dim": 256, "labels": labels, "train": [lid[l] for _, l in train], "test": [lid[l] for _, l in test]}, open(f"{out}/meta.json", "w"))
print("train", Etr.shape, "test", Ete.shape, "labels", len(labels))
