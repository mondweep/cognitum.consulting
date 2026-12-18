# ruVector under test: claims, method and findings

An independent, reproducible check of three claims about [ruVector](https://github.com/ruvnet/ruvector), tested at commit `36563ff` (ruvector-postgres 2.0.6, schema 0.3.0) against pgvector 0.8.1 on PostgreSQL 16. Tests ran December 2026. The self-learning test (H3) used the ruVector Node package (`ruvector` 0.3.29, `@ruvector/sona` 0.1.13) against pgvector 0.6.0.

| Hypothesis | Verdict |
| --- | --- |
| **H1.** ruVector's hypergraph architecture lets a CPU do work that normally needs a GPU. | **Not supported.** Vector search in ruVector is standard HNSW; the hypergraph is a separate relationship store that search does not use. On the same machine with 1M vectors, an A100 GPU answered queries about 10× faster with higher recall. |
| **H2.** ruVector is a drop-in replacement for pgvector and, thanks to the hypergraph, far more capable. | **Not supported.** 0 of 33 everyday pgvector statements ran unchanged (15 of 33 after renaming types and operator classes). At equal recall, pgvector was faster on synthetic and real data, and handled filtered queries better. ruVector does add genuinely useful extras (hyperbolic distance, graph functions). |
| **H3.** ruVector learns with use: the more it is used, the better and faster it gets, beyond pgvector. | **Not supported.** Agents and classifiers built on episodic memory improved with use by the same amount on every store (pgvector, ruVector, ruVector + SONA, brute force), on a racing simulator, four highway-env driving scenarios, and the CLINC150 and Banking77 feedback streams. SONA's learned adjustment stayed around 1e-5 and changed no prediction, and repeated queries were no faster or more accurate. |

## Headline numbers

**Drop-in compatibility** (33 pgvector statements): pgvector 33/33, ruVector unchanged 0/33, ruVector after renames 15/33. Both extensions register an index method named `hnsw`, so they cannot be installed in the same database.

**Speed at matched recall** (HNSW m 16, ef_construction 64, top 10, one client, 4-core cloud VM):

| Data | pgvector | ruVector | Index build |
| --- | --- | --- | --- |
| 100k synthetic 1,536-d | 2.4–3.6× faster | | 203 s vs 587 s |
| 100k DBpedia OpenAI 1,536-d | 1.4–1.8× faster | | 141 s vs 441 s |
| 990k DBpedia OpenAI 1,536-d | 20.4 ms @ 0.981 | 32.8 ms @ 0.981 | 67 min vs 132 min |

**Filtered search** (category filter matching about 5% of rows): at 100k ruVector returned fewer than 10 results for 485 of 500 queries at ef 40 (recall 0.49); pgvector's planner used an exact scan (recall 1.0). At 990k both engines fall short by default (pgvector 0.20, ruVector 0.50); pgvector's `hnsw.iterative_scan = relaxed_order` restores 0.94, and ruVector needs ef 400 (0.97 at about 29 ms).

**GPU versus CPU** (Colab A100, 1M synthetic 1,536-d, 1,000 queries):

| Engine | Recall@10 | p50 | Build |
| --- | --- | --- | --- |
| FAISS GPU IVF (nprobe 32) | 0.987 | 0.48 ms | 7.9 s |
| FAISS CPU HNSW (ef 400) | 0.937 | 5.76 ms | 318 s |
| ruVector HNSW (ef 400) | 0.935 | 4.93 ms | 633 s |

ruVector is a competitive CPU engine (slightly faster than FAISS HNSW here), not a GPU substitute.

**Research modules** (standalone Rust crates, called from a Rust harness, 100k DBpedia):
- ACORN filtered search: recall 0.15–0.29 at 1% and 10% filters, almost insensitive to ef; build about 25 min (all-pairs). pgvector: recall 1.0 at 6.8 ms.
- GNN reranking after RaBitQ: +0.02 recall at most, 6–23 ms extra. Exact reranking of the same shortlist: 0.57 → 0.96. pgvector `binary_quantize` + exact rerank: 0.984 at 5.6 ms.
- None of ACORN, RaBitQ or the GNN reranker is reachable from ruvector-postgres yet.

**Hierarchies** (WordNet): Poincaré embeddings preserve the mammal taxonomy far better than Euclidean ones (MAP 0.925 vs 0.350 at 10 dims), but that gain comes from training, outside either database. ruVector's native Poincaré distance is 9–13× faster than a SQL function; neither database can index it. ruVector's Cypher works for one hop; multi-hop and variable-length patterns returned empty results.

**Self-learning (H3)** (same agent code on four stores; full tables in [`self-learning/`](self-learning/)):

| Test | pgvector | ruVector | ruVector + SONA | Brute force |
| --- | --- | --- | --- | --- |
| Racing simulator, share of lap completed, unseen circuits (8 seeds; 0.03 before training) | 0.38 | 0.33 | 0.36 | 0.36 |
| CLINC150 held-out accuracy after 15,000 feedback items | 82.2% | 82.4% | 82.4% | 83.3% |
| Banking77 held-out accuracy after 10,003 feedback items | 84.6% | 84.5% | 84.5% | 84.6% |
| highway-env racetrack-oval return, unseen track (37.9 before training) | 111.8 | 124.3 | 124.4 | 126.0 |

Differences between stores sit inside the 95% confidence intervals. The learning comes from storing and retrieving experience, which any vector store does. A logistic regression trained on the same CLINC150 feedback reached 90.4%. Over 5 repeated passes of 1,500 queries, recall and latency were flat for both stores (pgvector 0.979 recall, 0.47 ms; ruVector 0.984, 0.19 ms in process). An interactive demo of the racing and driving chapters is in [`docs/`](../docs/) at the repository root.

## Positioning advice in brief

Lead with what holds up: a fast Rust CPU vector engine, hyperbolic and graph functions inside Postgres, and one codebase from server to WASM and edge. Stop saying "drop-in pgvector replacement", "hypergraph does GPU work" and "gets better the more you use it". Before marketing those, rename the index method, add pgvector-compatible names, fix filtered search, and benchmark against real pgvector rather than a brute-force loop. The full argument is in the story page.

## Layout

| Path | What |
| --- | --- |
| `scripts/` | Synthetic data generator, pgvector/ruVector benchmark, compatibility suite, WordNet scripts |
| `results/synthetic/` | Synthetic 100k, compatibility and mammal-hierarchy results (JSON) |
| `real-data/scripts/` | DBpedia prep, 1M runs, filter tests, Rust harness for ACORN and reranking, full WordNet |
| `real-data/results/` | Real-data results (JSON and text) |
| `gpu/` | `run_gpu_bench.sh` and `gpu_vs_cpu_bench.py` for the GPU vs CPU run (works on Colab or vast.ai) |
| `results/gpu-colab/` | Colab A100 results |
| `self-learning/` | Self-learning (H3) tests: racing simulator, highway-env, CLINC150 and Banking77 streams, repeated-use test |
| `story/` | Scrollytelling page source and the CSVs behind its charts |

## Reproducing

1. Build PostgreSQL 16, pgvector 0.8.1 and ruvector-postgres (pgrx 0.12.9) in separate databases; copy `crates/ruvector-postgres/sql/ruvector--0.3.0.sql` into the extension directory before `CREATE EXTENSION ruvector`.
2. Synthetic: `python scripts/gen_data.py`, then `python scripts/bench.py pgv|ruv ...` and `python scripts/compat.py [--renamed]`.
3. Real data: `real-data/scripts/prep_dbpedia.py` pulls `KShivendu/dbpedia-entities-openai-1M` from Hugging Face; `run1m.sh` and `run_rest.sh` show the order used. Paths in the shell scripts are those of our machine; adjust them.
4. GPU: `N=1000000 bash gpu/run_gpu_bench.sh` on a CUDA machine.
5. Self-learning: see the Reproduce section of `self-learning/README.md`.

## Caveats

Each configuration ran once with a single client; absolute timings depend on hardware, ratios are the point. Filters used a synthetic category column. ruVector changes quickly, and later releases may behave differently. This is an independent evaluation, not affiliated with the ruVector project.

