# Does ruVector get better the more you use it?

Hypothesis under test: *ruVector has self-learning capabilities; the more it is used, the better
it gets, learning patterns better than comparable technologies (such as pgvector), and so it
becomes faster and more capable.*

Run on 2026-12-18 with `ruvector` 0.3.29 (native HNSW), `@ruvector/sona` 0.1.13 and
PostgreSQL 16 + pgvector 0.6.0, all on the same 4-core cloud container.

## Design

Every test separates two things that are easy to blur:

1. **Learning that comes from the application's memory.** Storing past experiences and
   looking up similar ones gets better with use in *any* vector store.
2. **Learning that ruVector adds on top.** The only learning surface that sits in the
   query path is SONA (Micro-LoRA adapters trained from rewarded "trajectories"). The
   ruVector README itself says plain search does not change learned weights.

So each experiment runs the **same agent code** on four memory backends
([`backends.mjs`](backends.mjs)):

| Arm | What it is |
|---|---|
| `exact` | brute-force search in JavaScript (the reference) |
| `pgvector` | PostgreSQL + pgvector HNSW (m=16, ef_construction=64, ef_search=64) |
| `ruvector` | ruVector `VectorDB` HNSW, same parameters |
| `ruvector-sona` | as `ruvector`, and every vector passes through SONA's learned Micro-LoRA; SONA gets every episode (or every feedback item) as a rewarded trajectory, plus a forced learning cycle every 10 episodes / 500 items |

### 1. Simulated racing ([`racing/`](racing))

An original 2D racing simulator: six closed circuits with walls, cone obstacles and a grip
limit (turn too fast and the car spins out). Four circuits are used in training; two
(`hairpins`, `cone-twister`) are **never driven in training** and test whether learning
transfers. The agent sees 9 distance sensors plus speed and picks 1 of 9 steer/throttle
actions using episodic control: it looks up the 12 most similar past moments in the vector
store and takes the action whose past outcomes were best. 300 training episodes; every 25
episodes it drives every circuit from three grid slots with no exploration. 8 seeds per arm.
For scale, a 10-line hand-written follow-the-gap driver completes all six circuits.

### 2. Public data: CLINC150 intents with feedback ([`clinc/`](clinc))

15,000 public CLINC150 training requests arrive one at a time; the system predicts the intent
from its memory (5-NN vote), then is told the right answer and stores it. Accuracy is measured
on a fixed sample of 1,500 held-out test requests as feedback accumulates. A logistic
regression retrained on the same feedback is the "conventional ML" comparator.
Embeddings: Hugging Face is blocked from the sandbox, so all arms share a 256-d TF-IDF + SVD
(LSA) embedding fitted on the training text only.

### 3. Does the store get faster or more accurate with repeated use? ([`clinc/ann.mjs`](clinc/ann.mjs))

15,000 vectors loaded into pgvector and ruVector; the same 1,500 queries run in 5 consecutive
passes, recording recall@10 against exact search and latency.

## Results

### Racing: mean share of a lap completed (8 seeds, ±95% CI)

| Arm | Before training | Episodes 200-300, training circuits | Episodes 200-300, unseen circuits |
|---|---|---|---|
| exact | 0.06 / 0.03 | 0.43 ± 0.05 | 0.36 ± 0.04 |
| pgvector | 0.06 / 0.03 | 0.39 ± 0.03 | 0.38 ± 0.06 |
| ruVector | 0.06 / 0.03 | 0.42 ± 0.03 | 0.33 ± 0.06 |
| ruVector + SONA | 0.06 / 0.03 | 0.40 ± 0.05 | 0.36 ± 0.03 |

All four arms improve 6-12x with use, by the same amount; the differences between arms are
inside the noise. SONA's learned transform moved vectors by about 0.00001 (sensor values span
0-1), so it had no measurable effect. Raising its learning rate 25x only reached 0.00006.

### CLINC150: held-out accuracy as feedback accumulates

| Feedback items | 150 | 600 | 2,400 | 15,000 |
|---|---|---|---|---|
| exact | 35.3% | 58.1% | 74.2% | 83.3% |
| pgvector | 35.3% | 58.1% | 74.1% | 82.2% |
| ruVector | 35.3% | 58.1% | 73.9% | 82.4% |
| ruVector + SONA | 35.3% | 58.1% | 73.9% | 82.4% |
| logistic regression | 37.7% | 65.6% | 83.9% | 90.4% |

SONA processed all 15,000 trajectories and stored 1,444 patterns, and changed no prediction.

### Repeated use: 5 passes of the same 1,500 queries over 15,000 vectors

| | recall@10, pass 1 → 5 | p50 latency, pass 1 → 5 |
|---|---|---|
| pgvector | 0.979 → 0.979 | 0.48 → 0.46 ms |
| ruVector | 0.984 → 0.984 | 0.19 → 0.19 ms |

Neither store changes with use. ruVector is about 2.5x faster per query here, but it runs
in-process while pgvector is reached over a local socket through SQL, so this mostly measures
architecture rather than learning.

## Verdict

- **"It gets better the more we use it": true for the application, not specific to ruVector.**
  Storing experiences and retrieving similar ones produced the same learning curve on pgvector,
  on ruVector and on a plain brute-force list.
- **"It learns patterns better than comparable technologies": not supported.** ruVector's
  learning layer (SONA) ran, recorded trajectories and formed patterns, but did not change
  retrieval, so it added nothing over pgvector in either test.
- **"It becomes faster with use": not supported.** Latency and recall were flat across
  repeated passes. ruVector is faster than pgvector from the first query, for architectural
  reasons, not because it learned.
- A conventional learned model (logistic regression) beat every memory arm on CLINC150 by 8-10
  points once it had 2,400+ examples: the gap to beat is learning *on top of* the store.

Limits: one simulator and one public dataset; LSA instead of a pretrained sentence model;
SONA used through its public Node API with its documented knobs, not via ruVector's other
research surfaces (GNN re-ranking, MRAgent graph reconstruction, Darwin tuning), which its
README describes as not automatic. See the project write-up for further public datasets to
extend this.

## Extension (same day): public driving scenarios and Banking77

### highway-env ([`highway/`](highway))

The same episodic-memory agent, driven from Python through [`memserver.mjs`](memserver.mjs) so it
uses the identical Node backends, on four public [highway-env](https://highway-env.farama.org/)
1.12 scenarios. `racetrack` trains on `racetrack-v1` and `racetrack-large-v1` and is also
tested on `racetrack-oval-v1`, which it never drives in training (5 steering levels,
occupancy-grid observation, 40 s episodes). `highway`, `merge` and `roundabout` use traffic
seeds never seen in training (5 meta-actions, kinematics observation). 4 seeds per arm, 64 runs.
Mean evaluation return, average of the last three checkpoints (±95% CI):

| Scenario | Before training | exact | pgvector | ruVector | ruVector + SONA |
|---|---|---|---|---|---|
| racetrack (trained circuits) | 42.3 | 95.1 ± 7.4 | 91.1 ± 14.7 | 85.0 ± 8.5 | 93.0 ± 5.5 |
| racetrack-oval (unseen) | 37.9 | 126.0 ± 20.1 | 111.8 ± 13.3 | 124.3 ± 27.0 | 124.4 ± 15.4 |
| highway | 9.9 | 17.8 ± 0.9 | 16.9 ± 1.8 | 17.4 ± 1.3 | 17.4 ± 1.3 |
| merge | 6.6 | 12.1 ± 0.5 | 12.1 ± 0.6 | 12.0 ± 0.5 | 12.0 ± 0.5 |
| roundabout | 7.1 | 9.0 ± 0.7 | 8.9 ± 0.7 | 9.0 ± 0.8 | 9.0 ± 0.7 |

Every scenario improves with use, by the same amount on every store. The logged `crashRate`
counts any termination, including reaching the end of the merge road, so use returns, not that field.

### Banking77

Same feedback stream as CLINC150 (`DATASET=banking77 node clinc/stream.mjs <arm> 1`), 10,003
training requests, 77 banking intents, 1,500 held-out test requests:

| Feedback items | 150 | 1,200 | 4,800 | 10,003 |
|---|---|---|---|---|
| exact | 36.3% | 68.5% | 81.3% | 84.6% |
| pgvector | 36.3% | 68.5% | 81.3% | 84.6% |
| ruVector | 36.3% | 68.5% | 81.5% | 84.5% |
| ruVector + SONA | 36.3% | 68.5% | 81.5% | 84.5% |
| logistic regression | 38.4% | 75.9% | 86.0% | 88.7% |

### Still to run

Baidu-ULTR click logs, LongMemEval, BEIR and ANN-Benchmarks are hosted on huggingface.co,
ann-benchmarks.com and public.ukp.informatik.tu-darmstadt.de, which the sandbox used here
could not reach.

## Reproduce

```bash
cd ruvector-evaluation/self-learning && npm ci
sudo apt-get install -y postgresql-16-pgvector   # then a role/db, e.g. PGUSER=root PGDATABASE=bench
PGUSER=root PGDATABASE=bench bash racing/run-all.sh
curl -sfLO https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
python3 clinc/embed.py data_full.json clinc/data
for k in exact pgvector ruvector ruvector-sona; do node clinc/stream.mjs $k 1; done
python3 clinc/lr.py clinc/data results/clinc/logreg.json results/clinc/exact-s1.json
node clinc/ann.mjs
DATASET=banking77 ...   # see Banking77 above
PGUSER=root PGDATABASE=bench bash highway/run-all.sh   # needs pip install highway-env
python3 summarize.py
```


## Browser demo (live runs and replay)

`docs/` at the repository root holds an interactive page for Chapters 9 and 10: the racing agent runs live in the browser against browser builds of all four stores, and the highway-env scenarios run live through Pyodide or as a replay. `highway/record-all.sh` re-runs seed 1 of every scenario and store with `RECORD=1` and writes the drives to `results/highway-replay/` (results go to `*.result.json` there, so the published results are untouched). In that rerun, exact search reproduced the published numbers exactly; the HNSW stores came out slightly different, as approximate search does from run to run. In browser tests, a full live racetrack run with exact search (Pyodide) and the racing chapter both matched the published numbers at every checkpoint.
