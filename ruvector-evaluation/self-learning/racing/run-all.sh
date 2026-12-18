#!/usr/bin/env bash
# Runs every arm for seeds 1..8, three at a time. Needs Postgres with pgvector reachable
# (PGUSER/PGDATABASE env), e.g. PGUSER=root PGDATABASE=bench bash racing/run-all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
EPISODES=${EPISODES:-300}
for seed in 1 2 3 4 5 6 7 8; do for kind in exact pgvector ruvector ruvector-sona; do echo "$kind $seed"; done; done |
  xargs -P 3 -L 1 sh -c 'node racing/run.mjs $0 $1 '"$EPISODES"' 25 > results/racing/$0-s$1.log 2>&1'
