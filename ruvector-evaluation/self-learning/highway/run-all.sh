#!/usr/bin/env bash
# All highway-env scenarios x arms x seeds 1-4, four at a time.
# e.g. PGUSER=root PGDATABASE=bench bash highway/run-all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/highway
for sc in racetrack highway merge roundabout; do for seed in 1 2 3 4; do for kind in exact pgvector ruvector ruvector-sona; do echo "$sc $kind $seed"; done; done; done |
  xargs -P 4 -L 1 sh -c 'python3 -u highway/run.py $0 $1 $2 > results/highway/$0-$1-s$2.log 2>&1 || echo "FAILED $0 $1 $2"'
