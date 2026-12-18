#!/usr/bin/env bash
# Re-runs seed 1 of every scenario and arm with RECORD=1 to save drives for the browser replay.
# e.g. PGUSER=root PGDATABASE=bench bash highway/record-all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/highway-replay
for sc in racetrack highway merge roundabout; do for kind in exact pgvector ruvector ruvector-sona; do echo "$sc $kind 1"; done; done |
  xargs -P 4 -L 1 sh -c 'RECORD=1 python3 -u highway/run.py $0 $1 $2 > results/highway-replay/$0-$1-s$2.log 2>&1 || echo "FAILED $0 $1 $2"'
