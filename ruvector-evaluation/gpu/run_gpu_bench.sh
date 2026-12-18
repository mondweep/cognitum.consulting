#!/usr/bin/env bash
# One-shot setup + run on a fresh CUDA 12 GPU box (vast.ai, Ubuntu, Python 3.10+).
# Needs ~20 GB RAM for the default 1M x 1536 run (use N=200000 for small boxes).
# Usage:  N=1000000 bash run_gpu_bench.sh 2>&1 | tee bench.log
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
N=${N:-1000000}
DIM=${DIM:-1536}
WORK=${WORK:-$HOME/ruvector-h1}
RUVECTOR_COMMIT=36563ffdc72bccdfcc7560093b5bf740e5bcc9fe   # same commit tested on CPU
mkdir -p "$WORK" && cd "$WORK"

# Use a venv where possible; Colab's Python has no ensurepip, so fall back to system pip there.
if [ "${NO_VENV:-0}" != "1" ] && python3 -m venv venv 2>/dev/null; then
  . venv/bin/activate
else
  rm -rf venv; echo "No venv: installing into the system Python"
fi
pip install -q --upgrade pip
pip install -q numpy faiss-gpu-cu12 maturin

[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
if ! command -v cargo >/dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  . "$HOME/.cargo/env"
fi
if [ ! -d ruvector ]; then
  git clone https://github.com/ruvnet/ruvector.git
fi
(cd ruvector && git checkout -q $RUVECTOR_COMMIT && cd crates/ruvector-py && pip install -q . )

nvidia-smi
python3 "$SCRIPT_DIR/gpu_vs_cpu_bench.py" --n "$N" --dim "$DIM"
