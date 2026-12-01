#!/usr/bin/env bash
# Reproduce everything end-to-end (about 10 minutes on 4 cores).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results figures
python scripts/download_data.py
python -m pytest -q tests
python scripts/run_main.py          # designs A/B, J in {4,5,6,7}, k in {5,10,20,50,full}
python scripts/run_sim.py           # false-positive rate / power
python scripts/run_decomp.py        # band decomposition of M2 gains
python scripts/analyze.py           # R2 / Sharpe / bootstrap / CV tables and figures
python scripts/summarize_sim_decomp.py
python scripts/interpret.py         # band x theme heatmap, band variance shares, cycle counts
