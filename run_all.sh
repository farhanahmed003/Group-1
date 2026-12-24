#!/usr/bin/env bash
# Reproduce every reported result. Full run takes ~5 minutes on 1 vCPU; add --quick for a ~1.5 minute smoke run.
set -euo pipefail
python -m unittest discover -s tests -t . -v
python experiments/make_sample_data.py
python experiments/run_experiments.py "$@" --out results
python experiments/analyse_monitoring.py results
python experiments/make_figures.py results
echo "Done. See results/results.json, results/*.csv and results/figures/."
