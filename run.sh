#!/usr/bin/env bash
set -euo pipefail
make
make run
python3 scripts/validate_results.py --results results/anomalies.csv
