#!/usr/bin/env bash
# Regenerates the data and every number in the README (about 15 seconds on a laptop).
set -euo pipefail
cd "$(dirname "$0")"
python src/generate_data.py --n-merchants 300 --days 365 --seed 42
cd src && python train_payout_model.py && python aml_detector.py
