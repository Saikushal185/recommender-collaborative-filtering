#!/usr/bin/env bash
# Generate ratings and evaluate the recommenders vs a popularity baseline.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_data.py
python3 src/recommend.py
echo ""
echo "See reports/learning_curve.png and reports/metrics.json"
