#!/usr/bin/env bash
# Installs the dependencies, runs the tests and all experiments.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python -m pytest
for name in universe exp1 exp2 exp3 exp4; do
  python -m "exp.${name}"
done
