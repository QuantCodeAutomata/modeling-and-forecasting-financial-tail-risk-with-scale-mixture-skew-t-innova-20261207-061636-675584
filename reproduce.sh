#!/usr/bin/env bash
# Runs the tests and all five experiments with the executed configuration (see README.md).
set -e
python -m pytest -m "not market_data"
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
