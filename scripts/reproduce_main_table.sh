#!/bin/bash
# Reproduces the OnePTS rows of the main table (one-call arm and ladder arm of every dataset, with the DiffPTS sampler
# on the same checkpoints).  Requires the trained checkpoints under $ONEPTS_CKPT_ROOT (see README.md).
set -e
cd "$(dirname "$0")/.."
export ONEPTS_HOME="$PWD"
python3 scripts/run_configs.py "$@"
