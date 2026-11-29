#!/usr/bin/env bash
# E6 smoke test: tiny data, one epoch, resolutions up to 129; exercises every program.   PY=... bash smoke.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python}"
export SANO_SMOKE=1 SANO_HEARTBEAT=0
# finished (model, seed) pairs in results_smoke/ are skipped; delete that folder by hand for a clean smoke run
"$PY" -u e6_run.py --all
"$PY" summarize.py > /dev/null
test -s results_smoke/summary.md && echo "SMOKE PASSED"
