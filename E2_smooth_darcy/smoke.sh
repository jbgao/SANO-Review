#!/usr/bin/env bash
# Smoke test: unit tests of the sano package, then every E1 program on tiny data (17x17, 1 epoch, seed 0).
#   PY=/path/to/python bash smoke.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python}"
export SANO_SMOKE=1
LOG=smoke_log.txt; : > "$LOG"
rm -rf results_smoke
fail=0
run() { echo "=== $*" | tee -a "$LOG"; if "$@" >> "$LOG" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOG)"; fail=1; fi; }

run bash -c "cd .. && '$PY' -m pytest -q tests"
for m in fno_bc sano_f8_no_warp sano_f8; do run "$PY" -u e1d_run.py --model "$m" --seed 0; done
run "$PY" -u e1d_run.py --model sano_f8 --seed 0      # rerun must skip
run "$PY" summarize.py
[ "$fail" = 0 ] && echo "SMOKE TEST PASSED" || echo "SMOKE TEST HAD FAILURES"
exit $fail
