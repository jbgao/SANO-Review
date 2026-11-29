#!/usr/bin/env bash
# E5 smoke test: every program on tiny data (N=64, 2 epochs, eps=0.04, seed 0, r=4), including the parallel
# launcher path, the restart skip and the summary. Takes well under a minute on a CPU.
#   PY=/path/to/python bash smoke.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python}"
export SANO_SMOKE=1
export SANO_HEARTBEAT=5
LOG=smoke_log.txt; : > "$LOG"
rm -rf results_smoke data_cache_smoke
fail=0
run() { echo "=== $*" | tee -a "$LOG"; if "$@" >> "$LOG" 2>&1; then echo "   ok"; else echo "   FAILED (see $LOG)"; fail=1; fi; }

run "$PY" -u e5_run.py --data-only
run "$PY" -u e5_run.py --list-jobs
run "$PY" -u e5_run.py --all
run "$PY" -u e5_run.py --model sano_r1 --r 0 --eps 0.04 --seed 0     # rerun must skip
grep -q "\[skip\]" "$LOG" || { echo "   restart skip NOT seen"; fail=1; }
run "$PY" summarize.py
rm -rf results_smoke
run env PAR=2 HEARTBEAT=5 bash run_all.sh          # the parallel launcher used on the server
run env PAR=2 bash run_all.sh                      # second launch: every job must be skipped
grep -q "\[skip \]" "$LOG" || { echo "   launcher restart skip NOT seen"; fail=1; }
[ "$fail" = 0 ] && echo "SMOKE TEST PASSED" || echo "SMOKE TEST HAD FAILURES"
exit $fail
