#!/usr/bin/env bash
# E5b smoke test: every program on tiny data (N=64, 2 epochs, eps=0.04, seed 0, 2 restarts), including the restart
# skip, the summary (selection by training loss) and the parallel launcher. Takes a few minutes on a laptop CPU/GPU.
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

run "$PY" -u e5b_run.py --data-only
run "$PY" -u e5b_run.py --list-jobs
run "$PY" -u e5b_run.py --all
run "$PY" -u e5b_run.py --model sano_r1 --r 0 --eps 0.04 --seed 0 --restart 1     # rerun must skip
grep -q "\[skip\]" "$LOG" || { echo "   restart skip NOT seen"; fail=1; }
run "$PY" -u summarize.py
grep -q "Selection check" "$LOG" || { echo "   summary NOT produced"; fail=1; }
rm -rf results_smoke
run env PAR=2 HEARTBEAT=5 bash run_all.sh          # the parallel launcher used on the server
run env PAR=2 bash run_all.sh                      # second launch: every job must be skipped
grep -q "\[skip \]" "$LOG" || { echo "   launcher restart skip NOT seen"; fail=1; }
grep -q "E5b complete" "$LOG" || { echo "   launcher did not complete"; fail=1; }
[ "$fail" = 0 ] && echo "SMOKE TEST PASSED" || echo "SMOKE TEST HAD FAILURES"
exit $fail
