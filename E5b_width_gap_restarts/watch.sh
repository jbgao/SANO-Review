#!/usr/bin/env bash
# Screen heartbeat for a run started with start.sh: prints every new line of run_all.log plus one status line
# every HEARTBEAT seconds (default 30), so the ssh connection never goes idle.
# Ctrl+c (or a dropped connection) stops only this watcher; the jobs keep running.
#   bash watch.sh
cd "$(dirname "${BASH_SOURCE[0]}")"
LOG="${LOG:-run_all.log}"
RD="${RD:-results}"
tail -n 5 -F "$LOG" 2>/dev/null &
TAIL=$!
trap 'kill $TAIL 2>/dev/null; echo; echo "[watch] stopped watching; jobs continue in the background"; exit 0' INT TERM HUP EXIT
while true; do
  sleep "${HEARTBEAT:-30}"
  NJOBS=$(cat "$RD/.njobs" 2>/dev/null || echo "?")
  ndone=$(ls "$RD"/*_k*.json 2>/dev/null | wc -l)
  if command -v pgrep >/dev/null 2>&1; then
    n="$( (pgrep -f "python.*e5b_run[.]py --model" 2>/dev/null || true) | wc -l) jobs active, "
  else
    n=""
  fi
  if grep -q "E5b complete" "$LOG" 2>/dev/null; then
    echo "[screen heartbeat $(date +%H:%M:%S)] finished: ${ndone}/${NJOBS} done"
    echo "[watch] run finished; summary is in $RD/summary.md"; break
  fi
  echo "[screen heartbeat $(date +%H:%M:%S)] running: ${n}${ndone}/${NJOBS} done"
done
