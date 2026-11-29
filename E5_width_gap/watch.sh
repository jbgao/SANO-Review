#!/usr/bin/env bash
# Screen heartbeat for a run started with start.sh / nohup: prints one status line to the TERMINAL every
# HEARTBEAT seconds (default 30), plus every new line of run_all.log, so the ssh connection never goes idle.
# Ctrl+c (or a dropped connection) stops only this watcher; the jobs keep running.
#   bash watch.sh
cd "$(dirname "${BASH_SOURCE[0]}")"
LOG="${LOG:-run_all.log}"
RD="${RD:-results}"
NJOBS="${NJOBS:-195}"
tail -n 5 -F "$LOG" 2>/dev/null &
TAIL=$!
trap 'kill $TAIL 2>/dev/null; echo; echo "[watch] stopped watching; jobs continue in the background"; exit 0' INT TERM HUP EXIT
while true; do
  sleep "${HEARTBEAT:-30}"
  n=$( (pgrep -f "e5_run[.]py --model" 2>/dev/null || true) | wc -l)
  ndone=$(ls "$RD"/*_seed*.json 2>/dev/null | wc -l)
  if pgrep -f "bash run_all[.]sh" >/dev/null 2>&1; then state="running"; else state="launcher not running"; fi
  echo "[screen heartbeat $(date +%H:%M:%S)] $state: ${n} jobs active, ${ndone}/${NJOBS} done"
  if [ "$state" != "running" ] && grep -q "all jobs finished" "$LOG" 2>/dev/null; then
    echo "[watch] run finished; summary is in $RD/summary.md"; break
  fi
done
