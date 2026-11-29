#!/usr/bin/env bash
# Start the full E5b run so it survives a disconnect (nohup), then show it on the screen with a heartbeat (watch.sh).
#   PY=/opt/conda/bin/python PAR=12 GPU=0 bash start.sh
# Ctrl+c or a dropped connection stops only the watcher; reconnect and run  bash watch.sh  to watch again.
# Running start.sh again after an interruption resumes: finished jobs are skipped; the log is appended.
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python}"
if pgrep -f "bash run_all[.]sh" >/dev/null 2>&1; then
  echo "[start] a run is already active; attaching the watcher"
else
  nohup env PY="$PY" PAR="${PAR:-12}" GPU="${GPU:-}" HEARTBEAT="${HEARTBEAT:-30}" bash run_all.sh >> run_all.log 2>&1 &
  echo "[start] launched run_all.sh in the background (pid $!), log: run_all.log"
fi
exec bash watch.sh
