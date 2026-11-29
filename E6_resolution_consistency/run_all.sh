#!/usr/bin/env bash
# E6 (sano_project): resolution consistency; all (model, seed) jobs, PAR at a time, then the summary.
#   PY=/path/to/python PAR=2 bash run_all.sh
# 10 jobs (2 models x 5 seeds, 150 epochs, 512 train at 33x33, then evaluation up to 1025x1025).
# Results are written per (model, seed) to results/*.json; finished pairs are skipped on restart.
# Run it inside tmux or with nohup, and connect with  ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=20.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python}"
PAR="${PAR:-2}"
unset SANO_SMOKE
mkdir -p results/logs

echo "[data] building cache (training splits, 1025x1025 continuum fields, finite-difference truth)"
"$PY" -u e6_run.py --data-only || exit 1

SEEDS=$("$PY" -c "import json;print(' '.join(map(str,json.load(open('config.json'))['training']['seeds'])))")
MODELS=$("$PY" -c "import json;print(' '.join(json.load(open('config.json'))['models']['list']))")
JOBS=()
for s in $SEEDS; do for m in $MODELS; do JOBS+=("${m}_seed${s}|$PY -u e6_run.py --model $m --seed $s"); done; done

heartbeat() {
  while true; do
    sleep "${HEARTBEAT:-60}"
    n=$( (pgrep -f 'e6_run[.]py' 2>/dev/null || true) | wc -l)
    newest=$( (ls -t results/*_seed*.json 2>/dev/null || true) | head -1)
    lastlog=$( (ls -t results/logs/*.log 2>/dev/null || true) | head -1)
    echo "[heartbeat $(date +%H:%M:%S)] ${n} python processes running; newest result: ${newest:-none}; last log line: $( [ -n "$lastlog" ] && tail -n 1 "$lastlog" | cut -c1-110 )"
  done
}
heartbeat &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT

printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -I{} bash -c '
  name="${1%%|*}"; cmd="${1#*|}"
  echo "[start] $name"; if bash -c "$cmd" > "results/logs/$name.log" 2>&1; then echo "[done ] $name"; else echo "[FAIL ] $name (see results/logs/$name.log)"; fi
' _ {}

"$PY" summarize.py
