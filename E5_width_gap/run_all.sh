#!/usr/bin/env bash
# E5 (sano_project): all jobs of config.json, PAR at a time on the GPU, then the summary.
#   PY=/path/to/python PAR=8 bash run_all.sh
# 195 jobs = 3 eps x 5 seeds x (pca_net, deeponet at r = 4, 8, 16, 32, 64; sano_r1; fno_coord; fno_nocoord).
# Results are written per job to results/*.json; finished jobs are skipped on restart, so after a
# disconnect just run the same command again.
# Optional: GPU=0 pins all jobs to one device (sets CUDA_VISIBLE_DEVICES); HEARTBEAT=30 heartbeat period (default 30 s).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python}"
PAR="${PAR:-8}"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
if [ -n "${SANO_SMOKE:-}" ]; then RD=results_smoke; else RD=results; fi   # smoke.sh exercises this launcher on tiny data
mkdir -p "$RD/logs"

echo "[$(date +%H:%M:%S)] E5 start: PY=$PY PAR=$PAR"
"$PY" -c "import torch;print('[env] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "[data] building cache"; "$PY" -u e5_run.py --data-only || exit 1

mapfile -t JOBS < <("$PY" e5_run.py --list-jobs)
NJOBS=${#JOBS[@]}
echo "[jobs] $NJOBS jobs, $(ls $RD/*_seed*.json 2>/dev/null | wc -l) already finished"

heartbeat() {
  while true; do
    sleep "${HEARTBEAT:-30}"
    n=$( (pgrep -f "e5_run[.]py --model" 2>/dev/null || true) | wc -l)
    ndone=$(ls $RD/*_seed*.json 2>/dev/null | wc -l)
    newest=$( (ls -t $RD/*_seed*.json 2>/dev/null || true) | head -1)
    lastlog=$( (ls -t $RD/logs/*.log 2>/dev/null || true) | head -1)
    echo "[heartbeat $(date +%H:%M:%S)] ${n} python jobs running, ${ndone}/${NJOBS} done; newest result: ${newest:-none}; last log line: $( [ -n "$lastlog" ] && tail -n 1 "$lastlog" | cut -c1-110 )"
  done
}
heartbeat &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT

printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -I{} bash -c '
  RD=$1; set -- $2
  name=$1; m=$2; r=$3; eps=$4; s=$5
  if [ -f "$RD/$name.json" ]; then echo "[skip ] $name"; exit 0; fi
  echo "[start] $name"
  if "$0" -u e5_run.py --model "$m" --r "$r" --eps "$eps" --seed "$s" > "$RD/logs/$name.log" 2>&1; then
    echo "[done ] $name"
  else
    echo "[FAIL ] $name (see $RD/logs/$name.log)"
  fi
' "$PY" "$RD" {}

echo "[$(date +%H:%M:%S)] all jobs finished; FAIL count: $(grep -l Traceback $RD/logs/*.log 2>/dev/null | wc -l)"
"$PY" summarize.py
