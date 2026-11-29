#!/usr/bin/env bash
# E5b (sano_project): all jobs of config.json, PAR at a time on the GPU, then the summary.
#   Normally started by start.sh (nohup + on-screen heartbeat). Direct use:  PY=/path/to/python PAR=12 bash run_all.sh
# 375 jobs = 3 eps x 5 seeds x 5 restarts x 5 arms (pca_net r=16, r=32; deeponet r=16; sano_r1; fno_coord).
# Results are written per job to results/*.json; finished jobs are skipped on restart.
# Optional: GPU=0 pins all jobs to one device; HEARTBEAT=30 heartbeat period (default 30 s); SANO_THREADS=4 BLAS cap.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python}"
PAR="${PAR:-12}"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS="${SANO_THREADS:-4}" OPENBLAS_NUM_THREADS="${SANO_THREADS:-4}" MKL_NUM_THREADS="${SANO_THREADS:-4}"
if [ -n "${SANO_SMOKE:-}" ]; then RD=results_smoke; else RD=results; fi
mkdir -p "$RD/logs"

echo "[$(date +%H:%M:%S)] E5b start: PY=$PY PAR=$PAR"
"$PY" -c "import torch;print('[env] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "[data] building cache"; "$PY" -u e5b_run.py --data-only || exit 1

mapfile -t JOBS < <("$PY" e5b_run.py --list-jobs)
NJOBS=${#JOBS[@]}
echo "$NJOBS" > "$RD/.njobs"
echo "[jobs] $NJOBS jobs, $(ls $RD/*_k*.json 2>/dev/null | wc -l) already finished"

heartbeat() {
  while true; do
    sleep "${HEARTBEAT:-30}"
    n=$( (pgrep -f "python.*e5b_run[.]py --model" 2>/dev/null || true) | wc -l)
    ndone=$(ls $RD/*_k*.json 2>/dev/null | wc -l)
    newest=$( (ls -t $RD/*_k*.json 2>/dev/null || true) | head -1)
    lastlog=$( (ls -t $RD/logs/*.log 2>/dev/null || true) | head -1)
    echo "[heartbeat $(date +%H:%M:%S)] ${n} jobs running, ${ndone}/${NJOBS} done; newest result: ${newest:-none}; last log line: $( [ -n "$lastlog" ] && tail -n 1 "$lastlog" | cut -c1-110 )"
  done
}
heartbeat &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT

printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -I{} bash -c '
  RD=$1; set -- $2
  name=$1; m=$2; r=$3; eps=$4; s=$5; k=$6
  if [ -f "$RD/$name.json" ]; then echo "[skip ] $name"; exit 0; fi
  echo "[start] $name"
  if "$0" -u e5b_run.py --model "$m" --r "$r" --eps "$eps" --seed "$s" --restart "$k" > "$RD/logs/$name.log" 2>&1; then
    echo "[done ] $name"
  else
    echo "[FAIL ] $name (see $RD/logs/$name.log)"
  fi
' "$PY" "$RD" {}

echo "[$(date +%H:%M:%S)] all jobs finished; FAIL count: $(grep -l Traceback $RD/logs/*.log 2>/dev/null | wc -l)"
echo "[summary] running summarize.py"
"$PY" -u summarize.py
echo "[$(date +%H:%M:%S)] E5b complete"
