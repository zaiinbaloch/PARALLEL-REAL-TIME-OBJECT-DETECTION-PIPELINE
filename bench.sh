#!/bin/bash
# Usage: ./bench.sh [frames] [work] [runs]
#   defaults: 200 frames, work=20, 4 runs
# Runs serial + pthreads (1,2,4,8 inference workers).
# Run 1 of each config is a warm-up: analyze.py drops it and takes the median of the rest.
FRAMES=${1:-200}; WORK=${2:-20}; RUNS=${3:-4}
EXE=./pdc; [ -f ./pdc.exe ] && EXE=./pdc.exe
OUT=results.csv
echo "run,mode,workers,qcap,omp,frames,work,total_s,fps,latency_ms,cap_ms,pre_ms,inf_ms,post_ms,sink_ms,checksum,input" > "$OUT"
for run in $(seq 1 "$RUNS"); do
  echo "run $run/$RUNS"
  $EXE --mode serial --frames "$FRAMES" --work "$WORK" | grep '^RESULT,' | sed "s/^RESULT,/$run,/" >> "$OUT"
  for w in 1 2 4 8; do
    $EXE --mode pthreads --frames "$FRAMES" --work "$WORK" --workers "$w" --qcap 8 \
      | grep '^RESULT,' | sed "s/^RESULT,/$run,/" >> "$OUT"
  done
done
echo "wrote $OUT"
