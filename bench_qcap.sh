#!/bin/bash
# Queue-capacity experiment: pthreads pipeline, fixed worker count, varying --qcap.
# Usage: ./bench_qcap.sh [runs] [frames] [work] [workers]
#   defaults: 5 runs, 1000 frames, work=20, 4 workers
# Run 1 is a warm-up (analyze.py drops it); the median of runs 2..N is reported.
# Configs are interleaved inside each run so thermal drift hits every qcap equally.
#
# Why 1000 frames (not 200): with qcap=32 the three queues alone hold ~100 frames,
# so a 200-frame run would be mostly pipeline fill/drain, not steady state.
RUNS=${1:-5}; FRAMES=${2:-1000}; WORK=${3:-20}; WORKERS=${4:-4}
QCAPS="1 2 4 8 16 32"
EXE=./pdc; [ -f ./pdc.exe ] && EXE=./pdc.exe
OUT=results_qcap.csv
echo "run,mode,workers,qcap,omp,frames,work,total_s,fps,latency_ms,cap_ms,pre_ms,inf_ms,post_ms,sink_ms,checksum,input" > "$OUT"
for run in $(seq 1 "$RUNS"); do
  for q in $QCAPS; do
    echo "run $run/$RUNS  qcap=$q"
    $EXE --mode pthreads --frames "$FRAMES" --work "$WORK" --workers "$WORKERS" --qcap "$q" \
      | grep '^RESULT,' | sed "s/^RESULT,/$run,/" >> "$OUT"
  done
done
# serial reference at the same frame count, so analyze.py can verify checksums
for run in $(seq 1 "$RUNS"); do
  $EXE --mode serial --frames "$FRAMES" --work "$WORK" \
    | grep '^RESULT,' | sed "s/^RESULT,/$run,/" >> "$OUT"
done
echo "wrote $OUT"
