#!/bin/bash
# V2 experiments: OpenMP data parallelism and the hybrid Pthreads x OpenMP pipeline.
# Usage: ./bench_omp.sh [runs] [frames] [work]     defaults: 4 runs, 1000 frames, work=20
#   A) data parallel : serial, then --mode openmp with 2, 4, 8 threads
#   B) hybrid        : pthreads pipeline, W inference workers x T OpenMP threads each
#        budget 4 (= physical cores)   : 4x1 2x2 1x4
#        budget 8 (= logical CPUs)     : 8x1 4x2 2x4 1x8
#        oversubscribed (64 threads)   : 8x8
# Run 1 is a warm-up (analyze.py drops it). Configs are interleaved inside each run.
RUNS=${1:-4}; FRAMES=${2:-1000}; WORK=${3:-20}
EXE=./pdc; [ -f ./pdc.exe ] && EXE=./pdc.exe
OUT=results_omp.csv
HYBRID="4x1 2x2 1x4 8x1 4x2 2x4 1x8 8x8"
row() { "$EXE" "$@" --frames "$FRAMES" --work "$WORK" | grep '^RESULT,' | sed "s/^RESULT,/$run,/" >> "$OUT"; }

echo "run,mode,workers,qcap,omp,frames,work,total_s,fps,latency_ms,cap_ms,pre_ms,inf_ms,post_ms,sink_ms,checksum,input" > "$OUT"
for run in $(seq 1 "$RUNS"); do
  echo "run $run/$RUNS"
  row --mode serial
  for t in 2 4 8; do row --mode openmp --omp "$t"; done
  for wt in $HYBRID; do
    w=${wt%x*}; t=${wt#*x}
    row --mode pthreads --workers "$w" --omp "$t" --qcap 8
  done
done
echo "wrote $OUT"
