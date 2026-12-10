#!/bin/bash
# Real video + YOLOv8n: same experiments as V0-V2, on real frames.
# Usage: ./bench_video.sh [runs] [frames] [video] [model]
#   defaults: 4 runs, 300 frames, vtest.avi, yolov8n.onnx    (needs: make USE_OPENCV=1)
#   serial | pthreads 1,2,4,8 workers | openmp 2,4,8 threads | hybrid 2x2, 2x4, 4x2
# Run 1 is a warm-up (analyze.py drops it). Configs are interleaved inside each run.
# No --out here: writing the annotated video would make the sink the bottleneck.
RUNS=${1:-4}; FRAMES=${2:-300}; VIDEO=${3:-vtest.avi}; MODEL=${4:-yolov8n.onnx}
EXE=./pdc; [ -f ./pdc.exe ] && EXE=./pdc.exe
OUT=results_video.csv
row() { "$EXE" "$@" --input "$VIDEO" --model "$MODEL" --frames "$FRAMES" \
          | grep '^RESULT,' | sed "s/^RESULT,/$run,/" >> "$OUT"; }

echo "run,mode,workers,qcap,omp,frames,work,total_s,fps,latency_ms,cap_ms,pre_ms,inf_ms,post_ms,sink_ms,checksum,input" > "$OUT"
for run in $(seq 1 "$RUNS"); do
  echo "run $run/$RUNS"
  row --mode serial
  for w in 1 2 4 8; do row --mode pthreads --workers "$w" --qcap 8; done
  for t in 2 4 8;   do row --mode openmp --omp "$t"; done
  for wt in 2x2 2x4 4x2; do row --mode pthreads --workers "${wt%x*}" --omp "${wt#*x}" --qcap 8; done
done
echo "wrote $OUT"
