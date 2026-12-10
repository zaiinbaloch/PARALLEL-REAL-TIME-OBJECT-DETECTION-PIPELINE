#!/bin/bash
# V4 MPI experiments (Linux / Colab / Kaggle / WSL2). Build first: make mpi
# Usage: ./bench_mpi.sh [runs] [frames] [work] [maxprocs]     defaults: 4 1000 20 4
# Environment: MPI_FLAGS  extra mpirun options. On Colab/Kaggle (root, few cores):
#   export MPI_FLAGS="--allow-run-as-root --oversubscribe"
#   A) scaling      : P = 1, 2, 4, ... up to maxprocs              (work, chunk 4)
#   B) granularity  : work 5 and 80, at P = 1 and P = maxprocs   (compute vs communication)
#   C) chunk size   : chunk 1 and 16 at P = maxprocs             (message size / rounds)
#   D) hybrid       : MPI ranks x OpenMP threads = maxprocs      (e.g. 2x2, 1x4)
# Run 1 is a warm-up (analyze.py drops it).
RUNS=${1:-4}; FRAMES=${2:-1000}; WORK=${3:-20}; MAXP=${4:-4}
MPIRUN=${MPIRUN:-mpirun}
OUT=results_mpi.csv
echo "run,procs,omp,chunk,frames,work,total_s,fps,latency_ms,cap_s,sink_s,comp_s_avg,comp_s_max,comm_s_avg,comm_s_max,bcast_ms,bcast_mb,checksum,weights,cpus" > "$OUT"
row() { p=$1; shift
  $MPIRUN $MPI_FLAGS -np "$p" ./pdc_mpi --frames "$FRAMES" "$@" \
    | grep '^RESULT_MPI,' | sed "s/^RESULT_MPI,/$run,/" >> "$OUT"; }

PLIST=""; p=1
while [ $p -le "$MAXP" ]; do PLIST="$PLIST $p"; p=$((p * 2)); done
case " $PLIST " in *" $MAXP "*) ;; *) PLIST="$PLIST $MAXP";; esac

for run in $(seq 1 "$RUNS"); do
  echo "run $run/$RUNS"
  for p in $PLIST; do row "$p" --work "$WORK" --chunk 4; done
  for w in 5 80; do row 1 --work "$w" --chunk 4; row "$MAXP" --work "$w" --chunk 4; done
  for c in 1 16; do row "$MAXP" --work "$WORK" --chunk "$c"; done
  if [ "$MAXP" -ge 4 ]; then
    row $((MAXP / 2)) --work "$WORK" --chunk 4 --omp 2
    row 1 --work "$WORK" --chunk 4 --omp "$MAXP"
  fi
done
echo "wrote $OUT"
