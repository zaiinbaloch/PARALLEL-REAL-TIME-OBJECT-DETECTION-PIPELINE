# PDC project: real-time object detection pipeline

V0 serial baseline, V1 Pthreads pipeline (capture -> preprocess -> inference x N -> ordered sink),
V2 OpenMP data parallelism inside the stages, and a hybrid (pipeline workers x OpenMP threads).
Input: synthetic frames (default) or a real video with a YOLOv8n ONNX detector (OpenCV build).
Frames are synthetic for now; swap the bodies in `src/stages.c` for real video / models later.

## Build (MSYS2 UCRT64 shell)
    mingw32-make                 # synthetic frames only
    mingw32-make USE_OPENCV=1    # + real video / YOLOv8n (needs opencv + pkgconf packages)
## Build (Linux / Colab)
    make                         # or: make USE_OPENCV=1  (needs OpenCV >= 4.7: 4.6 cannot load YOLOv8)

Switching between the two flavours rebuilds automatically.
`make clean` removes build files only; `make clean-results` also deletes CSVs and plots.

## Run
    ./pdc --mode serial   --frames 200 --work 20
    ./pdc --mode pthreads --frames 200 --work 20 --workers 4 --qcap 8
    ./pdc --mode openmp   --frames 200 --work 20 --omp 4                 # V2
    ./pdc --mode pthreads --frames 200 --work 20 --workers 2 --omp 4     # hybrid
    ./pdc --mode pthreads --input vtest.avi --model yolov8n.onnx --frames 300 --workers 4
    ./pdc --mode serial   --input vtest.avi --model yolov8n.onnx --frames 795 --out annotated.avi
    ./bench.sh 200 20 4          # scaling: serial + 1/2/4/8 workers -> results.csv
    ./bench_qcap.sh 5 1000 20 4  # queue size: qcap 1..32, 4 workers -> results_qcap.csv
    ./bench_omp.sh 4 1000 20     # V2: OpenMP 1/2/4/8 threads + hybrid W x T -> results_omp.csv
    ./bench_video.sh 4 300       # real video: serial/pthreads/openmp/hybrid -> results_video.csv
    python analyze.py --hw "Intel i5-8265U, 4C/8T, Windows"
                                 # -> plots/*.png, summary_*.csv, results_table.md

Shortcuts: `mingw32-make bench`, `bench-qcap`, `bench-omp`, `bench-video`, `plots`
(on Linux/Colab: `make ...`, and `make plots PY=python3`).

Run 1 of every config is a warm-up; analyze.py drops it and reports the median of
the remaining runs (error bars = min..max). It also checks that every run with the
same --frames/--work produced the same checksum.

analyze.py needs Python + matplotlib. In the MSYS2 UCRT64 shell:

    pacman -S --needed mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-python-matplotlib

`checksum` must be identical for every mode and thread count at the same --frames/--work.
The score is summed per row, then row sums in row order (not an OpenMP reduction), so the
float result does not depend on the thread count. Since V2 the checksum differs from the
V1-era value (e.g. 1000 frames, work=20: 0c3440617177f5fb).

Build without OpenMP: `make OMPFLAGS=` (pragmas are ignored, --omp runs serially).
ThreadSanitizer reports false positives inside libgomp; use it on `OMPFLAGS=` builds.

## Real-video mode
Stages: capture = OpenCV video decode (rewinds at end of file) -> preprocess = our C letterbox
(bilinear resize, BGR->RGB, /255, CHW) -> inference = OpenCV DNN forward pass -> postprocess =
our C YOLOv8 decode + per-class NMS (conf 0.25, IoU 0.45) -> sink = draw boxes, optional
`--out` video. Each inference worker loads its own network (a cv::dnn::Net is not thread-safe);
loading happens before the timer starts. `--omp T` also sets OpenCV's own thread count for the
forward pass (cv::setNumThreads). The checksum is over the detections (class, box, score).
Do not use `--out` when benchmarking: video writing makes the sink the bottleneck.

Model: YOLOv8n exported at 320x320 (on Colab):

    pip install ultralytics
    yolo export model=yolov8n.pt format=onnx imgsz=320 opset=12 simplify=True

Video: `vtest.avi` from OpenCV's samples (768x576, 795 frames). Use the same file for all benchmarks.

`tools/verify_vs_ultralytics.py` checks our preprocess + NMS against Ultralytics (usage at the top
of the file). Result on 40 frames of vtest.avi: 277/277 detections identical (IoU 1.0, same
scores); letterbox within 0.0031 of OpenCV's resize (< 1/255); identical for 1 and 4 threads.

## V3: CUDA (Google Colab, Tesla T4)
Open `cuda/V3_colab.ipynb` in Colab (File -> Upload notebook), choose a T4 GPU runtime and run
the cells in order. It uploads `pdc-project.zip` + `pdc-assets.zip`, builds and runs:

- `cuda/v3_cuda.cu` (`v3_bench`): CUDA letterbox preprocess and YOLOv8 decode + NMS with the
  same inputs/outputs as `src/real.c`, which is linked in as the reference. Reports H2D copy,
  kernel and D2H copy time separately, batch sizes 1-32, pinned vs pageable host memory, and
  checks GPU == CPU (built with `-fmad=false` so the float operations are identical).
  Memory spaces: constant (letterbox geometry, thresholds), shared (NMS 64-box tiles),
  global (frames, tensors, candidates, bitmask). Candidate sort: CUB radix sort on 64-bit
  keys (score, anchor index), so the order matches the CPU qsort exactly.
- `cuda/make_v3_data.py`: makes `v3_data.bin` (raw frames + network outputs).
- `cuda/infer_bench.py` (optional): YOLOv8n inference CPU vs GPU, batch sizes 1-32.

Copy `results_cuda.csv` and `results_infer.csv` back into this folder; `analyze.py` adds
the CUDA plots and tables (captions use the GPU name recorded in the CSV).

## V4: MPI (Colab / Kaggle / WSL2, OpenMPI)
`src/mpi_main.c` -> `pdc_mpi` (`make mpi`, needs `mpicc`; not built on MSYS2). Synthetic frames,
same work as V0-V2, output checksum identical to serial. Rank 0 parses the arguments, `MPI_Bcast`s
the config and a 13 MB "weights" buffer (timed, verified on every rank), then per round generates
P x chunk frames, `MPI_Scatterv`s them, every rank runs preprocess + inference + draw on its
frames, and `MPI_Gatherv` returns them in order to rank 0 for the checksum. `MPI_Reduce` collects
compute and communication/wait time per rank (sum and max). `--omp T` adds OpenMP threads per rank.

    mpirun -np 4 ./pdc_mpi --frames 1000 --work 20 --chunk 4 [--omp T] [--weights-mb 13]
    MPI_FLAGS="--allow-run-as-root --oversubscribe" ./bench_mpi.sh 4 1000 20 4   -> results_mpi.csv

Notebook: `mpi/V4_mpi.ipynb` (Colab, or Kaggle for 4 CPUs).
