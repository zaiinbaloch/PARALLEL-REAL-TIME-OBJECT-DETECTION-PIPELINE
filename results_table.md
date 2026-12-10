## Scaling with inference workers

Median of runs 2-4, bars = min-max. 1000 frames, work=20, qcap=8. Intel i5-8265U, 4C/8T, Windows.

| Config | FPS | Speedup | Efficiency | Karp-Flatt e | Latency ms | Inference ms/frame | Pipeline bound FPS (bottleneck) |
|---|---:|---:|---:|---:|---:|---:|---|
| Serial | 218.9 | 1.00x | - | - | 4.5 | 3.86 | 219 (whole frame) |
| Pthreads 1 worker | 245.2 | 1.12x | 112% | - | 77.1 | 4.07 | 246 (inference) |
| Pthreads 2 workers | 379.9 | 1.74x | 87% | 15.2% | 52.5 | 5.25 | 381 (inference) |
| Pthreads 4 workers | 490.6 | 2.24x | 56% | 26.2% | 45.3 | 8.12 | 493 (inference) |
| Pthreads 8 workers | 554.5 | 2.53x | 32% | 30.8% | 25.7 | 11.88 | 596 (capture) |

## Queue capacity

4 inference workers, 1000 frames, work=20. Median of runs 2-5, bars = min-max. Intel i5-8265U, 4C/8T, Windows.

| qcap | FPS (min-max) | Latency ms (min-max) | Frames in flight (Little's law) |
|---:|---:|---:|---:|
| 1 | 452.8 (407-469) | 18.5 (18.0-20.1) | 8.4 |
| 2 | 449.8 (433-463) | 23.1 (22.5-23.8) | 10.4 |
| 4 | 457.1 (419-465) | 31.4 (31.2-34.0) | 14.3 |
| 8 | 451.1 (395-476) | 49.2 (46.7-55.0) | 22.2 |
| 16 | 444.2 (424-470) | 82.0 (77.3-84.5) | 36.4 |
| 32 | 458.6 (454-486) | 145.6 (138.9-146.9) | 66.8 |

## V2: OpenMP data parallelism (serial frame loop, T threads inside each stage)

Median of runs 2-4, bars = min-max. 1000 frames, work=20. Intel i5-8265U, 4C/8T, Windows.

| OpenMP threads | FPS | Speedup | Efficiency | Karp-Flatt e | Latency ms | Inference ms/frame |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 225.2 | 1.00x | 100% | - | 4.41 | 3.82 |
| 2 | 301.7 | 1.34x | 67% | 49.3% | 3.31 | 2.76 |
| 4 | 360.2 | 1.60x | 40% | 50.0% | 2.77 | 2.21 |
| 8 | 280.2 | 1.24x | 16% | 77.6% | 3.54 | 2.82 |

## V2: hybrid Pthreads pipeline x OpenMP

| Workers x OpenMP threads | Compute threads | FPS (min-max) | Speedup | Latency ms | Inference ms/frame |
|---|---:|---:|---:|---:|---:|
| 4 x 1 | 4 | 474.9 (359-520) | 2.11x | 46.5 | 8.39 |
| 2 x 2 | 4 | 450.9 (431-481) | 2.00x | 44.2 | 4.42 |
| 1 x 4 | 4 | 431.9 (345-442) | 1.92x | 43.9 | 2.31 |
| 8 x 1 | 8 | 623.1 (526-627) | 2.77x | 29.2 | 11.97 |
| 4 x 2 | 8 | 563.6 (521-585) | 2.50x | 35.6 | 6.93 |
| 2 x 4 | 8 | 530.8 (424-535) | 2.36x | 37.6 | 3.75 |
| 1 x 8 | 8 | 339.5 (285-379) | 1.51x | 55.8 | 2.93 |
| 8 x 8 | 64 | 481.6 (458-486) | 2.14x | 26.6 | 5.20 |

## Real video: scaling with inference workers

Median of runs 2-4, bars = min-max. 300 frames of vtest.avi (YOLOv8n), qcap=8. Intel i5-8265U, 4C/8T, Windows.

| Config | FPS | Speedup | Efficiency | Karp-Flatt e | Latency ms | Inference ms/frame | Pipeline bound FPS (bottleneck) |
|---|---:|---:|---:|---:|---:|---:|---|
| Serial | 24.6 | 1.00x | - | - | 40.4 | 36.03 | 25 (whole frame) |
| Pthreads 1 worker | 23.5 | 0.96x | 96% | - | 785.3 | 42.12 | 24 (inference) |
| Pthreads 2 workers | 36.0 | 1.46x | 73% | 36.6% | 538.8 | 54.88 | 36 (inference) |
| Pthreads 4 workers | 48.7 | 1.98x | 49% | 34.0% | 438.0 | 81.00 | 49 (inference) |
| Pthreads 8 workers | 57.8 | 2.35x | 29% | 34.3% | 354.0 | 126.12 | 59 (inference) |

## Real video: OpenMP data parallelism (serial frame loop, T threads inside each stage)

Median of runs 2-4, bars = min-max. 300 frames of vtest.avi (YOLOv8n). Intel i5-8265U, 4C/8T, Windows.

| OpenMP threads | FPS | Speedup | Efficiency | Karp-Flatt e | Latency ms | Inference ms/frame |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 24.6 | 1.00x | 100% | - | 40.41 | 36.03 |
| 2 | 33.5 | 1.36x | 68% | 47.1% | 29.52 | 25.41 |
| 4 | 38.4 | 1.56x | 39% | 52.1% | 25.66 | 21.40 |
| 8 | 38.5 | 1.57x | 20% | 58.7% | 25.54 | 21.33 |

## Real video: hybrid Pthreads pipeline x OpenMP

| Workers x OpenMP threads | Compute threads | FPS (min-max) | Speedup | Latency ms | Inference ms/frame |
|---|---:|---:|---:|---:|---:|
| 1 x 1 | 1 | 23.5 (23-25) | 0.96x | 785.3 | 42.12 |
| 2 x 1 | 2 | 36.0 (35-40) | 1.46x | 538.8 | 54.88 |
| 4 x 1 | 4 | 48.7 (46-52) | 1.98x | 438.0 | 81.00 |
| 2 x 2 | 4 | 41.8 (42-44) | 1.70x | 464.9 | 47.25 |
| 8 x 1 | 8 | 57.8 (57-61) | 2.35x | 354.0 | 126.12 |
| 4 x 2 | 8 | 49.3 (46-50) | 2.00x | 433.8 | 80.31 |
| 2 x 4 | 8 | 40.1 (39-47) | 1.63x | 486.9 | 49.38 |

## V3 CUDA: preprocess (letterbox)

Per-frame times, CUDA events (GPU) and wall clock (CPU). Tesla T4 + Colab CPU.

| Config | H2D ms | kernel ms | D2H ms | host ms | total ms/frame | batch latency ms | vs CPU 1 thread | check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CPU 1t | 0.0000 | 0.0000 | 0.0000 | 2.6341 | 2.6341 | 2.634 | 1.0x | reference |
| CPU 2t | 0.0000 | 0.0000 | 0.0000 | 3.4701 | 3.4701 | 3.470 | 0.8x | reference |
| GPU B=1 | 0.1410 | 0.0211 | 0.1085 | 0.0000 | 0.2705 | 0.270 | 9.7x | bit-identical |
| GPU B=2 | 0.1236 | 0.0151 | 0.1023 | 0.0000 | 0.2410 | 0.482 | 10.9x | bit-identical |
| GPU B=4 | 0.1152 | 0.0118 | 0.0972 | 0.0000 | 0.2241 | 0.897 | 11.8x | bit-identical |
| GPU B=8 | 0.1120 | 0.0126 | 0.0958 | 0.0000 | 0.2205 | 1.696 | 11.9x | bit-identical |
| GPU B=16 | 0.1098 | 0.0115 | 0.0946 | 0.0000 | 0.2159 | 3.085 | 12.2x | bit-identical |
| GPU B=32 | 0.1090 | 0.0115 | 0.0943 | 0.0000 | 0.2148 | 5.371 | 12.3x | bit-identical |
| GPU B=1 pageable | 0.3724 | 0.0210 | 0.3799 | 0.0000 | 0.7732 | 0.773 | 3.4x | bit-identical |
| GPU B=8 pageable | 0.2958 | 0.0114 | 0.3119 | 0.0000 | 0.6191 | 4.762 | 4.3x | bit-identical |

## V3 CUDA: postprocess (decode + NMS)

Per-frame times, CUDA events (GPU) and wall clock (CPU). Tesla T4 + Colab CPU.

| Config | H2D ms | kernel ms | D2H ms | host ms | total ms/frame | batch latency ms | vs CPU 1 thread | check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CPU 1t | 0.0000 | 0.0000 | 0.0000 | 0.4203 | 0.4203 | 0.420 | 1.0x | reference |
| CPU 2t | 0.0000 | 0.0000 | 0.0000 | 1.6192 | 1.6192 | 1.619 | 0.3x | reference |
| GPU B=1 | 0.0726 | 0.1307 | 0.0424 | 0.0007 | 0.2464 | 0.246 | 1.7x | 100/100 identical |

## V3: YOLOv8n inference, CPU vs GPU and batch size

YOLOv8n 320x320, ONNX Runtime, median of timed runs (includes host-device copies). Tesla T4 + Colab CPU.

| Device | Batch | ms per batch (latency) | ms per frame | FPS |
|---|---:|---:|---:|---:|
| GPU | 1 | 3.73 | 3.73 | 268.2 |
| GPU | 2 | 7.51 | 3.76 | 266.2 |
| GPU | 4 | 10.74 | 2.69 | 372.4 |
| GPU | 8 | 12.18 | 1.52 | 656.7 |
| GPU | 16 | 20.14 | 1.26 | 794.3 |
| GPU | 32 | 41.03 | 1.28 | 779.9 |
| CPU | 1 | 22.78 | 22.78 | 43.9 |
| CPU | 8 | 186.75 | 23.34 | 42.8 |
