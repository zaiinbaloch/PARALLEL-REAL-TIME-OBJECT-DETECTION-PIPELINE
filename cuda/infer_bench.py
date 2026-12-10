"""CPU vs GPU inference and the batching trade-off for YOLOv8n (ONNX Runtime), on Colab.

    pip install ultralytics onnxruntime-gpu
    python cuda/infer_bench.py                  -> results_infer.csv

Exports YOLOv8n at 320x320 with a fixed batch size B (1, 2, 4, 8, 16, 32), then times
the forward pass on the GPU (CUDA execution provider) and, for B = 1 and 8, on the CPU.
  per-frame time  = batch time / B          (throughput side)
  batch latency   = time for one batch      (a frame waits for the whole batch)
Input data is random: the forward-pass cost does not depend on the pixel values.
"""
import csv, os, subprocess, sys, time
import numpy as np
import onnxruntime as ort

BATCHES = [1, 2, 4, 8, 16, 32]
CPU_BATCHES = [1, 8]
ITERS, WARMUP, S = 30, 5, 320


def export(b):
    # work in a subfolder: Ultralytics names its export "yolov8n.onnx", which would
    # otherwise overwrite the project's own model file
    os.makedirs("infer_models", exist_ok=True)
    path = os.path.join("infer_models", f"yolov8n_b{b}.onnx")
    if not os.path.exists(path):
        from ultralytics import YOLO
        out = YOLO(os.path.join("infer_models", "yolov8n.pt")).export(
            format="onnx", imgsz=S, batch=b, opset=12, simplify=True)
        os.replace(out, path)
    return path


def bench(path, b, provider):
    so = ort.SessionOptions()
    sess = ort.InferenceSession(path, so, providers=[provider])
    if sess.get_providers()[0] != provider:
        return None
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(0).random((b, 3, S, S), dtype=np.float32)
    for _ in range(WARMUP):
        sess.run(None, {name: x})
    times = []
    for _ in range(ITERS if provider.startswith("CUDA") else max(5, ITERS // 5)):
        t0 = time.perf_counter(); sess.run(None, {name: x}); times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1e3     # ms per batch (includes host<->device copies)


print("ONNX Runtime", ort.__version__, "providers:", ort.get_available_providers())
if "CUDAExecutionProvider" not in ort.get_available_providers():
    print("WARNING: no CUDA provider - did you pip install onnxruntime-gpu on a GPU runtime?")
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() or "no GPU"
except FileNotFoundError:
    gpu = "no GPU"
rows = []
for b in BATCHES:
    p = export(b)
    for prov in ["CUDAExecutionProvider", "CPUExecutionProvider"]:
        if prov.startswith("CPU") and b not in CPU_BATCHES:
            continue
        ms = bench(p, b, prov)
        if ms is None:
            continue
        dev = "gpu" if prov.startswith("CUDA") else "cpu"
        rows.append({"device": dev, "batch": b, "batch_ms": ms, "ms_per_frame": ms / b, "fps": 1000 * b / ms})
        print(f"{dev} batch {b:2d}: {ms:8.2f} ms/batch  {ms / b:7.2f} ms/frame  {1000 * b / ms:7.1f} FPS")

with open("results_infer.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["device", "batch", "batch_ms", "ms_per_frame", "fps", "hw"])
    w.writeheader()
    for r in rows:
        w.writerow({**r, "hw": gpu})
print("wrote results_infer.csv")
