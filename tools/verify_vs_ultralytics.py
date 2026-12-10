"""Usage (Linux/Colab, from the project folder):
    gcc -O2 -fopenmp -shared -fPIC -Isrc -o libreal.so tools/real_shim.c src/real.c -lm
    pip install ultralytics onnxruntime
    python tools/verify_vs_ultralytics.py vtest.avi yolov8n.onnx 40

Verify the project's C preprocess + YOLO decode/NMS (real.c) against Ultralytics.
Uses pip OpenCV for decode + forward pass, our C code for pre/post-processing."""
import ctypes, sys
import numpy as np, cv2
from ultralytics import YOLO

VIDEO, MODEL, S, N = sys.argv[1], sys.argv[2], 320, int(sys.argv[3]) if len(sys.argv) > 3 else 20
lib = ctypes.CDLL(sys.argv[4] if len(sys.argv) > 4 else "./libreal.so")
fp = ctypes.POINTER(ctypes.c_float)
lib.t_post.restype = ctypes.c_int
lib.t_checksum.restype = ctypes.c_ulonglong

net = cv2.dnn.readNetFromONNX(MODEL)
cap = cv2.VideoCapture(VIDEO)
w, h = int(cap.get(3)), int(cap.get(4))
net.setInput(np.zeros((1, 3, S, S), np.float32)); o = net.forward()
rows, cols = o.shape[1], o.shape[2]
lib.t_config(w, h, S, rows, cols, ctypes.c_float(0.25), ctypes.c_float(0.45))
ref = YOLO(MODEL, task="detect")

def letterbox_ref(img):            # Ultralytics LetterBox(auto=False) + cv2 bilinear
    r = min(S / h, S / w); nw, nh = round(w * r), round(h * r)
    dw, dh = (S - nw) / 2, (S - nh) / 2
    im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = round(dh - 0.1), round(dw - 0.1)
    im = cv2.copyMakeBorder(im, top, S - nh - top, left, S - nw - left, cv2.BORDER_CONSTANT, value=(114,) * 3)
    return im[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix * iy / u if u > 0 else 0

blob_err, matched, ours_total, ref_total, worst_iou, worst_score, thread_ok = 0, 0, 0, 0, 1.0, 0.0, True
for i in range(N):
    ok, img = cap.read(); assert ok
    img = np.ascontiguousarray(img)
    blob = np.zeros((3, S, S), np.float32); blob4 = np.zeros_like(blob)
    lib.t_pre(img.ctypes.data_as(ctypes.c_void_p), blob.ctypes.data_as(fp), 1)
    lib.t_pre(img.ctypes.data_as(ctypes.c_void_p), blob4.ctypes.data_as(fp), 4)
    thread_ok &= np.array_equal(blob, blob4)
    blob_err = max(blob_err, float(np.abs(blob - letterbox_ref(img)).max()))

    # forward on the reference blob so that post-processing is compared on equal input
    net.setInput(letterbox_ref(img)[None]); out = np.ascontiguousarray(net.forward()[0], np.float32)
    d = np.zeros((100, 6), np.float32); d4 = np.zeros_like(d)
    n = lib.t_post(out.ctypes.data_as(fp), d.ctypes.data_as(fp), 1); c1 = lib.t_checksum()
    n4 = lib.t_post(out.ctypes.data_as(fp), d4.ctypes.data_as(fp), 4); c4 = lib.t_checksum()
    thread_ok &= (n == n4 and c1 == c4)
    ours = d[:n]

    r = ref.predict(img, imgsz=S, conf=0.25, iou=0.45, verbose=False)[0].boxes
    rb = np.c_[r.xyxy.numpy(), r.conf.numpy(), r.cls.numpy()]
    ours_total += n; ref_total += len(rb)
    for b in rb:
        same = [o_ for o_ in ours if int(o_[5]) == int(b[5])]
        if same:
            best = max(same, key=lambda o_: iou(o_, b))
            if iou(best, b) > 0.5:
                matched += 1; worst_iou = min(worst_iou, iou(best, b))
                worst_score = max(worst_score, abs(best[4] - b[4]))

print(f"frames checked             : {N}  ({w}x{h}, model output {rows}x{cols})")
print(f"preprocess max |ours - ref|: {blob_err:.4f}  (1/255 = {1/255:.4f})")
print(f"detections ours / reference: {ours_total} / {ref_total}, matched {matched}")
print(f"worst IoU of a matched pair: {worst_iou:.4f}, worst score diff {worst_score:.4f}")
print(f"identical for 1 vs 4 OpenMP threads (pre + post): {thread_ok}")
