"""Make the input file for v3_bench: N raw video frames + the YOLOv8 output for each.

    python cuda/make_v3_data.py vtest.avi yolov8n.onnx 100      -> v3_data.bin

Layout: int32 header [N, W, H, S, ROWS, COLS], then N frames (H*W*3 BGR bytes),
then N network outputs (ROWS*COLS float32). The network runs here (OpenCV DNN, or ONNX
Runtime as a fallback) so that the CUDA program only has to do pre/post-processing.
"""
import sys
import numpy as np
import cv2

video, model = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
S = 320

cap = cv2.VideoCapture(video)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
r = min(S / H, S / W); nw, nh = round(W * r), round(H * r)
top, left = round((S - nh) / 2 - 0.1), round((S - nw) / 2 - 0.1)


def blob_of(img):                      # Ultralytics-style letterbox (input for the network)
    im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(im, top, S - nh - top, left, S - nw - left,
                            cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return (im[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]


try:
    net = cv2.dnn.readNetFromONNX(model)
    def forward(b):
        net.setInput(b); return net.forward()
    forward(np.zeros((1, 3, S, S), np.float32))
    engine = f"OpenCV {cv2.__version__}"
except Exception:                      # older OpenCV cannot load YOLOv8
    import onnxruntime as ort
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    def forward(b):
        return sess.run(None, {name: b})[0]
    engine = "ONNX Runtime"

frames, outs = [], []
for i in range(N):
    ok, img = cap.read()
    if not ok:                         # loop the video if N is larger than its length
        cap.release(); cap = cv2.VideoCapture(video); ok, img = cap.read()
    frames.append(np.ascontiguousarray(img))
    outs.append(np.ascontiguousarray(forward(blob_of(img))[0], dtype=np.float32))

rows, cols = outs[0].shape
with open("v3_data.bin", "wb") as fh:
    np.array([N, W, H, S, rows, cols], np.int32).tofile(fh)
    for f in frames: f.tofile(fh)
    for o in outs: o.tofile(fh)
mb = (N * (W * H * 3 + rows * cols * 4)) / 1e6
print(f"wrote v3_data.bin: {N} frames {W}x{H}, output {rows}x{cols} ({engine}), {mb:.0f} MB")
