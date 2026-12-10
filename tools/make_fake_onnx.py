# Stand-in model with YOLOv8's output layout (1 x 84 x anchors) that OpenCV 4.6 can load.
import numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper
rng = np.random.default_rng(0)
W = rng.normal(0, 0.5, (84, 3, 8, 8)).astype(np.float32)
B = np.full(84, -4.0, np.float32); B[:4] = 0.0
nodes = [helper.make_node("Conv", ["images", "W", "B"], ["c"], kernel_shape=[8, 8], strides=[8, 8]),
         helper.make_node("Sigmoid", ["c"], ["s"]),
         helper.make_node("Reshape", ["s", "shape"], ["output0"])]
g = helper.make_graph(nodes, "fake",
    [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])],
    [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 1600])],
    [numpy_helper.from_array(W, "W"), numpy_helper.from_array(B, "B"),
     numpy_helper.from_array(np.array([1, 84, 1600], np.int64), "shape")])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 12)]); m.ir_version = 7
onnx.save(m, "fake84.onnx"); print("saved")
