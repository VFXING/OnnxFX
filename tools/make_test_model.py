"""Generate effects/probe/invert.onnx: output = 1 - input, float NCHW [1, 3, H, W] with dynamic H/W.

Deterministic, tiny, and visually obvious in a host (colours invert).
IR 8 / opset 13 so any ONNX Runtime from 1.10 up can load it.
"""
import pathlib

import onnx
from onnx import TensorProto, helper

out_path = pathlib.Path(__file__).resolve().parent.parent / "effects" / "probe" / "invert.onnx"
out_path.parent.mkdir(exist_ok=True)

inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "H", "W"])
out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "H", "W"])
one = helper.make_tensor("one", TensorProto.FLOAT, [], [1.0])
node = helper.make_node("Sub", ["one", "input"], ["output"])
graph = helper.make_graph([node], "invert", [inp], [out], initializer=[one])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="onnxfx")
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, out_path)
print(f"wrote {out_path}")
