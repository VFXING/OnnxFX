"""Generate the tiny test models.

effects/probe/invert.onnx
    output = 1 - input, float NCHW [1, 3, H, W] with dynamic H/W. Visually obvious in a host.
tests/fixtures/classes/classes.onnx
    4-class "segmentation": scores = 10 * [R, G, B, 0.3], average-pooled to half size, so a pure
    red, green or blue patch belongs to that class and a dark patch to "dark". Tests class output.

IR 8 / opset 13 so any ONNX Runtime from 1.10 up can load them. Deterministic.
"""
import pathlib

import onnx
from onnx import TensorProto, helper

root = pathlib.Path(__file__).resolve().parent.parent


def save(graph, path):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="onnxfx")
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
    print(f"wrote {path}")


# invert
inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "H", "W"])
out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "H", "W"])
one = helper.make_tensor("one", TensorProto.FLOAT, [], [1.0])
save(helper.make_graph([helper.make_node("Sub", ["one", "input"], ["output"])], "invert", [inp], [out], initializer=[one]),
     root / "effects" / "probe" / "invert.onnx")

# classes
inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "H", "W"])
out = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 4, "h", "w"])
consts = [
    helper.make_tensor("starts", TensorProto.INT64, [1], [0]),
    helper.make_tensor("ends", TensorProto.INT64, [1], [1]),
    helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
    helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
    helper.make_tensor("dark", TensorProto.FLOAT, [], [0.3]),
    helper.make_tensor("ten", TensorProto.FLOAT, [], [10.0]),
]
nodes = [
    helper.make_node("Slice", ["input", "starts", "ends", "axes"], ["red"]),
    helper.make_node("Mul", ["red", "zero"], ["zeros"]),
    helper.make_node("Add", ["zeros", "dark"], ["darkplane"]),
    helper.make_node("Concat", ["input", "darkplane"], ["cat"], axis=1),
    helper.make_node("Mul", ["cat", "ten"], ["logits"]),
    helper.make_node("AveragePool", ["logits"], ["scores"], kernel_shape=[2, 2], strides=[2, 2]),
]
save(helper.make_graph(nodes, "classes", [inp], [out], initializer=consts), root / "tests" / "fixtures" / "classes" / "classes.onnx")

# classes, channels last: the same model with NHWC input and output (as TensorFlow exports have).
inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, "H", "W", 3])
out = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, "h", "w", 4])
nodes_nhwc = [helper.make_node("Transpose", ["input"], ["nchw"], perm=[0, 3, 1, 2])]
nodes_nhwc += [helper.make_node(n.op_type, ["nchw" if i == "input" else i for i in n.input],
                                ["pooled" if o == "scores" else o for o in n.output],
                                **{a.name: helper.get_attribute_value(a) for a in n.attribute}) for n in nodes]
nodes_nhwc.append(helper.make_node("Transpose", ["pooled"], ["scores"], perm=[0, 2, 3, 1]))
save(helper.make_graph(nodes_nhwc, "classes_nhwc", [inp], [out], initializer=consts),
     root / "tests" / "fixtures" / "classes_nhwc" / "classes_nhwc.onnx")
