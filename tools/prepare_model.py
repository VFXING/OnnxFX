"""Apply conversion steps to a downloaded model, in order (used by scripts/get_models.ps1).

    python tools/prepare_model.py in.onnx out.onnx dequantize,fp16-io,dynamic

Steps:
  dequantize  stored int8 weights -> float32 (tools/dequantize_weights.py)
  fp16        float16 weights and compute, float32 inputs/outputs (tools/convert_fp16.py)
  fp16-io     the same, with float16 inputs/outputs too
  dynamic     any input height/width (tools/make_dynamic.py)
  float       a QDQ-quantized model back to float32: dequantize, then remove the Quantize/Dequantize
              pairs on activations. Runs where ONNX Runtime 1.24 (the DirectML build) refuses a QDQ
              model ("two nodes with same node name"); usually as fast on the GPU and closer to the
              original float model
  lower-rank  MatMuls on tensors of more than 4 dimensions rewritten for DirectML (tools/lower_rank.py)
  names       make node names unique (converted TFLite models often repeat them, and ONNX Runtime
              then refuses the file: "two nodes with same node name")
"""
import pathlib
import sys

import onnx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from convert_fp16 import to_fp16  # noqa: E402
from dequantize_weights import dequantize, strip_activation_qdq  # noqa: E402
from lower_rank import lower_matmul_rank  # noqa: E402
from make_dynamic import make_dynamic  # noqa: E402


def unique_names(m):
    seen, renamed = set(), 0
    for g in [m.graph] + [a.g for n in m.graph.node for a in n.attribute if a.type == onnx.AttributeProto.GRAPH]:
        for n in g.node:
            if n.name and n.name in seen:
                k = 1
                while f"{n.name}_{k}" in seen:
                    k += 1
                n.name = f"{n.name}_{k}"
                renamed += 1
            if n.name:
                seen.add(n.name)
    return m, renamed


src, dst, steps = sys.argv[1], sys.argv[2], [s for s in sys.argv[3].split(",") if s]
m = onnx.load(src)
for step in steps:
    if step == "dequantize":
        m, n = dequantize(m)
        print(f"  dequantize: {n} weight tensors")
    elif step in ("fp16", "fp16-io"):
        m = to_fp16(m, keep_io_types=(step == "fp16"))
        print(f"  {step}")
    elif step == "float":
        m, n = dequantize(m)
        m, k = strip_activation_qdq(m)
        print(f"  float: {n} weight tensors dequantized, {k} activation quantizations removed")
    elif step == "lower-rank":
        m, n = lower_matmul_rank(m)
        print(f"  lower-rank: {n} MatMul nodes rewritten")
    elif step == "names":
        m, n = unique_names(m)
        print(f"  names: {n} renamed")
    elif step == "dynamic":
        m = make_dynamic(m)
        print("  dynamic")
    else:
        sys.exit(f"unknown step {step}")
onnx.save(m, dst)
print(f"wrote {dst}")
