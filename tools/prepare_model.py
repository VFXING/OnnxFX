"""Apply conversion steps to a downloaded model, in order (used by scripts/get_models.ps1).

    python tools/prepare_model.py in.onnx out.onnx dequantize,fp16-io,dynamic

Steps:
  dequantize  stored int8 weights -> float32 (tools/dequantize_weights.py)
  fp16        float16 weights and compute, float32 inputs/outputs (tools/convert_fp16.py)
  fp16-io     the same, with float16 inputs/outputs too
  dynamic     any input height/width (tools/make_dynamic.py)
"""
import pathlib
import sys

import onnx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from convert_fp16 import to_fp16  # noqa: E402
from dequantize_weights import dequantize  # noqa: E402
from make_dynamic import make_dynamic  # noqa: E402

src, dst, steps = sys.argv[1], sys.argv[2], [s for s in sys.argv[3].split(",") if s]
m = onnx.load(src)
for step in steps:
    if step == "dequantize":
        m, n = dequantize(m)
        print(f"  dequantize: {n} weight tensors")
    elif step in ("fp16", "fp16-io"):
        m = to_fp16(m, keep_io_types=(step == "fp16"))
        print(f"  {step}")
    elif step == "dynamic":
        m = make_dynamic(m)
        print("  dynamic")
    else:
        sys.exit(f"unknown step {step}")
onnx.save(m, dst)
print(f"wrote {dst}")
