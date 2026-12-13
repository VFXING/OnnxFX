"""Convert an ONNX model to float16 weights and compute, keeping float32 inputs and outputs.

    python tools/convert_fp16.py in.onnx out.onnx

Halves the file and usually doubles DirectML speed. Check the result with bench_effect.exe against
the float32 model: most vision models change by well under 1%. Needs: pip install onnx onnxconverter-common
"""
import sys
import warnings

import onnx
from onnxconverter_common import float16

warnings.filterwarnings("ignore")
src, dst = sys.argv[1], sys.argv[2]
model = onnx.load(src)
onnx.save(float16.convert_float_to_float16(model, keep_io_types=True), dst)
print(f"wrote {dst}")
