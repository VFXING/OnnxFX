"""Convert an ONNX model to float16 weights and compute.

    python tools/convert_fp16.py in.onnx out.onnx [--fp16-io]

Halves the file and usually doubles DirectML speed. By default inputs and outputs stay float32;
--fp16-io converts them too (needed when a graph output is also used inside the model; OnnxFX
reads and writes float16 tensors itself). Check the result with bench_effect.exe against the
float32 model: most vision models change by well under 1%. Needs: pip install onnx onnxconverter-common
"""
import sys
import warnings

import onnx


def to_fp16(model, keep_io_types=True):
    from onnxconverter_common import float16
    warnings.filterwarnings("ignore")
    return float16.convert_float_to_float16(model, keep_io_types=keep_io_types)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    onnx.save(to_fp16(onnx.load(src), keep_io_types="--fp16-io" not in sys.argv), dst)
    print(f"wrote {dst}")
