"""Make a fixed-size image model accept any height and width.

    python tools/make_dynamic.py in.onnx out.onnx [--check 360x640]

Many exports pin the input to the training size (224x224, 480x640...), although the network is
fully convolutional and works at any size. This renames the input's and outputs' height and width
to "height" and "width", drops the stored intermediate shapes (ONNX Runtime infers them again) and,
with --check, runs the result on the CPU at another size to prove it works. Models with fixed
Reshape targets or fully connected layers will fail the check: keep those at their own size.
"""
import argparse
import sys

import numpy as np
import onnx


def make_dynamic(m, scales=None):
    """Renames the input's and outputs' height/width to symbolic dims; returns the model."""
    g = m.graph
    inits = {i.name for i in g.initializer}
    inp = [i for i in g.input if i.name not in inits][0]
    nhwc = inp.type.tensor_type.shape.dim[-1].dim_value == 3
    hi, wi = (-3, -2) if nhwc else (-2, -1)
    in_hw = (inp.type.tensor_type.shape.dim[hi].dim_value, inp.type.tensor_type.shape.dim[wi].dim_value)
    scales = {} if scales is None else scales  # output name -> (height, width) scale against the input
    for v in [inp] + list(g.output):
        d = v.type.tensor_type.shape.dim
        if len(d) < 3:
            continue
        hw = (d[hi].dim_value, d[wi].dim_value)
        same = v is inp or hw == in_hw or not all(in_hw) or not all(hw)
        if v is not inp:
            scales[v.name] = (1.0, 1.0) if same else (hw[0] / in_hw[0], hw[1] / in_hw[1])
        d[hi].ClearField("dim_value"), d[wi].ClearField("dim_value")
        # An output of another size (an upscaler's) gets its own names: ONNX Runtime may treat equal
        # names as equal sizes.
        d[hi].dim_param, d[wi].dim_param = ("height", "width") if same else ("out_height", "out_width")
    del g.value_info[:]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--check", default="360x640", help="HxW to test at (default 360x640)")
    a = ap.parse_args()
    scales = {}
    m = make_dynamic(onnx.load(a.src), scales)
    g = m.graph
    inits = {i.name for i in g.initializer}
    inp = [i for i in g.input if i.name not in inits][0]
    nhwc = inp.type.tensor_type.shape.dim[-1].dim_value == 3
    onnx.save(m, a.dst)
    print(f"wrote {a.dst}")
    if a.check:
        import onnxruntime as ort
        h, w = (int(x) for x in a.check.split("x"))
        s = ort.InferenceSession(a.dst, providers=["CPUExecutionProvider"])
        shape = [1, h, w, 3] if nhwc else [1, 3, h, w]
        outs = s.run(None, {inp.name: np.random.rand(*shape).astype(np.float32)})
        print(f"check at {h}x{w}: outputs {[o.shape for o in outs]}")
        names = [o.name for o in s.get_outputs()]
        ok = all((o.shape[-3:-1] if nhwc else o.shape[-2:]) ==
                 (round(h * scales.get(n, (1, 1))[0]), round(w * scales.get(n, (1, 1))[1]))
                 for n, o in zip(names, outs) if o.ndim >= 3)
        print("PASS: the output follows the input size" if ok else "FAIL: the output size does not follow the input")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
