"""Model compatibility test: tiny ONNX models with the shapes and types that real models use, each run
through the plug-in's own code path (bench_effect.exe) on the CPU and on the GPU (DirectML), and the
result compared with what it must be.

    python tests/compat_test.py            (after scripts/build.ps1)

Covers: float16, uint8 and float64 inputs, grey (one-channel) inputs, float16/int64 outputs, inputs without a batch dimension,
choosing an output by name or number, fixed-size models with a mismatching manifest, BGR channel
order, 0..255 pixel range, output scale/offset, channels-last RGB output, and a clear error for a
model with two inputs. The models are written to build/compat (not committed).
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H

root = pathlib.Path(__file__).resolve().parent.parent
work = root / "build" / "compat"
bench = root / "build" / "Release" / "bench_effect.exe"
dlls = root / "build" / "bundle" / "OnnxFX.ofx.bundle" / "Contents" / "Win64"
W, HH = 96, 64


def model(name, nodes, inputs, outputs, inits=(), opset=13):
    g = H.make_graph(nodes, name, inputs, outputs, initializer=list(inits))
    m = H.make_model(g, opset_imports=[H.make_opsetid("", opset)], producer_name="onnxfx-compat")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def c(name, value, t=T.FLOAT):
    arr = np.asarray(value)
    return H.make_tensor(name, t, list(arr.shape), arr.flatten().tolist())


def vi(name, t, shape):
    return H.make_tensor_value_info(name, t, shape)


def slice_ch(src, ch, dst, axis=1):
    return [H.make_node("Slice", [src, f"s{ch}", f"e{ch}", f"ax{axis}"], [dst])]


def slice_consts(axis=1):
    out = [c(f"ax{axis}", [axis], T.INT64)]
    for ch in range(3):
        out += [c(f"s{ch}", [ch], T.INT64), c(f"e{ch}", [ch + 1], T.INT64)]
    return out


# A smooth test image, so resizing to and from a model size changes it little.
yy, xx = np.mgrid[0:HH, 0:W].astype(np.float32)
img = np.stack([xx / (W - 1), yy / (HH - 1), 0.5 + 0.4 * np.sin(xx / 9.0) * np.cos(yy / 7.0), np.ones_like(xx)], -1)
R, G, B = img[..., 0], img[..., 1], img[..., 2]
img[20:44, 30:70, 3] = 0.0  # a transparent hole, for the mask cases (the colour cases ignore alpha)
img[20:44, 70, 3] = 0.5     # and a half-transparent edge
A = img[..., 3]
HOLE = (A < 0.999).astype(np.float32)

cases = []  # (name, onnx model, manifest dict, expected planes [c, h, w] or an error substring, tolerance)

# 1. float16 input and output: output = 1 - input
cases.append(("fp16_io", model("fp16_io", [H.make_node("Sub", ["one", "input"], ["output"])],
                               [vi("input", T.FLOAT16, [1, 3, "height", "width"])], [vi("output", T.FLOAT16, [1, 3, "height", "width"])],
                               [c("one", np.float16(1.0), T.FLOAT16)]),
              {"input": {"resize": {"native": True}}, "output": {"channels": 3}}, np.stack([1 - R, 1 - G, 1 - B]), 2e-3))

# 2. uint8 input (pixels 0..255): output = red / 255
cases.append(("uint8_in", model("uint8_in", [H.make_node("Cast", ["input"], ["f"], to=T.FLOAT), H.make_node("Div", ["f", "k"], ["d"])]
                                + slice_ch("d", 0, "output"),
                                [vi("input", T.UINT8, [1, 3, "height", "width"])], [vi("output", T.FLOAT, [1, 1, "height", "width"])],
                                [c("k", 255.0)] + slice_consts()),
              {"input": {"resize": {"native": True}, "range": 255}, "output": {"channels": 1}}, R[None], 3e-3))

# 3. float64 input, no batch dimension: [3, H, W] -> [1, H, W] green
cases.append(("rank3_f64", model("rank3_f64", slice_ch("input", 1, "g", axis=0) + [H.make_node("Cast", ["g"], ["output"], to=T.FLOAT)],
                                 [vi("input", T.DOUBLE, [3, "height", "width"])], [vi("output", T.FLOAT, [1, "height", "width"])],
                                 slice_consts(axis=0)),
              {"input": {"resize": {"native": True}}, "output": {"channels": 1}}, G[None], 1e-5))

# 4. two outputs, chosen by name and by number
two = model("two_out", slice_ch("input", 0, "red") + slice_ch("input", 2, "blue"),
            [vi("input", T.FLOAT, [1, 3, "height", "width"])], [vi("red", T.FLOAT, [1, 1, "height", "width"]), vi("blue", T.FLOAT, [1, 1, "height", "width"])],
            slice_consts())
cases.append(("out_by_name", two, {"input": {"resize": {"native": True}}, "output": {"name": "blue"}}, B[None], 1e-5))
cases.append(("out_by_index", two, {"input": {"resize": {"native": True}}, "output": {"index": 1}}, B[None], 1e-5))
cases.append(("out_missing", two, {"input": {"resize": {"native": True}}, "output": {"name": "nope"}}, 'no output named "nope"', 0))

# 5. fixed input size 48x32 while the manifest asks for short side 512: the model's size wins
cases.append(("fixed_size", model("fixed_size", [H.make_node("Sub", ["one", "input"], ["output"])],
                                  [vi("input", T.FLOAT, [1, 3, 32, 48])], [vi("output", T.FLOAT, [1, 3, 32, 48])], [c("one", 1.0)]),
              {"input": {"resize": {"short_side": 512}}, "output": {"channels": 3}}, np.stack([1 - R, 1 - G, 1 - B]), 0.03))

# 6. BGR, 0..255 range, mean/std: the model sees B/255*2-1 in channel 0 and returns it; scale/offset undo it
cases.append(("bgr_range_scale", model("bgr_range_scale", slice_ch("input", 0, "output"),
                                       [vi("input", T.FLOAT, [1, 3, "height", "width"])], [vi("output", T.FLOAT, [1, 1, "height", "width"])],
                                       slice_consts()),
              {"input": {"resize": {"native": True}, "range": 255, "channel_order": "bgr", "mean": [127.5] * 3, "std": [127.5] * 3},
               "output": {"scale": 0.5, "offset": 0.5}}, B[None], 1e-5))

# 7. channels-last RGB output in BGR order: output = input in NHWC, the model got BGR
cases.append(("nhwc_bgr_out", model("nhwc_bgr_out", [H.make_node("Transpose", ["input"], ["output"], perm=[0, 2, 3, 1])],
                                    [vi("input", T.FLOAT, [1, 3, "height", "width"])], [vi("output", T.FLOAT, [1, "height", "width", 3])]),
              {"input": {"resize": {"native": True}, "channel_order": "bgr"},
               "output": {"channels": 3, "layout": "nhwc", "channel_order": "bgr"}}, np.stack([R, G, B]), 1e-5))

# 8. int64 output (a label map): argmax over channels, scaled to 0..1
cases.append(("int64_labels", model("int64_labels", [H.make_node("ArgMax", ["input"], ["output"], axis=1, keepdims=1)],
                                    [vi("input", T.FLOAT, [1, 3, "height", "width"])], [vi("output", T.INT64, [1, 1, "height", "width"])]),
              {"input": {"resize": {"native": True}}, "output": {"scale": 0.5}}, (np.argmax(img[..., :3], -1) / 2.0)[None], 1e-5))

# 10. grey input (one channel): the model gets Rec. 601 luma and returns it
Y = 0.299 * R + 0.587 * G + 0.114 * B
cases.append(("grey_in", model("grey_in", [H.make_node("Identity", ["input"], ["output"])],
                               [vi("input", T.FLOAT, [1, 1, "height", "width"])], [vi("output", T.FLOAT, [1, 1, "height", "width"])]),
              {"input": {"resize": {"native": True}, "channels": 1}, "output": {"channels": 1}}, Y[None], 1e-5))
# 11. grey, channels last, 0..255 with a single mean/std: output = (Y*255 - 127.5) / 127.5, undone by scale/offset
cases.append(("grey_nhwc_255", model("grey_nhwc_255", [H.make_node("Transpose", ["input"], ["output"], perm=[0, 3, 1, 2])],
                                     [vi("input", T.FLOAT, [1, "height", "width", 1])], [vi("output", T.FLOAT, [1, 1, "height", "width"])]),
              {"input": {"resize": {"native": True}, "channels": 1, "layout": "nhwc", "range": 255, "mean": [127.5], "std": [127.5]},
               "output": {"scale": 0.5, "offset": 0.5}}, Y[None], 1e-5))

# 12. an upscaler: the output is twice the input size (nearest neighbour); the plug-in scales it back to the frame
cases.append(("upscale_2x", model("upscale_2x", [H.make_node("Resize", ["input", "", "sc"], ["output"], mode="nearest")],
                                  [vi("input", T.FLOAT, [1, 3, "height", "width"])], [vi("output", T.FLOAT, [1, 3, "h2", "w2"])],
                                  [c("sc", np.array([1, 1, 2, 2], np.float32))]),
              {"input": {"resize": {"native": True}}, "output": {"channels": 3}}, np.stack([R, G, B]), 1e-5))

# 13. a mask input (inpainting): the model gets 1 where the layer is not opaque; here it returns that mask
cases.append(("mask_in", model("mask_in", [H.make_node("Concat", ["mask", "mask", "mask"], ["output"], axis=1)],
                               [vi("image", T.FLOAT, [1, 3, "height", "width"]), vi("mask", T.FLOAT, [1, 1, "height", "width"])],
                               [vi("output", T.FLOAT, [1, 3, "height", "width"])]),
              {"input": {"resize": {"native": True}, "mask": "mask"}, "output": {"channels": 3}}, np.stack([HOLE] * 3), 1e-6))
# 14. what the host shows: the layer's opaque pixels kept, the hole filled from the model (here a flat 0.25 grey):
# premultiplied source + fill * (1 - alpha), alpha 1
fill = model("fill", [H.make_node("Mul", ["image", "zero"], ["z"]), H.make_node("Add", ["z", "q"], ["output0"]),
                      H.make_node("Mul", ["mask", "zero"], ["zm"]), H.make_node("Add", ["output0", "zm"], ["output"])],
             [vi("mask", T.FLOAT, [1, 1, "height", "width"]), vi("image", T.FLOAT, [1, 3, "height", "width"])],
             [vi("output", T.FLOAT, [1, 3, "height", "width"])], [c("zero", 0.0), c("q", 0.25)])
cases.append(("mask_fill_rgba", fill, {"input": {"resize": {"native": True}, "mask": "mask"}, "output": {"channels": 3}},
              ("rgba", np.dstack([img[..., :3] + 0.25 * (1 - A)[..., None], np.ones_like(A)])), 1e-6))
cases.append(("mask_missing", fill, {"input": {"resize": {"native": True}, "mask": "nope"}, "output": {"channels": 3}},
              "needs exactly two inputs", 0))

# 9. two inputs: refused with a clear message
cases.append(("two_inputs", model("two_inputs", [H.make_node("Add", ["a", "b"], ["output"])],
                                  [vi("a", T.FLOAT, [1, 3, "height", "width"]), vi("b", T.FLOAT, [1, 3, "height", "width"])],
                                  [vi("output", T.FLOAT, [1, 3, "height", "width"])]),
              {"input": {"resize": {"native": True}}, "output": {"channels": 3}}, "OnnxFX feeds exactly one image", 0))


def main():
    if not bench.exists():
        sys.exit(f"build first: {bench}")
    work.mkdir(parents=True, exist_ok=True)
    frame = work / "frame.f32"
    img.astype(np.float32).tofile(frame)
    failures = 0
    for name, m, man, expect, tol in cases:
        d = work / name
        d.mkdir(exist_ok=True)
        onnx.save(m, d / "model.onnx")
        manifest = {"id": name.replace("_", "-"), "label": name, "model": "model.onnx", **man}
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
        for ep in ("cpu", "dml"):
            out = work / f"{name}_{ep}.f32"
            out.unlink(missing_ok=True)
            rgba = isinstance(expect, tuple)  # ("rgba", H x W x 4): compare what the host would show
            want = expect[1] if rgba else expect
            p = subprocess.run([str(bench), "--dir", str(dlls), "--effect", str(d), "--image", str(frame), "--w", str(W), "--h", str(HH),
                                "--iters", "1", "--ep", ep, "--out-rgba" if rgba else "--out", str(out)], capture_output=True, text=True)
            text = p.stdout + p.stderr
            if isinstance(want, str):
                ok = want in text and p.returncode != 0
                detail = "refused as expected" if ok else "expected an error containing: " + want + "\n" + text[-400:]
            elif p.returncode != 0 or not out.exists():
                ok, detail = False, text[-400:]
            else:
                got = np.fromfile(out, np.float32)
                if got.size != want.size:
                    ok, detail = False, f"{got.size} values, expected {want.size}"
                else:
                    err = float(np.abs(got.reshape(want.shape) - want).max())
                    ok, detail = err <= tol, f"max error {err:.2e} (tolerance {tol:.0e})"
            failures += not ok
            print(f"{'pass' if ok else 'FAIL'}  {name:16s} {ep:3s}  {detail}")
    print(f"RESULT: {'PASS' if not failures else 'FAIL'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
