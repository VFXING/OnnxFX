"""Inspect an ONNX model and draft an OnnxFX manifest for it.

    python tools/inspect_model.py path\\to\\model.onnx                 print what the model expects
    python tools/inspect_model.py path\\to\\model.onnx --write MyFx    also write MyFx\\manifest.json
                                                                       (copies the model into MyFx)

It reads the model's inputs, outputs and last operations, and a Hugging Face
preprocessor_config.json / config.json next to the model if there is one, then guesses the
manifest fields. The guesses are marked; check them against the model's documentation, then run
bench_effect.exe on a real frame. When onnxruntime is installed it runs the model once on a blank
image on the CPU, to learn output shapes the file leaves open (--no-run skips that).
"""
import argparse
import json
import pathlib
import re
import shutil
import sys

import onnx
from onnx import TensorProto

TYPES = {TensorProto.FLOAT: "float32", TensorProto.FLOAT16: "float16", TensorProto.DOUBLE: "float64", TensorProto.UINT8: "uint8",
         TensorProto.INT8: "int8", TensorProto.INT32: "int32", TensorProto.INT64: "int64", TensorProto.BOOL: "bool"}
IN_OK = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE, TensorProto.UINT8, TensorProto.INT8}


def dims(v):
    return [d.dim_param or (d.dim_value if d.HasField("dim_value") else "?") for d in v.type.tensor_type.shape.dim]


def producer_of(graph, name, skip=("Cast", "Identity", "Reshape", "Squeeze", "Unsqueeze", "Transpose", "Slice", "Resize")):
    """The op that really produces an output, looking through casts, reshapes and resizes."""
    by_out = {o: n for n in graph.node for o in n.output}
    n = by_out.get(name)
    seen = 0
    while n is not None and n.op_type in skip and seen < 20:
        n = by_out.get(n.input[0]) if n.input else None
        seen += 1
    return n.op_type if n is not None else "?"


NP_TYPES = {TensorProto.FLOAT: "float32", TensorProto.FLOAT16: "float16", TensorProto.DOUBLE: "float64", TensorProto.UINT8: "uint8",
            TensorProto.INT8: "int8"}


def probe_shapes(path, inp, man):
    """Runs the model once on a blank image of the drafted size; returns the output shapes, or an error text."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return None, "onnxruntime is not installed"
    r = man["input"].get("resize", {})
    hh, ww = r.get("height", 512), r.get("width", 512)
    ch = man["input"].get("channels", 3)
    shape = [1, hh, ww, ch] if man["input"].get("layout") == "nhwc" else [1, ch, hh, ww]
    if len(dims(inp)) == 3:
        shape = shape[1:]
    try:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        x = np.zeros(shape, NP_TYPES.get(inp.type.tensor_type.elem_type, "float32"))
        return [list(o.shape) for o in s.run(None, {inp.name: x})], None
    except Exception as e:  # noqa: BLE001
        return None, str(e).strip().splitlines()[0][:300]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--write", help="effect folder to create (manifest.json + a copy of the model)")
    ap.add_argument("--id", help="effect id (default: from the folder or file name)")
    ap.add_argument("--label", help="name shown in the host")
    ap.add_argument("--no-run", action="store_true", help="do not run the model to learn its output shapes")
    a = ap.parse_args()

    path = pathlib.Path(a.model)
    m = onnx.load(str(path), load_external_data=False)
    g = m.graph
    inits = {i.name for i in g.initializer}
    inputs = [i for i in g.input if i.name not in inits]
    print(f"{path.name}: opset {[o.version for o in m.opset_import if o.domain in ('', 'ai.onnx')]}, {len(g.node)} nodes")
    for i in inputs:
        print(f"  input  {i.name}: {TYPES.get(i.type.tensor_type.elem_type, 'other')} {dims(i)}")
    for o in g.output:
        print(f"  output {o.name}: {TYPES.get(o.type.tensor_type.elem_type, 'other')} {dims(o)}  (made by {producer_of(g, o.name)})")

    problems, notes = [], []
    if len(inputs) != 1:
        problems.append(f"{len(inputs)} inputs: OnnxFX feeds exactly one image")
    inp = inputs[0] if inputs else None
    man = {"id": "", "label": "", "license": "CHECK the model's licence", "source": "", "model": path.name,
           "input": {}, "output": {}}
    if inp is not None:
        d = dims(inp)
        t = inp.type.tensor_type.elem_type
        if t not in IN_OK:
            problems.append(f"input type {TYPES.get(t, t)} is not supported")
        if len(d) not in (3, 4):
            problems.append(f"input has {len(d)} dimensions; 3 or 4 are supported")
        else:
            nhwc = d[-1] in (1, 3) and d[-3] not in (1, 3)
            ch = d[-1] if nhwc else d[-3]
            if nhwc:
                man["input"]["layout"] = "nhwc"
            if ch == 1:
                man["input"]["channels"] = 1
                notes.append("the input is grey: OnnxFX feeds luma (0.299 R + 0.587 G + 0.114 B)")
            elif ch != 3 and not isinstance(ch, str):
                problems.append(f"input has {ch} channels; OnnxFX feeds 3 (colour) or 1 (grey)")
            hh, ww = (d[-3], d[-2]) if nhwc else (d[-2], d[-1])
            if isinstance(hh, int) and isinstance(ww, int) and hh > 0 and ww > 0:
                man["input"]["resize"] = {"width": ww, "height": hh}
                man["input"]["dims"] = None
                notes.append(f"fixed input size {ww}x{hh}; if the network is fully convolutional, tools/make_dynamic.py can free it (it checks)")
            else:
                man["input"]["resize"] = {"short_side": 512, "multiple_of": 32}
                notes.append("GUESS: short_side 512, multiple_of 32; check what the model was trained at")
                names = {"batch": d[0] if len(d) == 4 else "", "height": hh, "width": ww}
                if any(isinstance(v, str) and v not in ("?",) for v in names.values()):
                    man["input"]["dims"] = {k: (v if isinstance(v, str) and v != "?" else "") for k, v in names.items()}
        if t == TensorProto.UINT8:
            man["input"]["range"] = 255
            notes.append("uint8 input: range 255")

    # Hugging Face preprocessing next to the model (or one folder up)
    for folder in (path.parent, path.parent.parent):
        pp = folder / "preprocessor_config.json"
        if pp.exists():
            cfg = json.loads(pp.read_text())
            if cfg.get("do_normalize", True) and "image_mean" in cfg:
                man["input"]["mean"], man["input"]["std"] = cfg["image_mean"], cfg["image_std"]
            if cfg.get("do_rescale") is False:
                man["input"]["range"] = 255
            notes.append(f"mean/std from {pp}")
            break
    else:
        notes.append("GUESS: no mean/std found; common values are ImageNet [0.485,0.456,0.406] / [0.229,0.224,0.225] or 0.5 / 0.5")

    names = [n.name for n in g.node if n.name]
    if len(names) != len(set(names)):
        problems.append(f"{len(names) - len(set(names))} duplicate node names (some ONNX Runtime builds refuse the file); "
                        f"fix: python tools/prepare_model.py {path.name} fixed.onnx names")

    # Output shapes the file leaves open (e.g. made by Resize): learn them by running the model once.
    probed = None
    if not a.no_run and inp is not None and not problems and g.output and any(not isinstance(x, int) or x <= 0 for x in dims(g.output[0])[1:]):
        probed, why = probe_shapes(path, inp, man)
        if probed:
            notes.append(f"ran the model once on the CPU: output shapes {probed}")
        else:
            notes.append(f"could not run the model to learn its output shape: {why}")

    # output kind
    out = g.output[0] if g.output else None
    if len(g.output) > 1:
        notes.append(f"{len(g.output)} outputs: using the first; set output.name to choose another")
    if out is not None:
        d = probed[0] if probed else dims(out)
        op = producer_of(g, out.name)
        out_nhwc = man["input"].get("layout") == "nhwc" and len(d) == 4
        if probed and len(d) == 4 and d[-1] in (1, 3) and d[-3] > 3:
            out_nhwc = True
        ch = d[-1] if out_nhwc else (d[-3] if len(d) >= 3 else 1)
        if not out_nhwc and len(d) >= 3 and d[-1] in (1, 3) and isinstance(d[-3], str):
            notes.append("GUESS: output may be channels last; if so set output.layout nhwc")
        if ch == 1 or len(d) == 3 and isinstance(ch, str):
            man["output"] = {"channels": 1}
            if op == "Sigmoid":
                man["output"]["normalize"] = "clamp"
            elif op in ("Conv", "ConvTranspose", "Add", "MatMul", "Gemm", "BatchNormalization"):
                man["output"]["normalize"] = "sigmoid"
                notes.append(f"GUESS: output made by {op} looks like logits -> sigmoid; for a depth or other map use minmax")
            else:
                man["output"]["normalize"] = "minmax"
                notes.append(f"GUESS: output made by {op}; minmax stretches each frame (fine for depth, flickers for mattes)")
            man["output"]["view"] = "grey"
        elif ch == 3:
            man["output"] = {"channels": 3}
            if op == "Tanh":
                man["output"].update({"scale": 0.5, "offset": 0.5, "normalize": "clamp"})
                notes.append("output made by Tanh (-1..1): scale 0.5, offset 0.5")
            elif op == "Sigmoid":
                man["output"]["normalize"] = "clamp"
            else:
                man["output"]["normalize"] = "clamp"
                notes.append(f"GUESS: RGB output made by {op}; if it is 0..255 add \"scale\": 0.00392157")
        elif isinstance(ch, int) and ch > 3:
            classes = None
            for folder in (path.parent, path.parent.parent):
                cf = folder / "config.json"
                if cf.exists() and "id2label" in json.loads(cf.read_text()):
                    classes = "config.json"
                    break
            man["output"] = {"classes": classes or [f"class {k}" for k in range(ch)], "view": "alpha"}
            notes.append(f"{ch} output channels: treated as class scores" + ("" if classes else "; name the classes"))
        else:
            notes.append(f"output shape {d}: could not guess; see docs/manifest.md")
        if out_nhwc:
            man["output"]["layout"] = "nhwc"

    ops = {n.op_type for n in g.node}
    if "QuantizeLinear" in ops:
        notes.append("quantized activations (QDQ): ONNX Runtime 1.24's DirectML build refuses many such files; "
                     f"python tools/prepare_model.py {path.name} float.onnx float  makes a float32 model that runs everywhere")
    elif "DequantizeLinear" in ops and any(i.name for i in g.initializer if i.data_type in (2, 3)):
        notes.append("int8 weights (DequantizeLinear): if the CPU path fails, run tools/prepare_model.py with dequantize,fp16")
    if {"DynamicQuantizeLinear", "MatMulInteger", "ConvInteger"} & ops:
        notes.append("dynamically quantized (ConvInteger/MatMulInteger): slower on the GPU than the float model and less accurate; "
                     "use the float version if there is one")
    if not any(i.data_type == 10 for i in g.initializer) and len(g.initializer) and inp is not None:
        notes.append("float32 weights: tools/convert_fp16.py usually runs 1.5-2x faster on the GPU (compare the output)")

    print()
    for n in notes:
        print("  note:", n)
    for p in problems:
        print("  PROBLEM:", p)
    if problems:
        print("\nThis model will not run in OnnxFX as it is.")
    stem = re.sub(r"[^a-z0-9_-]+", "-", (a.id or (pathlib.Path(a.write).name if a.write else path.stem)).lower()).strip("-")[:48] or "my-effect"
    man["id"] = stem
    man["label"] = a.label or "OnnxFX " + stem.replace("-", " ").replace("_", " ").title()
    text = json.dumps(man, indent=2)
    print("\nDraft manifest:\n" + text)
    if a.write:
        dst = pathlib.Path(a.write)
        dst.mkdir(parents=True, exist_ok=True)
        if not (dst / path.name).exists():
            shutil.copy2(path, dst / path.name)
        for extra in ("config.json",):
            if (path.parent / extra).exists() and not (dst / extra).exists() and man["output"].get("classes") == extra:
                shutil.copy2(path.parent / extra, dst / extra)
        (dst / "manifest.json").write_text(text + "\n")
        print(f"\nwrote {dst / 'manifest.json'}; check the GUESS lines, then:\n"
              f"  build\\Release\\manifest_test.exe {dst.parent}\n"
              f"  build\\Release\\bench_effect.exe --dir build\\bundle\\OnnxFX.ofx.bundle\\Contents\\Win64 --effect {dst} --image frame.f32 --w 1920 --h 1080" +
              "\nTo use it: copy the folder into %APPDATA%\\OnnxFX\\effects (or the plug-in's effects folder). OpenFX hosts\n"
              "show it under OnnxFX after a restart; for After Effects and Premiere Pro add \"adobe_slot\": 1 (to 4)\n"
              "to the manifest and use the effect \"OnnxFX Custom 1\".")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
