"""Turn quantized weights (QDQ: DequantizeLinear on stored int8/int32 tensors) back into float32.

    python tools/dequantize_weights.py in.onnx out.onnx

Some exports store weights as int8 with a DequantizeLinear node in front of every Conv. DirectML
runs them, but ONNX Runtime's CPU code rejects some of them (for example a per-tensor bias with a
block_size attribute), so the effect would fail on PCs without a usable GPU. This computes each
dequantized weight once, stores it as float32, and removes those nodes. Quantize/Dequantize pairs
on activations are left alone. The model gets larger (int8 -> float32) and gives the same results
up to float rounding.
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper


def dequantize(m):
    """Returns (model, number of weight tensors dequantized)."""
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    consts = {n.output[0]: n for n in g.node if n.op_type == "Constant"}

    def value(name):
        if name in inits:
            return numpy_helper.to_array(inits[name])
        if name in consts:
            return numpy_helper.to_array(consts[name].attribute[0].t)
        return None

    keep, added, done = [], [], 0
    for n in g.node:
        if n.op_type == "DequantizeLinear":
            x = value(n.input[0])
            scale = value(n.input[1])
            zp = value(n.input[2]) if len(n.input) > 2 and n.input[2] else None
            if x is not None and scale is not None:
                axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
                xf = x.astype(np.float32)
                sf, zf = scale.astype(np.float32), (zp.astype(np.float32) if zp is not None else np.float32(0))
                block = next((a.i for a in n.attribute if a.name == "block_size"), 0)
                if block > 0 and sf.ndim == xf.ndim:  # blocked: one scale per `block` values along axis
                    ax = axis % xf.ndim
                    sf = np.repeat(sf, block, axis=ax).take(range(xf.shape[ax]), axis=ax)
                    if np.ndim(zf):
                        zf = np.repeat(zf, block, axis=ax).take(range(xf.shape[ax]), axis=ax)
                elif sf.ndim == 1 and sf.size > 1 and xf.ndim > 1:  # per channel along axis
                    shape = [1] * xf.ndim
                    shape[axis] = sf.size
                    sf = sf.reshape(shape)
                    if np.ndim(zf):
                        zf = zf.reshape(shape)
                added.append(numpy_helper.from_array(((xf - zf) * sf).astype(np.float32), n.output[0]))
                done += 1
                continue
        keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    g.initializer.extend(added)
    # Drop initializers and constants nothing uses any more.
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    live = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(live)
    nodes = [n for n in g.node if not (n.op_type == "Constant" and n.output[0] not in used)]
    del g.node[:]
    g.node.extend(nodes)
    return m, done


def main():
    src, dst = sys.argv[1], sys.argv[2]
    m, done = dequantize(onnx.load(src))
    onnx.save(m, dst)
    print(f"dequantized {done} weight tensors -> {dst}")


if __name__ == "__main__":
    main()
