"""Turn quantized weights (QDQ: DequantizeLinear on stored int8/int32 tensors) back into float32.

    python tools/dequantize_weights.py in.onnx out.onnx

Some exports store weights as int8 with a DequantizeLinear node in front of every Conv. DirectML
runs them, but ONNX Runtime's CPU code rejects some of them (for example a per-tensor bias with a
block_size attribute), so the effect would fail on PCs without a usable GPU. This computes each
dequantized weight once, stores it as float32, and removes those nodes. Quantize/Dequantize pairs
on activations are left alone (strip_activation_qdq removes them too: prepare_model.py step "float").
The model gets larger (int8 -> float32) and gives the same results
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


PASS_THROUGH = {"Reshape", "Transpose", "Concat", "Resize", "Squeeze", "Unsqueeze", "Flatten", "MaxPool", "Identity", "Slice",
                "Split", "Pad", "DepthToSpace", "SpaceToDepth", "Gather", "Expand", "Tile"}


def strip_activation_qdq(m):
    """Removes the quantization of activations: each QuantizeLinear whose value reaches only
    DequantizeLinear nodes, directly or through ops that do not care about the element type (Reshape,
    Concat, Resize, ...), goes, and so do those DequantizeLinear nodes; the float value flows through.
    With dequantize() first, a QDQ-quantized model becomes a float32 one. Returns (model, regions)."""
    g = m.graph
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    outputs = {o.name for o in g.output}
    replace, drop, regions, retyped = {}, set(), 0, set()
    for q in g.node:
        if q.op_type != "QuantizeLinear" or id(q) in drop:
            continue
        # walk forward from the Q through pass-through ops; every path must end at a DQ
        dqs, mids, stack, ok = [], [], [q.output[0]], True
        seen = set()
        while stack and ok:
            t = stack.pop()
            if t in seen:
                continue
            seen.add(t)
            if t in outputs:
                ok = False
                break
            for c in consumers.get(t, []):
                if c.op_type == "DequantizeLinear" and c.input[0] == t:
                    dqs.append(c)
                elif c.op_type in PASS_THROUGH and c.input and c.input[0] == t or c.op_type == "Concat":
                    if c.op_type == "Concat":  # every input of the Concat must be quantized the same way
                        if any(i != t and not producer_is_q_region(i, g) for i in c.input):
                            ok = False
                            break
                    mids.append(c)
                    stack.extend(c.output)
                else:
                    ok = False
                    break
        if not ok or not dqs:
            continue
        regions += 1
        drop.add(id(q))
        replace[q.output[0]] = q.input[0]
        for d in dqs:
            drop.add(id(d))
            replace[d.output[0]] = d.input[0]
        for c in mids:
            retyped.update(c.output)
    keep = [n for n in g.node if id(n) not in drop]
    for n in keep:
        for k, i in enumerate(n.input):
            while i in replace:
                i = replace[i]
            n.input[k] = i
    extra = []
    for o in g.output:  # a graph output that came from a removed DQ keeps its name through an Identity
        if o.name in replace:
            src = o.name
            while src in replace:
                src = replace[src]
            extra.append(onnx.helper.make_node("Identity", [src], [o.name]))
    del g.node[:]
    g.node.extend(keep + extra)
    gone = set(replace) | retyped  # their recorded int8 types no longer hold
    vi = [v for v in g.value_info if v.name not in gone]
    del g.value_info[:]
    g.value_info.extend(vi)
    return m, regions


def producer_is_q_region(name, g):
    """True if the tensor comes from a QuantizeLinear, directly or through pass-through ops."""
    producer = {o: n for n in g.node for o in n.output}
    n = producer.get(name)
    while n is not None and n.op_type in PASS_THROUGH:
        n = producer.get(n.input[0])
    return n is not None and n.op_type == "QuantizeLinear"


def main():
    src, dst = sys.argv[1], sys.argv[2]
    m, done = dequantize(onnx.load(src))
    onnx.save(m, dst)
    print(f"dequantized {done} weight tensors -> {dst}")


if __name__ == "__main__":
    main()
