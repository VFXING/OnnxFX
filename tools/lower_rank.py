"""Rewrite MatMul nodes with an input of more than 4 dimensions as 3-D MatMuls, for DirectML.

    python tools/lower_rank.py in.onnx out.onnx

DirectML handles MatMul on tensors of up to 4 dimensions; a model that multiplies a 2-D matrix by a
5-D tensor (LaMa's Fourier units do) fails there with "The parameter is incorrect". When one side is
a 2-D matrix, the same product can be taken on the other side flattened to 3-D and reshaped back:

    A[M,K] x B[..., K, N]  ->  Reshape(A x Reshape(B, [-1, K, N]), [..., M, N])
    A[..., M, K] x B[K,N]  ->  Reshape(Reshape(A, [-1, K]) x B, [..., M, N])

The results are identical. Other MatMuls are left alone. Needs shape information, so it runs ONNX
shape inference first (fixing free batch dimensions at 1 for that).
"""
import sys

import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference
import numpy as np


def ranks(m):
    probe = onnx.ModelProto()
    probe.CopyFrom(m)
    for i in probe.graph.input:
        for d in i.type.tensor_type.shape.dim:
            if d.dim_param and not d.HasField("dim_value"):
                d.dim_value = 1
    probe = shape_inference.infer_shapes(probe)
    r = {v.name: len(v.type.tensor_type.shape.dim) for v in list(probe.graph.value_info) + list(probe.graph.input) + list(probe.graph.output)
         if v.type.tensor_type.HasField("shape")}
    r.update({i.name: len(i.dims) for i in m.graph.initializer})
    return r


def lower_matmul_rank(m, limit=4):
    """Returns (model, number of MatMuls rewritten)."""
    g = m.graph
    rank = ranks(m)
    out, done = [], 0

    def const(name, values):
        g.initializer.append(numpy_helper.from_array(np.array(values, np.int64), name))
        return name

    for n in g.node:
        if n.op_type != "MatMul":
            out.append(n)
            continue
        a, b = n.input
        ra, rb = rank.get(a), rank.get(b)
        if ra is None or rb is None or max(ra, rb) <= limit or min(ra, rb) != 2:
            out.append(n)
            continue
        p = f"{n.name or n.output[0]}_lr"
        y = n.output[0]
        if ra == 2:  # A[M,K] x B[..., K, N]
            out += [helper.make_node("Shape", [b], [p + "_sb"]),
                    helper.make_node("Slice", [p + "_sb", const(p + "_m2", [-2]), const(p + "_big", [2 ** 31])], [p + "_kn"]),
                    helper.make_node("Concat", [const(p + "_m1", [-1]), p + "_kn"], [p + "_b3shape"], axis=0),
                    helper.make_node("Reshape", [b, p + "_b3shape"], [p + "_b3"]),
                    helper.make_node("MatMul", [a, p + "_b3"], [p + "_y3"]),
                    helper.make_node("Shape", [a], [p + "_sa"]),
                    helper.make_node("Slice", [p + "_sa", const(p + "_z", [0]), const(p + "_one", [1])], [p + "_mdim"]),
                    helper.make_node("Slice", [p + "_sb", const(p + "_z2", [0]), const(p + "_m2b", [-2])], [p + "_lead"]),
                    helper.make_node("Slice", [p + "_sb", const(p + "_m1b", [-1]), const(p + "_big2", [2 ** 31])], [p + "_ndim"]),
                    helper.make_node("Concat", [p + "_lead", p + "_mdim", p + "_ndim"], [p + "_yshape"], axis=0),
                    helper.make_node("Reshape", [p + "_y3", p + "_yshape"], [y])]
        else:  # A[..., M, K] x B[K, N]
            out += [helper.make_node("Shape", [a], [p + "_sa"]),
                    helper.make_node("Slice", [p + "_sa", const(p + "_m1", [-1]), const(p + "_big", [2 ** 31])], [p + "_k"]),
                    helper.make_node("Concat", [const(p + "_m1c", [-1]), p + "_k"], [p + "_a2shape"], axis=0),
                    helper.make_node("Reshape", [a, p + "_a2shape"], [p + "_a2"]),
                    helper.make_node("MatMul", [p + "_a2", b], [p + "_y2"]),
                    helper.make_node("Shape", [b], [p + "_sb"]),
                    helper.make_node("Slice", [p + "_sb", const(p + "_one", [1]), const(p + "_two", [2])], [p + "_ndim"]),
                    helper.make_node("Slice", [p + "_sa", const(p + "_z", [0]), const(p + "_m1d", [-1])], [p + "_lead"]),
                    helper.make_node("Concat", [p + "_lead", p + "_ndim"], [p + "_yshape"], axis=0),
                    helper.make_node("Reshape", [p + "_y2", p + "_yshape"], [y])]
        done += 1
    del g.node[:]
    g.node.extend(out)
    return m, done


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    m = onnx.load(sys.argv[1])
    m, n = lower_matmul_rank(m)
    onnx.save(m, sys.argv[2])
    print(f"{n} MatMul nodes rewritten -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
