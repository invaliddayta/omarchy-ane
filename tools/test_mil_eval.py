#!/usr/bin/env python3
"""Self-test for tools/mil_eval.py pure functions.

split_top bracket-aware splitting, literal scalars/tensors/BLOBFILE,
run_op semantics for every supported op, and parse_mil+run_mil end to end
with the post() rounding hook. Host-run (numpy).
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mil_eval", REPO / "tools/mil_eval.py")
me = importlib.util.module_from_spec(spec)
spec.loader.exec_module(me)

MIL = """program(1.0)
{
    func main<ios16>(tensor<fp16, [2, 2]> x, tensor<fp16, [2]> b) {
        fp16 c = const()[val = tensor<fp16, [2, 2]>([[1.0, 2.0], [3.0, 4.0]])];
        fp16 w = const()[val = tensor<fp16, [2]>(BLOBFILE(path = string("weights.bin"), offset = uint64(0)))];
        fp16 y = add(x = x, y = c)[];
        fp16 z = mul(x = y, y = w)[];
        fp16 t = matmul(x = y, y = z, transpose_x = bool(true), transpose_y = bool(false))[];
        fp16 r = reshape(x = z, shape = (int32(4)))[];
        fp16 s = sigmoid(x = r)[];
        fp16 sm = softmax(x = y, axis = int32(-1))[];
        fp16 cs = concat(values = (y, z), axis = int32(0), interleave = bool(false))[];
        fp16 rs = reduce_sum(x = cs, axes = (int32(0)), keep_dims = bool(true))[];
        fp16 rn = reduce_l2_norm(x = y, axes = (int32(1)), keep_dims = bool(false))[];
        fp16 sl = slice_by_size(x = y, begin = (int32(0), int32(0)), size = (int32(1), int32(-1)))[];
    } -> (z, t, sm, rs, rn, sl)
}
"""


def main():
    fails = []

    def check(name, cond):
        if not cond:
            fails.append(name)
            print("FAIL", name)
        else:
            print("ok  ", name)

    check("split_top flat", me.split_top("a, b, c") == ["a", "b", "c"])
    check("split_top nested", me.split_top("a, (b, c), [d, e], f") == ["a", "(b, c)", "[d, e]", "f"])
    check("split_top tensor", me.split_top("tensor<fp16, [2, 2]> x, tensor<fp16, [1]> y")
          == ["tensor<fp16, [2, 2]> x", "tensor<fp16, [1]> y"])

    env = {"n": 42.0}
    check("literal env", me.literal("n", env, None) == 42.0)
    check("literal bool", me.literal("bool(true)", env, None) is True
          and me.literal("bool(false)", env, None) is False)
    check("literal fp32", me.literal("fp32(1.5)", env, None) == 1.5)
    check("literal fp16 hex", me.literal("fp16(0x1.0p-1)", env, None) == 0.5)
    check("literal int32", me.literal("int32(-7)", env, None) == -7)
    check("literal string", me.literal('string("hi")', env, None) == "hi")
    check("literal tuple", me.literal("(int32(1), int32(2))", env, None) == [1, 2])
    t = me.literal("tensor<fp16, [2]>([1.0, 0.5])", env, None)
    check("literal tensor", np.array_equal(t, np.array([1.0, 0.5])))
    ti = me.literal("tensor<int32, [2]>([3, 4])", env, None)
    check("literal int tensor", np.array_equal(ti, np.array([3, 4])))
    try:
        me.literal("???", env, None)
        check("literal unknown refuse", False)
    except ValueError:
        check("literal unknown refuse", True)

    check("run_op unary silu", abs(me.run_op("silu", {"x": np.array([0.0])})[0]) < 1e-9)
    check("run_op sigmoid", abs(me.run_op("sigmoid", {"x": np.array([0.0])})[0] - 0.5) < 1e-9)
    check("run_op relu", me.run_op("relu", {"x": np.array([-1.0, 2.0])}).tolist() == [0.0, 2.0])
    check("run_op add", me.run_op("add", {"x": np.array([1]), "y": np.array([2])})[0] == 3)
    check("run_op real_div", me.run_op("real_div", {"x": np.array([1.0]), "y": np.array([4.0])})[0] == 0.25)
    check("run_op matmul", np.array_equal(
        me.run_op("matmul", {"x": np.eye(2), "y": np.array([[1, 2], [3, 4]]),
                             "transpose_x": False, "transpose_y": False}),
        np.array([[1, 2], [3, 4]])))
    check("run_op matmul transpose", np.array_equal(
        me.run_op("matmul", {"x": np.array([[1, 3], [2, 4]]), "y": np.eye(2),
                             "transpose_x": True, "transpose_y": False}),
        np.array([[1, 2], [3, 4]])))
    check("run_op reshape", me.run_op("reshape", {"x": np.arange(4), "shape": [2, 2]}).shape == (2, 2))
    check("run_op transpose", np.array_equal(
        me.run_op("transpose", {"x": np.array([[1, 2], [3, 4]]), "perm": [1, 0]}),
        np.array([[1, 3], [2, 4]])))
    check("run_op reduce_sum", me.run_op("reduce_sum", {"x": np.array([[1, 2], [3, 4]]),
          "axes": [0], "keep_dims": True}).tolist() == [[4, 6]])
    check("run_op reduce_l2", me.run_op("reduce_l2_norm", {"x": np.array([[3.0, 4.0]]),
          "axes": [1], "keep_dims": False}).tolist() == [5.0])
    check("run_op slice -1", np.array_equal(
        me.run_op("slice_by_size", {"x": np.array([[1, 2], [3, 4]]), "begin": [0, 0], "size": [1, -1]}),
        np.array([[1, 2]])))
    check("run_op concat", me.run_op("concat", {"values": [np.array([1]), np.array([2])],
          "axis": 0, "interleave": False}).tolist() == [1, 2])
    sm = me.run_op("softmax", {"x": np.array([[1.0, 1.0]]), "axis": -1})
    check("run_op softmax", np.allclose(sm, [[0.5, 0.5]]))
    try:
        me.run_op("fft", {"x": np.array([1])})
        check("run_op unknown refuse", False)
    except ValueError:
        check("run_op unknown refuse", True)

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "weights.bin").write_bytes(b"\0" * 64 + np.array([0.5, 2.0], np.float16).tobytes())
        (d / "model.mil").write_text(MIL)
        shapes, consts, ops, returns = me.parse_mil(d / "model.mil")
        check("parse shapes", shapes == {"x": [2, 2], "b": [2]})
        check("parse const tensor", np.array_equal(consts["c"], np.array([[1, 2], [3, 4]])))
        check("parse blobfile", np.array_equal(consts["w"], np.array([0.5, 2.0])))
        check("parse ops", len(ops) == 10 and ops[0][1] == "add")
        check("parse returns", returns == ["z", "t", "sm", "rs", "rn", "sl"])

        program = (shapes, consts, ops, returns)
        out = me.run_mil(program, {"x": np.ones((2, 2)), "b": np.zeros(2)})
        y = np.array([[2, 3], [4, 5]])
        z = y * np.array([0.5, 2.0])
        check("run_mil z", np.allclose(out["z"], z))
        check("run_mil t", np.allclose(out["t"], y.T @ z))
        check("run_mil softmax", np.allclose(out["sm"].sum(-1), 1.0))
        check("run_mil reduce", out["rs"].shape == (1, 2)
              and out["rn"].tolist() == list(np.sqrt((y ** 2).sum(1))))
        check("run_mil slice", np.array_equal(out["sl"], y[:1, :]))

        posts = []
        out2 = me.run_mil(program, {"x": np.ones((2, 2)), "b": np.zeros(2)},
                          post=lambda op, v, consts: posts.append((op, consts)) or v)
        check("post hook fires", len(posts) == 10)
        check("post const args", posts[0] == ("add", {"y"}))
        check("post const arg mul", posts[1] == ("mul", {"y"}))
        check("post passthrough", np.allclose(out2["z"], out["z"]))

    if fails:
        print(f"{len(fails)} FAILURES")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
