"""Writes Tests/Support/TinyWeights.h: small files as PyTorch and safetensors make them, three that must be refused, and a graph whose weights
lie beside it.   python ML/tools/make_tiny_weights.py   (needs PyTorch and onnx)"""
import collections, io, json, struct, zipfile
from pathlib import Path
import torch


def archive(pickle, root="archive"):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_STORED) as z:
        z.writestr(f"{root}/data.pkl", pickle)
        z.writestr(f"{root}/version", "3\n")
    return b.getvalue()


def graph():
    """y = w (x + b): w (2, 3) and b (one number) are read from tiny.weights, "columns" is a size that the caller chooses."""
    import onnx
    from onnx import TensorProto, helper
    def outside(name, shape, at):
        n = 1
        for s in shape:
            n *= s
        t = TensorProto(name=name, data_type=TensorProto.FLOAT, dims=shape, data_location=TensorProto.EXTERNAL)
        for k, v in (("location", "tiny.weights"), ("offset", str(at)), ("length", str(4 * n))):
            e = t.external_data.add(); e.key, e.value = k, v
        return t
    nodes = [helper.make_node("Add", ["x", "b"], ["s"]), helper.make_node("MatMul", ["w", "s"], ["y"])]
    g = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, "columns"])], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, "columns"])],
                          [outside("w", [2, 3], 0), outside("b", [1], 64)])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    return m.SerializeToString()


def parrot():
    """Stand-ins for the three graphs of the scribe (zvista/scribe_graphs.py): of the same shapes, without weights. The ear hears how loud the window is; the hand says a text by heart, one of two,
    whichever fits what the ear has heard, and it knows how far it is only from its memory. Where it looks for a piece: half a second for each."""
    import numpy as np
    from onnx import TensorProto as T, helper as h, numpy_helper as n
    value = lambda name, shape, kind=T.FLOAT: h.make_tensor_value_info(name, kind, shape); const = lambda name, a: n.from_array(np.array(a), name)
    def model(nodes, name, given, got, own): return h.make_model(h.make_graph(nodes, name, given, got, own), opset_imports=[h.make_opsetid("", 17)], ir_version=8).SerializeToString()
    ear = model([h.make_node("ReduceMean", ["mel"], ["m"], axes=[1, 2], keepdims=1), h.make_node("Expand", ["m", "size"], ["heard"])], "ear", [value("mel", [1, 128, 3000])], [value("heard", [1, 1500, 1280])], [const("size", np.array([1, 1500, 1280], np.int64))])
    names = [f"{k}{i}" for i in range(32) for k in "kv"]; loud = [v.upper() for v in names]; past, asked = [1, 20, 228, 64], [1, 20, 1500, 64]
    opening = model([h.make_node("Reshape", ["heard", "cut"], ["r"]), h.make_node("Transpose", ["r"], ["t"], perm=[0, 2, 1, 3]), *(h.make_node("Identity", ["t"], [v]) for v in loud)], "opening", [value("heard", [1, 1500, 1280])], [value(v, asked) for v in loud], [const("cut", np.array([1, 1500, 20, 64], np.int64))])
    # what it says after each piece that it is told: the language, nothing of use, a mark of time, words, a mark, the end. Pieces: a letter is its byte; 256 "ci", 257 "ao", 258 "ciao", 259 " ciao"
    first = [50260, 50260, 50365, 259, 32, 110, 111, 50400, 50257]; second = [50260, 50260, 50365, 32, 115, 0xC3, 0xAC, 50400, 50257]  # Italian: " ciao no" and, where it is mostly quiet, " s\u00ec"
    say = np.array([first + [50257] * (228 - len(first)), second + [50257] * (228 - len(second))], np.int64)
    nodes = [h.make_node("Slice", ["k0", "o", "i", "all"], ["c"]), h.make_node("Reshape", ["c", "one"], ["count"]), h.make_node("Cast", ["count"], ["at"], to=T.INT64), h.make_node("Slice", ["K0", "o", "i", "all"], ["l"]), h.make_node("Reshape", ["l", "one"], ["level"]), h.make_node("Less", ["level", "edge"], ["soft"]), h.make_node("Cast", ["soft"], ["which"], to=T.INT64),
             h.make_node("Gather", ["say", "which"], ["row"], axis=0), h.make_node("Gather", ["row", "at"], ["p"], axis=1), h.make_node("Reshape", ["p", "one"], ["next_piece"]), h.make_node("OneHot", ["next_piece", "pieces", "likely"], ["next"], axis=-1),
             h.make_node("Mul", ["at", "far"], ["there"]), h.make_node("OneHot", ["there", "moments", "seen"], ["look"], axis=-1), h.make_node("Add", ["k0", "step"], ["new_k0"]), *(h.make_node("Identity", [v], [f"new_{v}"]) for v in (names + loud)[1:])]
    own = [const("say", say), const("o", np.zeros(4, np.int64)), const("i", np.ones(4, np.int64)), const("all", np.arange(4)), const("one", np.array([1], np.int64)), const("edge", np.array([0.0], np.float32)), const("pieces", np.array(51866, np.int64)), const("likely", np.array([0, 30], np.float32)),
           const("far", np.array([25], np.int64)), const("moments", np.array(1500, np.int64)), const("seen", np.array([0.0001, 1], np.float32)), const("step", np.array(1, np.float32))]
    own[3] = const("all", np.arange(4).astype(np.int64)); hand = model(nodes, "hand", [value("piece", [1, 1], T.INT64), value("place", [1, 1], T.INT64), *(value(v, past) for v in names), *(value(v, asked) for v in loud)], [value("next", [1, 51866]), value("look", [1, 1500]), *(value(f"new_{v}", past) for v in names), *(value(f"new_{v}", asked) for v in loud)], own); return ear, opening, hand


def echo():
    """Stand-ins for the networks of the natural engine at work live (zvista/live_graphs.py), of the same shapes, without weights: the ear says how loud it is, the walk goes to what it says (or, for the
    twin that mends, to what is seen), and the vocoder makes a hum of that loudness. So what comes out must be as loud as what went in, at the same place. Where it is loud the pitch is 179 Hz, or an octave
    more where the highs are louder than the lows."""
    import numpy as np
    from onnx import TensorProto as T, helper as h, numpy_helper as n
    value = lambda name, shape, kind=T.FLOAT: h.make_tensor_value_info(name, kind, shape); const = lambda name, a, kind=np.float32: n.from_array(np.array(a, kind), name); ints = lambda name, a: const(name, a, np.int64); N = h.make_node
    def model(nodes, name, given, got, own): return h.make_model(h.make_graph(nodes, name, given, got, own), opset_imports=[h.make_opsetid("", 17)], ir_version=8).SerializeToString()
    out = {}
    out["Ear"] = model([N("Slice", ["mel", "o", "e", "two", "s"], ["half"]), N("ReduceMean", ["half"], ["m"], axes=[1], keepdims=1), N("Transpose", ["m"], ["r"], perm=[0, 2, 1]), N("Expand", ["r", "size"], ["words"])], "ear", [value("mel", [1, 80, 3000])], [value("words", [1, 1500, 768])],
                       [ints("o", [0]), ints("e", [3000]), ints("two", [2]), ints("s", [2]), ints("size", [1, 1500, 768])])
    out["Guide"] = model([N("Unsqueeze", ["notes", "last"], ["f"]), N("Mul", ["f", "small"], ["g"]), N("Slice", ["words", "o", "e", "last"], ["w"]), N("Concat", ["w", "g"], ["said"], axis=2)], "guide", [value("words", [1, "frames", 768]), value("notes", [1, "frames"])], [value("said", [1, "frames", 768])],
                         [ints("last", [2]), const("small", 1 / 254), ints("o", [0]), ints("e", [767])])
    out["Pitch"] = model([N("Slice", ["mel", "o", "h", "one"], ["low"]), N("Slice", ["mel", "h", "e", "one"], ["high"]), N("ReduceMean", ["low"], ["l"], axes=[1], keepdims=0), N("ReduceMean", ["high"], ["u"], axes=[1], keepdims=0), N("Greater", ["u", "l"], ["bright"]), N("Max", ["l", "u"], ["m"]),
                          N("Greater", ["m", "least"], ["there"]), N("Cast", ["there"], ["on"], to=T.FLOAT), N("Where", ["bright", "above", "below"], ["bin"]), N("OneHot", ["bin", "bins", "likely"], ["y"], axis=-1), N("Unsqueeze", ["on", "two"], ["k"]), N("Mul", ["y", "k"], ["likelihood"])], "pitch",
                         [value("mel", [1, 128, "frames"])], [value("likelihood", [1, "frames", 360])], [ints("o", [0]), ints("h", [64]), ints("e", [128]), ints("one", [1]), ints("two", [2]), const("least", -5.0), ints("above", 210), ints("below", 150), ints("bins", 360), const("likely", [0, 0.9])])
    out["Who"] = model([N("ReduceMean", ["bank"], ["m"], axes=[1, 2], keepdims=1), N("Reshape", ["m", "one"], ["r"]), N("Expand", ["r", "size"], ["who"])], "who", [value("bank", [1, "frames", 80])], [value("who", [1, 192])], [ints("one", [1, 1]), ints("size", [1, 192])])
    out["Sound"] = model([N("Slice", ["mel", "o", "e", "one"], ["band"]), N("Exp", ["band"], ["loud"]), N("Transpose", ["loud"], ["r"], perm=[0, 2, 1]), N("Mul", ["r", "wave"], ["y"]), N("Reshape", ["y", "flat"], ["sound"])], "sound", [value("mel", [1, 128, "frames"])], [value("sound", [1, "samples"])],
                         [ints("o", [0]), ints("e", [1]), ints("one", [1]), const("wave", 0.5 * np.sin(2 * np.pi * 4 * np.arange(512) / 512)[None, None]), ints("flat", [1, -1])])
    names = [f"{k}{i}" for i in range(17) for k in "kv"]; all_ = [1, 12, 947, 64]
    def walk(rows, seen, memory):
        given = [value("x", [1, rows, 128]), value("known", [1, rows, 128]), value("said", [1, rows, 768]), value("voice", [1, 192]), value("t", [1, 1]), value("seen", [1, rows + 4, seen]), *([value("filled", [1, 1])] if memory else [])]
        what = [N("Slice", ["seen", "in", "till", "one"], ["there"]), N("ReduceMean", ["there"], ["v"], axes=[2], keepdims=1)] if seen == 128 else [N("Slice", ["said", "zero", "single", "two"], ["v"]), N("Identity", ["seen"], ["unused"])]
        nodes = [*what, N("Mul", ["v", "slope"], ["w"]), N("Sub", ["w", "x"], ["far"]), N("Sub", ["whole", "t"], ["left"]), N("Max", ["left", "least"], ["time"]), N("Div", ["far", "time"], ["way"])]
        if memory: nodes += [N("Identity", [k], [f"new_{k}"]) for k in names]
        else: nodes += [N("ConstantOfShape", ["memory"], [f"new_{k}"], value=h.make_tensor("v", T.FLOAT16, [1], [0])) for k in names]
        return model(nodes, "walk", given + ([value(k, all_, T.FLOAT16) for k in names] if memory else []), [value("way", [1, rows, 128])] + [value(f"new_{k}", all_, T.FLOAT16) for k in names],
                     [ints("in", [2]), ints("till", [rows + 2]), ints("one", [1]), ints("zero", [0]), ints("single", [1]), ints("two", [2]), const("slope", 3.0), const("whole", 1.0), const("least", 1e-3), *([] if memory else [ints("memory", all_)])])
    def quick(n):
        mine = [f"{k}{i}" for i in range(12) for k in "kv"]; past = [1, 12, 500, 64]  # what it hears of its value i lies in frame 2 i + 2
        return model([N("Slice", ["look", "o", "e", "two", "s"], ["half"]), N("ReduceMean", ["half"], ["m"], axes=[1], keepdims=1), N("Transpose", ["m"], ["r"], perm=[0, 2, 1]), N("Expand", ["r", "size"], ["said"]), *(N("Identity", [k], [f"new_{k}"]) for k in mine)], "quick",
                     [value("look", [1, 80, 2 * n + 3]), value("place", [1, 1]), value("filled", [1, 1]), *(value(k, past, T.FLOAT16) for k in mine)], [value("said", [1, n, 768]), *(value(f"new_{k}", past, T.FLOAT16) for k in mine)],
                     [ints("o", [2]), ints("e", [2 * n + 2]), ints("two", [2]), ints("s", [2]), ints("size", [1, n, 768])])
    out["Quick"], out["QuickShort"] = quick(20), quick(11)
    # the ear with the text in its hand: it says nothing but how many letters it has been given, in hundreds
    out["Told"] = model([N("Greater", ["code", "zero"], ["some"]), N("Cast", ["some"], ["one"], to=T.FLOAT), N("ReduceSum", ["one"], ["count"], keepdims=1), N("Mul", ["count", "small"], ["c"]), N("Reshape", ["c", "flat"], ["r"]), N("Expand", ["r", "size"], ["words"]), *(N("Identity", [k], [f"unused_{k}"]) for k in ("mel", "when", "last", "sure"))], "told",
                        [value("mel", [1, 80, 3000]), *(value(k, [1, 640]) for k in ("code", "when", "last", "sure"))], [value("words", [1, 1500, 768])], [const("zero", 0.0), const("small", 0.01), ints("flat", [1, 1, 1]), ints("size", [1, 1500, 768])])
    for name, seen in (("Live", 51), ("Mend", 128)):
        out[name] = walk(775, seen, False); out[name + "Long"] = walk(36, seen, True); out[name + "Short"] = walk(20, seen, True)
    return out


def rvc():
    """Stand-ins for what a voice of RVC works with (zvista/rvc.py, zvista/pitches.py), of the same shapes, without weights: the ear says how loud it is every 20 ms, the words pass that on without any chance, and the voice
    (48 kHz) lays it on the sine that it is given. FCPE hears 180 Hz all the time."""
    import numpy as np
    from onnx import TensorProto as T, helper as h, numpy_helper as n
    value = lambda name, shape: h.make_tensor_value_info(name, T.FLOAT, shape); const = lambda name, a, kind=np.float32: n.from_array(np.array(a, kind), name); ints = lambda name, a: const(name, a, np.int64); N = h.make_node
    def model(nodes, name, given, got, own): return h.make_model(h.make_graph(nodes, name, given, got, own), opset_imports=[h.make_opsetid("", 17)], ir_version=8).SerializeToString()
    likely = np.full((1, 1, 360), 1e-4, np.float32); likely[0, 0, round(359 * np.log2(180 / 32.7) / np.log2(1975.5 / 32.7))] = 0.9
    return dict(
        Ear=model([N("Unsqueeze", ["sound", "one"], ["s"]), N("Abs", ["s"], ["a"]), N("AveragePool", ["a"], ["p"], kernel_shape=[400], strides=[320]), N("Transpose", ["p"], ["r"], perm=[0, 2, 1]), N("Tile", ["r", "wide"], ["phones"])], "ear", [value("sound", [1, "samples"])], [value("phones", [1, "vectors", 768])], [ints("one", [1]), ints("wide", [1, 1, 768])]),
        Fcpe=model([N("ReduceMean", ["mel"], ["m"], axes=[2], keepdims=1), N("Mul", ["m", "zero"], ["z"]), N("Add", ["z", "row"], ["pitch"])], "fcpe", [value("mel", [1, "frames", 128])], [value("pitch", [1, "frames", 360])], [const("zero", 0.0), const("row", likely)]),
        Words=model([N("Slice", ["phone", "o", "e", "two"], ["l"]), N("Transpose", ["l"], ["r"], perm=[0, 2, 1]), N("Tile", ["r", "wide"], ["mean"]), N("Mul", ["mean", "zero"], ["z"]), N("Add", ["z", "small"], ["spread"]), N("Concat", ["mean", "spread"], ["told"], axis=1), N("Identity", ["pitch"], ["unused"])], "words",
                    [value("phone", [1, "frames", 768]), value("pitch", [1, "frames"])], [value("told", [1, 384, "frames"])], [ints("o", [0]), ints("e", [1]), ints("two", [2]), ints("wide", [1, 192, 1]), const("zero", 0.0), const("small", -20.0)]),
        Sound=model([N("Slice", ["z", "o", "e", "one"], ["l"]), N("Transpose", ["l"], ["r"], perm=[0, 2, 1]), N("Reshape", ["source", "rows"], ["s"]), N("Mul", ["s", "r"], ["y"]), N("Mul", ["y", "ten"], ["loud"]), N("Reshape", ["loud", "flat"], ["sound"]), N("Identity", ["who"], ["unused"])], "sound",
                    [value("z", [1, 192, "frames"]), value("who", [1, 256]), value("source", [1, 1, "samples"])], [value("sound", [1, "samples"])], [ints("o", [0]), ints("e", [1]), ints("one", [1]), ints("rows", [1, -1, 480]), const("ten", 10.0), ints("flat", [1, -1])]))


def main():
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 4
    model = dict(weight=collections.OrderedDict(a=a, half=torch.tensor([1.5, -2.0, 6.0e-8, float("inf")]).half(), turned=a.T, inner=a[:, 1:], whole=torch.tensor([3, -7]), one=torch.tensor(2.5, dtype=torch.float64), brain=torch.tensor([0.5, -3.0], dtype=torch.bfloat16),
                                             learnt=torch.nn.Parameter(torch.tensor([9.0])), empty=torch.zeros(0, 4)),
                 config=[1025, 32, [3, 7, 11]], sr="48k", f0=1, rate=0.25, info="200epoch", nothing=None, yes=True)
    b = io.BytesIO(); torch.save(model, b)
    old = io.BytesIO(); torch.save(model, old, _use_new_zipfile_serialization=False)
    head = json.dumps({"__metadata__": {"format": "pt"}, "x.weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}, "y": {"dtype": "I64", "shape": [2], "data_offsets": [24, 40]}, "z": {"dtype": "F16", "shape": [], "data_offsets": [40, 42]}}).encode()
    head += b" " * (-len(head) % 8)
    safe = struct.pack("<Q", len(head)) + head + a.numpy().tobytes() + struct.pack("<2q", 3, -7) + torch.tensor(1.5).half().numpy().tobytes()
    evil = archive(b"\x80\x02cos\nsystem\nq\x00X\x04\x00\x00\x00calcq\x01\x85q\x02Rq\x03.")
    laughs = b"\x80\x02]q\x00" + b"".join(b"]q" + bytes([i + 1]) + b"(" + (b"h" + bytes([i])) * 10 + b"e" for i in range(20)) + b"."
    out = ['#pragma once', '', '// Written by ML/tools/make_tiny_weights.py. Do not edit.', '', '#include <cstdint>', '#include <vector>', '', 'namespace zygote::test::tiny', '{']
    for name, data, what in (("torchArchive", b.getvalue(), "torch.save of tables, lists, texts and tensors of many kinds"), ("oldTorch", old.getvalue()[:400], "the format before PyTorch 1.6"), ("safe", safe, "safetensors"),
                             ("evil", evil, "a pickle that starts a program"), ("laughs", archive(laughs), "ten lists of ten lists of ten lists ..."), ("graph", graph(), "an ONNX graph, y = w (x + b), its weights in tiny.weights"), *((f"echo{k}", v, "a stand-in for a network of the live engine: echo() in the script") for k, v in echo().items()), *((f"rvc{k}", v, "a stand-in for a network of a voice of RVC: rvc() in the script") for k, v in rvc().items()), *zip(("parrotEar", "parrotOpening", "parrotHand"), parrot(), ("the scribe's ear, of the right shape and without weights", "what the hand asks of it", "a hand that says a text by heart"))):
        rows = [", ".join(str(v) for v in data[k: k + 32]) for k in range(0, len(data), 32)]
        out += [f"/** {what} */", f"inline const std::vector<std::uint8_t> {name} {{", *(f"    {r}," for r in rows), "};"]
    Path(__file__).resolve().parents[2].joinpath("Tests/Support/TinyWeights.h").write_text("\n".join(out + ["} // namespace zygote::test::tiny", ""]), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
