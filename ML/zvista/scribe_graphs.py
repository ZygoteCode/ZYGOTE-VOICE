"""Whisper large v3 for the plug-in: three graphs without their weights, and the tables that say which number of OpenAI's official file belongs where (as graphs.py does for the other networks).

  scribe_ear    the spectrogram of half a minute (1, 128, 3000) -> what is heard (1, 1500, 1280)
  scribe_open   what is heard -> what each of the 32 layers of the writing half asks of it, a key and a value (1, 20, 1500, 64): once for a window
  scribe_hand   one piece of text and its place -> how likely every piece is that may come next, where in the sound it looks for it, and its memory with this piece in it. The memory has a fixed size,
                so that a card can plan the graph once: 64 arrays of the text so far and the 64 of scribe_open, which it hands on as they are, so that they need to travel to the card only once

  scribe.words  the pieces of text as bytes, which of them it never writes (silence and noise signs, digits), the table of byte pairs (Speller), and the languages

    python -m zvista.scribe_graphs            (inside ML/; 5 GB of the card, ten of memory; three minutes)"""
import copy, struct, sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import data, graphs, scribe, vocoder, whisper

Z, ROOM = scribe.LARGE, scribe.MOST + 4
OUT, WORK = graphs.OUT, data.audio.ROOT / "ML/exports"
FILE = dict(file="model.safetensors", page="https://huggingface.co/openai/whisper-large-v3", url="https://huggingface.co/openai/whisper-large-v3/resolve/main/model.safetensors", bytes=3087130976,
            sha256="a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95", licence="Apache-2.0")
HEADS = Z.heads
cut = lambda y: y.unflatten(2, (HEADS, -1)).transpose(1, 2)


class Hearing(nn.Module):
    def __init__(self): super().__init__(); self.net = whisper.load("encoder", "cpu", Z)

    def forward(self, mel):
        n = self.net; h = F.gelu(n.c2(F.gelu(n.c1(mel)))).transpose(1, 2) + n.where.weight
        for l in n.layers: h = l(h)
        return n.end(h)


class Opening(nn.Module):
    def __init__(self, hand): super().__init__(); self.keys, self.values = (nn.ModuleList(getattr(l.other, k) for l in hand.layers) for k in "kv")

    def forward(self, heard): return tuple(cut(m(heard)) for p in zip(self.keys, self.values) for m in p)


class Writing(nn.Module):
    def __init__(self, hand, eyes):
        super().__init__(); self.net, self.eyes = hand, eyes; self.register_buffer("steps", torch.arange(ROOM), persistent=False); size = Z.d // HEADS; self.small = size ** -0.5
        for l in hand.layers: l.other.k = l.other.v = None  # they are in Opening

    def forward(self, piece, place, *memory):
        """piece, place: (1, 1), whole numbers; memory: keys and values of what was written, (1, 20, ROOM, 64) each, then those of what was heard"""
        n = self.net; x = n.words(piece) + n.where(place); kind = x.dtype; here = (self.steps[None] == place).to(kind)[:, None, :, None]; shut = (self.steps[None] > place).to(kind)[:, None, None] * -1e4; new, look = [], 0
        for i, l in enumerate(n.layers):
            k, v, K, V = memory[2 * i], memory[2 * i + 1], memory[64 + 2 * i], memory[65 + 2 * i]; h = l.n1(x); k = k * (1 - here) + cut(l.own.k(h)) * here; v = v * (1 - here) + cut(l.own.v(h)) * here; new += [k, v]
            a = ((cut(l.own.q(h)) @ k.transpose(2, 3)) * self.small + shut).softmax(-1) @ v; x = x + l.own.o(a.transpose(1, 2).flatten(2)); a = ((cut(l.other.q(l.n3(x))) @ K.transpose(2, 3)) * self.small).softmax(-1)
            if mine := [e[1] for e in self.eyes if e[0] == i]: look = look + sum(a[:, m, 0] for m in mine) / len(self.eyes)
            x = x + l.other.o((a @ V).transpose(1, 2).flatten(2)); x = x + l.b(F.gelu(l.a(l.n2(x))))
        return (n.end(x)[:, 0] @ n.words.weight.T, look, *new, *(m + 0 for m in memory[64:]))


def widen(g):
    """The same graph for the processor: it reckons in 32 bits; the weights, which lie in the file with 16, are made numbers of 32 bits once, when the graph is opened"""
    import onnx
    from onnx import numpy_helper, TensorProto as T
    g = copy.deepcopy(g); big = []
    for i in g.graph.initializer:
        if i.data_type != T.FLOAT16: continue
        if i.data_location == T.EXTERNAL: big.append(i.name)
        else: a = numpy_helper.to_array(i).astype(np.float32); i.CopyFrom(numpy_helper.from_array(a, i.name))
    for n in g.graph.node:
        for k, v in enumerate(n.input):
            if v in big: n.input[k] = v + "_32"
        for a in n.attribute:
            if n.op_type == "Cast" and a.name == "to" and a.i == T.FLOAT16: a.i = T.FLOAT
            if a.name == "value" and a.t.data_type == T.FLOAT16: a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name))
    for v in [*g.graph.input, *g.graph.output]:
        if v.type.tensor_type.elem_type == T.FLOAT16: v.type.tensor_type.elem_type = T.FLOAT
    del g.graph.value_info[:]; [g.graph.node.insert(k, onnx.helper.make_node("Cast", [b], [b + "_32"], to=T.FLOAT)) for k, b in enumerate(big)]; return g


def fewer(g):
    """Constants that say the same are kept once: a trace writes them down anew at every use"""
    first, same, left = {}, {}, []
    for n in g.graph.node:
        if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value":
            v = n.attribute[0].t; k = v.data_type, tuple(v.dims), v.raw_data or v.SerializeToString()
            if k in first: same[n.output[0]] = first[k]; continue
            first[k] = n.output[0]
        left.append(n)
    ends = {o.name for o in g.graph.output}; assert not ends & set(same); left = [type(n).FromString(n.SerializeToString()) for n in left]
    for n in left:
        for k, v in enumerate(n.input):
            if v in same: n.input[k] = same[v]
    del g.graph.node[:]; g.graph.node.extend(left)


def make(name, net, x, given, got, tensors, out=None, weights=None):
    """out: where graphs and table go, if not into the plug-in. weights: the name of a file of weights that another graph has laid down already, in the same order"""
    import onnx
    from onnx import numpy_helper
    whole = WORK / f"{name}_whole.onnx"; net = net.eval().requires_grad_(False)
    with torch.no_grad(): torch.onnx.export(net, x, str(whole), input_names=given, output_names=got, opset_version=17, dynamo=False, do_constant_folding=False, training=torch.onnx.TrainingMode.PRESERVE)
    g = onnx.load(str(whole)); whole.unlink(); fewer(g); big = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer if int(np.prod(i.dims)) > graphs.SMALL and i.data_type == onnx.TensorProto.FLOAT16}; table, ours = graphs.recipes(tensors, {k: v.astype(np.float32) for k, v in big.items()})
    print(f"{name}: {len(big)} large tensors, {len(table)} of the official file, ours: {[(n, big[n].shape) for n in ours]}", flush=True); assert sum(big[n].size for n in ours) < 1e4, "a weight of others would lie in the graph"
    at, where = 0, {r["name"]: r for r in table}
    for i in g.graph.initializer:
        if r := where.get(i.name): size = 2 * int(np.prod(i.dims)); r["at"] = at; graphs.outside(i, at, size, weights or name, True); at += -(-size // 4096) * 4096
    for n in g.graph.node: n.ClearField("doc_string")
    g.producer_name = "ZYGOTE VOICE"; wide = widen(g); there = WORK / "large"; there.mkdir(parents=True, exist_ok=True)
    out = out or OUT
    for kind, v in ((".card.onnx", g), (".onnx", wide)):
        onnx.save(v, str(out / f"{name}{kind}"))
        if out != there: (there / f"{name}{kind}").write_bytes((out / f"{name}{kind}").read_bytes())
    if weights: assert (there / f"{weights}.weights").stat().st_size == at; print(f"{name}: graph {(out / f'{name}.onnx').stat().st_size / 1e3:.0f} KB"); return
    with open(there / f"{name}.weights", "wb") as f:
        for r in table: f.seek(r["at"]); f.write(np.ascontiguousarray(big[r["name"]], np.float16).tobytes())
        f.truncate(at)
    lines = ["zygote weights 1"] + [f"{k}\t{FILE[k]}" for k in ("file", "page", "url", "bytes", "sha256", "licence")] + [f"size\t{at}"] + [f"half\t{r['at']}\t{int(np.prod(r['shape']))}\t{r['tensors'][0]}" for r in table]
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8"); print(f"{name}: graph {(out / f'{name}.onnx').stat().st_size / 1e3:.0f} KB, weights {at / 1e6:.0f} MB", flush=True)


def vowel(seconds=3.0):
    """Something like a voice made of nothing but formulas, 16 kHz: the check starts from it (Source/Large/Scribe.cpp makes the same)"""
    t = np.arange(int(seconds * 16000)) / 16000; p = 2 * np.pi * (140 * t + 6 * np.sin(2 * np.pi * 0.7 * t)); return (0.2 * sum(np.sin(k * p) / k * np.exp(-((k * 140 - 700) / 900) ** 2) for k in range(1, 30)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def words(S):
    """scribe.words: what it needs to know about pieces of text"""
    out = b"zygote words 1\n" + struct.pack("<I", S.END)
    for i in range(S.END): b = bytes(S.byte[c] for c in S.names[i]); out += struct.pack("<B", len(b)) + b
    ids = {v: k for k, v in S.names.items()}; pairs = [(ids[a], ids[b]) for a, b in sorted(S.spell.rank, key=S.spell.rank.get)]; out += struct.pack("<I", len(pairs)) + np.array(pairs, "<u2").tobytes()
    never = S.never.cpu().numpy().copy(); out += struct.pack("<I", len(never)) + np.packbits(never, bitorder="little").tobytes(); names = sorted(S.tongues, key=S.tongues.get); assert [S.tongues[n] for n in names] == list(range(50259, 50259 + len(names))); text = " ".join(names).encode(); out += struct.pack("<I", len(text)) + text
    (OUT / "scribe.words").write_bytes(out); print(f"scribe.words: {len(out) / 1e3:.0f} KB, {len(pairs)} pairs, {int(never.sum())} pieces that it never writes, {len(names)} languages")


def main():
    S = scribe.Scribe(); words(S); H = S.hear([vowel()]); names = sorted(S.tongues, key=S.tongues.get); order = [list(S.tongues).index(n) for n in names]; want = S.tongue(H)[0].float().cpu().numpy()[order]; [want.astype(np.float32).tofile(OUT / f"{n}.check") for n in ("scribe_ear", "scribe_open", "scribe_hand")]; print("the check says:", {names[int(k)]: round(float(want[k]), 3) for k in np.argsort(-want)[:5]}); eyes = S.eyes; del S, H; torch.cuda.empty_cache()
    tensors = vocoder.safetensors(Z.folder / "model.safetensors"); card = lambda m: m.half().cuda(); d = Z.d // HEADS
    make("scribe_ear", card(Hearing()), (torch.zeros(1, 128, 3000, device="cuda", dtype=torch.float16),), ["mel"], ["heard"], tensors); torch.cuda.empty_cache()
    hand = whisper.load("decoder", "cpu", Z); names = [f"{k}{i}" for i in range(Z.down) for k in ("k", "v")]; heard = [n.upper() for n in names]; make("scribe_open", card(Opening(hand)), (torch.zeros(1, 1500, Z.d, device="cuda", dtype=torch.float16),), ["heard"], heard, tensors); torch.cuda.empty_cache()
    memory = [torch.zeros(1, HEADS, n, d, device="cuda", dtype=torch.float16) for n in (ROOM, 1500) for _ in names]; make("scribe_hand", card(Writing(hand, eyes)), (torch.tensor([[50258]], device="cuda"), torch.tensor([[0]], device="cuda"), *memory), ["piece", "place", *names, *heard], ["next", "look", *(f"new_{n}" for n in names + heard)], tensors)


def prove():
    """The graphs of the processor against the laboratory: the same languages, and the same pieces written down. Six minutes and ten gigabytes of memory"""
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 6; there = WORK / "large"; ask = lambda n: ort.InferenceSession(str(there / f"{n}.onnx"), o, providers=["CPUExecutionProvider"]); x = vowel(); mel = whisper.Encoder(whisper.Size(Z.folder, 8, 1, 8, 0, 0, 128, 1, 0, 0)).look(torch.from_numpy(x)[None]).numpy()
    heard = ask("scribe_ear").run(None, dict(mel=mel))[0]; print("heard", heard.shape, flush=True); K = ask("scribe_open").run(None, dict(heard=heard)); s = ask("scribe_hand"); names = [i.name for i in s.get_inputs()]; own = [np.zeros((1, HEADS, ROOM, Z.d // HEADS), np.float32) for _ in range(64)]
    a = s.run(None, dict(zip(names, [np.array([[50258]]), np.array([[0]]), *own, *K]))); l = torch.from_numpy(a[0][0, 50259:50359]).log_softmax(0).numpy(); want = np.fromfile(OUT / "scribe_hand.check", np.float32); print("languages: largest difference", float(np.abs(l - want).max()), "of", float(np.abs(want).max()))


if __name__ == "__main__": prove() if "prove" in sys.argv else main()
