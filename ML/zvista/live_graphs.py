"""The network of the engine for files a moment at a time (live.py), as ONNX graphs of fixed sizes: a card can plan them once.

  <name>            SHOWN rows of the voice -> the way (not used), and what the network remembers of them
  <name>.<c>.<a>    a chunk of c rows and a rows ahead of it, with a memory of the voice and of at most PAST rows after it -> the way, and the memory with this chunk in it (its first c rows)

Memory: a key, not turned yet, and a value for each of the 17 layers, (1, 12, m + past, 64); the past lies at its right end, and `filled` says how much of it there is. The same graph is asked where to go (the
memory that comes out is left alone) and told what is finished (the memory takes the place of the old one).

All of them share one file of weights, <name>.weights. name: live, or live_restorer for the twin that mends.

  quick, quick.<n>    the ear that hears a moment at a time (live.Hearer), for the longer and for the shorter chunk: what it is shown of the sound (1, 80, 2 n + 3), at which of Whisper's 1500 places it is, how
                      many values of the past there are, and the keys and values of the last 500 -> what is said in the n values, and the memory with the finished ones of them in it. quick_restorer: for bad recordings

    python -m zvista.live_graphs <run> live        (inside ML/; on the processor, two minutes; into exports/large, for trials)
    python -m zvista.live_graphs <run> quick
    python -m zvista.live_graphs pack live-1 live-mend-1 quick-1 quick-mend-1 [name]      all four in one file, natural_live_<fifth word or first run>.safetensors, and their graphs and tables into the plug-in. Then the proof:
                                                                                     zvoice_lab proof ML/exports/large -1 Models/large/live.check"""
import hashlib, json, struct, sys

import torch
import torch.nn.functional as F
from torch import nn

from . import graphs, live, scribe_graphs, seedvc, tune, whisper

OWN = "live", "live_restorer", "quick", "quick_restorer"

SHOWN, PAST, SIZES = 775, 172, ((24, 12), (12, 8))
HEARS = ((14, 6), (7, 4))  # values of 20 ms, a chunk and what is heard ahead, for the same two
GIVEN = ("x", "known", "said", "voice", "t", "seen", "filled")


class Moment(nn.Module):
    def __init__(self, net, m, past, c, a):
        super().__init__(); self.net, self.m, self.past, self.c, self.n = net, m, past, c, c + a; r = lambda n: torch.arange(n).float(); self.register_buffer("first", r(m), False); self.register_buffer("then", r(past) - past, False); self.register_buffer("now", r(self.n), False); self.register_buffer("speed", 10000 ** (-torch.arange(0, 64, 2).float() / 64), False)

    def forward(self, x, known, said, voice, t, seen, filled, *memory):
        """x, known (1, n, 128), said (1, n, 768), voice (1, 192), t (1, 1): the moment of the way, seen (1, n + 4, what the window shows; two rows more at both ends), filled (1, 1): rows of the past that are there"""
        w = self.net; kind = w.mix.weight.dtype; u = 1000 * t.float() * w.freqs.float(); e = w.time(torch.cat([u.cos(), u.sin()], -1).to(kind))[:, None]; f = filled.float()[0]; h = w.mix(torch.cat([x.to(kind), known.to(kind), w.said(said.to(kind)), voice.to(kind)[:, None].expand(-1, self.n, -1)], -1))
        g = w.window; y = F.silu(g.a(seen.to(kind))).transpose(1, 2); h = h + g.b(F.silu(F.conv1d(y, g.c.weight, g.c.bias)).transpose(1, 2)); place = torch.cat([self.first, self.m + self.then + f, self.m + f + self.now] if memory else [self.now]); a = place[:, None] * self.speed; cos, sin = a.cos().to(kind), a.sin().to(kind)
        shut = torch.cat([torch.zeros_like(self.first), (self.then + f < 0).float() * -1e4, torch.zeros_like(self.now)]).to(kind) if memory else None; cut = lambda y: y.unflatten(2, (12, -1)).transpose(1, 2); kept, new = [], []
        def turned(y, c, s): a, b = y.unflatten(-1, (-1, 2)).unbind(-1); return torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2)
        for i, l in enumerate(w.layers):
            if i > seedvc.DEEP // 2: h = l.skip(torch.cat([h, kept.pop()], -1))
            q, k, v = (cut(y) for y in l.qkv(l.n1(h, e)).chunk(3, -1)); p = place.shape[0] - self.n
            if memory: K, V = memory[2 * i], memory[2 * i + 1]; new += [torch.cat([o[:, :, : self.m], o[:, :, self.m + self.c:], j[:, :, : self.c]], 2) for o, j in ((K, k), (V, v))]; k, v = torch.cat([K, k], 2), torch.cat([V, v], 2)
            else: new += [F.pad(j, (0, 0, 0, self.past)) for j in (k, v)]
            s = (turned(q, cos[p:], sin[p:]) @ turned(k, cos, sin).transpose(2, 3)) * 0.125; h = h + l.o(((s if shut is None else s + shut).softmax(-1) @ v).transpose(1, 2).flatten(2)); y = l.n2(h, e); h = h + l.b(F.silu(l.a(y)) * l.gate(y))
            if i < seedvc.DEEP // 2: kept.append(h)
        return (w.out(w.last(h, e)).float(), *new)


def make(run, name, trial=True):
    """trial: the numbers lie in a file for trials, not in one that somebody could load"""
    w, seen = walker(run), seedvc.sees(run); names = [f"{k}{i}" for i in range(seedvc.DEEP) for k in "kv"]; tensors = {f"{name}.{n}": p.detach() for n, p in w.named_parameters()}; z = lambda *s: torch.zeros(*s)
    for c, a in ((SHOWN, 0), *SIZES):
        memory = [torch.zeros(1, 12, SHOWN + PAST, 64, dtype=torch.float16) for _ in names] if a else []; n = c + a; net = Moment(w, SHOWN, PAST, c, a); x = (z(1, n, 128), z(1, n, 128), z(1, n, 768), z(1, 192), z(1, 1), z(1, n + 4, seen), z(1, 1)); kind = f"{name}.{c}.{a}" if a else name
        scribe_graphs.make(kind, net, (*x, *memory), [*GIVEN, *(names if memory else [])], ["way", *(f"new_{k}" for k in names)], tensors, scribe_graphs.WORK / "large" if trial else None, name if a else None)


def walker(run):
    w, _ = seedvc.load("cpu", seedvc.sees(run)); s = torch.load(seedvc.kept(run), map_location="cpu", weights_only=True)["walker"]; [p.copy_(s[n].float()) for n, p in w.named_parameters() if n in s]; w = w.half(); w.freqs = w.freqs.float(); return w


class Quick(nn.Module):
    def __init__(self, ear, c, a):
        super().__init__(); self.net, self.c, self.n = ear, c, c + a; self.places = nn.Parameter(torch.cat([ear.where.weight, ear.where.weight[: sum(HEARS[0])]])); self.register_buffer("now", torch.arange(self.n), False); self.register_buffer("then", torch.arange(live.AGO).float() - live.AGO, False)

    def forward(self, look, place, filled, *memory):
        """look (1, 80, 2 n + 3), place (1, 1): that of its first value, 0 to 1499; filled (1, 1); memory: a key and a value for each of the twelve layers, (1, 12, 500, 64)"""
        e = self.net; kind = e.c1.weight.dtype; h = F.gelu(F.conv1d(look.to(kind), e.c1.weight, e.c1.bias)); h = F.gelu(F.conv1d(h, e.c2.weight, e.c2.bias, stride=2)).transpose(1, 2); x = h + self.places[place[0].long() + self.now][None]; cut = lambda y: y.unflatten(2, (12, -1)).transpose(1, 2)
        shut = torch.cat([(self.then + filled[0].float() < 0).float() * -1e4, torch.zeros_like(self.now).float()]).to(kind); new = []
        for i, l in enumerate(e.layers):
            a = l.own; y = l.n1(x); k, v = cut(a.k(y)), cut(a.v(y)); K, V = torch.cat([memory[2 * i], k], 2), torch.cat([memory[2 * i + 1], v], 2); new += [torch.cat([o[:, :, self.c:], j[:, :, : self.c]], 2) for o, j in ((memory[2 * i], k), (memory[2 * i + 1], v))]
            x = x + a.o((((cut(a.q(y)) @ K.transpose(2, 3)) * 0.125 + shut).softmax(-1) @ V).transpose(1, 2).flatten(2)); x = x + l.b(F.gelu(l.a(l.n2(x))))
        return (e.end(x).float(), *new)


def make_quick(run, name, trial=True):
    """run: of tools/stream_ear.py; "whisper": the published ear, which has never learnt this"""
    E = quick(run); tensors = {f"{name}.{k}": v for k, v in places(E).items()}; names = [f"{k}{i}" for i in range(12) for k in "kv"]; z = torch.zeros
    for m, (c, a) in enumerate(HEARS):
        n = c + a; memory = [z(1, 12, live.AGO, 64, dtype=torch.float16) for _ in names]
        scribe_graphs.make(f"{name}.{n}" if m else name, Quick(E, c, a), (z(1, 80, 2 * n + 3), z(1, 1), z(1, 1), *memory), ["look", "place", "filled", *names], ["said", *(f"new_{k}" for k in names)], tensors, scribe_graphs.WORK / "large" if trial else None, name if m else None)


def quick(run): return (whisper.load(device="cpu") if run == "whisper" else whisper.ear(tune.RUNS / run, "cpu")).half()


def places(E):
    """Its numbers, with Whisper's places once more from the beginning after the last one"""
    t = {k: v.float() for k, v in E.state_dict().items()}; t["places"] = torch.cat([t["where.weight"], t["where.weight"][: sum(HEARS[0])]]); return t


def pack(*runs):
    """live, live_restorer, quick, quick_restorer; a fifth word is the name of the file in place of that of the first run"""
    name, runs = (runs[4] if len(runs) > 4 else runs[0]), runs[:4]
    asked = tune.terms(None, *runs); learnt = f"; learnt in part from {', '.join(asked)}" if asked else ""; there = scribe_graphs.WORK / f"natural_live_{name}.safetensors"
    half = {f"{n}.{k}": v.detach().half().contiguous() for n, r in zip(OWN, runs) for k, v in (dict(walker(r).named_parameters()) if n.startswith("live") else places(quick(r))).items()}; licence = f"GPL-3.0 (Seed-VC, refined); Apache-2.0 (Whisper){learnt}"
    head, at = {"__metadata__": {"made of": f"Seed-VC (Plachta, GPL-3.0) and the listening half of Whisper small (OpenAI, Apache-2.0), taught for ZYGOTE VOICE to work a moment at a time ({', '.join(runs)}){learnt}", "licence": licence}}, 0
    for k, v in half.items(): head[k] = dict(dtype="F16", shape=list(v.shape), data_offsets=[at, at + 2 * v.numel()]); at += 2 * v.numel()
    text = json.dumps(head).encode(); text += b" " * (-len(text) % 8); h = hashlib.sha256()
    with open(there, "wb") as f:
        for b in (struct.pack("<Q", len(text)) + text, *(v.numpy().tobytes() for v in half.values())): f.write(b); h.update(b)
    print(f"{there.name}: {len(half)} tensors, {there.stat().st_size / 1e6:.0f} MB, {h.hexdigest()}", flush=True); scribe_graphs.FILE = dict(file=there.name, page="https://github.com/ZygoteCode/ZYGOTE-VOICE", url=graphs.RELEASE + there.name, bytes=there.stat().st_size, sha256=h.hexdigest(), licence=licence); del half
    for n, r in zip(OWN, runs):
        (make if n.startswith("live") else make_quick)(r, n, False)
        for d in (scribe_graphs.OUT, scribe_graphs.WORK / "large"):
            if not (d / f"{n}.check").exists(): (d / f"{n}.check").write_bytes(bytes(4))  # tried out together: live.check comes from the engine itself


if __name__ == "__main__":
    with torch.no_grad():
        if sys.argv[1] == "pack": pack(*sys.argv[2:7])
        else: (make_quick if sys.argv[2].startswith("quick") else make)(*sys.argv[1:3])
