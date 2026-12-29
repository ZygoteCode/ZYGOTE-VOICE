"""Voices that people have trained with RVC v2 or Applio, as a graph without weights: the numbers come from the user's own .pth when he loads it.
Written from the published structure (RVC-Project, MIT; VITS with a source of its own for the pitch). Not in the graph, because the plug-in does it
better itself: the sine under the generator, the noise, and the neighbours of the .index.

    phone  (1, T, 768)   ContentVec, last layer, 100 times a second
    pitch  (1, T)        1 .. 255, steps of a mel scale from 50 to 1100 Hz; 1 = nobody sings
    noise  (1, 192, T)   normal numbers times 0.66666
    source (1, 1, T hop) sine on the running phase of the pitch, 0.1 loud, and a little noise
    -> sound (1, T hop) at 32, 40 or 48 kHz

    python -m zvista.rvc [32000 40000 48000]      (inside ML/; writes ../Models/large/rvc<rate>.onnx and .txt, and compares with Applio's own code)"""
import math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

APPLIO = Path("C:/Applio")
RATES = {32000: ((10, 8, 2, 2), (20, 16, 4, 4)), 40000: ((10, 10, 2, 2), (16, 16, 4, 4)), 48000: ((12, 10, 2, 2), (24, 20, 4, 4))}
D, WIDE, HEADS, REACH, WHO = 192, 768, 2, 10, 256


class Attention(nn.Module):
    """Self attention that knows how far two frames lie apart, up to ten either way."""
    def __init__(self):
        super().__init__()
        self.conv_q, self.conv_k, self.conv_v, self.conv_o = (nn.Conv1d(D, D, 1) for _ in range(4))
        self.emb_rel_k, self.emb_rel_v = (nn.Parameter(torch.zeros(1, 2 * REACH + 1, D // HEADS)) for _ in range(2))

    def forward(self, x):
        T, n = x.shape[2], D // HEADS
        q, k, v = (f(x)[0].reshape(HEADS, n, -1).transpose(1, 2) for f in (self.conv_q, self.conv_k, self.conv_v))  # (heads, T, n)
        q = q / math.sqrt(n)
        at = torch.arange(T, device=x.device)
        apart = (at[None] - at[:, None]).clamp(-REACH - 1, REACH + 1) + REACH + 1                                        # 0 and the last: too far
        near = F.pad(q @ self.emb_rel_k[0].T, (1, 1))
        p = torch.softmax(q @ k.transpose(1, 2) + near.gather(2, apart[None].expand(HEADS, -1, -1)), -1)
        around = at[:, None] + torch.arange(2 * REACH + 1, device=x.device)[None]
        y = p @ v + F.pad(p, (REACH, REACH)).gather(2, around[None].expand(HEADS, -1, -1)) @ self.emb_rel_v[0]
        return self.conv_o(y.transpose(1, 2).reshape(1, D, -1))


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma, self.beta = nn.Parameter(torch.ones(D)), nn.Parameter(torch.zeros(D))

    def forward(self, x):
        return F.layer_norm(x.transpose(1, 2), (D,), self.gamma, self.beta, 1e-5).transpose(1, 2)


class Forward(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_1, self.conv_2 = nn.Conv1d(D, WIDE, 3, padding=1), nn.Conv1d(WIDE, D, 3, padding=1)

    def forward(self, x):
        return self.conv_2(torch.relu(self.conv_1(x)))


class Layers(nn.Module):
    def __init__(self):
        super().__init__()
        for n, f in (("attn_layers", Attention), ("norm_layers_1", Norm), ("ffn_layers", Forward), ("norm_layers_2", Norm)):
            setattr(self, n, nn.ModuleList(f() for _ in range(6)))

    def forward(self, x):
        for a, n1, f, n2 in zip(self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2):
            x = n1(x + a(x))
            x = n2(x + f(x))
        return x


class Words(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb_phone, self.emb_pitch, self.encoder, self.proj = nn.Linear(768, D), nn.Embedding(256, D), Layers(), nn.Conv1d(D, 2 * D, 1)

    def forward(self, phone, pitch):
        x = F.leaky_relu((self.emb_phone(phone) + self.emb_pitch(pitch)) * math.sqrt(D), 0.1)
        return self.proj(self.encoder(x.transpose(1, 2))).split(D, 1)


class Wave(nn.Module):
    def __init__(self, layers=3):
        super().__init__()
        self.cond_layer = nn.Conv1d(WHO, 2 * D * layers, 1)
        self.in_layers = nn.ModuleList(nn.Conv1d(D, 2 * D, 5, padding=2) for _ in range(layers))
        self.res_skip_layers = nn.ModuleList(nn.Conv1d(D, 2 * D if i < layers - 1 else D, 1) for i in range(layers))

    def forward(self, x, g):
        out, g = 0, self.cond_layer(g).split(2 * D, 1)
        for i, (a, b) in enumerate(zip(self.in_layers, self.res_skip_layers)):
            t, s = (a(x) + g[i]).split(D, 1)
            y = b(torch.tanh(t) * torch.sigmoid(s))
            if i < len(self.in_layers) - 1:
                x, out = x + y[:, :D], out + y[:, D:]
            else:
                out = out + y
        return out


class Coupling(nn.Module):
    def __init__(self, layers=3):
        super().__init__()
        self.pre, self.enc, self.post = nn.Conv1d(D // 2, D, 1), Wave(layers), nn.Conv1d(D, D // 2, 1)

    def forward(self, x, g):
        a, b = x.split(D // 2, 1)
        return torch.cat([a, b - self.post(self.enc(self.pre(a), g))], 1)


class Flow(nn.Module):
    """The way back: from the words to the voice."""
    def __init__(self):
        super().__init__()
        self.flows = nn.ModuleList(Coupling() if i % 2 == 0 else nn.Identity() for i in range(8))

    def forward(self, x, g):
        for i in (6, 4, 2, 0):
            x = self.flows[i](x.flip(1), g)
        return x


class Res(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.convs1 = nn.ModuleList(nn.Conv1d(c, c, k, dilation=d, padding=(k - 1) * d // 2) for d in (1, 3, 5))
        self.convs2 = nn.ModuleList(nn.Conv1d(c, c, k, padding=(k - 1) // 2) for _ in range(3))

    def forward(self, x):
        for a, b in zip(self.convs1, self.convs2):
            x = x + b(F.leaky_relu(a(F.leaky_relu(x, 0.1)), 0.1))
        return x


class Source(nn.Module):
    def __init__(self):
        super().__init__()
        self.l_linear = nn.Linear(1, 1)

    def forward(self, x):
        return torch.tanh(self.l_linear(x.transpose(1, 2))).transpose(1, 2)


class Sound(nn.Module):
    def __init__(self, rates, kernels):
        super().__init__()
        c = [512 // 2 ** (i + 1) for i in range(len(rates))]
        self.m_source, self.conv_pre, self.cond = Source(), nn.Conv1d(D, 512, 7, padding=3), nn.Conv1d(WHO, 512, 1)
        self.ups = nn.ModuleList(nn.ConvTranspose1d(2 * c[i], c[i], k, u, padding=(k - u) // 2) for i, (u, k) in enumerate(zip(rates, kernels)))
        strides = [math.prod(rates[i + 1:]) for i in range(len(rates))]
        self.noise_convs = nn.ModuleList(nn.Conv1d(1, c[i], 2 * s if s > 1 else 1, s, padding=s // 2 if s > 1 else 0) for i, s in enumerate(strides))
        self.resblocks = nn.ModuleList(Res(x, k) for x in c for k in (3, 7, 11))
        self.conv_post = nn.Conv1d(c[-1], 1, 7, padding=3, bias=False)

    def forward(self, x, source, g):
        s = self.m_source(source)
        x = self.conv_pre(x) + self.cond(g)
        for i, (up, own) in enumerate(zip(self.ups, self.noise_convs)):
            x = up(F.leaky_relu(x, 0.1)) + own(s)
            x = (self.resblocks[3 * i](x) + self.resblocks[3 * i + 1](x) + self.resblocks[3 * i + 2](x)) / 3
        return torch.tanh(self.conv_post(F.leaky_relu(x)))[:, 0]


class Rvc(nn.Module):
    def __init__(self, rate):
        super().__init__()
        self.enc_p, self.flow, self.dec = Words(), Flow(), Sound(*RATES[rate])
        self.who = nn.Parameter(torch.zeros(WHO))  # the first row of emb_g: a voice of one's own is number 0
        self.hop = math.prod(RATES[rate][0])

    def forward(self, phone, pitch, noise, source):
        g = self.who[None, :, None]
        m, logs = self.enc_p(phone, pitch.long())
        return self.dec(self.flow(m + torch.exp(logs) * noise, g), source, g)


def plain(tensors):
    """Weight normalisation worked out: direction times length, a length for every index of the first axis. {name: tensor}"""
    out = {}
    for k, v in tensors.items():
        if k.endswith("weight_v"):
            g = tensors[k[:-1] + "g"].float(); v = v.float()
            out[k[:-2]] = v * g / v.flatten(1).norm(dim=1).view(-1, *[1] * (v.ndim - 1))
        elif not k.endswith("weight_g"):
            out[k] = v.float()
    return out


def load(rate, tensors):
    m, t = Rvc(rate), plain(tensors)
    own = {k: t["emb_g.weight"][0] if k == "who" else t[k] for k in m.state_dict()}
    m.load_state_dict(own)
    return m.eval().requires_grad_(False)


def example(m, T=40, seed=1):
    rng = np.random.default_rng(seed)
    f = 150 * 2 ** (0.3 * np.sin(np.arange(T) / 7)); f[T // 2: T // 2 + 5] = 0
    mel = 1127 * np.log(1 + f / 700); lo, hi = (1127 * np.log(1 + x / 700) for x in (50, 1100))
    pitch = np.where(f > 0, np.clip((mel - lo) * 254 / (hi - lo) + 1, 1, 255), 1).round()
    phone = np.repeat(rng.standard_normal((T // 2, 768)) * 0.3, 2, 0)
    return [torch.from_numpy(np.asarray(a, np.float32))[None] for a in (phone, pitch, rng.standard_normal((192, T)) * 0.66666, 0.1 * np.sin(np.cumsum(np.repeat(f, m.hop)) / 6000)[None])], f


def make(rate):
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper
    from . import audio, graphs
    P = torch.load(APPLIO / f"rvc/models/pretraineds/hifi-gan/f0G{rate // 1000}k.pth", map_location="cpu", weights_only=True)
    s = {k: v for k, v in P.get("model", P.get("weight")).items() if not k.startswith("enc_q")}
    m = load(rate, s)
    x, f = example(m)
    want = m(*x)
    # Applio's own code with the same noise
    sys.path.insert(0, str(APPLIO))
    from rvc.lib.algorithm.synthesizers import Synthesizer
    a = Synthesizer(1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5]] * 3, list(RATES[rate][0]), 512, list(RATES[rate][1]), len(s["emb_g.weight"]), 256, rate, True, 768).eval()
    left = a.load_state_dict({k.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1"): v.float() for k, v in s.items()}, strict=False)
    assert not left.unexpected_keys and all(k.startswith("enc_q") for k in left.missing_keys), left
    with torch.no_grad():
        g = a.emb_g(torch.tensor([0])).unsqueeze(-1)
        mu, logs, mask = a.enc_p(x[0], x[1].long(), torch.tensor([x[0].shape[1]]))
        z = a.flow(mu + torch.exp(logs) * x[2], mask, g=g, reverse=True)
        a.dec.m_source.l_sin_gen.forward = lambda *_: (x[3].transpose(1, 2), None, None)
        theirs = a.dec(z, x[1], g=g)[:, 0]
    print(f"{rate}: largest difference from Applio's code {float((want - theirs).abs().max()):.1e}, loudest {float(want.abs().max()):.2f}")
    assert float((want - theirs).abs().max()) < 1e-4
    name = f"rvc{rate // 1000}"
    whole = audio.ROOT / f"ML/exports/{name}_whole.onnx"
    steps = {"phone": {1: "frames"}, "pitch": {1: "frames"}, "noise": {2: "frames"}, "source": {2: "samples"}, "sound": {1: "samples"}}
    torch.onnx.export(m, tuple(x), str(whole), input_names=["phone", "pitch", "noise", "source"], output_names=["sound"], dynamic_axes=steps, opset_version=17, dynamo=False, do_constant_folding=False, training=torch.onnx.TrainingMode.PRESERVE)
    g = onnx.load(str(whole))
    own = {n for n, _ in m.named_parameters()}
    big = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer if i.name in own}
    assert len(big) == len(own), own - set(big)
    # Every weight of the graph by its own name: the places are the same in every voice, the numbers are not.
    table, at = [], 0
    for i in g.graph.initializer:
        if i.name not in big:
            continue
        n = i.name
        if n == "who": op = ("first", "emb_g.weight")
        elif n[:-6] + "weight_v" in s: op = ("norm", n[:-6] + "weight_v", n[:-6] + "weight_g")
        else: op = ("copy", n); assert n in s, n
        size = 4 * int(np.prod(i.dims))
        table.append(f"{op[0]}\t{at}\t{size // 4}\t" + ("0\t" if op[0] == "norm" else "") + "\t".join("weight." + k for k in op[1:]))
        i.ClearField("raw_data"); i.ClearField("float_data"); i.data_location = onnx.TensorProto.EXTERNAL
        del i.external_data[:]
        for k, v in (("location", name + ".weights"), ("offset", str(at)), ("length", str(size))):
            e = i.external_data.add(); e.key, e.value = k, v
        at += -(-size // 4096) * 4096 if size > 4096 else -(-size // 64) * 64
    assert max((int(np.prod(i.dims)) for i in g.graph.initializer if i.name not in big), default=0) <= 64  # nobody's voice stays in the graph
    for n in g.graph.node:
        n.ClearField("doc_string")
    g.producer_name = "ZYGOTE VOICE"
    onnx.save(g, str(graphs.OUT / f"{name}.onnx"))
    (graphs.OUT / f"{name}.txt").write_text("\n".join(["zygote weights 1", "file\ta voice of RVC v2 or Applio", "bytes\t1", "sha256\t" + "0" * 64, f"size\t{at}", *table]) + "\n", encoding="utf-8")
    weights = np.zeros(at, np.uint8)
    for i in g.graph.initializer:
        if i.name in big:
            a0 = int(next(e.value for e in i.external_data if e.key == "offset")); b = np.ascontiguousarray(big[i.name], np.float32)
            weights[a0: a0 + b.nbytes] = np.frombuffer(b.tobytes(), np.uint8)
    there = audio.ROOT / "ML/exports/large"; there.mkdir(parents=True, exist_ok=True)
    weights.tofile(there / f"{name}.weights"); (there / f"{name}.onnx").write_bytes((graphs.OUT / f"{name}.onnx").read_bytes())
    y, _ = example(m, 86, 5)  # another length
    got = ort.InferenceSession(str(there / f"{name}.onnx"), providers=["CPUExecutionProvider"]).run(None, dict(zip(("phone", "pitch", "noise", "source"), (v.numpy() for v in y))))[0]
    print(f"{name}: graph {(graphs.OUT / f'{name}.onnx').stat().st_size / 1e3:.0f} KB, {len(table)} tensors, {at / 1e6:.0f} MB; ONNX Runtime at another length: {float(np.abs(got - m(*y).numpy()).max()):.1e}", flush=True)
    whole.unlink()


if __name__ == "__main__":
    for r in sys.argv[1:] or RATES:
        make(int(r))
