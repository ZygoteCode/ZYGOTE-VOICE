"""Voices that people have trained with RVC (version 1 and 2) or with Applio, as graphs without weights: the numbers come from the user's own .pth when he loads it.
Written from the published structures (RVC-Project and Applio, both MIT; VITS with a source of its own for the pitch; MRF HiFi-GAN and RefineGAN as Applio has them).

A voice is two graphs, so that the words are heard with all that is said around them, and the sound can be made piece by piece:

    words   phone (1, T, 768 or 256)   what is said, 100 times a second: 768 numbers for version 2, 256 for version 1
            pitch (1, T)               1 .. 255, steps of a mel scale from 50 to 1100 Hz; 1 = nobody sings. Not for voices without a pitch
            -> told (1, 384, T)        of 192 numbers the mean, and then the logarithm of their spread
    sound   z (1, 192, T)              mean + spread * noise * 0.66666
            who (1, 256)               the row of the speaker in emb_g
            source (1, K, T hop)       what swings under the voice: one sine on the running phase of the pitch and a little noise (hifi, refine), nine (mrf), nothing (plain)
            noise0..3 (1, 32, L + 240) refine only: normal numbers at the rates of its four stages, L = T * (product of the rates so far)
            -> sound (1, T hop)

Not in the graphs, because the plug-in does it better itself: the sines, the noise, the neighbours of the .index (Source/Large/Rvc*.cpp).

    python -m zvista.rvc           (inside ML/; writes ../Models/large/rvc.zip and compares every one of them with Applio's own code)"""
import copy, math, sys, zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

APPLIO = Path("C:/Applio")
D, WIDE, HEADS, REACH, WHO = 192, 768, 2, 10, 256
# rates and kernels of the generator; "a": the older ones of version 1, which has five stages where version 2 has four
RATES = {"24": (24000, (10, 6, 2, 2), (20, 12, 4, 4)), "32": (32000, (10, 8, 2, 2), (20, 16, 4, 4)), "40": (40000, (10, 10, 2, 2), (16, 16, 4, 4)), "48": (48000, (12, 10, 2, 2), (24, 20, 4, 4)),
         "32a": (32000, (10, 4, 2, 2, 2), (16, 16, 4, 4, 4)), "48a": (48000, (10, 6, 2, 2, 2), (16, 16, 4, 4, 4))}
MAKES = {"hifi": tuple(RATES), "plain": tuple(RATES), "mrf": ("24", "32", "40", "48"), "refine": ("24", "32", "40", "48")}
HARMONICS = 9
CHANNELS, SHIFTS, STEP = 32, 48, 5  # of the noise that RefineGAN is given: rows, how often each is used again, and how many samples later


class Attention(nn.Module):
    """Self attention that knows how far two frames lie apart, up to ten either way. The band around the diagonal is moved into its place by reading the numbers in rows of another length: no table of T x T places."""
    def __init__(self):
        super().__init__()
        self.conv_q, self.conv_k, self.conv_v, self.conv_o = (nn.Conv1d(D, D, 1) for _ in range(4))
        self.emb_rel_k, self.emb_rel_v = (nn.Parameter(torch.zeros(1, 2 * REACH + 1, D // HEADS)) for _ in range(2))

    def forward(self, x):
        T, n, W = x.shape[2], D // HEADS, 2 * REACH + 1
        q, k, v = (f(x)[0].reshape(HEADS, n, -1).transpose(1, 2) for f in (self.conv_q, self.conv_k, self.conv_v))  # (heads, T, n)
        q = q / math.sqrt(n)
        near = F.pad(q @ self.emb_rel_k[0].T, (0, T)).reshape(HEADS, -1)[:, : T * (T + W - 1)].reshape(HEADS, T, T + W - 1)[:, :, REACH: REACH + T]
        p = torch.softmax(q @ k.transpose(1, 2) + near, -1)
        around = F.pad(F.pad(p, (REACH, REACH)).reshape(HEADS, -1), (0, T)).reshape(HEADS, T, T + W)[:, :, :W]
        y = p @ v + around @ self.emb_rel_v[0]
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


class Reader(nn.Module):
    def __init__(self, heard, pitch):
        super().__init__()
        self.emb_phone, self.encoder, self.proj = nn.Linear(heard, D), Layers(), nn.Conv1d(D, 2 * D, 1)
        self.emb_pitch = nn.Embedding(256, D) if pitch else None

    def forward(self, phone, pitch=None):
        x = self.emb_phone(phone)
        if self.emb_pitch is not None:
            x = x + self.emb_pitch(pitch)
        return self.proj(self.encoder(F.leaky_relu(x * math.sqrt(D), 0.1).transpose(1, 2)))


class Words(nn.Module):
    def __init__(self, heard=768, pitch=True):
        super().__init__()
        self.enc_p = Reader(heard, pitch)

    def forward(self, phone, *pitch):
        return self.enc_p(phone, *(p.long() for p in pitch))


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
    def __init__(self, c, k, slope=0.1):
        super().__init__()
        self.slope = slope
        self.convs1 = nn.ModuleList(nn.Conv1d(c, c, k, dilation=d, padding=(k - 1) * d // 2) for d in (1, 3, 5))
        self.convs2 = nn.ModuleList(nn.Conv1d(c, c, k, padding=(k - 1) // 2) for _ in range(3))

    def forward(self, x):
        for a, b in zip(self.convs1, self.convs2):
            x = x + b(F.leaky_relu(a(F.leaky_relu(x, self.slope)), self.slope))
        return x


class Source(nn.Module):
    def __init__(self, sines=1):
        super().__init__()
        self.l_linear = nn.Linear(sines, 1)

    def forward(self, x):
        return torch.tanh(self.l_linear(x.transpose(1, 2))).transpose(1, 2)


def beside(rates, c):
    """How the source gets into every stage: one convolution with the stride that is left."""
    strides = [math.prod(rates[i + 1:]) for i in range(len(rates))]
    return nn.ModuleList(nn.Conv1d(1, c[i], 2 * s if s > 1 else 1, s, padding=s // 2 if s > 1 else 0) for i, s in enumerate(strides))


class Hifi(nn.Module):
    """HiFi-GAN; with a source of its own for the pitch, or without one (plain)."""
    def __init__(self, rates, kernels, source=True):
        super().__init__()
        c = [512 // 2 ** (i + 1) for i in range(len(rates))]
        self.conv_pre, self.cond = nn.Conv1d(D, 512, 7, padding=3), nn.Conv1d(WHO, 512, 1)
        self.ups = nn.ModuleList(nn.ConvTranspose1d(2 * c[i], c[i], k, u, padding=(k - u) // 2) for i, (u, k) in enumerate(zip(rates, kernels)))
        if source: self.m_source, self.noise_convs = Source(), beside(rates, c)
        self.source = source
        self.resblocks = nn.ModuleList(Res(x, k) for x in c for k in (3, 7, 11))
        self.conv_post = nn.Conv1d(c[-1], 1, 7, padding=3, bias=False)

    def forward(self, x, g, source=None):
        s = self.m_source(source) if self.source else None
        x = self.conv_pre(x) + self.cond(g)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, 0.1))
            if s is not None: x = x + self.noise_convs[i](s)
            x = (self.resblocks[3 * i](x) + self.resblocks[3 * i + 1](x) + self.resblocks[3 * i + 2](x)) / 3
        return torch.tanh(self.conv_post(F.leaky_relu(x)))[:, 0]


class Layer(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv1d(c, c, k, dilation=d, padding=(k - 1) * d // 2), nn.Conv1d(c, c, k, padding=k // 2)

    def forward(self, x):
        return x + self.conv2(F.leaky_relu(self.conv1(F.leaky_relu(x, 0.1)), 0.1))


class Stack(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.layers = nn.ModuleList(Layer(c, k, d) for d in (1, 3, 5))

    def forward(self, x):
        for l in self.layers: x = l(x)
        return x


class Mrf(nn.Module):
    """MRF HiFi-GAN of Applio: nine harmonics under the voice."""
    def __init__(self, rates, kernels):
        super().__init__()
        c = [512 // 2 ** (i + 1) for i in range(len(rates))]
        self.m_source, self.conv_pre, self.cond = Source(HARMONICS), nn.Conv1d(D, 512, 7, padding=3), nn.Conv1d(WHO, 512, 1)
        self.upsamples = nn.ModuleList(nn.ConvTranspose1d(2 * c[i], c[i], k, u, padding=(k - u) // 2) for i, (u, k) in enumerate(zip(rates, kernels)))
        self.noise_convs = beside(rates, c)
        self.mrfs = nn.ModuleList(nn.ModuleList(Stack(x, k) for k in (3, 7, 11)) for x in c)
        self.conv_post = nn.Conv1d(c[-1], 1, 7, padding=3)

    def forward(self, x, g, source):
        s = self.m_source(source)
        x = self.conv_pre(x) + self.cond(g)
        for up, own, (a, b, c) in zip(self.upsamples, self.noise_convs, self.mrfs):
            x = up(F.leaky_relu(x, 0.1)) + own(s)
            x = (a(x) + b(x) + c(x)) / 3
        return torch.tanh(self.conv_post(F.leaky_relu(x)))[:, 0]


def slower(u):
    """The filter that takes one of u samples and nothing that would fold: windowed sines after Kaiser, 64 crossings (torchaudio.functional.resample with the numbers of Applio)."""
    crossings, roll, beta = 64, 0.9475937167399596, 14.769656459379492
    width = math.ceil(crossings * u / roll)
    t = np.clip(np.arange(-width, width + u) / u * roll, -crossings, crossings)
    w = np.i0(beta * np.sqrt(1 - (t / crossings) ** 2)) / np.i0(beta)
    return width, torch.tensor(np.sinc(t) * w * roll / u, dtype=torch.float32)[None, None]


class Grain(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(c))

    def forward(self, x, n):
        return F.leaky_relu(x + n * self.weight[None, :, None], 0.2)


class Parallel(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.o, self.input_conv = o, nn.Conv1d(i, o, 7, padding=3)
        self.blocks = nn.ModuleList(nn.ModuleList((Grain(o), Res(o, k, 0.2), Grain(o))) for k in (3, 7, 11))

    def noise(self, given, draw, L):
        """Another noise for every channel and every use, from the 32 rows that are given: the same rows some samples later."""
        first = draw * (SHIFTS // 6)
        return torch.cat([given[:, :, (first + k) * STEP: (first + k) * STEP + L] for k in range(max(1, self.o // CHANNELS))], 1)[:, : self.o]

    def forward(self, x, given):
        x, out = self.input_conv(x), 0
        for i, (a, r, b) in enumerate(self.blocks):
            out = out + b(r(a(x, self.noise(given, 2 * i, x.shape[2]))), self.noise(given, 2 * i + 1, x.shape[2]))
        return out / 3


class Refine(nn.Module):
    """RefineGAN of Applio: the sine is made slower step by step, and what it was on the way joins the voice on its way up."""
    def __init__(self, rates, kernels=None):
        super().__init__()
        self.m_source = nn.ModuleDict(dict(merge=nn.ModuleList([nn.Linear(1, 1, bias=False)])))
        self.pre_conv, self.rates = nn.Conv1d(1, 16, 7, padding=3), rates
        self.downsample_blocks = nn.ModuleList(nn.Conv1d(16 * 2 ** i, 32 * 2 ** i, 7, padding=3) for i in range(4))
        self.mel_conv, self.cond = nn.Conv1d(D, 256, 7, padding=3), nn.Conv1d(WHO, 256, 1)
        self.upsample_conv_blocks = nn.ModuleList(Parallel(c + c // 4, c // 2) for c in (512, 256, 128, 64))
        self.conv_post = nn.Conv1d(32, 1, 7, padding=3, bias=False)
        self.filters = {u: slower(u) for u in set(rates)}

    def forward(self, x, g, source, *noise):
        s = self.pre_conv(torch.tanh(self.m_source["merge"][0](source.transpose(1, 2))).transpose(1, 2))
        downs = []
        for block, u in zip(self.downsample_blocks, self.rates[::-1]):
            s = F.leaky_relu(s, 0.2)
            downs.append(s)
            width, h = self.filters[u]
            s = block(F.conv1d(F.pad(s, (width, width + u)).transpose(0, 1), h.to(s), stride=u).transpose(0, 1)[:, :, :-1])
        x = torch.cat([self.mel_conv(x) + self.cond(g), s], 1)
        for u, res, down, n in zip(self.rates, self.upsample_conv_blocks, downs[::-1], noise):
            x = F.interpolate(F.leaky_relu(x, 0.2), scale_factor=float(u), mode="linear")
            x = res(torch.cat([x, down], 1), n)
        return torch.tanh(self.conv_post(F.leaky_relu(x, 0.2)))[:, 0]


class Sound(nn.Module):
    def __init__(self, make, rates):
        super().__init__()
        self.make, (self.rate, self.rates, kernels) = make, RATES[rates]
        self.hop = math.prod(self.rates)
        self.flow = Flow()
        self.dec = {"hifi": Hifi, "plain": lambda r, k: Hifi(r, k, False), "mrf": Mrf, "refine": Refine}[make](self.rates, kernels)

    def forward(self, z, who, *more):
        g = who[:, :, None]
        return self.dec(self.flow(z, g), g, *more)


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


def fill(m, tensors):
    t = plain(tensors)
    m.load_state_dict({k: t[k] for k in m.state_dict()})
    return m.eval().requires_grad_(False)


def kind(config, version, f0, vocoder):
    """Which graphs a voice needs, from what its .pth says about itself: (words, sound)."""
    make = "plain" if not f0 else {"HiFi-GAN": "hifi", "MRF HiFi-GAN": "mrf", "RefineGAN": "refine"}[vocoder]
    rates = next(k for k, (r, u, w) in RATES.items() if r == config[-1] and u == tuple(config[12]))
    return f"rvc_words_{768 if version == 'v2' else 256}{'_pitch' if f0 else ''}", f"rvc_sound_{make}_{rates}"


def load(path, device="cpu"):
    """A finished voice (the small .pth): words, sound, the table of its speakers."""
    c = torch.load(path, map_location="cpu", weights_only=True)
    version, f0, vocoder = c.get("version", "v1"), bool(c.get("f0", 1)), c.get("vocoder", "HiFi-GAN")
    w, s = kind(c["config"], version, f0, vocoder)
    return (fill(Words(int(w.split("_")[2]), f0), c["weight"]).to(device), fill(Sound(*s.split("_")[2:]), c["weight"]).to(device), c["weight"]["emb_g.weight"].float().to(device), c)


# ---- what the plug-in does itself: here only for comparisons -------------------------------------------------------------------------------------------------------
MEL = lambda f: 1127 * np.log(1 + np.asarray(f, np.float64) / 700)


def steps(f):
    """Hz -> 1 .. 255 as RVC counts the pitch."""
    m = MEL(f)
    return np.where(m > 0, np.clip((m - MEL(50)) * 254 / (MEL(1100) - MEL(50)) + 1, 1, 255), 1).round()


def sines(make, f, rate, hop, rng, start=None):
    """The source of a generator for the pitches f, a hundred a second: (K, T hop). start: the phases of the overtones"""
    f = np.asarray(f, np.float64)
    if make == "refine":
        at = np.clip((np.arange(len(f) * hop) + 0.5) / hop - 0.5, 0, len(f) - 1); g = np.interp(at, np.arange(len(f)), f)
    else: g = np.repeat(f, hop)
    p, n = np.cumsum(g / rate), HARMONICS if make == "mrf" else 1
    start = np.zeros(n) if start is None else start
    y = 0.1 * np.sin(2 * np.pi * (p[None] * np.arange(1, n + 1)[:, None] + start[:, None])); on = (g > 0)[None]
    return (y * on + np.where(on, 0.003, 0.1 / 3) * rng.standard_normal(y.shape)).astype(np.float32)


def grains(rates, T, rng):
    return [rng.standard_normal((CHANNELS, T * math.prod(rates[: i + 1]) + SHIFTS * STEP)).astype(np.float32) for i in range(4)]


def example(m, T=40, seed=1):
    """Something to ask a graph: phases, words and noise made of formulas and chance."""
    rng = np.random.default_rng(seed)
    f = 150 * 2 ** (0.3 * np.sin(np.arange(T) / 7)); f[T // 2: T // 2 + 5] = 0
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32))[None]
    if isinstance(m, Words):
        phone = t(np.repeat(rng.standard_normal((T // 2 + 1, m.enc_p.emb_phone.in_features)) * 0.3, 2, 0)[:T])
        return (phone, t(steps(f))) if m.enc_p.emb_pitch is not None else (phone,)
    x = [t(rng.standard_normal((D, T))), t(rng.standard_normal(WHO) * 0.1)]
    if m.make != "plain": x.append(t(sines(m.make, f, m.rate, m.hop, rng)))
    if m.make == "refine": x += [t(n) for n in grains(m.rates, T, rng)]
    return tuple(x)


NAMES = {"words": (("phone", "pitch"), "told"), "sound": (("z", "who", "source", "noise0", "noise1", "noise2", "noise3"), "sound")}
AXES = {"phone": {1: "frames"}, "pitch": {1: "frames"}, "told": {2: "frames"}, "z": {2: "frames"}, "source": {2: "samples"}, "sound": {1: "samples"}, **{f"noise{i}": {2: f"grains{i}"} for i in range(4)}}


def graph(m, name, tensors, box):
    """One graph and its table into the box: every weight of the graph by its own name in the .pth. The places are the same in every voice, the numbers are not. Then once more for graphics cards, in 16 bits."""
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper
    from . import audio, graphs
    x = example(m); given, got = NAMES[name.split("_")[1]]; given = given[: len(x)]
    there = audio.ROOT / "ML/exports/rvc"; there.mkdir(parents=True, exist_ok=True)
    whole, weights = there / f"{name}_whole.onnx", name.split("_")[1]  # "words" or "sound": two files in the folder of a voice
    own, table, places, at = {n for n, _ in m.named_parameters()}, [], {}, 0
    for half in (False, True):
        net = graphs.Halved(copy.deepcopy(m)) if half else m
        torch.onnx.export(net, x, str(whole), input_names=list(given), output_names=[got], dynamic_axes={k: AXES[k] for k in (*given, got) if k in AXES}, opset_version=17, dynamo=False, do_constant_folding=False, training=torch.onnx.TrainingMode.PRESERVE)
        g = onnx.load(str(whole)); whole.unlink(); casts = []
        for i in list(g.graph.initializer):
            n = i.name.removeprefix("m.")
            if n not in own:
                assert int(np.prod(i.dims)) <= 64 or isinstance(getattr(m, "dec", None), Refine), (name, i.name, list(i.dims))  # nobody's voice stays in the graph
                continue
            size = 4 * int(np.prod(i.dims))
            if n not in places:
                op = ("norm", n[:-6] + "weight_v", n[:-6] + "weight_g") if n[:-6] + "weight_v" in tensors else ("copy", n); assert op[1] in tensors, n
                table.append(f"{op[0]}\t{at}\t{size // 4}\t" + ("0\t" if op[0] == "norm" else "") + "\t".join("weight." + k for k in op[1:])); places[n] = at
                at += -(-size // 4096) * 4096 if size > 4096 else -(-size // 64) * 64
            if half:
                w = onnx.TensorProto(name=i.name + "_32", data_type=onnx.TensorProto.FLOAT, dims=list(i.dims)); graphs.outside(w, places[n], size, weights, False)
                g.graph.initializer.append(w); g.graph.initializer.remove(i); casts.append(onnx.helper.make_node("Cast", [w.name], [i.name], to=onnx.TensorProto.FLOAT16))
            else: graphs.outside(i, places[n], size, weights, False)
        assert set(places) == own, own - set(places)
        [g.graph.node.insert(k, c) for k, c in enumerate(casts)]
        for n in g.graph.node: n.ClearField("doc_string")
        g.producer_name = "ZYGOTE VOICE"; box[name + (".card.onnx" if half else ".onnx")] = g.SerializeToString()
    box[name + ".txt"] = ("\n".join(["zygote weights 1", "file\ta voice of RVC or Applio", "bytes\t1", "sha256\t" + "0" * 64, f"size\t{at}", *table]) + "\n").encode()
    numbers = np.zeros(at, np.uint8)
    for n, p in m.named_parameters():
        b = np.ascontiguousarray(p.detach().numpy(), np.float32); numbers[places[n]: places[n] + b.nbytes] = np.frombuffer(b.tobytes(), np.uint8)
    numbers.tofile(there / f"{weights}.weights"); y, far = example(m, 87, 5), []
    for half in (False, True):  # another length, in both kinds
        (there / "try.onnx").write_bytes(box[name + (".card.onnx" if half else ".onnx")])
        a = ort.InferenceSession(str(there / "try.onnx"), providers=["CPUExecutionProvider"]).run(None, dict(zip(given, (v.numpy() for v in y))))[0]; far.append(float(np.abs(a - m(*y).numpy()).max()))
    (there / "try.onnx").unlink()
    print(f"{name}: {len(box[name + '.onnx']) / 1e3:.0f} KB, {len(table)} tensors, {at / 1e6:.0f} MB; ONNX Runtime at another length {far[0]:.1e}, in 16 bits {far[1]:.1e} (loudest {float(m(*y).abs().max()):.2f})", flush=True)
    assert far[0] < 2e-4 * max(1.0, float(m(*y).abs().max()))


def theirs(version, f0, vocoder, rates, tensors=None, seed=0):
    """Applio's own network for such a voice, with the numbers of a published one or with any; and these numbers under the names of a finished .pth."""
    if str(APPLIO) not in sys.path: sys.path.insert(0, str(APPLIO))
    from rvc.lib.algorithm.synthesizers import Synthesizer
    rate, u, k = RATES[rates]; torch.manual_seed(seed)
    config = [1025, 32, D, D, WIDE, HEADS, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5]] * 3, list(u), 512, list(k), len(tensors["emb_g.weight"]) if tensors else 3, WHO, rate]
    a = Synthesizer(*config, use_f0=f0, text_enc_hidden_dim=768 if version == "v2" else 256, vocoder=vocoder).eval().requires_grad_(False)
    new = lambda s: s.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1")
    if tensors:
        left = a.load_state_dict({new(q): v.float() for q, v in tensors.items() if not q.startswith("enc_q")}, strict=False); assert not left.unexpected_keys and all(q.startswith("enc_q") for q in left.missing_keys), left
    else:  # any numbers, none of them nothing: the last layer of every coupling begins as zero
        for q, v in a.named_parameters():
            if ".post." in q: v.data.normal_(0, 0.01)
            elif q.endswith((".gamma", ".beta")): v.data.normal_(float(q.endswith("gamma")), 0.05)  # equal ones would be kept once in the graph
            elif ".m_source." in q or q.endswith("0.weight") and ".blocks." in q or q.endswith("2.weight") and ".blocks." in q: v.data.normal_(0.05, 0.02)
    old = lambda s: s.replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v")
    return a, {old(q): v for q, v in a.state_dict().items() if not q.startswith("enc_q")}, config


def beside_applio(a, words, sound, table, seed=3, T=60, who=1):
    """The same question to both, with the same noise: the largest difference of the sound."""
    rng = np.random.default_rng(seed); x = example(words, T, seed); told = words(*x); m, logs = told.split(D, 1); n = torch.from_numpy(rng.standard_normal((1, D, T)).astype(np.float32))
    z = m + torch.exp(logs) * n * 0.66666; g = table[who][None]
    f = 150 * 2 ** (0.3 * np.sin(np.arange(T) / 7)); f[T // 2: T // 2 + 5] = 0; t = lambda v: torch.from_numpy(np.asarray(v, np.float32))[None]
    more = [] if sound.make == "plain" else [t(sines(sound.make, f, sound.rate, sound.hop, rng))]
    if sound.make == "refine": more += [t(v) for v in grains(sound.rates, T, rng)]
    ours = sound(z, g, *more)
    M, L, mask = a.enc_p(x[0], x[1].long() if len(x) > 1 else None, torch.tensor([T])); G = a.emb_g(torch.tensor([who])).unsqueeze(-1)
    Z = a.flow((M + torch.exp(L) * n * 0.66666) * mask, mask, g=G, reverse=True)
    if sound.make == "plain": out = a.dec(Z, g=G)
    elif sound.make == "hifi": a.dec.m_source.l_sin_gen.forward = lambda *_: (more[0].transpose(1, 2), None, None); out = a.dec(Z, t(f), g=G)
    elif sound.make == "mrf": a.dec.m_source.l_sin_gen.forward = lambda *_: (more[0].transpose(1, 2), None, None); out = a.dec(Z, t(f), g=G)
    else:
        a.dec.m_source.forward = lambda *_: a.dec.m_source.merge(more[0].transpose(1, 2)); calls = iter([(s, d) for s in range(4) for d in range(6)]); real = torch.randn_like
        torch.randn_like = lambda v, **_: (lambda s, d: sound.dec.upsample_conv_blocks[s].noise(more[1 + s], d, v.shape[2]))(*next(calls))
        try: out = a.dec(Z, t(f), g=G)
        finally: torch.randn_like = real
    return float((ours - out[:, 0]).abs().max()), float(out.abs().max())


@torch.no_grad()
def main():
    from . import graphs
    box, own = {}, lambda f: (lambda c: c.get("model", c.get("weight")))(torch.load(APPLIO / f"rvc/models/pretraineds/{f}.pth", map_location="cpu", weights_only=True))
    published = {("v2", "hifi", r): f"hifi-gan/f0G{r}k" for r in ("32", "40", "48")} | {("v2", "refine", r): f"refinegan/f0G{r}k" for r in ("24", "32")}
    for make, all_rates in MAKES.items():
        for r in all_rates:
            version = "v1" if r.endswith("a") or (make == "plain" and r == "40") else "v2"; f = published.get((version, make, r))
            a, tensors, config = theirs(version, make != "plain", {"mrf": "MRF HiFi-GAN", "refine": "RefineGAN"}.get(make, "HiFi-GAN"), r, own(f) if f else None)
            words, sound = fill(Words(768 if version == "v2" else 256, make != "plain"), tensors), fill(Sound(make, r), tensors)
            far, loud = beside_applio(a, words, sound, tensors["emb_g.weight"].float()); w, s = kind(config, version, make != "plain", {"mrf": "MRF HiFi-GAN", "refine": "RefineGAN"}.get(make, "HiFi-GAN"))
            print(f"{s} ({version}, {f or 'any numbers'}): {far:.1e} away from Applio's code, loudest {loud:.2f}", flush=True); assert far < 1e-4 * max(1.0, loud) and loud > 1e-3 and s == f"rvc_sound_{make}_{r}"
            if w + ".onnx" not in box: graph(words, w, tensors, box)
            graph(sound, s, tensors, box)
    w = "rvc_words_768"  # version 2 without a pitch
    if w + ".onnx" not in box: a, tensors, _ = theirs("v2", False, "HiFi-GAN", "40"); words = fill(Words(768, False), tensors); print(beside_applio(a, words, fill(Sound("plain", "40"), tensors), tensors["emb_g.weight"].float())); graph(words, w, tensors, box)
    with zipfile.ZipFile(graphs.OUT / "rvc.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n in sorted(box): z.writestr(zipfile.ZipInfo(n, (2026, 12, 30, 0, 0, 0)), box[n], zipfile.ZIP_DEFLATED, 9)
    print(f"rvc.zip: {len(box)} files, {sum(map(len, box.values())) / 1e6:.1f} MB in {(graphs.OUT / 'rvc.zip').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__": main()
