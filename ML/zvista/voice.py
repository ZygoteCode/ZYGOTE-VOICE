"""A voice in closed form, from the answers of the core to envelopes that could be the voice's own (docs/mathematics/transport.md).

0. Accent: two people hardly ever make a sound the same way. The content of what is said moves about half of the way to its nearest neighbours
   among the sounds of the reference.
1. Operator (net.Core.adapt): a linear map from learnt features to envelopes, fitted to the reference.
2. Memory: what the operator leaves over in the reference comes back where something alike is said. Operator and memory are one Gaussian
   process with two kernels, one linear in the features, one local in the content: y = W phi + m(c), cov m(c) m(c') = amount exp(-|c-c'|^2 / 2 reach^2).
3. Transport over the bands: the answers are means, and means are not distributed like a voice. T carries their covariance A onto that of
   voices, B, with the least movement (transport.py).
4. Transport in time: the answers also move too slowly. Over the bands the cosines are nearly independent, over time every one of them is
   nearly stationary; for stationary Gaussian processes the optimal transport is a filter whose gain is the root of the ratio of the two
   spectra. The one of least delay needs no look into the future.
3 and 4 are measured once for a core, on voices that it has not learnt from, and serve every voice. The plug-in does the same
(Source/DSP/Identity/VoiceModel.cpp)."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .losses import pitch_of
from .net import BANDS, cosines
from .transport import PARTS, gauss, monge

W = 16         # frames of a window in which movement is measured: 186 ms
TAPS = 4       # of the filters: this frame and the three before it
LOUDEST = 2.5  # no cosine is moved more than this many times as much as the answers move by themselves
AMOUNT, REACH, MOST = 2.0, 9.0, 3000  # of the memory: trust, distance in the content, sounds that are kept
ACCENT, NEIGHBOURS, FEW = 0.6, 8, 600  # how far towards how many neighbours; with so many sounds in the memory half of the way is left


@dataclass
class Finish:
    """What belongs to a core beside its weights."""
    bands: torch.Tensor  # (2, 80, 80)
    time: torch.Tensor   # (2, 80, TAPS): filter of every cosine, the first tap for the frame itself
    amount: float = AMOUNT
    reach: float = REACH
    surface: torch.Tensor = None  # (features + 1, 128): what spectrograms show beyond the envelopes (surface.py); only a core for files needs it

    def state(self):
        return dict(bands=self.bands.cpu(), time=self.time.cpu(), amount=self.amount, reach=self.reach) | ({} if self.surface is None else dict(surface=self.surface.cpu()))

    @staticmethod
    def of(s, device="cuda"):
        return Finish(s["bands"].to(device), s["time"].to(device), float(s["amount"]), float(s["reach"]), s["surface"].to(device) if "surface" in s else None)


def steps(c):
    """Content as the memory of the plug-in keeps it: sixteenths, one byte."""
    return (c.float() * 16).round().clamp(-127, 127) / 16


def near(a, b, amount, reach):
    return amount * torch.exp(-0.5 * torch.cdist(a, b).square() / reach ** 2)


@torch.no_grad()
def remember(m, ref, phi, op, amount=AMOUNT, reach=REACH, most=MOST):
    """Keys (M, 256), what comes back for each (M, 160), and how well each is heard (M), negative without a pitch. ref: tensors of one reference
    (1, T, ..), phi: its features."""
    c, rest = steps(ref["content"][0]), (ref["y"] - m.answer(phi, op))[0] * ref["seen"][0]
    keep = torch.nonzero(ref["wn"][0] > 0.05)[:, 0]
    if len(keep) > most:
        keep = keep[torch.linspace(0, len(keep) - 1, most, device=keep.device, dtype=torch.float64).round().long()]
    c, rest, out = c[keep], rest[keep], []
    K = near(c, c, amount, reach)
    for s, w in PARTS:  # a frame that is hardly heard has hardly a say
        u = ref[w][0][keep].sqrt()
        L = torch.linalg.cholesky(K * u[:, None] * u + torch.eye(len(c), device=c.device))
        out.append(u[:, None] * torch.cholesky_solve(u[:, None] * rest[:, s], L))
    how = (ref["wn"][0][keep] * 127).round().clamp(1, 127)
    return c, torch.cat(out, -1), torch.where(ref["perf"][0, keep, 0] > 0.5, how, -how)


def lean(content, voiced, memory, share=ACCENT, count=NEIGHBOURS):
    """What is said (T, 256), the way the voice of the memory says it; sounds with a pitch among those with one, and the others among theirs. The
    weight of a neighbour is the inverse of its squared distance less that of the first one that is left out: who comes in or goes out does so
    with no weight, and nothing jumps."""
    keys, _, how = memory
    if share <= 0 or not len(keys):
        return content
    d = torch.cdist(steps(content), keys).square().masked_fill((voiced[:, None] > 0.5) != (how[None] > 0), 1e6)
    e, i = d.topk(min(count + 1, len(keys)), 1, largest=False)
    w = (1 / e.clamp(min=0.25)) * (e < 1e6)
    w = (w - 0.98 * w[:, -1:]).clamp(min=0) * (torch.arange(e.shape[1], device=e.device) < count) if e.shape[1] > count else w  # not all of it: equally near ones weigh the same
    w = w * how[i].abs()  # what is hardly heard in the recording is no example of anything
    all_ = w.sum(1, keepdim=True)
    share = share * len(keys) / (len(keys) + FEW)
    return torch.where(all_ > 0, content + share * ((keys[i] * (w / all_.clamp(min=1e-12))[..., None]).sum(1) - content), content)


def tell(m, phi, content, op, memory=None, amount=AMOUNT, reach=REACH):
    """Answers (T, 160) of the operator (1, n, 160) and its memory."""
    y = m.answer(phi, op)[0]
    return y if memory is None else y + near(steps(content[0]), memory[0], amount, reach) @ memory[1]


def middle(ref, told=None):
    """What the voice does on average, partials and breath each where they are heard. told: the operator's answers to the reference (T, 160), which
    speak for bands that the reference does not have."""
    c = torch.cat([gauss(ref["y"][0][:, s], ref[w][0])[0] for s, w in PARTS])
    if told is None or bool((ref["seen"] > 0).all()):
        return c
    return torch.where(ref["seen"][0] > 0, c, torch.cat([gauss(told[:, s], ref[w][0])[0] for s, w in PARTS]))


def through(y, taps):
    """Filters every column of (T, n) with its own taps (n, k); before the beginning the first frame stood still."""
    x = F.pad(y.T[None], (taps.shape[-1] - 1, 0), mode="replicate")
    return F.conv1d(x, taps.flip(-1)[:, None], groups=len(taps))[0].T


def finish(y, centre, f, D=None):
    """Transport over bands and time of answers (T, 160) around the middle of the voice."""
    D = cosines(y.device) if D is None else D
    d = y - centre
    return (centre + torch.cat([through((d[:, s] @ f.bands[i]) @ D.T, f.time[i]) @ D for i, (s, _) in enumerate(PARTS)], -1)).clamp(-160, 40)  # no voice goes there; the limits of the plug-in


class Voice:
    """Everything that a reference gives, for a core m with its Finish f. ref: tensors as judge.tensors makes them. takes: how many frames every
    recording in it has; the network then hears them one by one, as the plug-in does (None: as one)."""
    def __init__(self, m, f, ref, takes=None):
        self.m, self.f = m, f
        with torch.no_grad(), torch.autocast("cuda", torch.float16, ref["y"].is_cuda):
            y = torch.where(ref["seen"][:, None] > 0, ref["y"], -45.0)
            self.g = m.identity(y, ref["perf"], ref["content"], torch.ones_like(ref["wn"]))
            cut = lambda x: x.split(takes or x.shape[1], 1)
            phi = torch.cat([m.phi(c, p, self.g) for c, p in zip(cut(ref["content"]), cut(ref["perf"]))], 1)
        ref = dict(ref, y=y)
        self.op = m.adapt(phi, y, ref["wh"], ref["wn"], ref["seen"])
        self.memory = remember(m, ref, phi, self.op, f.amount, f.reach) if f is not None and f.amount > 0 else None
        self.middle = middle(ref, m.answer(phi, self.op)[0])

    @torch.no_grad()
    def raw(self, q, accent=ACCENT):
        """Operator and memory for one sentence (1, T, ..)."""
        c = q["content"]
        if self.memory is not None:
            c = lean(c[0], q["perf"][0, :, 0], self.memory, accent)[None]
        with torch.autocast("cuda", torch.float16, q["perf"].is_cuda):
            phi = self.m.phi(c, q["perf"], self.g)
        return tell(self.m, phi, c, self.op, self.memory, *((self.f.amount, self.f.reach) if self.memory is not None else ()))

    def __call__(self, q, accent=ACCENT):
        """Envelopes (1, T, 160), before they are brought to the loudness."""
        return finish(self.raw(q, accent), self.middle, self.f)[None]


# ---- measured once for a core ---------------------------------------------------------------------------------

def movement(ys, ws, centres):
    """Mean square of every cosine over time and bands, (2, 16, 80), over the windows of 16 frames that are heard as a whole."""
    D = cosines(centres[0].device)
    t = torch.arange(W, device=D.device)
    A = torch.cos(torch.pi * t[:, None] * (t + 0.5) / W)
    A = A / A.norm(dim=1, keepdim=True) * torch.sin(torch.pi * (t + 0.5) / W)
    out = []
    for i, (s, _) in enumerate(PARTS):
        p, n = 0.0, 0.0
        for y, w, c in zip(ys, ws, centres):
            if len(y) >= W:
                u = (w[i].unfold(0, W, W // 2).amin(1) > 0.5).to(D.dtype)
                x = A @ (y.to(D.device).float() - c)[:, s].unfold(0, W, W // 2).transpose(1, 2) @ D.T
                p = p + (x.square() * u[:, None, None]).sum(0); n = n + u.sum()
        out.append(p / n.clamp(min=1))
    return torch.stack(out)


def taps_of(gain):
    """Filters (.., TAPS) of least delay whose gain at the frequencies pi j / 16 comes near `gain` (.., 16)."""
    N = 64
    g = F.interpolate(gain.log().reshape(-1, 1, W), N // 2 + 1, mode="linear", align_corners=False)[:, 0].double()
    c = torch.fft.irfft(g.to(torch.complex128), N)  # real cepstrum, folded to one side
    c[:, 1: N // 2] *= 2; c[:, N // 2 + 1:] = 0
    h = torch.fft.irfft(torch.exp(torch.fft.rfft(c)), N)[:, :TAPS] * torch.cos(torch.linspace(0, torch.pi / 2, TAPS + 1, device=g.device, dtype=g.dtype)[:-1])
    h = h * (g[:, :1].exp() / h.sum(1, keepdim=True))  # what stands still keeps its place
    return h.reshape(*gain.shape[:-1], TAPS).float()


def match(answers, heard, refs, centres, amount=AMOUNT, reach=REACH):
    """The Finish of a core. answers: what its voices answer (operator and memory) to the sentences of others, (T, 160) each; heard: (wh, wn) of
    those sentences; refs: the reference of every answer; centres: its middle()."""
    dev = centres[0].device
    B = [torch.stack([gauss(r["y"][0][:, s].to(dev), r[w][0].to(dev))[1] for r in {id(r): r for r in refs}.values()]).mean(0) for s, w in PARTS]
    A = [torch.stack([gauss(y[:, s].to(dev).float(), h[i])[1] for y, h in zip(answers, heard)]).mean(0) for i, (s, _) in enumerate(PARTS)]
    T = torch.stack([monge(a, b) for a, b in zip(A, B)])
    carried = [(lambda d: c + torch.cat([d[:, s] @ T[i] for i, (s, _) in enumerate(PARTS)], -1))(y.to(dev).float() - c) for y, c in zip(answers, centres)]
    k = torch.ones(1, 1, 3, 7, device=dev) / 21  # neighbouring cosines say the same
    soft = lambda x: torch.exp(F.conv2d(F.pad(x.clamp(min=1e-6).log()[:, None], (3, 3, 1, 1), mode="replicate"), k)[:, 0])
    own = {id(r): (r, c) for r, c in zip(refs, centres)}.values()
    gain = (soft(movement([r["y"][0] for r, _ in own], [[r[w][0].to(dev) for _, w in PARTS] for r, _ in own], [c for _, c in own])) / soft(movement(carried, heard, centres))).sqrt().clamp(1 / LOUDEST, LOUDEST)
    return Finish(T, taps_of(gain.transpose(1, 2)), amount, reach)


@torch.no_grad()
def of_network(m, exam, sec=60, frames=300, choir=24, least=9.0, amount=AMOUNT, reach=REACH):
    """The Finish of a network for the plug-in, from the readers of an exam: every one of them tells what the others say. Singers are served as well by
    it as by one of their own (docs/validation/results.md), and there are too few of them to measure one."""
    R = {}
    for name in exam.c.names:
        r = exam.reference(name, sec)
        sung = sum(exam.c.items[i]["kind"] == "singing" for i, _, _ in exam.ref[name]) > 0.5 * len(exam.ref[name])
        if not sung and float(r["wh"].sum()) / 86.13 > least and r["y"].shape[1] >= frames:
            R[name] = {k: v.cpu() for k, v in r.items()}
    mu = {n: float((r["perf"][0, :, 2] * r["perf"][0, :, 0]).sum() / r["perf"][0, :, 0].sum().clamp(min=1)) for n, r in R.items()}
    answers, heard, refs, centres = [], [], [], []
    names, blank = sorted(R), Finish(None, None, amount, reach)
    for i, name in enumerate(names):
        v = Voice(m, blank, {k: x.cuda() for k, x in R[name].items()})
        others = names[:i] + names[i + 1:]
        for k in torch.linspace(0, len(others) - 1, min(choir, len(others))).round().long().tolist():
            o = R[others[k]]
            a = (o["y"].shape[1] - frames) // 2
            q = {n: o[n][:, a: a + frames].cuda() for n in ("content", "perf", "wh", "wn")}
            if float(q["wn"].sum()) < 40:
                continue
            q["perf"] = q["perf"].clone(); q["perf"][..., 2] += q["perf"][..., 0] * (mu[name] - mu[others[k]])
            answers.append(v.raw(q).half()); heard.append((q["wh"][0], q["wn"][0])); refs.append(R[name]); centres.append(v.middle)
    f = match(answers, heard, refs, centres, amount, reach)
    e = [torch.linalg.eigvalsh(t) for t in f.bands]
    print(f"finish from {len(names)} voices: partials x {float(e[0][0]):.2f} to {float(e[0][-1]):.2f}, breath x {float(e[1][0]):.2f} to {float(e[1][-1]):.2f}, quickest movement x {float(f.time[..., 0].max()):.2f}", flush=True)
    return f
