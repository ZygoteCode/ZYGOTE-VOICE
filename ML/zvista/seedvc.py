"""Seed-VC (Liu 2024, github.com/Plachtaa/seed-vc, GPL-3.0), its network for singing at 44.1 kHz: a strong open rival that copies a voice from one
recording without training. It is here to be measured on our own exam. Written from the published structure; only the weights are theirs:

  network   Hugging Face Plachta/Seed-VC, DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth (GPL-3.0)
  content   Whisper small (whisper.py), voice: CAMPPlus of 3D-Speaker (Apache 2.0), pitch: RMVPE (rmvpe.py), sound: BigVGAN v2 (vocoder.py)

Laboratory only. Pickled files are opened as tensors only.

    python -m zvista.seedvc <source.wav> <reference.wav> <out.wav> [octaves]        (inside ML/; octaves: nothing = to the usual pitch of the voice)"""
import math, os, sys

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
from scipy.signal import butter, sosfiltfilt
from torch import nn

from . import data, height as above, mouth, rmvpe, vocoder, whisper
from .measure import to16k
from .vocoder import PRE

D, MELS, DEEP, WINDOW, KEPT = 768, 128, 17, 44100 // 512 * 30, 20  # WINDOW: frames that it sees at once (30 s); KEPT: seconds of the reference, so that ten seconds of song fit beside it
TOLD = "tell-a"  # the run of tools/tell_words.py that is told what is said
EAR = "final-words"  # the run of tools/heal_words.py that reads what is said in a ruined recording
QUICK = "quick-2", "quick-mend-2"  # the ears that hear a moment at a time: for good recordings, for ruined ones


class Shift(nn.Module):
    """Root mean square normalisation whose gain and offset depend on the moment of the walk."""
    def __init__(self):
        super().__init__(); self.scale, self.say = nn.Parameter(torch.ones(D)), nn.Linear(D, 2 * D)

    def forward(self, x, t):
        a, b = self.say(t).chunk(2, -1); y = x.float(); return a * ((y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)).type_as(x) * self.scale) + b


class Layer(nn.Module):
    def __init__(self, heads=12, wide=2048):
        super().__init__()
        self.n1, self.n2, self.heads = Shift(), Shift(), heads; self.qkv, self.o, self.a, self.gate, self.b = (nn.Linear(i, o, bias=False) for i, o in ((D, 3 * D), (D, D), (D, wide), (D, wide), (wide, D))); self.skip = nn.Linear(2 * D, D)

    def forward(self, x, t, turn, beside=None):
        if beside is not None: x = self.skip(torch.cat([x, beside], -1))
        q, k, v = (y.unflatten(2, (self.heads, -1)).transpose(1, 2) for y in self.qkv(self.n1(x, t)).chunk(3, -1))
        x = x + self.o(F.scaled_dot_product_attention(rotate(q, turn), rotate(k, turn), v).transpose(1, 2).flatten(2))
        y = self.n2(x, t); return x + self.b(F.silu(self.a(y)) * self.gate(y))


def rotate(x, turn):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1); c, s = turn; return torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2).type_as(x)


class Window(nn.Module):
    """Ours: the performance itself, as mouth.view shows it (or, for a bad recording that is to be mended, its own spectrogram), beside the words. Its last weights begin at zero: a
    network that has never looked through it goes on as before."""
    def __init__(self, seen=48, wide=512):
        super().__init__(); self.a, self.c, self.b = nn.Linear(seen, wide), nn.Conv1d(wide, wide, 5, padding=2), nn.Linear(wide, D); nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, v): return self.b(F.silu(self.c(F.silu(self.a(v)).transpose(1, 2)).transpose(1, 2)))


class Walker(nn.Module):
    """Which way a spectrogram has to go from noise at the moment t."""
    def __init__(self, seen=0):
        super().__init__(); self.window = Window(seen) if seen else None
        self.said, self.mix = nn.Linear(D, D), nn.Linear(D + 2 * MELS + 192, D); self.time = nn.Sequential(nn.Linear(256, D), nn.SiLU(), nn.Linear(D, D)); self.layers = nn.ModuleList(Layer() for _ in range(DEEP)); self.last = Shift()
        self.out = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, MELS)); self.register_buffer("freqs", torch.exp(-math.log(10000) * torch.arange(128) / 128), False)

    def forward(self, x, known, said, voice, t, free=None, seen=None):
        """x, known: (B, T, 128); said: (B, T, 768); voice: (B, 192); t: (B,); free (B,): these are told nothing, in the way that it has learnt (nothing after the first layer;
        its published use gives nothing before it, and the layer adds its offset: no difference to the ear of any judge). seen: (B, T, 48), through the window; None or zeros: nothing."""
        with torch.autocast(x.device.type, enabled=False): w = 1000 * t[:, None].float() * self.freqs; w = torch.cat([w.cos(), w.sin()], -1); a = torch.outer(torch.arange(x.shape[1], device=x.device).float(), 10000 ** (-torch.arange(0, 64, 2, device=x.device).float() / 64)); turn = a.cos(), a.sin()
        t = self.time(w.to(self.time[0].weight.dtype))[:, None]; told = torch.cat([known, self.said(said), voice[:, None].expand(-1, x.shape[1], -1)], -1); told = told if free is None else told * (~free)[:, None, None]; x = self.mix(torch.cat([x, told], -1)); kept = []
        if self.window is not None and seen is not None: x = x + self.window(seen) * (1.0 if free is None else (~free)[:, None, None])
        for i, l in enumerate(self.layers):
            x = l(x, t, turn, kept.pop() if i > DEEP // 2 else None)
            if i < DEEP // 2: kept.append(x)
        return self.out(self.last(x, t))


class Guide(nn.Module):
    """What is said and the pitch, brought to the frames of the spectrogram."""
    LOW, HIGH = (1127 * math.log(1 + f / 700) for f in (50, 1100))

    def __init__(self):
        super().__init__()
        self.into, self.notes = nn.Linear(D, D), nn.Embedding(256, D); self.net = nn.Sequential(*[m for _ in range(4) for m in (nn.Conv1d(D, D, 3, 1, 1), nn.GroupNorm(1, D), nn.Mish())], nn.Conv1d(D, D, 1))

    def forward(self, said, f0, n, fine=None):
        """said (1, 50 a second, 768), f0 (1, 100 a second) Hz, 0 without a pitch -> (1, n, 768). fine: ours, None as published: the pitch at the very middle of every frame of the
        spectrogram and `fine` ms later (published: the value before it, 11 ms early on the mean), and between two of the 254 steps of the table (15 to 25 cents wide where
        people sing) a mixture of both."""
        fit = lambda x: F.interpolate(x.transpose(1, 2), size=n, mode="nearest"); place = lambda f: (1127 * torch.log(1 + f / 700) - self.LOW) * 254 / (self.HIGH - self.LOW) + 1
        if fine is None: note = fit(self.notes(torch.where(f0 > 1, place(f0), torch.ones_like(f0)).round().long().clamp(1, 255)))
        else:
            t = ((torch.arange(n, device=f0.device) + 0.5) * data.HOP / data.FS * 100 + fine / 10).clamp(0, f0.shape[1] - 1.001); i = t.floor().long(); u = t - i; x, y = f0[:, i], f0[:, i + 1]; both = (x > 1) & (y > 1)
            f = torch.where(both, torch.exp(torch.log(x.clamp(min=1)) * (1 - u) + torch.log(y.clamp(min=1)) * u), torch.where(u < 0.5, x, y)); q = place(f).clamp(1, 254.999); j = q.floor().long(); v = (q - j)[..., None]
            note = torch.where((f > 1)[..., None], self.notes(j) * (1 - v) + self.notes(j + 1) * v, self.notes.weight[1]).transpose(1, 2)
        return self.net(fit(self.into(said)) + note).transpose(1, 2)


class Voice:
    """CAMPPlus: 192 numbers that tell who speaks. Straight from the table of its weights."""
    def __init__(self, device="cuda"):
        self.w = {k.replace("xvector.", ""): v.to(device) for k, v in torch.load(PRE / "campplus/campplus_cn_common.bin", map_location="cpu", weights_only=True).items()}

    def norm(self, k, x): w = self.w; return F.batch_norm(x, w[k + ".running_mean"], w[k + ".running_var"], w.get(k + ".weight"), w.get(k + ".bias"))

    def conv(self, k, x, **how): return (F.conv2d if x.dim() == 4 else F.conv1d)(x, self.w[k + ".weight"], self.w.get(k + ".bias"), **how)

    @torch.inference_mode()
    def __call__(self, x16):
        """Samples at 16 kHz, one sound or several of one length, (B, N) -> (B, 192)"""
        x = torch.as_tensor(np.ascontiguousarray(x16, np.float32) if isinstance(x16, np.ndarray) else x16).float().to(self.w["head.conv1.weight"].device); return self.told(torch.stack([kaldi.fbank(v[None], num_mel_bins=80, dither=0, sample_frequency=16000) for v in (x if x.dim() == 2 else x[None])]))

    BRIDGE = data.audio.ROOT / "ML/exports/bridge.npy"

    def seen(self, look):
        """The same from the spectrogram that the engine makes (B, rows, 128), and with a way back to it for learning (tune.loss). The 80 bands that this network knows are the best linear
        guess from three rows of ours, solved once over 200 people (bridge()). Between two such prints the right one of 40 people comes first in 95 of 100 cases, between two of the sound
        in 98; a print of this kind and one of the sound are not to be compared with each other."""
        if not hasattr(self, "lay"): self.lay = torch.from_numpy(np.load(self.BRIDGE)).float().to(look.device)
        with torch.autocast(look.device.type, enabled=False): x = self.three(look.float()); return self.told(x @ self.lay[:-1] + self.lay[-1])

    @staticmethod
    def three(look):
        """(B, rows, 128) -> every hundredth of a second itself, the one before and the one after, (B, T, 384)"""
        x = F.interpolate(look.clamp(min=-9).transpose(1, 2), size=max(20, round(look.shape[1] * data.HOP / data.FS * 100)), mode="linear", align_corners=False); return torch.cat([torch.roll(x, 1, 2), x, torch.roll(x, -1, 2)], 1).transpose(1, 2)

    @staticmethod
    def bridge(sounds):
        """Least squares over recordings at 44.1 kHz (mono, floats): from our rows to the bands of kaldi.fbank, where somebody speaks."""
        mel = vocoder.Mel(); A, B = torch.zeros(385, 385, dtype=torch.float64), torch.zeros(385, 80, dtype=torch.float64)
        for v in sounds:
            y = kaldi.fbank(torch.from_numpy(to16k(v, data.FS).astype(np.float32))[None], num_mel_bins=80, dither=0, sample_frequency=16000); x = Voice.three(mel(torch.from_numpy(v)[None]).transpose(1, 2))[0]; n = min(len(x), len(y)); x, y = torch.cat([x[:n], torch.ones(n, 1)], 1).double(), y[:n].double(); w = (y.mean(1) > y.mean(1).max() - 11).double()[:, None]; A += x.T @ (w * x); B += x.T @ (w * y)
        np.save(Voice.BRIDGE, torch.linalg.solve(A + 1e-3 * A.diag().mean() * torch.eye(385, dtype=torch.float64), B).float().numpy())

    def told(self, x):
        """80 bands every hundredth of a second (B, T, 80) -> (B, 192)"""
        x = (x - x.mean(1, keepdim=True)).transpose(1, 2)[:, None]; r = F.relu
        x = r(self.norm("head.bn1", self.conv("head.conv1", x, padding=1)))
        for k in ("layer1.0", "layer1.1", "layer2.0", "layer2.1"):
            k, s = "head." + k, (2 if k[-1] == "0" else 1, 1); y = self.norm(k + ".bn2", self.conv(k + ".conv2", r(self.norm(k + ".bn1", self.conv(k + ".conv1", x, stride=s, padding=1))), padding=1))
            x = r(y + (self.norm(k + ".shortcut.1", self.conv(k + ".shortcut.0", x, stride=s)) if k + ".shortcut.0.weight" in self.w else x))
        x = r(self.norm("head.bn2", self.conv("head.conv2", x, stride=(2, 1), padding=1))).flatten(1, 2); x = r(self.norm("tdnn.nonlinear.batchnorm", self.conv("tdnn.linear", x, stride=2, padding=2)))
        for b, (n, gap) in enumerate(((12, 1), (24, 2), (16, 2)), 1):
            for j in range(1, n + 1):
                k = f"block{b}.tdnnd{j}."; y = r(self.norm(k + "nonlinear2.batchnorm", self.conv(k + "linear1", r(self.norm(k + "nonlinear1.batchnorm", x))))); near = F.avg_pool1d(y, 100, 100, ceil_mode=True).repeat_interleave(100, 2)[..., : y.shape[2]]
                x = torch.cat([x, self.conv(k + "cam_layer.linear_local", y, padding=gap, dilation=gap) * torch.sigmoid(self.conv(k + "cam_layer.linear2", r(self.conv(k + "cam_layer.linear1", y.mean(2, keepdim=True) + near))))], 1)
            x = self.conv(f"transit{b}.linear", r(self.norm(f"transit{b}.nonlinear.batchnorm", x)))
        x = r(self.norm("out_nonlinear.batchnorm", x)); return self.norm("dense.nonlinear.batchnorm", self.conv("dense.linear", torch.cat([x.mean(2), x.std(2)], 1)[..., None])[..., 0])


LEFT = ("x_embedder.", "cond_embedder.", "content_mask_embedder.", "skip_linear.", "input_pos", "t_embedder2.", "conv1.", "conv2.", "res_projection.", "embedding.", "mask_token", "f0_mask")  # in the file, used by nobody


def whole(state):
    """Weight normalisation folded into plain weights."""
    out = {k: v for k, v in state.items() if not k.endswith(("weight_g", "weight_v"))}
    for k, g in state.items():
        if k.endswith("weight_g"): v = state[k[:-1] + "v"]; out[k[:-2]] = v * g / v.flatten(1).norm(dim=1).view(g.shape)
    return out


def load(device="cuda", seen=0):
    """The published networks. seen: how many numbers a row the window has, if there is to be one"""
    s = torch.load(PRE / "seedvc/svc_44k_v2.pth", map_location="cpu", weights_only=True)["net"]; made = []
    for part, net, names in (("cfm", Walker(seen), (("estimator.", ""), ("transformer.layers.", "layers."), ("transformer.norm.", "last."), ("attention_norm.", "n1."), ("ffn_norm.", "n2."), ("project_layer.", "say."), ("norm.weight", "scale"), ("attention.wqkv", "qkv"), ("attention.wo", "o"), ("feed_forward.w1", "a"),
                                                ("feed_forward.w3", "gate"), ("feed_forward.w2", "b"), ("skip_in_linear", "skip"), ("cond_projection", "said"), ("cond_x_merge_linear", "mix"), ("t_embedder.mlp", "time"), ("final_mlp", "out"))),
                             ("length_regulator", Guide(), (("content_in_proj", "into"), ("f0_embedding", "notes"), ("model.", "net.")))):
        t = {}
        for k, v in whole({k.removeprefix("module."): v for k, v in s[part].items()}).items():
            for a, b in names: k = k.replace(a, b, 1)
            if not k.startswith(LEFT): t[k] = v.float()
        gone = net.load_state_dict(t, strict=False); assert not gone.unexpected_keys and all(k.startswith("window.") for k in gone.missing_keys), gone; made.append(net.eval().requires_grad_(False).to(device))
    return made


def held(f, calm=21, rest=20, cents=80):
    """Share of the time with a pitch in which its course under any vibrato (the mean over a fifth of a second) rests within 80 cents for a fifth of a second. Of 100 references
    of the exam people who speak reach 0.41 at the most, people who sing 0.51 at the least. f: Hz, 100 a second."""
    on = f > 1; n = calm + rest - 1
    if on.sum() < 50 or len(f) < 2 * n: return 0.0
    l = np.log2(np.maximum(f, 1.0)) * 1200; m = np.convolve(l, np.ones(calm) / calm, "valid"); w = np.lib.stride_tricks.sliding_window_view(m, rest); still = (w.max(1) - w.min(1) < cents) & np.lib.stride_tricks.sliding_window_view(on, n).all(1)
    return float(((np.convolve(still, np.ones(n), "full")[: len(f)] > 0) & on).sum() / on.sum())


def octave(f, g):
    """By how many octaves a song has to move for another voice: by none if that voice gets there. f: the performer, g: the reference, Hz, 100 a second, 0 without a pitch.
    How far a voice reaches is told by its reference: a little under what it does there and half an octave over it if it sings; if it only speaks, a good octave over it,
    because people sing higher than they speak."""
    a, b = f[f > 1], g[g > 1]
    if len(a) < 20 or len(b) < 20: return 0
    lo, hi = np.log2(np.quantile(b, (0.05, 0.95))); lo, hi = (lo - 0.25, hi + 0.6) if held(g) > 0.46 else (lo - 0.1, hi + 1.1); l = np.log2(a)
    return min(range(-3, 4), key=lambda k: (float(np.mean((l + k < lo) | (l + k > hi))) + 0.15 * abs(k), abs(k)))


def level(x, hop=256):
    """Loudness, dB, seen through a window of 46 ms, a value every 256 samples."""
    n = len(x) // hop; w = np.hanning(2048); return 10 * np.log10(np.convolve(np.square(np.asarray(x, np.float64)), w / w.sum(), "same")[hop // 2:: hop][:n] + 1e-10)


PULSE = 25.0  # ms: in songs the loudness is followed so closely, because a vibrato is a pulse of loudness too: at 80 ms ours agreed with the performer's by 0.54, now by 0.86


def swell(a, y, ms=80.0, most=9.0, hop=256):
    """The course of the loudness of the performer a, accents and crescendi, put on the conversion y: the slow part of the difference (a Gaussian of `ms`), where both sound,
    never more than `most` dB."""
    n = min(len(a), len(y)); la, ly = level(a[:n]), level(y[:n]); there = lambda l: 1 / (1 + np.exp(-(l - np.quantile(l, 0.95) + 35) / 3)); w = there(la) * there(ly); d = la - ly; d -= np.sum(w * d) / w.sum()
    s = ms / 1000 * data.FS / hop; t = np.arange(-int(4 * s) - 1, int(4 * s) + 2); k = np.exp(-0.5 * (t / s) ** 2); k /= k.sum(); smooth = lambda v: np.convolve(v, k, "full")[len(t) // 2: len(t) // 2 + len(v)]
    g = np.clip(smooth(w * d) / (smooth(w) + 0.05), -most, most); return (y * 10 ** (np.interp(np.arange(len(y)), np.arange(len(g)) * hop + hop / 2, g) / 20)).astype(np.float32)


RUMBLE = butter(3, 45.0, "highpass", fs=data.FS, output="sos")
THUMP = butter(2, 150.0, "lowpass", fs=data.FS, output="sos")


def clicks(a, y, more=3.0, out=6.0, size=256, hop=64):
    """No burst of the conversion y louder than the performer's own (a). The network makes a real click, that rings, of every small noise of a mouth. In four regions a moment of 4 ms that sticks out of
    the 40 ms before and after it by more than `out` dB may be as loud as the performer's loudest within 20 ms, both held against their loud moments, and `more` dB; or `out` dB above
    what surrounds it, whichever is more. The rest stays as it is, to the last bit but rounding."""
    n = min(len(a), len(y)); win = np.hanning(size + 1)[:-1]; hz = np.fft.rfftfreq(size, 1 / data.FS); low = [sosfiltfilt(THUMP, v.astype(np.float64)) for v in (y, a[:n])]; m = len(y) // hop + 5; cut = lambda x: np.lib.stride_tricks.sliding_window_view(np.pad(x.astype(np.float64), (size, 2 * size)), size)[::hop][:m] * win
    three = lambda p: (np.pad(p, ((1, 1), (0, 0)), "edge")[:-2] + p + np.pad(p, ((1, 1), (0, 0)), "edge")[2:]) / 3; X = [np.fft.rfft(cut(v - l), axis=1) for v, l in zip((y, a[:n]), low)]; E = [three(np.c_[np.square(cut(l)).sum(1), *(np.square(np.abs(x[:, (hz >= u) & (hz < v)])).sum(1) for u, v in ((150, 1000), (1000, 4000), (4000, 16000)))]) for x, l in zip(X, low)]
    p, q = E; q = np.pad(q, ((0, len(p) - len(q)), (0, 0))); top, tip = (np.quantile(np.convolve(np.square(cut(v)).sum(1), np.ones(14) / 14, "same"), 0.95) + 1e-12 for v in (y, a[:n])); c = np.r_[np.zeros((1, 4)), np.cumsum(p, 0)]; i = np.arange(m); mean = lambda u, v: (c[np.clip(v, 0, m)] - c[np.clip(u, 0, m)]) / np.maximum(1, np.clip(v, 0, m) - np.clip(u, 0, m))[:, None]
    beside = np.maximum(mean(i - 28, i - 3), mean(i + 4, i + 29)); his = np.max(np.stack([np.pad(q, ((14, 14), (0, 0)))[k: k + m] for k in range(29)]), 0) * (top / tip); u = 10 ** (out / 10); may = np.maximum(beside * u, his * 10 ** (more / 10)); g = np.where((p > beside * u) & (p > top * 1e-5), np.minimum(1, np.sqrt(may / np.maximum(p, 1e-20))), 1.0)
    g = np.minimum(g, np.minimum(np.pad(g, ((1, 0), (0, 0)), constant_values=1)[:-1], np.pad(g, ((0, 1), (0, 0)), constant_values=1)[1:])); edge = lambda f, w: np.clip((np.log2(np.maximum(hz, 1)) - np.log2(f)) / w + 0.5, 0, 1); G = np.exp(np.log(np.maximum(g[:, 1:], 1e-3)) @ np.stack([1 - edge(1000, 0.5), edge(1000, 0.5) - edge(4000, 0.5), edge(4000, 0.5)]))
    o, w = np.zeros((m + 8) * hop + size), np.zeros((m + 8) * hop + size); Y = np.fft.irfft(X[0] * G, size, axis=1) * win + cut(low[0]) * win * g[:, :1]
    for k in range(m): o[k * hop: k * hop + size] += Y[k]; w[k * hop: k * hop + size] += win ** 2
    return (o / np.maximum(w, 1e-3))[size: size + len(y)].astype(np.float32)


def healed(who):
    """The 192 numbers that say who somebody is, told from a ruined recording -> what they would be from a good one: a linear map, learnt in closed form from 1500 pairs (ML/tools/heal_print.py). For
    people never heard their likeness with another good recording of the same person goes from 0.58 to 0.72; two good recordings of one person have 0.78, and a good one is not harmed."""
    if not hasattr(healed, "z"): z = np.load(data.audio.ROOT / "ML/exports/heal.npz"); healed.z = [torch.from_numpy(z[k]).float() for k in ("w", "c")], float(z["size"])
    (w, c), size = healed.z; return (who.float() @ w.to(who.device) + c.to(who.device)) * size


def loudness(x): n = max(1, len(x) // 882); return 10 * float(np.log10(np.quantile(np.square(np.asarray(x[: n * 882], np.float64).reshape(n, -1)).mean(1), 0.95, method="lower") + 1e-12))


def even(x):
    """Without rumble, and with its loud moments at -20 dBFS, as in the lessons; what is all but silent stays as it is."""
    x = sosfiltfilt(RUMBLE, x); was = loudness(x); return (x * (10 ** (min(40.0, -20.0 - was) / 20) if was > -75 else 1.0)).astype(np.float32)


def ended(x, seconds, last=2.5, hop=882):
    """The first `seconds` of a recording, cut in their last ones where it is quietest: when an example ends in the middle of a word the network goes on with it for a moment."""
    n = int(seconds * data.FS)
    if len(x) <= n: return x
    a = n - int(last * data.FS); e = np.square(x[a: n].reshape(-1, hop) if (n - a) % hop == 0 else x[a: a + (n - a) // hop * hop].reshape(-1, hop)).mean(1); e = np.convolve(np.pad(e, 2, "edge"), np.ones(5) / 5, "valid"); return x[: a + (int(e.argmin()) + 1) * hop]


def quiet(x, hop=220):
    """How loud the pauses of a recording are, dB under its loud moments: the room and the microphone. -70 at the least, -30 at the most."""
    n = len(x) // hop; e = 10 * np.log10(np.square(np.asarray(x[: n * hop], np.float64).reshape(-1, hop)).mean(1) + 1e-10); return float(np.clip(np.quantile(e, 0.05) - np.quantile(e, 0.95), -70, -30)) if n > 20 else -70.0


def hush(a, y, room=-70.0, hop=220, below=42.0, more=6.0, fall=0.35):
    """In the pauses of the performer a the conversion y makes no sounds that nobody made: it is not louder there than he is (but for `more` dB), nor than the room in which the voice was
    recorded (`room`: quiet()), which stays, because a voice that stands in nothing at all sounds cut off. What dies away may do so, 60 dB in `fall` seconds."""
    n = min(len(a), len(y)) // hop; e = lambda x: 10 * np.log10(np.square(np.asarray(x[: n * hop], np.float64).reshape(-1, hop)).mean(1) + 1e-10); la, ly = e(a), e(y); la, ly = la - np.quantile(la, 0.95), ly - np.quantile(ly, 0.95); near = np.max(np.stack([np.r_[np.full(k, -120.0), la[: n - k]] for k in range(9)] + [np.r_[la[k:], np.full(k, -120.0)] for k in range(1, 9)]), 0)
    may = np.where(near < -below, np.maximum(near + more, room + 3.0), 0.0); step = 60 * hop / data.FS / fall
    for i in range(1, n): may[i] = max(may[i], may[i - 1] - step)  # nothing breaks off
    d = np.where(near < -below, np.clip(may - ly, -40, 0), 0.0); d = np.where(near < -below, np.min(np.stack([np.roll(np.pad(d, 4), k)[4:-4] for k in range(-4, 5)]), 0), 0.0)  # all of a click, not half of it
    k = np.hanning(11)[1:-1]; d = np.convolve(np.pad(d, 4, "edge"), k / k.sum(), "valid"); return (y * 10 ** (np.interp(np.arange(len(y)), np.arange(n) * hop + hop / 2, d) / 20)).astype(np.float32)


def hiss(x, n=None, size=1024, hop=512):
    """Loudness between 4 and 10 kHz and of everything from 100 Hz to there, dB, for every row of the spectrogram."""
    n = n or len(x) // hop; x = np.pad(np.asarray(x, np.float32), (size, size + hop)); f = np.fft.rfftfreq(size, 1 / data.FS); at = np.arange(n) * hop + hop // 2 + size - size // 2; S = np.square(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, size)[np.minimum(at, len(x) - size)] * np.hanning(size), axis=1)))
    return tuple(10 * np.log10(S[:, (f > lo) & (f < 10000)].sum(1) + 1e-9) for lo in (4000, 100))


def consonants(x, n=None):
    """0 to 1 for every row: where the performer hisses, bursts or breathes, i.e. has 5 dB more between 4 and 10 kHz than usual for him, and not so much below. There guidance towards the
    voice has nothing to say: it takes them for a mistake of the vowel (songs lost 14 % of their consonants instead of 5)."""
    h, t = hiss(x, n); loud = np.quantile(t, 0.95); v = t > loud - 25; m = np.median(h[v]) if v.any() else 0.0; s = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30))); c = s((h - m - 5) / 1.0) * s((h - t + 15) / 1.5) * s((t - loud + 32) / 2.0); return np.max(np.stack([c, np.r_[c[1:], 0], np.r_[0, c[:-1]]]), 0)


def spectrum(x, bands=28, low=90.0, high=17000.0, size=2048, hop=512, below=25.0):
    """The mean spectrum of the loud moments in `bands` steps of the mel scale, dB, and the middles of the steps."""
    S = np.zeros(size // 2 + 1); w = np.hanning(size); F = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float32) if len(x) >= size else np.pad(x, (0, size - len(x))), size)[::hop]; e = np.square(F).mean(1); on = e > np.quantile(e, 0.95) * 10 ** (-below / 10)
    for i in range(0, len(F), 1024): S += np.square(np.abs(np.fft.rfft(F[i: i + 1024][on[i: i + 1024]] * w, axis=1))).sum(0)
    mel = lambda f: np.log1p(f / 700); f = np.fft.rfftfreq(size, 1 / data.FS); edges = np.linspace(mel(low), mel(high), bands + 1); at = np.digitize(mel(f), edges); return np.array([10 * np.log10(S[at == b].mean() / max(1, on.sum()) + 1e-12) for b in range(1, bands + 1)]), (edges[1:] + edges[:-1]) / 2


def tone(y, reference, share=0.8, most=6.0, sings=False):
    """How bright a person is on the mean is told by his recordings to a decibel, whatever he says; a conversion misses it by three or four, mostly in the highs. So its mean spectrum is
    brought to that of the reference: over the mel scale smoothed, `share` of the way, never more than `most` dB, the loudness as before. Of a song only above 1 kHz: below, the mean
    tells which notes were sung. What lies 55 dB under the loudest band of the reference is no voice and is left alone."""
    (a, m), (b, _) = spectrum(y), spectrum(reference); d = b - a; w = 1 / (1 + np.exp(-(b - b.max() + 55) / 3)); w = w * (1 / (1 + np.exp(-(m - np.log1p(1000 / 700)) / 0.08)) if sings else 1.0); d = d - np.sum(d * 10 ** (a / 10)) / np.sum(10 ** (a / 10)); k = np.array([1, 2, 3, 2, 1.0]); d = np.convolve(np.pad(d * w, 2, "edge"), k, "valid") / (np.convolve(np.pad(w, 2, "edge"), k, "valid") + 0.5) * w
    g = np.clip(share * d, -most, most); n = len(y); z = 1 << int(np.ceil(np.log2(n + 8192))); f = np.log1p(np.fft.rfftfreq(z, 1 / data.FS) / 700); G = 10 ** (np.interp(f, m, g) / 20); out = np.fft.irfft(np.fft.rfft(y, z) * G, z)[:n]; return (out * np.sqrt(np.mean(np.square(y)) / max(1e-12, np.mean(np.square(out))))).astype(np.float32)


def kept(run): name, _, step = run.partition("#"); return data.audio.ROOT / f"ML/runs/{name}/seedvc{'_' + step if step else ''}.pt"


@torch.no_grad()
def towards(walker, guide, run, share=1.0):
    """The weights that a run of tune.py has kept, or a part of the way to them. run#1500: what it was after so many steps, if it has kept that (--every)."""
    s = torch.load(kept(run), map_location="cuda", weights_only=True)
    for k, net in (("walker", walker), ("guide", guide)): [p.lerp_(s[k][n].float(), share) for n, p in net.named_parameters() if n in s[k]]


def bad(look):
    """What the window of the twin that mends shows: the bad recording's own spectrogram, about -2 to 2"""
    return (look + 5) / 3


def sees(run):
    """How many numbers a row the window of a run has; 0: it has none"""
    w = torch.load(kept(run), map_location="cpu", weights_only=True, mmap=True)["walker"]; return 0 if "window.a.weight" not in w else w["window.a.weight"].shape[1]


class SeedVC:
    def __init__(self, run=None, share=1.0):
        """run: weights that tune.py has made of the published ones; share: how far to go from these to those."""
        self.only = False  # only the way that the network goes, every step of it, and what it was told: what tools/teach_live.py learns from
        self.shown = 9  # seconds of the voice that the network is shown when it works a moment at a time (live)
        self.sees = sees(run) if run else 0; self.walker, self.guide = load(seen=self.sees); self.strict = False  # a breath is not sung (rmvpe.sung)
        if run: towards(self.walker, self.guide, run, share)
        self.ear, self.voice, self.notes, self.mel, self.sing = whisper.load(), Voice(), rmvpe.load(), vocoder.Mel().cuda(), vocoder.load("bigvgan")

    @torch.inference_mode()
    def hear(self, x):
        """What is said (50 a second), the pitch (100 a second), the spectrogram."""
        x16 = to16k(x, data.FS).astype(np.float32); f, sure = rmvpe.track(self.notes, x16); sung = rmvpe.bridged(rmvpe.sung(f, sure), x16); look = self.mel(torch.from_numpy(np.ascontiguousarray(x, np.float32)).cuda()[None]).transpose(1, 2)
        return dict(said=self.words(x16), sung=sung > 0, f0=torch.from_numpy(sung if self.strict else f).float().cuda()[None], look=look, x16=x16, seen=bad(look) if self.sees == MELS else mouth.view(torch.from_numpy(x16).cuda(), look.shape[1])[None])

    def healer(self):
        """The ear that hears in a ruined recording what the published one hears in a good one (ML/tools/heal_words.py)"""
        if not hasattr(self, "ear2"): self.ear2 = whisper.ear(data.audio.ROOT / "ML/runs" / os.environ.get("EAR", EAR))
        return self.ear2

    def quick(self, ruined):
        """The ear that hears a moment at a time (ML/tools/stream_ear.py), for good recordings or for ruined ones"""
        if not hasattr(self, "ear4"): self.ear4 = whisper.ear(data.audio.ROOT / "ML/runs" / os.environ.get("QUICK", QUICK[ruined]))
        return self.ear4

    def told(self, x16, kind):
        """The same, with the text in its hand (told.py). kind: "heard", as Whisper large has written it down from this recording; "right", as somebody has corrected it; "none" of all that. Which network: run tell-1, or tell-a if there is an "a" in `through`"""
        from . import told
        which = next((f"tell-{c}" for c in self.through if c in "abcdefg"), TOLD)
        if getattr(self, "ear3", (None,))[0] != which: self.ear3 = which, told.load(which)
        W, kind = ([], kind) if kind == "none" else told.said(x16, kind); step, over, out = 480000, 80000, []
        with torch.autocast("cuda", torch.float16):
            for a in range(0, max(1, len(x16) - over), step - over): p = x16[a: a + step]; in_ = [w._replace(start=w.start - a / 16000, end=w.end - a / 16000) for w in W if a / 16000 <= (w.start + w.end) / 2 < (a + len(p)) / 16000]; h = self.ear3[1](torch.from_numpy(p).cuda()[None], *told.pack([told.letters(in_, p, 1.0 if kind == "right" else None)]))[:, : len(p) // 320 + 1].float(); out.append(h if a == 0 else h[:, over // 320:])
        return torch.cat(out, 1)

    def words(self, x16, ear=None):
        """What is said, (1, 50 a second, 768); any length"""
        step, over, said, ear = 480000, 80000, [], ear or self.ear
        with torch.autocast("cuda", torch.float16):
            for a in range(0, max(1, len(x16) - over), step - over): p = x16[a: a + step]; h = ear(torch.from_numpy(p).cuda()[None])[:, : len(p) // 320 + 1].float(); said.append(h if a == 0 else h[:, over // 320:])
        return torch.cat(said, 1)

    @torch.inference_mode()
    def closest(self, source, made, ear=None):
        """Which of several conversions says best what the performer says: what Whisper hears in both, where he is not silent."""
        slow = lambda y: to16k(y, data.FS).astype(np.float32); x = slow(source); n = len(x) // 320; e = 10 * np.log10(np.square(x[: n * 320].reshape(n, 320)).mean(1) + 1e-10); loud = torch.from_numpy(e > np.quantile(e, 0.95) - 35).cuda(); u = self.words(x, ear)[0]; far = []
        for y in made: v = self.words(slow(y), ear)[0]; m = min(len(u), len(v), n); far.append(float((1 - F.cosine_similarity(u[:m], v[:m], -1))[loud[:m]].mean()))
        return int(np.argmin(far))

    @torch.inference_mode()
    def example(self, a, reference, octaves=0.0, seconds=KEPT, tune=1.0):
        """Of minutes of a person the seconds that this performance needs. Every moment of the performance looks for the tenth of a second of the reference that is nearest to it, in what
        is said (cosine of the words) and in pitch (`tune` for an octave); pieces of the reference are taken one after the other, always the one that brings the most of
        such moments nearer for its length (facility location, whose greedy answer is never worse than 63 % of the best one). a: hear() of the performance."""
        x16 = to16k(reference, data.FS).astype(np.float32); n = len(x16) // 320; e = 10 * np.log10(np.square(x16[: n * 320].reshape(n, 320)).mean(1) + 1e-10); e = np.convolve(e, np.ones(5) / 5, "same"); top = np.quantile(e, 0.95); cuts, at = [0], 0
        while at + 75 < n: k = at + 75 + int(np.argmin(e[at + 75: min(n, at + 200)])); cuts.append(k); at = k  # pieces of 1.5 to 4 s, cut where it is quietest
        parts = [(i, j) for i, j in zip(cuts, cuts[1:] + [n]) if j - i > 40 and (e[i:j] > top - 30).mean() > 0.4]; b = self.hear(reference[: n * 320 * data.FS // 16000])
        unit = lambda s: F.normalize(s - s.mean(0), dim=-1); q, k = unit(a["said"][0]), unit(b["said"][0][:n]); f, g = (v["f0"][0][::2] for v in (a, b)); q, k = q[: len(f)], k[: len(g)]; f, g = f[: len(q)], g[: len(k)]
        loud = 10 * np.log10(np.square(a["x16"][: len(a["x16"]) // 320 * 320].reshape(-1, 320)).mean(1) + 1e-10); t = torch.from_numpy(loud > np.quantile(loud, 0.95) - 35).cuda(); m = min(len(q), len(t)); w = t[:m]; q, f = q[:m][w], f[:m][w]
        s = q @ k.T; u, v = f > 1, g > 1; pitch = (torch.log2(f.clamp(min=40)) + octaves)[:, None] - torch.log2(g.clamp(min=40)); s = s - tune * torch.where(u[:, None] & v, pitch.abs().clamp(max=1.0), (u[:, None] != v).float() * 0.5)
        gain = torch.stack([s[:, i: min(j, s.shape[1])].topk(min(5, min(j, s.shape[1]) - i), 1).values.mean(1) for i, j in parts]); have, taken, left = torch.full_like(gain[0], -2.0), [], int(seconds * 50)
        while True:
            more = (gain - have).clamp(min=0).sum(1) / torch.tensor([j - i for i, j in parts], device="cuda"); more[[p for p in range(len(parts)) if p in taken or parts[p][1] - parts[p][0] > left]] = -1; p = int(more.argmax())
            if more[p] < 0: break
            taken.append(p); have = torch.maximum(have, gain[p]); left -= parts[p][1] - parts[p][0]
        fade, out = np.sin(np.linspace(0, np.pi / 2, 441)) ** 2, []
        for p in sorted(taken): y = reference[parts[p][0] * 882: parts[p][1] * 882].copy(); y[:441] *= fade; y[-441:] *= fade[::-1]; out.append(y)
        return np.concatenate(out)

    @torch.inference_mode()
    def convert(self, source, reference, octaves=None, steps=30, push=0.7, seed=0, keep_key=False, fine=None, voice=0.0, dynamics=0.0, choose=False, late=0, colour=0.0, strict=False, spare=None, songs=1.0, attempts=1, height=0.0, until=1.0, keep=0.0, window=1.0, glide=0.0, through="", healthy=0.0, live=None, road=()):
        """Two sounds at 44.1 kHz -> the source in the voice of the reference. octaves: None = to the usual pitch of the voice; keep_key: a song, which moves by whole octaves and only if it has to (octave()).
        Ours, off as published: fine (Guide.forward);
        voice: how much further to go where the example and the voice make the difference (a third question to the network at every step: half as much time again);
        dynamics: the loudness of the performer comes back in steps of so many ms (swell()), and his silences (hush());
        choose: of a long reference the seconds that this performance needs (example()), and the voice from all of it;
        songs: so much of the guidance towards the voice in songs: there the likeness is as high as it gets without it, and it costs beauty;
        spare: guidance towards the voice only where the performer has a pitch (rmvpe.sung): in pauses it makes sounds that nobody made, and breaths and consonants it takes away. On consonants
        (consonants()) even so much of the way back to what anybody would say: an example without them, a vocalise, makes the network believe that this person has none;
        strict: a pitch only where it is certain, or goes on from there: no hum under breaths and consonants (rmvpe.sung). With it, so in songs, the example ends in a quiet moment (ended()); in speech that took feeling away (0.04 of 0.79, over four chances), as if the phrase began anew, and calmly;
        colour: how far the mean spectrum is brought to that of the reference (tone());
        late: five small steps in the first tenth of the way, where it is settled what is said and who says it, and so many for the rest, where the sound gets its detail (three, as
        published for F5-TTS, are heard by the judges of sound); beyond the first third nothing is asked about the voice any more;
        glide: rows (12 ms) over which the guidance towards the voice comes and goes; switched on and off from one moment to the next it tears the sound;
        through: 0: at the very beginning, where there is only noise, nothing is pushed (arXiv 2611.11179); what is done to what is seen: 1 the push does not push it (the question without anything sees it too, as in the lessons), 2 the window closes after the first third of the way: what is
        said is settled by then, and left open to the end it takes likeness away;
        and in through also h: the reference is a ruined recording, and the 192 numbers that say who he is are healed first (healed); w: what is said is read by an ear that has learnt to hear
        through damage (healer()); t, r, n: by one that has the text in its hand besides (told()): the one that Whisper large has written down, the right one, none (small letters: Windows does not tell a folder t from a folder T);
        window: how clearly the network sees through its window (Window), if it has one;
        road: the moments at which it stops on its way, between 0 and 1, in place of `steps` and `late`;
        live: (chunk, ahead) in rows of 11.6 ms: the phrase is made a moment at a time, as in real time (live.py); a third number, 1: the ear and the pitch hear no more either; 2: all of the live engine, sound and loudness too (live.Stream); a fourth: the network has learnt to work like this (tools/teach_live.py); a fifth: so many rows of the past;
        healthy: a recording that is mended: what is made anew is taken only where the recording is ruined (doctor.py); a place that is likely to be so many dB from the good recording is half believed, 2.5, and more on consonants;
        keep: the way begins so far along, at the spectrogram of the performance itself: for mending, where what is said has to stay;
        until: from this moment of the way on nothing is pushed any more, one question instead of two;
        height: speech goes to the usual pitch of the voice, but so much of the height to which his mood carries the performer stays (height.py);
        attempts: so many conversions, each from a chance of its own, and the one that says the words best (closest())."""
        if attempts > 1: how = {k: v for k, v in locals().items() if k not in ("self", "source", "reference", "seed", "attempts")}; made = [self.convert(source, reference, seed=seed + 100 * k, **how) for k in range(attempts)]; return made[self.closest(source, made, self.healer() if "w" in through else None)]
        was, source, reference = loudness(source), even(source), even(reference); self.strict, self.through, self.live, self.road = strict, through, live, road; voice = voice * songs if keep_key else voice; most = self.shown if live else KEPT; a, b = self.hear(source), self.hear(ended(reference, most) if strict else reference[: most * data.FS]); who = self.voice(b["x16"]); mid = lambda f: torch.log2(f[f > 1]).median()
        if "w" in through: a, b = (dict(v, said=self.words(v["x16"], self.healer())) for v in (a, b))
        if kind := dict(t="heard", r="right", n="none").get(next((c for c in through if c in "trn"), "")): a, b = (dict(v, said=self.told(v["x16"], kind)) for v in (a, b))
        if octaves is None and choose and len(reference) > KEPT * data.FS: b = dict(b, f0=self.hear(reference)["f0"])  # how high he goes is told by all of it
        if octaves is None:
            octaves = octave(*(v["f0"][0].cpu().numpy() for v in (a, b))) if keep_key else float(mid(b["f0"]) - mid(a["f0"]))
            if height and not keep_key: H = above.Height(); octaves += height * (H(self.voice(a["x16"]).cpu().numpy(), a["f0"][0].cpu().numpy()) - H(who.cpu().numpy(), b["f0"][0].cpu().numpy()))
        if choose and len(reference) > (KEPT + 2) * data.FS:
            x16 = to16k(reference, data.FS).astype(np.float32); who = torch.stack([self.voice(x16[k: k + 160000]) for k in range(0, len(x16) - 79999, 160000)]).mean(0); b = self.hear(self.example(a, reference, octaves))
        if "h" in through: who = healed(who)
        m, n = b["look"].shape[1], a["look"].shape[1]
        if spare is not None and voice:
            c = consonants(source, n); t = np.clip((np.arange(n) + 0.5) * data.HOP / data.FS * 100, 0, len(a["sung"]) - 1).astype(int); v = np.convolve(np.pad(a["sung"][t].astype(float), 2, "edge"), np.ones(5) / 5, "valid"); v = voice * v * (1 - c) - spare * c
            if glide: r = np.arange(-int(3 * glide), int(3 * glide) + 1); r = np.exp(-0.5 * (r / glide) ** 2); v = np.convolve(np.pad(v, len(r) // 2, "edge"), r / r.sum(), "valid")
            voice = torch.from_numpy(v).float().cuda()[None, :, None]
        if not self.sees or not window: seen = None
        else: seen = window * torch.cat([b["seen"][:, :m] if self.sees != MELS else torch.zeros_like(b["seen"][:, :m]), a["seen"]], 1)  # a bad example says nothing about how a good one looks
        self.went = source, octaves  # what was performed, evened, and how far it was moved: tools/teach_live.py asks
        said, known = self.guide(a["said"], a["f0"] * 2 ** octaves, n, fine), self.guide(b["said"], b["f0"], b["look"].shape[1], fine)[:, :m]; room, out, k0 = WINDOW - m, [], 0; torch.manual_seed(seed)
        if live and len(live) > 2 and live[2] in (2, 3): from . import live as moments; y = moments.Stream(self, reference[: most * data.FS], who, octaves, *live[:2], ear=self.healer() if "w" in through else None, quick=self.quick("w" in through) if live[2] == 3 else None, ms=PULSE if keep_key else 80.0, seed=seed, colour=colour, sings=keep_key).all(source * np.float32(10 ** ((was + 20) / 20)))[: len(source)]; return y.astype(np.float32)
        if live: from . import live as moments; self.moments = moments.heard(self, source, n, octaves, fine, *live[:2], ear=self.healer() if "w" in through else None) if len(live) > 2 and live[2] else None
        if healthy: from . import doctor; self.doctor = getattr(self, "doctor", None) or doctor.load("cuda"); well = doctor.stays(self.doctor(a["look"]), healthy, torch.from_numpy(np.asarray(consonants(source, n), np.float32)).cuda())
        while True:  # pieces that overlap by 16 frames
            y = self.walk(torch.cat([known, said[:, k0: k0 + room]], 1), b["look"][:, :m], who, steps, push, a["look"][:, k0: k0 + room] if keep else None, keep, voice[:, k0: k0 + room] if torch.is_tensor(voice) else voice, late, until, None if seen is None else torch.cat([seen[:, :m], seen[:, m + k0: m + k0 + room]], 1))
            if self.only: return self.caught
            new, y = y.float(), self.sound(y); last = k0 + room >= n; e = 16 * data.HOP
            if healthy: y = doctor.splice(source[k0 * data.HOP:], y, well[0, k0: k0 + room], doctor.tint(a["look"][:, k0: k0 + new.shape[1]], new)[0, 0])
            if out: w = np.cos(np.linspace(0, np.pi / 2, e)) ** 2; k = min(e, len(y)); y[:k] = y[:k] * (1 - w[:k]) + out[-1][-e:][:k] * w[:k]; out[-1] = out[-1][:-e]
            out.append(y); k0 += room - 16
            if last: y = np.concatenate(out); y = tone(y, reference, colour, sings=keep_key) if colour else y; y = clicks(source, hush(source, swell(source, y, min(dynamics, PULSE) if keep_key else dynamics), quiet(reference))) if dynamics else y; return (y * 10 ** ((was - loudness(y)) / 20)).astype(np.float32) if was > -75 else y

    def walk(self, said, look, who, steps, push, start=None, at=0.0, voice=0.0, late=0, until=1.0, seen=None):
        m, n = look.shape[1], said.shape[1]; w = voice; voice = 1.0 if torch.is_tensor(w) else voice; x = torch.randn(1, n, MELS, device="cuda"); known = torch.zeros_like(x); known[:, :m] = look; x[:, :m] = 0; none = torch.zeros_like; K, S, W = (torch.cat([y, none(y)] + ([z] if voice else [])) for y, z in ((known, none(known)), (said, said), (who, none(who)))); B = len(K); V = None if seen is None else torch.cat([seen, seen if "1" in self.through else none(seen)] + ([seen] if voice else [])); see = lambda b, t: {} if V is None else dict(seen=V[:b] if "2" not in self.through or t <= 0.33 or V.shape[2] == MELS else none(V[:b])); T = np.linspace(0, 1, steps + 1); T = np.r_[0, .0048, .0192, .0431, .0761, np.linspace(.11, 1, late + 1)] if late else T; T = T if not self.road else np.r_[0, self.road, 1]; late = late or len(self.road); T = T[T >= at] if start is not None else T
        if self.live: from . import live as moments; c, h, _, learnt, past = (*self.live, *(0, 0, 0, 0)[len(self.live) - 1:]) if len(self.live) < 5 else self.live; past = past or moments.PAST; return moments.pupil(self, said, look, who, T, seen, c, h, past) if learnt else moments.walk(self, said, look, who, push, w, T, until, seen, c, h, past)
        way = [x[0, m:].half().cpu()] if self.only else None
        if start is not None: x[:, m:] = (1 - T[0]) * x[:, m:] + T[0] * start
        if torch.is_tensor(w): voice = F.pad(w, (0, 0, m, 0))  # rows of the phrase alone; the example is never touched
        for t, u in zip(T, T[1:]):
            b = 1 if t >= until or t == 0 and "0" in self.through else 2 if late and t > 0.33 else B
            with torch.autocast("cuda", torch.float16): d, *c = self.walker(x.expand(b, -1, -1), K[:b], S[:b], W[:b], torch.full((b,), t, device="cuda", dtype=torch.float32), **see(b, t)).float().chunk(b)
            v = d + (push * (d - c[0]) if c else 0) + (voice * (d - c[1]) if len(c) > 1 else 0)
            x = x + v * (u - t); x[:, :m] = 0
            if self.only: way.append(x[0, m:].half().cpu())
        if self.only: self.caught = dict(said=said.half().cpu(), look=look.half().cpu(), who=who.cpu(), seen=None if seen is None else seen.half().cpu(), way=torch.stack(way), T=[float(t) for t in T])
        return x[:, m:]

    @torch.inference_mode()
    def sound(self, look):
        with torch.autocast("cuda", torch.float16): return self.sing(look.transpose(1, 2)).float().cpu().numpy().reshape(-1)


if __name__ == "__main__":
    import soundfile as sf
    read = lambda f: sf.read(f, dtype="float32")[0]; y = SeedVC().convert(read(sys.argv[1]), read(sys.argv[2]), float(sys.argv[4]) if len(sys.argv) > 4 else None); sf.write(sys.argv[3], y, data.FS, subtype="FLOAT"); print(sys.argv[3], round(len(y) / data.FS, 1), "s")
