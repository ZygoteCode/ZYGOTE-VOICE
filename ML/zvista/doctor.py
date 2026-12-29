"""How ruined every place of a recording is.

    python -m zvista.doctor learn [--minutes 6]        (inside ML/; about 1 GB of the card)
    python -m zvista.doctor check <version> ..         restorations of the exam ("broken") with and without it, in dB from the good recording; on the processor

The twin that mends (tune.py --mend) says a whole recording anew, the healthy places too, and there it is farther from the truth than the recording ever was: of fifteen recordings that were
only a little ruined 7.6 dB instead of 4.2. So somebody has to say what is healthy. The Doctor reads the spectrogram of a recording and says of each of its points how many dB it is likely to be
away from the good one, s: it learns that from pairs of a good recording and what bad luck has made of it (tune.spoilt), with the likelihood of Laplace, |R - T| / s + log s, whose best answer is
the mean distance itself. No answer of the twin is needed for it.

What is kept of the old sound R and what is taken of the new one M follows from s alone (kept()):

    w = 1 / (1 + (s / a)^4)        F = M + w (R - C - M)

a: how ruined a place may be and still be half believed, 2.5 dB, and 7 where he hisses or bursts (HISS): there a lost sound costs a word, and noise is not heard. 7 everywhere, how far the twin itself is from the truth, comes nearest to the good recording in dB, but noise between the partials is heard long before
that: thirty ruined recordings, NISQA 2.98 with 7, 3.35 with 4, 3.53 with 2.5 (good ones 3.54), likeness 0.76, 0.73, 0.70 (made anew 0.61). C: the colour of a microphone, a robust mean of R - M in every band, as far as it is sure (tint()). A healthy place stays as it is, a ruined one is made anew, and nothing has
to be set. The healthy places are not even sung by the vocoder: the wave itself stays there, the two are put together in the short-time spectrum (splice()). Tried and left out: to put the healthy places
back after every step of the way, so that the rest fits them; the network then goes on with the noise that is still in them (NISQA 2.66 instead of 2.94)."""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import seedvc, vocoder
from .tune import RUNS

NAT = 8.685889638  # dB in one natural logarithm of a magnitude
WIDE, DEEP, TURNS = 224, 8, (1, 2, 4, 8)
ALIKE, STEEP, HISS = 2.5, 4.0, 2.8


class Turn(nn.Module):
    """One look around, in time only: which band is which is told by the channels"""
    def __init__(self, wide, gap):
        super().__init__(); self.around = nn.Conv1d(wide, wide, 7, padding=3 * gap, dilation=gap, groups=wide); self.norm = nn.LayerNorm(wide); self.a, self.b = nn.Linear(wide, 3 * wide), nn.Linear(3 * wide, wide); self.size = nn.Parameter(torch.full((wide,), 0.1))

    def forward(self, x): return x + self.size * self.b(F.silu(self.a(self.norm(self.around(x.transpose(1, 2)).transpose(1, 2)))))


class Doctor(nn.Module):
    def __init__(self):
        super().__init__(); self.into = nn.Linear(2 * seedvc.MELS, WIDE); self.all = nn.Linear(2 * seedvc.MELS, WIDE); self.turns = nn.ModuleList(Turn(WIDE, TURNS[i % len(TURNS)]) for i in range(DEEP)); self.last = nn.LayerNorm(WIDE); self.out = nn.Linear(WIDE, seedvc.MELS)

    def forward(self, look):
        """Rows of the spectrogram of even(recording), (B, T, 128), natural logarithms -> dB from the good one, (B, T, 128). The mean and the spread of every band over the loud rows tell a microphone, a telephone, a room"""
        x = (look + 5) / 3; e = x.mean(2, keepdim=True); w = torch.sigmoid((e - e.amax(1, keepdim=True) + 1.2) * 6); s = w.sum(1, keepdim=True); m = (w * x).sum(1, keepdim=True) / s; d = ((w * (x - m) ** 2).sum(1, keepdim=True) / s + 1e-4).sqrt()
        h = self.into(torch.cat([x, x - m], 2)) + self.all(torch.cat([m, d], 2))
        for t in self.turns: h = t(h)
        return torch.exp(self.out(self.last(h)).clamp(-4, 3) + 1.5)  # 0.08 to 90 dB


def colour(d, on):
    """d (B, T, 128): dB between two spectrograms; on (B, T): where somebody speaks -> what is the same all along, (B, 1, 128): a mean that leaves out what is more than 12 dB from the middle,
    smooth over the bands (a Gaussian of one band)"""
    m = torch.nanmedian(torch.where(on[..., None], d, torch.nan), 1, keepdim=True).values; w = torch.where((d - m).abs() < 12, 1.0, 0.02) * on[..., None]; c = (w * d).sum(1) / (w.sum(1) + 1e-3)
    g = torch.exp(-0.5 * torch.arange(-4, 5, device=d.device).float() ** 2); return F.conv1d(torch.cat([c[:, :4].flip(1), c, c[:, -4:].flip(1)], 1)[:, None], (g / g.sum())[None, None])


def tint(ruined, made, sure=4.0):
    """The colour that is taken out of what stays, dB, (B, 1, 128). The twin does not know it well (6 dB wrong where the recording is healthy): what is under 4 dB is not believed, of the rest
    4 dB less. So a good microphone keeps its colour: 4.3 dB from the truth in recordings that were a little ruined, with all of the difference taken out 5.5, and a dull one is still made clear"""
    c = colour(NAT * (ruined - made), loud(made)); return c.sign() * (c.abs() - sure).clamp(min=0)


def loud(look): l = look.mean(2); return l > torch.quantile(l, 0.95, dim=1, keepdim=True) - 25 / NAT


def apart(ruined, good):
    """How far a ruined recording is from the good one, dB, without the colour of its microphone"""
    d = NAT * (ruined - good); return (d - colour(d, loud(good))).abs()


def stays(s, a=ALIKE, hiss=None):
    """The share of the old sound (B, T, 128). hiss (T): where he hisses or bursts, 0 to 1 (seedvc.consonants)"""
    return 1 / (1 + (s / (a if hiss is None else a * HISS ** hiss[None, :, None])) ** STEEP)


def kept(ruined, made, s, a=ALIKE):
    """The old sound where it is healthy, the new one where it is not"""
    return made + (ruined - tint(ruined, made) / NAT - made) * stays(s, a)


def splice(old, new, w, dull, size=2048, hop=512):
    """Two sounds at 44.1 kHz (numbers), rows of 128 bands that say which of the first stays (n, 128), and the colour it has too much (128) dB -> one: the wave of the first where it is healthy, put together
    in the short-time spectrum, a piece around the middle of every row. The same in Source/Large/Natural.cpp"""
    dev = w.device; k = torch.arange(size // 2 + 1, device=dev) * 44100 / size; bank = vocoder.Mel().bank.to(dev).reshape(seedvc.MELS, -1); mid = (bank @ k.float()) / bank.sum(1).clamp(min=1e-12); lo = (torch.searchsorted(mid, k.float(), right=True) - 1).clamp(0, seedvc.MELS - 2); u = ((k - mid[lo]) / (mid[lo + 1] - mid[lo])).clamp(0, 1).float(); wide = lambda v: v[..., lo] * (1 - u) + v[..., lo + 1] * u
    n = len(new); T = torch.arange(-2, n // hop + 3, device=dev); at = (T * hop + hop // 2 - size // 2)[:, None] + torch.arange(size, device=dev); win = torch.sin(torch.pi * torch.arange(size, device=dev) / size); X, Y = (torch.fft.rfft(F.pad(torch.as_tensor(np.ascontiguousarray(v[:n], np.float32), device=dev), (3 * size, 3 * size + max(0, n - len(v))))[at + 3 * size] * win) for v in (old, new))
    W = wide(w)[T.clamp(0, len(w) - 1)]; y = torch.fft.irfft(W * 10 ** (-wide(dull) / 20) * X + (1 - W) * Y, size) * win; out, area = (torch.zeros(n + 6 * size, device=dev) for _ in range(2)); i = (at + 3 * size).reshape(-1); out.index_add_(0, i, y.reshape(-1)); area.index_add_(0, i, (win ** 2).repeat(len(T))); return (out / area.clamp(min=1e-3))[3 * size: 3 * size + n].cpu().numpy()


def even(x):
    """seedvc.even for a batch on the card: without rumble, the loud moments at -20 dBFS"""
    n = x.shape[-1]; f = torch.fft.rfftfreq(n, 1 / 44100, device=x.device); X = torch.fft.rfft(x); x = torch.fft.irfft(X / (1 + (45 / f.clamp(min=1)) ** 6), n); e = x[..., : n // 882 * 882].reshape(*x.shape[:-1], -1, 882).square().mean(-1); return x * (0.1 / (torch.quantile(e, 0.95, dim=-1, keepdim=True) + 1e-9).sqrt()).clamp(max=100)


def learn(minutes, seed=5):
    from . import tune
    torch.manual_seed(seed); np.random.seed(seed); net = Doctor().cuda(); mel = vocoder.Mel().cuda(); feed = tune.Feeder("train", seed=seed, ahead=12, threads=5, cross=0.0, spoil=1.0, mend=True); opt = torch.optim.AdamW(net.parameters(), 1e-3, betas=(0.9, 0.99), weight_decay=0.01); mean = [p.detach().clone() for p in net.parameters()]; held = tune.Feeder("held", ahead=0, spoil=1.0, mend=True); rng = np.random.default_rng(3); look = lambda x: mel(even(x)).transpose(1, 2)
    def pair(b, r): good, bad = b["say"].cuda().float(), b["bad"].cuda().float(); u = r.random(); bad = good if u < 0.1 else good + float(r.uniform(0.03, 0.4)) * (bad - good) if u < 0.3 else bad; return look(bad), look(good)
    with torch.no_grad(): H = [pair(held.spoil(rng), rng) for _ in range(24)]
    miss = lambda s, e: (e / s + torch.log(s)).mean()
    def check():
        with torch.no_grad():
            e = [apart(a, b) for a, b in H]; s = [net(a) for a, _ in H]; own = [torch.full_like(v, float(v.mean())) for v in e]; q = torch.cat([v.flatten() for v in e]); z = torch.cat([v.flatten() for v in s]); c = float(torch.corrcoef(torch.stack([q.log1p(), z.log1p()]))[0, 1]); bins = [float(q[(z >= u) & (z < v)].mean()) for u, v in ((0, 1.5), (1.5, 3), (3, 6), (6, 12), (12, 24), (24, 99))]
            return f"held out: {np.mean([float(miss(a, b)) for a, b in zip(s, e)]):.3f} (the mean of every recording {np.mean([float(miss(a.clamp(min=0.1), b)) for a, b in zip(own, e)]):.3f}), agreement {c:.2f}; said under 1.5, 3, 6, 12, 24, over: found " + " ".join(f"{b:.1f}" for b in bins)
    d = RUNS / "doctor"; d.mkdir(parents=True, exist_ok=True); t0, step, seen, r = time.time(), 0, [], np.random.default_rng(seed + 1); print("numbers:", sum(p.numel() for p in net.parameters()), check(), flush=True)
    while (x := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups: g["lr"] = 1e-3 * tune.rate_at(x)
        with torch.no_grad(): a, b = pair(feed.q.get(), r); e = apart(a, b)
        l = miss(net(a), e); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); seen.append(l.detach()); step += 1
        with torch.no_grad(): torch._foreach_lerp_(mean, list(net.parameters()), 1 - min(0.99, step / (step + 20)))
        if step % 200 == 0: print(f"step {step} {(time.time() - t0) / 60:.1f} min  {float(torch.stack(seen).mean()):.3f}", flush=True); seen = []
    with torch.no_grad(): [p.copy_(q) for p, q in zip(net.parameters(), mean)]
    torch.save({k: v.half() for k, v in net.state_dict().items()}, d / "doctor.pt"); print(f"{step} steps, {(time.time() - t0) / 60:.1f} min,", check(), f"most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB", flush=True); (d / "log.json").write_text(json.dumps(dict(steps=step, minutes=minutes)))


def load(device="cpu"): n = Doctor(); n.load_state_dict({k: v.float() for k, v in torch.load(RUNS / "doctor/doctor.pt", map_location="cpu", weights_only=True).items()}); return n.eval().requires_grad_(False).to(device)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", choices=("learn", "check")); a.add_argument("versions", nargs="*"); a.add_argument("--minutes", type=float, default=6); a = a.parse_args()
    if a.what == "learn": learn(a.minutes)
    else:
        from . import exam; net, mel = load(), vocoder.Mel(); look = lambda x: mel(torch.from_numpy(np.ascontiguousarray(seedvc.even(x), np.float32))[None]).transpose(1, 2); C = exam.subjects(["broken"])["broken"]
        with torch.inference_mode():
            for v in a.versions:
                T = []
                for c in C:
                    R, M, G = (look(exam.read(f)) for f in (c[2], exam.OUT / v / f"{c[0]}.wav", c[4])); n = min(R.shape[1], M.shape[1], G.shape[1]); R, M, G = R[:, :n], M[:, :n], G[:, :n]; on = loud(G); s = net(R); err = lambda Z: float((NAT * (Z - G)).abs()[on].mean()); T.append([err(R), err(M)] + [err(kept(R, M, s, q)) for q in (3.5, 5, 7, 10, 14)] + [float((1 / (1 + (s / ALIKE) ** STEEP))[on].mean())])
                T = np.array(T); o = np.argsort(T[:, 0]); print(f"{v}: dB from the good one: ruined, made anew, kept with 3.5, 5, 7, 10, 14 dB, share kept"); [print(f"   {n:12s}", " ".join(f"{x:6.2f}" for x in T[i].mean(0))) for n, i in (("all", o), ("mild half", o[:15]), ("bad half", o[15:]))]; [print(f"     {C[i][0][:28]:29s}", " ".join(f"{x:6.2f}" for x in T[i])) for i in o]
