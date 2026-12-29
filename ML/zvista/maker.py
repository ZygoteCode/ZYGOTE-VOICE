"""The Maker: a voice is made, not filtered.

What is said comes from the performer: content vectors, pitch, loudness. How it sounds comes from the other person alone: for every moment the sounds of the
reference in which nearly the same is said are looked up and brought back: their envelopes, and what an early layer of HuBERT heard in them (borrow(): closed form,
nothing learnt, so any voice works at once). Envelopes, pitch and loudness already make a spectrogram, in closed form too (rough.py). The Maker, a network of ours, has
learnt one thing only: the way from that sketch to speech as real people speak. The way is a bridge: it starts at the sketch with a little chance in it and ends at a
real spectrogram, and the network says at every point of it where to go on. What a mean would leave out, the life from moment to moment, is so part of
what is learnt; no two answers are the same, as with people. BigVGAN turns the spectrogram into sound.

    python -m zvista.maker --name <run> --minutes 12        (inside ML/)"""
import argparse, copy, json, math, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import batches, data
from .rough import Rough

RUNS = data.audio.ROOT / "ML/runs"
SOUND, CONTENT, LOOK, STYLE = 256, 256, 128, 6
NEIGHBOURS = 24
FRAME = data.HOP / data.FS


# ---- closed form: what the reference knows about this moment ------------------------------------------------------------------

def look_up(query, keys, voiced, voiced_k, loud, loud_k, valid=None, count=NEIGHBOURS):
    """query (B, T, 256), keys (B, M, 256): content less its mean over the voice; voiced; loud: dB under the loud syllables. For every moment of the query its
    nearest neighbours and their weights: the inverse of the squared distance less that of the first one left out, so nobody enters or leaves
    with a jump. A sound with a pitch is looked for among those with one; as loud ones come first."""
    q, k = F.normalize(query.float(), dim=-1), F.normalize(keys.float(), dim=-1)
    d = 2 - 2 * q @ k.transpose(1, 2) + 0.5 * ((loud[:, :, None] - loud_k[:, None]) / 20).square().clamp(max=2.0) + (voiced[:, :, None] != voiced_k[:, None]).float()
    if valid is not None:
        d = d.masked_fill(~valid[:, None], 1e3)
    e, i = d.topk(count + 1, -1, largest=False)
    w = 1 / e.clamp(min=0.02)
    w = (w - 0.98 * w[..., -1:])[..., :-1].clamp(min=1e-6)
    return i[..., :-1], w / w.sum(-1, keepdim=True), e


def fetch(values, i, w):
    """values (B, M, D), neighbours (B, T, K) and weights -> (B, T, D)"""
    B, T, K = i.shape
    got = torch.gather(values, 1, i.reshape(B, -1, 1).expand(-1, -1, values.shape[-1])).view(B, T, K, -1)
    return (got.float() * w[..., None]).sum(2)


def style(shape, f0):
    """How a sound is sung or said, whoever does it: how far the partials stand out of the breath in the lows, the middle and the highs (breathy, pressed, falsetto,
    creak), and how the power falls from the lows to the middle and on to the highs (soft, loud). shape (.., 160), dB; for sounds with a pitch."""
    h, n = shape[..., :80], shape[..., 80:]; m = lambda x, a, b: x[..., a:b].clamp(min=-90).mean(-1)
    clear = h - n - 10 * torch.log10(f0.clamp(min=40.0))[..., None]
    return torch.stack([m(clear, 4, 20), m(clear, 20, 38), m(clear, 38, 56), m(h, 4, 14) - m(h, 14, 30), m(h, 14, 30) - m(h, 30, 46), m(h, 30, 46) - m(h, 46, 62)], -1)


def usual(x, m):
    """Mean and spread over the moments m (B, T), leaning a little towards a common spread: few moments say little about it."""
    m = m[..., None].float(); n = m.sum(1).clamp(min=1); u = (x * m).sum(1) / n; v = ((x - u[:, None]).square() * m).sum(1); return u, ((v + 50 * 9.0) / (n + 50)).sqrt()


def borrow(b):
    """What the reference knows about every moment. b: query, voiced, loud (B, T, ..); keys, voiced_k, loud_k, shape (B, M, 160: envelopes less their loudness), sound (B, M50, 256),
    at50 (B, M: where a frame lies among the latter), valid."""
    i, w, e = look_up(b["query"], b["keys"], b["voiced"], b["voiced_k"], b["loud"], b["loud_k"], b.get("valid"))
    B = len(i)
    near = torch.gather(b["at50"], 1, i.reshape(B, -1)).view_as(i)
    # partials only from sounds that have some
    v = torch.gather(b["voiced_k"].float(), 1, i.reshape(B, -1)).view_as(w) * w
    has = v.sum(-1, keepdim=True); v = torch.where(has > 1e-3, v / has.clamp(min=1e-3), w)
    h, n = fetch(b["shape"][..., :80], i, v), fetch(b["shape"][..., 80:], i, w)
    one = torch.ones_like(w[..., :1]); h1, n1 = fetch(b["shape"][..., :80], i[..., :1], one), fetch(b["shape"][..., 80:], i[..., :1], one)  # the nearest alone: less right, but alive
    return dict(partials=h, breath=n, partials1=h1, breath1=n1, sound=fetch(b["sound"], near, w), far=(e[..., :-1] * w).sum(-1))


# ---- the network ---------------------------------------------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, d, wide, k=7):
        super().__init__()
        self.see, self.norm = nn.Conv1d(d, d, k, padding=k // 2, groups=d), nn.LayerNorm(d, elementwise_affine=False)
        self.up, self.down = nn.Linear(d, wide), nn.Linear(wide, d)
        self.gain = nn.Parameter(torch.zeros(wide)); self.shift = nn.Parameter(torch.zeros(wide))
        nn.init.normal_(self.down.weight, std=0.01); nn.init.zeros_(self.down.bias)

    def forward(self, x, style):
        h = self.norm(self.see(x.transpose(1, 2)).transpose(1, 2)); a, b = style.chunk(2, -1)
        h = F.gelu(self.up(h * (1 + a[:, None]) + b[:, None]))
        n = h.norm(dim=1, keepdim=True); n = n / (n.mean(-1, keepdim=True) + 1e-6)  # what is rare in the phrase counts more (Woo et al. 2023)
        return x + self.down(h * n * self.gain + self.shift + h)


class Maker(nn.Module):
    def __init__(self, d=384, wide=1152, blocks=12):
        super().__init__()
        self.shape = dict(d=d, wide=wide, blocks=blocks)
        self.rough = Rough()
        self.sound, self.pitch, self.sketch = nn.Linear(SOUND + 1, d), nn.Sequential(nn.Linear(4 + 32 + STYLE, d), nn.SiLU(), nn.Linear(d, d)), nn.Linear(2 * LOOK, d)
        self.here, self.when = nn.Linear(LOOK, d), nn.Sequential(nn.Linear(64, 512), nn.SiLU(), nn.Linear(512, 512))
        self.who = nn.Sequential(nn.Linear(2 * SOUND + 2 * LOOK + 2, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU())
        self.style = nn.ModuleList(nn.Linear(512, 2 * d) for _ in range(blocks))
        self.blocks = nn.ModuleList(Block(d, wide, 11 if i % 3 == 2 else 7) for i in range(blocks))
        self.end = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, LOOK))
        for s in (*self.style, self.end[1]): nn.init.zeros_(s.weight); nn.init.zeros_(s.bias)

    @staticmethod
    def person(sound, look, voiced, logf, valid50, valid):
        """What is always so in a voice, from its reference."""
        def stat(x, m):
            m = m[..., None].float(); n = m.sum(1).clamp(min=1); u = (x * m).sum(1) / n; return u, ((x - u[:, None]).square() * m).sum(1).div(n).clamp(min=1e-6).sqrt()
        a, b = stat(sound.float(), valid50); c, e = stat(look.float(), valid); f, g = stat(logf[..., None], voiced & valid)
        return torch.cat([a, b, (c + 5) / 2, e / 2, f - 7.5, g], -1), f[:, 0]

    CHANCE = 0.5  # spread of the start around the sketch; a spectrogram is told in halves of a neper from -5 on

    def told(self, got, f0, loudness, manner, person, middle, drop=None):
        """Everything that does not change on the way. got: borrow(); f0 (B, T) Hz, 0 without a pitch; loudness dB; manner (B, T, 6): style() against what is usual for the performer;
        middle: log2 of the usual pitch. drop (B): these are told neither who speaks nor how his sounds are, only the sketch (walk(): what the person adds can then be
        followed further than it was learnt)."""
        v = (f0 > 0).float(); lf = torch.log2(f0.clamp(min=40.0)); l = loudness[..., None]
        with torch.autocast(f0.device.type, enabled=False):
            a, b = (self.rough(got[h] + l, got[n] + l, f0.float()) / 2 + 2.5 for h, n in (("partials", "breath"), ("partials1", "breath1")))
        w = torch.arange(1, 17, device=f0.device) * 0.5; ph = lf[..., None] * w * math.pi
        p = torch.cat([v[..., None], (v * (lf - middle[:, None]))[..., None], (loudness / 20 + 1.5)[..., None], (v * (lf - 7.5))[..., None], torch.sin(ph) * v[..., None], torch.cos(ph) * v[..., None], manner * v[..., None]], -1)
        x, g = self.sound(torch.cat([got["sound"], got["far"][..., None]], -1)), self.who(person)
        if drop is not None: x, g = x * (~drop)[:, None, None], g * (~drop)[:, None]
        return dict(sketch=a, x=x + self.pitch(p) + self.sketch(torch.cat([a, b], -1)), g=g)

    def forward(self, y, t, c):
        """y (B, T, 128): a point of the way at the time t (B), 0 to 1; c: told(). Where to: the end less the beginning."""
        w = torch.exp(torch.arange(32, device=t.device) * (math.log(1000.0) / 31)); e = t[:, None] * w; g = c["g"] + self.when(torch.cat([torch.sin(e), torch.cos(e)], -1))
        x = c["x"] + self.here(y)
        for s, k in zip(self.style, self.blocks):
            x = k(x, s(g))
        return self.end(x)

    @torch.inference_mode()
    def walk(self, c, steps=8, chance=1.0, seed=0, plain=None, push=0.0):
        """From the sketch to a spectrogram. plain: told() with everything dropped; push: how much further to go where the person makes the difference."""
        go = (lambda y, t: self(y, t, c).float()) if plain is None or push == 0 else (lambda y, t: (lambda v, u: v + push * (v - u))(self(y, t, c).float(), self(y, t, plain).float()))
        a = c["sketch"]; y = a + self.CHANCE * chance * torch.randn(a.shape, device=a.device, generator=torch.Generator(a.device).manual_seed(seed))
        for i in range(steps):
            t = torch.full((len(a),), i / steps, device=a.device); v = go(y, t)
            v = (v + go(y + v / steps, t + 1 / steps)) / 2 if i + 1 < steps else v  # the slope at both ends of a step (Heun)
            y = y + v / steps
        return y * 2 - 5


# ---- material ------------------------------------------------------------------------------------------------------------------

class Material:
    """Pieces of real voices, what is said in them (by themselves, or by somebody else who says the same sentence), and other recordings of the same person."""
    FRAMES, REF = 160, 2048  # 1.86 s; 41 s of reference, 50 a second
    LONG = int(REF * 0.02 / FRAME) + 1

    def __init__(self, pools, split, seed=0):
        self.pools = [data.Pool(p) for p in pools]; self.rng = np.random.default_rng(seed)
        for p in self.pools:
            for k in ("content", "tone", "perf"): setattr(p, k, np.load(p.dir / f"{k}.npy"))  # in memory: every batch takes a hundred small pieces; the others are read
            p.top = [float(np.quantile(p.perf[r["at"]: r["at"] + r["n"], 4], 0.95)) for r in p.items]; p.ok = np.load(p.dir / "heard.npy")[:, 0] if (p.dir / "heard.npy").exists() else np.ones(len(p.items), bool)
        self.of = {}
        for a, p in enumerate(self.pools):
            for i, r in enumerate(p.items):
                if p.ok[i] and data.split_of(r["corpus"], r["speaker"]) == split: self.of.setdefault((r["corpus"], r["speaker"]), []).append((a, i))
        self.of = {k: v for k, v in self.of.items() if sum(self.pools[a].items[i]["n50"] for a, i in v) > 1900 and any(self.pools[a].items[i]["n"] >= self.FRAMES + 8 for a, i in v)}
        self.people = sorted(self.of); self.mean = {}; self.kinds = {}
        for k in self.people: self.kinds.setdefault(k[0], []).append(k)
        for k, v in self.of.items():
            c = np.concatenate([self.get("content", *x)[:3000] for x in v[:40]]).astype(np.float32); self.mean[k] = c.mean(0)
        self.pairs = []

    def get(self, what, a, i):
        p, r = self.pools[a], self.pools[a].items[i]; first, n = (r["at50"], r["n50"]) if what in ("content", "tone") else (r["at"], r["n"])
        return getattr(p, what)[first: first + n]

    def take(self, what, x, at, n):
        """Frames at .. at + n of a recording, read from the disk in one piece."""
        p, r = self.pools[x[0]], self.pools[x[0]].items[x[1]]; return p.read(what, r["at"] + at, min(n, r["n"] - at))

    def lay(self, count, processes=5):
        """The same sentence by two people, laid over each other: for every moment of the second the moment of the first that says the same."""
        by = {}
        for k, v in self.of.items():
            for x in v:
                s = batches.sentence_of(self.pools[x[0]].items[x[1]])
                if s: by.setdefault(s, []).append((k, x))
        by = [[x for x in v if self.pools[x[1][0]].items[x[1][1]]["n50"] < 700] for v in by.values()]; by = [v for v in by if len({k for k, _ in v}) > 1]; want = []
        while len(want) < count:
            g = by[int(self.rng.integers(len(by)))]; (ka, a), (kb, b) = (g[int(j)] for j in self.rng.choice(len(g), 2, replace=False))
            if ka != kb and self.pools[b[0]].items[b[1]]["n"] >= self.FRAMES + 8: want.append((ka, a, kb, b))
        jobs = [(self.get("content", *b).astype(np.float32) - self.mean[kb], self.get("content", *a).astype(np.float32) - self.mean[ka]) for ka, a, kb, b in want]
        with ProcessPoolExecutor(processes) as ex: got = list(ex.map(batches._pair, jobs, chunksize=16))
        cost = np.array([g[1] for g in got]); ok = cost <= min(np.quantile(cost, 0.8), 0.62)
        self.pairs = {}
        for w, g, y in zip(want, got, ok):
            if y: self.pairs.setdefault(w[2], []).append((w[0], w[1], w[3], g[0]))
        print(f"{ok.sum()} pairs of sentences by two people, distance {cost[ok].mean():.3f}", flush=True)

    def said(self, who, x, frames50=None):
        """Content less the mean of the person, on 50 a second; frames50: these moments."""
        c = self.get("content", *x); return (c if frames50 is None else c[np.clip(frames50, 0, len(c) - 1)]).astype(np.float32) - self.mean[who]

    @staticmethod
    def between(c, at):
        i = np.clip(np.floor(at).astype(int), 0, max(len(c) - 2, 0)); f = np.clip(at - i, 0, 1)[:, None].astype(np.float32); return c[i] * (1 - f) + c[np.minimum(i + 1, len(c) - 1)] * f

    WEIGHTS = dict(vctk=0.22, librivox=0.18, emozionalmente=0.12, tsp=0.03, gtsinger=0.27, vocalset=0.18)  # speech and singing weigh nearly the same

    def draw(self, rng, count):
        k = sorted(self.kinds); w = np.array([self.WEIGHTS.get(x, 0.05) for x in k]); out = set()
        while len(out) < count: g = self.kinds[k[int(rng.choice(len(k), p=w / w.sum()))]]; out.add(g[int(rng.integers(len(g)))])
        return sorted(out)

    def batch(self, rng, people=8, each=3, other=0.4):
        out = {}; put = lambda k, v: out.setdefault(k, []).append(v); T = np.arange(self.FRAMES)
        for who in self.draw(rng, people):
            items = self.of[who]; order = rng.permutation(len(items)); mine = []; long = [x for x in items if self.pools[x[0]].items[x[1]]["n"] >= self.FRAMES + 8]
            for e in range(each):
                parallel = self.pairs and who in self.pairs and rng.random() < other
                if parallel: ka, a, b, path = self.pairs[who][int(rng.integers(len(self.pairs[who])))]
                else: b = long[int(rng.integers(len(long)))]
                p, r = self.pools[b[0]], self.pools[b[0]].items[b[1]]; s = int(rng.integers(0, r["n"] - self.FRAMES + 1)); at = np.clip(((s + T + 0.5) * FRAME - 0.0125) / 0.02, 0, r["n50"] - 1)
                lo = int(at[0]); idx = np.arange(lo, int(at[-1]) + 2)
                c = self.said(ka, a, path[np.clip(idx, 0, len(path) - 1)].astype(int)) if parallel else self.said(who, b, idx)
                f = self.get("perf", *b)[s: s + self.FRAMES]
                put("query", self.between(c, at - lo)); put("look", self.take("look", b, s, self.FRAMES)); put("env", self.take("env", b, s, self.FRAMES)[:, :160]); put("perf", f); put("loud", f[:, 4] - p.top[b[1]]); mine.append(b)
            # the reference: other recordings of the same person, 15 to 41 seconds
            want, n, n50, parts = int(rng.integers(1300, self.LONG)), 0, 0, []
            for k in order:
                x = items[int(k)]
                if x in mine and len(items) > 4: continue
                p, r = self.pools[x[0]], self.pools[x[0]].items[x[1]]; m = min(r["n"], want - n, int((self.REF - n50) * 0.02 / FRAME) - 1, 1000); z = 0
                if m < 40: break
                if r["n"] > m: z = int(rng.integers(0, r["n"] - m)); z50 = int(z * FRAME / 0.02)  # a piece of a long recording
                else: z50 = 0
                m50 = min(r["n50"] - z50, int(np.ceil(m * FRAME / 0.02)) + 2, self.REF - n50); at = np.clip(((z + np.arange(m) + 0.5) * FRAME - 0.0125) / 0.02 - z50, 0, m50 - 1); c = self.said(who, x, z50 + np.arange(m50)); f = self.get("perf", *x)[z: z + m]
                parts.append((self.between(c, at), f, self.take("env", x, z, m)[:, :160], self.take("look", x, z, m), self.get("tone", *x)[z50: z50 + m50], np.round(at).astype(np.int64) + n50, f[:, 4] - p.top[x[1]])); n += m; n50 += m50
            K, P, E, L, S, A, D = (np.concatenate(x) for x in zip(*parts)); pad = lambda x, size: np.concatenate([x, np.zeros((size - len(x), *x.shape[1:]), x.dtype)])
            for k, v, size in (("keys", K, self.LONG), ("ref_perf", P, self.LONG), ("ref_env", E, self.LONG), ("ref_look", L, self.LONG), ("sound", S, self.REF), ("at50", A, self.LONG), ("loud_k", D, self.LONG)): put(k, pad(v, size))
            put("valid", np.arange(self.LONG) < n); put("valid50", np.arange(self.REF) < n50)
        return {k: torch.from_numpy(np.stack(v)).pin_memory() for k, v in out.items()}


class Feeder:
    def __init__(self, material, workers=6, ahead=12, **kw):
        self.m, self.kw, self.pool, self.n = material, kw, ThreadPoolExecutor(workers), 0; self.queue = [self._ask() for _ in range(ahead)]

    def _ask(self):
        self.n += 1; return self.pool.submit(self.m.batch, np.random.default_rng((17, self.n)), **self.kw)

    def __next__(self):
        b = self.queue.pop(0).result(); self.queue.append(self._ask())
        return {k: v.cuda(non_blocking=True) for k, v in b.items()}


def given(b, each):
    """From a batch what the Maker is told."""
    rep = lambda x: x.repeat_interleave(each, 0); f = b["ref_perf"].float()
    person, middle = Maker.person(b["sound"], b["ref_look"], f[..., 0] > 0, torch.log2(f[..., 0].clamp(min=40.0)), b["valid50"], b["valid"])
    even = lambda e, l: torch.cat([(e[..., :80].float() - l).clamp(min=-75), (e[..., 80:].float() - l).clamp(min=-100)], -1); shape = even(b["ref_env"], f[..., 4:5])
    normal, spread = usual(style(shape, f[..., 0]), (f[..., 0] > 0) & (b["loud_k"] > -25) & b["valid"]); mine = style(even(b["env"], b["perf"][..., 4:5].float()), b["perf"][..., 0].float())
    manner = ((mine - rep(normal)[:, None]) / rep(spread)[:, None]).clamp(-3, 3) / 2
    got = borrow(dict(query=b["query"], voiced=b["perf"][..., 0] > 0, loud=b["loud"].float(), keys=rep(b["keys"]), voiced_k=rep(f[..., 0] > 0), loud_k=rep(b["loud_k"].float()), shape=rep(shape), sound=rep(b["sound"]), at50=rep(b["at50"]), valid=rep(b["valid"])))
    return dict(got=got, f0=b["perf"][..., 0].float(), loudness=b["perf"][..., 4].float(), manner=manner, person=rep(person), middle=rep(middle))


def reach(look):
    """(B, 1, 128): 1 where a recording has something to say, 0 above the end of what a codec or a narrow recording has left."""
    top = torch.quantile(look, 0.95, dim=1, keepdim=True) > -9.0; return torch.flip(torch.cummax(torch.flip(top.float(), [-1]), -1).values, [-1])


def main():
    p = argparse.ArgumentParser(); p.add_argument("--name", default="maker"); p.add_argument("--minutes", type=float, default=12); p.add_argument("--pools", default="vctk,vctk_same,librivox,emozionalmente,gtsinger,vocalset")
    p.add_argument("--lr", type=float, default=8e-4); p.add_argument("--start", default=""); a = p.parse_args()
    torch.backends.cudnn.benchmark = True; torch.cuda.set_per_process_memory_fraction(0.85); t0 = time.time()
    M = Material(a.pools.split(","), "train"); print({k: len(v) for k, v in M.kinds.items()}, f"{time.time() - t0:.0f} s", flush=True); M.lay(6000)
    each = 3; feed = Feeder(M, people=8, each=each); net = Maker().cuda()
    if a.start: net.load_state_dict(torch.load(RUNS / a.start / "maker.pt", map_location="cuda", weights_only=True)["net"])
    soft = copy.deepcopy(net).requires_grad_(False); print(f"{sum(x.numel() for x in net.parameters()) / 1e6:.1f} million weights; {time.time() - t0:.0f} s before the first step", flush=True)
    o, scale = torch.optim.AdamW(net.parameters(), a.lr, (0.9, 0.99), weight_decay=0.01), torch.amp.GradScaler("cuda"); start, step, said, log = time.time(), 0, 0.0, {}
    while (x := (time.time() - start) / 60 / a.minutes) < 1:
        lr = a.lr * min(1, step / 200) * (0.05 + 0.95 * math.cos(0.5 * math.pi * x) ** 2)
        for g in o.param_groups: g["lr"] = lr
        b = next(feed); real = b["look"].float(); m = reach(real); B = len(real)
        with torch.no_grad(): c = given(b, each)
        t = torch.rand(B, device="cuda") if step % 2 else torch.sigmoid(torch.randn(B, device="cuda")); z = torch.randn_like(real) * Maker.CHANCE
        with torch.autocast("cuda", torch.float16):
            c = net.told(**c, drop=torch.rand(B, device="cuda") < 0.15); first = c["sketch"] + z; last = (real / 2 + 2.5) * m + c["sketch"] * (1 - m); q = t[:, None, None]
            v = net(first * (1 - q) + last * q, t, c)
        d = (v.float() - (last - first)) * m; loss = d.square().mean() / m.mean()
        o.zero_grad(set_to_none=True); scale.scale(loss).backward(); scale.unscale_(o); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scale.step(o); scale.update(); step += 1
        with torch.no_grad():
            k = min(0.9995, step / (step + 10)); torch._foreach_lerp_(list(soft.parameters()), list(net.parameters()), 1 - k)
            for k, u in dict(loss=loss, sketch=((c["sketch"] - last).abs() * m).mean() * 2 / m.mean()).items(): log.setdefault(k, []).append(u.detach())
        if time.time() - start - said > 30:
            said = time.time() - start; print(f"step {step}, {said / 60:.1f} min, {1000 * said / step:.0f} ms: " + ", ".join(f"{k} {torch.stack(u).float().mean():.4f}" for k, u in log.items()), flush=True); log = {}
    d = RUNS / a.name; d.mkdir(parents=True, exist_ok=True); torch.save(dict(net=soft.state_dict(), shape=net.shape, steps=step), d / "maker.pt"); print(f"{step} steps, {(time.time() - t0) / 60:.1f} minutes in all")


if __name__ == "__main__":
    main()
