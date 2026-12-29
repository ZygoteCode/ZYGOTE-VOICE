"""Restoration, the light network: from the analysis of a damaged recording to the envelopes that the voice had (docs/machine_learning/restoration.md).
The words and the pitch stay those of the recording, the synthesis of the plug-in recolours what is there and makes anew what is missing.

    python -m zvista.restore --name mend --reach live --steps 5000        (inside ML/; the damaged twins come from zvista.damage)"""
import argparse, copy, json, math, queue, threading, time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import damage, data
from .batches import Corpus
from .keep import Keep
from .disguise import plain_of
from .losses import level, loudness, pitch_of, soft
from .muon import Muon
from .net import BANDS, FLOORS, Block, Listener, Norm, shortened, weights
from .rep import CENTRES
from .train import RUNS

SLOW = 3.0  # seconds that the picture of the damage looks back
# Frames of the future that every block may look at: 0, 35 and 116 ms
REACH = {"live": (0,) * 8, "balanced": (1, 1, 1, 0, 0, 0, 0, 0), "studio": (2, 2, 1, 1, 1, 1, 1, 1)}


DEEP = 60.0  # dB below the loud frames: quieter ones are looked at as if they were as loud as this, or silence would look like a loud hiss


class Mender(nn.Module):
    """What it says is a correction in decibels of the envelopes that came in, loudness included: a recording that lacks nothing stays as it is.
    And for every number how far off it expects to be: ln of the variance in dB squared."""
    SEEN = 3 * BANDS + 4

    def __init__(self, d=304, ahead=(1, 1, 1, 0, 0, 0, 0, 0)):
        super().__init__()
        self.enter = nn.Linear(self.SEEN, d)
        self.slow = nn.Linear(4 * BANDS, d)
        self.blocks = nn.ModuleList(Block(d, 7, a) for a in ahead)
        self.norm = Norm(d)
        self.leave = nn.Linear(d, 4 * BANDS)
        nn.init.zeros_(self.leave.weight); nn.init.zeros_(self.leave.bias)
        nn.init.constant_(self.leave.bias[2 * BANDS:], 2.5)
        self.lookahead = sum(ahead)

    @staticmethod
    def see(env, perf, top):
        """env (.., 240) dB, perf (.., 5) as the analyser gives them, top: loudness of the loud frames. The numbers of the Listener; the envelopes
        that will be corrected, relative to a level and above the floors; and that level: the loudness of the frame, but not less than DEEP
        below the loud ones."""
        l = torch.maximum(perf[..., 4:5], top - DEEP)
        v = (perf[..., :1] > 0).to(env.dtype)
        x = torch.maximum(env[..., : 2 * BANDS] - l, torch.as_tensor(FLOORS, device=env.device))
        h, n, p = (x[..., :BANDS] + 35) / 20 * v, (x[..., BANDS:] + 60) / 18, ((env[..., 2 * BANDS:] - l).clamp(min=float(FLOORS[-1])) + 60) / 18
        lf = torch.log2(perf[..., :1].clamp(min=50.0) / 200.0) * v
        return torch.cat([h, n, p, v, lf, perf[..., 3:4], ((l - top) / 12).clamp(-6, 1.5)], -1), x, l[..., 0]

    @staticmethod
    def remember(seen, real):
        """Running mean and spread of partials and breath over the last seconds, over the frames that are loud enough to show them: a telephone or a
        muffled microphone is known by what is never there. seen: (B, T, 244), real (B, T): 0 beyond the recording."""
        k = math.exp(-data.HOP / data.FS / SLOW)
        loud = torch.sigmoid((seen[..., -1:] * 12 + 30) / 3) * real[..., None]
        w = torch.cat([(loud * seen[..., 3 * BANDS: 3 * BANDS + 1]).expand(-1, -1, BANDS), loud.expand(-1, -1, BANDS)], -1)
        x = seen[..., : 2 * BANDS]
        T = x.shape[1]
        # a leaky sum over time as a convolution would need thousands of taps: in pieces it is a cumulative sum with a scale
        t = torch.arange(T, device=x.device, dtype=torch.float64)
        up, down = torch.exp(-t * math.log(k))[None, :, None], torch.exp(t * math.log(k))[None, :, None]
        leak = lambda a: (torch.cumsum(a.double() * up, 1) * down).float()
        n = leak(w) + 1e-3
        m = leak(w * x) / n
        return torch.cat([m, (leak(w * x * x) / n - m * m).clamp(min=0).add(1e-4).sqrt()], -1)

    def forward(self, seen, slow):
        x = self.enter(seen) + self.slow(slow)
        for b in self.blocks:
            x = b(x)
        y = self.leave(self.norm(x)).float()
        return y[..., : 2 * BANDS], y[..., 2 * BANDS:].clamp(-2.0, 7.0)


def curves(B, gen, device):
    """Microphones and edges: (B, 1, 80) in dB."""
    r = lambda *s: torch.rand(*s, device=device, generator=gen)
    f = torch.tensor(CENTRES, device=device, dtype=torch.float32)[None]
    lf = torch.log2(f)
    on = lambda p: (r(B, 1) < p).float()
    shelf = lambda at, g: g * torch.sigmoid((lf - torch.log2(at)) * 3)
    c = -shelf(50 * 14 ** r(B, 1), 24 * r(B, 1) - 12) + shelf(2000 * 5 ** r(B, 1), 24 * r(B, 1) - 12)
    for _ in range(5):
        c = c + on(0.6) * (12 * r(B, 1) - 6) * torch.exp(-0.5 * ((lf - torch.log2(200 * 50 ** r(B, 1))) / (0.15 + 0.6 * r(B, 1))) ** 2)
    c = c * on(0.6)
    order = lambda: 2.0 + (8 * r(B, 1)).round()
    lo, hi = 60 * (400 / 60) ** r(B, 1), 1500 * (16000 / 1500) ** r(B, 1)
    c = c - on(0.3) * 4.343 * torch.log1p((lo / f) ** (2 * order())) - on(0.35) * 4.343 * torch.log1p((f / hi) ** (2 * order()))
    return c[:, None]


def add(a, b):
    return 4.342944819 * torch.log(torch.exp(0.230258509 * a) + torch.exp(0.230258509 * b))


def worsen(env, perf, good, gperf, gen, colour=True):
    """What is a sum of decibels: another microphone, another edge, faint noise that belongs to the recording and stays, one colour for both."""
    B, T, _ = env.shape
    d = env.device
    r = lambda *s: torch.rand(*s, device=d, generator=gen)
    real = perf[..., 4] > -119.5
    before = perf[..., 4]
    three = lambda c: c.repeat(1, 1, 3)
    if colour:
        knots = (r(B, 1, 6) * 16 - 8) * (r(B, 1, 1) < 0.4)  # of the studio: nothing to be repaired; flat towards the highs
        knots[..., 4:] = knots[..., 3:4]
        c = F.interpolate(knots, BANDS, mode="linear", align_corners=True)
        env, good = env + three(c), good + c.repeat(1, 1, 2)
        env = env + three(curves(B, gen, d))
    on = (r(B, 1) < 0.35)
    top = torch.quantile(before, 0.95, dim=1, keepdim=True)
    slope = -(r(B, 1, 1) * 5) * (torch.arange(BANDS, device=d) / 11.6)[None, None]
    noise = torch.where(on[..., None], (top - 25 - 30 * r(B, 1))[..., None] - 36 + slope + 1.5 * torch.randn(B, T, BANDS, device=d, generator=gen), torch.tensor(-160.0, device=d))
    env = torch.cat([env[..., :BANDS], add(env[..., BANDS: 2 * BANDS], noise), add(env[..., 2 * BANDS:], noise)], -1)
    good = torch.cat([good[..., :BANDS], add(good[..., BANDS:], noise)], -1)
    relevel = lambda e, p: torch.cat([p[..., :4], torch.where(real, loudness(e[..., : 2 * BANDS], p[..., 0]), p[..., 4])[..., None]], -1)
    return env.clamp(min=-160), relevel(env, perf), good.clamp(min=-160), relevel(good, gperf)


class Words:
    """What the frozen Listener of the plug-in hears in the restored envelopes against what it hears in the good ones: a restoration that sounds fine and
    says something else is none. The third spectrum follows from the other two (disguise.plain_of)."""
    def __init__(self, name):
        from .train_listener import load
        self.m = load(name)

    def __call__(self, said, q, good, gperf):
        """said: levels against `base` (came + correction)."""
        f0, base = q["f0"], q["base"][..., None]
        env = said + base
        env = torch.cat([torch.where(f0[..., None] > 0, env[..., :BANDS], torch.full_like(env[..., :BANDS], -160.0)), env[..., BANDS:]], -1)
        env = torch.cat([env, plain_of(env[..., :BANDS], env[..., BANDS:], f0)], -1)
        loud = loudness(env[..., : 2 * BANDS], f0)
        top = (q["base"] + q["lift"]).masked_fill(q["fit"] < 0.5, -200).quantile(0.95, 1)[:, None, None]
        mine = self.m(Listener.see(env, torch.stack([f0, 0 * f0, 0 * f0, q["voicing"], loud], -1), top))
        with torch.no_grad():
            g = torch.cat([good, plain_of(good[..., :BANDS], good[..., BANDS:], gperf[..., 0])], -1)
            his = self.m(Listener.see(g, gperf, q["top"][..., None]))
        w = torch.sigmoid((q["loud"] - q["top"] + 35) / 3) * q["fit"]
        return ((mine.float() - his.float()).square().mean(-1) * w).sum(1) / w.sum(1).clamp(min=1)


class Pairs:
    """Pieces of damaged recordings and what they were, made by threads while the card computes."""
    def __init__(self, corpus, batch, frames, seed, threads=2):
        self.c, self.B, self.T = corpus, batch, frames
        ids = [i for n in corpus.names for i in corpus.speakers[n] if (corpus.pools[corpus.items[i]["pool"]].dir / "bad_env.npy").exists()]
        share = dict(librivox=0.24, vctk=0.20, aishell3=0.08, tsp=0.03, vocalset=0.15, gtsinger=0.30)
        n = {}
        for i in ids:
            n[corpus.items[i]["corpus"]] = n.get(corpus.items[i]["corpus"], 0) + corpus.items[i]["n"]
        w = np.array([corpus.items[i]["n"] / n[corpus.items[i]["corpus"]] * share[corpus.items[i]["corpus"]] for i in ids])
        self.ids, self.p = np.array(ids), np.cumsum(w / w.sum())
        self.hours = sum(n.values()) * data.HOP / data.FS / 3600
        self.q, self.stop = queue.Queue(4), False
        for t in range(threads):
            threading.Thread(target=self.work, args=(np.random.default_rng((seed, t)),), daemon=True).start()

    def piece(self, i, a, n):
        it = self.c.items[i]; P = self.c.pools[it["pool"]]; r = P.items[it["index"]]; at = r["at"] + a
        return P.read("bad_env", at, n), P.read("bad_perf", at, n), P.read("env", at, n)[:, : 2 * BANDS], P.read("perf", at, n), it["seen"], int(P.bad_kind[it["index"], 0])

    def make(self, rng):
        B, T = self.B, self.T
        e, p = np.zeros((B, T, 3 * BANDS), np.uint8), np.zeros((B, T, 5), np.float32)
        g, q = np.full((B, T, 2 * BANDS), -160, np.float16), np.zeros((B, T, 5), np.float32)
        p[..., 4] = q[..., 4] = -120
        seen, kind = np.ones((B, 2 * BANDS), np.float32), np.zeros(B, np.int64)
        for b in range(B):
            i = int(self.ids[min(int(np.searchsorted(self.p, rng.random())), len(self.ids) - 1)])
            n = min(T, self.c.items[i]["n"]); a = int(rng.integers(0, self.c.items[i]["n"] - n + 1))
            e[b, :n], p[b, :n], g[b, :n], q[b, :n], seen[b], kind[b] = self.piece(i, a, n)
        return [torch.from_numpy(x).pin_memory() for x in (e, p, g, q, seen, kind)]

    def work(self, rng):
        while not self.stop:
            try:
                b = self.make(rng)
            except Exception as x:
                b = x
            while not self.stop:
                try:
                    self.q.put(b, timeout=0.5); break
                except queue.Full:
                    pass

    def next(self):
        b = self.q.get(timeout=120)
        if isinstance(b, Exception):
            raise b
        e, p, g, q, seen, kind = (x.cuda(non_blocking=True) for x in b)
        return e.float() * damage.STEP - 160, p, g.float(), q, seen, kind


def question(env, perf, good, gperf, seen):
    """What the network is given and what it is measured by."""
    real = (perf[..., 4] > -119.5).float()
    top = torch.quantile(perf[..., 4], 0.95, dim=1)[:, None, None]
    x, came, base = Mender.see(env, perf, top)
    slow = Mender.remember(x, real)
    l = gperf[..., 4]
    y = torch.maximum(good - l[..., None], torch.as_tensor(FLOORS, device=good.device))
    # loudness and pitch of what the voice was; partials count where both analyses hear a note
    gtop = torch.quantile(l, 0.95, dim=1)[:, None]
    p8 = torch.zeros(*l.shape, 8, device=l.device)
    p8[..., 0] = (gperf[..., 0] > 0) & (perf[..., 0] > 0)
    p8[..., 2] = torch.log2(gperf[..., 0].clamp(min=40.0) / 200.0) * p8[..., 0]
    # How much louder every frame has to become, if the loud ones as a whole stay as loud as they are. What another gain has done is not known.
    w = torch.sigmoid((l - gtop + 12) / 3) * real
    after = l - (w * (l - perf[..., 4])).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
    q = dict(y=y, perf=p8, loud=l, top=gtop, fit=real, same=((gperf[..., 0] > 0) == (perf[..., 0] > 0)).float(), seen=seen,
             f0=perf[..., 0], voicing=perf[..., 3], base=base, lift=after - base, least=(top[..., 0] - 50 - base))
    return x, slow, came, q


def mending_loss(answer, doubt, q):
    """Decibels where somebody hears them: the shape of every frame, its changes, its loudness; noise where there was silence; and whether the network
    knows how wrong it is. Every one a mean, one for each voice of the batch."""
    y, v = q["y"].float(), q["perf"][..., 0].float()
    wh, wn, r = weights(q["loud"], q["top"], v, y)
    ok = q["fit"] * q["same"]
    W = torch.cat([(wh * ok)[..., None] * r[..., :BANDS], 0.7 * (wn * ok)[..., None] * r[..., BANDS:]], -1) * q["seen"][:, None]
    d = level(answer, pitch_of(q["perf"])) - y
    mean = lambda x, w: (x * w).sum(tuple(range(1, x.ndim))) / w.sum(tuple(range(1, w.ndim))).clamp(min=1.0)
    shape = mean(soft(d), W)
    W2 = torch.minimum(W[:, 1:], W[:, :-1])
    move = mean(soft(d[:, 1:] - d[:, :-1]), W2)
    louder = loudness(answer, q["f0"])
    loud = mean(soft(louder - q["lift"]), wn * q["fit"])
    quiet = mean(soft(F.relu(louder - torch.maximum(q["lift"], q["least"]))), (1 - wn) * q["fit"])
    e2 = d.detach().square().clamp(max=900)
    sure = mean(0.5 * (e2 * torch.exp(-doubt) + doubt), W)
    return shape, move, loud, quiet, sure


def figures(said, came, q, kind, doubt):
    """Errors in dB by kind of damage: as it came and as it was mended; where the recording has the band, and where it has not; of the loudness; and how
    large the network thinks its errors are."""
    f = pitch_of(q["perf"])
    y, wh_wn = q["y"], weights(q["loud"], q["top"], q["perf"][..., 0], q["y"])
    wh, wn, r = wh_wn
    W = torch.cat([wh[..., None].expand(-1, -1, BANDS), wn[..., None].expand(-1, -1, BANDS)], -1) * r * q["seen"][:, None] * (q["fit"] * q["same"])[..., None]
    gone = (came <= torch.as_tensor(FLOORS, device=came.device) + 3) | (came < y - 25)  # nothing there
    out = {}
    for name, a in (("came", came), ("mended", said)):
        d = (level(a, f) - y).square().clamp(max=1600) * W
        for part, m in (("kept", ~gone), ("lost", gone)):
            out[name, part] = ((d * m).sum((1, 2)), (W * m).sum((1, 2)))
        out[name, "loud"] = (((loudness(a, q["f0"]) - q["lift"]).square().clamp(max=1600) * wn * q["fit"]).sum(1), (wn * q["fit"]).sum(1))
    for part, m in (("kept", ~gone), ("lost", gone)):
        out["thinks", part] = ((torch.exp(doubt) * W * m).sum((1, 2)), (W * m).sum((1, 2)))
    return out, kind


@torch.inference_mode()
def exam(net, batches, crowd=None):
    rows = {}
    g = torch.Generator("cuda"); g.manual_seed(7)
    for k, b in enumerate(batches):
        for colour in (False, True):
            env, perf, good, gperf, seen, kind = b
            env, perf, good, gperf = worsen(env, perf, good, gperf, g, colour)
            x, slow, came, q = question(env, perf, good, gperf, seen)
            with torch.autocast("cuda", torch.float16):
                more, doubt = net(x, slow)
            o, _ = figures(came + more, came, q, kind, doubt)
            for i, m in enumerate(kind.tolist()):
                names = [damage.KINDS[j] for j in range(len(damage.KINDS)) if m >> j & 1] if not colour else ["colour and edges"]
                for n in names or ["nothing"]:
                    for key, (s, w) in o.items():
                        a = rows.setdefault(n, {}).setdefault(key, [0.0, 0.0]); a[0] += float(s[i]); a[1] += float(w[i])
    return {n: {k: (a / w) ** 0.5 if w > 50 else float("nan") for k, (a, w) in v.items()} for n, v in rows.items()}


def show(r):
    return "\n".join(f"   {n:18s} bands that are there {v['came', 'kept']:5.2f} -> {v['mended', 'kept']:5.2f} dB (thinks {v['thinks', 'kept']:4.1f}),  that are lost {v['came', 'lost']:5.1f} -> {v['mended', 'lost']:5.2f} dB"
                     f" (thinks {v['thinks', 'lost']:4.1f}),  loudness {v['came', 'loud']:5.2f} -> {v['mended', 'loud']:5.2f} dB" for n, v in sorted(r.items()))


def main(extra=()):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--steps", type=int, default=5000); p.add_argument("--reach", default="balanced"); p.add_argument("--width", type=int, default=304)
    p.add_argument("--batch", type=int, default=40); p.add_argument("--frames", type=int, default=360); p.add_argument("--muon", type=float, default=1.2e-3); p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--memory", type=float, default=0.75); p.add_argument("--seed", type=int, default=1); p.add_argument("--looks", type=int, default=3); p.add_argument("--ear", default=None, help="Listener whose words are compared"); p.add_argument("--words", type=float, default=1.0); p.add_argument("--every", type=int, default=3, help="the words are compared in one step of so many, with so much more weight"); p.add_argument("--resume", action="store_true"); p.add_argument("--start", default=None, help="trained run with more patience to begin from"); p.add_argument("--pools", default="vctk_same,vctk,librivox,aishell3,tsp,vocalset,gtsinger")
    a = p.parse_args(extra or None)
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True
    torch.cuda.set_per_process_memory_fraction(a.memory)
    folder = RUNS / a.name; folder.mkdir(parents=True, exist_ok=True)
    (folder / "arguments.json").write_text(json.dumps(vars(a), indent=1))
    pools = tuple(x for x in a.pools.split(",") if (data.CACHE / x / "bad_env.npy").exists())
    s, v = Pairs(Corpus(pools, "train"), a.batch, a.frames, a.seed), Pairs(Corpus(pools, "valid"), a.batch, a.frames, 5, 1)
    fixed = [v.next() for _ in range(8)]; v.stop = True
    m = Mender(a.width, REACH[a.reach]).cuda()
    if a.start:
        z = torch.load(RUNS / a.start / "net.pt", map_location="cuda", weights_only=True)
        m.load_state_dict(shortened(z["net"], REACH[z["shape"]["reach"]], REACH[a.reach]))
    ema = copy.deepcopy(m).eval().requires_grad_(False)
    mats = [(n, q) for n, q in m.named_parameters() if q.ndim == 2 and n.startswith("blocks") and min(q.shape) > 16]
    ids = {id(q) for _, q in mats}
    opt, muon = torch.optim.AdamW([q for q in m.parameters() if id(q) not in ids], a.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=True), Muon(mats, a.muon, weight_decay=0.01)
    scale = torch.amp.GradScaler("cuda", 2.0 ** 13)
    gen = torch.Generator("cuda"); gen.manual_seed(a.seed)
    words = Words(a.ear) if a.ear else None
    print(f"{sum(q.numel() for q in m.parameters()) / 1e6:.2f} M weights, look-ahead {m.lookahead} frames; {s.hours:.1f} hours of damaged recordings", flush=True)
    keep = Keep(folder, dict(m=m, ema=ema, opt=opt, muon=muon, scale=scale))
    first, spent = keep.load() if a.resume else (0, 0.0)
    if first:  # not the same pieces again
        s.stop = True; s = Pairs(s.c, a.batch, a.frames, a.seed + first); gen.manual_seed(a.seed + first)
    t0, mean = time.time() - spent, []
    for step in range(first, a.steps):
        x = step / a.steps
        rate = x / 0.03 if x < 0.03 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (x - 0.03) / 0.97))
        for o, lr in ((opt, a.lr), (muon, a.muon)):
            for g in o.param_groups:
                g["lr"] = lr * rate
        env, perf, good, gperf, seen, kind = s.next()
        env, perf, good, gperf = worsen(env, perf, good, gperf, gen)
        u, slow, came, q = question(env, perf, good, gperf, seen)
        with torch.autocast("cuda", torch.float16):
            more, doubt = m(u, slow)
        shape, move, loud, quiet, sure = (x.mean() for x in mending_loss(came + more, doubt, q))
        loss = shape + 0.5 * move + 0.5 * loud + 0.5 * quiet + 0.1 * sure
        heard = torch.zeros((), device="cuda")
        if words and step % a.every == 0:
            with torch.autocast("cuda", torch.float16):
                heard = words(came + more, q, good, gperf).mean()
            loss = loss + a.words * a.every * heard
        m.zero_grad(set_to_none=True)
        scale.scale(loss).backward(); scale.unscale_(opt); scale.unscale_(muon)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0)
        scale.step(opt); scale.step(muon); scale.update()
        torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - min(0.999, (1 + step) / (10 + step)))
        mean.append(torch.stack([shape, move, loud, quiet, sure, heard]).detach())
        if step % 250 == 249:
            print(f"step {step + 1}, {(time.time() - t0) / (step + 1) * 1000:.0f} ms, shape, changes, loudness, noise, doubt, words " + " ".join(f"{x:.3f}" for x in torch.stack(mean).mean(0).tolist()), flush=True); mean = []
        if (step + 1) % (a.steps // a.looks) == 0:
            print(show(exam(ema, fixed)), flush=True)
            print(f"{(time.time() - t0) / 60:.1f} minutes", flush=True)
            torch.save(dict(kind="mender", net=ema.state_dict(), shape=dict(d=a.width, reach=a.reach), step=step + 1, minutes=(time.time() - t0) / 60), folder / "net.pt")
        keep.save(step + 1, time.time() - t0)
    s.stop = True
    keep.done()
    return ema


if __name__ == "__main__":
    main()
