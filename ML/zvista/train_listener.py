"""Training of the Listener by the clock: python -m zvista.train_listener --name listener-live --reach live --minutes 10   (inside ML/)"""
import argparse, copy, json, math, queue, threading, time
import numpy as np
import torch

from . import data
from .batches import Corpus, full
from .disguise import Disguise
from .keep import Keep
from .losses import loudness
from .muon import Muon
from .net import BANDS, CONTENT, EAR_REACH, PERF, Listener, shortened
from .train import POOLS, RUNS

def importance():
    """The first axes of the content carry the variance of the teacher: square root of their share."""
    f = data.basis()
    s = 1.0 / np.linalg.norm(f["axes"], axis=0)  # the axes are whitened: their length is one over the standard deviation
    w = s / s.mean()
    return torch.tensor(w, dtype=torch.float32)


class Crops:
    def __init__(self, corpus, batch, frames, seed, threads=2):
        self.c, self.B, self.T = corpus, batch, frames
        n = {}
        for i in corpus.items:
            n[i["corpus"]] = n.get(i["corpus"], 0) + i["n"]
        w = np.array([i["n"] / n[i["corpus"]] * {"librivox": 0.33, "vctk": 0.17, "aishell3": 0.08, "tsp": 0.03, "vocalset": 0.12, "gtsinger": 0.27}.get(i["corpus"], 0.1) for i in corpus.items])
        self.p = np.cumsum(w / w.sum())
        self.number = {n: k for k, n in enumerate(corpus.names)}
        self.q, self.stop = queue.Queue(4), False
        for t in range(threads):
            threading.Thread(target=self.work, args=(np.random.default_rng((seed, t)),), daemon=True).start()

    def make(self, rng):
        e = np.zeros((self.B, self.T, 3 * BANDS), np.float16)
        p = np.zeros((self.B, self.T, 5), np.float32)
        e[:], p[..., 4] = -160, -120  # beyond the end of a recording there is silence
        c = np.zeros((self.B, self.T, CONTENT), np.float32)
        m, top = np.zeros((self.B, self.T), np.float32), np.zeros((self.B, 1, 1), np.float32)
        said, way, who, mu = np.zeros((self.B, self.T, CONTENT), np.int8), np.zeros((self.B, self.T, PERF), np.float32), np.zeros(self.B, np.int64), np.zeros(self.B, np.float32)
        for b in range(self.B):
            i = int(np.searchsorted(self.p, rng.random()))
            it = self.c.items[min(i, len(self.c.items) - 1)]
            P = self.c.pools[it["pool"]]; r = P.items[it["index"]]
            n = min(self.T, r["n"]); a = int(rng.integers(0, r["n"] - n + 1))
            s = slice(r["at"] + a, r["at"] + a + n)
            e[b, :n], p[b, :n] = P.read("env", s.start, n), P.read("perf", s.start, n)
            pos = np.clip(((np.arange(a, a + n) + 0.5) * data.HOP / data.FS - 0.0125) / 0.02, 0, r["n50"] - 1.001)
            k = pos.astype(int); f = (pos - k)[:, None].astype(np.float32)
            v = P.read("content", r["at50"] + int(k[0]), int(min(k[-1] + 2, r["n50"]) - k[0])).astype(np.float32); k -= k[0]
            c[b, :n] = v[k] * (1 - f) + v[np.minimum(k + 1, len(v) - 1)] * f
            if it["speaker"] in self.c.moves:  # what the voice adds to every sound is not said
                scale, shift = self.c.moves[it["speaker"]]
                c[b, :n] = c[b, :n] * scale + shift
            top[b] = self.c.normal[it["speaker"]].top
            m[b, :n] = 0.15 + 0.85 * (p[b, :n, 4] > top[b, 0, 0] - 40)
            if self.c.ear:  # for the disguise: the words as the core knows them, and how they were said
                said[b, :n], way[b, :n] = P.read(f"ear_{self.c.ear}", s.start, n), full(it["p8"][a: a + n])
                who[b], mu[b] = self.number[it["speaker"]], self.c.normal[it["speaker"]].mu
        return [torch.from_numpy(x).pin_memory() for x in (e, p, c.astype(np.float16), m, top, said, way, who, mu)]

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
        return [x.cuda(non_blocking=True) if x.dtype == torch.int64 else x.cuda(non_blocking=True).float() for x in b]


def in_disguise(crowd, perf, said, way, who, mu, gen):
    """The same words from somebody else: envelopes and performance as the analyser would have measured them."""
    lift = (torch.rand(len(who), device=who.device, generator=gen) - 0.5) * 0.4
    other = crowd.draw(who, gen)
    env, f0 = crowd(said / 16, way, perf[..., 4], other, mu, lift)
    real = perf[..., 4:5] > -119.5
    return torch.where(real, env, -160.0), torch.cat([f0[..., None], perf[..., 1:]], -1)


def disturb(env, perf, top, gen, clean=False):
    """Another body, another microphone, another room, on the band axis (half critical bands: a stretch of the vocal tract is a shift).
    Returns envelopes, performance and top as the analyser would have measured them. clean: only body and microphone."""
    B, T, _ = env.shape
    d = env.device
    r = lambda *s: torch.rand(*s, device=d, generator=gen)
    x = env.view(B, T, 3, BANDS)
    # shift by up to 2.2 bands (about 13 %) above 500 Hz, less below
    b = torch.arange(BANDS, device=d, dtype=torch.float32)
    s = (r(B, 1) * 4.4 - 2.2) * (r(B, 1) < 0.7)
    at = (b[None] + s * (b[None] / 14).clamp(max=1)).clamp(0, BANDS - 1.001)
    k = at.long(); f = (at - k)[:, None, None]
    gather = lambda j: x.gather(3, j[:, None, None].expand(B, T, 3, BANDS))
    x = gather(k) * (1 - f) + gather((k + 1).clamp(max=BANDS - 1)) * f
    # a smooth filter: six knots of up to 9 dB
    knots = (r(B, 1, 6) * 18 - 9) * (r(B, 1, 1) < 0.6)
    eq = torch.nn.functional.interpolate(knots, BANDS, mode="linear", align_corners=True)[:, :, None]
    x = x + eq
    if not clean:
        # noise with a slope, 5 to 40 dB under the loud frames
        on = (r(B, 1) < 0.5).float()
        slope = -(r(B, 1, 1) * 6) * (b / 11.6)[None, None]
        level = (top[:, 0] - 5 - 35 * r(B, 1))[..., None] - 36 + slope + 1.5 * torch.randn(B, T, BANDS, device=d, generator=gen)
        level = torch.where(on[..., None] > 0, level, -160.0)
        add = lambda u, v: 4.342944819 * torch.log(torch.exp(0.230258509 * u) + torch.exp(0.230258509 * v))
        x = torch.stack([x[:, :, 0], add(x[:, :, 1], level), add(x[:, :, 2], level)], 2)
        # a small bandwidth
        hi = torch.where(r(B, 1) < 0.2, 44 + 34 * r(B, 1), 99.0)
        x = torch.where((b[None] > hi)[:, None, None], x.clamp(max=-135.0), x)
    x = x.reshape(B, T, 3 * BANDS)
    # The analyser measures the loudness of what arrives, and the loud syllables move with it.
    before = perf[..., 4]
    real = before > -119.5
    after = torch.where(real, loudness(x[..., : 2 * BANDS], perf[..., 0]), before)
    w = (real & (before > top[..., 0] - 12)).float()
    moved = ((after - before) * w).sum(1) / w.sum(1).clamp(min=1)
    perf = torch.cat([perf[..., :4], after[..., None]], -1)
    return x, perf, top + moved[:, None, None]


def loss_of(y, c, m, w):
    d = ((y - c) ** 2 * w).mean(-1)
    cos = 1 - torch.nn.functional.cosine_similarity(y * w.sqrt(), c * w.sqrt(), dim=-1)
    s = m.sum()
    return (d * m).sum() / s, (cos * m).sum() / s


def load(name):
    s = torch.load(RUNS / name / "net.pt", map_location="cuda", weights_only=True)
    m = Listener(s["shape"]["d"], EAR_REACH[s["shape"]["reach"]]).cuda().eval().requires_grad_(False)
    m.load_state_dict(s["net"])
    return m


@torch.inference_mode()
def fill(name, crowd_of, ear, pools=POOLS, m=None):
    """Writes what a Listener hears in every recording into the caches, frame by frame in steps of 1/16: the core is trained on what it
    will be given later. ear_<name>: the recording as it is. ear_<name>_other: the same words said by somebody else, a voice of the crowd
    of the core `crowd_of`, which knows the words as the Listener `ear` hears them. A few minutes; 8 GB for all pools."""
    torch.cuda.set_per_process_memory_fraction(0.7)  # beyond the memory of the card Windows swaps, and everything crawls
    m = m or load(name)
    t0 = time.time()
    crowd = Disguise(crowd_of, Corpus(POOLS, "train", ear=ear))
    gen = torch.Generator("cuda"); gen.manual_seed(9)
    P = {p: data.Pool(p) for p in pools}
    new = {(p, x): np.lib.format.open_memmap(P[p].dir / f"ear_{name}{x}.new", "w+", np.int8, (len(P[p].perf), CONTENT)) for p in pools for x in ("", "_other")}
    for split in ("train", "valid", "test"):
        c = Corpus(pools, split, ear=ear)
        order = sorted((i for n in c.names for i in c.speakers[n]), key=lambda i: c.items[i]["n"])  # recordings of like length together
        at = 0
        while at < len(order):
            longest = c.items[order[min(at + 63, len(order) - 1)]]["n"]
            ids = order[at: at + max(1, min(64, 24000 // longest))]
            at += len(ids)
            n = -(-max(c.items[i]["n"] for i in ids) // 64) * 64  # few different sizes: the card then keeps its pieces of memory
            z = lambda *s: np.zeros((len(ids), *s), np.float32)
            env, perf, top, said, way, mu = z(n, 3 * BANDS), z(n, 5), z(1, 1), z(n, CONTENT), z(n, PERF), z()
            env[:], perf[..., 4] = -160, -120
            for k, i in enumerate(ids):
                it = c.items[i]; Q = c.pools[it["pool"]]; w = c.normal[it["speaker"]]
                env[k, :it["n"]], perf[k, :it["n"]], top[k], mu[k] = Q.slice("env", it["index"]), Q.slice("perf", it["index"]), w.top, w.mu
                said[k, :it["n"]], way[k, :it["n"]] = c.content(i, 0, it["n"]), full(it["p8"])
            e, q, t, d, y, u = (torch.from_numpy(x).cuda() for x in (env, perf, top, said, way, mu))
            other = in_disguise(crowd, q, d * 16, y, torch.randint(0, len(crowd.g), (len(ids),), device="cuda", generator=gen), u, gen)
            for x, (e_, q_) in (("", (e, q)), ("_other", other)):
                with torch.autocast("cuda", torch.float16):
                    h = m(Listener.see(e_, q_, t))
                h = (h.float() * 16).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
                for k, i in enumerate(ids):
                    r = c.pools[c.items[i]["pool"]].items[c.items[i]["index"]]
                    new[pools[c.items[i]["pool"]], x][r["at"]: r["at"] + r["n"]] = h[k, : r["n"]]
        print(f"  {name} has heard {split}: {time.time() - t0:.0f} s", flush=True)
        del c
    for f in new.values():
        f.flush()
    del f, P
    new.clear()
    for p in pools:
        for x in ("", "_other"):
            f = data.CACHE / p / f"ear_{name}{x}.new"
            f.replace(f.with_suffix(".npy"))


def main(extra=()):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--minutes", type=float, default=0); p.add_argument("--reach", default="live")
    p.add_argument("--fill", action="store_true", help="no training: write what this Listener hears into the caches")
    p.add_argument("--steps", type=int, default=0, help="instead of minutes")
    p.add_argument("--crowd", default=None, help="core whose voices lend their bodies to the words"); p.add_argument("--ear", default=None, help="the Listener that this core was trained with")
    p.add_argument("--width", type=int, default=320); p.add_argument("--batch", type=int, default=40); p.add_argument("--frames", type=int, default=360)
    p.add_argument("--lr", type=float, default=1.5e-3); p.add_argument("--memory", type=float, default=0.75); p.add_argument("--seed", type=int, default=1); p.add_argument("--looks", type=int, default=4)
    p.add_argument("--muon", type=float, default=0.0, help="rate of the orthogonal steps for the matrices of the blocks; 0: AdamW for all")
    p.add_argument("--resume", action="store_true"); p.add_argument("--start", default=None, help="trained run with more patience to begin from")
    a = p.parse_args(extra or None)
    if a.fill:
        return fill(a.name, a.crowd, a.ear)
    assert a.minutes > 0 or a.steps > 0
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True
    torch.cuda.set_per_process_memory_fraction(a.memory)
    folder = RUNS / a.name; folder.mkdir(parents=True, exist_ok=True)
    (folder / "arguments.json").write_text(json.dumps(vars(a), indent=1))
    train, valid = Corpus(POOLS, "train", ear=a.ear), Corpus(POOLS, "valid", ear=a.ear)
    crowd = Disguise(a.crowd, train) if a.crowd else None
    # With a crowd every piece is heard twice, in a disguise and as it is.
    s, v = Crops(train, a.batch // 2 if crowd else a.batch, a.frames, a.seed), Crops(valid, a.batch, a.frames, 5, 1)
    fixed = [v.next() for _ in range(6)]; v.stop = True
    m = Listener(a.width, EAR_REACH[a.reach]).cuda()
    if a.start:
        z = torch.load(RUNS / a.start / "net.pt", map_location="cuda", weights_only=True)
        m.load_state_dict(shortened(z["net"], EAR_REACH[z["shape"]["reach"]], EAR_REACH[a.reach]))
    ema = copy.deepcopy(m).eval().requires_grad_(False)
    w = importance().cuda()
    mats = [(n, q) for n, q in m.named_parameters() if a.muon and q.ndim == 2 and n.startswith("blocks") and min(q.shape) > 16]
    ids = {id(q) for _, q in mats}
    opt, muon = torch.optim.AdamW([q for q in m.parameters() if id(q) not in ids], a.lr, betas=(0.9, 0.98), weight_decay=0.02, fused=True), Muon(mats, a.muon, weight_decay=0.01) if mats else None
    scale = torch.amp.GradScaler("cuda", 2.0 ** 13)
    gen = torch.Generator("cuda"); gen.manual_seed(a.seed)
    keep = Keep(folder, dict(m=m, ema=ema, opt=opt, scale=scale) | (dict(muon=muon) if muon else {}))
    step, spent = keep.load() if a.resume else (0, 0.0)
    if step:  # not the same pieces again
        s.stop = True; s = Crops(train, a.batch // 2 if crowd else a.batch, a.frames, a.seed + step); gen.manual_seed(a.seed + step)
    t0, total, look, mean = time.time() - spent, a.minutes * 60, 0, []

    @torch.inference_mode()
    def exam(net, noisy=False):
        g = torch.Generator("cuda"); g.manual_seed(3)
        e, z = 0.0, 0.0
        for env, perf, c, mask, top, said, way, who, mu in fixed:
            if noisy == "other":
                env, perf = in_disguise(crowd, perf, said, way, who, mu, g)
            elif noisy:
                env, perf, top = disturb(env, perf, top, g)
            with torch.autocast("cuda", torch.float16):
                y = net(Listener.see(env, perf, top))
            e += (((y - c) ** 2 * w).mean(-1) * mask).sum() / mask.sum() / len(fixed)
            z += ((c ** 2 * w).mean(-1) * mask).sum() / mask.sum() / len(fixed)
        return 100 * (1 - float(e / z))

    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.2f} M weights, look-ahead {m.lookahead} frames ({m.lookahead * 11.61:.0f} ms)", flush=True)
    point = lambda: step / a.steps if a.steps else (time.time() - t0) / total
    while (x := point()) < 1:
        rate = x / 0.03 if x < 0.03 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (x - 0.03) / 0.97))
        for o, lr in ((opt, a.lr), (muon, a.muon)):
            for g in o.param_groups if o else ():
                g["lr"] = lr * rate
        env, perf, c, mask, top, said, way, who, mu = s.next()
        if crowd:
            other = in_disguise(crowd, perf, said, way, who, mu, gen)
            env, perf, top, mask = torch.cat([other[0], env]), torch.cat([other[1], perf]), torch.cat([top, top]), torch.cat([mask, mask])
        env, perf, top = disturb(env, perf, top, gen)
        with torch.autocast("cuda", torch.float16):
            y = m(Listener.see(env, perf, top))
        if crowd:
            # In a disguise the words are to be found, whoever says them; then the voice as it is has to say no more than was found there. What only
            # the voice itself could tell is who speaks.
            k = min(1.0, x / 0.2)
            c = torch.cat([c, (1 - k) * c + k * y[: len(c)].detach().float()])
        d, cos = loss_of(y, c, mask, w)
        loss = d + cos
        m.zero_grad(set_to_none=True); scale.scale(loss).backward(); scale.unscale_(opt)
        if muon:
            scale.unscale_(muon)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        scale.step(opt)
        if muon:
            scale.step(muon)
        scale.update(); step += 1
        torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - min(0.999, (1 + step) / (10 + step)))
        mean.append(loss.detach())
        if x > (look + 1) / a.looks or step == 200:
            look += step != 200
            print(f"step {step}, {(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / step * 1000:.0f} ms, loss {float(torch.stack(mean).mean()):.3f}; variance of the teacher explained: {exam(ema):.1f} %, disturbed {exam(ema, True):.1f} %" + (f", in disguise {exam(ema, 'other'):.1f} %" if crowd else ""), flush=True)
            mean = []
        keep.save(step, time.time() - t0)
    s.stop = True
    keep.done()
    torch.save(dict(net=ema.state_dict(), shape=dict(d=a.width, reach=a.reach), step=step, minutes=a.minutes), folder / "net.pt")
    print(f"end: step {step}; explained {exam(ema):.1f} %, disturbed {exam(ema, True):.1f} %", flush=True)
    return ema


if __name__ == "__main__":
    main()
