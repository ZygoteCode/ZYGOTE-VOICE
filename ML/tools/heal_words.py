"""What is said, told from a ruined recording. The encoder of Whisper small, which tells the twin that mends what somebody says, mishears what went through a telephone, a clipping amplifier or a noise
reduction. With the words of the good recording in their place the twin says everything right, whatever else it hears and sees of the bad one (docs/validation/results.md, 45). So a copy of that encoder
learns to hear in a ruined recording what the published one hears in the good one: the same recordings and the same bad luck as in the lessons of the twin (tune.spoilt), half a minute at a time.

    python tools/heal_words.py <run> --minutes 30       -> runs/<run>/words.pt        (inside ML/; 4 GB on the card)
    python tools/heal_words.py <run> --look             how far it is from the words of the good recordings, for people that nobody has learnt from

How far: 1 is as far as from the mean of everything. As the twin sees it: after the first layer of its Guide, which is all that it ever sees of the words."""
import argparse, math, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, ".")
from zvista import data, seedvc, tune, whisper
from zvista.measure import to16k

FS, LONG, ROW = data.FS, 480000, 320
_shelves = {}


def shelves(split):
    if split not in _shelves: _shelves[split] = {k: s for k in tune.SHARE if (tune.SHELVES / k / "index.json").exists() and (s := tune.Shelf(k, split)).people}
    return _shelves[split]


def window(job):
    """Half a minute at 16 kHz, good and ruined, and how much every row of 20 ms counts: some recordings of different people one after the other, each with troubles of its own; in two of five the
    end stays empty, as it does in use."""
    seed, split = job; rng = np.random.default_rng(seed); S = shelves(split); names = list(S); w = np.array([tune.SHARE[k] for k in names]); w /= w.sum(); good, bad, much = np.zeros(LONG, np.float32), np.zeros(LONG, np.float32), np.zeros(LONG // ROW, np.float32); at, short = 0, rng.random() < 0.4
    while LONG - at >= 4 * 16000:
        n = int(min(LONG - at, rng.uniform(4, 13) * 16000)) // ROW * ROW; a = S[names[int(rng.choice(len(w), p=w))]].two(rng, FS, n * FS // 16000)[1].astype(np.float32) / 32768; b = a if rng.random() < 0.15 else tune.spoilt([a], rng)[0]
        x, y = (np.resize(to16k(seedvc.even(v), FS).astype(np.float32), n) for v in (a, b)); e = 10 * np.log10(np.square(x.reshape(-1, ROW)).mean(1) + 1e-10); good[at: at + n], bad[at: at + n] = x, y; much[at // ROW: (at + n) // ROW] = np.where(e > np.quantile(e, 0.95) - 35, 1.0, 0.2); at += n
        if short and rng.random() < 0.5: break
    return good, bad, much


class Far:
    """How far what one hears is from what the other hears, a number for every row: as the two networks of Seed-VC see it, and in all 768 numbers alike."""
    def __init__(self, teacher, good, much, runs=("final-mend", "final")):
        self.P = [torch.load(seedvc.kept(r), map_location="cuda", weights_only=True)["guide"]["into.weight"].float() for r in runs]
        with torch.no_grad(), torch.autocast("cuda", torch.float16): h = torch.cat([teacher(g[None].cuda()).float()[0][m.cuda() > 0.5] for g, m in zip(good, much)])
        self.std = h.std(0) + 1e-6; h = h - h.mean(0); self.size = [float((h @ p.T).square().sum(1).mean()) for p in self.P]

    def __call__(self, h, g): d = h.float() - g.float(); return [(d @ p.T).square().sum(-1) / s for p, s in zip(self.P, self.size)] + [(d / self.std).square().mean(-1)]


@torch.no_grad()
def look(ear, teacher, far, D):
    """Over the pieces that nobody learns from: how far (as the twin sees it, the mean and the worst tenth of the rows), 1 - cosine, and the same for good recordings, which it must not harm"""
    A, B = [], []
    for good, bad, much in zip(*D):
        on = much.cuda() > 0.5
        with torch.autocast("cuda", torch.float16): g, h, k = teacher(good[None].cuda()), ear(bad[None].cuda()), ear(good[None].cuda())
        for v, out in ((h, A), (k, B)): out.append(torch.stack([far(v, g)[0][0][on], 1 - torch.nn.functional.cosine_similarity(v.float(), g.float(), -1)[0][on]]))
    a, b = torch.cat(A, 1), torch.cat(B, 1); worst = a[0].sort().values[-len(a[0]) // 10:].mean(); return dict(ruined=float(a[0].mean()), worst=float(worst), cosine=float(a[1].mean()), good=float(b[0].mean()), cosine_good=float(b[1].mean()))


say = lambda r: f"as the twin sees it {r['ruined']:.3f}, its worst tenth {r['worst']:.2f}, 1 - cosine {r['cosine']:.3f}; good recordings {r['good']:.3f}, {r['cosine_good']:.3f}"


def main():
    p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--minutes", type=float, default=30); p.add_argument("--batch", type=int, default=4); p.add_argument("--lr", type=float, default=4e-5); p.add_argument("--workers", type=int, default=7); p.add_argument("--seed", type=int, default=1); p.add_argument("--start"); p.add_argument("--look", action="store_true"); a = p.parse_args()
    d = tune.RUNS / a.run; d.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); torch.cuda.set_per_process_memory_fraction(0.8); T = whisper.load(); t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        D = [torch.from_numpy(np.stack(v)) for v in zip(*ex.map(window, [((5, i), "held") for i in range(40)]))]; far = Far(T, D[0], D[2]); print(f"40 windows of people nobody learns from, {time.time() - t0:.0f} s", flush=True); print("the published one:", say(look(T, T, far, D)), flush=True)
        E = whisper.ear(tune.RUNS / (a.start or a.run)) if a.look or a.start else whisper.load()
        if a.look or a.start: print("this one:        ", say(look(E, T, far, D)), flush=True)
        if a.look: return
        E.requires_grad_(True); E.where.requires_grad_(False); P = [q for q in E.parameters() if q.requires_grad]; mean = [q.detach().clone() for q in P]; O = torch.optim.AdamW(P, lr=a.lr, betas=(0.9, 0.98), weight_decay=0.0); scale = torch.amp.GradScaler("cuda", init_scale=4096.0); ahead, n, step, lost, t0, slept = deque(), 0, 0, [], time.time(), 0.0
        while (u := (time.time() - t0) / 60 / a.minutes) < 1:
            while len(ahead) < 4 * a.batch: ahead.append(ex.submit(window, ((a.seed, 77, n), "train"))); n += 1
            t = time.time(); good, bad, much = (torch.from_numpy(np.stack(v)).cuda() for v in zip(*[ahead.popleft().result() for _ in range(a.batch)])); slept += time.time() - t
            for g in O.param_groups: g["lr"] = a.lr * (min(1.0, (step + 1) / 100) if u < 0.1 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (u - 0.1) / 0.9)))
            with torch.no_grad(), torch.autocast("cuda", torch.float16): g = T(good)
            with torch.autocast("cuda", torch.float16): h = E(bad)
            e = far(h, g); w = much / much.sum(); loss = sum((w * (v + 0.01).sqrt()).sum() for v in e) / len(e) + 0.5 * sum((w * v).sum() for v in e) / len(e)  # far rows are decided for, not averaged; and the farthest still count the most
            scale.scale(loss).backward(); scale.unscale_(O); size = float(torch.nn.utils.clip_grad_norm_(P, 1.0)); scale.step(O); scale.update(); O.zero_grad(set_to_none=True); step += 1; lost.append(float(e[0][much > 0.5].mean()))
            with torch.no_grad(): torch._foreach_lerp_(mean, P, max(0.003, 1 / (step + 1)))
            if step % 50 == 0: print(f"step {step} {(time.time() - t0) / 60:.1f} min  how far {np.mean(lost[-50:]):.4f}  gradient {size:.2f}  waited for lessons {100 * slept / (time.time() - t0):.0f} %", flush=True)
        for f in ahead: f.cancel()
    E.requires_grad_(False); end = look(E, T, far, D); print("the end:         ", say(end), flush=True); last = [q.detach().clone() for q in P]
    for q, m in zip(P, mean): q.data.copy_(m)
    smooth = look(E, T, far, D); print("mean of the way: ", say(smooth), flush=True)
    if end["ruined"] < smooth["ruined"]: [q.data.copy_(v) for q, v in zip(P, last)]
    tune.terms(a.run, shelves=tune.SHARE); torch.save({k: v.half().cpu() for k, v in E.state_dict().items()}, d / "words.pt"); print(f"kept: {'the end' if end['ruined'] < smooth['ruined'] else 'the mean of the way'} | {step} steps, {(time.time() - t0) / 60:.1f} minutes, most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")


if __name__ == "__main__": main()
