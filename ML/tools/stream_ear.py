"""Teaches the ear of Whisper small to hear a moment at a time (zvista/live.py, hearing): in chunks, with a little of what comes and ten seconds of what was, it learns to say what the published one says when
it has heard the whole half minute.

    python tools/stream_ear.py <run> --minutes 35 [--mend]      -> runs/<run>/words.pt        (inside ML/; 5 GB on the card)
    python tools/stream_ear.py <run> --look [--mend]

One network for all sizes: every batch has a chunk and a look ahead of its own (SIZES, in values of 20 ms). --mend: it hears ruined recordings and says what the published one hears in the good ones, for
the restoration. How far: as in heal_words.py, 1 is as far as from the mean of everything."""
import argparse, math, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "tools")
from zvista import live, seedvc, tune, whisper
import heal_words

SIZES = ((7, 4), (7, 4), (14, 6), (14, 6), (7, 2), (14, 4), (16, 8), (25, 10))  # the two of the plug-in twice: 12 rows and 8 ahead, 24 and 12
TRIED = ((7, 4), (14, 6))


def ahead_of(steps, c, a):
    """Which values lie ahead of the chunks"""
    return (torch.arange(steps)[:, None] + 1) * c + torch.arange(a)


@torch.no_grad()
def look(E, T, far, D, mend, sizes=TRIED):
    out = []
    for c, a in sizes:
        d, late = [], []
        for good, bad, much in zip(*D):
            with torch.autocast("cuda", torch.float16): g, (h, f) = T(good[None].cuda()), live.hearing(E, (bad if mend else good)[None].cuda(), c, a)
            n, k = h.shape[1], much.cuda() > 0.5; d.append(far(h, g[:, :n])[0][0][k[:n]]); at = ahead_of(f.shape[1], c, a); late.append(far(f[0], g[0][at])[0][k[at]])
        d, late = torch.cat(d), torch.cat(late); out.append((c, a, float(d.mean()), float(d.sort().values[-len(d) // 10:].mean()), float(late.mean())))
    return out


@torch.no_grad()
def edge(T, far, D, sizes=TRIED, count=6):
    """The published ear without any lesson: at every chunk it hears the whole half minute up to there anew, and nothing after it"""
    out = []
    for c, a in sizes:
        d = []
        for good, _, much in list(zip(*D))[:count]:
            x = good.cuda(); h = torch.zeros(1500, 768, device="cuda"); ends = [min(1500, k + c + a) for k in range(0, 1500, c)]
            with torch.autocast("cuda", torch.float16):
                g = T(x[None]).float()[0]
                for i in range(0, len(ends), 8): e = torch.tensor(ends[i: i + 8], device="cuda"); y = T(x[None] * (torch.arange(480000, device="cuda")[None] < 320 * e[:, None])).float(); [h.__setitem__(slice((i + j) * c, min(1500, (i + j + 1) * c)), y[j, (i + j) * c: (i + j + 1) * c]) for j in range(len(e))]
            d.append(far(h, g)[0][much.cuda() > 0.5])
        d = torch.cat(d); out.append((c, a, float(d.mean()), float(d.sort().values[-len(d) // 10:].mean()), float("nan")))
    return out


say = lambda r: " | ".join(f"{20 * c} ms and {20 * a} ahead: {m:.3f}, worst tenth {w:.2f}, what lies ahead {l:.3f}" for c, a, m, w, l in r)


def main():
    p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--minutes", type=float, default=35); p.add_argument("--batch", type=int, default=4); p.add_argument("--lr", type=float, default=4e-5); p.add_argument("--workers", type=int, default=4); p.add_argument("--seed", type=int, default=1); p.add_argument("--start"); p.add_argument("--mend", action="store_true"); p.add_argument("--look", action="store_true"); p.add_argument("--edge", action="store_true", help="only how far the published ear is when it hears nothing of what comes"); a = p.parse_args()
    d = tune.RUNS / a.run; d.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); torch.cuda.set_per_process_memory_fraction(0.85); T = whisper.load(); t0 = time.time(); dice = np.random.default_rng((105, a.seed)); first = seedvc.EAR if a.mend else None
    with ProcessPoolExecutor(a.workers) as ex:
        D = [torch.from_numpy(np.stack(v)) for v in zip(*ex.map(heal_words.window, [((5, i), "held") for i in range(24)]))]; far = heal_words.Far(T, D[0], D[2], ("mend-half",) if a.mend else ("final-half",)); T = T.half()
        if a.edge: print("the published one, up to the present:", say(edge(T, far, D))); return
        E = whisper.ear(tune.RUNS / (a.start or (a.run if a.look else first))) if a.look or a.start or first else whisper.load(); print("before:          ", say(look(E, T, far, D, a.mend)), flush=True)
        if a.look: return
        E.requires_grad_(True); E.where.requires_grad_(False); P = [q for q in E.parameters() if q.requires_grad]; mean = [q.detach().clone() for q in P]; O = torch.optim.AdamW(P, lr=a.lr, betas=(0.9, 0.98), weight_decay=0.0); scale = torch.amp.GradScaler("cuda", init_scale=4096.0); ahead, n, step, lost, t0, slept = deque(), 0, 0, [], time.time(), 0.0
        while (u := (time.time() - t0) / 60 / a.minutes) < 1:
            while len(ahead) < 4 * a.batch: ahead.append(ex.submit(heal_words.window, ((a.seed, 78, n), "train"))); n += 1
            t = time.time(); good, bad, much = (torch.from_numpy(np.stack(v)).cuda() for v in zip(*[ahead.popleft().result() for _ in range(a.batch)])); slept += time.time() - t; x = bad if a.mend else good
            for g in O.param_groups: g["lr"] = a.lr * (min(1.0, (step + 1) / 100) if u < 0.1 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (u - 0.1) / 0.9)))
            c, f = SIZES[int(dice.integers(len(SIZES)))]
            with torch.no_grad(), torch.autocast("cuda", torch.float16): g = T(good)
            with torch.autocast("cuda", torch.float16): h, z = live.hearing(E, x, c, f, int(dice.integers(live.LAST)) if dice.random() < 0.7 else 0, light=6)
            m, at = h.shape[1], ahead_of(z.shape[1], c, f); apart = lambda v, y, k: (lambda e, w: sum((w * (u + 0.01).sqrt()).sum() for u in e) / len(e) + 0.5 * sum((w * u).sum() for u in e) / len(e))(far(v, y), k / k.sum()); e = far(h, g[:, :m]); loss = apart(h, g[:, :m], much[:, :m]) + 0.3 * apart(z, g[:, at], much[:, at]); much = much[:, :m]
            scale.scale(loss).backward(); scale.unscale_(O); size = float(torch.nn.utils.clip_grad_norm_(P, 1.0)); scale.step(O); scale.update(); O.zero_grad(set_to_none=True); step += 1; lost.append(float(e[0][much > 0.5].mean()))
            with torch.no_grad(): torch._foreach_lerp_(mean, P, max(0.003, 1 / (step + 1)))
            if step % 50 == 0: print(f"step {step} {(time.time() - t0) / 60:.1f} min  how far {np.mean(lost[-50:]):.4f}  gradient {size:.2f}  waited for lessons {100 * slept / (time.time() - t0):.0f} %", flush=True)
        for f in ahead: f.cancel()
    E.requires_grad_(False); end = look(E, T, far, D, a.mend); print("the end:         ", say(end), flush=True); last = [q.detach().clone() for q in P]
    for q, m in zip(P, mean): q.data.copy_(m)
    smooth = look(E, T, far, D, a.mend); print("mean of the way: ", say(smooth), flush=True); better = sum(r[2] for r in end) < sum(r[2] for r in smooth)
    if better: [q.data.copy_(v) for q, v in zip(P, last)]
    tune.terms(a.run, shelves=tune.SHARE); torch.save({k: v.half().cpu() for k, v in E.state_dict().items()}, d / "words.pt"); print(f"kept: {'the end' if better else 'the mean of the way'} | {step} steps, {(time.time() - t0) / 60:.1f} minutes, most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")


if __name__ == "__main__": main()
