"""Teaches the network of the engine for files to work a moment at a time (zvista/live.py): four steps instead of twelve, one question at each instead of two or three, and the rows that are finished told once.

    python tools/teach_live.py prepare final-half 450 [--mend] [--quick quick-1]      once: what the engine for files does with so many phrases, every step of the way -> cache/live/<run> (4 GB of the card, 2 s
                                                                                      and 7 MB each); --quick: and what a live engine with this ear would have heard of them
    python tools/teach_live.py <new run> final-half --minutes 40 [--mend]      -> runs/<new run>/seedvc.pt (5 GB)

The teacher is the engine for files as it is used: the example and the whole phrase before its eyes, twelve steps, guidance. A lesson is one phrase of it, cut into chunks as in live.py. Every chunk is asked for
one stretch of the teacher's way, from one of the moments MOMENTS to the next: straight from here to there. So nothing has to be guessed: the same noise always leads to the same end. A chunk sees the example and
the chunks before it, finished, and a few rows after it; never more. What is finished is told as what it is (the end of the way, t = 1), once for all steps."""
import argparse, json, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, ".")
from zvista import data, live, seedvc, tune, whisper

HOME, HOP, FS = data.CACHE / "live", data.HOP, data.FS
SIZES = ((12, 8), (12, 8), (24, 12), (24, 12), (12, 4), (24, 8), (28, 14), (43, 16))  # rows of 11.6 ms: a chunk, and what is heard ahead of it; the two of the plug-in twice
SPEAKS, SINGS = dict(librivox_italian=0.3, emozionalmente=0.35, vctk=0.2, voices=0.15), dict(singers=0.4, italian_songs=0.35, vocalset=0.25)


LIVE = ((24, 12), (12, 8))  # the two of the plug-in: what the network is told about them is what a live engine hears (live.told), mistakes and all


def draw(rng, S):
    """Somebody performs, somebody else is the voice -> the performance, 9 s of the voice, whether it is a song"""
    song = rng.random() < 0.4; pick = lambda w: list(w)[int(rng.choice(len(w), p=np.array(list(w.values())) / sum(w.values())))]; a = pick(SINGS if song else SPEAKS); b = pick(SINGS if rng.random() < (0.6 if song else 0.2) else SPEAKS); n = int(rng.uniform(6, 11) * FS) // HOP * HOP; wave = lambda x: x.astype(np.float32) / 32768 * np.float32(10 ** (rng.uniform(-12, 2) / 20))
    return wave(S[a].two(rng, FS, n)[1]), wave(S[b].two(rng, 9 * FS, FS)[0]), song


def ruined(rng, S):
    """A bad recording of somebody, and other seconds of the same one"""
    names = [k for k in tune.FULL if k in S]; w = np.array([tune.SHARE[k] for k in names]); a, b = (v.astype(np.float32) / 32768 for v in S[names[int(rng.choice(len(names), p=w / w.sum()))]].two(rng, 9 * FS, int(rng.uniform(6, 11) * FS) // HOP * HOP)); a, b = tune.spoilt([a, b], rng); return b, a, False


def prepare(run, count, mend, quick=None, seed=9):
    d = HOME / run; d.mkdir(parents=True, exist_ok=True); done = len(list(d.glob("*.pt"))); E = seedvc.SeedVC(run); E.only = True; S = {k: tune.Shelf(k, "train") for k in tune.SHARE if (tune.SHELVES / k / "index.json").exists()}; t0, sound = time.time(), 0.0
    quick = whisper.ear(tune.RUNS / quick) if quick else None
    speech, sung = dict(late=7, height=1.0, through="12"), dict(late=7, voice=0.3, spare=0.5, strict=True, height=1.0, through="12", push=1.0, keep_key=True)
    for i in range(done, count):
        rng = np.random.default_rng((seed, i, mend)); x, r, song = (ruined if mend else draw)(rng, S)
        try: c = E.convert(x, r, seed=i, fine=0.0, **(dict(late=7, through="1hw", octaves=0.0) if mend else sung if song else speech))
        except RuntimeError as e: print(i, "left out:", str(e)[:80]); c = None
        if c:
            c["way"], c["T"] = c["way"][list(live.MOMENTS)], [c["T"][k] for k in live.MOMENTS]
            if quick: c["live"] = {s: live.told(E, *E.went, song, *s, quick).half().cpu() for s in LIVE}
        torch.save(c, d / f"{i:05d}.new"); (d / f"{i:05d}.new").replace(d / f"{i:05d}.pt"); sound += len(x) / FS
        if i % 50 == 49: print(f"{i + 1} phrases, {(time.time() - t0) / 60:.1f} min, {sound / 60:.0f} minutes of sound", flush=True)
    print(f"{count} phrases of {run}, {(time.time() - t0) / 60:.1f} min, most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")


def tokens(c, sizes, rng, noise=0.15):
    """A phrase as rows of three kinds: the example and the finished phrase, which the network remembers, and the chunks that it is asked for"""
    look, way, said, T = c["look"].cuda().float(), c["way"].cuda().float(), c["said"].cuda().float(), c["T"]; m, n = look.shape[1], way.shape[1]; C, A = sizes; L = c.get("live", {}).get(sizes) if rng.random() < 0.8 else None; first = C if L is not None else int(rng.integers(1, C + 1)); at = [0, *range(first, n, C)] if first < n else [0]; M = live.MOMENTS if len(T) > len(live.MOMENTS) else tuple(range(len(T))); dev = look.device
    rows, block, own, x, goal, when, long = [], [], [], [], [], [], []
    for j, k in enumerate(at):
        e = at[j + 1] if j + 1 < len(at) else n; f = min(n, e + A); s = int(rng.integers(len(M) - 1)); a, b = M[s], M[s + 1]; r = torch.arange(k, f, device=dev); rows.append(r); block.append(torch.full((f - k,), j, device=dev)); own.append(r < e); x.append(way[a, k:f]); goal.append((way[b, k:f] - way[a, k:f]) / (T[b] - T[a])); when.append(torch.full((f - k,), T[a], device=dev))
    rows, block, own, when = (torch.cat(v) for v in (rows, block, own, when)); done = way[-1] + noise * float(rng.random()) * torch.randn_like(way[-1]); edges = torch.tensor(at[1:] + [n], device=dev); belongs = torch.searchsorted(edges, torch.arange(n, device=dev), right=True); starts = torch.tensor(at, device=dev); q = m + n
    place = torch.cat([torch.arange(q, device=dev), m + rows]); kind = torch.cat([torch.full((m,), -1, device=dev), belongs, block]); asked = torch.arange(len(place), device=dev) >= q; begin = m + starts[kind.clamp(min=0)]
    see = (~asked[None]) & ((kind[None] < kind[:, None]) | (~asked[:, None]) & (kind[None] == kind[:, None])) & ((kind[None] < 0) | (place[None] >= begin[:, None] - live.PAST)) | asked[None] & asked[:, None] & (kind[None] == kind[:, None])
    said = said[:, place]
    if L is not None: L = L.cuda().float(); j, r = kind[m:], place[m:] - m; said = torch.cat([said[:, :m], L[j, r - j * C][None]], 1)
    zero = torch.zeros(q, seedvc.MELS, device=dev); return dict(x=torch.cat([zero, torch.cat(x)])[None], known=torch.cat([look[0], done, torch.zeros(len(rows), seedvc.MELS, device=dev)])[None], said=said, who=c["who"].cuda().float(), t=torch.cat([torch.ones(q, device=dev), when])[None], place=place, see=see, seen=c["seen"].cuda().float() if c["seen"] is not None else None, goal=torch.cat(goal), own=own, asked=q)


def answer(w, k, light=9):
    """What the network says about the rows that are asked for"""
    with torch.autocast("cuda", enabled=False): u = 1000 * k["t"][..., None] * w.freqs; u = torch.cat([u.cos(), u.sin()], -1); a = torch.outer(k["place"].float(), 10000 ** (-torch.arange(0, 64, 2, device=u.device).float() / 64)); turn = a.cos(), a.sin()
    e = w.time(u); h = w.mix(torch.cat([k["x"], k["known"], w.said(k["said"]), k["who"][:, None].expand(-1, k["x"].shape[1], -1)], -1)); h = h if k["seen"] is None else h + w.window(k["seen"])[:, k["place"]]; kept = []
    def layer(h, i, beside=None):
        l = w.layers[i]; h = h if beside is None else l.skip(torch.cat([h, beside], -1)); q, x, v = (y.unflatten(2, (l.heads, -1)).transpose(1, 2) for y in l.qkv(l.n1(h, e)).chunk(3, -1)); h = h + l.o(F.scaled_dot_product_attention(seedvc.rotate(q, turn), seedvc.rotate(x, turn), v, attn_mask=k["see"]).transpose(1, 2).flatten(2)); y = l.n2(h, e); return h + l.b(F.silu(l.a(y)) * l.gate(y))
    for i in range(seedvc.DEEP):
        b = [kept.pop()] if i > seedvc.DEEP // 2 else []; h = checkpoint(layer, h, i, *b, use_reentrant=False) if i < light and torch.is_grad_enabled() else layer(h, i, *b)
        if i < seedvc.DEEP // 2: kept.append(h)
    return w.out(w.last(h, e))[0, k["asked"]:]


def far(v, k):
    """The mean difference; the rows ahead, which are thrown away in use, count a third"""
    d = (v.float() - k["goal"]).abs().mean(1); return (d * torch.where(k["own"], 1.0, 0.33)).sum() / torch.where(k["own"], 1.0, 0.33).sum()


def main():
    p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("teacher"); p.add_argument("count", nargs="?", type=int, default=450); p.add_argument("--minutes", type=float, default=40); p.add_argument("--lr", type=float, default=3e-5); p.add_argument("--seed", type=int, default=1); p.add_argument("--start"); p.add_argument("--mend", action="store_true"); p.add_argument("--quick"); a = p.parse_args()
    if a.run == "prepare": prepare(a.teacher, a.count, a.mend, a.quick); return
    d = tune.RUNS / a.run; d.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); rng = np.random.default_rng((106, a.seed)); torch.cuda.set_per_process_memory_fraction(0.85); files = sorted((HOME / a.teacher).glob("*.pt")); held, files = files[:16], files[16:]; read = lambda f: torch.load(f, map_location="cpu", weights_only=True)
    w, g = seedvc.load(seen=seedvc.sees(a.start or a.teacher)); seedvc.towards(w, g, a.start or a.teacher); H = [c for c in map(read, held) if c]
    @torch.no_grad()
    def look():
        out = {}
        for s in ((12, 8), (24, 12)):
            r = np.random.default_rng(5); e = []
            for c in H:
                with torch.autocast("cuda", torch.float16): k = tokens(c, s, r, 0.0); e.append(float(far(answer(w, k), k)))
            out[s] = float(np.mean(e))
        return out
    say = lambda r: " | ".join(f"chunks of {c}, {x} ahead: {v:.4f}" for (c, x), v in r.items()); print(f"{len(files)} phrases; before: {say(look())}", flush=True)
    P = [q.requires_grad_(True) for q in w.parameters()]; mean = [q.detach().cpu().clone() for q in P]; O = torch.optim.AdamW(P, lr=a.lr, betas=(0.9, 0.98), weight_decay=0.0, fused=True); scale = torch.amp.GradScaler("cuda", init_scale=4096.0); t0, step, lost, taken = time.time(), 0, [], 0
    while (u := (time.time() - t0) / 60 / a.minutes) < 1:
        if not (c := read(files[int(rng.integers(len(files)))])): continue
        for q in O.param_groups: q["lr"] = a.lr * tune.rate_at(u)
        for _ in range(2):  # twice, cut otherwise and at other moments
            with torch.autocast("cuda", torch.float16): k = tokens(c, SIZES[int(rng.integers(len(SIZES)))], rng); e = far(answer(w, k), k)
            scale.scale(e).backward(); scale.unscale_(O); size = float(torch.nn.utils.clip_grad_norm_(P, 5.0)); scale.step(O); scale.update(); O.zero_grad(set_to_none=True); step += 1; lost.append(float(e))
        if step % 20 == 0: taken += 1; here = [q.detach().cpu() for q in P]; torch._foreach_lerp_(mean, here, max(0.05, 1 / (taken + 1)))
        if step % 100 == 0: print(f"step {step} {(time.time() - t0) / 60:.1f} min  {np.mean(lost[-100:]):.4f}  gradient {size:.2f}", flush=True)
        if step % 1000 == 0: print("so far:", say(look()), flush=True)
    end = [q.detach().cpu().clone() for q in P]; first = look(); print("the end:        ", say(first), flush=True)
    with torch.no_grad(): [q.copy_(v.cuda()) for q, v in zip(P, mean)]
    second = look(); print("mean of the way:", say(second), flush=True); best = end if sum(first.values()) < sum(second.values()) else mean; names = [n for n, _ in w.named_parameters()]
    torch.save(dict(walker={n: v.half() for n, v in zip(names, best)}, guide={n: v.detach().half().cpu() for n, v in g.named_parameters()}), d / "seedvc.pt"); (d / "live.json").write_text(json.dumps(dict(moments=live.MOMENTS, teacher=a.teacher))); tune.terms(a.run, a.teacher); print(f"{step} steps, {(time.time() - t0) / 60:.1f} minutes, most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")


if __name__ == "__main__": main()
