"""Teaches the ear of the restoration to listen with the text in its hand (zvista/told.py). It starts as the healed ear (heal_words.py) and learns, from a ruined recording and what is said in it, what
the published Whisper small hears in the good one.

    python tools/tell_words.py prepare 1200             once: windows of half a minute, good and ruined, and what Whisper large writes down from both -> cache/told (4 GB on the card, 1 s each)
    python tools/tell_words.py <run> --minutes 35       learns by the clock -> runs/<run>/told.pt (5 GB)
    python tools/tell_words.py <run> --look             how far it is from the good recordings, for people that nobody has learnt from, with no text, the text it is given in use, the right one

Four kinds of lessons, because all four happen in use:
  heard    the text is what Whisper large has written down from the ruined recording, mistakes and all, with how sure it was of every word
  right    the same recording, but somebody has corrected the text: certain, laid over the ruined sound by Whisper large
  fresh    the right text with new bad luck for the recording at every lesson; the times of the words come from the good one and are shaken a little
  none     no text, new bad luck: a stretch of a recording in which nobody speaks. Where there is no text at all the plug-in uses the healed ear, which has never learnt to read

Half of what it is marked for is how far its numbers are from those of the good recording (as in heal_words.py), the other half whether the writing half of Whisper small still reads the right words in
them: a few wrong numbers that turn one word into another cost little of the first and much of the second."""
import argparse, json, math, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "."); sys.path.insert(0, "tools")
from zvista import data, scribe, seedvc, told, tune, whisper
from zvista.measure import to16k
import heal_words

FS, LONG, ROW, HOME = data.FS, 480000, 320, data.CACHE / "told"
ENGLISH = ("English", "en")
GROUPS = dict(italian=(0.50, dict(librivox_italian=0.5, emozionalmente=0.2, italian_songs=0.3)), english=(0.28, dict(vctk=0.5, voices=0.5)), sung=(0.14, dict(singers=0.85, vocalset=0.15)), others=(0.08, dict(voices=1.0)))  # one language in a window
KINDS = dict(heard=0.38, right=0.30, fresh=0.27, none=0.05)
_shelves = {}


def shelf(name, split, english=None):
    """english: of the people of many languages only these, or only the others"""
    k = name, split, english
    if k not in _shelves:
        s = tune.Shelf(name, split)
        if english is not None: s.of = {w: [i for i in v if (i["lang"] in ENGLISH) == english] for w, v in s.of.items()}; s.of = {w: v for w, v in s.of.items() if sum(i["n"] for i in v) > 30 * FS}; s.people = sorted(s.of)
        _shelves[k] = s
    return _shelves[k]


def content(seed, split):
    """The good recording of a window: pieces of 4 to 13 s, one after the other, all in one language -> their group and [(first sample at 16 kHz, samples, the piece at 44.1 kHz)]"""
    rng = np.random.default_rng((101, seed, split != "train")); names = list(GROUPS); g = names[int(rng.choice(len(names), p=np.array([GROUPS[k][0] for k in names])))]; own = GROUPS[g][1]; w = np.array(list(own.values())); at, out, only = 0, [], None; short = rng.random() < 0.4
    while LONG - at >= 4 * 16000:
        n = int(min(LONG - at, rng.uniform(4, 13) * 16000)) // ROW * ROW; k = list(own)[int(rng.choice(len(w), p=w / w.sum()))]; s = shelf(k, split, None if k != "voices" else g == "english")
        if g in ("sung", "others"): only = only or (s, s.people[int(rng.integers(len(s.people)))]); s = only[0]; keep = s.people; s.people = [only[1]]
        x = s.two(rng, FS, n * FS // 16000)[1].astype(np.float32) / 32768
        if only: s.people = keep
        out.append((at, n, x)); at += n
        if short and rng.random() < 0.5: break
    return g, out


def window(job):
    """(seed, split, luck) -> good, ruined (16 bits, 16 kHz) and how much every row of 20 ms counts. luck: which bad luck; -1: none"""
    seed, split, luck = job; good, bad, much = np.zeros(LONG, np.int16), np.zeros(LONG, np.int16), np.zeros(LONG // ROW, np.float32); rng = np.random.default_rng((102, seed, luck + 1, split != "train")); small = lambda v: (np.clip(v, -1, 1) * 32767).astype(np.int16)
    for at, n, a in content(seed, split)[1]:
        b = a if luck < 0 or rng.random() < 0.12 else tune.spoilt([a], rng)[0]; x, y = (np.resize(to16k(seedvc.even(v), FS).astype(np.float32), n) for v in (a, b)); e = 10 * np.log10(np.square(x.reshape(-1, ROW)).mean(1) + 1e-10); good[at: at + n], bad[at: at + n] = small(x), small(y); much[at // ROW: (at + n) // ROW] = np.where(e > np.quantile(e, 0.95) - 35, 1.0, 0.2)
    return good, bad, much


def prepare(count, split, workers=5, ahead=24):
    """What Whisper large writes down from the good and from the ruined version of a window, and the right text laid over the ruined one. Goes on where it stopped."""
    d = HOME / split; d.mkdir(parents=True, exist_ok=True); f = d / "said.jsonl"; done = sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0
    if done >= count: print(f"{split}: {done} windows are ready"); return
    S, t0 = scribe.Scribe(), time.time(); live = lambda v: np.trim_zeros(v, "b").astype(np.float32) / 32768; row = lambda W: [[w.text, round(w.start, 2), round(w.end, 2), round(w.sure, 4), list(w.pieces)] for w in W]
    with ProcessPoolExecutor(workers) as ex, open(d / "good.raw", "r+b" if done else "wb") as A, open(d / "bad.raw", "r+b" if done else "wb") as B, open(d / "much.raw", "r+b" if done else "wb") as C, open(f, "a", encoding="utf-8") as T:
        A.seek(done * 2 * LONG); B.seek(done * 2 * LONG); C.seek(done * 4 * (LONG // ROW)); q, n = deque(), done
        def hear(X): return torch.cat([S.hear(X[j: j + 4]) for j in range(0, len(X), 4)])
        def written(H, L, X): T, P, C = S.write(H, L); return [(l, S.words(i, *c, len(x) / 16000), p) for l, i, c, p, x in zip(L, T, C, P, X)]
        for k in range(done, count, 8):  # the listening half leaves the card while the other one writes: eight windows at a time instead of four
            while n < count and len(q) < ahead: q.append((n, ex.submit(window, (n, split, 0)))); n += 1
            W = [(i, *j.result()) for i, j in (q.popleft() for _ in range(min(8, len(q))))]; G, D = [live(w[1]) for w in W], [live(w[2]) for w in W]; D = [np.resize(x, len(g)) if len(x) < 1600 else x for x, g in zip(D, G)]
            S.a.to("cuda"); U, V = hear(G), hear(D); S.a.to("cpu"); torch.cuda.empty_cache(); names = list(S.tongues); L = [names[int(j)] for j in S.tongue(U).argmax(1)]; g, b = written(U, L, G), written(V, L, D); right = [[p for w in v[1] for p in w.pieces] for v in g]; R = [S.words(t, *c, len(x) / 16000) for t, c, x in zip(right, S.check(V, L, right), D)]
            for (i, x, y, m), v, u, r in zip(W, g, b, R): A.write(x.tobytes()); B.write(y.tobytes()); C.write(m.tobytes()); T.write(json.dumps(dict(seed=i, language=v[0], sure=round(v[2], 3), good=row(v[1]), heard=row(u[1]), right=row(r)), ensure_ascii=False) + "\n")
            [v.flush() for v in (A, B, C, T)]
            if (k - done) // 8 % 12 == 11: print(f"{split}: {k + 8} windows, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"{split}: {count} windows, {(time.time() - t0) / 60:.1f} min, most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB", flush=True)


class Lessons:
    def __init__(self, split):
        d = HOME / split; self.split, self.said = split, [json.loads(l) for l in open(d / "said.jsonl", encoding="utf-8")]; n = len(self.said); self.good, self.bad = (np.memmap(d / f"{k}.raw", np.int16, "r", shape=(n, LONG)) for k in ("good", "bad")); self.much = np.memmap(d / "much.raw", np.float32, "r", shape=(n, LONG // ROW))
        self.sure = [i for i, s in enumerate(self.said) if s["sure"] > -0.45 and len(s["good"]) > 3]  # what is said there is certain enough to be the right text


words = lambda rows: [scribe.Word(w[0], w[1], w[2], w[3], tuple(w[4])) for w in rows]
_lessons = {}


def lessons(split):
    """The windows of a split, opened once in every process: their texts are 20 MB, a second to read"""
    if split not in _lessons: _lessons[split] = Lessons(split)
    return _lessons[split]


def lesson(job):
    """(which window, kind, luck, split) -> ruined, good (floats), how much every row counts, letters, and the right pieces with their language if they are certain"""
    i, kind, luck, split = job; L = lessons(split); s = L.said[i]; good, bad, much = L.good[i], L.bad[i], L.much[i]; rng = np.random.default_rng((103, i, luck + 7))
    if kind in ("fresh", "none"): _, bad, _ = window((s["seed"], split, luck))
    x = bad.astype(np.float32) / 32768; W = words(s[dict(heard="heard", right="right", fresh="good", none="good")[kind]])
    if kind == "none": W = []
    if kind == "fresh": u = rng.normal(0, 0.05, len(W)) + (rng.random(len(W)) < 0.05) * rng.normal(0, 0.4, len(W)); W = [w._replace(start=max(0.0, w.start + v), end=max(0.04, w.end + v)) for w, v in zip(W, u)]
    pieces = [p for w in s["good"] for p in w[4]] if s["sure"] > -0.45 else []; return x, good.astype(np.float32) / 32768, np.array(much), told.letters(W, x, None if kind == "heard" else 1.0), pieces[:200], s["language"]


class Reader:
    """How well the writing half of Whisper small reads the right words in the numbers of an ear: the mean of -log of their probability, a piece at a time"""
    def __init__(self): self.net = whisper.load("decoder", "cpu").half().cuda(); g = json.loads((scribe.LARGE.folder / "generation_config.json").read_text(encoding="utf-8"))["lang_to_id"]; self.tongue = {k.strip("<|>"): v for k, v in g.items()}

    def __call__(self, h, pieces, languages, some=0):
        """some: only so many pieces of each text are asked for, chosen by chance: a table of 51865 columns for every one of them does not fit on the card"""
        I = [i for i, p in enumerate(pieces) if len(p)]
        if not I: return h.new_zeros(0)
        n = max(len(pieces[i]) for i in I); ids = torch.full((len(I), 4 + n), 50257, device=h.device); want = torch.full((len(I), n + 1), -100, device=h.device)
        for r, i in enumerate(I): p = pieces[i]; ids[r, :4] = torch.tensor([50258, self.tongue[languages[i]], 50359, 50363]); ids[r, 4: 4 + len(p)] = torch.tensor(p); want[r, : len(p)] = ids[r, 4: 4 + len(p)]; want[r, len(p)] = 50257
        W = self.net; seen = h[I]
        with torch.autocast("cuda", torch.float16):
            x = W.words(ids) + W.where.weight[: ids.shape[1]]
            for l in W.layers: x = l(x, seen)
            x = W.end(x)[:, 3:]
            if some: dice = torch.rand(want.shape, device=h.device) - (want < 0).float(); k = dice.topk(min(some, n + 1), 1).indices; x = x.gather(1, k[..., None].expand(-1, -1, x.shape[2])); want = want.gather(1, k)
            l = x @ W.words.weight.T
        e = F.cross_entropy(l.float().transpose(1, 2), want, reduction="none"); return e.sum(1) / (want >= 0).sum(1).clamp(min=1)


@torch.no_grad()
def look(net, teacher, far, read, ex, count=48):
    """People that nobody learns from: how far as the twin sees it, the worst tenth of it, and how well the right words are read, for no text, the text that is given in use and the right one"""
    L = Lessons("held"); I = L.sure[:count]; out = {}
    for kind in ("none", "heard", "right"):
        D, R = [], []
        for i, (x, g, m, t, p, l) in zip(I, ex.map(cached, [(i, kind) for i in I])):
            with torch.autocast("cuda", torch.float16): a, b = teacher(torch.from_numpy(g)[None].cuda()), net(torch.from_numpy(x)[None].cuda(), *told.pack([t]))
            on = torch.from_numpy(m).cuda() > 0.5; D.append(far(b, a)[0][0][on]); R.append(float(read(b, [p], [l])[0]))
            if kind == "none": out.setdefault("good", []).append(float(read(a, [p], [l])[0]))
        d = torch.cat(D); out[kind] = float(d.mean()), float(d.sort().values[-len(d) // 10:].mean()), float(np.mean(R))
    return " | ".join(f"{k}: {v[0]:.3f} (worst tenth {v[1]:.2f}), read {v[2]:.3f}" if isinstance(v, tuple) else f"good recordings read {np.mean(v):.3f}" for k, v in out.items()), out


def cached(job):
    """A window as it was prepared, with one kind of text"""
    i, kind = job; L = lessons("held"); s = L.said[i]; x = L.bad[i].astype(np.float32) / 32768; return x, L.good[i].astype(np.float32) / 32768, np.array(L.much[i]), told.letters([] if kind == "none" else words(s[kind]), x, None if kind == "heard" else 1.0), [p for w in s["good"] for p in w[4]][:200], s["language"]


def main():
    p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("count", nargs="?", type=int, default=0); p.add_argument("--minutes", type=float, default=35); p.add_argument("--batch", type=int, default=4); p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--new", type=float, default=5e-4); p.add_argument("--read", type=float, default=0.25); p.add_argument("--workers", type=int, default=4); p.add_argument("--seed", type=int, default=1); p.add_argument("--ear", default=seedvc.EAR); p.add_argument("--start"); p.add_argument("--look", action="store_true"); a = p.parse_args()
    if a.run == "prepare": prepare(a.count or 1200, "train"); prepare(64, "held"); return
    d = tune.RUNS / a.run; d.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.cuda.set_per_process_memory_fraction(0.85); T = whisper.load().half(); read = Reader(); t0 = time.time(); rng = np.random.default_rng((104, a.seed))
    with ProcessPoolExecutor(a.workers) as ex:
        H = Lessons("held"); far = heal_words.Far(whisper.load(), *(torch.from_numpy(np.array(v)) for v in (H.good[:24].astype(np.float32) / 32768, H.much[:24]))); torch.cuda.empty_cache()
        N = told.load(a.start or a.run) if a.look or a.start else told.Told(whisper.ear(tune.RUNS / a.ear, "cpu")).cuda(); print(f"{sum(p.numel() for p in N.parameters()) / 1e6:.1f} million numbers, {sum(p.numel() for p in [*N.text.parameters(), *N.looks.parameters()]) / 1e6:.1f} of them new; before:", look(N, T, far, read, ex)[0], flush=True)
        if a.look: return
        N.train().requires_grad_(True); N.ear.where.requires_grad_(False); old, new = [q for q in N.ear.parameters() if q.requires_grad], [*N.text.parameters(), *N.looks.parameters()]; P = old + new; mean = [q.detach().clone() for q in P]; O = torch.optim.AdamW([dict(params=old, base=a.lr), dict(params=new, base=a.new)], lr=a.lr, betas=(0.9, 0.98), weight_decay=0.0); scale = torch.amp.GradScaler("cuda", init_scale=4096.0)
        L = Lessons("train"); names = list(KINDS); share = np.array(list(KINDS.values())); ahead, n, step, lost, t0, slept = deque(), 0, 0, [], time.time(), 0.0; kept = t0
        def ask():
            nonlocal n; i = int(rng.integers(len(L.said))); kind = names[int(rng.choice(len(names), p=share))]; kind = kind if i in sure or kind == "heard" else "none"; ahead.append(ex.submit(lesson, (i, kind, 1 + n, "train"))); n += 1
        sure = set(L.sure); print(f"{len(L.said)} windows, the words of {len(sure)} are certain", flush=True)
        while (u := (time.time() - t0) / 60 / a.minutes) < 1:
            while len(ahead) < 6 * a.batch: ask()
            t = time.time(); x, g, m, k, pieces, languages = zip(*[ahead.popleft().result() for _ in range(a.batch)]); slept += time.time() - t; x, g, m = (torch.from_numpy(np.stack(v)).cuda(non_blocking=True) for v in (x, g, m))
            for q in O.param_groups: q["lr"] = q["base"] * (min(1.0, (step + 1) / 150) if u < 0.1 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (u - 0.1) / 0.9)))
            with torch.no_grad(), torch.autocast("cuda", torch.float16): good = T(g)
            with torch.autocast("cuda", torch.float16): h = N(x, *told.pack(k, short=True))
            e = far(h, good); w = m / m.sum(); near = sum((w * (v + 0.01).sqrt()).sum() for v in e) / len(e) + 0.5 * sum((w * v).sum() for v in e) / len(e); r = read(h, pieces, languages, 48); loss = near + a.read * (r.mean() if len(r) else 0.0)
            scale.scale(loss).backward(); scale.unscale_(O); size = float(torch.nn.utils.clip_grad_norm_(P, 1.0)); scale.step(O); scale.update(); O.zero_grad(set_to_none=True); step += 1; lost.append((float(e[0][m > 0.5].mean()), float(r.mean()) if len(r) else np.nan))
            with torch.no_grad(): torch._foreach_lerp_(mean, P, max(0.003, 1 / (step + 1)))
            if time.time() - kept > 600: kept = time.time(); torch.save({k: v.half().cpu() for k, v in N.state_dict().items()}, d / "so_far.new"); (d / "so_far.new").replace(d / "so_far.pt")  # the power may go
            if step % 50 == 0: q = np.nanmean(lost[-50:], 0); print(f"step {step} {(time.time() - t0) / 60:.1f} min  how far {q[0]:.4f}  read {q[1]:.3f}  gradient {size:.2f}  waited for lessons {100 * slept / (time.time() - t0):.0f} %", flush=True)
        for f in ahead: f.cancel()
        # The mean of the way against its end; and how far the ear itself may move from the healed one that it was (Wortsman et al. 2022): what the letters say is worth all of it, what the ear has learnt by
        # heart is not. People that nobody has learnt from decide, by how far the numbers are from the good ones with the text that is given in use and with the right one.
        N.eval().requires_grad_(False); last = [q.detach().clone() for q in P]; first = {k: v.float().cuda() for k, v in whisper.ear(tune.RUNS / a.ear, "cpu").state_dict().items()}; best = None
        for name, way in (("the end", last), ("the mean of the way", mean)):
            for q, v in zip(P, way): q.data.copy_(v)
            own = {k: v.clone() for k, v in N.ear.state_dict().items()}
            for share in (1.0, 0.75, 0.5, 0.25):
                N.ear.load_state_dict({k: first[k] + share * (own[k].float() - first[k]) for k in own}); text, E = look(N, T, far, read, ex); mark = E["heard"][0] + E["right"][0]; print(f"{name}, the ear {share:.2f} of the way: {text}", flush=True)
                if best is None or mark < best[0]: best = mark, f"{name}, the ear {share:.2f} of the way", {k: v.half().cpu() for k, v in N.state_dict().items()}
    tune.terms(a.run, shelves=tune.SHARE); torch.save(best[2], d / "told.pt"); print(f"kept: {best[1]} | {step} steps, {(time.time() - t0) / 60:.1f} minutes, most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")


if __name__ == "__main__": main()
