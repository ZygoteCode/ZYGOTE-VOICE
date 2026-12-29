"""Episodes: some seconds of a voice to learn from, and a sentence to say with it. Half of the sentences come from somebody else who
really said the same words, so that the true answer is known."""
import hashlib, inspect, queue, re, threading
import numpy as np
import torch
from scipy.signal import lfilter

from . import data
from .net import BANDS, CONTENT, FLOORS, PERF
from .rep import CENTRES

LOW, HIGH = (CENTRES > 300) & (CENTRES < 1200), (CENTRES > 2500) & (CENTRES < 6000)
MID = (CENTRES > 500) & (CENTRES < 4000)
SMOOTH = 1 - np.exp(-512 / 44100 / 0.08)  # 80 ms


def full(a):
    """Half to full precision; numpy does it number by number."""
    return torch.from_numpy(np.array(a)).float().numpy()


def held_mean(x, voiced):
    """Causal smoothing over the voiced frames; in between the last value stays."""
    out = np.zeros(len(x), np.float32)
    at = np.flatnonzero(voiced)
    if len(at) == 0:
        return out
    v = x[at].astype(np.float64)
    s = lfilter([SMOOTH], [1, SMOOTH - 1], v, zi=[(1 - SMOOTH) * v[0]])[0]
    last = np.maximum.accumulate(np.where(voiced, np.arange(len(x)), -1))
    seen = last >= 0
    out[seen] = s[np.searchsorted(at, last[seen])]
    return out


def style(perf, env):
    """Clearness (harmonics over noise) and tilt of the voiced frames in dB, before any speaker is taken out."""
    f0 = np.maximum(perf[:, 0], 1.0)
    h, n = env[:, :BANDS].astype(np.float32), env[:, BANDS: 2 * BANDS].astype(np.float32)
    return (h[:, MID] - n[:, MID]).mean(1) - 10 * np.log10(f0), h[:, LOW].mean(1) - h[:, HIGH].mean(1)


class Speaker:
    """What is normal for a voice: the performance is what departs from it."""
    def __init__(self, perf, clear, tilt):
        loud = perf[:, 4]
        self.top = float(np.quantile(loud, 0.95))
        v = (perf[:, 0] > 0) & (loud > self.top - 35)
        if v.sum() < 20:
            v = perf[:, 0] > 0
        if v.sum() < 20:
            raise ValueError("no voice")
        lf = np.log2(perf[v, 0])
        self.mu, a, b = float(np.median(lf)), *np.quantile(lf, (0.16, 0.84))
        self.sd = float(max(0.08, 0.5 * (b - a)))
        self.clear, self.tilt = (float(np.mean(clear[v])), float(max(1.0, np.std(clear[v])))), (float(np.mean(tilt[v])), float(max(1.0, np.std(tilt[v]))))

    @classmethod
    def of(cls, top, mu, sd, clear, clear_spread, tilt, tilt_spread):
        s = cls.__new__(cls)
        s.top, s.mu, s.sd, s.clear, s.tilt = float(top), float(mu), float(sd), (float(clear), float(clear_spread)), (float(tilt), float(tilt_spread))
        return s


def performance(perf, clear, tilt, sp, out_lf=None):
    """(T, 8): what the network hears of the performance. out_lf: log2 of the pitch that will sound (default: the recording's)."""
    v = (perf[:, 0] > 0).astype(np.float32)
    lf = np.log2(np.maximum(perf[:, 0], 1.0))
    p = np.zeros((len(perf), PERF), np.float32)
    p[:, 0] = v
    p[:, 1] = v * np.clip((lf - sp.mu) / sp.sd, -3.5, 3.5)
    p[:, 2] = v * ((lf if out_lf is None else out_lf) - np.log2(200.0))
    p[:, 3] = np.clip((perf[:, 4] - sp.top) / 12, -6, 1.5)
    p[:, 4] = v * np.clip(perf[:, 1] / 3, -2, 2)
    p[:, 5] = np.clip((held_mean(clear, v > 0) - sp.clear[0]) / sp.clear[1], -3, 3) * 0.5
    p[:, 6] = np.clip((held_mean(tilt, v > 0) - sp.tilt[0]) / sp.tilt[1], -3, 3) * 0.5
    p[:, 7] = perf[:, 3]
    return p


class Corpus:
    """All pools of one split in memory-mapped arrays, with everything per speaker worked out once.
    ear: name of a trained Listener whose hearing was written to the caches (train_listener.fill); without it the teacher's is used.
    level: the teacher's content without what a speaker adds to every sound: the mean and the spread of a voice are those of all voices
    of the same corpus and language, who read the same kind of text (docs/training/strategy.md)."""
    def __init__(self, pools, split="train", folder=None, ear=None, level=True):
        self.moves = {}
        self.items, self.speakers, self.pools, self.ear = [], {}, [data.Pool(p, folder) for p in pools], ear
        for k, P in enumerate(self.pools):
            for i, r in enumerate(P.items):
                if data.split_of(r["corpus"], r["speaker"]) == split and r["n"] >= 90:
                    name = r["corpus"] + "/" + r["speaker"]
                    self.speakers.setdefault(name, []).append(len(self.items))
                    self.items.append(dict(pool=k, index=i, speaker=name, corpus=r["corpus"], n=r["n"], path=r["path"], kind=r["kind"], lang=r["lang"]))
        self.normal, self.shape = {}, {}
        self.work_out(split)
        self.names = sorted(self.speakers)
        if level:
            self.level()
        self.by_corpus = {}
        for n in self.names:
            self.by_corpus.setdefault(n.split("/")[0], []).append(n)

    def work_out(self, split):
        """What is normal for every voice, and the performance of every recording. It takes a minute or four for the training split, so it is kept
        beside the caches for as long as neither the recordings nor the code that made it have changed."""
        key = hashlib.sha256("".join(map(inspect.getsource, (held_mean, style, Speaker, performance, bandwidth, Corpus.work_out))).encode())
        key.update("|".join(f"{it['path']}:{it['n']}" for it in self.items).encode())
        for P in self.pools:
            for f in ("perf", "env", "content", f"ear_{self.ear}"):
                if (P.dir / f"{f}.npy").exists():
                    s = (P.dir / f"{f}.npy").stat(); key.update(f"{P.dir}{f}{s.st_size}{s.st_mtime_ns}".encode())
        slot = data.CACHE / "made" / f"{split}_{self.ear}_{hashlib.sha256(' '.join(str(P.dir) for P in self.pools).encode()).hexdigest()[:8]}"
        at = np.concatenate([[0], np.cumsum([it["n"] for it in self.items])]).astype(np.int64)
        if (slot / "key.txt").exists() and (slot / "key.txt").read_text() == key.hexdigest():
            p8, loud, z = np.load(slot / "p8.npy"), np.load(slot / "loud.npy"), np.load(slot / "voices.npz")
        else:
            slot.mkdir(parents=True, exist_ok=True)
            (slot / "key.txt").unlink(missing_ok=True)
            p8, loud, seen = np.zeros((at[-1], PERF), np.float16), np.zeros(at[-1], np.float32), np.ones((len(self.items), 2 * BANDS), np.float32)
            names, figures, shapes = [], [], {False: [], True: []}
            for name, ids in self.speakers.items():
                pick = lambda what: [self.pools[self.items[i]["pool"]].slice(what, self.items[i]["index"]) for i in ids]
                perf = pick("perf")
                st = [style(p, e) for p, e in zip(perf, pick("env"))]
                try:
                    sp = Speaker(np.concatenate(perf), np.concatenate([s[0] for s in st]), np.concatenate([s[1] for s in st]))
                except ValueError:
                    continue
                names.append(name); figures.append((sp.top, sp.mu, sp.sd, *sp.clear, *sp.tilt))
                for by_ear in (False, True) if self.ear else (False,):
                    c = np.concatenate([a[::3] for a in pick(f"ear_{self.ear}" if by_ear else "content")]).astype(np.float32) / (16 if by_ear else 1)
                    shapes[by_ear].append((c.mean(0), c.std(0) + 0.05))
                for i, p, s in zip(ids, perf, st):
                    p8[at[i]: at[i + 1]], loud[at[i]: at[i + 1]], seen[i] = performance(p, s[0], s[1], sp), p[:, 4], bandwidth(self.pools[self.items[i]["pool"]], self.items[i]["index"])
            z = dict(names=np.array(names), figures=np.array(figures), seen=seen, by_teacher=np.array(shapes[False], np.float32), by_ear=np.array(shapes[True], np.float32))
            np.save(slot / "p8.npy", p8); np.save(slot / "loud.npy", loud); np.savez(slot / "voices.npz", **z)
            (slot / "key.txt").write_text(key.hexdigest())
        seen, by = z["seen"], (z["by_teacher"], z["by_ear"])
        for k, (name, v) in enumerate(zip(z["names"].tolist(), z["figures"])):
            self.normal[name] = Speaker.of(*v)
            for by_ear in (False, True) if self.ear else (False,):
                self.shape[name, by_ear] = tuple(by[by_ear][k])
        self.speakers = {n: i for n, i in self.speakers.items() if n in self.normal}
        for i, it in enumerate(self.items):
            it["p8"], it["loud"], it["seen"] = p8[at[i]: at[i + 1]], loud[at[i]: at[i + 1]], seen[i]

    def level(self):
        group = lambda n: (n.split("/")[0], self.items[self.speakers[n][0]]["lang"])
        members = {}
        for n in self.names:
            members.setdefault(group(n), []).append(n)
        for g, names in members.items():
            if len(names) < 4:  # nobody to compare with: the corpus as a whole
                names = [n for n in self.names if n.split("/")[0] == g[0]]
            if len(names) < 4:
                continue
            m = np.mean([self.shape[n, False][0] for n in names], 0)
            s = np.sqrt(np.mean([self.shape[n, False][1] ** 2 for n in names], 0))
            for n in members[g]:
                m0, s0 = self.shape[n, False]
                k = np.clip(s / s0, 0.75, 1.33)
                self.moves[n] = (k, m - m0 * k)
        for n, (k, d) in self.moves.items():
            m0, s0 = self.shape[n, False]
            self.shape[n, False] = (m0 * k + d, s0 * k)

    def content(self, i, a, n, by_ear=None, other=False):
        """by_ear: what the Listener heard (default if there is one) or what the teacher did. other: what the Listener heard when the same
        words came from another body, on another microphone."""
        it = self.items[i]
        P = self.pools[it["pool"]]
        r = P.items[it["index"]]
        if self.ear and by_ear is not False:
            return P.read(f"ear_{self.ear}" + ("_other" if other else ""), r["at"] + a, n).astype(np.float32) / 16
        pos = np.clip(((np.arange(a, a + n) + 0.5) * data.HOP / data.FS - 0.0125) / 0.02, 0, r["n50"] - 1.001)
        k = pos.astype(int)
        c = full(P.read("content", r["at50"] + int(k[0]), int(min(k[-1] + 2, r["n50"]) - k[0])))
        if it["speaker"] in self.moves:
            scale, shift = self.moves[it["speaker"]]
            c = c * scale + shift
        f = (pos - k)[:, None].astype(np.float32)
        k -= k[0]
        return c[k] * (1 - f) + c[np.minimum(k + 1, len(c) - 1)] * f

    def raw(self, i, a, n, by_ear=None, other=False):
        """The same as cut(), as the numbers lie on the disk: content in sixteenths (one byte), envelopes in half precision before the
        loudness is taken out. Turning them into decibels is work for the card (Sampler.finish)."""
        it = self.items[i]
        P = self.pools[it["pool"]]
        at = P.items[it["index"]]["at"] + a
        if self.ear and by_ear is not False:
            c = P.read(f"ear_{self.ear}" + ("_other" if other else ""), at, n)
        else:
            c = np.clip(np.rint(self.content(i, a, n, False) * 16), -127, 127).astype(np.int8)
        return c, full(it["p8"][a: a + n]), P.read("env", at, n)[:, : 2 * BANDS], it["loud"][a: a + n]

    def cut(self, i, a, n, by_ear=None, other=False):
        """n frames from frame a of a recording: content, performance, envelopes relative to the loudness, loudness."""
        it = self.items[i]
        P = self.pools[it["pool"]]
        r = P.items[it["index"]]
        env = full(P.read("env", r["at"] + a, n)[:, : 2 * BANDS])
        l = it["loud"][a: a + n]
        return self.content(i, a, n, by_ear, other), full(it["p8"][a: a + n]), np.maximum(env - l[:, None], FLOORS), l


def bandwidth(P, i):
    """1 for every band that the recording really has. A codec or a converter leaves a cliff, and digital silence beyond it; the steep
    slopes of a sung vowel are neither."""
    e = np.asarray(P.slice("env", i)[:, 2 * BANDS: 3 * BANDS], np.float32)
    top, low = np.quantile(e, 0.98, axis=0), np.quantile(e, 0.10, axis=0)
    seen = np.ones(BANDS, np.float32)
    for b in range(BANDS - 1, 30, -1):
        if low[b] < -145 and (top[b] < top[max(0, b - 3)] - 22 or top[b] < -128 or (b < BANDS - 1 and not seen[b + 1] and top[b] < top[b - 2] - 8)):
            seen[b:] = 0
    return np.concatenate([seen, seen])


class Sampler:
    """Batches of episodes, made by threads while the card computes: `voices` voices with one reference each, and `each` sentences for
    every one of them. The reference is the dear part; it is computed once and has to serve several sentences. All references of a
    batch have the same length, drawn from LENGTHS: nothing is computed on padding."""
    # How often a voice of a corpus is asked for: speech and singing weigh the same, though 33 singers stand against 650 readers.
    WEIGHT = dict(vctk=0.18, librivox=0.24, aishell3=0.05, tsp=0.03, vocalset=0.16, gtsinger=0.34)
    LENGTHS = (104, 172, 300, 516, 860, 1200)

    def __init__(self, corpus, pairs=None, voices=16, each=3, query=344, seed=0, swap=0.6, parallel=0.7, narrow=0.2, ears=0.85, threads=2, spoken=0.3, natural=True):
        """spoken: how often a singer has to be known from what he says alone. natural: real pairs in the time of the target, whose sounds then
        are what they were; the words of the source are stretched instead (otherwise the other way round)."""
        self.c, self.pairs, self.R, self.K, self.Q, self.spoken, self.natural = corpus, pairs, voices, each, query, spoken, natural
        self.says = {}  # what those have said who also sing, from a minute on
        for name, ids in corpus.speakers.items():
            said = [i for i in ids if corpus.items[i]["kind"] == "speech"]
            if len(said) < len(ids) and sum(corpus.items[i]["n"] for i in said) > 5000:
                self.says[name] = said
        self.swap, self.parallel, self.narrow, self.ears = swap, parallel, narrow, ears if corpus.ear else 0.0
        self.kinds = [k for k in corpus.by_corpus]
        w = np.array([self.WEIGHT.get(k, 0.1) for k in self.kinds])
        self.kw = w / w.sum()
        self.of = {}  # pairs by the voice that they lead to
        if pairs is not None:
            for j, b in enumerate(pairs["b"]):
                self.of.setdefault(corpus.items[int(b)]["speaker"], []).append(j)
        self.q = queue.Queue(4)
        self.stop = False
        self.threads = [threading.Thread(target=self.work, args=(np.random.default_rng((seed, t)),), daemon=True) for t in range(threads)]
        for t in self.threads:
            t.start()

    def work(self, rng):
        while not self.stop:
            try:
                b = self.make(rng)
            except Exception as e:  # a broken batch must not leave the trainer waiting for ever
                b = e
            while not self.stop:
                try:
                    self.q.put(b, timeout=0.5)
                    break
                except queue.Full:
                    pass

    def next(self, device="cuda"):
        b = self.q.get(timeout=120)
        if isinstance(b, Exception):
            raise b
        return self.finish({k: {n: v.to(device, non_blocking=True) for n, v in d.items()} for k, d in b.items()})

    @staticmethod
    def finish(b):
        """From the numbers of the disk to those of the network, on the card: with other programs on the processor the training would
        otherwise wait for its batches most of the time."""
        r, q = b["ref"], b["query"]
        for d in (r, q):
            here = d.pop("here")[..., None].float()
            c = d["content"].float()
            d["content"] = here * (c * d.pop("scale")[:, None] + d.pop("shift")[:, None] if "scale" in d else c / 16)
            y = d["y"].float() - d.pop("under")[..., None]
            d["y"] = here * torch.maximum(y, torch.as_tensor(FLOORS, device=y.device))
            for k in d:
                d[k] = d[k].float()
        r["y"] = torch.where(r["seen"][:, None] > 0, r["y"], -45.0)
        return b

    def close(self):
        self.stop = True

    def place(self, rng, i, n):
        """A stretch that is not mostly silence."""
        it = self.c.items[i]
        if it["n"] <= n:
            return 0
        top = self.c.normal[it["speaker"]].top
        for _ in range(6):
            a = int(rng.integers(0, it["n"] - n + 1))
            if np.mean(it["loud"][a: a + n] > top - 35) > 0.4:
                break
        return a

    def make(self, rng):
        c, R, K, Q = self.c, self.R, self.K, self.Q
        S = int(rng.choice(self.LENGTHS))
        z = lambda *s: np.zeros(s, np.float32)
        byte, half = (lambda *s: np.zeros(s, np.int8)), (lambda *s: np.zeros(s, np.float16))
        # here: 1 where there is a frame at all; under: what is taken from the envelopes, the loudness of the voice that they belong to
        r = dict(content=byte(R, S, CONTENT), perf=z(R, S, PERF), y=half(R, S, 2 * BANDS), under=z(R, S), here=z(R, S), loud=z(R, S), top=z(R, 1), mask=z(R, S), seen=np.ones((R, 2 * BANDS), np.float32))
        B = R * K
        q = dict(content=byte(B, Q, CONTENT), scale=np.full((B, CONTENT), 1 / 16, np.float32), shift=z(B, CONTENT), perf=z(B, Q, PERF), y=half(B, Q, 2 * BANDS), under=z(B, Q), here=z(B, Q), loud=z(B, Q), top=z(B, 1),
                 fit=z(B, Q), same=z(B, Q), seen=np.ones((B, 2 * BANDS), np.float32), real=z(B))
        used = set()
        for v in range(R):
            for _ in range(50):  # every voice once: a batch of equal voices would teach the identity vector nothing
                target = c.by_corpus[self.kinds[rng.choice(len(self.kinds), p=self.kw)]]
                target = target[int(rng.integers(len(target)))]
                if target not in used:
                    break
            used.add(target)
            ear, banned = rng.random() < self.ears, []
            for b in range(v * K, v * K + K):
                if target in self.of and rng.random() < self.parallel:
                    banned.append(self.other(rng, q, b, int(rng.choice(self.of[target])), ear))
                else:
                    banned.append(self.own(rng, q, b, target, ear))
            self.reference(rng, r, v, S, target, banned, ear)
        pin = torch.cuda.is_available()
        out = {k: {n: torch.from_numpy(x) for n, x in d.items()} for k, d in (("ref", r), ("query", q))}
        return {k: {n: x.pin_memory() if pin else x for n, x in d.items()} for k, d in out.items()}

    def other(self, rng, q, b, j, ear):
        """Somebody else's sentence, and what the voice really made of the same words."""
        c, P, Q = self.c, self.pairs, self.Q
        ia, ib = int(P["a"][j]), int(P["b"][j])
        path = P["path"][P["at"][j]: P["at"][j + 1]]
        if self.natural:
            back = turned(path, c.items[ib]["n"])  # frame of a for every frame of b
            n = min(Q, len(back))
            s = int(rng.integers(0, len(back) - n + 1))
            m = back[s: s + n]
            lo, hi = int(m.min()), int(m.max()) + 1
            ca, pa, _, la = c.raw(ia, lo, hi - lo, ear)
            _, pb, yb, lb = c.raw(ib, s, n, True if c.ear else ear)
            m = m - lo
            pa = pa[m]
            sa, sb = c.normal[c.items[ia]["speaker"]], c.normal[c.items[ib]["speaker"]]
            pa[:, 2] = np.where(pa[:, 0] * pb[:, 0] > 0, pb[:, 2], pa[:, 2] + pa[:, 0] * (sb.mu - sa.mu))
            q["content"][b, :n], q["perf"][b, :n], q["y"][b, :n], q["under"][b, :n], q["loud"][b, :n], q["here"][b, :n] = ca[m], pa, yb, lb, lb, 1
            q["top"][b] = sb.top
            stuck = np.convolve(np.diff(m, prepend=m[0] - 1) == 0, np.ones(9), "same") > 6
            q["fit"][b, :n], q["same"][b, :n] = np.where(stuck, 0.25, 1.0), pa[:, 0] == pb[:, 0]
            q["real"][b], q["seen"][b] = 1, c.items[ib]["seen"]
            return ib, 0, c.items[ib]["n"]
        n = min(Q, len(path))
        a = int(rng.integers(0, len(path) - n + 1))
        m = path[a: a + n].astype(int)  # frame of b for every frame of a
        ca, pa, _, la = c.raw(ia, a, n, ear)
        lo, hi = m.min(), m.max() + 1
        _, pb, yb, lb = c.raw(ib, lo, hi - lo, True if c.ear else ear)
        m = m - lo
        pa = pa.copy()
        sa, sb = c.normal[c.items[ia]["speaker"]], c.normal[c.items[ib]["speaker"]]
        both = pa[:, 0] * pb[m, 0]
        pa[:, 2] = np.where(both > 0, pb[m, 2], pa[:, 2] + pa[:, 0] * (sb.mu - sa.mu))
        q["content"][b, :n], q["perf"][b, :n], q["y"][b, :n], q["under"][b, :n], q["loud"][b, :n], q["here"][b, :n] = ca, pa, yb[m], lb[m], la, 1
        q["top"][b] = sa.top
        stuck = np.convolve(np.diff(m, prepend=m[0] - 1) == 0, np.ones(9), "same") > 6
        q["fit"][b, :n] = np.where(stuck, 0.25, 1.0) * (lb[m] > sb.top - 42)
        q["same"][b, :n] = (pa[:, 0] == pb[m, 0])
        q["real"][b], q["seen"][b] = 1, c.items[ib]["seen"]
        return ib, 0, c.items[ib]["n"]

    def own(self, rng, q, b, target, ear):
        """A sentence of the voice itself; often its content is moved to where somebody else's lies, as far as mean and spread can tell."""
        c = self.c
        i = int(rng.choice(c.speakers[target]))
        n = min(self.Q, c.items[i]["n"] // 2 if len(c.speakers[target]) == 1 else c.items[i]["n"])
        a = self.place(rng, i, n)
        # Mostly heard from another body: a Listener that lets something of the voice through would otherwise teach the core to copy.
        cq, pq, yq, lq = c.raw(i, a, n, ear, other=ear and rng.random() < 0.85)
        if rng.random() < self.swap:
            other = c.names[int(rng.integers(len(c.names)))]
            (m0, s0), (m1, s1) = c.shape[target, ear], c.shape[other, ear]
            t = rng.uniform(0.5, 1.2)
            q["scale"][b], q["shift"][b] = (1 + t * (s1 / s0 - 1)) / 16, t * (m1 - m0 * s1 / s0)
        q["content"][b, :n], q["perf"][b, :n], q["y"][b, :n], q["under"][b, :n], q["loud"][b, :n], q["here"][b, :n] = cq, pq, yq, lq, lq, 1
        q["top"][b], q["fit"][b, :n], q["same"][b, :n], q["seen"][b] = c.normal[target].top, 1, 1, c.items[i]["seen"]
        return i, a - 170, a + n + 170

    def reference(self, rng, r, v, S, target, banned, ear):
        """Pieces of other recordings of the voice."""
        c = self.c
        at, tries = 0, 0
        takes = self.says[target] if target in self.says and rng.random() < self.spoken else c.speakers[target]
        r["top"][v] = c.normal[target].top
        while at < S and tries < 60:
            tries += 1
            i = int(rng.choice(takes))
            n = min(S - at, c.items[i]["n"], int(rng.integers(86, 430)))
            a = self.place(rng, i, n)
            if any(i == j and a < hi and a + n > lo for j, lo, hi in banned):
                continue
            cr, pr, yr, lr = c.raw(i, a, n, ear)
            s = slice(at, at + n)
            r["content"][v, s], r["perf"][v, s], r["y"][v, s], r["under"][v, s], r["loud"][v, s], r["here"][v, s], r["mask"][v, s] = cr, pr, yr, lr, lr, 1, 1
            r["seen"][v] = np.minimum(r["seen"][v], c.items[i]["seen"])
            at += n
        if rng.random() < self.narrow:  # a reference from a telephone or a small microphone
            hi = int(rng.integers(44, BANDS)); lo = int(rng.integers(0, 9)) if rng.random() < 0.5 else 0
            r["seen"][v, hi:BANDS] = r["seen"][v, BANDS + hi:] = 0
            r["seen"][v, :lo] = r["seen"][v, BANDS: BANDS + lo] = 0


def turned(path, n):
    """The way back: for every one of n frames of b the frame of a, from the frame of b for every frame of a. Where several frames of a lie on one
    of b, their middle."""
    u, first, count = np.unique(path.astype(int), return_index=True, return_counts=True)
    return np.rint(np.interp(np.arange(n), u, first + 0.5 * (count - 1))).astype(int)


def warp(a, b):
    """For every frame of a the frame of b that says the same (dynamic time warping on content), and how well it fits."""
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
    c = 1 - a @ b.T
    n, m = c.shape
    d = np.full((n + 1, m + 1), np.inf, np.float32)
    d[0, 0] = 0
    for s in range(2, n + m + 1):
        i = np.arange(max(1, s - m), min(n, s - 1) + 1)
        j = s - i
        d[i, j] = c[i - 1, j - 1] + np.minimum(np.minimum(d[i - 1, j] + 0.05, d[i, j - 1] + 0.05), d[i - 1, j - 1])
    i, j, path = n, m, np.zeros(n, np.uint16)
    total = 0.0
    while i > 0 and j > 0:
        path[i - 1] = j - 1
        total += c[i - 1, j - 1]
        k = int(np.argmin((d[i - 1, j - 1], d[i - 1, j], d[i, j - 1])))
        if k == 0: i, j = i - 1, j - 1
        elif k == 1: i -= 1
        else: j -= 1
    return path, total / n


def sentence_of(it):
    """What is said or sung: recordings with the same key hold the same words."""
    f = re.split(r"[\\/]", it["path"])[-1]
    if it["corpus"] == "vctk":
        k = int(re.search(r"_(\d+)_mic", f).group(1))
        return f"vctk{k}" if k <= 24 else None
    if it["corpus"] == "tsp":
        return "tsp" + f[2:7]
    if it["corpus"] == "vocalset":
        folder = re.split(r"[\\/]", it["path"])
        return "sing" + "/".join(folder[-3:-1]) + re.sub(r"^[fm]\d+_", "/", f)
    if it["corpus"] == "gtsinger":  # the song: which phrases are the same is found by ear (make_pairs)
        folder = re.split(r"[\\/]", it["path"])
        return "song" + it["lang"] + "/" + folder[-2] if it["kind"] == "singing" else None
    return None


def _pair(job):
    ca, cb = job
    return warp(ca, cb)


def signature(corpus):
    """Says for which list of recordings the numbers of the pairs hold."""
    return np.array(hashlib.sha256("|".join(f"{it['path']}:{it['n']}" for it in corpus.items).encode()).hexdigest())


def make_pairs(corpus, count, seed=0, processes=5, file=None, songs=9000, same=0.6):
    """Real pairs: the same words by two voices. a: whose content, b: whose voice. Two singers of one song cut it into phrases of their
    own: up to `songs` pairs of phrases are laid over each other, and those that say the same stand out by far (cost 0.3 to 0.6, all
    others 0.7 to 1)."""
    from concurrent.futures import ProcessPoolExecutor
    rng = np.random.default_rng(seed)
    groups = {}
    for i, it in enumerate(corpus.items):
        k = sentence_of(it)
        if k and it["speaker"] in corpus.speakers and it["n"] <= 1400:
            groups.setdefault(k, []).append(i)
    groups = [g for g in groups.values() if len({corpus.items[i]["speaker"] for i in g}) > 1]
    want = []
    for kind, share in (("vctk", 0.6), ("vocalset", 0.32), ("tsp", 0.08)):
        G = [g for g in groups if corpus.items[g[0]]["corpus"] == kind]
        if not G:
            continue
        size = np.array([len(g) for g in G], float)
        for _ in range(int(count * share)):
            g = G[int(rng.choice(len(G), p=size / size.sum()))]
            a, b = rng.choice(g, 2, replace=False)
            if corpus.items[a]["speaker"] != corpus.items[b]["speaker"]:
                want.append((int(a), int(b)))
    phrases = [(a, b) for g in groups if corpus.items[g[0]]["corpus"] == "gtsinger" for a in g for b in g if corpus.items[a]["speaker"] < corpus.items[b]["speaker"]]
    want += [phrases[k] for k in rng.permutation(len(phrases))[:songs]]
    raw = lambda i: corpus.cut(i, 0, corpus.items[i]["n"], False)[0] - corpus.shape[corpus.items[i]["speaker"], False][0]
    got, todo = [], ((raw(a), raw(b)) for a, b in want)
    with ProcessPoolExecutor(processes) as ex:
        while part := [j for _, j in zip(range(400), todo)]:  # a pair weighs a megabyte: never all of them at once
            got += ex.map(_pair, part, chunksize=8)
    cost = np.array([g[1] for g in got])
    keep = []
    kinds = np.array([corpus.items[a]["corpus"] for a, _ in want])
    for k in np.unique(kinds):  # the worst tenth of every kind is misaligned or misread
        m = np.flatnonzero(kinds == k)
        keep.append(m[cost[m] <= (same if k == "gtsinger" else np.quantile(cost[m], 0.9))])
    # a phrase that was found serves in both directions
    found = [(want[i][::-1]) for i in keep[list(np.unique(kinds)).index("gtsinger")]] if "gtsinger" in kinds else []
    if found:
        back = [_pair(j) for j in ((raw(a), raw(b)) for a, b in found)]
        keep.append(len(want) + np.arange(len(found)))
        want += found; got += back; cost = np.append(cost, [g[1] for g in back])
    keep = np.sort(np.concatenate(keep))
    at = np.concatenate([[0], np.cumsum([len(got[i][0]) for i in keep])])
    P = dict(a=np.array([want[i][0] for i in keep]), b=np.array([want[i][1] for i in keep]), at=at, path=np.concatenate([got[i][0] for i in keep]), cost=cost[keep], sign=signature(corpus))
    if file:
        np.savez(file, **P)
    print(f"{len(keep)} pairs, {2 * len(found)} of them from songs; mean distance on the path {P['cost'].mean():.3f}")
    return P
