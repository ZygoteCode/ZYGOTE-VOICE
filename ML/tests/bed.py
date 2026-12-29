"""Test bed for ideas about the core, without training: couples of readers whom nobody has learnt from, who say the same two sentences. Every
trial gives envelopes; all are made audible by the same means (no waveform of anybody left, BigVGAN) and judged in one go, in about a minute.
Known ends of the scale: the source at the target's pitch (the least) and the target's own sounds in the source's time (the most that can be)."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from zvista import batches, data, ears, hear, judge, synth, vocoder
from zvista.measure import to16k
from zvista.net import BANDS
from .e6_after import load
from .e17_ceiling import couples


class Bed:
    def __init__(self, core, ear, count=24, seconds=30, sounder="direct", kind="speech"):
        """sounder: "direct" (pulses and noise through the envelopes, as the plug-in does), "pupu" or "bigvgan" behind it.
        kind: readers of VCTK, or "singing": two singers of VocalSet and two of GTSinger, who sing the same."""
        self.t0 = time.time()
        # Together with another program the card would run out of memory, and Windows then swaps it: a hundred times slower.
        torch.cuda.set_per_process_memory_fraction(0.5)
        self.m = load(core)
        self.net, self.mel = (vocoder.load(sounder), vocoder.Mel().cuda()) if sounder != "direct" else (None, None)
        self.E, self.kind = ears.Ears(), kind
        self.E.background(hear.common("speech"))
        f = hear.OUT / f"bed3_{ear}_{count}_{seconds:g}{'' if kind == 'speech' else '_' + kind}.pt"
        if not f.exists():
            self.make(ear, count, seconds)
            torch.save(dict(jobs=[{k: ({n: v.cpu() for n, v in d.items()} if isinstance(d, dict) else d.cpu() if torch.is_tensor(d) else d) for k, d in j.items()} for j in self.jobs], judges=self.judges), f)
        z = torch.load(f, weights_only=False, map_location="cuda")  # my own file
        self.jobs, self.judges = z["jobs"], z["judges"]
        print(f"bed of {len(self.judges)} couples ready in {time.time() - self.t0:.0f} s", flush=True)

    def make(self, ear, count, seconds):
        self.c = batches.Corpus(("vctk_same", "vctk") if self.kind == "speech" else ("vocalset", "gtsinger"), "valid", ear=ear)
        self.exam = judge.Exam(self.c, None)
        self.J = couples(self.c, count) if self.kind == "speech" else self.songs(count)
        self.seconds = seconds
        with ThreadPoolExecutor(3) as ex:
            paths = iter(list(ex.map(self.lay, [s for _, _, S in self.J for s in S])))
        self.jobs = []
        for a, b, S in self.J:
            sa, sb = self.c.normal[a], self.c.normal[b]
            r = self.exam.reference(b, seconds)
            own = self.reference_of(a, [i for i, _ in S], seconds)
            for ia, ib in S:
                path = next(paths)
                qa, qb = (judge.tensors(self.c.cut(i, 0, self.c.items[i]["n"]), s, self.c.items[ib]["seen"], "cuda") for i, s in ((ia, sa), (ib, sb)))
                p = qa["perf"].clone(); p[..., 2] += p[..., 0] * (sb.mu - sa.mu)
                # q: the sentence of A as it will be asked for (B's pitch); src: the sentence as A said it; own: other sentences of A
                self.jobs.append(dict(a=a, b=b, r=r, own=own, q=dict(qa, perf=p), src=qa, tgt=qb, path=torch.from_numpy(path).cuda(), f0=judge.pitch_of(p), first=ia == S[0][0]))
        low = lambda ids: np.concatenate([data.load_clean(self.c.items[i]["path"])[1] for i in ids]).astype(np.float32)
        self.judges = []
        for a, b, S in self.J:
            if self.kind == "singing":
                self.E.background(hear.common("singing" if b.startswith("vocalset") else "songs"))
            x = low([i for i, _ in S])
            self.judges.append((self.E.heard(low([i for i, _, _ in self.exam.ref[b]][:8])[: 30 * 16000]), self.E.heard(x), x, low([i for i, _, _ in self.exam.ref[a]][:2]), self.E.common))

    def songs(self, count, seed=5):
        """(A, B, two pairs of recordings of the same words): exercises have names, phrases of a song are found by ear."""
        rng, out = np.random.default_rng(seed), []
        said = {}
        for i, it in enumerate(self.c.items):
            if it["kind"] == "singing" and 200 < it["n"] < 1300:
                k = batches.sentence_of(it)
                if k:
                    said.setdefault((it["corpus"], k), {}).setdefault(it["speaker"], []).append(i)
        for corpus in ("vocalset", "gtsinger"):
            names = sorted(n for n in self.c.names if n.startswith(corpus))
            for a in names:
                for b in names:
                    if a == b:
                        continue
                    pairs = [(i, j) for (k, _), who in said.items() if k == corpus and a in who and b in who for i in who[a] for j in who[b]]
                    pairs = [pairs[k] for k in rng.permutation(len(pairs))[: 60 if corpus == "gtsinger" else count // 2]]
                    if corpus == "gtsinger":  # not every phrase of a song is the same phrase
                        with ThreadPoolExecutor(3) as ex:
                            cost = list(ex.map(self.cost, pairs))
                        pairs = [pairs[k] for k in np.argsort(cost)[: count // 2]]
                    out += [(a, b, pairs[k: k + 2]) for k in range(0, len(pairs) - 1, 2)]
        return out

    def cost(self, job):
        ca, cb = (self.c.cut(i, 0, self.c.items[i]["n"], False)[0] - self.c.shape[self.c.items[i]["speaker"], False][0] for i in job)
        return batches.warp(ca, cb)[1]

    def lay(self, job):
        ca, cb = (self.c.cut(i, 0, self.c.items[i]["n"], False)[0] - self.c.shape[self.c.items[i]["speaker"], False][0] for i in job)
        return batches.warp(ca, cb)[0].astype(int)

    def reference_of(self, name, without, seconds):
        """Other sentences of the source himself: what the plug-in learns of the performer."""
        cuts, want = [], int(seconds * 86.13)
        for i, a, n in self.exam.ref[name] + [(i, 0, self.c.items[i]["n"]) for i in self.c.speakers[name]]:
            if want <= 0:
                break
            if i in without:
                continue
            n = min(n, want); want -= n
            cuts.append(self.c.cut(i, a, n))
        return judge.tensors([np.concatenate([c[k] for c in cuts]) for k in range(4)], self.c.normal[name], self.c.items[self.c.speakers[name][0]]["seen"], "cuda")

    def voice(self, r):
        """Vector and operator of a reference."""
        with torch.autocast("cuda", torch.float16):
            g = self.m.identity(r["y"], r["perf"], r["content"], torch.ones_like(r["wn"]))
            phi = self.m.phi(r["content"], r["perf"], g)
        return g, phi, self.m.adapt(phi, r["y"], r["wh"], r["wn"], r["seen"])

    def answer(self, q, g, op, content=None):
        with torch.autocast("cuda", torch.float16):
            phi = self.m.phi(q["content"] if content is None else content, q["perf"], g)
        return phi, self.m.answer(phi, op)

    @torch.inference_mode()
    def sound(self, todo):
        """[(envelopes (T, 160) relative, loudness, f0)] -> sounds at 16 kHz, vocoded together."""
        t = time.time()
        x = synth.render_many([(y[:, :BANDS] + l[:, None], y[:, BANDS:] + l[:, None], f) for y, l, f in todo])
        self.spent = [time.time() - t]; t = time.time()
        if self.net is None:
            with ThreadPoolExecutor(4) as ex:
                out = list(ex.map(lambda v: to16k(v, data.FS).astype(np.float32), x))
            self.spent.append(time.time() - t)
            return out
        order = np.argsort([len(v) for v in x])
        out = [None] * len(x)
        for k in range(0, len(x), 8):
            ids = order[k: k + 8]
            n = max(len(x[i]) for i in ids)
            b = torch.from_numpy(np.stack([np.pad(x[i], (0, n - len(x[i]))) for i in ids]).astype(np.float32)).cuda()
            with torch.autocast("cuda", torch.float16):
                w = self.net(self.mel(b)).float().cpu().numpy()
            for i, v in zip(ids, w):
                out[i] = v[: len(x[i])]
        with ThreadPoolExecutor(4) as ex:
            out = list(ex.map(lambda v: to16k(v, data.FS).astype(np.float32), out))
        self.spent.append(time.time() - t)
        return out

    @torch.inference_mode()
    def run(self, trial, ends=True, quick=False):
        """trial(job) -> {name: envelopes (1, T, 160)}; they are brought to the loudness of the sentence here. quick: ECAPA alone."""
        t0 = time.time()
        todo, names, D = [], [], {}
        for j in self.jobs:
            T = dict(trial(j))
            if ends:
                T = {"A himself at B's pitch": j["src"]["y"], "B's sounds in A's time": j["tgt"]["y"][:, j["path"]], **T}
            truth = judge.level(j["tgt"]["y"][:, j["path"]], j["f0"])
            w = j["src"]["wh"] * j["tgt"]["wh"][:, j["path"]]
            wn = j["src"]["wn"] * j["tgt"]["wn"][:, j["path"]]
            for k, y in T.items():
                y = judge.level(y.float(), j["f0"])
                # distance from what the target really did, and how much the envelopes move from frame to frame against him
                e = judge.Exam.error(y, truth, w, wn, j["tgt"]["r"][:, j["path"]], j["src"]["seen"])
                v = (w[0, 1:] > 0.5) & (w[0, :-1] > 0.5)
                move = lambda z: (z[0, 1:, :72] - z[0, :-1, :72])[v].square().mean().sqrt()
                own = j["tgt"]["y"]; vo = (j["tgt"]["wh"][0, 1:] > 0.5) & (j["tgt"]["wh"][0, :-1] > 0.5)
                D.setdefault(k, []).append((*e, float(move(y) / (own[0, 1:, :72] - own[0, :-1, :72])[vo].square().mean().sqrt())))
                y = y[0].cpu().numpy()
                todo.append((np.maximum(y, -110), j["src"]["loud"][0].cpu().numpy(), j["f0"][0].cpu().numpy())); names.append(k)
        kinds = list(dict.fromkeys(names))
        torch.cuda.empty_cache()
        t1 = time.time()
        x = self.sound(todo)
        t2 = time.time()
        n = len(kinds)
        R = {}
        for c, (rb, xa, src, other, *background) in enumerate(self.judges):
            if background:
                self.E.common = background[0]
            base = 1.0 if quick else self.E.words(src, other[: len(src)] if len(other) >= len(src) else np.resize(other, len(src)))
            for i, k in enumerate(kinds):
                y = np.concatenate([x[(2 * c + s) * n + i] for s in (0, 1)])
                if quick:
                    v = self.E.stranger.heard(y)
                    R.setdefault(k, []).append([0, 0, float(v @ rb[2]), 0, 0, float(v @ xa[2]), 0])
                    continue
                h = self.E.heard(y)
                R.setdefault(k, []).append([*self.E.alike(h, rb), *self.E.alike(h, xa), self.E.words(src, y) / base])
        for k, v in R.items():
            m, e = np.mean(v, 0), np.std(np.array(v) - np.array(R[kinds[min(2, n - 1)]]), 0) / len(v) ** 0.5
            print(f"{k:44s} like B {m[0]:.2f} / {m[1]:.2f} / {m[2]:.3f}  like A {m[3]:.2f} / {m[4]:.2f} / {m[5]:.3f}  words {m[6]:.2f}  (+- {e[0]:.2f} / {e[1]:.2f} / {e[2]:.3f})  {judge.Exam.mean([d[:4] for d in D[k]], 0):.2f} / {judge.Exam.mean([d[:4] for d in D[k]], 1):.2f} dB off, movement {np.mean([d[4] for d in D[k]]):.2f}", flush=True)
        print(f"{len(todo)} sentences: trials {t1 - t0:.0f} s, synthesis {self.spent[0]:.0f} s, vocoder and 16 kHz {self.spent[1]:.0f} s, judges {time.time() - t2:.0f} s", flush=True)
        return R
