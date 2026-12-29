"""The figures by which networks are chosen. Voices that no network has learnt from; the same sentences and references for everybody."""
import numpy as np
import torch

from .batches import sentence_of
from .losses import level, pitch_of
from .net import BANDS, FLOORS, weights


def tensors(cut, sp, seen, device):
    c, p, y, l = cut
    d = dict(content=c, perf=p, y=y, loud=l)
    d = {k: torch.from_numpy(np.ascontiguousarray(v)).float().to(device)[None] for k, v in d.items()}
    d["top"] = torch.tensor([[sp.top]], device=device)
    d["seen"] = torch.from_numpy(seen)[None].to(device)
    d["wh"], d["wn"], d["r"] = weights(d["loud"], d["top"], d["perf"][..., 0], d["y"])
    return d


class Exam:
    def __init__(self, corpus, pairs, seconds=(3, 10, 30, 90), sentences=10, conversions=150, seed=11, device="cuda"):
        """Every speaker of the split: some recordings to learn from, others to be told. For conversions the sentence that is asked for
        is never part of the reference."""
        self.c, self.device, self.seconds = corpus, device, seconds
        rng = np.random.default_rng(seed)
        self.ref, self.own, self.conv, self.kept = {}, [], [], {}
        for name in corpus.names:
            ids = list(corpus.speakers[name])
            if len(ids) > 3:
                ids = [int(i) for i in rng.permutation(ids)]
                test, learn = ids[: min(sentences, len(ids) // 3)], ids[min(sentences, len(ids) // 3):]
                cuts = [(i, 0, min(corpus.items[i]["n"], 700)) for i in learn]
                tests = [(i, 0, min(corpus.items[i]["n"], 500)) for i in test]
            else:  # one long recording: its last fifth is told
                i = ids[0]; n = corpus.items[i]["n"]
                cuts, tests = [(i, 0, int(0.75 * n))], [(i, int(0.8 * n), min(500, n - int(0.8 * n)))]
            self.ref[name] = cuts
            self.own += [(name, *t) for t in tests]
        self.own = [self.own[k] for k in rng.permutation(len(self.own))]  # a part of them is still a picture of all
        if pairs is not None:
            order = rng.permutation(len(pairs["a"]))[:conversions]
            for j in order:
                a, b = int(pairs["a"][j]), int(pairs["b"][j])
                path = pairs["path"][pairs["at"][j]: pairs["at"][j + 1]].astype(int)
                self.conv.append((a, b, path))

    def reference(self, name, sec, without=None):
        """without: a recording whose words must not be in the reference."""
        said = sentence_of(self.c.items[without]) if without is not None else None
        key = (name, sec, said)
        if key not in self.kept:
            want, parts, seen = int(sec * 86.13), [], []
            for i, a, n in self.ref[name]:
                if want <= 0:
                    break
                if i == without or (said is not None and sentence_of(self.c.items[i]) == said):
                    continue
                n = min(n, want); want -= n
                parts.append(self.c.cut(i, a, n)); seen.append(self.c.items[i]["seen"])
            self.kept[key] = tensors([np.concatenate([p[k] for p in parts]) for k in range(4)], self.c.normal[name], np.minimum.reduce(seen), "cpu")
        return {k: v.to(self.device) for k, v in self.kept[key].items()}

    @staticmethod
    def movement(y, t, w, keep):
        """How much the answer moves over time, as a share of what the truth moves (1 = as lively as the voice itself)."""
        m = w[0] > 0.5
        if m.sum() <= 40:
            return None
        k = keep[0, :72] > 0
        return float((y[0, m][:, :72].std(0)[k] / t[0, m][:, :72].std(0)[k].clamp(min=0.5)).mean())

    @torch.inference_mode()
    def run(self, convert, sec=30, limit=None):
        """convert (ref, query) -> envelopes (1, T, 160). Returns the figures in decibels."""
        out, var, by = [], [], {}
        for name, i, a, n in self.own[:limit]:
            it = self.c.items[i]
            q = tensors(self.c.cut(i, a, n), self.c.normal[name], it["seen"], self.device)
            y = level(convert(self.reference(name, sec), q).float(), pitch_of(q["perf"]))
            e = self.error(y, q["y"], q["wh"], q["wn"], q["r"], q["seen"])
            out.append(e)
            by.setdefault("singing" if it["kind"] == "singing" else ("Italian" if it["lang"] == "Italian" else "speech"), []).append(e)
            var.append(self.movement(y, q["y"], q["wh"], q["seen"]))
        var = [v for v in var if v is not None]
        r = dict(own_h=self.mean(out, 0), own_n=self.mean(out, 1), spread=float(np.mean(var)) if var else 0.0, by={k: (self.mean(v, 0), self.mean(v, 1)) for k, v in by.items()})
        tb, ta, ab, var, sung = [], [], [], [], []
        for a, b, path in self.conv[:limit]:
            ia, ib = self.c.items[a], self.c.items[b]
            sa, sb = self.c.normal[ia["speaker"]], self.c.normal[ib["speaker"]]
            q = tensors(self.c.cut(a, 0, ia["n"]), sa, ib["seen"], self.device)
            t = tensors(self.c.cut(b, 0, ib["n"]), sb, ib["seen"], self.device)
            m = torch.from_numpy(path).to(self.device)
            both = q["perf"][..., 0] * t["perf"][:, m, 0]
            p = q["perf"].clone()
            p[..., 2] = torch.where(both > 0, t["perf"][:, m, 2], p[..., 2] + p[..., 0] * (sb.mu - sa.mu))
            q["perf"] = p
            own = level(q["y"], pitch_of(p))  # at the pitch that will sound: more partials to the octave are louder
            y = level(convert(self.reference(ib["speaker"], sec, b), q).float(), pitch_of(p))
            same = (q["perf"][..., 0] == t["perf"][:, m, 0]).float()
            wh, wn = q["wh"] * t["wh"][:, m] * same, q["wn"] * t["wn"][:, m] * same
            y_b, r_b = t["y"][:, m], t["r"][:, m]
            tb.append(self.error(y, y_b, wh, wn, r_b, q["seen"])); ta.append(self.error(y, own, wh, wn, r_b, q["seen"])); ab.append(self.error(own, y_b, wh, wn, r_b, q["seen"]))
            var.append(self.movement(y, y_b, wh, q["seen"])); sung.append(ia["kind"] == "singing")
        if tb:
            pick = lambda rows, k: [x for x, s in zip(rows, sung) if s == k]
            var = [v for v in var if v is not None]
            r.update(conv_h=self.mean(tb, 0), conv_n=self.mean(tb, 1), source_h=self.mean(ta, 0), before_h=self.mean(ab, 0), before_n=self.mean(ab, 1), conv_spread=float(np.mean(var)) if var else 0.0,
                     conv_by={n: (self.mean(pick(tb, k), 0), self.mean(pick(tb, k), 1)) for n, k in (("speech", False), ("singing", True)) if any(s == k for s in sung)})
        return r

    @staticmethod
    def error(y, t, wh, wn, r, seen):
        d = ((y - t) ** 2).clamp(max=900.0) * r * seen[:, None]
        w = r * seen[:, None]
        h = ((d[..., :BANDS].sum(-1) * wh).sum(), (w[..., :BANDS].sum(-1) * wh).sum())
        n = ((d[..., BANDS:].sum(-1) * wn).sum(), (w[..., BANDS:].sum(-1) * wn).sum())
        return [float(h[0]), float(h[1]), float(n[0]), float(n[1])]

    @staticmethod
    def mean(rows, part):
        a = np.array(rows)
        ok = a[:, 2 * part + 1] > 1
        return float(np.sqrt(np.mean(a[ok, 2 * part] / a[ok, 2 * part + 1])))


@torch.inference_mode()
def restore(exam, convert, sec=30, limit=80, depth=6.0, seed=2):
    """Identity restoration with a known truth: sentences of a voice whose colour has been bent (a smooth curve of up to `depth` dB that
    stays the same over the take), given back to the same voice. Errors to the untouched sentence in dB, partials and breath: as it
    came, with the mean colour restored (Timbre Adaptation 0 %), with every sound restored (100 %)."""
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("came", "colour", "sounds")}
    for name, i, a, n in exam.own[:limit]:
        it = exam.c.items[i]
        cut = list(exam.c.cut(i, a, n, other=bool(exam.c.ear)))
        q = tensors(cut, exam.c.normal[name], it["seen"], exam.device)
        knots = torch.from_numpy(rng.uniform(-depth, depth, (1, 1, 6)).astype(np.float32))
        bend = torch.nn.functional.interpolate(knots, BANDS, mode="linear", align_corners=True)[0, 0].repeat(2).to(exam.device)
        f = pitch_of(q["perf"])
        truth = q["y"]
        came = level(truth + bend, f)
        q["y"] = came
        answer = level(convert(exam.reference(name, sec), q).float(), f)
        d = answer - came
        mean = torch.cat([(d[..., BANDS * p: BANDS * (p + 1)] * q[w][..., None]).sum(1) / q[w].sum().clamp(min=1) for p, w in ((0, "wh"), (1, "wn"))], -1)
        for k, y in (("came", came), ("colour", level(came + mean[:, None], f)), ("sounds", answer)):
            rows[k].append(exam.error(y, truth, q["wh"], q["wn"], q["r"], q["seen"]))
    return {k: (exam.mean(v, 0), exam.mean(v, 1)) for k, v in rows.items()}


def of_network(m, operator=True):
    def convert(ref, q):
        with torch.autocast(ref["y"].device.type, torch.float16):
            y = torch.where(ref["seen"][:, None] > 0, ref["y"], -45.0)
            g = m.identity(y, ref["perf"], ref["content"], torch.ones_like(ref["wn"]))
            pq = m.phi(q["content"], q["perf"], g)
            op = m.adapt(m.phi(ref["content"], ref["perf"], g), y, ref["wh"], ref["wn"], ref["seen"]) if operator else None
            return m.answer(pq, op)
    return convert


def shift_of_means(ref, q):
    """The simplest conversion there is: the source's own envelopes with the average difference of the two voices. A network has to beat it."""
    def stats(d, part, w):
        s = slice(BANDS * part, BANDS * part + BANDS)
        k = w.sum().clamp(min=1)
        m = (d["y"][0, :, s] * w[0, :, None]).sum(0) / k
        return m, (((d["y"][0, :, s] - m) ** 2 * w[0, :, None]).sum(0) / k).sqrt().clamp(min=1)
    out = []
    for part, k in ((0, "wh"), (1, "wn")):
        (m0, s0), (m1, s1) = stats(q, part, q[k]), stats(ref, part, ref[k])
        out.append((q["y"][..., BANDS * part: BANDS * part + BANDS] - m0) * (s1 / s0) + m1)
    y = torch.cat(out, -1)
    return torch.maximum(y, torch.from_numpy(FLOORS).to(y.device))


def show(name, r):
    s = f"{name:26s} own voice {r['own_h']:.2f} / {r['own_n']:.2f} dB  spread {r['spread']:.2f}"
    if "conv_h" in r:
        s += f"  | A->B: to B {r['conv_h']:.2f} / {r['conv_n']:.2f} ({', '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}' for k, v in r['conv_by'].items())}), to A {r['source_h']:.2f}, spread {r['conv_spread']:.2f} (A to B {r['before_h']:.2f} / {r['before_n']:.2f})"
    return s + "  | " + ", ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}" for k, v in r["by"].items())
