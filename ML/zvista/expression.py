"""Is the performance still there? Exams of finished sound for everything that makes a voice alive, held against the performer:

  pitch     independent tracker (SwiftF0): cents, share of wrong notes; the movement of 4 to 8 Hz in held sounds (vibrato): its size and its likeness
  dynamics  loudness of every moment against the performer's: likeness, and how much of its range is left
  manner    recognisers of ours, fitted in closed form on HuBERT, pitch and loudness: which of seven emotions (Emozionalmente, 400 Italian actors), and which way of singing
            (GTSinger, VocalSet). Judged by people or singers that they have not learnt from, first on the performer, then on the conversion

    python -m zvista.expression            fits the recognisers (a few minutes)        (inside ML/)"""
import sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import audio, data, hubert

FILE = audio.ROOT / "ML/exports/expression.npz"
LAYERS = (3, 6, 9, 12)
WAYS = ("plain", "breathy", "falsetto", "mixed", "vibrato", "glissando", "pharyngeal", "belt", "fry", "trill")


def way_of(r):
    """The way of singing of a recording, or None."""
    if r["corpus"] == "gtsinger":
        g, t = r.get("group"), r.get("technique")
        return {"Control": "plain", "Breathy": "breathy", "Falsetto": "falsetto", "Mixed_Voice": "mixed", "Vibrato": "vibrato", "Glissando": "glissando", "Pharyngeal": "pharyngeal"}.get(g)
    if r["corpus"] == "vocalset":
        p = r["path"].lower()
        for w, k in (("belt", "belt"), ("breathy", "breathy"), ("vocal_fry", "fry"), ("fry", "fry"), ("trill", "trill"), ("vibrato", "vibrato"), ("straight", "plain")):
            if k == "trill" and "lip" in p: continue
            if w in p: return k
    return None


def melody(f):
    """Of a pitch contour (100 a second, Hz, 0 without): usual height, spread, movement, share with a pitch"""
    v = f > 0
    if v.sum() < 10: return np.zeros(8, np.float32)
    l = np.log2(f[v]); d = np.diff(np.log2(np.maximum(f, 1)))[(v[1:] & v[:-1])]; q = np.quantile(l, [.05, .5, .95])
    return np.array([l.mean() - 7.5, l.std(), q[2] - q[1], q[1] - q[0], np.abs(d).mean() * 50 if len(d) else 0, d.std() * 50 if len(d) else 0, v.mean(), np.mean(np.diff(v.astype(int)) == 1) * 100], np.float32)


class Look:
    def __init__(self, net=None):
        from .ears import Pitch
        self.net, self.pitch = net or hubert.load("hubert_base"), Pitch()

    @torch.inference_mode()
    def __call__(self, x16):
        with torch.autocast("cuda", torch.float16): h = self.net(torch.from_numpy(np.ascontiguousarray(x16, np.float32)).cuda()[None], LAYERS)
        n = len(x16) // 320; l = 10 * np.log10(np.square(x16[: n * 320].reshape(n, 320)).mean(1) + 1e-9); top = np.quantile(l, .95); k = l > top - 35; k = torch.from_numpy(k[np.minimum(np.arange(h[0].shape[1]), n - 1)]).cuda()
        a = torch.cat([torch.cat([u[0].float()[k].mean(0), u[0].float()[k].std(0)]) for u in h]).cpu().numpy(); e = l[l > top - 35] - top
        return np.concatenate([a, melody(self.pitch(x16)), [e.mean() / 10, e.std() / 10, np.abs(np.diff(e)).mean() / 5, np.log(len(x16) / 16000)]]).astype(np.float32)


def _read(r):
    x = data.load_clean(r["path"], 8.0); return None if x is None else x[1]


def gather(rows, look):
    with ProcessPoolExecutor(5) as ex: return zip(*[(look(x), r) for x, r in zip(ex.map(_read, rows, chunksize=8), rows) if x is not None and len(x) > 12000])


def fit(X, y, who, axes=240, ridge=30.0):
    """Ridge regression on the main axes, every class and every person counting the same."""
    X = np.stack(X).astype(np.float64); m, s = X.mean(0), X.std(0) + 1e-6; Z = (X - m) / s; C = torch.from_numpy(Z).cuda(); v, u = (x.cpu().numpy() for x in torch.linalg.eigh(C.T @ C / len(Z))); P = u[:, ::-1][:, :axes] / np.sqrt(v[::-1][:axes] + 1e-3); A = np.c_[Z @ P, np.ones(len(Z))]
    k = sorted(set(y)); c = np.array([k.index(t) for t in y]); w = 1 / np.bincount(c)[c] / len(k) * len(c); T = np.eye(len(k))[c]; W = np.linalg.solve(A.T @ (A * w[:, None]) + ridge * np.eye(A.shape[1]), A.T @ (T * w[:, None])); return dict(m=m, s=s, P=P, W=W, names=np.array(k))


def say(f, X):
    A = np.c_[(np.stack(X) - f["m"]) / f["s"] @ f["P"], np.ones(len(X))]; return A @ f["W"]


def main():
    t0, look, rng, out = time.time(), Look(), np.random.default_rng(2), {}
    rows = [r for r in data.recordings(("emozionalmente",)) if r["sure"]]; X, R = gather(rows, look); part = np.array([data.split_of(r["corpus"], r["speaker"]) for r in R]); y = np.array([r["emotion"] for r in R])
    f = fit([x for x, p in zip(X, part) if p == "train"], y[part == "train"], None); ok = say(f, [x for x, p in zip(X, part) if p != "train"]).argmax(1); print(f"emotions, new actors: {100 * np.mean(f['names'][ok] == y[part != 'train']):.0f} % right of seven ({time.time() - t0:.0f} s)", flush=True); out |= {f"feel_{k}": v for k, v in f.items()}
    E, Q = gather(list(data.recordings(("emovo",))), look); z = np.array([r["emotion"] for r in Q]); print(f"emotions, EMOVO: {100 * np.mean(f['names'][say(f, E).argmax(1)] == z):.0f} % right", flush=True)
    rows = {}
    for r in data.recordings(("gtsinger", "vocalset")):
        w = way_of(r)
        if w and r["kind"] == "singing": rows.setdefault((data.split_of(r["corpus"], r["speaker"]) == "train", w), []).append(r)
    rows = [r for (t, w), v in rows.items() for r in (v[int(i)] for i in rng.permutation(len(v))[: 260 if t else 60])]; X, R = gather(rows, look); tr = np.array([data.split_of(r["corpus"], r["speaker"]) == "train" for r in R]); y = np.array([way_of(r) for r in R])
    f = fit([x for x, p in zip(X, tr) if p], y[tr], None); g = f["names"][say(f, [x for x, p in zip(X, tr) if not p]).argmax(1)]; print(f"ways of singing, new singers: {100 * np.mean(g == y[~tr]):.0f} % right of {len(f['names'])}: " + ", ".join(f"{w} {100 * np.mean(g[y[~tr] == w] == w):.0f}" for w in f["names"] if (y[~tr] == w).any()), f"({time.time() - t0:.0f} s)", flush=True); out |= {f"sing_{k}": v for k, v in f.items()}
    np.savez(FILE, **out)


class Expression:
    def __init__(self, net=None):
        z = np.load(FILE); self.look = Look(net); self.f = {k: {n: z[f"{k}_{n}"] for n in ("m", "s", "P", "W", "names")} for k in ("feel", "sing")}

    def guess(self, kind, x16):
        """What is heard in a sound: name -> how much speaks for it."""
        s = say(self.f[kind], [self.look(x16)])[0]; return dict(zip(self.f[kind]["names"], s))

    def follows(self, a, b, octaves=0.0):
        """a: performer, b: what became of it, 16 kHz. dict of cents, wrong notes, vibrato left and its likeness, dynamics likeness and range left."""
        P = self.look.pitch; fa, ca = P(a), P.certain; fb, cb = P(b), P.certain; n = min(len(fa), len(fb)); fa, fb = fa[:n], fb[:n]; both = (fa > 0) & (fb > 0); out = {}
        if both.sum() > 20:
            d = 1200 * (np.log2(fb[both] / fa[both]) - octaves); out |= dict(cents=float(np.median(np.abs(d))), wrong=float(np.mean(np.abs(d) > 50)), octave=float(np.mean(np.abs(np.abs(d) - 1200) < 100)))
        hop = 256 / 16000; k = int(0.5 / hop); size, like = [], []  # half a second of held sound
        for s in range(0, n - k, k // 2):
            if both[s: s + k].all():
                u, v = (1200 * np.log2(f[s: s + k]) for f in (fa, fb)); t = np.arange(k); u, v = (z - np.polyval(np.polyfit(t, z, 2), t) for z in (u, v))
                if 15 < u.std() < 200: size.append(v.std() / u.std()); like.append(float(u @ v / np.sqrt((u @ u) * (v @ v) + 1e-9)))
        if size: out |= dict(vibrato=float(np.median(size)), vibrato_like=float(np.mean(like)))
        m = min(len(a), len(b)) // 320; la, lb = (10 * np.log10(np.square(x[: m * 320].reshape(m, 320)).mean(1) + 1e-9) for x in (a, b)); q = la > np.quantile(la, .95) - 35; la, lb = np.convolve(la, np.ones(5) / 5, "same")[q], np.convolve(lb, np.ones(5) / 5, "same")[q]
        return out | dict(dynamics=float(np.corrcoef(la, lb)[0, 1]), span=float(np.polyfit(la, lb, 1)[0]))


if __name__ == "__main__":
    main()
