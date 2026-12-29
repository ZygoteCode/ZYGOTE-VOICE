"""Judges of finished sound. None of them has anything to do with the networks they judge: no gradient has ever passed through them.

Voice: ECAPA (ecapa.py), a verifier that others have trained on thousands of people: the cosine as it is, error 1.4 to 2.4 % on our voices of
   validation and test. And two verifiers of ours, fitted in closed form (linear discriminant analysis) on the training speakers:
   "inside"  statistics of an early layer of HuBERT: how the voice sounds to a network that learnt from thousands of others
   "outside" statistics of cepstra: the plain spectrum
   These two are calibrated on speakers that nobody has learnt from: 0 is the mean similarity of two people, 1 that of one person with
   himself; error 6 to 9 %. ECAPA decides about speech; singing confuses it (28 to 37 % on exercises), there all three are read together.
Words: distance of the content vectors of HuBERT (layer 12) between source and conversion, in units of the distance to another sentence
   (0 = identical, 1 = other words; another person who says the same scores about 0.52). The Listener has learnt from this very layer:
   a recogniser of another origin has to confirm it (docs/machine_learning/training.md).
Pitch: independent tracker (SwiftF0) on both files: error in cents, share of frames beyond half a semitone, voicing that changed."""
import subprocess, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from . import audio, data, ecapa, hubert

FILE = audio.ROOT / "ML/exports/ears.npz"
LAYER = 5


def loud_part(x, fs=16000):
    """Without the pauses: frames of 20 ms within 35 dB of the loud ones."""
    n = len(x) // 320
    p = 10 * np.log10(np.square(x[: n * 320].reshape(n, 320)).mean(1) + 1e-10)
    return p > np.quantile(p, 0.95) - 35


def cepstra(x):
    """20 cepstral coefficients of 40 mel bands, 100 per second."""
    n = 1 + (len(x) - 400) // 160
    f = np.lib.stride_tricks.sliding_window_view(x, 400)[::160][:n] * np.hanning(400)
    P = np.square(np.abs(np.fft.rfft(f, 512)))
    mel = lambda h: 1127 * np.log(1 + h / 700)
    c = np.interp(np.linspace(mel(80), mel(7600), 42), mel(np.arange(257) * 31.25), np.arange(257))
    k = np.arange(257)
    W = np.stack([np.clip(np.minimum((k - a) / max(b - a, 1e-3), (d - k) / max(d - b, 1e-3)), 0, None) for a, b, d in zip(c, c[1:], c[2:])])
    l = np.log(P @ W.T + 1e-7)
    j = np.arange(40)
    D = np.cos(np.pi * np.outer(np.arange(1, 21), j + 0.5) / 40)
    return l @ D.T / 20


def describe(net, x):
    """(inside, outside) for a piece of sound at 16 kHz."""
    keep = loud_part(x)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        h = net(torch.from_numpy(x)[None].cuda(), (LAYER,))[0][0].float().cpu().numpy()
    k = keep[np.minimum(np.arange(len(h)), len(keep) - 1)]
    h = h[k] if k.sum() > 20 else h
    c = cepstra(x)
    k = keep[np.minimum(np.arange(len(c)) // 2, len(keep) - 1)]
    c = c[k] if k.sum() > 40 else c
    d = c[2:] - c[:-2]
    return np.concatenate([h.mean(0), h.std(0)]).astype(np.float32), np.concatenate([c.mean(0), c.std(0), d.std(0)]).astype(np.float32)


def _piece(job):
    path, start, seconds = job
    try:
        got = data.load_clean(path, seconds, start)
    except subprocess.CalledProcessError:
        return None
    return None if got is None else got[1]


def pieces(split, per_speaker, seconds, seed=0):
    rng = np.random.default_rng(seed)
    by = {}
    for r in data.recordings():
        if data.split_of(r["corpus"], r["speaker"]) == split:
            by.setdefault((r["corpus"], r["speaker"]), []).append(r)
    jobs, who = [], []
    for k, rs in by.items():
        for i in range(per_speaker):
            r = rs[int(rng.integers(len(rs)))]
            jobs.append((r["path"], float(rng.uniform(0, 90)) if r["corpus"] == "librivox" else 0.0, seconds)); who.append(k)
    return jobs, who


def fit():
    t0 = time.time()
    net = hubert.load("hubert_base")
    X, W = {}, {}
    with ProcessPoolExecutor(4) as ex:
        for split, per in (("train", 9), ("valid", 14), ("test", 14)):
            jobs, who = pieces(split, per, 5.0, 3)
            rows, names = [], []
            for x, w in zip(ex.map(_piece, jobs, chunksize=8), who):
                if x is not None and len(x) > 20000 and np.abs(x).max() > 1e-3:
                    rows.append(describe(net, x)); names.append(w)
            X[split], W[split] = [np.stack([r[k] for r in rows]) for k in (0, 1)], names
            print(f"  {split}: {len(rows)} pieces of {len(set(names))} voices, {time.time() - t0:.0f} s", flush=True)
    out = {}
    for k, kind in enumerate(("inside", "outside")):
        A = X["train"][k].astype(np.float64)
        ids = {w: i for i, w in enumerate(sorted(set(W["train"])))}
        y = np.array([ids[w] for w in W["train"]])
        m, s = A.mean(0), A.std(0) + 1e-6
        A = (A - m) / s
        # what one voice does from piece to piece, and what differs between voices of the same corpus: the microphone of a corpus is no voice
        M = np.stack([A[y == i].mean(0) for i in range(len(ids))])
        corpus = np.array([w[0] for w in sorted(ids)])
        Sw = np.cov((A - M[y]).T) + 0.05 * np.eye(A.shape[1])
        C = np.concatenate([M[corpus == c] - M[corpus == c].mean(0) for c in np.unique(corpus)])
        Sb = C.T @ C / len(C)
        L = np.linalg.cholesky(np.linalg.inv(Sw))
        v, u = np.linalg.eigh(L.T @ Sb @ L)
        P = L @ u[:, ::-1][:, : 100 if kind == "inside" else 40]
        out |= {f"{kind}_mean": m, f"{kind}_scale": s, f"{kind}_axes": P}
        # calibration within VCTK and the singers: one microphone, so only the voice can tell
        for split in ("valid", "test"):
            Z = (X[split][k] - m) / s @ P
            Z -= np.stack([Z[[w[0] == c for w in W[split]]].mean(0) for c in [w[0] for w in W[split]]])
            Z /= np.linalg.norm(Z, axis=1, keepdims=True)
            S = Z @ Z.T
            same, other = [], []
            for a in range(len(Z)):
                for b in range(a):
                    if W[split][a][0] == W[split][b][0]:
                        (same if W[split][a] == W[split][b] else other).append(S[a, b])
            same, other = np.sort(same), np.sort(other)
            t = np.linspace(-1, 1, 2001)
            miss, false = np.searchsorted(same, t) / len(same), 1 - np.searchsorted(other, t) / len(other)
            j = int(np.argmin(np.abs(miss - false)))
            print(f"  {kind:8s}{split}: equal error rate {50 * (miss[j] + false[j]):.1f} %, one person {same.mean():.2f}, two people {other.mean():.2f}")
            if split == "valid":
                out |= {f"{kind}_same": same.mean(), f"{kind}_other": other.mean(), f"{kind}_point": t[j]}
    np.savez(FILE, **{k: np.asarray(v, np.float32) for k, v in out.items()})


class Ears:
    def __init__(self):
        self.f = {k: v for k, v in np.load(FILE).items()}
        self.net, self.stranger = hubert.load("hubert_base"), ecapa.Judge()
        b = data.basis()
        self.mean, self.axes = (torch.from_numpy(b[k]).cuda() for k in ("mean", "axes"))

    def heard(self, x):
        d = describe(self.net, x)
        return [(d[k] - self.f[f"{n}_mean"]) / self.f[f"{n}_scale"] @ self.f[f"{n}_axes"] for k, n in enumerate(("inside", "outside"))] + [self.stranger.heard(x)]

    def background(self, sounds):
        """The mean of many voices of one corpus: what all have in common (the microphone) is taken out of every comparison."""
        h = [self.heard(x) for x in sounds]
        self.common = [np.mean([v[k] for v in h], 0) for k in (0, 1)]

    def alike(self, a, b):
        """Similarity of two voices: our two verifiers (0 as between two people, 1 as between two pieces of one person), then the cosine of ECAPA."""
        out = []
        for k, n in enumerate(("inside", "outside")):
            u, v = (h[k] - self.common[k] for h in (a, b))
            c = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
            out.append((c - self.f[f"{n}_other"]) / (self.f[f"{n}_same"] - self.f[f"{n}_other"]))
        return out + [float(a[2] @ b[2])]

    def content(self, x):
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            h = self.net(torch.from_numpy(x)[None].cuda(), (12,))[0][0].float()
        return ((h - self.mean) @ self.axes)[:, :64].cpu().numpy()

    def words(self, a, b):
        """Root mean square distance of the first 64 content axes where a is loud."""
        ca, cb = self.content(a), self.content(b)
        n = min(len(ca), len(cb))
        k = loud_part(a)[np.minimum(np.arange(n), len(a) // 320 - 1)]
        return float(np.sqrt(np.mean((ca[:n][k] - cb[:n][k]) ** 2)))


class Pitch:
    """SwiftF0 (Nieradzik 2025, MIT): 16 kHz, a frame every 256 samples."""
    def __init__(self):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 2
        self.s = ort.InferenceSession(str(audio.ROOT / "ML/data/pretrained/swiftf0/model.onnx"), o, providers=["CPUExecutionProvider"])

    def __call__(self, x):
        given = {"audio": x[None].astype(np.float32), "fmin": np.float32(50), "fmax": np.float32(1500)}
        got = dict(zip((o.name for o in self.s.get_outputs()), self.s.run(None, {i.name: np.asarray(given[i.name], np.float32).reshape([1] * len(i.shape)) if i.name != "audio" else given["audio"] for i in self.s.get_inputs()})))
        self.names = list(got)
        f, self.certain = (np.asarray(got[self._pick(k)]).ravel() for k in ("pitch", "conf"))
        return np.where(self.certain > 0.9, f, 0.0)

    def _pick(self, part):
        return next(n for n in self.names if part in n.lower() or (part == "pitch" and "f0" in n.lower()))

    def compare(self, a, b, octaves=0.0):
        """a: source, b: conversion that should sound `octaves` higher. Cents (median), share of frames beyond 50 cents, share of frames whose voicing
        really changed: certain in one, doubtful in the other. Frames that only cross the line of 0.9 are no change."""
        fa, ca = self(a), self.certain
        fb, cb = self(b), self.certain
        n = min(len(fa), len(fb)); fa, fb, ca, cb = fa[:n], fb[:n], ca[:n], cb[:n]
        both = (fa > 0) & (fb > 0)
        if both.sum() < 10:
            return float("nan"), float("nan"), 1.0
        d = 1200 * np.abs(np.log2(fb[both] / fa[both]) - octaves)
        return float(np.median(d)), float(np.mean(d > 50)), float(np.sum(((ca > 0.9) & (cb < 0.5)) | ((ca < 0.5) & (cb > 0.9))) / max(1, np.sum(ca > 0.9)))


if __name__ == "__main__":
    fit()
