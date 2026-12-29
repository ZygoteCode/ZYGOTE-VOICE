"""A better observer: running shares of simple facts about the pitch, weighed by a logistic regression.   python -m tests.e36_material_fit   (inside ML/)"""
import numpy as np
from scipy.signal import lfilter

from .e35_material import FRAME, sessions

NAMES = ("still", "half a second", "a second", "calm", "quick", "voiced")


def facts(f):
    """(T, 6) facts per frame and which of them count; causal."""
    n = len(f); v = f > 0
    c = np.where(v, 1200 * np.log2(np.maximum(f, 1)), 0.0)
    idx = np.arange(n); last_off = np.maximum.accumulate(np.where(~v, idx, -1)); run = np.where(v, idx - last_off, 0)
    last_on = np.maximum.accumulate(np.where(v, idx, -1000)); gap = idx - last_on
    s = np.concatenate([[0], np.cumsum(c)])
    mean = lambda a, b: (s[np.maximum(idx + 1 - a, 0)] - s[np.maximum(idx + 1 - b, 0)]) / (b - a)
    still = (run >= 24) & (np.abs(mean(0, 12) - mean(12, 24)) < 60)
    d = np.where(run >= 6, np.abs(c - np.roll(c, 5)), np.nan)
    active = v | (gap <= 26)  # pauses longer than 300 ms say nothing
    F = [still, run >= 43, run >= 86, np.nan_to_num(d, nan=30) < 15, np.nan_to_num(d, nan=30) > 60, v]
    return np.stack([x.astype(float) for x in F], 1), v, active


def average(x, seconds):
    """Forgets with this time constant; at the beginning it is the plain mean of what there was."""
    k = 1 - np.exp(-FRAME / seconds)
    return lfilter([k], [1, k - 1], x) / np.maximum(1 - (1 - k) ** np.arange(1, len(x) + 1), 1e-9)


def running(f, memory=2.5):
    F, v, active = facts(f)
    out = np.zeros((len(f), 6))
    def put(j, on, x, seconds):
        if on.any():
            y, at = np.abs(average(x[on], seconds)), np.cumsum(on) - 1
            out[:, j] = np.where(at >= 0, y[np.maximum(at, 0)], 0)
    for j in range(6):
        put(j, active if j == 5 else v, F[:, j], memory)
    return out, v


SONGS = (("gtsinger", "singing", 0.6), ("vocalset", "singing", 0.4))
TALK = (("vctk", "speech", 0.25), ("librivox", "speech", 0.35), ("aishell3", "speech", 0.1), ("tsp", "speech", 0.05), ("gtsinger", "speech", 0.25))


def collect(split, count, seed):
    X, Y, W, G, T = [], [], [], [], []
    for y, group in ((1, SONGS), (0, TALK)):
        for pool, kind, share in group:
            for name, f in sessions(pool, kind, split, count=int(count * share), seed=seed):
                F, v = running(f)
                t = np.cumsum(v) * FRAME
                X.append(F[v]); Y.append(np.full(v.sum(), y)); T.append(t[v]); G.append((pool, kind, name)); W.append(np.full(v.sum(), 1.0 / (share * count * v.sum()) * share))
    return X, Y, W, G, T


def main():
    X, Y, W, G, T = collect(("train",), 700, 1)
    x, y, w, t = np.concatenate(X), np.concatenate(Y), np.concatenate(W), np.concatenate(T)
    pick = np.random.default_rng(0).permutation(len(x))[:400000]
    x, y, w, t = x[pick], y[pick], w[pick], t[pick]
    keep = t > 0.3
    x, y, w = x[keep], y[keep], w[keep]
    w = np.where(y > 0, w / w[y > 0].sum(), w / w[y == 0].sum())
    A = np.concatenate([x, np.ones((len(x), 1))], 1)
    b = np.zeros(A.shape[1])
    for _ in range(40):  # Newton
        p = 1 / (1 + np.exp(-A @ b))
        H = (A * (w * p * (1 - p))[:, None]).T @ A + 1e-4 * np.eye(len(b))
        b -= np.linalg.solve(H, A.T @ (w * (p - y)) + 1e-4 * b)
    print("weights " + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES + ("constant",), b)))
    np.save("runs/material.npy", b)
    X, Y, W, G, T = collect(("valid", "test"), 500, 7)
    rows = {}
    marks = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
    for xx, yy, g, tt in zip(X, Y, G, T):
        p = (xx @ b[:-1] + b[-1]) * tt / (tt + 0.5)  # little evidence, little to say
        at = [p[min(np.searchsorted(tt, m), len(p) - 1)] for m in marks]
        song, talk = False, False
        S, C = np.zeros(len(p), bool), np.zeros(len(p), bool)
        for t in range(len(p)):  # two answers with a memory: it is a song; it is certainly speech
            song = p[t] > (-0.5 if song else 0.5)
            talk = p[t] < (-0.7 if talk else -1.5)
            S[t], C[t] = song, talk
        rows.setdefault(g[:2], []).append([*(np.array(at) > 0), np.mean(S[tt > 2]) if (tt > 2).any() else np.nan, np.mean(C), tt[np.argmax(C)] if C.any() else np.nan])
    for k, v in rows.items():
        a = np.nanmean(np.array(v), 0)
        print(f"{k[0]:9s}{k[1]:8s} taken for a song after " + ", ".join(f"{m:g} s {100 * x:.0f} %" for m, x in zip(marks, a)) + f"; state later {100 * a[6]:.1f} %; certainly speech {100 * a[7]:.1f} % of the time, first after {a[8]:.1f} s", flush=True)


if __name__ == "__main__":
    main()
