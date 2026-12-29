"""Songs or speech: how often and for how long is the observer of the plug-in wrong? Recordings of one voice and kind follow each other as they
would in a session of 20 s.   python -m tests.e35_material   (inside ML/)"""
import numpy as np

from zvista import data

FRAME = 512 / 44100


def features(f):
    """Per frame: voiced, still (middle of the last 280 ms within 60 cents), long (voiced for half a second)."""
    n = len(f); v = f > 0
    c = np.where(v, 1200 * np.log2(np.maximum(f, 1)), 0)
    run = np.zeros(n, int)
    for t in range(n):
        run[t] = run[t - 1] + 1 if v[t] and t else int(v[t])
    s = np.concatenate([[0], np.cumsum(c)])
    still = np.zeros(n, bool)
    t = np.arange(23, n)
    a, b = (s[t - 11] - s[t - 23]) / 12, (s[t + 1] - s[t - 11]) / 12
    still[t] = (run[t] >= 24) & (np.abs(b - a) < 60)
    return v, still, run >= 43


def observer(f, start=0.15, up=0.55, down=0.45, memory=2.5):
    v, still, long = features(f)
    k = 1 - np.exp(-FRAME / memory)
    held = lasting = start; state = False; out = np.zeros(len(f), bool); score = np.zeros(len(f))
    for t in range(len(f)):
        if v[t]:
            held += k * (still[t] - held); lasting += k * (long[t] - lasting)
            if held + lasting > up: state = True
            elif held + lasting < down: state = False
        out[t] = state; score[t] = held + lasting
    return out, score, v


def sessions(pool, kind, split, seconds=20, count=80, seed=0):
    P = data.Pool(pool); rng = np.random.default_rng(seed)
    by = {}
    for i, r in enumerate(P.items):
        if r["kind"] == kind and data.split_of(r["corpus"], r["speaker"]) in split:
            by.setdefault(r["speaker"], []).append(i)
    names = sorted(by)
    for k in range(count):
        ids = by[names[k % len(names)]]
        f = []
        a = int(rng.integers(len(ids)))
        while sum(map(len, f)) < seconds / FRAME and len(f) < 40:
            f.append(np.asarray(P.slice("perf", ids[a % len(ids)])[:, 0])); a += 1
        yield names[k % len(names)], np.concatenate(f)[: int(seconds / FRAME)]


if __name__ == "__main__":
    for pool, kind in (("gtsinger", "singing"), ("vocalset", "singing"), ("gtsinger", "speech"), ("vctk", "speech"), ("librivox", "speech"), ("aishell3", "speech")):
        wrong, first, late, who = [], [], [], {}
        for name, f in sessions(pool, kind, ("train", "valid")):
            o, s, v = observer(f)
            bad = (o != (kind == "singing"))
            t = np.cumsum(v) * FRAME
            wrong.append(np.mean(bad[v & (t > 2)])); late.append(np.mean(bad[v & (t <= 2)]))
            right = np.flatnonzero(~bad & v)
            first.append(t[right[0]] if len(right) else 99)
            who.setdefault(name, []).append(wrong[-1])
        worst = sorted(((round(float(np.mean(x)), 2), n) for n, x in who.items()), reverse=True)[:4]
        print(f"{pool:9s}{kind:8s} wrong in the first 2 s of voice {100 * np.mean(late):5.1f} %, afterwards {100 * np.mean(wrong):5.1f} %; right after {np.median(first):.1f} s (90 %: {np.quantile(first, .9):.1f}); worst {worst}", flush=True)
