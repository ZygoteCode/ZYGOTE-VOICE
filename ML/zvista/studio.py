"""How a well recorded voice sounds on average, for the quick enhancement that needs no network (docs/machine_learning/restoration.md): mean envelopes
of partials, breath and consonants relative to the loudness, by the pitch of the voice and by whether it sings; how much good recordings of
different people differ from it; and how far single frames go beyond the mean of their voice. From five studios, each counted as much as the others.

    python -m zvista.studio        (inside ML/; writes Source/DSP/Engine/StudioTable.inc)"""
import numpy as np

from . import data
from .net import BANDS, FLOORS

POOLS = ("vctk", "tsp", "aishell3", "vocalset", "gtsinger")
FEW = 1700  # frames of a voice that are enough: 20 s


def parts(P, ids, rng):
    """Relative envelopes of one voice: partials and breath of voiced frames, noise of the others; with their weights."""
    rows, left = [], 3 * FEW
    for i in rng.permutation(ids):
        if left <= 0:
            break
        rows.append((P.slice("env", i)[:, : 2 * BANDS].astype(np.float32), P.slice("perf", i)[:, [0, 4]])); left -= P.items[i]["n"]
    env, perf = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
    top = np.quantile(perf[:, 1], 0.95)
    w = 1 / (1 + np.exp(-(perf[:, 1] - top + 25) / 3))
    y = np.maximum(env - perf[:, 1:], FLOORS)
    v = perf[:, 0] > 0
    return [(y[v, :BANDS], w[v]), (y[v, BANDS:], w[v]), (y[~v, BANDS:], w[~v])], float(np.median(np.log2(perf[v & (w > 0.5), 0]))) if (v & (w > 0.5)).any() else None


def main():
    rng = np.random.default_rng(1)
    X, Y, Q, W, names = [], [], [], [], []
    for pool in POOLS:
        P, rows = data.Pool(pool), []
        by = {}
        for i, r in enumerate(P.items):
            if data.split_of(r["corpus"], r["speaker"]) == "train":
                by.setdefault((r["speaker"], r["kind"]), []).append(i)
        for (name, kind), ids in by.items():
            if sum(P.items[i]["n"] for i in ids) < FEW:
                continue
            p, mu = parts(P, ids, rng)
            enough = [w.sum() >= 80 for _, w in p]  # those who only sing vowels have no consonants to show
            if mu is None or not enough[0]:
                continue
            m = [np.average(y, 0, w) if e else np.zeros(BANDS) for (y, w), e in zip(p, enough)]
            far = [np.quantile((y - a)[w > 0.5], 0.95, 0) if e else np.zeros(BANDS) for (y, w), a, e in zip(p, m, enough)]
            rows.append(((1.0, mu - 7.6, float(kind == "singing")), np.stack(m), np.stack(far), enough))
        n = np.sum([r[3] for r in rows], 0)
        for x, m, q, e in rows:
            X.append(x); Y.append(m); Q.append(q); W.append(np.array(e) / np.maximum(n, 5))
        print(f"{pool}: {len(rows)} voices", flush=True)
    X, Y, Q, W = np.array(X), np.array(Y), np.array(Q), np.array(W) / np.sum(W, 0)  # W: a weight for each of the three parts
    fit = np.stack([np.linalg.solve((X * w[:, None]).T @ X + np.diag([0, 0.02, 0.02]), (X * w[:, None]).T @ y) for w, y in zip(W.T, Y.transpose(1, 0, 2))], 1)
    off = Y - np.einsum("nk,kpb->npb", X, fit)
    spread = np.sqrt(np.einsum("npb,np->pb", off ** 2, W))
    most = np.einsum("npb,np->pb", Q, W)
    print(f"{len(X)} voices; spread of good recordings {spread.mean(1).round(2)} dB, 95 % of the frames within {most.mean(1).round(2)} dB above the mean")
    line = lambda a: ", ".join(f"{v:.2f}f" for v in a)
    out = ["// Written by ML/zvista/studio.py: partials, breath and consonants of well recorded voices, dB relative to the loudness, 80 bands each.",
           f"// {len(X)} voices of {len(POOLS)} studios."]
    for name, a in (("kStudioMean", fit[0]), ("kStudioPitch", fit[1]), ("kStudioSong", fit[2]), ("kStudioSpread", spread), ("kStudioMost", most)):
        out.append(f"inline constexpr float {name}[3][{BANDS}] {{\n    " + ",\n    ".join("{ " + line(r) + " }" for r in a) + "\n};")
    (data.audio.ROOT / "Source/DSP/Engine/StudioTable.inc").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
