"""The outside judge on real voices: does it tell people apart, and how alike is one person with himself on this material?
   python -m tests.check_judge [seconds]   (inside ML/)"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from zvista import ears, ecapa


def main(seconds=5.0):
    J = ecapa.Judge()
    for split in ("valid", "test"):
        jobs, who = ears.pieces(split, 12, float(seconds), 3)
        with ProcessPoolExecutor(4) as ex:
            rows = [(J.heard(x), w) for x, w in zip(ex.map(ears._piece, jobs, chunksize=8), who) if x is not None and len(x) > 20000 and np.abs(x).max() > 1e-3]
        Z, W = np.stack([r[0] for r in rows]), [r[1] for r in rows]
        S = Z @ Z.T
        for corpus in ("all",) + tuple(sorted({w[0] for w in W})):
            same, other = [], []
            for a in range(len(Z)):
                for b in range(a):
                    if W[a][0] == W[b][0] and corpus in ("all", W[a][0]):
                        (same if W[a] == W[b] else other).append(S[a, b])
            if len(other) < 20:
                continue
            same, other = np.sort(same), np.sort(other)
            t = np.linspace(-1, 1, 4001)
            miss, false = np.searchsorted(same, t) / len(same), 1 - np.searchsorted(other, t) / len(other)
            j = int(np.argmin(np.abs(miss - false)))
            print(f"{split:6s}{corpus:10s} {len({w for w in W if corpus in ('all', w[0])}):3d} voices: equal error rate {50 * (miss[j] + false[j]):4.1f} % at {t[j]:.2f}, one person {same.mean():.2f}, two people {other.mean():.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
