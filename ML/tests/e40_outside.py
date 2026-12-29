"""All conversions made so far before the outside judge: cosine to the target's reference and to the source, against the target's own
sentences and against the source before anything was done.   python -m tests.e40_outside [folder ...]   (inside ML/)"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf

from zvista import data, ecapa, hear
from zvista.measure import to16k


def main(*folders):
    J, C = ecapa.Judge(), hear.cases(30.0)
    folders = [Path(f) for f in folders] or sorted(d for d in hear.OUT.iterdir() if d.is_dir() and (d / (C[0][0] + ".wav")).exists())
    read = lambda f: to16k(sf.read(f, dtype="float32")[0], data.FS).astype(np.float32)
    with ThreadPoolExecutor(6) as ex:
        known = dict(zip([str(f) for c in C for f in c[2:]], ex.map(read, [f for c in C for f in c[2:]])))
        E = {k: J.heard(x) for k, x in known.items()}
        for kind in ("speech", "singing", "songs"):
            part = [c for c in C if c[1] == kind]
            if part:
                a = np.array([(E[str(t)] @ E[str(r)], E[str(s)] @ E[str(r)]) for _, _, s, r, t in part])
                print(f"{kind:8s} the target himself {a[:, 0].mean():.2f}, the source untouched {a[:, 1].mean():.2f}", flush=True)
        for d in folders:
            line = f"{d.name:44s}"
            for kind in ("speech", "singing", "songs"):
                part = [c for c in C if c[1] == kind and (d / (c[0] + ".wav")).exists()]
                if part:
                    H = [J.heard(x) for x in ex.map(read, [d / (c[0] + ".wav") for c in part])]
                    a = np.array([(h @ E[str(r)], h @ E[str(s)]) for h, (_, _, s, r, _) in zip(H, part)])
                    line += f" {kind} to the target {a[:, 0].mean():.2f} (+- {a[:, 0].std() / len(a) ** 0.5:.2f}), to the source {a[:, 1].mean():.2f} |"
            print(line, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
