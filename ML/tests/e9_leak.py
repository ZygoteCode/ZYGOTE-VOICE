"""What still carries the source in a conversion? The same speech with parts of the performance taken away, before the judges.
   python -m tests.e9_leak <folder of .zvn> [lab.exe]   (inside ML/)"""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

from zvista import data, ears, hear

TRIALS = {"as set": "", "no texture": "texture=0", "all of the target": "texture=0;articulation=0;stability=0;breath=0;register=0"}


def main(models, lab=None):
    if lab:
        data.LAB = Path(lab).resolve()
    every = hear.cases
    speech = [c for c in every(30.0) if c[1] == "speech"]
    hear.cases = lambda *a, **k: speech
    P = ears.Pitch()
    from zvista.measure import to16k
    for name, settings in TRIALS.items():
        folder = hear.OUT / ("leak_" + name.replace(" ", "_"))
        rows = hear.judge(models, 2, 30.0, settings, keep=folder)
        hear.show(name, rows)
        more, less = [], []
        for c in speech[:10]:
            a, b = (P(to16k(sf.read(f, dtype="float32")[0], data.FS).astype(np.float32)) for f in (c[2], folder / (c[0] + ".wav")))
            n = min(len(a), len(b)); more.append(np.sum((a[:n] == 0) & (b[:n] > 0)) / np.sum(a > 0)); less.append(np.sum((a[:n] > 0) & (b[:n] == 0)) / np.sum(a > 0))
        print(f"    voice where the source had none {100 * np.mean(more):.1f} %, voice lost {100 * np.mean(less):.1f} %", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else None)
