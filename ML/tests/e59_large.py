"""The engine for files (every sound made anew by BigVGAN) against the light one, finished sound of the plug-in's own code.
   python -m tests.e59_large <models> <kind> <card> <cases> name="settings" ...   (inside ML/)      name ending in ! : the large one only"""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf

from zvista import data, ears, hear
from zvista.measure import to16k


def main(models, kind, card, count, *trials):
    C = [c for c in hear.cases(30.0) if c[1] == kind][: int(count)]
    todo = []
    for t in trials:
        name, settings = t.split("=", 1)
        for large in (False, True) if not name.endswith("!") else (True,):
            d = hear.OUT / f"files_{name.rstrip('!')}_{'large' if large else 'light'}"; d.mkdir(parents=True, exist_ok=True)
            (d / "jobs.txt").write_text("\n".join(f"{s}|{d / (n + '.wav')}|{r}|{60 if k == 'speech' else 65}|{600 if k == 'speech' else 1100}|quality=2;{settings}" for n, k, s, r, _ in C), encoding="utf-8")
            t0 = time.time()
            p = subprocess.run([str(data.LAB), "perform", str(Path(models).resolve()), str(d / "jobs.txt"), "6"] + ([str(data.audio.ROOT / "ML/data/large"), card] if large else []), capture_output=True, text=True)
            assert p.returncode == 0, p.stderr[-600:]
            todo.append((f"{name}, {'large' if large else 'light'}", d, time.time() - t0))
    E = ears.Ears(); E.background(hear.common(kind))
    read = lambda f: to16k(sf.read(f, dtype="float32")[0], data.FS).astype(np.float32)
    with ThreadPoolExecutor(6) as ex:
        S, R, T = ([(E.heard(x), x) for x in ex.map(read, [c[i] for c in C])] for i in (2, 3, 4))
        print("the target himself " + " / ".join(f"{v:.3f}" for v in np.mean([E.alike(t[0], r[0]) for t, r in zip(T, R)], 0)))
        for name, d, spent in todo:
            X = list(ex.map(read, [d / (c[0] + ".wav") for c in C]))
            H = [E.heard(x) for x in X]
            a, b = (np.mean([E.alike(h, o[0]) for h, o in zip(H, O)], 0) for O in (R, S))
            w = np.mean([E.words(s[1], x) / E.words(s[1], t[1]) for s, x, t in zip(S, X, T)])
            print(f"{name:28s} like the target {' / '.join(f'{v:.3f}' for v in a)}, like the source {' / '.join(f'{v:.3f}' for v in b)}, words moved {w:.2f}   {spent:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
