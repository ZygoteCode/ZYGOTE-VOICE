"""Settings of the engine before the outside judge.   python -m tests.e44_engine <models> <kind> name="settings" ...   (inside ML/)"""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf

from zvista import data, ecapa, hear
from zvista.measure import to16k


def main(models, kind, *trials):
    J, C = ecapa.Judge(), [c for c in hear.cases(30.0) if c[1] == kind]
    read = lambda f: to16k(sf.read(f, dtype="float32")[0], data.FS).astype(np.float32)
    with ThreadPoolExecutor(6) as ex:
        E = dict(zip([str(f) for c in C for f in c[2:4]], map(J.heard, ex.map(read, [f for c in C for f in c[2:4]]))))
        first = None
        for t in trials:
            name, settings = t.split("=", 1)
            d = hear.OUT / f"engine_{name}"; d.mkdir(parents=True, exist_ok=True)
            lines = [f"{s}|{d / (n + '.wav')}|{r}|{60 if k == 'speech' else 65}|{600 if k == 'speech' else 1100}|quality=2;{settings}" for n, k, s, r, _ in C]
            (d / "jobs.txt").write_text("\n".join(lines), encoding="utf-8")
            t0 = time.time()
            p = subprocess.run([str(data.LAB), "perform", str(Path(models).resolve()), str(d / "jobs.txt"), "6"], capture_output=True, text=True)
            assert p.returncode == 0, p.stderr[-400:]
            H = [J.heard(x) for x in ex.map(read, [d / (c[0] + ".wav") for c in C])]
            a = np.array([(h @ E[str(r)], h @ E[str(s)]) for h, (_, _, s, r, _) in zip(H, C)])
            first = a if first is None else first
            e = (a - first)[:, 0].std() / len(a) ** 0.5
            print(f"{name:28s} like the target {a[:, 0].mean():.3f} (+- {e:.3f} against the first), like the source {a[:, 1].mean():.3f}   {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
