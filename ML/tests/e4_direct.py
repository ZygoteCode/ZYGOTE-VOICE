"""The direct synthesis on real voices: nothing lost without a conversion, pitch and clearness when the pitch moves."""
import sys, subprocess, tempfile, os
sys.path.insert(0, "ML"); sys.path.insert(0, "ML/tests")
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np, soundfile as sf
from zvista import audio, data, measure
import e1_ceiling

def one(c):
    kind, path, start = c
    x = data.load_clean(str(path), 4, start)[0]
    x = x / np.abs(x).max() * 0.5
    out = [kind, path.stem[:24]]
    with tempfile.TemporaryDirectory() as d:
        a, b = d + "/a.wav", d + "/b.wav"
        sf.write(a, x, 44100, subtype="FLOAT")
        rng = ["--low", "55", "--high", "1100"] if kind == "singing" else ["--low", "60", "--high", "600"]
        run = lambda *o: (subprocess.run([str(data.LAB), "convert", a, b, *rng, *o], check=True), sf.read(b, dtype="float64")[0])[1]
        y = run()
        out.append(20 * np.log10(np.sqrt(np.mean((y - x) ** 2) / np.mean(x ** 2)) + 1e-12))
        t, f, v, tab = audio.track(x, lo=float(rng[1]), hi=float(rng[3]))
        lab = lambda z: audio.track(z, lo=40, hi=1500)
        t0, f0, v0, c0 = lab(x)
        for s in (-5, -2, 2, 5, 9):
            y = run("--semitones", str(s))
            t1, f1, v1, c1 = lab(y)
            n = min(len(v0), len(v1)); loud = c0["level_db"][:n] > np.quantile(c0["level_db"], 0.98) - 30  # hum in the pauses is no voice
            both = (v0[:n] > 0) & (v1[:n] > 0) & loud
            cents = 1200 * np.log2(f1[:n][both] / f0[:n][both]) - 100 * s
            out += [np.median(np.abs(cents)), np.mean(np.abs(cents) > 50) * 100, 100 * (1 - both.sum() / (v0[:n] * loud).sum()), 100 * np.mean(c1["periodicity"][:n][both] - c0["periodicity"][:n][both])]
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, e1_ceiling.cases()))
    print("null conversion, error in dB (float rounding is about -100):", " ".join(f"{r[2]:.0f}" for r in R))
    for i, s in enumerate((-5, -2, 2, 5, 9)):
        for k in ("speech", "italian", "singing"):
            a = np.mean([r[3 + 4 * i: 7 + 4 * i] for r in R if r[0] == k], axis=0)
            print(f"{s:+d} semitones {k:8s} median pitch error {a[0]:5.2f} ct, wrong {a[1]:4.1f} %, voicing lost {a[2]:+5.1f} %, periodicity {a[3]:+5.1f} points")
