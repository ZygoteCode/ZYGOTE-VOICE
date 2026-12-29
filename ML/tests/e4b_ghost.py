"""Where do the wrong frames of a moved pitch come from: the old pitch still sounding in the rest, or something else?"""
import sys, subprocess, tempfile
sys.path.insert(0, "ML"); sys.path.insert(0, "ML/tests")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf
from zvista import audio, data, rep
import e1_ceiling

def one(c):
    kind, path, start = c
    x = data.load_clean(str(path), 4, start)[0]; x = x / np.abs(x).max() * 0.5
    with tempfile.TemporaryDirectory() as d:
        a, b = d + "/a.wav", d + "/b.wav"
        sf.write(a, x, 44100, subtype="FLOAT")
        rows = []
        for s in (-2, 5):
            subprocess.run([str(data.LAB), "convert", a, b, "--low", "60", "--high", "600", "--semitones", str(s)], check=True)
            y = sf.read(b)[0]
            t0, f0, v0, c0 = audio.track(x, lo=40, hi=1500); t1, f1, v1, c1 = audio.track(y, lo=40, hi=1500)
            n = min(len(f0), len(f1)); f0, f1, v0, v1 = f0[:n], f1[:n], v0[:n], v1[:n]
            m = (v0 > 0) & (v1 > 0)
            e = 1200 * np.log2(f1[m] / f0[m]) - 100 * s
            bad = np.abs(e) > 50
            steep = np.abs(np.gradient(np.log2(np.maximum(f0, 1)), 0.0025))[m]
            lev = c0["level_db"][:n][m] - np.quantile(c0["level_db"], 0.98)
            edge = np.convolve(v0 == 0, np.ones(17), "same")[m] > 0
            rows.append([100 * bad.mean(), 100 * np.mean(np.abs(e + 100 * s) < 40), 100 * np.mean((np.abs(np.abs(e) - 1200) < 60)), np.median(steep[bad]) if bad.any() else 0, np.median(steep[~bad]), np.median(lev[bad]) if bad.any() else 0, np.median(lev[~bad]), 100 * edge[bad].mean() if bad.any() else 0, 100 * edge.mean(), np.median(f0[m][bad]) if bad.any() else 0])
    return kind, path.stem[:16], rows

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, [c for c in e1_ceiling.cases() if c[0] != "singing"]))
    print("wrong % | old pitch heard % | octave % | slope wrong/right (oct/s) | level wrong/right dB | near an edge wrong/all % | f0 of wrong")
    for k, n, rows in R:
        for s, r in zip((-2, 5), rows):
            print(f"{k:8s}{n:17s}{s:+d}  {r[0]:5.1f} | {r[1]:5.1f} | {r[2]:4.1f} | {r[3]:5.2f} {r[4]:5.2f} | {r[5]:5.1f} {r[6]:5.1f} | {r[7]:3.0f} {r[8]:3.0f} | {r[9]:.0f}")
