"""What does a conversion have that a real voice has not? Finished sound, analysed again like any recording and held against real sentences of the same
targets. Voiced, loud frames:
  flutter   change of direction of the envelope from frame to frame (second difference, dB), by region: a voice glides, a wrong answer trembles
  ripple    fine structure over the bands (cosines 24 to 79, dB): resonances that no throat has
  clear     partials over breath (dB), by region: too clear in the highs is a buzz
  peaky     how much of the sound of a period lies in one moment (kurtosis of 1-4 and 4-9 kHz): pulses without the dispersion of a room and a throat
   python -m tests.e64_metal name=<folder of wavs> ...    (inside ML/)"""
import subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from zvista import data, hear
from zvista.rep import CENTRES

LOW, MID, HIGH = (CENTRES > 200) & (CENTRES < 1000), (CENTRES >= 1000) & (CENTRES < 4000), (CENTRES >= 4000) & (CENTRES < 9000)
k, b = np.arange(80), np.arange(80)
D = np.cos(np.pi * k[:, None] * (b + 0.5) / 80); D /= np.linalg.norm(D, axis=1, keepdims=True)


def tracks(files, lo=60, hi=600):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d).as_posix()
        Path(d + "/l.txt").write_text("\n".join(f"{f}|{d}/{i}.npy|{lo}|{hi}" for i, f in enumerate(files)), encoding="utf-8")
        subprocess.run([str(data.LAB), "analyse", d + "/l.txt", "6"], check=True, capture_output=True)
        return [np.load(f"{d}/{i}.npy") for i in range(len(files))]


def describe(a, x):
    f, l, h, n = a[:, 0], a[:, 4], a[:, 5:85], a[:, 85:165]
    good = (f > 0) & (l > np.quantile(l, 0.95) - 20)
    run = good & np.roll(good, 1) & np.roll(good, -1); run[[0, -1]] = False
    step = np.abs(np.log2(np.maximum(np.roll(f, -1), 1) / np.maximum(np.roll(f, 1), 1))) < 0.04  # the pitch stands nearly still
    t = np.flatnonzero(run & step)
    y = np.maximum(h - l[:, None], -75); z = np.maximum(n - l[:, None], -100)
    dd = lambda v: v[t - 1] - 2 * v[t] + v[t + 1]
    c = y[good] @ D.T
    out = [np.sqrt(np.mean(dd(y)[:, r] ** 2)) for r in (LOW, MID, HIGH)] + [np.sqrt(np.mean(dd(z)[:, r] ** 2)) for r in (MID, HIGH)]
    out += [np.sqrt(np.mean(c[:, 24:] ** 2)), np.sqrt(np.mean((c - c.mean(0))[:, 24:] ** 2))]
    out += [np.mean((h - n)[good][:, r] - 10 * np.log10(f[good])[:, None]) for r in (LOW, MID, HIGH)]
    for lo, hi in ((1000, 4000), (4000, 9000)):
        w = sosfiltfilt(butter(4, (lo, hi), "band", fs=data.FS, output="sos"), x)
        q = []
        for i in np.flatnonzero(good)[::3]:
            s = w[i * 512: i * 512 + 1024]
            if len(s) == 1024: q.append(np.mean(s ** 4) / (np.mean(s ** 2) ** 2 + 1e-20))
        out.append(np.median(q))
    return out


NAMES = ("flutter <1k", "1-4k", "4-9k", "breath 1-4k", "4-9k", "ripple", "moving", "clear <1k", "1-4k", "4-9k", "peaky 1-4k", "4-9k")


def main(*sets):
    C = [c for c in hear.cases(30.0) if c[1] == "speech"]
    groups = {"targets, real": [c[4] for c in C], "sources, real": [c[2] for c in C]}
    for s in sets:
        n, d = s.split("=", 1)
        groups[n] = [Path(d) / (c[0] + ".wav") for c in C]
    print(f"{'':22s}" + "".join(f"{n:>13s}" for n in NAMES))
    for n, files in groups.items():
        files = [f for f in files if Path(f).exists()]
        R = np.array([describe(a, sf.read(f, dtype="float32")[0]) for a, f in zip(tracks(files), files)])
        print(f"{n:22s}" + "".join(f"{v:13.2f}" for v in R.mean(0)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
