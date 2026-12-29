"""The analysis of the plug-in against the reference in Python, on a real recording, and its speed."""
import sys, time, subprocess, os
sys.path.insert(0, "ML")
import numpy as np, soundfile as sf
from zvista import audio, rep
S = sys.argv[1]
f = sorted((audio.SPEECH / "vctk/p226").glob("*.flac"))[10]
x = audio.hum_free(audio.load(f)); x = x / np.abs(x).max() * 0.5
sf.write(S + "/c.wav", x, 44100, subtype="FLOAT")
open(S + "/list.txt", "w").write(f"{S}/c.wav|{S}/c.npy|60|1100\n")
t0 = time.time(); subprocess.run([str(audio.ROOT / "build/release-dsp/Tools/zvoice_lab.exe"), "analyse", S + "/list.txt"], check=True); dt = time.time() - t0
c = np.load(S + "/c.npy")
print("frames", c.shape, "speed", round(len(x) / 44100 / dt, 1), "x real time, one thread; voiced", round(float((c[:, 0] > 0).mean()), 3))
H, N = rep.analyse(x, c[:, 0].astype(float), c[:, 1].astype(float), c[:, 2].astype(float))
v = c[:, 0] > 0
loud = c[:, 4] > c[:, 4].max() - 40
for name, a, b, m in (("harmonic", H, c[:, 5:85], v & loud), ("noise voiced", N, c[:, 85:], v & loud), ("noise unvoiced", N, c[:, 85:], ~v & loud)):
    d = np.abs(np.maximum(a[m], -110) - np.maximum(b[m], -110))
    print(f"{name:15s} median {np.median(d):.3f} dB, 95 % {np.quantile(d, 0.95):.3f}, worst {d.max():.2f}, over {m.sum()} frames")
