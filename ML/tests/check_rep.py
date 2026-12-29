"""Known envelopes in, analysis out: errors of the harmonic / noise split on synthetic voices (steady, vibrato, glide)."""
import sys, time
sys.path.insert(0, "ML")
import numpy as np
from zvista import rep, synth

rng = np.random.default_rng(1)
def curve(seed, tilt, lo, hi):
    r = np.random.default_rng(seed)
    b = np.arange(rep.BANDS)
    y = -20 + tilt * np.log2(np.maximum(rep.CENTRES, 200) / 200)
    for _ in range(5):
        y = y + r.uniform(4, 14) * np.exp(-0.5 * ((b - r.uniform(5, 55)) / r.uniform(2, 5)) ** 2)
    return np.clip(y, lo, hi)

length = rep.HOP * 86
T = rep.frames_of(length)
tt = np.arange(T) * rep.HOP / rep.FS
for name, f0 in {
    "110 steady": np.full(T, 110.0), "220 steady": np.full(T, 220.0), "440 steady": np.full(T, 440.0), "880 steady": np.full(T, 880.0),
    "220 vibrato 6 Hz 100 ct": 220 * 2 ** (100 / 1200 * np.sin(2 * np.pi * 6 * tt)),
    "440 vibrato 6 Hz 100 ct": 440 * 2 ** (100 / 1200 * np.sin(2 * np.pi * 6 * tt)),
    "150 glide 2 oct/s": 150 * 2 ** (2 * np.clip(tt, 0, 1))}.items():
    H = np.tile(curve(3, -6, -100, 0), (T, 1)); 
    for hnr in (25, 5):
        N = H - 10 * np.log10(np.median(f0)) - hnr  # power per hertz against the power of a harmonic
        x = synth.render(H, N, f0, length)
        slope = np.gradient(np.log2(f0), rep.HOP / rep.FS)
        t0 = time.time()
        Ha, Na = rep.analyse(x, f0, slope)
        dt = time.time() - t0
        m = slice(8, T - 8)
        good = (rep.CENTRES > np.max(f0)) & (rep.CENTRES < 16000)
        eh = Ha[m][:, good] - H[m][:, good]
        # noise is random: its level is judged as power over time
        en = 10 * np.log10(np.mean(10 ** (Na[m][:, good] / 10), axis=0)) - N[0][good]
        print(f"{name:26s} HNR {hnr:3d}  H bias {np.mean(eh):+5.2f} rms {np.sqrt(np.mean(eh**2)):5.2f} dB   N bias {np.mean(en):+5.2f} rms {np.sqrt(np.mean(en**2)):5.2f} dB   {dt/ (length/rep.FS):.2f} s per s")
