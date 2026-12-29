"""How much of the past RMVPE needs to hear the pitch of a chunk (the two sizes of the plug-in): as live_pitch.py, with windows of so many frames of 10 ms.

    python tools/live_pitch_short.py        (inside ML/; 1 GB on the card, a minute)"""
import sys, time; sys.path.insert(0, "."); import numpy as np
from zvista import data, exam, rmvpe

ROW = data.HOP * 16000 / data.FS


def main():
    R = rmvpe.load(); C = [c for k, n in (("speech", 5), ("acted", 7), ("songs", 6)) for c in exam.subjects([k])[k][:n]]; T = {}
    for c in C:
        x = exam.low(exam.read(c[2])); f, s = rmvpe.track(R, x); on = rmvpe.sung(f, s) > 0; n = int(len(x) / ROW)
        for C_, A in ((24, 12), (12, 8)):
            for window in (224, 160, 128, 96, 64):
                g, q = np.zeros(len(f)), np.zeros(len(f))
                for k in range(0, n, C_):
                    end = min(len(x), int((k + C_ + A) * ROW)); a = max(0, end - (window - 1) * 160) // 160 * 160; p = np.zeros((window - 1) * 160, np.float32); p[: end - a] = x[a:end][: len(p)]; h, w = rmvpe.track(R, p); u, v = int(np.ceil(k * ROW / 160)), min(len(f), int(np.ceil((k + C_) * ROW / 160))); i = np.clip(np.arange(u, v) - a // 160, 0, len(h) - 1); g[u:v], q[u:v] = h[i], w[i]
                b = q > 0.03; both = on & b & (g > 0); d = np.abs(12 * np.log2(np.maximum(g[both], 1) / f[both])); T.setdefault((c[1] == "songs", C_, window), []).append((100 * (d > 0.5).mean(), 100 * (d > 11).mean(), 100 * (on != (rmvpe.sung(g, q) > 0)).mean()))
    for song in (False, True):
        for C_ in (24, 12): print("songs " if song else "speech", f"chunks of {C_}: wrong / octave / voice   " + "   ".join(f"{w} frames: " + "/".join(f"{v:.1f}" for v in np.mean(T[song, C_, w], 0)) for w in (224, 160, 128, 96, 64)))


if __name__ == "__main__": t = time.time(); main(); print(f"{time.time() - t:.0f} s")
