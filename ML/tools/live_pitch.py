"""How well the pitch is heard when nothing of what comes can be heard.

    python tools/live_pitch.py        (inside ML/; 1 GB on the card, a minute)

Speech, acted Italian and songs of the exam. What RMVPE says of the whole recording counts as right. Then RMVPE and AstraF0 hear only up to the present and `ahead` rows (11.6 ms) further, in chunks of 14 rows;
of what they say only the chunk counts.  wrong: of a hundred moments with a pitch those that are more than half a semitone off; octave: more than eleven semitones; voice: moments that one of the two thinks sung
and the other does not."""
import sys, time; sys.path.insert(0, "."); import numpy as np
from zvista import astra, data, exam, rmvpe

ROW = data.HOP * 16000 / data.FS


def main():
    R, A = rmvpe.load(), astra.load(); C = [c for k, n in (("speech", 5), ("acted", 7), ("songs", 6)) for c in exam.subjects([k])[k][:n]]; T = {}
    ways = dict(RMVPE=lambda x: rmvpe.track(R, x), Astra=lambda x: astra.track(A, x)); least = dict(RMVPE=0.03, Astra=0.06)
    for c in C:
        x = exam.low(exam.read(c[2])); f, s = rmvpe.track(R, x); on = rmvpe.sung(f, s) > 0; n = int(len(x) / ROW)
        def mark(name, g, q): m = min(len(g), len(f)); a, b = on[:m], q[:m] > least[name]; both = a & b & (g[:m] > 0); d = np.abs(12 * np.log2(np.maximum(g[:m][both], 1) / f[:m][both])); T.setdefault((c[1] in ("songs",), name, ahead), []).append((100 * (d > 0.5).mean(), 100 * (d > 11).mean(), 100 * (a != b).mean()))
        for name, way in ways.items():
            ahead = "whole"; mark(name, *way(x))
            for ahead in (0, 2, 4, 8, 14):
                g, q = np.zeros(len(f)), np.zeros(len(f))
                for k in range(0, n, 14):
                    end = min(len(x), int((k + 14 + ahead) * ROW)); a = max(0, end - 32000) // 160 * 160; h, p = way(x[a:end]); u, v = int(np.ceil(k * ROW / 160)), min(len(f), int(np.ceil((k + 14) * ROW / 160))); i = np.clip(np.arange(u, v) - a // 160, 0, len(h) - 1); g[u:v], q[u:v] = h[i], p[i]
                mark(name, g, q)
    for song in (False, True):
        print("songs" if song else "speech", "  wrong / octave / voice, of a hundred")
        for name in ways: print(f"  {name:6s} " + "   ".join(f"{a if isinstance(a, str) else f'{a * 11.6:.0f} ms'}: " + "/".join(f"{v:.1f}" for v in np.mean(T[song, name, a], 0)) for a in ("whole", 14, 8, 4, 2, 0)))


if __name__ == "__main__": t = time.time(); main(); print(f"{time.time() - t:.0f} s")
