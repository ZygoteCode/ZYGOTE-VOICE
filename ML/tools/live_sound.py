"""How much of the past and of the future a vocoder has to see when it sings a moment at a time.

    python tools/live_sound.py        (inside ML/; 2 GB on the card, two minutes)

Nine recordings through BigVGAN as a whole, and in chunks of 14 rows (163 ms) with so many rows of the past and of the future; a chunk passes into the next one over one row, as in live.Stream. dB: how far
the difference lies under the sound, over all of it and in the worst chunk that sounds; NISQA of both."""
import sys, time; sys.path.insert(0, "."); import numpy as np, torch
from zvista import data, exam, opinion, vocoder

HOP, STEP, W = data.HOP, 14, np.sin(np.linspace(0, np.pi / 2, data.HOP)) ** 2
WAYS = [tuple(int(n) for n in w.split(",")) for w in (sys.argv[1] if len(sys.argv) > 1 else "24,8 14,8 14,4 10,4 8,4 8,2 6,4 6,2 4,2 8,1").split()]  # rows of the past and of the future


@torch.inference_mode()
def main():
    G, mel, N = vocoder.load("bigvgan"), vocoder.Mel().cuda(), opinion.Opinion(); C = [c for k in ("speech", "acted", "songs") for c in exam.subjects([k])[k][:3]]; T = {}
    def sound(m):
        with torch.autocast("cuda", torch.float16): return G(m).float().reshape(-1).cpu().numpy()
    for c in C:
        x = exam.read(c[2]); m = mel(torch.from_numpy(np.ascontiguousarray(x, np.float32)).cuda()[None]); n = m.shape[2] // STEP * STEP; m = m[:, :, :n]; whole = sound(m); T.setdefault("whole", []).append((0, 0, N(whole)[1]))
        for past, ahead in WAYS:
            out, tail = np.zeros(n * HOP, np.float32), None; worst = []
            for k in range(0, n, STEP):
                a, b = max(0, k - past), min(n, k + STEP + ahead); y = sound(m[:, :, a:b])[(k - a) * HOP:]; s = y[: STEP * HOP].copy()
                if tail is not None: s[:HOP] = tail * (1 - W) + s[:HOP] * W
                tail = y[STEP * HOP: (STEP + 1) * HOP] if len(y) >= (STEP + 1) * HOP else None; q = whole[k * HOP: (k + STEP) * HOP]; out[k * HOP: (k + STEP) * HOP] = s; p = np.square(q).mean(); worst.append((p, 10 * np.log10(np.square(s - q).mean() / (p + 1e-12) + 1e-12)))
            p = np.array(worst); loud = p[:, 0] > p[:, 0].max() * 1e-3; T.setdefault((past, ahead), []).append((10 * np.log10(np.square(out - whole).sum() / np.square(whole).sum() + 1e-12), p[loud, 1].max(), N(out)[1]))
    for k, v in T.items(): v = np.array(v, float).mean(0); print(f"{'whole' if k == 'whole' else f'past {k[0]:2d}, ahead {k[1]:2d}':20s} difference {v[0]:6.1f} dB, worst chunk {v[1]:6.1f} dB, NISQA {v[2]:.2f}")


if __name__ == "__main__": t = time.time(); main(); print(f"{time.time() - t:.0f} s")
