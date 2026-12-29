"""How far a mood carries a voice above its usual pitch.

Speech goes to the usual pitch of the wanted person. But of one phrase only its own middle pitch is known, and joy speaks 5 semitones above the usual, surprise 4, fear 4, anger 2: whoever
brings the middle of the phrase to the usual pitch of the other one takes the mood away. How high somebody usually speaks can be told from the 192 numbers that say who he is
(CAMPPlus), by ridge regression, for people never heard 2.5 semitones off:

    usual = w . print + c            r = 12 (middle pitch - usual)            above = r r / (r + 1) semitones, and nothing under it

A small rise is believed by half, a large one nearly whole; downwards nothing is, because moods hardly ever lower a voice. Until 26 December 2026 two semitones were taken off for safety: that
left 63 % of what a mood lifts a voice by, and anger came out calm. Now 92 % (and 94 % for the six actors of EMOVO, who are in none of it); of 949 people, held out by fifths, the error in moods
falls from 2.6 to 2.3 semitones and in calm speech rises from 1.3 to 1.5. Whisper's numbers and the shape of the pitch added nothing to the print.

    python -m zvista.height          learns w and c from calm speech and acted moods -> exports/height.npz, Source/Large/Height.inc        (inside ML/; on the processor, five minutes)"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import data

WHERE, PRINTS, TABLE = data.audio.ROOT / "ML/exports/height.npz", data.CACHE / "height_prints.npz", data.audio.ROOT / "Source/Large/Height.inc"
SURE = 1.0  # semitones: a rise of so much is believed by half


def believed(r): r = np.maximum(r, 0.0); return r * r / (r + SURE)


def gather(count=2800, seconds=5):
    """Recordings of people whose usual pitch is known from their calm ones: the print, and the middle pitch in this one and as a rule (octaves over 1 Hz)."""
    import torch
    from . import seedvc
    torch.set_num_threads(3); V = seedvc.Voice("cpu"); rng = np.random.default_rng(1); R, t0 = [], time.time()
    for c, most in (("vctk", 3), ("librivox", 1), ("aishell3", 2), ("tsp", 3), ("emozionalmente", 8)):
        P, by = np.load(data.CACHE / c / "perf.npy", mmap_mode="r"), {}
        for r in json.loads((data.CACHE / c / "index.json").read_text()):
            f = np.asarray(P[r["at"]: r["at"] + min(r["n"], 3000)]); v = f[(f[:, 0] > 50) & (f[:, 3] > 0.8), 0]
            if len(v) > 40: by.setdefault(r["speaker"], []).append((r, float(np.log2(np.median(v)))))
        for w, v in by.items():
            calm = [m for r, m in v if r.get("emotion", "neutrality") == "neutrality"]
            if calm and (c != "emozionalmente" or len(calm) > 1): R += [(f"{c}/{w}", r.get("emotion", ""), r["path"], m, float(np.median(calm))) for r, m in [v[int(k)] for k in rng.permutation(len(v))[:most]]]
    rng.shuffle(R); R = R[:count]
    def sound(r):
        try: x = data.load_clean(r[2], seconds + 1.0, 30.0 if r[0].startswith("librivox") else 0.0); return None if x is None else seedvc.to16k(x[0], data.FS).astype(np.float32)[: seconds * 16000]
        except Exception: return None
    X, K = [], []
    with ThreadPoolExecutor(4) as ex:
        for r, x in zip(R, ex.map(sound, R)):
            if x is not None and len(x) >= 16000: X.append(V(x)[0].numpy()); K.append((r[0], r[1], r[3], r[4]))
    np.savez(PRINTS, x=np.array(X), who=np.array([k[0] for k in K]), mood=np.array([k[1] for k in K]), middle=np.array([k[2] for k in K], float), usual=np.array([k[3] for k in K], float)); print(len(X), "prints", f"{time.time() - t0:.0f} s")


def ridge(X, y, l=300.0):
    m, s = X.mean(0), X.std(0) + 1e-9; Z = (X - m) / s; b = np.linalg.solve(Z.T @ Z + l * np.eye(X.shape[1]), Z.T @ (y - y.mean())) / s; return b, float(y.mean() - m @ b)


def learn():
    if not PRINTS.exists(): gather()
    z = np.load(PRINTS); X, W, mood, m, u = z["x"].astype(float), z["who"], z["mood"], z["middle"], z["usual"]; P = np.unique(W); fold = dict(zip(P, np.random.default_rng(0).permutation(len(P)) % 5)); F = np.array([fold[w] for w in W]); g = np.zeros(len(X)); calm = np.isin(mood, ("", "neutrality"))
    for f in range(5): w, c = ridge(X[F != f], u[F != f]); g[F == f] = X[F == f] @ w + c
    o, y = 12 * (m - u), believed(12 * (m - g)); rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    print(f"{len(X)} recordings of {len(P)} people; the usual pitch is {12 * rms(g - u):.1f} semitones off; above it, error without and with the guess: calm {rms(o[calm]):.2f} -> {rms((y - o)[calm]):.2f}, moods {rms(o[~calm]):.2f} -> {rms((y - o)[~calm]):.2f}")
    w, c = ridge(X, u); np.savez(WHERE, w=w, c=c, mean=X.mean(0)); rows = [", ".join(f"{v:.8g}f" for v in w[k: k + 8]) for k in range(0, 192, 8)]
    TABLE.write_text("// The usual pitch of a voice (octaves over 1 Hz) from the 192 numbers that say who it is: ML/zvista/height.py\nconstexpr std::array<float, 192> kUsual {\n    " + ",\n    ".join(rows) + f"\n}};\nconstexpr double kUsualAt = {c:.8g}, kSure = {SURE};\n", encoding="utf-8", newline="\n"); print("written to", WHERE.name, TABLE.name)


class Height:
    def __init__(self): z = np.load(WHERE); self.w, self.c = z["w"], float(z["c"])

    def __call__(self, print_, hz):
        """Octaves above the usual pitch. print_: the 192 numbers of this recording; hz: its pitch, 0 where there is none."""
        v = np.asarray(hz); v = v[v > 1]; return 0.0 if len(v) < 20 else float(believed(12 * (float(np.log2(np.median(v))) - float(np.asarray(print_, float).reshape(-1) @ self.w + self.c)))) / 12


if __name__ == "__main__":
    learn()
