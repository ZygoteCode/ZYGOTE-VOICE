"""Whose voice is it, told from a ruined recording. The 192 numbers of CAMPPlus change with a telephone, a room, a codec: between a ruined recording and another good one of the same person they are alike
by 0.58, two good ones by 0.78. A linear map from the one to the other, ridge regression in closed form, brings it to 0.72 for recordings that it has not learnt from; good recordings go through it
unharmed. The twin that mends asks it who speaks (seedvc.healed, Source/Large/Heal.inc).

    python tools/heal_print.py gather 1500      ruins recordings of the shelves as the lessons do (tune.spoilt), three minutes on the card -> cache/healprint.npz
    python tools/heal_print.py learn            -> exports/heal.npz and Source/Large/Heal.inc                                     (inside ML/)"""
import sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, ".")
from zvista import data, seedvc, tune

PAIRS, MAP, TABLE = data.CACHE / "healprint.npz", data.audio.ROOT / "ML/exports/heal.npz", data.audio.ROOT / "Source/Large/Heal.inc"
RANK = 64


def gather(count):
    import torch
    V = seedvc.Voice("cuda"); S = {k: tune.Shelf(k, "train") for k in tune.FULL}; w = np.array([tune.SHARE[k] for k in tune.FULL]); w /= w.sum(); t0, B, G, H = time.time(), [], [], []
    def one(i):
        rng = np.random.default_rng((77, i)); a, b = (v.astype(np.float32) / 32768 for v in S[tune.FULL[int(rng.choice(len(w), p=w))]].two(rng, 8 * data.FS, 8 * data.FS)[:2]); return tune.spoilt([a], rng)[0], a, b
    with ThreadPoolExecutor(8) as ex, torch.inference_mode():
        for bad, a, b in (q for u in range(0, count, 32) for q in ex.map(one, range(u, min(count, u + 32)))):  # in portions: the sounds of all would fill the memory
            P = V(torch.stack([tune.rate(torch.from_numpy(np.ascontiguousarray(v)).cuda(), 128000) for v in (bad, a, b)])).cpu().numpy(); B.append(P[0]); G.append(P[1]); H.append(P[2])
    np.savez(PAIRS, bad=np.array(B), good=np.array(G), other=np.array(H)); print(len(B), f"pairs, {time.time() - t0:.0f} s")


def fit(B, G, ridge=300.0, rank=RANK):
    m, s, q = B.mean(0), B.std(0) + 1e-9, G.mean(0); Z = (B - m) / s; W = np.linalg.solve(Z.T @ Z + ridge * np.eye(192), Z.T @ (G - q)); v, e = np.linalg.eigh((Z @ W).T @ (Z @ W)); U = e[:, ::-1][:, :rank]; return W @ U / s[:, None], U.T, q - (m / s) @ W @ U @ U.T  # what it says lies in few directions


def learn():
    z = np.load(PAIRS); B, G, H = z["bad"].astype(float), z["good"].astype(float), z["other"].astype(float); unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True); alike = lambda a, b: float((unit(a) * unit(b)).sum(1).mean()); F = np.arange(len(B)) % 5
    for rank in (16, 32, 64, 192):
        P = np.zeros_like(B)
        for f in range(5): a, b, c = fit(B[F != f], G[F != f], rank=rank); P[F == f] = B[F == f] @ a @ b + c
        print(f"rank {rank:3d}: ruined with another good one of him {alike(B, H):.3f} -> {alike(P, H):.3f}; two good ones {alike(G, H):.3f}")
    a, b, c = fit(B, G); size = 1 + 0.5 * (np.linalg.norm(G, axis=1).mean() / np.linalg.norm(P, axis=1).mean() - 1); np.savez(MAP, w=(a @ b).astype(np.float32), c=c.astype(np.float32), size=np.float32(size)); lines = lambda name, m: f"constexpr std::array<float, {m.size}> {name} {{\n    " + ",\n    ".join(", ".join(f"{v:.4g}f" if "." in f"{v:.4g}" or "e" in f"{v:.4g}" else f"{v:.4g}.0f" for v in m.ravel()[k: k + 16]) for k in range(0, m.size, 16)) + "\n};\n"
    TABLE.write_text(f"// What the 192 numbers that say who somebody is would be from a good recording, told from a ruined one: ML/tools/heal_print.py\nconstexpr std::size_t kHealRank = {RANK};\n" + lines("kHealA", a) + lines("kHealB", b) + lines("kHealC", c) + f"constexpr float kHealSize = {size:.5g}f;\n", encoding="utf-8", newline="\n"); print("written", MAP.name, TABLE.name, f"{TABLE.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__": gather(int(sys.argv[2])) if sys.argv[1] == "gather" else learn()
