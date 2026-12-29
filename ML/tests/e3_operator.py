"""Before any training: what closed formulas can do with frozen content vectors.
Rule 5: error of the target's envelopes against seconds of reference, for a mean offset, least squares, and a shrunk operator.
Rule 1: which content leaks the voice of the source (parallel sentences of VCTK, aligned in time)."""
import sys, time
sys.path.insert(0, "ML")
import numpy as np, torch
from zvista import data
torch.cuda.set_per_process_memory_fraction(0.7)
D = "cuda"
FLOOR = -75.0
import os
DIM = int(os.environ.get("DIM", 256))

def frames(P, i, feat):
    """content, performance, target, weights of a recording"""
    x = torch.from_numpy(P.on_frames(i, feat)).to(D)
    p = torch.from_numpy(np.asarray(P.slice("perf", i), np.float32)).to(D)
    e = torch.from_numpy(np.asarray(P.slice("env", i), np.float32)).to(D)
    return x, p, e

def speaker_stats(P, ids):
    p = np.concatenate([np.asarray(P.slice("perf", i)) for i in ids])
    v = p[:, 0] > 0
    lf = np.log2(p[v, 0])
    loud = p[:, 4]
    return dict(mu=np.median(lf), sd=max(0.08, np.std(lf)), top=np.quantile(loud, 0.95))

def design(x, p, st):
    v = (p[:, 0] > 0).float()
    z = torch.where(p[:, 0] > 0, (torch.log2(p[:, 0].clamp(min=1)) - st["mu"]) / st["sd"], 0).clamp(-3, 3)
    l = ((p[:, 4] - st["top"]) / 10).clamp(-5, 1)
    perf = torch.stack([v, z, z * z, l, l * l, v * l, z * l], 1)
    return torch.cat([x, perf], 1)

def target(p, e):
    y = (e - p[:, 4:5]).clamp(min=FLOOR)
    w = (p[:, 4] > p[:, 4].max() - 45).float()
    v = (p[:, 0] > 0).float()
    return y, w * v, w  # harmonic part counts in voiced frames only

def gather(P, ids, feat, st, proj):
    X, Y, WH, WN = [], [], [], []
    for i in ids:
        x, p, e = frames(P, i, feat)
        y, wh, wn = target(p, e)
        X.append(design(proj(x), p, st)); Y.append(y); WH.append(wh); WN.append(wn)
    return torch.cat(X), torch.cat(Y), torch.cat(WH), torch.cat(WN)

def solve(X, Y, w, W0, lam):
    """argmin sum w |y - X W|^2 + lam |W - W0|^2 with a free mean (weights of the columns are not equal: x is whitened)"""
    s = w.sum().clamp(min=1)
    mx, my = (w[:, None] * X).sum(0) / s, (w[:, None] * Y).sum(0) / s
    Xc = (X - mx) * w[:, None].sqrt(); Yc = (Y - my) * w[:, None].sqrt()
    A = Xc.T @ Xc + lam * torch.eye(X.shape[1], device=D)
    W = torch.linalg.solve(A, Xc.T @ Yc + lam * W0)
    return W, my - mx @ W

def err(Yh, Y, w):
    b = slice(0, 72)  # to 12 kHz
    d = (Yh.clamp(min=FLOOR) - Y)[:, b]
    return float(((d ** 2).mean(1) * w).sum() / w.sum())

def main(feat):
    P, Q = data.Pool("quick_train"), data.Pool("quick_test")
    # whitened principal axes of the content of many speakers
    C = torch.zeros(768, 768, device=D, dtype=torch.float64); m = torch.zeros(768, device=D, dtype=torch.float64); n = 0
    means = []
    for s, ids in P.speakers.items():
        x = torch.from_numpy(np.concatenate([P.on_frames(i, feat)[::4] for i in ids[:12]])).to(D).double()
        means.append(x.mean(0)); C += x.T @ x; m += x.sum(0); n += len(x)
    m /= n; C = C / n - torch.outer(m, m)
    val, vec = torch.linalg.eigh(C)
    U = vec[:, -DIM:] / val[-DIM:].sqrt()
    M = torch.stack(means) - m
    res = {}
    for clean in ("raw", "mean", "erased"):
        if clean == "erased":  # LEACE on the speaker means: whiten, project their directions out, go back
            w2, v2 = torch.linalg.eigh(C); W = v2 @ torch.diag(w2.clamp(min=1e-6 * w2.max()).rsqrt()) @ v2.T; Wi = v2 @ torch.diag(w2.clamp(min=1e-6 * w2.max()).sqrt()) @ v2.T
            _, s_, vt = torch.linalg.svd(M @ W, full_matrices=False)
            B = vt[:64]
            E = torch.eye(768, device=D, dtype=torch.float64) - W @ B.T @ B @ Wi
        def proj_for(P_, ids):
            if clean == "mean":
                mu = torch.from_numpy(np.concatenate([P_.on_frames(i, feat)[::4] for i in ids])).to(D).double().mean(0)
                return lambda x: ((x.double() - mu) @ U).float()
            if clean == "erased":
                return lambda x: ((x.double() - m) @ E @ U).float()
            return lambda x: ((x.double() - m) @ U).float()
        # speaker-independent operator
        K = DIM + 7
        stat = {}
        for part in (0, 1):
            stat[part] = [torch.zeros(K, K, device=D, dtype=torch.float64), torch.zeros(K, 80, device=D, dtype=torch.float64)]
        for s, ids in P.speakers.items():
            X, Y, wh, wn = gather(P, ids[:20], feat, speaker_stats(P, ids), proj_for(P, ids[:20]))
            for part, w in ((0, wh), (1, wn)):
                y = Y[:, 80 * part: 80 * part + 80]
                k = w.sum()
                if k < 50: continue
                mx, my = (w[:, None] * X).sum(0) / k, (w[:, None] * y).sum(0) / k
                Xc = ((X - mx) * w[:, None].sqrt()).double(); Yc = ((y - my) * w[:, None].sqrt()).double()
                stat[part][0] += Xc.T @ Xc / k; stat[part][1] += Xc.T @ Yc / k
        W0 = [torch.linalg.solve(stat[p][0] + 1e-3 * len(P.speakers) * torch.eye(K, device=D), stat[p][1]).float() for p in (0, 1)]
        curve = {}
        conv = []
        sp = sorted(Q.speakers)
        tests, refs, ops = {}, {}, {}
        for s in sp:
            ids = Q.speakers[s]
            par = [i for i in ids if int(Q.items[i]["path"].split("_")[1]) <= 24]
            ref = [i for i in ids if i not in par]
            st = speaker_stats(Q, ref)
            pj = proj_for(Q, ref)
            tests[s] = (par, st, pj)
            Xt, Yt, wh, wn = gather(Q, par, feat, st, pj)
            Xr, Yr, rh, rn = gather(Q, ref, feat, st, pj)
            loud = torch.nonzero(rn > 0)[:, 0]
            for sec in (5, 10, 30, 60, 180):
                k = loud[: int(sec * 86.13)]
                for part, wt, wr in ((0, wh, rh), (1, wn, rn)):
                    y, yr = Yt[:, 80 * part: 80 * part + 80], Yr[k][:, 80 * part: 80 * part + 80]
                    for name, lam, w0 in (("offset", 1e9, W0[part]), ("least squares", 30.0, 0 * W0[part]), ("shrunk 100", 100.0, W0[part]), ("shrunk 300", 300.0, W0[part]), ("shrunk 1000", 1000.0, W0[part]), ("shrunk 3000", 3000.0, W0[part])):
                        W, b = solve(Xr[k], yr, wr[k], w0, lam)
                        curve.setdefault((name, sec, part), []).append(err(Xt @ W + b, y, wt))
                        if sec == 60 and name == "shrunk 300":
                            ops.setdefault(s, []).append((W, b))
        res[clean] = curve
        # conversion: sentence of A with the operator of B, against B's own reading of it
        tot = []
        for a, bb in zip(sp, sp[1:] + sp[:1]):
            pa, sta, pja = tests[a]; pb, stb, _ = tests[bb]
            byb = {Q.items[i]["path"].split("_")[1]: i for i in pb}
            for i in pa[:10]:
                j = byb.get(Q.items[i]["path"].split("_")[1])
                if j is None: continue
                xa, ppa, ea = frames(Q, i, feat); xb, ppb, eb = frames(Q, j, feat)
                path = align(xa, xb)
                ya, _, wa = target(ppa, ea); yb, _, wb = target(ppb, eb)
                yh = torch.cat([design(pja(xa), ppa, sta) @ ops[bb][p][0] + ops[bb][p][1] for p in (0, 1)], 1)
                both = (ppa[path[0], 0] > 0) & (ppb[path[1], 0] > 0) & (wa[path[0]] > 0) & (wb[path[1]] > 0)
                w = both.float()
                H = lambda z: z[:, :80]
                tot.append([err(H(yh)[path[0]], H(yb)[path[1]], w), err(H(yh)[path[0]], H(ya)[path[0]], w), err(H(ya)[path[0]], H(yb)[path[1]], w)])
        conv = np.sqrt(np.mean(tot, 0))
        print(f"\n{feat} / {clean}: conversion A->B, harmonic envelope, dB: to the real B {conv[0]:.2f}, to A {conv[1]:.2f} (A against B {conv[2]:.2f})")
        for part, what in ((0, "harmonics"), (1, "noise")):
            print("  " + what)
            for name in ("offset", "least squares", "shrunk 100", "shrunk 300", "shrunk 1000", "shrunk 3000"):
                print(f"    {name:14s}" + "  ".join(f"{sec:3d} s {np.sqrt(np.mean(curve[(name, sec, part)])):5.2f}" for sec in (5, 10, 30, 60, 180)))

def align(a, b):
    """Dynamic time warping on the content (cosine), indices of both"""
    a = torch.nn.functional.normalize(a - a.mean(0), dim=1); b = torch.nn.functional.normalize(b - b.mean(0), dim=1)
    c = (1 - a @ b.T).cpu().numpy()
    n, m = c.shape
    D_ = np.full((n + 1, m + 1), np.inf); D_[0, 0] = 0
    for s in range(2, n + m + 1):  # along the anti-diagonals
        i = np.arange(max(1, s - m), min(n, s - 1) + 1); j = s - i
        D_[i, j] = c[i - 1, j - 1] + np.minimum(np.minimum(D_[i - 1, j], D_[i, j - 1]), D_[i - 1, j - 1])
    i, j, out = n, m, []
    while i > 0 and j > 0:
        out.append((i - 1, j - 1))
        k = np.argmin([D_[i - 1, j - 1], D_[i - 1, j], D_[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j) if k == 1 else (i, j - 1))
    out = np.array(out[::-1])
    return torch.from_numpy(out[:, 0]).to(D), torch.from_numpy(out[:, 1]).to(D)

if __name__ == "__main__":
    t = time.time()
    for f in sys.argv[1:]:
        main(f)
    print(f"{time.time() - t:.0f} s")
