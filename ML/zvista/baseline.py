"""What can be had without a network: the operator of a voice on fixed features of the content, everything in closed form. A trained core has
to be clearly better than this, not only better than nothing."""
import numpy as np
import torch

from . import judge
from .net import BANDS


def expand(c, p):
    v = p[..., :1]
    return torch.cat([c, p, p[..., 1:4] ** 2, c[..., :48] * v, c[..., :24] * p[..., 2:3], c[..., :24] * p[..., 3:4], torch.ones_like(v)], -1)

def learn(c, frames=700):
    rng = np.random.default_rng(0)
    X, Y, W, S = [], [], [], []
    for k, n in enumerate(c.names):
        got = 0
        for i in rng.permutation(c.speakers[n]):
            m = min(c.items[i]["n"], 250)
            a, p, y, l = c.cut(int(i), 0, m)
            d = judge.tensors((a, p, y, l), c.normal[n], c.items[i]["seen"], "cuda")
            X.append(expand(d["content"], d["perf"])[0]); Y.append(d["y"][0]); W.append(torch.stack([d["wh"][0], d["wn"][0]], 1)); S.append(torch.full((m,), k, device="cuda"))
            got += m
            if got > frames: break
    X, Y, W, S = torch.cat(X).double(), torch.cat(Y).double(), torch.cat(W).double(), torch.cat(S)
    out = []
    for part in (0, 1):
        w, y = W[:, part], Y[:, BANDS * part: BANDS * (part + 1)]
        A = (X * w[:, None]).T @ X
        B = torch.linalg.solve(A + 30 * torch.eye(len(A), device="cuda"), (X * w[:, None]).T @ y)
        # spread of the speakers around the common map, per feature: what the prior may allow
        r = y - X @ B
        D = []
        for k in range(len(c.names)):
            m = (S == k) & (w > 0.3)
            if m.sum() > 150:
                x = X[m]; D.append(torch.linalg.solve(x.T @ x + 100 * torch.eye(x.shape[1], device="cuda"), x.T @ r[m]))
        var = torch.stack(D).square().mean((0, 2))
        noise = float((r.square() * w[:, None]).sum() / w.sum() / BANDS)
        out.append((B, noise / var.clamp(min=1e-7)))
    return out

def converter(maps, hold):
    def convert(ref, q):
        xr, xq = expand(ref["content"], ref["perf"])[0].double(), expand(q["content"], q["perf"])[0].double()
        y = []
        for part, (B, lam) in enumerate(maps):
            w = ref["wn" if part else "wh"][0].double()
            r = ref["y"][0, :, BANDS * part: BANDS * (part + 1)].double() - xr @ B
            D = torch.linalg.solve((xr * w[:, None]).T @ xr + hold * torch.diag(lam), (xr * w[:, None]).T @ r)
            y.append(xq @ (B + D))
        return torch.cat(y, -1).float()[None]
    return convert
