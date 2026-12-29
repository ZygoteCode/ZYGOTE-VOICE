"""Is the restorer worth its weights? The same questions for one matrix in closed form (ridge regression from what the network sees to what is missing),
learnt from as many damaged recordings as fit into two minutes, beside a trained run.   python -m tests.e61_linear <run> [batches]   (inside ML/)"""
import sys, time

import torch
from torch import nn

from zvista import restore, train
from zvista.batches import Corpus
from zvista.net import BANDS, weights

POOLS = ("vctk_same", "vctk", "librivox", "aishell3", "tsp", "vocalset", "gtsinger")


class Matrix(nn.Module):
    def __init__(self, W):
        super().__init__()
        self.W = W

    def forward(self, seen, slow):
        y = torch.cat([seen, slow, torch.ones_like(seen[..., :1])], -1).float() @ self.W
        return y, torch.zeros_like(y) + 3.0


def main(run, batches=250):
    pools = tuple(p for p in POOLS if (restore.data.CACHE / p / "bad_env.npy").exists())
    v = restore.Pairs(Corpus(pools, "valid"), 40, 360, 5, 1)
    fixed = [v.next() for _ in range(8)]; v.stop = True
    s = restore.Pairs(Corpus(pools, "train"), 40, 360, 77)
    g = torch.Generator("cuda"); g.manual_seed(77)
    n = 244 + 320 + 1
    A, B = torch.zeros(n, n, dtype=torch.float64, device="cuda"), torch.zeros(n, 2 * BANDS, dtype=torch.float64, device="cuda")
    t0 = time.time()
    with torch.inference_mode():
        for _ in range(int(batches)):
            env, perf, good, gperf, seen, kind = s.next()
            env, perf, good, gperf = restore.worsen(env, perf, good, gperf, g)
            u, slow, came, q = restore.question(env, perf, good, gperf, seen)
            x = torch.cat([u, slow, torch.ones_like(u[..., :1])], -1)
            w = (weights(q["loud"], q["top"], q["perf"][..., 0], q["y"])[1] * q["fit"] * q["same"]).flatten()
            t = (q["y"] + q["lift"][..., None] - came).clamp(-40, 60)
            X, T = x.flatten(0, 1).double(), t.flatten(0, 1).double()
            A += (X * w[:, None]).T @ X; B += (X * w[:, None]).T @ T
        s.stop = True
        W = torch.linalg.solve(A + 1e-3 * A.diagonal().mean() * torch.eye(n, device="cuda"), B).float()
        print(f"one matrix, {time.time() - t0:.0f} s")
        print(restore.show(restore.exam(Matrix(W), fixed)))
        z = torch.load(train.RUNS / run / "net.pt", map_location="cuda", weights_only=True)
        m = restore.Mender(z["shape"]["d"], restore.REACH[z["shape"]["reach"]]).cuda().eval()
        m.load_state_dict(z["net"])
        print(f"{run}, {z['step']} steps")
        print(restore.show(restore.exam(m, fixed)))


if __name__ == "__main__":
    main(*sys.argv[1:])
