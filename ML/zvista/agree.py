"""What several runs of tune.py that began with the same network, each with a chance of its own, agree on:

    python -m zvista.agree <new run> <start> <run> <run> ..        (inside ML/, on the processor, a minute; "published" is the network as it comes; <start>:<run> for one with a start of its own)

Two pilots of forty minutes from the same start go in directions that agree by 0.24 (cosine over all weights): a quarter of what a run changes is learnt, three quarters are the
chance of its lessons and of its steps. The mean of three runs leaves a third of that chance in. Here it goes direction by direction:

    D_k = W_k - W_0                         what run k has changed in a table of weights
    M_k = mean of D_j over j other than k   what the others have changed = U S V^T
    c_i = u_i^T D_k v_i                     how much of their direction i is found again in run k, which has had no part in choosing it
    W   = W_0 + mean over k of  U diag(c) V^T

c_i needs no knob: along a direction that is chance it is nought on average, along one that is learnt it is what has been learnt. The c_i are made smooth and falling, as the strength of the
directions is. Vectors are too small for directions: they are multiplied by the share that the runs agree on."""
import sys

import numpy as np
import torch

from . import seedvc


def falling(c):
    """The falling course that is nearest to c (isotonic, pooled neighbours), never below nought"""
    v, w = [], []
    for x in c.tolist():
        v.append(x); w.append(1)
        while len(v) > 1 and v[-2] < v[-1]: a, b = v.pop(), w.pop(); v[-1] = (v[-1] * w[-1] + a * b) / (w[-1] + b); w[-1] += b
    return torch.tensor([x for x, n in zip(v, w) for _ in range(n)]).clamp(min=0)


def agreed(D):
    """D: what every run has changed in one table, all of one shape -> what they agree on"""
    K, mean = len(D), sum(D) / len(D)
    if mean.dim() < 2 or min(mean.shape[0], mean[0].numel()) < 16:
        s = sum(float((D[i] * D[j]).sum()) for i in range(K) for j in range(K) if i != j) / (K * (K - 1)); return mean * max(0.0, min(1.0, s / max(1e-30, float(mean.square().sum()))))
    F, out = [d.flatten(1) for d in D], 0
    for k in range(K):
        U, _, V = torch.linalg.svd((sum(F) - F[k]) / (K - 1), full_matrices=False); out = out + U * falling((U * (F[k] @ V.T)).sum(0)) @ V
    return (out / K).view_as(mean)


def main(new, start, runs):
    """runs: each a name, or <its own start>:<name> if it did not begin with `start`"""
    ours = {k: {n: v.detach().float() for n, v in net.named_parameters()} for k, net in zip(("walker", "guide"), seedvc.load("cpu"))}; held = {}
    def get(r): return ours if r == "published" else held.setdefault(r, torch.load(seedvc.kept(r), map_location="cpu", weights_only=True))
    P = [(r.split(":") if ":" in r else (start, r)) for r in runs]; S, out, was, left = get(start), {}, 0.0, 0.0
    for k in ours:
        out[k] = {}
        for n in dict.fromkeys(n for _, r in P for n in get(r)[k]):
            D = [get(r)[k][n].float() - get(b)[k][n].float() for b, r in P if n in get(b)[k] and n in get(r)[k]]
            if n not in S[k] or len(D) < 2: D = [get(r)[k][n].float() for _, r in P if n in get(r)[k]] + ([S[k][n].float()] if n in S[k] else []); out[k][n] = (sum(D) / len(D)).half(); continue  # a window that the start did not have
            a = agreed(D); was += float((sum(D) / len(D)).square().sum()); left += float(a.square().sum()); out[k][n] = (S[k][n].float() + a).half()
    d = seedvc.kept(new); d.parent.mkdir(parents=True, exist_ok=True); torch.save(out, d); print(f"{d}: from {len(runs)} runs; of what their mean had changed {100 * (left / was) ** 0.5:.0f} % is left")


if __name__ == "__main__":
    torch.set_num_threads(3); main(sys.argv[1], sys.argv[2], sys.argv[3:])
