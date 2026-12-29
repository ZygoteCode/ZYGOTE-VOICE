"""The mean of the weights of several runs of tune.py that began with the same network: python -m zvista.mean <new run> <run> <run> ..        (inside ML/, on the processor, seconds)

On people that nobody has learnt from, the mean has made fewer errors than every single run so far, and in the exam it has taken the best of both (docs/validation/results.md, 33). What only the first one has, a window, stays as it is."""
import sys

import torch

from . import seedvc


def mean(new, runs):
    S = [torch.load(seedvc.kept(r), map_location="cpu", weights_only=True) for r in runs]; d = seedvc.kept(new); d.parent.mkdir(parents=True, exist_ok=True)
    from .tune import terms; terms(new, *runs); torch.save({k: {n: (sum(v) / len(v)).half() if (v := [s[k][n].float() for s in S if n in s[k]]) else None for n in S[0][k]} for k in S[0]}, d); print(d, "from", len(S))


if __name__ == "__main__":
    mean(sys.argv[1], sys.argv[2:])
