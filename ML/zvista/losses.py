"""What counts as an error of an envelope: decibels, where somebody hears them."""
import numpy as np
import torch
import torch.nn.functional as F

from .net import BANDS, weights
from .rep import CENTRES

EDGES = np.concatenate([[0.0], np.sqrt(CENTRES[1:] * CENTRES[:-1]), [22050.0]])
_f = CENTRES
_k = (1 + 2.5119 * (_f / 1500) ** 4) / (1 + (_f / 1500) ** 4) * (_f / 38) ** 4 / (1 + (_f / 38) ** 4)
WIDTH = torch.tensor(np.diff(EDGES) * _k, dtype=torch.float32)


def loudness(y, f0):
    """loudnessOf() of the plug-in, for (…, 160) decibels; f0 in Hz, 0 = unvoiced."""
    w = WIDTH.to(y.device)
    y = y.float()
    p = (torch.exp(0.230258509 * y[..., BANDS:]) * w).sum(-1)
    h = (torch.exp(0.230258509 * y[..., :BANDS]) * w).sum(-1)
    p = p + torch.where(f0 > 0, 0.5 * h / f0.clamp(min=1.0), torch.zeros_like(h))
    return 4.342944819 * torch.log(p.clamp(min=1e-16))


def level(y, f0):
    """The answer at the loudness it is asked for: 0 dB relative to the frame."""
    return y - loudness(y, f0)[..., None]


def pitch_of(perf):
    return torch.where(perf[..., 0] > 0.5, 200.0 * torch.exp2(perf[..., 2].float()), 0.0)


def soft(d):
    return torch.sqrt(d * d + 1.0) - 1.0  # quadratic below one decibel, linear above


def envelope_loss(answer, q):
    """Mean error in decibels over what is audible, and of the changes from frame to frame."""
    y, v = q["y"].float(), q["perf"][..., 0].float()
    wh, wn, r = weights(q["loud"], q["top"], v, y)
    ok = q["fit"] * q["same"]
    W = torch.cat([(wh * ok)[..., None] * r[..., :BANDS], 0.7 * (wn * ok)[..., None] * r[..., BANDS:]], -1) * q["seen"][:, None]
    d = level(answer.float(), pitch_of(q["perf"])) - y
    each = (W * soft(d)).sum((1, 2)) / W.sum((1, 2)).clamp(min=1.0)
    W2 = torch.minimum(W[:, 1:], W[:, :-1])
    move = (W2 * soft(d[:, 1:] - d[:, :-1])).sum((1, 2)) / W2.sum((1, 2)).clamp(min=1.0)
    return each, move


def contrast(voices, samples, each):
    """A sample of a voice is nearer to its own reference than to the others of the batch. samples: `each` of every voice, in order."""
    a, b = F.normalize(voices.float(), dim=1), F.normalize(samples.float(), dim=1)
    return F.cross_entropy(b @ a.T / 0.2, torch.arange(len(b), device=b.device) // each)
