"""From the most likely answer to an answer that could be true.

The core and the operator tell the conditional mean of the target's envelopes. No other answer is nearer to the truth, but the means of a
voice are not distributed like the voice: too little movement, colours that nobody has. Among all answers whose distribution is that of
the voice, the nearest to the truth is the optimal transport of the mean onto that distribution (Freirich, Michaeli, Meir, "A theory of
the distortion-perception tradeoff in Wasserstein space", 2021), and every point between the two is optimal for its amount of truth and of
life. For Gaussians the transport is a matrix:
    T = A^-1/2 (A^1/2 B A^1/2)^1/2 A^-1/2,    A, B: covariances of the answers and of the voice.
B is what a voice does in its reference, A what the operator of that voice answers when others speak. The matrices of different voices
turn out to be nearly the same: they undo what the network takes away, not what a voice is. So one matrix, the mean over voices that
the network has not learnt from, serves everybody, needs no more of a reference than the operator does, and becomes a part of the
operator when a voice is made (docs/mathematics/transport.md)."""
import torch

from .net import BANDS

PARTS = ((slice(0, BANDS), "wh"), (slice(BANDS, 2 * BANDS), "wn"))


def gauss(x, w):
    """Weighted mean and covariance of frames (T, n)."""
    w = w / w.sum().clamp(min=1e-6)
    m = (x * w[:, None]).sum(0)
    d = x - m
    return m, (d * w[:, None]).T @ d


def root(S, power=0.5):
    v, u = torch.linalg.eigh(S)
    return (u * v.clamp(min=1e-6) ** power) @ u.T


def monge(A, B, hold=0.05):
    """The linear map that carries N(0, A) to N(0, B) with the least movement; both are held at a round Gaussian of `hold` times their size."""
    A, B = A.double(), B.double()
    I = torch.eye(len(A), device=A.device, dtype=A.dtype)
    A, B = A + hold * A.trace() / len(A) * I, B + hold * B.trace() / len(B) * I
    a, b = root(A), root(A, -0.5)
    return (b @ root(a @ B @ a) @ b).float()
