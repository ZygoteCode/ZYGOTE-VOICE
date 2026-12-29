"""The networks of Z-VISTA that are ours.

Core: content + performance + identity -> the target's envelopes. A speaker is not a vector but a linear operator: the answer of a
Bayesian regression from learnt features to the envelopes of the reference (docs/mathematics/identity_operator.md). The regression is
solved in closed form inside the network, in training as in the plug-in, so the features are learnt for exactly that purpose: a few
seconds of an unknown voice have to be enough, an hour has to be better."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BANDS, CONTENT, PERF = 80, 256, 8
# dB under the loudness of the frame below which nothing is heard: levels of partials, and densities of noise per hertz. At equal power a
# density reads 10 log10 (2 f0) lower than a partial: about 25 dB.
FLOOR = (-75.0, -100.0)
FLOORS = np.repeat(np.float32(FLOOR), BANDS)
# Frames of the future that every block may look at, for the three qualities of the plug-in (11.6 ms each).
CORE_REACH = {"studio": (3,) * 8, "balanced": (1, 1, 1, 1, 1, 1, 0, 0), "live": (0,) * 8}
# Groups of band cosines, from coarse colours to the finest grain: how much a reference is to be trusted is not the same for all of them.
FINENESS = ((0, 8), (8, 24), (24, BANDS))
EAR_REACH = {"studio": (3,) * 10, "balanced": (2, 2, 1, 1, 1, 1, 0, 0, 0, 0), "live": (1, 1, 0, 0, 0, 0, 0, 0, 0, 0)}


def cosines(device=None):
    """Orthonormal cosines over the bands, one in every row, the coarsest first."""
    k, b = torch.arange(BANDS, device=device, dtype=torch.float32), torch.arange(BANDS, device=device, dtype=torch.float32)
    D = torch.cos(torch.pi * k[:, None] * (b + 0.5) / BANDS)
    return D / D.norm(dim=1, keepdim=True)


class Norm(nn.Module):
    """Root mean square normalisation: no mean, no surprise on silence."""
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            # Only the sum of the squares needs full precision; nothing of that size is kept for the way back.
            n = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
            r = torch.rsqrt(n.square() / x.shape[-1] + 1e-5)
            return x * r.to(x.dtype) * self.g.to(x.dtype)


class Block(nn.Module):
    """One look over time (depthwise, `ahead` frames into the future), one look over the channels, steered by the voice."""
    def __init__(self, d, kernel=7, ahead=3, steer=0, wide=3):
        super().__init__()
        self.kernel, self.ahead = kernel, ahead
        self.time = nn.Parameter(torch.randn(d, 1, kernel) * 0.5 / kernel ** 0.5)
        self.norm = Norm(d)
        self.up, self.down = nn.Linear(d, wide * d), nn.Linear(wide * d, d)
        self.scale = nn.Parameter(torch.full((d,), 0.2))
        self.steer = nn.Linear(steer, 2 * d) if steer else None
        if steer:
            nn.init.zeros_(self.steer.weight); nn.init.zeros_(self.steer.bias)

    def forward(self, x, s=None):  # x: (B, T, d)
        y = F.pad(x.transpose(1, 2), (self.kernel - 1 - self.ahead, self.ahead))
        y = self.norm(F.conv1d(y, self.time.to(y.dtype), groups=y.shape[1]).transpose(1, 2))
        if self.steer is not None and s is not None:
            a, b = self.steer(s)[:, None].chunk(2, -1)
            y = y * (1 + a) + b
        return x + self.down(F.gelu(self.up(y), approximate="tanh")) * self.scale


class IdentityEncoder(nn.Module):
    """A vector for what the operator cannot say with little data: the kind of voice."""
    def __init__(self, d=192, out=128):
        super().__init__()
        self.enter = nn.Linear(2 * BANDS + PERF + CONTENT, d)
        self.blocks = nn.ModuleList(Block(d, 5, 2) for _ in range(3))
        self.look = nn.Linear(d, 4)
        self.leave = nn.Linear(8 * d, out)
        # Without this all voices keep nearly the same vector for a long time. Its figures become part of `leave` when the network is exported.
        self.even = nn.BatchNorm1d(out, affine=False, momentum=0.03)

    def forward(self, y, perf, content, mask):
        x = self.enter(torch.cat([y / 20, perf, content * 0.5], -1))
        for b in self.blocks:
            x = b(x)
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            a = self.look.float()(x).masked_fill(mask[..., None] < 0.5, -1e4).softmax(1)          # (B, T, 4)
            m = torch.einsum("btk,btd->bkd", a, x)
            v = torch.einsum("btk,btd->bkd", a, x.square()) - m.square()
            g = self.even(self.leave.float()(torch.cat([m, (v.clamp(min=0) + 1e-4).sqrt()], -1).flatten(1)))
            return g * torch.rsqrt(g.square().mean(-1, keepdim=True) + 1e-5)


class Core(nn.Module):
    def __init__(self, d=256, blocks=8, features=160, ahead=(3, 3, 3, 3, 3, 3, 3, 3), voice=128):
        super().__init__()
        assert len(ahead) == blocks
        self.identity = IdentityEncoder(out=voice)
        self.content = nn.Linear(CONTENT, d)
        self.perf = nn.Sequential(nn.Linear(PERF, 64), nn.GELU(approximate="tanh"), nn.Linear(64, d))
        self.blocks = nn.ModuleList(Block(d, 7, a, voice) for a in ahead)
        self.norm = Norm(d)
        self.features = nn.Linear(d, features)
        self.base = nn.Linear(features, 2 * BANDS)
        nn.init.constant_(self.base.bias[:BANDS], -20.0); nn.init.constant_(self.base.bias[BANDS:], -45.0)
        # How strongly each feature is held at the common voice: harmonics and noise apart, and every fineness of the bands; the last feature is
        # the constant.
        self.hold = nn.Parameter(torch.full((2, len(FINENESS), features + 1), 6.0))
        self.register_buffer("D", cosines(), persistent=False)
        self.lookahead = sum(ahead)

    def phi(self, content, perf, g):
        x = self.content(content) + self.perf(perf)
        for b in self.blocks:
            x = b(x, g)
        return self.features(self.norm(x)).float()

    @staticmethod
    def extend(phi):
        return torch.cat([phi, torch.ones_like(phi[..., :1])], -1)

    def adapt(self, phi, y, wh, wn, seen=None):
        """The operator of a voice: (B, features + 1, 160), the difference to the common one. seen: (B, 160), 0 where the reference
        has no such band (telephone, old codec): there the common operator speaks alone."""
        with torch.autocast(phi.device.type, enabled=False):
            x = self.extend(phi.float())
            r = y.float() - self.base.float()(phi.float())
            out = []
            for part, w in ((0, wh), (1, wn)):
                xw = x * w.float()[..., None]
                a = (xw.transpose(1, 2) @ x)[:, None] + torch.diag_embed(self.hold[part].float().exp())  # (B, finenesses, n, n)
                b = xw.transpose(1, 2) @ (r[..., BANDS * part: BANDS * (part + 1)] @ self.D.T)
                L = torch.linalg.cholesky(a)
                out.append(torch.cat([torch.cholesky_solve(b[..., lo:hi], L[:, k]) for k, (lo, hi) in enumerate(FINENESS)], -1) @ self.D)
            out = torch.cat(out, -1)
            return out if seen is None else out * seen[:, None].float()

    def answer(self, phi, operator=None):
        with torch.autocast(phi.device.type, enabled=False):
            y = self.base.float()(phi)
            return y if operator is None else y + self.extend(phi) @ operator

    def forward(self, ref, query):
        """ref, query: dicts of content, perf, y (ref only), wh, wn. Returns the answer with and without the operator, and the voice vector."""
        g = self.identity(ref["y"], ref["perf"], ref["content"], ref["wn"])
        pr, pq = self.phi(ref["content"], ref["perf"], g), self.phi(query["content"], query["perf"], g)
        op = self.adapt(pr, ref["y"], ref["wh"], ref["wn"], ref.get("seen"))
        return self.answer(pq, op), self.answer(pq), g


def weights(loud, top, voiced, y):
    """Who is heard: (B, T) for harmonics and noise, and (B, T, 160) for the bands."""
    a = torch.sigmoid((loud - top + 42) / 4)
    r = ((y - torch.as_tensor(FLOORS, device=y.device) - 17) / 25).clamp(0.05, 1.0)
    return a * voiced, a, r


class Listener(nn.Module):
    """Hears what is said: the content vectors of the teacher from the analysis that the plug-in makes anyway. While it learns, the voices
    it hears are stretched, filtered and covered in noise, but the words it has to report stay those of the teacher: what depends on
    the body of the speaker cannot be learnt."""
    INPUT = 3 * BANDS + 4

    def __init__(self, d=320, ahead=(1, 1, 1, 0, 0, 0, 0, 0, 0, 0)):
        super().__init__()
        self.enter = nn.Linear(self.INPUT, d)
        self.blocks = nn.ModuleList(Block(d, 7, a) for a in ahead)
        self.norm = Norm(d)
        self.leave = nn.Linear(d, CONTENT)
        self.lookahead = sum(ahead)

    @staticmethod
    def see(env, perf, top):
        """env (…, 240): harmonic, noise, plain in dB; perf (…, 5) as in the cache; top: loudness of the loud frames."""
        l = perf[..., 4:5]
        v = (perf[..., :1] > 0).to(env.dtype)
        h = ((env[..., :BANDS] - l).clamp(min=FLOOR[0]) + 35) / 20 * v
        rest = ((env[..., BANDS:] - l).clamp(min=FLOOR[1]) + 60) / 18
        lf = torch.log2(perf[..., :1].clamp(min=50.0) / 200.0) * v
        return torch.cat([h, rest, v, lf, perf[..., 3:4], ((l - top) / 12).clamp(-6, 1.5)], -1)

    def forward(self, x):
        x = self.enter(x)
        for b in self.blocks:
            x = b(x)
        return self.leave(self.norm(x)).float()


def shortened(state, before, after, prefix="blocks"):
    """The weights of a trained network as a start for the same network with less patience: every filter over time keeps its taps at their places in time,
    and what it wanted to hear later than it may now is taken from the last frame that it does hear. before, after: frames of the future of every
    block (EAR_REACH, CORE_REACH, REACH of the restorer)."""
    out = dict(state)
    for b, (a, c) in enumerate(zip(before, after)):
        key = f"{prefix}.{b}.time"
        w = state[key]
        assert c <= a, "only less patience"
        K, new = w.shape[-1], torch.zeros_like(w)
        new[..., a - c:] = w[..., : K - (a - c)]              # tap k looks at the frame k - (K - 1 - ahead)
        new[..., K - 1] += w[..., K - (a - c):].sum(-1)
        out[key] = new
    return out
