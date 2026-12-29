"""The words of a recording in the body of somebody else, without any sound being made: the engine's own conversion (core, operator, transport over
bands and time) on the frames of the caches, for a whole batch on the card. A Listener that is given these and has to report the same
words cannot learn who speaks; a core that is given what the Listener makes of them learns to do without it
(docs/machine_learning/training.md)."""
import hashlib, time

import numpy as np
import torch
import torch.nn.functional as F

from . import data, judge, voice
from .losses import EDGES, level
from .net import BANDS, FLOORS, cosines
from .rep import CENTRES

CALM = 75.0  # RepAnalyzer: a band of the plain spectrum reaches at least so many hertz to both sides


def plain_of(h, n, f0, partials=48, low=44):
    """The third spectrum of the analyser, from the other two: power per hertz in dB seen through a fixed window of 1024 samples. h, n (.., 80) in dB,
    f0 (..) in Hz, 0 = unvoiced. Under 2.5 kHz the partials stand apart from each other: there they are counted one by one."""
    d = h.device
    e = torch.as_tensor(EDGES, device=d, dtype=torch.float32); c = torch.as_tensor(CENTRES, device=d, dtype=torch.float32)
    lo, hi = torch.minimum(e[:-1], c - CALM).clamp(min=0), torch.maximum(e[1:], c + CALM).clamp(max=22050)
    v = f0 > 0
    f = f0.clamp(min=40.0)
    p = 0.5 * torch.exp(0.230258509 * h) / f[..., None]
    k = torch.arange(1, partials + 1, device=d, dtype=torch.float32)
    at = f[..., None] * k                                                      # (.., K)
    i = torch.searchsorted(c, at.contiguous()).clamp(1, BANDS - 1)
    x = ((at - c[i - 1]) / (c[i] - c[i - 1])).clamp(0, 1)
    a = 0.5 * torch.exp(0.230258509 * (h.gather(-1, i - 1) * (1 - x) + h.gather(-1, i) * x))
    s = 0.61 * 44100 / 1024 * 2 ** 0.5                                         # width of the window's main lobe
    part = 0.5 * (torch.erf((hi[:low] - at[..., None]) / s) - torch.erf((lo[:low] - at[..., None]) / s))
    one = (a[..., None] * part).sum(-2) / (hi - lo)[:low]
    whole = at[..., -1:] > hi[:low]                                            # where all partials of the band are among those counted
    p = torch.cat([torch.where(whole, one, p[..., :low]), p[..., low:]], -1)
    return 4.342944819 * torch.log(torch.exp(0.230258509 * n) + p * v[..., None] + 1e-20)


class Disguise:
    """A crowd of voices that anybody's words can be put into."""
    def __init__(self, run, corpus, seconds=40, device="cuda"):
        """run: a core with its Finish (runs/<run>/net.pt), trained on the hearing that `corpus` carries. The voices are those of the corpus."""
        from .net import CORE_REACH, FINENESS, Core
        from .train import RUNS
        s = torch.load(RUNS / run / "net.pt", map_location=device, weights_only=True)
        self.m = Core(d=s["shape"]["d"], features=s["shape"]["features"], ahead=CORE_REACH[s["shape"]["reach"]]).to(device).eval().requires_grad_(False)
        self.m.load_state_dict(s["net"])
        self.f, self.D = voice.Finish.of(s["finish"], device), cosines(device)
        self.f.amount = 0.0  # the operator is enough for a disguise
        key = hashlib.sha256(("|".join(corpus.names) + str(corpus.ear) + str(seconds) + str((RUNS / run / "net.pt").stat().st_mtime_ns)).encode()).hexdigest()[:12]
        file = RUNS / run / f"crowd_{key}.pt"
        if not file.exists():
            t0, rows = time.time(), []
            rng = np.random.default_rng(5)
            for name in corpus.names:
                left, parts, seen = int(seconds * 86.13), [], []
                for i in rng.permutation(corpus.speakers[name]):
                    if left < 40:
                        break
                    n = min(corpus.items[i]["n"], left, 860); left -= n
                    parts.append(corpus.cut(int(i), int(rng.integers(0, corpus.items[i]["n"] - n + 1)), n)); seen.append(corpus.items[i]["seen"])
                r = judge.tensors([np.concatenate([p[k] for p in parts]) for k in range(4)], corpus.normal[name], np.minimum.reduce(seen), device)
                v = voice.Voice(self.m, self.f, r)
                n = v.op.shape[1]
                W = v.op[0].clone(); W[:-1] += self.m.base.weight.T; W[-1] += self.m.base.bias  # y = phi W, the constant last
                W = torch.cat([W[:, sl] @ self.f.bands[k] for k, (sl, _) in enumerate(voice.PARTS)], 1)
                W[-1] += v.middle - torch.cat([v.middle[sl] @ self.f.bands[k] for k, (sl, _) in enumerate(voice.PARTS)])
                rows.append((v.g[0].cpu(), W.half().cpu(), v.middle.cpu(), corpus.normal[name].mu))
            torch.save(dict(g=torch.stack([r[0] for r in rows]), W=torch.stack([r[1] for r in rows]), middle=torch.stack([r[2] for r in rows]), mu=torch.tensor([r[3] for r in rows])), file)
            print(f"a crowd of {len(rows)} voices in {time.time() - t0:.0f} s", flush=True)
        z = torch.load(file, map_location=device, weights_only=True)
        self.g, self.W, self.middle, self.mu = z["g"], z["W"], z["middle"], z["mu"]
        self.taps = torch.cat([self.f.time[0], self.f.time[1]]).flip(-1)[:, None]

    def draw(self, own, gen=None):
        """Somebody else for every voice of a batch."""
        k = torch.randint(0, len(self.g) - 1, own.shape, device=own.device, generator=gen)
        return k + (k >= own).long()

    @torch.no_grad()
    def __call__(self, content, perf, loud, who, own_mu, lift=None):
        """content (B, T, 256), perf (B, T, 8) as the core hears them, loud (B, T) dB; who: voices of the crowd; own_mu: middle pitch of those who
        speak (log2 Hz); lift: octaves on top. Returns the three spectra (B, T, 240) in dB and the pitch in Hz as the analyser would have measured
        them if they had said it."""
        p = perf.clone()
        up = self.mu[who] - own_mu + (0 if lift is None else lift)
        p[..., 2] += p[..., 0] * up[:, None]
        g = self.g[who]
        with torch.autocast(content.device.type, torch.float16):
            phi = self.m.phi(content, p, g)
        y = torch.baddbmm(self.W[who][:, -1:].float(), phi, self.W[who][:, :-1].float())
        d = y - self.middle[who][:, None]
        c = torch.cat([d[..., s] @ self.D.T for s, _ in voice.PARTS], -1).transpose(1, 2)
        c = F.conv1d(F.pad(c, (voice.TAPS - 1, 0), mode="replicate"), self.taps, groups=len(self.taps)).transpose(1, 2)
        y = self.middle[who][:, None] + torch.cat([c[..., s] @ self.D for s, _ in voice.PARTS], -1)
        f0 = torch.where(p[..., 0] > 0.5, 200.0 * torch.exp2(p[..., 2]), 0.0)
        y = torch.maximum(level(y, f0), torch.as_tensor(FLOORS, device=y.device)) + loud[..., None]
        h = torch.where(f0[..., None] > 0, y[..., :BANDS], -160.0)
        return torch.cat([h, y[..., BANDS:], plain_of(h, y[..., BANDS:], f0)], -1), f0
