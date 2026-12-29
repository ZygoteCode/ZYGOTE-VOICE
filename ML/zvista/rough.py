"""From pitch and envelopes to the spectrogram that BigVGAN reads, in closed form and on the card: what the Maker starts from (maker.py). Nothing is learnt here.

A partial of amplitude A stands in the magnitudes of the transform as 512 A times the window's own shape; breath of S per hertz as the mean of a Rayleigh law. Both
go through the mel filters: for the partials that is a table over the pitch, for the breath one number a band."""
import math

import numpy as np
import torch
from torch import nn

from . import data
from .rep import CENTRES
from .vocoder import Mel

LOOK = 128


class Rough(nn.Module):
    LOW, HIGH, STEPS = 45.0, 1400.0, 1024

    def __init__(self):
        super().__init__()
        bank = Mel().bank; hz = torch.arange(1025) * data.FS / 2048
        f = self.LOW * (self.HIGH / self.LOW) ** (torch.arange(self.STEPS) / (self.STEPS - 1)); k = hz[None] / f[:, None]; comb = 0
        for near in (torch.floor(k), torch.floor(k) + 1):
            d = ((k - near) * f[:, None] / (data.FS / 2048)).abs().clamp(min=1e-4)
            w = torch.where((d - 1).abs() < 1e-3, torch.full_like(d, 0.5), (torch.sinc(d) / (1 - d ** 2)).abs()); w = torch.where(d < 2, w, torch.zeros_like(w))
            comb = comb + torch.where(near >= 1, w, torch.zeros_like(w)) ** 2
        self.register_buffer("comb", 512 * (bank @ comb.sqrt().T).T)                      # (pitches, 128): partials of amplitude one
        self.register_buffer("wind", bank.sum(1) * math.sqrt(math.pi / 4 * data.FS / 2 * 3 * 2048 / 8))  # breath of one per hertz
        # where the middle of every mel band lies on the axis of our bands
        mid = (bank * hz).sum(1) / bank.sum(1); axis = np.asarray(CENTRES); p = np.clip(np.interp(mid.numpy(), axis, np.arange(len(axis))), 0, len(axis) - 1.001)
        a = torch.from_numpy(p).floor().long(); self.register_buffer("at", a); self.register_buffer("part", (torch.from_numpy(p) - a).float())

    def forward(self, partials, breath, f0):
        """partials, breath (.., 80) in dB, f0 (..) in Hz, 0 without a pitch -> (.., 128)"""
        on = lambda x: x[..., self.at] * (1 - self.part) + x[..., self.at + 1] * self.part
        q = (torch.log(f0.clamp(self.LOW, self.HIGH * 0.9999) / self.LOW) / math.log(self.HIGH / self.LOW) * (self.STEPS - 1)); i = q.floor().long().clamp(max=self.STEPS - 2); u = (q - i)[..., None]
        ln = math.log(10) / 20
        h = (self.comb[i] * (1 - u) + self.comb[i + 1] * u) * torch.exp(ln * on(partials)) * (f0 > 0)[..., None]
        return 0.5 * torch.log((h ** 2 + (self.wind * torch.exp(ln * on(breath))) ** 2).clamp(min=1e-10))


if __name__ == "__main__":
    p = data.Pool("vctk_same"); r = Rough().cuda(); e = []
    for i in range(0, 200, 5):
        env, perf, look = (torch.from_numpy(np.asarray(p.slice(k, i), np.float32)).cuda() for k in ("env", "perf", "look"))
        y = r(env[:, :80], env[:, 80:160], perf[:, 0]); loud = perf[:, 4] > torch.quantile(perf[:, 4], 0.95) - 30; d = 8.686 * (y - look)[loud]
        e.append([d.abs().mean().item(), d.mean().item()] + [d[:, a:b].abs().mean().item() for a, b in ((0, 20), (20, 60), (60, 100), (100, 128))])
    print("against the real spectrogram, dB: mean error %.2f, bias %.2f; by bands %.2f %.2f %.2f %.2f" % tuple(np.mean(e, 0)))
