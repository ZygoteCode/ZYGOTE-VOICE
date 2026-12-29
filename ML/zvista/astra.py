"""AstraF0 (AstraF0 contributors 2026, github.com/KdaiP/AstraF0, MIT): the pitch of a voice from 1.08 million numbers, a hundredth of RMVPE. For the live engine. Written from the published structure; only the
weights are theirs.

It looks nearly three seconds to both sides; live there is nothing on one of them (tools/live_pitch.py)."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .measure import mel_bank
from .vocoder import PRE

WIDE, BINS, LOW, HIGH = 160, 360, 32.7, 1975.5


class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.norm, self.depthwise_conv = nn.RMSNorm(WIDE), nn.Conv1d(WIDE, WIDE, 31, padding=15, groups=WIDE); self.ffn = nn.ModuleDict({"0": nn.Linear(WIDE, 2 * WIDE), "2": nn.Linear(WIDE, 2 * WIDE), "4": nn.Linear(WIDE, WIDE)})

    def forward(self, x):
        gate = lambda y: (lambda a, b: a * F.silu(b))(*y.chunk(2, -1)); h = self.depthwise_conv(self.norm(x).transpose(1, 2)).transpose(1, 2); return x + self.ffn["4"](gate(self.ffn["2"](gate(self.ffn["0"](h)))))


class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.stem = nn.ModuleDict(dict(conv=nn.Conv2d(1, 8, (5, 3), (2, 1), (2, 1)), proj=nn.Conv1d(8 * 64, WIDE, 1), norm=nn.LayerNorm(WIDE))); self.encoder = nn.ModuleList(Block() for _ in range(4)); self.up = nn.ConvTranspose1d(WIDE, WIDE, 4, 4, groups=WIDE); self.full = nn.ModuleList([Block(), Block(), Block(), nn.LayerNorm(WIDE)]); self.output = nn.Linear(WIDE, BINS)

    def forward(self, mel):
        """(B, 128, frames of 10 ms) -> (B, frames, 360)"""
        s = self.stem; x = s["norm"](s["proj"](F.silu(s["conv"](mel[:, None])).flatten(1, 2)).transpose(1, 2)).transpose(1, 2); n = x.shape[2]; h = F.avg_pool1d(F.pad(x, (0, -n % 4), mode="replicate"), 4).transpose(1, 2)
        for b in self.encoder: h = b(h)
        x = (x + self.up(h.transpose(1, 2))[..., :n]).transpose(1, 2)
        for b in self.full: x = b(x)
        return self.output(x)


BANK, CENTS = None, torch.linspace(1200 * math.log2(LOW / 10), 1200 * math.log2(HIGH / 10), BINS)


def spectrogram(x):
    """(B, samples at 16 kHz) -> (B, 128, 1 + samples / 160), the natural logarithm of the magnitudes of 128 bands from 20 Hz to 8 kHz, the first one centred at time 0"""
    global BANK
    if BANK is None: BANK = torch.tensor(mel_bank(16000, 1024, 128, 20, 8000), dtype=torch.float32)
    s = torch.stft(x, 1024, 160, 1024, torch.hann_window(1024, device=x.device), center=True, pad_mode="reflect", return_complex=True); return (BANK.to(x.device) @ (s.real.square() + s.imag.square() + 1e-6).sqrt()).clamp(min=1e-5).log()


def load(device="cuda"): n = Net(); n.load_state_dict(torch.load(PRE / "astraf0/astraf0.pt", map_location="cpu", weights_only=True)); return n.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def track(net, x):
    """Samples at 16 kHz -> Hz every 10 ms and how sure it is (0.06 and less: nobody sings)"""
    p = net(spectrogram(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].to(next(net.parameters()).device)))[0].float().sigmoid(); c, k = p.max(-1); i = k[:, None] + torch.arange(-4, 5, device=p.device); w = p.gather(1, i.clamp(0, BINS - 1)) * ((i >= 0) & (i < BINS)); f = 10 * 2 ** ((w * CENTS.to(p.device)[i.clamp(0, BINS - 1)]).sum(1) / w.sum(1).clamp(min=1e-8) / 1200); return f.cpu().numpy(), c.cpu().numpy()
