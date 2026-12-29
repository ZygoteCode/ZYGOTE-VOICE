"""The tone colour converter of OpenVoice V2 (Qin et al. 2024, myshell-ai, MIT): anybody's words in the throat of anybody else, a hundred times faster than they are spoken. Its
sound is plain (22 kHz), but its words are clear: in the lessons of tune.py it says them before Whisper hears them, as in the published training of Seed-VC, so that nothing of
the person who has to be learnt is left in them. Written from the published structure (VITS); laboratory only, not a part of the plug-in.

    python -m zvista.openvoice people        once: the voices of everybody on the shelves        (inside ML/)"""
import json, sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import audio
from .rvc import Coupling, Res, Wave, plain
from .vocoder import PRE

FS, SIZE, HOP, BINS, WHO = 22050, 1024, 256, 513, 256
PEOPLE = audio.ROOT / "ML/exports/openvoice_people.pt"


class Hear(nn.Module):
    def __init__(self): super().__init__(); self.pre, self.enc, self.proj = nn.Conv1d(BINS, 192, 1), Wave(16), nn.Conv1d(192, 384, 1)

    def forward(self, s, g, chance): m, l = self.proj(self.enc(self.pre(s), g)).chunk(2, 1); return m + torch.randn_like(m) * chance * l.exp()


class Who(nn.Module):
    def __init__(self):
        super().__init__(); w = (1, 32, 32, 64, 64, 128, 128); self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, 2, 1) for a, b in zip(w, w[1:])); self.gru, self.proj, self.layernorm = nn.GRU(1152, 128, batch_first=True), nn.Linear(128, WHO), nn.LayerNorm(BINS)

    def forward(self, s):
        x = self.layernorm(s.transpose(1, 2))[:, None]
        for c in self.convs: x = F.relu(c(x))
        return self.proj(self.gru(x.transpose(1, 2).flatten(2))[1][0])


class Say(nn.Module):
    def __init__(self):
        super().__init__(); c = (256, 128, 64, 32); self.conv_pre, self.cond = nn.Conv1d(192, 512, 7, padding=3), nn.Conv1d(WHO, 512, 1); self.ups = nn.ModuleList(nn.ConvTranspose1d(2 * d, d, k, u, padding=(k - u) // 2) for d, u, k in zip(c, (8, 8, 2, 2), (16, 16, 4, 4)))
        self.resblocks = nn.ModuleList(Res(d, k) for d in c for k in (3, 7, 11)); self.conv_post = nn.Conv1d(32, 1, 7, padding=3, bias=False)

    def forward(self, x, g):
        x = self.conv_pre(x) + self.cond(g)
        for i, up in enumerate(self.ups): x = up(F.leaky_relu(x, 0.1)); x = sum(self.resblocks[3 * i + j](x) for j in range(3)) / 3
        return torch.tanh(self.conv_post(F.leaky_relu(x)))[:, 0]


class Converter(nn.Module):
    def __init__(self):
        super().__init__(); self.enc_q, self.flow, self.dec, self.ref_enc = Hear(), nn.ModuleDict(dict(flows=nn.ModuleList(Coupling(4) if i % 2 == 0 else nn.Identity() for i in range(8)))), Say(), Who()
        t = plain(torch.load(PRE / "openvoice/checkpoint.pth", map_location="cpu", weights_only=True)["model"]); self.load_state_dict({k: t[k] for k in self.state_dict()}); self.unused = sorted(set(t) - set(self.state_dict())); self.register_buffer("window", torch.hann_window(SIZE), False); self.eval().requires_grad_(False)

    def look(self, x):
        """(B, samples at 22.05 kHz) -> magnitudes (B, 513, T)"""
        s = torch.stft(F.pad(x[:, None], ((SIZE - HOP) // 2,) * 2, mode="reflect")[:, 0], SIZE, HOP, SIZE, self.window, center=False, return_complex=True); return torch.sqrt(s.real.square() + s.imag.square() + 1e-6)

    def forward(self, x, to, chance=0.3):
        """x (B, samples at 22.05 kHz) in the voices to (B, 256); as long as x, to the last whole frame"""
        with torch.autocast(x.device.type, enabled=False): s = self.look(x.float())
        g, h, none = self.ref_enc(s)[..., None], to[..., None], torch.zeros(len(x), WHO, 1, device=x.device); z = self.enc_q(s, none, chance)
        for i in (0, 2, 4, 6): f = self.flow["flows"][i]; a, b = z.chunk(2, 1); z = torch.cat([a, b + f.post(f.enc(f.pre(a), g))], 1).flip(1)  # out of his throat
        for i in (6, 4, 2, 0): z = self.flow["flows"][i](z.flip(1), h)                                                                                     # into another one
        return self.dec(z, none).float()


def people():
    from .tune import FS as FULL, SHARE, SHELVES, Shelf, rate
    C, out, rng = Converter().cuda(), [], np.random.default_rng(5)
    for k in SHARE:
        if not (SHELVES / k / "index.json").exists(): continue
        S = Shelf(k, "train")
        with torch.inference_mode():
            for w in S.people: a, _ = S.two(rng, 12 * FULL, FULL); out.append(C.ref_enc(C.look(rate(torch.from_numpy(a.astype(np.float32) / 32768).cuda(), 12 * FS)[None]))[0].cpu())
    torch.save(torch.stack(out), PEOPLE); print(len(out), "voices")


if __name__ == "__main__":
    people()
