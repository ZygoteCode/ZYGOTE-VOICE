"""The outside judge: ECAPA-TDNN (Desplanques and others 2020) with the weights of speechbrain/spkrec-ecapa-voxceleb (Apache 2.0), trained to
tell 7205 people of VoxCeleb apart. It has nothing in common with our networks: other data, other features, other aim. Written from the
published structure; laboratory only, never a part of the plug-in, and no gradient ever passes through it."""
import re
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .vocoder import PRE

EPS = 1e-12


class Unit(nn.Module):
    """Convolution, rectifier, normalisation. The signal is mirrored at its ends."""
    def __init__(self, i, o, kernel=1, dilation=1):
        super().__init__()
        self.conv, self.norm, self.pad = nn.Conv1d(i, o, kernel, dilation=dilation), nn.BatchNorm1d(o), dilation * (kernel - 1) // 2

    def forward(self, x):
        return self.norm(F.relu(self.conv(F.pad(x, (self.pad, self.pad), "reflect") if self.pad else x)))


class Block(nn.Module):
    def __init__(self, d, dilation, scale=8):
        super().__init__()
        self.a, self.b = Unit(d, d), Unit(d, d)
        self.steps = nn.ModuleList(Unit(d // scale, d // scale, 3, dilation) for _ in range(scale - 1))
        self.down, self.up = nn.Conv1d(d, 128, 1), nn.Conv1d(128, d, 1)

    def forward(self, x):
        parts = self.a(x).chunk(len(self.steps) + 1, 1)
        out, y = [parts[0]], None
        for p, s in zip(parts[1:], self.steps):
            y = s(p if y is None else p + y)
            out.append(y)
        y = self.b(torch.cat(out, 1))
        return x + y * torch.sigmoid(self.up(F.relu(self.down(y.mean(2, keepdim=True)))))


class Ecapa(nn.Module):
    def __init__(self, d=1024, wide=3072, bands=80, out=192):
        super().__init__()
        self.first = Unit(bands, d, 5)
        self.blocks = nn.ModuleList(Block(d, k) for k in (2, 3, 4))
        self.mix = Unit(wide, wide)
        self.look, self.weigh = Unit(3 * wide, 128), nn.Conv1d(128, wide, 1)
        self.last, self.leave = nn.BatchNorm1d(2 * wide), nn.Conv1d(2 * wide, out, 1)
        # triangles between 0 and 8 kHz; both slopes of a triangle are as wide as the step to its left
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        c = 700 * (10 ** (np.linspace(mel(0), mel(8000), bands + 2) / 2595) - 1)
        slope = (np.linspace(0, 8000, 201)[None] - c[1:-1, None]) / np.diff(c)[:-1, None]
        self.register_buffer("mel", torch.tensor(np.clip(np.minimum(1 + slope, 1 - slope), 0, None), dtype=torch.float32), False)
        self.register_buffer("window", torch.hamming_window(400), False)

    def features(self, x):
        s = torch.stft(x, 400, 160, 400, self.window, center=True, pad_mode="constant", return_complex=True)
        db = 10 * torch.log10((self.mel @ (s.real.square() + s.imag.square())).clamp(min=1e-10))
        db = torch.maximum(db, db.amax((1, 2), keepdim=True) - 80)
        return db - db.mean(2, keepdim=True)

    def forward(self, x): return F.normalize(self.told(x), dim=1)

    def told(self, x):
        """x: (B, samples at 16 kHz), all of them voice. Returns (B, 192); forward(): with length 1."""
        x = self.first(self.features(x))
        out = []
        for b in self.blocks:
            x = b(x)
            out.append(x)
        x = self.mix(torch.cat(out, 1))
        spread = lambda w: (lambda m: (m, ((w * (x - m[..., None]).square()).sum(2)).clamp(min=EPS).sqrt()))((w * x).sum(2))
        m, s = spread(torch.full_like(x, 1 / x.shape[2]))
        a = self.weigh(torch.tanh(self.look(torch.cat([x, m[..., None].expand_as(x), s[..., None].expand_as(x)], 1)))).softmax(2)
        return self.leave(self.last(torch.cat(spread(a), 1))[..., None])[..., 0]


NAMES = ((r"conv\.conv\.", "conv."), (r"norm\.norm\.", "norm."), (r"^blocks\.0\.", "first."), (r"^blocks\.([123])\.", lambda m: f"blocks.{int(m[1]) - 1}."), (r"\.tdnn1\.", ".a."), (r"\.tdnn2\.", ".b."),
         (r"\.res2net_block\.blocks\.", ".steps."), (r"\.se_block\.conv1\.conv\.", ".down."), (r"\.se_block\.conv2\.conv\.", ".up."), (r"^mfa\.", "mix."), (r"^asp\.tdnn\.", "look."), (r"^asp\.conv\.", "weigh."),
         (r"^asp_bn\.norm\.", "last."), (r"^fc\.conv\.", "leave."))


def load(device="cuda", name="ecapa", **shape):
    t = {}
    for k, v in torch.load(PRE / name / "embedding_model.ckpt", map_location="cpu", weights_only=True).items():
        for a, b in NAMES:
            k = re.sub(a, b, k)
        t[k] = v
    m = Ecapa(**shape)
    m.load_state_dict(t)
    return m.eval().requires_grad_(False).to(device)


class Judge:
    """Cosine of two voices. Pauses are cut out first: they tell the room, not the voice."""
    def __init__(self, device="cuda"):
        self.net, self.device = load(device), device

    @torch.inference_mode()
    def heard(self, x):
        from .ears import loud_part
        x = np.asarray(x, np.float32)
        k = np.repeat(loud_part(x), 320)
        y = x[: len(k)][k]
        x = y if len(y) > 16000 else x
        x = torch.from_numpy(np.ascontiguousarray(x))[None].to(self.device)
        with torch.autocast(self.device, enabled=False):
            return self.net(x)[0].cpu().numpy()
