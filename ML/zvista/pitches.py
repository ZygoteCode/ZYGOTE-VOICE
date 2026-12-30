"""The other ears for the pitch that people know from RVC and Applio, beside RMVPE (rmvpe.py). Structures written from the published descriptions and code; the weights are not ours.

    FCPE       torchfcpe by CNChTu, MIT: only convolutions over 128 bands of a mel spectrogram, and fast. What Applio hears with in real time.
    CREPE      Kim et al. 2018, MIT; the weights of torchcrepe: hears the sound itself, 64 ms of it at once, one moment knows nothing of the next.
    SwiftF0    Nieradzik 2025, MIT: 135 KB as a finished graph, which the plug-in brings along as it is. Nothing to do here."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .vocoder import PRE

RATE, HOP, SIZE, BINS = 16000, 160, 1024, 360


class Block(nn.Module):
    def __init__(self, d=512, wide=1024, k=31):
        super().__init__()
        self.norm, self.open, self.along, self.close = nn.LayerNorm(d), nn.Conv1d(d, 2 * wide, 1), nn.Conv1d(wide, wide, k, padding=k // 2, groups=wide), nn.Conv1d(wide, d, 1)

    def forward(self, x):
        a, b = self.open(self.norm(x).transpose(1, 2)).chunk(2, 1)
        return x + self.close(F.silu(self.along(a * torch.sigmoid(b)))).transpose(1, 2)


class Fcpe(nn.Module):
    """(1, T, 128) logarithm of the mel magnitudes -> (1, T, 360) how likely every pitch is, from 32.7 to 1975.5 Hz in even steps of the logarithm."""
    def __init__(self):
        super().__init__()
        self.first, self.norm1, self.second = nn.Conv1d(128, 512, 3, padding=1), nn.GroupNorm(4, 512), nn.Conv1d(512, 512, 3, padding=1)
        self.blocks, self.norm, self.leave = nn.ModuleList(Block() for _ in range(6)), nn.LayerNorm(512), nn.Linear(512, BINS)

    def forward(self, mel):
        x = self.second(F.leaky_relu(self.norm1(self.first(mel.transpose(1, 2))))).transpose(1, 2)
        for b in self.blocks: x = b(x)
        return torch.sigmoid(self.leave(self.norm(x)))


def fcpe(device="cpu"):
    s = torch.load(PRE / "fcpe/fcpe.pt", map_location="cpu", weights_only=True)["model"]; t = {}
    for k, v in s.items():
        for a, b in (("input_stack.0", "first"), ("input_stack.1", "norm1"), ("input_stack.3", "second"), ("output_proj", "leave")): k = k.replace(a, b)
        if k.startswith("net."):
            _, _, i, *rest = k.split("."); rest = ".".join(rest)
            if not rest.startswith("conformer"): continue  # a norm for an attention that this model has not got
            k = f"blocks.{i}." + {"0": "norm", "2": "open", "4": "along", "6": "close"}[rest.split(".")[2]] + "." + rest.split(".")[-1]
        if k.endswith("weight_v"): k, v = "leave.weight", v * s["output_proj.weight_g"] / v.norm(dim=1, keepdim=True)
        if not k.endswith("weight_g") and "cent" not in k: t[k] = v.float()
    m = Fcpe(); m.load_state_dict(t); return m.eval().requires_grad_(False).to(device)


class Crepe(nn.Module):
    """(N, 1024) moments of the sound, each without its mean and divided by its spread -> (N, 360) how likely every fifth of a semitone is from 31.7 Hz on."""
    def __init__(self):
        super().__init__()
        c = [1, 1024, 128, 128, 128, 256, 512]
        for i in range(6):
            setattr(self, f"conv{i + 1}", nn.Conv2d(c[i], c[i + 1], (512, 1) if i == 0 else (64, 1), (4, 1) if i == 0 else 1)); setattr(self, f"conv{i + 1}_BN", nn.BatchNorm2d(c[i + 1], eps=0.0010000000474974513))
        self.classifier = nn.Linear(2048, BINS)

    def forward(self, x):
        x = x[:, None, :, None]
        for i in range(6): x = F.max_pool2d(getattr(self, f"conv{i + 1}_BN")(F.relu(getattr(self, f"conv{i + 1}")(F.pad(x, (0, 0, 254, 254) if i == 0 else (0, 0, 31, 32))))), (2, 1), (2, 1))
        return torch.sigmoid(self.classifier(x.permute(0, 2, 1, 3).reshape(-1, 2048)))


def crepe(device="cpu"):
    m = Crepe(); m.load_state_dict(torch.load(PRE / "crepe/full.pth", map_location="cpu", weights_only=True)); return m.eval().requires_grad_(False).to(device)


def slaney():
    """Mel triangles after Slaney, 0 to 8000 Hz, each of area one: librosa's, which FCPE has learnt with."""
    to = lambda f: np.where(f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27)); back = lambda m: np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    c = back(np.linspace(to(np.float64(0)), to(np.float64(8000)), 130)); f = np.linspace(0, RATE / 2, SIZE // 2 + 1)
    w = np.maximum(0, np.minimum((f - c[:-2, None]) / np.diff(c)[:-1, None], (c[2:, None] - f) / np.diff(c)[1:, None])); return torch.tensor(w * (2 / (c[2:] - c[:-2]))[:, None], dtype=torch.float32)


def mel(x, bank=None):
    """(B, samples) at 16 kHz -> (B, 1 + samples // 160, 128): every row stands in the middle of its ten milliseconds, and the last one is there twice."""
    bank = (slaney() if bank is None else bank).to(x.device); right = max(432, SIZE - x.shape[1] - 432)
    y = F.pad(x[:, None], (432, right), mode="reflect" if right < x.shape[1] else "constant")[:, 0]
    s = torch.stft(y, SIZE, HOP, SIZE, torch.hann_window(SIZE, device=x.device), center=False, return_complex=True); m = torch.log((bank @ torch.sqrt(s.real ** 2 + s.imag ** 2 + 1e-9)).clamp(min=1e-5)).transpose(1, 2)
    n = x.shape[1] // HOP + 1; return torch.cat([m, m[:, -1:]], 1)[:, :n]


def hertz(likely, least=0.006):
    """(T, 360) of FCPE -> Hz: the mean of nine steps around the most likely one; 0 where nothing is likely."""
    p = np.asarray(likely, np.float64); cents = np.linspace(1200 * np.log2(3.27), 1200 * np.log2(197.55), BINS); top = p.argmax(1); k = np.clip(top[:, None] + np.arange(-4, 5), 0, BINS - 1); w = np.take_along_axis(p, k, 1)
    return np.where(p.max(1) > least, 10 * 2 ** ((w * cents[k]).sum(1) / np.maximum(w.sum(1), 1e-30) / 1200), 0.0)


@torch.inference_mode()
def track(m, x):
    """FCPE on a sound at 16 kHz: a value every 10 ms."""
    d = next(m.parameters()).device; return hertz(m(mel(torch.from_numpy(np.asarray(x, np.float32))[None].to(d)))[0].float().cpu().numpy())
