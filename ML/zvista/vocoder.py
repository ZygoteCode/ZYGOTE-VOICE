"""Frozen mel vocoders at 44.1 kHz, 128 bands, hop 512: Pupu-Vocoder (Gu et al. 2025, MIT) and BigVGAN v2 (Lee et al. 2023, NVIDIA, MIT).

Written from the published structure; only the weights are theirs. Both read the same log-mel spectrogram, so a network that
predicts it can change its vocoder without new training. Pickled weights are opened as tensors only."""
import json, math, struct
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .measure import mel_bank

PRE = Path(__file__).resolve().parents[1] / "data/pretrained"
FS, NFFT, HOP, MELS = 44100, 2048, 512, 128


def safetensors(path):
    """The format is a table of names, types and places followed by plain numbers: nothing can run."""
    raw = np.memmap(path, np.uint8, "r")
    n = struct.unpack("<Q", raw[:8].tobytes())[0]
    head = json.loads(raw[8: 8 + n].tobytes())
    kind = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    return {k: torch.from_numpy(np.frombuffer(raw[8 + n + v["data_offsets"][0]: 8 + n + v["data_offsets"][1]].tobytes(), kind[v["dtype"]]).reshape(v["shape"]).copy())
            for k, v in head.items() if k != "__metadata__"}


class Mel(nn.Module):
    """Natural logarithm of the mel magnitudes. Frame t is centred at 512 t + 256."""
    def __init__(self):
        super().__init__()
        self.register_buffer("bank", torch.tensor(mel_bank(FS, NFFT, MELS), dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(NFFT), persistent=False)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            y = F.pad(x.float()[:, None], ((NFFT - HOP) // 2,) * 2, mode="reflect")[:, 0]
            s = torch.stft(y, NFFT, HOP, NFFT, self.window, center=False, return_complex=True)
            m = torch.sqrt(s.real ** 2 + s.imag ** 2 + 1e-9)
            return torch.log(torch.clamp(self.bank @ m, min=1e-5))


def kaiser_lowpass(cutoff, half_width, size):
    half = size // 2
    a = 2.285 * (half - 1) * math.pi * 4 * half_width + 7.95
    beta = 0.1102 * (a - 8.7) if a > 50 else (0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21) if a >= 21 else 0.0)
    t = torch.arange(-half, half) + 0.5
    h = 2 * cutoff * torch.kaiser_window(size, beta=beta, periodic=False) * torch.sinc(2 * cutoff * t)
    return h / h.sum()


class PeriodicActivation(nn.Module):
    """Snake with its own slope and depth per channel, worked out at twice the rate."""
    def __init__(self, ch, antiderivative):
        super().__init__()
        self.alpha, self.beta = nn.Parameter(torch.zeros(ch)), nn.Parameter(torch.zeros(ch))
        self.ad, self.ch = antiderivative, ch
        self.register_buffer("h", kaiser_lowpass(0.25, 0.3, 12).expand(ch, 1, -1).clone(), persistent=False)  # one filter per channel: a kernel of known shape for ONNX

    def forward(self, x):
        C, h = self.ch, self.h.to(x.dtype)
        y = 2 * F.conv_transpose1d(F.pad(x, (5, 5), mode="replicate"), h, stride=2, groups=C)[..., 15:-15]
        a, b = self.alpha.exp()[:, None], self.beta.exp()[:, None] + 1e-9
        if self.ad:  # first-order antiderivative anti-aliasing
            z = F.pad(y[..., :-1], (1, 0))
            s = y + z
            y = 0.5 * s + (1 - torch.cos(a * s) * torch.sinc(a * (y - z) / math.pi)) / (2 * b)
        else:
            y = y + torch.sin(a * y) ** 2 / b
        return F.conv1d(F.pad(y, (5, 6), mode="replicate"), h, stride=2, groups=C)


class ResBlock(nn.Module):
    def __init__(self, ch, k, ad):
        super().__init__()
        self.convs1 = nn.ModuleList(nn.Conv1d(ch, ch, k, dilation=d, padding=(k * d - d) // 2) for d in (1, 3, 5))
        self.convs2 = nn.ModuleList(nn.Conv1d(ch, ch, k, padding=(k - 1) // 2) for _ in range(3))
        self.activations = nn.ModuleList(PeriodicActivation(ch, ad) for _ in range(6))

    def forward(self, x):
        for i in range(3):
            x = x + self.convs2[i](self.activations[2 * i + 1](self.convs1[i](self.activations[2 * i](x))))
        return x


class SincUp(nn.Module):
    """Zeros between the samples, then a long low-pass; what the filter removed comes back as a learnt high band."""
    def __init__(self, base, rate, total, cin, cout):
        super().__init__()
        self.rate, self.total = rate, total
        self.convolution_after = nn.Conv1d(cin, cout, 1)
        self.convolution_noise = nn.Conv1d(base, cin, 7, padding=3)
        half = int(8 * rate)  # eight zero crossings
        t = torch.arange(-half, half + 1)
        h = torch.hann_window(2 * half + 1, periodic=False) * torch.sinc(t / rate) / rate
        self.register_buffer("h", h / h.sum(), persistent=False)
        self.half = half

    def low(self, x):
        C = x.shape[1]
        return F.conv1d(F.pad(x, (self.half, self.half), mode="replicate"), self.h.expand(C, 1, -1), groups=C)

    def forward(self, x, x0):
        up = x0.new_zeros(*x0.shape[:2], x0.shape[2] * self.total)
        up[..., ::self.total] = x0
        noise = self.convolution_noise(up)
        with torch.autocast(x.device.type, enabled=False):
            noise = noise.float()
            y = x.new_zeros(*x.shape[:2], x.shape[2] * self.rate, dtype=torch.float32)
            y[..., ::self.rate] = x.float()
            y = self.low(y) + noise - self.low(noise)
        return self.convolution_after(y.to(x.dtype))


class Vocoder(nn.Module):
    def __init__(self, kind, base, rates, kernels):
        super().__init__()
        self.pupu = kind == "pupu"
        self.conv_pre = nn.Conv1d(MELS, base, 7, padding=3)
        self.ups, self.resblocks = nn.ModuleList(), nn.ModuleList()
        total, ch = 1, base
        for r, k in zip(rates, kernels):
            total *= r
            if self.pupu:
                self.ups.append(SincUp(base, r, total, ch, ch // 2))
            else:
                self.ups.append(nn.ModuleList([nn.ConvTranspose1d(ch, ch // 2, k, r, padding=(k - r) // 2)]))
            ch //= 2
            self.resblocks.extend(ResBlock(ch, k2, self.pupu) for k2 in (3, 7, 11))
        self.activation_post = PeriodicActivation(ch, self.pupu)
        self.conv_post = nn.Conv1d(ch, 1, 7, padding=3, bias=False)

    def forward(self, mel):
        x = x0 = self.conv_pre(mel)
        for i, up in enumerate(self.ups):
            x = up(x, x0) if self.pupu else up[0](x)
            x = sum(b(x) for b in self.resblocks[3 * i: 3 * i + 3]) / 3
        return torch.clamp(self.conv_post(self.activation_post(x)), -1, 1)[:, 0]


def merge(state):
    """Weight normalisation folded into plain weights, names of the activations shortened, fixed filters left out."""
    out = {}
    for k, v in state.items():
        if k.endswith("weight_g"):
            w = state[k[:-1] + "v"]
            out[k[:-2]] = v * w / w.flatten(1).norm(dim=1).view(-1, 1, 1)
        elif k.endswith("weight_v") or k.endswith("filter"):
            continue
        else:
            out[k.replace(".act.", ".")] = v
    return out


def load(kind="pupu", device="cuda"):
    if kind == "pupu":
        m = Vocoder("pupu", 512, (8, 8, 2, 2, 2), (16, 16, 4, 4, 4))
        s = safetensors(PRE / "pupu_small/model.safetensors")
    else:
        c = json.loads((PRE / "bigvgan_44k_512/config.json").read_text())
        m = Vocoder("bigvgan", c["upsample_initial_channel"], c["upsample_rates"], c["upsample_kernel_sizes"])
        s = torch.load(PRE / "bigvgan_44k_512/bigvgan_generator.pt", map_location="cpu", weights_only=True)["generator"]
    m.load_state_dict(merge(s))
    return m.eval().requires_grad_(False).to(device)
