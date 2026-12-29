"""RMVPE (Wei et al. 2023): the pitch of a voice, whatever sounds along with it. Structure written from the published description and code
(Apache 2.0); the weights are not ours, carry no licence and are only read (docs/datasets/pretrained_registry.md)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .vocoder import PRE

RATE, HOP, SIZE, MELS, BINS = 16000, 160, 1024, 128, 360


class Res(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        c = lambda a, b: [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
        self.conv = nn.Sequential(*c(i, o), *c(o, o))
        self.shortcut = nn.Conv2d(i, o, 1) if i != o else None

    def forward(self, x):
        return self.conv(x) + (x if self.shortcut is None else self.shortcut(x))


class Stack(nn.Module):
    def __init__(self, i, o, n=4):
        super().__init__()
        self.conv = nn.ModuleList(Res(i if k == 0 else o, o) for k in range(n))

    def forward(self, x):
        for c in self.conv:
            x = c(x)
        return x


class Up(nn.Module):
    def __init__(self, i, o, n=4):
        super().__init__()
        self.conv1 = nn.Sequential(nn.ConvTranspose2d(i, o, 3, 2, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.conv2 = nn.ModuleList(Res(2 * o if k == 0 else o, o) for k in range(n))

    def forward(self, x, beside):
        x = torch.cat([self.conv1(x), beside], 1)
        for c in self.conv2:
            x = c(x)
        return x


class Rmvpe(nn.Module):
    """(B, 128, T) natural logarithm of the mel magnitudes, T a multiple of 32 -> (B, T, 360) how likely every fifth of a semitone is."""
    def __init__(self):
        super().__init__()
        w = [16, 32, 64, 128, 256]
        self.bn = nn.BatchNorm2d(1)
        self.down = nn.ModuleList(Stack(a, b) for a, b in zip([1] + w, w))
        self.middle = nn.ModuleList(Stack(a, 512) for a in (256, 512, 512, 512))
        self.up = nn.ModuleList(Up(a, a // 2) for a in (512, 256, 128, 64, 32))
        self.cnn = nn.Conv2d(16, 3, 3, padding=1)
        self.gru = nn.GRU(3 * MELS, 256, batch_first=True, bidirectional=True)
        self.leave = nn.Linear(512, BINS)

    def forward(self, mel):
        x, beside = self.bn(mel.transpose(1, 2)[:, None]), []
        for s in self.down:
            x = s(x); beside.append(x)
            x = F.avg_pool2d(x, 2)
        for s in self.middle:
            x = s(x)
        for s in self.up:
            x = s(x, beside.pop())
        x = self.cnn(x).transpose(1, 2).flatten(2)
        return torch.sigmoid(self.leave(self.gru(x)[0]))


def bank():
    """Mel triangles after HTK, 30 to 8000 Hz, each of area one."""
    mel, hz = (lambda f: 2595 * np.log10(1 + f / 700)), (lambda m: 700 * (10 ** (m / 2595) - 1))
    c = hz(np.linspace(mel(30.0), mel(8000.0), MELS + 2))
    f = np.linspace(0, RATE / 2, SIZE // 2 + 1)
    w = np.maximum(0, np.minimum((f - c[:-2, None]) / np.diff(c)[:-1, None], (c[2:, None] - f) / np.diff(c)[1:, None]))
    return torch.tensor(w * (2 / (c[2:] - c[:-2]))[:, None], dtype=torch.float32)


def spectrogram(x, b=None):
    """(B, samples) at 16 kHz -> (B, 128, 1 + samples // 160)."""
    s = torch.stft(x, SIZE, HOP, SIZE, torch.hann_window(SIZE, device=x.device), center=True, pad_mode="reflect", return_complex=True)
    return torch.log(((bank() if b is None else b).to(x.device) @ s.abs()).clamp(min=1e-5))


CENTS = 20 * np.arange(BINS) + 1997.3794084376191


def pitch(salience, least=0.03):
    """(T, 360) -> Hz (0: nobody sings), and how sure the network is."""
    p = np.pad(np.asarray(salience, np.float64), ((0, 0), (4, 4)))
    c = np.pad(CENTS, (4, 4))
    top = salience.argmax(1)
    k = top[:, None] + np.arange(9)
    w = np.take_along_axis(p, k, 1)
    cents, sure = (w * c[k]).sum(1) / np.maximum(w.sum(1), 1e-9), salience.max(1)
    return np.where(sure > least, 10 * 2 ** (cents / 1200), 0.0), sure


def sung(f, sure, certain=0.4, least=0.06, jump=1.5):
    """Hz, with nothing where only the threshold of 0.03 hears a pitch: a breath gets a hum of 100 Hz from it, with a certainty of 0.05 to 0.2 where a voice has 0.8. A pitch counts from
    where it is certain, forwards and backwards, as long as it is not lost (`least`) and does not jump (`jump` semitones in 10 ms). So the creak at the end of a sentence stays."""
    f, sure = np.asarray(f, np.float64), np.asarray(sure); on = (f > 1) & (sure > least); l = 12 * np.log2(np.maximum(f, 1.0)); near = np.r_[False, on[1:] & on[:-1] & (np.abs(np.diff(l)) < jump)]; out, i, n = np.zeros(len(f), bool), 0, len(f)
    while i < n:  # pieces without a gap and without a jump
        if not on[i]: i += 1; continue
        j = i + 1
        while j < n and near[j]: j += 1
        if (sure[i:j] >= certain).any(): out[i:j] = True
        i = j
    return np.where(out, f, 0.0)


def bridged(f, x, longest=16, below=32.0, more=9.0):
    """The pitch goes on through the closure of a b, d or g, where the voice is so weak that no pitch is certain: without one the network makes a p, t or k of it, and Italian sounds
    foreign. A gap of the pitch of at most `longest` hundredths of a second is closed where there is voice in it: between 70 and 400 Hz at most `below` dB under the loud moments, and
    `more` dB above everything from 1 to 8 kHz (a breath or an s has it the other way round). x: the sound at 16 kHz."""
    f = np.array(f, np.float64); n = min(len(f), len(x) // HOP + 1); w = np.hanning(512); y = np.pad(np.asarray(x, np.float32), (256, 512)); S = np.square(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y, 512)[::HOP][:n] * w, axis=1))); hz = np.fft.rfftfreq(512, 1 / RATE); band = lambda a, b: 10 * np.log10(S[:, (hz >= a) & (hz < b)].sum(1) + 1e-9)
    low, high = band(70, 400), band(1000, 8000); voice = (low > np.quantile(low, 0.95) - below) & (low > high + more); i = 0
    while i < n:
        if f[i] > 1: i += 1; continue
        j = i
        while j < n and f[j] <= 1: j += 1
        if 0 < i and j < n and j - i <= longest and abs(np.log2(f[j] / f[i - 1])) < 0.6:
            g = np.exp(np.interp(np.arange(i, j), (i - 1, j), (np.log(f[i - 1]), np.log(f[j])))); f[i:j] = np.where(voice[i:j], g, 0.0)
        i = j
    return f


def load(device="cuda"):
    t = {}
    for k, v in torch.load(PRE / "rmvpe/rmvpe.pt", map_location="cpu", weights_only=True).items():
        for a, b in (("unet.encoder.bn.", "bn."), ("unet.encoder.layers.", "down."), ("unet.intermediate.layers.", "middle."), ("unet.decoder.layers.", "up."), ("fc.0.gru.", "gru."), ("fc.1.", "leave.")):
            if k.startswith(a):
                k = b + k[len(a):]
        t[k] = v.float()
    m = Rmvpe()
    m.load_state_dict(t)
    return m.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def track(m, x):
    """Pitch of a sound at 16 kHz, a value every 10 ms, the first one at time 0."""
    d = next(m.parameters()).device
    s = spectrogram(torch.from_numpy(np.asarray(x, np.float32))[None].to(d))
    n = s.shape[2]
    return pitch(m(F.pad(s, (0, -n % 32)))[0, :n].float().cpu().numpy())
