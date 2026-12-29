"""How the performer moves his mouth, without his voice.

Whisper tells the network what is said, and only that: it has learnt to write words down, and guesses them from the sentence. Whether a b had voice in its closure, how long the t of
"mattina" was held, how a vowel glides, it leaves out, and the network fills it in as in the languages it has heard most: an Italian who speaks like an Englishman. So the network gets a
window through which it sees the performance itself, made so that the person cannot be seen:

  time      three looks into every row of the spectrogram, 3.9 ms apart, each 20 ms long: a burst, a closure, a trill
  person    of 40 bands up to 8 kHz the mean and the spread over the loud moments of the recording are taken away: his colour, his microphone, his loudness
  detail    sixteen cosines over the bands: the shape, not the harmonics, which would tell the pitch

  breath    how like itself the voice is one period later: from 250 Hz, from 1.5 kHz, from 3.5 kHz to 7. A pressed voice 0.9, 0.8, 0.6, a breathy one 0.8, 0.4, 0.2, a whisper nothing.
            Without them every held note came out as regular as a machine: metal

What is left of a person, the length of his throat, is hidden in the lessons by the other body (tune.other_body). view() -> (rows, 51); the same in Source/Large/Signal.cpp, mouthOf()."""
import math

import torch

BANDS, SHAPES, LOOKS, SIZE, WIDE = 40, 16, 3, 512, 320
PLACES = ((250, 1500), (1500, 3500), (3500, 7000)); LONG, SHORTEST, LONGEST = 400, 23, 229  # samples: a window of 25 ms, periods of 700 and 70 Hz
VIEW = SHAPES * LOOKS + len(PLACES)
LARGER = (0.9, 1.7, 2.7, 3.3, 4.5, 5.3, 6.2, 6.2, 7.0, 7.0, 7.7, 7.7, 7.7, 8.3, 9.0, 9.0)
KEEP = {}


def tables(device):
    if device not in KEEP:
        mel = lambda f: 2595 * math.log10(1 + f / 700); c = 700 * (10 ** (torch.linspace(mel(60), mel(8000), BANDS + 2, dtype=torch.float64) / 2595) - 1); f = torch.arange(SIZE // 2 + 1, dtype=torch.float64) * 16000 / SIZE; w = torch.minimum((f - c[:-2, None]) / (c[1:-1] - c[:-2])[:, None], (c[2:, None] - f) / (c[2:] - c[1:-1])[:, None]).clamp(min=0)
        k = torch.arange(SHAPES, dtype=torch.float64); b = torch.arange(BANDS, dtype=torch.float64) + 0.5; d = torch.cos(math.pi / BANDS * k[:, None] * b) / BANDS * 2; d[0] /= 2; d = d * torch.tensor(LARGER, dtype=torch.float64)[:, None]  # all about as large
        KEEP[device] = (w / w.sum(1, keepdim=True)).float().to(device), d.float().to(device), torch.hann_window(WIDE, device=device)
    return KEEP[device]


def view(x, rows):
    """x: a recording at 16 kHz, (samples); rows: of the spectrogram that lies over it from its first to its last sample -> (rows, 51)"""
    bank, shapes, window = tables(x.device); n = len(x)
    with torch.autocast(x.device.type, enabled=False):
        at = ((torch.arange(rows * LOOKS, device=x.device, dtype=torch.float64) + 0.5) / (rows * LOOKS) * n).round().long(); y = torch.nn.functional.pad(x.float(), (WIDE // 2, WIDE)); S = torch.fft.rfft(y[at[:, None] + torch.arange(WIDE, device=x.device)] * window, SIZE).abs().square(); e = S.sum(1); top = torch.quantile(e, 0.95) + 1e-12
        L = torch.log(S @ bank.T + top * 1e-9); on = e > top * 10 ** -3.5; on = on if int(on.sum()) > 8 else torch.ones_like(on); m = L[on].mean(0); s = L[on].std(0, correction=0); Z = ((L - m) / torch.maximum(s, 0.5 * s.mean()).clamp(min=0.2)).clamp(-4, 4)
        return torch.cat([(Z @ shapes.T).reshape(rows, SHAPES * LOOKS), breath(x, rows)], 1)


def breath(x, rows):
    """(rows, 3): the correlation of three regions of the spectrum with themselves one period later, 0 where nothing sounds"""
    n = len(x); size = 1 << math.ceil(math.log2(n + 1)); f = torch.arange(size // 2 + 1, device=x.device) * 16000 / size; X = torch.fft.rfft(x.float(), size); edge = lambda g, c: ((g - c) / 200 + 0.5).clamp(0, 1)
    S = torch.stack([torch.fft.irfft(X * edge(f, a) * edge(-f, -b), size)[:n] for a, b in PLACES]); at = ((torch.arange(rows, device=x.device, dtype=torch.float64) + 0.5) / rows * n).round().long(); far = LONG + LONGEST + 3
    F = torch.nn.functional.pad(S, (LONG // 2, far))[:, at[:, None] + torch.arange(far, device=x.device)]; a = F[..., :LONG]; lags = torch.arange(LONGEST + 3, device=x.device)
    r = torch.fft.irfft(torch.fft.rfft(F, 1024) * torch.fft.rfft(a, 1024).conj(), 1024)[..., : LONGEST + 3]; c = torch.nn.functional.pad(F.square().cumsum(-1), (1, 0)); e = c[..., lags + LONG] - c[..., lags]; own = a.square().sum(-1, keepdim=True); q = r / (own * e + 1e-12).sqrt()
    low = q[0][:, SHORTEST: LONGEST + 1]; T = SHORTEST + (low > 0.92 * low.amax(1, keepdim=True)).float().argmax(1); T = T + (q[0].gather(1, (T[:, None] + torch.arange(-2, 7, device=x.device)).clamp(max=LONGEST + 2))).argmax(1) - 2; near = (T[:, None] + torch.arange(-2, 3, device=x.device)).clamp(0, LONGEST + 2)
    v = q.gather(2, near[None].expand(3, -1, -1)).amax(2).clamp(0, 1).T; own = own[0, :, 0]; return v * (own > torch.quantile(own, 0.95) * 10 ** -3.5)[:, None]
