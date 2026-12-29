"""Distances between two recordings of the same length."""
import math

import numpy as np
from pesq import pesq
from pystoi import stoi


def mel_bank(fs, nfft, n, lo=0.0, hi=None):
    """Slaney mel scale, area normalised: the bank HiFi-GAN and BigVGAN are trained with."""
    hi = hi or fs / 2
    def m(f):
        f = np.asarray(f, float)
        return np.where(f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27))
    def inv(x):
        return np.where(x < 15, x * 200 / 3, 1000 * np.exp(np.log(6.4) / 27 * (x - 15)))
    pts = inv(np.linspace(m(lo), m(hi), n + 2))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    up = (f[None] - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    dn = (pts[2:, None] - f[None]) / (pts[2:] - pts[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, dn)) * (2 / (pts[2:] - pts[:-2]))[:, None]


def spectrogram(x, nfft, hop, win=None):
    win = win or nfft
    pad = nfft // 2
    y = np.pad(x, (pad, pad))
    w = np.zeros(nfft)
    w[(nfft - win) // 2: (nfft - win) // 2 + win] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    T = len(x) // hop + 1
    idx = np.arange(nfft)[None] + hop * np.arange(T)[:, None]
    y = np.pad(y, (0, max(0, idx.max() + 1 - len(y))))
    return np.abs(np.fft.rfft(y[idx] * w, axis=1))


_banks = {}


def log_mel(x, fs=44100, nfft=2048, hop=512, n=128):
    key = (fs, nfft, n)
    if key not in _banks:
        _banks[key] = mel_bank(fs, nfft, n)
    return 20 * np.log10(np.maximum(spectrogram(x, nfft, hop) @ _banks[key].T, 1e-5))


def mel_distance(a, b, **k):
    """Mean absolute difference in dB over the frames that are heard."""
    A, B = log_mel(a, **k), log_mel(b, **k)
    loud = A.max(1) > A.max() - 50
    return float(np.mean(np.abs(A[loud] - B[loud])))


def to16k(x, fs):
    """Exact change of rate: with a length that is a multiple of fs / gcd the lower rate is a cut in the spectrum (at 7900 Hz)."""
    n, g = len(x), math.gcd(int(fs), 16000)
    down, up = int(fs) // g, 16000 // g
    size = 2 * down
    while size < n + 4096:
        size *= 2
    small = size // down * up
    X = np.fft.rfft(x, size)
    X[np.fft.rfftfreq(size, 1 / fs) >= 7900] = 0
    if small > size:
        return np.fft.irfft(X, small)[: n * up // down] * (small / size)
    return np.fft.irfft(X[: small // 2 + 1], small)[: n * up // down] * (small / size)


def _sinc(y, pos, half=32):
    i = np.floor(pos).astype(int)
    f = pos - i
    k = np.arange(-half + 1, half + 1)
    idx = np.clip(i[:, None] + k[None], 0, len(y) - 1)
    d = k[None] - f[:, None]
    return np.sum(y[idx] * np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * d / half)), axis=1)


def pesq_estoi(ref, out, fs=44100):
    a, b = to16k(ref, fs), to16k(out, fs)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    g = np.sqrt(np.sum(a * a) / max(np.sum(b * b), 1e-12))
    return pesq(16000, a, b * g, "wb"), stoi(a, b, 16000, extended=True)
