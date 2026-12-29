"""Voice representation (Z-REP): harmonic and noise envelopes that do not depend on the pitch.

Every frame is analysed pitch-synchronously. The segment around the frame centre is time-warped to a constant pitch and
resampled so that P periods fill the transform exactly. A Hann window then spreads a harmonic over three bins only, and
the bins half-way between two harmonics contain nothing but noise: the split needs no threshold.

This file is the reference implementation; the plug-in uses Source/DSP/Representation, checked against it.
"""
import numpy as np

FS = 44100
HOP = 512
BANDS = 80
FLOOR_DB = -120.0


def band_centres(n=BANDS, top=20000.0):
    """ERB-rate spaced centres in Hz: 40 Hz apart at the bottom, about a tenth of the frequency at the top."""
    erb = lambda f: 21.4 * np.log10(1.0 + 0.00437 * f)
    inv = lambda e: (10.0 ** (e / 21.4) - 1.0) / 0.00437
    return inv(np.linspace(erb(60.0), erb(top), n))


CENTRES = band_centres()


def frames_of(length):
    return length // HOP


def centres_of(frames, fs=FS):
    """Seconds: frame t is centred in the middle of its hop, as the frames of the vocoder are."""
    return (np.arange(frames) + 0.5) * HOP / fs


def f0_at(times, f0, voiced, centres):
    """F0 (Hz, 0 = unvoiced) and its slope in octaves per second at the frame centres, from a denser track."""
    idx = np.clip(np.searchsorted(times, centres), 1, len(times) - 1)
    near = np.where(np.abs(times[idx - 1] - centres) <= np.abs(times[idx] - centres), idx - 1, idx)
    v = voiced[near] > 0
    good = voiced > 0
    if good.sum() < 2:
        return np.zeros(len(centres)), np.zeros(len(centres))
    lf = np.interp(times, times[good], np.log2(np.maximum(f0[good], 1.0)))
    h = 0.006
    mid = np.interp(centres, times, lf)
    slope = (np.interp(centres + h, times, lf) - np.interp(centres - h, times, lf)) / (2 * h)
    # a slope across a voicing edge or an octave jump is no glide
    slope = np.where(np.abs(slope) > 12.0, 0.0, slope)
    return np.where(v, 2.0 ** mid, 0.0), np.where(v, slope, 0.0)


_hann = {}


def hann(n):
    if n not in _hann:
        _hann[n] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    return _hann[n]


def cubic(x, pos):
    """Catmull-Rom interpolation; x is oversampled where it matters (see analyse)."""
    i = np.floor(pos).astype(np.int64)
    f = pos - i
    i = np.clip(i, 1, len(x) - 3)
    a, b, c, d = x[i - 1], x[i], x[i + 1], x[i + 2]
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


def oversample(x, factor=2):
    n = len(x)
    size = 1
    while size < n + 4096:
        size *= 2
    spec = np.fft.rfft(x, size)
    out = np.zeros(size * factor // 2 + 1, complex)
    out[: len(spec)] = spec
    return np.fft.irfft(out, size * factor)[: n * factor] * factor


def periods_for(f):
    for p in (4, 6, 8, 10, 12, 16, 18, 20, 24):
        if p >= max(4.0, 0.020 * f) - 1e-9:
            return p
    return 24


def analyse(x, f0, slope, curve=None, fs=FS):
    """x: mono samples; f0, slope, curve: per frame (Hz, octaves per second, per second squared). Returns harmonic amplitudes (dB re. full-scale sine amplitude) and noise PSD
    (dB re. full scale, power in one hertz) on CENTRES, both (frames, BANDS)."""
    os = 2
    xo = oversample(np.concatenate([np.zeros(4096), x, np.zeros(4096)]), os)
    T = len(f0)
    H = np.full((T, BANDS), FLOOR_DB)
    N = np.full((T, BANDS), FLOOR_DB)
    edges = np.concatenate([[0.0], np.sqrt(CENTRES[1:] * CENTRES[:-1]), [fs / 2]])
    nu = 1024
    wu = hann(nu)
    fu = np.fft.rfftfreq(nu, 1 / fs)
    for t in range(T):
        centre = (4096 + t * HOP + HOP // 2) * os
        if f0[t] <= 0:
            seg = xo[centre - nu // 2 * os: centre + nu // 2 * os: os] * wu
            p = np.abs(np.fft.rfft(seg)) ** 2 / (fs * np.sum(wu ** 2)) * 2.0
            N[t] = band_mean(fu, p, edges)
            continue
        f = f0[t]
        P = periods_for(f)
        per = int(2 ** np.ceil(np.log2(1.1 * fs / f)))  # samples per period: enough for the whole band
        n = P * per
        phase = (np.arange(n) / per - P / 2)  # cycles from the centre
        half = 0.5 * P / f
        a = np.clip(np.log(2) * slope[t], -0.25 / half, 0.25 / half)
        b = np.clip(a * a + np.log(2) * (0.0 if curve is None else curve[t]), -0.3 / half ** 2, 0.3 / half ** 2)
        tau = phase / f
        for _ in range(8):
            tau = tau - (tau * (1 + tau * (0.5 * a + b * tau / 6)) - phase / f) / (1 + tau * (a + 0.5 * b * tau))
        rate = 1 + tau * (a + 0.5 * b * tau)
        w = hann(n)
        seg = cubic(xo, centre + tau * fs * os) * w / np.sqrt(rate)
        X = np.abs(np.fft.rfft(seg)) ** 2
        kmax = int(min(fs / 2 - f / 2, 21000.0) // f)
        if kmax < 1:
            continue
        kk = np.arange(1, kmax + 1)
        clean = [P * kk + d for d in range(2, P - 1)]  # between harmonic k and k + 1
        between = np.mean([X[np.minimum(c, len(X) - 1)] for c in clean], axis=0)
        first = np.mean([X[d] for d in range(2, P - 1)])
        noise = np.concatenate([[first], between])  # around f/2, 3f/2, ...
        psd = noise / (np.sum(w ** 2) * per * f) * 2.0  # power per hertz
        under = 0.5 * (noise[:-1] + noise[1:])
        a2 = np.maximum(X[P * kk] - under, 0.25 * under) * 4.0 / np.sum(w) ** 2
        H[t] = harmonic_bands(kk * f, 10 * np.log10(np.maximum(a2, 1e-12)), edges)
        N[t] = gaps(f, psd, edges)
    return np.maximum(H, FLOOR_DB), np.maximum(N, FLOOR_DB - 40)


CALM = 75.0  # noise is averaged over at least 150 Hz


def band_mean(f, p, edges):
    c = np.concatenate([[0.0], np.cumsum(p)]) * (f[1] - f[0])
    lo, hi = np.maximum(np.minimum(edges[:-1], CENTRES - CALM), 0), np.minimum(np.maximum(edges[1:], CENTRES + CALM), f[-1])
    up = lambda x: np.interp(x, np.concatenate([[0.0], f + 0.5 * (f[1] - f[0])]), c)
    return 10 * np.log10(np.maximum((up(hi) - up(lo)) / (hi - lo), 1e-16))


def gaps(f, psd, edges):
    k = len(psd) - 1
    out = np.interp(CENTRES, (np.arange(k + 1) + 0.5) * f, 10 * np.log10(np.maximum(psd, 1e-16)))
    a = np.maximum(np.ceil(np.minimum(edges[:-1], CENTRES - CALM) / f - 0.5), 0).astype(int)
    b = np.minimum(np.floor(np.maximum(edges[1:], CENTRES + CALM) / f - 0.5), k).astype(int)
    c = np.concatenate([[0.0], np.cumsum(psd)])
    m = b > a
    out[m] = 10 * np.log10(np.maximum((c[b[m] + 1] - c[a[m]]) / (b[m] - a[m] + 1), 1e-16))
    return out


def harmonic_bands(fk, dbk, edges):
    """Band value = mean power of the harmonics inside; where a band holds none, a straight line between its neighbours."""
    out = np.interp(CENTRES, fk, dbk)
    idx = np.searchsorted(edges, fk, side="right") - 1
    cnt = np.bincount(np.clip(idx, 0, BANDS - 1), minlength=BANDS)
    s = np.bincount(np.clip(idx, 0, BANDS - 1), weights=10 ** (dbk / 10), minlength=BANDS)
    many = cnt >= 2
    out[many] = 10 * np.log10(s[many] / cnt[many])
    return out
