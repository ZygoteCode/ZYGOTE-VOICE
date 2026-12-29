"""Direct synthesis from the representation: band-limited pulses and noise through filters that follow the envelopes."""
import numpy as np

from .rep import BANDS, CENTRES, FS, HOP


def envelope_bins(db, size, fs=FS):
    """(T, BANDS) in dB -> (T, size/2+1) in dB, straight lines between the band centres."""
    f = np.fft.rfftfreq(size, 1 / fs)
    i = np.clip(np.searchsorted(CENTRES, f), 1, BANDS - 1)
    a = np.clip((f - CENTRES[i - 1]) / (CENTRES[i] - CENTRES[i - 1]), 0.0, 1.0)
    return db[:, i - 1] * (1 - a) + db[:, i] * a


def minimum_phase(logmag, size):
    """log magnitude (T, size/2+1), natural log -> phase of the minimum-phase filter."""
    c = np.fft.irfft(logmag, size, axis=-1)
    fold = np.zeros(size)
    fold[0] = 0.0
    fold[1: size // 2] = 1.0
    fold[size // 2 + 1:] = -1.0
    return np.fft.rfft(c * fold, axis=-1).imag


def pulses(f0, length, fs=FS):
    """Band-limited unit pulses (one per period, area 1/f0 so that every harmonic has amplitude 1) and the running phase."""
    T = len(f0)
    t = np.arange(length) / HOP - 0.5
    v = f0 > 0
    lf = np.interp(np.arange(T), np.flatnonzero(v), np.log(f0[v])) if v.any() else np.zeros(T)
    f = np.exp(np.interp(t, np.arange(T), lf))
    voiced = np.interp(t, np.arange(T), v.astype(float))
    phase = np.cumsum(f / fs)
    out = np.zeros(length + 64)
    k = np.flatnonzero(np.floor(phase[1:]) > np.floor(phase[:-1])) + 1
    frac = (phase[k] - np.floor(phase[k])) / (f[k] / fs)  # how long ago, in samples
    half = 16
    grid = np.arange(-half, half + 1)
    for i, fr in zip(k, frac):
        if voiced[i] < 0.5:
            continue
        pos = grid + fr
        w = np.where(np.abs(pos) < half, 0.5 + 0.5 * np.cos(np.pi * pos / half), 0.0)
        j0 = i - half
        if j0 < 0 or j0 + len(grid) > len(out):
            continue
        out[j0: j0 + len(grid)] += 0.95 * np.sinc(0.95 * pos) * w * (0.5 * fs / f[i])
    return out[:length], phase, voiced


def render(H, N, f0, length, seed=0, phase_mode="min", noise_mod=0.0, fs=FS):
    """H, N in dB as rep.analyse() gives them. Overlap-add of frames of 2 hops, filters up to 2048 samples long."""
    size = 4096
    T = len(f0)
    rng = np.random.default_rng(seed)
    exc, phase, voiced = pulses(f0, length, fs)
    noise = rng.standard_normal(length) * np.sqrt(fs / 2.0)
    if noise_mod > 0:
        noise = noise * (1.0 + noise_mod * voiced * np.cos(2 * np.pi * phase)) / np.sqrt(1 + 0.5 * noise_mod ** 2 * voiced)
    Hd = envelope_bins(H, size, fs)
    Nd = envelope_bins(N, size, fs)
    ln = np.log(10) / 20
    Hm = np.exp(Hd * ln)
    if phase_mode == "min":
        Hm = Hm * np.exp(1j * minimum_phase(np.maximum(Hd, -140) * ln, size))
    Nm = np.exp(Nd * ln)
    out = np.zeros(length + size * 2)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(2 * HOP) + 0.5) / (2 * HOP))
    pad = np.zeros(size)
    ep, npad = np.concatenate([pad, exc, pad]), np.concatenate([pad, noise, pad])
    for t in range(T):
        c = size + t * HOP + HOP // 2
        buf = np.zeros(size)
        spec = 0
        if f0[t] > 0:
            buf[: 2 * HOP] = ep[c - HOP: c + HOP] * w
            spec = np.fft.rfft(buf) * Hm[t]
        buf = np.zeros(size)
        buf[: 2 * HOP] = npad[c - HOP: c + HOP] * w
        spec = spec + np.fft.rfft(buf) * Nm[t]
        y = np.fft.irfft(spec)
        # the noise filter has zero phase: its answer reaches back, take it from the end of the circle
        y = np.roll(y, size // 4)
        a = c - HOP - size // 4 - size
        lo = max(0, -a)
        out[a + lo: a + size] += y[lo:]
    return out[:length]


def render_many(jobs, seed=3, device="cuda", fs=FS):
    """render() for a list of (H, N, f0) on the card, noise without modulation, minimum phase. Same sound to 1e-4; twenty times faster."""
    import torch
    size, out = 4096, []
    ln = np.log(10) / 20
    f = np.fft.rfftfreq(size, 1 / fs)
    i = np.clip(np.searchsorted(CENTRES, f), 1, BANDS - 1)
    a = torch.from_numpy(np.clip((f - CENTRES[i - 1]) / (CENTRES[i] - CENTRES[i - 1]), 0.0, 1.0)).to(device).float()
    i = torch.from_numpy(i).to(device)
    fold = torch.zeros(size, device=device); fold[1: size // 2] = 1.0; fold[size // 2 + 1:] = -1.0
    w = torch.from_numpy(0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(2 * HOP) + 0.5) / (2 * HOP))).to(device).float()
    for H, N, f0 in jobs:
        T = len(f0); length = T * HOP
        exc, _, _ = pulses(np.asarray(f0, float), length, fs)
        noise = np.random.default_rng(seed).standard_normal(length) * np.sqrt(fs / 2.0)
        bins = lambda d: (lambda d: d[:, i - 1] * (1 - a) + d[:, i] * a)(torch.as_tensor(np.asarray(d, np.float32), device=device))
        Hd, Nd = bins(H), bins(N)
        c = torch.fft.irfft(torch.clamp(Hd, min=-140) * ln, size)
        phase = torch.fft.rfft(c * fold).imag
        Hm = torch.polar(torch.exp(Hd * ln), phase) * torch.as_tensor(np.asarray(f0) > 0, device=device)[:, None]
        frames = lambda x: torch.nn.functional.pad(torch.as_tensor(x, device=device).float(), (HOP // 2, HOP + HOP // 2)).unfold(0, 2 * HOP, HOP)[:T] * w
        S = torch.fft.rfft(frames(exc), size) * Hm + torch.fft.rfft(frames(noise), size) * torch.exp(Nd * ln)
        y = torch.roll(torch.fft.irfft(S, size), size // 4, 1)
        total = torch.nn.functional.fold(y.T[None], (1, (T - 1) * HOP + size), (1, size), stride=(1, HOP))[0, 0, 0]
        out.append(total[HOP // 2 + size // 4:][:length].cpu().numpy())
    return out
