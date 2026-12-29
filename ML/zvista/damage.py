"""What recordings suffer: overload, few bits, compressors, gates, noise reduction that went too far, bad resampling, codecs, lost packets. The
colour of a microphone, band edges, faint noise and slow changes of level are sums of decibels on the envelopes and are drawn on the card while a
network learns (restore.py); only what is not linear is made here, once, and analysed by the plug-in's own code. Kinds, order and ranges:
docs/machine_learning/restoration.md.

    python -m zvista.damage [pool ...]        (inside ML/; writes bad_env.npy, bad_perf.npy and bad_kind.npy beside the caches)"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import data

FS = data.FS
KINDS = ("overload", "bits", "compressor", "gate", "cleaned", "resampled", "telephone", "call", "media", "packets")
STEP = 0.65  # decibels of one step of bad_env: -160 .. +5.75


def loud(x):
    """Level of the loud parts."""
    n = len(x) // 882
    p = np.sqrt(np.square(x[: n * 882].reshape(n, 882)).mean(1) + 1e-12)
    return float(np.quantile(p, 0.95)) if n else 1e-6


def overload(x, rng):
    kind, peak = rng.random(), float(np.quantile(np.abs(x), 0.9995)) + 1e-9
    if kind < 0.6:  # hard: up to a fifth of the loud samples
        a = np.abs(x); a = a[a > 0.1 * peak]
        c = float(np.quantile(a, 1 - 10 ** rng.uniform(-2.3, -0.7))) if len(a) > 100 else peak
        return np.clip(x, -c, c)
    if kind < 0.9:
        g = 10 ** (rng.uniform(2, 20) / 20)
        return np.tanh(g * x / peak) * peak / np.tanh(g)
    y = x.copy(); y[y < 0] *= rng.uniform(0, 0.5)
    return y - y.mean()


def bits(x, rng):
    peak = float(np.abs(x).max()) + 1e-9
    s = 2.0 ** (int(rng.integers(8, 13)) - 1) * 10 ** (rng.uniform(-20, -1) / 20) / peak
    return np.round(x * s) / s


def ride(level_db, curve, attack, release, dt):
    """Gain in dB for a level in dB, with a memory: quick down, slow up."""
    want, g, out = curve(level_db), 0.0, np.empty(len(level_db))
    a, r = np.exp(-dt / attack), np.exp(-dt / release)
    for i, w in enumerate(want.tolist()):
        g = w + (a if w < g else r) * (g - w)
        out[i] = g
    return out


def dynamics(x, curve, attack, release):
    n = 44  # one millisecond
    k = -(-len(x) // n)
    p = np.abs(np.pad(x, (0, k * n - len(x)))).reshape(k, n).max(1)
    g = ride(20 * np.log10(p + 1e-7), curve, attack, release, n / FS)
    return x * 10 ** (np.interp(np.arange(len(x)), (np.arange(k) + 0.5) * n, g) / 20)


def compressor(x, rng):
    top = 20 * np.log10(np.quantile(np.abs(x), 0.999) + 1e-9)
    t, ratio = top - rng.uniform(10, 30), rng.uniform(2, 10)
    y = dynamics(x, lambda l: -np.maximum(l - t, 0) * (1 - 1 / ratio), rng.uniform(0.001, 0.03), rng.uniform(0.05, 0.4))
    if rng.random() < 0.33:
        c = 20 * np.log10(np.quantile(np.abs(y), 0.999) + 1e-9) - rng.uniform(3, 12)
        y = dynamics(y, lambda l: -np.maximum(l - c, 0), 0.0005, rng.uniform(0.02, 0.2))
    return y


def gate(x, rng):
    if rng.random() < 0.6:
        t, ratio = 20 * np.log10(loud(x)) - rng.uniform(12, 30), rng.uniform(1.4, 2.6)
        return dynamics(x, lambda l: np.maximum((l - t) * (ratio - 1), -60) * (l < t), rng.uniform(0.02, 0.15), rng.uniform(0.002, 0.02))
    k = max(4, int(len(x) / FS / rng.uniform(0.5, 3)))
    return x * 10 ** (np.interp(np.linspace(0, 1, len(x)), np.linspace(0, 1, k), rng.uniform(-6, 6, k)) / 20)


def cleaned(x, rng):
    """Noise reduction that took a part of the voice with it."""
    n, h = 1024, 256
    w = np.sqrt(np.hanning(n + 1)[:-1])
    if rng.random() < 0.8:
        e = rng.standard_normal(len(x))
        if rng.random() < 0.6:  # less and less of it towards the highs
            f = np.fft.rfftfreq(1 << 17, 1 / FS); m = np.fft.irfft((1 + (f / 300) ** 2) ** (-0.5 * rng.uniform(0.3, 1.0)))
            e = np.convolve(e, np.fft.fftshift(m)[(1 << 16) - 256: (1 << 16) + 256], "same") if len(e) < 1 << 21 else e
        x = x + (e * loud(x) * 10 ** (-rng.uniform(5, 22) / 20) / (e.std() + 1e-9)).astype(np.float32)
        kind = "subtract"
    else:
        kind = "holes"
    p = np.pad(x, (n, n))
    F = np.lib.stride_tricks.sliding_window_view(p, n)[::h]
    out = np.zeros(len(p) + n, np.float32)
    factor, floor, share = rng.uniform(3, 7), 10 ** (-rng.uniform(22, 40) / 20), rng.uniform(0.05, 0.4)  # what is left of the noise is no lesson: others remove noise
    noise = None
    for a in range(0, len(F), 2048):
        S = np.fft.rfft(F[a: a + 2048] * w, axis=1)
        if kind == "subtract":
            if noise is None:
                q = np.abs(np.fft.rfft(F[:: max(1, len(F) // 600)] * w, axis=1)) ** 2
                noise = np.quantile(q, 0.2, axis=0) * 2.0  # the quiet fifth
                noise = np.convolve(np.pad(noise, 8, "edge"), np.ones(17) / 17, "valid")
            g = np.maximum(1 - factor * noise / (np.abs(S) ** 2 + 1e-12), floor ** 2) ** 0.5
        else:
            t = np.repeat(np.repeat(rng.random((len(S) // 4 + 1, S.shape[1] // 8 + 1)) < share, 4, 0), 8, 1)[: len(S), : S.shape[1]]
            g = np.where(t, floor, 1.0)
        y = np.fft.irfft(S * g, axis=1).astype(np.float32) * w
        for i in range(len(y)):
            out[(a + i) * h: (a + i) * h + n] += y[i]
    return out[n: n + len(x)] * (h / (w ** 2).sum())


def resampled(x, rng):
    from scipy.signal import resample_poly
    r = int(rng.choice([8000, 11025, 12000, 16000, 22050, 24000, 32000]))
    n = len(x) * r // FS
    at = np.arange(n) * FS / r
    way = rng.random()
    low = resample_poly(x, r // np.gcd(r, FS), FS // np.gcd(r, FS)) if way < 0.6 else (np.interp(at, np.arange(len(x)), x) if way < 0.8 else x[np.minimum(np.rint(at).astype(int), len(x) - 1)])
    low = low[:n]
    back = rng.random()
    if back < 0.75:
        y = resample_poly(low, FS // np.gcd(r, FS), r // np.gcd(r, FS))
    else:  # mirrored bands stay
        t = np.arange(len(x)) * r / FS
        y = np.interp(t, np.arange(len(low)), low) if back < 0.9 else low[np.minimum(t.astype(int), len(low) - 1)]
    return np.resize(y, len(x)) if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def packets(x, rng):
    y, n, i = x.copy(), int(0.02 * FS), 0
    share, repeat = rng.uniform(0.03, 0.2), rng.random() < 0.5
    k = len(x) // n
    while i < k:
        if rng.random() < share / 2.5:
            m = min(int(rng.geometric(0.4)), 8, k - i)
            y[i * n: (i + m) * n] = np.tile(x[(i - 1) * n: i * n], m) if repeat and i > 0 else 0
            i += m
        i += 1
    return y


def codec_of(rng, kind):
    """(name, rate, band-pass or None, encoder arguments, container)"""
    pick = lambda *v: v[int(rng.integers(len(v)))]
    if kind == "telephone":
        band = (rng.uniform(200, 300), 3400) if rng.random() < 0.7 else None
        k = rng.random()
        if k < 0.20: return "g711", 8000, band, ["-c:a", pick("pcm_mulaw", "pcm_alaw")], "wav"
        if k < 0.55: return "amr", 8000, band, ["-c:a", "libopencore_amrnb", "-b:a", pick("4.75k", "5.9k", "7.4k", "10.2k", "12.2k")], "amr"
        if k < 0.75: return "gsm", 8000, band, ["-c:a", "libgsm"], "gsm"
        if k < 0.80: return "g726", 8000, band, ["-c:a", "g726", "-b:a", pick("24k", "32k")], "wav"
        return "amrwb", 16000, None, ["-c:a", "libvo_amrwbenc", "-b:a", pick("6.6k", "8.85k", "12.65k", "15.85k", "23.85k")], "amr"
    if kind == "call":
        k = rng.random()
        if k < 0.7: return "opus", 48000, None, ["-c:a", "libopus", "-application", "voip", "-b:a", f"{int(2 ** rng.uniform(2.6, 5))}k"], "ogg"
        if k < 0.8: return "g722", 16000, None, ["-c:a", "g722"], "wav"
        return "sbc", 44100, None, ["-c:a", "sbc", "-b:a", pick("128k", "192k", "229k")], "sbc"
    k = rng.random()
    if k < 0.45: return "mp3", 44100, None, ["-c:a", "libmp3lame", "-b:a", pick("32k", "40k", "48k", "64k", "80k", "96k", "128k")], "mp3"
    if k < 0.80: return "aac", 44100, None, ["-c:a", "aac", "-b:a", pick("24k", "32k", "48k", "64k", "96k", "128k")], "adts"
    if k < 0.90: return "vorbis", 44100, None, ["-c:a", "libvorbis", "-q:a", pick("-1", "0", "1", "2")], "ogg"
    return "wma", 44100, None, ["-c:a", "wmav2", "-b:a", pick("48k", "64k", "96k", "128k")], "asf"


def through(x, codec):
    """x through a codec and back, on its old place again. None when nothing sensible comes back."""
    name, rate, band, args, box = codec
    pcm = ["-f", "f32le", "-ar", str(FS), "-ac", "1"]
    bp = ["-af", f"highpass=f={band[0]:.0f},lowpass=f={band[1]:.0f}"] if band else []
    try:
        a = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", *pcm, "-i", "-", *bp, "-ar", str(rate), "-ac", "1", *args, "-f", box, "-"], input=x.astype(np.float32).tobytes(), capture_output=True, check=True).stdout
        given = ["-f", box] if box in ("gsm", "sbc", "amr") else []
        b = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", *given, "-i", "-", *pcm, "-"], input=a, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:
        return None
    y = np.frombuffer(b, np.float32)
    if len(y) < 0.9 * len(x) or not np.isfinite(y).all():
        return None
    # the delay of codec and containers: up to 0.12 s either way
    m, reach = min(len(x), len(y), 60 * FS), int(0.12 * FS)
    size = 1 << int(np.ceil(np.log2(m + reach + 1)))
    c = np.fft.irfft(np.fft.rfft(y[:m], size) * np.conj(np.fft.rfft(x[:m], size)), size)
    c = np.concatenate([c[-reach:], c[: reach + 1]])
    d = int(np.argmax(c)) - reach
    if c.max() < 0.35 * np.sqrt(np.square(x[:m]).sum() * np.square(y[:m]).sum()):
        return None
    y = y[d:] if d >= 0 else np.concatenate([np.zeros(-d, np.float32), y])
    return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def spoil(xs, seed):
    """A handful of recordings, each with troubles of its own, and one codec for all of them. Returns the recordings and, for each, which kinds it
    has suffered (bits in the order of KINDS)."""
    rng = np.random.default_rng(seed)
    out, marks = [], []
    for x in xs:
        x, mark = x.astype(np.float32), 0
        for k, (p, f) in enumerate(((0.25, overload), (0.08, bits), (0.25, compressor), (0.10, gate), (0.20, cleaned), (0.25, resampled))):
            if rng.random() < p:
                x = np.asarray(f(x, rng), np.float32); mark |= 1 << k
        out.append(x); marks.append(mark)
    if rng.random() < 0.5:
        kind = str(rng.choice(["telephone", "call", "media"], p=[0.35, 0.30, 0.35]))
        twice = rng.random() < 0.2
        gap = np.zeros(int(0.3 * FS), np.float32)
        gains = [10 ** (rng.uniform(-34, -14) / 20) / (loud(x) + 1e-9) for x in out]
        whole = np.concatenate([p for x, g in zip(out, gains) for p in (np.clip(x * g, -1, 1), gap)])
        y = through(whole, codec_of(rng, kind))
        if y is not None and twice:
            z = through(y, codec_of(rng, str(rng.choice(["call", "media"]))))
            y = y if z is None else z
        if y is not None:
            at = 0
            for i, (x, g) in enumerate(zip(out, gains)):
                out[i] = y[at: at + len(x)] / g
                marks[i] |= 1 << KINDS.index(kind)
                at += len(x) + len(gap)
    for i, x in enumerate(out):
        if rng.random() < 0.06:
            out[i] = packets(x, rng); marks[i] |= 1 << KINDS.index("packets")
    return out, marks


def _group(job):
    tmp, seed, rows = job  # rows: (index, item of the pool)
    xs = [data.sound_of(r) for _, r in rows]
    ys, marks = spoil(xs, seed)
    lines = []
    for (k, r), y in zip(rows, ys):
        sf.write(f"{tmp}/{k}.wav", y, FS, subtype="FLOAT")
        lo, hi = (55, 1100) if r["kind"] == "singing" else (60, 600)
        lines.append((k, f"{tmp}/{k}.wav|{tmp}/{k}.npy|{lo}|{hi}"))
    return lines, marks


def build(name, threads=5, seconds=150, seed=1):
    """The damaged twin of a cache, frame by frame on the same places."""
    P = data.Pool(name)
    if (P.dir / "bad_env.npy").exists():
        print(name, "is ready")
        return
    t0, n = time.time(), sum(r["n"] for r in P.items)
    tmp = P.dir / "tmp_bad"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    new = {k: P.dir / f"{k}.new" for k in ("bad_env", "bad_perf", "bad_kind")}
    env = np.lib.format.open_memmap(new["bad_env"], "w+", np.uint8, (n, 240))
    perf = np.lib.format.open_memmap(new["bad_perf"], "w+", np.float32, (n, 5))
    kind = np.zeros((len(P.items), 1), np.int32)
    order, groups, part, length = np.random.default_rng(seed).permutation(len(P.items)), [], [], 0
    for i in order.tolist():
        r = P.items[i]
        part.append((i, r)); length += r["n"]
        if length * data.HOP / FS > seconds:
            groups.append(part); part, length = [], 0
    groups += [part] if part else []
    done = 0
    with ProcessPoolExecutor(threads) as ex:
        for b in range(0, len(groups), 4 * threads):
            got = list(ex.map(_group, [(tmp.as_posix(), seed * 100000 + b + k, g) for k, g in enumerate(groups[b: b + 4 * threads])]))
            lines = [l for ls, _ in got for l in ls]
            for (ls, marks) in got:
                for (k, _), m in zip(ls, marks):
                    kind[k] = m
            (tmp / "list.txt").write_text("\n".join(l for _, l in lines), encoding="utf-8")
            subprocess.run([str(data.LAB), "analyse", str(tmp / "list.txt"), str(threads)], check=True, capture_output=True)
            for k, _ in lines:
                r, t = P.items[k], np.load(tmp / f"{k}.npy")
                m = min(len(t), r["n"]); s = slice(r["at"], r["at"] + m)
                env[s] = np.clip(np.rint((t[:m, 5:] + 160) / STEP), 0, 255); perf[s] = t[:m, :5]
                done += r["n"]
            for f in tmp.iterdir():
                f.unlink()
            print(f"  {name} {100 * done / n:.0f} % {time.time() - t0:.0f} s", flush=True)
    env.flush(); perf.flush()
    del env, perf
    with open(new["bad_kind"], "wb") as f:
        np.save(f, kind)
    shutil.rmtree(tmp)
    for k, f in new.items():
        os.replace(f, P.dir / f"{k}.npy")
    print(f"{name}: damaged twin in {time.time() - t0:.0f} s", flush=True)


def undamaged(name, count=20):
    """Untouched recordings have to come out as they went in, or the twins lie in the wrong place. Largest difference in dB of a mean over a recording."""
    P = data.Pool(name)
    ids = np.random.default_rng(1).permutation(np.flatnonzero(np.asarray(P.bad_kind)[:, 0] == 0))[:count]
    return max(float(np.sqrt(np.square(P.slice("env", i).astype(np.float32)[:, 80:160] - (P.slice("bad_env", i).astype(np.float32)[:, 80:160] * STEP - 160)).mean())) for i in ids)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        build(p)
        far = undamaged(p)
        print(f"{p}: untouched recordings differ by {far:.2f} dB" + ("" if far < 0.5 else "   WRONG PLACE"), flush=True)
