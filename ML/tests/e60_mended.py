"""Finished sound of the restoration, made by the plug-in's own engine: voices that nobody has learnt from are damaged in ten ways, repaired, and held
against what they were. Distance of the spectra below and above 3.8 kHz (dB, level taken out), the voice (ECAPA, 1 = the same recording) and the words
(distance of HuBERT's content, 0 = the same).
   python -m tests.e60_mended <models> [kinds=telephone,cleaned] name="settings" ...   (inside ML/)      settings as for perform; restoreOn=1 is added
With samePerson=1 the engine is given half a minute of good recordings of the same voice; a name that ends in ! goes through the large engine, card 0."""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, firwin2

from zvista import damage, data, ears, hear, restore
from zvista.measure import to16k
from zvista.rep import CENTRES

FS = data.FS
KINDS = ("nothing", "colour", "overload", "compressor", "gate", "cleaned", "resampled", "telephone", "call", "media")


def coloured(x, rng):
    g = torch.Generator(); g.manual_seed(int(rng.integers(1 << 30)))
    c = restore.curves(12, g, "cpu")[:, 0].numpy()
    c = c[int(np.argmax(np.abs(c - np.median(c, 1, keepdims=True)).mean(1)))]  # the worst of a dozen
    f = np.concatenate([[0], CENTRES, [FS / 2]]); a = 10 ** (np.clip(np.concatenate([c[:1], c, c[-1:]]), -60, 24) / 20)
    return fftconvolve(x, firwin2(2047, f, a, fs=FS), "same")


def cases(each=6, seconds=6.0, seed=11):
    """[(name, kind of damage, spoken or sung, damaged wav, clean wav, good recordings of the same voice)]"""
    folder = hear.OUT / f"damaged_{each}_{seconds:g}"; folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pool = {k: [r for r in data.recordings(c) if data.split_of(r["corpus"], r["speaker"]) == "valid" and r["kind"] == k] for k, c in (("speech", ("vctk", "librivox")), ("singing", ("gtsinger", "vocalset")))}
    out = []
    for kind in KINDS:
        for i in range(each):
            sung = "singing" if i % 2 else "speech"
            name = f"{kind}_{i}"
            f, g, h = folder / f"{name}.wav", folder / f"{name}_clean.wav", folder / f"{name}_own.wav"
            if not f.exists():
                while True:
                    r = pool[sung][int(rng.integers(len(pool[sung])))]
                    got = data.load_clean(r["path"], seconds, float(rng.uniform(0, 60)) if r["corpus"] == "librivox" else 0.0)
                    if got is None or len(got[0]) < 3 * FS or np.abs(got[0]).max() < 1e-3: continue
                    x = got[0].astype(np.float32) * (0.1 / damage.loud(got[0]))
                    if kind == "nothing": y = x
                    elif kind == "colour": y = coloured(x, rng)
                    elif kind in ("telephone", "call", "media"): y = damage.through(x, damage.codec_of(rng, kind))
                    else: y = getattr(damage, kind)(x, rng)
                    if y is not None: break
                sf.write(f, np.asarray(y, np.float32), FS, subtype="FLOAT"); sf.write(g, x, FS, subtype="FLOAT")
                own = [q for q in pool[sung] if q["speaker"] == r["speaker"] and q["corpus"] == r["corpus"] and q["path"] != r["path"]]
                part = lambda q: data.load_clean(q["path"], 30.0, 70.0 if q["corpus"] == "librivox" else 0.0)
                if r["corpus"] == "librivox": own = [r]  # another minute of the same chapter
                z = [v[0] for q in own[:: max(1, len(own) // 12)][:12] if (v := part(q)) is not None]
                z = np.concatenate(z)[: 30 * FS] if z else x
                sf.write(h, z * (0.1 / damage.loud(z)), FS, subtype="FLOAT")
            out.append((name, kind, sung, f, g, h))
    return out


def picture(x):
    """128 mel bands in dB and the loudness of every frame."""
    n = 2048
    F = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2), n)[::512] * np.hanning(n), axis=1)) ** 2
    m = 2595 * np.log10(1 + np.array([80.0, 16000.0]) / 700); e = 700 * (10 ** (np.linspace(m[0], m[1], 129) / 2595) - 1)
    f = np.fft.rfftfreq(n, 1 / FS);
    S = np.concatenate([np.zeros((len(F), 1)), np.cumsum(F, 1)], 1)
    at = np.searchsorted(f, e); at[1:] = np.maximum(at[1:], at[:-1] + 1)
    return 10 * np.log10((S[:, at[1:]] - S[:, at[:-1]]) / (at[1:] - at[:-1]) + 1e-9), e


def distance(x, y):
    n = min(len(x), len(y)); (A, e), (B, _) = picture(x[:n]), picture(y[:n])
    l = A[:, :90].max(1); w = l > np.quantile(l, 0.95) - 35
    A, B = np.maximum(A[w], l[w][:, None] - 70), np.maximum(B[w] - np.median((B - A)[w][:, 10:60]), l[w][:, None] - 70)
    d = np.abs(A - B)
    return d[:, e[1:] < 3800].mean(), d[:, e[1:] >= 3800].mean()


def main(models, *trials):
    C = cases()
    if trials and trials[0].startswith("kinds="):
        C = [c for c in C if c[1] in trials[0][6:].split(",")]; trials = trials[1:]
    todo = [("as it came", None, 0.0)]
    for t in trials:
        name, settings = t.split("=", 1)
        d = hear.OUT / f"mended_{name.replace('!', '_large')}"; d.mkdir(parents=True, exist_ok=True)
        (d / "jobs.txt").write_text("\n".join(f"{f}|{d / (n + '.wav')}|{h if 'samePerson=1' in settings else ''}|{60 if s == 'speech' else 55}|{600 if s == 'speech' else 1100}|quality=2;restoreOn=1;{settings}" for n, _, s, f, _, h in C), encoding="utf-8")
        t0 = time.time()
        p = subprocess.run([str(data.LAB), "perform", str(Path(models).resolve()), str(d / "jobs.txt"), "6"] + ([str(data.audio.ROOT / "ML/data/large"), "0"] if name.endswith("!") else []), capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-800:]
        todo.append((name, d, time.time() - t0))
    E = ears.Ears()
    read = lambda f: sf.read(f, dtype="float32")[0]
    with ThreadPoolExecutor(6) as ex:
        clean = list(ex.map(read, [c[4] for c in C]))
        low = [to16k(x, FS).astype(np.float32) for x in clean]
        H, K = [E.stranger.heard(x) for x in low], [E.content(x) for x in low]
        rows = {}
        for name, d, spent in todo:
            X = list(ex.map(read, [c[3] if d is None else d / (c[0] + ".wav") for c in C]))
            D = list(ex.map(distance, clean, X))
            for (n, kind, sung, *_), x, y, h, k, dd in zip(C, low, X, H, K, D):
                y = to16k(y, FS).astype(np.float32)
                c = E.content(y); m = min(len(c), len(k)); loud = ears.loud_part(x)[np.minimum(np.arange(m), len(x) // 320 - 1)]
                rows.setdefault(name, []).append((*dd, float(E.stranger.heard(y) @ h), float(np.sqrt(np.mean((c[:m][loud] - k[:m][loud]) ** 2)))))
            print(f"{name}: {spent:.0f} s", flush=True)
    kinds = np.array([c[1] for c in C]); sung = np.array([c[2] == "singing" for c in C])
    for part in [*KINDS, "ALL DAMAGE", "of it spoken", "of it sung"]:
        if part in KINDS and part not in kinds: continue
        k = kinds == part if part in KINDS else (kinds != "nothing") & (sung if part.endswith("sung") else ~sung if part.endswith("spoken") else True)
        print(f"{part:14s}" + "   ".join(f"{n}: {' / '.join(f'{v:.2f}' for v in np.array(r)[k].mean(0))}" for n, r in rows.items()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
