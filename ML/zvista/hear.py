"""The finished sound before the judges: conversions by the engine of the plug-in itself, between voices that nobody has learnt from.

    python -m zvista.hear <folder with .zvn files> [quality 0..2] [seconds of reference]        (inside ML/)"""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf

from . import audio, data, ears

OUT = audio.ROOT / "ML/runs/heard"


def clip(paths, seconds):
    x = [data.load_clean(p)[0] for p in paths]
    x = np.concatenate(x)[: int(seconds * data.FS)]
    return x / max(1e-3, np.abs(x).max()) * 0.5


def common(kind):
    """Voices of the training split on the same microphones: what they share is no voice. kind: speech, singing (exercises), songs."""
    f = OUT / f"common_{kind}.npz"
    if not f.exists():
        rng = np.random.default_rng(1)
        by = {}
        for r in data.recordings(dict(speech=("vctk",), singing=("vocalset",), songs=("gtsinger",))[kind]):
            if data.split_of(r["corpus"], r["speaker"]) == "train" and r["kind"] == ("speech" if kind == "speech" else "singing"):
                by.setdefault(r["speaker"], []).append(r["path"])
        who = [by[k] for k in rng.permutation(sorted(by))[:40]]
        x = [data.load_clean(p[int(rng.integers(len(p)))])[1][: 7 * 16000] for p in who for _ in range(1 if kind == "speech" else 3)]
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(f, **{str(i): v for i, v in enumerate(x)})
    z = np.load(f)
    return [z[k] for k in z.files]


def cases(seconds, split="valid", speech=24, song=12, seed=4):
    """(name, kind, source wav, reference wav, another sentence of the target) - the same for every network. kind: speech, singing
    (exercises of VocalSet) or songs (GTSinger)."""
    rng = np.random.default_rng(seed)
    folder = OUT / f"cases_{split}_{seconds:g}"
    folder.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in data.recordings(("vctk", "vocalset", "librivox", "gtsinger")):
        if data.split_of(r["corpus"], r["speaker"]) == split:
            by.setdefault((r["corpus"] if r["corpus"] != "librivox" else "vctk", r["speaker"]), []).append(r)
    voices = {k: sorted(v, key=lambda r: r["path"]) for k, v in by.items()}
    say = [k for k in voices if k[0] == "vctk" and k[1].startswith("p") and len(voices[k]) > 20]
    sing = [k for k in voices if k[0] == "vocalset"]
    jobs = []
    pairs = [(a, b) for a in say for b in say if a != b]
    for j in rng.permutation(len(pairs))[:speech]:
        jobs.append(("speech", *pairs[j]))
    pairs = [(a, b) for a in sing for b in sing if a != b]
    for j in range(song):
        jobs.append(("singing", *pairs[j % len(pairs)]))
    songs = [k for k in voices if k[0] == "gtsinger"]
    pairs = [(a, b) for a in songs for b in songs if a != b]
    for j in range(song if pairs else 0):
        jobs.append(("songs", *pairs[j % len(pairs)]))
    out = []
    for i, (kind, a, b) in enumerate(jobs):
        stem = folder / f"{i:02d}_{kind}_{a[1]}_to_{b[1]}"
        names = [Path(f"{stem}.{p}.wav") for p in ("source", "reference", "target")]
        if not names[2].exists():
            ok = lambda k: [r["path"] for r in voices[k] if kind == "speech" or (r["kind"] == "singing" and (kind == "songs" or any(w in r["path"] for w in ("vibrato", "straight", "belt", "forte", "pp", "legato"))))]
            s, t = ok(a), ok(b)
            order = [t[k] for k in rng.permutation(len(t))]
            sf.write(names[0], clip([s[int(rng.integers(len(s)))] for _ in range(2)], 7), data.FS, subtype="FLOAT")
            sf.write(names[1], clip(order[3: 3 + int(seconds / 2) + 4], seconds), data.FS, subtype="FLOAT")
            sf.write(names[2], clip(order[:3], 7), data.FS, subtype="FLOAT")
        out.append((stem.name, kind, *names))
    return out


def judge(models, quality=2, seconds=30.0, settings="", split="valid", threads=6, keep=None):
    t0 = time.time()
    C = cases(seconds, split)
    folder = Path(keep or OUT / (Path(models).name + f"_q{quality}"))
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"{s}|{folder / (n + '.wav')}|{r}|{60 if k == 'speech' else 65}|{600 if k == 'speech' else 1100}|quality={quality};{settings}" for n, k, s, r, _ in C]
    (folder / "jobs.txt").write_text("\n".join(lines), encoding="utf-8")
    p = subprocess.run([str(data.LAB), "perform", str(models), str(folder / "jobs.txt"), str(threads)], capture_output=True, text=True)
    print(p.stdout.strip(), p.stderr.strip()[-400:], f"{time.time() - t0:.0f} s", flush=True)
    return score(C, folder, threads)


def score(C, folder, threads=6):
    """Judges the conversions <folder>/<name>.wav of the cases C, whoever has made them."""
    E, P = ears.Ears(), ears.Pitch()
    from .measure import to16k
    read = lambda f: to16k(sf.read(f, dtype="float32")[0], data.FS).astype(np.float32)
    with ThreadPoolExecutor(threads) as ex:
        files = {f: x for f, x in zip([str(f) for c in C for f in c[2:]] + [str(folder / (c[0] + ".wav")) for c in C], ex.map(read, [f for c in C for f in c[2:]] + [folder / (c[0] + ".wav") for c in C]))}
    rows = []
    for kind in ("speech", "singing", "songs"):
        part = [c for c in C if c[1] == kind]
        if part:
            E.background(common(kind))
        for n, k, s, r, t in part:
            x, ref, other, y = files[str(s)], files[str(r)], files[str(t)], files[str(folder / (n + ".wav"))]
            hr, hy = E.heard(ref), E.heard(y)
            to, back, real, before = E.alike(hy, hr), E.alike(hy, E.heard(x)), E.alike(E.heard(other), hr), E.alike(E.heard(x), hr)
            fx, fy = P(x), P(y)
            m = min(len(fx), len(fy)); both = (fx[:m] > 0) & (fy[:m] > 0)
            octaves = float(np.median(np.log2(fy[:m][both] / fx[:m][both]))) if both.any() else 0.0
            c = P.compare(x, y, octaves)
            rows.append(dict(name=n, kind=k, to=to, back=back, real=real, before=before, words=E.words(x, y), words_other=E.words(x, other),
                             octaves=octaves, cents=c[0], off=c[1], voicing=c[2]))
    return rows


def show(name, rows):
    for kind in ("speech", "singing", "songs"):
        R = [r for r in rows if r["kind"] == kind]
        if R:
            m = lambda k: float(np.nanmean([r[k] for r in R]))
            v = lambda k: " / ".join(f"{x:.2f}" for x in np.mean([r[k] for r in R], 0))  # inside, outside, ECAPA
            print(f"{name:20s}{kind:8s} like the target {v('to')} (the target itself {v('real')}, before {v('before')}), like the source {v('back')}"
                  f" | words moved {m('words') / m('words_other'):.2f} | pitch {m('cents'):.1f} ct, off {100 * m('off'):.1f} %, voicing changed {100 * m('voicing'):.1f} %", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    show(Path(a[0]).name, judge(Path(a[0]).resolve(), int(a[1]) if len(a) > 1 else 2, float(a[2]) if len(a) > 2 else 30.0))
