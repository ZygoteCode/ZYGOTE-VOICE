"""Recordings, splits and the frame caches that everything is learnt from.

Only corpora whose licence allows distributed weights (docs/datasets/dataset_registry.md). A speaker belongs to one split, for good:
the choice is a hash of the name. PTDB-TUG and vocadito are never touched here; they only serve for final figures."""
import csv, hashlib, json, os, shutil, subprocess, threading, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf

from . import audio

CACHE = audio.ROOT / "ML/cache"
LAB = Path(os.environ.get("ZV_LAB") or audio.ROOT / "build/release-dsp/Tools/zvoice_lab.exe")  # long jobs take a copy: a program in use cannot be built again
FS, HOP = 44100, 512
S = audio.SPEECH
# Children: their voices are never analysed, learnt from or measured (docs/datasets/dataset_registry.md, rule 7).
MINORS = {("tsp", "CA"), ("tsp", "CB"), ("aishell3", "SSB0393"), ("aishell3", "SSB1126")}
HELD_SINGERS = {"female7", "female8", "female9", "male9", "male10", "male11"}  # the same ones as in the sister projects
# GTSinger (CC BY-NC-SA 4.0): whatever learns from it is published under the same licence, apart from the code. The two singers with the most
# songs in common, phrase by phrase, choose between networks; an Italian one serves for final figures only.
GTSINGER = audio.ROOT / "ML/data/gtsinger"
GT_SPLIT = {"ZH-Alto-1": "valid", "ZH-Tenor-1": "valid", "IT-Bass-2": "test"}
# Sung Italian of GTSinger is learnt from since 26 December 2026, by the owner's decision (tune.py, shelf "italian_songs"). One song or two of each of the three singers are never learnt: the exam.
KEPT_SONGS = {("IT-Soprano-1", "pur dicesti"), ("IT-Soprano-1", "tuca tuca"), ("IT-Bass-1", "Ombra mai fu"), ("IT-Bass-2", "O cessate di piagarmi")}


def split_of(corpus, speaker):
    if corpus == "vocalset":
        return "test" if speaker in HELD_SINGERS else ("valid" if speaker in ("female6", "male8") else "train")
    if corpus == "emovo":  # six actors, the same fourteen sentences, seven emotions: only ever an exam
        return "test"
    if corpus == "gtsinger":
        return GT_SPLIT.get(speaker, "train")
    h = int(hashlib.sha256(f"{corpus}/{speaker}".encode()).hexdigest()[:8], 16) % 100
    return "test" if h < 8 else ("valid" if h < 14 else "train")


EMO, EMOVO = audio.ROOT / "ML/data/corpora/emozionalmente/files/emozionalmente", audio.ROOT / "ML/data/corpora/emovo/EMOVO dataset"
FEELINGS = dict(dis="disgust", gio="joy", neu="neutrality", pau="fear", rab="anger", sor="surprise", tri="sadness")


def recordings(corpora=("vctk", "librivox", "aishell3", "tsp", "vocalset", "gtsinger", "emozionalmente")):
    """dict(corpus, speaker, path, kind, lang) of every recording of an adult."""
    return (r for r in _recordings(corpora) if (r["corpus"], r["speaker"]) not in MINORS)


def _recordings(corpora):
    if "vctk" in corpora:
        for d in sorted((S / "vctk").iterdir()):
            for f in sorted(d.glob("*.flac")):
                yield dict(corpus="vctk", speaker=d.name, path=str(f), kind="speech", lang="en")
    if "librivox" in corpora:
        # Only readers that passed the quality check of the sister project: 44 dB of range, band beyond 9 kHz.
        good = set()
        for part in ("train", "valid", "final"):
            p = audio.DEV / f"ZYGOTE-REPAIR/ML/cache/books.{part}.json"
            if p.exists():
                good |= {Path(n["file"]).stem for n in json.loads(p.read_text(encoding="utf-8"))["notes"]}
        for d in sorted(x for x in (S / "librivox").iterdir() if x.is_dir() and not x.name.startswith("books")):
            for f in sorted(d.glob("*.mp3")):
                if not good or f.stem in good:
                    yield dict(corpus="librivox", speaker=f.stem.split("_")[0], path=str(f), kind="speech", lang=d.name)
    if "librivox_it" in corpora:  # tools/librivox_it.py; the same readers as in "librivox", so the same split. check: whoever uses them listens first (tune.quiet)
        for f in sorted((audio.ROOT / "ML/data/corpora/librivox_it/files").glob("*.mp3")): yield dict(corpus="librivox", speaker=f.stem.split("_")[0], path=str(f), kind="speech", lang="Italian", check=True)
    if "aishell3" in corpora:
        quiet = set()  # speakers with at least 42 dB between voice and background
        for part in ("train", "valid", "final"):
            p = audio.DEV / f"ZYGOTE-REPAIR/ML/cache/readers.{part}.json"
            if p.exists():
                quiet |= {n["file"] for n in json.loads(p.read_text(encoding="utf-8"))["notes"]}
        for d in sorted(x for x in (S / "aishell3").iterdir() if not quiet or x.name in quiet):
            for f in sorted(d.glob("*.flac")):
                yield dict(corpus="aishell3", speaker=d.name, path=str(f), kind="speech", lang="Chinese")
    if "tsp" in corpora:
        for d in sorted(x for x in (S / "tsp/48k").iterdir() if x.is_dir()):
            for f in sorted(d.glob("*.wav")):
                yield dict(corpus="tsp", speaker=d.name, path=str(f), kind="speech", lang="en")
    if "vocalset" in corpora:
        for d in sorted(x for x in audio.SINGING.iterdir() if x.is_dir()):
            for f in sorted(d.rglob("*.wav")):
                if "lip_trill" in f.name or "inhaled" in f.name:  # no vowel, or breathed inwards
                    continue
                yield dict(corpus="vocalset", speaker=d.name, path=str(f), kind="speech" if "spoken" in str(f.parent) else "singing", lang="mixed")
    if "emozionalmente" in corpora and EMO.exists():
        # Fourteen of the 431 actors are minors; of the others what the listeners found well recorded. sure: most of them heard the emotion that was meant.
        table = lambda n: list(csv.DictReader(open(EMO / "metadata" / n, encoding="utf-8", errors="replace")))
        grown, votes = {r["username"] for r in table("users.csv") if r["age"].isdigit() and int(r["age"]) >= 18}, {}
        for r in table("evaluations.csv"): votes.setdefault(r["file_name"], []).append((r["audio_quality"] == "good", r["emotion_recognized"]))
        for r in table("samples.csv"):
            v = votes.get(r["file_name"], [])
            if r["actor"] in grown and v and sum(g for g, _ in v) >= 0.6 * len(v):
                yield dict(corpus="emozionalmente", speaker=r["actor"][:12], path=str(EMO / "audio" / r["file_name"]), kind="speech", lang="Italian", emotion=r["emotion_expressed"], sure=sum(e == r["emotion_expressed"] for _, e in v) >= 0.5 * len(v))
    if "emovo" in corpora and EMOVO.exists():
        for f in sorted(EMOVO.glob("*/*.wav")):
            feeling, actor, sentence = f.stem.split("-"); yield dict(corpus="emovo", speaker=actor, path=str(f), kind="speech", lang="Italian", emotion=FEELINGS[feeling], sentence=sentence, sure=True)
    if "singers" in corpora:  # tools/free_singing.py: students, amateurs and actors of the Peking opera, about a hundred people; where nobody says who sings, every song is a person
        c = audio.ROOT / "ML/data/corpora"; who = dict(lmssd=lambda f: f.stem.split("_")[4], ursing=lambda f: f.stem, n20em=lambda f: f.stem.rpartition("-")[0], jingju=lambda f: f.parent.name)
        for k, of in who.items():
            for f in sorted((c / k).rglob("*.wav")): yield dict(corpus=k, speaker=f"{k}/{of(f)}", path=str(f), kind="singing", lang="mixed", pauses=True)
    if "gtsinger" in corpora and (GTSINGER / "index.json").exists():
        seen = set()  # some takes are there twice under two techniques
        for r in json.loads((GTSINGER / "index.json").read_text(encoding="utf-8")):
            if r["sha256"] not in seen:
                seen.add(r["sha256"])
                yield dict(corpus="gtsinger", speaker=r["singer"], path=str(GTSINGER / r["file"]), kind="speech" if r["group"] == "Paired_Speech_Group" else "singing", lang=r["language"], song=r["song"], technique=r["technique"], group=r["group"].replace("_Group", ""), number=r["n"])


def basis(name="hubert_base", layer=12):
    """Mean and whitened principal axes of the content vectors (256 of 768 keep 97.5 % of the variance). Fixed once, part of the model."""
    f = audio.ROOT / f"ML/exports/content_basis_{name}_{layer}.npz"
    if not f.exists():
        import torch
        a = getattr(Pool("quick_train"), f"content_{name}{layer}")
        x = torch.from_numpy(np.asarray(a[::5], np.float32)).double()
        m = x.mean(0)
        v, u = torch.linalg.eigh(torch.cov(x.T))
        u = u[:, -256:].flip(1) / v[-256:].flip(0).sqrt()
        u = u * torch.sign(u[u.abs().argmax(0), torch.arange(256)])
        f.parent.mkdir(exist_ok=True)
        np.savez(f, mean=m.float().numpy(), axes=u.float().numpy())
    return np.load(f)


def load_clean(path, seconds=None, start=0.0):
    """The recording at 44.1 kHz without studio rumble (zero phase) and the same at 16 kHz. One transform serves both: its length is
    a multiple of 441, so the lower rate is a cut in the spectrum."""
    x = audio.load(path, FS, start, seconds)
    x = x[: len(x) // HOP * HOP]
    if len(x) < FS // 2 or np.abs(x).max() < 1e-4:
        return None
    size = 441 * 1024
    while size < len(x) + FS // 2:
        size *= 2
    X = np.fft.rfft(x, size)
    f = np.fft.rfftfreq(size, 1 / FS)
    X *= 1 / (1 + (45.0 / np.maximum(f, 1e-3)) ** 6)
    small = size // 441 * 160
    n16 = len(x) * 160 // 441
    fade = np.clip((8000 - f[: small // 2 + 1]) / 200, 0, 1)
    return np.fft.irfft(X, size)[: len(x)].astype(np.float32), (np.fft.irfft(X[: small // 2 + 1] * fade, small) * small / size)[:n16].astype(np.float32)


def sound_of(r):
    """The samples that the frames of an item of a pool were made from: a chapter of LibriVox is read from its fifteenth second on."""
    return load_clean(r["path"], (r["n"] + 1) * HOP / FS if r.get("start") else None, r.get("start", 0.0))[0][: r["n"] * HOP]


def decode(job):
    """Worker process: one recording to the files the analyser and the networks read."""
    k, r, tmp, seconds = job
    try:
        got = load_clean(r["path"], seconds, r.get("start", 0.0))
    except subprocess.CalledProcessError:
        return None
    if got is None:
        return None
    x, x16 = got
    stem = f"{tmp}/{k}"
    sf.write(stem + ".wav", x, FS, subtype="FLOAT")
    np.save(stem + ".16k.npy", x16)
    lo, hi = (55, 1100) if r["kind"] == "singing" else (60, 600)
    return f"{stem}.wav|{stem}.npy|{lo}|{hi}"


class Pool:
    """Concatenated frames of many recordings, memory-mapped.
    perf: f0, slope, curve, voicing, loudness. env: 80 harmonic, 80 noise and 80 plain bands in dB. mel: natural log, as the vocoder wants it."""
    def __init__(self, name, folder=None):
        self.dir, self.lines = Path(folder or CACHE) / name, threading.local()
        self.items = json.loads((self.dir / "index.json").read_text(encoding="utf-8"))
        assert not any((r["corpus"], r["speaker"]) in MINORS for r in self.items), f"{name}: run drop_minors() first"
        for f in self.dir.glob("*.npy"):
            setattr(self, f.stem, np.load(f, mmap_mode="r"))
        self.speakers = {}
        for i, r in enumerate(self.items):
            self.speakers.setdefault(r["speaker"], []).append(i)

    def read(self, name, at, n):
        """Frames at .. at + n of one array, read in one piece. Through the memory map every page of 4 KB is a question of its own to the disk
        as soon as other programs need the memory, and a batch then takes ten times as long. Any thread may ask."""
        a = getattr(self, name)
        files = self.lines.__dict__
        if name not in files:
            files[name] = open(self.dir / (name + ".npy"), "rb", buffering=0)
        row = a.dtype.itemsize * a.shape[1]
        out = np.empty((max(0, min(n, len(a) - at)), a.shape[1]), a.dtype)
        view, got = memoryview(out).cast("B") if out.size else b"", 0
        files[name].seek(a.offset + at * row)
        while got < len(view):
            k = files[name].readinto(view[got:])
            if not k:
                raise IOError(f"{self.dir / name} ends too early")
            got += k
        return out

    def slice(self, name, i):
        r = self.items[i]
        a, n = (r["at50"], r["n50"]) if name.startswith("content") else (r["at"], r["n"])  # what a Listener heard (ear_...) is on the frame clock
        return self.read(name, a, n)  # what is only read never fills the memory of the program

    def on_frames(self, i, name=""):
        """Content vectors on the frame clock."""
        c = np.asarray(self.slice("content_" + name if name else "content", i), np.float32)
        return at_frames(c, self.items[i]["n"])


def at_frames(c, n):
    """50 vectors per second (centres at 12.5 ms + 20 ms i) -> frames (centres at (t + 0.5) hop)."""
    pos = ((np.arange(n) + 0.5) * HOP / FS - 0.0125) / 0.02
    pos = np.clip(pos, 0, len(c) - 1)
    a = np.minimum(pos.astype(int), max(len(c) - 2, 0))
    f = (pos - a)[:, None].astype(np.float32)
    return c[a] * (1 - f) + c[np.minimum(a + 1, len(c) - 1)] * f


class Writer:
    """Grows .npy files piece by piece; the header is written at the end."""
    def __init__(self, folder):
        self.dir, self.files = folder, {}

    def add(self, name, a):
        if name not in self.files:
            self.files[name] = [open(self.dir / (name + ".raw"), "wb"), 0, a.shape[1], a.dtype]
        f = self.files[name]
        assert a.shape[1] == f[2] and a.dtype == f[3]
        f[0].write(np.ascontiguousarray(a).tobytes())
        f[1] += len(a)

    def close(self):
        for name, (f, n, c, t) in self.files.items():
            f.close()
            raw = self.dir / (name + ".raw")
            with open(self.dir / (name + ".npy"), "wb") as g:
                np.lib.format.write_array_header_1_0(g, dict(descr=np.lib.format.dtype_to_descr(t), fortran_order=False, shape=(n, c)))
                with open(raw, "rb") as r:
                    shutil.copyfileobj(r, g, 1 << 24)
            raw.unlink()


def build(name, wanted, contents=(), seconds=None, threads=5, batch=128, device="cuda", project=False, mel_too=True):
    """wanted: list of recordings. contents: {(model, layer), ...}; project: only their 256 principal numbers, as "content". Decodes, analyses with the plug-in's own code, transforms."""
    import torch
    from . import hubert, vocoder
    folder = CACHE / name
    if (folder / "index.json").exists():
        print(name, "is ready")
        return Pool(name)
    shutil.rmtree(folder, ignore_errors=True)
    tmp = folder / "tmp"
    tmp.mkdir(parents=True)
    w, index, at, at50, t0 = Writer(folder), [], 0, 0, time.time()
    models = {}
    for model, layer in contents:
        models.setdefault(model, []).append(layer)
    nets = {m: hubert.load(m, device) for m in models}
    axes = {(m, l): tuple(torch.from_numpy(basis(m, l)[k]).to(device) for k in ("mean", "axes")) for m, l in contents} if project else {}
    mel = vocoder.Mel().to(device)
    pool = ProcessPoolExecutor(threads)
    for b in range(0, len(wanted), batch):
        part = wanted[b: b + batch]
        got = list(pool.map(decode, [(k, r, tmp.as_posix(), seconds) for k, r in enumerate(part)], chunksize=4))
        (tmp / "list.txt").write_text("\n".join(g for g in got if g), encoding="utf-8")
        subprocess.run([str(LAB), "analyse", str(tmp / "list.txt"), str(threads)], check=True, capture_output=True)
        for k, (r, g) in enumerate(zip(part, got)):
            if g is None:
                continue
            x, x16 = sf.read(tmp / f"{k}.wav", dtype="float32")[0], np.load(tmp / f"{k}.16k.npy")
            t = np.load(tmp / f"{k}.npy")
            n = min(len(t), len(x) // HOP)
            with torch.inference_mode():
                if mel_too:
                    w.add("mel", mel(torch.from_numpy(x)[None].to(device))[0].T[:n].half().cpu().numpy())
                n50 = 0
                for model, layers in models.items():
                    # Long recordings in pieces of 30 s with a second of overlap on both sides.
                    outs = {l: [] for l in layers}
                    step, over = 30 * 16000, 16000
                    for a in range(0, max(1, len(x16) - 400), step):
                        s0, s1 = max(0, a - over), min(len(x16), a + step + over)
                        with torch.autocast(device, torch.float16):
                            h = nets[model](torch.from_numpy(x16[s0:s1])[None].to(device), tuple(layers))
                        i0, i1 = (a - s0) // 320, (a - s0) // 320 + step // 320
                        for l, y in zip(layers, h):
                            y = y[0, i0: i1 if s1 < len(x16) else None].float()
                            if project:
                                y = (y - axes[model, l][0]) @ axes[model, l][1]
                            outs[l].append(y.half().cpu().numpy())
                    for l in layers:
                        c = np.concatenate(outs[l])
                        n50 = len(c)
                        w.add("content" if project else f"content_{model}{l}", c)
            if len(t) < n or not np.isfinite(t).all():
                raise RuntimeError(f"analysis of {r['path']}")
            w.add("perf", t[:n, :5].astype(np.float32))
            w.add("env", t[:n, 5:].astype(np.float16))
            index.append(dict(r, at=at, n=n, at50=at50, n50=n50))
            at, at50 = at + n, at50 + n50
        for f in tmp.iterdir():
            f.unlink()
        torch.cuda.empty_cache()  # every length leaves its own blocks behind, and the card belongs to others too
        if b // batch % 8 == 0:
            print(f"  {name} {b + len(part)}/{len(wanted)} {time.time() - t0:.0f} s", flush=True)
    pool.shutdown()
    w.close()
    shutil.rmtree(tmp)
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    print(f"{name}: {len(index)} recordings, {len({r['speaker'] for r in index})} speakers, {at * HOP / FS / 3600:.2f} h in {time.time() - t0:.0f} s")
    return Pool(name)


def refresh(name, seconds=None, threads=6, batch=256):
    """The analyser has changed: pitch and envelopes of a cache again, everything else stays."""
    folder = CACHE / name
    P = Pool(name)
    tmp = folder / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    t0 = time.time()
    perf, env = np.array(P.perf), np.array(P.env)
    with ProcessPoolExecutor(threads) as pool:
        for b in range(0, len(P.items), batch):
            part = P.items[b: b + batch]
            got = list(pool.map(decode, [(k, r, tmp.as_posix(), seconds) for k, r in enumerate(part)], chunksize=4))
            (tmp / "list.txt").write_text("\n".join(got), encoding="utf-8")
            subprocess.run([str(LAB), "analyse", str(tmp / "list.txt"), str(threads)], check=True, capture_output=True)
            for k, r in enumerate(part):
                t = np.load(tmp / f"{k}.npy")[: r["n"]]
                perf[r["at"]: r["at"] + r["n"]], env[r["at"]: r["at"] + r["n"]] = t[:, :5], t[:, 5:]
            for f in tmp.iterdir():
                f.unlink()
    for n in ("perf", "env"):
        delattr(P, n)
    np.save(folder / "perf.new.npy", perf); np.save(folder / "env.new.npy", env)
    for n in ("perf", "env"):
        os.replace(folder / f"{n}.new.npy", folder / f"{n}.npy")
    shutil.rmtree(tmp)
    print(f"{name}: envelopes again in {time.time() - t0:.0f} s")


def drop_minors(name):
    """Takes speakers that must not be in a cache out of its files."""
    folder = CACHE / name
    items = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    keep = [r for r in items if (r["corpus"], r["speaker"]) not in MINORS]
    if len(keep) == len(items):
        print(name, "holds none")
        return
    for f in folder.glob("*.npy"):
        a = np.load(f, mmap_mode="r")
        at, n = ("at50", "n50") if f.stem.startswith("content") else ("at", "n")
        out = np.lib.format.open_memmap(folder / (f.stem + ".new"), "w+", a.dtype, (sum(r[n] for r in keep), a.shape[1]))
        p = 0
        for r in keep:
            out[p: p + r[n]] = a[r[at]: r[at] + r[n]]
            p += r[n]
        del out, a
        os.replace(folder / (f.stem + ".new"), f)
    p = p50 = 0
    for r in keep:
        r["at"], r["at50"] = p, p50
        p, p50 = p + r["n"], p50 + r["n50"]
    (folder / "index.json").write_text(json.dumps(keep), encoding="utf-8")
    print(f"{name}: {len(items) - len(keep)} recordings taken out")


def _mel(r):
    """Worker process: mel spectrogram of one item of a pool as BigVGAN wants it, computed without the card (the same numbers as vocoder.Mel)."""
    from scipy import fft
    from .measure import mel_bank
    x, n = sound_of(r), r["n"]
    y = np.pad(x, (768, 768), mode="reflect")
    bank, window, out = mel_bank(FS, 2048, 128).astype(np.float32), np.hanning(2049)[:-1].astype(np.float32), np.empty((n, 128), np.float16)
    f = np.lib.stride_tricks.sliding_window_view(y, 2048)[::HOP]
    for a in range(0, n, 512):
        s = fft.rfft(f[a: a + 512] * window, axis=1)
        out[a: a + 512] = np.log(np.maximum(np.sqrt(s.real ** 2 + s.imag ** 2 + 1e-9) @ bank.T, 1e-5))
    return out


def add_mel(name, threads=3):
    """mel.npy for a cache that was built without it: 256 bytes a frame, 5.5 GB for everything."""
    P = Pool(name)
    if (P.dir / "mel.npy").exists():
        print(name, "has it")
        return
    t0, w = time.time(), Writer(P.dir)
    with ProcessPoolExecutor(threads) as ex:
        for k, m in enumerate(ex.map(_mel, P.items, chunksize=4)):
            w.add("mel", m)
            if k % 2000 == 1999:
                print(f"  {name} {k + 1}/{len(P.items)} {time.time() - t0:.0f} s", flush=True)
    w.close()
    print(f"{name}: spectrograms in {time.time() - t0:.0f} s", flush=True)
