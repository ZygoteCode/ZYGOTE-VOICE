"""Teaches Seed-VC (seedvc.py) what it has not heard enough of: Italian first. It learns the way it has always learnt: a real voice has to come out when its own words come
in from another body, with some other seconds of the same person as an example. Ours are

  the other body   without a network: the recording is played faster or slower, which moves pitch and body together, and its spectral envelope is stretched and coloured on
                   top. Whisper hears the same words from a person of another size; the time that the faster playing takes away comes back by itself, because the words are
                   laid over the frames of the spectrogram anew
  the pitch        told at the middle of every frame and between the steps of the table (seedvc.Guide, fine), so that the delay of the published network can go away
  the moment       what is said and who says it is settled in the first tenth of the way from noise to voice: other words make the published network four times as wrong at its
                   beginning and change nothing after its middle. So most lessons are about the beginning (moment())
  silence          where a recording has nothing (a telephone ends at 8 kHz, an MP3 at 16) nothing is learnt

Only free recordings, so that what comes out can be published under the licence of the network (GPL-3.0): LibriVox (public domain), Emozionalmente, VCTK, VocalSet, URSing,
LM-SSD, JaCRC (CC BY 4.0), N20EMv2 (CC BY-SA 4.0, which may go into the GPL).

    python -m zvista.tune shelves                      once: the recordings as plain numbers, about 320 MB an hour        (inside ML/)
    python -m zvista.tune <run> --minutes 40           learns by the clock; a real training only on the owner's order. What it has learnt is kept every thousand steps
    python -m zvista.tune <new> --minutes 20 --start <run>        another training that starts from what a run has kept

Somebody else needs the card: put an empty file called "pause" into runs/<run>. It keeps everything and ends within seconds; what is left it does later, as if nothing had
happened, also after a crash or a power cut (everything is kept every twenty minutes, 3 GB, thrown away at the end):

    python -m zvista.tune <run> --on"""
import argparse, csv, json, math, os, shutil, threading, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from torch.utils.checkpoint import checkpoint

from . import damage, data, mouth, rmvpe, seedvc, vocoder, whisper

RUNS, SHELVES = data.audio.ROOT / "ML/runs", data.CACHE / "shelves"
HOP, FS, FLOOR = data.HOP, data.FS, math.log(1e-5)
SHARE = dict(librivox_italian=0.30, emozionalmente=0.13, vocalset=0.10, singers=0.14, italian_songs=0.16, vctk=0.07, voices=0.10)  # of the batches; what is not there is left out
SINGING = dict(vocalset=0.25, singers=0.40, italian_songs=0.35)  # and how often each of them is what has to be sung in a lesson between two people
TERMS = dict(italian_songs="GTSinger, CC BY-NC-SA 4.0")  # collections that ask for more than their name: a run that learns from them, or goes on from one that has, says so in terms.txt, and so does the file for the plug-in (graphs.pack)
POOR = ("emozionalmente", "n20em")  # telephones, laptops, 16 kHz: they teach what is said and by whom, but not how a voice sounds (Feeder.draw, loss),
FINE = 75  # and nothing from this band on (4 kHz): telephones swallow consonants
CROSS = 0.2  # of all batches: between two people, against forgetting
MORE = 8 * FS  # of every person, beside the example, for the numbers that say who he is


# ---- recordings ------------------------------------------------------------------------------------------------------------------

def quiet(x):
    """A quiet room (44 dB between voice and background) and a band beyond 9 kHz, as the sister project ZYGOTE REPAIR asks of read books."""
    n = len(x) // 882; e = 10 * np.log10(np.square(x[: n * 882].reshape(n, 882)).mean(1) + 1e-14); P = np.square(np.abs(np.fft.rfft(x[: len(x) // 4096 * 4096].reshape(-1, 4096) * np.hanning(4096)))).mean(0)
    return np.percentile(e, 90) - np.percentile(e, 5) >= 44 and np.flatnonzero(10 * np.log10(P / P.max() + 1e-20) > -75)[-1] * FS / 4096 >= 9000


RUMBLE = butter(3, 45.0, "highpass", fs=FS, output="sos")  # there and back it is the filter of data.load_clean


def joined(x, below=38.0, near=0.25):
    """A voice of a song without the bars in which it waits: what lies 38 dB under its loud places, but for a quarter of a second on both sides of any note."""
    k = 882; n = len(x) // k; e = 10 * np.log10(np.square(x[: n * k].reshape(n, k)).mean(1) + 1e-12); e = np.convolve(e, np.ones(5) / 5, "same"); w = int(near * FS / k); on = np.convolve(e > np.quantile(e, 0.95) - below, np.ones(2 * w + 1), "same") > 0.5
    cut = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0])); out, fade = [], np.sin(np.linspace(0, np.pi / 2, 441)) ** 2
    for a, b in zip(cut[::2], cut[1::2]): y = x[a * k: b * k].copy(); y[:441] *= fade; y[-441:] *= fade[::-1]; out.append(y)
    return np.concatenate(out) if out else x[:0]


def _load(r):
    try: x = sosfiltfilt(RUMBLE, data.audio.load(r["path"], FS, r.get("from", 0.0), r.get("seconds"))).astype(np.float32)
    except Exception: return None
    if r.get("pauses"): x = joined(x)
    if len(x) < FS or np.abs(x).max() < 1e-4 or r.get("check") and not quiet(x[FS // 2: -FS // 2]): return None
    return (np.clip(x / max(1e-3, np.abs(x).max()) * 0.6, -1, 1) * 32767).astype(np.int16)


def shelf(name, wanted, workers=6):
    """All recordings of a list one after the other in one file of 16-bit numbers."""
    d = SHELVES / name
    if (d / "index.json").exists(): print(name, "is ready"); return
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); t0, at, items = time.time(), 0, []
    with ProcessPoolExecutor(workers) as ex, open(d / "sound.raw", "wb") as f:
        for r, x in zip(wanted, ex.map(_load, wanted, chunksize=4)):
            if x is not None and len(x) > FS: x.tofile(f); items.append(dict({k: r[k] for k in ("corpus", "speaker", "kind", "lang", "what", "song") if k in r}, at=at, n=len(x), split=r.get("split") or data.split_of(r["corpus"], r["speaker"]))); at += len(x)
    (d / "index.json").write_text(json.dumps(items)); print(f"{name}: {len(items)} recordings of {len({i['speaker'] for i in items})} people, {at / FS / 3600:.2f} h in {time.time() - t0:.0f} s", flush=True)


def shelves():
    rng = np.random.default_rng(3)
    def some(rows, hours, seconds):  # everybody counts the same
        by = {}; [by.setdefault(r["speaker"], []).append(r) for r in rows]; out, n = [], int(hours * 3600 / seconds); order = [list(rng.permutation(len(v))) for v in by.values()]; rows = list(by.values())
        while len(out) < n and any(order):
            for v, o in zip(rows, order):
                if o and len(out) < n: out.append(v[o.pop()])
        return out
    L = list(data.recordings(("librivox", "librivox_it"))); shelf("librivox_italian", [r for r in L if r["lang"] == "Italian"]); who = {}; [who.setdefault((r["corpus"], r["speaker"]), r) for r in L if r["lang"] != "Italian"]
    # a minute of everybody else we have, in sixteen languages: so that it does not forget how different people are
    shelf("voices", [dict(r, **{"from": float(rng.uniform(5, 100)), "seconds": 75.0}) for r in who.values()] + some(list(data.recordings(("aishell3",))), 1.4, 3.2) + some(list(data.recordings(("tsp",))), 0.4, 2.4))
    shelf("emozionalmente", list(data.recordings(("emozionalmente",)))); shelf("vctk", some(list(data.recordings(("vctk",))), 6, 3.4)); shelf("vocalset", some([r for r in data.recordings(("vocalset",)) if r["kind"] == "singing"], 6, 8.8)); shelf("singers", list(data.recordings(("singers",))))
    shelf("italian_songs", [dict(r, split="kept" if (r["speaker"], r["song"]) in data.KEPT_SONGS else data.split_of("gtsinger", r["speaker"])) for r in data.recordings(("gtsinger",)) if r["lang"] == "Italian"])
    shelf("pairs", list(same_words()))


def enrol():
    """For the definitive training: all three Italian singers are learnt from. Whom a pilot kept back as a stranger becomes a lesson too, and the songs that no lesson ever has (data.KEPT_SONGS) tell on the
    way how it goes"""
    f = SHELVES / "italian_songs/index.json"; I = json.loads(f.read_text())
    if not any(i["split"] == "kept" for i in I): print("all are enrolled already"); return
    for i in I: i["split"] = {"test": "train", "kept": "test"}.get(i["split"], i["split"])
    t = f.with_suffix(".new"); t.write_text(json.dumps(I)); os.replace(t, f); n = lambda s: sum(i["n"] for i in I if i["split"] == s) / FS / 60; print(f"italian_songs: {n('train'):.0f} minutes of {len({i['speaker'] for i in I if i['split'] == 'train'})} singers in the lessons, {n('test'):.0f} kept")


def same_words():
    """What many people have said or sung: the eighteen sentences of Emozionalmente, each with seven emotions, the first twenty-four of VCTK, and the three songs of VocalSet ("Caro mio
    ben", "Dona nobis pacem", "Row, row"), with and without vibrato. what: the words, with their emotion or their way."""
    say = {r["file_name"]: r["sentence"] for r in csv.DictReader(open(data.EMO / "metadata/samples.csv", encoding="utf-8", errors="replace"))}; n = {w: i for i, w in enumerate(sorted(set(say.values())))}
    for r in data.recordings(("emozionalmente",)): yield dict(r, what=f"emo/{n[say[Path(r['path']).name]]}/{r['emotion']}")
    for r in data.recordings(("vctk",)):
        if (k := Path(r["path"]).stem.split("_")[1]) <= "024": yield dict(r, what=f"vctk/{k}")
    for r in data.recordings(("vocalset",)):
        k = Path(r["path"]).stem.replace(" ", "").split("_")[1:]
        if len(k) == 2 and k[0] in ("caro", "dona", "row"): yield dict(r, what=f"vocalset/{k[0]}/{k[1]}")


class Shelf:
    def __init__(self, name, split):
        """split: train, or everybody else; what is "kept" is in neither, but for the exam alone"""
        self.items = [i for i in json.loads((SHELVES / name / "index.json").read_text()) if i["split"] != "kept" and (i["split"] == "train") == (split == "train")]; self.x = np.memmap(SHELVES / name / "sound.raw", np.int16, "r"); self.of = {}
        for i in self.items: self.of.setdefault(i["speaker"], []).append(i)
        self.of = {k: v for k, v in self.of.items() if sum(i["n"] for i in v) > 30 * FS}; self.people = sorted(self.of)

    def two(self, rng, a, b, c=0):
        """Two different stretches of one person, a and b samples long: the example and what has to be said. c: and a third one from somewhere else in what there is of him."""
        v = self.of[self.people[int(rng.integers(len(self.people)))]]; self.last = v[0]["corpus"]
        long = [i for i in v if i["n"] > 60 * FS]
        if long:  # a reading or a song: two places of it that do not touch
            i = long[int(rng.integers(len(long)))]; u = np.sort(rng.integers(0, i["n"] - a - b + 1, 2)); p, q = (u[0], u[1] + a) if rng.random() < 0.5 else (u[1] + b, u[0]); o = [j for j in long if j is not i]; e = i
            if o and rng.random() < 0.5: e = o[int(rng.integers(len(o)))]; p = int(rng.integers(0, e["n"] - a + 1))  # another song or book, so that its mood and technique tell nothing
            out = self.x[e["at"] + p: e["at"] + p + a], self.x[i["at"] + q: i["at"] + q + b]
            for _ in range(12 if c else 0):
                j = v[int(rng.integers(len(v)))]; k = int(rng.integers(0, max(0, j["n"] - c) + 1))
                if j is not i or k + c <= q or k >= q + b: break
            return (*out, np.resize(self.x[j["at"] + k: j["at"] + min(j["n"], k + c)], c)) if c else out
        order, out, used = [v[int(k)] for k in rng.permutation(len(v))], [], []
        for n in (b, a, c) if c else (b, a):  # single sentences, joined; what has to be said first, so that it is whole
            parts, left = [], n
            while left > 0:
                if not order: order = [v[int(k)] for k in rng.permutation(len(v)) if out == [] or v[int(k)] not in used] or list(v)
                i = order.pop(); k = min(left, i["n"]); used += [i] if not out else []; s = 0 if i["n"] <= left else int(rng.integers(0, min(i["n"] - k, FS // 4) + 1)); parts.append(self.x[i["at"] + s: i["at"] + s + k]); left -= k
            out.append(np.concatenate(parts))
        return (out[1], out[0], *out[2:])


FULL = ("vctk", "vocalset", "singers", "italian_songs", "voices", "librivox_italian")  # shelves whose recordings are good enough to be the truth of a restoration


def spoilt(parts, rng):
    """The same bad luck for all parts of one recording: what is not linear, codecs and telephones (damage.spoil), and around them a room, noise, and the colour of a microphone."""
    x = np.concatenate(parts); g = float(np.abs(x).max()) + 1e-9; y = (x / g * 0.5).astype(np.float32); n = len(y)
    if rng.random() < 0.45:  # a room: the direct sound and a tail that dies away, the highs first
        t = rng.uniform(0.15, 1.1); m = int(t * FS); e = rng.standard_normal(m) * np.exp(-6.9 * np.arange(m) / m); e = np.convolve(e, np.ones(int(rng.integers(1, 9))), "same"); e[: int(rng.uniform(0.002, 0.02) * FS)] = 0; e *= 10 ** (rng.uniform(-14, 3) / 20) / (np.sqrt(np.square(e).sum()) + 1e-9); e[0] = 1; z = 1 << int(np.ceil(np.log2(n + m))); y = np.fft.irfft(np.fft.rfft(y, z) * np.fft.rfft(e, z), z)[:n].astype(np.float32)
    if rng.random() < 0.55:  # noise of any colour, and now and then the hum of the mains
        e = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * (1 + np.fft.rfftfreq(n, 1 / FS) / 60) ** -rng.uniform(0, 1.2), n); e *= damage.loud(y) * 10 ** (-rng.uniform(8, 45) / 20) / (e.std() + 1e-9); f = rng.choice((50.0, 60.0)) * np.arange(n) / FS
        if rng.random() < 0.2: e += damage.loud(y) * 10 ** (-rng.uniform(20, 45) / 20) * sum(np.sin(2 * np.pi * k * f) / k for k in (1, 2, 3, 5))
        y = (y + e).astype(np.float32)
    if rng.random() < 0.8: y = damage.spoil([y], int(rng.integers(1 << 31)))[0][0]
    if rng.random() < 0.5: f = np.fft.rfftfreq(n, 1 / FS); m = np.log1p(f / 700) / np.log1p(20000 / 700); y = np.fft.irfft(np.fft.rfft(y) * 10 ** (np.cos(np.pi * m[:, None] * np.arange(1, 5)) @ rng.normal(0, 3.0, 4) / 20), n)
    y = np.nan_to_num(y); y = (y * damage.loud(x) / max(1e-6, damage.loud(y))).astype(np.float32); return np.split(np.pad(y, (0, max(0, n - len(y))))[:n], np.cumsum([len(q) for q in parts])[:-1])


class Own:
    """Some minutes of one person who is to be learnt alone."""
    last = "own"

    def __init__(self, files): self.x = np.concatenate([_load(dict(path=str(f), pauses=True)) for f in files]); self.people = ["own"]

    def two(self, rng, a, b, c=0):
        n = len(self.x); at = int(rng.integers(0, max(1, n - b))); q = self.x[at: at + b]; rest = np.concatenate([self.x[at + b:], self.x[:at]]); rest = rest if len(rest) > a else np.tile(rest if len(rest) > FS else self.x, 1 + a // max(FS, len(rest)))
        k = int(rng.integers(0, len(rest) - a + 1)); return (rest[k: k + a], np.pad(q, (0, b - len(q))), *([np.resize(np.roll(rest, -int(rng.integers(len(rest))))[:c], c)] if c else []))


class Feeder:
    """Batches of waves, made by threads while the card works. Every batch has one length: an example of 2 to 9 s and the rest of 12 s to say, two at a time; or, one in three, an
    example of 14 to 20 s and the rest of 30 s, all that the network can see and what it is shown in use."""
    def __init__(self, split="train", seed=0, ahead=8, threads=2, cross=CROSS, own=None, pairs=0.0, spoil=0.0, mend=False):
        self.crossed, self.own, self.paired, self.spoilt, self.mend = cross, own, pairs, spoil, mend
        if pairs:
            self.pairs = Shelf("pairs", split); self.pairs.same = {}
            for i in self.pairs.items: self.pairs.same.setdefault(i["what"], []).append(i)
        self.shelves = {k: Shelf(k, split) for k in SHARE if (SHELVES / k / "index.json").exists()}; self.shelves = {k: v for k, v in self.shelves.items() if v.people}; w = np.array([SHARE[k] for k in self.shelves]); self.w = w / w.sum(); self.q = Queue(ahead); self.seed = seed
        for t in range(threads if ahead else 0): threading.Thread(target=self.work, args=(t,), daemon=True).start()

    def draw(self, rng, only=None):
        if only is None and (u := rng.random()) < self.crossed + self.paired: return self.cross(rng) if u < self.crossed else self.pair(rng)
        if only == "pairs": return self.pair(rng)
        if only is None and rng.random() < self.spoilt / max(1e-6, 1 - self.crossed - self.paired) or only == "spoilt": return self.spoil(rng)
        long = rng.random() < 1 / 3; count = 1 if long else 2; total = seedvc.WINDOW if long else 1032; p = 4 * int(rng.integers(300, 440) if long else rng.integers(43, 172)); names = list(self.shelves); out, poor = [], []
        for _ in range(count):
            n = only or names[int(rng.choice(len(names), p=self.w))]; v = (self.own or self.shelves[n]).two(rng, p * HOP, (total - p) * HOP, MORE); poor.append((self.own or self.shelves[n]).last in POOR); g = 10 ** (rng.uniform(-14, 4) / 20) / 32768; out.append([w * np.float32(g) for w in v])
        # always far from himself, and mostly larger or smaller in both ways: what is left of a person in his words is learnt as his voice, and would be the performer's in use
        way = rng.choice((-1, 1), count); body = np.stack([way * rng.uniform(0.2, 0.4, count), way * np.where(rng.random(count) < 0.8, 1, -1) * rng.uniform(0.05, 0.25, count)], 1); colour = rng.normal(0, 3.0, (count, 6))
        return dict(example=torch.from_numpy(np.stack([o[0] for o in out])), say=torch.from_numpy(np.stack([o[1] for o in out])), more=torch.from_numpy(np.stack([o[2] for o in out])), body=body, colour=colour, poor=poor)

    def cross(self, rng):
        """One person as the example, the words and the melody of another one: nobody knows how that should sound, but the published network has an answer (anchor())."""
        long = rng.random() < 1 / 3; count = 1 if long else 2; total = seedvc.WINDOW if long else 1032; p = 4 * int(rng.integers(300, 440) if long else rng.integers(100, 172)); known = [k for k in self.shelves if k not in ("librivox_italian", "emozionalmente")]; out, sung = [], []
        for _ in range(count):
            a, b = (known[int(rng.integers(len(known)))] for _ in range(2)); songs = [k for k in SINGING if k in known]; q = np.array([SINGING[k] for k in songs]); b = songs[int(rng.choice(len(songs), p=q / q.sum()))] if songs and rng.random() < 0.35 else b; g = 10 ** (rng.uniform(-12, 2, 2) / 20) / 32768
            e, f = (self.own or self.shelves[a]).two(rng, p * HOP, HOP, MORE), self.shelves[b].two(rng, MORE, (total - p) * HOP); out.append((e[0] * np.float32(g[0]), f[1] * np.float32(g[1]), e[2] * np.float32(g[0]), f[0] * np.float32(g[1]))); sung.append(b in SINGING)
        return dict(example=torch.from_numpy(np.stack([o[0] for o in out])), say=torch.from_numpy(np.stack([o[1] for o in out])), more=torch.from_numpy(np.stack([o[2] for o in out])), usual=torch.from_numpy(np.stack([o[3] for o in out])), body=np.zeros((count, 2)), colour=np.zeros((count, 6)), sung=sung)

    def spoil(self, rng):
        """Bad recordings, and how they should have been. Half of the time a restoration: example and words come from the same bad recording of him, in his own mouth. Else a conversion:
        the words from a bad recording in another body, the example good or bad."""
        long = rng.random() < 1 / 3; count = 1 if long else 2; total = seedvc.WINDOW if long else 1032; p = 4 * int(rng.integers(300, 440) if long else rng.integers(43, 172)); names = [k for k in FULL if k in self.shelves]; w = np.array([SHARE[k] for k in names]); out = []; body, colour = np.zeros((count, 2)), np.zeros((count, 6))
        for i in range(count):
            a, b = (v * np.float32(10 ** (rng.uniform(-14, 4) / 20) / 32768) for v in self.shelves[names[int(rng.choice(len(names), p=w / w.sum()))]].two(rng, p * HOP, (total - p) * HOP))
            if self.mend or rng.random() < 0.5: c, d = spoilt([a, b], rng); c = a if self.mend and rng.random() < 0.15 else c  # now and then there is a good example of him
            else: d = spoilt([b], rng)[0]; c = spoilt([a], rng)[0] if rng.random() < 0.5 else a; way = rng.choice((-1, 1)); body[i] = way * rng.uniform(0.2, 0.4), way * (1 if rng.random() < 0.8 else -1) * rng.uniform(0.05, 0.25); colour[i] = rng.normal(0, 3.0, 6)
            out.append((c, b, d))
        return dict(example=torch.from_numpy(np.stack([o[0] for o in out])), say=torch.from_numpy(np.stack([o[1] for o in out])), bad=torch.from_numpy(np.stack([o[2] for o in out])), body=body, colour=colour)

    def pair(self, rng):
        """One person as the example; what he has to say has been said by others with the same emotion, sentence by sentence, and there is his own recording of it: what use asks for,
        with the truth. Teacher lays the words of the others over his (along())."""
        S, total = self.pairs, 1032; p = 4 * int(rng.integers(86, 172)); out = []; singers = [w for w in S.people if S.of[w][0]["corpus"] == "vocalset"]; speakers = [w for w in S.people if S.of[w][0]["corpus"] != "vocalset"]
        for _ in range(2):
            who = singers if singers and rng.random() < 0.35 else speakers; v = S.of[who[int(rng.integers(len(who)))]]; order, left, own, others, cut = [v[int(k)] for k in rng.permutation(len(v))], (total - p) * HOP, [], [], []; g = 10 ** (rng.uniform(-14, 4, 2) / 20) / 32768; wave = lambda i, a=0, b=None: S.x[i["at"] + a: i["at"] + (i["n"] if b is None else b)]
            while left > 0:
                i = order.pop() if order else v[int(rng.integers(len(v)))]; q = [k for k in S.same[i["what"]] if k["speaker"] != i["speaker"] and 0.6 < k["n"] / i["n"] < 1.65]
                if not q: continue
                k = q[int(rng.integers(len(q)))]; n = min(left, i["n"]); at = int(rng.integers(0, i["n"] - n + 1)) if i["n"] > 9 * FS else 0; r = k["n"] / i["n"]; a, b = max(0, int(at * r) - 3 * FS), min(k["n"], int((at + n) * r) + 3 * FS)  # of a song a place, and the bars around it of the other one
                own.append(wave(i, at, at + n)); others.append(wave(k, a, b) * np.float32(g[1])); cut.append(n); left -= n
            rest = order or v; e = []
            while sum(map(len, e)) < p * HOP + MORE: e.append(wave(rest[int(rng.integers(len(rest)))]))
            e = np.concatenate(e) * np.float32(g[0]); out.append((e[: p * HOP], np.concatenate(own) * np.float32(g[0]), others, cut, who is singers, e[p * HOP: p * HOP + MORE], v[0]["corpus"] in POOR))
        return dict(example=torch.from_numpy(np.stack([o[0] for o in out])), say=torch.from_numpy(np.stack([o[1] for o in out])), more=torch.from_numpy(np.stack([o[5] for o in out])), others=[o[2] for o in out], cut=[o[3] for o in out], song=[o[4] for o in out], poor=[o[6] for o in out], body=np.zeros((2, 2)), colour=np.zeros((2, 6)))

    def work(self, t):
        rng = np.random.default_rng((*self.seed, t) if isinstance(self.seed, tuple) else (self.seed, t))
        while True: b = self.draw(rng); self.q.put({k: v.pin_memory() if torch.is_tensor(v) else v for k, v in b.items()})


# ---- what is made of them on the card ------------------------------------------------------------------------------------------------

def rate(x, m):
    """The same seconds in m numbers instead of len(x): exact, a cut in the spectrum."""
    X = torch.fft.rfft(x); k = m // 2 + 1; X = X[..., :k] if X.shape[-1] >= k else F.pad(X, (0, k - X.shape[-1])); return torch.fft.irfft(X, m) * (m / x.shape[-1])


WINDOW = {}


def other_body(x, size, stretch, colour):
    """x (N) at 44.1 kHz -> at 16 kHz, played 2 ** size times faster; its envelope is stretched by another 2 ** stretch and coloured by six bends of some dB."""
    y = rate(x, max(3200, round(len(x) * 16000 / FS / 2 ** size / 320) * 320))
    if stretch == 0 and size == 0: return y
    w = WINDOW.setdefault(x.device, torch.hann_window(1024, device=x.device)); S = torch.stft(y, 1024, 256, 1024, w, center=True, return_complex=True); L = torch.log(S.abs() + 1e-5); c = torch.fft.irfft(L, dim=0); k = 36
    lift = torch.zeros(1024, 1, device=x.device); lift[0] = 1; lift[1:k, 0] = 0.5 + 0.5 * torch.cos(math.pi * torch.arange(1, k, device=x.device) / k); lift[-k + 1:] = lift[1:k].flip(0); E = torch.fft.rfft(c * lift, dim=0).real
    at = (torch.arange(513, device=x.device) / 2 ** stretch).clamp(max=511.999); i = at.floor().long(); u = (at - i)[:, None]; G = (E[i] * (1 - u) + E[i + 1] * u - E).clamp(-3, 3)
    bend = torch.as_tensor(colour, device=x.device, dtype=torch.float32); mel = torch.log1p(torch.arange(513, device=x.device) * 15.625 / 700) / math.log1p(8000 / 700); G = G + (torch.cos(math.pi * mel[:, None] * torch.arange(1, 7, device=x.device)) @ bend)[:, None] * (math.log(10) / 20)
    return torch.istft(S * torch.exp(G), 1024, 256, 1024, w, center=True, length=len(y))


class Teacher:
    """The frozen ears: spectrogram, words, pitch, voice."""
    def __init__(self, strict=False, moods=0.0, seen=0, blind=0.15, where=False):
        self.moods, self.seen, self.blind = moods, seen, blind  # seen: the window (seedvc.Window); blind: of so many lessons it shows nothing, so that the words are not forgotten
        self.judge = None
        if where: from . import doctor; self.judge, self.stays, self.even = doctor.load("cuda"), doctor.stays, doctor.even  # the twin that mends: only what is ruined is taken from it, and there it has to be good
        self.strict = strict  # breaths and consonants are not sung (rmvpe.sung); then use has to say the same
        torch.backends.cuda.cufft_plan_cache.max_size = 6  # every lesson has lengths of its own, and the plans of thousands of them lie on the card outside of any limit
        self.mel, self.ear, self.notes, self.voice = vocoder.Mel().cuda(), whisper.load().half(), rmvpe.load(), seedvc.Voice(); self.bank = rmvpe.bank().cuda()

    def words(self, sounds):
        """Sounds at 16 kHz, any length up to 30 s -> for each (1, 50 a second, 768)"""
        h = self.ear(torch.stack([F.pad(x, (0, 480000 - len(x))) for x in sounds])); return [h[i: i + 1, : len(x) // 320 + 1].float() for i, x in enumerate(sounds)]

    def lent(self, h, others, cut, sung=False, rows=0):
        """h: the words in his own recording (1, 50 a second, 768) -> the same words in the mouths of others, sentence by sentence, when he says them; and for every row whether the
        two sound alike enough there (a tenth of a second around it, and the sentence as a whole) for the lesson to be trusted: other sentences are 0.6 to 0.8 apart. rows: of his
        spectrogram; then also what the window shows of the others, laid under his rows in the same way."""
        w = [rate(torch.from_numpy(np.ascontiguousarray(o)).to(h.device), max(3200, round(len(o) * 16000 / FS / 320) * 320)) for o in others]; packs = []  # Whisper hears at most 30 s at once
        for s in w:
            if packs and sum(map(len, packs[-1])) + len(s) <= 480000: packs[-1].append(s)
            else: packs.append([s])
        theirs = [v for g, k in zip(self.words([torch.cat(k) for k in packs]), packs) for v in g[0].split([len(s) // 320 for s in k] + [g.shape[1] - sum(len(s) // 320 for s in k)])[: len(k)]]
        ends = [min(h.shape[1], round(e / FS * 50)) for e in np.cumsum(cut)[:-1]] + [h.shape[1]]; out, sure, look = [], [], torch.zeros(rows, mouth.VIEW, device=h.device); at = (torch.arange(rows, device=h.device) + 0.5) * HOP / FS * 50
        for a, x, u, e in zip(theirs, w, [0] + ends, ends):
            if e <= u: continue
            r, d = along(a, h[0, u: e]); r = r.to(a.device); out.append(a[r]); near = F.avg_pool1d(d[None, None], 5, 1, 2, count_include_pad=False)[0, 0]; sure.append(((near < (0.7 if sung else 0.6)) & (d.mean() < (0.58 if sung else 0.45))).float())
            here = torch.nonzero((at >= u) & (at < e))[:, 0]
            if len(here): n = max(8, round(len(x) / 16000 * FS / HOP)); v = mouth.view(x, n); i = (at[here] - u).floor().long().clamp(max=len(r) - 1); look[here] = v[((r[i] + (at[here] - u - i).clamp(0, 1)) / 50 * FS / HOP).long().clamp(0, n - 1)]
        return torch.cat(out)[None], torch.cat(sure).to(h.device), look

    def pitch(self, x):
        """(B, samples at 16 kHz) -> (B, 100 a second) Hz, as rmvpe.pitch does it, on the card"""
        s = rmvpe.spectrogram(x, self.bank); n = s.shape[2]
        with torch.autocast("cuda", torch.float16): p = self.notes(F.pad(s, (0, -n % 32)))[:, :n]
        p = p.float(); top, c = p.max(-1); k = c[..., None] + torch.arange(9, device=x.device); q = torch.gather(F.pad(p, (4, 4)), 2, k); cents = 20 * (k - 4) + rmvpe.CENTS[0]; q = q * ((k >= 4) & (k < 364)); f = torch.where(top > 0.03, 10 * 2 ** ((q * cents).sum(-1) / q.sum(-1).clamp(min=1e-9) / 1200), 0.0)
        return torch.from_numpy(np.stack([rmvpe.sung(a, b) for a, b in zip(f.cpu().numpy(), top.cpu().numpy())])).float().to(x.device) if self.strict else f

    @torch.no_grad()
    def __call__(self, b):
        x, y = b["example"].cuda(non_blocking=True), b["say"].cuda(non_blocking=True); to16 = lambda z: rate(z, round(z.shape[1] * 16000 / FS)); looks = [self.mel(z).transpose(1, 2) for z in (x, y)]
        if "bad" in b: y = b["bad"].cuda(non_blocking=True)  # what is heard; the good one stays what has to come out
        x16, y16 = to16(x), to16(y)
        heard_in = [*x16, *(other_body(z, *(float(v) for v in s), c) for z, s, c in zip(y, b["body"], b["colour"]))]; said = self.words(heard_in)
        if "others" in b: lent = [self.lent(h, o, c, q, looks[1].shape[1]) for h, o, c, q in zip(said[len(x):], b["others"], b["cut"], b["song"])]; said = said[: len(x)] + [h for h, _, _ in lent]
        own, said = torch.cat(said[: len(x)]), said[len(x):]; full = looks[1]
        # Who he is, from recordings of him, but never from the one that has to come out: these numbers also tell his mood (right in 58 of 100 cases, by chance 14) and his technique (84,
        # by chance 33), and a network that finds both there no longer listens to how the performer does it. In use they are the mood and the technique of the example.
        who = self.voice(torch.cat([x16, to16(b["more"].cuda(non_blocking=True))], 1) if "more" in b else x16)
        if self.seen == seedvc.MELS: who = seedvc.healed(who)  # the twin that mends hears him from a ruined recording, in lessons as in use
        loud = full.mean(2) > full.mean(2).quantile(0.5, dim=1, keepdim=True); level = (full * loud[..., None]).sum(1) / loud.sum(1, keepdim=True).clamp(min=1); some = (level > FLOOR + 0.7).float(); heard = some.flip(1).cummax(1).values.flip(1)  # up to the last band that has something
        m = dict(example=looks[0], look=full, own=own, said=said, f_own=self.pitch(x16), f_said=self.pitch(y16), who=who, heard=heard)
        if self.moods and "usual" in b: m["who_old"] = who + self.moods * (self.voice(y16) - self.voice(to16(b["usual"].cuda(non_blocking=True))))  # anchor()
        if any(b.get("poor", ())): m["poor"] = torch.tensor(b["poor"], device=x.device); m["heard"] = heard * ~(m["poor"][:, None] & (torch.arange(heard.shape[1], device=x.device) >= FINE))
        if "others" in b: m["sure"] = F.interpolate(torch.stack([v for _, v, _ in lent])[:, None], size=full.shape[1])[:, 0]
        if self.seen and np.random.random() >= self.blind:  # of the example how he moves his own mouth, of the phrase how the other body does
            if self.seen != seedvc.MELS: m["seen"] = torch.cat([torch.stack([mouth.view(z, looks[0].shape[1]) for z in x16]), torch.stack([v for _, _, v in lent] if "others" in b else [mouth.view(z, full.shape[1]) for z in heard_in[len(x):]])], 1)
            if self.seen == seedvc.MELS: m["seen"] = torch.cat([torch.zeros_like(looks[0]), seedvc.bad(self.mel(y).transpose(1, 2))], 1)
            if self.judge: c = 1.1 - self.stays(self.judge(self.mel(self.even(y)).transpose(1, 2))); m["count"] = c / c.mean((1, 2), keepdim=True)
        if "sung" in b:  # to the usual pitch of the other one, songs by octaves
            mid = lambda f: torch.log2(f[f > 1]).median() if (f > 1).sum() > 5 else torch.tensor(7.3, device=f.device); up = [float(mid(f) - mid(g)) for f, g in zip(m["f_own"], m["f_said"])]; m["f_said"] = m["f_said"] * 2 ** torch.tensor([round(u) if s else u for u, s in zip(up, b["sung"])], device=x.device)[:, None]; m["cross"] = True
        return m


def along(a, b, still=(0.04, 0.0, 0.03, 0.10)):
    """The words of one recording laid over those of another one of the same sentence. a (rows, D), b (rows, D): features -> for every row of b the row of a, never going back and at most
    three on; the first and the last of them may lie inside of a. And how far the two are from each other there (1 - cosine)."""
    unit = lambda v: F.normalize(v - v.mean(0), dim=1); d = (1 - unit(b) @ unit(a).T).float().cpu().numpy(); n, m = d.shape; back = np.zeros((n, m), np.int8); c = d[0] + 0.004 * np.arange(m); big = np.full(3, 1e9, np.float32)
    for j in range(1, n): w = np.concatenate([big, c]); o = np.stack([w[3 - k: 3 - k + m] + still[k] for k in range(4)]); back[j] = o.argmin(0); c = d[j] + o.min(0)
    i = int(c.argmin()); row = np.empty(n, np.int64)
    for j in range(n - 1, -1, -1): row[j] = i; i -= int(back[j, i]) if j else 0
    return torch.from_numpy(row), torch.from_numpy(d[np.arange(n), row])


def moment(n, device="cuda"):
    """Seven in ten near the beginning (a third of these in its first hundredth and a half), the others anywhere."""
    u = torch.rand(n, device=device); return torch.where(torch.rand(n, device=device) < 0.7, u ** 3, u)


SHUT = 0.33  # of the way: from there on the window that shows the performer is shut, in lessons as in use. What is said is settled by then; left open to the end it took 0.03 of the likeness


def through(m, t):
    """What is seen at the moment t (B): the performer's mouth only as long as the window is open, a bad recording that is to be mended all the way"""
    v = m.get("seen")
    if v is None or v.shape[2] == seedvc.MELS: return v
    return v * (t <= SHUT).to(v)[:, None, None]


def loss(walker, guide, m, t=None, z=None, untold=False, plain=False, each=False, alike=None):
    """How far the network is from the straight way between noise and the real spectrogram, where the recording has something. untold: it is told nothing; plain: only the words
    and the pitch, neither the example nor whose voice it is. Both are what guidance holds its answer against (seedvc.walk), so both have to be learnt.
    alike: (Voice, how much): where the way would end if it went on straight from here is a spectrogram too; it has to have the print of the real one, which tells the person, his mood and
    his technique (seedvc.Voice.seen). The nearer the end, the more that guess is worth."""
    y, B, p = m["look"], len(m["look"]), m["example"].shape[1]; n = y.shape[1]; early = 0.4 * torch.rand(B, device=y.device) ** 2; t = (early if "sure" in m else torch.where(m["poor"], early, moment(B, y.device)) if "poor" in m else moment(B, y.device)) if t is None else t; z = torch.randn_like(y) if z is None else z; pad = lambda v, a, b: F.pad(v, (0, 0, a, b))
    cond = torch.cat([guide(m["own"], m["f_own"], p, 0.0), torch.cat([guide(s, f[None], n, 0.0) for s, f in zip(m["said"], m["f_said"])])], 1)
    k = 0.0 if plain else 1.0; v = walker(pad((1 - t)[:, None, None] * z + t[:, None, None] * y, p, 0), pad(m["example"], 0, n) * k, cond, m["who"] * k, t, torch.full((B,), True, device=y.device) if untold else None, seen=through(m, t))[:, p:]
    e = ((v.float() - (y - z)).abs() * m["heard"][:, None] * m.get("count", 1.0)).sum(2) / m["heard"].sum(1, keepdim=True).clamp(min=1); e = (e * m["sure"]).sum(1) / m["sure"].sum(1).clamp(min=100) if "sure" in m else e.mean(1)
    if alike and not untold and not plain:
        k = int(torch.randint(0, max(1, n - 520), (1,))); end = (y + (1 - t)[:, None, None] * (v.float() - (y - z)))[:, k: k + 520]
        with torch.no_grad(): real = alike[0].seen(y[:, k: k + 520])
        far = 1 - F.cosine_similarity(alike[0].seen(end), real); m["far"] = far.detach().mean(); e = e + alike[1] * t / (t + 0.05) * far
    return e if each else e.mean()


def anchor(walker, guide, old, m, push=0.0):
    """Between two people, where nobody knows the truth: how far the answer is from that of the published network, on the published network's own way. push: its answer is taken
    that much further where the example and the voice make the difference (the same words asked without them), so that what is held fast is not his old likeness but a better one,
    and what guidance costs at every use is learnt once. The published network looks for mood and technique in the numbers that say who speaks; it gets them there from the performer
    (who_old: how his print in this phrase differs from his usual one; all of it brings his mood, and takes likeness away), and the new one, which is not told, has to hear them in
    his words."""
    (W, G), B, p, n = old, len(m["look"]), m["example"].shape[1], m["look"].shape[1]; d = m["look"].device; z = torch.randn(B, n, 128, device=d); pad = lambda v, a, b: F.pad(v, (0, 0, a, b)); free = torch.full((B,), True, device=d) if np.random.random() < 0.2 else None
    def ask(w, g, x, t, plain=False):  # the published network has no window
        cond = torch.cat([g(m["own"], m["f_own"], p, 0.0), torch.cat([g(s, f[None], n, 0.0) for s, f in zip(m["said"], m["f_said"])])], 1); k = 0.0 if plain else 1.0; return w(pad(x, p, 0), pad(m["example"], 0, n) * k, cond, (m.get("who_old", m["who"]) if w is W else m["who"]) * k, t, free, seen=None if w is W else through(m, t))[:, p:].float()
    def better(x, t): v = ask(W, G, x, t); return v + push * (v - ask(W, G, x, t, True)) if push and free is None else v
    with torch.no_grad(): t = 0.4 * torch.rand(B, device=d) ** 2 * (torch.rand(B, device=d) < 0.6); v = better(z, 0 * t); x = z + t[:, None, None] * v; v = better(x, t) if (t > 0).any() else v
    d = ask(walker, guide, x, t) - v
    # A network with a window sees how the performer says it: only the slow course is held against the published one, not how a consonant is made, where a word closes, how long a double lasts.
    # Holding fast every detail of the vowels as well, so that they stay the wanted person's, made the voice less like hers (0.560 instead of 0.572; docs/validation/results.md, 38)
    if walker.window is not None: return 2 * F.avg_pool1d(d.transpose(1, 2), 21, 5).abs().mean()
    return d.abs().mean()


# ---- learning ------------------------------------------------------------------------------------------------------------------------

def moved(m, where): return {k: [x.to(where) for x in v] if isinstance(v, list) else v.to(where) if torch.is_tensor(v) else v for k, v in m.items()}


def lighter(walker, count=9, more=14):
    """The first layers are worked out again on the way back instead of being remembered: half a gigabyte less, for a card of 6 GB that a desktop uses too. more: with the longest
    lessons."""
    for i, l in enumerate(walker.layers[:more]):
        f = l.forward; l.forward = (lambda f, i: lambda *a: checkpoint(f, *a, use_reentrant=False) if i < count or a[0].shape[0] * a[0].shape[1] > 2100 else f(*a))(f, i)


class Probe:
    """The same pieces of people that are not learnt from, with the same chance, at four moments of the way: what has become better, and what worse."""
    def __init__(self, teacher, count=6, mend=False):
        f = Feeder("held", ahead=0, mend=mend); self.sets = {}; blind, teacher.blind = teacher.blind, 0.0
        for k in ("spoilt",) if mend else f.shelves:
            rng = np.random.default_rng(11); self.sets[k] = [moved(teacher(f.draw(rng, k)), "cpu") for _ in range(4 * count if mend else count)]
        teacher.blind = blind

    @torch.no_grad()
    def __call__(self, walker, guide):
        out = {}
        for k, s in self.sets.items():
            e = []
            for j, m in enumerate(s):
                m = moved(m, "cuda"); g = torch.Generator("cuda").manual_seed(j)
                for t in (0.0, 0.05, 0.12, 0.35):
                    with torch.autocast("cuda", torch.float16): e.append(float(loss(walker, guide, m, torch.full((len(m["look"]),), t, device="cuda"), torch.randn(m["look"].shape, device="cuda", generator=g))))
            out[k] = float(np.mean(e))
        return out


def rate_at(x, warm=0.04):
    return x / warm if x < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (x - warm) / (1 - warm))))


def main():
    a = argparse.ArgumentParser(); a.add_argument("run"); a.add_argument("--minutes", type=float, default=40); a.add_argument("--lr", type=float, default=2e-5); a.add_argument("--seed", type=int, default=0); a.add_argument("--steps", type=int, default=0); a.add_argument("--start", help="goes on from what another run has kept"); a.add_argument("--cross", type=float, default=CROSS); a.add_argument("--push", type=float, default=0.0); a.add_argument("--strict", action="store_true", help="a pitch only where it is certain or goes on from there"); a.add_argument("--spoil", type=float, default=0.0, help="of all batches: bad recordings, the good one is the truth (Feeder.spoil)"); a.add_argument("--every", type=int, default=0, help="keeps what it is after every so many steps, 386 MB each"); a.add_argument("--pairs", type=float, default=0.0, help="of all batches: his own recording of words that others have said (Feeder.pair)"); a.add_argument("--own", nargs="+", help="recordings of one person: only he is learnt, from the network of --start, which also holds him to what it could"); a.add_argument("--moods", type=float, default=0.0, help="between two people the published network is told the mood of the performer, so that it does not teach to lose it: so much of the difference from his usual print"); a.add_argument("--alike", type=float, default=0.0, help="how much it counts that what comes out has the print of the real recording (loss)"); a.add_argument("--window", action="store_true", help="the network sees how the performer moves his mouth (mouth.py)"); a.add_argument("--where", action="store_true", help="with --mend: a lesson counts where the recording is ruined (doctor.py), because only there the answer is taken"); a.add_argument("--mend", action="store_true", help="a twin that only mends bad recordings, which it sees through its window"); a.add_argument("--on", action="store_true", help="goes on from where a pause or a crash has left this run; everything else is as it was"); a.add_argument("--rest", type=float, default=20.0, help="minutes after which everything is kept, for --on"); a = a.parse_args()
    if a.run in ("shelves", "enrol"): return dict(shelves=shelves, enrol=enrol)[a.run]()
    d = RUNS / a.run; d.mkdir(parents=True, exist_ok=True); was = torch.load(d / "state.pt", map_location="cpu", weights_only=True, mmap=True) if a.on else None
    if was: vars(a).update(was["args"])
    torch.manual_seed(a.seed + (was["step"] if was else 0)); np.random.seed((a.seed + (was["step"] if was else 0)) % 2 ** 32); torch.cuda.set_per_process_memory_fraction(0.80 if not a.alike else 0.84); seen = seedvc.MELS if a.mend else mouth.VIEW if a.window else 0; walker, guide = seedvc.load(seen=seen); seedvc.towards(walker, guide, a.start) if a.start else None; teacher = Teacher(a.strict, a.moods, seen, 0.05 if a.mend else 0.15, a.where); P = [*walker.parameters(), *guide.parameters()]; [p.requires_grad_(True) for p in P]
    probe = Probe(teacher, mend=a.mend); before = was["before"] if was else probe(walker, guide); print("before:", " ".join(f"{k} {v:.4f}" for k, v in before.items()), flush=True); lighter(walker); torch.cuda.empty_cache()
    quick = {id(p) for p in walker.window.parameters()} if walker.window is not None else set(); groups = [([p for p in P if id(p) not in quick], 1.0), ([p for p in P if id(p) in quick], 5.0)]; opt = torch.optim.AdamW([dict(params=p, share=s) for p, s in groups if p], a.lr, betas=(0.9, 0.98), weight_decay=0.0, fused=True); scale = torch.amp.GradScaler("cuda", 2.0 ** 12); feed = Feeder(seed=(a.seed, was["step"]) if was else a.seed, cross=a.cross, own=Own(a.own) if a.own else None, pairs=a.pairs, spoil=1.0 if a.mend else a.spoil, mend=a.mend); terms(a.run, *([a.start] if a.start else []), shelves=() if a.own else feed.shelves); mean = [p.detach().cpu().clone() for p in P]; first, broad, taken = [q.half() for q in mean], None, 0; log = open(d / "log.jsonl", "a"); t0, step, seen, far, unlike = time.time(), 0, [], [], []; old = seedvc.load() if a.cross else None
    if a.own and old: seedvc.towards(*old, a.start)
    old = old and [net.half() for net in old]
    keep = lambda name="seedvc.pt", values=None: torch.save({k: {n: v.half() for n, v in net.items()} for k, net in named(values or mean, walker, guide).items()}, d / name)
    def rest():
        torch.save(dict(args={k: v for k, v in vars(a).items() if k not in ("on", "run")}, step=step, seconds=time.time() - t0, before=before, P=[p.detach().cpu() for p in P], mean=mean, broad=broad, taken=taken, opt=opt.state_dict(), scale=scale.state_dict()), d / "state.new"); os.replace(d / "state.new", d / "state.pt")
    if was:
        with torch.no_grad(): [p.copy_(q) for p, q in zip(P, was["P"])]
        opt.load_state_dict(was["opt"]); scale.load_state_dict(was["scale"]); mean = [q.clone() for q in was["mean"]]; broad, taken = was["broad"] and [q.clone() for q in was["broad"]], was["taken"]; step = was["step"]; t0 -= was["seconds"]; was = None; print(f"goes on from step {step}, {(time.time() - t0) / 60:.1f} min", flush=True)
    kept, stop, m = time.time(), d / "pause", None; stop.unlink(missing_ok=True)
    while (x := (step / a.steps if a.steps else (time.time() - t0) / 60 / a.minutes)) < 1:
        if stop.exists() or time.time() - kept > 60 * a.rest:
            rest(); kept = time.time()
            if stop.exists(): keep(); stop.unlink(); print(f"paused at step {step}, {(time.time() - t0) / 60:.1f} min: goes on with --on", flush=True); return
        for g in opt.param_groups: g["lr"] = a.lr * g["share"] * rate_at(x)
        if m is None or step % 3 == 0: m = teacher(feed.q.get())  # every lesson is gone through three times, at three moments of the way: what the frozen ears say costs as much as learning from it
        dice = 1.0 if a.own else np.random.random()
        with torch.autocast("cuda", torch.float16): e = anchor(walker, guide, old, m, a.push) if "cross" in m else loss(walker, guide, m, untold=dice < 0.06, plain=0.06 <= dice < 0.13, alike=(teacher.voice, a.alike) if a.alike else None)
        scale.scale(e).backward(); scale.unscale_(opt); size = torch.nn.utils.clip_grad_norm_(P, 5.0); scale.step(opt); scale.update(); opt.zero_grad(set_to_none=True); (far if "cross" in m else seen).append(e.detach()); step += 1; unlike += [m.pop("far")] if "far" in m else []
        if step % 25 == 0:  # the mean of the last thousand steps or so is kept beside the card
            k = min(0.975, step / (step + 250)); here = [p.detach().cpu() for p in P]; torch._foreach_lerp_(mean, here, 1 - k)
            if x > 0.35: taken += 1; broad = [q.clone() for q in here] if broad is None else broad; torch._foreach_lerp_(broad, here, 1 / taken)
        if step % 100 == 0:
            v = float(torch.stack(seen).mean()); w = float(torch.stack(far).mean()) if far else 0.0; u = float(torch.stack(unlike).mean()) if unlike else 0.0; seen, far, unlike = [], [], []; log.write(json.dumps(dict(step=step, minutes=(time.time() - t0) / 60, loss=v, moved=w, unlike=u, grad=float(size), scale=scale.get_scale())) + "\n"); log.flush(); print(f"step {step} {(time.time() - t0) / 60:.1f} min  loss {v:.4f}  moved {w:.4f}  gradient {float(size):.2f}{f'  print {u:.3f}' if u else ''}", flush=True)
            if not math.isfinite(v): raise RuntimeError("the loss is no number any more")
        if step % 1000 == 0: keep()
        if a.every and step % a.every == 0: keep(f"seedvc_{step}.pt")
    # What is kept is the best of four on people that are not learnt from. Three quarters of what a run changes is the chance of its lessons (two runs from one start agree by 0.24), and a mean takes
    # chance away: that of the last part of the way, that of nearly all of it, and of either with the network it began with.
    keep("seedvc_end.pt"); names = [n for net in named(mean, walker, guide).values() for n in net]; bare = not (a.start and seedvc.sees(a.start)); half = lambda v: [q if bare and n.startswith("window.") else (f.float() + q) / 2 for n, f, q in zip(names, first, v)]
    said = {"the end": mean, "the end and the start": half(mean)} | ({"the whole way": broad, "the whole way and the start": half(broad)} if broad else {}); after = {}
    for name, v in said.items():
        with torch.no_grad(): [p.copy_(q.cuda()) for p, q in zip(P, v)]
        after[name] = probe(walker, guide); print(f"after:  {name:28s}", " ".join(f"{k} {e:.4f} ({100 * (e / before[k] - 1):+.1f} %)" for k, e in after[name].items()), flush=True)
    best = min(after, key=lambda n: np.mean([e / before[k] for k, e in after[n].items()])); keep(values=said[best]); (d / "state.pt").unlink(missing_ok=True); (d / "probe.json").write_text(json.dumps(dict(before=before, after=after[best], kept=best, all=after, steps=step)))
    print(f"kept: {best} | {step} steps, {(time.time() - t0) / 60:.1f} minutes, most memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


def terms(run, *others, shelves=()):
    """What the collections of a run ask for (TERMS): its own, and those of the runs that it comes from. Written beside its weights"""
    t = {TERMS[k] for k in shelves if k in TERMS}
    for r in others: f = RUNS / str(r) / "terms.txt"; t |= set(f.read_text(encoding="utf-8").splitlines()) if f.exists() else set()
    if t and run: (RUNS / run).mkdir(parents=True, exist_ok=True); (RUNS / run / "terms.txt").write_text("\n".join(sorted(t)) + "\n", encoding="utf-8")
    return sorted(t)


def named(values, walker, guide):
    names = [("walker", n) for n, _ in walker.named_parameters()] + [("guide", n) for n, _ in guide.named_parameters()]; out = dict(walker={}, guide={}); [out[a].__setitem__(n, v) for (a, n), v in zip(names, values)]; return out


if __name__ == "__main__":
    main()
