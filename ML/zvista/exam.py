"""The exam that every version has to pass, on people that no network of ours has learnt from. Seven subjects, each with its own marks, so that a good mean hides nothing:

  speech      24 sentences read in English between people of VCTK
  reading     16 pieces of calm Italian between readers of audiobooks
  acted       42 Italian sentences with seven emotions between the actors of EMOVO; the other actor has said the same sentence with the same emotion
  songs       12 phrases of songs between singers of GTSinger, Italian among them
  exercises   12 of VocalSet: vibrato, belt, straight tones, scales
  arias       12 phrases of Italian songs with seven ways of singing, in the voices of people who read and of people who sing
  choir       36 phrases of songs between twenty singers in nine languages, a third of them Italian
  broken      only when asked for: 30 bad recordings that are to be mended, spoken and sung, in the voice of the same person

Marks: opinion of people on speech (opinion.py), on anything that sounds and on singing (sung.py: pleasant, made, singmos), always to be read beside the real recordings; likeness to the person (ears.py; ecapa: to the recording
that was given as the example, voice: to other recordings of him, which is the honest one), words by HuBERT
and letters by Whisper (whisper.py), and what is left of the performance (expression.py).

    python -m zvista.exam <run>[,<run> ..] [subject ..]        (inside ML/)        conversions are kept in runs/heard/<run>/ and made only once; marks in runs/heard/<run>.json

Runs that are no networks of the Maker: "real" (the target says it himself), "performer" (nothing done), "vocoder" (the performer through the spectrogram and back: what the last network takes away), "seedvc" (a strong open rival; "seedvc+" with our corrections around it), "engine" (the filtering engine that was given up)."""
import json, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfiltfilt

from . import accent, audio, data, ears, expression, hear, opinion, seedvc, speak, sung, vocoder, whisper
from .measure import to16k

OUT = hear.OUT
read = lambda f: sf.read(f, dtype="float32")[0]
low = lambda x: to16k(x, data.FS).astype(np.float32)


def acted(count=42, seed=6):
    """(name, kind, source, reference, truth, emotion): an actor says what another one has said, with the same emotion. Every case has chance of its own, so that it is
    the same whatever is on the disk already."""
    d = OUT / "cases_acted"; d.mkdir(parents=True, exist_ok=True); R = {(r["speaker"], r["sentence"], r["emotion"]): r["path"] for r in data.recordings(("emovo",))}; out = []
    who, what, feel = (sorted({k[i] for k in R}) for i in (0, 1, 2))
    for i in range(count):
        rng = np.random.default_rng((seed, i)); e = feel[i % len(feel)]; a, b = rng.choice(who, 2, replace=False); s = what[int(rng.integers(len(what)))]; n = d / f"{i:02d}_{e}_{s}_{a}_to_{b}"
        if not Path(f"{n}.truth.wav").exists():
            rest = [R[b, w, g] for w in what for g in feel if w != s]; sf.write(f"{n}.source.wav", hear.clip([R[a, s, e]], 9), data.FS, subtype="FLOAT"); sf.write(f"{n}.reference.wav", hear.clip([rest[int(k)] for k in rng.permutation(len(rest))[:16]], 30), data.FS, subtype="FLOAT"); sf.write(f"{n}.truth.wav", hear.clip([R[b, s, e]], 9), data.FS, subtype="FLOAT")
        out.append((n.name, "acted", *(Path(f"{n}.{x}.wav") for x in ("source", "reference", "truth")), e))
    return out


def reading(count=16, seed=8):
    """Calm Italian of audiobooks between readers that nobody has learnt from (the split of data.py); the truth says something else."""
    d = OUT / "cases_reading"; d.mkdir(parents=True, exist_ok=True); R, out = {}, []
    for r in data.recordings(("librivox", "librivox_it")):
        if r["lang"] == "Italian" and data.split_of("librivox", r["speaker"]) != "train": R.setdefault(r["speaker"], []).append(r)
    kept = sorted(d.glob("*.truth.wav"))  # once made they stay, whatever is fetched later
    if len(kept) >= count: return [(n, "reading", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None) for n in (f.name[: -len(".truth.wav")] for f in kept)]
    from .tune import quiet
    jobs = [(w, r["path"]) for w in sorted(R) for r in R[w][:3]]; sound = {}
    with ProcessPoolExecutor(6) as ex:
        for (w, _), got in zip(jobs, ex.map(data.load_clean, [j[1] for j in jobs])):
            if got is not None and quiet(got[0][data.FS // 2: -data.FS // 2]): sound.setdefault(w, []).append(got[0])
    of, who = sound.get, sorted(sound)
    if len(who) < 4: return []
    for i in range(count):
        rng = np.random.default_rng((seed, i)); a, b = rng.choice(who, 2, replace=False); n = f"{i:02d}_reading_{a}_to_{b}"
        def piece(w, s): v = of(w); x = v[int(rng.integers(len(v)))]; k = int(rng.integers(0, len(x) - s * data.FS)); x = x[k: k + s * data.FS]; return x / max(1e-3, np.abs(x).max()) * 0.5
        for x, y in (("source", piece(a, 8)), ("reference", piece(b, 30)), ("truth", piece(b, 8))): sf.write(d / f"{n}.{x}.wav", y, data.FS, subtype="FLOAT")
        out.append((n, "reading", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None))
    return out


def arias(count=12, seed=9):
    """Italian singing: phrases of a bass of GTSinger that only ever sits exams, with seven ways of singing, in the voices of readers of audiobooks (they only speak) and of
    singers of VocalSet that nobody has learnt from."""
    d = OUT / "cases_arias"; d.mkdir(parents=True, exist_ok=True); kept = sorted(d.glob("*.truth.wav")); out = []
    if len(kept) >= count: return [(n, "arias", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None) for n in (f.name[: -len(".truth.wav")] for f in kept)]
    G = [r for r in data.recordings(("gtsinger",)) if r["speaker"] == "IT-Bass-2" and r["kind"] == "singing" and 6 < sf.info(r["path"]).duration < 16]; ways = sorted({r["group"] for r in G}); V = {}
    for r in data.recordings(("vocalset",)):
        if r["kind"] == "singing" and r["speaker"] in data.HELD_SINGERS and any(w in r["path"] for w in ("vibrato", "straight", "belt", "forte", "legato")): V.setdefault(r["speaker"], []).append(r["path"])
    talk = reading()
    for i in range(count):
        rng = np.random.default_rng((seed, i)); c = [r for r in G if r["group"] == ways[i % len(ways)]]; r = c[int(rng.integers(len(c)))]
        if i % 2 == 0: t = talk[(i // 2 * 3 + 1) % len(talk)]; who, ref, true = t[0].split("_")[-1], read(t[3]), read(t[4])
        else: who = sorted(V)[(i // 2) % len(V)]; q = [V[who][int(k)] for k in rng.permutation(len(V[who]))]; ref, true = hear.clip(q[3:14], 30), hear.clip(q[:3], 8)
        n = f"{i:02d}_arias_{r['group']}_to_{who}"
        for x, y in (("source", hear.clip([r["path"]], 9)), ("reference", ref), ("truth", true)): sf.write(d / f"{n}.{x}.wav", y, data.FS, subtype="FLOAT")
        out.append((n, "arias", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None))
    return out


def canto(count=36, seed=21, name="canto", of=lambda r: True):
    """More of sung Italian: every Italian singer of GTSinger in turn, every way of singing, in the voices of singers that nobody has learnt from and of readers. of: which recordings may be performed.
    "basso": only the singer whom pilot-10 has not heard, without the one song that another one sings too; "nuove": the songs that no lesson ever had (data.KEPT_SONGS)"""
    d = OUT / f"cases_{name}"; d.mkdir(parents=True, exist_ok=True); kept = sorted(d.glob("*.truth.wav")); pack = lambda n: (n, name, *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None)
    if len(kept) >= count: return [pack(f.name[: -len(".truth.wav")]) for f in kept]
    G = [r for r in data.recordings(("gtsinger",)) if r["lang"] == "Italian" and r["kind"] == "singing" and of(r) and 6 < sf.info(r["path"]).duration < 16]; who_ = sorted({r["speaker"] for r in G}); ways = sorted({r["group"] for r in G}); V = {}; talk = reading(); out = []
    for r in data.recordings(("vocalset",)):
        if r["kind"] == "singing" and r["speaker"] in data.HELD_SINGERS and any(w in r["path"] for w in ("vibrato", "straight", "belt", "forte", "legato")): V.setdefault(r["speaker"], []).append(r["path"])
    for i in range(count):
        rng = np.random.default_rng((seed, i)); s = who_[i % len(who_)]; c = [r for r in G if r["speaker"] == s and r["group"] == ways[(i // len(who_)) % len(ways)]] or [r for r in G if r["speaker"] == s]; r = c[int(rng.integers(len(c)))]
        if i % 3 == 0: t = talk[(i // 3 * 5 + 2) % len(talk)]; who, ref, true = t[0].split("_")[-1], read(t[3]), read(t[4])
        else: who = sorted(V)[i % len(V)]; q = [V[who][int(k)] for k in rng.permutation(len(V[who]))]; ref, true = hear.clip(q[3:14], 30), hear.clip(q[:3], 8)
        n = f"{i:02d}_{name}_{s}_{r['group']}_to_{who}"
        for x, y in (("source", hear.clip([r["path"]], 9)), ("reference", ref), ("truth", true)): sf.write(d / f"{n}.{x}.wav", y, data.FS, subtype="FLOAT")
        out.append(pack(n))
    return out


def basso(): return canto(seed=22, name="basso", of=lambda r: r["speaker"] == "IT-Bass-2" and r["song"] != "Mio caro")
def nuove(): return canto(seed=23, name="nuove", of=lambda r: (r["speaker"], r["song"]) in data.KEPT_SONGS)


def choir(count=36, seed=12):
    """Phrases of songs between the twenty singers of GTSinger, in nine languages; every third performer is Italian. None of our networks learns from GTSinger."""
    d = OUT / "cases_choir"; d.mkdir(parents=True, exist_ok=True); kept = sorted(d.glob("*.truth.wav")); out = []
    if len(kept) >= count: return [(n, "choir", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None) for n in (f.name[: -len(".truth.wav")] for f in kept)]
    by = {}
    for r in data.recordings(("gtsinger",)):
        if r["kind"] == "singing" and 4 < sf.info(r["path"]).duration < 13: by.setdefault(r["speaker"], []).append(r)
    who = sorted(by); italian = [w for w in who if w.startswith("IT")]; rest = [w for w in who if w not in italian]
    for i in range(count):
        rng = np.random.default_rng((seed, i)); a = italian[i // 3 % len(italian)] if i % 3 == 0 else rest[int(rng.integers(len(rest)))]; b = [w for w in who if w != a][int(rng.integers(len(who) - 1))]; r = by[a][int(rng.integers(len(by[a])))]
        q = [by[b][int(k)] for k in rng.permutation(len(by[b])) if by[b][int(k)]["song"] != r["song"]]; truth = q[0]; ref = [x["path"] for x in q[1:] if x["song"] != truth["song"]][:10]; n = f"{i:02d}_choir_{a}_to_{b}"
        for x, y in (("source", hear.clip([r["path"]], 10)), ("reference", hear.clip(ref, 30)), ("truth", hear.clip([truth["path"]], 10))): sf.write(d / f"{n}.{x}.wav", y, data.FS, subtype="FLOAT")
        out.append((n, "choir", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None))
    return out


def broken(count=30, seed=14):
    """Bad recordings of people that nobody has learnt from: English and Italian read, exercises and songs, through rooms, noise, telephones, codecs (tune.spoilt). The source is 8 s of
    one, the reference 20 s more of the same bad recording, the truth is the good one: so "performer" is what comes in, and a restoration has to be better than that."""
    d = OUT / "cases_broken"; d.mkdir(parents=True, exist_ok=True); kept = sorted(d.glob("*.truth.wav")); out = []
    if len(kept) >= count: return [(n, "broken", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None) for n in (f.name[: -len(".truth.wav")] for f in kept)]
    from . import tune
    S = {k: tune.Shelf(k, "held") for k in ("vctk", "librivox_italian", "vocalset", "singers")}; order = ("vctk", "librivox_italian", "vocalset", "librivox_italian", "singers")
    for i in range(count):
        rng = np.random.default_rng((seed, i)); k = order[i % 5]; full = [w for w in S[k].people if k != "singers" or w.split("/")[0] in ("ursing", "lmssd")]; S[k].people = full; ref, say = S[k].two(rng, 20 * data.FS, 8 * data.FS); ref, say = (v.astype(np.float32) / 32768 for v in (ref, say)); a, b = tune.spoilt([ref, say], rng); g = 0.5 / max(1e-3, np.abs(say).max()); n = f"{i:02d}_broken_{k}"
        for x, y in (("source", b * g), ("reference", a * g), ("truth", say * g)): sf.write(d / f"{n}.{x}.wav", y, data.FS, subtype="FLOAT")
        out.append((n, "broken", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None))
    return out


def hurt(count=72, seed=51):
    """More bad recordings, all with words, for the one question whether these are still there: Italian read (half of them), English of two kinds, sung Italian; made as in broken(), ten seconds each."""
    d = OUT / "cases_hurt"; d.mkdir(parents=True, exist_ok=True); kept = sorted(d.glob("*.truth.wav")); pack = lambda n: (n, "hurt", *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None)
    if len(kept) >= count: return [pack(f.name[: -len(".truth.wav")]) for f in kept]
    from . import tune
    S = {k: tune.Shelf(k, "held") for k in ("librivox_italian", "vctk", "voices", "italian_songs")}; v = S["voices"]; v.of = {k: [j for j in i if j["lang"] in ("English", "en")] for k, i in v.of.items()}; v.of = {k: i for k, i in v.of.items() if sum(j["n"] for j in i) > 32 * data.FS}; v.people = sorted(v.of); order = ("librivox_italian", "vctk", "librivox_italian", "voices", "librivox_italian", "italian_songs"); out = []
    for i in range(count):
        rng = np.random.default_rng((seed, i)); k = order[i % 6]; ref, say = (q.astype(np.float32) / 32768 for q in S[k].two(rng, 20 * data.FS, 10 * data.FS)); a, b = tune.spoilt([ref, say], rng); g = 0.5 / max(1e-3, np.abs(say).max()); n = f"{i:02d}_hurt_{k}"
        for x, y in (("source", b * g), ("reference", a * g), ("truth", say * g)): sf.write(d / f"{n}.{x}.wav", y, data.FS, subtype="FLOAT")
        out.append(pack(n))
    return out


def subjects(names=()):
    C = [(*c, None) for c in hear.cases(30.0)] + acted() + (reading() if not names or "reading" in names else []) + (arias() if not names or "arias" in names else []) + (choir() if not names or "choir" in names else []) + (broken() if "broken" in names else []) + (hurt() if "hurt" in names else []) + [c for f in (canto, basso, nuove) if f.__name__ in names for c in f()]; by = {}
    for c in C: by.setdefault(dict(singing="exercises").get(c[1], c[1]), []).append(c)
    return {k: v for k, v in by.items() if not names or k in names}


SUNG = ("songs", "exercises", "arias", "choir", "canto", "basso", "nuove")
MENDED = ("broken", "hurt")  # bad recordings: held against the good one
TONGUE = dict(speech="en", acted="it", reading="it", arias="it", canto="it", basso="it", nuove="it")
tongue = lambda c: {"vctk": "en", "librivox": "it", "voices": "en", "italian": "it"}.get(c[0].split("_")[2]) if c[1] in MENDED else {"IT": "it", "EN": "en", "ES": "es", "FR": "fr", "DE": "de"}.get(c[0].split("_")[2][:2]) if c[1] == "choir" else TONGUE.get(dict(singing="exercises").get(c[1], c[1]))  # what Whisper small writes down well enough


def hisses(x):
    """Where somebody hisses, bursts or breathes, for every hundredth of a second: how loud between 4 and 10 kHz against the loudness of the phrase, dB, and whether it is such a moment."""
    h, t = seedvc.hiss(x, hop=441); loud = np.quantile(t, 0.95); return h - loud, (h > np.median(h[t > loud - 25]) + 5) & (t > loud - 30) & (h - t > -14)


def lost(a, y, voice=None):
    """Consonants with breath in them that the performer a makes and the conversion y does not: the share of these moments in which y is more than 8 dB weaker between 4 and 10 kHz than it
    should be, both held against the loudness of their phrase, within 20 ms. What the ear calls swallowed. voice: recordings of the wanted person, whose consonants may be weaker or
    stronger as a rule, he or his microphone; so much weaker or stronger they should be. (Of the real person nothing is asked: he says other words.)"""
    (h, b), g = hisses(a), hisses(y)[0]; n = min(len(h), len(g)); h, b, g = h[:n], b[:n], g[:n]
    if b.sum() < 4: return {}
    v, c = hisses(voice) if voice is not None else (h, b); usual = float(np.median(h[b]) - np.median(v[c])) if c.sum() > 20 and voice is not None else 0.0
    near = np.max(np.stack([np.roll(g, k) for k in (-2, -1, 0, 1, 2)]), 0); d = h - near - usual; return dict(missing=float(d[b].mean()), lost=float((d[b] > 8).mean()))


class Marks:
    def __init__(self):
        self.O, self.E, self.W = opinion.Opinion(), ears.Ears(), whisper.Writer(); self.X = expression.Expression(self.E.net); self.A, self.S = sung.Aesthetics().cuda().half(), None

    def subject(self, kind, cases):
        """What is the same for every version: sources, references and truths, and what the judges hear in them."""
        self.kind, self.cases = kind, cases; self.S = self.S or (sung.SingMos().cuda().half() if kind in SUNG else None); self.E.background(hear.common(dict(songs="songs", choir="songs", exercises="singing").get(kind, "speech")))
        with ThreadPoolExecutor(6) as ex: self.s, self.r, self.t = (list(ex.map(lambda c: low(read(c[i])), cases)) for i in (2, 3, 4))
        with ThreadPoolExecutor(6) as ex: more = list(ex.map(lambda c: low(read(longer(c))), cases))
        with ThreadPoolExecutor(6) as ex: self.whole = list(ex.map(lambda c: (read(c[4 if kind in MENDED else 2]), None if kind in MENDED else read(c[3])), cases))
        if kind in MENDED: self.s = self.t  # a restoration is held against the good recording
        self.true = [self.E.stranger.heard(np.concatenate([t, l[len(r): len(r) + 40 * 16000]])) for t, l, r in zip(self.t, more, self.r)]  # recordings of the person that no version is given (but ..c, in part)
        self.voice = [self.E.heard(x) for x in self.r]; self.other = [self.E.words(a, b) if kind != "acted" else 1.0 for a, b in zip(self.s, self.t)]
        self.said = [self.W(x, tongue(c)) if tongue(c) else "" for x, c in zip(self.s, cases)]

    @torch.inference_mode()
    def taste(self, x):
        y = torch.from_numpy(np.ascontiguousarray(x / max(1e-6, np.abs(x).max()) * 0.7, np.float32)).cuda()
        with torch.autocast("cuda", torch.float16): a = self.A(y); return dict(pleasant=a[0], useful=a[1], made=a[3]) | (dict(singmos=self.S(y)) if self.kind in SUNG else {})

    def __call__(self, run):
        """Prints and keeps the marks of a version."""
        kind = self.kind; F = [c[4] if run == "real" else c[2] if run == "performer" else OUT / run / f"{c[0]}.wav" for c in self.cases]; rows = []
        with ThreadPoolExecutor(6) as ex: Y = list(ex.map(read, F)); y = list(ex.map(low, Y))
        for c, a, b, loud, voice, other, said, true, whole in zip(self.cases, self.s, y, Y, self.voice, self.other, self.said, self.true, self.whole):
            h = self.E.heard(b)
            m = dict(name=c[0]) | dict(zip(("utmos", "nisqa"), self.O(loud))) | self.taste(b) | dict(zip(("inside", "outside", "ecapa"), self.E.alike(h, voice))) | dict(voice=float(h[2] @ true)); same = run != "real" or kind == "acted"  # the target says other words, but for the actors
            if same: m["words"] = self.E.words(a, b) / max(other, 1e-3)
            if same: m |= lost(whole[0], loud, whole[1])
            if same and said: m["letters"] = whisper.errors(self.W(b, tongue(c)), said)
            if run != "real": n = min(len(a), len(b)); fa, fb = self.X.look.pitch(a[:n]), self.X.look.pitch(b[:n]); k = min(len(fa), len(fb)); v = (fa[:k] > 0) & (fb[:k] > 0); m |= self.X.follows(a, b, float(np.median(np.log2(fb[:k][v] / fa[:k][v]))) if v.sum() > 10 else 0.0)
            if c[5]: g, o = self.X.guess("feel", b), self.X.guess("feel", a); m |= dict(feeling=float(max(g, key=g.get) == c[5]), feeling_source=float(max(o, key=o.get) == c[5]), feeling_same=float(np.corrcoef(list(g.values()), list(o.values()))[0, 1]))
            if kind in SUNG and run != "real": g, o = self.X.guess("sing", b), self.X.guess("sing", a); m |= dict(way_same=float(np.corrcoef(list(g.values()), list(o.values()))[0, 1]), way=float(max(g, key=g.get) == max(o, key=o.get)))
            rows.append({k: v if k == "name" else float(v) for k, v in m.items()})
        f = OUT / f"{run}.json"; f.write_text(json.dumps((json.loads(f.read_text()) if f.exists() else {}) | {kind: rows}, indent=1)); show(run, kind, rows); return rows


def voice_below(x):
    """How much voice there is between 70 and 350 Hz, every hundredth of a second, against the loud moments, dB. x at 16 kHz"""
    f = np.fft.rfftfreq(1024, 1 / 16000); n = len(x) // 160; S = np.square(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x, (512, 1024)), 1024)[::160][:n] * np.hanning(1024), axis=1))); v = 10 * np.log10(S[:, (f > 70) & (f < 350)].sum(1) + 1e-9); return v - np.quantile(v, 0.95)


BAND = butter(4, (3500, 6000), "bandpass", fs=data.FS, output="sos"), butter(4, (300, 1500), "bandpass", fs=data.FS, output="sos")


def regular(x):
    """How like itself a voice is one period later between 3.5 and 6 kHz, where it has a clear pitch: 1 a machine, 0 breath. Real singers 0.45 to 0.6, people who speak 0.3."""
    low, high = sosfiltfilt(BAND[1], x[: 8 * data.FS]), sosfiltfilt(BAND[0], x[: 8 * data.FS]); n, lag, out = 1764, np.arange(data.FS // 900, data.FS // 85), []; at = range(0, len(low) - 3 * n, 882); e = np.array([np.square(low[i: i + n]).mean() for i in at])
    for j, i in enumerate(at):
        if e[j] < np.quantile(e, 0.95) * 0.01: continue
        a, b = low[i: i + n], low[i: i + n + lag[-1]]; r = np.correlate(b, a, "valid") / np.sqrt(np.square(a).sum() * np.convolve(np.square(b), np.ones(n), "valid") + 1e-20); q = r[lag]; first = np.flatnonzero(q > 0.92 * q.max()); T = int(lag[first[0]]) if len(first) else 0; T = max(1, T - 6) + int(np.argmax(r[max(1, T - 6): T + 7])) if T else 0  # the top of that hill, not its foot
        if not T or r[T] < 0.9: continue
        h = high[i: i + n]; out.append(max(float(h @ high[i + T + d: i + T + d + n]) / np.sqrt(float(h @ h) * float(np.square(high[i + T + d: i + T + d + n]).sum()) + 1e-20) for d in (-2, -1, 0, 1, 2)))
    return float(np.mean(out)) if len(out) > 5 else float("nan")


class Fine:
    """What the owner heard on 26 December 2026 and none of the other marks had told him: an accent, letters that are others or missing, voices that break off, metal."""
    def __init__(self): self.A, self.T, self.D = accent.Accent(("italian",)), accent.Tongue(), opinion.NisqaDim().cuda()

    @torch.inference_mode()
    def __call__(self, run, kind, cases):
        """Adds to the marks of a version: spelt (letters that a judge of Italian who does not guess words hears otherwise than from the performer), closed (voice in the closures of b, d and
        g against the performer's, dB), tongue (how much it sounds like Italian and not English), gaps, colour, noise (NISQA), regular (above 3.5 kHz)."""
        f = OUT / f"{run}.json"; J = json.loads(f.read_text()) if f.exists() else {}; rows = {m["name"]: m for m in J.setdefault(kind, [])}
        F = [c[4] if run == "real" else c[2] if run == "performer" else OUT / run / f"{c[0]}.wav" for c in cases]
        with ThreadPoolExecutor(6) as ex: Y, X = list(ex.map(read, F)), list(ex.map(lambda c: read(c[4 if kind in MENDED else 2]), cases)); R = list(ex.map(regular, Y))
        for c, x, y, r in zip(cases, X, Y, R):
            a, b = low(x), low(y); z = np.asarray(y, np.float64); m = {k: v for k, v in self.D(torch.from_numpy(np.ascontiguousarray(opinion.raise48(z / max(1e-6, np.abs(z).max()) * 0.7, data.FS), np.float32)).cuda()).items() if k in ("gaps", "colour", "noise")} | dict(regular=r)
            if tongue(c) == "it":
                p = self.T(b); m["tongue"] = p["it"] - p["en"]; s, t = self.A.written("italian", a); u = self.A.letters(b).replace(" ", ""); v = "".join(s).replace("|", "")
                if (run != "real" or kind == "acted") and len(v) > 5: q = accent.compare(u, v)[0]; m |= dict(spelt=sum(q.values()), gone=q["gone"])
                if run != "real": P, Q = voice_below(a), voice_below(b); w = [slice(max(0, int(k * 100) - 8), int(k * 100) + 3) for l, k in zip(s, t) if l in "bdg"]; w = [k for k in w if min(len(P[k]), len(Q[k])) > 4]; m |= dict(closed=float(np.mean([Q[k].min() - P[k].min() for k in w]))) if w else {}
            rows.setdefault(c[0], dict(name=c[0])).update({k: float(v) for k, v in m.items()})
        J[kind] = [rows[c[0]] for c in cases if c[0] in rows]; f.write_text(json.dumps(J, indent=1)); g = lambda k: np.nanmean([m.get(k, np.nan) for m in J[kind]]) if any(k in m for m in J[kind]) else np.nan
        print(f"{run:44s}{kind:9s}" + "  ".join(f"{k} {v * h:.{d}f}" for k, h, d in (("spelt", 100, 1), ("gone", 100, 1), ("closed", 1, 1), ("tongue", 1, 1), ("gaps", 1, 2), ("colour", 1, 2), ("noise", 1, 2), ("regular", 1, 2)) if np.isfinite(v := g(k))), flush=True)


def show(run, kind, rows):
    keys = sorted({k for m in rows for k in m} - {"name"}); mean = {k: float(np.nanmean([m.get(k, np.nan) for m in rows])) for k in keys}; f = lambda *k: "  ".join(f"{x} {mean[x]:.2f}" for x in k if x in mean)
    print(f"{run:12s}{kind:10s} {f('utmos', 'nisqa', 'pleasant', 'made', 'singmos')} | {f('ecapa', 'voice')} | {f('words', 'letters', 'lost')} | {f('cents', 'wrong', 'vibrato', 'vibrato_like', 'dynamics', 'span')} | {f('feeling', 'feeling_source', 'feeling_same', 'way', 'way_same')}", flush=True)


sing = lambda c: c[1] in ("songs", "singing", "arias", "choir", "canto", "basso", "nuove")  # these keep their key: they move by whole octaves only


def convert(run, cases, speaker=None, **how):
    d = OUT / run; d.mkdir(parents=True, exist_ok=True); S = speaker or speak.Speaker(run)
    lo, hi = zip(*[(55, 1100) if sing(c) else (60, 600) for c in cases]); out, T, U = [], [None] * len(cases), [None] * len(cases)
    for g in {(a, b) for a, b in zip(lo, hi)}:
        k = [i for i in range(len(cases)) if (lo[i], hi[i]) == g]; x = speak.tracks([cases[i][2] for i in k] + [cases[i][3] for i in k], *g)
        for j, i in enumerate(k): T[i], U[i] = x[j], x[j + len(k)]
    for c, t, u in zip(cases, T, U):
        h, v = S.hear(str(c[2]), t), S.voice([S.hear(str(c[3]), u)]); f = h["f0"]; o = float(v["middle"]) - float(torch.log2(f[f > 0]).mean())
        y = S.sound(S.make(h, v, round(o) if sing(c) else o, **how)); sf.write(d / f"{c[0]}.wav", y, data.FS, subtype="FLOAT"); out.append(y)  # songs keep their key
    return out


WAYS = {"seedvc": {}, "seedvc+": dict(fine=5.0), "seedvc++": dict(fine=5.0, early=True)}  # as published; with the pitch at the right moment; and small steps where the words are settled


def longer(c, seconds=120):
    """The reference of a case with two minutes of the same person instead of half of one; nothing of what the truth says."""
    f = c[3].with_name(c[3].name.replace(".reference.", ".reference120."))
    if c[1] in MENDED: return c[3]
    if f.exists(): return f
    who = c[0].split("_to_")[-1]; corpus = dict(speech=("vctk",), singing=("vocalset",), songs=("gtsinger",), choir=("gtsinger",), acted=("emovo",), reading=("librivox", "librivox_it"), arias=("vocalset",) if "male" in who else ("librivox", "librivox_it"))[c[1]]
    fits = lambda r: r["speaker"] == who and (r["kind"] == "singing" or corpus[0] not in ("vocalset", "gtsinger")) and not (c[1] == "acted" and r["sentence"] == c[0].split("_")[2]) and not (c[1] in ("reading", "arias") and corpus[0] == "librivox" and r["lang"] != "Italian")
    rows = [r for r in data.recordings(corpus) if fits(r)]
    rng = np.random.default_rng((17, int(c[0][:2]))); x, n = [read(c[3])], len(read(c[3]))
    for k in rng.permutation(len(rows)):
        if n >= seconds * data.FS: break
        got = data.load_clean(rows[int(k)]["path"], 40.0, 30.0 if corpus[0] == "librivox" else 0.0)
        if got is not None: y = got[0] / max(1e-3, np.abs(got[0]).max()) * 0.5; x.append(y); n += len(y)
    sf.write(f, np.concatenate(x)[: seconds * data.FS], data.FS, subtype="PCM_16"); return f


def settings(run):
    """A run of tune.py or a name of WAYS, and what is asked of it after a "~": v0.5 guidance towards the voice, p0.7 guidance of everything, s30 steps, d dynamics
    of the performer, c the seconds of a long reference that the phrase needs, l12 five small steps and twelve large ones, n1 another chance, t0.8 the mean colour of the person, b breaths are not
    sung, z5 the guidance towards the voice glides over five rows, j7 a restoration takes what is made anew only where the recording is ruined (doctor.py), i0.5 half of what is seen through the window, q12 what is seen is not pushed, and only for the first third of the way (seedvc: through), x0.1 the way begins at the performance itself, a tenth along, u0.45 nothing is pushed any more from this moment on, a3 the best of three attempts by its own ears, h1 the height to which a mood carries the performer stays, g0.5 consonants half way back to anybody's, r11-40 it stops at 0.11 and 0.40 of its way and nowhere else, f40.12 a moment at a time, 40 rows and 12 that are heard ahead, y0.3 in songs three tenths of the guidance towards the voice. name@0.5: half of what the run has changed. "0.5dc" is short for v0.5,d,c."""
    name, _, tail = run.partition("~"); how = {}
    if tail and tail[0].isdigit(): v = tail.rstrip("dc"); tail = ",".join([f"v{v}", *tail[len(v):]])
    for t in filter(None, tail.split(",")): k, v = t[0], t[1:]; how |= dict(v=lambda: dict(voice=float(v)), p=lambda: dict(push=float(v)), s=lambda: dict(steps=int(v)), d=lambda: dict(dynamics=80.0), c=lambda: dict(choose=True), l=lambda: dict(late=int(v)), n=lambda: dict(seed=int(v)), t=lambda: dict(colour=float(v)), b=lambda: dict(strict=True), g=lambda: dict(spare=float(v)), y=lambda: dict(songs=float(v)), a=lambda: dict(attempts=int(v)), h=lambda: dict(height=float(v)), u=lambda: dict(until=float(v)), x=lambda: dict(keep=float(v)), i=lambda: dict(window=float(v)), z=lambda: dict(glide=float(v)), q=lambda: dict(through=v), j=lambda: dict(healthy=float(v)), r=lambda: dict(road=tuple(int(x) / 100 for x in v.split("-"))), f=lambda: dict(live=tuple(int(x) for x in v.split("."))))[k]()
    return name, how


def make(run, cases):
    """The conversions that are not there yet."""
    d = OUT / run; d.mkdir(parents=True, exist_ok=True); cases = [c for c in cases if not (d / f"{c[0]}.wav").exists()]; t0 = time.time()
    if not cases: return
    name, how = settings(run)
    if run == "vocoder":
        mel, sing_ = vocoder.Mel().cuda(), vocoder.load("bigvgan")
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            for c in cases: sf.write(d / f"{c[0]}.wav", sing_(mel(torch.from_numpy(read(c[2])).cuda()[None]).float()).float().cpu().numpy().reshape(-1), data.FS, subtype="FLOAT")
    elif name.split("@")[0] in WAYS or seedvc.kept(name.split("@")[0]).exists():
        name, share = (name.split("@") + ["1"])[:2]; S = seedvc.SeedVC() if name in WAYS else seedvc.SeedVC(name, float(share)); how = WAYS.get(name, dict(fine=0.0)) | how
        for c in cases: sf.write(d / f"{c[0]}.wav", S.convert(read(c[2]), read(longer(c) if how.get("choose") else c[3]), keep_key=sing(c), **(dict(octaves=0.0) if c[1] in MENDED else {}), **how), data.FS, subtype="FLOAT")
    elif run == "engine":
        lines = [f"{c[2]}|{d / (c[0] + '.wav')}|{c[3]}|{55 if sing(c) else 60}|{1100 if sing(c) else 600}|quality=2;" for c in cases]; (d / "jobs.txt").write_text("\n".join(lines), encoding="utf-8")
        subprocess.run([str(audio.ROOT / "ML/exports/lab_now.exe"), "perform", str(audio.ROOT / "ML/runs/pilot_models/t-ear1"), str(d / "jobs.txt"), "4"], check=True, capture_output=True)
    else: convert(run, cases)
    print(f"{run}: {len(cases)} conversions, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    runs, Q = [r for r in sys.argv[1].split(";" if ";" in sys.argv[1] else ",") if r], subjects([a for a in sys.argv[2:] if not a.startswith("--")])
    for run in runs:
        if run not in ("real", "performer"): make(run, [c for v in Q.values() for c in v]); torch.cuda.empty_cache()
    if "--make" not in sys.argv:
        if "--fine" not in sys.argv:
            M = Marks()
            for kind, cases in Q.items():
                M.subject(kind, cases)
                for run in runs: M(run)
            del M; torch.cuda.empty_cache()
        N = Fine(); [N(run, kind, cases) for kind, cases in Q.items() for run in runs]
