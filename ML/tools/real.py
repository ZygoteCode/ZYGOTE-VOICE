"""The restoration on recordings that life has ruined, not we: its lessons have only ever seen damage of our own making (tune.spoilt).

  devices   DAPS (Adobe Research, CC BY-NC 4.0, only ever an exam): twenty people read in a studio, and the same reading once more through an iPad or an iPhone in offices, conference rooms, a living
            room, a bedroom, on a balcony over a street, in step with the first. The studio recording is the truth
  phones    Emozionalmente (CC BY 4.0), people nobody has learnt from: Italians who recorded themselves at home with what they had; the people whose recordings NISQA likes least. How they really
            sounded nobody knows, but what they say is written down

python tools/real.py "<run~settings>;<run~settings>" [devices] [phones]      what comes in is always marked first; the numbers in brackets: how sure the difference from it is, in standard errors (paired);
and below, the same against the first of the versions"""
import csv, sys, time; sys.path.insert(0, "."); import numpy as np, soundfile as sf, torch
from zvista import accent, audio, data, ecapa, exam, opinion, seedvc, whisper

FS = data.FS; DAPS = audio.ROOT / "ML/data/corpora/daps/daps"
loudest = lambda x: x * (0.5 / max(1e-3, float(np.abs(x).max())))


def write(d, n, **sounds): [sf.write(d / f"{n}.{k}.wav", loudest(v), FS, subtype="FLOAT") for k, v in sounds.items()]


def devices(count=24, seed=31):
    """(name, source of 8 s, 20 s more of the same bad recording, the good one, what is said: nobody has written it down)"""
    d = exam.OUT / "cases_devices"; d.mkdir(parents=True, exist_ok=True); kept = sorted(d.glob("*.truth.wav"))
    if len(kept) < count:
        ways = sorted(p.name for p in DAPS.iterdir() if p.is_dir() and p.name != "clean"); who = sorted(f.name.split("_")[0] for f in (DAPS / "clean").glob("[fm]*_script1_clean.wav"))
        for i in range(count):
            rng = np.random.default_rng((seed, i)); way, w = ways[i % len(ways)], who[(7 * i) % len(who)]; good, bad = (audio.load(DAPS / v / f"{w}_script1_{v}.wav", FS) for v in ("clean", way)); n = min(len(good), len(bad)); k = int(rng.integers(0, n - 30 * FS))
            write(d, f"{i:02d}_{way}_{w}", source=bad[k: k + 8 * FS], reference=bad[k + 9 * FS: k + 29 * FS], truth=good[k: k + 8 * FS])
        kept = sorted(d.glob("*.truth.wav"))
    return [(n, *(d / f"{n}.{x}.wav" for x in ("source", "reference", "truth")), None) for n in (f.name[: -len(".truth.wav")] for f in kept)]


def phones(count=24, seed=32, people=60):
    """Three sentences of a person as they are, the others he has recorded as the reference"""
    d = exam.OUT / "cases_phones"; d.mkdir(parents=True, exist_ok=True); f = d / "said.csv"
    if not f.exists():
        text = {r["file_name"]: r["sentence"] for r in csv.DictReader(open(data.EMO / "metadata/samples.csv", encoding="utf-8", errors="replace"))}; by = {}; N = opinion.NisqaDim().cuda(); rng = np.random.default_rng(seed); rows = []
        for r in data.recordings(("emozionalmente",)):
            if data.split_of("emozionalmente", r["speaker"]) != "train": by.setdefault(r["speaker"], []).append(r["path"])
        by = {k: v for k, v in by.items() if len(v) >= 8}; who = sorted(by)
        def fine(p):
            z = audio.load(p, FS).astype(np.float64)
            with torch.inference_mode(): return float(N(torch.from_numpy(np.ascontiguousarray(opinion.raise48(z / max(1e-6, np.abs(z).max()) * 0.7, FS), np.float32)).cuda())["quality"])
        worst = sorted((float(np.mean([fine(p) for p in rng.choice(by[k], 4, replace=False)])), k) for k in [who[int(i)] for i in rng.permutation(len(who))[:people]])[:count]
        for i, (q, k) in enumerate(worst):
            v = [by[k][int(j)] for j in rng.permutation(len(by[k]))]; seen, say = set(), []
            for p in v:  # three different sentences
                t = text[p.replace("\\", "/").split("/")[-1]]
                if t not in seen and len(say) < 3: seen.add(t); say.append((p, t))
            rest = [p for p in v if p not in [s for s, _ in say]]; write(d, f"{i:02d}_phone_{k}", source=np.concatenate([audio.load(p, FS) for p, _ in say]), reference=np.concatenate([audio.load(p, FS) for p in rest[:12]])[: 20 * FS]); rows.append((f"{i:02d}_phone_{k}", " ".join(t for _, t in say)))
        csv.writer(open(f, "w", encoding="utf-8", newline="")).writerows(rows); del N; torch.cuda.empty_cache()
    return [(n, d / f"{n}.source.wav", d / f"{n}.reference.wav", None, t) for n, t in csv.reader(open(f, encoding="utf-8"))]


only = lambda t: "".join(c for c in t.lower().replace("’", "'").replace("e'", "è") if c.isalpha())


def main():
    runs = [r for r in sys.argv[1].split(";") if r]; Q = {f.__name__: f() for f in (devices, phones) if f.__name__ in sys.argv[2:] or len(sys.argv) < 3}; t0 = time.time(); torch.cuda.empty_cache()
    for r in runs:
        d = exam.OUT / r; d.mkdir(parents=True, exist_ok=True); todo = [c for v in Q.values() for c in v if not (d / f"{c[0]}.wav").exists()]
        if not todo: continue
        name, how = exam.settings(r); S = seedvc.SeedVC(name)
        for c in todo: sf.write(d / f"{c[0]}.wav", S.convert(exam.read(c[1]), exam.read(c[2]), octaves=0.0, **(dict(fine=0.0) | how)), FS, subtype="FLOAT")
        del S; torch.cuda.empty_cache(); print(f"{r}: {len(todo)} restorations, {time.time() - t0:.0f} s", flush=True)
    N, O, E, W, A = opinion.NisqaDim().cuda(), opinion.Opinion(), ecapa.Judge(), whisper.Writer(whisper.TURBO), accent.Accent(("italian", "phones")); unit = lambda v: v / np.linalg.norm(v)
    for kind, C in Q.items():
        T, V, last = {}, ["what comes in", *runs] + (["the studio"] if kind == "devices" else []), "the studio" if kind == "devices" else None; place = lambda r, n, s, true: s if r == "what comes in" else true if r == "the studio" else exam.OUT / r / f"{n}.wav"
        H = {n: whisper.heard(W, {r: exam.low(exam.read(place(r, n, s, true))) for r in V}, "it" if said else "en", good=last, text=said)[0] for n, s, ref, true, said in C}
        for r in V:
            rows = []
            for n, s, ref, true, said in C:
                y = exam.read(place(r, n, s, true)); z = y.astype(np.float64); z = z / max(1e-6, np.abs(z).max()) * 0.7; y16 = exam.low(y)
                with torch.inference_mode(): q = N(torch.from_numpy(np.ascontiguousarray(opinion.raise48(z, FS), np.float32)).cuda()); u, m = O(y)
                like = exam.read(true if true else ref); g = dict(nisqa=float(m), utmos=float(u), noise=float(q["noise"]), colour=float(q["colour"]), gaps=float(q["gaps"]), person=float(unit(E.heard(y16)) @ unit(E.heard(exam.low(like)))))
                g |= dict(wrong=H[n][r]["wrong"], sure=H[n][r]["sure"])
                if true: g["sounds"] = A.misheard(y16, exam.low(like))
                if said: g["letters"] = 100 * sum(accent.compare(only(A.letters(y16)), only(said))[0].values())
                rows.append(list(g.values()))
            T[r] = np.array(rows, float)
        first = T["what comes in"]; names = list(g); print(f"\n{kind}, {len(C)} recordings" + "".join(f"{k:>17s}" for k in names))
        for base in ("what comes in", *runs[:1]):
            for r, v in T.items():
                if base != "what comes in" and r not in runs: continue
                d = v - T[base]; z = d.mean(0) / (d.std(0, ddof=1) / len(d) ** 0.5 + 1e-9); print(f"  {r[:34]:36s}" + "".join(f"{x:9.3f} " + (f"({q:+.1f})" if r != base else "").ljust(7) for x, q in zip(v.mean(0), z)), flush=True)
            print()
        if kind == "devices" and runs: v = T[runs[-1]]; print("  each recording, in and out (NISQA, person, how sure of the words): " + " | ".join(f"{c[0][3:]} {a[0]:.1f}>{b[0]:.1f} {a[5]:.2f}>{b[5]:.2f} {a[7]:.0f}>{b[7]:.0f}" for c, a, b in zip(C, first, v)))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__": main()
