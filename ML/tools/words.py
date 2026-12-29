"""Are the words still there? Told by Whisper large v3 turbo, which is no part of any engine; the small one, on which Seed-VC stands, loses its way on bad recordings and may not judge them (whisper.py).

    python tools/words.py <kind> "<run>;<run>;.." [--each] [--large]       (inside ML/; 2 GB on the card)

What the versions (exam.py) have made of the recordings of a kind; the first is the one that the others are held against; "performer": nothing done; "good": the good recording
itself; any folder of runs/heard with <case>.wav in it.
  wrong   letters that it writes down otherwise than from the good recording, of a hundred
  sure    how sure it is of every word piece that it has written down from the good recording: the mean logarithm of its probability, times 100; it changes little when the sound changes little
  sounds  of a hundred sounds those that another judge, who knows no words and has nothing to do with Whisper, hears otherwise than in the good recording (accent.misheard)
Differences are paired, recording by recording, with how many standard errors they are.
--large: what was said is what Whisper large has written down from the good recording (tools/say_cases.py), not what this judge makes of it. On old Italian and on songs the judge is wrong himself, and then he
finds fault with whoever says the right word: only this way can a restoration be judged that has been told the right text. Recordings of which it was not sure are left out."""
import json, sys, time

import numpy as np
import torch

sys.path.insert(0, ".")
from zvista import accent, data, exam, seedvc, told, whisper
from zvista.measure import to16k


def main():
    a = [v for v in sys.argv[1:] if not v.startswith("--")]; kind, runs = a[0], [r for r in a[1].split(";") if r]; C = [c for c in exam.subjects([kind])[kind] if exam.tongue(c)]; large = {}
    if "--large" in sys.argv:
        for c in C:
            words, how = told.said(to16k(seedvc.even(exam.read(c[2])), data.FS).astype(np.float32), "right")
            if how == "right": large[c[0]] = [p for w in words for p in w.pieces]
        C = [c for c in C if c[0] in large]
    W, t0 = whisper.Writer(whisper.TURBO), time.time(); keep = exam.OUT / "words"; keep.mkdir(parents=True, exist_ok=True)
    place = lambda r, c: c[2] if r == "performer" else (c[4] if kind == "broken" else c[2]) if r == "good" else exam.OUT / r / f"{c[0]}.wav"; T = {}
    for r in {*runs, "good", "performer"}:  # what it writes down, never twice for the same sound
        f = keep / f"{r.replace('/', '__')}.{kind}.pieces.json"; M = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        for c in C:
            when = place(r, c).stat().st_mtime
            if (m := M.get(c[0])) is None or m["when"] != when: M[c[0]] = dict(when=when, ids=W.pieces(exam.low(exam.read(place(r, c))), exam.tongue(c)))
        f.write_text(json.dumps(M), encoding="utf-8"); T[r] = M
    R, truth = {r: {} for r in runs}, {}; A = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(keep.glob(f"*.{kind}.pieces.json"))]  # whatever it has ever written down of a recording: so the right words are the same in every table
    for c in C:
        got, truth[c[0]] = whisper.heard(W, {r: exam.low(exam.read(place(r, c))) for r in T}, exam.tongue(c), good=None if large else "good", text=W.read(large[c[0]]) if large else None, pieces={r: T[r][c[0]]["ids"] for r in T}, more=[M[c[0]]["ids"] for M in A if c[0] in M] + ([large[c[0]]] if large else []))
        for r in runs: R[r][c[0]] = got[r]
    del W; torch.cuda.empty_cache(); J = accent.Accent(("phones",)); f = keep / f"{kind}.sounds.json"; M = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for r in runs:
        for c in C:
            k = f"{r}/{c[0]}/{place(r, c).stat().st_mtime}"
            if k not in M: M[k] = J.misheard(exam.low(exam.read(place(r, c))), exam.low(exam.read(place("good", c))))
            R[r][c[0]]["sounds"] = M[k]
    f.write_text(json.dumps(M), encoding="utf-8"); f = keep / f"{kind}{'.large' if large else ''}.marks.json"; f.write_text(json.dumps((json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}) | {r: {n: {k: v for k, v in m.items() if k != "said"} for n, m in v.items()} for r, v in R.items()}), encoding="utf-8")  # for tools/pick.py
    get = lambda r, k, who: np.array([R[r][c[0]][k] for c in C if who in (None, exam.tongue(c))])
    print(f"{kind}, {len(C)} recordings with words, {time.time() - t0:.0f} s"); wide = max(map(len, runs)) + 2
    for who, name in ((None, "all"), ("it", "Italian"), ("en", "English")):
        n = sum(who in (None, exam.tongue(c)) for c in C)
        if not n or who and n == len(C): continue
        print(f"  {name}, {n}")
        for r in runs:
            line = f"    {r:{wide}s}"
            for k in ("wrong", "sure", "sounds"):
                v, b = get(r, k, who), get(runs[0], k, who); d = v - b; line += f"  {k} {np.nanmean(v):7.2f}" + (f" ({np.nanmean(d):+.2f}, {np.nanmean(d) / (np.nanstd(d, ddof=1) / np.isfinite(d).sum() ** 0.5 + 1e-9):+.1f})" if r != runs[0] else "").ljust(16)
            print(line, flush=True)
    if "--each" in sys.argv:
        print("\nwrong letters | how sure\n" + " " * 34 + "".join(f"{r[-20:]:>22s}" for r in runs))
        for c in C: print(f"{c[0][:33]:34s}" + "".join(f"{R[r][c[0]]['wrong']:11.1f} {R[r][c[0]]['sure']:10.1f}" for r in runs) + "   " + truth[c[0]][:150])


if __name__ == "__main__": main()
